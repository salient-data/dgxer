//! The prefill quantum calculator: how many layers of the open prefill pass to run in one scheduler round.
//!
//! Prefill runs layer-major: a pass takes up to a pass-cap of rows (16384) and runs every layer over all of
//! them before the next pass starts. Between decode rounds the worker advances the open pass a few layers at
//! a time. A fixed credit of row-layers per round bounds the *work* of a piece but not its *time*: a
//! sparse-attention (QSA) layer scores and selects over every compressed block before the row, so its cost
//! grows with the position of the pass, while a gated-delta-net (GDN) layer costs the same at any position.
//! The same credit therefore stalls the decode lanes for longer deep into a long prompt, and the longest
//! decode gap beside a cold long prefill grows with the pass's position. This module turns the credit into a
//! time budget `T_q` per round:
//!
//! * [`CostModel`] predicts a layer's time from its kind, the pass's rows and its first position.
//! * [`calibrate`] fits the model's coefficients by least squares from measured per-pass times.
//! * [`Quantum::grant`] returns the longest run of layers, starting at the pass's next layer, whose predicted
//!   time fits `T_q`, never fewer than one layer and never more than the layers left.
//! * [`Quantum::observe`] scales later predictions by measured over predicted time, so a model that is off by
//!   a constant factor on this build or this load corrects itself.
//!
//! The module is pure arithmetic: no clocks, no GPU, no dependencies. The caller supplies the layer layout,
//! the budget and the measured times.
//!
//! A whole layer can still exceed the budget: deep into a long prompt one QSA layer over a full pass takes
//! close to a second. The second half of the module therefore plans pieces that are smaller than a layer:
//!
//! * [`LayerModel`] predicts the time of one layer over a run of rows, with a fixed per-launch part, and
//!   [`calibrate_layers`] fits it per layer kind from per-layer times.
//! * [`next_piece`] returns the next [`Piece`] of a pass: a run of whole layers over every row of the pass, or
//!   one row sub-chunk of one QSA layer when that layer alone exceeds the budget. GDN layers are never cut.
//! * [`plan_prompt`] plans every pass of a prompt and [`Plan::summary`] reports the worst predicted piece and
//!   the extra time the cuts cost.
//!
//! The per-layer model, for a chunk of `r` rows whose first row sits at position `p`:
//!
//! ```text
//! GDN: gdn_fixed + gdn_row * r
//! QSA: qsa_fixed + qsa_row * r + qsa_attn * r * (p + r / 2)
//! ```
//!
//! The attention term is additive over row chunks, so cutting a layer into chunks changes the predicted time
//! of the layer only by one extra `qsa_fixed` per extra chunk.
//!
//! The cost model, per layer, for a pass of `rows` rows whose first row sits at position `pos0`:
//!
//! ```text
//! GDN: a_gdn * rows
//! QSA: a_qsa * rows + b_qsa * rows * (pos0 + rows / 2) / CR
//! ```
//!
//! `CR` is the indexer's compression ratio (4 tokens per compressed block), so `(pos0 + rows / 2) / CR` is
//! the mean number of compressed blocks a row of the pass scores. Coefficients are in milliseconds.

use std::fmt;

/// Tokens per compressed block of the QSA indexer (the model's `indexer_compress_ratio`).
pub const CR: usize = 4;

/// Lower clamp of the feedback scale: predictions are never shrunk below a quarter.
pub const SCALE_MIN: f64 = 0.25;
/// Upper clamp of the feedback scale: predictions are never grown beyond four times.
pub const SCALE_MAX: f64 = 4.0;

/// Lower clamp of [`Pacer`]'s scale. [`LayerModel::QWEN4_GB10`] is a measurement of the GPU it runs on, so a scale below 1
/// comes from short or noisy pieces, and it makes the next pieces too large: at 0.86 a first piece of 16384 rows took
/// 710 ms on a budget of 500. The cost of the clamp is pieces up to 3 % smaller where the model is slightly high.
pub const PACER_SCALE_MIN: f64 = 1.0;

/// Default weight of one observation in the feedback scale, as an exponent: the scale moves by
/// `(measured / predicted) ^ alpha` per observation, so 0.5 closes half the gap (in log terms) each time.
pub const DEFAULT_SMOOTHING: f64 = 0.5;

/// What a layer computes. The two kinds have different cost shapes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    /// Gated delta net (linear attention): cost proportional to rows, flat in position.
    Gdn,
    /// Sparse attention over compressed blocks: cost also grows with the position of the rows.
    Qsa,
}

/// The kind of every layer of the model, in execution order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    kinds: Vec<LayerKind>,
}

impl Layout {
    /// A layout from an explicit list of layer kinds.
    pub fn new(kinds: Vec<LayerKind>) -> Self {
        Layout { kinds }
    }

    /// `layers` layers in which every `interval`-th layer (the `interval`-th, `2 * interval`-th, ...) is QSA
    /// and the rest are GDN.
    ///
    /// # Panics
    /// If `interval` is zero.
    pub fn periodic(layers: usize, interval: usize) -> Self {
        assert!(interval > 0, "interval must be positive");
        Layout { kinds: (0..layers).map(|i| if (i + 1).is_multiple_of(interval) { LayerKind::Qsa } else { LayerKind::Gdn }).collect() }
    }

    /// Qwen4: 40 layers, three GDN layers then one QSA layer, repeated: layers 3, 7, ..., 39 are QSA, so 30 GDN
    /// and 10 QSA. The values are `LAYERS` in `kernels/shapes.def` and `full_attention_interval` 4, which
    /// `TextConfig::check_engine_shapes` (crates/model/src/config.rs) enforces on every checkpoint.
    pub fn qwen4() -> Self {
        Self::periodic(40, 4)
    }

    /// Number of layers.
    pub fn len(&self) -> usize {
        self.kinds.len()
    }

    /// Whether there are no layers.
    pub fn is_empty(&self) -> bool {
        self.kinds.is_empty()
    }

    /// Kind of layer `i`.
    ///
    /// # Panics
    /// If `i` is out of range.
    pub fn kind(&self, i: usize) -> LayerKind {
        self.kinds[i]
    }

    /// Number of layers of `kind`.
    pub fn count(&self, kind: LayerKind) -> usize {
        self.kinds.iter().filter(|&&k| k == kind).count()
    }
}

/// Per-row cost coefficients, in milliseconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CostModel {
    /// A GDN layer's time per row.
    pub a_gdn: f64,
    /// A QSA layer's position-independent time per row (projections, MoE, the in-pass part).
    pub a_qsa: f64,
    /// A QSA layer's time per row per compressed block scored: the position-dependent part.
    pub b_qsa: f64,
}

impl CostModel {
    /// Predicted time in milliseconds of one layer of `kind` over a pass of `rows` rows starting at `pos0`.
    /// Never negative.
    pub fn predict_layer_ms(&self, kind: LayerKind, rows: usize, pos0: usize) -> f64 {
        let r = rows as f64;
        let ms = match kind {
            LayerKind::Gdn => self.a_gdn * r,
            LayerKind::Qsa => self.a_qsa * r + self.b_qsa * r * (pos0 as f64 + r / 2.0) / CR as f64,
        };
        ms.max(0.0)
    }

    /// Predicted time of `count` layers starting at layer `first` (clamped to the layout's end).
    pub fn predict_layers_ms(&self, layout: &Layout, first: usize, count: usize, rows: usize, pos0: usize) -> f64 {
        let end = first.saturating_add(count).min(layout.len());
        (first..end).map(|i| self.predict_layer_ms(layout.kind(i), rows, pos0)).sum()
    }

    /// Predicted time of a whole pass (every layer).
    pub fn predict_pass_ms(&self, layout: &Layout, rows: usize, pos0: usize) -> f64 {
        self.predict_layers_ms(layout, 0, layout.len(), rows, pos0)
    }
}

/// One measured pass: all layers over `rows` rows starting at `pos0` took `pass_ms` milliseconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PassSample {
    pub rows: usize,
    pub pos0: usize,
    pub pass_ms: f64,
}

/// Why [`calibrate`] could not fit a model.
#[derive(Clone, Debug, PartialEq)]
pub enum CalibrationError {
    /// Fewer than two samples.
    TooFewSamples,
    /// A sample with zero rows or a time that is not a positive finite number.
    BadSample,
    /// The QSA-to-GDN ratio is not a positive finite number.
    BadRatio,
    /// The samples do not vary enough to separate the position-independent and position-dependent costs
    /// (for example, every sample has the same rows and the same position).
    Degenerate,
    /// The fitted position-independent cost is not positive.
    NonPositive,
    /// A per-layer sample names a layer that the layout does not have.
    BadLayer,
}

impl fmt::Display for CalibrationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            CalibrationError::TooFewSamples => "calibration needs at least two samples",
            CalibrationError::BadSample => "a sample has zero rows or a time that is not a positive finite number",
            CalibrationError::BadRatio => "the QSA-to-GDN ratio must be a positive finite number",
            CalibrationError::Degenerate => "the samples do not separate the fixed and the position-dependent cost",
            CalibrationError::NonPositive => "the fitted per-row cost is not positive",
            CalibrationError::BadLayer => "a sample names a layer that the layout does not have",
        };
        f.write_str(s)
    }
}

impl std::error::Error for CalibrationError {}

/// Fits a [`CostModel`] to measured whole-pass times by least squares.
///
/// A pass time is the sum over layers, so with `n_g` GDN layers, `n_q` QSA layers and `a_qsa = ratio * a_gdn`:
///
/// ```text
/// pass_ms = a_gdn * rows * (n_g + ratio * n_q) + b_qsa * n_q * rows * (pos0 + rows / 2) / CR
/// ```
///
/// This is linear in the two unknowns `a_gdn` and `b_qsa`; the fit solves their 2x2 normal equations. Whole-pass
/// times cannot tell the GDN and QSA per-row costs apart, so their ratio is an input: pass 1.0 to treat the
/// layer kinds alike, or a ratio measured from per-layer timings. If the unconstrained fit gives a negative
/// `b_qsa`, it is set to zero and `a_gdn` is refitted alone. A layout without QSA layers fits `a_gdn` only.
///
/// # Errors
/// See [`CalibrationError`].
pub fn calibrate(layout: &Layout, samples: &[PassSample], qsa_a_ratio: f64) -> Result<CostModel, CalibrationError> {
    if samples.len() < 2 {
        return Err(CalibrationError::TooFewSamples);
    }
    if !(qsa_a_ratio.is_finite() && qsa_a_ratio > 0.0) {
        return Err(CalibrationError::BadRatio);
    }
    let n_g = layout.count(LayerKind::Gdn) as f64;
    let n_q = layout.count(LayerKind::Qsa) as f64;
    let (mut suu, mut suv, mut svv, mut suy, mut svy) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for s in samples {
        if s.rows == 0 || !(s.pass_ms.is_finite() && s.pass_ms > 0.0) {
            return Err(CalibrationError::BadSample);
        }
        let r = s.rows as f64;
        let u = r * (n_g + qsa_a_ratio * n_q);
        let v = n_q * r * (s.pos0 as f64 + r / 2.0) / CR as f64;
        suu += u * u;
        suv += u * v;
        svv += v * v;
        suy += u * s.pass_ms;
        svy += v * s.pass_ms;
    }
    if suu <= 0.0 {
        return Err(CalibrationError::Degenerate);
    }
    let (a, b) = if svv <= 0.0 {
        (suy / suu, 0.0)
    } else {
        let det = suu * svv - suv * suv;
        if det <= 1e-12 * suu * svv {
            return Err(CalibrationError::Degenerate);
        }
        let a = (suy * svv - suv * svy) / det;
        let b = (suu * svy - suv * suy) / det;
        if b < 0.0 { (suy / suu, 0.0) } else { (a, b) }
    };
    if !(a.is_finite() && a > 0.0) {
        return Err(CalibrationError::NonPositive);
    }
    Ok(CostModel { a_gdn: a, a_qsa: a * qsa_a_ratio, b_qsa: b })
}

/// The open prefill pass a grant is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpenPass {
    /// Rows in the pass.
    pub rows: usize,
    /// Position of the pass's first row.
    pub pos0: usize,
    /// Index of the next layer to run; the pass has `layers - next_layer` layers left.
    pub next_layer: usize,
}

/// How much of the open pass to run this round.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grant {
    /// Layers to run, starting at the pass's next layer. Zero only when the pass has no layers left.
    pub layers: usize,
    /// Predicted time of the piece in milliseconds, with the feedback scale applied. Pass this to
    /// [`Quantum::observe`] with the piece's measured time.
    pub predicted_ms: f64,
    /// True when the piece is one layer that alone exceeds the budget. It is granted anyway so a long prompt
    /// always progresses; it is the only case in which `predicted_ms` can exceed the budget.
    pub forced: bool,
}

/// The calculator: a layer layout, a cost model and a feedback scale.
#[derive(Clone, Debug)]
pub struct Quantum {
    layout: Layout,
    model: CostModel,
    scale: f64,
    smoothing: f64,
}

impl Quantum {
    /// A calculator with feedback scale 1 and the default smoothing.
    pub fn new(layout: Layout, model: CostModel) -> Self {
        Quantum { layout, model, scale: 1.0, smoothing: DEFAULT_SMOOTHING }
    }

    /// Sets the weight of one observation (see [`DEFAULT_SMOOTHING`]); values are clamped to `(0, 1]`, where
    /// 1 trusts the latest observation fully.
    pub fn with_smoothing(mut self, alpha: f64) -> Self {
        self.smoothing = if alpha.is_nan() { DEFAULT_SMOOTHING } else { alpha.clamp(1e-3, 1.0) };
        self
    }

    /// The layer layout.
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// The cost model, before the feedback scale.
    pub fn model(&self) -> &CostModel {
        &self.model
    }

    /// The current feedback scale, always within `[SCALE_MIN, SCALE_MAX]`.
    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// How many layers of `pass` to run in a round whose prefill budget is `t_q_ms` milliseconds.
    ///
    /// Takes layers from `pass.next_layer` while the running sum of scaled predicted layer times stays within
    /// the budget. Properties: the layer count never decreases as the budget grows; it is at least one while
    /// the pass has layers left (a layer that alone exceeds the budget is granted, with
    /// [`Grant::forced`] set); it never exceeds the layers left. A budget that is NaN or not positive counts
    /// as zero.
    pub fn grant(&self, t_q_ms: f64, pass: OpenPass) -> Grant {
        let total = self.layout.len();
        if pass.next_layer >= total {
            return Grant { layers: 0, predicted_ms: 0.0, forced: false };
        }
        let budget = if t_q_ms.is_nan() { 0.0 } else { t_q_ms };
        let mut spent = 0.0f64;
        let mut layers = 0usize;
        for i in pass.next_layer..total {
            let c = self.scale * self.model.predict_layer_ms(self.layout.kind(i), pass.rows, pass.pos0);
            if layers > 0 && spent + c > budget {
                break;
            }
            spent += c;
            layers += 1;
        }
        Grant { layers, predicted_ms: spent, forced: layers == 1 && spent > budget }
    }

    /// Feeds back one finished piece: `predicted_ms` is the [`Grant::predicted_ms`] it was granted with and
    /// `measured_ms` the time it took. The scale moves toward the value that would have predicted the piece
    /// exactly, by the smoothing weight in log terms, and is clamped to `[SCALE_MIN, SCALE_MAX]`. Values that
    /// are not positive finite numbers are ignored.
    ///
    /// Feed each piece back before the next [`Quantum::grant`]. The correction is applied to the current scale, so
    /// several pieces granted at one scale and read later would each correct the same error, and the scale would
    /// overshoot. [`Pacer::observe`] takes the scale at the grant and has no such limit.
    pub fn observe(&mut self, predicted_ms: f64, measured_ms: f64) {
        if !(predicted_ms.is_finite() && predicted_ms > 0.0 && measured_ms.is_finite() && measured_ms > 0.0) {
            return;
        }
        let ratio = measured_ms / predicted_ms;
        self.scale = (self.scale * ratio.powf(self.smoothing)).clamp(SCALE_MIN, SCALE_MAX);
    }
}

/// Rows per prefill pass, the default pass cap of [`PlanConfig`].
pub const DEFAULT_PASS_ROWS: usize = 16384;

/// Default alignment of a row sub-chunk, in rows: a multiple of the compression ratio, so a chunk ends on a
/// compressed-block boundary.
pub const DEFAULT_ROW_ALIGN: usize = CR * 16;

/// Smallest relative spread of the row counts, `(max - min) / max`, at which a layer kind's fixed cost can be
/// told apart from its per-row cost. Below it the fixed cost is taken from [`AssumedFixed`].
const MIN_ROW_SPREAD: f64 = 0.25;

/// Per-layer cost coefficients, in milliseconds. See the module documentation for the formulas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerModel {
    /// A GDN layer's fixed cost per launch.
    pub gdn_fixed: f64,
    /// A GDN layer's time per row.
    pub gdn_row: f64,
    /// A QSA layer's fixed cost per launch: what each extra row chunk of a layer pays again.
    pub qsa_fixed: f64,
    /// A QSA layer's position-independent time per row.
    pub qsa_row: f64,
    /// A QSA layer's time per row per position scored: the position-dependent part.
    pub qsa_attn: f64,
}

impl LayerModel {
    /// Qwen4 on GB10 with FP8 KV, fitted by [`calibrate_layers`] from the per-layer GPU times of a cold 262,144-token
    /// and a cold 524,032-token prefill (1920 layers, passes of 16384 rows). Every QSA sample has the same row count,
    /// so the QSA fixed cost is assumed (5 ms), not measured; the GDN fit put its fixed cost at zero. Mean relative
    /// error 2.9 % (GDN) and 3.0 % (QSA). A starting point: [`Pacer`] scales it by measured over predicted time.
    pub const QWEN4_GB10: LayerModel = LayerModel { gdn_fixed: 0.0, gdn_row: 2.786141e-3, qsa_fixed: 5.0, qsa_row: 3.566296e-3, qsa_attn: 4.8016e-8 };

    /// Muse Glimmer 1.5 (NVFP4, BF16 cache) on GB10, for passes of 2048 rows. A window layer has the place of a GDN layer and a global layer that of a
    /// QSA layer: its attention grows with the position. In milliseconds for 2048 rows:
    ///
    /// * A window layer takes 19.6. Of these, 16.9 are its products, norms and keys (one traced prompt of 32,000 tokens) and 2.7 its attention (the kernel
    ///   timed alone).
    /// * A global layer takes the same 16.9 and its attention. For that stands a line above all known points, 12 and 1.0 for each 1000 positions. The kernel
    ///   alone took 1.5 at position 0 and 37.4 at 32,768. Above that nothing is measured by itself: a fit gives 261 at 261,000, and one whole prompt of that length
    ///   agrees with the sum within 4 %.
    ///
    /// So the prices are high near the start of a prompt, by up to 12 ms for a global layer. [`Pacer`] raises them when pieces take longer and never lowers them.
    pub const MUSE_GB10: LayerModel = LayerModel { gdn_fixed: 0.0, gdn_row: 9.5703e-3, qsa_fixed: 0.0, qsa_row: 1.41113e-2, qsa_attn: 4.8828e-7 };

    /// Every coefficient times `s`, so every prediction times `s`.
    pub fn scaled(&self, s: f64) -> LayerModel {
        LayerModel { gdn_fixed: self.gdn_fixed * s, gdn_row: self.gdn_row * s, qsa_fixed: self.qsa_fixed * s, qsa_row: self.qsa_row * s, qsa_attn: self.qsa_attn * s }
    }

    /// Predicted time in milliseconds of one layer of `kind` over a chunk of `rows` rows whose first row sits
    /// at position `pos0`. Zero for no rows, never negative.
    pub fn predict_ms(&self, kind: LayerKind, rows: usize, pos0: usize) -> f64 {
        if rows == 0 {
            return 0.0;
        }
        let r = rows as f64;
        let ms = match kind {
            LayerKind::Gdn => self.gdn_fixed + self.gdn_row * r,
            LayerKind::Qsa => self.qsa_fixed + self.qsa_row * r + self.qsa_attn * r * (pos0 as f64 + r / 2.0),
        };
        ms.max(0.0)
    }
}

/// One measured layer: layer `layer` over `rows` rows starting at `pos0` took `layer_ms` milliseconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerSample {
    pub pos0: usize,
    pub rows: usize,
    pub layer: usize,
    pub layer_ms: f64,
}

/// The fixed cost to use for a layer kind whose samples do not vary enough in rows to fit it, in milliseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AssumedFixed {
    pub gdn_ms: f64,
    pub qsa_ms: f64,
}

/// How well the model fits the samples of one layer kind.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FitStats {
    /// Samples of this kind.
    pub samples: usize,
    /// Mean of `|predicted - measured| / measured`.
    pub mean_rel_err: f64,
    /// Largest of `|predicted - measured| / measured`.
    pub worst_rel_err: f64,
    /// True when the fixed cost was fitted from the samples, false when it was taken from [`AssumedFixed`].
    pub fixed_fitted: bool,
}

/// The result of [`calibrate_layers`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerFit {
    pub model: LayerModel,
    pub gdn: FitStats,
    pub qsa: FitStats,
}

/// Weighted least squares over the feature columns `cols` of `x`: minimises the sum of
/// `((x . beta - t) * w)^2`. Columns are scaled to unit maximum first. Returns `None` when the normal equations
/// are singular.
fn weighted_lstsq(x: &[[f64; 3]], t: &[f64], w: &[f64], cols: &[usize]) -> Option<Vec<f64>> {
    let k = cols.len();
    let mut scale = vec![0.0f64; k];
    for (j, &c) in cols.iter().enumerate() {
        scale[j] = x.iter().fold(0.0f64, |m, row| m.max(row[c].abs()));
        if !(scale[j] > 0.0) {
            return None;
        }
    }
    let mut m = vec![vec![0.0f64; k + 1]; k];
    for ((row, &ti), &wi) in x.iter().zip(t).zip(w) {
        let f: Vec<f64> = cols.iter().enumerate().map(|(j, &c)| row[c] / scale[j] * wi).collect();
        let tt = ti * wi;
        for a in 0..k {
            for b in 0..k {
                m[a][b] += f[a] * f[b];
            }
            m[a][k] += f[a] * tt;
        }
    }
    let diag_max = (0..k).map(|a| m[a][a]).fold(0.0f64, f64::max);
    for col in 0..k {
        let piv = (col..k).max_by(|&p, &q| m[p][col].abs().total_cmp(&m[q][col].abs()))?;
        if m[piv][col].abs() <= 1e-12 * diag_max {
            return None;
        }
        m.swap(col, piv);
        for r in col + 1..k {
            let f = m[r][col] / m[col][col];
            for c in col..=k {
                let v = m[col][c];
                m[r][c] -= f * v;
            }
        }
    }
    let mut beta = vec![0.0f64; k];
    for r in (0..k).rev() {
        let mut s = m[r][k];
        for c in r + 1..k {
            s -= m[r][c] * beta[c];
        }
        beta[r] = s / m[r][r];
    }
    Some(beta.iter().zip(&scale).map(|(b, s)| b / s).collect())
}

/// Fits `[fixed, per_row, attn]` for one layer kind from `(rows, pos0, ms)` samples, minimising the relative
/// error. The fit tries the richest set of terms first and drops a term when the solution would be singular or
/// have a negative coefficient. `attn` is fitted only for QSA.
fn fit_kind(samples: &[(f64, f64, f64)], qsa: bool, assumed_fixed_ms: f64) -> Result<([f64; 3], FitStats), CalibrationError> {
    if samples.len() < 2 {
        return Err(CalibrationError::TooFewSamples);
    }
    if samples.iter().any(|&(r, _, ms)| !(r > 0.0 && ms.is_finite() && ms > 0.0)) {
        return Err(CalibrationError::BadSample);
    }
    let x: Vec<[f64; 3]> = samples.iter().map(|&(r, p, _)| [1.0, r, if qsa { r * (p + r / 2.0) } else { 0.0 }]).collect();
    let w: Vec<f64> = samples.iter().map(|&(_, _, ms)| 1.0 / ms).collect();
    let rmax = samples.iter().fold(0.0f64, |m, s| m.max(s.0));
    let rmin = samples.iter().fold(f64::INFINITY, |m, s| m.min(s.0));
    let identified = rmax - rmin >= MIN_ROW_SPREAD * rmax;
    let fixed = if identified { 0.0 } else { assumed_fixed_ms.max(0.0) };
    let t: Vec<f64> = samples.iter().map(|&(_, _, ms)| ms - fixed).collect();
    let candidates: Vec<Vec<usize>> = match (qsa, identified) {
        (true, true) => vec![vec![0, 1, 2], vec![1, 2], vec![0, 1], vec![1]],
        (true, false) => vec![vec![1, 2], vec![1]],
        (false, true) => vec![vec![0, 1], vec![1]],
        (false, false) => vec![vec![1]],
    };
    let mut solved_any = false;
    let mut coef = None;
    for cols in &candidates {
        let Some(beta) = weighted_lstsq(&x, &t, &w, cols) else { continue };
        solved_any = true;
        if beta.iter().all(|b| b.is_finite() && *b >= 0.0) && cols.iter().zip(&beta).any(|(&c, &b)| c == 1 && b > 0.0) {
            let mut full = [fixed, 0.0, 0.0];
            for (&c, &b) in cols.iter().zip(&beta) {
                full[c] = b;
            }
            coef = Some(full);
            break;
        }
    }
    let Some(coef) = coef else {
        return Err(if solved_any { CalibrationError::NonPositive } else { CalibrationError::Degenerate });
    };
    let (mut sum, mut worst) = (0.0f64, 0.0f64);
    for &(r, p, ms) in samples {
        let pred = coef[0] + coef[1] * r + if qsa { coef[2] * r * (p + r / 2.0) } else { 0.0 };
        let e = (pred - ms).abs() / ms;
        sum += e;
        worst = worst.max(e);
    }
    let stats = FitStats { samples: samples.len(), mean_rel_err: sum / samples.len() as f64, worst_rel_err: worst, fixed_fitted: identified };
    Ok((coef, stats))
}

/// Fits a [`LayerModel`] to per-layer times by least squares, separately for each layer kind of `layout`.
///
/// The fit minimises relative error, so the 47 ms layers count as much as the 400 ms layers. A kind's fixed
/// cost is fitted only when its samples span different row counts (smallest at most three quarters of the
/// largest); with one row count, the fixed and per-row costs cannot be told apart and the fixed cost is taken
/// from `assumed`, with the per-row costs fitted on top of it. A negative coefficient is replaced by zero and
/// the others are refitted. A kind that the layout does not have gets zero coefficients and empty statistics.
///
/// # Errors
/// See [`CalibrationError`]. A kind that the layout has needs at least two samples.
pub fn calibrate_layers(layout: &Layout, samples: &[LayerSample], assumed: AssumedFixed) -> Result<LayerFit, CalibrationError> {
    let (mut gdn, mut qsa) = (Vec::new(), Vec::new());
    for s in samples {
        if s.layer >= layout.len() {
            return Err(CalibrationError::BadLayer);
        }
        let t = (s.rows as f64, s.pos0 as f64, s.layer_ms);
        match layout.kind(s.layer) {
            LayerKind::Gdn => gdn.push(t),
            LayerKind::Qsa => qsa.push(t),
        }
    }
    let (g, gdn_stats) = if layout.count(LayerKind::Gdn) > 0 { fit_kind(&gdn, false, assumed.gdn_ms)? } else { ([0.0; 3], FitStats::default()) };
    let (q, qsa_stats) = if layout.count(LayerKind::Qsa) > 0 { fit_kind(&qsa, true, assumed.qsa_ms)? } else { ([0.0; 3], FitStats::default()) };
    let model = LayerModel { gdn_fixed: g[0], gdn_row: g[1], qsa_fixed: q[0], qsa_row: q[1], qsa_attn: q[2] };
    Ok(LayerFit { model, gdn: gdn_stats, qsa: qsa_stats })
}

/// Settings of the piece planner.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanConfig {
    /// The budget `T_q` of one piece, in milliseconds.
    pub t_q_ms: f64,
    /// Rows per pass.
    pub pass_rows: usize,
    /// A row sub-chunk that is not the last of its layer holds a multiple of this many rows.
    pub row_align: usize,
    /// How a QSA layer's row chunks are priced: what one chunk of the layer runs.
    pub cut: QsaCut,
    /// The wait for the n-gram table's rows, charged to the layer that reads them; None: no layer waits.
    pub table: Option<TableWait>,
}

/// The wait for rows of the n-gram table (PLE), which one GDN layer of each pass pays. Rows that the reader's cache
/// holds cost nothing and new ones a disk read. The planner cannot tell them apart, so it charges every row as new: an
/// upper bound, which the feedback scale does not multiply.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TableWait {
    /// The layer that waits: a GDN layer, which is never cut into row chunks.
    pub layer: usize,
    /// Milliseconds per row of the pass.
    pub ms_per_row: f64,
}

impl TableWait {
    /// Qwen4 on GB10: 360 ms for a 16384-row pass. That is more than new rows cost on a quiet NVMe disk: about 205 ms
    /// for text and 307 ms for random ids, whose rows repeat least. The rest leaves room for one rare delay of
    /// 230 ms, seen once, on new text in a full pass. In a pass of about 2000 to 13500 rows, and beside random ids, such a delay is
    /// not covered.
    pub const QWEN4_GB10_MS_PER_ROW: f64 = 0.022;

    /// The charge for `layers` of a pass of `rows` rows: zero when the layer that waits is not among them.
    fn ms(wait: Option<TableWait>, layers: &std::ops::Range<usize>, rows: usize) -> f64 {
        wait.filter(|w| layers.contains(&w.layer)).map_or(0.0, |w| w.ms_per_row * rows as f64)
    }
}

/// What one row chunk of a QSA layer runs, and therefore what it costs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QsaCut {
    /// Every part of the layer over the chunk's rows: `qsa_fixed + qsa_row * r + qsa_attn * r * (p + r / 2)`.
    RowChunks,
    /// Only the position-dependent selection (indexer scores and top-k) is cut into row chunks. The layer's
    /// first chunk also runs everything before the selection over all of the pass's rows (the input mixer, the
    /// in-projection, the QSA prep), and its last chunk everything after it (attention, the out-projection, the
    /// MLP mixer, the MoE). Both ends are charged the whole position-independent cost `qsa_row * rows`, an upper
    /// bound for either part; a middle chunk pays `qsa_fixed + qsa_attn * r * (p + r / 2)`.
    SelectGroups,
}

impl PlanConfig {
    /// The default pass size and chunk alignment with budget `t_q_ms`, row chunks priced as [`QsaCut::RowChunks`].
    pub fn new(t_q_ms: f64) -> Self {
        PlanConfig { t_q_ms, pass_rows: DEFAULT_PASS_ROWS, row_align: DEFAULT_ROW_ALIGN, cut: QsaCut::RowChunks, table: None }
    }
}

/// Predicted time of the chunk `start..end` of a QSA layer over a pass of `rows` rows at `pos0`.
fn qsa_chunk_ms(model: &LayerModel, cut: QsaCut, pos0: usize, rows: usize, start: usize, end: usize) -> f64 {
    match cut {
        QsaCut::RowChunks => model.predict_ms(LayerKind::Qsa, end - start, pos0 + start),
        QsaCut::SelectGroups => {
            if start == 0 && end >= rows {
                return model.predict_ms(LayerKind::Qsa, rows, pos0);
            }
            let r = (end - start) as f64;
            let flat = model.qsa_row * rows as f64;
            let ends = if start == 0 { flat } else { 0.0 } + if end >= rows { flat } else { 0.0 };
            (model.qsa_fixed + model.qsa_attn * r * ((pos0 + start) as f64 + r / 2.0) + ends).max(0.0)
        }
    }
}

/// Where a pass stands: the next piece starts at layer `next_layer`, row `next_row` of the pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassCursor {
    /// Rows in the pass.
    pub rows: usize,
    /// Position of the pass's first row.
    pub pos0: usize,
    /// Index of the next layer to run.
    pub next_layer: usize,
    /// Rows of layer `next_layer` that are already done: zero unless that layer is being cut into row chunks.
    pub next_row: usize,
}

impl PassCursor {
    /// The start of a pass of `rows` rows at `pos0`.
    pub fn new(rows: usize, pos0: usize) -> Self {
        PassCursor { rows, pos0, next_layer: 0, next_row: 0 }
    }

    /// Whether every layer of the pass is done.
    pub fn is_done(&self, layout: &Layout) -> bool {
        self.next_layer >= layout.len()
    }

    /// Moves past `piece`, which must be the piece [`next_piece`] returned for this cursor.
    pub fn advance(&mut self, piece: &Piece) {
        if piece.row_end >= self.rows {
            self.next_layer = piece.first_layer + piece.layers;
            self.next_row = 0;
        } else {
            self.next_row = piece.row_end;
        }
    }
}

/// One scheduled piece of a pass: `layers` layers from `first_layer`, over rows `row_start..row_end` of the
/// pass. A piece of more than one layer covers every row of the pass. A piece that covers fewer rows than the
/// pass is one chunk of one QSA layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Piece {
    pub first_layer: usize,
    pub layers: usize,
    pub row_start: usize,
    pub row_end: usize,
    /// Predicted time of the piece in milliseconds.
    pub predicted_ms: f64,
    /// The part of `predicted_ms` that is an upper bound and not scaled: the wait for table rows ([`TableWait`]).
    pub bound_ms: f64,
    /// True when `predicted_ms` exceeds the budget: a piece that cannot be made smaller (a GDN layer, or a
    /// QSA layer whose fixed cost alone exceeds the budget), granted anyway so the prompt progresses.
    pub forced: bool,
}

/// Builds the piece of the whole layers `layers` over a pass of `rows` rows at `pos0` and predicts its time.
fn make_piece(layout: &Layout, model: &LayerModel, cfg: &PlanConfig, pos0: usize, layers: std::ops::Range<usize>, rows: usize, budget: f64) -> Piece {
    let bound_ms = TableWait::ms(cfg.table, &layers, rows);
    let predicted_ms = layers.clone().map(|l| model.predict_ms(layout.kind(l), rows, pos0)).sum::<f64>() + bound_ms;
    Piece { first_layer: layers.start, layers: layers.len(), row_start: 0, row_end: rows, predicted_ms, bound_ms, forced: predicted_ms > budget }
}

/// The end row of the next chunk of a QSA layer that starts at row `start` of a pass of `rows` rows at `pos0`:
/// the largest chunk whose predicted time fits `budget`, rounded down to a multiple of `align` unless it is the
/// last chunk. `None` when not even `align` rows fit.
fn chunk_end(model: &LayerModel, cut: QsaCut, budget: f64, align: usize, pos0: usize, rows: usize, start: usize) -> Option<usize> {
    let remaining = rows - start;
    let fits = |r: usize| r == 0 || qsa_chunk_ms(model, cut, pos0, rows, start, start + r) <= budget;
    let (mut lo, mut hi) = (0usize, remaining);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let take = if lo == remaining { remaining } else { lo / align * align };
    if take == 0 { None } else { Some(start + take) }
}

/// The next piece of the pass at `cur`, or `None` when the pass is done.
///
/// If the next layer is QSA and its whole layer over the pass's rows exceeds the budget, the piece is the next
/// row chunk of that layer: the largest chunk that fits, so a layer is cut into the fewest chunks (a chunk
/// deeper into the pass costs more per row, so later chunks hold fewer rows). The chunks of a layer are
/// returned in row order and cover the pass's rows once before the next layer starts. If not even
/// `row_align` rows fit, the layer is returned whole and forced. Otherwise the piece is the longest run of whole
/// layers, starting at the next layer, whose predicted time fits the budget; a GDN layer that alone exceeds the
/// budget is returned alone and forced. A budget that is NaN counts as zero.
pub fn next_piece(layout: &Layout, model: &LayerModel, cfg: &PlanConfig, cur: PassCursor) -> Option<Piece> {
    let n = layout.len();
    if cur.next_layer >= n || cur.rows == 0 || cur.next_row >= cur.rows {
        return None;
    }
    let budget = if cfg.t_q_ms.is_nan() { 0.0 } else { cfg.t_q_ms };
    let align = cfg.row_align.max(1);
    let i = cur.next_layer;
    let kind = layout.kind(i);
    if kind == LayerKind::Qsa && (cur.next_row > 0 || model.predict_ms(kind, cur.rows, cur.pos0) > budget) {
        let start = cur.next_row;
        let end = match chunk_end(model, cfg.cut, budget, align, cur.pos0, cur.rows, start) {
            Some(e) => e,
            // Nothing smaller fits: the whole layer if it has not been cut yet, else the smallest chunk.
            None if start == 0 => cur.rows,
            None => (start + align).min(cur.rows),
        };
        let predicted_ms = qsa_chunk_ms(model, cfg.cut, cur.pos0, cur.rows, start, end);
        return Some(Piece { first_layer: i, layers: 1, row_start: start, row_end: end, predicted_ms, bound_ms: 0.0, forced: predicted_ms > budget });
    }
    let (mut spent, mut count) = (0.0f64, 0usize);
    for l in i..n {
        let c = model.predict_ms(layout.kind(l), cur.rows, cur.pos0) + TableWait::ms(cfg.table, &(l..l + 1), cur.rows);
        if count > 0 && spent + c > budget {
            break;
        }
        spent += c;
        count += 1;
    }
    Some(make_piece(layout, model, cfg, cur.pos0, i..i + count, cur.rows, budget))
}

/// A piece with the pass it belongs to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlannedPiece {
    /// Index into [`Plan::passes`].
    pub pass: usize,
    pub piece: Piece,
}

/// Every piece of a prompt's prefill, in execution order.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    /// The budget the plan was made for, in milliseconds.
    pub t_q_ms: f64,
    /// Layers per pass.
    pub layers: usize,
    /// The passes as `(pos0, rows)`.
    pub passes: Vec<(usize, usize)>,
    pub pieces: Vec<PlannedPiece>,
}

/// Plans the prefill of a prompt of `prompt_len` rows: passes of `cfg.pass_rows` rows from position 0, each cut
/// into pieces by [`next_piece`].
pub fn plan_prompt(layout: &Layout, model: &LayerModel, prompt_len: usize, cfg: &PlanConfig) -> Plan {
    let pass_rows = cfg.pass_rows.max(1);
    let mut passes = Vec::new();
    let mut pos0 = 0;
    while pos0 < prompt_len {
        let rows = pass_rows.min(prompt_len - pos0);
        passes.push((pos0, rows));
        pos0 += rows;
    }
    let mut pieces = Vec::new();
    for (k, &(pos0, rows)) in passes.iter().enumerate() {
        let mut cur = PassCursor::new(rows, pos0);
        while let Some(piece) = next_piece(layout, model, cfg, cur) {
            cur.advance(&piece);
            pieces.push(PlannedPiece { pass: k, piece });
        }
    }
    Plan { t_q_ms: cfg.t_q_ms, layers: layout.len(), passes, pieces }
}

/// Totals of a [`Plan`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanSummary {
    pub t_q_ms: f64,
    pub passes: usize,
    pub pieces: usize,
    /// The largest predicted piece time in milliseconds.
    pub worst_ms: f64,
    /// `worst_ms / t_q_ms`.
    pub worst_over_budget: f64,
    /// Pieces that exceed the budget and could not be made smaller.
    pub forced: usize,
    /// Pieces that are a row chunk of a QSA layer.
    pub qsa_chunks: usize,
    /// QSA layers that were cut into row chunks.
    pub split_layers: usize,
    /// The extra fixed cost of the cuts: one `qsa_fixed` per chunk beyond the first of each cut layer.
    pub extra_fixed_ms: f64,
    /// The predicted time of the whole prefill, cuts included.
    pub total_ms: f64,
    /// `100 * extra_fixed_ms / total_ms`.
    pub overhead_pct: f64,
}

impl PlanSummary {
    /// Whether the worst predicted piece fits the budget.
    pub fn within_budget(&self) -> bool {
        self.worst_ms <= self.t_q_ms + 1e-9
    }
}

impl Plan {
    /// Checks the ordering rules of the plan. Within a pass the pieces run in layer order. A piece of several
    /// layers covers every row of the pass and starts at the next layer. A chunk of one layer starts at the
    /// row where the layer's previous chunk ended, only QSA layers are chunked, and the chunks of a layer
    /// cover the pass's rows exactly once before the next layer starts. Every pass ends after its last layer
    /// and the passes run in order.
    ///
    /// # Errors
    /// A description of the first violation.
    pub fn validate(&self, layout: &Layout) -> Result<(), String> {
        let n = layout.len();
        let (mut pass, mut layer, mut row) = (0usize, 0usize, 0usize);
        for (idx, pp) in self.pieces.iter().enumerate() {
            let p = &pp.piece;
            if pp.pass != pass || pass >= self.passes.len() {
                return Err(format!("piece {idx}: pass {} where pass {pass} is open", pp.pass));
            }
            let rows = self.passes[pass].1;
            if p.first_layer != layer || p.layers == 0 {
                return Err(format!("piece {idx}: layers {}+{} where layer {layer} is next", p.first_layer, p.layers));
            }
            if p.layers > 1 {
                if row != 0 || p.row_start != 0 || p.row_end != rows {
                    return Err(format!("piece {idx}: {} layers over rows {}..{} of {rows}", p.layers, p.row_start, p.row_end));
                }
                layer += p.layers;
            } else {
                if p.row_start != row || p.row_end <= p.row_start || p.row_end > rows {
                    return Err(format!("piece {idx}: rows {}..{} where row {row} of {rows} is next", p.row_start, p.row_end));
                }
                if p.row_end < rows && layer < n && layout.kind(layer) != LayerKind::Qsa {
                    return Err(format!("piece {idx}: layer {layer} is not QSA but is cut into rows"));
                }
                if p.row_end == rows {
                    layer += 1;
                    row = 0;
                } else {
                    row = p.row_end;
                }
            }
            if layer > n {
                return Err(format!("piece {idx}: runs past layer {n}"));
            }
            if layer == n {
                pass += 1;
                layer = 0;
                row = 0;
            }
        }
        if pass != self.passes.len() {
            return Err(format!("the plan ends in pass {pass} of {}", self.passes.len()));
        }
        Ok(())
    }

    /// Totals of the plan. `model` supplies the fixed cost that each extra chunk pays.
    pub fn summary(&self, model: &LayerModel) -> PlanSummary {
        let (mut worst, mut total) = (0.0f64, 0.0f64);
        let (mut forced, mut chunks, mut split) = (0usize, 0usize, 0usize);
        for pp in &self.pieces {
            let p = &pp.piece;
            worst = worst.max(p.predicted_ms);
            total += p.predicted_ms;
            forced += p.forced as usize;
            if p.row_end - p.row_start < self.passes[pp.pass].1 {
                chunks += 1;
                if p.row_start == 0 {
                    split += 1;
                }
            }
        }
        let extra = (chunks - split) as f64 * model.qsa_fixed;
        PlanSummary {
            t_q_ms: self.t_q_ms,
            passes: self.passes.len(),
            pieces: self.pieces.len(),
            worst_ms: worst,
            worst_over_budget: if self.t_q_ms > 0.0 { worst / self.t_q_ms } else { f64::INFINITY },
            forced,
            qsa_chunks: chunks,
            split_layers: split,
            extra_fixed_ms: extra,
            total_ms: total,
            overhead_pct: if total > 0.0 { 100.0 * extra / total } else { 0.0 },
        }
    }
}

/// The worker's side of the planner: [`next_piece`] with a feedback scale on the model, and the counts of what
/// it granted. Predictions are made with the model times the scale; [`Pacer::observe`] moves the scale toward the one
/// a finished piece shows, however many pieces were granted before its time was read.
#[derive(Clone, Debug)]
pub struct Pacer {
    layout: Layout,
    model: LayerModel,
    cfg: PlanConfig,
    scale: f64,
    smoothing: f64,
    stats: PacerStats,
}

/// What a [`Pacer`] granted since it was made or since [`Pacer::take_stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PacerStats {
    /// Pieces granted.
    pub pieces: usize,
    /// Pieces that are a row chunk of a QSA layer (fewer rows than the pass).
    pub qsa_chunks: usize,
    /// Pieces whose prediction exceeded the budget.
    pub forced: usize,
    /// The largest predicted piece, in milliseconds (scaled).
    pub worst_predicted_ms: f64,
    /// Measured piece times fed back, and the largest of them in milliseconds.
    pub observed: usize,
    pub worst_measured_ms: f64,
}

impl Pacer {
    /// A pacer with feedback scale 1 and the default smoothing.
    pub fn new(layout: Layout, model: LayerModel, cfg: PlanConfig) -> Self {
        Pacer { layout, model, cfg, scale: 1.0, smoothing: DEFAULT_SMOOTHING, stats: PacerStats::default() }
    }

    /// The layer layout.
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// The plan settings.
    pub fn config(&self) -> &PlanConfig {
        &self.cfg
    }

    /// The current feedback scale, always within `[PACER_SCALE_MIN, SCALE_MAX]`.
    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// The next piece of the pass at `cur` under the scaled model (see [`next_piece`]), counted in the stats.
    pub fn next(&mut self, cur: PassCursor) -> Option<Piece> {
        let p = next_piece(&self.layout, &self.model.scaled(self.scale), &self.cfg, cur)?;
        self.stats.pieces += 1;
        self.stats.qsa_chunks += (p.row_end - p.row_start < cur.rows) as usize;
        self.stats.forced += p.forced as usize;
        self.stats.worst_predicted_ms = self.stats.worst_predicted_ms.max(p.predicted_ms);
        Some(p)
    }

    /// Feeds back one finished piece: the [`Piece::predicted_ms`] it was granted with, the [`Pacer::scale`] at that
    /// grant, and its measured time. The piece shows the scale that would have predicted it exactly, `scale_at_grant *
    /// measured_ms / predicted_ms`, and the scale moves toward that by the smoothing weight in log terms. The scale at
    /// the grant matters when other pieces were read in between: measured against the current scale, each of several
    /// late readings would correct the same error again and the scale would overshoot. The weight is the piece's share
    /// of the budget times the smoothing weight: a prompt's short tail piece is mostly fixed cost, so a few
    /// milliseconds there are a large ratio that says little about the next full piece. Values that are not positive
    /// finite numbers are ignored.
    pub fn observe(&mut self, predicted_ms: f64, scale_at_grant: f64, measured_ms: f64) {
        self.observe_bounded(predicted_ms, 0.0, scale_at_grant, measured_ms);
    }

    /// [`Pacer::observe`] for a piece whose prediction holds an upper bound, [`Piece::bound_ms`]. How much of the bound
    /// was really spent is not known, so the time shows a range of scales: from the one with all of it spent to the
    /// one with none. A scale inside the range stays; one outside moves toward the nearer end. So table rows that were
    /// known do not lower a correct scale, and the bound is not learned a second time.
    pub fn observe_bounded(&mut self, predicted_ms: f64, bound_ms: f64, scale_at_grant: f64, measured_ms: f64) {
        let model_ms = (predicted_ms - bound_ms) / scale_at_grant;
        if ![predicted_ms, scale_at_grant, measured_ms, model_ms].iter().all(|v| v.is_finite() && *v > 0.0) || bound_ms < 0.0 {
            return;
        }
        let shown = self.scale.clamp((measured_ms - bound_ms) / model_ms, measured_ms / model_ms);
        let weight = self.smoothing * (predicted_ms / self.cfg.t_q_ms).min(1.0);
        self.scale = (self.scale * (shown / self.scale).powf(weight)).clamp(PACER_SCALE_MIN, SCALE_MAX);
        self.stats.observed += 1;
        self.stats.worst_measured_ms = self.stats.worst_measured_ms.max(measured_ms);
    }

    /// Counts one finished piece's measured time in the stats without moving the scale: for a piece whose
    /// prediction is a bound, not an estimate (the first and last chunk of a cut QSA layer under
    /// [`QsaCut::SelectGroups`]), which would pull the scale down.
    pub fn record(&mut self, measured_ms: f64) {
        if measured_ms.is_finite() && measured_ms > 0.0 {
            self.stats.observed += 1;
            self.stats.worst_measured_ms = self.stats.worst_measured_ms.max(measured_ms);
        }
    }

    /// The stats so far, reset to zero.
    pub fn take_stats(&mut self) -> PacerStats {
        std::mem::take(&mut self.stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Muse as the server plans it: a layer is never cut, because no chunk is smaller than a pass.
    fn muse(rows: usize, pos0: usize) -> Vec<Piece> {
        let (layout, cfg) = (Layout::periodic(52, 4), PlanConfig { t_q_ms: 500.0, pass_rows: 2048, row_align: 2048, cut: QsaCut::SelectGroups, table: None });
        let mut cur = PassCursor::new(rows, pos0);
        std::iter::from_fn(|| next_piece(&layout, &LayerModel::MUSE_GB10, &cfg, cur).inspect(|p| cur.advance(p))).collect()
    }

    /// Every pass of a prompt of 262,144 tokens: whole layers, each of them once and in order, and no piece above the budget.
    #[test]
    fn muse_pieces_hold_whole_layers_and_fit_the_budget() {
        let (mut worst, mut most) = (0.0f64, 0);
        for pos0 in (0..=260_096).step_by(2048) {
            for rows in [2048, 1000, 64] {
                let (pieces, mut next) = (muse(rows, pos0), 0);
                for p in &pieces {
                    assert_eq!((p.first_layer, p.row_start, p.row_end, p.forced), (next, 0, rows, false), "{rows} rows at {pos0}");
                    assert!(p.layers > 0 && p.predicted_ms <= 500.0, "{rows} rows at {pos0}: {p:?}");
                    next += p.layers;
                    worst = worst.max(p.predicted_ms);
                }
                assert_eq!(next, 52, "{rows} rows at {pos0}");
                most = most.max(pieces.len());
            }
        }
        println!("Muse: the largest piece {worst:.1} ms, at most {most} pieces a pass; a prompt of 32,000 tokens has {}", (0..32_000).step_by(2048).map(|p| muse(2048.min(32_000 - p), p).len()).sum::<usize>());
        assert!(worst > 400.0);
    }

    /// The control: sessions at 0 and at 260,000 share a pass. Planned at the first one's position, a piece takes more than a second.
    #[test]
    fn muse_plans_a_shared_pass_at_its_furthest_position() {
        let (layout, m) = (Layout::periodic(52, 4), LayerModel::MUSE_GB10);
        let worst = |planned_at: usize| {
            let cost = |p: &Piece| (p.first_layer..p.first_layer + p.layers).map(|l| m.predict_ms(layout.kind(l), 2048, 260_000)).sum::<f64>();
            muse(2048, planned_at).iter().map(cost).fold(0.0, f64::max)
        };
        println!("Muse, a shared pass: {:.0} ms planned at 260,000 and {:.0} ms planned at 0", worst(260_000), worst(0));
        assert!(worst(260_000) <= 500.0 && worst(0) > 1000.0);
    }

    /// Rows per prefill pass (the pass cap).
    const PASS_ROWS: usize = 16384;

    /// The prompt lengths of the synthetic runs.
    const PROMPTS: [usize; 3] = [65535, 131071, 258047];

    /// The model the synthetic pass times are drawn from (round numbers, not a measurement).
    const TRUE_MODEL: CostModel = CostModel { a_gdn: 0.003, a_qsa: 0.003, b_qsa: 2e-7 };

    /// Synthetic per-pass times, shaped like a measurement: two cold runs of each prompt in `PROMPTS`, every
    /// pass but the last (no later pass closes it), each time `TRUE_MODEL`'s prediction times a fixed
    /// wobble of at most 1.5 % that differs per run and per pass. Rows: (prompt_len, sample).
    fn fixture() -> Vec<(usize, PassSample)> {
        let layout = Layout::qwen4();
        let mut out = Vec::new();
        for &len in &PROMPTS {
            for run in 0..2usize {
                let full = passes(len);
                for (k, &(pos0, rows)) in full[..full.len() - 1].iter().enumerate() {
                    let wobble = 1.0 + 0.015 * (((k * 7 + run * 3 + len % 5) % 11) as f64 / 5.0 - 1.0);
                    let pass_ms = TRUE_MODEL.predict_pass_ms(&layout, rows, pos0) * wobble;
                    out.push((len, PassSample { pos0, rows, pass_ms }));
                }
            }
        }
        out
    }

    fn fixture_samples() -> Vec<PassSample> {
        fixture().into_iter().map(|(_, s)| s).collect()
    }

    /// The passes of a prompt of `len` rows: (pos0, rows), `PASS_ROWS` rows each and a shorter last pass.
    fn passes(len: usize) -> Vec<(usize, usize)> {
        (0..len).step_by(PASS_ROWS).map(|pos0| (pos0, PASS_ROWS.min(len - pos0))).collect()
    }

    /// Runs one pass to its end with budget `t_q` and returns its grants.
    fn run_pass(q: &Quantum, t_q: f64, rows: usize, pos0: usize) -> Vec<Grant> {
        let mut grants = Vec::new();
        let mut next_layer = 0;
        while next_layer < q.layout().len() {
            let g = q.grant(t_q, OpenPass { rows, pos0, next_layer });
            assert!(g.layers >= 1 && g.layers <= q.layout().len() - next_layer, "grant {g:?} at layer {next_layer}");
            next_layer += g.layers;
            grants.push(g);
        }
        grants
    }

    fn calibrated() -> Quantum {
        let layout = Layout::qwen4();
        let model = calibrate(&layout, &fixture_samples(), 1.0).unwrap();
        Quantum::new(layout, model)
    }

    fn close(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * a.abs().max(b.abs())
    }

    #[test]
    fn qwen4_layout_is_thirty_gdn_and_ten_qsa() {
        let l = Layout::qwen4();
        assert_eq!(l.len(), 40);
        assert_eq!(l.count(LayerKind::Gdn), 30);
        assert_eq!(l.count(LayerKind::Qsa), 10);
        for i in 0..40 {
            let want = if i % 4 == 3 { LayerKind::Qsa } else { LayerKind::Gdn };
            assert_eq!(l.kind(i), want, "layer {i}");
        }
    }

    #[test]
    fn layer_cost_formula() {
        let m = CostModel { a_gdn: 0.001, a_qsa: 0.002, b_qsa: 1e-6 };
        // GDN: 0.001 * 1000, whatever the position.
        assert!(close(m.predict_layer_ms(LayerKind::Gdn, 1000, 0), 1.0, 1e-12));
        assert!(close(m.predict_layer_ms(LayerKind::Gdn, 1000, 900_000), 1.0, 1e-12));
        // QSA: 0.002 * 1000 + 1e-6 * 1000 * (400 + 500) / 4 = 2 + 0.225.
        assert!(close(m.predict_layer_ms(LayerKind::Qsa, 1000, 400), 2.225, 1e-12));
        assert!(m.predict_layer_ms(LayerKind::Qsa, 1000, 4000) > m.predict_layer_ms(LayerKind::Qsa, 1000, 400));
        // A pass is the sum of its layers: 30 GDN + 10 QSA.
        let l = Layout::qwen4();
        assert!(close(m.predict_pass_ms(&l, 1000, 400), 30.0 * 1.0 + 10.0 * 2.225, 1e-12));
        // A range clamps at the end of the layout.
        assert_eq!(m.predict_layers_ms(&l, 38, 10, 1000, 400), m.predict_layers_ms(&l, 38, 2, 1000, 400));
        // Coefficients that would give a negative time give zero instead.
        let neg = CostModel { a_gdn: -1.0, a_qsa: -1.0, b_qsa: -1.0 };
        assert_eq!(neg.predict_layer_ms(LayerKind::Qsa, 100, 100), 0.0);
    }

    #[test]
    fn calibration_recovers_exact_coefficients() {
        let layout = Layout::qwen4();
        let truth = CostModel { a_gdn: 0.003, a_qsa: 0.003, b_qsa: 2e-7 };
        let samples: Vec<PassSample> = [(4096, 0), (8192, 4096), (16384, 0), (16384, 65536), (12287, 245_760), (16384, 524_288)]
            .iter()
            .map(|&(rows, pos0)| PassSample { rows, pos0, pass_ms: truth.predict_pass_ms(&layout, rows, pos0) })
            .collect();
        let fit = calibrate(&layout, &samples, 1.0).unwrap();
        assert!(close(fit.a_gdn, truth.a_gdn, 1e-6), "{fit:?}");
        assert!(close(fit.a_qsa, truth.a_qsa, 1e-6), "{fit:?}");
        assert!(close(fit.b_qsa, truth.b_qsa, 1e-6), "{fit:?}");
        // A ratio other than 1 is carried into a_qsa.
        let fit2 = calibrate(&layout, &samples, 2.0).unwrap();
        assert!(close(fit2.a_qsa, 2.0 * fit2.a_gdn, 1e-12));
    }

    #[test]
    fn calibration_rejects_unusable_input() {
        let l = Layout::qwen4();
        let s = PassSample { rows: 16384, pos0: 0, pass_ms: 2000.0 };
        assert_eq!(calibrate(&l, &[s], 1.0), Err(CalibrationError::TooFewSamples));
        assert_eq!(calibrate(&l, &[s, s], 1.0), Err(CalibrationError::Degenerate));
        assert_eq!(calibrate(&l, &[s, PassSample { pos0: 16384, ..s }], 0.0), Err(CalibrationError::BadRatio));
        assert_eq!(calibrate(&l, &[s, PassSample { pass_ms: f64::NAN, ..s }], 1.0), Err(CalibrationError::BadSample));
        assert_eq!(calibrate(&l, &[s, PassSample { rows: 0, ..s }], 1.0), Err(CalibrationError::BadSample));
        // Times that fall as the position grows would need a negative b: it is zeroed and a is refitted.
        let falling = [s, PassSample { pos0: 65536, pass_ms: 1000.0, ..s }];
        let m = calibrate(&l, &falling, 1.0).unwrap();
        assert_eq!(m.b_qsa, 0.0);
        assert!(m.a_gdn > 0.0);
    }

    #[test]
    fn synthetic_passes_are_consistent() {
        let rows = fixture();
        assert_eq!(rows.len(), 50);
        for &(len, s) in &rows {
            assert!(PROMPTS.contains(&len));
            assert_eq!(s.rows, PASS_ROWS);
            assert_eq!(s.pos0 % PASS_ROWS, 0);
            // The last pass of a prompt is left out, so a recorded pass ends before the prompt does.
            assert!(s.pos0 + s.rows < len, "pass at {} of {len}", s.pos0);
        }
        // The same position costs about the same in every run: the cost depends on the position, not on
        // which prompt the pass belongs to.
        let mut by_pos: std::collections::BTreeMap<usize, Vec<f64>> = std::collections::BTreeMap::new();
        for (_, s) in &rows {
            by_pos.entry(s.pos0).or_default().push(s.pass_ms);
        }
        assert_eq!(by_pos.len(), 15);
        for (pos0, times) in &by_pos {
            let lo = times.iter().cloned().fold(f64::INFINITY, f64::min);
            let hi = times.iter().cloned().fold(0.0, f64::max);
            assert!(hi / lo < 1.04, "pos0 {pos0}: {lo} .. {hi}");
        }
    }

    #[test]
    fn calibrated_model_fits_the_synthetic_passes() {
        let q = calibrated();
        let (layout, model) = (q.layout(), q.model());
        assert!(model.a_gdn > 0.0 && model.b_qsa > 0.0, "{model:?}");
        let (mut sum, mut worst) = (0.0f64, 0.0f64);
        let samples = fixture_samples();
        for s in &samples {
            let err = (model.predict_pass_ms(layout, s.rows, s.pos0) - s.pass_ms).abs() / s.pass_ms;
            sum += err;
            worst = worst.max(err);
        }
        let mean = sum / samples.len() as f64;
        assert!(mean < 0.02, "mean relative error {mean}");
        assert!(worst < 0.06, "worst relative error {worst}");
    }

    #[test]
    fn grants_are_monotone_in_the_budget() {
        let q = calibrated();
        let n = q.layout().len();
        for &(rows, pos0) in &[(16384, 0), (16384, 114_688), (16384, 229_376), (12287, 245_760), (16384, 1_000_000), (256, 5000)] {
            for next_layer in [0, 1, 3, 4, 17, 38, 39] {
                let pass = OpenPass { rows, pos0, next_layer };
                let mut prev = 0;
                let mut t = 0.0;
                while t < 12_000.0 {
                    let g = q.grant(t, pass);
                    assert!(g.layers >= prev, "t_q {t}: {} layers after {prev} ({pass:?})", g.layers);
                    assert!(g.layers <= n - next_layer);
                    prev = g.layers;
                    t += 7.3;
                }
                // A budget past the whole pass grants every layer that is left.
                assert_eq!(q.grant(f64::INFINITY, pass).layers, n - next_layer);
            }
        }
    }

    #[test]
    fn a_grant_is_never_zero_while_layers_are_left() {
        let q = calibrated();
        let n = q.layout().len();
        for t in [0.0, -5.0, 1e-9, 0.5, f64::NAN, f64::NEG_INFINITY] {
            for next_layer in 0..n {
                for &(rows, pos0) in &[(16384, 0), (16384, 1_048_000), (1, 0), (0, 0)] {
                    let g = q.grant(t, OpenPass { rows, pos0, next_layer });
                    assert!(g.layers >= 1, "t_q {t}, layer {next_layer}, rows {rows}");
                    assert!(g.layers <= n - next_layer);
                }
            }
        }
        // With no layers left there is nothing to grant.
        let done = q.grant(1000.0, OpenPass { rows: 16384, pos0: 0, next_layer: n });
        assert_eq!(done.layers, 0);
        assert!(!done.forced);
    }

    #[test]
    fn grants_cover_every_layer_of_every_pass_exactly_once() {
        let q = calibrated();
        let n = q.layout().len();
        for &len in &[65535usize, 131_071, 258_047, 262_144, 1_048_576, 1_048_000] {
            let passes = passes(len);
            assert_eq!(passes.iter().map(|&(_, rows)| rows).sum::<usize>(), len);
            for &t_q in &[1.0, 50.0, 250.0, 1000.0, 3000.0, 1e9] {
                let mut granted = 0;
                let mut rounds = 0;
                for &(pos0, rows) in &passes {
                    let mut next_layer = 0;
                    while next_layer < n {
                        let g = q.grant(t_q, OpenPass { rows, pos0, next_layer });
                        next_layer += g.layers;
                        granted += g.layers;
                        rounds += 1;
                    }
                    // The pass ends exactly at its last layer: no layer is granted twice or skipped.
                    assert_eq!(next_layer, n, "len {len}, t_q {t_q}, pass at {pos0}");
                }
                assert_eq!(granted, passes.len() * n, "len {len}, t_q {t_q}");
                if t_q >= 1e9 {
                    assert_eq!(rounds, passes.len(), "one round per pass with an unbounded budget");
                }
            }
        }
    }

    #[test]
    fn replay_pieces_stay_within_the_budget() {
        let q = calibrated();
        let (layout, model) = (q.layout().clone(), *q.model());
        let n = layout.len();
        let mut exceptions_at_100 = 0;
        for &t_q in &[100.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0] {
            let mut exceptions = 0;
            for &len in &PROMPTS {
                for (pos0, rows) in passes(len) {
                    let mut next_layer = 0;
                    for g in run_pass(&q, t_q, rows, pos0) {
                        // Recompute the piece's predicted time from the model, independently of the grant.
                        let piece = model.predict_layers_ms(&layout, next_layer, g.layers, rows, pos0);
                        assert!(close(piece, g.predicted_ms, 1e-9), "{piece} vs {g:?}");
                        if piece > t_q + 1e-9 {
                            // The only exception: one layer that alone exceeds the budget.
                            assert!(g.forced && g.layers == 1, "t_q {t_q}, len {len}, pass {pos0}, layer {next_layer}: {g:?}");
                            assert!(model.predict_layer_ms(layout.kind(next_layer), rows, pos0) > t_q);
                            exceptions += 1;
                        } else {
                            assert!(!g.forced);
                        }
                        next_layer += g.layers;
                    }
                    assert_eq!(next_layer, n);
                }
            }
            if t_q == 100.0 {
                exceptions_at_100 = exceptions;
            }
            if t_q >= 8000.0 {
                // Larger than any whole pass: no exception, and every pass is one piece.
                assert_eq!(exceptions, 0);
            }
        }
        // A budget below the cost of a deep QSA layer does force single layers.
        assert!(exceptions_at_100 > 0);
    }

    #[test]
    fn the_same_budget_buys_fewer_layers_deeper_into_a_prompt() {
        let q = calibrated();
        for &t_q in &[300.0, 1000.0, 2000.0] {
            let mut prev = usize::MAX;
            for pos0 in [0usize, 65_536, 262_144, 524_288, 1_000_000] {
                let g = q.grant(t_q, OpenPass { rows: PASS_ROWS, pos0, next_layer: 0 });
                assert!(g.layers <= prev, "t_q {t_q}, pos0 {pos0}: {} after {prev}", g.layers);
                prev = g.layers;
            }
            // Far enough in, a QSA layer's attention cost dominates and the piece is much shorter than at the start.
            let first = q.grant(t_q, OpenPass { rows: PASS_ROWS, pos0: 0, next_layer: 0 }).layers;
            assert!(prev < first, "t_q {t_q}: {prev} layers at 1M, {first} at 0");
        }
    }

    #[test]
    fn feedback_converges_on_a_model_that_is_off_by_a_constant() {
        let mut q = calibrated();
        let pass = OpenPass { rows: PASS_ROWS, pos0: 100_000, next_layer: 0 };
        let truth = 1.5; // the real cost is 1.5 times the model's
        for _ in 0..30 {
            let g = q.grant(1000.0, pass);
            let unscaled = q.model().predict_layers_ms(q.layout(), 0, g.layers, pass.rows, pass.pos0);
            q.observe(g.predicted_ms, truth * unscaled);
        }
        assert!((q.scale() - truth).abs() < 1e-3, "scale {}", q.scale());
        // The grant now predicts the measured time, so its measured time fits the budget.
        let g = q.grant(1000.0, pass);
        let unscaled = q.model().predict_layers_ms(q.layout(), 0, g.layers, pass.rows, pass.pos0);
        assert!(truth * unscaled <= 1000.0 * 1.001);
        // A model that runs slower than predicted grants no more layers than before the correction.
        let fresh = calibrated().grant(1000.0, pass);
        assert!(g.layers <= fresh.layers);
    }

    #[test]
    fn feedback_scale_is_clamped_and_ignores_bad_input() {
        let mut q = calibrated();
        for _ in 0..50 {
            q.observe(1.0, 1000.0);
        }
        assert_eq!(q.scale(), SCALE_MAX);
        for _ in 0..100 {
            q.observe(1000.0, 1.0);
        }
        assert_eq!(q.scale(), SCALE_MIN);
        let before = q.scale();
        for (p, m) in [(0.0, 5.0), (5.0, 0.0), (-1.0, 5.0), (5.0, -1.0), (f64::NAN, 5.0), (5.0, f64::INFINITY)] {
            q.observe(p, m);
            assert_eq!(q.scale(), before, "observe({p}, {m})");
        }
        // Full smoothing trusts the latest observation outright (within the clamp).
        let mut fast = calibrated().with_smoothing(1.0);
        fast.observe(100.0, 200.0);
        assert!(close(fast.scale(), 2.0, 1e-12));
    }

    #[test]
    fn a_larger_scale_never_grants_more_layers() {
        let layout = Layout::qwen4();
        let model = calibrate(&layout, &fixture_samples(), 1.0).unwrap();
        let pass = OpenPass { rows: PASS_ROWS, pos0: 50_000, next_layer: 0 };
        let mut prev = usize::MAX;
        for observed_ratio in [0.25, 0.5, 1.0, 2.0, 4.0] {
            let mut q = Quantum::new(layout.clone(), model).with_smoothing(1.0);
            q.observe(1.0, observed_ratio);
            assert!(close(q.scale(), observed_ratio, 1e-12));
            let g = q.grant(1000.0, pass);
            assert!(g.layers <= prev, "scale {observed_ratio}: {} after {prev}", g.layers);
            prev = g.layers;
        }
    }

    /// The per-layer model the synthetic layer times are drawn from (round numbers, not a measurement): a
    /// 16384-row QSA layer takes about 0.9 s at position 1M.
    const LAYER_TRUTH: LayerModel = LayerModel { gdn_fixed: 1.5, gdn_row: 0.0028, qsa_fixed: 4.0, qsa_row: 0.0035, qsa_attn: 5e-8 };

    /// Synthetic per-layer times of 16 passes at consecutive positions, with row counts that cycle through four
    /// values so the fixed cost is identifiable. With `wobble`, each time is multiplied by a deterministic
    /// factor within 1.5 % of one.
    fn layer_fixture(wobble: bool) -> Vec<LayerSample> {
        let layout = Layout::qwen4();
        let mut out = Vec::new();
        for k in 0..16usize {
            let (pos0, rows) = (k * PASS_ROWS, [16384, 8192, 12288, 4096][k % 4]);
            for layer in 0..layout.len() {
                let factor = if wobble { 1.0 + 0.015 * (((k * 7 + layer * 3) % 11) as f64 / 5.0 - 1.0) } else { 1.0 };
                out.push(LayerSample { pos0, rows, layer, layer_ms: LAYER_TRUTH.predict_ms(layout.kind(layer), rows, pos0) * factor });
            }
        }
        out
    }

    /// Every piece of `plan` ends at or below the budget unless it is forced.
    fn assert_pieces_within(plan: &Plan) {
        for pp in &plan.pieces {
            assert!(pp.piece.forced || pp.piece.predicted_ms <= plan.t_q_ms + 1e-9, "{pp:?}");
        }
    }

    #[test]
    fn layer_calibration_recovers_exact_coefficients() {
        let fit = calibrate_layers(&Layout::qwen4(), &layer_fixture(false), AssumedFixed::default()).unwrap();
        let (m, t) = (fit.model, LAYER_TRUTH);
        for (got, want) in [(m.gdn_fixed, t.gdn_fixed), (m.gdn_row, t.gdn_row), (m.qsa_fixed, t.qsa_fixed), (m.qsa_row, t.qsa_row), (m.qsa_attn, t.qsa_attn)] {
            assert!(close(got, want, 1e-3), "{m:?}");
        }
        assert_eq!((fit.gdn.samples, fit.qsa.samples), (480, 160));
        assert!(fit.gdn.fixed_fitted && fit.qsa.fixed_fitted);
        assert!(fit.gdn.worst_rel_err < 1e-6 && fit.qsa.worst_rel_err < 1e-6, "{fit:?}");
    }

    #[test]
    fn layer_calibration_tolerates_wobble() {
        let fit = calibrate_layers(&Layout::qwen4(), &layer_fixture(true), AssumedFixed::default()).unwrap();
        for stats in [fit.gdn, fit.qsa] {
            assert!(stats.mean_rel_err < 0.02, "{stats:?}");
            assert!(stats.worst_rel_err < 0.04, "{stats:?}");
        }
        // The fit predicts the true model well, including far past the fitted positions.
        for &(rows, pos0) in &[(16384, 0), (16384, 262_144), (8192, 100_000), (16384, 1_032_192)] {
            for kind in [LayerKind::Gdn, LayerKind::Qsa] {
                let (got, want) = (fit.model.predict_ms(kind, rows, pos0), LAYER_TRUTH.predict_ms(kind, rows, pos0));
                assert!(close(got, want, 0.06), "{kind:?} rows {rows} pos0 {pos0}: {got} vs {want}");
            }
        }
    }

    #[test]
    fn layer_calibration_takes_the_fixed_cost_when_rows_do_not_vary() {
        let samples: Vec<LayerSample> = layer_fixture(false).into_iter().filter(|s| s.rows == 16384).collect();
        let assumed = AssumedFixed { gdn_ms: 0.5, qsa_ms: 3.0 };
        let fit = calibrate_layers(&Layout::qwen4(), &samples, assumed).unwrap();
        assert!(!fit.gdn.fixed_fitted && !fit.qsa.fixed_fitted);
        assert_eq!((fit.model.gdn_fixed, fit.model.qsa_fixed), (0.5, 3.0));
        // The per-row costs absorb the difference, so full-pass layers are still predicted.
        for &pos0 in &[0usize, 65_536, 196_608] {
            for kind in [LayerKind::Gdn, LayerKind::Qsa] {
                assert!(close(fit.model.predict_ms(kind, 16384, pos0), LAYER_TRUTH.predict_ms(kind, 16384, pos0), 1e-5));
            }
        }
    }

    #[test]
    fn layer_calibration_rejects_unusable_input() {
        let l = Layout::qwen4();
        let ok = layer_fixture(false);
        assert_eq!(calibrate_layers(&l, &ok[..1], AssumedFixed::default()), Err(CalibrationError::TooFewSamples));
        // Only GDN layers sampled: the QSA kind has no samples.
        let gdn_only: Vec<LayerSample> = ok.iter().copied().filter(|s| l.kind(s.layer) == LayerKind::Gdn).collect();
        assert_eq!(calibrate_layers(&l, &gdn_only, AssumedFixed::default()), Err(CalibrationError::TooFewSamples));
        let mut bad = ok.clone();
        bad[0].layer = 40;
        assert_eq!(calibrate_layers(&l, &bad, AssumedFixed::default()), Err(CalibrationError::BadLayer));
        let mut bad = ok.clone();
        bad[0].layer_ms = f64::NAN;
        assert_eq!(calibrate_layers(&l, &bad, AssumedFixed::default()), Err(CalibrationError::BadSample));
    }

    #[test]
    fn layer_model_chunks_add_up_except_for_the_fixed_cost() {
        let m = LAYER_TRUTH;
        // Two chunks of a layer cost one extra fixed part over the whole layer: the attention term is additive.
        let whole = m.predict_ms(LayerKind::Qsa, 16384, 262_144);
        let split = m.predict_ms(LayerKind::Qsa, 10_000, 262_144) + m.predict_ms(LayerKind::Qsa, 6384, 272_144);
        assert!(close(split - whole, m.qsa_fixed, 1e-9), "{split} - {whole}");
        assert_eq!(m.predict_ms(LayerKind::Qsa, 0, 5), 0.0);
    }

    #[test]
    fn sub_chunks_cover_each_pass_exactly_once_in_layer_order() {
        let layout = Layout::qwen4();
        for &len in &[100_000usize, 262_144, 1_048_576] {
            for &t_q in &[100.0, 300.0, 1000.0] {
                let plan = plan_prompt(&layout, &LAYER_TRUTH, len, &PlanConfig::new(t_q));
                assert_eq!(plan.passes.iter().map(|p| p.1).sum::<usize>(), len);
                plan.validate(&layout).unwrap();
                // Independent check: rows covered per (pass, layer) and the order of (pass, first layer).
                let mut covered = std::collections::BTreeMap::new();
                let mut last = (0usize, 0usize);
                for pp in &plan.pieces {
                    assert!((pp.pass, pp.piece.first_layer) >= last, "{pp:?} after {last:?}");
                    last = (pp.pass, pp.piece.first_layer);
                    for l in pp.piece.first_layer..pp.piece.first_layer + pp.piece.layers {
                        *covered.entry((pp.pass, l)).or_insert(0usize) += pp.piece.row_end - pp.piece.row_start;
                    }
                }
                assert_eq!(covered.len(), plan.passes.len() * layout.len());
                for (&(pass, layer), &rows) in &covered {
                    assert_eq!(rows, plan.passes[pass].1, "len {len}, t_q {t_q}, pass {pass}, layer {layer}");
                }
                // Only QSA layers are cut.
                for pp in &plan.pieces {
                    if pp.piece.row_end - pp.piece.row_start < plan.passes[pp.pass].1 {
                        assert_eq!(pp.piece.layers, 1);
                        assert_eq!(layout.kind(pp.piece.first_layer), LayerKind::Qsa);
                    }
                }
            }
        }
    }

    #[test]
    fn validate_rejects_a_plan_out_of_order() {
        let layout = Layout::qwen4();
        let plan = plan_prompt(&layout, &LAYER_TRUTH, 1_048_576, &PlanConfig::new(300.0));
        assert!(plan.pieces.len() > 100);
        // Swapping two chunks of one layer breaks the row order.
        let at = plan.pieces.iter().position(|pp| pp.piece.row_start > 0 && pp.piece.row_start < pp.piece.row_end).unwrap();
        let mut bad = plan.clone();
        bad.pieces.swap(at - 1, at);
        assert!(bad.validate(&layout).is_err());
        // Dropping a chunk leaves rows uncovered.
        let mut bad = plan.clone();
        bad.pieces.remove(at);
        assert!(bad.validate(&layout).is_err());
        // A piece cut out of a GDN layer is refused.
        let mut bad = plan.clone();
        bad.pieces[0].piece.row_end = 100;
        assert!(bad.validate(&layout).is_err());
        // The pass ends only after its last layer.
        let mut bad = plan.clone();
        bad.pieces.pop();
        assert!(bad.validate(&layout).is_err());
    }

    #[test]
    fn worst_piece_fits_the_budget_at_one_million_tokens() {
        let layout = Layout::qwen4();
        let mut prev_chunks = usize::MAX;
        for &t_q in &[100.0, 200.0, 300.0, 500.0, 1000.0] {
            let plan = plan_prompt(&layout, &LAYER_TRUTH, 1_048_576, &PlanConfig::new(t_q));
            plan.validate(&layout).unwrap();
            let s = plan.summary(&LAYER_TRUTH);
            assert!(s.within_budget() && s.worst_over_budget <= 1.0 + 1e-9, "t_q {t_q}: {s:?}");
            assert_eq!(s.forced, 0, "t_q {t_q}");
            assert_pieces_within(&plan);
            // A whole 16384-row QSA layer in the last pass (position 1032192) takes about 0.91 s: a budget of
            // 500 ms or less cuts layers, and a budget of 1 s cuts none.
            if t_q <= 500.0 {
                assert!(s.split_layers > 0 && s.qsa_chunks > s.split_layers, "t_q {t_q}: {s:?}");
                assert!(s.overhead_pct > 0.0 && s.overhead_pct < 100.0, "{s:?}");
            } else {
                assert_eq!((s.qsa_chunks, s.overhead_pct), (0, 0.0), "{s:?}");
            }
            // A larger budget never needs more chunks.
            assert!(s.qsa_chunks <= prev_chunks, "t_q {t_q}: {} chunks after {prev_chunks}", s.qsa_chunks);
            prev_chunks = s.qsa_chunks;
        }
    }

    #[test]
    fn nothing_is_cut_when_whole_layers_fit() {
        let layout = Layout::qwen4();
        // The pass is short and early: a QSA layer costs about 61 ms, under the budget.
        let plan = plan_prompt(&layout, &LAYER_TRUTH, 16384, &PlanConfig::new(1000.0));
        let s = plan.summary(&LAYER_TRUTH);
        assert_eq!((s.qsa_chunks, s.split_layers, s.extra_fixed_ms, s.overhead_pct), (0, 0, 0.0, 0.0));
        assert!(s.within_budget());
        // Every layer fits one piece, so the pass is one or a few pieces of whole layers.
        assert!(plan.pieces.iter().all(|pp| pp.piece.row_start == 0 && pp.piece.row_end == 16384));
    }

    #[test]
    fn a_budget_below_the_fixed_cost_forces_whole_layers() {
        let layout = Layout::qwen4();
        // QSA fixed cost 4 ms exceeds the 3 ms budget: no chunk can fit, so the layer is forced whole.
        let plan = plan_prompt(&layout, &LAYER_TRUTH, 16384, &PlanConfig::new(3.0));
        plan.validate(&layout).unwrap();
        let s = plan.summary(&LAYER_TRUTH);
        assert_eq!(s.qsa_chunks, 0);
        assert_eq!(s.forced, 40, "every layer is its own forced piece");
        assert_eq!(s.pieces, 40);
        assert!(!s.within_budget());
    }

    #[test]
    fn overhead_matches_a_hand_computed_case() {
        // Four layers, the last one QSA. Dyadic coefficients keep every sum exact.
        let layout = Layout::periodic(4, 4);
        let model = LayerModel { gdn_fixed: 0.0, gdn_row: 0.0625, qsa_fixed: 2.0, qsa_row: 0.0625, qsa_attn: 0.0 };
        let cfg = PlanConfig { t_q_ms: 2.5, pass_rows: 16, row_align: 1, cut: QsaCut::RowChunks, table: None };
        let plan = plan_prompt(&layout, &model, 16, &cfg);
        plan.validate(&layout).unwrap();
        // Each GDN layer takes 1.0 ms and the whole QSA layer 2 + 1 = 3 ms, over the 2.5 ms budget.
        // Pieces: layers 0-1 (2.0), layer 2 (1.0: adding the QSA layer would pass 2.5), then the QSA layer in
        // two chunks of 8 rows (2 + 0.5 = 2.5 each).
        let shape: Vec<(usize, usize, usize, usize, f64)> =
            plan.pieces.iter().map(|pp| (pp.piece.first_layer, pp.piece.layers, pp.piece.row_start, pp.piece.row_end, pp.piece.predicted_ms)).collect();
        assert_eq!(shape, vec![(0, 2, 0, 16, 2.0), (2, 1, 0, 16, 1.0), (3, 1, 0, 8, 2.5), (3, 1, 8, 16, 2.5)]);
        let s = plan.summary(&model);
        assert_eq!((s.pieces, s.qsa_chunks, s.split_layers, s.forced), (4, 2, 1, 0));
        // The uncut pass takes 1 + 1 + 1 + 3 = 6 ms; the cut adds one fixed part of 2 ms: 8 ms in all.
        assert_eq!(s.extra_fixed_ms, 2.0);
        assert_eq!(s.total_ms, 8.0);
        assert_eq!(s.overhead_pct, 25.0);
        assert_eq!(s.worst_ms, 2.5);
        assert!(s.within_budget());
    }

    #[test]
    fn chunk_rows_round_down_to_the_alignment() {
        let layout = Layout::qwen4();
        let cfg = PlanConfig::new(300.0);
        let plan = plan_prompt(&layout, &LAYER_TRUTH, 1_048_576, &cfg);
        for pp in &plan.pieces {
            let p = &pp.piece;
            let rows = plan.passes[pp.pass].1;
            if p.row_end - p.row_start < rows && p.row_end < rows {
                assert_eq!((p.row_end - p.row_start) % cfg.row_align, 0, "{pp:?}");
            }
        }
    }

    /// The engine's cut: selection groups of 4096 rows (its SCORE_ROWS), on the Qwen4 GB10 model.
    fn select_cfg(t_q: f64) -> PlanConfig {
        PlanConfig { t_q_ms: t_q, pass_rows: PASS_ROWS, row_align: 4096, cut: QsaCut::SelectGroups, table: None }
    }

    #[test]
    fn select_group_plans_fit_the_budget_and_cover_every_row() {
        let layout = Layout::qwen4();
        let m = LayerModel::QWEN4_GB10;
        // At 1M a 200 ms budget is below the first group of a QSA layer (its flat part, about 58 ms, plus 4096 rows
        // of selection at position 1032192, about 203 ms), so 1M starts at 300 ms.
        for &(len, budgets) in &[(262_144usize, &[200.0, 300.0, 500.0, 1000.0][..]), (524_032, &[200.0, 300.0, 500.0, 1000.0][..]), (1_048_576, &[300.0, 500.0, 1000.0][..])] {
            let mut prev_pieces = usize::MAX;
            for &t_q in budgets {
                let plan = plan_prompt(&layout, &m, len, &select_cfg(t_q));
                plan.validate(&layout).unwrap();
                let s = plan.summary(&m);
                assert_eq!(s.forced, 0, "L {len} t_q {t_q}: {s:?}");
                assert!(s.within_budget(), "L {len} t_q {t_q}: {s:?}");
                for pp in &plan.pieces {
                    let p = &pp.piece;
                    let rows = plan.passes[pp.pass].1;
                    // Chunk boundaries sit on selection groups: every chunk starts at a multiple of 4096 rows.
                    assert_eq!(p.row_start % 4096, 0, "{pp:?}");
                    if p.row_end < rows {
                        assert_eq!(p.row_end % 4096, 0, "{pp:?}");
                    }
                    assert!(p.predicted_ms > 0.0, "{pp:?}");
                }
                assert!(s.pieces <= prev_pieces, "L {len}: {} pieces at t_q {t_q} after {prev_pieces}", s.pieces);
                prev_pieces = s.pieces;
            }
        }
    }

    #[test]
    fn select_groups_cut_at_512k_under_200_ms_and_not_under_500_ms() {
        let layout = Layout::qwen4();
        let m = LayerModel::QWEN4_GB10;
        let at = |t_q: f64| plan_prompt(&layout, &m, 524_032, &select_cfg(t_q)).summary(&m);
        let (s200, s500) = (at(200.0), at(500.0));
        assert!(s200.qsa_chunks > 0 && s200.split_layers > 0, "{s200:?}");
        assert_eq!(s500.qsa_chunks, 0, "{s500:?}");
        // At 500 ms no piece of the last pass holds two QSA layers: a whole QSA layer there is predicted near 460 ms.
        // (Early passes may: at position 0 nine layers with two QSA layers come to about 459 ms.)
        let plan = plan_prompt(&layout, &m, 524_032, &select_cfg(500.0));
        let last = plan.passes.len() - 1;
        for pp in plan.pieces.iter().filter(|pp| pp.pass == last) {
            let p = &pp.piece;
            let qsa = (p.first_layer..p.first_layer + p.layers).filter(|&l| layout.kind(l) == LayerKind::Qsa).count();
            assert!(qsa <= 1, "{pp:?}");
        }
        // 1M needs chunks even at 500 ms.
        let s1m = plan_prompt(&layout, &m, 1_048_576, &select_cfg(500.0)).summary(&m);
        assert!(s1m.qsa_chunks > 0, "{s1m:?}");
    }

    #[test]
    fn select_group_chunk_prices_charge_both_ends() {
        let m = LayerModel { gdn_fixed: 0.0, gdn_row: 1.0, qsa_fixed: 2.0, qsa_row: 1.0, qsa_attn: 0.5 };
        // A pass of 8 rows at position 0, cut at row 4: the first chunk pays the flat 8, the fixed 2 and
        // 0.5 x 4 x (0 + 2) = 4; the last pays 8 + 2 + 0.5 x 4 x (4 + 2) = 22; the whole layer 2 + 8 + 0.5 x 8 x 4 = 26.
        assert_eq!(qsa_chunk_ms(&m, QsaCut::SelectGroups, 0, 8, 0, 4), 14.0);
        assert_eq!(qsa_chunk_ms(&m, QsaCut::SelectGroups, 0, 8, 4, 8), 22.0);
        assert_eq!(qsa_chunk_ms(&m, QsaCut::SelectGroups, 0, 8, 0, 8), 26.0);
        // A middle chunk of a 12-row pass (rows 4..8) pays no flat part: 2 + 0.5 x 4 x (4 + 2) = 14.
        assert_eq!(qsa_chunk_ms(&m, QsaCut::SelectGroups, 0, 12, 4, 8), 14.0);
        // Row chunks price as before.
        assert_eq!(qsa_chunk_ms(&m, QsaCut::RowChunks, 0, 8, 4, 8), m.predict_ms(LayerKind::Qsa, 4, 4));
    }

    #[test]
    fn pacer_feedback_shrinks_pieces_when_the_model_is_optimistic() {
        let layout = Layout::qwen4();
        let mut p = Pacer::new(layout.clone(), LayerModel::QWEN4_GB10, select_cfg(500.0));
        let cur = PassCursor::new(16384, 507_904);
        let first = p.next(cur).unwrap();
        // The GPU takes twice the prediction: the scale climbs toward 2 and pieces get no larger.
        for _ in 0..20 {
            let q = p.next(cur).unwrap();
            p.observe(q.predicted_ms, p.scale(), 2.0 * q.predicted_ms / p.scale());
        }
        assert!((p.scale() - 2.0).abs() < 0.01, "scale {}", p.scale());
        let later = p.next(cur).unwrap();
        assert!(later.layers <= first.layers && later.row_end - later.row_start <= first.row_end - first.row_start, "{first:?} then {later:?}");
        let st = p.take_stats();
        assert_eq!((st.pieces, st.observed), (22, 20));
        assert!(st.worst_measured_ms > 0.0 && st.worst_predicted_ms > 0.0);
        assert_eq!(p.take_stats(), PacerStats::default());
        // A recorded time counts but leaves the scale alone.
        let s0 = p.scale();
        p.record(10_000.0);
        assert_eq!(p.scale(), s0);
        let st = p.take_stats();
        assert_eq!((st.observed, st.worst_measured_ms), (1, 10_000.0));
        // Bad observations are ignored; the scale stays clamped.
        for (predicted, scale, ms) in [(f64::NAN, 1.0, 1.0), (1.0, 0.0, 1.0), (1.0, f64::NAN, 1.0), (1.0, 1.0, -1.0)] {
            p.observe(predicted, scale, ms);
            assert_eq!(p.scale(), s0, "observe({predicted}, {scale}, {ms})");
        }
        p.observe(1.0, 1.0, 1e9);
        assert!(p.scale() <= SCALE_MAX);
    }

    /// Noise of the late-feedback replay: a measured time is off by up to this fraction, either way.
    const LATE_NOISE: f64 = 0.05;

    /// Plans a 1M prompt with pieces that take `truth` times the unscaled model, and reads each piece's time only
    /// after `delay` later pieces were granted. Returns why the pacer misbehaved, if it did: the scale left the span
    /// between its start and the true factor (an overshoot), it did not end at the true factor, or a piece granted
    /// after 20 readings ran over the budget by more than the noise explains. A true factor below [`PACER_SCALE_MIN`]
    /// counts as that floor.
    fn late_feedback_fault(delay: usize, start: f64, truth: f64) -> Option<String> {
        let layout = Layout::qwen4();
        let mut p = Pacer::new(layout.clone(), LayerModel::QWEN4_GB10, select_cfg(500.0));
        p.scale = start;
        let (near, far) = ((truth * (1.0 - LATE_NOISE)).max(PACER_SCALE_MIN), (truth * (1.0 + LATE_NOISE)).max(PACER_SCALE_MIN));
        let (lo, hi) = (start.min(near) * (1.0 - 1e-9), start.max(far) * (1.0 + 1e-9));
        let mut unread = std::collections::VecDeque::new();
        let (mut fed, mut seed) = (0usize, 1u64);
        for pos0 in (0..1_048_576).step_by(PASS_ROWS) {
            let mut cur = PassCursor::new(PASS_ROWS, pos0);
            while !cur.is_done(&layout) {
                while unread.len() > delay {
                    let (predicted, granted_at, bound, ms) = unread.pop_front().unwrap();
                    if bound {
                        p.record(ms);
                        continue;
                    }
                    p.observe(predicted, granted_at, ms);
                    fed += 1;
                    if p.scale() < lo || p.scale() > hi {
                        return Some(format!("scale {:.3} after {fed} readings, outside {lo:.3}..{hi:.3}", p.scale()));
                    }
                }
                let scale = p.scale();
                let piece = p.next(cur).unwrap();
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                let noise = 1.0 + LATE_NOISE * (2.0 * (seed >> 33) as f64 / (1u64 << 31) as f64 - 1.0);
                let ms = truth * noise * piece.predicted_ms / scale;
                if fed >= 20 && !piece.forced && ms > 500.0 * (1.0 + LATE_NOISE) / (1.0 - LATE_NOISE) * 1.0001 {
                    return Some(format!("a piece of {ms:.0} ms after {fed} readings"));
                }
                // As in the worker: the first and last chunk of a cut layer are priced at a bound and not fed back.
                let bound = piece.row_end - piece.row_start < PASS_ROWS && (piece.row_start == 0 || piece.row_end == PASS_ROWS);
                unread.push_back((piece.predicted_ms, scale, bound, ms));
                cur.advance(&piece);
            }
        }
        let end = p.scale();
        (end < near * (1.0 - 1e-5) || end > far * (1.0 + 1e-5)).then(|| format!("scale {end:.3} at the end, true factor {truth}"))
    }

    #[test]
    fn pacer_feedback_does_not_overshoot_when_times_are_read_late() {
        let (mut cases, mut faults) = (0, Vec::new());
        for delay in 0..=20 {
            for start in [PACER_SCALE_MIN, 2.0, SCALE_MAX] {
                for truth in [0.5, 0.8, 1.25, 2.0, 3.0] {
                    cases += 1;
                    if let Some(why) = late_feedback_fault(delay, start, truth) {
                        faults.push(format!("delay {delay}, start {start}, true factor {truth}: {why}"));
                    }
                }
            }
        }
        assert!(faults.is_empty(), "{} of {cases} cases fail:\n{}", faults.len(), faults.join("\n"));
    }

    /// Ten 4040-token prompts, one after the other, with the times measured on the GPU: a prompt's first piece takes
    /// about 10 ms more than the unscaled model, and a second piece about 5 ms less. At a scale near 1 the second
    /// piece is a tail of some 20 ms, so its small error is a large ratio (0.77). The whole prompt is within 2 % of
    /// the model, and the scale must end there: a short tail must not outweigh the 500 ms piece before it.
    #[test]
    fn pacer_feedback_is_not_pulled_by_a_prompts_short_tail_piece() {
        const PROMPT: usize = 4040;
        let layout = Layout::qwen4();
        let model = LayerModel::QWEN4_GB10;
        let whole: f64 = (0..layout.len()).map(|i| model.predict_ms(layout.kind(i), PROMPT, 0)).sum();
        let mut faults = Vec::new();
        for start in [1.0, 1.1, 1.7] {
            let mut p = Pacer::new(layout.clone(), model, select_cfg(500.0));
            p.scale = start;
            let (mut trace, mut last_ms) = (Vec::new(), 0.0);
            for _ in 0..10 {
                let mut cur = PassCursor::new(PROMPT, 0);
                let granted_at = p.scale();
                let mut pieces = Vec::new();
                while !cur.is_done(&layout) {
                    let piece = p.next(cur).unwrap();
                    let extra = if piece.first_layer == 0 { 10.0 } else { -5.0 };
                    pieces.push((piece.predicted_ms, piece.predicted_ms / granted_at + extra));
                    cur.advance(&piece);
                }
                // As in the worker: the prompt is granted before any of its times is read.
                last_ms = pieces.iter().map(|&(_, ms)| ms).sum();
                for (predicted, ms) in pieces {
                    p.observe(predicted, granted_at, ms);
                }
                trace.push(format!("{:.3}", p.scale()));
            }
            let truth = last_ms / whole;
            if (p.scale() / truth - 1.0).abs() > 0.03 {
                faults.push(format!("start {start}: scale {:.3} after ten prompts, true factor {truth:.3}; after each: {}", p.scale(), trace.join(" ")));
            }
        }
        assert!(faults.is_empty(), "{} of 3 starts fail:\n{}", faults.len(), faults.join("\n"));
    }

    /// A boot's first request, 26 tokens: predicted 53 ms, measured 143 to 153 ms on the GPU. It must not make the next
    /// prompt's pieces much smaller than the budget allows.
    #[test]
    fn pacer_feedback_is_barely_moved_by_a_short_request() {
        let mut p = Pacer::new(Layout::qwen4(), LayerModel::QWEN4_GB10, select_cfg(500.0));
        let piece = p.next(PassCursor::new(26, 0)).unwrap();
        assert!((piece.predicted_ms - 53.0).abs() < 0.5, "{piece:?}");
        p.observe(piece.predicted_ms, 1.0, 153.0);
        assert!((1.0..=1.1).contains(&p.scale()), "scale {}", p.scale());
    }

    /// The engine's settings with the table's wait at layer 1, as the worker makes them for Qwen4.
    fn table_pacer() -> Pacer {
        let table = Some(TableWait { layer: 1, ms_per_row: TableWait::QWEN4_GB10_MS_PER_ROW });
        Pacer::new(Layout::qwen4(), LayerModel::QWEN4_GB10, PlanConfig { table, ..select_cfg(500.0) })
    }

    /// The most that a first piece over 16384 rows took beyond the unscaled model on the GPU: with known table rows, with
    /// the new rows of ordinary text, and with random token ids, where almost every row is new.
    const KNOWN_ROWS_EXTRA_MS: f64 = 61.0;
    const NEW_ROWS_EXTRA_MS: f64 = 205.0;
    const RANDOM_IDS_EXTRA_MS: f64 = 307.0;
    /// One first piece took this much longer than the same prompt's first piece in another run. The cause is not known.
    const RARE_DELAY_MS: f64 = 229.0;

    /// What a first piece granted at `scale` takes on a GPU `truth` times as slow as the model.
    fn first_piece_ms(piece: &Piece, scale: f64, truth: f64, extra_16k_ms: f64) -> f64 {
        truth * (piece.predicted_ms - piece.bound_ms) / scale + extra_16k_ms * piece.row_end as f64 / PASS_ROWS as f64
    }

    #[test]
    fn first_piece_leaves_room_for_new_table_rows() {
        let mut p = table_pacer();
        let full = p.next(PassCursor::new(PASS_ROWS, 0)).unwrap();
        assert_eq!((full.layers, full.bound_ms), (3, TableWait::QWEN4_GB10_MS_PER_ROW * PASS_ROWS as f64), "{full:?}");
        for rows in (64..=PASS_ROWS).step_by(64) {
            let mut cur = PassCursor::new(rows, 0);
            let piece = p.next(cur).unwrap();
            let (new, random) = (first_piece_ms(&piece, 1.0, 1.0, NEW_ROWS_EXTRA_MS), first_piece_ms(&piece, 1.0, 1.0, RANDOM_IDS_EXTRA_MS));
            assert!(!piece.forced && new <= 500.0 && random <= 500.0, "{rows} rows: {new:.0} and {random:.0} ms, {piece:?}");
            cur.advance(&piece);
            // Only the piece with the layer that waits holds the charge.
            while let Some(later) = p.next(cur) {
                assert_eq!(later.bound_ms, 0.0, "{later:?}");
                cur.advance(&later);
            }
        }
    }

    /// The rare delay on top of a full pass of new text still leaves the first piece under 600 ms, on a GPU up to three
    /// times slower than the model. The charge does not cover the delay for a pass of about 2000 to 13500 rows (up to
    /// about 700 ms), nor for random ids.
    #[test]
    fn first_piece_of_a_full_pass_leaves_room_for_the_rare_delay() {
        let mut p = table_pacer();
        for percent in 100..=300 {
            p.scale = percent as f64 / 100.0;
            let piece = p.next(PassCursor::new(PASS_ROWS, 0)).unwrap();
            // The worst GPU for this grant: as slow as the scale says.
            let ms = first_piece_ms(&piece, p.scale, p.scale, NEW_ROWS_EXTRA_MS) + RARE_DELAY_MS;
            assert!(ms <= 600.0, "scale {}: {ms:.0} ms, {piece:?}", p.scale);
        }
    }

    #[test]
    fn table_rows_that_were_known_do_not_lower_the_scale() {
        for truth in [1.0, 1.02, 1.3] {
            let mut p = table_pacer();
            p.scale = truth;
            let cur = PassCursor::new(PASS_ROWS, 0);
            // Known rows: the piece runs well under its prediction, and the scale stays where it is.
            let known = p.next(cur).unwrap();
            let ms = first_piece_ms(&known, truth, truth, KNOWN_ROWS_EXTRA_MS);
            assert!(ms < known.predicted_ms, "truth {truth}: {ms:.0} ms, {known:?}");
            p.observe_bounded(known.predicted_ms, known.bound_ms, truth, ms);
            assert_eq!(p.scale(), truth);
            // New rows right after it: the scale does not go under.
            let new = p.next(cur).unwrap();
            p.observe_bounded(new.predicted_ms, new.bound_ms, truth, first_piece_ms(&new, truth, truth, NEW_ROWS_EXTRA_MS));
            assert!(p.scale() >= truth && p.scale() < 1.2 * truth, "truth {truth}: scale {}", p.scale());
        }
    }

    #[test]
    fn a_slower_gpu_is_learned_from_short_prompts_with_known_rows() {
        let mut p = table_pacer();
        for _ in 0..20 {
            let (mut cur, scale) = (PassCursor::new(4040, 0), p.scale());
            while let Some(piece) = p.next(cur) {
                p.observe_bounded(piece.predicted_ms, piece.bound_ms, scale, 1.3 * (piece.predicted_ms - piece.bound_ms) / scale);
                cur.advance(&piece);
            }
        }
        // The first piece's charge hides part of the difference. The pieces after it carry no charge and show all of it.
        assert!((1.2..=1.31).contains(&p.scale()), "scale {}", p.scale());
    }

    #[test]
    fn pacer_scale_never_makes_a_piece_larger_than_the_model_allows() {
        let mut p = table_pacer();
        for _ in 0..50 {
            p.observe(500.0, p.scale(), 100.0);
        }
        assert_eq!(p.scale(), PACER_SCALE_MIN);
        for rows in (64..=PASS_ROWS).step_by(64) {
            let mut cur = PassCursor::new(rows, 0);
            while let Some(piece) = p.next(cur) {
                let ms = (piece.predicted_ms - piece.bound_ms) / p.scale();
                assert!(ms <= 500.0, "{rows} rows: {ms:.0} ms, {piece:?}");
                cur.advance(&piece);
            }
        }
    }
}
