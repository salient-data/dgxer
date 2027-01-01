//! The speculative round as one CUDA graph (kernels/round.cu has the order):
//! the host captures it once per (sequence count, forward) and then launches
//! it back to back; every per-round decision is made on the device.
//!
//! ```text
//! round_stamp(0); round_prep                           -> SWITCH values: the branch of R (RowTiers; 0: no rows)
//! SWITCH_A(R): forward part 1 (layer 0)
//! join (outer stream: the PLE wait node, which cannot sit in a conditional body)
//! SWITCH_B(R): forward part 2 -> candidates; sample_prep(R rows)
//! sample_accept -> host ring (tag = round); round_commit -> WHILE entry
//! [round_copy: copy drafts (RoundBufs::copy) -> WHILE entry]; round_stamp(1)
//! WHILE: draft(S rows) -> candidates; sample_prep; mtp_draft_pick; round_draft_continue
//! round_lanes (the host's lane ops); round_publish -> next round's rows for the host; round_stamp(2)
//! ```
//!
//! The forward (two parts and the join between them) and the draft model are
//! callbacks that enqueue their work on the stream they are given; they read their inputs from [`RoundState`]
//! (`tokens`, `qsa_seqs`, `row_seq`, `draft_in`, `len`, `step`) and write top-64
//! candidates to [`RoundBufs::cand`] (forward, row r at r * 64) and
//! [`RoundBufs::dcand`] (draft, sequence s at s * 64).
//!
//! Row tiers ([`RowTiers`]): a round verifies up to [`MAX_ROWS`]
//! rows over all its lanes, each lane at most 32. The forward SWITCHes keep an
//! exact body per row count up to min(max_rows, 32); with max_rows above 32 they
//! add padded bodies (48 and 64 below max_rows, then max_rows), and a round runs
//! the smallest one that holds its rows. Padding rows belong to no sequence:
//! round_prep gives them row 0's token and sequence, and the host pads the PLE
//! rows ([`RowTiers::pad_rows`]). With max_rows <= 32 nothing is padded.

use std::sync::Arc;

use dgx_gpu::{CondKind, Context, DeviceBuffer, Function, Graph, HostBuffer, LaunchConfig, Module, Stream, args};
use dgx_kernels::names;

use crate::sample::{MAX_CAND, SampleDraft, SampleOut, SampleRow, SampleSeq};

pub const MAX_SEQ: usize = 64;
pub const MAX_DRAFT: usize = 31;
/// [`RoundBufs::draft_ring`] entries per sequence (kernels/round.cu RND_RING).
pub const DRAFT_RING: usize = MAX_DRAFT + 1;
/// Verify rows of one round over all its lanes (kernels/round.cu RND_MAX_ROWS;
/// padded row tiers). Each lane verifies at most [`MAX_DRAFT`] + 1 = 32.
pub const MAX_ROWS: usize = 64;
/// Row counts with an exact forward body (RND_EXACT_ROWS); above them, padded tiers.
pub const EXACT_ROWS: usize = 32;
/// The row cap when [`RoundBufs::max_rows`] is 0 (RND_DEFAULT_ROWS).
pub const DEFAULT_ROWS: usize = 32;
/// Padded tiers above [`EXACT_ROWS`] (those below the graph's max_rows; max_rows itself is the last tier).
pub const TIERS: [usize; 2] = [48, 64];

/// The shipped round row cap when `DGX_ROUND_ROWS` is unset: 64, with [`SHIPPED_FLAGS`] 255. At 64 rows, flags 15
/// (no copy probe) failed the release check on two greedy math evaluation cells, while flags 255 passed the same
/// evaluation; the 64-row default therefore depends on the probe flags. `DGX_ROUND_ROWS=32` with
/// `DGX_COPY_FIRST=0` gives the 32-row round with every flag off.
pub const SHIPPED_ROWS: usize = 64;

/// The shipped `RoundState::flags` when `DGX_COPY_FIRST` is unset: 255 (all eight bits: flags 15 plus the copy probe
/// and shadow probe on greedy lanes only), with [`SHIPPED_ROWS`] 64. `DGX_COPY_FIRST=0` turns every flag off.
pub const SHIPPED_FLAGS: u32 = 255;

/// The rows a round may verify over all lanes, from `DGX_ROUND_ROWS` (padded row tiers,
/// a runtime setting): 32, 40, 48 or 64 ([`SHIPPED_ROWS`] when unset). Above 32 the round
/// graph adds padded tiers ([`RowTiers`]); the engine must be built with at least
/// that many rows and the draft head with that many sequences. 40: one
/// 40-row body above the exact ones, so no round pays the 48- or 64-row body (measured: 64-row rounds
/// took up to 213 ms at 8 lanes, rounds in the 48-row body up to 201 ms, against the 200 ms tail limit).
///
/// # Panics
/// On any other value.
pub fn round_rows_env() -> usize {
    match std::env::var("DGX_ROUND_ROWS") {
        Err(_) => SHIPPED_ROWS,
        Ok(v) => parse_round_rows(&v).unwrap_or_else(|| panic!("DGX_ROUND_ROWS={v}: expected 32, 40, 48 or 64")),
    }
}

/// A `DGX_ROUND_ROWS` value: 32, 40, 48 or 64.
pub fn parse_round_rows(v: &str) -> Option<usize> {
    match v.trim().parse::<usize>() {
        Ok(r @ (32 | 40 | 48 | 64)) => Some(r),
        _ => None,
    }
}

/// Every `RoundState::flags` bit the round kernel reads; `DGX_COPY_FIRST` is masked to these.
pub const KNOWN_FLAGS: u32 = FLAG_COPY_FIRST
    | FLAG_COPY_REMAINDER
    | FLAG_S2_COPY_ROWS
    | FLAG_S2_MIN_TIER
    | FLAG_COPY_PROBE
    | FLAG_COPY_SHADOW
    | FLAG_SHADOW_GREEDY
    | FLAG_PROBE_GREEDY;

/// The `RoundState::flags` a round starts with: `DGX_COPY_FIRST` as an integer, or [`SHIPPED_FLAGS`] when it is
/// unset or not a number, masked to [`KNOWN_FLAGS`].
pub fn copy_flags_env() -> u32 {
    std::env::var("DGX_COPY_FIRST").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(SHIPPED_FLAGS) & KNOWN_FLAGS
}

/// The kernel's S2_MIN_TIER bound (`RoundState::min_tier_rows`, kernels/round.cu round_lanes): a round of 33 up to
/// this many rows trims its copied drafts back to 32. The default of [`min_tier_rows`].
pub const MIN_TIER_ROWS: usize = 40;

/// The S2_MIN_TIER bound: `DGX_MIN_TIER_ROWS` (33 ..= [`MAX_ROWS`]), else [`MIN_TIER_ROWS`] (read once). Both
/// [`row_reach`] and the round kernels ([`CopyTuning`]) use it.
///
/// # Panics
/// On a value outside 33 ..= [`MAX_ROWS`].
pub fn min_tier_rows() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let v = dgx_model::env_setting("DGX_MIN_TIER_ROWS", MIN_TIER_ROWS);
        assert!((EXACT_ROWS + 1..=MAX_ROWS).contains(&v), "DGX_MIN_TIER_ROWS={v}: expected {} to {MAX_ROWS}", EXACT_ROWS + 1);
        v
    })
}

/// Copy-draft constants of the round kernels (kernels/round.cu round_copy and round_lanes), literals there until
/// the settings surface made them `RoundState` fields. The defaults are those literals.
pub const COPY_PROBE: u32 = 4;
/// See [`CopyTuning::mtp_reserve`].
pub const COPY_MTP_RESERVE: u32 = 2;
/// See [`CopyTuning::proven_num`].
pub const COPY_PROVEN_NUM: u32 = 2;
/// See [`CopyTuning::proven_den`].
pub const COPY_PROVEN_DEN: u32 = 3;
/// See [`CopyTuning::silent_rounds`].
pub const COPY_SILENT_ROUNDS: u32 = 2;

/// The copy-draft settings [`RoundBufs::reset`] and [`RoundBufs::reset_lanes`] write into `RoundState`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyTuning {
    /// Drafts an unproven copy may propose when it is a probe (FLAG_COPY_PROBE without FLAG_COPY_SHADOW): was
    /// `RND_COPY_PROBE` 4. `DGX_COPY_PROBE`.
    pub probe: u32,
    /// Under FLAG_COPY_FIRST, the drafts an MTP lane keeps ahead of copied drafts: was `RND_MTP_RESERVE` 2.
    /// `DGX_COPY_MTP_RESERVE`.
    pub mtp_reserve: u32,
    /// A copy is proven when it landed at least `proven_num / proven_den` of its drafts (and a shadow span when
    /// that share of it matched): was 2/3. `DGX_COPY_PROVEN_NUM`, `DGX_COPY_PROVEN_DEN`.
    pub proven_num: u32,
    pub proven_den: u32,
    /// Rounds a lane's copy lookup stays silent after a copy with fewer than c_min drafts accepted: was 2.
    /// `DGX_COPY_SILENT_ROUNDS`.
    pub silent_rounds: u32,
    /// The S2_MIN_TIER bound ([`min_tier_rows`]).
    pub min_tier_rows: u32,
}

impl Default for CopyTuning {
    /// The literals kernels/round.cu had before these became settings.
    fn default() -> Self {
        Self {
            probe: COPY_PROBE,
            mtp_reserve: COPY_MTP_RESERVE,
            proven_num: COPY_PROVEN_NUM,
            proven_den: COPY_PROVEN_DEN,
            silent_rounds: COPY_SILENT_ROUNDS,
            min_tier_rows: MIN_TIER_ROWS as u32,
        }
    }
}

impl CopyTuning {
    /// The defaults, each overridden by its `DGX_*` variable.
    ///
    /// # Panics
    /// On a value that does not parse, or outside its range: probe 1 ..= [`MAX_DRAFT`], MTP reserve 0 ..=
    /// [`MAX_DRAFT`], proven_den 1 ..= 1000 with proven_num <= proven_den, silent rounds at most 1000.
    pub fn from_env() -> Self {
        let e = |name: &str, d: u32| dgx_model::env_setting(name, d);
        let t = Self {
            probe: e("DGX_COPY_PROBE", COPY_PROBE),
            mtp_reserve: e("DGX_COPY_MTP_RESERVE", COPY_MTP_RESERVE),
            proven_num: e("DGX_COPY_PROVEN_NUM", COPY_PROVEN_NUM),
            proven_den: e("DGX_COPY_PROVEN_DEN", COPY_PROVEN_DEN),
            silent_rounds: e("DGX_COPY_SILENT_ROUNDS", COPY_SILENT_ROUNDS),
            min_tier_rows: min_tier_rows() as u32,
        };
        t.check().unwrap_or_else(|m| panic!("{m}"));
        t
    }

    /// The ranges [`from_env`](Self::from_env) enforces.
    pub fn check(&self) -> Result<(), String> {
        let md = MAX_DRAFT as u32;
        if !(1..=md).contains(&self.probe) {
            return Err(format!("DGX_COPY_PROBE={}: expected 1 to {md}", self.probe));
        }
        if self.mtp_reserve > md {
            return Err(format!("DGX_COPY_MTP_RESERVE={}: expected 0 to {md}", self.mtp_reserve));
        }
        if !(1..=1000).contains(&self.proven_den) || self.proven_num > self.proven_den {
            return Err(format!(
                "DGX_COPY_PROVEN_NUM={} / DGX_COPY_PROVEN_DEN={}: expected 1 <= den <= 1000 and num <= den",
                self.proven_num, self.proven_den
            ));
        }
        if self.silent_rounds > 1000 {
            return Err(format!("DGX_COPY_SILENT_ROUNDS={}: expected 0 to 1000", self.silent_rounds));
        }
        if !(EXACT_ROWS as u32 + 1..=MAX_ROWS as u32).contains(&self.min_tier_rows) {
            return Err(format!("DGX_MIN_TIER_ROWS={}: expected {} to {MAX_ROWS}", self.min_tier_rows, EXACT_ROWS + 1));
        }
        Ok(())
    }
}

/// Whether rounds can use the rows above 32 that a row cap asks for, given the copy flags and whether copy drafts are
/// on. See [`row_reach`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowReach {
    /// Rounds can reach the cap, or the cap is 32 or less.
    Full,
    /// No round can run more than 32 rows: [`FLAG_S2_COPY_ROWS`] keeps every row above 32 for copied drafts, and
    /// [`FLAG_S2_MIN_TIER`] trims every round of 33 up to [`MIN_TIER_ROWS`] copied rows back to 32. The cap is
    /// above 32 and at most [`MIN_TIER_ROWS`], so the only tier above 32 is never used (flags 127 with a 40-row
    /// cap runs only 32-row rounds). The server refuses this.
    MinTierHidesCap,
    /// No round can run more than 32 rows: [`FLAG_S2_COPY_ROWS`] keeps rows above 32 for copied drafts, and copy
    /// drafts are off (`DGX_COPY=0`). The server warns but runs, because `DGX_COPY=0` with the shipped flags is how
    /// MTP-only serving is configured.
    CopyOffHidesCap,
}

/// What a copy-flags / row-cap pair can reach. `flags` as from [`copy_flags_env`], `cap` as from
/// [`round_rows_env`], `copy_on` from the copy-draft settings (`DGX_COPY`). It mirrors `round_lanes` in
/// kernels/round.cu and ignores the soft row cap, which only lowers a round's rows.
pub fn row_reach(flags: u32, cap: usize, copy_on: bool) -> RowReach {
    if cap <= EXACT_ROWS || flags & FLAG_S2_COPY_ROWS == 0 {
        return RowReach::Full;
    }
    if !copy_on {
        return RowReach::CopyOffHidesCap;
    }
    if flags & FLAG_S2_MIN_TIER != 0 && cap <= min_tier_rows() {
        return RowReach::MinTierHidesCap;
    }
    RowReach::Full
}

/// The one boot line that says which round a server runs. Launch scripts can match it against the flags they
/// meant to set.
pub fn round_config_line(flags: u32, cap: usize, copy_on: bool) -> String {
    let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty()).unwrap_or_else(|| "unset".into());
    format!(
        "round config: flags {flags} (DGX_COPY_FIRST {}) rows {cap} (DGX_ROUND_ROWS {}) copy {} soft_ms {} reach {:?}",
        env("DGX_COPY_FIRST"),
        env("DGX_ROUND_ROWS"),
        if copy_on { "on" } else { "off" },
        env("DGX_ROUND_SOFT_MS"),
        row_reach(flags, cap, copy_on),
    )
}

/// Debug: `DGX_ROUND_PAD_MIN` (0 or unset: off; at most [`EXACT_ROWS`]). Rounds of fewer
/// rows run the exact body of this many rows with padding rows, so a run with it must
/// equal a run without it token for token (the padding-identity check).
pub fn pad_min_env() -> u32 {
    std::env::var("DGX_ROUND_PAD_MIN").ok().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(0).min(EXACT_ROWS as u32)
}

/// The round graph's forward branches (kernels/round.cu `rnd_tier`): `max_rows`
/// as captured (0: [`DEFAULT_ROWS`]) and the debug `pad_min`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RowTiers {
    pub max_rows: u32,
    pub pad_min: u32,
}

impl RowTiers {
    /// The row cap: `max_rows`, or [`DEFAULT_ROWS`] when 0.
    pub fn cap(&self) -> usize {
        if self.max_rows == 0 { DEFAULT_ROWS } else { self.max_rows as usize }
    }

    /// Rows each forward branch runs, by branch index: 0 ..= min(cap, 32), then
    /// with cap > 32 the tiers of [`TIERS`] below cap and cap itself.
    pub fn bodies(&self) -> Vec<usize> {
        let cap = self.cap();
        let mut v: Vec<usize> = (0..=cap.min(EXACT_ROWS)).collect();
        if cap > EXACT_ROWS {
            v.extend(TIERS.iter().copied().filter(|&t| t < cap));
            v.push(cap);
        }
        v
    }

    /// (branch, rows that branch runs) for a round of `r` rows (at most the cap):
    /// `r` itself up to 32, else the smallest tier holding `r`; with `pad_min`,
    /// rounds of 1 .. pad_min - 1 rows run pad_min rows.
    pub fn pick(&self, r: usize) -> (usize, usize) {
        let cap = self.cap();
        assert!(r <= cap, "{r} rows above the round's cap {cap}");
        let pad = self.pad_min as usize;
        let rows = if r >= 1 && r < pad && pad <= cap.min(EXACT_ROWS) { pad } else { r };
        if rows <= EXACT_ROWS {
            return (rows, rows);
        }
        let b = self.bodies();
        let i = b.iter().position(|&t| t >= rows).expect("cap is the last tier");
        (i, b[i])
    }

    /// Pads a round's PLE row ids (16 per verify row, row 0 first) to the rows its
    /// branch runs: each padding row repeats row 0's 16 ids, as round_prep gives
    /// padding rows row 0's token (they are cache hits).
    pub fn pad_rows(&self, rows: &mut Vec<i64>) {
        let heads = dgx_ple::NUM_HEADS;
        let r = rows.len() / heads;
        if r == 0 || r > self.cap() {
            return;
        }
        let (_, t) = self.pick(r);
        for _ in r..t {
            rows.extend_from_within(..heads);
        }
    }
}
/// RoundState::flags bit (kernels/round.cu RND_FLAG_COPY_FIRST): the copy-first row
/// allocation and MTP-first trim. Off by default.
pub const FLAG_COPY_FIRST: u32 = 1;
/// RoundState::flags bit (RND_FLAG_COPY_REMAINDER): with FLAG_COPY_FIRST, the water-fill hands its remainder rows
/// out one at a time. DGX_COPY_FIRST=3 sets both bits.
pub const FLAG_COPY_REMAINDER: u32 = 2;
/// RoundState::flags bit (RND_FLAG_S2_COPY_ROWS): with DGX_ROUND_ROWS above 32, rows above 32 are for copied drafts
/// only (MTP lanes draft as in a 32-row round). DGX_COPY_FIRST=7 sets all three bits.
pub const FLAG_S2_COPY_ROWS: u32 = 4;
/// RoundState::flags bit (RND_FLAG_S2_MIN_TIER): rounds of 33..=40 rows trim copied drafts back to 32 rather than run
/// a padded 48-row tier. DGX_COPY_FIRST=15 sets all four bits.
pub const FLAG_S2_MIN_TIER: u32 = 8;
/// RoundState::flags bit (RND_FLAG_COPY_PROBE): with the bits above, a copy that does not follow a copy which
/// landed at least 2/3 of its drafts is a probe: at most 4 drafts, inside the 32 exact rows; only proven copies use
/// rows above 32. DGX_COPY_FIRST=31 sets all five bits. Off by default.
pub const FLAG_COPY_PROBE: u32 = 16;
/// RoundState::flags bit (RND_FLAG_COPY_SHADOW): with FLAG_COPY_PROBE, an unproven copy proposes no drafts
/// (the lane drafts MTP) and is proven when its span matches at least 2/3 of the 2 or more tokens the lane then
/// emitted. Without FLAG_COPY_PROBE it does nothing. DGX_COPY_FIRST=63 sets all six bits. Off by default.
pub const FLAG_COPY_SHADOW: u32 = 32;
/// RoundState::flags bit (RND_FLAG_SHADOW_GREEDY): with FLAG_COPY_SHADOW, shadow only greedy lanes
/// (temperature <= 0); a sampled lane's unproven copy is a 4-draft probe, as without FLAG_COPY_SHADOW. The ungated
/// shadow probe lowered throughput on sampled evaluation cells (relative 0.907 on an edit task, 0.977 on math)
/// while its greedy cells passed. DGX_COPY_FIRST=127 sets all seven bits. Off by default.
pub const FLAG_SHADOW_GREEDY: u32 = 64;
/// RoundState::flags bit (RND_FLAG_PROBE_GREEDY): with FLAG_COPY_PROBE, probe only greedy lanes (temperature
/// <= 0): a sampled lane's copies are never probes or shadows, as without FLAG_COPY_PROBE (flags 15). At flags 127 and
/// 40 rows, sampled lanes' 4-draft probes cost a sampled edit task about 6% (relative throughput 0.942; 0.999 at flags 15).
/// DGX_COPY_FIRST=247 sets every bit but FLAG_S2_MIN_TIER. Off by default.
pub const FLAG_PROBE_GREEDY: u32 = 128;
/// Copy statistics (kernels/round.cu RND_CSTAT_*, [`RoundState::cstat`], [`NextRound::cstat`]): cumulative
/// counts of lookups that found a span, unproven spans shadowed, shadow comparisons, shadow proofs and unproven spans
/// dropped by the length gate, then four histograms over the match length L (0..=32): shadowed spans, proving spans,
/// and proposed copies that landed at least 2/3 of their drafts or did not; last ([`CSTAT_SHORT`]), shadow spans that
/// matched but did not prove because the lane emitted fewer than the emit gate's tokens. Counting only.
pub const CSTAT_BINS: usize = 33;
pub const CSTAT_LOOKUP: usize = 0;
pub const CSTAT_SHADOWED: usize = 1;
pub const CSTAT_COMPARED: usize = 2;
pub const CSTAT_PROVED: usize = 3;
pub const CSTAT_GATED: usize = 4;
pub const CSTAT_H_SHADOW: usize = 5;
pub const CSTAT_H_PROOF: usize = 5 + CSTAT_BINS;
pub const CSTAT_H_LAND: usize = 5 + 2 * CSTAT_BINS;
pub const CSTAT_H_FAIL: usize = 5 + 3 * CSTAT_BINS;
pub const CSTAT_SHORT: usize = 5 + 4 * CSTAT_BINS;
pub const CSTAT_WORDS: usize = 6 + 4 * CSTAT_BINS;
/// A depth cap word ([`RoundBufs::set_caps`], [`cap_word`]): the depth in the
/// low byte; with [`CAP_NO_CONF`] set the lane drafts to its cap without the
/// confidence stop; a nonzero byte at [`CAP_CONF_SHIFT`] is the lane's own
/// confidence threshold in 1/256 (kernels/round.cu RND_CAP_*).
pub const CAP_DEPTH: u32 = 0xff;
pub const CAP_NO_CONF: u32 = 0x100;
pub const CAP_CONF_SHIFT: u32 = 16;

/// The cap word for `depth` drafts and the confidence stop `conf`: None keeps
/// the round's threshold (`RoundBufs::conf_stop`), Some(0.0) turns the stop off,
/// Some(t) stops below t (in steps of 1/256).
pub fn cap_word(depth: u32, conf: Option<f32>) -> u32 {
    let d = depth.min(CAP_DEPTH);
    match conf {
        None => d,
        Some(t) if t <= 0.0 => d | CAP_NO_CONF,
        Some(t) => d | ((t * 256.0).round().clamp(1.0, 255.0) as u32) << CAP_CONF_SHIFT,
    }
}
const SLOTS: usize = MAX_SEQ * MAX_DRAFT;

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default)]
pub struct Int4(pub [i32; 4]);

/// Mirror of `RoundState` in kernels/round.cu.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RoundState {
    pub round: u32,
    pub n_seqs: u32,
    pub rows: u32,
    pub step: u32,
    pub max_depth: u32,
    pub stop: f32,
    /// Debug padding (DGX_ROUND_PAD_MIN, [`RowTiers::pad_min`]); 0: off.
    pub pad_min: u32,
    pub pad: u32,
    pub len: [u32; MAX_SEQ],
    pub last_token: [i32; MAX_SEQ],
    pub n_emitted: [u32; MAX_SEQ],
    pub n_drafts: [u32; MAX_SEQ],
    pub active: [u32; MAX_SEQ],
    pub cum_q: [f32; MAX_SEQ],
    pub cap: [u32; MAX_SEQ],
    pub draft_in: [i32; MAX_SEQ],
    pub draft_tok: [i32; SLOTS],
    pub draft_q_ids: [i32; SLOTS * MAX_CAND],
    pub draft_q_p: [f32; SLOTS * MAX_CAND],
    pub seqs: [SampleSeq; MAX_SEQ],
    pub draft_seqs: [SampleSeq; MAX_SEQ],
    pub tokens: [i32; MAX_ROWS],
    pub row_seq: [i32; MAX_ROWS],
    pub vq_tok: [i32; MAX_ROWS],
    pub vq_ids: [i32; MAX_ROWS * MAX_CAND],
    pub vq_p: [f32; MAX_ROWS * MAX_CAND],
    pub qsa_seqs: [Int4; MAX_SEQ],
    pub catch_n: u32,
    pub pad2: [u32; 3],
    pub catch_row: [i32; MAX_ROWS],
    pub catch_last: [i32; MAX_SEQ],
    pub applied: u32,
    pub pad3: [u32; 3],
    pub lane_on: [u32; MAX_SEQ],
    pub state_slot: [u32; MAX_SEQ],
    pub ple_slot: [u32; MAX_SEQ],
    pub constrained: [u32; MAX_SEQ],
    pub emitted_total: [u32; MAX_SEQ],
    pub run: [u32; MAX_SEQ],
    pub replay: [u32; MAX_SEQ],
    pub conf: [f32; MAX_SEQ],
    pub conf_stop: f32,
    pub max_rows: u32,
    pub error: u32,
    /// RND_FLAG_* runtime switches, from `RoundBufs::flags`.
    pub flags: u32,
    /// Copy drafts: the drafts lane s copied this round (0: none).
    pub copy: [u32; MAX_SEQ],
    pub copy_silent: [u32; MAX_SEQ],
    /// Device stop: 1 after round_commit cut the lane at a stop token or
    /// its budget, 2 once round_lanes turned it off (published as held).
    pub dstop: [u32; MAX_SEQ],
    /// Copy probe: 1 while lane s's previous round was a copy that landed at least copy_proven_num /
    /// copy_proven_den (default 2/3) of its drafts.
    pub copy_proven: [u32; MAX_SEQ],
    /// Shadow probe: the end position and length of the copy lane s did not propose last round (0: none).
    pub shadow_pos: [u32; MAX_SEQ],
    pub shadow_n: [u32; MAX_SEQ],
    /// Copy statistics: the match length of lane s's shadowed span and of the copy it proposed, and the counters.
    pub shadow_len: [u32; MAX_SEQ],
    pub copy_len: [u32; MAX_SEQ],
    pub cstat: [u32; CSTAT_WORDS],
    /// Shadow length gate: an unproven copy with a match length under this cannot prove (0: off).
    pub shadow_min_len: u32,
    /// Shadow emit gate: a shadow span proves only if the lane emitted at least this many tokens that round (0: off).
    pub shadow_min_emit: u32,
    /// Sampled length gate: a non-probe lane's unproven copy with a match length under this is not proposed
    /// (0: off; [`sampled_gate_drops`]).
    pub sampled_min_len: u32,
    /// Copy-draft settings ([`CopyTuning`], written by the reset), in kernels/round.cu's order.
    pub copy_probe: u32,
    pub copy_mtp_reserve: u32,
    pub copy_proven_num: u32,
    pub copy_proven_den: u32,
    pub copy_silent_rounds: u32,
    pub min_tier_rows: u32,
}

impl RoundState {
    /// A zeroed state (boxed: it is about 800 KB).
    pub fn zeroed() -> Box<Self> {
        // SAFETY: every field is plain old data; zero is valid.
        unsafe { Box::new(std::mem::zeroed()) }
    }
}

macro_rules! off {
    ($f:ident) => {
        std::mem::offset_of!(RoundState, $f) as u64
    };
}

/// CPU reference of round_copy's shadow decisions (kernels/round.cu; the kernel must agree): whether an
/// unproven copy with match length `len` may be shadowed under the length gate `min_len` (0: off).
pub fn shadow_admits(len: u32, min_len: u32) -> bool {
    len >= min_len
}

/// CPU reference of round_copy's shadow switch (kernels/round.cu; the kernel must agree): whether a lane with
/// sampling temperature `temperature` shadows its unproven copies under RoundState::flags `flags`. Greedy is
/// `!(temperature > 0)`, as in sample_accept (so a NaN temperature is greedy).
pub fn shadow_lane(flags: u32, temperature: f32) -> bool {
    flags & FLAG_COPY_SHADOW != 0 && probe_lane(flags, temperature) && (flags & FLAG_SHADOW_GREEDY == 0 || !(temperature > 0.0))
}

/// CPU reference of the kernels' rnd_probe_lane (kernels/round.cu; round_copy and round_lanes must agree):
/// whether a lane with sampling temperature `temperature` treats its unproven copies as probes under `flags`.
pub fn probe_lane(flags: u32, temperature: f32) -> bool {
    flags & FLAG_COPY_PROBE != 0 && (flags & FLAG_PROBE_GREEDY == 0 || !(temperature > 0.0))
}

/// CPU reference of round_copy's emit gate: a matching shadow span proves only if the lane emitted at least
/// `min_emit` tokens (accepted + 1) in the round it was compared with (0: off).
pub fn shadow_emit_admits(emitted: u32, min_emit: u32) -> bool {
    emitted >= min_emit
}

/// CPU reference of round_copy's sampled length gate (kernels/round.cu): whether a copy found with match length
/// `len` on a lane at `temperature` is dropped under `flags` and `min_len` (0: off). It applies only to lanes whose
/// unproven copies are not probes ([`probe_lane`] false: with FLAG_PROBE_GREEDY, sampled lanes) and only while the lane
/// is unproven (its previous round's copy did not land 2/3 of its drafts). Measured on sampled lanes: copies of match
/// length 9..16 landed 19 of 309 on math and 94 of 231 on code; copies of 25 or more landed 93% on code.
pub fn sampled_gate_drops(flags: u32, temperature: f32, proven: bool, len: u32, min_len: u32) -> bool {
    !probe_lane(flags, temperature) && !proven && len < min_len
}

/// CPU reference of round_copy's shadow comparison: `h` is the lane's history after this round's emitted tokens were
/// appended at `m0..`; the span `h[sh_pos .. sh_pos + sh_n)` proves when at least 2 tokens were compared and its
/// matching prefix is at least 2/3 of them (the default [`CopyTuning`]). Only source tokens before `m0` count, so a
/// span that is not history never proves.
pub fn shadow_proves(h: &[u32], sh_pos: u32, sh_n: u32, m0: u32) -> bool {
    shadow_proves_with(h, sh_pos, sh_n, m0, COPY_PROVEN_NUM, COPY_PROVEN_DEN)
}

/// [`shadow_proves`] with the proven fraction `num / den` ([`CopyTuning::proven_num`] / `proven_den`).
pub fn shadow_proves_with(h: &[u32], sh_pos: u32, sh_n: u32, m0: u32, num: u32, den: u32) -> bool {
    let m = h.len() as u32;
    let c = sh_n.min(m.saturating_sub(m0));
    let src = m0.saturating_sub(sh_pos);
    let mut j = 0;
    while j < c && j < src && h[(sh_pos + j) as usize] == h[(m0 + j) as usize] {
        j += 1;
    }
    c >= 2 && den * j >= num * c
}

/// Mirror of `NextRound` in kernels/round.cu: round t's results as the next
/// round's input rows (row 0: `last_token` at position `len`, then the drafts).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct NextRound {
    pub tag: u32,
    pub n_seqs: u32,
    pub len: [u32; MAX_SEQ],
    pub last_token: [i32; MAX_SEQ],
    pub n_drafts: [u32; MAX_SEQ],
    pub drafts: [i32; SLOTS],
    /// The last mailbox op the device applied (round_lanes).
    pub applied: u32,
    /// The lanes the next round runs.
    pub lane_on: [u32; MAX_SEQ],
    /// Sticky device error bits ([`ERR_ROWS`], [`ERR_CATCHUP`]); nonzero: the
    /// rounds are no longer trustworthy and the host must stop.
    pub error: u32,
    /// Nonzero: sequence s's drafts were copied ([`CopyRound`]), not drafted by MTP.
    pub copy: [u32; MAX_SEQ],
    /// Nonzero once lane s stopped on the device ([`RoundBufs::dstop_on`]): its
    /// state ends at `len[s]` with `replay[s]` GDN rows still to fold.
    pub held: [u32; MAX_SEQ],
    pub replay: [u32; MAX_SEQ],
    /// [`RoundState::cstat`] after the round (copy statistics, cumulative).
    pub cstat: [u32; CSTAT_WORDS],
}

/// Device stop token ids per lane ([`RoundBufs::stop_ids`]).
pub const STOP_IDS: usize = 4;

/// A round's verify rows exceeded the graph's forward branches. Guards an invariant of round construction and is not
/// expected in service: round_lanes trims every round to the row cap (kernels/round.cu, the comment at its last trim
/// loop).
pub const ERR_ROWS: u32 = 1;
/// A round's catch-up rows exceeded the graph's catch-up branches. Guards an invariant and is not expected in
/// service: a lane's catch-up rows never exceed its verified rows (kernels/round.cu round_catchup_inputs).
pub const ERR_CATCHUP: u32 = 2;

/// Per-lane error bits (`LaneEvents::lane_error`): the host fails that lane's request
/// and keeps serving.
///
/// Reserved: a per-lane catch-up overflow. The device never reports this bit. A catch-up overflow
/// cannot happen (see [`ERR_CATCHUP`]); if the invariant broke, the device would raise only the
/// global [`ERR_CATCHUP`], which the worker treats as an error with no lane (it resets). The host
/// still handles the bit: a lane bit next to the global one would fail that lane alone.
pub const LERR_CATCHUP: u32 = 1;
/// A sampled row of the lane held a NaN or an infinity: its output is not trustworthy.
/// There is no global bit for this error.
pub const LERR_NONFINITE: u32 = 2;
/// The lane ran, and the round gave it no token for another reason: its grammar mask allowed none, or the sampler lacked
/// the full logits. There is no global bit for this error.
pub const LERR_NO_TOKEN: u32 = 4;

impl NextRound {
    /// Sequence s's next-round input tokens.
    pub fn tokens(&self, s: usize) -> Vec<i32> {
        let mut v = vec![self.last_token[s]];
        v.extend_from_slice(&self.drafts[s * MAX_DRAFT..][..self.n_drafts[s] as usize]);
        v
    }
}

/// Mirror of `LaneOp` in kernels/round.cu (and crates/sched lane.rs, whose
/// `_pad` is `gate` here).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LaneOp {
    pub seq: u32,
    pub op: u32,
    pub lane: u32,
    pub state_slot: u32,
    pub ple_slot: u32,
    pub page_row: u32,
    pub len: u32,
    pub last_token: i32,
    pub cap: u32,
    pub top_k: i32,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    /// Nonzero: the op waits until [`RoundBufs::gate`]`[lane]` reaches `seq`.
    pub gate: u32,
    pub seed: u64,
}

pub const OP_START: u32 = 1;
pub const OP_STOP: u32 = 2;
/// START flag: a grammar-constrained lane (no drafts; row 0 under the lane's
/// mask; it runs a round only once [`RoundBufs::publish_mask`] covers its next token).
pub const OP_CONSTRAINED: u32 = 0x100;

/// Words of a token mask (vocabulary bits).
pub fn mask_words(vocab: i32) -> usize {
    (vocab as usize).div_ceil(32)
}
/// Ops the mailbox ring holds (kernels/round.cu RND_MAILBOX_OPS). The device applies ops only at a round's end, so
/// a START and a STOP for every sequence must fit unapplied. RC47 item 1: with 16 slots, lanes_bench's 17th START
/// overwrote the first before any round applied it, and every lane stalled.
pub const MAILBOX_OPS: usize = 128;
const _: () = assert!(MAILBOX_OPS >= 2 * MAX_SEQ);

/// Mirror of `Mailbox` in kernels/round.cu: `posted` is written last.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Mailbox {
    pub posted: u32,
    /// Soft row cap ([`RoundBufs::set_soft_rows`]): 32 or more trims the next rounds to it, copied drafts first;
    /// 0 (or under 32) off.
    pub soft_rows: u32,
    pub pad: [u32; 2],
    pub ops: [LaneOp; MAILBOX_OPS],
}

// By hand: std derives Default only for arrays up to 32 elements.
impl Default for Mailbox {
    fn default() -> Self {
        Self { posted: 0, soft_rows: 0, pad: [0; 2], ops: [LaneOp::default(); MAILBOX_OPS] }
    }
}

/// Top tokens per emitted token in [`SampleLogprobs`].
pub const TOP_LP: usize = 20;

/// Mirror of `SampleLogprobs` in kernels/round.cu: per emitted token, its
/// raw log-probability under the target (its logit minus the row's log-sum-exp,
/// read from the full logits when the token is outside the row's top 64; NaN only
/// if no full logits were given) and the row's 20 most likely tokens with theirs.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SampleLogprobs {
    pub tag: u32,
    pub n: u32,
    pub pad: [u32; 2],
    pub logprob: [f32; crate::sample::MAX_OUT],
    pub top_id: [[i32; TOP_LP]; crate::sample::MAX_OUT],
    pub top_lp: [[f32; TOP_LP]; crate::sample::MAX_OUT],
}

/// Copy drafts in the round graph (kernels/round.cu `round_copy`): the
/// device copy index (dgx_engine::copy_index: histories, tables, lengths) and
/// its settings. A lane whose last `k` tokens recur earlier in its history
/// verifies up to `width` (and `seq_max`) tokens that followed as point-mass
/// drafts instead of drafting with MTP; up to `wide` when it is the only lane
/// running and its previous copy landed whole. The lane's budget
/// ([`RoundBufs::room`]) caps a copy too.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyRound {
    pub hist: u64,
    pub table: u64,
    pub hlen: u64,
    pub ctx_max: u32,
    pub k: u32,
    pub nb_log2: u32,
    pub width: u32,
    pub c_min: u32,
    /// Most drafts of one sequence: the engine's rows per sequence - 1.
    pub seq_max: u32,
    /// The widened window (<= `seq_max`).
    pub wide: u32,
}

/// Ring depth: rounds the host may lag behind before entries are overwritten.
pub const RING_DEPTH: usize = 64;

/// Device state, candidate buffers and the host-visible rings of one round graph.
pub struct RoundBufs {
    pub state: DeviceBuffer<RoundState>,
    pub params: DeviceBuffer<SampleSeq>,
    /// Forward candidates [MAX_ROWS][64]: logits, ids (padding rows included).
    pub cand: (DeviceBuffer<f32>, DeviceBuffer<i32>),
    /// Draft candidates [MAX_SEQ][64].
    pub dcand: (DeviceBuffer<f32>, DeviceBuffer<i32>),
    rows: DeviceBuffer<SampleRow>,
    drows: DeviceBuffer<SampleRow>,
    identity: DeviceBuffer<u32>,
    /// sample_accept's output: round t at [(t % RING_DEPTH) * n_seqs + s].
    pub ring: HostBuffer<SampleOut>,
    /// Draft tokens as they are sampled: [s * DRAFT_RING + j], -1 until drafted, and at
    /// [n_seqs * DRAFT_RING] the round they belong to (PLE draft-time prefetch).
    pub draft_ring: HostBuffer<i32>,
    /// The next round's rows, written at the end of each round (tag last).
    pub next: HostBuffer<NextRound>,
    /// Slots of [`NextRound`], round t in slot t % len, for a graph whose rounds do not wait for the host. There [`next`](Self::next) can hold
    /// round t + 1 before the host has read round t. The caller launches [`names::ROUND_PUBLISH`] into the round's slot behind each graph.
    /// None (the default): rounds wait for the host's table, and [`next`](Self::next) is enough.
    pub rounds: Option<HostBuffer<NextRound>>,
    /// Per-sequence draft depth caps, read by each round's commit (the cost
    /// model writes them between or during rounds).
    pub caps: HostBuffer<u32>,
    /// Per-sequence token budget: the tokens lane s may emit since its
    /// start, 0 for no limit; round_copy copies no more than the budget leaves
    /// (copied drafts + the bonus token). Written before the lane's start op.
    pub room: HostBuffer<u32>,
    /// Device stop: per lane, nonzero to stop it on the device in the round
    /// that emits one of its [`stop_ids`](Self::stop_ids) or reaches its
    /// [`room`](Self::room), so its state ends exactly at its committed length.
    /// Written before the lane's start op.
    pub dstop_on: HostBuffer<u32>,
    /// [MAX_SEQ][STOP_IDS] stop token ids for the device stop, -1 unused.
    pub stop_ids: HostBuffer<i32>,
    /// Device timestamps (ns): round t at [(t % RING_DEPTH) * 4 + {0: start, 1: after accept, 2: end}].
    pub log: HostBuffer<u64>,
    pub n_seqs: usize,
    pub vocab: i32,
    /// Where `sample_prep` reads the forward's candidates (logits, ids) [R][64]:
    /// [`cand`](Self::cand) unless a forward writes its own buffers.
    pub cand_src: (u64, u64),
    /// Set when `draft_init` already produces draft 0's candidates (the MTP
    /// catch-up): the loop's first pass then skips `draft`.
    pub draft_step0_in_init: bool,
    /// Lane ops from the host (round_lanes applies them at the end of a round).
    pub mailbox: HostBuffer<Mailbox>,
    /// Per lane: the last gated op whose prefill has run (written on the stream).
    pub gate: DeviceBuffer<u32>,
    /// Ops posted so far.
    pub posted: u32,
    /// Where `round_logprobs` reads each verify row's log-sum-exp ([R] f32);
    /// 0: no logprobs (the kernel is not captured).
    pub lse_src: u64,
    /// round_logprobs' output, as [`ring`](Self::ring).
    pub lp_ring: HostBuffer<SampleLogprobs>,
    /// The forward's full logits [R][vocab] for sample_prep / sample_accept
    /// (rows whose mask leaves too few candidates); 0: none.
    pub full_src: u64,
    /// Per lane: the token mask for its next token (bit set = allowed), and
    /// mask_seq = tokens emitted + 1 once the mask is current (host-mapped).
    pub lane_masks: HostBuffer<u32>,
    pub mask_seq: HostBuffer<u32>,
    mask_rows: DeviceBuffer<u32>,
    mask_dirty: DeviceBuffer<u32>,
    /// The draft confidence stop written by the next reset: a draft after the
    /// first whose top-1 probability under the draft head is below it is
    /// dropped and ends that sequence's drafting for the round (this needs the
    /// draft callback to launch round_draft_conf). 0: off.
    pub conf_stop: f32,
    /// Rows the captured graph covers (the `max_rows` given to `capture`),
    /// written by the next reset: round_prep trims drafts to fit. 0: [`DEFAULT_ROWS`].
    /// Above [`EXACT_ROWS`] the graph has padded tiers ([`RowTiers`]), and this must
    /// equal `capture`'s `max_rows`.
    pub max_rows: u32,
    /// Debug padding written by the next reset ([`pad_min_env`], [`RowTiers::pad_min`]).
    pub pad_min: u32,
    /// RoundState::flags written by the next reset (default-off
    /// runtime switches), from DGX_COPY_FIRST as an integer: 1 = FLAG_COPY_FIRST, 3 = also
    /// FLAG_COPY_REMAINDER.
    pub flags: u32,
    /// RoundState::shadow_min_len written by the next reset, from DGX_COPY_SHADOW_MIN_LEN (default 0: off).
    pub shadow_min_len: u32,
    /// RoundState::shadow_min_emit written by the next reset, from DGX_COPY_SHADOW_MIN_EMIT (default 0: off).
    pub shadow_min_emit: u32,
    /// RoundState::sampled_min_len written by the next reset, from DGX_COPY_SAMPLED_MIN_LEN (default 0: off).
    pub sampled_min_len: u32,
    /// RoundState's copy-draft settings written by the next reset ([`CopyTuning::from_env`]).
    pub copy_tuning: CopyTuning,
    /// Copy drafts, captured after the commit when set. None: the graph is
    /// the MTP-only round.
    pub copy: Option<CopyRound>,
    /// Whether the captured graph has a drafter (the default). False: the draft loop holds [`names::ROUND_DRAFT_CONTINUE`]
    /// alone and never runs, so the greatest depth must be 0. A build without `mtp_draft_pick` needs it.
    pub drafter: bool,
    /// With [`drafter`](Self::drafter) false: `draft` fills the body of the loop, which runs once. It has to give all drafts of all sessions at once, in
    /// the form of round_copy, and leave no session active; round_draft_continue then ends the loop. False: the default.
    pub whole_drafts: bool,
}

struct K {
    prep: Function,
    commit: Function,
    publish: Function,
    cont: Function,
    stamp: Function,
    sample_prep: Function,
    accept: Function,
    /// None without a drafter.
    pick: Option<Function>,
}

impl RoundBufs {
    pub fn new(ctx: &Arc<Context>, n_seqs: usize, vocab: i32) -> dgx_gpu::Result<Self> {
        assert!((1..=MAX_SEQ).contains(&n_seqs));
        let z = |n: usize| -> dgx_gpu::Result<DeviceBuffer<f32>> {
            let mut b = DeviceBuffer::alloc(ctx, n)?;
            b.memset_u8(0)?;
            Ok(b)
        };
        let zi = |n: usize| -> dgx_gpu::Result<DeviceBuffer<i32>> {
            let mut b = DeviceBuffer::alloc(ctx, n)?;
            b.memset_u8(0)?;
            Ok(b)
        };
        let mut state = DeviceBuffer::<RoundState>::alloc(ctx, 1)?;
        state.memset_u8(0)?;
        let mut identity = DeviceBuffer::<u32>::alloc(ctx, MAX_SEQ)?;
        identity.copy_from_host(&(0..MAX_SEQ as u32).collect::<Vec<_>>())?;
        Ok(Self {
            state,
            params: DeviceBuffer::alloc(ctx, MAX_SEQ)?,
            cand: (z(MAX_ROWS * 64)?, zi(MAX_ROWS * 64)?),
            dcand: (z(MAX_SEQ * 64)?, zi(MAX_SEQ * 64)?),
            rows: DeviceBuffer::alloc(ctx, MAX_ROWS)?,
            drows: DeviceBuffer::alloc(ctx, MAX_SEQ)?,
            identity,
            ring: HostBuffer::alloc_zeroed(ctx, RING_DEPTH * n_seqs)?,
            draft_ring: HostBuffer::alloc_zeroed(ctx, n_seqs * DRAFT_RING + 1)?,
            room: HostBuffer::alloc_zeroed(ctx, MAX_SEQ)?,
            dstop_on: HostBuffer::alloc_zeroed(ctx, MAX_SEQ)?,
            stop_ids: {
                let mut b = HostBuffer::alloc_zeroed(ctx, MAX_SEQ * STOP_IDS)?;
                b.as_mut_slice().fill(-1);
                b
            },
            next: HostBuffer::alloc_zeroed(ctx, 1)?,
            rounds: None,
            caps: HostBuffer::alloc_zeroed(ctx, MAX_SEQ)?,
            log: HostBuffer::alloc_zeroed(ctx, RING_DEPTH * 4)?,
            n_seqs,
            vocab,
            draft_step0_in_init: false,
            cand_src: (0, 0),
            mailbox: HostBuffer::alloc_zeroed(ctx, 1)?,
            gate: {
                let mut g = DeviceBuffer::<u32>::alloc(ctx, MAX_SEQ)?;
                g.memset_u8(0)?;
                g
            },
            posted: 0,
            lse_src: 0,
            lp_ring: HostBuffer::alloc_zeroed(ctx, RING_DEPTH * n_seqs)?,
            full_src: 0,
            lane_masks: HostBuffer::alloc_zeroed(ctx, n_seqs * mask_words(vocab))?,
            mask_seq: HostBuffer::alloc_zeroed(ctx, MAX_SEQ)?,
            mask_rows: {
                let mut m = DeviceBuffer::<u32>::alloc(ctx, MAX_ROWS * mask_words(vocab))?;
                m.memset_u8(0xff)?;
                m
            },
            mask_dirty: {
                let mut m = DeviceBuffer::<u32>::alloc(ctx, MAX_ROWS)?;
                m.memset_u8(0)?;
                m
            },
            conf_stop: 0.0,
            max_rows: 0,
            flags: copy_flags_env(),
            pad_min: pad_min_env(),
            shadow_min_len: std::env::var("DGX_COPY_SHADOW_MIN_LEN").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0),
            shadow_min_emit: std::env::var("DGX_COPY_SHADOW_MIN_EMIT").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0),
            sampled_min_len: std::env::var("DGX_COPY_SAMPLED_MIN_LEN").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0),
            copy_tuning: CopyTuning::from_env(),
            copy: None,
            drafter: true,
            whole_drafts: false,
        })
    }

    /// Writes the copy-draft settings into a state the reset uploads. A zeroed state would have proven_den 0,
    /// which proves every copy, so both resets call this.
    fn put_copy_tuning(&self, st: &mut RoundState) {
        let t = &self.copy_tuning;
        st.copy_probe = t.probe;
        st.copy_mtp_reserve = t.mtp_reserve;
        st.copy_proven_num = t.proven_num;
        st.copy_proven_den = t.proven_den;
        st.copy_silent_rounds = t.silent_rounds;
        st.min_tier_rows = t.min_tier_rows;
    }

    /// The forward branches as the next reset sets them.
    pub fn tiers(&self) -> RowTiers {
        RowTiers { max_rows: self.max_rows, pad_min: self.pad_min }
    }

    /// Device address of a RoundState field.
    pub fn at(&self, offset: u64) -> u64 {
        self.state.device_ptr() + offset
    }

    /// Starts sequences: `last[s]` (the last prompt token) sits at position
    /// `len[s]`; `params[s]` its sampling parameters; `cap[s]` its depth cap.
    pub fn reset(&mut self, params: &[SampleSeq], last: &[i32], len: &[u32], cap: &[u32], max_depth: u32, stop: f32) -> dgx_gpu::Result<()> {
        let n = self.n_seqs;
        assert!(params.len() == n && last.len() == n && len.len() == n && cap.len() == n);
        assert!(max_depth as usize <= MAX_DRAFT && cap.iter().all(|&c| c <= max_depth));
        let mut st = RoundState::zeroed();
        st.n_seqs = n as u32;
        st.max_depth = max_depth;
        st.stop = stop;
        st.conf_stop = self.conf_stop;
        st.max_rows = self.max_rows;
        st.pad_min = self.pad_min;
        st.flags = self.flags;
        st.shadow_min_len = self.shadow_min_len;
        st.shadow_min_emit = self.shadow_min_emit;
        st.sampled_min_len = self.sampled_min_len;
        self.put_copy_tuning(&mut st);
        st.len[..n].copy_from_slice(len);
        st.last_token[..n].copy_from_slice(last);
        st.lane_on[..n].fill(1);
        st.run[..n].fill(1);
        self.caps.as_mut_slice()[..n].copy_from_slice(cap);
        self.state.copy_from_host(std::slice::from_ref(&*st))?;
        self.params.copy_from_host(params)?;
        self.ring.as_mut_slice().fill(SampleOut::default());
        Ok(())
    }

    /// Starts with every lane off: lanes join through [`post`](Self::post).
    pub fn reset_lanes(&mut self, max_depth: u32, stop: f32) -> dgx_gpu::Result<()> {
        assert!(max_depth as usize <= MAX_DRAFT);
        let mut st = RoundState::zeroed();
        st.n_seqs = self.n_seqs as u32;
        st.max_depth = max_depth;
        st.stop = stop;
        st.conf_stop = self.conf_stop;
        st.max_rows = self.max_rows;
        st.pad_min = self.pad_min;
        st.flags = self.flags;
        st.shadow_min_len = self.shadow_min_len;
        st.shadow_min_emit = self.shadow_min_emit;
        st.sampled_min_len = self.sampled_min_len;
        self.put_copy_tuning(&mut st);
        self.state.copy_from_host(std::slice::from_ref(&*st))?;
        self.params.copy_from_host(&vec![SampleSeq::default(); self.n_seqs])?;
        self.caps.as_mut_slice().fill(0);
        self.ring.as_mut_slice().fill(SampleOut::default());
        self.mailbox.as_mut_slice()[0] = Mailbox::default();
        self.gate.memset_u8(0)?;
        self.posted = 0;
        // The published `applied` is the device's count before this reset; post() compares against it.
        // SAFETY: host-mapped memory; no round is in flight across a reset.
        unsafe { std::ptr::write_volatile(&mut (*self.next.as_mut_slice().as_mut_ptr()).applied, 0) };
        Ok(())
    }

    /// The soft row cap round_lanes applies from the next round it runs (32 or more, under the graph's cap; 0
    /// or under 32: off). Copied drafts are trimmed first; at 32 every round runs an exact body.
    pub fn set_soft_rows(&mut self, rows: u32) {
        let mb = self.mailbox.as_mut_slice().as_mut_ptr();
        // SAFETY: host-mapped memory; the device reads the word volatile and any value is valid.
        unsafe { std::ptr::write_volatile(&mut (*mb).soft_rows, rows) };
    }

    /// Posts a lane op (its `seq` is assigned here) and returns the seq.
    ///
    /// The seq only grows, and it does not wrap: its 32 bits last for 2^31 requests, each with a START and a STOP. At one
    /// request a second that is 68 years of one process.
    ///
    /// # Panics
    /// If [`MAILBOX_OPS`] ops are already unapplied: the new op would overwrite one the device has not read, and
    /// round_lanes would stop at that slot for good (RC47 item 1). A loud failure, never a silent stall.
    pub fn post(&mut self, mut op: LaneOp) -> u32 {
        // SAFETY: host-mapped memory the device publishes each round; a stale value only lowers `applied`.
        let applied = unsafe { std::ptr::read_volatile(&(*self.next.as_slice().as_ptr()).applied) };
        let unapplied = self.posted.saturating_sub(applied);
        assert!(
            (unapplied as usize) < MAILBOX_OPS,
            "RoundBufs::post: {unapplied} lane ops unapplied (posted {}, applied {applied}); the mailbox holds {MAILBOX_OPS}",
            self.posted
        );
        self.posted += 1;
        op.seq = self.posted;
        let mb = self.mailbox.as_mut_slice().as_mut_ptr();
        // SAFETY: host-mapped memory; the device reads an op only once `posted`
        // covers it, and `posted` is stored after a release fence.
        unsafe {
            std::ptr::write_volatile(&mut (*mb).ops[(op.seq as usize - 1) % MAILBOX_OPS], op);
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            std::ptr::write_volatile(&mut (*mb).posted, self.posted);
        }
        self.posted
    }

    /// Marks lane `lane`'s mask (written into [`lane_masks`](Self::lane_masks))
    /// current for its next token, after `emitted` tokens since its start.
    pub fn publish_mask(&mut self, lane: usize, emitted: u32) {
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        let m = self.mask_seq.as_mut_slice();
        // SAFETY: an aligned word in mapped memory the device only reads.
        unsafe { std::ptr::write_volatile(&mut m[lane], emitted + 1) };
    }

    /// Sets the per-sequence depth cap words ([`cap_word`]);
    /// each round reads them at its commit.
    pub fn set_caps(&mut self, cap: &[u32]) {
        let c = self.caps.as_mut_slice();
        for (i, &v) in cap.iter().enumerate() {
            // SAFETY: an aligned word in mapped memory the device only reads.
            unsafe { std::ptr::write_volatile(&mut c[i], v) };
        }
    }

    /// The next round's rows once round `t` has published them.
    pub fn next_round(&self, t: u32) -> Option<NextRound> {
        let slots = self.rounds.as_ref().unwrap_or(&self.next);
        // SAFETY: all slots of a mapped buffer, which the device alone writes.
        unsafe { published(slots.entry_ptr(0), slots.len(), t) }
    }

    /// Round `t`'s logprobs of sequence `s`'s emitted tokens, if current
    /// (with [`lse_src`](Self::lse_src) set).
    pub fn logprobs(&self, t: u32, s: usize) -> Option<SampleLogprobs> {
        let o = self.lp_ring.entry_ptr((t as usize % RING_DEPTH) * self.n_seqs + s);
        // SAFETY: a live entry of the mapped ring; the device alone writes it, the tag last.
        unsafe { tagged(o, &raw mut (*o).tag, t) }
    }

    /// What round `t` (1-based) gave sequence `s`, if its ring entry is current.
    pub fn output(&self, t: u32, s: usize) -> Option<SampleOut> {
        let o = self.ring.entry_ptr((t as usize % RING_DEPTH) * self.n_seqs + s);
        // SAFETY: as in `logprobs`.
        unsafe { tagged(o, &raw mut (*o).tag, t) }
    }

    /// The tokens round `t` (1-based) emitted for sequence `s`, if its ring entry is current.
    pub fn emitted(&self, t: u32, s: usize) -> Option<Vec<i32>> {
        self.output(t, s).map(|o| o.tokens().to_vec())
    }

    /// Diagnosis (census, debug-poison builds): the device address of `sample_prep`'s output rows
    /// ([`SampleRow`] x MAX_ROWS), for stream-ordered copies after a round.
    pub fn rows_ptr(&self) -> u64 {
        self.rows.device_ptr()
    }

    /// Diagnosis (poison_round_trace): the first `n` rows of `sample_prep`'s output from the last round to
    /// finish, copied synchronously. Read only when no round is in flight.
    pub fn read_rows(&self, n: usize) -> dgx_gpu::Result<Vec<SampleRow>> {
        Ok(self.rows.to_vec()?.into_iter().take(n).collect())
    }

    /// The sampler status (sample::STATUS_*) round `t` reported for sequence `s`, if its ring entry is current.
    pub fn status(&self, t: u32, s: usize) -> Option<i32> {
        self.output(t, s).map(|o| o.status)
    }

    /// Captures the round graph. `forward_a(stream, R)` (layer 0), `join(stream)`
    /// (outside the SWITCHes: the PLE wait node), `forward_b(stream, R)` (the
    /// rest, writing [`cand`](Self::cand)) for each branch's row count R
    /// ([`RowTiers::bodies`]: R = 0 ..= min(max_rows, 32), then the padded tiers,
    /// whose padding rows the forward computes but nothing reads), `draft_init(stream)` (after the
    /// commit, before the loop: e.g. the MTP's starting state) and
    /// `draft(stream)` (one draft step, writing [`dcand`](Self::dcand)) enqueue
    /// their work; `streams` are four non-capturing streams (outer, branch, loop
    /// body, IF body).
    #[allow(clippy::too_many_arguments)]
    pub fn capture(
        &self,
        module: &Arc<Module>,
        streams: [&Stream; 4],
        max_rows: usize,
        forward_a: &mut dyn FnMut(&Stream, usize),
        join: &mut dyn FnMut(&Stream),
        forward_b: &mut dyn FnMut(&Stream, usize),
        draft_init: &mut dyn FnMut(&Stream),
        draft: &mut dyn FnMut(&Stream),
    ) -> dgx_gpu::Result<Graph> {
        let f = |n: &std::ffi::CStr| module.function(n);
        let k = K {
            prep: f(names::ROUND_PREP)?,
            commit: f(names::ROUND_COMMIT)?,
            publish: f(names::ROUND_PUBLISH)?,
            cont: f(names::ROUND_DRAFT_CONTINUE)?,
            stamp: f(names::ROUND_STAMP)?,
            sample_prep: f(names::SAMPLE_PREP)?,
            accept: f(names::SAMPLE_ACCEPT)?,
            pick: self.drafter.then(|| f(names::MTP_DRAFT_PICK)).transpose()?,
        };
        assert!(max_rows <= MAX_ROWS, "{max_rows} rows above MAX_ROWS");
        assert!(
            max_rows <= EXACT_ROWS || self.max_rows as usize == max_rows,
            "a graph with padded tiers ({max_rows} rows) needs RoundBufs::max_rows = {max_rows}, have {}",
            self.max_rows
        );
        let bodies = RowTiers { max_rows: max_rows as u32, pad_min: 0 }.bodies();
        let [s, b, w, wi] = streams;
        // One thread per sequence (kernels/round.cu: "Grid 1 x RND_MAX_SEQ").
        let one = LaunchConfig::linear(1, MAX_SEQ as u32).with_pdl(true);
        let st = self.state.device_ptr();
        let (log, depth) = (self.log.device_ptr(), RING_DEPTH as u32);
        let (vocab, nc, null) = (self.vocab, MAX_CAND as i32, 0u64);
        let n = self.n_seqs as u32;
        s.begin_capture()?;
        unsafe {
            s.launch(&k.stamp, &one, &mut args![st, log, 0u32, depth])?;
            let (swa, swb) = (s.conditional_handle(0)?, s.conditional_handle(0)?);
            let (ha, hb, params) = (swa.0, swb.0, self.params.device_ptr());
            s.launch(&k.prep, &one, &mut args![st, params, ha, hb])?;
            let words = mask_words(self.vocab) as i32;
            let (lm, mr, md) = (self.lane_masks.device_ptr(), self.mask_rows.device_ptr(), self.mask_dirty.device_ptr());
            s.launch(&f(names::ROUND_MASK_ROWS)?, &LaunchConfig::linear(max_rows as u32, 256).with_pdl(true), &mut args![st, lm, mr, md, words])?;
            // Branch i runs bodies[i] rows (R up to 32, then the padded tiers); branch 0
            // (every lane off) only keeps the PLE handshake.
            for (i, body) in s.add_conditional(swa, CondKind::Switch(bodies.len() as u32))?.iter().enumerate() {
                b.begin_capture_into(body)?;
                forward_a(b, bodies[i]);
                b.end_capture_into()?;
            }
            join(s);
            for (i, body) in s.add_conditional(swb, CondKind::Switch(bodies.len() as u32))?.iter().enumerate() {
                let r = bodies[i];
                b.begin_capture_into(body)?;
                forward_b(b, r);
                if r == 0 {
                    b.end_capture_into()?;
                    continue;
                }
                let (cl, ci) = if self.cand_src.0 != 0 { self.cand_src } else { (self.cand.0.device_ptr(), self.cand.1.device_ptr()) };
                let (seqs, row_seq, rows) = (self.at(off!(seqs)), self.at(off!(row_seq)), self.rows.device_ptr());
                let (full, mask) = (self.full_src, self.mask_rows.device_ptr());
                b.launch(&k.sample_prep, &LaunchConfig::linear(r as u32, 512).with_pdl(true), &mut args![seqs, row_seq, cl, ci, nc, full, vocab, mask, rows])?;
                b.end_capture_into()?;
            }
            let q = SampleDraft {
                tokens: self.at(off!(vq_tok)),
                q_mode: 1,
                q_k: MAX_CAND as i32,
                q_ids: self.at(off!(vq_ids)),
                q_p: self.at(off!(vq_p)),
                ..Default::default()
            };
            let (seqs, rows, ne, lt, ring, tag) = (self.at(off!(seqs)), self.rows.device_ptr(), self.at(off!(n_emitted)), self.at(off!(last_token)), self.ring.device_ptr(), self.at(off!(round)));
            let (full, mask) = (self.full_src, self.mask_rows.device_ptr());
            s.launch(&k.accept, &LaunchConfig::linear(n, 512).with_pdl(true), &mut args![seqs, rows, q, full, vocab, mask, ne, lt, ring, tag, depth])?;
            if self.lse_src != 0 {
                let (cl, ci) = if self.cand_src.0 != 0 { self.cand_src } else { (self.cand.0.device_ptr(), self.cand.1.device_ptr()) };
                let (lse, lpr) = (self.lse_src, self.lp_ring.device_ptr());
                s.launch(&f(names::ROUND_LOGPROBS)?, &LaunchConfig::linear(n, 32).with_pdl(true), &mut args![st, cl, ci, lse, full, vocab, lpr, depth])?;
            }
            let wh = s.conditional_handle(0)?;
            let whh = wh.0;
            let (dring, caps) = (self.draft_ring.device_ptr(), self.caps.device_ptr());
            let (room, stop_ids, dstop_on) = (self.room.device_ptr(), self.stop_ids.device_ptr(), self.dstop_on.device_ptr());
            s.launch(&k.commit, &one, &mut args![st, whh, dring, caps, room, stop_ids, dstop_on])?;
            if let Some(c) = self.copy {
                let (ctx_max, ck, nb) = (c.ctx_max as i32, c.k as i32, c.nb_log2 as i32);
                let room = self.room.device_ptr();
                s.launch(&f(names::ROUND_COPY)?, &one, &mut args![st, whh, dring, c.hist, c.table, c.hlen, ctx_max, ck, nb, c.width, c.wide, c.c_min, c.seq_max, room])?;
            }
            draft_init(s);
            s.launch(&k.stamp, &one, &mut args![st, log, 1u32, depth])?;
            let body = s.add_conditional(wh, CondKind::While)?;
            w.begin_capture_into(&body[0])?;
            if k.pick.is_none() {
                // No drafter here, so no candidates either.
                if self.whole_drafts {
                    draft(w);
                }
            } else if self.draft_step0_in_init {
                // Pass 0 reuses draft_init's candidates (the MTP catch-up); later passes run the model.
                let ih = w.conditional_handle(0)?;
                let ihh = ih.0;
                w.launch(&f(names::ROUND_IF_STEP)?, &one, &mut args![st, ihh])?;
                let ib = w.add_conditional(ih, CondKind::If)?;
                wi.begin_capture_into(&ib[0])?;
                draft(wi);
                wi.end_capture_into()?;
            } else {
                draft(w);
            }
            if let Some(pick) = &k.pick {
                let (dseqs, ident, dl, di, drows) = (self.at(off!(draft_seqs)), self.identity.device_ptr(), self.dcand.0.device_ptr(), self.dcand.1.device_ptr(), self.drows.device_ptr());
                w.launch(&k.sample_prep, &LaunchConfig::linear(n, 512).with_pdl(true), &mut args![dseqs, ident, dl, di, nc, null, vocab, null, drows])?;
                let (step, dtok, dqi, dqp, din, cum, dring, stride) = (self.at(off!(step)), self.at(off!(draft_tok)), self.at(off!(draft_q_ids)), self.at(off!(draft_q_p)), self.at(off!(draft_in)), self.at(off!(cum_q)), self.draft_ring.device_ptr(), DRAFT_RING as i32);
                // Lanes that copied this round keep their drafts (round_copy).
                let skip = if self.copy.is_some() { self.at(off!(copy)) } else { null };
                w.launch(pick, &LaunchConfig::linear(n, 64).with_pdl(true), &mut args![dseqs, drows, step, dtok, dqi, dqp, din, cum, dring, stride, skip])?;
            }
            w.launch(&k.cont, &one, &mut args![st, whh])?;
            w.end_capture_into()?;
            let (mb, params, gate) = (self.mailbox.device_ptr(), self.params.device_ptr(), self.gate.device_ptr());
            let mseq = self.mask_seq.device_ptr();
            s.launch(&f(names::ROUND_LANES)?, &one, &mut args![st, mb, params, gate, mseq])?;
            let next = self.next.device_ptr();
            s.launch(&k.publish, &one, &mut args![st, next])?;
            s.launch(&k.stamp, &one, &mut args![st, log, 2u32, depth])?;
        }
        s.end_capture()
    }
}

/// The slot of round `t` among `slots`. With one slot every round writes the same block.
pub fn round_slot(t: u32, slots: usize) -> usize {
    t as usize % slots
}

/// The entry at `o` by value, if its tag is round `t`'s. The device writes the tag last, behind a system fence.
///
/// The fence keeps the reads of the rest behind the read of the tag. Without it the processor may take the rest from its
/// cache, as the round that had the entry before left it. Each kind of entry is read here, so each has its own fence.
///
/// # Safety
/// `o` points to a live entry and `tag` to its tag, both from the allocation and not from a shared reference. The writer puts
/// the tag in last, behind a fence. An entry that is written again while it is copied comes out mixed; how long it stands is
/// the writer's side of the matter.
unsafe fn tagged<T: Copy>(o: *mut T, tag: *mut u32, t: u32) -> Option<T> {
    use std::sync::atomic::{AtomicU32, Ordering, fence};
    // SAFETY: an aligned word of the entry. Atomic, because it may be written at this moment.
    if unsafe { AtomicU32::from_ptr(tag) }.load(Ordering::Relaxed) != t {
        return None;
    }
    fence(Ordering::Acquire);
    // SAFETY: the tag says that the writer is done. Volatile, because the writer is the device.
    Some(unsafe { std::ptr::read_volatile(o) })
}

#[cfg(test)]
mod tagged_tests {
    use std::cell::UnsafeCell;
    use std::sync::atomic::{AtomicU32, Ordering, fence};
    use std::time::{Duration, Instant};

    use super::{SampleOut, tagged};
    use crate::sample::MAX_OUT;

    #[test]
    fn an_entry_is_given_only_to_its_own_round() {
        let mut o = SampleOut { tag: 7, n_tokens: 2, status: 3, n_accepted: 1, ..Default::default() };
        o.tokens[..3].copy_from_slice(&[11, 12, 13]);
        let o = &raw mut o;
        let read = |t: u32| unsafe { tagged(o, &raw mut (*o).tag, t) };
        let got = read(7).unwrap();
        assert_eq!((got.tokens(), got.status, got.n_accepted), (&[11, 12][..], 3, 1));
        assert!(read(6).is_none() && read(7 + super::RING_DEPTH as u32).is_none());
    }

    /// Two entries that one thread writes and another reads.
    struct Ring([UnsafeCell<SampleOut>; 2]);
    // SAFETY: the threads below take turns by the tag and by `read`.
    unsafe impl Sync for Ring {}

    /// One thread writes entries in the device's order, the other reads each as soon as its tag is there. The reader has the
    /// entry's old words in its cache, so a read that runs ahead of the tag's gives them.
    ///
    /// The writer's words are atomic and its fence stands before the tag, so with the reader's fence the two threads have no data
    /// race, and the reader's plain reads are allowed. It shows the reader's half on the processor; the device's half is its own
    /// order of writes, which no test here can show.
    #[test]
    fn the_rest_of_an_entry_is_never_older_than_its_tag() {
        const ROUNDS: u32 = 1_000_000;
        let (ring, read) = (Ring([UnsafeCell::default(), UnsafeCell::default()]), AtomicU32::new(0));
        let (ring, read, t0) = (&ring, &read, Instant::now());
        let in_time = |t: u32| assert!(t0.elapsed() < Duration::from_secs(120), "round {t}: the other thread has stopped");
        let old = std::thread::scope(|threads| {
            threads.spawn(move || {
                for t in 1..=ROUNDS {
                    while read.load(Ordering::Acquire) + 2 <= t {
                        in_time(t);
                        std::hint::spin_loop();
                    }
                    let p = ring.0[t as usize % 2].get();
                    // SAFETY: aligned words of a live entry. The reader is through with round t - 2, and reads nothing of this
                    // entry but its tag until the tag is t.
                    let put = |word: *mut u32, v: u32| unsafe { AtomicU32::from_ptr(word) }.store(v, Ordering::Relaxed);
                    unsafe {
                        for j in 0..MAX_OUT {
                            put((&raw mut (*p).tokens[j]).cast(), t);
                        }
                        put((&raw mut (*p).n_tokens).cast(), 1 + t % MAX_OUT as u32);
                        put((&raw mut (*p).status).cast(), t);
                        fence(Ordering::Release);
                        put(&raw mut (*p).tag, t);
                    }
                }
            });
            let mut old = 0;
            for t in 1..=ROUNDS {
                let p = ring.0[t as usize % 2].get();
                let o = loop {
                    // SAFETY: a live entry; `tagged` reads the rest only under round t's tag.
                    if let Some(o) = unsafe { tagged(p, &raw mut (*p).tag, t) } {
                        break o;
                    }
                    in_time(t);
                    std::hint::spin_loop();
                };
                old += u32::from(o.status != t as i32 || o.n_tokens != 1 + t % MAX_OUT as u32 || o.tokens.iter().any(|&x| x != t as i32));
                read.store(t, Ordering::Release);
            }
            old
        });
        assert_eq!(old, 0, "of {ROUNDS} entries had words of an older round under the new tag");
    }
}

/// Round `t`'s word to the host, if its slot holds it. None before the round has ended, and for good once a later round has written the same slot.
///
/// # Safety
/// `slots` points to `n` live blocks, from the allocation and not from a shared reference.
unsafe fn published(slots: *mut NextRound, n: usize, t: u32) -> Option<NextRound> {
    // SAFETY: one of the `n` blocks; its tag is written last behind a system fence.
    unsafe {
        let p = slots.add(round_slot(t, n));
        tagged(p, &raw mut (*p).tag, t)
    }
}

#[cfg(test)]
mod published_tests {
    use super::{NextRound, round_slot};

    fn published(slots: &mut [NextRound], t: u32) -> Option<NextRound> {
        // SAFETY: all blocks of the slice.
        unsafe { super::published(slots.as_mut_ptr(), slots.len(), t) }
    }

    /// What the device does at the end of round `t`.
    fn end(slots: &mut [NextRound], t: u32) {
        let s = &mut slots[round_slot(t, slots.len())];
        (s.applied, s.tag) = (100 + t, t);
    }

    fn empty(n: usize) -> Vec<NextRound> {
        // SAFETY: plain integers; the device's memory starts as zeros too.
        (0..n).map(|_| unsafe { std::mem::zeroed() }).collect()
    }

    /// Two rounds end before the host looks. Rounds that do not wait for the host need slots: take 81 of Muse stopped here.
    #[test]
    fn two_rounds_that_end_before_the_host_looks() {
        let (mut one, mut many) = (empty(1), empty(8));
        for t in 1..=40 {
            for slots in [&mut one[..], &mut many[..]] {
                assert!(published(slots, 2 * t - 1).is_none() && published(slots, 2 * t).is_none(), "round {t}: read before its end");
                end(slots, 2 * t - 1);
                end(slots, 2 * t);
            }
            // With one block the first of the two is gone, however often the host asks.
            assert!((0..1000).all(|_| published(&mut one, 2 * t - 1).is_none()));
            assert_eq!([2 * t - 1, 2 * t].map(|t| published(&mut many, t).map(|n| (n.tag, n.applied))), [2 * t - 1, 2 * t].map(|t| Some((t, 100 + t))));
        }
    }
}

/// True if the device struct matches [`RoundState`]'s layout.
pub fn layout_matches_device(ctx: &Arc<Context>, module: &Arc<Module>, stream: &Stream) -> dgx_gpu::Result<bool> {
    // kernels/round.cu round_layout writes these 13 words, in this order.
    let mut out = DeviceBuffer::<i32>::alloc(ctx, 13)?;
    out.memset_u8(0)?;
    let p = out.device_ptr();
    unsafe { stream.launch(&module.function(names::ROUND_LAYOUT)?, &LaunchConfig::linear(1, 1), &mut args![p])? };
    stream.synchronize()?;
    let v = out.to_vec()?;
    let want = [
        size_of::<RoundState>() as u64,
        off!(draft_tok),
        off!(seqs),
        off!(tokens),
        off!(qsa_seqs),
        size_of::<SampleSeq>() as u64,
        off!(lane_on),
        off!(replay),
        off!(conf_stop),
        off!(copy),
        off!(dstop),
        off!(copy_probe),
        off!(min_tier_rows),
    ];
    Ok(v.iter().zip(want).all(|(&a, b)| a as u64 == b))
}

#[cfg(test)]
mod shadow_ref_tests {
    use super::{FLAG_COPY_FIRST, FLAG_COPY_PROBE, FLAG_COPY_SHADOW, FLAG_PROBE_GREEDY, FLAG_S2_COPY_ROWS, FLAG_S2_MIN_TIER, FLAG_SHADOW_GREEDY, RowReach, RowTiers, SHIPPED_FLAGS, SHIPPED_ROWS, row_reach, parse_round_rows, probe_lane, sampled_gate_drops, shadow_admits, shadow_emit_admits, shadow_lane, shadow_proves};

    /// History: 10 source tokens 0..10, then `emitted` appended at m0 = 10.
    fn hist(emitted: &[u32]) -> Vec<u32> {
        (0..10).chain(emitted.iter().copied()).collect()
    }

    #[test]
    fn fewer_than_2_compared_tokens_never_prove() {
        // Span of 8 from position 2 (tokens 2..10); the lane emitted 1 token that matches.
        assert!(!shadow_proves(&hist(&[2]), 2, 8, 10));
        // A 1-token span never proves either, however many tokens were emitted.
        assert!(!shadow_proves(&hist(&[2, 3, 4]), 2, 1, 10));
    }

    #[test]
    fn a_matching_prefix_of_two_thirds_proves() {
        assert!(shadow_proves(&hist(&[2, 3]), 2, 8, 10)); // 2 of 2
        assert!(shadow_proves(&hist(&[2, 3, 99]), 2, 8, 10)); // 2 of 3
        assert!(!shadow_proves(&hist(&[2, 99, 4]), 2, 8, 10)); // prefix 1 of 3
        assert!(shadow_proves(&hist(&[2, 3, 4, 5, 6, 7, 99]), 2, 8, 10)); // 6 of 7
        assert!(!shadow_proves(&hist(&[2, 3, 4, 99, 6, 7, 8]), 2, 8, 10)); // prefix 3 of 7
    }

    #[test]
    fn a_span_that_is_not_history_never_proves() {
        // At the history end: the emitted tokens would match themselves.
        assert!(!shadow_proves(&hist(&[5, 6, 7]), 10, 8, 10));
        // Past the history and past any context.
        assert!(!shadow_proves(&hist(&[5, 6, 7]), 40_000, 8, 10));
        assert!(!shadow_proves(&hist(&[5, 6, 7]), u32::MAX - 1, 8, 10));
        // A span that runs into this round's tokens counts only its history part: position 8 has 2 source tokens.
        assert!(!shadow_proves(&hist(&[8, 9, 8, 9]), 8, 8, 10)); // prefix 2 of 4 (source ends at m0)
    }

    #[test]
    fn nothing_emitted_or_no_room_in_the_history_never_proves() {
        assert!(!shadow_proves(&hist(&[]), 2, 8, 10));
    }

    #[test]
    fn the_length_gate_admits_matches_at_or_above_it_and_is_off_at_0() {
        assert!(shadow_admits(12, 0));
        assert!(!shadow_admits(23, 24));
        assert!(shadow_admits(24, 24));
        assert!(shadow_admits(32, 24));
        assert!(!shadow_admits(32, 33));
    }

    #[test]
    fn the_emit_gate_needs_7_emitted_tokens_at_7_and_is_off_at_0() {
        // A span that matches 6 of 6 emitted tokens, and 7 of 7: both prove without the gate.
        let (six, seven) = (hist(&[2, 3, 4, 5, 6, 7]), hist(&[2, 3, 4, 5, 6, 7, 8]));
        assert!(shadow_proves(&six, 2, 8, 10) && shadow_proves(&seven, 2, 8, 10));
        let proves = |h: &[u32], min_emit| shadow_proves(h, 2, 8, 10) && shadow_emit_admits(h.len() as u32 - 10, min_emit);
        assert!(!proves(&six, 7), "6 emitted tokens proved under the gate at 7");
        assert!(proves(&seven, 7), "7 emitted tokens did not prove under the gate at 7");
        assert!(proves(&six, 0) && proves(&hist(&[2, 3]), 0), "the gate at 0 is off");
        assert!(shadow_emit_admits(16, 7) && !shadow_emit_admits(0, 1));
    }

    #[test]
    fn greedy_only_shadow_skips_sampled_lanes_and_changes_nothing_for_greedy_ones() {
        let (shadow, sg) = (FLAG_COPY_FIRST | FLAG_COPY_PROBE | FLAG_COPY_SHADOW, FLAG_SHADOW_GREEDY);
        // Without the bit: every lane shadows, whatever its temperature (DGX_COPY_FIRST=63).
        for t in [0.0, 0.7, 1.0] {
            assert!(shadow_lane(shadow, t), "63 at temperature {t}");
        }
        // With it (127): greedy lanes as sample_accept decides greedy (<= 0, NaN) shadow; sampled lanes do not.
        for t in [0.0, -1.0, f32::NAN] {
            assert!(shadow_lane(shadow | sg, t), "127 at greedy temperature {t}");
        }
        for t in [1e-3, 0.7, 1.0] {
            assert!(!shadow_lane(shadow | sg, t), "127 shadowed a sampled lane at {t}");
        }
        // The bit never turns the shadow probe on by itself.
        assert!(!shadow_lane(FLAG_COPY_FIRST | FLAG_COPY_PROBE | sg, 0.0), "the bit without the shadow bit");
        assert!(!shadow_lane(FLAG_COPY_FIRST | FLAG_COPY_SHADOW | sg, 0.0), "the bit without the probe bit");
    }

    #[test]
    fn sampled_length_gate_drops_only_short_unproven_copies_on_non_probe_lanes() {
        let a2 = 255; // flags 255, written out: these tests must not follow the shipped default
        // Off at 0, whatever the lane.
        for t in [0.0, 0.7] {
            assert!(!sampled_gate_drops(a2, t, false, 9, 0), "gate 0 dropped a copy at temperature {t}");
        }
        // Flags 255 (`a2`): a sampled lane's unproven copy under the gate is dropped; at or above it, or once proven, it is not.
        assert!(sampled_gate_drops(a2, 0.7, false, 16, 17));
        assert!(!sampled_gate_drops(a2, 0.7, false, 17, 17));
        assert!(!sampled_gate_drops(a2, 0.7, true, 9, 17), "a proven sampled lane was gated");
        // Greedy lanes probe (and shadow) under flags 255: the sampled gate never sees them.
        for t in [0.0, -1.0, f32::NAN] {
            assert!(!sampled_gate_drops(a2, t, false, 9, 17), "A2 gated a greedy lane at {t}");
        }
        // Without FLAG_COPY_PROBE no lane probes, and no lane is ever proven: the gate applies to every copy.
        assert!(sampled_gate_drops(0, 0.0, false, 9, 17) && sampled_gate_drops(0, 0.7, false, 9, 17));
    }

    #[test]
    fn greedy_only_probe_leaves_sampled_lanes_as_without_the_probe_bit() {
        let a2 = FLAG_COPY_FIRST | FLAG_COPY_PROBE | FLAG_COPY_SHADOW | FLAG_SHADOW_GREEDY | FLAG_PROBE_GREEDY;
        // Greedy lanes (<= 0, NaN): probe and shadow exactly as without the bit (127).
        for t in [0.0, -1.0, f32::NAN] {
            assert!(probe_lane(a2, t) && shadow_lane(a2, t), "A2 at greedy temperature {t}");
            assert_eq!((probe_lane(a2, t), shadow_lane(a2, t)), (probe_lane(a2 & !FLAG_PROBE_GREEDY, t), shadow_lane(a2 & !FLAG_PROBE_GREEDY, t)));
        }
        // Sampled lanes: neither probe nor shadow, as with no probe bit at all (flags 15).
        for t in [1e-3, 0.7, 1.0] {
            assert!(!probe_lane(a2, t) && !shadow_lane(a2, t), "A2 probed or shadowed a sampled lane at {t}");
            assert!(probe_lane(a2 & !FLAG_PROBE_GREEDY, t), "127 still probes sampled lanes at {t}");
        }
        // The bit never turns probing on by itself.
        assert!(!probe_lane(FLAG_COPY_FIRST | FLAG_PROBE_GREEDY, 0.0), "the bit without the probe bit");
    }

    #[test]
    fn a_40_row_cap_has_one_padded_body_and_no_48_or_64() {
        assert_eq!(parse_round_rows("40"), Some(40));
        assert_eq!(parse_round_rows(" 48 "), Some(48));
        for v in ["39", "41", "56", "0", "x"] {
            assert_eq!(parse_round_rows(v), None, "DGX_ROUND_ROWS={v} accepted");
        }
        let t = RowTiers { max_rows: 40, pad_min: 0 };
        let mut want: Vec<usize> = (0..=32).collect();
        want.push(40);
        assert_eq!(t.bodies(), want, "33 exact bodies, then 40 only");
        assert_eq!(t.pick(32), (32, 32));
        assert_eq!(t.pick(33), (33, 40));
        assert_eq!(t.pick(40), (33, 40));
    }

    #[test]
    fn row_reach_refuses_the_min_tier_bit_with_a_40_row_cap() {
        // Flags 127 with a 40-row cap: rows above 32 are copies only, and S2_MIN_TIER trims 33..40 back to 32.
        assert_eq!(row_reach(127, 40, true), RowReach::MinTierHidesCap);
        assert_eq!(row_reach(FLAG_S2_COPY_ROWS | FLAG_S2_MIN_TIER, 40, true), RowReach::MinTierHidesCap);
        // 119 (127 without S2_MIN_TIER) at 40, 255 at 64, every flag off at 32, and 15 at 64 reach their caps.
        for (f, cap) in [(119, 40), (255, 64), (0, 32), (15, 64), (255, 48), (SHIPPED_FLAGS, SHIPPED_ROWS)] {
            assert_eq!(row_reach(f, cap, true), RowReach::Full, "{f}/{cap}");
        }
        // Without S2_COPY_ROWS, MTP drafts may use rows above 32, so S2_MIN_TIER alone hides nothing.
        assert_eq!(row_reach(FLAG_S2_MIN_TIER, 40, true), RowReach::Full);
        // A 32-row cap has nothing above 32 to hide.
        assert_eq!(row_reach(255, 32, true), RowReach::Full);
        assert_eq!(row_reach(255, 32, false), RowReach::Full);
        // Copy drafts off: rows above 32 are for copies only, so none is used.
        assert_eq!(row_reach(255, 64, false), RowReach::CopyOffHidesCap);
        assert_eq!(row_reach(0, 64, false), RowReach::Full);
    }
}
