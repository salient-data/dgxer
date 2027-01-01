//! The engine thread's round loop (see the crate docs).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, mpsc as std_mpsc};

use dgx_engine::round_forward::{LaneEvents, MultiRound};
use dgx_engine::{Engine as Gpu, SNAP_EVERY, snap_boundaries};
use dgx_sched::lane::{LaneParams, MAX_LANES, Mailbox};
use dgx_sched::quantum::{LayerKind, LayerModel, Layout, Pacer, PassCursor, PlanConfig, QsaCut, TableWait};
use dgx_sched::sched::{AdmitError, Config, Scheduler, round_tokens};
use dgx_server::engine::{EngineEvent, FinishReason, GenerateRequest, QueueLimits, RequestId, SamplingParams, WaitTicket};
use dgx_server::grammar::{GrammarMatcher, failure_event};
use dgx_spec::round::{ERR_CATCHUP, ERR_ROWS, LERR_CATCHUP, LERR_NO_TOKEN, LERR_NONFINITE};
use dgx_spec::sample::SampleSeq;
use tokio::sync::mpsc;

use crate::admit_gate::{AdmitGate, Mark, PARK, Wake, gather, park};
use crate::lanes_soon::{LaneCount, LaneWait, wanted};
use crate::pictures::{ReqMedia, Seen, Sight, gives_way};
use crate::tower::{GpuTower, OnStream};
use crate::robust::Robust;
use crate::sample::{self, Rng};
#[cfg(dgx_muse)]
use crate::text_first::{LOOK_LIMIT, LaneText, TextFirst, piece_first};

/// DGX_SERVE_DEBUG=1: a line per admission, pass, start, finished round and stop.
fn debug() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("DGX_SERVE_DEBUG").is_some())
}

/// DGX_KV_TRACE=1: a `[kv]` line with the KV page pool's state at each admission, each lane release and the first
/// admission refused for pages (AdmitError::NoPages) of a run of refusals. Separate from DGX_SERVE_DEBUG.
fn kv_trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("DGX_KV_TRACE").is_some())
}

/// DGX_ADMIT_TRACE=1 (measurement only): an `[admit]` line each time the request at the front of the wait
/// queue starts waiting for a new reason (see [`admit_skip_line`]) and one per admission (see [`admit_line`]).
/// Unset: no line and no clock read. Separate from DGX_SERVE_DEBUG and DGX_KV_TRACE, whose lines it leaves unchanged.
fn admit_trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("DGX_ADMIT_TRACE").is_some())
}

/// DGX_PICTURE_TRACE=1 (measurement only): the `[worker]` lines about pictures without the other ones of DGX_SERVE_DEBUG: a
/// request that starts to wait for the vision tower, each picture that the tower is given, and a request whose pictures are
/// all read. One thread writes them, so their order is the order of the events.
fn picture_trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| debug() || std::env::var_os("DGX_PICTURE_TRACE").is_some())
}

/// How long admission keeps backfilling later requests ahead of a front request that waits for KV pages.
const BACKFILL_WINDOW: std::time::Duration = std::time::Duration::from_secs(crate::KV_BACKFILL_WINDOW_S);

/// The one line a deferral logs when the front request is first refused for KV pages: its id and prompt, the
/// pages its admission needs (prompt and first promise), the free pages and the pages promised to running lanes, and how
/// long it has waited since it arrived.
fn kv_defer_line(id: RequestId, prompt: usize, need: usize, free: usize, promised: usize, waited_ms: u64) -> String {
    format!("[kv] deferral: req {id} ({prompt} tokens) waits for KV pages: needs {need}, free {free}, promised {promised}, waited {waited_ms} ms")
}

/// The deferral of the queue's front request for KV pages, and its bounded backfill, as a state machine with
/// the clock passed in (`now`), so its rules are tested on the CPU with a fake clock. The worker logs the lines it
/// returns and mirrors `wait` into the engine's counts (`/health`, `/metrics`).
#[derive(Debug, Default)]
struct KvDeferral {
    /// The front request admission refused for pages, and the time of its first refusal.
    wait: Option<(RequestId, std::time::Instant)>,
    /// The deferred front request for which backfill has stopped (it waited [`BACKFILL_WINDOW`]).
    stopped: Option<RequestId>,
}

/// What a refusal of the front request decided: the lines to log, whether a deferral started (the counts take its
/// id), and whether backfill may admit a later request ahead of it.
#[derive(Debug, PartialEq)]
struct Refusal {
    lines: Vec<String>,
    started: bool,
    backfill: bool,
}

impl KvDeferral {
    /// The front request `id` was refused for pages at `now`. The first refusal of a request starts its deferral and
    /// logs `defer_line()`; backfill stays open until it has waited [`BACKFILL_WINDOW`], then stops (logged once).
    fn refused(&mut self, id: RequestId, now: std::time::Instant, defer_line: impl FnOnce() -> String) -> Refusal {
        let mut lines = Vec::new();
        let (since, started) = match self.wait {
            Some((w, t)) if w == id => (t, false),
            _ => {
                lines.push(defer_line());
                self.wait = Some((id, now));
                self.stopped = None;
                (now, true)
            }
        };
        let backfill = now.duration_since(since) < BACKFILL_WINDOW;
        if !backfill && self.stopped != Some(id) {
            lines.push(format!("[kv] backfill stopped: req {id} has waited {} s for KV pages; no request is admitted ahead of it", BACKFILL_WINDOW.as_secs()));
            self.stopped = Some(id);
        }
        Refusal { lines, started, backfill }
    }

    /// Request `id` (`prompt` tokens) was admitted from queue position `idx` at `now`: a backfill line when it went
    /// ahead of a deferred front (idx > 0), the deferral's end when it is the deferred request. The bool: the
    /// deferral ended (the counts drop it).
    fn admitted(&mut self, id: RequestId, prompt: usize, idx: usize, now: std::time::Instant) -> (Option<String>, bool) {
        match self.wait {
            Some((w, t)) if idx > 0 => (Some(format!("[kv] backfill: req {id} ({prompt} tokens) admitted ahead of req {w}, which has waited {} ms for KV pages", now.duration_since(t).as_millis())), false),
            Some((w, t)) if w == id => {
                self.wait = None;
                self.stopped = None;
                (Some(format!("[kv] deferral end: req {w} admitted after {} ms waiting for KV pages", now.duration_since(t).as_millis())), true)
            }
            _ => (None, false),
        }
    }

    /// The queue's front is now `front`: a deferral whose request is no longer there (cancelled, expired or failed)
    /// ends. Returns its line.
    fn front_is(&mut self, front: Option<RequestId>) -> Option<String> {
        let (w, _) = self.wait?;
        if front == Some(w) {
            return None;
        }
        self.wait = None;
        self.stopped = None;
        Some(format!("[kv] deferral end: req {w} left the queue while waiting for KV pages"))
    }

    /// When backfill closes for the deferred front request; None once it has, or with no deferral.
    fn backfill_end(&self) -> Option<std::time::Instant> {
        self.wait.filter(|&(w, _)| self.stopped != Some(w)).map(|(_, t)| t + BACKFILL_WINDOW)
    }
}

/// DGX_ADMIT_TRACE's skip line: request `id` (a prompt of `n` tokens, waiting `waited_ms`) stays queued for `why`.
/// `rows` of `budget` are the open packed pass's rows so far; `need` is what the fit check charges the prompt (its
/// full length less the token the first round feeds, before any prefix-cache lookup).
#[allow(clippy::too_many_arguments)]
fn admit_skip_line(id: u64, why: &str, n: usize, waited_ms: u64, rows: usize, budget: usize, busy: usize, waiting: usize) -> String {
    format!("[admit] skip req {id} {why}: prompt {n} tokens, need {} rows, pass rows {rows} of {budget}, waited {waited_ms} ms, lanes busy {busy}, waiting {waiting}", n.saturating_sub(1))
}

/// DGX_ADMIT_TRACE's admission line: the prompt's tokens, the rows restored from the prefix cache, the rows left to
/// prefill, and the time from submission to admission.
fn admit_line(id: u64, lane: usize, n: usize, restored: usize, rows: usize, waited_ms: u64) -> String {
    format!("[admit] admit req {id} lane {lane}: prompt {n} tokens, restored {restored}, prefill rows {rows}, waited {waited_ms} ms")
}

macro_rules! dbg_line {
    ($($a:tt)*) => {
        if debug() {
            eprintln!("[worker] {}", format!($($a)*));
        }
    };
}

macro_rules! picture_line {
    ($($a:tt)*) => {
        if picture_trace() {
            eprintln!("[worker] {}", format!($($a)*));
        }
    };
}
use crate::{Counts, Msg};

#[derive(Debug, Clone, Copy)]
pub struct WorkerConfig {
    /// Prefill work per decode round while other lanes decode, in row-layers (a
    /// layer of an n-row pass costs n); a pass always gets at least one layer per
    /// round. 8192: an 8K prompt delays each round by one layer, a short prompt
    /// prefills within a round.
    pub prefill_rows_per_round: usize,
    /// Prefill-first (this struct's default; the server's default is [`SERVER_PREFILL_FIRST`]): an open prompt's passes run to their end even
    /// while other lanes decode, so a long prompt prefills at its solo speed and the
    /// decoding lanes stall meanwhile. Off: the pass interleaves with decode rounds by
    /// `prefill_rows_per_round` (`--prefill-interleave`). Either way the schedule
    /// does not depend on what the engine served before.
    pub prefill_first: bool,
    /// Most prompt rows in one layer-major pass (a longer prompt takes several,
    /// each ending on a snapshot boundary); bounds the pass buffers.
    pub pass_rows: usize,
    /// Speculative multi-lane rounds (MTP drafts, device sampling); None decodes
    /// one token per lane per round with [`Gpu::step`] and host sampling.
    pub spec: Option<SpecConfig>,
    /// Batch admission (speculative rounds only): when no pass is open, admit
    /// every waiting prompt that gets a lane and fits in one pass, up to
    /// `pass_rows` rows together, and prefill them in one packed pass
    /// ([`Gpu::prefill_begin_packed`]). Off: one prompt per pass.
    pub pack_admission: bool,
    /// With `pack_admission`: after waking from idle, how long to wait for more
    /// requests before admitting, so that a burst arriving a few milliseconds
    /// apart packs into one pass.
    pub admit_window: std::time::Duration,
    /// Test hook (serve_check `multipass`): when a pass ends while lanes decode and
    /// the prompt needs another pass, drain the rounds in flight before opening it.
    /// The next pass then opens with no round queued, so a round pumped before its
    /// PLE layer is enqueued would launch every time (and hang the rounds).
    pub drain_at_pass: bool,
    /// After a pass starts lanes, keep two rounds queued (not one) until the round
    /// after the one that applies their START ops is launched, even while a request
    /// waits. A started lane first runs in that second round. With one round queued,
    /// the next pass opens behind the op round alone, and the lanes' first round
    /// runs after that whole pass on the GPU (their first token a pass
    /// late). A pass still opens with at most one round queued ([`Worker::admit`]).
    /// Default off (`first_round_ahead`).
    pub first_round_ahead: bool,
    /// The waiting queue's bound and timeout (`DGX_MAX_WAITING`,
    /// `DGX_QUEUE_TIMEOUT_S`): [`crate::CudaEngine::submit`] fails over the bound,
    /// and the worker ends a request still waiting past the timeout.
    pub queue: QueueLimits,
    /// The sampled vocabulary (`dgx_server::sampled_vocab`: the tokenizer's ids without its reserved ones): the host sampler
    /// (`--no-spec`) never chooses or reports an id at or above it. The logits row is `dgx_engine::VOCAB` wide, which
    /// is more. The default is `dgx_engine::VOCAB`, which excludes nothing; dgx-serve-cuda sets it to the same value
    /// as the engine's `Options::real_vocab`.
    pub real_vocab: usize,
    /// With `prefill_first` off: milliseconds of prefill GPU time enqueued between decode rounds, in pieces planned
    /// by [`dgx_sched::quantum::Pacer`] (a QSA layer of a one-prompt pass is cut between selection groups to fit).
    /// One grant per finished round, never banked. 0: off, and `prefill_rows_per_round` decides.
    pub prefill_quantum_ms: f64,
    /// Steps of the vision tower queued beside a decode round, in one batch, while a picture is read.
    pub vision_steps_per_round: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct SpecConfig {
    /// Deepest draft per lane and round; 2 rounds in flight must stay within
    /// the scheduler's page margin: 2 (max_depth + 1) <= ROUND_TOKENS.
    pub max_depth: u32,
    /// Confidence below which drafting stops.
    pub stop: f32,
    /// How each lane drafts while two or more run.
    pub batch: dgx_engine::round_forward::BatchDraft,
    /// RoPE base, for the draft head's table.
    pub rope_theta: f64,
    /// Every lane drafts `max_depth` deep (no cost model, no per-lane-count caps).
    /// Greedy output then does not depend on which lanes run together; with
    /// varying depth it can differ (a verify of k rows is not bit-identical to
    /// k verifies of one row).
    pub fixed_depth: bool,
    /// Cumulative draft stop ([`MultiRound::set_cum_stop`]): 0 is off.
    pub cum_stop: f32,
}

/// dgx-serve-cuda's default prefill mode on this build (settings `prefill_first` and `prefill_rows_per_round`):
/// Qwen4 builds interleave prefill with decode at 65536 row-layers per round (this cuts the decode
/// stall against prefill first). Qwen3.8 builds keep prefill
/// first and 8192 until their own check. [`WorkerConfig::default`] stays prefill first with 8192 on both models: it is
/// the library and test default, and the server sets both fields from its settings.
/// Muse builds interleave too, by time ([`SERVER_PREFILL_QUANTUM_MS`]).
// Only a test reads it: it compares the setting's default in config.rs with this value.
#[allow(dead_code)]
pub const SERVER_PREFILL_FIRST: bool = !dgx_shapes::IS_QWEN4 && !dgx_shapes::IS_MUSE;
/// dgx-serve-cuda's default of the setting `prefill_quantum_ms`. On Muse a pass at 260,000 tokens takes more than 4 s, so a fixed number of layers a round
/// cannot keep the other sessions' waits short.
// Only a test reads it: it compares the setting's default in config.rs with this value.
#[allow(dead_code)]
pub const SERVER_PREFILL_QUANTUM_MS: &str = if dgx_shapes::IS_MUSE { "500" } else { "0" };
/// With the prefill quantum: a pass's end runs directly behind its last piece, without a round between them. On Muse it is the drafter's keys, some 24 ms.
/// The other models give it a round of its own, because it can wait for the n-gram table.
const PASS_END_JOINS: bool = dgx_shapes::IS_MUSE;
/// See [`SERVER_PREFILL_FIRST`].
pub const SERVER_PREFILL_ROWS_PER_ROUND: usize = if dgx_shapes::IS_QWEN4 { 65536 } else { 8192 };

/// The default of the setting `vision_steps_per_round`, for each model on its own: 2 on Qwen4, where it was measured; one
/// step where it was not.
pub const fn vision_steps_default(model: dgx_shapes::Family) -> usize {
    use dgx_shapes::Family::{Muse, Qwen4, Qwen38};
    match model {
        Qwen4 => 2,
        Qwen38 | Muse => 1,
    }
}

impl Default for WorkerConfig {
    fn default() -> Self {
        Self { prefill_rows_per_round: 8192, prefill_first: true, pass_rows: 16384, spec: None, pack_admission: false, admit_window: std::time::Duration::from_millis(2), drain_at_pass: false, first_round_ahead: false, queue: QueueLimits::default(), real_vocab: dgx_engine::VOCAB, prefill_quantum_ms: 0.0, vision_steps_per_round: vision_steps_default(dgx_shapes::FAMILY) }
    }
}

/// The prefill quantum ([`WorkerConfig::prefill_quantum_ms`] above 0 with `prefill_first` off): pieces of the open
/// pass planned to a GPU-time budget, at most one piece per finished round.
struct PrefillQuantum {
    pacer: Pacer,
    /// A finished round (or, without rounds, a loop) granted one piece that has not run yet. A flag, not a count:
    /// grants never bank, so the decode lanes wait for at most one budget of prefill per round.
    grant: bool,
    /// Layers of the current piece still to enqueue; 0 between pieces.
    left: usize,
    /// The current piece cuts a QSA layer and ends at this selection row.
    row_end: Option<usize>,
    /// The current piece.
    open: Option<OpenPiece>,
    /// Enqueued pieces whose GPU time is not read yet, each with the event recorded after its last launch.
    timing: VecDeque<(OpenPiece, dgx_gpu::Event)>,
    /// Pass-end pieces measured since the last `prefill quantum:` line, and the largest of them in milliseconds.
    ends: usize,
    end_worst_ms: f64,
    /// Selection sub-chunks the engine ran with a QSA layer open before or after the call (a cut that happened).
    cut_calls: usize,
    /// The host time of the prompt's last pass end (lm_head row, MTP KV, the start of its lanes), in milliseconds.
    last_host_ms: f64,
    /// The smallest and largest scale the prompt's measured pieces were granted at.
    scale_span: Option<(f64, f64)>,
    /// The prompt's first [`FIRST_PIECES`] measured pieces, as its `prefill pacing:` line prints them.
    first: Vec<String>,
    /// An event that ended at a known wall time (unix seconds), at startup: it places a slow piece in time
    /// ([`Self::report_slow`]). The two clocks may drift apart by some parts per million. None: it could not be taken.
    clock: Option<(dgx_gpu::Event, f64)>,
}

/// The wall clock, in unix seconds.
fn unix_now() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

/// What a prefill-quantum piece is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PieceKind {
    /// Planned layers or a QSA layer's middle selection rows: its time feeds the pacer.
    Layers,
    /// The first or last chunk of a cut QSA layer, priced at a bound: its time is counted, not fed back.
    Bound,
    /// A pass's end (lm_head row, the MTP layer's KV) and the next pass's start through its PLE layer.
    End,
    /// The end of a prompt's last pass and the start of its lanes: when read, the prompt's line is printed.
    Last,
}

/// A measured piece above this many budgets prints a `prefill piece over budget:` line.
const SLOW_PIECE_BUDGETS: f64 = 1.2;

/// How many of a prompt's first pieces its `prefill pacing:` line lists: they run at the scale the last prompt left.
const FIRST_PIECES: usize = 3;

/// A prefill-quantum piece as it was granted.
struct OpenPiece {
    kind: PieceKind,
    /// Predicted time in milliseconds; 0 for a pass's end, which is not predicted.
    predicted_ms: f64,
    /// The part of `predicted_ms` that is an upper bound ([`dgx_sched::quantum::Piece::bound_ms`]).
    bound_ms: f64,
    /// The pacer's scale at the grant, which the rest of `predicted_ms` includes.
    scale: f64,
    /// Pieces enqueued before this one whose GPU time was not read yet at the grant.
    unread: usize,
    /// Position of the pass's first row, the layers of the piece, and its rows within the pass.
    pos0: usize,
    layers: std::ops::Range<usize>,
    rows: std::ops::Range<usize>,
    /// Recorded before the piece's first launch.
    start: dgx_gpu::Event,
}

impl PrefillQuantum {
    fn new(eng: &Gpu, pass_rows: usize, t_q_ms: f64) -> Self {
        let layout = Layout::new((0..eng.layer_count()).map(|l| if eng.layer_is_qsa(l) { LayerKind::Qsa } else { LayerKind::Gdn }).collect());
        // Only a prompt's first planned piece holds the table layer: a later pass runs it inside its end piece.
        let table = eng.table_layer().map(|layer| TableWait { layer, ms_per_row: TableWait::QWEN4_GB10_MS_PER_ROW });
        // A chunk as long as a pass: Muse's engine never cuts a layer.
        let (model, row_align) = if dgx_shapes::IS_MUSE { (LayerModel::MUSE_GB10, pass_rows) } else { (LayerModel::QWEN4_GB10, dgx_engine::PREFILL_SELECT_ROWS) };
        let cfg = PlanConfig { t_q_ms, pass_rows, row_align, cut: QsaCut::SelectGroups, table };
        let pacer = Pacer::new(layout, model, cfg);
        let clock = eng.stream_event().ok().and_then(|e| eng.stream.synchronize().ok().map(|()| (e, unix_now())));
        PrefillQuantum { pacer, grant: false, left: 0, row_end: None, open: None, timing: VecDeque::new(), ends: 0, end_worst_ms: 0.0, cut_calls: 0, last_host_ms: 0.0, scale_span: None, first: Vec::new(), clock }
    }

    /// Reads the finished pieces' GPU times without waiting for the rest: planned pieces feed the pacer, end
    /// pieces their own count, and a prompt's last piece prints its line.
    fn collect(&mut self) {
        while let Some((p, e)) = self.timing.front() {
            // A failed query (a sticky CUDA error the worker reports elsewhere) drops the sample.
            let ms = match e.query() {
                Ok(false) => break,
                Ok(true) => e.elapsed_ms_since(&p.start).ok().map(f64::from),
                Err(_) => None,
            };
            let Some((p, _)) = self.timing.pop_front() else { break };
            let kind = p.kind;
            if let Some(ms) = ms {
                self.report_slow(&p, ms);
                let (lo, hi) = self.scale_span.unwrap_or((p.scale, p.scale));
                self.scale_span = Some((lo.min(p.scale), hi.max(p.scale)));
                if self.first.len() < FIRST_PIECES && kind != PieceKind::Last {
                    self.first.push(format!("{ms:.1} ms {kind:?} at {:.3}", p.scale));
                }
            }
            match (kind, ms) {
                (PieceKind::Layers, Some(ms)) => self.pacer.observe_bounded(p.predicted_ms, p.bound_ms, p.scale, ms),
                (PieceKind::Bound, Some(ms)) => self.pacer.record(ms),
                (PieceKind::End, Some(ms)) => {
                    self.ends += 1;
                    self.end_worst_ms = self.end_worst_ms.max(ms);
                }
                _ => {}
            }
            if kind == PieceKind::Last {
                self.report(ms);
            }
        }
    }

    /// Two lines for a piece that took more than [`SLOW_PIECE_BUDGETS`] budgets: what it was, how it was priced and
    /// when its time was read (at or after its end); then when it ran.
    fn report_slow(&self, p: &OpenPiece, ms: f64) {
        let budget = self.pacer.config().t_q_ms;
        if ms <= SLOW_PIECE_BUDGETS * budget {
            return;
        }
        let now = unix_now();
        eprintln!(
            "prefill piece over budget: {ms:.1} ms, budget {budget} ms, kind {:?}, predicted {:.1} ms, scale at grant {:.3}, unread at grant {}, layers {}..{}, rows {}..{} of the pass at {}, read at unix {now:.3}",
            p.kind, p.predicted_ms, p.scale, p.unread, p.layers.start, p.layers.end, p.rows.start, p.rows.end, p.pos0
        );
        // A line of its own: log parsers match the line above to its end.
        if let Some((e, at)) = &self.clock
            && let Ok(since) = p.start.elapsed_ms_since(e)
        {
            let start = at + f64::from(since) / 1e3;
            eprintln!("prefill piece times: started at unix {start:.3}, ended at unix {:.3}", start + ms / 1e3);
        }
    }

    /// The `prefill quantum:` line of the prompt that just finished (`last_ms`: its last pass end's GPU time, if
    /// read), and its counts reset. Planned pieces, pass ends inside the prompt and the prompt's end are reported
    /// apart, so the end alone can be compared with the budget. A `prefill pacing:` line follows: the span of the
    /// scale over the prompt's grants, and its first pieces.
    fn report(&mut self, last_ms: Option<f64>) {
        let s = self.pacer.take_stats();
        eprintln!(
            "prefill quantum: budget {} ms, pieces {}, sub-chunks planned {} ran {}, forced {}, worst predicted {:.1} ms, worst measured {:.1} ms ({} measured), pass ends {} worst {:.1} ms, prompt end {} ms gpu {:.1} ms host, scale {:.3}",
            self.pacer.config().t_q_ms,
            s.pieces,
            s.qsa_chunks,
            self.cut_calls,
            s.forced,
            s.worst_predicted_ms,
            s.worst_measured_ms,
            s.observed,
            self.ends,
            self.end_worst_ms,
            last_ms.map_or("unread".to_string(), |ms| format!("{ms:.1}")),
            self.last_host_ms,
            self.pacer.scale()
        );
        self.ends = 0;
        self.end_worst_ms = 0.0;
        self.cut_calls = 0;
        self.last_host_ms = 0.0;
        if let Some((lo, hi)) = self.scale_span.take() {
            eprintln!("prefill pacing: scale at grants {lo:.3} to {hi:.3}, first pieces: {}", self.first.join(", "));
        }
        self.first.clear();
    }

    /// Forgets the current piece and any grant (a new prompt, a cancel, or the worker's reset).
    fn reset(&mut self) {
        self.grant = false;
        self.left = 0;
        self.row_end = None;
        self.open = None;
    }
}

struct Req {
    id: RequestId,
    prompt: Vec<u32>,
    params: SamplingParams,
    grammar: Option<GrammarMatcher>,
    tx: mpsc::UnboundedSender<EngineEvent>,
    emitted: u32,
    /// The tokens emitted so far (a cached completion's key).
    generated: Vec<u32>,
    rng: Rng,
    /// Where admission stores the prompt tokens restored from the prefix cache
    /// (the server's `cached_tokens`; [`dgx_server::engine::RequestHandle::cached_tokens`]).
    cached: Arc<AtomicUsize>,
    /// The request's place in the wait queue: held until admission takes it,
    /// dropped with the request if it never runs.
    ticket: Option<WaitTicket>,
    /// DGX_ADMIT_TRACE only: when the worker received the request (None with the trace off: no clock read).
    arrived: Option<std::time::Instant>,
    /// Admissions of this request refused for KV pages (DGX_KV_TRACE prints them).
    refusals: u64,
    /// The prompt's pictures.
    media: Option<Box<ReqMedia>>,
    /// What the client has been sent. None: a test's request.
    #[cfg(dgx_muse)]
    shown: Option<Arc<dgx_server::engine::Shown>>,
}

impl Req {
    fn new(id: RequestId, r: GenerateRequest, tx: mpsc::UnboundedSender<EngineEvent>, cached: Arc<AtomicUsize>, ticket: WaitTicket) -> Self {
        let seed = r.params.seed.unwrap_or(id.wrapping_mul(0x2545f4914f6cdd1d));
        let arrived = admit_trace().then(std::time::Instant::now);
        Self {
            id,
            prompt: r.prompt,
            params: r.params,
            grammar: r.grammar,
            tx,
            emitted: 0,
            generated: Vec::new(),
            rng: Rng::new(seed),
            cached,
            ticket: Some(ticket),
            arrived,
            refusals: 0,
            media: None,
            #[cfg(dgx_muse)]
            shown: None,
        }
    }

    fn end(&self, reason: FinishReason) {
        let _ = self.tx.send(EngineEvent::Finished(reason));
    }

    fn fail(&self, msg: String) {
        let _ = self.tx.send(EngineEvent::Error(msg));
    }

    /// The prompt as the prefix cache sees it, one id per token.
    fn key(&self) -> &[u32] {
        self.media.as_ref().map_or(&self.prompt, |m| &m.key)
    }

    fn holds_rows(&self) -> bool {
        self.media.as_ref().is_some_and(|m| m.holds_rows())
    }

    /// The request waited too long: it ends with [`EngineEvent::Unavailable`].
    fn expire(mut self) {
        dbg_line!("req {} timed out waiting", self.id);
        // Out of the count before the client hears of it.
        let msg = self.ticket.take().unwrap().timeout_message();
        let _ = self.tx.send(EngineEvent::Unavailable(msg));
    }

    /// Sends `tok`; returns why the request ends after it, if it does.
    fn emit(&mut self, tok: u32, logprobs: Option<dgx_server::engine::TokenLogprobs>) -> Option<FinishReason> {
        self.emitted += 1;
        self.generated.push(tok);
        if self.tx.send(EngineEvent::Token { id: tok, logprobs }).is_err() {
            return Some(FinishReason::Cancelled);
        }
        let p = &self.params;
        if !p.ignore_eos && p.stop_token_ids.contains(&tok) {
            Some(FinishReason::Stop)
        } else if self.grammar.as_ref().is_some_and(|g| g.is_stopped()) {
            Some(FinishReason::GrammarDone)
        } else if self.emitted >= p.max_tokens {
            Some(FinishReason::Length)
        } else {
            None
        }
    }
}

/// How a running lane decodes.
enum Kind {
    /// [`Gpu::step`] and host sampling: the token to feed next.
    Step { last: u32 },
    /// In the speculative rounds; `stopping` once its STOP op is posted:
    /// (op seq, whether it finished normally, so its prompt is cached).
    Round { stopping: Option<(u32, bool)> },
}

/// A lane generating: its sequence length so far (prompt and emitted tokens
/// known to the host) and how it decodes.
struct Running {
    req: Req,
    pos: usize,
    kind: Kind,
    /// The lane stops on the device at its stop tokens and budget, so a
    /// normal finish can cache its completion state.
    dstop: bool,
}

/// A prompt being prefilled: its lane and request, the next pass's start, where
/// prefill ends (the last prompt token is fed by the first round), and the
/// snapshot slots the scheduler gave it (position, slot).
struct Prefilling {
    lane: usize,
    req: Req,
    from: usize,
    end: usize,
    snapshots: Vec<(usize, u32)>,
    /// Rows of the open pass.
    pass_rows: usize,
    /// Cancelled inside a packed pass, which cannot drop one sequence: the
    /// request has ended, and its lane is released when the pass finishes.
    cancelled: bool,
    /// Restored up to its last token at admission (nothing prefilled): its prompt
    /// end is already cached, so DGX_PROMPT_SNAP takes no snapshot.
    restored_to_end: bool,
}

/// Fails every request still unread in the worker's channel with `msg` (its error event) and drops the cancels there;
/// returns how many requests it failed. For a PLE reader failure: requests sent while the worker was blocked (in a
/// long prefill, say) are still in the channel then, and would otherwise see their stream close with no event.
fn fail_unread(inbox: &std_mpsc::Receiver<Msg>, msg: &str) -> usize {
    fail_messages(std::iter::from_fn(|| inbox.try_recv().ok()), msg)
}

/// [`fail_unread`] for messages already taken from the channel.
fn fail_messages(msgs: impl IntoIterator<Item = Msg>, msg: &str) -> usize {
    let mut n = 0;
    for m in msgs {
        if let Msg::Submit(_, _, tx, _, _) = m {
            let _ = tx.send(EngineEvent::Error(msg.to_string()));
            n += 1;
        }
    }
    n
}

/// Fails the requests that have no lane yet: a follow-up that waits for its last turn's lane to stop is one of them.
fn fail_queued(reqs: impl IntoIterator<Item = Req>, msg: &str) {
    for r in reqs {
        r.fail(msg.to_string());
    }
}

/// Whether an open pass hands control back to the worker's loop between two pieces, beyond the yields to decode rounds.
///
/// `client_gone`: an open prompt's client has left or cancelled it, so the loop must cancel it before more of it runs.
/// With nothing decoding (`busy` false) nothing else interrupts a prompt, however long: then any message in the channel
/// is a reason too. The messages read here go to `early`, in order, which the loop handles before the channel's.
/// While lanes decode the channel is not read here, so the rounds' schedule does not depend on it.
fn called_away(inbox: &std_mpsc::Receiver<Msg>, early: &mut Vec<Msg>, busy: bool, client_gone: bool) -> bool {
    if !busy {
        early.extend(std::iter::from_fn(|| inbox.try_recv().ok()));
    }
    client_gone || !early.is_empty()
}

/// The first request in `waiting` past the queue timeout. A request joins the queue for a lane when its pictures are
/// ready, so an older one can stand behind a younger one. Without a timeout this reads no clock.
fn first_expired(waiting: &VecDeque<Req>) -> Option<usize> {
    waiting.iter().position(|r| r.ticket.as_ref().is_some_and(WaitTicket::expired))
}

fn front_expired(waiting: &VecDeque<Req>) -> bool {
    first_expired(waiting).is_some()
}

/// Whether an open prompt's client has gone, or has cancelled it and still holds the handle (`cancels`:
/// [`Counts::cancels`]), and the prompt is not yet marked cancelled. A prompt cancelled inside a packed pass stays open
/// until the pass ends; it counts once, or the pass would never go on.
fn client_gone(pf: &[Prefilling], cancels: &[RequestId]) -> bool {
    pf.iter().any(|p| !p.cancelled && (p.req.tx.is_closed() || cancels.contains(&p.req.id)))
}

struct Worker {
    /// The server's requests and cancels, in order. Read by the loop in [`run`]; drained by
    /// [`Worker::fail_everything`] on a PLE reader failure.
    inbox: std_mpsc::Receiver<Msg>,
    /// Messages an open pass has read from `inbox` ([`called_away`]); the loop in [`run`] handles them first.
    early: Vec<Msg>,
    eng: Gpu,
    sched: Scheduler,
    mb: Box<Mailbox>,
    mr: Option<MultiRound>,
    waiting: VecDeque<Req>,
    /// Requests whose pictures have no encoder rows yet, oldest first ([`crate::pictures`]). They join `waiting` when
    /// they have them.
    seeing: VecDeque<Req>,
    /// The vision tower. None: the engine takes no pictures.
    eyes: Option<Eyes>,
    lanes: Vec<Option<Running>>,
    /// The prompts of the open pass: one, or several in a packed pass (each
    /// then fits in that one pass). Empty: no pass open.
    pf: Vec<Prefilling>,
    /// Prefill row-layers the open pass may still enqueue before the next round.
    layer_credit: usize,
    /// The prefill quantum; None (the default) leaves the schedule to `layer_credit`.
    quantum: Option<PrefillQuantum>,
    /// Whether a piece of the open prompt waits until the other sessions have text to read ([`crate::text_first`]). None: off.
    #[cfg(dgx_muse)]
    text_first: Option<TextFirst>,
    /// Holds admission while the front request waits for KV pages and nothing has changed ([`AdmitGate`]).
    gate: AdmitGate,
    /// Holds a pass back for lanes that are about to go free ([`LaneWait`]).
    lane_wait: LaneWait,
    /// The front request's deferral for KV pages and its bounded backfill ([`KvDeferral`]).
    kv_defer: KvDeferral,
    /// DGX_ADMIT_TRACE: the (request, reason) of the last skip line, so a request logs once per reason change.
    admit_last: Option<(RequestId, &'static str)>,
    /// The round driver's next round when the counters were last published.
    counted_round: u32,
    /// With `first_round_ahead`: two rounds stay queued until this many rounds have
    /// been launched (set when a pass starts lanes). None: the usual rule.
    first_round_until: Option<u32>,
    /// DGX_SERVE_ROUND_TRACE=1: a line per poll that finished rounds (time, rounds,
    /// tokens per lane), for round-time analysis.
    trace: Option<std::time::Instant>,
    cfg: WorkerConfig,
    /// What /metrics and /health report about contained errors (shared with the server's threads).
    counts: Arc<Counts>,
    /// DGX_TURN_CACHE (on by default; =0 turns it off): a request that ends at a stop
    /// token or max_tokens caches its completion state in the prefix cache, so a
    /// follow-up turn that resends the conversation prefills only what is new
    /// (the cache matches by token prefix).
    turn_cache: bool,
    /// DGX_PROMPT_SNAP (opt-in; unset or 0: off, 1: on): when a prompt's prefill
    /// ends, its state at the prompt but its last token is cached as a completion, so an
    /// identical prompt sent again restores there and prefills nothing, instead of
    /// re-prefilling up to 2,047 rows from the deepest 2,048-token boundary.
    prompt_snap: bool,
    /// DGX_CACHE_INSERT_CHECK (setting `cache_insert_check`; on by default): a finished lane's pages and
    /// snapshot are scanned for non-finite values before the prefix cache takes them.
    insert_check: bool,
    /// Per lane: a finished lane waiting for its insert check ([`Worker::poll_inserts`]). Its pages and slot stay
    /// held, neither cached nor free, until the check answers.
    pending: Vec<Option<Pending>>,
    /// Per lane: a prompt-end snapshot (DGX_PROMPT_SNAP) waiting for its insert check, in the lane's second check slot.
    prompt_pending: Vec<Option<PromptPending>>,
    /// Per lane: a release that waits for the lane's prompt-end check (`Some(finished)`; [`release_or_defer`]).
    release_deferred: Vec<Option<bool>>,
    /// The event that the hang watch's next beat waits for, and when it was recorded ([`Worker::beat`]).
    marked: Option<(dgx_gpu::Event, std::time::Instant)>,
    /// Test builds only: the fault hooks.
    #[cfg(feature = "debug-poison")]
    debug: DebugHooks,
}

/// The vision tower and its schedule.
struct Eyes {
    sight: Sight,
    gpu: GpuTower,
}

impl Eyes {
    /// The schedule, and the tower on the engine's stream.
    fn split<'a>(&'a mut self, eng: &'a Gpu) -> (&'a mut Sight, OnStream<'a>) {
        (&mut self.sight, OnStream { gpu: &mut self.gpu, eng })
    }
}

/// The least time between two events of [`Worker::beat`].
const BEAT_EVERY: std::time::Duration = std::time::Duration::from_secs(1);

/// Test builds only (cargo feature `debug-poison`, never in a release image; the release BIN gate counts these
/// variable names at 0): one-shot fault hooks for the engine tests.
#[cfg(feature = "debug-poison")]
#[derive(Default)]
struct DebugHooks {
    /// DGX_DEBUG_POISON_LANE: the first request started in this lane gets NaN in its recurrent state before its first
    /// round (its sampler must fail it alone).
    poison_lane: Option<usize>,
    /// DGX_DEBUG_POISON_INSERT_LANE: the first turn that finishes in this lane gets NaN in its tail page before its
    /// insert check (the check must reject it).
    poison_insert_lane: Option<usize>,
    /// DGX_DEBUG_GLOBAL_ERROR_AFTER_TOKENS: once this many tokens have been delivered, the round state's error word is
    /// set (a device error with no lane: the worker must reset).
    global_after_tokens: Option<u64>,
    tokens: u64,
    /// DGX_DEBUG_HOLD_INSERT_MS: insert checks (finished turns and prompt ends) are not read before this long after
    /// they were enqueued ([`Worker::held`]).
    hold_insert: Option<std::time::Duration>,
    /// The page DGX_DEBUG_POISON_INSERT_LANE filled, and its lane: zeroed again after the reject.
    poisoned: Option<(usize, u32)>,
    /// DGX_DEBUG_POISON_NAN: `neg` (the default) poisons DGX_DEBUG_POISON_LANE with BF16 NaN 0xffff (sign bit set),
    /// `pos` with 0x7fc0.
    poison_negative: bool,
}

#[cfg(feature = "debug-poison")]
impl DebugHooks {
    fn from_env() -> anyhow::Result<Self> {
        fn var<T: std::str::FromStr>(name: &str) -> anyhow::Result<Option<T>> {
            match std::env::var(name) {
                Err(_) => Ok(None),
                Ok(v) => v.trim().parse().map(Some).map_err(|_| anyhow::anyhow!("{name}={v:?}: expected a non-negative integer")),
            }
        }
        let h = DebugHooks {
            poison_lane: var("DGX_DEBUG_POISON_LANE")?,
            poison_insert_lane: var("DGX_DEBUG_POISON_INSERT_LANE")?,
            global_after_tokens: var("DGX_DEBUG_GLOBAL_ERROR_AFTER_TOKENS")?,
            tokens: 0,
            hold_insert: var::<u64>("DGX_DEBUG_HOLD_INSERT_MS")?.map(std::time::Duration::from_millis),
            poisoned: None,
            poison_negative: match std::env::var("DGX_DEBUG_POISON_NAN").as_deref() {
                Err(_) | Ok("neg") => true,
                Ok("pos") => false,
                Ok(v) => anyhow::bail!("DGX_DEBUG_POISON_NAN={v:?}: expected neg or pos"),
            },
        };
        eprintln!(
            "debug-poison: hooks built in; poison lane {:?}, poison insert lane {:?}, global error after tokens {:?}, hold insert checks {:?}",
            h.poison_lane, h.poison_insert_lane, h.global_after_tokens, h.hold_insert
        );
        // A line of its own, so the hooks line above keeps its shape for the take's parser.
        eprintln!("debug-poison: poison lane NaN {}", if h.poison_negative { "negative (0xffff)" } else { "positive (0x7fc0)" });
        Ok(h)
    }
}

/// A finished lane whose state waits for its insert check before the prefix cache takes it.
struct Pending {
    id: RequestId,
    /// The tokens the insert keys on: the committed tokens of a cached turn, else the prompt.
    tokens: Vec<u32>,
    /// The finished request's prompt length (a prefix of `tokens`).
    prompt_len: usize,
    /// Some(slot): a cached turn (`finish_completion` with this snapshot, which the worker holds); None: the prompt
    /// alone (`finish`).
    snap: Option<u32>,
    /// A cached turn's pending GDN rows folded before its snapshot (for the "turn cache: ... cached" line).
    replay: u32,
    /// When the check was enqueued.
    started: std::time::Instant,
}

/// A prompt-end snapshot waiting for its insert check before the prefix cache takes it.
struct PromptPending {
    id: RequestId,
    /// The snapshot slot holding the lane's state at its prompt but the last token; the worker holds it.
    snap: u32,
    /// When the check was enqueued.
    started: std::time::Instant,
}

/// DGX_CACHE_INSERT_CHECK (setting `cache_insert_check`): unset, 1 or true (the default) scans a finished
/// lane's pages and snapshot for non-finite values before the prefix cache takes them; 0 or false inserts unchecked, as
/// before the check existed. Anything else is an error.
fn insert_check_from_env() -> anyhow::Result<bool> {
    let on = match std::env::var("DGX_CACHE_INSERT_CHECK") {
        Err(std::env::VarError::NotPresent) => true,
        Ok(v) => match dgx_model::parse_flag(&v) {
            Some(b) => b,
            None => anyhow::bail!("DGX_CACHE_INSERT_CHECK={v:?}: expected unset, 1, 0, true or false"),
        },
        Err(e) => anyhow::bail!("DGX_CACHE_INSERT_CHECK: {e}"),
    };
    eprintln!("dgx-serve-cuda: cache insert check {}", if on { "on" } else { "off" });
    Ok(on)
}

/// Whether a waiting prompt continues a conversation whose last turn's insert is pending: it shares with the pending
/// tokens at least the finished prompt's whole blocks (and at least one block). It then waits for the check rather than
/// admit as a cache miss (a recompute costs far more than the scan). A prompt that shares only a common system prompt with
/// it does not wait, unless the finished prompt has no whole block beyond that: then it waits for nothing it can use.
fn waits_for_pending(prompt: &[u32], pending: &[Option<Pending>]) -> bool {
    let block = dgx_sched::prefix::BLOCK;
    pending.iter().flatten().any(|p| {
        let need = (p.prompt_len / block * block).max(block);
        p.tokens.len() >= need && prompt.len() >= need && prompt[..need] == p.tokens[..need]
    })
}

/// Whether a waiting prompt continues a conversation whose last turn is not in the cache yet but soon will be: its insert
/// is pending ([`waits_for_pending`]), or its lane has yet to apply its STOP. The client gets the turn's last event before
/// that, so its next request can come first. A lane that caches nothing (cancelled, failed) is not waited for. Another
/// user's prompt with the same whole blocks waits as well, at most until the lane has stopped and its check has answered.
/// The wait ends: a posted STOP keeps rounds running until it is applied, and a worker reset frees the lane.
fn waits_for_turn(prompt: &[u32], pending: &[Option<Pending>], lanes: &[Option<Running>]) -> bool {
    let block = dgx_sched::prefix::BLOCK;
    waits_for_pending(prompt, pending)
        || ending(lanes).any(|r| {
            // The tokens that the turn will have in the cache: its prompt and all it generated but the last.
            let (key, out) = (r.req.key(), &r.req.generated);
            let need = (key.len() / block * block).max(block);
            prompt.len() >= need && key.len() + out.len() > need && prompt.iter().zip(key.iter().chain(out)).take(need).all(|(a, b)| a == b)
        })
}

/// The lanes as [`LaneWait`] counts them. `free`: those of the scheduler. A lane that ended holds one of three places: its
/// request waits for the STOP, its state for the check, or its release for the answer of its prompt end.
fn lane_count(free: usize, lanes: &[Option<Running>], pending: &[Option<Pending>], deferred: &[Option<bool>]) -> LaneCount {
    let stops = |r: &&Running| matches!(r.kind, Kind::Round { stopping: Some(_) });
    let stopping = lanes.iter().flatten().filter(stops).count();
    let checking = pending.iter().zip(deferred).filter(|(p, d)| p.is_some() || d.is_some()).count();
    LaneCount { free, stopping, checking, writing: lanes.iter().flatten().count() > stopping }
}

/// The lanes whose turn finished normally and whose STOP is not applied yet.
fn ending(lanes: &[Option<Running>]) -> impl Iterator<Item = &Running> {
    lanes.iter().flatten().filter(|r| matches!(r.kind, Kind::Round { stopping: Some((_, true)) }))
}

/// DGX_PROMPT_SNAP: unset or "0" off, "1" on; anything else is an error, so a typo cannot pass silently.
fn prompt_snap_from_env() -> anyhow::Result<bool> {
    let on = match std::env::var("DGX_PROMPT_SNAP").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("0") => false,
        Ok("1") => true,
        Ok(v) => anyhow::bail!("DGX_PROMPT_SNAP={v:?}: expected unset, \"0\" or \"1\""),
        Err(e) => anyhow::bail!("DGX_PROMPT_SNAP: {e}"),
    };
    eprintln!("dgx-serve-cuda: prompt-end snapshots {}", if on { "on (DGX_PROMPT_SNAP=1), keep-turns eviction on" } else { "off" });
    Ok(on)
}

/// DGX_SNAP_RETENTION (setting `snap_retention`): unset or "" the model's default
/// (Recent2 on every model: Qwen4 earlier, Qwen3.8 since v1.1), "lru", "recent2"; anything else is an error
/// (Retention::from_setting). DGX_PROMPT_SNAP=1 takes precedence. The log line's text is unchanged: block arm checks
/// anchor on "snapshot retention Lru|Recent2" at the line's end.
fn retention_from_env() -> anyhow::Result<dgx_sched::sched::Retention> {
    use dgx_sched::sched::Retention;
    let v = match std::env::var("DGX_SNAP_RETENTION") {
        Err(std::env::VarError::NotPresent) => None,
        Ok(v) => Some(v),
        Err(e) => anyhow::bail!("DGX_SNAP_RETENTION: {e}"),
    };
    let r = Retention::from_setting(v.as_deref(), retention_default()).map_err(anyhow::Error::msg)?;
    eprintln!("dgx-serve-cuda: snapshot retention {r:?}");
    Ok(r)
}

/// This build's snap_retention default: Recent2 on both models since v1.1 (Qwen3.8 was Lru before v1.1;
/// config::tests prints it, and the build script gates it per model).
pub(crate) fn retention_default() -> dgx_sched::sched::Retention {
    dgx_sched::sched::Retention::model_default(dgx_shapes::IS_QWEN4)
}

/// DGX_DECODE_PAGE_SWAP: unset, 1 or true (the default) lets a prefill-written
/// copy of a cached block replace a decode-written page; 0 or false keeps the first page, as before the page swap. Anything
/// else is an error.
fn decode_page_swap_from_env() -> anyhow::Result<bool> {
    let on = match std::env::var("DGX_DECODE_PAGE_SWAP") {
        Err(std::env::VarError::NotPresent) => true,
        Ok(v) => match dgx_model::parse_flag(&v) {
            Some(b) => b,
            None => anyhow::bail!("DGX_DECODE_PAGE_SWAP={v:?}: expected unset, 1, 0, true or false"),
        },
        Err(e) => anyhow::bail!("DGX_DECODE_PAGE_SWAP: {e}"),
    };
    eprintln!("dgx-serve-cuda: decode page swap {}", if on { "on" } else { "off" });
    Ok(on)
}

/// DGX_MUSE_TEXT_FIRST: unset, 1 or true (the default) lets a piece of a prompt wait until the other sessions have text to
/// read ([`crate::text_first`]); 0 or false is the order without that rule. Anything else is an error. A way back and a test's
/// control, not one of the server's settings. `pieces`: the prompt runs in timed pieces between rounds; else there is nothing
/// to order, and the rule is off.
#[cfg(dgx_muse)]
fn text_first_from_env(pieces: bool) -> anyhow::Result<Option<TextFirst>> {
    let on = match std::env::var("DGX_MUSE_TEXT_FIRST") {
        Err(std::env::VarError::NotPresent) => true,
        Ok(v) => match dgx_model::parse_flag(&v) {
            Some(b) => b,
            None => anyhow::bail!("DGX_MUSE_TEXT_FIRST={v:?}: expected unset, 1, 0, true or false"),
        },
        Err(e) => anyhow::bail!("DGX_MUSE_TEXT_FIRST: {e}"),
    };
    let rule = (on && pieces).then(TextFirst::default);
    eprintln!("dgx-serve-cuda: text first {}", if rule.is_some() { "on" } else { "off" });
    Ok(rule)
}

/// The lanes that decode for a client that reads a stream and is still there.
#[cfg(dgx_muse)]
fn lane_texts(lanes: &[Option<Running>]) -> Vec<LaneText> {
    let text = |(lane, r): (usize, &Option<Running>)| {
        let r = r.as_ref().filter(|r| matches!(r.kind, Kind::Round { stopping: None }) && !r.req.tx.is_closed())?;
        let (handled, seen) = r.req.shown.as_ref()?.look()?;
        Some(LaneText { lane, id: r.req.id, sent: r.req.emitted, handled, seen })
    };
    lanes.iter().enumerate().filter_map(text).collect()
}

/// DGX_HEALTH_CLEAN_ROUNDS: rounds that must finish with no device error after a worker reset before
/// /health stops saying degraded. Unset: 100; an integer from 1 to 1,000,000,000; anything else is an error.
fn health_clean_rounds_from_env() -> anyhow::Result<u32> {
    match std::env::var("DGX_HEALTH_CLEAN_ROUNDS") {
        Err(std::env::VarError::NotPresent) => Ok(crate::robust::DEFAULT_CLEAN_ROUNDS),
        Ok(v) => match v.trim().parse::<u32>() {
            Ok(n) if (1..=1_000_000_000).contains(&n) => Ok(n),
            _ => anyhow::bail!("DGX_HEALTH_CLEAN_ROUNDS={v:?}: expected an integer from 1 to 1000000000"),
        },
        Err(e) => anyhow::bail!("DGX_HEALTH_CLEAN_ROUNDS: {e}"),
    }
}

/// The worker's reset failed (a CUDA API error while recovering from a device error): the process exits with
/// [`crate::EXIT_WORKER_RESET_FAILED`] rather than serve on a context it cannot trust ([`Worker::stopped`]).
#[derive(Debug)]
pub(crate) struct ResetFailed(pub String);

impl std::fmt::Display for ResetFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "worker reset failed: {}", self.0)
    }
}

impl std::error::Error for ResetFailed {}

pub(crate) fn run(mut eng: Gpu, vision: Option<crate::Vision>, rx: std_mpsc::Receiver<Msg>, counts: Arc<Counts>, cfg: WorkerConfig) -> anyhow::Result<()> {
    let eyes = match vision {
        Some(v) => {
            let mut sight = Sight::new(eng.options().max_ctx, v.index, v.patches)?;
            sight.steps_per_round = cfg.vision_steps_per_round;
            Some(Eyes { sight, gpu: GpuTower::new(v.tower) })
        }
        None => None,
    };
    counts.robust.set_clean_rounds(health_clean_rounds_from_env()?);
    // Pass buffers for the longest pass, now: a reallocation later would wait for the stream.
    eng.prefill_reserve(cfg.pass_rows.min(eng.options().max_ctx))?;
    let (pages, ppl) = eng.kv_pages();
    anyhow::ensure!(eng.lanes() <= MAX_LANES, "{} engine lanes: the scheduler takes at most {MAX_LANES}", eng.lanes());
    let lanes = eng.lanes();
    let mut sched = Scheduler::with_lanes(Config { pages: pages as u32, pages_per_lane: ppl as u32, snapshots: eng.snapshots() as u32 }, lanes);
    // DGX_PROMPT_SNAP=1 also turns on the scheduler's turn-keeping eviction policy (Scheduler::keep_turns).
    let prompt_snap = prompt_snap_from_env()?;
    sched.keep_turns = prompt_snap;
    sched.retention = retention_from_env()?;
    sched.cache.set_decode_page_swap(decode_page_swap_from_env()?);
    let mr = match cfg.spec {
        Some(s) => {
            crate::rounds_fit(s.max_depth, lanes, dgx_spec::round::round_rows_env(), round_tokens())?;
            #[cfg(not(dgx_muse))]
            let max_ctx = eng.options().max_ctx;
            #[cfg(not(dgx_muse))]
            let cs = dgx_engine::rope::cos_sin_table(max_ctx + 16, s.rope_theta);
            // The catch-up covers a round's rows: 32, or DGX_ROUND_ROWS (48 or 64).
            #[cfg(dgx_muse)]
            let head = dgx_engine::round_forward::Drafter;
            #[cfg(not(dgx_muse))]
            let head = dgx_spec::draft::DraftHead::new_pooled(&eng.ctx, &eng.module, &eng.weights, &cs, dgx_spec::round::round_rows_env(), max_ctx)?;
            let mut mr = MultiRound::new_batch(&mut eng, head, s.max_depth, s.batch, s.stop)?;
            if s.cum_stop > 0.0 {
                mr.set_cum_stop(s.cum_stop)?;
            }
            if s.fixed_depth {
                mr.driver.adapt = false;
                mr.driver.caps_by_lanes = None;
            }
            Some(mr)
        }
        None => None,
    };
    let trace = std::env::var_os("DGX_SERVE_ROUND_TRACE").map(|_| std::time::Instant::now());
    let mut mr = mr;
    if let (Some(m), Some(_)) = (mr.as_mut(), trace) {
        m.driver.stamp_log = Some(Vec::new());
    }
    let quantum = (cfg.prefill_quantum_ms > 0.0 && !cfg.prefill_first).then(|| PrefillQuantum::new(&eng, cfg.pass_rows, cfg.prefill_quantum_ms));
    #[cfg(dgx_muse)]
    let text_first = text_first_from_env(quantum.is_some() && mr.is_some())?;
    let mut w = Worker {
        inbox: rx,
        early: Vec::new(),
        eng,
        sched,
        mb: Box::default(),
        mr,
        waiting: VecDeque::new(),
        seeing: VecDeque::new(),
        eyes,
        lanes: (0..lanes).map(|_| None).collect(),
        pf: Vec::new(),
        layer_credit: 0,
        quantum,
        #[cfg(dgx_muse)]
        text_first,
        gate: AdmitGate::default(),
        lane_wait: LaneWait::default(),
        kv_defer: KvDeferral::default(),
        admit_last: None,
        counted_round: 0,
        first_round_until: None,
        trace,
        cfg,
        counts: counts.clone(),
        turn_cache: std::env::var("DGX_TURN_CACHE").map_or(true, |v| v != "0"),
        prompt_snap,
        insert_check: insert_check_from_env()?,
        pending: (0..lanes).map(|_| None).collect(),
        prompt_pending: (0..lanes).map(|_| None).collect(),
        release_deferred: vec![None; lanes],
        marked: None,
        #[cfg(feature = "debug-poison")]
        debug: DebugHooks::from_env()?,
    };
    // Before the loop, which waits for the first request.
    counts.show_pool(w.sched.pool_use());
    *counts.spec.lock().unwrap() = w.spec_counters();
    // Warm-up done: /health answers 200 from here on (while this thread runs).
    counts.ready.store(true, Ordering::Release);
    // The worker outlives a panic of its loop: dropping it would free device memory, which can wait on the stream for ever.
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| serve(&mut w, &counts))) {
        Ok(Ok(())) => {}
        Ok(Err(e)) => w.stopped(e),
        Err(_) => w.stopped(anyhow::anyhow!("the worker panicked (the message is above)")),
    }
    if let Err(e) = w.shutdown() {
        eprintln!("dgx-engine: the worker's last rounds did not finish: {e:#}");
    }
    Ok(())
}

/// The process exit code for the error that ended the worker's loop.
fn exit_code(e: &anyhow::Error) -> i32 {
    if e.downcast_ref::<ResetFailed>().is_some() { crate::EXIT_WORKER_RESET_FAILED } else { crate::EXIT_WORKER_STOPPED }
}

/// Adds the messages in the channel to `msgs`; false: the channel is closed. `burst`: nobody is served, but the insert
/// checks of finished turns still run, so the loop did not sleep on the channel. A new request then waits this long for
/// the rest of its burst, as after a sleep. Without it the first one starts a pass alone and the others wait for its end.
fn take_queued(inbox: &std_mpsc::Receiver<Msg>, msgs: &mut Vec<Msg>, burst: Option<std::time::Duration>, beat: impl Fn()) -> bool {
    loop {
        match inbox.try_recv() {
            Ok(m) => msgs.push(m),
            Err(std_mpsc::TryRecvError::Empty) => break,
            Err(std_mpsc::TryRecvError::Disconnected) => return false,
        }
    }
    if let Some(limit) = burst
        && msgs.iter().any(|m| matches!(m, Msg::Submit(..)))
    {
        return gather(inbox, msgs, limit, beat);
    }
    true
}

/// The worker's loop. It returns Ok when the server has closed the channel, and an error when it cannot go on.
fn serve(w: &mut Worker, counts: &Counts) -> anyhow::Result<()> {
    let mut pool = w.sched.pool_use();
    let loop_trace = dgx_ple::trace::ple_trace();
    if loop_trace || admit_trace() {
        dgx_ple::trace::init();
    }
    loop {
        if let Some(why) = w.ple_failure() {
            w.reader_failed(why);
        }
        let at_rest = w.waiting.is_empty() && w.seeing.is_empty() && w.pf.is_empty() && w.lanes.iter().all(Option::is_none);
        let host_idle = at_rest && w.pending.iter().all(Option::is_none) && w.prompt_pending.iter().all(Option::is_none);
        // Batch admission: how long the first request that finds nobody served waits for the rest of its burst. A message
        // that a prefill has left for the loop has waited already.
        let mut burst = (at_rest && w.early.is_empty() && w.packing()).then_some(w.cfg.admit_window);
        let mut msgs = std::mem::take(&mut w.early);
        if msgs.is_empty() && host_idle && !w.mr.as_ref().is_some_and(|m| m.busy()) {
            counts.progress.working(false);
            match w.inbox.recv() {
                Ok(m) => msgs.push(m),
                Err(_) => return Ok(()),
            }
            counts.progress.working(true);
            if let Some(limit) = burst.take() {
                gather(&w.inbox, &mut msgs, limit, || counts.progress.beat()); // `take_queued` below reports a closed channel
            }
        }
        // The front request is held and nothing decodes: what it waits for (pages, or the answer of its last turn's
        // insert check) comes with an insert check's answer, polled below. A short sleep on the channel; a new message
        // ends it.
        if w.only_waits()
            && let Some(m) = park(&w.inbox, PARK)
        {
            msgs.push(m);
        }
        // Only the vision tower works, with batches of steps queued. A shorter sleep, so that the next batch is in time.
        if w.only_sees()
            && let Some(m) = park(&w.inbox, PARK / 5)
        {
            msgs.push(m);
        }
        // Rounds in flight: no waiting here. The round driver needs prompt polls (the
        // next round's PLE rows go to the reader when a round publishes, a draft
        // token's rows as soon as it is sampled), so the loop spins like multi_check.
        if !take_queued(&w.inbox, &mut msgs, burst, || counts.progress.beat()) {
            return Ok(());
        }
        for m in msgs {
            match m {
                Msg::Submit(id, req, tx, cached, ticket) => {
                    if let Some(r) = w.received(id, *req, tx, cached, ticket) {
                        w.waiting.push_back(r)
                    }
                }
                Msg::Cancel(id) => {
                    counts.cancel_taken(id);
                    w.cancel(id)?
                }
                Msg::Finish(id) => {
                    counts.finishes.lock().unwrap().retain(|&f| f != id);
                    w.finish(id)?
                }
            }
        }
        w.fail_if_reader_failed();
        w.drop_closed()?;
        w.beat()?;
        w.expire_waiting();
        w.poll_inserts()?;
        // A PLE reader failure surfaces as an error from any of these (a refused submission) or, with nothing
        // submitted, through its failure cell: either way the worker fails every request and exits the process.
        // DGX_PLE_TRACE: the three calls' times, as a [loop-t] line when together they reach LOOP_MIN_MS.
        let lt0 = loop_trace.then(std::time::Instant::now);
        let r = w.see();
        w.check_reader(r)?;
        let r = w.admit().map_err(anyhow::Error::from);
        w.check_reader(r)?;
        let lt1 = loop_trace.then(std::time::Instant::now);
        let r = w.prefill().map_err(anyhow::Error::from);
        w.check_reader(r)?;
        let lt2 = loop_trace.then(std::time::Instant::now);
        let r = if w.mr.is_some() { w.spec_round().map(|_| ()).map_err(anyhow::Error::from) } else { w.step_round().map(|_| ()).map_err(anyhow::Error::from) };
        w.check_reader(r)?;
        if let (Some(t0), Some(t1), Some(t2)) = (lt0, lt1, lt2) {
            let t3 = std::time::Instant::now();
            let ms = |a: std::time::Instant, b: std::time::Instant| b.saturating_duration_since(a).as_secs_f64() * 1e3;
            if ms(t0, t3) >= dgx_ple::trace::LOOP_MIN_MS {
                eprintln!("{}", dgx_ple::trace::loop_line(dgx_ple::trace::ms_at(t3), ms(t0, t3), ms(t0, t1), ms(t1, t2), ms(t2, t3)));
            }
        }
        let running = w.lanes.iter().flatten().filter(|r| !matches!(r.kind, Kind::Round { stopping: Some(_) })).count() + w.pf.iter().filter(|p| !p.cancelled).count();
        counts.running.store(running, Ordering::Relaxed);
        counts.waiting.store(w.waiting.len() + w.seeing.len(), Ordering::Relaxed);
        let now = w.sched.pool_use();
        if now != pool {
            pool = now;
            counts.show_pool(now);
        }
        if let Some(mr) = &w.mr
            && mr.driver.next_round != w.counted_round
        {
            w.counted_round = mr.driver.next_round;
            *counts.spec.lock().unwrap() = w.spec_counters();
        }
    }
}

impl Worker {
    /// The draft counters of `/metrics`; None without speculative rounds. The aggregate over both methods (MTP and copy), each
    /// from the same (lane, round) accounting: a run is a (lane, round) that verified at least one draft token.
    /// accepted_per_pos is the aggregate by position, through max(MTP depth, widest proposal seen), so its sum equals
    /// accepted_tokens.
    fn spec_counters(&self) -> Option<dgx_server::engine::SpecCounters> {
        let tally = &self.mr.as_ref()?.driver.tally;
        let agg = tally.aggregate();
        Some(dgx_server::engine::SpecCounters {
            drafts: agg.runs,
            draft_tokens: agg.proposed,
            accepted_tokens: agg.accepted,
            accepted_per_pos: tally.aggregate_per_pos(self.cfg.spec.map_or(0, |s| s.max_depth as usize).max(tally.widest)),
        })
    }

    /// Tells the hang watch ([`crate::hang_watch`]) that the GPU still finishes work: an event recorded on the stream is
    /// done. The next one follows [`BEAT_EVERY`] after it, so the rounds pay for one event a second.
    fn beat(&mut self) -> anyhow::Result<()> {
        if let Some((e, at)) = &self.marked {
            if at.elapsed() < BEAT_EVERY || !e.query()? {
                return Ok(());
            }
            self.counts.progress.beat();
        }
        self.marked = Some((self.eng.stream_event()?, std::time::Instant::now()));
        Ok(())
    }

    /// Why the PLE reader is not serving: its failure cell (a failed read, a panic, a stall the supervisor flagged),
    /// or the round driver's record of a submission the reader refused. None while it serves.
    fn ple_failure(&self) -> Option<String> {
        self.eng.ple.failed().or_else(|| self.mr.as_ref().and_then(|m| m.driver.reader_error.clone()))
    }

    /// Sends `msg` as an error to every waiting, prefilling and running request.
    fn fail_everything(&mut self, msg: &str) {
        fail_messages(std::mem::take(&mut self.early), msg);
        fail_unread(&self.inbox, msg);
        // The cancels and finishes among those messages do not reach the loop, which would have cleared their notes.
        self.counts.cancels.lock().unwrap().clear();
        self.counts.finishes.lock().unwrap().clear();
        fail_queued(self.waiting.drain(..).chain(self.seeing.drain(..)), msg);
        for p in self.pf.iter().filter(|p| !p.cancelled) {
            p.req.fail(msg.to_string());
        }
        fail_running(&self.lanes, msg);
    }

    /// The PLE reader failed. A reset cannot revive it, and rounds already queued on the stream wait for rows it
    /// will never publish, so nothing here can finish: fail every request, give the server a moment to send the
    /// errors, and exit the process with [`crate::ple_watch::EXIT_PLE_FAILED`] for a supervisor to restart it. The
    /// engine is not dropped: freeing device memory would wait on a stream that may never drain.
    fn reader_failed(&mut self, why: String) -> ! {
        let msg = format!("the PLE reader failed: {why}; the server is exiting for a restart");
        let code = crate::ple_watch::EXIT_PLE_FAILED;
        self.fail_and_exit(&msg, format!("dgx-engine: {msg}; exit code {code}"), code)
    }

    /// The worker's loop ended on an error or a panic. After a failed CUDA call the context cannot be trusted, and there
    /// is no in-process re-init: fail every request and exit the process ([`exit_code`]) for a supervisor to restart it.
    fn stopped(&mut self, e: anyhow::Error) -> ! {
        self.fail_if_reader_failed();
        let code = exit_code(&e);
        let line = format!("dgx-engine: the worker stopped: {e:#}; exiting with code {code}");
        self.fail_and_exit("the engine stopped on an error; the server is exiting for a restart", line, code)
    }

    /// Sends `msg` as an error to every request, writes `line` to the log, waits for the server to send the errors on, and
    /// exits the process. The requests come first, and a log that cannot be written changes nothing.
    fn fail_and_exit(&mut self, msg: &str, line: String, code: i32) -> ! {
        self.fail_everything(msg);
        crate::log::say_aside(line);
        // The flush wait: the server sends the error events meanwhile. A request that reached the channel just
        // before the submit check saw the failure gets its error event here too.
        let until = std::time::Instant::now() + crate::ple_watch::FLUSH;
        while std::time::Instant::now() < until {
            fail_unread(&self.inbox, msg);
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        std::process::exit(code)
    }

    /// RELEASE_INVARIANT (ple_watch.rs) 2 and 3: after a reader failure the exit watch releases the device waits, so
    /// device results may come from rows that never landed. Every consumer of device results calls this first: on a
    /// failure it fails every request and exits the process, so nothing reaches a client, the prefix cache or a
    /// snapshot.
    fn fail_if_reader_failed(&mut self) {
        if let Some(why) = self.ple_failure() {
            self.reader_failed(why);
        }
    }

    /// Passes `r` through, unless it is an error and the PLE reader has failed: then the failure is the cause.
    fn check_reader<T>(&mut self, r: anyhow::Result<T>) -> anyhow::Result<T> {
        if r.is_err()
            && let Some(why) = self.ple_failure()
        {
            self.reader_failed(why);
        }
        r
    }

    /// Before the engine is dropped: freeing device memory waits for the stream, and
    /// queued rounds need the host's polls for their PLE rows, so drain them first.
    fn shutdown(mut self) -> anyhow::Result<()> {
        if let Some(mr) = self.mr.as_mut() {
            for lane in 0..self.lanes.len() {
                if matches!(self.lanes[lane], Some(Running { kind: Kind::Round { stopping: None }, .. })) {
                    mr.stop(lane);
                }
            }
            mr.drain(&mut self.eng)?;
        }
        self.eng.stream.synchronize()?;
        Ok(())
    }

    /// Stops request `id` wherever it is. Its lane, pages and slots are free on
    /// return, except in the speculative rounds, where they free once the device
    /// applies the STOP (at the end of the next round).
    fn cancel(&mut self, id: RequestId) -> anyhow::Result<()> {
        if let Some(i) = self.waiting.iter().position(|r| r.id == id) {
            self.waiting.remove(i).unwrap().end(FinishReason::Cancelled);
        } else if let Some(i) = self.seeing.iter().position(|r| r.id == id) {
            self.unsee(i).end(FinishReason::Cancelled);
        } else if let Some(i) = self.pf.iter().position(|p| p.req.id == id) {
            if self.pf.len() > 1 {
                // A packed pass runs on: the lane is released when it finishes.
                let p = &mut self.pf[i];
                if !p.cancelled {
                    p.cancelled = true;
                    p.req.end(FinishReason::Cancelled);
                }
                return Ok(());
            }
            // A pass that has not joined its PLE round would leave the round in the
            // reader's queue, ahead of every later round: run it to the join first.
            self.eng.lane = self.pf[0].lane;
            while !self.eng.prefill_can_interleave() && self.eng.prefill_layer()? {}
            let p = self.pf.pop().unwrap();
            self.eng.prefill_abort()?;
            if let Some(q) = self.quantum.as_mut() {
                q.reset();
            }
            if let Some(mr) = &self.mr {
                mr.prefill_guard(&mut self.eng, false);
            }
            self.eng.lane = 0;
            self.release_lane(p.lane, false);
            p.req.end(FinishReason::Cancelled);
        } else if let Some(l) = self.lanes.iter().position(|r| r.as_ref().is_some_and(|r| r.req.id == id)) {
            self.stop_lane(l, false, FinishReason::Cancelled);
        }
        Ok(())
    }

    /// Ends request `id`, whose answer the server has: a running lane as at the model's own stop, so its turn can be
    /// cached. One that is not running has no answer yet and is cancelled.
    fn finish(&mut self, id: RequestId) -> anyhow::Result<()> {
        match running_lane(&self.lanes, id) {
            Some(l) => self.stop_lane(l, true, FinishReason::Stop),
            None => self.cancel(id)?,
        }
        Ok(())
    }

    /// Requests whose handle was dropped without a cancel or a finish.
    fn drop_closed(&mut self) -> anyhow::Result<()> {
        let mut ids: Vec<RequestId> = self.waiting.iter().chain(&self.seeing).filter(|r| r.tx.is_closed()).map(|r| r.id).collect();
        ids.extend(self.pf.iter().filter(|p| !p.cancelled && p.req.tx.is_closed()).map(|p| p.req.id));
        ids.extend(
            self.lanes.iter().flatten().filter(|r| r.req.tx.is_closed() && !matches!(r.kind, Kind::Round { stopping: Some(_) })).map(|r| r.req.id),
        );
        if !ids.is_empty() {
            // Closed, so a finish sent before has left its note.
            let finishes = self.counts.finishes.lock().unwrap();
            ids.retain(|id| !finishes.contains(id));
        }
        for id in ids {
            self.cancel(id)?;
        }
        Ok(())
    }

    /// Ends the waiting requests past the queue timeout with
    /// [`EngineEvent::Unavailable`]. Without a timeout this reads no clock.
    fn expire_waiting(&mut self) {
        if self.cfg.queue.timeout.is_none() {
            return;
        }
        while let Some(i) = first_expired(&self.waiting) {
            self.waiting.remove(i).unwrap().expire();
        }
        while let Some(i) = first_expired(&self.seeing) {
            self.unsee(i).expire();
        }
    }

    /// A request from the channel: returned if it can wait for a lane now. One whose pictures have no encoder rows yet
    /// waits for the vision tower, and one that cannot run ends here.
    fn received(&mut self, id: RequestId, mut r: GenerateRequest, tx: mpsc::UnboundedSender<EngineEvent>, cached: Arc<AtomicUsize>, ticket: WaitTicket) -> Option<Req> {
        let pictures = std::mem::take(&mut r.pictures);
        let mut req = Req::new(id, r, tx, cached, ticket);
        #[cfg(dgx_muse)]
        {
            req.shown = self.counts.shown_taken(id);
        }
        if pictures.is_empty() {
            return Some(req);
        }
        // Before any work on the pictures. Admission checks the length of the other prompts.
        let usable = crate::usable_context(self.eng.options().max_ctx, self.eng.options().seq_rows);
        if req.prompt.len() >= usable {
            req.fail(too_long(req.prompt.len(), usable));
            return None;
        }
        match ReqMedia::new(&req.prompt, pictures, self.eyes.as_mut().map(|e| &mut e.sight.store)) {
            Ok(m) => req.media = m,
            Err(e) => {
                let _ = req.tx.send(e);
                return None;
            }
        }
        if req.media.as_ref().is_some_and(|m| !m.ready()) {
            picture_line!("req {id} waits for the vision tower");
            self.seeing.push_back(req);
            return None;
        }
        Some(req)
    }

    /// Takes a request out of the queue for the vision tower, and its run and its room with it.
    fn unsee(&mut self, i: usize) -> Req {
        let mut r = self.seeing.remove(i).expect("the caller found it there");
        if let (Some(eyes), Some(m)) = (self.eyes.as_mut(), r.media.as_mut()) {
            let (sight, mut tower) = eyes.split(&self.eng);
            sight.drop_request(r.id, m, &mut tower);
        }
        r
    }

    /// Whether only the vision tower has work, and it has enough for now.
    fn only_sees(&self) -> bool {
        !self.seeing.is_empty()
            && self.waiting.is_empty()
            && self.pf.is_empty()
            && self.lanes.iter().all(Option::is_none)
            && !self.mr.as_ref().is_some_and(|m| m.busy())
    }

    /// Goes on with the pictures of the requests in `seeing`, and hands the ready ones to admission.
    fn see(&mut self) -> anyhow::Result<()> {
        if self.seeing.is_empty() {
            return Ok(());
        }
        // The launch queue's rule: a poll before every burst, and at most one round queued beside it (spec_round queues
        // no second one while a request waits here).
        if let Some(mr) = self.mr.as_mut() {
            let ev = mr.poll(&mut self.eng);
            if let Err(bits) = check_rounds(&ev) {
                return self.reset_worker(bits);
            }
            self.deliver(ev);
            if self.mr.as_ref().is_some_and(|m| m.in_flight() > 1) {
                return Ok(());
            }
        }
        // An open pass goes on alone until it has joined its PLE round.
        if !self.pf.is_empty() && !self.eng.prefill_can_interleave() {
            return Ok(());
        }
        let idle = self.pf.is_empty() && self.lanes.iter().all(Option::is_none) && !self.mr.as_ref().is_some_and(|m| m.busy());
        let Some(eyes) = self.eyes.as_mut() else { anyhow::bail!("a request waits for a vision tower that does not exist") };
        let (sight, mut tower) = eyes.split(&self.eng);
        let mut queue: Vec<(RequestId, &mut ReqMedia)> = self.seeing.iter_mut().filter_map(|r| Some((r.id, &mut **r.media.as_mut()?))).collect();
        let seen = sight.advance(&mut queue, &mut tower, idle)?;
        if let Some(b) = sight.began.take() {
            picture_line!("req {} gives the vision tower a picture of {} steps, in a {} turn", b.req, b.steps, if b.large { "large" } else { "small" });
        }
        match seen {
            Seen::Going => {}
            Seen::Failed(id, why) => {
                if let Some(i) = self.seeing.iter().position(|r| r.id == id) {
                    self.unsee(i).fail(why);
                }
            }
            Seen::NoRoom => {
                let reading = self.waiting.iter().chain(self.pf.iter().map(|p| &p.req)).any(Req::holds_rows);
                let holds: Vec<bool> = self.seeing.iter().map(Req::holds_rows).collect();
                if let Some(i) = gives_way(reading, &holds) {
                    let _ = self.unsee(i).tx.send(EngineEvent::Unavailable("the server has no room for this request's pictures now; retry".into()));
                }
            }
        }
        while let Some(i) = self.seeing.iter().position(|r| r.media.as_ref().is_none_or(|m| m.ready())) {
            let r = self.seeing.remove(i).unwrap();
            picture_line!("req {} has its pictures", r.id);
            self.waiting.push_back(r);
        }
        Ok(())
    }

    /// Returns a lane's resources to the scheduler: `finished` caches its prompt
    /// in the prefix cache.
    /// While the lane's prompt-end insert check is pending the release waits for its answer (see
    /// [`release_or_defer`]).
    fn release_lane(&mut self, lane: usize, finished: bool) {
        if !release_or_defer(&mut self.sched, &mut self.mb, &self.prompt_pending, &mut self.release_deferred, lane, finished) {
            dbg_line!("release lane {lane}: deferred until its prompt-end check answers");
            return;
        }
        if kv_trace() {
            self.kv_line(format_args!("release lane {lane} finished {finished}"));
        }
    }

    /// DGX_KV_TRACE: one `[kv]` line, `what` then the page pool's state.
    fn kv_line(&self, what: std::fmt::Arguments) {
        eprintln!(
            "[kv] {what}: free {} of {} pages, cache {} blocks, lanes busy {}, waiting {}",
            self.sched.pages.free_count(),
            self.sched.cfg.pages,
            self.sched.cache.len(),
            self.lanes.iter().filter(|l| l.is_some()).count(),
            self.waiting.len()
        );
    }

    /// Ends the request in a running lane with `reason` and stops the lane: at
    /// once for the host decoder, through the round mailbox for the rounds.
    fn stop_lane(&mut self, lane: usize, finished: bool, reason: FinishReason) {
        // A host-decoded lane (no rounds: the stream holds nothing that waits for the host) releases at once, so its
        // insert check runs here, synchronously.
        let mut finished = finished;
        if let Some(Running { kind: Kind::Step { .. }, req, .. }) = &self.lanes[lane]
            && finished
            && self.insert_check
        {
            let id = req.id;
            let c = self.sched.to_cache(lane, req.key().len(), None);
            match self.eng.cached_state_finite(&c.pages, c.rows, &c.snaps) {
                Ok(true) => {}
                Ok(false) => {
                    eprintln!("dgx-engine: insert check: lane {lane} request {id}: non-finite value in the state to cache; not cached");
                    self.counts.robust.cache_reject();
                    finished = false;
                }
                Err(e) => {
                    eprintln!("dgx-engine: insert check: lane {lane} request {id}: {e:#}; released without caching");
                    finished = false;
                }
            }
        }
        let mr = &mut self.mr;
        let released = stop_running(&mut self.lanes, &mut self.sched, &mut self.mb, &mut |l| mr.as_mut().unwrap().stop(l), lane, finished, reason);
        if released && kv_trace() {
            self.kv_line(format_args!("release lane {lane} finished {finished}"));
        }
    }

    /// Whether waiting prompts pack into one pass (batch admission).
    fn packing(&self) -> bool {
        self.cfg.pack_admission && self.mr.is_some()
    }

    /// Admits the first waiting request if no pass is open and a lane is free.
    /// With batch admission, also every next one that gets a lane and fits in the
    /// same pass, and opens one packed pass over them.
    /// DGX_ADMIT_TRACE: logs why the front waiting request stays queued, once per (request, reason) change.
    /// Reads only the request's length and arrival time: never the prefix cache (a lookup touches its recency).
    fn note_skip(&mut self, why: &'static str, rows: usize) {
        if !admit_trace() {
            return;
        }
        let Some(r) = self.waiting.front() else { return };
        if self.admit_last == Some((r.id, why)) {
            return;
        }
        self.admit_last = Some((r.id, why));
        let waited = r.arrived.map_or(0, |a| a.elapsed().as_millis() as u64);
        let budget = self.cfg.pass_rows.min(self.eng.options().max_ctx);
        let busy = self.lanes.iter().filter(|l| l.is_some()).count();
        eprintln!("{}", admit_skip_line(r.id, why, r.prompt.len(), waited, rows, budget, busy, self.waiting.len()));
        eprintln!("{}", dgx_ple::trace::admit_t_line(dgx_ple::trace::ms(), r.id, Some(why)));
    }

    /// Called when the front request is refused for KV pages on a busy engine. Starts (and logs, once) its
    /// deferral, and returns the queue index of the first later request that backfill may admit ahead of it: one whose
    /// whole need (prompt and its first promise) fits above every promise in the pages that are free or that only the
    /// prefix cache holds ([`dgx_sched::Scheduler::fits_now`]). None
    /// once the front has waited [`BACKFILL_WINDOW`] (logged once), so a stream of small requests cannot starve it.
    fn backfill_candidate(&mut self, usable: usize) -> Option<usize> {
        let head = self.waiting.front()?;
        let (id, plen, need) = (head.id, head.prompt.len(), self.sched.admit_need(head.prompt.len(), head.params.max_tokens as usize));
        let waited = head.arrived.map_or(0, |a| a.elapsed().as_millis() as u64);
        let (free, promised) = self.sched.pages_free_promised();
        let r = self.kv_defer.refused(id, std::time::Instant::now(), || kv_defer_line(id, plen, need, free, promised, waited));
        for l in &r.lines {
            eprintln!("{l}");
        }
        if r.started {
            self.counts.kv_wait_since(Some(id));
        }
        if !r.backfill {
            return None;
        }
        (1..self.waiting.len()).find(|&j| {
            let r = &self.waiting[j];
            !r.prompt.is_empty() && r.prompt.len() < usable && !waits_for_turn(r.key(), &self.pending, &self.lanes) && self.sched.fits_now(r.prompt.len(), r.params.max_tokens as usize)
        })
    }

    /// Logs a backfilled admission (queue index > 0) and the end of a deferral (the deferred front admitted).
    fn note_admitted(&mut self, req: &Req, idx: usize) {
        let (line, ended) = self.kv_defer.admitted(req.id, req.prompt.len(), idx, std::time::Instant::now());
        if let Some(l) = line {
            eprintln!("{l}");
        }
        if ended {
            self.counts.kv_wait_since(None);
        }
    }

    /// Forgets a deferral whose request is no longer at the queue's front (cancelled, expired or failed).
    fn drop_stale_kv_wait(&mut self) {
        if let Some(l) = self.kv_defer.front_is(self.waiting.front().map(|r| r.id)) {
            eprintln!("{l}");
            self.counts.kv_wait_since(None);
        }
    }

    /// Whether something holds pages that it will give back. A pending lane holds pages that its check's answer frees or
    /// caches, so the engine is not idle then.
    fn pages_in_use(&self) -> bool {
        self.lanes.iter().any(Option::is_some) || !self.pf.is_empty() || self.pending.iter().any(Option::is_some) || self.release_deferred.iter().any(Option::is_some)
    }

    /// The state that decides an admission ([`Mark`]).
    fn admit_mark(&self) -> Mark {
        let id = |r: Option<&Req>| r.map_or(0, |r| r.id);
        Mark {
            sched: self.sched.state_mark(),
            front: id(self.waiting.front()),
            back: id(self.waiting.back()),
            len: self.waiting.len(),
            busy: self.pages_in_use(),
            checks: self.pending.iter().flatten().count(),
            ending: ending(&self.lanes).count(),
        }
    }

    /// Whether the front request is held (for pages, or for an insert check's answer) while no lane decodes, no pass is
    /// open and no round is in flight, so that nothing needs prompt polls.
    fn only_waits(&self) -> bool {
        !self.waiting.is_empty()
            && self.pf.is_empty()
            && self.lanes.iter().all(Option::is_none)
            && !self.mr.as_ref().is_some_and(|m| m.busy())
            && self.gate.wake(self.admit_mark(), std::time::Instant::now()).is_none()
    }

    fn admit(&mut self) -> anyhow::Result<()> {
        self.drop_stale_kv_wait();
        if self.waiting.is_empty() {
            self.lane_wait.over();
            self.gate.open();
            return Ok(());
        }
        // A pass opens with at most one round queued (MultiRound::pump_max; the
        // worker then keeps it at one while the pass is open).
        if !self.pf.is_empty() || self.mr.as_ref().is_some_and(|m| m.in_flight() > 1) {
            if admit_trace() {
                let rows = self.pf.iter().map(|p| p.pass_rows).sum();
                self.note_skip(if self.pf.is_empty() { "rounds in flight" } else { "pass open" }, rows);
            }
            return Ok(());
        }
        // With first_round_ahead, no pass opens before the started lanes' first running round is launched, whatever
        // polled the rounds ahead of it (see first_round_wait for why the wait ends).
        if let Some(m) = &self.mr
            && first_round_wait(self.first_round_until, m.rounds_launched(), self.lanes.iter().flatten().any(|r| matches!(r.kind, Kind::Round { stopping: None })))
        {
            self.note_skip("first round wait", 0);
            return Ok(());
        }
        let now = std::time::Instant::now();
        // Lanes of ended answers are about to go free and this pass could use them: it opens a moment later, with all
        // ([`LaneWait`]). The loop goes on meanwhile, so the STOPs, the checks and new messages are handled.
        let (budget, window) = (self.cfg.pass_rows.min(self.eng.options().max_ctx), if self.packing() { self.cfg.admit_window } else { std::time::Duration::ZERO });
        let lanes = lane_count(self.sched.lanes.free_lanes(), &self.lanes, &self.pending, &self.release_deferred);
        if self.lane_wait.holds(lanes, wanted(self.waiting.iter().map(|r| r.prompt.len()), budget, self.packing()), window, now) {
            self.note_skip("lanes about to go free", 0);
            return Ok(());
        }
        // A front request refused for pages, or held for its last turn's insert check, is tried again when the scheduler,
        // the queue or the open checks have changed, not at every pass of the loop.
        let Some(wake) = self.gate.wake(self.admit_mark(), now) else { return Ok(()) };
        self.gate.open();
        let mut admitted_any = false;
        let max_ctx = self.eng.options().max_ctx;
        // The API's limit: a prompt past it would fail admission or stop early.
        let usable = crate::usable_context(max_ctx, self.eng.options().seq_rows);
        // A packed pass's rows: within the pass buffers (prefill_reserve).
        let budget = self.cfg.pass_rows.min(max_ctx);
        let mut rows = 0;
        // The queue position admission works on: 0 (the front), or a later request that backfill admits while the
        // front waits for KV pages. Every removal returns to the front.
        let mut idx = 0;
        while let Some(req) = self.waiting.get(idx) {
            // A 1-token prompt prefills nothing: end = from = 0 below, so it starts like a prompt
            // restored to its end, its token at position 0 (round.cu round_lanes).
            if req.prompt.is_empty() || req.prompt.len() >= usable {
                let req = self.waiting.remove(idx).unwrap();
                idx = 0;
                req.fail(too_long(req.prompt.len(), usable));
                continue;
            }
            // A further prompt joins only if all of it fits in the pass (a prefix hit
            // only shortens it), so that its pass ends where a solo prefill's would.
            if !self.pf.is_empty() && rows + req.prompt.len() - 1 > budget {
                self.note_skip("pass fit", rows);
                break;
            }
            // Worst-case pages (prompt + max_tokens): an admitted request never runs the
            // pool dry mid-decode (lanes would end short with finish_reason length);
            // one that does not fit waits (NoPages) below.
            // A follow-up of a turn that is still on its way to the cache waits for it: for its lane's STOP (deliver), then
            // for its insert check (poll_inserts), both in the next loops.
            if waits_for_turn(req.key(), &self.pending, &self.lanes) {
                let what = if waits_for_pending(req.key(), &self.pending) { "a pending insert check" } else { "its last turn's lane to stop" };
                dbg_line!("admit req {}: waits for {what}", req.id);
                self.note_skip("pending insert", rows);
                // The answer changes the mark, and so opens the gate.
                let mark = self.admit_mark();
                self.gate.refused(mark, now, None);
                break;
            }
            // The positions of a prompt before it are still on their way to the GPU.
            if let Some(m) = &req.media
                && !self.eng.media_room(m.end())
            {
                self.note_skip("picture positions", rows);
                break;
            }
            let busy = self.pages_in_use();
            let mut admitted = self.sched.admit_reserving(req.id, req.key(), req.params.max_tokens as usize);
            // A cached-completion hit needs one page more than a cold admission (its tail page is pinned while a
            // fresh page takes the copy): on an idle engine nothing will free a page, so retry cold once.
            if retry_cold(busy, matches!(admitted, Err(AdmitError::NoPages))) {
                dbg_line!("admit req {}: no pages with the prefix cache, retrying cold", req.id);
                admitted = self.sched.admit_reserving_cold(req.id, req.key(), req.params.max_tokens as usize);
            }
            let adm = match admitted {
                Ok(a) => a,
                Err(AdmitError::NoLane) => {
                    self.note_skip("no lane", rows);
                    break;
                }
                Err(AdmitError::NoPages) if busy => {
                    // Backfill: while the front waits for pages, a later request whose whole need fits above every
                    // promise (Scheduler::fits_now) is admitted ahead of it, for BACKFILL_WINDOW after its first
                    // refusal. A backfill candidate refused here (it fit a moment ago) ends this round of admission.
                    // (The request's id and length are copied first: backfill_candidate borrows the worker mutably.)
                    let (id, n, first) = (req.id, req.prompt.len(), req.refusals == 0);
                    self.waiting[idx].refusals += 1;
                    if first && kv_trace() {
                        self.kv_line(format_args!("nopages req {id} prompt {n} tokens"));
                    }
                    if idx == 0
                        && let Some(j) = self.backfill_candidate(usable)
                    {
                        idx = j;
                        continue;
                    }
                    let mark = self.admit_mark();
                    self.gate.refused(mark, now, self.kv_defer.backfill_end());
                    self.note_skip("no pages", rows);
                    break;
                }
                Err(e) => {
                    let req = self.waiting.remove(idx).unwrap();
                    idx = 0;
                    req.fail(format!("cannot admit a prompt of {} tokens: {e:?}", req.prompt.len()));
                    continue;
                }
            };
            let mut req = self.waiting.remove(idx).unwrap();
            self.note_admitted(&req, idx);
            idx = 0;
            // The state had not changed since the refusal, and now there is room: the mark misses something.
            if !admitted_any && matches!(wake, Wake::TimeLimit | Wake::BackfillEnd) {
                eprintln!("[kv] fault: missed wake-up: req {} admitted by {wake:?}, with nothing seen to change since its refusal", req.id);
            }
            admitted_any = true;
            // Admitted: the request leaves the wait queue's count.
            req.ticket = None;
            let lane = adm.lane;
            dbg_line!("admit req {} lane {lane}: {} tokens, restored {}, {} snapshot slots, in flight {}", req.id, req.prompt.len(), adm.restored, adm.snapshots.len(), self.mr.as_ref().map_or(0, MultiRound::in_flight));
            // The page-swap count on its own line: the admit line's format ends in 'in flight N' (log parsers anchor on it).
            dbg_line!("prefix cache: page swaps {} (req {})", self.sched.cache.page_swaps(), req.id);
            if kv_trace() {
                let (id, n, k) = (req.id, req.prompt.len(), req.refusals);
                self.kv_line(format_args!("admit req {id} lane {lane} prompt {n} tokens restored {} after {k} nopages", adm.restored));
            }
            let eng = &mut self.eng;
            eng.lane = lane;
            eng.reset()?;
            // For a prompt without pictures too: the lane may still have the last prompt's.
            eng.set_lane_media(lane, req.media.as_ref().map(|m| m.lane()))?;
            dbg_line!("lane {lane} pages {:?}", &adm.pages[..adm.pages.len().min(8)]);
            eng.set_page_row(lane, 0, &adm.pages)?;
            let mut from = 0;
            if let Some(s) = adm.restore_from {
                eng.restore_snapshot(s as usize, lane)?;
                eng.set_ple_prefix(lane, &req.prompt[..adm.restored]);
                self.sched.restored(s);
                from = adm.restored;
            }
            // Stored before the request's first event, which the server reads it after.
            req.cached.store(from, Ordering::Release);
            // A cached completion: its partial last page, copied before the
            // prefill writes the rest of that page.
            if let Some((src, dst)) = adm.cow {
                eng.copy_kv_page(src, dst)?;
                self.sched.cow_done(src);
            }
            if let Some(mr) = &self.mr {
                mr.prefill_guard(&mut self.eng, true);
            }
            // The prompt but its last token, which the first round feeds.
            let end = req.prompt.len() - 1;
            if admit_trace() {
                let waited = req.arrived.map_or(0, |a| a.elapsed().as_millis() as u64);
                eprintln!("{}", admit_line(req.id, lane, req.prompt.len(), from, end - from, waited));
                eprintln!("{}", dgx_ple::trace::admit_t_line(dgx_ple::trace::ms(), req.id, None));
            }
            let p = Prefilling { lane, req, from, end, snapshots: adm.snapshots, pass_rows: 0, cancelled: false, restored_to_end: end == from };
            if end == from {
                // Restored up to its last token: nothing to prefill.
                self.start_lane(p)?;
                if !self.packing() {
                    return Ok(());
                }
                continue;
            }
            rows += end - from;
            self.pf.push(p);
            // A prompt longer than one pass is prefilled alone, pass by pass.
            if !self.packing() || end - from > budget {
                self.note_skip(if self.packing() { "long prompt alone" } else { "not packing" }, rows);
                break;
            }
        }
        if !self.pf.is_empty() {
            self.lane_wait.over();
            // A lane started above (restored to its end) left the prefill mode.
            if let Some(mr) = &self.mr {
                mr.prefill_guard(&mut self.eng, true);
            }
            // A new prompt starts with no layer credit: credit banked by earlier
            // rounds (or left by a finished or cancelled prompt) must not decide this
            // prompt's schedule (it caused whole-pass stalls after a decode-heavy history,
            // interleaved passes on a cold engine).
            self.layer_credit = 0;
            if let Some(q) = self.quantum.as_mut() {
                q.reset();
            }
            #[cfg(dgx_muse)]
            {
                if let Some(rule) = self.text_first.as_mut() {
                    rule.open(&lane_texts(&self.lanes));
                }
            }
            self.begin_pass()?;
        }
        Ok(())
    }

    /// The snapshot slot of each boundary a pass of `p` up to `to` crosses (-1: none kept).
    fn pass_slots(p: &Prefilling, to: usize) -> Vec<i32> {
        // A pass from an unaligned position (a completion restored mid-page)
        // cannot snapshot or round at boundaries: the engine takes slots only for a
        // pass that starts on a page. Such a prompt holds no slots (Scheduler::admit),
        // and its later passes start on a boundary.
        if !p.from.is_multiple_of(dgx_sched::BLOCK) {
            return Vec::new();
        }
        (0..snap_boundaries(p.from, to - p.from))
            .map(|k| {
                let at = (p.from / SNAP_EVERY + k + 1) * SNAP_EVERY;
                p.snapshots.iter().find(|s| s.0 == at).map_or(-1, |s| s.1 as i32)
            })
            .collect()
    }

    /// Opens the next pass of the prompt being prefilled: at most `pass_rows` rows,
    /// ending on a snapshot boundary unless it reaches the end. Every pass passes a
    /// slot for each boundary it crosses (-1: none kept), and a pass end is a
    /// boundary too, so every prefill rounds the GDN state at the same positions a
    /// later prefix hit restores from. Several prompts (batch admission) share one
    /// packed pass over all their rows, which ends each of them where a solo pass would.
    fn begin_pass(&mut self) -> anyhow::Result<()> {
        if self.pf.len() > 1 {
            return self.begin_packed();
        }
        let p = &self.pf[0];
        let to = if p.end - p.from <= self.cfg.pass_rows { p.end } else { (p.from + self.cfg.pass_rows) / SNAP_EVERY * SNAP_EVERY };
        assert!(to > p.from, "pass_rows below the snapshot spacing");
        let slots = Self::pass_slots(p, to);
        self.eng.lane = p.lane;
        self.eng.pos = p.from;
        dbg_line!("pass lane {}: rows {}..{to}", p.lane, p.from);
        self.eng.prefill_begin_snap(&p.req.prompt[p.from..to], &slots)?;
        if let Some(mr) = self.mr.as_mut() {
            // The pass's PLE rows join the round driver's FIFO in launch order.
            mr.push_prefill_ple(&mut self.eng);
        }
        self.eng.lane = 0;
        let p = &mut self.pf[0];
        p.pass_rows = to - p.from;
        p.from = to;
        Ok(())
    }

    /// [`begin_pass`](Self::begin_pass) of several prompts, each prefilled to its end.
    fn begin_packed(&mut self) -> anyhow::Result<()> {
        let slots: Vec<Vec<i32>> = self.pf.iter().map(|p| Self::pass_slots(p, p.end)).collect();
        let seqs: Vec<(usize, usize, &[u32], &[i32])> = self.pf.iter().zip(&slots).map(|(p, s)| (p.lane, p.from, &p.req.prompt[p.from..p.end], &s[..])).collect();
        dbg_line!("packed pass: {:?}", self.pf.iter().map(|p| (p.lane, p.from, p.end)).collect::<Vec<_>>());
        self.eng.prefill_begin_packed(&seqs)?;
        if let Some(mr) = self.mr.as_mut() {
            // One PLE round for the whole pass, in the driver's FIFO in launch order.
            mr.push_prefill_ple(&mut self.eng);
        }
        for p in &mut self.pf {
            p.pass_rows = p.end - p.from;
            p.from = p.end;
        }
        Ok(())
    }

    /// The open pass's prompts are prefilled: their lanes start decoding, and the
    /// lane of a prompt cancelled inside a packed pass is freed.
    fn finish_prefill(&mut self) -> anyhow::Result<()> {
        #[cfg(dgx_muse)]
        {
            if let (Some(rule), Some(p)) = (&self.text_first, self.pf.first()) {
                let c = rule.counts();
                eprintln!("text first: req {}, looks {}, extra rounds {}, late {}, waited {:.1} ms", p.req.id, c.looks, c.extra, c.late, c.waited.as_secs_f64() * 1e3);
            }
        }
        let mut started = false;
        for p in std::mem::take(&mut self.pf) {
            if p.cancelled {
                if let Some(mr) = &self.mr {
                    mr.prefill_guard(&mut self.eng, false);
                }
                self.release_lane(p.lane, false);
            } else {
                self.start_lane(p)?;
                started = true;
            }
        }
        if started
            && self.cfg.first_round_ahead
            && let Some(mr) = &self.mr
        {
            // The next round applies the START ops; the one after it runs the lanes.
            self.first_round_until = Some(mr.rounds_launched() + 2);
        }
        Ok(())
    }

    /// A prompt is prefilled: its lane starts decoding.
    fn start_lane(&mut self, mut p: Prefilling) -> anyhow::Result<()> {
        if let Some(m) = p.req.media.as_mut() {
            m.release();
        }
        if self.prompt_snap && !p.restored_to_end && self.mr.is_some() {
            self.cache_prompt_end(p.lane, p.req.id)?;
        }
        #[cfg(feature = "debug-poison")]
        if self.debug.poison_lane == Some(p.lane) && self.mr.is_some() {
            self.debug.poison_lane = None;
            let neg = self.debug.poison_negative;
            eprintln!("debug-poison: poisoning lane {} (request {}) before its first round", p.lane, p.req.id);
            self.eng.debug_poison_lane(p.lane, neg)?;
            // The census: per-round ring lines and the lane's row census, with no host sync. Opt-in, so the
            // hook alone stays the release path plus the poison write.
            if std::env::var("DGX_DEBUG_POISON_CENSUS").as_deref() != Ok("1") {
                eprintln!("debug-poison census: off (DGX_DEBUG_POISON_CENSUS is not 1)");
            } else if let Some(mr) = self.mr.as_mut() {
                mr.census_arm(&self.eng, p.lane);
            } else {
                eprintln!("debug-poison census: NOT armed for lane {}: no multi-round engine", p.lane);
            }
        }
        let (lane, req) = (p.lane, p.req);
        let p = &req.params;
        let lp = LaneParams { temperature: p.temperature, top_k: p.top_k, top_p: p.top_p, min_p: p.min_p, seed: p.seed.unwrap_or(0), cap: 0 };
        self.sched.start(&mut self.mb, lane, lp);
        self.sched.on_applied(self.mb.posted);
        let end = req.prompt.len() - 1;
        let kind = match self.mr.as_mut() {
            Some(mr) => {
                mr.prefill_guard(&mut self.eng, false);
                self.eng.lane = 0;
                // A grammar lane drafts nothing and verifies one row under its mask,
                // which the host publishes after each token (constrained lanes).
                let constrained = req.grammar.is_some();
                mr.set_constrained(lane, constrained);
                let seq = SampleSeq { temperature: p.temperature, top_k: p.top_k.max(0), top_p: p.top_p, min_p: p.min_p, seed: req.rng_seed(), ..Default::default() };
                let depth = self.cfg.spec.unwrap().max_depth;
                // Copy drafts stop at the request's last token.
                mr.set_room(lane, p.max_tokens.saturating_sub(req.emitted).max(1));
                // The device stops the lane where the host will (its stop tokens,
                // unless ignored, and max_tokens), so its state can be cached. Not for
                // grammar lanes, or more stop tokens than the device takes.
                let ids: &[u32] = if p.ignore_eos { &[] } else { &p.stop_token_ids };
                let dstop = self.turn_cache && !constrained && ids.len() <= dgx_spec::round::STOP_IDS;
                mr.set_dstop(lane, dstop.then_some(ids));
                let op = mr.start(&self.eng, lane, &req.prompt, seq, depth)?;
                dbg_line!("start req {} lane {lane}: op {op}{}", req.id, if constrained { ", constrained" } else { "" });
                let mut req = req;
                let first = if constrained { first_mask(publish_mask(mr, lane, &mut req, self.cfg.real_vocab)) } else { FirstMask::Published };
                place_round_lane(&mut self.lanes, &mut |l| mr.stop(l), lane, Running { req, pos: end, kind: Kind::Round { stopping: None }, dstop }, first);
                return Ok(());
            }
            None => Kind::Step { last: req.prompt[end] },
        };
        self.lanes[lane] = Some(Running { req, pos: end, kind, dstop: false });
        Ok(())
    }

    /// Advances the open pass: to its end if no lane decodes or `prefill_first`, else
    /// by the layer credit (`prefill_rows_per_round` row-layers per finished round,
    /// counted from the prompt's admission; the host decoder
    /// grants it every loop, and needs the pass to have joined its PLE round
    /// before a step submits its own).
    ///
    /// With the prefill quantum the open pass instead advances by one planned piece per grant: whole layers, or a
    /// QSA layer's selection rows, sized to the budget. A pass's end is a piece of its own, after a yield; when
    /// another pass follows, that piece runs on through the new pass's PLE layer, since no round may queue before it.
    fn prefill(&mut self) -> anyhow::Result<()> {
        if let Some(q) = self.quantum.as_mut() {
            q.collect();
        }
        let Some(p) = self.pf.first() else { return Ok(()) };
        // Busy: lanes decode, or rounds are queued. Queued rounds wait for PLE rows the
        // host submits only while it polls, so an unbroken run of layers would fill the
        // launch queue and block the host in cuLaunchKernel: a deadlock.
        let busy = self.lanes.iter().flatten().any(|r| !matches!(r.kind, Kind::Round { stopping: Some(_) }))
            || self.mr.as_ref().is_some_and(|m| m.in_flight() > 0);
        // Credit comes with finished rounds; without rounds (host decoder, or only
        // host-decoded lanes), with every loop.
        if !self.lanes.iter().flatten().any(|r| matches!(r.kind, Kind::Round { stopping: None })) {
            self.layer_credit = self.layer_credit.max(self.cfg.prefill_rows_per_round);
            if let Some(q) = self.quantum.as_mut() {
                q.grant = true;
            }
        }
        let lane = p.lane;
        loop {
            // Between pieces (between layers without the quantum), once the pass has joined its PLE round: a cancelled
            // prompt must not run on to its end, which can take minutes and holds every other request back. A waiting
            // request past the queue timeout is answered then too, not only when the prompt ends. For that, a server
            // with a queue timeout also takes new messages beside decoding lanes: a request still in the channel is not
            // in the queue. Without a timeout both parts change nothing.
            if self.quantum.as_ref().is_none_or(|q| q.left == 0)
                && self.eng.prefill_can_interleave()
                && (called_away(&self.inbox, &mut self.early, busy && self.cfg.queue.timeout.is_none(), client_gone(&self.pf, &self.counts.cancels.lock().unwrap()))
                    || front_expired(&self.seeing)
                    || front_expired(&self.waiting))
            {
                return Ok(());
            }
            // The prefill quantum's next piece, when the last one is enqueued: the pass's end, a layer up to the new
            // pass's PLE layer (inside an end piece), or planned layers.
            let mut end_piece = false;
            let at_end = |eng: &Gpu| PASS_END_JOINS && eng.prefill_cursor().is_some_and(|c| c.next_layer >= eng.layer_count());
            if let Some(q) = self.quantum.as_mut() {
                if q.left == 0 {
                    // The same yield rule as below, with the grant in place of the credit.
                    if busy && !q.grant && self.eng.prefill_can_interleave() && !at_end(&self.eng) {
                        return Ok(());
                    }
                    let c = self.eng.prefill_cursor().ok_or_else(|| anyhow::anyhow!("prefill quantum: no pass open"))?;
                    let in_end = q.open.as_ref().is_some_and(|o| matches!(o.kind, PieceKind::End | PieceKind::Last));
                    if c.next_layer >= self.eng.layer_count() {
                        // An end that joins has used the last piece's grant. One that came since is for the next pass.
                        q.grant &= PASS_END_JOINS;
                        end_piece = true;
                        q.open = Some(OpenPiece {
                            kind: PieceKind::End,
                            predicted_ms: 0.0,
                            bound_ms: 0.0,
                            scale: q.pacer.scale(),
                            unread: q.timing.len(),
                            pos0: c.pos0,
                            layers: c.next_layer..c.next_layer,
                            rows: 0..c.rows,
                            start: self.eng.stream_event()?,
                        });
                    } else if in_end && !self.eng.prefill_can_interleave() {
                        q.left = 1;
                        q.row_end = None;
                    } else {
                        q.grant = false;
                        let cur = PassCursor { rows: c.rows, pos0: c.pos0, next_layer: c.next_layer, next_row: c.next_row };
                        let piece = q.pacer.next(cur).ok_or_else(|| anyhow::anyhow!("prefill quantum: no piece at {c:?}"))?;
                        q.left = piece.layers;
                        q.row_end = (piece.row_end < c.rows && c.solo).then_some(piece.row_end);
                        let cut_end = c.solo && piece.row_end - piece.row_start < c.rows && (piece.row_start == 0 || piece.row_end >= c.rows);
                        let kind = if cut_end { PieceKind::Bound } else { PieceKind::Layers };
                        q.open = Some(OpenPiece {
                            kind,
                            predicted_ms: piece.predicted_ms,
                            bound_ms: piece.bound_ms,
                            scale: q.pacer.scale(),
                            unread: q.timing.len(),
                            pos0: c.pos0,
                            layers: piece.first_layer..piece.first_layer + piece.layers,
                            rows: piece.row_start..piece.row_end,
                            start: self.eng.stream_event()?,
                        });
                    }
                }
            } else if busy && !self.cfg.prefill_first && self.layer_credit == 0 && self.eng.prefill_can_interleave() {
                // A pass yields only after enqueuing its PLE layer: its PLE round is at the
                // reader's head, and a round enqueued ahead of that layer would wait for
                // the next version forever. With `prefill_first` it never yields: the
                // prompt's passes run to the end while the lanes' queued rounds wait (the
                // poll below still serves their PLE rows, so the launch queue drains).
                return Ok(());
            }
            // A long prompt stays in this loop for minutes.
            self.beat()?;
            // Poll before every launch burst: queued rounds need the host for their PLE
            // rows, and a burst into a full launch queue would block it.
            if let Some(mr) = self.mr.as_mut() {
                let ev = mr.poll(&mut self.eng);
                if let Err(bits) = check_rounds(&ev) {
                    // The open pass was aborted and its request failed: nothing is left to prefill.
                    return self.reset_worker(bits);
                }
                self.deliver(ev);
            }
            self.eng.lane = lane;
            if end_piece {
                let t0 = std::time::Instant::now();
                let next_pass = self.end_pass(busy)?;
                let kind = if next_pass { PieceKind::End } else { PieceKind::Last };
                if !next_pass && let Some(q) = self.quantum.as_mut() {
                    q.last_host_ms = t0.elapsed().as_secs_f64() * 1e3;
                }
                if let Some(q) = self.quantum.as_mut()
                    && (!next_pass || self.eng.prefill_can_interleave())
                    && let Some(p) = q.open.take()
                {
                    q.timing.push_back((OpenPiece { kind, ..p }, self.eng.stream_event()?));
                }
                if !next_pass {
                    return Ok(());
                }
                if busy && self.eng.prefill_can_interleave() {
                    return Ok(());
                }
                continue;
            }
            let pass_rows: usize = self.pf.iter().map(|p| p.pass_rows).sum();
            let open_row = |eng: &Gpu| eng.prefill_cursor().map_or(0, |c| c.next_row);
            let before = if self.quantum.is_some() { open_row(&self.eng) } else { 0 };
            let more = match self.quantum.as_ref().and_then(|q| q.row_end) {
                Some(row_end) => self.eng.prefill_layer_rows(row_end)?,
                None => self.eng.prefill_layer()?,
            };
            // A cut that ran: the engine held a QSA layer open before or after the call.
            if let Some(q) = self.quantum.as_mut()
                && (before > 0 || open_row(&self.eng) > 0)
            {
                q.cut_calls += 1;
            }
            self.layer_credit = self.layer_credit.saturating_sub(pass_rows);
            if let Some(q) = self.quantum.as_mut() {
                self.eng.lane = 0;
                q.left = q.left.saturating_sub(1);
                if q.left > 0 {
                    continue;
                }
                q.row_end = None;
                // A piece ends here; an end piece only once the new pass has joined its PLE round.
                let can = self.eng.prefill_can_interleave();
                if let Some(p) = q.open.take_if(|p| matches!(p.kind, PieceKind::Layers | PieceKind::Bound) || can) {
                    q.timing.push_back((p, self.eng.stream_event()?));
                }
                // At most one piece between two decode launches: a grant that came with a round finished while the
                // piece was enqueued waits for the next call, after the worker launches the next round.
                if busy && can && !at_end(&self.eng) {
                    return Ok(());
                }
                // Idle lanes, a pass whose end joins its last piece, or the pass has not joined its PLE round yet: the next piece follows at once (after a
                // pass's last layer, its end).
                continue;
            }
            if !more {
                if self.end_pass(busy)? {
                    continue;
                }
                return Ok(());
            }
            self.eng.lane = 0;
        }
    }

    /// The open pass's end, after its last layer: lm_head on its last row, the MTP layer's KV, then either the
    /// prompt's next pass (true) or the start of its lanes (false). Runs with `eng.lane` at the pass's lane.
    fn end_pass(&mut self, busy: bool) -> anyhow::Result<bool> {
        self.eng.prefill_finish_async()?;
        if let Some(mr) = &self.mr {
            // The MTP layer's KV over the pass, paired with each row's next token.
            if let [p] = &self.pf[..] {
                self.eng.prefill_mtp_kv(&mr.head.mtp_kv(), p.req.prompt[p.from])?;
            } else {
                let next: Vec<u32> = self.pf.iter().map(|p| p.req.prompt[p.from]).collect();
                self.eng.prefill_mtp_kv_packed(&mr.head.mtp_kv(), &next)?;
            }
        }
        self.eng.lane = 0;
        // Only a solo prompt takes several passes.
        if self.pf.iter().any(|p| p.from < p.end) {
            if busy
                && self.cfg.drain_at_pass
                && let Some(mr) = self.mr.as_mut()
            {
                let ev = mr.drain(&mut self.eng)?;
                if let Err(bits) = check_rounds(&ev) {
                    // The open pass was aborted and its request failed: nothing is left to prefill.
                    self.reset_worker(bits)?;
                    return Ok(false);
                }
                self.deliver(ev);
            }
            // The new pass's PLE round is now at the reader's head: keep
            // going until its PLE layer is enqueued (the yield checks), or a
            // round pumped in between waits for its PLE rows forever.
            self.begin_pass()?;
            return Ok(true);
        }
        self.finish_prefill()?;
        Ok(false)
    }

    /// The host decoder's round: one token for every running lane.
    fn step_round(&mut self) -> anyhow::Result<()> {
        for lane in 0..self.lanes.len() {
            if self.lanes[lane].as_ref().is_some_and(|r| matches!(r.kind, Kind::Step { .. })) {
                self.step_lane(lane)?;
            }
        }
        Ok(())
    }

    /// One token for a host-decoded lane.
    fn step_lane(&mut self, lane: usize) -> anyhow::Result<()> {
        let max_ctx = self.eng.options().max_ctx;
        let Some(Running { pos, kind: Kind::Step { last }, .. }) = self.lanes[lane] else { return Ok(()) };
        if pos + 1 >= max_ctx {
            self.stop_lane(lane, true, FinishReason::Length);
            return Ok(());
        }
        if !self.grow(lane, pos + 1)? {
            self.page_error(lane);
            return Ok(());
        }
        self.eng.lane = lane;
        self.eng.pos = pos;
        let o = self.eng.step(&[last], None)?;
        self.eng.lane = 0;
        let mut r = self.lanes[lane].take().unwrap();
        r.pos += 1;
        // The step's full logits row, read at most once: by the pick (see sample.rs) or by the logprobs below.
        let mut row = sample::RowCache::default();
        let pick = self.pick(&mut r.req, &o, &mut row);
        self.lanes[lane] = Some(r);
        let tok = match pick {
            Ok(Some(t)) => t,
            Ok(None) => {
                self.stop_lane(lane, true, FinishReason::GrammarDone);
                return Ok(());
            }
            Err(e) => {
                let _ = self.lanes[lane].as_ref().unwrap().req.tx.send(failure_event(format!("grammar: {e:#}")));
                self.stop_lane(lane, false, FinishReason::Cancelled);
                return Ok(());
            }
        };
        let r = self.lanes[lane].as_mut().unwrap();
        let logprobs = match r.req.params.logprobs {
            None => None,
            Some(n) => match sample::logprobs(&o, tok, n, self.cfg.real_vocab, &mut row, || -> anyhow::Result<Vec<f32>> { Ok(self.eng.logits_all(1)?) }) {
                Ok(l) => Some(l),
                Err(e) => {
                    let _ = r.req.tx.send(EngineEvent::Error(format!("logprobs: {e:#}")));
                    self.stop_lane(lane, false, FinishReason::Cancelled);
                    return Ok(());
                }
            },
        };
        let r = self.lanes[lane].as_mut().unwrap();
        match r.req.emit(tok, logprobs) {
            Some(reason) => self.stop_lane(lane, reason != FinishReason::Cancelled, reason),
            None => r.kind = Kind::Step { last: tok },
        }
        Ok(())
    }

    /// Keeps a lane's page row a page and a round ahead of `len`; false if the
    /// pool cannot (the lane must stop).
    fn grow(&mut self, lane: usize, len: usize) -> anyhow::Result<bool> {
        match self.sched.grow(lane, len) {
            Some(new) if !new.is_empty() => {
                let start = self.sched.page_rows[lane].len() - new.len();
                self.eng.set_page_row(lane, start, &new)?;
                Ok(true)
            }
            Some(_) => Ok(true),
            None => Ok(false),
        }
    }

    /// The pool could not grow an admitted lane. Admission reserves up to min(max_tokens, reserve_max_new) new tokens
    /// per request, and a lane that uses that up renews it when the pool can cover the next chunk
    /// (Scheduler::admit_reserving, Scheduler::grow). So this happens only to a lane past its reservation
    /// whose renewal did not fit, when the pool is dry (several long lanes outgrowing the pool together). The request
    /// fails loudly and is not cached. It never ends as if it had reached its length (an earlier version did: at 64
    /// requests of 32K, some ended short with finish_reason length and no error).
    fn page_error(&mut self, lane: usize) {
        if let Some(r) = self.lanes[lane].as_ref() {
            let _ = r.req.tx.send(EngineEvent::Error(format!("KV pages exhausted at {} tokens (lane {lane})", r.pos + 1)));
        }
        self.stop_lane(lane, false, FinishReason::Cancelled);
    }

    /// A device error with no lane to blame (`bits`, [`check_rounds`]): the rounds' output cannot be trusted,
    /// and neither can the lanes' device state. Fails every request that holds a lane or an open pass with one
    /// clear error, quiesces the rounds, re-zeroes the device's error words, frees every lane, clears the prefix
    /// cache (whose entries were written by rounds that may have been wrong) and the encoder rows of all pictures, and
    /// goes on serving. Requests without pictures that still wait for a lane have touched no device state, and stay queued. /health says degraded afterwards.
    ///
    /// An `Err` means the reset itself failed on a CUDA call: the caller does not serve on (the process exits,
    /// [`crate::EXIT_WORKER_RESET_FAILED`]); there is no in-process CUDA re-initialisation.
    fn reset_worker(&mut self, bits: u32) -> anyhow::Result<()> {
        // ERR_ROWS and ERR_CATCHUP guard invariants of round construction and are not expected in service: round_lanes
        // trims every round to the row cap, and a lane's catch-up rows never exceed its verified rows (the comments at
        // kernels/round.cu round_prep, round_lanes and round_catchup_inputs). Test builds force this path on purpose
        // (DGX_DEBUG_GLOBAL_ERROR_AFTER_TOKENS), so the assertion is off there; release builds compile it out.
        #[cfg(not(feature = "debug-poison"))]
        debug_assert!(bits & (ERR_ROWS | ERR_CATCHUP) == 0, "device round error {bits:#x}: a round-construction invariant broke");
        let reason = format!("device round error {bits:#x} with no lane attribution (ERR_ROWS {ERR_ROWS:#x}, ERR_CATCHUP {ERR_CATCHUP:#x})");
        let msg = format!("the engine hit a device error ({reason}) and was reset; the request was stopped, retry it");
        let hit: Vec<RequestId> = self
            .lanes
            .iter()
            .flatten()
            .filter(|r| !matches!(r.kind, Kind::Round { stopping: Some(_) }))
            .map(|r| r.req.id)
            .chain(self.pf.iter().filter(|p| !p.cancelled).map(|p| p.req.id))
            .chain(self.seeing.iter().map(|r| r.id))
            .chain(self.waiting.iter().filter(|r| r.media.is_some()).map(|r| r.id))
            .collect();
        eprintln!("dgx-engine: {reason}; failing requests {hit:?} and resetting the worker");
        fail_running(&self.lanes, &msg);
        for p in self.pf.iter().filter(|p| !p.cancelled) {
            p.req.fail(msg.clone());
        }
        // The rows of pictures were written on the same device: a request that waits with them ends too.
        let (media, text) = std::mem::take(&mut self.waiting).into_iter().partition(|r: &Req| r.media.is_some());
        self.waiting = text;
        let media: VecDeque<Req> = media;
        for r in media.into_iter().chain(std::mem::take(&mut self.seeing)) {
            r.fail(msg.clone());
        }
        if let Err(e) = self.reset_device() {
            return Err(anyhow::Error::new(ResetFailed(format!("{e:#}"))));
        }
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        self.counts.robust.reset(now, &reason);
        eprintln!("dgx-engine: worker reset done; serving again (/health says degraded until health_clean_rounds rounds finish clean)");
        Ok(())
    }

    /// The device and bookkeeping part of [`reset_worker`](Self::reset_worker); any error is a CUDA call that failed.
    fn reset_device(&mut self) -> anyhow::Result<()> {
        // An open pass: run it to the join with its PLE round, then abort it (as `cancel` does for a lone pass).
        if !self.pf.is_empty() {
            self.eng.lane = self.pf[0].lane;
            while !self.eng.prefill_can_interleave() && self.eng.prefill_layer()? {}
            self.eng.prefill_abort()?;
            if let Some(mr) = &self.mr {
                mr.prefill_guard(&mut self.eng, false);
            }
            self.eng.lane = 0;
            for p in std::mem::take(&mut self.pf) {
                self.release_lane(p.lane, false);
            }
        }
        if let Some(mr) = self.mr.as_mut() {
            // STOP every running lane, let the queued rounds finish, then clear the error words. Only after that is a
            // round safe to launch (the next round_prep checks them); one more round applies the STOPs.
            let last = stop_round_lanes(&mut self.lanes, &mut |l| mr.stop(l));
            // The rounds this drain finishes run round_lanes, so they may already apply the STOPs.
            mr.drain(&mut self.eng)?;
            mr.reset_round_errors(&mut self.eng)?;
            eprintln!("dgx-engine: worker reset: queued rounds finished, error words cleared; ops applied {} of {last}", mr.applied);
            let eng = &mut self.eng;
            wait_stops_applied(last, |pass| {
                if let Some(pass) = pass {
                    // STOPs still posted: a lane op is pending, so the round driver is busy and launches one round.
                    mr.pump_max(eng, 1)?;
                    let ev = mr.drain(eng)?;
                    eprintln!(
                        "dgx-engine: worker reset: pass {pass}: rounds {:?}, ops applied {} of {last}, error {:#x}, in flight {}",
                        ev.rounds,
                        mr.applied,
                        ev.error,
                        mr.in_flight()
                    );
                    // A lane still running until its STOP applies may report a non-finite row again: its request has
                    // already failed, so only the global word must be clear.
                    anyhow::ensure!(ev.error == 0, "the device error word is still set after the reset (error {:#x})", ev.error);
                }
                Ok(mr.applied)
            })?;
        }
        // Bounded: a hung stream ends in the reset-failed exit (code 70), never a hang.
        self.eng.sync_bounded(std::time::Duration::from_secs(30))?;
        // Insert checks still pending have finished with the stream; the cache is cleared below anyway, so their
        // snapshots are dropped and their lanes (a finished turn's, or a deferred release's) freed with nothing cached.
        for lane in 0..self.pending.len() {
            if let Some(pp) = self.prompt_pending[lane].take() {
                self.sched.snaps.release(pp.snap);
            }
            let deferred = self.release_deferred[lane].take().is_some();
            if let Some(p) = self.pending[lane].take() {
                if let Some(s) = p.snap {
                    self.sched.snaps.release(s);
                }
                release_in(&mut self.sched, &mut self.mb, lane, false);
            } else if deferred {
                release_in(&mut self.sched, &mut self.mb, lane, false);
            }
        }
        let mr = &mut self.mr;
        release_everything(&mut self.lanes, &mut self.sched, &mut self.mb, &mut |l| {
            if let Some(mr) = mr.as_mut() {
                mr.set_constrained(l, false);
            }
        });
        self.layer_credit = 0;
        if let Some(q) = self.quantum.as_mut() {
            q.reset();
        }
        self.first_round_until = None;
        self.lane_wait.over();
        if let Some(eyes) = self.eyes.as_mut() {
            let (sight, mut tower) = eyes.split(&self.eng);
            sight.reset(&mut tower);
        }
        Ok(())
    }

    /// The speculative loop's turn: hand out finished rounds' tokens, free
    /// stopped lanes, grow page rows (before launching: up to 2 rounds run ahead
    /// of what the host knows, within the scheduler's ROUND_TOKENS margin), keep
    /// rounds queued, and step host-decoded lanes between drained rounds.
    fn spec_round(&mut self) -> anyhow::Result<()> {
        let ev = self.mr.as_mut().unwrap().poll(&mut self.eng);
        if let Err(bits) = check_rounds(&ev) {
            return self.reset_worker(bits);
        }
        #[cfg(feature = "debug-poison")]
        if let Some(t) = self.debug.global_after_tokens {
            self.debug.tokens += ev.tokens.iter().map(Vec::len).sum::<usize>() as u64;
            if self.debug.tokens >= t {
                self.debug.global_after_tokens = None;
                eprintln!("debug-poison: raising a device error with no lane after {} delivered tokens", self.debug.tokens);
                self.mr.as_mut().unwrap().debug_raise_round_error(&mut self.eng)?;
            }
        }
        if !ev.rounds.is_empty() {
            let d = &self.mr.as_ref().unwrap().driver;
            dbg_line!("driver on {:?} history {:?}", d.on, d.history.iter().map(Vec::len).collect::<Vec<_>>());
        }
        if debug() {
            use std::sync::atomic::AtomicU64;
            static LAST: AtomicU64 = AtomicU64::new(0);
            let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
            if LAST.swap(now, Ordering::Relaxed) != now {
                let t = self.eng.ple.reader().table();
                let mr = self.mr.as_ref().unwrap();
                dbg_line!("ple version {} consumed {} ready {} complete {}; in flight {} busy {}", t.version(), t.consumed(), t.ready(), t.is_complete(), mr.in_flight(), mr.busy());
            }
        }
        self.deliver(ev);
        #[cfg(dgx_muse)]
        self.piece_before_round()?;
        let max_ctx = self.eng.options().max_ctx;
        // Two rounds of up to seq_rows rows can be in flight, copy rounds included (this
        // was 2 * (max_depth + 1), short of a copy round's 32 rows). A request within the usable
        // context reaches its max_tokens first.
        let usable = crate::usable_context(max_ctx, self.eng.options().seq_rows);
        for lane in 0..self.lanes.len() {
            let Some(r) = &self.lanes[lane] else { continue };
            if !matches!(r.kind, Kind::Round { stopping: None }) {
                continue;
            }
            let len = r.pos + 1;
            if at_context_end(len, usable) {
                self.stop_lane(lane, true, FinishReason::Length);
            } else if !self.grow(lane, len)? {
                self.page_error(lane);
            }
        }
        // Host-decoded lanes, but not while an open pass's PLE round is still queued
        // ahead of the reader (a step's own round would overtake it).
        let pass_waits = !self.pf.is_empty() && !self.eng.prefill_can_interleave();
        if !pass_waits && self.lanes.iter().flatten().any(|r| matches!(r.kind, Kind::Step { .. })) {
            // The host decoder synchronises the stream: drain the rounds first, and let
            // its PLE rounds go straight to the reader.
            let ev = self.mr.as_mut().unwrap().drain(&mut self.eng)?;
            if let Err(bits) = check_rounds(&ev) {
                return self.reset_worker(bits);
            }
            self.deliver(ev);
            let mr = self.mr.as_ref().unwrap();
            mr.prefill_guard(&mut self.eng, true);
            self.eng.ple.defer = false;
            let r = self.step_round();
            self.eng.ple.defer = true;
            self.mr.as_ref().unwrap().prefill_guard(&mut self.eng, false);
            r?;
        }
        // With no lane decoding (only STOPs to apply), one round in flight is enough.
        let decoding = self.lanes.iter().flatten().any(|r| matches!(r.kind, Kind::Round { stopping: None }));
        // See rounds_to_queue.
        let admitting = !self.waiting.is_empty() && self.sched.lanes.free_lane().is_some();
        let mr = self.mr.as_mut().unwrap();
        let due = first_round_due(self.first_round_until, mr.rounds_launched());
        if !due {
            self.first_round_until = None;
        }
        // One while the vision tower works, so that its steps come between the rounds.
        let most = if self.seeing.is_empty() { rounds_to_queue(decoding, !self.pf.is_empty(), admitting, due) } else { 1 };
        mr.pump_max(&mut self.eng, most)?;
        Ok(())
    }

    /// With text first: the granted piece of the open prompt goes behind the round that has just ended, and the caller queues
    /// the next round behind the piece. Before the lanes' pages grow, because a prompt's last piece starts its lanes.
    #[cfg(dgx_muse)]
    fn piece_before_round(&mut self) -> anyhow::Result<()> {
        let writers = self.lanes.iter().flatten().any(|r| matches!(r.kind, Kind::Round { stopping: None }));
        let ended = !self.mr.as_ref().is_some_and(|m| m.in_flight() > 0);
        if !piece_first(self.text_first.is_some(), self.quantum.as_ref().is_some_and(|q| q.grant), ended, writers) {
            return Ok(());
        }
        self.prefill()?;
        // Not used (a cancel comes first, say): it must not run behind the next round, whose text is not known.
        if let Some(q) = self.quantum.as_mut() {
            q.grant = false;
        }
        Ok(())
    }

    /// With text first, after finished rounds: the open prompt's next piece may run only when no round is queued any more and
    /// the sessions that stream have text to read, or have had their extra rounds.
    #[cfg(dgx_muse)]
    fn grant_by_text(&mut self) {
        if self.pf.is_empty() {
            return;
        }
        let ended = !self.mr.as_ref().is_some_and(|m| m.in_flight() > 0);
        let lanes = &self.lanes;
        if let (Some(rule), Some(q)) = (self.text_first.as_mut(), self.quantum.as_mut()) {
            q.grant = ended && {
                let now = rule.look(LOOK_LIMIT, || lane_texts(lanes));
                rule.piece_may_run(&now)
            };
        }
    }

    /// Hands out the tokens of finished rounds and frees lanes whose STOP applied.
    fn deliver(&mut self, ev: LaneEvents) {
        self.fail_if_reader_failed();
        // Lanes the device flagged fail alone: their request gets the error and the lane stops, so the
        // token loop below skips it; every other lane's tokens go out as usual. The device's words are then
        // cleared, and the host's copy of the global bit the same error raised.
        let clean = ev.error == 0 && ev.lane_error.is_empty();
        if !ev.lane_error.is_empty() {
            // The cause can be in a picture's rows: the next request with that picture gets new ones.
            for &(lane, bits) in &ev.lane_error {
                if bits & LERR_NONFINITE != 0
                    && let (Some(Some(r)), Some(eyes)) = (self.lanes.get(lane), self.eyes.as_mut())
                    && let Some(m) = &r.req.media
                {
                    m.ids().for_each(|id| eyes.sight.store.forget(id));
                }
            }
            let mr = &mut self.mr;
            fail_lanes(&mut self.lanes, &mut self.sched, &mut self.mb, &mut |l| mr.as_mut().unwrap().stop(l), &self.counts.robust, &ev.lane_error);
            if let Some(mr) = self.mr.as_mut() {
                for &(lane, bits) in &ev.lane_error {
                    mr.clear_lane_error(lane, bits);
                }
                mr.driver.error &= !covered_global_bits(&ev.lane_error);
            }
        }
        if !ev.rounds.is_empty() {
            if clean {
                self.counts.robust.clean_rounds(ev.rounds.len() as u32);
            } else {
                self.counts.robust.unclean_round();
            }
        }
        if let Some(t0) = self.trace
            && !ev.rounds.is_empty()
        {
            eprintln!("[round] {:.3} ms rounds {:?} tokens {:?}", t0.elapsed().as_secs_f64() * 1e3, ev.rounds, ev.tokens.iter().map(Vec::len).collect::<Vec<_>>());
            if let Some(l) = self.mr.as_mut().and_then(|m| m.driver.stamp_log.as_mut()) {
                for (t, rows, v, d, soft) in l.drain(..) {
                    eprintln!("[stamp] round {t} rows {rows} verify_us {v:.0} draft_us {d:.0} soft {soft}");
                }
            }
            if let Some(m) = self.mr.as_mut() {
                for (t, lanes) in m.driver.lane_log.drain(..) {
                    let f: Vec<String> = lanes.iter().map(|(l, c, d, a)| format!("{l}:{c}:{d}:{a}")).collect();
                    eprintln!("[lanes] round {t} lane:ctx:drafts:accepted {}", f.join(" "));
                }
                for (t, c) in m.driver.copy_log.drain(..) {
                    eprintln!("{}", copy_stat_line(t, &c));
                }
            }
        }
        if !ev.rounds.is_empty() {
            dbg_line!("rounds {:?} applied {} tokens {:?}", ev.rounds, ev.applied, ev.tokens.iter().map(Vec::len).collect::<Vec<_>>());
        }
        if !ev.rounds.is_empty() {
            self.layer_credit += ev.rounds.len() * self.cfg.prefill_rows_per_round;
            if let Some(q) = self.quantum.as_mut() {
                q.grant = true;
            }
        }
        let mut lps = ev.logprobs.into_iter();
        for (lane, toks) in ev.tokens.into_iter().enumerate() {
            let lp = lps.next().unwrap_or_default();
            let Some(r) = self.lanes.get_mut(lane).and_then(Option::as_mut) else { continue };
            if !matches!(r.kind, Kind::Round { stopping: None }) {
                continue;
            }
            for (i, tok) in toks.into_iter().enumerate() {
                r.pos += 1;
                let logprobs = r.req.params.logprobs.and_then(|n| {
                    let (logprob, top) = lp.get(i)?;
                    Some(dgx_server::engine::TokenLogprobs { logprob: *logprob, top: top.iter().take(n.max(1) as usize).copied().collect() })
                });
                let stop_tok = !r.req.params.ignore_eos && r.req.params.stop_token_ids.contains(&tok);
                let grammar_err = match r.req.grammar.as_mut() {
                    Some(g) if !stop_tok => g.consume(tok).err(),
                    _ => None,
                };
                if let Some(e) = grammar_err {
                    let _ = r.req.tx.send(failure_event(format!("grammar: {e:#}")));
                    self.stop_lane(lane, false, FinishReason::Cancelled);
                    break;
                }
                if r.req.emitted == 0 {
                    dbg_line!("first req {} lane {lane}", r.req.id);
                }
                if let Some(reason) = r.req.emit(tok, logprobs) {
                    let finished = reason != FinishReason::Cancelled;
                    self.stop_lane(lane, finished, reason);
                    break;
                }
                if r.req.grammar.is_some() {
                    let mr = self.mr.as_mut().unwrap();
                    let r = self.lanes[lane].as_mut().unwrap();
                    match publish_mask(mr, lane, &mut r.req, self.cfg.real_vocab) {
                        Ok(true) => {}
                        Ok(false) => self.stop_lane(lane, true, FinishReason::GrammarDone),
                        Err(e) => {
                            let _ = r.req.tx.send(failure_event(format!("grammar: {e:#}")));
                            self.stop_lane(lane, false, FinishReason::Cancelled);
                        }
                    }
                    break;
                }
            }
        }
        for lane in 0..self.lanes.len() {
            if let Some(Running { kind: Kind::Round { stopping: Some((seq, finished)) }, .. }) = self.lanes[lane]
                && ev.applied >= seq
            {
                let r = self.lanes[lane].take().unwrap();
                self.mr.as_mut().unwrap().set_constrained(lane, false);
                match self.cache_turn(lane, &r, finished) {
                    Ok(true) => {}
                    Ok(false) => self.finish_lane(lane, &r, finished),
                    Err(e) => {
                        eprintln!("turn cache: lane {lane}: {e:#}; released without caching");
                        self.finish_lane(lane, &r, finished);
                    }
                }
            }
        }
        #[cfg(dgx_muse)]
        {
            if !ev.rounds.is_empty() {
                self.grant_by_text();
            }
        }
    }

    /// With DGX_PROMPT_SNAP: caches the lane's state at the end of its prefill, the
    /// prompt but its last token, as a completion. Called before the lane's first round, so
    /// the state is the prefill's (no replay rows) and the snapshot copy is stream-ordered
    /// before any round touches the lane. No slot (nothing can be freed): nothing cached.
    fn cache_prompt_end(&mut self, lane: usize, id: RequestId) -> anyhow::Result<()> {
        let Some(snap) = self.sched.alloc_snapshot_for(lane) else { return Ok(()) };
        if let Err(e) = self.eng.save_snapshot(lane, snap as usize) {
            self.sched.snaps.release(snap);
            return Err(e.into());
        }
        if self.insert_check {
            // The check runs on the stream with no wait, in the lane's second slot; poll_inserts caches or
            // rejects the snapshot when it answers (a release of the lane waits for that, release_or_defer).
            let c = self.sched.prompt_end_to_cache(lane, snap);
            let slot = self.lanes.len() + lane;
            if self.eng.cached_state_check_start(slot, &c.pages, c.rows, &c.snaps)? {
                self.prompt_pending[lane] = Some(PromptPending { id, snap, started: std::time::Instant::now() });
            } else {
                // Unreachable: a lane is re-admitted only after its prompt-end check answered (release_or_defer).
                debug_assert!(false, "lane {lane}: prompt-end check slot busy");
                eprintln!("dgx-engine: insert check: lane {lane} request {id} prompt end: the lane's check slot is busy; not cached");
                self.counts.robust.prompt_snap_skipped(crate::robust::PromptSkip::CheckBusy);
                self.sched.snaps.release(snap);
            }
            return Ok(());
        }
        let cached = self.sched.cache_prompt_end(lane, snap);
        dbg_line!("prompt snap: lane {lane}: {}", if cached { "cached" } else { "not adopted" });
        Ok(())
    }

    /// For a lane that finished normally and stopped on the device where
    /// the host stopped it, folds its pending GDN rows, snapshots its state at the
    /// committed length and caches the completion with the prompt, then releases
    /// the lane. False if it does not apply (the caller releases the lane as usual).
    fn cache_turn(&mut self, lane: usize, r: &Running, finished: bool) -> anyhow::Result<bool> {
        if !(finished && r.dstop) {
            return Ok(false);
        }
        // The device stop is in the newest published round once the STOP applied:
        // it happened in the round that emitted the stop, at or before the one
        // that applied the host's op. None: the host stopped elsewhere (it cannot
        // here, short of a mismatch), so nothing is cached.
        let Some((len, replay)) = self.mr.as_ref().unwrap().held(lane) else { return Ok(false) };
        let (prompt, out) = (&r.req.prompt, &r.req.generated);
        let Some(fed) = fed_reply(len as usize, prompt.len(), out.len()) else {
            dbg_line!("turn cache: lane {lane}: device length {len}, host {} + {}; not cached", prompt.len(), out.len());
            return Ok(false);
        };
        // Without DGX_PROMPT_SNAP a finished turn takes any slot (a free one, or one evicted from the
        // cache). With it, the lane's own shallowest prefill slot comes before eviction, else the
        // only cached snapshot of a 32K+ prompt, its prompt end, would be evicted to cache the turn. That also
        // caches turns of prompts that fill the pool, within the opt-in only.
        let committed: Vec<u32> = r.req.key().iter().chain(&out[..fed]).copied().collect();
        let slot = if self.prompt_snap {
            self.sched.alloc_snapshot_for(lane)
        } else if same_turn_waits(&self.pending, &committed) {
            None // The cache takes a turn once, so no other snapshot is dropped for this one.
        } else {
            self.sched.alloc_turn_snapshot(lane, &committed)
        };
        let Some(snap) = slot else { return Ok(false) };
        if let Err(e) = self.eng.fold_lane(lane, replay).and_then(|()| self.eng.save_snapshot(lane, snap as usize)) {
            self.sched.snaps.release(snap);
            return Err(e.into());
        }
        // The "turn cache: lane N: cached ..." line prints when the cache takes it (commit_insert), after the check.
        self.insert_lane(lane, r.req.id, committed, prompt.len(), Some((snap, replay)));
        Ok(true)
    }

    /// A lane whose STOP applied and whose turn is not cached as a completion: `finished` caches its prompt (after the
    /// insert check), else it is released with nothing cached.
    fn finish_lane(&mut self, lane: usize, r: &Running, finished: bool) {
        if finished {
            self.insert_lane(lane, r.req.id, r.req.key().to_vec(), r.req.prompt.len(), None);
        } else {
            self.release_lane(lane, false);
        }
    }

    /// Hands a finished lane to the prefix cache: a cached turn (`tokens` the committed tokens, `turn` its snapshot
    /// and replay rows) or the prompt alone (`turn` None). With the insert check on it starts the lane's check
    /// on the stream and leaves the lane pending; [`poll_inserts`](Self::poll_inserts) inserts or rejects once the check
    /// answers.
    fn insert_lane(&mut self, lane: usize, id: RequestId, tokens: Vec<u32>, prompt_len: usize, turn: Option<(u32, u32)>) {
        self.fail_if_reader_failed();
        let (snap, replay) = (turn.map(|t| t.0), turn.map_or(0, |t| t.1));
        if !self.insert_check {
            return self.commit_insert(lane, &tokens, snap, replay);
        }
        let c = self.sched.to_cache(lane, tokens.len(), snap);
        #[cfg(feature = "debug-poison")]
        if self.debug.poison_insert_lane == Some(lane)
            && let Some(&last) = c.pages.last()
        {
            // The last page that the cache takes (a restored prefix's pages may be shared with cached entries).
            self.debug.poison_insert_lane = None;
            eprintln!("debug-poison: poisoning page {last} of finished lane {lane} (request {id}) before its insert check");
            match self.eng.debug_fill_page(last, 0xff) {
                Ok(()) => self.debug.poisoned = Some((lane, last)),
                Err(e) => eprintln!("debug-poison: {e:#}"),
            }
        }
        match self.eng.cached_state_check_start(lane, &c.pages, c.rows, &c.snaps) {
            Ok(true) => self.pending[lane] = Some(Pending { id, tokens, prompt_len, snap, replay, started: std::time::Instant::now() }),
            Ok(false) => {
                // Unreachable: a finished lane stays held until its check answers, so its slot is free at its next finish.
                debug_assert!(false, "lane {lane}: finish check slot busy");
                eprintln!("dgx-engine: insert check: lane {lane} request {id}: the lane's check slot is busy; released without caching");
                self.reject_insert(lane, snap);
            }
            Err(e) => {
                eprintln!("dgx-engine: insert check: lane {lane} request {id}: {e:#}; released without caching");
                self.reject_insert(lane, snap);
            }
        }
    }

    /// Caches a finished lane's state and releases the lane (see [`insert_lane`](Self::insert_lane)).
    fn commit_insert(&mut self, lane: usize, tokens: &[u32], snap: Option<u32>, replay: u32) {
        match snap {
            Some(s) => {
                dbg_line!("turn cache: lane {lane}: cached {} tokens (replay {replay}) in snapshot {s}", tokens.len());
                self.sched.finish_completion(&mut self.mb, lane, tokens, s);
                self.sched.on_applied(self.mb.posted);
                if kv_trace() {
                    self.kv_line(format_args!("release lane {lane} finished true (turn cached)"));
                }
            }
            None => self.release_lane(lane, true),
        }
    }

    /// Releases a finished lane with nothing cached, and its turn's snapshot slot.
    fn reject_insert(&mut self, lane: usize, snap: Option<u32>) {
        if let Some(s) = snap {
            self.sched.snaps.release(s);
        }
        self.release_lane(lane, false);
    }

    /// Takes the answers of finished insert checks, without waiting: a clean lane's state is cached, a lane
    /// with a non-finite value is released with nothing cached (a log line and `dgx_nonfinite_cache_rejects_total`;
    /// its request has already returned).
    /// Test builds only (DGX_DEBUG_HOLD_INSERT_MS): an insert check enqueued at `started` is not read before the hold
    /// has passed, so the take can reach the paths that wait for it (a follow-up's wait, a deferred release).
    /// Always false in a release build.
    fn held(&self, started: std::time::Instant) -> bool {
        #[cfg(feature = "debug-poison")]
        if let Some(h) = self.debug.hold_insert {
            return started.elapsed() < h;
        }
        let _ = started;
        false
    }

    fn poll_inserts(&mut self) -> anyhow::Result<()> {
        self.fail_if_reader_failed();
        let lanes = self.lanes.len();
        for lane in 0..self.pending.len() {
            // The prompt end first: it keys on the lane's prompt, which a finished turn's insert or a deferred release
            // hands back to the scheduler.
            if let Some(pp) = &self.prompt_pending[lane]
                && !self.held(pp.started)
                && let Some(ok) = self.eng.cached_state_check_poll(lanes + lane)?
            {
                let pp = self.prompt_pending[lane].take().unwrap();
                let cached = resolve_prompt_end(&mut self.sched, &mut self.mb, lane, pp, ok, &mut self.release_deferred[lane], &self.counts.robust);
                dbg_line!("prompt snap: lane {lane}: {}", if cached { "cached" } else { "not adopted" });
            }
            // A finished turn waits for its prompt end's answer (on the same stream, it answers first).
            let Some(p) = &self.pending[lane] else { continue };
            if self.prompt_pending[lane].is_some() || self.held(p.started) {
                continue;
            }
            let Some(ok) = self.eng.cached_state_check_poll(lane)? else { continue };
            let p = self.pending[lane].take().unwrap();
            if ok {
                self.commit_insert(lane, &p.tokens, p.snap, p.replay);
            } else {
                eprintln!("dgx-engine: insert check: lane {lane} request {}: non-finite value in the state to cache; not cached", p.id);
                self.counts.robust.cache_reject();
                // Test builds: the poisoned page goes back to the pool clean (its first bytes zeroed after the scan).
                #[cfg(feature = "debug-poison")]
                if let Some((l, page)) = self.debug.poisoned
                    && l == lane
                {
                    self.debug.poisoned = None;
                    self.eng.debug_fill_page(page, 0)?;
                }
                self.reject_insert(lane, p.snap);
            }
        }
        Ok(())
    }

    /// The lane's next token, with the device sampler's distribution (sample.rs): mask first, then
    /// temperature, top_k, min_p and top_p. The top 64 answers when it provably gives that distribution;
    /// otherwise the full logits row is read once into `row` and sampled from. None when the grammar
    /// allows nothing.
    fn pick(&self, req: &mut Req, o: &dgx_engine::StepOut, row: &mut sample::RowCache) -> anyhow::Result<Option<u32>> {
        let fetch = || -> anyhow::Result<Vec<f32>> { Ok(self.eng.logits_all(1)?) };
        // Ids at or above the tokenizer's vocabulary are padding in the logits row: never allowed.
        let vocab = self.cfg.real_vocab;
        let Some(g) = req.grammar.as_mut() else {
            return sample::choose(o, &req.params, &mut req.rng, |t| (t as usize) < vocab, row, fetch);
        };
        let mask = g.mask()?;
        let tok = sample::choose(o, &req.params, &mut req.rng, |t| (t as usize) < vocab && mask.is_allowed(t), row, fetch)?;
        if let Some(t) = tok
            && !req.params.stop_token_ids.contains(&t)
        {
            g.consume(t)?;
        }
        Ok(tok)
    }
}

/// Rounds `spec_round` keeps queued. One while a pass is open (see
/// MultiRound::pump_max), while no lane decodes (only STOPs to apply), or while a
/// request waits for a free lane (a pass opens only with at most one round queued);
/// two otherwise. With `first_round_due` (`first_round_ahead`, lanes just
/// started) two even while a request waits: the next pass then opens behind the
/// started lanes' first running round, not behind the op round alone.
fn rounds_to_queue(decoding: bool, pass_open: bool, admitting: bool, first_round_due: bool) -> u32 {
    if decoding && !pass_open && (!admitting || first_round_due) { 2 } else { 1 }
}

/// Whether the started lanes' first running round is still to be launched:
/// `until` is the launch count at the starts plus two (the op round, then theirs).
fn first_round_due(until: Option<u32>, launched: u32) -> bool {
    until.is_some_and(|u| launched < u)
}

/// Whether admit() waits for the started lanes' first running round to be launched. Only while a lane decodes:
/// with none, nothing is left to protect, and no round need launch.
///
/// The wait ends after at most one poll. A pass opens with at most one round in flight, and stays at one while
/// open, so at the starts at most one round is in flight. While admit() waits it opens nothing, so no pass is
/// open; a lane decodes, so `rounds_to_queue` is 2 while the round is due, and `spec_round` launches whenever
/// fewer than 2 are in flight. admit() launches nothing. With 0 in flight at the starts, spec_round launches the
/// op round and the first running round at once (no wait). With 1, it launches the op round; the next poll frees
/// a slot, and the same spec_round launches the first running round. Either way the launch count reaches `until`,
/// and `first_round_due` clears.
fn first_round_wait(until: Option<u32>, launched: u32, decoding: bool) -> bool {
    decoding && first_round_due(until, launched)
}

/// Whether a refused admission (NoPages) is retried without the prefix cache: only on an idle engine (no lane
/// running, no pass open), where no page will free by waiting. A busy engine waits instead.
fn retry_cold(busy: bool, no_pages: bool) -> bool {
    no_pages && !busy
}

#[cfg(test)]
mod retry_cold_tests {
    use super::retry_cold;

    #[test]
    fn only_an_idle_engine_refused_for_pages_retries_cold() {
        assert!(retry_cold(false, true));
        assert!(!retry_cold(true, true), "a busy engine waits");
        assert!(!retry_cold(false, false), "other refusals are not retried");
        assert!(!retry_cold(true, false));
    }
}

/// The global device error bits (`ERR_*`) that a lane's `LERR_*` bit explains: the device raises a lane's
/// catch-up bit next to the sticky global catch-up bit, so the lane's request fails alone.
fn covered_global_bits(lane_error: &[(usize, u32)]) -> u32 {
    if lane_error.iter().any(|&(_, b)| b & LERR_CATCHUP != 0) { ERR_CATCHUP } else { 0 }
}

/// STOPs every lane that runs in the rounds, for the worker reset, and gives the highest op seq among the STOPs of all lanes; 0 if no lane is in the
/// rounds. A STOP that was posted before (a request that has ended or was cancelled) counts too: the reset releases that lane as well, so the device
/// must have applied it first. Else an old round could still write tokens for the lane's next request.
fn stop_round_lanes(lanes: &mut [Option<Running>], post_stop: &mut dyn FnMut(usize) -> u32) -> u32 {
    let mut last = 0;
    for (lane, r) in lanes.iter_mut().enumerate().filter_map(|(l, r)| Some((l, r.as_mut()?))) {
        if matches!(r.kind, Kind::Round { stopping: None }) {
            r.kind = Kind::Round { stopping: Some((post_stop(lane), false)) };
        }
        if let Kind::Round { stopping: Some((seq, _)) } = r.kind {
            last = last.max(seq);
        }
    }
    last
}

/// A round that ran without its forward or catch-up (sticky device bits) emitted wrong tokens. Bits that a
/// lane's error explains are handled per lane ([`fail_lanes`]); `Err(bits)` are the ones with no lane, which
/// reset the worker ([`Worker::reset_worker`]).
/// The worker reset's wait for its STOP ops (up to op seq `last`): `step(None)` returns the ops the device has applied
/// so far; `step(Some(pass))` launches one round, drains it and returns the ops applied after it. The rounds the reset
/// drained before calling this may already have applied every STOP: then no round is launched and
/// the wait succeeds. Otherwise up to 4 rounds run; an `Err` means the STOPs never applied.
fn wait_stops_applied(last: u32, mut step: impl FnMut(Option<u32>) -> anyhow::Result<u32>) -> anyhow::Result<()> {
    let mut applied = step(None)?;
    for pass in 1..=4 {
        if applied >= last {
            return Ok(());
        }
        applied = step(Some(pass))?;
    }
    anyhow::ensure!(applied >= last, "the STOP ops (up to {last}) were not applied after the reset (applied {applied})");
    Ok(())
}

fn check_rounds(ev: &LaneEvents) -> Result<(), u32> {
    match ev.error & !covered_global_bits(&ev.lane_error) {
        0 => Ok(()),
        bits => Err(bits),
    }
}

/// The error a client gets for a lane's device error `bits`.
fn lane_error_message(bits: u32, id: RequestId) -> String {
    if bits & LERR_NONFINITE != 0 {
        format!("non-finite value in the model's output (request {id}); the request was stopped")
    } else if bits & LERR_CATCHUP != 0 {
        format!("the speculative round's catch-up overflowed in this request's lane (request {id}); the request was stopped, retry it")
    } else if bits & LERR_NO_TOKEN != 0 {
        format!("the sampler gave this request no token (request {id}); the request was stopped")
    } else {
        format!("device error bits {bits:#x} in this request's lane (request {id}); the request was stopped")
    }
}

/// Releases `lane` to the scheduler now, or, while its prompt-end insert check is pending, records the release in
/// `deferred` for [`resolve_prompt_end`] to do. The lane therefore cannot be re-admitted while its check slot
/// is busy. True if released now.
fn release_or_defer(sched: &mut Scheduler, mb: &mut Mailbox, prompt_pending: &[Option<PromptPending>], deferred: &mut [Option<bool>], lane: usize, finished: bool) -> bool {
    if prompt_pending[lane].is_some() {
        debug_assert!(deferred[lane].is_none(), "lane {lane} released twice while its prompt-end check is pending");
        deferred[lane] = Some(finished);
        return false;
    }
    release_in(sched, mb, lane, finished);
    true
}

/// Lane `lane`'s prompt-end check answered `ok`: a finite snapshot goes to the cache (it is valid even if the
/// request has ended meanwhile: the release waited, so the lane's prompt and pages are intact), a non-finite one is
/// released and counted. Then the release deferred meanwhile, if any, is done. True if the prompt end was cached.
fn resolve_prompt_end(sched: &mut Scheduler, mb: &mut Mailbox, lane: usize, pp: PromptPending, ok: bool, deferred: &mut Option<bool>, robust: &Robust) -> bool {
    let cached = if ok {
        sched.cache_prompt_end(lane, pp.snap)
    } else {
        eprintln!("dgx-engine: insert check: lane {lane} request {} prompt end: non-finite value in the state to cache; not cached", pp.id);
        robust.prompt_snap_skipped(crate::robust::PromptSkip::Rejected);
        sched.snaps.release(pp.snap);
        false
    };
    if let Some(f) = deferred.take() {
        release_in(sched, mb, lane, f);
    }
    cached
}

/// Returns a lane's resources to the scheduler: `finished` caches its prompt in the prefix cache.
fn release_in(sched: &mut Scheduler, mb: &mut Mailbox, lane: usize, finished: bool) {
    if finished {
        sched.finish(mb, lane);
    } else {
        sched.cancel(mb, lane);
    }
    sched.on_applied(mb.posted);
}

/// [`Worker::stop_lane`] on the pieces it touches, so tests can run it without a GPU: ends the request in
/// `lane` with `reason` and stops the lane, at once for the host decoder, through `post_stop` (the round
/// mailbox: returns the op's sequence number) for the rounds. True if the lane's resources are released.
#[allow(clippy::too_many_arguments)]
fn stop_running(lanes: &mut [Option<Running>], sched: &mut Scheduler, mb: &mut Mailbox, post_stop: &mut dyn FnMut(usize) -> u32, lane: usize, finished: bool, reason: FinishReason) -> bool {
    let Some(mut r) = lanes[lane].take() else { return false };
    r.req.end(reason);
    match r.kind {
        Kind::Step { .. } => {
            release_in(sched, mb, lane, finished);
            true
        }
        Kind::Round { stopping: Some(_) } => {
            lanes[lane] = Some(r);
            false
        }
        Kind::Round { stopping: None } => {
            let seq = post_stop(lane);
            dbg_line!("stop lane {lane}: op {seq} ({reason:?})");
            r.kind = Kind::Round { stopping: Some((seq, finished)) };
            lanes[lane] = Some(r);
            false
        }
    }
}

/// The lane where request `id` generates; None once it is stopping, or anywhere else.
fn running_lane(lanes: &[Option<Running>], id: RequestId) -> Option<usize> {
    lanes.iter().position(|r| r.as_ref().is_some_and(|r| r.req.id == id && !matches!(r.kind, Kind::Round { stopping: Some(_) })))
}

/// Sends `msg` as an [`EngineEvent::Error`] to every request in a lane that has not ended.
fn fail_running(lanes: &[Option<Running>], msg: &str) {
    for r in lanes.iter().flatten().filter(|r| !matches!(r.kind, Kind::Round { stopping: Some(_) })) {
        r.req.fail(msg.to_string());
    }
}

/// The worker reset's bookkeeping, after the device has quiesced: every lane is freed with nothing cached
/// (`unconstrain(lane)` drops its grammar mask on the device), and the prefix cache is emptied, so every page
/// and snapshot slot is back in its pool.
fn release_everything(lanes: &mut [Option<Running>], sched: &mut Scheduler, mb: &mut Mailbox, unconstrain: &mut dyn FnMut(usize)) {
    for lane in 0..lanes.len() {
        if lanes[lane].take().is_some() {
            unconstrain(lane);
            release_in(sched, mb, lane, false);
        }
    }
    sched.cache.clear(&mut sched.pages, &mut sched.snaps);
}

/// Fails the request of every lane in `errors` (lane, `LERR_*` bits) alone: it gets an
/// [`EngineEvent::Error`] (the API's HTTP 500, or the stream's error event), a log line names its id, and its lane
/// stops exactly as [`Worker::page_error`] stops one: pages freed, nothing cached. A lane that is empty or already
/// stopping (its request has ended) is skipped. Other lanes are not touched.
fn fail_lanes(lanes: &mut [Option<Running>], sched: &mut Scheduler, mb: &mut Mailbox, post_stop: &mut dyn FnMut(usize) -> u32, robust: &Robust, errors: &[(usize, u32)]) {
    for &(lane, bits) in errors {
        let Some(r) = lanes.get(lane).and_then(Option::as_ref) else { continue };
        if matches!(r.kind, Kind::Round { stopping: Some(_) }) {
            continue;
        }
        let msg = lane_error_message(bits, r.req.id);
        eprintln!("dgx-engine: lane {lane} request {}: device error bits {bits:#x}: {msg}", r.req.id);
        r.req.fail(msg);
        robust.lane_error(bits);
        stop_running(lanes, sched, mb, post_stop, lane, false, FinishReason::Cancelled);
    }
}

/// What `start_lane` does after a constrained lane's first mask (`publish_mask`'s result).
#[derive(Debug, PartialEq, Eq)]
enum FirstMask {
    /// The mask is published: the lane decodes.
    Published,
    /// The grammar allows nothing: the request ends as GrammarDone.
    Empty,
    /// The grammar failed: the request gets this error and ends as Cancelled. Only this
    /// request: the error never leaves `start_lane`, so the shared worker keeps running.
    Failed(String),
}

impl FirstMask {
    /// Why the request ends before decoding, or None when it decodes.
    fn end_reason(&self) -> Option<FinishReason> {
        match self {
            FirstMask::Published => None,
            FirstMask::Empty => Some(FinishReason::GrammarDone),
            FirstMask::Failed(_) => Some(FinishReason::Cancelled),
        }
    }
}

/// Puts a round lane that `start_lane` just started (its START is posted) into the lane table. When the
/// first mask allowed nothing or failed, the request ends before it decodes: the error (if any), then the
/// end of the stream, and a STOP posted with `finished` false, so nothing is cached when it applies. A
/// grammar error is this request's error, never the worker's: returning it would stop every lane.
fn place_round_lane(lanes: &mut [Option<Running>], post_stop: &mut dyn FnMut(usize) -> u32, lane: usize, mut r: Running, first: FirstMask) {
    if let Some(reason) = first.end_reason() {
        if let FirstMask::Failed(msg) = first {
            let _ = r.req.tx.send(failure_event(msg));
        }
        r.req.end(reason);
        r.kind = Kind::Round { stopping: Some((post_stop(lane), false)) };
    }
    lanes[lane] = Some(r);
}

fn first_mask(r: anyhow::Result<bool>) -> FirstMask {
    match r {
        Ok(true) => FirstMask::Published,
        Ok(false) => FirstMask::Empty,
        // The same text as a later mask error in a decoding lane.
        Err(e) => FirstMask::Failed(format!("grammar: {e:#}")),
    }
}

fn too_long(tokens: usize, usable: usize) -> String {
    format!("prompt of {tokens} tokens: the engine takes 1 to {} tokens", usable - 1)
}

/// Whether a decoding lane with `len` known tokens stops for the context (FinishReason::Length): at
/// the usable context. Its rounds in flight then write at most `2 * seq_rows` positions past `len`,
/// within the [`crate::context_margin`] below `max_ctx`.
fn at_context_end(len: usize, usable: usize) -> bool {
    len >= usable
}

/// Whether a mask (bits, set = allowed) allows an id below `vocab`, the sampled vocabulary. The bits above it do not
/// count: no sampler chooses those ids, and a grammar's mask can have more bits than the engine's.
fn allows_something(words: &[u32], vocab: usize) -> bool {
    let (whole, rest) = (vocab / 32, vocab % 32);
    words.iter().take(whole).any(|&w| w != 0) || words.get(whole).is_some_and(|w| w & ((1 << rest) - 1) != 0)
}

/// Writes a grammar's mask into a lane's slot; false, and the slot as it was, if the mask allows no id below `vocab`.
fn write_mask(words: &[u32], slot: &mut [u32], vocab: usize) -> bool {
    if !allows_something(words, vocab) {
        return false;
    }
    let n = words.len().min(slot.len());
    slot[..n].copy_from_slice(&words[..n]);
    slot[n..].fill(0);
    true
}

/// Writes the lane's next-token mask from its grammar and publishes it for the
/// round after next; false if the grammar allows no id below `vocab`, the sampled vocabulary.
fn publish_mask(mr: &mut MultiRound, lane: usize, req: &mut Req, vocab: usize) -> anyhow::Result<bool> {
    let g = req.grammar.as_mut().unwrap();
    let mask = g.mask()?;
    let written = write_mask(mask.as_slice(), mr.mask_slot(lane), vocab);
    if written {
        mr.publish_mask(lane, req.emitted);
    }
    Ok(written)
}

impl Req {
    /// The device sampler's seed: the request's, or one derived from its id.
    fn rng_seed(&self) -> u64 {
        self.params.seed.unwrap_or(self.id.wrapping_mul(0x2545f4914f6cdd1d))
    }
}

/// DGX_SERVE_ROUND_TRACE's `[copy]` line: the cumulative copy statistics after round `t`; each histogram is
/// listed as `L:count` over its nonzero bins (L = the match length, 0..=32); `short` counts matching shadow spans the
/// emit gate (DGX_COPY_SHADOW_MIN_EMIT) kept from proving.
fn copy_stat_line(t: u32, c: &[u32; dgx_spec::round::CSTAT_WORDS]) -> String {
    use dgx_spec::round::{CSTAT_BINS, CSTAT_COMPARED, CSTAT_GATED, CSTAT_H_FAIL, CSTAT_H_LAND, CSTAT_H_PROOF, CSTAT_H_SHADOW, CSTAT_LOOKUP, CSTAT_PROVED, CSTAT_SHADOWED, CSTAT_SHORT};
    let h = |base: usize| -> String {
        let v: Vec<String> = (0..CSTAT_BINS).filter(|&l| c[base + l] > 0).map(|l| format!("{l}:{}", c[base + l])).collect();
        if v.is_empty() { "-".into() } else { v.join(",") }
    };
    format!(
        "[copy] round {t} lookups {} shadowed {} compared {} proved {} gated {} shadow_len {} proof_len {} land_len {} fail_len {} short {}",
        c[CSTAT_LOOKUP],
        c[CSTAT_SHADOWED],
        c[CSTAT_COMPARED],
        c[CSTAT_PROVED],
        c[CSTAT_GATED],
        h(CSTAT_H_SHADOW),
        h(CSTAT_H_PROOF),
        h(CSTAT_H_LAND),
        h(CSTAT_H_FAIL),
        c[CSTAT_SHORT]
    )
}

/// Whether another lane's finished turn with these tokens and a snapshot waits for its insert check: the cache is to
/// take it, and it takes a turn once.
fn same_turn_waits(pending: &[Option<Pending>], tokens: &[u32]) -> bool {
    pending.iter().flatten().any(|p| p.snap.is_some() && p.tokens == tokens)
}

/// The generated tokens that a finished lane has fed, all but the last, when the device's length `len` agrees with the
/// host's prompt and reply. None: it does not, or there is no reply.
fn fed_reply(len: usize, prompt: usize, reply: usize) -> Option<usize> {
    let fed = reply.checked_sub(1)?;
    (len == prompt + fed).then_some(fed)
}

/// Per-lane failure and the worker reset's bookkeeping, on the CPU pieces ([`Scheduler`], [`Mailbox`],
/// the lane table) with a fake round mailbox. The GPU parts (draining the rounds, the device's error words) are
/// the engine side's hooks and are not run here.
#[cfg(test)]
mod lane_error_tests {
    use dgx_server::engine::WaitQueue;

    use super::*;

    const PAGES: u32 = 600;
    const SNAPS: u32 = 24;

    struct Rig {
        sched: Scheduler,
        mb: Box<Mailbox>,
        lanes: Vec<Option<Running>>,
        /// Per lane: the event channel of the request that last started there.
        rx: Vec<Option<mpsc::UnboundedReceiver<EngineEvent>>>,
        /// The lanes the fake round mailbox was asked to stop, in order.
        stops: Vec<usize>,
        queue: WaitQueue,
        next_id: u64,
    }

    impl Rig {
        fn new() -> Self {
            Self::with_lanes(4)
        }

        fn with_lanes(n: usize) -> Self {
            Rig {
                sched: Scheduler::with_lanes(Config { pages: PAGES, pages_per_lane: 260, snapshots: SNAPS }, n),
                mb: Box::default(),
                lanes: (0..n).map(|_| None).collect(),
                rx: (0..n).map(|_| None).collect(),
                stops: Vec::new(),
                queue: WaitQueue::new(QueueLimits::default()),
                next_id: 100,
            }
        }

        /// Admits and starts a request with its own prompt; returns its lane. `round`: decodes in the rounds.
        fn start(&mut self, round: bool) -> usize {
            let id = self.next_id;
            self.next_id += 1;
            let prompt: Vec<u32> = (0..300u32).map(|i| i.wrapping_mul(7919).wrapping_add(id as u32 * 104_729) % 50_000).collect();
            self.start_with(id, prompt, round)
        }

        fn start_with(&mut self, id: u64, prompt: Vec<u32>, round: bool) -> usize {
            let pos = prompt.len();
            let a = self.sched.admit_reserving(id, &prompt, 64).expect("admitted");
            self.sched.start(&mut self.mb, a.lane, LaneParams::default());
            let (tx, rx) = mpsc::unbounded_channel();
            self.rx[a.lane] = Some(rx);
            let req = Req::new(id, GenerateRequest { prompt, params: SamplingParams::default(), grammar: None, pictures: Vec::new() }, tx, Arc::new(AtomicUsize::new(0)), self.queue.enter().unwrap());
            let kind = if round { Kind::Round { stopping: None } } else { Kind::Step { last: 1 } };
            self.lanes[a.lane] = Some(Running { req, pos, kind, dstop: true });
            a.lane
        }

        fn fail(&mut self, robust: &Robust, errors: &[(usize, u32)]) {
            let stops = &mut self.stops;
            fail_lanes(&mut self.lanes, &mut self.sched, &mut self.mb, &mut |l| {
                stops.push(l);
                stops.len() as u32
            }, robust, errors);
        }

        /// What lane `l`'s request has been sent so far.
        fn events(&mut self, l: usize) -> Vec<EngineEvent> {
            let rx = self.rx[l].as_mut().expect("a request started in the lane");
            std::iter::from_fn(|| rx.try_recv().ok()).collect()
        }
    }

    fn is_error(e: &EngineEvent, needle: &str) -> bool {
        matches!(e, EngineEvent::Error(m) if m.contains(needle))
    }

    #[test]
    fn one_nonfinite_lane_of_four_fails_alone_and_the_others_keep_going() {
        let mut rig = Rig::new();
        let lanes: Vec<usize> = (0..4).map(|_| rig.start(true)).collect();
        assert_eq!(lanes, vec![0, 1, 2, 3]);
        let used = PAGES - rig.sched.pages.free_count();
        assert!(used > 0);
        let robust = Robust::default();
        // The device flags lane 2; the event also carries the other lanes' tokens, which deliver() hands out as usual.
        let ev = LaneEvents { tokens: vec![vec![5], vec![6], vec![7], vec![8]], lane_error: vec![(2, LERR_NONFINITE)], ..Default::default() };
        assert!(check_rounds(&ev).is_ok(), "a lane error with no global bit does not reset the worker");
        rig.fail(&robust, &ev.lane_error);
        // The flagged request: the error, naming its id, then the end of the stream.
        let id = 100 + 2;
        let got = rig.events(2);
        assert!(is_error(&got[0], &format!("non-finite value in the model's output (request {id}); the request was stopped")), "{got:?}");
        assert!(matches!(got.last(), Some(EngineEvent::Finished(FinishReason::Cancelled))), "{got:?}");
        assert_eq!(rig.stops, vec![2], "only lane 2 was stopped");
        // Stopped as page_error stops a lane: not a normal finish, so nothing is cached when its STOP applies.
        assert!(matches!(rig.lanes[2].as_ref().unwrap().kind, Kind::Round { stopping: Some((_, false)) }));
        // The device applies the STOP: the pages return to the pool, and the cache holds nothing of it.
        release_in(&mut rig.sched, &mut rig.mb, 2, false);
        let per_lane = used / 4;
        assert_eq!(PAGES - rig.sched.pages.free_count(), used - per_lane, "lane 2's pages are back in the pool");
        assert_eq!((rig.sched.cache.len(), rig.sched.cache.snapshots(), rig.sched.cache.completions()), (0, 0, 0), "nothing cached");
        assert_eq!(rig.sched.snaps.free_count(), SNAPS);
        // The other three still run, with no event from the failure, and their tokens flow.
        for l in [0, 1, 3] {
            assert!(matches!(rig.lanes[l].as_ref().unwrap().kind, Kind::Round { stopping: None }), "lane {l} still decodes");
            assert!(rig.events(l).is_empty(), "lane {l} was told nothing");
            let r = rig.lanes[l].as_mut().unwrap();
            assert_eq!(r.req.emit(ev.tokens[l][0], None), None);
            assert!(matches!(rig.events(l)[..], [EngineEvent::Token { id, .. }] if id == ev.tokens[l][0]));
        }
        let c = robust.counters();
        assert_eq!((c.lane_errors_nonfinite, c.lane_errors_catchup, c.worker_resets), (1, 0, 0));
    }

    #[test]
    fn a_reset_waits_for_a_stop_that_was_posted_before() {
        let mut rig = Rig::new();
        let gone = rig.start(true);
        // Its request was cancelled: STOP 7 is posted, and the device has applied 6 ops.
        rig.lanes[gone].as_mut().unwrap().kind = Kind::Round { stopping: Some((7, false)) };
        let last = stop_round_lanes(&mut rig.lanes, &mut |l| panic!("lane {l} has its STOP already"));
        assert_eq!(last, 7, "no other lane runs, and the reset waits for this one");
        let (mut applied, mut rounds) = (6, 0);
        wait_stops_applied(last, |pass| {
            if pass.is_some() {
                (applied, rounds) = (applied + 1, rounds + 1);
            }
            Ok(applied)
        })
        .unwrap();
        assert_eq!((applied, rounds), (7, 1), "one round applies the STOP before the lane is released");
    }

    #[test]
    fn a_reset_stops_the_running_lanes_and_waits_for_the_newest_stop() {
        let mut rig = Rig::new();
        let lanes = [rig.start(true), rig.start(true), rig.start(false), rig.start(true)];
        rig.lanes[lanes[1]].as_mut().unwrap().kind = Kind::Round { stopping: Some((7, true)) };
        let (mut seq, mut asked) = (7, Vec::new());
        let last = stop_round_lanes(&mut rig.lanes, &mut |l| {
            asked.push(l);
            seq += 1;
            seq
        });
        assert_eq!((last, asked), (9, vec![lanes[0], lanes[3]]), "one new STOP for each lane that still runs in the rounds");
        assert!(matches!(rig.lanes[lanes[1]].as_ref().unwrap().kind, Kind::Round { stopping: Some((7, true)) }), "the old STOP stays");
        assert!(matches!(rig.lanes[lanes[2]].as_ref().unwrap().kind, Kind::Step { .. }), "a lane outside the rounds needs none");
        assert_eq!(stop_round_lanes(&mut [None, None], &mut |_| unreachable!()), 0);
    }

    #[test]
    fn a_lane_without_a_token_fails_alone() {
        let mut rig = Rig::new();
        let (ends, stays) = (rig.start(true), rig.start(true));
        let ev = LaneEvents { tokens: vec![vec![], vec![6], vec![], vec![]], lane_error: vec![(ends, LERR_NO_TOKEN)], ..Default::default() };
        assert_eq!(check_rounds(&ev), Ok(()), "the worker is not reset");
        rig.fail(&Robust::default(), &ev.lane_error);
        let got = rig.events(ends);
        assert!(is_error(&got[0], "the sampler gave this request no token (request 100)"), "{got:?}");
        assert!(matches!(got.last(), Some(EngineEvent::Finished(FinishReason::Cancelled))), "{got:?}");
        assert_eq!(rig.stops, [ends]);
        assert!(rig.events(stays).is_empty() && matches!(rig.lanes[stays].as_ref().unwrap().kind, Kind::Round { stopping: None }));
        assert_eq!(rig.lanes[stays].as_mut().unwrap().req.emit(ev.tokens[stays][0], None), None);
        assert!(matches!(rig.events(stays)[..], [EngineEvent::Token { id: 6, .. }]));
    }

    #[test]
    fn a_host_decoded_lane_frees_its_pages_at_once() {
        let mut rig = Rig::new();
        let l = rig.start(false);
        assert!(rig.sched.pages.free_count() < PAGES);
        rig.fail(&Robust::default(), &[(l, LERR_CATCHUP)]);
        assert!(rig.lanes[l].is_none());
        assert_eq!(rig.sched.pages.free_count(), PAGES);
        assert_eq!(rig.sched.cache.len(), 0);
        let got = rig.events(l);
        assert!(is_error(&got[0], "catch-up"), "{got:?}");
        assert!(rig.stops.is_empty(), "no round mailbox for the host decoder");
    }

    /// Starts a request whose client reads a stream, and gives it three tokens.
    #[cfg(dgx_muse)]
    fn start_stream(rig: &mut Rig) -> (usize, Arc<dgx_server::engine::Shown>) {
        let (l, cell) = (rig.start(true), Arc::new(dgx_server::engine::Shown::default()));
        cell.streams();
        let r = rig.lanes[l].as_mut().unwrap();
        r.req.shown = Some(cell.clone());
        (0..3).for_each(|t| assert_eq!(r.req.emit(t, None), None));
        (l, cell)
    }

    #[cfg(dgx_muse)]
    #[test]
    fn text_first_reads_the_lanes_that_stream_to_a_client_who_is_there() {
        let mut rig = Rig::new();
        let (l, cell) = start_stream(&mut rig);
        let (stopped, _cell) = start_stream(&mut rig);
        let (gone, _cell) = start_stream(&mut rig);
        let plain = rig.start(true);
        rig.lanes[plain].as_mut().unwrap().req.shown = Some(Arc::default()); // does not stream
        cell.text();
        cell.handled(1);
        cell.handled(2);
        assert_eq!(lane_texts(&rig.lanes).len(), 3);
        stop_running(&mut rig.lanes, &mut rig.sched, &mut rig.mb, &mut |_| 7, stopped, true, FinishReason::Stop);
        rig.rx[gone] = None;
        assert_eq!(lane_texts(&rig.lanes), [LaneText { lane: l, id: 100, sent: 3, handled: 2, seen: 1 }]);
    }

    /// Neither end of a client may hold a piece: one that leaves while the worker waits for its text, and one that stops the
    /// answer, whose tokens the server no longer handles, while its stream is still open.
    #[cfg(dgx_muse)]
    #[test]
    fn text_first_does_not_wait_for_a_client_that_leaves_or_stops() {
        let mut rig = Rig::new();
        let (l, _cell) = start_stream(&mut rig);
        let mut rule = TextFirst::default();
        let rx = rig.rx[l].take();
        let leaves = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(20));
            drop(rx);
        });
        // A limit that the test would notice: the wait ends because the client has gone.
        let now = rule.look(std::time::Duration::from_secs(60), || lane_texts(&rig.lanes));
        leaves.join().unwrap();
        assert!(now.is_empty() && rule.counts().waited < std::time::Duration::from_secs(30));
        assert!(rule.piece_may_run(&now));
        let (l, cell) = start_stream(&mut rig);
        cell.handled(1);
        let now = rule.look(LOOK_LIMIT, || lane_texts(&rig.lanes));
        assert_eq!((now.len(), now[0].lane, now[0].handled), (1, l, 1));
        assert!(rule.piece_may_run(&now), "the piece goes ahead");
        assert_eq!((rule.counts().extra, rule.counts().late), (0, 1));
    }

    /// The parts that need a GPU: the calls come in the order of the model in text_first.rs.
    #[cfg(dgx_muse)]
    #[test]
    fn the_worker_calls_pieces_and_rounds_in_the_order_of_the_model() {
        let src = include_str!("worker.rs");
        let body = |from: &str, end: &str| src[src.find(from).unwrap()..].split(end).next().unwrap();
        let in_order = |body: &str, calls: &[&str]| {
            let at: Vec<usize> = calls.iter().map(|c| body.find(c).unwrap_or_else(|| panic!("no {c}"))).collect();
            assert!(at.is_sorted(), "{calls:?}: {at:?}");
        };
        in_order(body("fn serve(w: &mut Worker", "\n}\n"), &["w.see()", "w.admit()", "w.prefill()", "w.spec_round()"]);
        in_order(body("    fn spec_round(&mut self)", "\n    }\n"), &[".poll(", "self.deliver(ev);", "self.piece_before_round()?;", "self.grow(", "mr.pump_max("]);
        in_order(body("    fn piece_before_round(&mut self)", "\n    }\n"), &["piece_first(", "self.prefill()?;", "q.grant = false;"]);
        in_order(body("    fn deliver(&mut self", "\n    }\n"), &["q.grant = true;", "ev.tokens.into_iter()", "self.grant_by_text();"]);
    }

    /// The next request of a conversation, as `admit` treats it: None while it waits, else the rows it restores.
    fn follow_up(rig: &mut Rig, pending: &[Option<Pending>], prompt: &[u32]) -> Option<usize> {
        if waits_for_turn(prompt, pending, &rig.lanes) {
            return None;
        }
        let a = rig.sched.admit_reserving(900, prompt, 64).expect("admitted");
        Some(a.restored)
    }

    /// A lane decodes a turn of a conversation and ends it. Gives the lane, and the conversation's next prompt.
    fn end_turn(rig: &mut Rig, finished: bool) -> (usize, Vec<u32>) {
        let l = rig.start(true);
        let r = rig.lanes[l].as_mut().unwrap();
        r.req.generated = (0..100).map(|i| 60_000 + i).collect();
        let next: Vec<u32> = r.req.prompt.iter().chain(&r.req.generated).copied().chain(70_000..70_050).collect();
        let reason = if finished { FinishReason::Stop } else { FinishReason::Cancelled };
        assert!(!stop_running(&mut rig.lanes, &mut rig.sched, &mut rig.mb, &mut |_| 7, l, finished, reason));
        assert!(matches!(rig.events(l).last(), Some(EngineEvent::Finished(_))), "the client has the turn's end before the STOP is applied");
        (l, next)
    }

    fn mark(rig: &Rig, pending: &[Option<Pending>]) -> Mark {
        let (checks, ending) = (pending.iter().flatten().count(), ending(&rig.lanes).count());
        Mark { sched: rig.sched.state_mark(), front: 900, back: 900, len: 1, busy: true, checks, ending }
    }

    /// The device holds the STOP back and the follow-up is there already: it waits for the STOP, then for the insert check,
    /// and restores the turn. Each step opens the admission gate again.
    #[test]
    fn a_follow_up_that_comes_before_the_stop_is_applied_restores_the_turn() {
        let mut rig = Rig::new();
        let (l, next) = end_turn(&mut rig, true);
        let mut pending: Vec<Option<Pending>> = (0..4).map(|_| None).collect();
        assert_eq!(follow_up(&mut rig, &pending, &next), None, "waits for the lane to stop");
        let mut gate = AdmitGate::default();
        let now = std::time::Instant::now();
        gate.refused(mark(&rig, &pending), now, None);
        assert!(gate.wake(mark(&rig, &pending), now).is_none(), "nothing has changed");
        // A stranger, and the same conversation from another point on, do not wait.
        let mut other = next.clone();
        other[100] = 1;
        assert!(!waits_for_turn(&other, &pending, &rig.lanes));
        assert!(!waits_for_turn(&next[..63], &pending, &rig.lanes));
        // The STOP is applied: the lane's turn goes to the insert check.
        let r = rig.lanes[l].take().unwrap();
        let tokens: Vec<u32> = r.req.prompt.iter().chain(&r.req.generated[..99]).copied().collect();
        let snap = rig.sched.alloc_turn_snapshot(l, &tokens).unwrap();
        pending[l] = Some(Pending { id: r.req.id, tokens: tokens.clone(), prompt_len: 300, snap: Some(snap), replay: 0, started: now });
        assert!(same_turn_waits(&pending, &tokens), "an equal turn that ends now asks for no slot");
        assert!(!same_turn_waits(&pending, &tokens[..398]) && !same_turn_waits(&pending, &next));
        assert!(gate.wake(mark(&rig, &pending), now).is_some(), "the applied STOP opens the gate");
        assert_eq!(follow_up(&mut rig, &pending, &next), None, "waits for the check");
        gate.refused(mark(&rig, &pending), now, None);
        // The check answers: cached.
        pending[l] = None;
        rig.sched.finish_completion(&mut rig.mb, l, &tokens, snap);
        rig.sched.on_applied(rig.mb.posted);
        assert!(!same_turn_waits(&pending, &tokens) && !rig.sched.cache.takes_completion(&tokens), "now the cache itself says so");
        assert!(gate.wake(mark(&rig, &pending), now).is_some(), "the answer opens the gate");
        assert_eq!(follow_up(&mut rig, &pending, &next), Some(399), "the whole turn is restored");
    }

    /// What happens in the model of [`first_pass`], at a time in tenths of a millisecond.
    #[derive(Clone, Copy)]
    enum Now {
        /// A new request.
        Comes,
        /// A round applies the lane's STOP: its turn goes to the check.
        Stopped(usize),
        /// The lane's check answers, clean or not.
        Answers(usize, bool),
    }

    /// Eight lanes. Those of `stops` have ended and wait for their STOP, those of `checks` for their check, those of `writes`
    /// write an answer.
    fn ended(stops: std::ops::Range<usize>, checks: std::ops::Range<usize>, writes: std::ops::Range<usize>) -> (Rig, Vec<Option<Pending>>) {
        let (mut rig, mut pending) = (Rig::with_lanes(8), (0..8).map(|_| None).collect::<Vec<_>>());
        (0..stops.len() + checks.len() + writes.len()).for_each(|_| _ = rig.start(true));
        for l in stops.clone().chain(checks.clone()) {
            assert!(!stop_running(&mut rig.lanes, &mut rig.sched, &mut rig.mb, &mut |_| 7, l, true, FinishReason::Stop));
        }
        checks.for_each(|l| applied(&mut rig, &mut pending, l));
        (rig, pending)
    }

    fn applied(rig: &mut Rig, pending: &mut [Option<Pending>], l: usize) {
        let r = rig.lanes[l].take().expect("a lane whose STOP is open");
        pending[l] = Some(Pending { id: r.req.id, tokens: r.req.prompt, prompt_len: 300, snap: None, replay: 0, started: std::time::Instant::now() });
    }

    /// The worker's loop up to its first pass, as `serve` and `admit` have it: what happened, the wait, then requests from the
    /// front until one has no lane or does not fit. Gives the pass's prompts and when it opens. The prompts have 300 tokens.
    fn first_pass(rig: &mut Rig, pending: &mut [Option<Pending>], budget: usize, events: &[(u64, Now)]) -> (usize, u64) {
        let (t0, mut wait, mut waiting) = (std::time::Instant::now(), LaneWait::default(), VecDeque::new());
        for t in 0..1000 {
            for &(_, e) in events.iter().filter(|e| e.0 == t) {
                match e {
                    Now::Comes => waiting.push_back((0..300u32).map(|i| (i * 31 + 977 * (waiting.len() as u32 + 1)) % 40_000 + 100_000).collect::<Vec<_>>()),
                    Now::Stopped(l) => applied(rig, pending, l),
                    Now::Answers(l, clean) => {
                        pending[l] = None;
                        release_in(&mut rig.sched, &mut rig.mb, l, clean);
                    }
                }
            }
            let lanes = lane_count(rig.sched.lanes.free_lanes(), &rig.lanes, pending, &[None; 8]);
            let want = wanted(waiting.iter().map(Vec::len), budget, true);
            if wait.holds(lanes, want, std::time::Duration::from_millis(2), t0 + std::time::Duration::from_micros(100 * t)) {
                continue;
            }
            let (mut n, mut rows) = (0, 0);
            while let Some(p) = waiting.front() {
                if n > 0 && rows + p.len() - 1 > budget || rig.sched.admit_reserving(900 + n as u64, p, 64).is_err() {
                    break;
                }
                (n, rows) = (n + 1, rows + p.len() - 1);
                waiting.pop_front();
            }
            if n > 0 {
                return (n, t);
            }
        }
        panic!("no pass in 100 ms");
    }

    /// Requests that come at the same moment.
    fn come(n: usize) -> Vec<(u64, Now)> {
        vec![(0, Now::Comes); n]
    }

    #[test]
    fn eight_requests_behind_eight_open_checks_share_one_pass() {
        let (mut rig, mut pending) = ended(0..0, 0..8, 0..0);
        let events: Vec<_> = come(8).into_iter().chain((0..8).map(|l| (10 + 5 * l as u64, Now::Answers(l, true)))).collect();
        assert_eq!(first_pass(&mut rig, &mut pending, 16384, &events), (8, 45), "the pass opens at the last answer");
    }

    #[test]
    fn eight_requests_wait_for_the_two_lanes_that_are_still_checked() {
        let (mut rig, mut pending) = ended(0..0, 0..2, 0..0);
        let events = [come(8), vec![(20, Now::Answers(0, true)), (40, Now::Answers(1, true))]].concat();
        assert_eq!(first_pass(&mut rig, &mut pending, 16384, &events), (8, 40));
        // Without an answer the six that have a lane start at the limit.
        let (mut rig, mut pending) = ended(0..0, 0..2, 0..0);
        let limit = crate::lanes_soon::LANES_SOON.as_micros() as u64 / 100;
        assert_eq!(first_pass(&mut rig, &mut pending, 16384, &come(8)), (6, limit));
    }

    #[test]
    fn a_stop_that_is_not_applied_yet_counts_like_an_open_check() {
        let (mut rig, mut pending) = ended(0..2, 0..0, 0..0);
        let events = [come(8), vec![(5, Now::Stopped(0)), (5, Now::Stopped(1)), (30, Now::Answers(0, true)), (35, Now::Answers(1, true))]].concat();
        assert_eq!(first_pass(&mut rig, &mut pending, 16384, &events), (8, 35));
    }

    /// The loop does not gather a burst while a STOP is open. All eight come within the burst's window of 2 ms.
    #[test]
    fn a_burst_beside_an_open_stop_is_taken_together() {
        let (mut rig, mut pending) = ended(0..2, 0..0, 0..0);
        let burst = (0..8).map(|i| (2 * i, Now::Comes));
        let events: Vec<_> = burst.chain([(3, Now::Stopped(0)), (3, Now::Stopped(1)), (25, Now::Answers(0, true)), (25, Now::Answers(1, true))]).collect();
        assert_eq!(first_pass(&mut rig, &mut pending, 16384, &events), (8, 25));
    }

    #[test]
    fn a_single_request_with_a_lane_waits_at_most_for_the_bursts_window() {
        let (mut rig, mut pending) = ended(0..0, 0..7, 0..0);
        assert_eq!(first_pass(&mut rig, &mut pending, 16384, &come(1)), (1, 0), "beside checks the loop has waited already");
        let (mut rig, mut pending) = ended(0..7, 0..0, 0..0);
        assert_eq!(first_pass(&mut rig, &mut pending, 16384, &come(1)), (1, 20));
    }

    #[test]
    fn no_pass_waits_for_a_lane_that_it_cannot_use() {
        // Six prompts of 299 rows fit into 2,048, and six lanes are free.
        let (mut rig, mut pending) = ended(0..0, 0..2, 0..0);
        assert_eq!(first_pass(&mut rig, &mut pending, 2048, &come(8)), (6, 0));
        // With five free lanes the sixth prompt is worth the wait.
        let (mut rig, mut pending) = ended(0..0, 0..3, 0..0);
        assert_eq!(first_pass(&mut rig, &mut pending, 2048, &[come(8), vec![(15, Now::Answers(2, true))]].concat()), (6, 15));
    }

    #[test]
    fn no_pass_waits_while_an_answer_is_written() {
        let (mut rig, mut pending) = ended(0..1, 1..2, 2..3);
        assert_eq!(first_pass(&mut rig, &mut pending, 16384, &come(8)), (5, 0));
    }

    /// The wait does not touch the check: a bad answer frees the lane with nothing cached, and its lane serves the next request.
    #[test]
    fn a_bad_answer_frees_the_lane_for_the_pass_and_caches_nothing() {
        let (mut rig, mut pending) = ended(0..0, 0..2, 0..0);
        let events = [come(8), vec![(10, Now::Answers(0, false)), (20, Now::Answers(1, false))]].concat();
        assert_eq!(first_pass(&mut rig, &mut pending, 16384, &events), (8, 20));
        assert_eq!((rig.sched.cache.len(), rig.sched.cache.completions()), (0, 0));
    }

    #[test]
    fn a_lane_that_ended_counts_once_wherever_it_waits() {
        let (rig, pending) = ended(0..2, 2..5, 5..6);
        let free = rig.sched.lanes.free_lanes();
        let mut deferred = [None; 8];
        assert_eq!(lane_count(free, &rig.lanes, &pending, &deferred), LaneCount { free: 2, stopping: 2, checking: 3, writing: true });
        // Held for the answer of its prompt end: lane 2, which has its check open too, and lane 6.
        (deferred[2], deferred[6]) = (Some(true), Some(false));
        assert_eq!(lane_count(free, &rig.lanes, &pending, &deferred).checking, 4);
        let (rig, pending) = ended(0..1, 1..2, 0..0);
        assert!(!lane_count(6, &rig.lanes, &pending, &[None; 8]).writing, "a lane that only waits for its STOP writes nothing");
    }

    /// What the model above takes from the loop: the answers are read before the admission, and the wait returns to the loop before
    /// it has taken a request or refused one.
    #[test]
    fn the_wait_stands_before_the_queue_is_read_and_returns_to_the_loop() {
        let src = include_str!("worker.rs");
        let admit = src[src.find("    fn admit(&mut self)").unwrap()..].split("\n    }\n").next().unwrap();
        let at = |c: &str| admit.find(c).unwrap_or_else(|| panic!("no {c}"));
        assert!(at("self.lane_wait.holds(") < at("self.gate.wake(") && at("self.gate.wake(") < at("while let Some(req) = self.waiting.get(idx)"));
        let branch = admit[at("self.lane_wait.holds(")..].split("\n        }\n").next().unwrap();
        assert!(branch.trim_end().ends_with("return Ok(());") && !branch.contains("sleep") && !branch.contains("park("), "{branch}");
        assert_eq!(admit.matches("self.lane_wait.over();").count(), 2, "nobody waits, and a pass has opened");
        let reset = src[src.find("    fn reset_device(&mut self)").unwrap()..].split("\n    }\n").next().unwrap();
        assert!(reset.contains("self.lane_wait.over();"), "after a reset no lane is about to go free");
        let serve = src[src.find("fn serve(w: &mut Worker").unwrap()..].split("\n}\n").next().unwrap();
        assert!(serve.find("w.poll_inserts()?").unwrap() < serve.find("w.admit()").unwrap());
    }

    /// A stop string ends a turn: the server sends a finish and closes the channel. The lane is found and ends as finished,
    /// so the next request, which has the prompt but not all generated tokens, waits for it and restores the last boundary.
    /// The cache holds the fed tokens alone.
    #[test]
    fn a_turn_that_a_stop_string_ends_leaves_its_prompt_to_the_next_request() {
        for by_finish in [true, false] {
            let mut rig = Rig::new();
            let prompt: Vec<u32> = (0..5000).collect();
            let (id, l) = (7, rig.start_with(7, prompt.clone(), true));
            rig.lanes[l].as_mut().unwrap().req.generated = (0..100).map(|i| 60_000 + i).collect();
            assert_eq!((running_lane(&rig.lanes, id), running_lane(&rig.lanes, id + 1)), (Some(l), None));
            assert!(!stop_running(&mut rig.lanes, &mut rig.sched, &mut rig.mb, &mut |_| 7, l, by_finish, FinishReason::Stop));
            assert_eq!(running_lane(&rig.lanes, id), None, "stopping");
            // The client's text ends before the stop string, 90 tokens into the answer.
            let next: Vec<u32> = prompt.iter().copied().chain((0..90).map(|i| 60_000 + i)).chain(70_000..70_050).collect();
            let none = [None, None, None, None];
            let waits = follow_up(&mut rig, &none, &next);
            rig.lanes[l] = None;
            release_in(&mut rig.sched, &mut rig.mb, l, by_finish);
            if by_finish {
                assert_eq!(waits, None, "waits for the lane to stop");
                assert_eq!(follow_up(&mut rig, &none, &next), Some(4096));
                let mut other = next.clone();
                other[4999] = 1;
                assert_eq!(follow_up(&mut rig, &none, &other), Some(4096), "no more than whole boundaries");
            } else {
                assert_eq!(waits, Some(0), "a client that left has nothing cached");
            }
        }
    }

    /// A turn is cached only when the device's length fits the host's tokens, and never without a reply.
    #[test]
    fn a_turn_without_a_reply_or_of_another_length_is_not_cached() {
        assert_eq!((fed_reply(300, 300, 1), fed_reply(399, 300, 100)), (Some(0), Some(99)));
        for (len, reply) in [(299, 0), (300, 0), (0, 0), (299, 1), (398, 100), (400, 100)] {
            assert_eq!(fed_reply(len, 300, reply), None, "length {len}, {reply} generated");
        }
    }

    /// `deliver` for one lane, without a GPU: hands out its tokens, then frees it if its STOP counts as applied. For
    /// requests without a grammar and without a turn to cache. The test below compares the conditions with the source.
    fn hand_out(rig: &mut Rig, lane: usize, tokens: &[u32], applied: u32) {
        if let Some(r) = rig.lanes[lane].as_mut()
            && matches!(r.kind, Kind::Round { stopping: None })
        {
            for &t in tokens {
                r.pos += 1;
                assert_eq!(r.req.emit(t, None), None);
            }
        }
        if let Some(Running { kind: Kind::Round { stopping: Some((seq, finished)) }, .. }) = rig.lanes[lane]
            && applied >= seq
        {
            rig.lanes[lane] = None;
            release_in(&mut rig.sched, &mut rig.mb, lane, finished);
        }
    }

    /// Starts a request that has nothing to prefill, as `admit` does at once; returns its lane.
    fn start_restored(rig: &mut Rig, prompt: &[u32]) -> usize {
        let restored = rig.sched.clone().admit_reserving(901, prompt, 64).expect("a lane is free").restored;
        assert_eq!(restored, prompt.len() - 1, "nothing to prefill");
        rig.start_with(901, prompt.to_vec(), true)
    }

    /// A turn in the cache, and the prompt that goes on from it by one token: the whole answer sent back.
    fn prompt_behind_a_cached_turn(rig: &mut Rig) -> Vec<u32> {
        let l = rig.start(true);
        let r = rig.lanes[l].take().unwrap();
        let prompt: Vec<u32> = r.req.prompt.iter().copied().chain((0..100).map(|i| 60_000 + i)).collect();
        let fed = &prompt[..prompt.len() - 1];
        let snap = rig.sched.alloc_turn_snapshot(l, fed).unwrap();
        rig.sched.finish_completion(&mut rig.mb, l, fed, snap);
        rig.sched.on_applied(rig.mb.posted);
        prompt
    }

    /// Why a STOP may count as applied only with the last tokens of its lane (`MultiRound::poll`): the worker knows a
    /// token's request by the lane alone. A request with nothing to prefill starts in a freed lane before the next poll,
    /// and gets whatever that poll still brings for the lane.
    ///
    /// This shows what an early `applied` would do. It does not test that `MultiRound::poll` keeps the rule, and passes
    /// without it too: that test is crates/engine/tests/stop_applied.rs, on the GPU.
    #[test]
    fn a_freed_lanes_late_tokens_would_go_to_its_next_request() {
        for cached in [false, true] {
            for early in [false, true] {
                let mut rig = Rig::new();
                let next = if cached { prompt_behind_a_cached_turn(&mut rig) } else { vec![5] };
                let lane = rig.start(true);
                for _ in 0..3 {
                    rig.start(true);
                }
                assert_eq!(rig.sched.lanes.free_lane(), None, "the next request has to wait for this lane");
                // The client leaves while two rounds are queued. The second one still runs the lane, and applies the STOP, op 7.
                assert!(!stop_running(&mut rig.lanes, &mut rig.sched, &mut rig.mb, &mut |_| 7, lane, false, FinishReason::Cancelled));
                hand_out(&mut rig, lane, &[11], if early { 7 } else { 6 });
                assert_eq!(rig.sched.lanes.free_lane(), early.then_some(lane));
                if early {
                    assert_eq!(start_restored(&mut rig, &next), lane);
                }
                hand_out(&mut rig, lane, &[21, 22], 7);
                if !early {
                    assert_eq!(start_restored(&mut rig, &next), lane);
                }
                hand_out(&mut rig, lane, &[31], 7);
                let got: Vec<u32> = rig.events(lane).iter().filter_map(|e| if let EngineEvent::Token { id, .. } = e { Some(*id) } else { None }).collect();
                let want: &[u32] = if early { &[21, 22, 31] } else { &[31] };
                assert_eq!(got, want, "cached {cached}, early {early}: 21 and 22 belong to the request before");
            }
        }
        // What `hand_out` and `start_restored` copy.
        let src = include_str!("worker.rs");
        let body = |from: &str| src[src.find(from).unwrap()..].split("\n    }\n").next().unwrap();
        let in_order = |body: &str, parts: &[&str]| {
            let mut rest = body;
            for p in parts {
                rest = &rest[rest.find(p).unwrap_or_else(|| panic!("no {p:?} in its place"))..];
            }
        };
        in_order(
            body("    fn deliver(&mut self"),
            &["for (lane, toks) in ev.tokens", "if !matches!(r.kind, Kind::Round { stopping: None }) {", "r.req.emit(tok, logprobs)", "stopping: Some((seq, finished))", "&& ev.applied >= seq", "self.lanes[lane].take()", "self.finish_lane(lane, &r, finished)"],
        );
        in_order(body("    fn admit(&mut self)"), &["m.in_flight() > 1", "if end == from {", "self.start_lane(p)?;"]);
        in_order(src.split("\nfn serve(w: &mut Worker").nth(1).unwrap().split("\n}\n").next().unwrap(), &["w.admit()", "w.spec_round()"]);
    }

    /// Whatever becomes of the lane, the follow-up is admitted.
    #[test]
    fn a_follow_up_never_waits_for_a_turn_that_does_not_come() {
        let none = [None, None, None, None];
        // Cancelled: nothing will be cached, so it does not wait at all.
        let mut rig = Rig::new();
        let (_, next) = end_turn(&mut rig, false);
        assert_eq!(follow_up(&mut rig, &none, &next), Some(0), "cancelled");
        // The device fails the lane while it decodes.
        let mut rig = Rig::new();
        let l = rig.start(true);
        let next: Vec<u32> = rig.lanes[l].as_ref().unwrap().req.prompt.iter().copied().chain(0..100).collect();
        rig.fail(&Robust::default(), &[(l, LERR_NONFINITE)]);
        assert_eq!(follow_up(&mut rig, &none, &next), Some(0), "failed");
        // The STOP is applied and the turn is not cached (no snapshot, or the check turned it away).
        let mut rig = Rig::new();
        let (l, next) = end_turn(&mut rig, true);
        assert_eq!(follow_up(&mut rig, &none, &next), None);
        rig.lanes[l] = None;
        release_in(&mut rig.sched, &mut rig.mb, l, false);
        assert_eq!(follow_up(&mut rig, &none, &next), Some(0), "released with nothing cached");
        // The worker is reset before the STOP is applied.
        let mut rig = Rig::new();
        let (_, next) = end_turn(&mut rig, true);
        assert_eq!(follow_up(&mut rig, &none, &next), None);
        release_everything(&mut rig.lanes, &mut rig.sched, &mut rig.mb, &mut |_| ());
        assert_eq!(follow_up(&mut rig, &none, &next), Some(0), "reset");
    }

    /// The worker ends on an error while a follow-up waits for a STOP that no round will apply now: the follow-up gets the
    /// error, and the queue is empty. (A stop signal ends the process itself; nothing can wait there.)
    #[test]
    fn a_waiting_follow_up_gets_the_error_when_the_worker_ends() {
        let mut rig = Rig::new();
        let (l, next) = end_turn(&mut rig, true);
        let none = [None, None, None, None];
        assert_eq!(follow_up(&mut rig, &none, &next), None, "it waits");
        let (tx, mut rx) = mpsc::unbounded_channel();
        let req = GenerateRequest { prompt: next, params: SamplingParams::default(), grammar: None, pictures: Vec::new() };
        let mut waiting = VecDeque::from([Req::new(900, req, tx, Arc::new(AtomicUsize::new(0)), rig.queue.enter().unwrap())]);
        assert!(rx.try_recv().is_err(), "nothing sent yet");
        fail_queued(waiting.drain(..), "the engine stopped on an error");
        fail_running(&rig.lanes, "the engine stopped on an error");
        assert!(is_error(&rx.try_recv().unwrap(), "the engine stopped on an error"));
        assert!(rx.is_closed() && waiting.is_empty(), "nothing is left that could wait");
        assert!(rig.events(l).is_empty(), "the turn that has ended gets no second end");
        // The worker's own way there needs a GPU: it hands over both of its queues.
        let src = include_str!("worker.rs");
        let body = src[src.find("    fn fail_everything(").unwrap()..].split("\n    }\n").next().unwrap();
        assert!(body.contains("fail_queued(self.waiting.drain(..).chain(self.seeing.drain(..)), msg);"), "{body}");
    }

    /// The server closes the worker's channel: the loop returns, and the worker is dropped with its queues. No request gets an
    /// event then, but the stream of each one closes: of one in a lane, of a follow-up that waits for its last turn's lane, and
    /// of one that was still in the channel. (tests/stopped_engine.rs of dgx-server: a client whose stream closes gets an error.)
    #[test]
    fn a_closed_channel_ends_every_request() {
        // The worker's own way there needs a GPU: the loop returns when the channel is closed, and the end takes the worker itself.
        let src = include_str!("worker.rs");
        let body = src[src.find("fn serve(w: &mut Worker").unwrap()..].split("\n}\n").next().unwrap();
        assert!(body.contains("Err(_) => return Ok(()),") && body.contains("if !take_queued(&w.inbox, &mut msgs, burst, || counts.progress.beat()) {\n            return Ok(());"), "{body}");
        let _: fn(Worker) -> anyhow::Result<()> = Worker::shutdown;
        let mut rig = Rig::new();
        let running = rig.start(true);
        let (_, next) = end_turn(&mut rig, true);
        assert!(waits_for_turn(&next, &[None, None, None, None], &rig.lanes), "it waits");
        let request = |prompt| GenerateRequest { prompt, params: SamplingParams::default(), grammar: None, pictures: Vec::new() };
        let ((tx, waits), (unread_tx, unread)) = (mpsc::unbounded_channel(), mpsc::unbounded_channel());
        let waiting = VecDeque::from([Req::new(900, request(next), tx, Arc::new(AtomicUsize::new(0)), rig.queue.enter().unwrap())]);
        let (channel, inbox) = std_mpsc::channel();
        channel.send(Msg::Submit(901, Box::new(request(vec![1, 2, 3])), unread_tx, Arc::new(AtomicUsize::new(0)), rig.queue.enter().unwrap())).unwrap();
        let mut streams = [rig.rx[running].take().unwrap(), waits, unread];
        assert!(streams.iter_mut().all(|rx| matches!(rx.try_recv(), Err(mpsc::error::TryRecvError::Empty))), "all three are open");
        let lanes = std::mem::take(&mut rig.lanes);
        let worker = std::thread::spawn(move || {
            // As the loop: read until the channel is closed, then drop what was read, the queue and the lanes.
            let mut msgs = Vec::new();
            while let Ok(m) = inbox.recv() {
                msgs.push(m);
            }
            drop((msgs, waiting, lanes));
        });
        drop(channel);
        let until = std::time::Instant::now() + std::time::Duration::from_secs(5);
        for (i, rx) in streams.iter_mut().enumerate() {
            loop {
                match rx.try_recv() {
                    Err(mpsc::error::TryRecvError::Disconnected) => break,
                    Err(mpsc::error::TryRecvError::Empty) => assert!(std::time::Instant::now() < until, "request {i} still waits after 5 s"),
                    Ok(_) => panic!("request {i} got an event"),
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        worker.join().unwrap();
    }

    /// The parts of the worker's loop that need a GPU: admission and backfill both ask [`waits_for_turn`].
    #[test]
    fn admission_and_backfill_ask_for_the_turn() {
        let src = include_str!("worker.rs");
        for (f, end) in [("    fn admit(&mut self)", "admit_reserving("), ("    fn backfill_candidate(&mut self", "    fn note_admitted")] {
            let body = src[src.find(f).unwrap()..].split(end).next().unwrap();
            assert!(body.contains("waits_for_turn("), "{f}");
        }
    }

    #[test]
    fn an_empty_or_already_stopping_lane_is_skipped_and_counted_once() {
        let mut rig = Rig::new();
        let l = rig.start(true);
        let robust = Robust::default();
        rig.fail(&robust, &[(l, LERR_NONFINITE), (l, LERR_NONFINITE), (3, LERR_NONFINITE), (99, LERR_CATCHUP)]);
        assert_eq!(rig.stops, vec![l]);
        assert_eq!(robust.counters().lane_errors_nonfinite, 1);
        let errors = rig.events(l).iter().filter(|e| matches!(e, EngineEvent::Error(_))).count();
        assert_eq!(errors, 1, "one error event per request");
    }

    /// Places lane `l`'s running request again as `start_lane` does after the first mask.
    fn place_after_first_mask(rig: &mut Rig, l: usize, first: FirstMask) {
        let r = rig.lanes[l].take().expect("a request started in the lane");
        let stops = &mut rig.stops;
        place_round_lane(&mut rig.lanes, &mut |lane| {
            stops.push(lane);
            stops.len() as u32
        }, l, r, first);
    }

    /// In a packed admission of four, the third request's grammar fails on its
    /// first mask. In the code before this fix that error left `start_lane` through `prefill()?` and ended the
    /// worker thread, so every request failed. Now only that request ends.
    #[test]
    fn a_first_mask_error_ends_only_its_own_request() {
        let mut rig = Rig::new();
        let lanes: Vec<usize> = (0..4).map(|_| rig.start(true)).collect();
        assert_eq!(lanes, vec![0, 1, 2, 3]);
        let used = PAGES - rig.sched.pages.free_count();
        place_after_first_mask(&mut rig, 2, first_mask(Err(anyhow::anyhow!("matcher failed"))));
        // The request: the grammar error, then the end of its stream.
        let got = rig.events(2);
        assert!(is_error(&got[0], "grammar: matcher failed"), "{got:?}");
        assert!(matches!(got[..], [EngineEvent::Error(_), EngineEvent::Finished(FinishReason::Cancelled)]), "{got:?}");
        // Its lane is stopping, uncached; only lane 2 got a STOP.
        assert!(matches!(rig.lanes[2].as_ref().unwrap().kind, Kind::Round { stopping: Some((_, false)) }));
        assert_eq!(rig.stops, vec![2]);
        // The STOP applies: lane 2's pages return to the pool, nothing is cached, every snapshot is free.
        release_in(&mut rig.sched, &mut rig.mb, 2, false);
        rig.lanes[2] = None;
        assert_eq!(PAGES - rig.sched.pages.free_count(), used - used / 4);
        assert_eq!((rig.sched.cache.len(), rig.sched.cache.snapshots(), rig.sched.cache.completions()), (0, 0, 0));
        assert_eq!(rig.sched.snaps.free_count(), SNAPS);
        // The other three decode on, told nothing.
        for l in [0, 1, 3] {
            assert!(matches!(rig.lanes[l].as_ref().unwrap().kind, Kind::Round { stopping: None }), "lane {l} still decodes");
            assert!(rig.events(l).is_empty(), "lane {l} was told nothing");
        }
        // The next request starts in the freed lane.
        assert_eq!(rig.start(true), 2);
    }

    /// A self-contained copy of the old first-mask step (the code before this fix):
    /// `if constrained && !publish_mask(mr, lane, &mut req)? { end as GrammarDone }`. Its `?` returned a
    /// grammar error from start_lane; prefill() and the worker loop's `w.prefill()?` passed it on, and the
    /// worker thread ended (lib.rs:138-147). The old step needs a GPU lane, so this copy stands in for it.
    fn old_first_mask_step(published: anyhow::Result<bool>) -> anyhow::Result<Option<FinishReason>> {
        if !published? {
            return Ok(Some(FinishReason::GrammarDone));
        }
        Ok(None)
    }

    #[test]
    fn old_first_mask_step_sent_the_error_to_the_worker_new_one_ends_the_request() {
        // The defect: the old step hands the grammar error to its caller, the shared worker loop.
        assert!(old_first_mask_step(Err(anyhow::anyhow!("matcher failed"))).is_err());
        // The fix: the same error is the request's, and ends it as Cancelled.
        let first = first_mask(Err(anyhow::anyhow!("matcher failed")));
        assert!(matches!(&first, FirstMask::Failed(m) if m == "grammar: matcher failed"), "{first:?}");
        assert!(matches!(first.end_reason(), Some(FinishReason::Cancelled)));
        // The other outcomes agree with the old step.
        assert!(matches!(old_first_mask_step(Ok(false)), Ok(Some(FinishReason::GrammarDone))));
        assert!(matches!(first_mask(Ok(false)).end_reason(), Some(FinishReason::GrammarDone)));
        assert!(matches!(old_first_mask_step(Ok(true)), Ok(None)));
        assert!(first_mask(Ok(true)).end_reason().is_none());
    }

    #[test]
    fn an_empty_first_mask_ends_its_request_as_grammar_done_with_no_error() {
        let mut rig = Rig::new();
        let l = rig.start(true);
        place_after_first_mask(&mut rig, l, first_mask(Ok(false)));
        let got = rig.events(l);
        assert!(matches!(got[..], [EngineEvent::Finished(FinishReason::GrammarDone)]), "{got:?}");
        assert!(matches!(rig.lanes[l].as_ref().unwrap().kind, Kind::Round { stopping: Some((_, false)) }));
        assert_eq!(rig.stops, vec![l]);
    }

    /// A mask counts only below the sampled vocabulary. The ids above it are reserved or padding, and the grammar's
    /// library keeps one bit more than the engine's vocabulary has.
    #[test]
    fn a_mask_that_allows_only_ids_nobody_samples_ends_its_request_alone() {
        let sampled = dgx_engine::VOCAB - 5;
        let bit = |id: usize| {
            let mut words = vec![0u32; dgx_engine::VOCAB / 32 + 1];
            words[id / 32] |= 1 << (id % 32);
            words
        };
        let mut slot = vec![7u32; dgx_engine::VOCAB.div_ceil(32)];
        for id in [sampled, dgx_engine::VOCAB - 1, dgx_engine::VOCAB] {
            assert!(!write_mask(&bit(id), &mut slot, sampled), "{id}");
            assert!(slot.iter().all(|&w| w == 7), "{id}: the slot is as it was");
        }
        let mut rig = Rig::new();
        let (ends, stays) = (rig.start(true), rig.start(true));
        place_after_first_mask(&mut rig, ends, first_mask(Ok(write_mask(&bit(sampled), &mut slot, sampled))));
        assert!(matches!(rig.events(ends)[..], [EngineEvent::Finished(FinishReason::GrammarDone)]));
        assert!(rig.events(stays).is_empty() && rig.stops == [ends]);
        for id in [0, 31, 32, sampled - 1] {
            assert!(write_mask(&bit(id), &mut slot, sampled), "{id}");
            assert_eq!(slot[..], bit(id)[..slot.len()], "{id}");
        }
    }

    #[test]
    fn a_published_first_mask_leaves_the_lane_decoding() {
        let mut rig = Rig::new();
        let l = rig.start(true);
        place_after_first_mask(&mut rig, l, first_mask(Ok(true)));
        assert!(rig.events(l).is_empty());
        assert!(matches!(rig.lanes[l].as_ref().unwrap().kind, Kind::Round { stopping: None }));
        assert!(rig.stops.is_empty());
    }

    #[test]
    fn lane_bits_cover_only_the_global_bit_of_their_own_error() {
        let lane = |bits| vec![(1usize, bits)];
        let ev = |error, lane_error| LaneEvents { error, lane_error, ..Default::default() };
        assert_eq!(check_rounds(&ev(0, vec![])), Ok(()));
        assert_eq!(check_rounds(&ev(ERR_CATCHUP, vec![])), Err(ERR_CATCHUP), "a global bit with no lane resets the worker");
        assert_eq!(check_rounds(&ev(ERR_ROWS, vec![])), Err(ERR_ROWS));
        assert_eq!(check_rounds(&ev(ERR_CATCHUP, lane(LERR_CATCHUP))), Ok(()), "the lane's catch-up bit explains the global one");
        assert_eq!(check_rounds(&ev(ERR_ROWS | ERR_CATCHUP, lane(LERR_CATCHUP))), Err(ERR_ROWS), "ERR_ROWS has no lane");
        assert_eq!(check_rounds(&ev(ERR_ROWS, lane(LERR_NONFINITE))), Err(ERR_ROWS), "a non-finite lane does not explain ERR_ROWS");
        assert_eq!(check_rounds(&ev(0, lane(LERR_NONFINITE))), Ok(()));
    }

    #[test]
    fn a_global_error_fails_every_request_frees_everything_and_the_next_request_is_admitted() {
        let mut rig = Rig::new();
        for _ in 0..4 {
            rig.start(true);
        }
        // A fifth request finishes normally first, so the cache holds something for the reset to clear.
        rig.lanes[3].take();
        rig.sched.finish(&mut rig.mb, 3);
        rig.sched.on_applied(rig.mb.posted);
        rig.start(false);
        assert!(rig.sched.cache.len() + rig.sched.cache.snapshots() + rig.sched.cache.completions() > 0 || rig.sched.pages.free_count() < PAGES);
        let bits = check_rounds(&LaneEvents { error: ERR_ROWS, ..Default::default() }).unwrap_err();
        assert_eq!(bits, ERR_ROWS);
        let msg = "the engine hit a device error and was reset";
        fail_running(&rig.lanes, msg);
        let mut unconstrained = Vec::new();
        release_everything(&mut rig.lanes, &mut rig.sched, &mut rig.mb, &mut |l| unconstrained.push(l));
        for l in 0..4 {
            let got = rig.events(l);
            assert!(got.iter().any(|e| is_error(e, msg)), "request in lane {l} was failed: {got:?}");
        }
        assert!(rig.lanes.iter().all(Option::is_none), "the lane table is clear");
        assert_eq!((rig.sched.pages.free_count(), rig.sched.snaps.free_count()), (PAGES, SNAPS), "every page and snapshot slot is back");
        assert_eq!((rig.sched.cache.len(), rig.sched.cache.snapshots(), rig.sched.cache.completions()), (0, 0, 0), "the prefix cache is empty");
        // The worker goes on: a new request is admitted, and decodes.
        let l = rig.start(true);
        let r = rig.lanes[l].as_mut().unwrap();
        assert_eq!(r.req.emit(9, None), None);
        assert!(matches!(rig.events(l)[..], [EngineEvent::Token { id: 9, .. }]));
    }
}

/// Prompt-end check: the cancel-then-resubmit race. Request A's prompt-end check is pending
/// when A is cancelled; B is submitted at once. B must not be admitted onto A's lane before the check answers, A's prompt
/// end is cached (or rejected) by the answer, and the check-busy counter stays 0. On the scheduler with one lane, so
/// "the lane" is the only lane. The GPU half (B's output bit-identical to a clean run) is checked on the GPU separately.
/// RELEASE_INVARIANT (ple_watch.rs), the worker's half: every host path that consumes device results checks the
/// failure cell first and exits on a failure, so nothing computed on rows the exit watch released reaches a client or
/// the prefix cache. A source check: each consumer's body starts with the guard, and the loop runs it every pass.
#[cfg(test)]
mod release_guard_tests {
    const SRC: &str = include_str!("worker.rs");

    /// The first code line of `fn NAME(`'s body.
    fn first_line(name: &str) -> &'static str {
        let at = SRC.find(&format!("    fn {name}(")).unwrap_or_else(|| panic!("no fn {name} in worker.rs"));
        let body = &SRC[at..];
        let open = body.find("{\n").unwrap() + 2;
        body[open..].lines().map(str::trim).find(|l| !l.is_empty() && !l.starts_with("//")).unwrap()
    }

    #[test]
    fn every_result_consumer_checks_the_reader_first() {
        for f in ["deliver", "insert_lane", "poll_inserts"] {
            assert_eq!(first_line(f), "self.fail_if_reader_failed();", "fn {f} must check the PLE failure cell before it uses device results");
        }
    }

    /// Three requests sent while the worker was blocked in a long prefill were still in its channel at the
    /// failure, and their streams closed with no error event. Both the failure path and its flush wait drain it.
    #[test]
    fn a_failure_also_fails_the_requests_still_in_the_channel() {
        let at = SRC.find("    fn fail_everything(").unwrap();
        let body = &SRC[at..at + SRC[at..].find("\n    }\n").unwrap()];
        assert!(body.contains("fail_unread(&self.inbox, msg)"), "fail_everything must fail the unread requests: {body}");
        let at = SRC.find("    fn fail_and_exit(").unwrap();
        let body = &SRC[at..at + SRC[at..].find("\n    }\n").unwrap()];
        assert!(body.contains("fail_unread(&self.inbox, msg);\n            std::thread::sleep"), "the flush wait must keep failing new arrivals: {body}");
    }

    #[test]
    fn a_failed_reset_has_its_own_exit_code() {
        assert_eq!(super::exit_code(&anyhow::Error::new(super::ResetFailed("x".into()))), 70);
        assert_eq!(super::exit_code(&anyhow::anyhow!("CUDA error 999")), 72);
    }

    #[test]
    fn the_loop_checks_the_reader_every_pass() {
        let a = SRC.find("        w.fail_if_reader_failed();\n        w.drop_closed()?;").is_some();
        assert!(a, "the worker loop must run fail_if_reader_failed before drop_closed every pass");
    }

    /// A follow-up that waits for an open insert check closes the admission gate, so the loop does not try it at every
    /// pass (admit_gate.rs has the gate's side of it).
    #[test]
    fn a_wait_for_an_insert_check_closes_the_admission_gate() {
        let from = SRC.find("            if waits_for_turn(req.key(), &self.pending, &self.lanes) {").expect("admit's branch");
        let branch = SRC[from..].split("break;").next().unwrap();
        assert!(branch.contains("self.gate.refused(mark, now, None);"), "{branch}");
    }
}

#[cfg(test)]
mod unread_tests {
    use super::*;
    use dgx_server::engine::WaitQueue;

    /// Every request still in the worker's channel gets the failure's error event; a cancel there is dropped.
    #[test]
    fn fail_unread_sends_each_unread_request_the_error_event() {
        let (stx, srx) = std_mpsc::channel();
        let q = WaitQueue::new(QueueLimits::default());
        let mut evs = Vec::new();
        for id in 0..3 {
            let (tx, rx) = mpsc::unbounded_channel();
            evs.push(rx);
            let req = GenerateRequest { prompt: vec![1, 2, 3], params: SamplingParams::default(), grammar: None, pictures: Vec::new() };
            stx.send(Msg::Submit(id, Box::new(req), tx, Arc::new(AtomicUsize::new(0)), q.enter().unwrap())).unwrap();
        }
        stx.send(Msg::Cancel(1)).unwrap();
        assert_eq!(fail_unread(&srx, "the PLE reader failed: x"), 3, "three submissions failed");
        for (i, mut rx) in evs.into_iter().enumerate() {
            let got = rx.try_recv();
            assert!(matches!(&got, Ok(EngineEvent::Error(m)) if m == "the PLE reader failed: x"), "request {i}: no error event");
        }
        assert_eq!(fail_unread(&srx, "again"), 0, "the channel is empty after the drain");
    }
}

/// A cancelled prompt must stop between two pieces, also when nothing decodes. (`serve_check cancelprefill` checks the
/// same on the GPU: how soon the next request gets its first token.)
#[cfg(test)]
mod cancel_in_prefill_tests {
    use super::*;
    use dgx_server::engine::WaitQueue;

    fn submit(id: RequestId) -> (Msg, mpsc::UnboundedReceiver<EngineEvent>) {
        let (tx, rx) = mpsc::unbounded_channel();
        let req = GenerateRequest { prompt: vec![1, 2, 3], params: SamplingParams::default(), grammar: None, pictures: Vec::new() };
        let ticket = WaitQueue::new(QueueLimits::default()).enter().unwrap();
        (Msg::Submit(id, Box::new(req), tx, Arc::new(AtomicUsize::new(0)), ticket), rx)
    }

    /// An open prompt and its client's end of the event channel.
    fn open(id: RequestId) -> (Prefilling, mpsc::UnboundedReceiver<EngineEvent>) {
        let (Msg::Submit(id, req, tx, cached, ticket), rx) = submit(id) else { unreachable!() };
        let req = Req::new(id, *req, tx, cached, ticket);
        (Prefilling { lane: 0, req, from: 0, end: 2, snapshots: Vec::new(), pass_rows: 2, cancelled: false, restored_to_end: false }, rx)
    }

    /// The checks of the last turns still run when the next burst arrives, its second request a moment behind the first.
    #[test]
    fn a_burst_beside_insert_checks_is_taken_together() {
        use std::time::{Duration, Instant};
        let ids = |msgs: &[Msg]| msgs.iter().map(|m| if let Msg::Submit(id, ..) = m { *id } else { 0 }).collect::<Vec<_>>();
        let burst = |limit: Option<Duration>| {
            let (stx, srx) = std_mpsc::channel();
            let (first, second) = (submit(1).0, submit(2).0);
            stx.send(first).unwrap();
            let sender = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(50));
                stx.send(second).unwrap();
                stx
            });
            let mut msgs = Vec::new();
            assert!(take_queued(&srx, &mut msgs, limit, || {}));
            drop(sender.join().unwrap());
            ids(&msgs)
        };
        assert_eq!(burst(Some(Duration::from_secs(1))), [1, 2], "nobody is served: both start together");
        assert_eq!(burst(None), [1], "beside a running answer the loop does not wait");

        // Without a new request there is nothing to wait for: the checks are polled again at once.
        let (stx, srx) = std_mpsc::channel();
        let (mut msgs, t0, long) = (Vec::new(), Instant::now(), Some(Duration::from_secs(20)));
        assert!(take_queued(&srx, &mut msgs, long, || {}) && msgs.is_empty());
        stx.send(Msg::Cancel(7)).unwrap();
        assert!(take_queued(&srx, &mut msgs, long, || {}) && matches!(msgs[..], [Msg::Cancel(7)]));
        assert!(t0.elapsed() < Duration::from_secs(10), "it waited without a new request");
        drop(stx);
        assert!(!take_queued(&srx, &mut msgs, long, || {}), "the closed channel is reported");
    }

    /// What `take_queued` leaves in `msgs`, in order: s1 a request with id 1, c1 its cancel, f1 its end.
    fn names(msgs: &[Msg]) -> Vec<String> {
        msgs.iter().map(|m| match m {
            Msg::Submit(id, ..) => format!("s{id}"),
            Msg::Cancel(id) => format!("c{id}"),
            Msg::Finish(id) => format!("f{id}"),
        }).collect()
    }

    #[test]
    fn a_channel_that_closes_during_the_wait_for_a_burst_is_reported() {
        use std::time::{Duration, Instant};
        let (stx, srx) = std_mpsc::channel();
        stx.send(submit(1).0).unwrap();
        let sender = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            drop(stx);
        });
        let (mut msgs, t0) = (Vec::new(), Instant::now());
        assert!(!take_queued(&srx, &mut msgs, Some(Duration::from_secs(20)), || {}), "the closed channel is reported in the same turn");
        assert!(t0.elapsed() < Duration::from_secs(10), "the close ends the wait");
        assert_eq!(names(&msgs), ["s1"]);
        sender.join().unwrap();
    }

    /// The wait has one end, counted from its start: requests that keep coming do not move it.
    #[test]
    fn requests_that_keep_coming_do_not_make_the_wait_longer() {
        use std::time::{Duration, Instant};
        let (stx, srx) = std_mpsc::channel();
        stx.send(submit(1).0).unwrap();
        let sender = std::thread::spawn(move || {
            let t0 = Instant::now();
            for id in 2.. {
                std::thread::sleep(Duration::from_millis(20));
                if t0.elapsed() > Duration::from_secs(20) || stx.send(submit(id).0).is_err() {
                    break;
                }
            }
        });
        let (mut msgs, t0) = (Vec::new(), Instant::now());
        assert!(take_queued(&srx, &mut msgs, Some(Duration::from_millis(200)), || {}), "the channel is open");
        let took = t0.elapsed();
        drop(srx);
        sender.join().unwrap();
        assert!(took >= Duration::from_millis(200) && took < Duration::from_secs(10), "{took:?}");
        assert!(names(&msgs).iter().enumerate().all(|(i, n)| *n == format!("s{}", i + 1)), "in order: {:?}", names(&msgs));
    }

    /// Messages that a prompt pass has read stand before the channel's, and there is no second wait for them (`burst` is
    /// None then: see the source check below).
    #[test]
    fn messages_left_from_a_prompt_pass_come_first_and_wait_no_more() {
        let (stx, srx) = std_mpsc::channel();
        let mut early = Vec::new();
        stx.send(submit(1).0).unwrap();
        assert!(called_away(&srx, &mut early, false, false));
        stx.send(submit(2).0).unwrap();
        let mut msgs = std::mem::take(&mut early);
        assert!(take_queued(&srx, &mut msgs, None, || {}));
        assert_eq!(names(&msgs), ["s1", "s2"]);
    }

    #[test]
    fn an_end_alone_starts_no_wait() {
        use std::time::{Duration, Instant};
        let (stx, srx) = std_mpsc::channel();
        stx.send(Msg::Finish(1)).unwrap();
        let (mut msgs, t0) = (Vec::new(), Instant::now());
        assert!(take_queued(&srx, &mut msgs, Some(Duration::from_secs(20)), || {}));
        assert!(t0.elapsed() < Duration::from_secs(10), "it waited without a new request");
        assert_eq!(names(&msgs), ["f1"]);
    }

    /// The cancel comes during the wait: the loop gets both in one turn, the request first, so the cancel finds it.
    #[test]
    fn a_request_and_its_cancel_during_the_wait_stay_in_order() {
        use std::time::Duration;
        let (stx, srx) = std_mpsc::channel();
        stx.send(submit(1).0).unwrap();
        let sender = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            stx.send(Msg::Cancel(1)).unwrap();
            stx
        });
        let mut msgs = Vec::new();
        assert!(take_queued(&srx, &mut msgs, Some(Duration::from_secs(1)), || {}));
        assert_eq!(names(&msgs), ["s1", "c1"]);
        drop(sender.join().unwrap());
    }

    /// The loop's part of it, as source checks: the wait counts the served requests alone, the sleep the checks too.
    #[test]
    fn the_loop_waits_for_a_burst_beside_checks_and_sleeps_only_without_them() {
        const SRC: &str = include_str!("worker.rs");
        let turn = &SRC[SRC.find("\nfn serve(").unwrap()..];
        let line = |start: &str| turn.lines().find(|l| l.trim_start().starts_with(start)).unwrap_or_else(|| panic!("not in the loop: {start}"));
        let rest = line("let at_rest = ");
        assert!(["w.waiting.is_empty()", "w.seeing.is_empty()", "w.pf.is_empty()", "w.lanes.iter()"].iter().all(|x| rest.contains(x)));
        assert!(!rest.contains("pending"), "a check that runs is no reason to split a burst");
        let idle = line("let host_idle = at_rest && ");
        assert!(idle.contains("w.pending.iter()") && idle.contains("w.prompt_pending.iter()"), "a check needs its polls: no sleep on the channel");
        assert!(line("let mut burst = ").contains("(at_rest && w.early.is_empty() && w.packing()).then_some(w.cfg.admit_window)"));
        let at = |s: &str| turn.find(s).unwrap_or_else(|| panic!("not in the loop: {s}"));
        assert!(at("if let Some(limit) = burst.take()") < at("take_queued(&w.inbox, &mut msgs, burst, || counts.progress.beat())"), "one wait for a burst, not two");
    }

    #[test]
    fn an_idle_engines_prompt_gives_way_to_a_cancel() {
        let (stx, srx) = std_mpsc::channel();
        let mut early = Vec::new();
        assert!(!called_away(&srx, &mut early, false, false), "nothing to do: the prompt goes on");
        stx.send(Msg::Cancel(7)).unwrap();
        assert!(called_away(&srx, &mut early, false, false), "the cancel is seen while the prompt is open");
        assert!(matches!(early[..], [Msg::Cancel(7)]), "and kept for the loop");
        assert!(srx.try_recv().is_err(), "taken from the channel once");
        early.clear(); // the loop took it
        assert!(!called_away(&srx, &mut early, false, false), "one return for a message, then the prompt goes on");
    }

    #[test]
    fn the_messages_keep_their_order_and_none_is_lost() {
        let (stx, srx) = std_mpsc::channel();
        let mut early = Vec::new();
        let (a, _a) = submit(1);
        let (b, _b) = submit(2);
        stx.send(a).unwrap();
        assert!(called_away(&srx, &mut early, false, false));
        stx.send(b).unwrap();
        stx.send(Msg::Cancel(1)).unwrap();
        assert!(called_away(&srx, &mut early, false, false));
        let got: Vec<(bool, RequestId)> = early
            .iter()
            .map(|m| match m {
                Msg::Submit(id, ..) => (true, *id),
                Msg::Cancel(id) | Msg::Finish(id) => (false, *id),
            })
            .collect();
        assert_eq!(got, [(true, 1), (true, 2), (false, 1)]);
    }

    #[test]
    fn beside_decoding_lanes_the_channel_is_left_to_the_loop() {
        let (stx, srx) = std_mpsc::channel();
        let mut early = Vec::new();
        stx.send(Msg::Cancel(7)).unwrap();
        assert!(!called_away(&srx, &mut early, true, false), "a message alone changes no schedule beside decoding lanes");
        assert!(early.is_empty() && matches!(srx.try_recv(), Ok(Msg::Cancel(7))), "and it is still in the channel");
        assert!(called_away(&srx, &mut early, true, true), "a prompt nobody waits for stops there too");
    }

    #[test]
    fn a_prompt_whose_client_left_counts_until_it_is_marked() {
        let (a, rx_a) = open(1);
        let (b, _rx_b) = open(2);
        let mut pf = vec![a, b];
        assert!(!client_gone(&pf, &[]), "both clients are there");
        drop(rx_a);
        assert!(client_gone(&pf, &[]), "one of a packed pass left");
        pf[0].cancelled = true;
        assert!(!client_gone(&pf, &[]), "marked cancelled: the packed pass goes on to its end");
    }

    /// A prompt that began while an earlier request's round was in flight counts the engine as busy to its end, so the
    /// channel is not read. A cancel whose events are still read must stop it all the same.
    #[test]
    fn a_cancel_with_the_handle_held_stops_a_prompt_that_began_busy() {
        let (stx, srx) = std_mpsc::channel();
        let (counts, mut early) = (Counts::default(), Vec::new());
        let (p, mut rx) = open(7);
        let mut pf = vec![p];
        let ask = |early: &mut Vec<Msg>, pf: &[Prefilling]| called_away(&srx, early, true, client_gone(pf, &counts.cancels.lock().unwrap()));
        assert!(!ask(&mut early, &pf), "nobody cancelled it");
        // CudaEngine::cancel, for another request and then for this one.
        for (id, away) in [(8, false), (7, true)] {
            counts.cancel_sent(id);
            stx.send(Msg::Cancel(id)).unwrap();
            assert_eq!(ask(&mut early, &pf), away, "after the cancel of request {id}");
        }
        assert!(rx.try_recv().is_err() && !pf[0].req.tx.is_closed(), "the client still listens");
        assert!(early.is_empty(), "the messages stay in the channel for the loop");
        // The loop takes both messages; a packed pass then runs on with the prompt marked.
        for m in std::iter::from_fn(|| srx.try_recv().ok()) {
            let Msg::Cancel(id) = m else { unreachable!() };
            counts.cancel_taken(id);
        }
        pf[0].cancelled = true;
        assert!(counts.cancels.lock().unwrap().is_empty(), "nothing is left behind");
        assert!(!ask(&mut early, &pf));
    }

    /// A waiting request with the queue timeout `t`.
    fn waits(id: RequestId, t: Option<std::time::Duration>) -> Req {
        let (tx, _) = mpsc::unbounded_channel();
        let req = GenerateRequest { prompt: vec![1, 2, 3], params: SamplingParams::default(), grammar: None, pictures: Vec::new() };
        let ticket = WaitQueue::new(QueueLimits { timeout: t, ..QueueLimits::default() }).enter().unwrap();
        Req::new(id, req, tx, Arc::new(AtomicUsize::new(0)), ticket)
    }

    #[test]
    fn a_waiting_request_past_its_timeout_stops_the_open_prompt() {
        use std::time::Duration;
        let mut waiting = VecDeque::new();
        assert!(!front_expired(&waiting), "nobody waits");
        waiting.push_back(waits(1, Some(Duration::from_millis(20))));
        waiting.push_back(waits(2, Some(Duration::from_secs(3600))));
        assert!(!front_expired(&waiting), "not yet");
        std::thread::sleep(Duration::from_millis(30));
        assert!(front_expired(&waiting));
        waiting.pop_front(); // the loop ended it
        assert!(!front_expired(&waiting), "one return, then the prompt goes on");
    }

    #[test]
    fn without_a_queue_timeout_no_waiting_request_stops_the_open_prompt() {
        assert_eq!(QueueLimits::default().timeout, None, "no timeout by default");
        let waiting = VecDeque::from([waits(1, None)]);
        assert!(waiting[0].ticket.as_ref().unwrap().deadline.is_none(), "no deadline, so no clock is read");
        std::thread::sleep(std::time::Duration::from_millis(5));
        assert!(!front_expired(&waiting));
    }

    #[test]
    fn a_failure_also_fails_the_messages_an_open_pass_has_read() {
        let (m, mut rx) = submit(1);
        let mut early = vec![m, Msg::Cancel(1)];
        assert_eq!(fail_messages(std::mem::take(&mut early), "x"), 1);
        assert_eq!(fail_messages(std::mem::take(&mut early), "x"), 0);
        assert!(matches!(rx.try_recv(), Ok(EngineEvent::Error(e)) if e == "x"));
        assert!(rx.try_recv().is_err(), "the error is sent once");
    }

    /// The places that make the above hold in the worker, as source checks: the worker itself needs a GPU.
    #[test]
    fn the_prefill_loop_asks_before_each_piece_and_the_main_loop_takes_the_messages() {
        const SRC: &str = include_str!("worker.rs");
        let body = |name: &str| {
            let at = SRC.find(&format!("    fn {name}(")).unwrap();
            &SRC[at..at + SRC[at..].find("\n    }\n").unwrap()]
        };
        let prefill = body("prefill");
        // Beside decoding lanes the channel is read only with a queue timeout set, so a server without one keeps its schedule.
        let ask = prefill.find("called_away(&self.inbox, &mut self.early, busy && self.cfg.queue.timeout.is_none(), client_gone(&self.pf, &self.counts.cancels.lock().unwrap()))").expect("prefill never asks whether it is called away");
        let expired = prefill.find("|| front_expired(&self.waiting))").expect("prefill never asks whether a waiting request has timed out");
        assert!(ask < expired && expired < prefill.find("q.pacer.next(cur)").unwrap(), "asked at the same place, before a piece is planned");
        let turn = &SRC[SRC.find("pub(crate) fn run(").unwrap()..];
        let at = |s: &str| turn.find(s).unwrap_or_else(|| panic!("not in the loop: {s}"));
        assert!(at("w.waiting.push_back(") < at("w.expire_waiting();") && at("w.expire_waiting();") < at("w.prefill()"), "the loop queues the messages, ends the expired requests, then goes on with the prompt");
        assert!(prefill.find("        loop {\n").unwrap() < ask, "asked in the loop, not once before it");
        assert!(ask < prefill.find("q.pacer.next(cur)").unwrap(), "asked before a piece is planned");
        assert!(ask < prefill.find("self.eng.prefill_layer()?").unwrap(), "asked before a layer is enqueued");
        assert!(SRC.contains("let mut msgs = std::mem::take(&mut w.early);\n        if msgs.is_empty() && host_idle"), "the loop handles them first and never sleeps on them");
        assert!(body("fail_everything").contains("fail_messages(std::mem::take(&mut self.early), msg)"), "a failure reaches them");
        assert!(SRC.contains("counts.cancel_taken(id);\n                    w.cancel(id)?"), "the loop clears a cancel's note as it takes the message");
        assert!(body("fail_everything").contains("self.counts.cancels.lock().unwrap().clear();"), "a failure drops the messages, so it clears their notes");
        assert!(body("fail_everything").contains("self.counts.finishes.lock().unwrap().clear();"));
        assert!(SRC.contains("counts.finishes.lock().unwrap().retain(|&f| f != id);\n                    w.finish(id)?"), "the same for a finish");
        assert!(body("drop_closed").contains("ids.retain(|id| !finishes.contains(id));"), "a closed channel with a finish on its way is no client that has gone");
        const LIB: &str = include_str!("lib.rs");
        assert!(LIB.contains("self.counts.cancel_sent(id);\n        self.send(Msg::Cancel(id));"), "the note is there before the message, so none stays behind");
        assert!(LIB.contains("self.counts.finishes.lock().unwrap().push(id);\n        self.send(Msg::Finish(id));"));
    }
}

#[cfg(test)]
mod prompt_end_race_tests {
    use super::*;

    const PAGES: u32 = 600;
    const SNAPS: u32 = 24;

    fn one_lane() -> (Scheduler, Box<Mailbox>) {
        (Scheduler::with_lanes(Config { pages: PAGES, pages_per_lane: 260, snapshots: SNAPS }, 1), Box::default())
    }

    fn prompt() -> Vec<u32> {
        (0..300u32).map(|i| i.wrapping_mul(7919) % 50_000).collect()
    }

    /// A admitted, started and prefilled; its prompt-end snapshot taken and its check pending; then A is cancelled.
    fn cancelled_a_with_pending_check(sched: &mut Scheduler, mb: &mut Mailbox) -> (Vec<Option<PromptPending>>, Vec<Option<bool>>) {
        let a = sched.admit_reserving(1, &prompt(), 64).expect("A admitted");
        assert_eq!(a.lane, 0);
        sched.start(mb, 0, LaneParams::default());
        let snap = sched.alloc_snapshot_for(0).expect("a slot for the prompt end");
        let pending = vec![Some(PromptPending { id: 1, snap, started: std::time::Instant::now() })];
        let mut deferred = vec![None];
        // A is cancelled while its check runs: the release waits.
        assert!(!release_or_defer(sched, mb, &pending, &mut deferred, 0, false), "the release is deferred");
        assert_eq!(deferred[0], Some(false));
        (pending, deferred)
    }

    #[test]
    fn b_waits_for_the_lane_and_restores_from_a_cached_prompt_end() {
        let (mut sched, mut mb) = one_lane();
        let robust = Robust::default();
        let (mut pending, mut deferred) = cancelled_a_with_pending_check(&mut sched, &mut mb);
        // B, the same prompt, submitted at once: the only lane is still A's.
        assert!(matches!(sched.admit_reserving(2, &prompt(), 64), Err(AdmitError::NoLane)), "B is not admitted onto A's lane early");
        // The check answers: finite.
        let pp = pending[0].take().unwrap();
        assert!(resolve_prompt_end(&mut sched, &mut mb, 0, pp, true, &mut deferred[0], &robust), "A's prompt end is cached");
        assert_eq!(deferred[0], None, "the deferred release is done");
        // Now B is admitted on the lane and restores at A's prompt end: one token short, nothing to prefill but it.
        let b = sched.admit_reserving(2, &prompt(), 64).expect("B admitted once the lane is free");
        assert_eq!(b.lane, 0);
        assert_eq!(b.restored, prompt().len() - 1, "B restores from A's prompt end");
        let c = robust.counters();
        assert_eq!((c.prompt_snap_rejected, c.prompt_snap_check_busy), (0, 0));
    }

    #[test]
    fn a_rejected_prompt_end_frees_its_slot_and_b_runs_cold() {
        let (mut sched, mut mb) = one_lane();
        let robust = Robust::default();
        let (mut pending, mut deferred) = cancelled_a_with_pending_check(&mut sched, &mut mb);
        assert!(matches!(sched.admit_reserving(2, &prompt(), 64), Err(AdmitError::NoLane)));
        let pp = pending[0].take().unwrap();
        assert!(!resolve_prompt_end(&mut sched, &mut mb, 0, pp, false, &mut deferred[0], &robust), "a non-finite prompt end is not cached");
        assert_eq!(deferred[0], None);
        assert_eq!(sched.snaps.free_count(), SNAPS, "its slot is back in the pool");
        assert_eq!(sched.pages.free_count(), PAGES, "the cancelled lane's pages are back");
        assert_eq!((sched.cache.len(), sched.cache.completions()), (0, 0), "nothing cached");
        let b = sched.admit_reserving(2, &prompt(), 64).expect("B admitted");
        assert_eq!(b.restored, 0, "B runs cold");
        let c = robust.counters();
        assert_eq!((c.prompt_snap_rejected, c.prompt_snap_check_busy), (1, 0));
    }

    /// Two lanes: only A's lane is held while its check is pending; B goes to the free lane at once.
    #[test]
    fn with_a_second_lane_free_b_is_admitted_there_at_once() {
        let mut sched = Scheduler::with_lanes(Config { pages: PAGES, pages_per_lane: 260, snapshots: SNAPS }, 2);
        let mut mb: Box<Mailbox> = Box::default();
        let robust = Robust::default();
        let a = sched.admit_reserving(1, &prompt(), 64).expect("A admitted");
        sched.start(&mut mb, a.lane, LaneParams::default());
        let snap = sched.alloc_snapshot_for(a.lane).expect("a slot for the prompt end");
        let mut pending: Vec<Option<PromptPending>> = vec![None, None];
        pending[a.lane] = Some(PromptPending { id: 1, snap, started: std::time::Instant::now() });
        let mut deferred = vec![None, None];
        assert!(!release_or_defer(&mut sched, &mut mb, &pending, &mut deferred, a.lane, false), "A's release is deferred");
        // B, submitted at once, is admitted to the other lane: never NoLane while a lane is free.
        let b = sched.admit_reserving(2, &prompt(), 64).expect("B admitted at once");
        assert_ne!(b.lane, a.lane, "B is not put on A's held lane");
        assert_eq!(b.restored, 0, "A's prompt end is not cached yet, so B runs cold");
        // A third request finds no lane until A's check answers.
        assert!(matches!(sched.admit_reserving(3, &(1000..1300).collect::<Vec<u32>>(), 64), Err(AdmitError::NoLane)));
        let pp = pending[a.lane].take().unwrap();
        assert!(resolve_prompt_end(&mut sched, &mut mb, a.lane, pp, true, &mut deferred[a.lane], &robust));
        let c = sched.admit_reserving(3, &prompt(), 64).expect("A's lane is free after the answer");
        assert_eq!(c.lane, a.lane);
        assert_eq!(c.restored, prompt().len() - 1, "and A's prompt end is cached");
        assert_eq!(robust.counters().prompt_snap_check_busy, 0);
    }

    #[test]
    fn a_release_with_no_pending_check_is_immediate() {
        let (mut sched, mut mb) = one_lane();
        sched.admit_reserving(1, &prompt(), 64).unwrap();
        sched.start(&mut mb, 0, LaneParams::default());
        let mut deferred = vec![None];
        assert!(release_or_defer(&mut sched, &mut mb, &[None], &mut deferred, 0, false));
        assert_eq!(deferred[0], None);
        assert!(sched.admit_reserving(2, &prompt(), 64).is_ok());
    }
}

/// Insert check: which waiting prompts wait for a pending lane's check.
#[cfg(test)]
mod reset_stop_tests {
    use super::wait_stops_applied;

    /// A fake device: `applied` ops so far; each launched round applies `per_round` more. Records the passes run.
    fn run(applied: u32, per_round: u32, last: u32) -> (anyhow::Result<()>, Vec<u32>) {
        let mut a = applied;
        let mut passes = Vec::new();
        let r = wait_stops_applied(last, |pass| {
            if let Some(p) = pass {
                passes.push(p);
                a += per_round;
            }
            Ok(a)
        });
        (r, passes)
    }

    /// The case where the rounds drained before the wait applied all the STOPs (ops 7..10) and
    /// nothing is left in flight. No round is launched (none could be: no lane runs, no op is pending) and the reset
    /// succeeds. Before the fix it read the applied count of an empty drain (0) and exited with code 70.
    #[test]
    fn stops_applied_by_the_first_drain_succeed_with_no_round() {
        let (r, passes) = run(10, 0, 10);
        assert!(r.is_ok(), "{r:?}");
        assert!(passes.is_empty(), "launched rounds {passes:?}");
        // Applied past the last STOP (a later op already applied) counts too.
        assert!(run(12, 0, 10).0.is_ok());
    }

    #[test]
    fn stops_applied_by_a_later_round_succeed() {
        let (r, passes) = run(6, 4, 10);
        assert!(r.is_ok(), "{r:?}");
        assert_eq!(passes, vec![1]);
        let (r, passes) = run(6, 1, 10);
        assert!(r.is_ok(), "{r:?}");
        assert_eq!(passes, vec![1, 2, 3, 4]);
    }

    #[test]
    fn stops_never_applied_fail_after_four_rounds() {
        let (r, passes) = run(6, 0, 10);
        let e = r.unwrap_err().to_string();
        assert!(e.contains("not applied after the reset (applied 6)"), "{e}");
        assert_eq!(passes, vec![1, 2, 3, 4]);
    }

    #[test]
    fn a_failed_round_ends_the_wait() {
        let r = wait_stops_applied(10, |pass| if pass.is_some() { anyhow::bail!("device error word still set") } else { Ok(6) });
        assert!(r.unwrap_err().to_string().contains("still set"));
    }
}

#[cfg(test)]
mod pending_wait_tests {
    use super::{Pending, waits_for_pending};
    use dgx_sched::prefix::BLOCK;

    fn pending(tokens: Vec<u32>, prompt_len: usize) -> Vec<Option<Pending>> {
        vec![None, Some(Pending { id: 7, tokens, prompt_len, snap: Some(3), replay: 0, started: std::time::Instant::now() }), None]
    }

    #[test]
    fn a_follow_up_waits_and_a_stranger_with_the_same_system_prompt_does_not() {
        // Turn 1: a 300-token prompt (64 tokens of system prompt, then the conversation), 40 generated.
        let system: Vec<u32> = (0..BLOCK as u32).collect();
        let prompt: Vec<u32> = system.iter().copied().chain(1000..1236).collect();
        let committed: Vec<u32> = prompt.iter().copied().chain(5000..5039).collect();
        let p = pending(committed.clone(), prompt.len());
        // The follow-up resends the conversation (the turn, re-rendered differently after the prompt, then new text).
        let follow: Vec<u32> = prompt.iter().copied().chain(9000..9100).collect();
        assert!(waits_for_pending(&follow, &p), "a follow-up of the pending turn waits for its check");
        assert!(waits_for_pending(&committed, &p));
        // Another session: the same system prompt block, a different conversation.
        let stranger: Vec<u32> = system.iter().copied().chain(2000..2300).collect();
        assert!(!waits_for_pending(&stranger, &p), "sharing only the system prompt does not wait");
        // A prompt that diverges inside the finished prompt's last whole block does not wait.
        let mut early = follow.clone();
        early[250] = 1;
        assert!(!waits_for_pending(&early, &p));
        // Diverging after the finished prompt's last whole block (256 here) still waits.
        let mut late = follow.clone();
        late[290] = 1;
        assert!(waits_for_pending(&late, &p));
        assert!(!waits_for_pending(&follow, &[None, None]), "nothing pending: nothing waits");
    }

    #[test]
    fn short_prompts_need_one_whole_block() {
        let short: Vec<u32> = (0..40).collect();
        let p = pending(short.iter().copied().chain(100..140).collect(), short.len());
        let follow: Vec<u32> = short.iter().copied().chain(100..200).collect();
        assert!(waits_for_pending(&follow, &p), "the turn reaches one block; the follow-up shares it");
        assert!(!waits_for_pending(&short, &p), "a prompt shorter than one block cannot restore a block");
        let tiny = pending((0..30).collect(), 20);
        assert!(!waits_for_pending(&(0..200).collect::<Vec<u32>>(), &tiny), "a pending turn under one block caches nothing to wait for");
    }
}

/// The context edge at a 262,144 context, for copy drafts off (seq_rows 9, depth 8)
/// and on (seq_rows 32). The server's max_model_len is [`crate::usable_context`]: every prompt the API
/// accepts (prompt < usable, prompt + max_tokens <= usable) is admitted by the scheduler, decodes to its
/// max_tokens without the context stop, and its rounds in flight stay below max_ctx.
#[cfg(test)]
mod context_edge_tests {
    use super::*;

    const MAX_CTX: usize = 262_144;
    const BLOCK: usize = 64;

    fn sched() -> Scheduler {
        let ppl = (MAX_CTX.div_ceil(BLOCK) + 1) as u32; // engine/src/lib.rs: max_ctx.div_ceil(PAGE) + 1
        Scheduler::with_lanes(Config { pages: ppl + 64, pages_per_lane: ppl, snapshots: 16 }, 1)
    }

    fn prompt(len: usize) -> Vec<u32> {
        (0..len as u32).map(|i| i.wrapping_mul(7919) % 50_000).collect()
    }

    /// What the API accepts with a limit of `max_model_len` (api.rs: prompt >= max_model_len is a 400;
    /// max_tokens must fit in the room left).
    fn api_accepts(max_model_len: usize, p: usize, max_tokens: usize) -> bool {
        p < max_model_len && max_tokens >= 1 && p + max_tokens <= max_model_len
    }

    #[test]
    fn the_usable_context_is_262080_with_copy_and_262112_without() {
        assert_eq!(crate::usable_context(MAX_CTX, 32), 262_080);
        assert_eq!(crate::usable_context(MAX_CTX, 9), 262_112);
        assert_eq!(crate::context_margin(9), 32, "the admission reservation (round_tokens) dominates");
        assert_eq!(crate::context_margin(32), 64, "two copy rounds in flight dominate");
    }

    #[test]
    fn every_request_the_api_accepts_is_admitted_and_runs_to_its_limit() {
        for seq_rows in [9usize, 32] {
            let usable = crate::usable_context(MAX_CTX, seq_rows);
            // The last 64 prompt lengths the API accepts, each with the largest max_tokens it accepts.
            for p in usable - 64..usable {
                let m = usable - p;
                assert!(api_accepts(usable, p, m));
                let mut s = sched();
                assert!(s.admit_reserving_cold(1, &prompt(p), m).is_ok(), "seq_rows {seq_rows}: prompt {p} is admitted");
                // Decoding: the lane has p + k known tokens after k of its m tokens; it reaches m first.
                assert!(!at_context_end(p + m - 1, usable), "seq_rows {seq_rows}: prompt {p} stops before its {m}th token");
                // Its rounds in flight (two of seq_rows rows) stay below max_ctx when it stops.
                assert!(usable - 1 + 2 * seq_rows < MAX_CTX);
            }
            // usable - 1 is the longest prompt, usable and usable + 1 are refused before admission.
            assert!(api_accepts(usable, usable - 1, 1));
            assert!(!api_accepts(usable, usable, 1));
            assert!(!api_accepts(usable, usable + 1, 1));
        }
    }

    /// A self-contained copy of the old limit (the code before this fix): the server's max_model_len was max_ctx
    /// itself, and the worker stopped a lane at len + 2 * (max_depth + 1) >= max_ctx.
    fn old_api_accepts(p: usize, max_tokens: usize) -> bool {
        api_accepts(MAX_CTX, p, max_tokens)
    }
    fn old_at_context_end(len: usize, max_depth: usize) -> bool {
        len + 2 * (max_depth + 1) >= MAX_CTX
    }

    #[test]
    fn old_limit_accepted_262113_which_admission_refused_and_cut_requests_short() {
        // The defect, admission: the old API accepted a 262,113-token prompt with max_tokens 1, and
        // admission refused it (ceil((262113 + 32) / 64) + 1 = 4098 > 4097 pages): HTTP 500.
        assert!(old_api_accepts(262_113, 1));
        assert!(matches!(sched().admit_reserving_cold(1, &prompt(262_113), 1), Err(AdmitError::PromptTooLong)));
        // The defect, early stop: a 262,100-token prompt with max_tokens 40 (accepted) stopped for the
        // context after 26 tokens (262,126 + 18 >= 262,144), finish_reason length.
        assert!(old_api_accepts(262_100, 40));
        assert!(old_at_context_end(262_126, 8));
        // Now: both are refused before admission, for copy on and off.
        for seq_rows in [9usize, 32] {
            let usable = crate::usable_context(MAX_CTX, seq_rows);
            assert!(!api_accepts(usable, 262_113, 1));
            assert!(!api_accepts(usable, 262_100, 40));
        }
    }
}

#[cfg(test)]
mod copy_stat_tests {
    use super::copy_stat_line;
    use dgx_spec::round::{CSTAT_GATED, CSTAT_H_FAIL, CSTAT_H_LAND, CSTAT_LOOKUP, CSTAT_PROVED, CSTAT_SHORT, CSTAT_WORDS};

    #[test]
    fn the_copy_line_lists_counters_and_nonzero_bins() {
        let mut c = [0u32; CSTAT_WORDS];
        c[CSTAT_LOOKUP] = 9;
        c[CSTAT_PROVED] = 2;
        c[CSTAT_GATED] = 4;
        c[CSTAT_H_LAND + 32] = 5;
        c[CSTAT_H_FAIL + 12] = 3;
        c[CSTAT_H_FAIL + 13] = 1;
        c[CSTAT_SHORT] = 6;
        assert_eq!(
            copy_stat_line(7, &c),
            "[copy] round 7 lookups 9 shadowed 0 compared 0 proved 2 gated 4 shadow_len - proof_len - land_len 32:5 fail_len 12:3,13:1 short 6"
        );
    }
}

#[cfg(test)]
mod first_round_tests {
    use super::{first_round_due, first_round_wait, rounds_to_queue};

    /// The worker loop's round bookkeeping, per iteration: admit() (opens Q if a request waits, at most one round
    /// is in flight, and first_round_wait allows), then spec_round() (polls, then launches up to
    /// rounds_to_queue). `outside_poll` also polls a round with no launch after it, before admit(): a poll elsewhere
    /// (prefill's polls, a drain), the case first_round_wait closes by construction.
    struct Model {
        launched: u32,
        in_flight: u32,
        until: Option<u32>,
        q_opened_at: Option<u32>,
    }

    impl Model {
        /// P's lanes start with `in_flight` rounds still unpolled, `launched` launched; Q waits for a lane.
        fn start(launched: u32, in_flight: u32) -> Self {
            Model { launched, in_flight, until: Some(launched + 2), q_opened_at: None }
        }

        fn spec_round(&mut self, polls: u32) {
            self.in_flight -= polls.min(self.in_flight);
            let due = first_round_due(self.until, self.launched);
            if !due {
                self.until = None;
            }
            let admitting = self.q_opened_at.is_none();
            while self.in_flight < rounds_to_queue(true, false, admitting, due) {
                self.launched += 1;
                self.in_flight += 1;
            }
        }

        /// One loop iteration; returns whether admit() waited on first_round_wait.
        fn iterate(&mut self, outside_poll: bool, polls: u32) -> bool {
            if outside_poll {
                self.in_flight -= 1.min(self.in_flight);
            }
            let mut waited = false;
            if self.q_opened_at.is_none() && self.in_flight <= 1 {
                if first_round_wait(self.until, self.launched, true) {
                    waited = true;
                } else {
                    self.q_opened_at = Some(self.launched);
                }
            }
            if self.q_opened_at.is_none() {
                self.spec_round(polls);
            }
            waited
        }
    }

    #[test]
    fn an_older_round_unpolled_at_the_starts_never_lets_q_open_before_ps_first_round() {
        // Started at 802 launched with round 802 still in flight: until 804 (803 applies the START ops, 804 runs
        // P's lanes). The finishing iteration's spec_round finds 802 unfinished: it launches 803 only.
        let mut m = Model::start(802, 1);
        m.spec_round(0);
        assert_eq!((m.launched, m.in_flight), (803, 2));
        // A poll elsewhere frees a slot with no launch after it: without the wait, admit() would open Q at 803.
        assert!(m.iterate(true, 0), "admit() waits for round 804");
        assert_eq!(m.q_opened_at, None);
        assert_eq!(m.launched, 804, "the same iteration's spec_round launched P's first running round");
        assert!(!m.iterate(false, 1), "two in flight: admit() opens nothing; spec_round polls 803");
        assert!(!m.iterate(false, 1));
        assert_eq!(m.q_opened_at, Some(804), "Q opens behind P's first running round");
    }

    #[test]
    fn the_admit_wait_ends_within_one_poll_from_every_start() {
        // At the starts at most one round is in flight (a pass opens with at most one, and keeps one while open).
        for in_flight in 0..=1 {
            for outside_poll in [false, true] {
                for polls in 1..=2 {
                    let mut m = Model::start(500, in_flight);
                    m.spec_round(0); // the finishing iteration
                    let mut waits = 0;
                    for _ in 0..4 {
                        if m.q_opened_at.is_some() {
                            break;
                        }
                        if m.iterate(outside_poll, polls) {
                            waits += 1;
                        }
                    }
                    assert!(waits <= 1, "in flight {in_flight} outside poll {outside_poll}: {waits} waits");
                    assert!(m.q_opened_at.is_some_and(|q| q >= 502), "in flight {in_flight}: Q opened at {:?}", m.q_opened_at);
                }
            }
        }
    }

    #[test]
    fn the_admit_wait_needs_a_decoding_lane_and_a_due_round() {
        assert!(first_round_wait(Some(804), 803, true));
        assert!(!first_round_wait(Some(804), 803, false), "no lane decodes: no round need launch, no wait");
        assert!(!first_round_wait(Some(804), 804, true));
        assert!(!first_round_wait(None, 803, true));
    }

    #[test]
    fn without_first_round_due_the_rule_is_unchanged() {
        // (decoding, pass open, admitting) -> rounds; the rule before first_round_ahead.
        for (d, p, a, want) in [
            (true, false, false, 2),
            (true, false, true, 1),
            (true, true, false, 1),
            (true, true, true, 1),
            (false, false, false, 1),
            (false, false, true, 1),
            (false, true, false, 1),
            (false, true, true, 1),
        ] {
            assert_eq!(rounds_to_queue(d, p, a, false), want, "decoding {d} pass open {p} admitting {a}");
        }
    }

    #[test]
    fn first_round_due_queues_two_only_with_no_pass_open_and_lanes_decoding() {
        // While a request waits: two (the started lanes' first round queues behind the op round).
        assert_eq!(rounds_to_queue(true, false, true, true), 2);
        assert_eq!(rounds_to_queue(true, false, false, true), 2);
        // Never two with a pass open (the launch-queue deadlock rule) or with no lane decoding.
        assert_eq!(rounds_to_queue(true, true, true, true), 1);
        assert_eq!(rounds_to_queue(true, true, false, true), 1);
        assert_eq!(rounds_to_queue(false, false, true, true), 1);
        assert_eq!(rounds_to_queue(false, true, true, true), 1);
    }

    #[test]
    fn first_round_is_due_until_two_rounds_after_the_starts() {
        assert!(!first_round_due(None, 0));
        assert!(!first_round_due(None, 812));
        // Started at 802 launched: until 804 (803 applies the ops, 804 runs the lanes).
        assert!(first_round_due(Some(804), 802));
        assert!(first_round_due(Some(804), 803));
        assert!(!first_round_due(Some(804), 804));
        assert!(!first_round_due(Some(804), 805));
    }
}

/// DGX_ADMIT_TRACE's line formats: log parsers depend on these exact strings.
#[cfg(test)]
mod admit_trace_tests {
    use super::*;

    #[test]
    fn skip_line_format() {
        assert_eq!(
            admit_skip_line(7, "pass fit", 12289, 431, 10000, 16384, 3, 2),
            "[admit] skip req 7 pass fit: prompt 12289 tokens, need 12288 rows, pass rows 10000 of 16384, waited 431 ms, lanes busy 3, waiting 2"
        );
        assert_eq!(
            admit_skip_line(1, "no lane", 0, 0, 0, 16384, 0, 1),
            "[admit] skip req 1 no lane: prompt 0 tokens, need 0 rows, pass rows 0 of 16384, waited 0 ms, lanes busy 0, waiting 1"
        );
    }

    #[test]
    fn admit_line_format() {
        assert_eq!(
            admit_line(7, 2, 12289, 10240, 2048, 512),
            "[admit] admit req 7 lane 2: prompt 12289 tokens, restored 10240, prefill rows 2048, waited 512 ms"
        );
    }
}

#[cfg(test)]
mod kv_deferral_tests {
    //! The deferral and its bounded backfill on the CPU, with a fake clock: a GPU run must not be the first place this
    //! logic runs.
    use super::{BACKFILL_WINDOW, KvDeferral, kv_defer_line};
    use std::time::{Duration, Instant};

    fn line(id: u64) -> String {
        kv_defer_line(id, 244768, 3828, 3200, 300, 0)
    }

    #[test]
    fn the_first_refusal_logs_the_deferral_once_and_opens_backfill() {
        let (mut d, t0) = (KvDeferral::default(), Instant::now());
        let r = d.refused(7, t0, || line(7));
        assert_eq!(r.lines, vec!["[kv] deferral: req 7 (244768 tokens) waits for KV pages: needs 3828, free 3200, promised 300, waited 0 ms".to_string()]);
        assert!(r.started && r.backfill);
        // Later refusals of the same request: no line, no new start, backfill still open, the clock not reset.
        let r = d.refused(7, t0 + Duration::from_secs(30), || panic!("the deferral line is logged once"));
        assert_eq!((r.lines.len(), r.started, r.backfill), (0, false, true));
        assert_eq!(d.wait.map(|w| w.1), Some(t0));
    }

    #[test]
    fn a_backfill_ahead_of_the_deferred_front_is_logged_and_keeps_the_deferral() {
        let (mut d, t0) = (KvDeferral::default(), Instant::now());
        d.refused(7, t0, || line(7));
        let (l, ended) = d.admitted(9, 1000, 1, t0 + Duration::from_millis(5250));
        assert_eq!(l.as_deref(), Some("[kv] backfill: req 9 (1000 tokens) admitted ahead of req 7, which has waited 5250 ms for KV pages"));
        assert!(!ended);
        assert_eq!(d.wait.map(|w| w.0), Some(7), "the front still waits");
    }

    #[test]
    fn backfill_stops_at_the_window_and_logs_it_once() {
        let (mut d, t0) = (KvDeferral::default(), Instant::now());
        d.refused(7, t0, || line(7));
        let just = d.refused(7, t0 + BACKFILL_WINDOW - Duration::from_millis(1), || unreachable!());
        assert!(just.backfill && just.lines.is_empty(), "open 1 ms before the window ends");
        let r = d.refused(7, t0 + BACKFILL_WINDOW, || unreachable!());
        assert!(!r.backfill);
        assert_eq!(r.lines, vec!["[kv] backfill stopped: req 7 has waited 60 s for KV pages; no request is admitted ahead of it".to_string()]);
        let r = d.refused(7, t0 + BACKFILL_WINDOW + Duration::from_secs(40), || unreachable!());
        assert_eq!((r.backfill, r.lines.len()), (false, 0), "stopped, and the line is not repeated");
        assert_eq!(BACKFILL_WINDOW, Duration::from_secs(60));
    }

    #[test]
    fn the_deferred_front_admitted_ends_the_deferral() {
        let (mut d, t0) = (KvDeferral::default(), Instant::now());
        d.refused(7, t0, || line(7));
        d.refused(7, t0 + Duration::from_secs(61), || unreachable!());
        let (l, ended) = d.admitted(7, 244768, 0, t0 + Duration::from_millis(131_400));
        assert_eq!(l.as_deref(), Some("[kv] deferral end: req 7 admitted after 131400 ms waiting for KV pages"));
        assert!(ended);
        assert!(d.wait.is_none() && d.stopped.is_none());
        // Admissions with no deferral log nothing.
        assert_eq!(d.admitted(8, 10, 0, t0 + Duration::from_secs(200)), (None, false));
        // A new front's first refusal starts a fresh deferral with a fresh window.
        let t1 = t0 + Duration::from_secs(300);
        let r = d.refused(8, t1, || line(8));
        assert!(r.started && r.backfill && r.lines.len() == 1);
        assert!(d.refused(8, t1 + Duration::from_secs(59), || unreachable!()).backfill);
    }

    #[test]
    fn a_front_that_leaves_the_queue_ends_its_deferral() {
        let (mut d, t0) = (KvDeferral::default(), Instant::now());
        assert_eq!(d.front_is(None), None, "no deferral: nothing to end");
        d.refused(7, t0, || line(7));
        assert_eq!(d.front_is(Some(7)), None, "still at the front");
        assert_eq!(d.front_is(Some(9)).as_deref(), Some("[kv] deferral end: req 7 left the queue while waiting for KV pages"));
        assert!(d.wait.is_none());
        d.refused(9, t0, || line(9));
        assert_eq!(d.front_is(None).as_deref(), Some("[kv] deferral end: req 9 left the queue while waiting for KV pages"));
    }

    #[test]
    fn a_different_front_refused_restarts_the_deferral() {
        // The deferred front was replaced without a front_is call (it failed inside admit): the next refusal names
        // the new front, logs a new deferral and opens a new window.
        let (mut d, t0) = (KvDeferral::default(), Instant::now());
        d.refused(7, t0, || line(7));
        d.refused(7, t0 + BACKFILL_WINDOW, || unreachable!());
        let r = d.refused(8, t0 + Duration::from_secs(70), || line(8));
        assert!(r.started && r.backfill && r.lines.len() == 1);
        assert_eq!(d.stopped, None);
    }
}
