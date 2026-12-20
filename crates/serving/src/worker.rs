//! The engine thread's round loop (see the crate docs).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, mpsc as std_mpsc};

use dgx_engine::round_forward::{LaneEvents, MultiRound};
use dgx_engine::{Engine as Gpu, SNAP_EVERY, snap_boundaries};
use dgx_sched::lane::{LaneParams, MAX_LANES, Mailbox};
use dgx_sched::sched::{AdmitError, Config, Scheduler, round_tokens};
use dgx_server::engine::{EngineEvent, FinishReason, GenerateRequest, QueueLimits, RequestId, SamplingParams, WaitTicket};
use dgx_server::grammar::GrammarMatcher;
use dgx_spec::round::{ERR_CATCHUP, ERR_ROWS, LERR_CATCHUP, LERR_NONFINITE};
use dgx_spec::sample::SampleSeq;
use tokio::sync::mpsc;

use crate::robust::Robust;
use crate::sample::{self, Rng};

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
    /// The real vocabulary (`dgx_server::real_vocab`: the tokenizer's id limit, max id + 1): the host sampler
    /// (`--no-spec`) never chooses or reports an id at or above it. The logits row is `dgx_engine::VOCAB` wide, which
    /// is more. The default is `dgx_engine::VOCAB`, which excludes nothing; dgx-serve-cuda sets it to the same value
    /// as the engine's `Options::real_vocab`.
    pub real_vocab: usize,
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
pub const SERVER_PREFILL_FIRST: bool = !dgx_shapes::IS_QWEN4;
/// See [`SERVER_PREFILL_FIRST`].
pub const SERVER_PREFILL_ROWS_PER_ROUND: usize = if dgx_shapes::IS_QWEN4 { 65536 } else { 8192 };

impl Default for WorkerConfig {
    fn default() -> Self {
        Self { prefill_rows_per_round: 8192, prefill_first: true, pass_rows: 16384, spec: None, pack_admission: false, admit_window: std::time::Duration::from_millis(2), drain_at_pass: false, first_round_ahead: false, queue: QueueLimits::default(), real_vocab: dgx_engine::VOCAB }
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
}

impl Req {
    fn new(id: RequestId, r: GenerateRequest, tx: mpsc::UnboundedSender<EngineEvent>, cached: Arc<AtomicUsize>, ticket: WaitTicket) -> Self {
        let seed = r.params.seed.unwrap_or(id.wrapping_mul(0x2545f4914f6cdd1d));
        let arrived = admit_trace().then(std::time::Instant::now);
        Self { id, prompt: r.prompt, params: r.params, grammar: r.grammar, tx, emitted: 0, generated: Vec::new(), rng: Rng::new(seed), cached, ticket: Some(ticket), arrived }
    }

    fn end(&self, reason: FinishReason) {
        let _ = self.tx.send(EngineEvent::Finished(reason));
    }

    fn fail(&self, msg: String) {
        let _ = self.tx.send(EngineEvent::Error(msg));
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
    let mut n = 0;
    while let Ok(m) = inbox.try_recv() {
        if let Msg::Submit(_, _, tx, _, _) = m {
            let _ = tx.send(EngineEvent::Error(msg.to_string()));
            n += 1;
        }
    }
    n
}

struct Worker {
    /// The server's requests and cancels, in order. Read by the loop in [`run`]; drained by
    /// [`Worker::fail_everything`] on a PLE reader failure.
    inbox: std_mpsc::Receiver<Msg>,
    eng: Gpu,
    sched: Scheduler,
    mb: Box<Mailbox>,
    mr: Option<MultiRound>,
    waiting: VecDeque<Req>,
    lanes: Vec<Option<Running>>,
    /// The prompts of the open pass: one, or several in a packed pass (each
    /// then fits in that one pass). Empty: no pass open.
    pf: Vec<Prefilling>,
    /// Prefill row-layers the open pass may still enqueue before the next round.
    layer_credit: usize,
    /// DGX_KV_TRACE: admissions refused for pages since the last admission.
    kv_nopages: u64,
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
    /// Test builds only: the fault hooks.
    #[cfg(feature = "debug-poison")]
    debug: DebugHooks,
}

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
/// admit as a cache miss (a recompute costs far more than the scan). A prompt that shares only a
/// common system prompt with it does not wait.
fn waits_for_pending(prompt: &[u32], pending: &[Option<Pending>]) -> bool {
    let block = dgx_sched::prefix::BLOCK;
    pending.iter().flatten().any(|p| {
        let need = (p.prompt_len / block * block).max(block);
        p.tokens.len() >= need && prompt.len() >= need && prompt[..need] == p.tokens[..need]
    })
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
/// [`crate::EXIT_WORKER_RESET_FAILED`] rather than serve on a context it cannot trust (see [`crate::CudaEngine::start`]).
#[derive(Debug)]
pub(crate) struct ResetFailed(pub String);

impl std::fmt::Display for ResetFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "worker reset failed: {}", self.0)
    }
}

impl std::error::Error for ResetFailed {}

pub(crate) fn run(mut eng: Gpu, rx: std_mpsc::Receiver<Msg>, counts: Arc<Counts>, cfg: WorkerConfig) -> anyhow::Result<()> {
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
            assert!(2 * (s.max_depth as usize + 1) <= round_tokens(), "draft depth beyond the page margin (DGX_ROUND_TOKENS)");
            let max_ctx = eng.options().max_ctx;
            let cs = dgx_engine::rope::cos_sin_table(max_ctx + 16, s.rope_theta);
            // The catch-up covers a round's rows: 32, or DGX_ROUND_ROWS (48 or 64).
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
    let mut w = Worker {
        inbox: rx,
        eng,
        sched,
        mb: Box::default(),
        mr,
        waiting: VecDeque::new(),
        lanes: (0..lanes).map(|_| None).collect(),
        pf: Vec::new(),
        layer_credit: 0,
        kv_nopages: 0,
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
        #[cfg(feature = "debug-poison")]
        debug: DebugHooks::from_env()?,
    };
    // Warm-up done: /health answers 200 from here on (while this thread runs).
    counts.ready.store(true, Ordering::Release);
    let loop_trace = dgx_ple::trace::ple_trace();
    if loop_trace || admit_trace() {
        dgx_ple::trace::init();
    }
    loop {
        if let Some(why) = w.ple_failure() {
            w.reader_failed(why);
        }
        let host_idle = w.waiting.is_empty() && w.pf.is_empty() && w.lanes.iter().all(Option::is_none) && w.pending.iter().all(Option::is_none) && w.prompt_pending.iter().all(Option::is_none);
        let mut msgs = Vec::new();
        if host_idle && !w.mr.as_ref().is_some_and(|m| m.busy()) {
            match w.inbox.recv() {
                Ok(m) => msgs.push(m),
                Err(_) => return w.shutdown(),
            }
            // Batch admission: requests of a burst reach the channel a few ms apart;
            // wait for them so that they share the first pass.
            if w.packing() {
                let until = std::time::Instant::now() + w.cfg.admit_window;
                while let Ok(m) = w.inbox.recv_timeout(until.saturating_duration_since(std::time::Instant::now())) {
                    msgs.push(m);
                }
            }
        }
        // Rounds in flight: no waiting here. The round driver needs prompt polls (the
        // next round's PLE rows go to the reader when a round publishes, a draft
        // token's rows as soon as it is sampled), so the loop spins like multi_check.
        loop {
            match w.inbox.try_recv() {
                Ok(m) => msgs.push(m),
                Err(std_mpsc::TryRecvError::Empty) => break,
                Err(std_mpsc::TryRecvError::Disconnected) => return w.shutdown(),
            }
        }
        for m in msgs {
            match m {
                Msg::Submit(id, req, tx, cached, ticket) => w.waiting.push_back(Req::new(id, *req, tx, cached, ticket)),
                Msg::Cancel(id) => w.cancel(id)?,
            }
        }
        w.fail_if_reader_failed();
        w.drop_closed()?;
        w.expire_waiting();
        w.poll_inserts()?;
        // A PLE reader failure surfaces as an error from any of these (a refused submission) or, with nothing
        // submitted, through its failure cell: either way the worker fails every request and exits the process.
        // DGX_PLE_TRACE: the three calls' times, as a [loop-t] line when together they reach LOOP_MIN_MS.
        let lt0 = loop_trace.then(std::time::Instant::now);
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
        counts.waiting.store(w.waiting.len(), Ordering::Relaxed);
        if let Some(mr) = &w.mr
            && mr.driver.next_round != w.counted_round
        {
            w.counted_round = mr.driver.next_round;
            // The aggregate over both methods (MTP and copy), each from the same (lane, round)
            // accounting: a run is a (lane, round) that verified at least one draft token.
            // accepted_per_pos is the aggregate by position, through max(MTP depth, widest proposal seen),
            // so its sum equals accepted_tokens.
            let d = &mr.driver;
            let agg = d.tally.aggregate();
            let c = dgx_server::engine::SpecCounters {
                drafts: agg.runs,
                draft_tokens: agg.proposed,
                accepted_tokens: agg.accepted,
                accepted_per_pos: d.tally.aggregate_per_pos(w.cfg.spec.map_or(0, |s| s.max_depth as usize).max(d.tally.widest)),
            };
            *counts.spec.lock().unwrap() = Some(c);
        }
    }
}

impl Worker {
    /// Why the PLE reader is not serving: its failure cell (a failed read, a panic, a stall the supervisor flagged),
    /// or the round driver's record of a submission the reader refused. None while it serves.
    fn ple_failure(&self) -> Option<String> {
        self.eng.ple.failed().or_else(|| self.mr.as_ref().and_then(|m| m.driver.reader_error.clone()))
    }

    /// Sends `msg` as an error to every waiting, prefilling and running request.
    fn fail_everything(&mut self, msg: &str) {
        fail_unread(&self.inbox, msg);
        for r in std::mem::take(&mut self.waiting) {
            r.fail(msg.to_string());
        }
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
        eprintln!("dgx-engine: {msg}; exit code {}", crate::ple_watch::EXIT_PLE_FAILED);
        self.fail_everything(&msg);
        // The flush wait: the server sends the error events meanwhile. A request that reached the channel just
        // before the submit check saw the failure gets its error event here too.
        let until = std::time::Instant::now() + crate::ple_watch::FLUSH;
        while std::time::Instant::now() < until {
            fail_unread(&self.inbox, &msg);
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        std::process::exit(crate::ple_watch::EXIT_PLE_FAILED)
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

    /// Requests whose handle was dropped without a cancel.
    fn drop_closed(&mut self) -> anyhow::Result<()> {
        let mut ids: Vec<RequestId> = self.waiting.iter().filter(|r| r.tx.is_closed()).map(|r| r.id).collect();
        ids.extend(self.pf.iter().filter(|p| !p.cancelled && p.req.tx.is_closed()).map(|p| p.req.id));
        ids.extend(
            self.lanes.iter().flatten().filter(|r| r.req.tx.is_closed() && !matches!(r.kind, Kind::Round { stopping: Some(_) })).map(|r| r.req.id),
        );
        for id in ids {
            self.cancel(id)?;
        }
        Ok(())
    }

    /// Ends the waiting requests past the queue timeout with
    /// [`EngineEvent::Unavailable`]. Requests wait in submission order, so the
    /// oldest is first; without a timeout this reads no clock.
    fn expire_waiting(&mut self) {
        while self.waiting.front().is_some_and(|r| r.ticket.as_ref().is_some_and(WaitTicket::expired)) {
            let mut r = self.waiting.pop_front().unwrap();
            dbg_line!("req {} timed out waiting", r.id);
            // Out of the count before the client hears of it.
            let msg = r.ticket.take().unwrap().timeout_message();
            let _ = r.tx.send(EngineEvent::Unavailable(msg));
        }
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
            let pages = self.sched.page_rows[lane].clone();
            match self.eng.cached_state_finite(&pages, None) {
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

    fn admit(&mut self) -> anyhow::Result<()> {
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
        let max_ctx = self.eng.options().max_ctx;
        // The API's limit: a prompt past it would fail admission or stop early.
        let usable = crate::usable_context(max_ctx, self.eng.options().seq_rows);
        // A packed pass's rows: within the pass buffers (prefill_reserve).
        let budget = self.cfg.pass_rows.min(max_ctx);
        let mut rows = 0;
        while let Some(req) = self.waiting.front() {
            // A 1-token prompt prefills nothing: end = from = 0 below, so it starts like a prompt
            // restored to its end, its token at position 0 (RC47 item 3; round.cu round_lanes).
            if req.prompt.is_empty() || req.prompt.len() >= usable {
                let req = self.waiting.pop_front().unwrap();
                req.fail(format!("prompt of {} tokens: the engine takes 1 to {} tokens", req.prompt.len(), usable - 1));
                continue;
            }
            // A further prompt joins only if all of it fits in the pass (a prefix hit
            // only shortens it), so that its pass ends where a solo prefill's would.
            if !self.pf.is_empty() && rows + req.prompt.len() - 1 > budget {
                self.note_skip("pass fit", rows);
                break;
            }
            // Worst-case pages (prompt + max_tokens): an admitted request never runs the
            // pool dry mid-decode (TQ64-K1B: lanes ended short with finish_reason length);
            // one that does not fit waits (NoPages) below.
            // A follow-up of a turn whose insert check is still running waits for it (poll_inserts, next loop).
            if waits_for_pending(&req.prompt, &self.pending) {
                dbg_line!("admit req {}: waits for a pending insert check", req.id);
                self.note_skip("pending insert", rows);
                break;
            }
            // A pending lane holds pages that its check's answer frees or caches: the engine is not idle.
            let busy = self.lanes.iter().any(Option::is_some) || !self.pf.is_empty() || self.pending.iter().any(Option::is_some) || self.release_deferred.iter().any(Option::is_some);
            let mut admitted = self.sched.admit_reserving(req.id, &req.prompt, req.params.max_tokens as usize);
            // A cached-completion hit needs one page more than a cold admission (its tail page is pinned while a
            // fresh page takes the copy): on an idle engine nothing will free a page, so retry cold once.
            if retry_cold(busy, matches!(admitted, Err(AdmitError::NoPages))) {
                dbg_line!("admit req {}: no pages with the prefix cache, retrying cold", req.id);
                admitted = self.sched.admit_reserving_cold(req.id, &req.prompt, req.params.max_tokens as usize);
            }
            let adm = match admitted {
                Ok(a) => a,
                Err(AdmitError::NoLane) => {
                    self.note_skip("no lane", rows);
                    break;
                }
                Err(AdmitError::NoPages) if busy => {
                    if kv_trace() {
                        if self.kv_nopages == 0 {
                            let (id, n) = (req.id, req.prompt.len());
                            self.kv_line(format_args!("nopages req {id} prompt {n} tokens"));
                        }
                        self.kv_nopages += 1;
                    }
                    self.note_skip("no pages", rows);
                    break;
                }
                Err(e) => {
                    let req = self.waiting.pop_front().unwrap();
                    req.fail(format!("cannot admit a prompt of {} tokens: {e:?}", req.prompt.len()));
                    continue;
                }
            };
            let mut req = self.waiting.pop_front().unwrap();
            // Admitted: the request leaves the wait queue's count.
            req.ticket = None;
            let lane = adm.lane;
            dbg_line!("admit req {} lane {lane}: {} tokens, restored {}, {} snapshot slots, in flight {}", req.id, req.prompt.len(), adm.restored, adm.snapshots.len(), self.mr.as_ref().map_or(0, MultiRound::in_flight));
            // The page-swap count on its own line: the admit line's format ends in 'in flight N' (log parsers anchor on it).
            dbg_line!("prefix cache: page swaps {} (req {})", self.sched.cache.page_swaps(), req.id);
            if kv_trace() {
                let (id, n, k) = (req.id, req.prompt.len(), self.kv_nopages);
                self.kv_line(format_args!("admit req {id} lane {lane} prompt {n} tokens restored {} after {k} nopages", adm.restored));
                self.kv_nopages = 0;
            }
            let eng = &mut self.eng;
            eng.lane = lane;
            eng.reset()?;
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
            // A lane started above (restored to its end) left the prefill mode.
            if let Some(mr) = &self.mr {
                mr.prefill_guard(&mut self.eng, true);
            }
            // A new prompt starts with no layer credit: credit banked by earlier
            // rounds (or left by a finished or cancelled prompt) must not decide this
            // prompt's schedule (rc46: whole-pass stalls after a decode-heavy history,
            // interleaved passes on a cold engine).
            self.layer_credit = 0;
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
    fn start_lane(&mut self, p: Prefilling) -> anyhow::Result<()> {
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
                let first = if constrained { first_mask(publish_mask(mr, lane, &mut req)) } else { FirstMask::Published };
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
    fn prefill(&mut self) -> anyhow::Result<()> {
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
        }
        let lane = p.lane;
        loop {
            // A pass yields only after enqueuing its PLE layer: its PLE round is at the
            // reader's head, and a round enqueued ahead of that layer would wait for
            // the next version forever. With `prefill_first` it never yields: the
            // prompt's passes run to the end while the lanes' queued rounds wait (the
            // poll below still serves their PLE rows, so the launch queue drains).
            if busy && !self.cfg.prefill_first && self.layer_credit == 0 && self.eng.prefill_can_interleave() {
                return Ok(());
            }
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
            let pass_rows: usize = self.pf.iter().map(|p| p.pass_rows).sum();
            let more = self.eng.prefill_layer()?;
            self.layer_credit = self.layer_credit.saturating_sub(pass_rows);
            if !more {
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
                            return self.reset_worker(bits);
                        }
                        self.deliver(ev);
                    }
                    // The new pass's PLE round is now at the reader's head: keep
                    // going until its PLE layer is enqueued (the check above), or a
                    // round pumped in between waits for its PLE rows forever.
                    self.begin_pass()?;
                    continue;
                }
                return self.finish_prefill();
            }
            self.eng.lane = 0;
        }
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
                let _ = self.lanes[lane].as_ref().unwrap().req.tx.send(EngineEvent::Error(format!("grammar: {e:#}")));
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

    /// The pool could not grow an admitted lane. Admission reserves every request's worst
    /// case (Scheduler::admit_reserving), so this is an engine fault: the request fails
    /// loudly and is not cached. It never ends as if it had reached its length (TQ64-K1B,
    /// 32K c64: 51 of 192 requests ended short with finish_reason length and no error).
    fn page_error(&mut self, lane: usize) {
        if let Some(r) = self.lanes[lane].as_ref() {
            let _ = r.req.tx.send(EngineEvent::Error(format!("KV pages exhausted at {} tokens (lane {lane})", r.pos + 1)));
        }
        self.stop_lane(lane, false, FinishReason::Cancelled);
    }

    /// A device error with no lane to blame (`bits`, [`check_rounds`]): the rounds' output cannot be trusted,
    /// and neither can the lanes' device state. Fails every request that holds a lane or an open pass with one
    /// clear error, quiesces the rounds, re-zeroes the device's error words, frees every lane, clears the prefix
    /// cache (whose entries were written by rounds that may have been wrong) and goes on serving. Requests still
    /// waiting for a lane have touched no device state, and stay queued. /health says degraded afterwards.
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
            .collect();
        eprintln!("dgx-engine: {reason}; failing requests {hit:?} and resetting the worker");
        fail_running(&self.lanes, &msg);
        for p in self.pf.iter().filter(|p| !p.cancelled) {
            p.req.fail(msg.clone());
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
            let mut last = 0;
            for lane in 0..self.lanes.len() {
                if let Some(r) = self.lanes[lane].as_mut()
                    && matches!(r.kind, Kind::Round { stopping: None })
                {
                    let seq = mr.stop(lane);
                    last = last.max(seq);
                    r.kind = Kind::Round { stopping: Some((seq, false)) };
                }
            }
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
        self.first_round_until = None;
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
        mr.pump_max(&mut self.eng, rounds_to_queue(decoding, !self.pf.is_empty(), admitting, due))?;
        Ok(())
    }

    /// Hands out the tokens of finished rounds and frees lanes whose STOP applied.
    fn deliver(&mut self, ev: LaneEvents) {
        self.fail_if_reader_failed();
        // Lanes the device flagged fail alone: their request gets the error and the lane stops, so the
        // token loop below skips it; every other lane's tokens go out as usual. The device's words are then
        // cleared, and the host's copy of the global bit the same error raised.
        let clean = ev.error == 0 && ev.lane_error.is_empty();
        if !ev.lane_error.is_empty() {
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
                    let _ = r.req.tx.send(EngineEvent::Error(format!("grammar: {e:#}")));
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
                    match publish_mask(mr, lane, &mut r.req) {
                        Ok(true) => {}
                        Ok(false) => self.stop_lane(lane, true, FinishReason::GrammarDone),
                        Err(e) => {
                            let _ = r.req.tx.send(EngineEvent::Error(format!("grammar: {e:#}")));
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
            let pages = self.sched.page_rows[lane].clone();
            let slot = self.lanes.len() + lane;
            if self.eng.cached_state_check_start(slot, &pages, Some(snap as usize))? {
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
        // Fed: the prompt and every generated token but the last.
        let fed = (len as usize).checked_sub(prompt.len());
        if fed != out.len().checked_sub(1) {
            dbg_line!("turn cache: lane {lane}: device length {len}, host {} + {}; not cached", prompt.len(), out.len());
            return Ok(false);
        }
        // Without DGX_PROMPT_SNAP a finished turn takes any slot (a free one, or one evicted from the
        // cache). With it, the lane's own shallowest prefill slot comes before eviction, else the
        // only cached snapshot of a 32K+ prompt, its prompt end, would be evicted to cache the turn. That also
        // caches turns of prompts that fill the pool, within the opt-in only.
        let slot = if self.prompt_snap { self.sched.alloc_snapshot_for(lane) } else { self.sched.alloc_snapshot() };
        let Some(snap) = slot else { return Ok(false) };
        if let Err(e) = self.eng.fold_lane(lane, replay).and_then(|()| self.eng.save_snapshot(lane, snap as usize)) {
            self.sched.snaps.release(snap);
            return Err(e.into());
        }
        let committed: Vec<u32> = prompt.iter().chain(&out[..out.len() - 1]).copied().collect();
        // The "turn cache: lane N: cached ..." line prints when the cache takes it (commit_insert), after the check.
        self.insert_lane(lane, r.req.id, committed, prompt.len(), Some((snap, replay)));
        Ok(true)
    }

    /// A lane whose STOP applied and whose turn is not cached as a completion: `finished` caches its prompt (after the
    /// insert check), else it is released with nothing cached.
    fn finish_lane(&mut self, lane: usize, r: &Running, finished: bool) {
        if finished {
            self.insert_lane(lane, r.req.id, r.req.prompt.clone(), r.req.prompt.len(), None);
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
        let pages = self.sched.page_rows[lane].clone();
        #[cfg(feature = "debug-poison")]
        if self.debug.poison_insert_lane == Some(lane)
            && let Some(&last) = pages.last()
        {
            // The lane's own tail page (a restored prefix's pages may be shared with cached entries).
            self.debug.poison_insert_lane = None;
            eprintln!("debug-poison: poisoning page {last} of finished lane {lane} (request {id}) before its insert check");
            match self.eng.debug_fill_page(last, 0xff) {
                Ok(()) => self.debug.poisoned = Some((lane, last)),
                Err(e) => eprintln!("debug-poison: {e:#}"),
            }
        }
        match self.eng.cached_state_check_start(lane, &pages, snap.map(|s| s as usize)) {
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
            r.req.fail(msg);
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

/// Whether a decoding lane with `len` known tokens stops for the context (FinishReason::Length): at
/// the usable context. Its rounds in flight then write at most `2 * seq_rows` positions past `len`,
/// within the [`crate::context_margin`] below `max_ctx`.
fn at_context_end(len: usize, usable: usize) -> bool {
    len >= usable
}

/// Writes the lane's next-token mask from its grammar and publishes it for the
/// round after next; false if the grammar allows nothing.
fn publish_mask(mr: &mut MultiRound, lane: usize, req: &mut Req) -> anyhow::Result<bool> {
    let g = req.grammar.as_mut().unwrap();
    let mask = g.mask()?;
    let words = mask.as_slice();
    if words.iter().all(|&w| w == 0) {
        return Ok(false);
    }
    let slot = mr.mask_slot(lane);
    let n = words.len().min(slot.len());
    slot[..n].copy_from_slice(&words[..n]);
    slot[n..].fill(0);
    mr.publish_mask(lane, req.emitted);
    Ok(true)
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
            Rig {
                sched: Scheduler::with_lanes(Config { pages: PAGES, pages_per_lane: 260, snapshots: SNAPS }, 4),
                mb: Box::default(),
                lanes: (0..4).map(|_| None).collect(),
                rx: (0..4).map(|_| None).collect(),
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
            let a = self.sched.admit_reserving(id, &prompt, 64).expect("admitted");
            self.sched.start(&mut self.mb, a.lane, LaneParams::default());
            let (tx, rx) = mpsc::unbounded_channel();
            self.rx[a.lane] = Some(rx);
            let req = Req::new(id, GenerateRequest { prompt, params: SamplingParams::default(), grammar: None }, tx, Arc::new(AtomicUsize::new(0)), self.queue.enter().unwrap());
            let kind = if round { Kind::Round { stopping: None } } else { Kind::Step { last: 1 } };
            self.lanes[a.lane] = Some(Running { req, pos: 300, kind, dstop: true });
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
        let at = SRC.find("    fn reader_failed(").unwrap();
        let body = &SRC[at..at + SRC[at..].find("\n    }\n").unwrap()];
        assert!(body.contains("fail_unread(&self.inbox, &msg)"), "the flush wait must keep failing new arrivals: {body}");
    }

    #[test]
    fn the_loop_checks_the_reader_every_pass() {
        let a = SRC.find("        w.fail_if_reader_failed();\n        w.drop_closed()?;").is_some();
        assert!(a, "the worker loop must run fail_if_reader_failed before drop_closed every pass");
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
            let req = GenerateRequest { prompt: vec![1, 2, 3], params: SamplingParams::default(), grammar: None };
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
