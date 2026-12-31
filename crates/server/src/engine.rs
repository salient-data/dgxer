//! The boundary between the HTTP server and whatever generates tokens.
//!
//! The server submits token ids with sampling parameters and an optional
//! grammar, receives token ids (with logprobs if asked) on a channel, and
//! cancels by dropping the handle or calling [`Engine::cancel`]. Stop strings
//! are the server's job (they need text); `max_tokens`, stop token ids and
//! grammar masks are the engine's. `min_tokens` reaches the engine as a
//! grammar mask the server builds (see [`SamplingParams::min_tokens`]).
//!
//! An engine bounds the requests that wait for admission ([`WaitQueue`],
//! [`QueueLimits`]): over the bound, [`Engine::submit`] fails with [`Overloaded`] (the
//! routes answer 429), and a request that waits past the queue timeout ends
//! with [`EngineEvent::Unavailable`] (503 before the response has started).

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use tokio::sync::mpsc;

use crate::grammar::GrammarMatcher;
use crate::pictures::{PictureIndex, PictureInput};

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub seed: Option<u64>,
    pub max_tokens: u32,
    /// Generation stops after emitting one of these (it is included in the
    /// stream, as the EOS id is included in `token_ids`).
    pub stop_token_ids: Vec<u32>,
    pub ignore_eos: bool,
    /// Top-k logprobs per generated token; `None` for no logprobs.
    pub logprobs: Option<u32>,
    /// Min-p filter: keeps tokens whose probability (after temperature) is at
    /// least `min_p` times the most likely one's; 0 is off.
    pub min_p: f32,
    /// The completion's minimum length. The server enforces it, so an engine
    /// need not read it: until that many tokens are out, the request's grammar
    /// mask bans its stop token ids ([`crate::grammar::GrammarMatcher::ban_until`];
    /// not with `ignore_eos`, whose stop tokens end nothing) and stop strings
    /// are not matched. 0 is off.
    pub min_tokens: u32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 1.0,
            top_k: -1,
            seed: None,
            max_tokens: 16,
            stop_token_ids: Vec::new(),
            ignore_eos: false,
            logprobs: None,
            min_p: 0.0,
            min_tokens: 0,
        }
    }
}

pub struct GenerateRequest {
    pub prompt: Vec<u32>,
    pub params: SamplingParams,
    /// Token masks to apply at every step; the engine calls
    /// `compute_mask` before sampling and `consume` after.
    pub grammar: Option<GrammarMatcher>,
    /// The prompt's pictures, in prompt order. Not empty only for an engine with [`Engine::pictures`].
    pub pictures: Vec<PictureInput>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TokenLogprobs {
    pub logprob: f32,
    /// (token id, logprob), best first.
    pub top: Vec<(u32, f32)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// A stop token id was generated.
    Stop,
    /// `max_tokens` reached.
    Length,
    /// The grammar accepted and allows nothing more.
    GrammarDone,
    /// Cancelled by the server.
    Cancelled,
}

#[derive(Debug, Clone, PartialEq)]
pub enum EngineEvent {
    Token { id: u32, logprobs: Option<TokenLogprobs> },
    Finished(FinishReason),
    Error(String),
    /// The request's grammar compiled but could not be applied while generating (it passed a parser limit). The same
    /// request fails again, so the routes answer 400 when no response has started.
    Grammar(String),
    /// The engine dropped the request before running it: it waited longer than
    /// the queue timeout ([`QueueLimits::timeout`]). The client may retry; the
    /// routes answer 503 when no response has started.
    Unavailable(String),
}

pub type RequestId = u64;

/// What the client of a streaming request has been sent, for an engine that lets a prompt wait until the others can read on.
/// The route writes it and the engine reads it, without a lock. A request that does not stream leaves it as it is.
#[cfg(dgx_muse)]
#[derive(Debug, Default)]
pub struct Shown {
    streams: std::sync::atomic::AtomicBool,
    /// Text has gone out since the last [`Self::handled`].
    fresh: std::sync::atomic::AtomicBool,
    seen: std::sync::atomic::AtomicU32,
    handled: std::sync::atomic::AtomicU32,
}

#[cfg(dgx_muse)]
impl Shown {
    /// The client reads the answer while it is written.
    pub fn streams(&self) {
        self.streams.store(true, Ordering::Release);
    }

    /// An event with text of the answer, or with a tool call, has been sent: not a header, a role or a ping.
    pub fn text(&self) {
        self.fresh.store(true, Ordering::Relaxed);
    }

    /// The answer's first `n` tokens are handled: what they show has been sent.
    pub fn handled(&self, n: u32) {
        if self.fresh.swap(false, Ordering::Relaxed) {
            self.seen.store(n, Ordering::Relaxed);
        }
        self.handled.store(n, Ordering::Release);
    }

    /// The tokens handled, and the count at the last text (0: none yet). None: the request does not stream.
    pub fn look(&self) -> Option<(u32, u32)> {
        let handled = self.handled.load(Ordering::Acquire);
        self.streams.load(Ordering::Acquire).then(|| (handled, self.seen.load(Ordering::Relaxed)))
    }
}

/// One running generation. Dropping it cancels the request.
pub struct RequestHandle {
    pub id: RequestId,
    pub events: mpsc::UnboundedReceiver<EngineEvent>,
    engine: Arc<dyn Engine>,
    done: bool,
    /// Prompt tokens the engine's prefix cache served (see [`Self::with_cached_tokens`]).
    cached: Option<Arc<AtomicUsize>>,
    /// The prompt's length in tokens (see [`Self::with_prompt_tokens`]).
    prompt: usize,
    /// See [`Shown`]. An engine that does not read it has its own one here.
    #[cfg(dgx_muse)]
    shown: Arc<Shown>,
}

impl RequestHandle {
    pub fn new(id: RequestId, events: mpsc::UnboundedReceiver<EngineEvent>, engine: Arc<dyn Engine>) -> Self {
        Self {
            id,
            events,
            engine,
            done: false,
            cached: None,
            prompt: 0,
            #[cfg(dgx_muse)]
            shown: Arc::default(),
        }
    }

    /// Attaches the cell that the engine reads.
    #[cfg(dgx_muse)]
    pub fn with_shown(mut self, cell: Arc<Shown>) -> Self {
        self.shown = cell;
        self
    }

    #[cfg(dgx_muse)]
    pub fn shown(&self) -> Arc<Shown> {
        self.shown.clone()
    }

    /// Attaches the cell in which the engine stores, when it admits the
    /// request, how many prompt tokens its prefix cache served (they were not
    /// prefilled). The engine stores it before it sends the first event, so it
    /// is final once an event has arrived. Without a cell the count is 0.
    pub fn with_cached_tokens(mut self, cell: Arc<AtomicUsize>) -> Self {
        self.cached = Some(cell);
        self
    }

    /// Notes the prompt's length, for the counter beside [`Self::cached_tokens`].
    pub fn with_prompt_tokens(mut self, n: usize) -> Self {
        self.prompt = n;
        self
    }

    pub fn prompt_tokens(&self) -> usize {
        self.prompt
    }

    /// Prompt tokens served from the prefix cache (the usage objects'
    /// `cached_tokens` and `cache_read_input_tokens`).
    pub fn cached_tokens(&self) -> usize {
        self.cached.as_ref().map_or(0, |c| c.load(Ordering::Acquire))
    }

    pub async fn next(&mut self) -> Option<EngineEvent> {
        let e = self.events.recv().await;
        if matches!(e, None | Some(EngineEvent::Finished(_) | EngineEvent::Error(_) | EngineEvent::Grammar(_) | EngineEvent::Unavailable(_))) {
            self.done = true;
        }
        e
    }

    pub fn cancel(&mut self) {
        if !self.done {
            self.engine.cancel(self.id);
            self.done = true;
        }
    }

    /// Ends the generation because the answer is complete, e.g. at a stop string: [`Engine::finish`].
    pub fn finish(&mut self) {
        if !self.done {
            self.engine.finish(self.id);
            self.done = true;
        }
    }
}

impl Drop for RequestHandle {
    fn drop(&mut self) {
        self.cancel();
    }
}

/// Cumulative speculative-decoding counts, exported under the Prometheus names
/// `vllm:spec_decode_*`, which existing dashboards and scrapers already read.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SpecCounters {
    /// Draft runs: one per sequence and round that proposed at least one token.
    pub drafts: u64,
    /// Draft tokens proposed.
    pub draft_tokens: u64,
    /// Draft tokens accepted.
    pub accepted_tokens: u64,
    /// Per draft position (0 first): drafts accepted at that position.
    pub accepted_per_pos: Vec<u64>,
}

/// Errors the engine contained instead of stopping, exported on `/metrics` as
/// `dgx_worker_resets_total` and `dgx_lane_errors_total{kind=...}`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RobustCounters {
    /// Times the worker reset itself after a device error it could not attribute to a lane.
    pub worker_resets: u64,
    /// Requests stopped for a non-finite value in their output.
    pub lane_errors_nonfinite: u64,
    /// Requests stopped for a catch-up overflow in their lane. Reserved: a catch-up overflow cannot happen, and the
    /// device has no per-lane word for one, so this stays 0.
    pub lane_errors_catchup: u64,
    /// Finished turns the prefix cache did not take because the insert check found a non-finite value.
    pub nonfinite_cache_rejects: u64,
    /// Prompt-end snapshots not cached because the insert check found a non-finite value.
    pub prompt_snap_rejected: u64,
    /// Prompt-end snapshots not cached because the lane's check slot was busy (unreachable by design).
    pub prompt_snap_check_busy: u64,
}

/// The limits of an engine's waiting queue: the requests submitted and not yet
/// admitted to a lane.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QueueLimits {
    /// Most requests waiting at once (`DGX_MAX_WAITING`, default 256); a further
    /// submit fails with [`Overloaded`].
    pub max_waiting: usize,
    /// Longest wait for admission (`DGX_QUEUE_TIMEOUT_S`, default none); a request
    /// still waiting then ends with [`EngineEvent::Unavailable`].
    pub timeout: Option<Duration>,
}

impl Default for QueueLimits {
    /// 256 waiting requests is far above any client's useful backlog for one
    /// model on six to eight lanes, and bounds the memory of a flood of
    /// submissions. No timeout by default: a waiting request whose
    /// client is still connected is served eventually (a disconnected client's
    /// request is dropped either way).
    fn default() -> Self {
        Self { max_waiting: 256, timeout: None }
    }
}

impl QueueLimits {
    /// The defaults, overridden by `DGX_MAX_WAITING` (a count of at least 1) and
    /// `DGX_QUEUE_TIMEOUT_S` (seconds; 0 is no timeout).
    pub fn from_env() -> anyhow::Result<Self> {
        let mut q = Self::default();
        if let Ok(v) = std::env::var("DGX_MAX_WAITING") {
            q.max_waiting = v.trim().parse().map_err(|e| anyhow::anyhow!("DGX_MAX_WAITING={v}: {e}"))?;
            anyhow::ensure!(q.max_waiting >= 1, "DGX_MAX_WAITING must be at least 1");
        }
        if let Ok(v) = std::env::var("DGX_QUEUE_TIMEOUT_S") {
            let s: f64 = v.trim().parse().map_err(|e| anyhow::anyhow!("DGX_QUEUE_TIMEOUT_S={v}: {e}"))?;
            anyhow::ensure!(s.is_finite() && s >= 0.0, "DGX_QUEUE_TIMEOUT_S must be a number of seconds, 0 for none");
            q.timeout = (s > 0.0).then(|| Duration::from_secs_f64(s));
        }
        Ok(q)
    }
}

/// [`Engine::submit`]'s error when the waiting queue is full. The routes answer
/// it with 429 and a `Retry-After` header.
#[derive(Debug, Clone, PartialEq)]
pub struct Overloaded {
    pub max_waiting: usize,
}

impl std::fmt::Display for Overloaded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the server is overloaded: {} requests are already waiting; retry later", self.max_waiting)
    }
}

impl std::error::Error for Overloaded {}

/// Counts an engine's waiting requests against [`QueueLimits`]. Every request
/// takes a [`WaitTicket`] at submit, before it is sent to the engine, and holds
/// it until it leaves the waiting state: dropping the ticket (at admission, or
/// with the request when it is cancelled, dropped or timed out) leaves the count.
#[derive(Debug)]
pub struct WaitQueue {
    waiting: Arc<AtomicUsize>,
    pub limits: QueueLimits,
}

impl WaitQueue {
    pub fn new(limits: QueueLimits) -> Self {
        Self { waiting: Arc::new(AtomicUsize::new(0)), limits }
    }

    /// A place in the queue, or [`Overloaded`] when `max_waiting` requests hold one.
    pub fn enter(&self) -> Result<WaitTicket, Overloaded> {
        let max = self.limits.max_waiting;
        self.waiting.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| (n < max).then_some(n + 1)).map_err(|_| Overloaded { max_waiting: max })?;
        let timeout = self.limits.timeout;
        Ok(WaitTicket { waiting: self.waiting.clone(), timeout, deadline: timeout.map(|t| Instant::now() + t) })
    }

    /// Requests holding a ticket.
    pub fn len(&self) -> usize {
        self.waiting.load(Ordering::Acquire)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// One request's place in a [`WaitQueue`]; dropping it leaves the queue.
#[derive(Debug)]
pub struct WaitTicket {
    waiting: Arc<AtomicUsize>,
    timeout: Option<Duration>,
    /// When the request has waited past the queue timeout (None: no timeout).
    pub deadline: Option<Instant>,
}

impl WaitTicket {
    /// Whether the request has waited past the queue timeout.
    pub fn expired(&self) -> bool {
        self.deadline.is_some_and(|d| Instant::now() >= d)
    }

    /// The [`EngineEvent::Unavailable`] message of a request that timed out.
    pub fn timeout_message(&self) -> String {
        let s = self.timeout.map_or(0.0, |t| t.as_secs_f64());
        format!("the request waited more than {s} s for admission (queue timeout); retry later")
    }
}

impl Drop for WaitTicket {
    fn drop(&mut self) {
        self.waiting.fetch_sub(1, Ordering::AcqRel);
    }
}

pub trait Engine: Send + Sync + 'static {
    /// Starts a generation. Events arrive on the returned handle. An engine with
    /// a [`WaitQueue`] fails with [`Overloaded`] (as the `anyhow` error's root)
    /// when it is full.
    fn submit(self: Arc<Self>, req: GenerateRequest) -> anyhow::Result<RequestHandle>;
    /// Stops a generation and frees its slot; idempotent.
    fn cancel(&self, id: RequestId);
    /// Stops a generation whose answer is complete: as [`cancel`](Self::cancel), but an engine with a prefix cache may
    /// keep what the request computed for the next turn.
    fn finish(&self, id: RequestId) {
        self.cancel(id);
    }
    /// Requests currently generating (the `vllm:num_requests_running` gauge).
    fn running(&self) -> usize;
    /// Requests admitted but not yet generating.
    fn waiting(&self) -> usize {
        0
    }
    /// Short engine description for /v1/models and logs.
    fn describe(&self) -> String;
    /// Speculative-decoding counters, if the engine speculates.
    fn spec_counters(&self) -> Option<SpecCounters> {
        None
    }
    /// Whether the engine can serve requests now: for the GPU engine, its
    /// worker thread runs and has finished warming up. `/health` answers 503
    /// while it is false.
    fn healthy(&self) -> bool {
        true
    }
    /// Why the engine is degraded while it still serves: after a worker reset, until enough
    /// rounds finish clean. `/health` stays 200 and says `degraded: worker reset at <time>,
    /// <reason>`. None: not degraded.
    fn degraded(&self) -> Option<String> {
        None
    }
    /// The GPU kernels the engine loaded, e.g. `qwen4 up to 262144 tokens`: `/health` names them in its
    /// `x-dgxer-kernels` header. None: no GPU kernels.
    fn kernels(&self) -> Option<String> {
        None
    }
    /// Counters of the errors the engine contained (`/metrics`).
    fn robust_counters(&self) -> RobustCounters {
        RobustCounters::default()
    }
    /// The request at the queue's front that waits for KV pages (admission deferred it: the running lanes'
    /// promises leave too few pages), and for how many seconds. `/health` says so, and `/metrics` has the wait.
    fn kv_wait(&self) -> Option<(RequestId, u64)> {
        None
    }
    /// How the KV page pool is used (`/metrics`). None: the engine has no such pool, or has not started.
    fn kv_pool(&self) -> Option<KvPool> {
        None
    }
    /// The pictures whose rows the engine has. None: the engine takes no pictures (it has no vision tower).
    fn pictures(&self) -> Option<Arc<PictureIndex>> {
        None
    }
}

/// The KV page pool in pages of 64 tokens.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KvPool {
    /// The whole pool.
    pub total: usize,
    /// Held by nothing.
    pub free: usize,
    /// Held only by the prefix cache.
    pub evictable: usize,
    /// Reserved for the running answers and not used yet.
    pub promised: usize,
    /// What a new request can still take: free and evictable pages above every promise.
    pub unreserved: usize,
}
