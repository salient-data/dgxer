//! The GPU engine behind the server's [`Engine`] trait.
//!
//! One worker thread owns the [`dgx_engine::Engine`] and the scheduler
//! ([`dgx_sched::sched::Scheduler`]); the server talks to it through a
//! channel. The worker loops over rounds:
//!
//! 1. takes new requests and cancellations; a cancelled request's lane, pages
//!    and slots are free before the next round runs;
//! 2. admits the first waiting request when no prefill pass is open: a free
//!    lane, its KV pages (reusing a prefix-cache hit and restoring the hit's
//!    snapshot), and a layer-major prefill pass over the rest of the prompt
//!    but its last token, which writes prefix snapshots every 2,048 tokens.
//!    With [`WorkerConfig::pack_admission`], every further waiting prompt that
//!    gets a lane and fits joins the same pass (one packed pass);
//! 3. runs the open pass: to its end ([`WorkerConfig::prefill_first`]; the server's
//!    default on Qwen3.8), or interleaved, at most `prefill_rows_per_round` row-layers
//!    per round while other lanes are decoding, so their rounds keep coming (the
//!    server's default on Qwen4, 65536: worker.rs `SERVER_PREFILL_FIRST`);
//! 4. runs one decode round: one token for every running lane.
//!
//! Decoding is by the speculative multi-lane round ([`WorkerConfig::spec`]:
//! `dgx_engine::round_forward::MultiRound`, MTP drafts, device sampling), with
//! prefill layers enqueued between rounds and a lane starting through the round
//! mailbox once its passes are enqueued. Requests with a grammar run in the same
//! rounds: their lane drafts nothing and verifies one row under the grammar mask;
//! logprobs come from the round's top 64. Only an engine without `spec`
//! (`--no-spec`) decodes by [`dgx_engine::Engine::step`], one lane at a time,
//! sampled on the host from the top 64 ([`sample`]).
//!
//! A device error does not end the worker. A lane-attributed one (a
//! non-finite value in its output, a catch-up overflow) fails that lane's request
//! alone with an error event; one with no lane fails every in-flight request,
//! resets the worker and keeps serving, with `/health` degraded for a while
//! ([`robust`]). If the reset itself fails on a CUDA call the process exits with
//! [`EXIT_WORKER_RESET_FAILED`].

mod admit_gate;
pub mod config;
mod ple_watch;
pub mod robust;
pub mod sample;
mod worker;

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc as std_mpsc};

use dgx_server::engine::{Engine, GenerateRequest, RequestHandle, RequestId, WaitQueue, WaitTicket};
use tokio::sync::mpsc;

pub use ple_watch::EXIT_PLE_FAILED;
pub use robust::EXIT_WORKER_RESET_FAILED;
pub use worker::{SpecConfig, WorkerConfig};

/// Seconds admission keeps backfilling later requests that fit ahead of a front request waiting for KV
/// pages; after that nothing is admitted ahead of it. dgx-serve-cuda's startup `kv renewal` line names it.
pub const KV_BACKFILL_WINDOW_S: u64 = 60;

/// The production speculative-round settings for the checkpoint at `dir` (its
/// RoPE base): MultiRound's own rule, drafts up to 8 deep with the 0.7
/// confidence stop for every lane. A round's rows are capped by DGX_ROUND_ROWS
/// (default 64; [`dgx_spec::round::round_rows_env`]), not here.
pub fn spec_config(dir: &std::path::Path) -> anyhow::Result<SpecConfig> {
    let cfg = dgx_model::ModelConfig::from_file(&dir.join("config.json"))?;
    use dgx_engine::round_forward::{BATCH, CONF_STOP, SINGLE_DEPTH};
    Ok(SpecConfig { max_depth: SINGLE_DEPTH, stop: CONF_STOP, batch: BATCH, rope_theta: cfg.text_config.rope_parameters.rope_theta, fixed_depth: false, cum_stop: 0.0 })
}

/// The engine's [`seq_rows`](dgx_engine::Options::seq_rows) for `spec`: a lane
/// verifies up to max_depth + 1 rows (9 at the default depth 8), and with copy
/// drafts on (`DGX_COPY`, on by default) up to the widest copy window + 1
/// (32 at the default 15 widening to 31).
pub fn seq_rows(spec: Option<&SpecConfig>) -> usize {
    let copy = dgx_engine::copy_index::CopyConfig::from_env().ok().filter(|c| c.enabled).map_or(0, |c| c.max_width.min(31) as usize + 1);
    spec.map_or(dgx_kernels::QSA_ATTEND_ROWS, |s| (s.max_depth as usize + 1).max(copy).max(dgx_kernels::QSA_ATTEND_ROWS))
}

/// Context positions kept free past a request's last token. Admission reserves
/// [`round_tokens`](dgx_sched::sched::round_tokens) (default 32) past the prompt, and a decoding lane can
/// have two rounds in flight of up to `seq_rows` rows each ([`seq_rows`]: depth + 1, or the widest copy
/// window + 1 with copy drafts on). The worker stops a lane this far from `max_ctx`.
pub fn context_margin(seq_rows: usize) -> usize {
    (2 * seq_rows).max(dgx_sched::sched::round_tokens())
}

/// The usable context: `max_ctx` less [`context_margin`]. The one value behind the API's prompt and
/// max_tokens checks, /v1/models' max_model_len and its 400 text, the worker's prompt check and its
/// stop margin, so a request the API accepts is admitted and runs to its max_tokens. 262,080 at a
/// 262,144 context with copy drafts on (seq_rows 32), 262,112 with them off (seq_rows 9 at depth 8).
pub fn usable_context(max_ctx: usize, seq_rows: usize) -> usize {
    max_ctx.saturating_sub(context_margin(seq_rows))
}

/// Checks that a lane's pages hold the writes of its rounds in flight. Admission and
/// [`grow`](dgx_sched::sched::Scheduler::grow) keep `ceil((len + round_tokens) / BLOCK) + 1` pages for a lane of
/// `len` tokens, so at least `len + round_tokens + BLOCK` positions; two rounds in flight write up to
/// `2 x seq_rows` positions past `len`. dgx-serve-cuda runs this at startup, so a wider copy window or a deeper draft
/// fails there with one line instead of writing past the lane's pages.
pub fn page_reserve_covers(seq_rows: usize, round_tokens: usize) -> anyhow::Result<()> {
    let (need, have) = (2 * seq_rows, round_tokens + dgx_sched::prefix::BLOCK);
    anyhow::ensure!(
        need <= have,
        "two rounds in flight write up to {need} positions past a lane's length (2 x seq_rows {seq_rows}), but its pages hold {have} (DGX_ROUND_TOKENS {round_tokens} + one {}-token page): raise DGX_ROUND_TOKENS to at least {}, or lower the draft depth or the copy window",
        dgx_sched::prefix::BLOCK,
        need.saturating_sub(dgx_sched::prefix::BLOCK)
    );
    Ok(())
}

/// The deterministic test mode: every lane drafts `depth` deep, no confidence
/// stop, so greedy output does not depend on which lanes run together (a k-row
/// verify is not bit-identical to k one-row verifies).
pub fn spec_config_fixed(dir: &std::path::Path, depth: u32) -> anyhow::Result<SpecConfig> {
    Ok(SpecConfig { max_depth: depth, stop: 0.0, fixed_depth: true, ..spec_config(dir)? })
}

pub(crate) enum Msg {
    /// A request, its event channel, the cell for its prefix-cache hit length
    /// ([`RequestHandle::with_cached_tokens`]), and its place in the wait queue,
    /// which it holds until admission.
    Submit(RequestId, Box<GenerateRequest>, mpsc::UnboundedSender<dgx_server::engine::EngineEvent>, Arc<AtomicUsize>, WaitTicket),
    Cancel(RequestId),
}

/// Gauges the worker publishes.
#[derive(Default)]
pub(crate) struct Counts {
    pub running: AtomicUsize,
    pub waiting: AtomicUsize,
    /// The worker has set up (pass buffers, round driver) and entered its loop.
    pub ready: AtomicBool,
    /// The speculative rounds' counters (None without speculation).
    pub spec: Mutex<Option<dgx_server::engine::SpecCounters>>,
    /// Contained device errors: /metrics counters and the /health degraded state.
    pub robust: robust::Robust,
    /// The PLE reader's failure cell, set once the engine is built. A recorded failure is fatal: `/health` is
    /// unhealthy, submissions are refused, and the process exits ([`ple_watch`]).
    pub ple: std::sync::OnceLock<Arc<dgx_ple::ReaderFailure>>,
    /// The front request admission has deferred for KV pages, and since when (None: no deferral).
    pub kv_wait: Mutex<Option<(RequestId, std::time::Instant)>>,
    /// The KV page pool, as of the worker's last pass (None before its first).
    pub kv_pool: Mutex<Option<dgx_server::engine::KvPool>>,
    /// The requests whose [`Msg::Cancel`] is on its way to the worker's loop: an open prompt reads this between two
    /// pieces, where the channel is not read while lanes decode.
    pub cancels: Mutex<Vec<RequestId>>,
}

impl Counts {
    /// Before the worker is sent [`Msg::Cancel`] for `id`.
    pub(crate) fn cancel_sent(&self, id: RequestId) {
        self.cancels.lock().unwrap().push(id);
    }

    /// The worker's loop has taken that message.
    pub(crate) fn cancel_taken(&self, id: RequestId) {
        self.cancels.lock().unwrap().retain(|&c| c != id);
    }

    /// The worker starts (Some) or ends (None) a deferral of the front request for KV pages.
    pub(crate) fn kv_wait_since(&self, id: Option<RequestId>) {
        *self.kv_wait.lock().unwrap() = id.map(|id| (id, std::time::Instant::now()));
    }

    /// The recorded PLE reader failure, if any.
    pub(crate) fn ple_failure(&self) -> Option<String> {
        self.ple.get().and_then(|f| f.get()).map(str::to_string)
    }
}

pub struct CudaEngine {
    /// None once dropping: the worker then sees the channel close and exits.
    tx: Mutex<Option<std_mpsc::Sender<Msg>>>,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
    next_id: AtomicU64,
    counts: Arc<Counts>,
    /// Requests submitted and not yet admitted, in the channel or the worker's
    /// queue ([`WorkerConfig::queue`]).
    queue: WaitQueue,
    desc: String,
    /// The loaded kernel module, from its record (`dgx_kernels::KernelModule::describe`).
    kernels: String,
}

impl CudaEngine {
    /// Starts the worker thread, which builds the engine with `make` (the GPU
    /// context belongs to that thread) and then serves; returns once it is loaded.
    pub fn start<F>(make: F, cfg: WorkerConfig) -> anyhow::Result<Arc<Self>>
    where
        F: FnOnce() -> anyhow::Result<dgx_engine::Engine> + Send + 'static,
    {
        let queue = WaitQueue::new(cfg.queue);
        let (tx, rx) = std_mpsc::channel();
        let (ready_tx, ready_rx) = std_mpsc::channel();
        let counts = Arc::new(Counts::default());
        let c = counts.clone();
        let worker = std::thread::Builder::new().name("dgx-engine".into()).spawn(move || {
            let eng = match make() {
                Ok(e) => e,
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            };
            let desc = format!(
                "dgx-cuda(lanes={}, max_ctx={}, snapshots={}, dense={}, kv={})",
                eng.lanes(),
                eng.options().max_ctx,
                eng.snapshots(),
                if eng.weights.manifest.dense_bf16() {
                    "bf16"
                } else if eng.weights.manifest.dense_x2() {
                    "bf16 (fp8x2)"
                } else {
                    "fp8"
                },
                if eng.options().kv_fp8 { "fp8" } else { "bf16" }
            );
            // The reader's failure cell, shared with /health and the exit watch. The watch exits the process even if
            // the worker is blocked in a CUDA call behind a stalled round (ple_watch).
            let failure = eng.ple.failure();
            let _ = c.ple.set(failure.clone());
            // After a failure the watch also releases the round table's device waits (ple_watch RELEASE_INVARIANT).
            let table = eng.ple.round_table();
            if let Err(e) = ple_watch::spawn_exit_watch(failure, ple_watch::EXIT_GRACE, move || table.release_waits(), |code| std::process::exit(code)) {
                eprintln!("dgx-engine: could not start the PLE exit watch: {e}");
            }
            let _ = ready_tx.send(Ok((desc, eng.kernels.describe())));
            if let Err(e) = worker::run(eng, rx, c.clone(), cfg) {
                if let Some(why) = c.ple_failure() {
                    // The worker stopped on an error and the reader has failed: the failure is the cause.
                    eprintln!("dgx-engine: {e:#}; the PLE reader failed: {why}; exiting with code {}", EXIT_PLE_FAILED);
                    std::process::exit(EXIT_PLE_FAILED);
                }
                if e.downcast_ref::<worker::ResetFailed>().is_some() {
                    // A CUDA call failed while the worker recovered from a device error: the context cannot be
                    // trusted, and there is no in-process re-init. A supervisor restarts the process.
                    eprintln!("dgx-engine: {e:#}; exiting with code {EXIT_WORKER_RESET_FAILED}");
                    std::process::exit(EXIT_WORKER_RESET_FAILED);
                }
                eprintln!("dgx-engine worker stopped: {e:#}");
            }
        })?;
        let (desc, kernels) = ready_rx.recv()??;
        Ok(Arc::new(Self { tx: Mutex::new(Some(tx)), worker: Mutex::new(Some(worker)), next_id: AtomicU64::new(1), counts, queue, desc, kernels }))
    }

    fn send(&self, m: Msg) -> bool {
        self.tx.lock().unwrap().as_ref().is_some_and(|tx| tx.send(m).is_ok())
    }
}

impl Drop for CudaEngine {
    /// Closes the channel and waits for the worker, so the GPU memory is free on return.
    fn drop(&mut self) {
        self.tx.lock().unwrap().take();
        if let Some(w) = self.worker.lock().unwrap().take() {
            let _ = w.join();
        }
    }
}

impl Engine for CudaEngine {
    fn submit(self: Arc<Self>, req: GenerateRequest) -> anyhow::Result<RequestHandle> {
        if let Some(why) = self.counts.ple_failure() {
            anyhow::bail!("engine failed: the PLE reader failed: {why}");
        }
        let ticket = self.queue.enter()?;
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::unbounded_channel();
        let cached = Arc::new(AtomicUsize::new(0));
        if !self.send(Msg::Submit(id, Box::new(req), tx, cached.clone(), ticket)) {
            anyhow::bail!("engine worker stopped");
        }
        let engine: Arc<dyn Engine> = self;
        Ok(RequestHandle::new(id, rx, engine).with_cached_tokens(cached))
    }

    fn cancel(&self, id: RequestId) {
        self.counts.cancel_sent(id);
        self.send(Msg::Cancel(id));
    }

    fn running(&self) -> usize {
        self.counts.running.load(Ordering::Relaxed)
    }

    fn waiting(&self) -> usize {
        self.counts.waiting.load(Ordering::Relaxed)
    }

    fn describe(&self) -> String {
        self.desc.clone()
    }

    fn spec_counters(&self) -> Option<dgx_server::engine::SpecCounters> {
        self.counts.spec.lock().unwrap().clone()
    }

    fn degraded(&self) -> Option<String> {
        match self.counts.ple_failure() {
            Some(why) => Some(format!("failed: the PLE reader failed: {why}")),
            None => self.counts.robust.degraded_text(),
        }
    }

    fn robust_counters(&self) -> dgx_server::engine::RobustCounters {
        self.counts.robust.counters()
    }

    fn kv_wait(&self) -> Option<(RequestId, u64)> {
        self.counts.kv_wait.lock().unwrap().map(|(id, t)| (id, t.elapsed().as_secs()))
    }

    fn kv_pool(&self) -> Option<dgx_server::engine::KvPool> {
        *self.counts.kv_pool.lock().unwrap()
    }

    fn kernels(&self) -> Option<String> {
        Some(self.kernels.clone())
    }

    /// The worker thread runs and has entered its round loop, and the PLE reader has not failed.
    fn healthy(&self) -> bool {
        self.counts.ready.load(Ordering::Acquire)
            && self.counts.ple_failure().is_none()
            && self.worker.lock().unwrap().as_ref().is_some_and(|w| !w.is_finished())
    }
}

/// The page reserve against the rounds in flight.
#[cfg(test)]
mod page_reserve_tests {
    use dgx_sched::lane::{LaneParams, Mailbox};
    use dgx_sched::prefix::BLOCK;
    use dgx_sched::sched::{Config, Scheduler};

    /// The widest copy window (31, the cap in [`crate::seq_rows`]) plus one row: 32 rows a round.
    const MAX_COPY_SEQ_ROWS: usize = 31 + 1;

    #[test]
    fn the_default_page_reserve_covers_two_rounds_at_the_widest_copy_window() {
        crate::page_reserve_covers(MAX_COPY_SEQ_ROWS, 32).unwrap();
        crate::page_reserve_covers(8 + 1, 32).unwrap();
    }

    #[test]
    fn the_reserve_holds_up_to_round_tokens_plus_one_page_and_fails_one_past_it() {
        for rt in [32, 64] {
            crate::page_reserve_covers((rt + BLOCK) / 2, rt).unwrap();
            let e = crate::page_reserve_covers((rt + BLOCK) / 2 + 1, rt).unwrap_err().to_string();
            assert!(!e.contains('\n'), "one line: {e}");
        }
    }

    #[test]
    fn a_copy_window_of_64_fails_at_startup_with_one_line() {
        let e = crate::page_reserve_covers(64 + 1, 32).unwrap_err().to_string();
        assert!(!e.contains('\n'), "one line: {e}");
        assert!(e.contains("2 x seq_rows 65") && e.contains("DGX_ROUND_TOKENS 32"), "{e}");
    }

    /// The scheduler itself: after admission and at every length a lane decodes to, its pages hold the worst write of
    /// two rounds in flight at the widest copy window (len + 2 x 32 - 1), up to the last token of max_tokens.
    #[test]
    fn scheduler_pages_hold_two_rounds_in_flight_at_the_widest_copy_window() {
        let rt = dgx_sched::sched::round_tokens();
        crate::page_reserve_covers(MAX_COPY_SEQ_ROWS, rt).unwrap();
        for (l, m) in [(1usize, 1usize), (63, 1), (64, 64), (1000, 23), (1983, 64), (5000, 700)] {
            let mut s = Scheduler::new(Config { pages: 600, pages_per_lane: 260, snapshots: 4 });
            let mut mb = Box::<Mailbox>::default();
            let p: Vec<u32> = (0..l as u32).map(|i| 1000 + i % 97).collect();
            let a = s.admit_reserving(1, &p, m).unwrap();
            s.start(&mut mb, a.lane, LaneParams::default());
            for len in l..=l + m {
                assert!(s.grow(a.lane, len).is_some(), "grow at {len} (prompt {l}, max_tokens {m})");
                let cap = s.page_rows[a.lane].len() * BLOCK;
                assert!(cap >= len + 2 * MAX_COPY_SEQ_ROWS, "prompt {l}, max_tokens {m}, len {len}: pages hold {cap} positions, the worst write is {}", len + 2 * MAX_COPY_SEQ_ROWS - 1);
            }
        }
    }
}
