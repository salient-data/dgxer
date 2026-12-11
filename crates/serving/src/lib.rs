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
//! 3. runs the open pass: to its end by default ([`WorkerConfig::prefill_first`]),
//!    or with `--prefill-interleave` at most `prefill_rows_per_round` row-layers
//!    per round while other lanes are decoding, so their rounds keep coming;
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

pub mod config;
pub mod sample;
mod worker;

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc as std_mpsc};

use dgx_server::engine::{Engine, GenerateRequest, RequestHandle, RequestId, WaitQueue, WaitTicket};
use tokio::sync::mpsc;

pub use worker::{SpecConfig, WorkerConfig};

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
                if eng.weights.manifest.dense_x2() { "bf16 (fp8x2)" } else { "fp8" },
                if eng.options().kv_fp8 { "fp8" } else { "bf16" }
            );
            let _ = ready_tx.send(Ok(desc));
            if let Err(e) = worker::run(eng, rx, c, cfg) {
                eprintln!("dgx-engine worker stopped: {e:#}");
            }
        })?;
        let desc = ready_rx.recv()??;
        Ok(Arc::new(Self { tx: Mutex::new(Some(tx)), worker: Mutex::new(Some(worker)), next_id: AtomicU64::new(1), counts, queue, desc }))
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

    /// The worker thread runs and has entered its round loop.
    fn healthy(&self) -> bool {
        self.counts.ready.load(Ordering::Acquire) && self.worker.lock().unwrap().as_ref().is_some_and(|w| !w.is_finished())
    }
}
