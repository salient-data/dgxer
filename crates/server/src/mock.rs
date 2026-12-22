//! A mock [`Engine`] for tests and for running the endpoint suite without a
//! GPU. It does not model language: it generates from a script.
//!
//! * [`MockMode::Echo`]: repeats the last user turn's tokens (the tokens
//!   between the last `<|im_start|>user\n` and its `<|im_end|>`), cyclically
//!   until `max_tokens`; with `eos_after_echo`, stops after one copy with
//!   `<|im_end|>`.
//! * [`MockMode::Script`]: a function from prompt ids to the token ids to emit
//!   (then `<|im_end|>`), e.g. a recorded generation.
//!
//! With a grammar, every step takes the scripted token if the mask allows it,
//! else the end-of-turn token if the grammar accepts, else the first token
//! the mask allows. Logprobs are synthetic: the chosen token at -0.0, then
//! the next ids at -1, -2, ...
//!
//! The mock has no prefix cache: every request reports 0 cached prompt
//! tokens, or the count set by [`MockEngine::set_cached_tokens`] (at most
//! the prompt length less one, as a real hit leaves the last token to run).
//!
//! The wait queue follows [`MockConfig::queue`] as the GPU engine
//! does: a submit over `max_waiting` waiting requests fails with
//! [`Overloaded`](crate::engine::Overloaded), and a request waiting past the
//! timeout ends with [`EngineEvent::Unavailable`]. Requests wait only with
//! [`MockConfig::lanes`] set (at most that many generate at once); without it
//! every request is admitted at submit. A waiting request leaves the queue
//! when it is admitted, times out, or its handle is dropped; an explicit
//! [`Engine::cancel`] of a waiting request takes effect at its admission.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::sync::mpsc;

use crate::engine::{Engine, EngineEvent, FinishReason, GenerateRequest, QueueLimits, RequestHandle, RequestId, TokenLogprobs, WaitQueue};

pub type ScriptFn = Arc<dyn Fn(&[u32]) -> Vec<u32> + Send + Sync>;

#[derive(Clone)]
pub enum MockMode {
    Echo { eos_after_echo: bool },
    Script(ScriptFn),
}

pub struct MockConfig {
    pub mode: MockMode,
    pub per_token_delay: Duration,
    /// Ids that delimit chat turns in the prompt.
    pub im_start: u32,
    pub im_end: u32,
    /// Encoding of "user\n".
    pub user_header: Vec<u32>,
    /// Most requests generating at once; more wait in the queue. None: no limit.
    pub lanes: Option<usize>,
    /// The wait queue's bound and timeout.
    pub queue: QueueLimits,
}

pub struct MockEngine {
    cfg: MockConfig,
    next_id: AtomicU64,
    running: AtomicUsize,
    cancels: Mutex<HashMap<RequestId, Arc<AtomicBool>>>,
    /// Cached prompt tokens every request reports (tests).
    cached_tokens: AtomicUsize,
    /// What `healthy` answers (tests of /health).
    healthy: AtomicBool,
    /// Milliseconds `submit` blocks its thread before admitting (tests of slow request preparation).
    submit_delay_ms: AtomicU64,
    queue: WaitQueue,
    /// One permit per lane ([`MockConfig::lanes`]).
    lanes: Option<Arc<tokio::sync::Semaphore>>,
}

impl MockEngine {
    pub fn new(cfg: MockConfig) -> Arc<Self> {
        Arc::new(Self {
            queue: WaitQueue::new(cfg.queue),
            lanes: cfg.lanes.map(|n| Arc::new(tokio::sync::Semaphore::new(n))),
            cfg,
            next_id: AtomicU64::new(1),
            running: AtomicUsize::new(0),
            cancels: Mutex::new(HashMap::new()),
            cached_tokens: AtomicUsize::new(0),
            healthy: AtomicBool::new(true),
            submit_delay_ms: AtomicU64::new(0),
        })
    }

    /// Every later `submit` blocks its calling thread for `d` first, as rendering and tokenizing a long prompt do:
    /// the handlers submit from the same blocking closure that renders and tokenizes, so this stands in for that CPU
    /// work on the same thread (the test that it stays off the runtime's workers).
    pub fn set_submit_delay(&self, d: Duration) {
        self.submit_delay_ms.store(d.as_millis() as u64, Ordering::SeqCst);
    }

    /// Every later request reports `n` prompt tokens served from a prefix
    /// cache (capped at its prompt length less one).
    pub fn set_cached_tokens(&self, n: usize) {
        self.cached_tokens.store(n, Ordering::SeqCst);
    }

    /// What [`Engine::healthy`] answers from now on.
    pub fn set_healthy(&self, healthy: bool) {
        self.healthy.store(healthy, Ordering::SeqCst);
    }

    fn last_user_turn(&self, prompt: &[u32]) -> Vec<u32> {
        let h = &self.cfg.user_header;
        let mut start = None;
        for i in 0..prompt.len() {
            if prompt[i] == self.cfg.im_start && prompt[i + 1..].starts_with(h) {
                start = Some(i + 1 + h.len());
            }
        }
        let Some(s) = start else { return Vec::new() };
        let end = prompt[s..].iter().position(|&t| t == self.cfg.im_end).map_or(prompt.len(), |e| s + e);
        prompt[s..end].to_vec()
    }
}

impl Engine for MockEngine {
    fn submit(self: Arc<Self>, req: GenerateRequest) -> anyhow::Result<RequestHandle> {
        // Blocking on purpose ([`MockEngine::set_submit_delay`]).
        let d = self.submit_delay_ms.load(Ordering::SeqCst);
        if d > 0 {
            std::thread::sleep(Duration::from_millis(d));
        }
        let ticket = self.queue.enter()?;
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::unbounded_channel();
        let cancel = Arc::new(AtomicBool::new(false));
        self.cancels.lock().unwrap().insert(id, cancel.clone());
        // Without lanes, admitted at once; else the task waits for a lane.
        let waiting = match &self.lanes {
            None => {
                drop(ticket);
                self.running.fetch_add(1, Ordering::SeqCst);
                None
            }
            Some(lanes) => Some((ticket, lanes.clone())),
        };
        let cached = Arc::new(AtomicUsize::new(self.cached_tokens.load(Ordering::SeqCst).min(req.prompt.len().saturating_sub(1))));
        let (script, cyclic) = match &self.cfg.mode {
            MockMode::Echo { eos_after_echo } => {
                let mut t = self.last_user_turn(&req.prompt);
                if *eos_after_echo {
                    t.push(self.cfg.im_end);
                }
                (t, !*eos_after_echo)
            }
            MockMode::Script(f) => {
                let mut t = f(&req.prompt);
                if t.last() != Some(&self.cfg.im_end) {
                    t.push(self.cfg.im_end);
                }
                (t, false)
            }
        };
        let me = self.clone();
        let im_end = self.cfg.im_end;
        let delay = self.cfg.per_token_delay;
        tokio::spawn(async move {
            let _lane = match waiting {
                None => None,
                Some((ticket, lanes)) => {
                    let deadline = ticket.deadline;
                    let expiry = async move {
                        match deadline {
                            Some(d) => tokio::time::sleep_until(d.into()).await,
                            None => std::future::pending().await,
                        }
                    };
                    tokio::select! {
                        permit = lanes.acquire_owned() => {
                            drop(ticket);
                            me.running.fetch_add(1, Ordering::SeqCst);
                            Some(permit.expect("lane semaphore closed"))
                        }
                        _ = expiry => {
                            let msg = ticket.timeout_message();
                            drop(ticket);
                            let _ = tx.send(EngineEvent::Unavailable(msg));
                            me.cancels.lock().unwrap().remove(&id);
                            return;
                        }
                        _ = tx.closed() => {
                            me.cancels.lock().unwrap().remove(&id);
                            return;
                        }
                    }
                }
            };
            let GenerateRequest { params, mut grammar, .. } = req;
            let mut reason = FinishReason::Length;
            let mut n = 0u32;
            let mut pos = 0usize;
            while n < params.max_tokens {
                if cancel.load(Ordering::SeqCst) || tx.is_closed() {
                    reason = FinishReason::Cancelled;
                    break;
                }
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
                let mut want = if script.is_empty() {
                    im_end
                } else if cyclic {
                    script[pos % script.len()]
                } else {
                    *script.get(pos).unwrap_or(&im_end)
                };
                if params.ignore_eos && params.stop_token_ids.contains(&want) {
                    pos += 1;
                    want = if script.is_empty() { 0 } else { script[pos % script.len()] };
                }
                if let Some(g) = grammar.as_mut() {
                    match g.mask() {
                        Ok(mask) => {
                            if !mask.is_allowed(want) {
                                want = if mask.is_allowed(im_end) && g.is_accepting() {
                                    im_end
                                } else {
                                    match mask.first_bit_set() {
                                        Some(t) => t as u32,
                                        None => {
                                            reason = FinishReason::GrammarDone;
                                            break;
                                        }
                                    }
                                };
                            }
                        }
                        Err(e) => {
                            let _ = tx.send(crate::grammar::failure_event(format!("grammar: {e}")));
                            reason = FinishReason::Cancelled;
                            break;
                        }
                    }
                }
                pos += 1;
                n += 1;
                // As the GPU worker: a token the grammar cannot take ends the request with an error and is not sent.
                let stop_tok = !params.ignore_eos && params.stop_token_ids.contains(&want);
                if let Some(e) = grammar.as_mut().filter(|_| !stop_tok && want != im_end).and_then(|g| g.consume(want).err()) {
                    let _ = tx.send(crate::grammar::failure_event(format!("grammar: {e:#}")));
                    reason = FinishReason::Cancelled;
                    break;
                }
                let logprobs = params.logprobs.map(|k| TokenLogprobs {
                    logprob: -0.0,
                    top: (0..k.max(1)).map(|i| (if i == 0 { want } else { (want + i) % 248_000 }, -(i as f32))).collect(),
                });
                if tx.send(EngineEvent::Token { id: want, logprobs }).is_err() {
                    reason = FinishReason::Cancelled;
                    break;
                }
                if grammar.as_ref().is_some_and(|g| g.is_stopped()) {
                    reason = FinishReason::GrammarDone;
                    break;
                }
                if stop_tok {
                    reason = FinishReason::Stop;
                    break;
                }
            }
            let _ = tx.send(EngineEvent::Finished(reason));
            me.cancels.lock().unwrap().remove(&id);
            me.running.fetch_sub(1, Ordering::SeqCst);
        });
        let engine: Arc<dyn Engine> = self;
        Ok(RequestHandle::new(id, rx, engine).with_cached_tokens(cached))
    }

    fn cancel(&self, id: RequestId) {
        if let Some(c) = self.cancels.lock().unwrap().get(&id) {
            c.store(true, Ordering::SeqCst);
        }
    }

    fn running(&self) -> usize {
        self.running.load(Ordering::SeqCst)
    }

    fn waiting(&self) -> usize {
        self.queue.len()
    }

    fn healthy(&self) -> bool {
        self.healthy.load(Ordering::SeqCst)
    }

    fn describe(&self) -> String {
        match &self.cfg.mode {
            MockMode::Echo { eos_after_echo } => format!("mock-echo(eos_after_echo={eos_after_echo})"),
            MockMode::Script(_) => "mock-script".into(),
        }
    }
}
