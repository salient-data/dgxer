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
use dgx_spec::sample::SampleSeq;
use tokio::sync::mpsc;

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
    /// Prefill-first (the default): an open prompt's passes run to their end even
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
    /// The waiting queue's bound and timeout (`DGX_MAX_WAITING`,
    /// `DGX_QUEUE_TIMEOUT_S`): [`crate::CudaEngine::submit`] fails over the bound,
    /// and the worker ends a request still waiting past the timeout.
    pub queue: QueueLimits,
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

impl Default for WorkerConfig {
    fn default() -> Self {
        Self { prefill_rows_per_round: 8192, prefill_first: true, pass_rows: 16384, spec: None, pack_admission: false, admit_window: std::time::Duration::from_millis(2), drain_at_pass: false, queue: QueueLimits::default() }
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
}

impl Req {
    fn new(id: RequestId, r: GenerateRequest, tx: mpsc::UnboundedSender<EngineEvent>, cached: Arc<AtomicUsize>, ticket: WaitTicket) -> Self {
        let seed = r.params.seed.unwrap_or(id.wrapping_mul(0x2545f4914f6cdd1d));
        Self { id, prompt: r.prompt, params: r.params, grammar: r.grammar, tx, emitted: 0, generated: Vec::new(), rng: Rng::new(seed), cached, ticket: Some(ticket) }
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

struct Worker {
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
    /// The round driver's next round when the counters were last published.
    counted_round: u32,
    /// DGX_SERVE_ROUND_TRACE=1: a line per poll that finished rounds (time, rounds,
    /// tokens per lane), for round-time analysis.
    trace: Option<std::time::Instant>,
    cfg: WorkerConfig,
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

pub(crate) fn run(mut eng: Gpu, rx: std_mpsc::Receiver<Msg>, counts: Arc<Counts>, cfg: WorkerConfig) -> anyhow::Result<()> {
    // Pass buffers for the longest pass, now: a reallocation later would wait for the stream.
    eng.prefill_reserve(cfg.pass_rows.min(eng.options().max_ctx))?;
    let (pages, ppl) = eng.kv_pages();
    anyhow::ensure!(eng.lanes() <= MAX_LANES, "{} engine lanes: the scheduler takes at most {MAX_LANES}", eng.lanes());
    let lanes = eng.lanes();
    let mut sched = Scheduler::with_lanes(Config { pages: pages as u32, pages_per_lane: ppl as u32, snapshots: eng.snapshots() as u32 }, lanes);
    // DGX_PROMPT_SNAP=1 also turns on the scheduler's turn-keeping eviction policy (Scheduler::keep_turns).
    let prompt_snap = prompt_snap_from_env()?;
    sched.keep_turns = prompt_snap;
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
        eng,
        sched,
        mb: Box::default(),
        mr,
        waiting: VecDeque::new(),
        lanes: (0..lanes).map(|_| None).collect(),
        pf: Vec::new(),
        layer_credit: 0,
        kv_nopages: 0,
        counted_round: 0,
        trace,
        cfg,
        turn_cache: std::env::var("DGX_TURN_CACHE").map_or(true, |v| v != "0"),
        prompt_snap,
    };
    // Warm-up done: /health answers 200 from here on (while this thread runs).
    counts.ready.store(true, Ordering::Release);
    loop {
        let host_idle = w.waiting.is_empty() && w.pf.is_empty() && w.lanes.iter().all(Option::is_none);
        let mut msgs = Vec::new();
        if host_idle && !w.mr.as_ref().is_some_and(|m| m.busy()) {
            match rx.recv() {
                Ok(m) => msgs.push(m),
                Err(_) => return w.shutdown(),
            }
            // Batch admission: requests of a burst reach the channel a few ms apart;
            // wait for them so that they share the first pass.
            if w.packing() {
                let until = std::time::Instant::now() + w.cfg.admit_window;
                while let Ok(m) = rx.recv_timeout(until.saturating_duration_since(std::time::Instant::now())) {
                    msgs.push(m);
                }
            }
        }
        // Rounds in flight: no waiting here. The round driver needs prompt polls (the
        // next round's PLE rows go to the reader when a round publishes, a draft
        // token's rows as soon as it is sampled), so the loop spins like multi_check.
        loop {
            match rx.try_recv() {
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
        w.drop_closed()?;
        w.expire_waiting();
        w.admit()?;
        w.prefill()?;
        if w.mr.is_some() {
            w.spec_round()?;
        } else {
            w.step_round()?;
        }
        let running = w.lanes.iter().flatten().filter(|r| !matches!(r.kind, Kind::Round { stopping: Some(_) })).count() + w.pf.iter().filter(|p| !p.cancelled).count();
        counts.running.store(running, Ordering::Relaxed);
        counts.waiting.store(w.waiting.len(), Ordering::Relaxed);
        if let Some(mr) = &w.mr
            && mr.driver.next_round != w.counted_round
        {
            w.counted_round = mr.driver.next_round;
            // A draft run is a (lane, round) that verified a draft at position 0;
            // drafted counts every proposed token; accepted[j] per position.
            let d = &mr.driver;
            let c = dgx_server::engine::SpecCounters {
                drafts: d.reached[0],
                draft_tokens: d.drafted,
                accepted_tokens: d.accepted.iter().sum(),
                accepted_per_pos: d.accepted.iter().take(w.cfg.spec.map_or(0, |s| s.max_depth as usize)).copied().collect(),
            };
            *counts.spec.lock().unwrap() = Some(c);
        }
    }
}

impl Worker {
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
    fn release_lane(&mut self, lane: usize, finished: bool) {
        if finished {
            self.sched.finish(&mut self.mb, lane);
        } else {
            self.sched.cancel(&mut self.mb, lane);
        }
        self.sched.on_applied(self.mb.posted);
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
        let Some(mut r) = self.lanes[lane].take() else { return };
        r.req.end(reason);
        match r.kind {
            Kind::Step { .. } => self.release_lane(lane, finished),
            Kind::Round { stopping: Some(_) } => self.lanes[lane] = Some(r),
            Kind::Round { stopping: None } => {
                let seq = self.mr.as_mut().unwrap().stop(lane);
                dbg_line!("stop lane {lane}: op {seq} ({reason:?})");
                r.kind = Kind::Round { stopping: Some((seq, finished)) };
                self.lanes[lane] = Some(r);
            }
        }
    }

    /// Whether waiting prompts pack into one pass (batch admission).
    fn packing(&self) -> bool {
        self.cfg.pack_admission && self.mr.is_some()
    }

    /// Admits the first waiting request if no pass is open and a lane is free.
    /// With batch admission, also every next one that gets a lane and fits in the
    /// same pass, and opens one packed pass over them.
    fn admit(&mut self) -> anyhow::Result<()> {
        // A pass opens with at most one round queued (MultiRound::pump_max; the
        // worker then keeps it at one while the pass is open).
        if !self.pf.is_empty() || self.mr.as_ref().is_some_and(|m| m.in_flight() > 1) {
            return Ok(());
        }
        let max_ctx = self.eng.options().max_ctx;
        // A packed pass's rows: within the pass buffers (prefill_reserve).
        let budget = self.cfg.pass_rows.min(max_ctx);
        let mut rows = 0;
        while let Some(req) = self.waiting.front() {
            // A 1-token prompt prefills nothing: end = from = 0 below, so it starts like a prompt
            // restored to its end, its token at position 0 (RC47 item 3; round.cu round_lanes).
            if req.prompt.is_empty() || req.prompt.len() >= max_ctx {
                let req = self.waiting.pop_front().unwrap();
                req.fail(format!("prompt of {} tokens: the engine takes 1 to {} tokens", req.prompt.len(), max_ctx - 1));
                continue;
            }
            // A further prompt joins only if all of it fits in the pass (a prefix hit
            // only shortens it), so that its pass ends where a solo prefill's would.
            if !self.pf.is_empty() && rows + req.prompt.len() - 1 > budget {
                break;
            }
            // Worst-case pages (prompt + max_tokens): an admitted request never runs the
            // pool dry mid-decode (TQ64-K1B: lanes ended short with finish_reason length);
            // one that does not fit waits (NoPages) below.
            let adm = match self.sched.admit_reserving(req.id, &req.prompt, req.params.max_tokens as usize) {
                Ok(a) => a,
                Err(AdmitError::NoLane) => break,
                Err(AdmitError::NoPages) if self.lanes.iter().any(Option::is_some) || !self.pf.is_empty() => {
                    if kv_trace() {
                        if self.kv_nopages == 0 {
                            let (id, n) = (req.id, req.prompt.len());
                            self.kv_line(format_args!("nopages req {id} prompt {n} tokens"));
                        }
                        self.kv_nopages += 1;
                    }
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
            dbg_line!("admit req {} lane {lane}: {} tokens, restored {}, {} snapshot slots", req.id, req.prompt.len(), adm.restored, adm.snapshots.len());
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
        for p in std::mem::take(&mut self.pf) {
            if p.cancelled {
                if let Some(mr) = &self.mr {
                    mr.prefill_guard(&mut self.eng, false);
                }
                self.release_lane(p.lane, false);
            } else {
                self.start_lane(p)?;
            }
        }
        Ok(())
    }

    /// A prompt is prefilled: its lane starts decoding.
    fn start_lane(&mut self, p: Prefilling) -> anyhow::Result<()> {
        if self.prompt_snap && !p.restored_to_end && self.mr.is_some() {
            self.cache_prompt_end(p.lane)?;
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
                if constrained && !publish_mask(mr, lane, &mut req)? {
                    // Nothing allowed at all: end it once the lane is on.
                    req.end(FinishReason::GrammarDone);
                    let seq = mr.stop(lane);
                    self.lanes[lane] = Some(Running { req, pos: end, kind: Kind::Round { stopping: Some((seq, false)) }, dstop });
                    return Ok(());
                }
                self.lanes[lane] = Some(Running { req, pos: end, kind: Kind::Round { stopping: None }, dstop });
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
                check_rounds(&ev)?;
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
                        check_rounds(&ev)?;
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
        let pick = self.pick(&mut r.req, &o);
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
        let logprobs = r.req.params.logprobs.map(|n| sample::logprobs(&o, tok, n));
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

    /// The speculative loop's turn: hand out finished rounds' tokens, free
    /// stopped lanes, grow page rows (before launching: up to 2 rounds run ahead
    /// of what the host knows, within the scheduler's ROUND_TOKENS margin), keep
    /// rounds queued, and step host-decoded lanes between drained rounds.
    fn spec_round(&mut self) -> anyhow::Result<()> {
        let ev = self.mr.as_mut().unwrap().poll(&mut self.eng);
        check_rounds(&ev)?;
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
        let ahead = 2 * (self.cfg.spec.unwrap().max_depth as usize + 1);
        for lane in 0..self.lanes.len() {
            let Some(r) = &self.lanes[lane] else { continue };
            if !matches!(r.kind, Kind::Round { stopping: None }) {
                continue;
            }
            let len = r.pos + 1;
            if len + ahead >= max_ctx {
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
            check_rounds(&ev)?;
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
        // One round queued while a pass is open (see MultiRound::pump_max), while a
        // request waits for a free lane (a pass opens only with one round queued), or
        // while no lane decodes (only STOPs to apply); two otherwise.
        let admitting = !self.waiting.is_empty() && self.sched.lanes.free_lane().is_some();
        let max = if decoding && self.pf.is_empty() && !admitting { 2 } else { 1 };
        self.mr.as_mut().unwrap().pump_max(&mut self.eng, max)?;
        Ok(())
    }

    /// Hands out the tokens of finished rounds and frees lanes whose STOP applied.
    fn deliver(&mut self, ev: LaneEvents) {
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
                    Ok(false) => self.release_lane(lane, finished),
                    Err(e) => {
                        eprintln!("turn cache: lane {lane}: {e:#}; released without caching");
                        self.release_lane(lane, finished);
                    }
                }
            }
        }
    }

    /// With DGX_PROMPT_SNAP: caches the lane's state at the end of its prefill, the
    /// prompt but its last token, as a completion. Called before the lane's first round, so
    /// the state is the prefill's (no replay rows) and the snapshot copy is stream-ordered
    /// before any round touches the lane. No slot (nothing can be freed): nothing cached.
    fn cache_prompt_end(&mut self, lane: usize) -> anyhow::Result<()> {
        let Some(snap) = self.sched.alloc_snapshot_for(lane) else { return Ok(()) };
        if let Err(e) = self.eng.save_snapshot(lane, snap as usize) {
            self.sched.snaps.release(snap);
            return Err(e.into());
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
        dbg_line!("turn cache: lane {lane}: cached {} tokens (replay {replay}) in snapshot {snap}", committed.len());
        self.sched.finish_completion(&mut self.mb, lane, &committed, snap);
        self.sched.on_applied(self.mb.posted);
        if kv_trace() {
            self.kv_line(format_args!("release lane {lane} finished true (turn cached)"));
        }
        Ok(true)
    }

    /// The lane's next token: from the top 64 (under the grammar's mask), or the
    /// best allowed token of the full logits if the mask excludes all 64.
    /// None when the grammar allows nothing.
    fn pick(&self, req: &mut Req, o: &dgx_engine::StepOut) -> anyhow::Result<Option<u32>> {
        let Some(g) = req.grammar.as_mut() else {
            return Ok(sample::choose(o, &req.params, &mut req.rng, |_| true));
        };
        let mask = g.mask()?;
        let tok = match sample::choose(o, &req.params, &mut req.rng, |t| mask.is_allowed(t)) {
            Some(t) => Some(t),
            None => {
                let logits = self.eng.logits_all(1)?;
                (0..logits.len() as u32).filter(|&t| mask.is_allowed(t)).max_by(|&a, &b| logits[a as usize].total_cmp(&logits[b as usize]))
            }
        };
        if let Some(t) = tok
            && !req.params.stop_token_ids.contains(&t)
        {
            g.consume(t)?;
        }
        Ok(tok)
    }
}

/// A round that ran without its forward or catch-up (sticky device bits) emitted
/// wrong tokens: stop serving rather than hand them out.
fn check_rounds(ev: &LaneEvents) -> anyhow::Result<()> {
    if ev.error != 0 {
        anyhow::bail!(
            "speculative round device error {:#x} (ERR_ROWS {:#x}, ERR_CATCHUP {:#x})",
            ev.error,
            dgx_spec::round::ERR_ROWS,
            dgx_spec::round::ERR_CATCHUP
        );
    }
    Ok(())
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
