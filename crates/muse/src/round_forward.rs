//! All lanes decoded in shared rounds: `dgx_engine::round_forward::MultiRound` for Muse Glimmer, with its drafter or without one.
//!
//! A round is one graph that the host launches without waiting. The device's round state, its kernels, [`RoundBufs`] and [`RoundDriver`] are the shared
//! ones (`dgx_spec::round`); the forward pass between them is [`Forward`](crate::forward::Forward). A lane that runs has one row, and one for each of its
//! drafts:
//!
//! ```text
//! round_prep; round_engine_inputs: the tokens, and {first row, rows, length, lane} of each lane
//! SWITCH(rows): embedding, 52 layers, head; the rows' keys and values for the drafter; sample_prep      (0 rows: nothing)
//! sample_accept; round_logprobs; round_commit
//! muse_draft_keep: the keys and values of the accepted rows go to the rings
//! WHILE, once and only if a lane may draft: muse_draft_blocks; SWITCH(blocks): the drafter's pass; muse_draft_store
//! round_lanes: starts and stops that the host has posted, and never more than 64 rows; round_publish
//! ```
//!
//! Without a drafter the greatest draft depth is 0, the loop is never entered, and the lines of the drafter are not there.
//!
//! Nothing in a round waits for the host. So a round can end, and the next one too, before the host has looked. Whatever a round tells the host stands in a
//! slot of its own ([`RoundBufs::rounds`]): behind each graph `round_publish` runs once more, into the round's slot.
//!
//! The round and [`Engine::step`] share their work buffers. Both run on the engine's stream, one behind the other.

use std::cell::RefCell;
use std::mem::offset_of;
use std::sync::Arc;

use dgx_gpu::{CondKind, Context, DeviceBuffer, Function, GraphExec, HostBuffer, LaunchConfig, Stream, args};
use dgx_kernels::muse::{self as m, draft as k};
use dgx_kernels::names;
use dgx_ple::NgramHasher;
use dgx_spec::driver::RoundDriver;
use dgx_spec::round::{CopyTuning, EXACT_ROWS, LaneOp, MAX_ROWS, MAX_SEQ, NextRound, OP_CONSTRAINED, OP_START, OP_STOP, RoundBufs, RoundState, RowTiers, STOP_IDS, mask_words, round_slot};
use dgx_spec::sample::SampleSeq;

pub use dgx_engine::round_forward::{BatchDraft, LaneEvents, ROUND_WATCHDOG_LONG_S, ROUND_WATCHDOG_S, ROUNDS_QUEUED};
use dgx_engine::round_forward::{round_watchdog_long, rounds_queued};

use crate::draft::Drafting;
use crate::forward::{Plan, Sessions, zeros};
use crate::rows::Seq;
use crate::{DraftContext, Engine, Error, Result, VOCAB};

/// The greatest draft depth, and the rules that come with one, of a server without the drafter's files.
pub const SINGLE_DEPTH: u32 = 0;
/// The draft depth of a server with the drafter's files: all that it gives.
pub const DRAFTER_DEPTH: u32 = k::DRAFTS as u32;
pub const BATCH: BatchDraft = BatchDraft { depth: 0, conf_stop: None };
pub const CONF_STOP: f32 = 0.0;

/// Rounds whose word to the host is kept: round t in slot t % SLOTS, its tag written last. At most [`ROUNDS_QUEUED`] rounds are queued behind the last one
/// that the host has seen, so none of them writes that one's slot. The kernel that writes a slot stands directly behind its round's graph on the same stream, so
/// no later round has touched the state that it reads.
const SLOTS: usize = 8;
const _: () = assert!(ROUNDS_QUEUED as usize + 2 <= SLOTS);
/// The most rows that queued rounds can add to a lane before the host has seen the first of them: of all rounds that [`MultiRound::pump_max`] accepts.
pub const MOST_AHEAD: usize = (SLOTS - 1) * (1 + k::DRAFTS);

/// The drafter's place in [`MultiRound`].
#[derive(Default)]
pub struct Drafter;

impl Drafter {
    pub fn mtp_kv(&self) -> DraftContext {
        DraftContext
    }
}

/// What `round_engine_inputs` writes for the forward pass. It always writes the lists for the Qwen models' linear attention and n-gram table as well;
/// nothing here reads those two.
struct Inputs {
    tokens: DeviceBuffer<i32>,
    seqs: DeviceBuffer<i32>,
    linear: DeviceBuffer<i32>,
    table: DeviceBuffer<u32>,
}

impl Inputs {
    /// With the most rows and lanes that the kernel knows: a token and a lane for each row, four values for each lane in two lists, and three in the
    /// table's, behind the rows.
    fn new(ctx: &Arc<Context>) -> Result<Self> {
        Ok(Inputs { tokens: zeros(ctx, MAX_ROWS)?, seqs: zeros(ctx, 4 * MAX_SEQ)?, linear: zeros(ctx, 4 * MAX_SEQ)?, table: zeros(ctx, MAX_ROWS + 3 * MAX_SEQ)? })
    }
}

/// The most rows of a round: one for each lane and one for each draft, at most as many as the kernels take. `round_lanes` cuts drafts to fit.
pub fn most_rows(lanes: usize, depth: u32) -> usize {
    (lanes * (1 + depth as usize)).min(m::GEMV_ROWS)
}

/// The last token of a lane's text, which the first round takes in. The kernels read the embedding at its row without a check of their own.
fn last_of(tokens: &[u32]) -> Result<i32> {
    match tokens.last() {
        Some(&t) if (t as usize) < VOCAB => Ok(t as i32),
        t => Err(Error::Other(format!("a start with the last token {t:?}, allowed are 0 to {}", VOCAB - 1))),
    }
}

/// The settings of a round. `RoundBufs::new` takes some of them from the environment, for the drafts of the Qwen models; none of those is for a Muse round,
/// so all of them are set here.
fn settings(bufs: &mut RoundBufs, rows: usize, drafts: bool) {
    (bufs.drafter, bufs.whole_drafts, bufs.draft_step0_in_init, bufs.copy) = (false, drafts, false, None);
    (bufs.max_rows, bufs.pad_min, bufs.flags, bufs.conf_stop) = (rows as u32, 0, 0, 0.0);
    (bufs.shadow_min_len, bufs.shadow_min_emit, bufs.sampled_min_len) = (0, 0, 0);
    bufs.copy_tuning = CopyTuning::default();
}

/// The host's side of the rounds, without a table of n-gram rows. The depth of a lane's drafts never changes.
fn driver(lanes: usize, depth: u32) -> RoundDriver {
    // The driver computes row numbers of a table in every round. With these factors each of them is 0, and nobody reads them.
    let none = NgramHasher { multipliers: Default::default(), offsets: Default::default(), sizes: std::array::from_fn(|_| 1), eos: 0 };
    let mut d = RoundDriver::for_lanes(none, lanes, depth);
    // The queue of row numbers empties into a table reader. There is none, so it would grow with every round.
    d.ple_fifo = None;
    (d.adapt, d.caps_by_lanes, d.soft, d.lane_cap) = (false, None, None, None);
    let rows = most_rows(lanes, depth);
    d.tiers = RowTiers { max_rows: rows as u32, pad_min: 0 };
    d.model.rows_cap = rows;
    d
}

/// Every lane in one round. A lane joins at a [`start`](Self::start) behind its prompt and leaves at a [`stop`](Self::stop), or on the
/// device at its stop token or its limit ([`set_dstop`](Self::set_dstop)). Prompt passes of other sessions may run between two rounds.
pub struct MultiRound {
    pub bufs: RoundBufs,
    pub head: Drafter,
    pub driver: RoundDriver,
    exec: GraphExec,
    publish: Function,
    _streams: [Stream; 5],
    _inputs: Inputs,
    lanes: usize,
    in_flight: u32,
    launched: u32,
    /// The last round that [`poll`](Self::poll) has given, 0: none.
    seen: u32,
    /// Ops the device has applied, as last published.
    pub applied: u32,
    /// The device's error bits that were logged last.
    error_logged: u32,
    /// For each lane: started and not stopped, as the host knows it.
    running: Vec<bool>,
    /// For each lane: the number of its last start, and [`Engine::session`] then. A round's word about the lane's length counts only once the device has
    /// applied that start, and only until the engine resets the lane. Else it is another session's.
    started: Vec<Option<(u32, u64)>>,
    /// For each lane: the number of its last stop. Until the device has applied it, the lane writes rows.
    stopped: Vec<u32>,
    /// The most drafts of a lane in a round.
    depth: u32,
    /// An error that [`poll`](Self::poll) could not give. The next [`pump_max`](Self::pump_max) or [`drain`](Self::drain) gives it.
    fault: Option<Error>,
    /// For each lane: its next start is under a grammar.
    constrained: Vec<bool>,
    /// Rounds that [`pump_max`](Self::pump_max) is asked to keep queued at most.
    pub queue: u32,
}

impl MultiRound {
    /// Captures the graph for all lanes of the engine, every lane off. A draft depth above 0 needs the engine's drafter.
    pub fn new_batch(eng: &mut Engine, head: Drafter, max_depth: u32, batch: BatchDraft, _stop: f32) -> Result<Self> {
        let (lanes, depth) = (eng.lanes(), max_depth.max(batch.depth));
        if depth > 0 && !eng.has_drafter() {
            return Err(Error::Other(format!("this server has no drafter: a draft depth of {depth} is not possible")));
        }
        if depth as usize > k::DRAFTS {
            return Err(Error::Other(format!("a draft depth of {depth}: Muse Glimmer's drafter gives at most {}", k::DRAFTS)));
        }
        if lanes > EXACT_ROWS {
            return Err(Error::Other(format!("{lanes} lanes: Muse Glimmer's rounds take at most {EXACT_ROWS}")));
        }
        let (ctx, module) = (eng.ctx.clone(), eng.module.clone());
        let mut bufs = RoundBufs::new(&ctx, lanes, VOCAB as i32)?;
        let rows = most_rows(lanes, depth);
        settings(&mut bufs, rows, depth > 0);
        bufs.rounds = Some(HostBuffer::alloc_zeroed(&ctx, SLOTS)?);
        bufs.cand_src = (eng.decode.top_logit.device_ptr(), eng.decode.top_id.device_ptr());
        bufs.lse_src = eng.decode.lse.device_ptr();
        bufs.full_src = eng.decode.z.device_ptr();
        bufs.reset_lanes(depth, 0.0)?;
        // Below it stands what a grammar, a lane's room and `round_lanes` leave of it, all on the device.
        bufs.set_caps(&vec![depth; lanes]);

        let inputs = Inputs::new(&ctx)?;
        let write_inputs = module.function(names::ROUND_ENGINE_INPUTS)?;
        let streams = [Stream::new(&ctx)?, Stream::new(&ctx)?, Stream::new(&ctx)?, Stream::new(&ctx)?, Stream::new(&ctx)?];
        let (state, tokens, seqs, linear, table) = (bufs.state.device_ptr(), inputs.tokens.device_ptr(), inputs.seqs.device_ptr(), inputs.linear.device_ptr(), inputs.table.device_ptr());
        let on = Sessions::lanes(lanes, eng.tables.width(), seqs, [eng.table_row(false, 0), eng.table_row(true, 0)]);
        let failed = RefCell::new(None);
        let note = |r: Result<()>| {
            if let Err(e) = r {
                failed.borrow_mut().get_or_insert(e);
            }
        };
        let (keep_after, loop_body) = (eng.drafter.as_ref().filter(|_| depth > 0), eng.drafter.as_ref());
        let waiting = eng.decode.taps.as_ref().map_or(0, |t| t.waiting.device_ptr());
        let (blocks, store) = (module.function(k::BLOCKS)?, module.function(k::STORE)?);
        let (turn, limit, n) = (eng.decode.turn.device_ptr(), eng.opts.max_ctx as u32, lanes as i32);
        let at = |field: usize| bufs.at(field as u64);
        let (decode, plan) = (&mut eng.decode, &eng.plan);
        let graph = bufs.capture(
            &module,
            [&streams[0], &streams[1], &streams[2], &streams[3]],
            rows,
            &mut |_, _| {},
            &mut |s| {
                // Without `pdl`: the lists are complete before anything behind this starts.
                let cfg = LaunchConfig::linear(1, MAX_SEQ as u32);
                // SAFETY: the arguments of `round_engine_inputs`; `Inputs` has the most that it writes and lives as long as the graph.
                note(unsafe { s.launch(&write_inputs, &cfg, &mut args![state, tokens, linear, seqs, table]) }.map_err(Error::from));
            },
            &mut |s, r| {
                if r > 0 {
                    note(decode.set_round(r, tokens, on.clone()));
                    note(decode.run(s, plan));
                    if let Some(d) = keep_after {
                        note(decode.draft_keys(s, d));
                    }
                }
            },
            &mut |s| {
                if let Some(d) = keep_after {
                    // The commit has cut `n_emitted` at a stop. It counts the rows whose tokens now belong to the text: the lane's own and the drafts
                    // that were accepted.
                    note(d.rings.keep(s, waiting, rows, seqs, lanes, at(offset_of!(RoundState, n_emitted))));
                }
            },
            &mut |w| note(draft(w, &streams[4], loop_body.expect("a loop only with a drafter"), plan, turn, (&blocks, &store), &bufs, n, limit)),
        )?;
        if let Some(e) = failed.into_inner() {
            return Err(e);
        }
        let exec = graph.instantiate()?;
        // Before the first launch, which could wait for it otherwise.
        exec.upload(&eng.stream)?;
        Ok(MultiRound {
            bufs,
            head,
            driver: driver(lanes, depth),
            exec,
            publish: module.function(names::ROUND_PUBLISH)?,
            _streams: streams,
            _inputs: inputs,
            lanes,
            in_flight: 0,
            launched: 0,
            seen: 0,
            applied: 0,
            error_logged: 0,
            running: vec![false; lanes],
            started: vec![None; lanes],
            stopped: vec![0; lanes],
            depth,
            fault: None,
            constrained: vec![false; lanes],
            queue: rounds_queued(),
        })
    }

    pub fn lanes(&self) -> usize {
        self.lanes
    }

    /// Nothing to hand over: a prompt pass reads no table.
    pub fn push_prefill_ple(&mut self, _eng: &mut Engine) {}

    /// Starts `lane` once every prompt pass over `tokens[..n - 1]` is launched: the first round behind them runs the last token at position n - 1.
    /// Gives the number of the op.
    pub fn start(&mut self, eng: &Engine, lane: usize, tokens: &[u32], params: SampleSeq, _cap: u32) -> Result<u32> {
        let held = eng.window.len(lane);
        if held + 1 != tokens.len() {
            return Err(Error::Other(format!("lane {lane} starts with {} tokens, and its window pages hold {held} rows", tokens.len())));
        }
        let seq = self.post_start(eng, lane, tokens, params)?;
        self.open_gate(eng, lane, seq)?;
        Ok(seq)
    }

    /// The first half of [`start`](Self::start): the op, which waits for its gate. Apart for the test programs.
    pub fn post_start(&mut self, eng: &Engine, lane: usize, tokens: &[u32], params: SampleSeq) -> Result<u32> {
        assert!(lane < self.lanes && !tokens.is_empty(), "a start of lane {lane} with {} tokens", tokens.len());
        let (n, last_token) = (tokens.len(), last_of(tokens)?);
        eng.tables.check(lane, Seq { row: 0, rows: 1, pos: n - 1 }, eng.opts.max_ctx)?;
        // The mask of a lane under a grammar is an old one until the host publishes the first.
        // SAFETY: an aligned word of mapped memory that the device only reads.
        unsafe { std::ptr::write_volatile(&mut self.bufs.mask_seq.as_mut_slice()[lane], 0) };
        let seq = self.bufs.post(LaneOp {
            op: OP_START | if self.constrained[lane] { OP_CONSTRAINED } else { 0 },
            lane: lane as u32,
            state_slot: lane as u32,
            ple_slot: lane as u32,
            page_row: lane as u32,
            len: (n - 1) as u32,
            last_token,
            cap: 0,
            top_k: params.top_k,
            temperature: params.temperature,
            top_p: params.top_p,
            min_p: params.min_p,
            gate: 1,
            seed: params.seed,
            ..Default::default()
        });
        self.driver.lane_started(lane, seq, tokens.iter().map(|&t| t as i32).collect());
        self.running[lane] = true;
        self.started[lane] = Some((seq, eng.session(lane)));
        Ok(seq)
    }

    /// The second half: the device applies the op only once the stream has come to this point, behind the lane's prompt.
    pub fn open_gate(&self, eng: &Engine, lane: usize, seq: u32) -> Result<()> {
        assert!(lane < self.lanes);
        // SAFETY: the lane's own word of `gate`, which lives as long as `self`.
        let r = unsafe { dgx_gpu::sys::cuStreamWriteValue32_v2(eng.stream.raw(), self.bufs.gate.device_ptr() + (lane * 4) as u64, seq, 0) };
        if r != dgx_gpu::sys::CUresult::CUDA_SUCCESS {
            return Err(Error::Other(format!("opening the start of lane {lane}: {r:?}")));
        }
        Ok(())
    }

    /// Whether the lane's next [`start`](Self::start) is under a grammar: each token then waits for the mask that the host publishes for it
    /// ([`mask_slot`](Self::mask_slot), [`publish_mask`](Self::publish_mask)). Until then the lane sits rounds out, and the others go on.
    pub fn set_constrained(&mut self, lane: usize, constrained: bool) {
        self.constrained[lane] = constrained;
    }

    /// The most tokens of the lane's next run, 0: no limit. Set it before [`start`](Self::start).
    pub fn set_room(&mut self, lane: usize, tokens: u32) {
        self.bufs.room.as_mut_slice()[lane] = tokens;
    }

    /// With `Some(ids)` the device itself stops the lane's next run at one of these tokens, or at its [`room`](Self::set_room); its length then ends
    /// exactly there ([`held`](Self::held)). Set it before [`start`](Self::start).
    pub fn set_dstop(&mut self, lane: usize, ids: Option<&[u32]>) {
        let slot = &mut self.bufs.stop_ids.as_mut_slice()[lane * STOP_IDS..][..STOP_IDS];
        slot.fill(-1);
        if let Some(ids) = ids {
            assert!(ids.len() <= STOP_IDS, "{} stop tokens on the device, it takes {STOP_IDS}", ids.len());
            for (d, &t) in slot.iter_mut().zip(ids) {
                *d = t as i32;
            }
        }
        self.bufs.dstop_on.as_mut_slice()[lane] = ids.is_some() as u32;
    }

    /// Of a lane that the device has stopped: its length, and the rows that [`Engine::fold_lane`] would have to fold. From the last round that
    /// [`poll`](Self::poll) has given, so the length fits the tokens that the host has.
    pub fn held(&self, lane: usize) -> Option<(u32, u32)> {
        let nr = self.bufs.next_round(self.seen)?;
        (nr.held[lane] != 0).then(|| (nr.len[lane], nr.replay[lane]))
    }

    /// The lane's token mask, a bit for each token, set: allowed. Write it, then [`publish_mask`](Self::publish_mask).
    pub fn mask_slot(&mut self, lane: usize) -> &mut [u32] {
        let w = mask_words(VOCAB as i32);
        &mut self.bufs.lane_masks.as_mut_slice()[lane * w..][..w]
    }

    /// The mask is the one for the lane's next token, after `emitted` tokens since its start.
    pub fn publish_mask(&mut self, lane: usize, emitted: u32) {
        self.bufs.publish_mask(lane, emitted);
    }

    /// Stops the lane. Its pages are free once [`poll`](Self::poll) reports this op as applied.
    pub fn stop(&mut self, lane: usize) -> u32 {
        self.running[lane] = false;
        self.stopped[lane] = self.bufs.post(LaneOp { op: OP_STOP, lane: lane as u32, ..Default::default() });
        self.stopped[lane]
    }

    /// Whether the lane may write rows in the next round, and whether the length of its session in the engine is the one that its rounds go on from.
    fn writes(&self, eng: &Engine, lane: usize) -> bool {
        (self.running[lane] || self.stopped[lane] > self.applied) && self.started[lane].is_some_and(|(_, session)| session == eng.session(lane))
    }

    pub fn set_cum_stop(&mut self, _stop: f32) -> Result<()> {
        Err(Error::Other("Muse Glimmer's drafter gives all drafts of a round at once: there are none that cum_stop could end".into()))
    }

    /// Whether the device has work: a lane that runs, or an op that is not applied.
    pub fn busy(&self) -> bool {
        self.running.iter().any(|&o| o) || self.driver.on.iter().any(|&o| o) || self.bufs.posted > self.applied
    }

    /// Queues rounds while there is work, up to `max` of them. It does not wait for one.
    pub fn pump_max(&mut self, eng: &mut Engine, max: u32) -> Result<()> {
        assert!((max as usize) < SLOTS, "{max} rounds queued, their word to the host has {SLOTS} slots");
        if let Some(e) = self.fault.take() {
            return Err(e);
        }
        while self.in_flight < max && self.busy() {
            // The window pages of every row that this round and those before it can write, behind the last length that the host has seen.
            let ahead = (self.in_flight + 1) as usize * (1 + self.depth as usize);
            for lane in 0..self.lanes {
                if self.writes(eng, lane) {
                    eng.window_ahead(lane, ahead)?;
                }
            }
            self.exec.launch(&eng.stream)?;
            self.launched += 1;
            if let Some(slots) = &self.bufs.rounds {
                let (state, slot) = (self.bufs.state.device_ptr(), slots.device_ptr() + (round_slot(self.launched, SLOTS) * size_of::<NextRound>()) as u64);
                // SAFETY: the arguments of `round_publish`; the slot lies in `slots`, and no queued round has the same one, because fewer than SLOTS are queued.
                unsafe { eng.stream.launch(&self.publish, &LaunchConfig::linear(1, MAX_SEQ as u32), &mut args![state, slot])? };
            }
            self.in_flight += 1;
        }
        Ok(())
    }

    /// Waits until no round is queued, and gives what they made.
    pub fn drain(&mut self, eng: &mut Engine) -> Result<LaneEvents> {
        // `applied` starts at what was applied before, so that a caller who waits for an op sees it with no round queued too.
        let mut all = LaneEvents { tokens: vec![Vec::new(); self.lanes], logprobs: vec![Vec::new(); self.lanes], applied: self.applied, ..Default::default() };
        let (t0, limit) = (std::time::Instant::now(), round_watchdog_long());
        while self.in_flight > 0 {
            let e = self.poll(eng);
            all.tokens.iter_mut().zip(e.tokens).for_each(|(a, b)| a.extend(b));
            all.logprobs.iter_mut().zip(e.logprobs).for_each(|(a, b)| a.extend(b));
            all.rounds.extend(e.rounds);
            all.applied = e.applied;
            all.error |= e.error;
            all.lane_error.extend(e.lane_error);
            if t0.elapsed() > limit {
                return Err(Error::Other(format!("{} rounds are still queued after {} s", self.in_flight, limit.as_secs())));
            }
            std::hint::spin_loop();
        }
        self.fault.take().map_or(Ok(all), Err)
    }

    /// What the rounds that have ended since the last call made. It never waits.
    ///
    /// An event without a finished round can hold tokens, log-probabilities and lane errors all the same: a round's tokens reach the host before its last
    /// word does. So a caller that asks in a loop has to use every event, and not the last one alone.
    pub fn poll(&mut self, eng: &mut Engine) -> LaneEvents {
        let done = self.driver.poll(&mut self.bufs, None);
        self.in_flight -= done.len() as u32;
        if let Some(&t) = done.last() {
            self.seen = t;
            let round = self.bufs.next_round(t).expect("the slot of a round that the driver has just read");
            self.applied = round.applied;
            // Each session's window moves on to the length behind this round. A stop leaves a lane's length as it is.
            for (lane, started) in self.started.iter().enumerate() {
                if let Some((seq, session)) = *started
                    && round.applied >= seq
                    && session == eng.session(lane)
                    && let Err(e) = eng.window_advance(lane, round.len[lane] as usize)
                {
                    self.fault.get_or_insert(e);
                }
            }
        }
        let tokens = self.driver.fresh.iter_mut().map(|f| f.drain(..).map(|t| t as u32).collect()).collect();
        let logprobs = self.driver.fresh_lp.iter_mut().map(|f| f.drain(..).map(|(l, top)| (l, top.into_iter().map(|(i, p)| (i as u32, p)).collect())).collect()).collect();
        let error = self.driver.error;
        if error != 0 && error != self.error_logged {
            self.error_logged = error;
            eprintln!("MultiRound: device error bits {error:#x} (round rows outside the captured graph); the rounds' output is invalid");
        }
        let lane_error = std::mem::take(&mut self.driver.failed);
        LaneEvents { tokens, applied: self.applied, rounds: done, logprobs, error, lane_error }
    }

    /// Writes the round state's error word, in stream order.
    fn put_error(&self, eng: &Engine, bits: u32) -> Result<()> {
        use dgx_gpu::sys::{CUresult::CUDA_SUCCESS, cuMemsetD32Async};
        // SAFETY: a word of the round state, which lives as long as `self`.
        let r = unsafe { cuMemsetD32Async(self.bufs.at(std::mem::offset_of!(RoundState, error) as u64), bits, 1, eng.stream.raw()) };
        if r != CUDA_SUCCESS {
            return Err(Error::Other(format!("the round's error word: {r:?}")));
        }
        Ok(())
    }

    /// Clears an error that belongs to no lane. The worker calls it when every request has failed and no round is queued.
    pub fn reset_round_errors(&mut self, eng: &mut Engine) -> Result<()> {
        self.put_error(eng, 0)?;
        eng.sync_bounded(std::time::Duration::from_secs(30))?;
        self.driver.failed.clear();
        (self.driver.error, self.error_logged) = (0, 0);
        Ok(())
    }

    /// Nothing to clear: the device keeps no word of a lane's error, and the driver reports it once.
    pub fn clear_lane_error(&mut self, _lane: usize, _bits: u32) {}

    /// For the test of the worker's reset: the next round publishes an error that belongs to no lane.
    #[cfg(feature = "debug-poison")]
    pub fn debug_raise_round_error(&mut self, eng: &mut Engine) -> Result<()> {
        self.put_error(eng, dgx_spec::round::ERR_ROWS)
    }

    #[cfg(feature = "debug-poison")]
    pub fn census_arm(&mut self, _eng: &Engine, _lane: usize) {}

    /// Rounds that are launched and not seen as ended.
    pub fn in_flight(&self) -> u32 {
        self.in_flight
    }

    /// Rounds launched so far.
    pub fn rounds_launched(&self) -> u32 {
        self.launched
    }

    /// Nothing to switch: a prompt pass and a round have no mode in common.
    pub fn prefill_guard(&self, _eng: &mut Engine, _prefill: bool) {}
}

/// The body of the loop: which lanes get a block, the drafter's pass for that many, and the drafts into the round's state.
#[allow(clippy::too_many_arguments)]
fn draft(w: &Stream, inner: &Stream, d: &Drafting, plan: &Plan, turn: u64, (blocks, store): (&Function, &Function), bufs: &RoundBufs, n: i32, limit: u32) -> Result<()> {
    let at = |field: usize| bufs.at(field as u64);
    let (active, len, last) = (at(offset_of!(RoundState, active)), at(offset_of!(RoundState, len)), at(offset_of!(RoundState, last_token)));
    let (list, count, tokens, drafts) = (d.pass.list.device_ptr(), d.pass.count.device_ptr(), d.pass.tokens.device_ptr(), d.pass.drafts.device_ptr());
    let which = w.conditional_handle(0)?;
    let handle = which.0;
    let cfg = LaunchConfig::linear(1, k::BLOCKS_THREADS).with_pdl(true);
    // SAFETY: the arguments of `muse_draft_blocks`; the fields of the round's state and the pass's buffers live as long as the graph.
    unsafe { w.launch(blocks, &cfg, &mut args![active, len, last, n, limit, handle, list, count, tokens])? };
    for (i, body) in w.add_conditional(which, CondKind::Switch(k::LANES as u32 + 1))?.iter().enumerate() {
        // An own stream that captures nothing else; the body belongs to the graph under capture.
        inner.begin_capture_into(body)?;
        let r = if i > 0 { d.pass.run(inner, plan, &d.weighed, turn, &d.rings, i, k::places(i)) } else { Ok(()) };
        // The capture that was begun above ends also after an error, so that the outer one can end too.
        inner.end_capture_into()?;
        r?;
    }
    let (cap, total, n_drafts) = (at(offset_of!(RoundState, cap)), at(offset_of!(RoundState, emitted_total)), at(offset_of!(RoundState, n_drafts)));
    let (tok, ids, p) = (at(offset_of!(RoundState, draft_tok)), at(offset_of!(RoundState, draft_q_ids)), at(offset_of!(RoundState, draft_q_p)));
    let (room, ring) = (bufs.room.device_ptr(), bufs.draft_ring.device_ptr());
    let cfg = LaunchConfig::linear(1, k::STORE_THREADS).with_pdl(true);
    // SAFETY: the arguments of `muse_draft_store`; as above, and both host buffers have a place for every lane.
    Ok(unsafe { w.launch(store, &cfg, &mut args![list, count, drafts, n, cap, room, total, active, n_drafts, tok, ids, p, ring]) }?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_round_has_room_for_the_drafts() {
        assert_eq!([(1, 0), (8, 0), (1, 15), (2, 15), (4, 15), (8, 15)].map(|(l, d)| most_rows(l, d)), [1, 8, 16, 32, 64, 64]);
        // The head's rows fit into one launch from five sessions on, and the drafts are never fewer than an even share of the round.
        assert_eq!([1, 2, 3, 4, 5, 6, 7, 8].map(k::places), [15, 15, 15, 15, 12, 10, 9, 7]);
        for l in 1..=k::LANES {
            let (n, rows) = (k::places(l), most_rows(l, k::DRAFTS as u32));
            assert!(l * (1 + n) >= rows && (l < 5 || l * n <= 64), "{l} sessions");
        }
    }

    #[test]
    fn a_start_takes_only_a_token_of_the_vocabulary() {
        assert_eq!([0, VOCAB as u32 - 1].map(|t| last_of(&[7, t]).unwrap()), [0, VOCAB as i32 - 1]);
        for t in [VOCAB as u32, 1 << 31, u32::MAX] {
            assert!(last_of(&[7, t]).unwrap_err().to_string().contains(&t.to_string()), "{t}");
        }
        assert!(last_of(&[]).is_err());
        // Only the last one goes to the device.
        assert!(last_of(&[u32::MAX, 7]).is_ok());
    }

    /// Settings of the Qwen models' drafts change nothing in the host's side of a Muse round. The device's side needs a GPU: `muse_check8`.
    #[test]
    fn the_environment_does_not_change_the_driver() {
        let state = |d: &RoundDriver| {
            (d.adapt, d.max_depth, d.soft.is_none(), d.lane_cap.is_none(), d.caps_by_lanes.is_none(), d.ple_fifo.is_none(), d.tiers.bodies(), d.model.rows_cap, d.on.clone())
        };
        let plain = state(&driver(8, 0));
        assert_eq!(plain, (false, 0, true, true, true, true, (0..=8).collect(), 8, vec![false; 8]));
        let drafts = state(&driver(8, 15));
        assert_eq!((drafts.1, drafts.6.last(), drafts.7), (15, Some(&64), 64));
        let set = [("DGX_LANE_CAP", "on"), ("DGX_ROUND_ROWS", "48"), ("DGX_ROUND_PAD_MIN", "4"), ("DGX_COPY_FIRST", "255"), ("DGX_COPY", "1"), ("DGX_PLE_HISTORY_COPY", "1")];
        // SAFETY: no other test of this crate reads or writes the environment.
        set.iter().for_each(|(k, v)| unsafe { std::env::set_var(k, v) });
        // The variable has arrived: the shared driver takes it, and ours does not.
        let none = NgramHasher { multipliers: Default::default(), offsets: Default::default(), sizes: std::array::from_fn(|_| 1), eos: 0 };
        assert!(RoundDriver::for_lanes(none, 8, 0).lane_cap.is_some());
        assert_eq!((state(&driver(8, 0)), state(&driver(8, 15))), (plain, drafts));
        // SAFETY: as above.
        set.iter().for_each(|(k, _)| unsafe { std::env::remove_var(k) });
    }
}
