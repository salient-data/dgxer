//! Speculative rounds on the engine's forward: the round graph
//! of `dgx_spec::round` with this engine's target forward and the MTP draft
//! head (`dgx_spec::draft::DraftHead`), for one sequence.
//!
//! Per round, in one graph replay (see crates/spec/src/round.rs):
//!
//! ```text
//! round_prep; round_engine_inputs (tokens, GDN/QSA/PLE descriptors into the
//! engine's mapped input words); wait(PLE complete == 1)
//! SWITCH(R): the engine forward over R rows (spec mode: GDN deferred commit,
//!            no PLE wait or commit inside) -> lm_head top-64; sample_prep
//! sample_accept; round_commit; round_copy (copy drafts: a lane whose
//! last tokens recur earlier verifies the continuation instead of MTP drafts)
//! ple_commit(n_emitted); MTP catch-up over the accepted rows (SWITCH on their
//! count), its last row's top-64 = draft 0
//! WHILE: (pass > 0) MTP step on the last draft; sample_prep; draft pick; continue
//! round_publish
//! ```
//!
//! The host only launches graphs and polls ([`RoundDriver`]): emitted tokens,
//! PLE rows (next round's row 0 at accept, drafts as they are sampled, the
//! next round's rows when published) and depth caps.

use dgx_gpu::{CondKind, DeviceBuffer, GraphExec, LaunchConfig, Stream, WaitCond, args};
use dgx_kernels::names;
use dgx_spec::draft::DraftHead;
use dgx_spec::driver::RoundDriver;
use dgx_spec::round::{CopyRound, RoundBufs};
use dgx_spec::sample::SampleSeq;

use crate::copy_index::{CopyConfig, CopyIndex, copy_lanes_check, copy_max_lanes};
use crate::{Engine, Error, Result, VOCAB, XW};

fn gpu(e: dgx_gpu::Error) -> Error {
    Error::Gpu(e)
}

/// Seconds the host waits on stuck rounds before it fails with an error: [`SpecRound::generate`] without round
/// progress and while draining, and [`SpecRound::finish`] for the last PLE round. The default of [`round_watchdog`].
pub const ROUND_WATCHDOG_S: u64 = 10;
/// Seconds [`MultiRound::drain`] waits for the rounds in flight. The default of [`round_watchdog_long`].
pub const ROUND_WATCHDOG_LONG_S: u64 = 20;
/// Rounds [`MultiRound::pump`] keeps queued. The default of [`rounds_queued`].
pub const ROUNDS_QUEUED: u32 = 2;

/// `DGX_ROUND_WATCHDOG_S` seconds (at least 1), else [`ROUND_WATCHDOG_S`].
pub fn round_watchdog() -> std::time::Duration {
    std::time::Duration::from_secs(dgx_model::env_setting("DGX_ROUND_WATCHDOG_S", ROUND_WATCHDOG_S).max(1))
}

/// `DGX_ROUND_WATCHDOG_LONG_S` seconds (at least 1), else [`ROUND_WATCHDOG_LONG_S`].
pub fn round_watchdog_long() -> std::time::Duration {
    std::time::Duration::from_secs(dgx_model::env_setting("DGX_ROUND_WATCHDOG_LONG_S", ROUND_WATCHDOG_LONG_S).max(1))
}

/// [`MultiRound::queue`]'s initial value: `DGX_ROUNDS_QUEUED` (1 or 2), else [`ROUNDS_QUEUED`]. Not above 2: the
/// scheduler's page margin and the worker's context-end check cover two rounds ahead of what the host knows.
///
/// # Panics
/// On a value other than 1 or 2.
pub fn rounds_queued() -> u32 {
    let q = dgx_model::env_setting("DGX_ROUNDS_QUEUED", ROUNDS_QUEUED);
    assert!((1..=2).contains(&q), "DGX_ROUNDS_QUEUED={q}: expected 1 or 2");
    q
}

/// A draft depth the engine's forward serves: max_depth + 1 verify rows of one
/// sequence, at most [`Options::seq_rows`](crate::Options::seq_rows) (9 by default:
/// depth 8; MTP drafts up to 15).
fn check_depth(eng: &Engine, max_depth: u32) {
    assert!(
        max_depth as usize + 1 <= eng.opts.seq_rows && max_depth as usize <= dgx_spec::round::MAX_DRAFT,
        "draft depth {max_depth} needs {} rows of one sequence; the engine serves {} (Options::seq_rows)",
        max_depth + 1,
        eng.opts.seq_rows
    );
}

/// The catch-up's `round_catchup_x` launch: one block row per catch-up row the
/// graph may have. 32 for every graph of up to 32 rows;
/// a graph with padded tiers covers its max_rows, or rows past 32 would keep stale X.
fn catchup_x_grid(max_rows: usize) -> LaunchConfig {
    LaunchConfig { grid: (max_rows.max(32) as u32, X_ROW_BLOCKS, 1), ..LaunchConfig::linear(1, 256) }.with_pdl(true)
}

/// Grid y of the round kernels that copy an X row (round.cu round_gather_x, round_catchup_*): 256 channels a
/// block, so XW / 256 (40 for Qwen3.8).
const X_ROW_BLOCKS: u32 = (XW / 256) as u32;

/// The debug padding (DGX_ROUND_PAD_MIN) needs the engine's batched QSA: in
/// row-identity mode (`debug_qsa_row_launches`) the per-row attention launches
/// cover every row of the forward, and a padding row's descriptor would be stale.
fn check_padding(eng: &Engine, bufs: &RoundBufs) {
    assert!(
        bufs.pad_min == 0 || !eng.opts.debug_qsa_row_launches,
        "DGX_ROUND_PAD_MIN pads rounds with rows outside every sequence, which the row-identity mode's \
         per-row QSA launches do not skip: run the padding check without --exact"
    );
}

/// The copy index for `lanes` lanes (None with copy drafts off, `DGX_COPY=0`)
/// and the round graph's view of it; `seq_max` caps one lane's copied drafts.
fn copy_drafts(eng: &Engine, lanes: usize, seq_max: u32) -> Result<Option<(CopyIndex, CopyRound)>> {
    let cfg = CopyConfig::from_env()?;
    if !cfg.enabled {
        return Ok(None);
    }
    // Copy drafts run on at most copy_max_lanes lanes (default 32, the original limit; at most COPY_MAX_LANES, which
    // CopyIndex::new asserts). Refuse more here, at round setup (server start), so such an engine fails with an error
    // instead of a panic; at the default the condition and the text are the original refusal's.
    let max = copy_max_lanes();
    if max > 32 {
        eprintln!("dgxer: copy_max_lanes {max} (DGX_COPY_MAX_LANES): copy drafts on 33 to {max} lanes are not validated");
    }
    copy_lanes_check(lanes, max).map_err(Error::Other)?;
    if lanes > 32 {
        // Logged only above 32 lanes, which were refused before the 64-lane lift: no boot that ran before
        // gains a line.
        eprintln!(
            "dgxer: copy drafts on {lanes} lanes: {:.0} MiB of device memory for the copy index ({} tokens a lane, 2^{} buckets)",
            cfg.device_bytes(lanes, eng.opts.max_ctx) as f64 / (1u64 << 20) as f64,
            eng.opts.max_ctx,
            cfg.nb_log2
        );
    }
    let ix = CopyIndex::new(&eng.ctx, &eng.module, lanes, eng.opts.max_ctx, cfg)?;
    let (hist, table, hlen) = ix.ptrs();
    let width = cfg.width.min(seq_max).min(dgx_spec::round::MAX_DRAFT as u32);
    let wide = cfg.max_width.min(seq_max).min(dgx_spec::round::MAX_DRAFT as u32).max(width);
    let c = CopyRound { hist, table, hlen, ctx_max: eng.opts.max_ctx as u32, k: cfg.k as u32, nb_log2: cfg.nb_log2, width, c_min: cfg.c_min, seq_max, wide };
    Ok(Some((ix, c)))
}

/// One sequence decoded in speculative rounds.
pub struct SpecRound {
    pub bufs: RoundBufs,
    pub head: DraftHead,
    pub driver: RoundDriver,
    /// Copy drafts' index (None: off).
    pub copy: Option<CopyIndex>,
    exec: GraphExec,
    streams: [Stream; 4],
    in_flight: u32,
    launched: u32,
    _scratch: (DeviceBuffer<u16>, DeviceBuffer<u32>),
}

impl SpecRound {
    /// Prefills `prompt` (all but its last token) through the engine and the
    /// MTP head (whose KV then covers the prompt), then captures the round
    /// graph. Draft depth at most `max_depth` (< the engine's `seq_rows`: 8 by
    /// default, up to 15); `stop` is the draft loop's cumulative-probability threshold.
    pub fn new(eng: &mut Engine, mut head: DraftHead, prompt: &[u32], params: SampleSeq, max_depth: u32, stop: f32) -> Result<Self> {
        assert!(prompt.len() >= 2);
        check_depth(eng, max_depth);
        eng.reset()?;
        eng.spec = false;
        use_engine_pool(eng, &mut head)?;

        // Prefill: the engine commits the prompt; the MTP pairs X of position p
        // with the token at p + 1 for p = 0 .. n - 2, at position p (inputs shifted by one).
        let n = prompt.len();
        let chunk = eng.opts.max_rows.min(8);
        let mut p = 0;
        while p < n - 1 {
            let r = chunk.min(n - 1 - p);
            eng.step(&prompt[p..p + r], None)?;
            let next: Vec<i32> = prompt[p + 1..p + 1 + r].iter().map(|&t| t as i32).collect();
            head.tokens.copy_from_host(&next).map_err(gpu)?;
            head.qsa_seqs.copy_from_host(&[0, r as i32, p as i32, 0]).map_err(gpu)?;
            // head.x[..r] = the engine's X rows.
            let bytes = r * XW * 2;
            // SAFETY: both buffers hold at least `bytes`; the stream is idle.
            let r_ = unsafe { dgx_gpu::sys::cuMemcpyDtoD_v2(head.x.device_ptr(), eng.b.x.device_ptr(), bytes) };
            if r_ != dgx_gpu::sys::CUresult::CUDA_SUCCESS {
                return Err(Error::Other(format!("cuMemcpyDtoD: {r_:?}")));
            }
            let (tl, ti) = (head.top_logit.device_ptr(), head.top_id.device_ptr());
            unsafe { head.enqueue_rows(&eng.stream, r, 1, tl, ti).map_err(|e| Error::Other(e.to_string()))? };
            eng.sync()?;
            p += r;
        }

        Self::capture(eng, head, prompt, params, max_depth, stop)
    }

    /// [`new`](Self::new) for an engine that already holds `prompt[..n - 1]`
    /// from a layer-major prefill pass ([`Engine::prefill`], the serving path):
    /// runs the MTP layer's KV pass over that pass's rows
    /// ([`Engine::prefill_mtp_kv`]), then captures the round graph. The pass
    /// must cover the whole prefix (start at position 0).
    pub fn adopt(eng: &mut Engine, mut head: DraftHead, prompt: &[u32], params: SampleSeq, max_depth: u32, stop: f32) -> Result<Self> {
        use_engine_pool(eng, &mut head)?;
        let n = prompt.len();
        assert!(n >= 2);
        check_depth(eng, max_depth);
        match eng.prefill_x() {
            Some((_, rows)) if rows == n - 1 && eng.pos == n - 1 => {}
            other => return Err(Error::Other(format!("adopt: expected a finished prefill pass of {} rows from 0, have {:?} at position {}", n - 1, other.map(|o| o.1), eng.pos))),
        }
        eng.spec = false;
        eng.prefill_mtp_kv(&head.mtp_kv(), prompt[n - 1])?;
        eng.sync()?;
        Self::capture(eng, head, prompt, params, max_depth, stop)
    }

    /// [`adopt`](Self::adopt) with the MTP KV written by the decode kernels in
    /// 8-row steps over the pass's X rows (the reference for checking the layer-major pass)
    /// instead of the layer-major pass.
    pub fn adopt_chunked(eng: &mut Engine, mut head: DraftHead, prompt: &[u32], params: SampleSeq, max_depth: u32, stop: f32) -> Result<Self> {
        use_engine_pool(eng, &mut head)?;
        let n = prompt.len();
        let (xp, rows) = eng.prefill_x().ok_or_else(|| Error::Other("adopt_chunked: no finished prefill pass".into()))?;
        assert!(rows == n - 1 && eng.pos == n - 1);
        eng.spec = false;
        let mut p = 0;
        while p < n - 1 {
            let r = 8.min(n - 1 - p);
            let next: Vec<i32> = prompt[p + 1..p + 1 + r].iter().map(|&t| t as i32).collect();
            head.tokens.copy_from_host(&next).map_err(gpu)?;
            head.qsa_seqs.copy_from_host(&[0, r as i32, p as i32, 0]).map_err(gpu)?;
            // SAFETY: both buffers hold r rows; the stream is idle (synchronous copies).
            let r_ = unsafe { dgx_gpu::sys::cuMemcpyDtoD_v2(head.x.device_ptr(), xp + (p * XW * 2) as u64, r * XW * 2) };
            if r_ != dgx_gpu::sys::CUresult::CUDA_SUCCESS {
                return Err(Error::Other(format!("cuMemcpyDtoD: {r_:?}")));
            }
            let (tl, ti) = (head.top_logit.device_ptr(), head.top_id.device_ptr());
            unsafe { head.enqueue_rows(&eng.stream, r, 1, tl, ti).map_err(|e| Error::Other(e.to_string()))? };
            eng.sync()?;
            p += r;
        }
        Self::capture(eng, head, prompt, params, max_depth, stop)
    }

    /// Captures the round graph for a sequence whose engine state and MTP KV
    /// cover `prompt[..n - 1]`.
    fn capture(eng: &mut Engine, mut head: DraftHead, prompt: &[u32], params: SampleSeq, max_depth: u32, stop: f32) -> Result<Self> {
        assert!(eng.opts.max_rows > max_depth as usize, "engine max_rows must exceed the draft depth");
        check_depth(eng, max_depth);
        // The catch-up step runs up to max_depth + 1 rows of the sequence.
        head.seq_rows = eng.opts.seq_rows;
        let n = prompt.len();
        let ctx = eng.ctx.clone();
        let module = eng.module.clone();
        let f = |n: &std::ffi::CStr| module.function(n).map_err(gpu);
        let mut bufs = RoundBufs::new(&ctx, 1, VOCAB as i32).map_err(gpu)?;
        bufs.draft_step0_in_init = true;
        bufs.cand_src = (eng.b.top_logit.device_ptr(), eng.b.top_idx.device_ptr());
        // `stop` is the draft confidence stop (the draft head's top-1 probability).
        bufs.conf_stop = stop;
        bufs.max_rows = max_depth + 1;
        check_padding(eng, &bufs);
        bufs.reset(&[params], &[prompt[n - 1] as i32], &[(n - 1) as u32], &[max_depth], max_depth, 0.0).map_err(gpu)?;
        eng.spec = true;
        // Copy drafts: at most max_depth (the graph verifies max_depth + 1 rows).
        let copy = match copy_drafts(eng, 1, max_depth)? {
            Some((mut ix, c)) => {
                ix.start_lane(&eng.stream, 0, prompt)?;
                bufs.copy = Some(c);
                Some(ix)
            }
            None => None,
        };

        let streams = [Stream::new(&ctx)?, Stream::new(&ctx)?, Stream::new(&ctx)?, Stream::new(&ctx)?];
        let catch_branch = &streams[3];
        let xtmp = DeviceBuffer::<u16>::alloc(&ctx, 32 * XW).map_err(gpu)?;
        let mut zero = DeviceBuffer::<u32>::alloc(&ctx, 4).map_err(gpu)?;
        zero.memset_u8(0)?;

        let (inputs, prep_ple) = (f(names::ROUND_ENGINE_INPUTS)?, f(names::PLE_COMMIT)?);
        let ple_done = f(names::PLE_ROUND_DONE)?;
        let ple_tab = eng.ple.reader().table().device_ptr();
        let conf = f(names::ROUND_DRAFT_CONF)?;
        let (hl, hld) = (head.logits_ptr().0, head.logits_ptr().1 as i32);
        let (c_in, c_x, c_out, c_back, d_in) = (
            f(names::ROUND_CATCHUP_INPUTS)?,
            f(names::ROUND_CATCHUP_X)?,
            f(names::ROUND_CATCHUP_OUT)?,
            f(names::ROUND_CATCHUP_X_BACK)?,
            f(names::ROUND_DRAFT_INPUTS)?,
        );
        let st = bufs.state.device_ptr();
        let at = |off: usize| st + off as u64;
        let n_emitted = at(std::mem::offset_of!(dgx_spec::round::RoundState, n_emitted));
        let (h_tok, h_gdn, h_qsa, h_ple) = (eng.host.tokens.device_ptr(), eng.host.gdn_seqs.device_ptr(), eng.host.qsa_seqs.device_ptr(), eng.host.ple_seq.device_ptr());
        let complete = eng.ple.reader().table().complete_device_ptr();
        let (normed, hist, zp) = (eng.b.normed.device_ptr(), eng.b.hist.device_ptr(), zero.device_ptr());
        let (ex, ldx) = (eng.b.x.device_ptr(), XW as i32);
        let (hx, ht, hq, tl, ti, xt) = (head.x.device_ptr(), head.tokens.device_ptr(), head.qsa_seqs.device_ptr(), head.top_logit.device_ptr(), head.top_id.device_ptr(), xtmp.device_ptr());
        let (dl, di) = (bufs.dcand.0.device_ptr(), bufs.dcand.1.device_ptr());
        let one = LaunchConfig::linear(1, dgx_spec::round::MAX_SEQ as u32).with_pdl(true);
        let wide = LaunchConfig { grid: (1, X_ROW_BLOCKS, 1), ..LaunchConfig::linear(1, 256) }.with_pdl(true);
        let max_rows = (max_depth + 1) as usize;

        let graph = {
            let eng_ref: &Engine = eng;
            let head_ref = &head;
            bufs.capture(
                &eng_ref.module,
                [&streams[0], &eng_ref.stream, &streams[1], &streams[2]],
                max_rows,
                &mut |_, _| {},
                &mut |s| unsafe {
                    // Without PDL: the forward's descriptors are complete before anything after it starts.
                    s.launch(&inputs, &LaunchConfig::linear(1, dgx_spec::round::MAX_SEQ as u32), &mut args![st, h_tok, h_gdn, h_qsa, h_ple]).unwrap();
                    s.wait_value32(complete, 1, WaitCond::Eq).unwrap();
                },
                &mut |s, r| unsafe {
                    if r == 0 {
                        // No rows (every lane off): only release the round's (empty) PLE round.
                        s.launch(&ple_done, &LaunchConfig::linear(1, 32), &mut args![ple_tab, 0u32]).unwrap();
                        return;
                    }
                    // The engine launches on its own stream, which is this branch's capture stream.
                    eng_ref.launch_forward(r, &mut None).unwrap();
                },
                &mut |s| unsafe {
                    s.launch(&prep_ple, &LaunchConfig { grid: (1, (XW / 512) as u32, 1), ..LaunchConfig::linear(1, 256) }.with_pdl(true), &mut args![normed, zp, zp, n_emitted, hist]).unwrap();
                    let h = s.conditional_handle(0).unwrap();
                    let hh = h.0;
                    s.launch(&c_in, &one, &mut args![st, ht, hq, hh]).unwrap();
                    // Branch i catches up i rows (0: every lane off).
                    for (i, body) in s.add_conditional(h, CondKind::Switch(max_rows as u32 + 1)).unwrap().iter().enumerate().skip(1) {
                        catch_branch.begin_capture_into(body).unwrap();
                        catch_branch.launch(&c_x, &catchup_x_grid(max_rows), &mut args![st, ex, ldx, hx]).unwrap();
                        head_ref.enqueue_rows(catch_branch, i, 1, tl, ti).unwrap();
                        catch_branch.end_capture_into().unwrap();
                    }
                    s.launch(&c_out, &wide, &mut args![st, tl, ti, dl, di, hx, xt]).unwrap();
                    s.launch(&c_back, &wide, &mut args![xt, hx]).unwrap();
                    s.launch(&conf, &LaunchConfig::linear(1, 256).with_pdl(true), &mut args![st, hl, hld, 1i32]).unwrap();
                },
                &mut |s| unsafe {
                    s.launch(&d_in, &one, &mut args![st, ht, hq]).unwrap();
                    head_ref.enqueue_model(s, 1, dl, di).unwrap();
                    s.launch(&conf, &LaunchConfig::linear(1, 256).with_pdl(true), &mut args![st, hl, hld, 0i32]).unwrap();
                },
            )
            .map_err(gpu)?
        };
        let exec = graph.instantiate().map_err(gpu)?;
        exec.upload(&eng.stream)?;
        let hasher = eng.ple.hasher().clone();
        let mut driver = RoundDriver::new(hasher, vec![prompt.iter().map(|&t| t as i32).collect()], max_depth);
        driver.tiers = bufs.tiers();
        eng.ple.reader().submit_round(driver.first_round_rows()).map_err(|e| Error::Other(e.to_string()))?;
        Ok(Self { bufs, head, driver, copy, exec, streams, in_flight: 0, launched: 0, _scratch: (xtmp, zero) })
    }

    /// Runs rounds until `max_new` tokens past the prompt exist or `eos`
    /// appears; returns the generated tokens. Keeps two rounds queued.
    pub fn generate(&mut self, eng: &mut Engine, max_new: usize, eos: &[u32]) -> Result<Vec<u32>> {
        let prompt_len = self.driver.history[0].len();
        let t0 = std::time::Instant::now();
        let watchdog = round_watchdog();
        let mut last_progress = (0u32, std::time::Instant::now());
        loop {
            if self.driver.next_round != last_progress.0 {
                last_progress = (self.driver.next_round, std::time::Instant::now());
            } else if last_progress.1.elapsed() > watchdog {
                // Host-visible words only: a device read could queue behind the stuck graph.
                let t = eng.ple.reader().table();
                let log = self.bufs.log.as_slice();
                let r = self.driver.next_round as usize % dgx_spec::round::RING_DEPTH;
                let dring = self.bufs.draft_ring.as_slice();
                return Err(Error::Other(format!(
                    "round {} stalled after {:.1} s ({} launched): stamps of this round {:?}; draft ring header {}; \
                     PLE ready {} complete {} version {} consumed {} error {}; driver submitted {} rounds",
                    self.driver.next_round,
                    t0.elapsed().as_secs_f64(),
                    self.launched,
                    &log[r * 4..r * 4 + 3],
                    dring[self.bufs.n_seqs * dgx_spec::round::DRAFT_RING],
                    t.ready(),
                    t.is_complete(),
                    t.version(),
                    t.consumed(),
                    t.error(),
                    self.driver.submitted_rounds                )));
            }
            let dbg = std::env::var_os("DGX_ROUND_DEBUG").is_some() && self.launched < 12;

            let done = self.driver.poll(&mut self.bufs, Some(eng.ple.reader()));
            if self.driver.error != 0 {
                return Err(Error::Other(format!("speculative round: device error bits {:#x} (rows outside the captured graph)", self.driver.error)));
            }
            if dbg && !done.is_empty() {
                let t = eng.ple.reader().table();
                eprintln!("done {done:?} at {:.1} ms; PLE version {} consumed {} ready {} complete {}", t0.elapsed().as_secs_f64() * 1e3, t.version(), t.consumed(), t.ready(), t.is_complete());
            }
            self.in_flight -= done.len() as u32;
            let h = &self.driver.history[0];
            let new = &h[prompt_len..];
            if new.len() >= max_new || new.iter().any(|&t| eos.contains(&(t as u32))) {
                break;
            }
            while self.in_flight < 2 {
                if dbg {
                    eprintln!("launch round {}", self.launched + 1);
                }
                let tl = std::time::Instant::now();
                self.exec.launch(&self.streams[0])?;
                if dbg {
                    let t = eng.ple.reader().table();
                    eprintln!("  launched in {:.1} ms; PLE version {} consumed {} ready {} complete {}", tl.elapsed().as_secs_f64() * 1e3, t.version(), t.consumed(), t.ready(), t.is_complete());
                }
                self.in_flight += 1;
                self.launched += 1;
            }
            std::hint::spin_loop();
        }
        // Rounds still in flight wait on their PLE rows, which only this
        // thread submits: keep polling until they finish, then synchronise.
        let drain = std::time::Instant::now();
        while self.in_flight > 0 {
            let done = self.driver.poll(&mut self.bufs, Some(eng.ple.reader()));
            self.in_flight -= done.len() as u32;
            if drain.elapsed() > watchdog {
                return Err(Error::Other(format!("{} rounds did not drain", self.in_flight)));
            }
            std::hint::spin_loop();
        }
        self.streams[0].synchronize()?;
        let h = &self.driver.history[0];
        Ok(h[prompt_len..].iter().map(|&t| t as u32).collect())
    }

    pub fn rounds(&self) -> u32 {
        self.launched
    }

    /// Returns the draft head for the next sequence; the engine leaves
    /// speculation mode. The driver has already submitted the PLE rows of the
    /// round after the last one run: consume that round, so the reader serves
    /// the engine's next step.
    pub fn finish(self, eng: &mut Engine) -> Result<DraftHead> {
        eng.spec = false;
        let t = eng.ple.reader().table();
        // The driver submits one round past the last that ran: wait for it to
        // be published (complete), then release it on the GPU.
        let deadline = std::time::Instant::now() + round_watchdog();
        while t.is_complete() == 0 {
            if std::time::Instant::now() > deadline {
                return Err(Error::Other("the last submitted PLE round was never published".into()));
            }
            std::hint::spin_loop();
        }
        let (tab, n) = (t.device_ptr(), t.n_rows());
        let f = eng.module.function(names::PLE_ROUND_DONE)?;
        unsafe { self.streams[0].launch(&f, &LaunchConfig::linear(1, 32), &mut args![tab, n])? };
        self.streams[0].synchronize()?;
        Ok(self.head)
    }
}

impl Engine {
    /// One teacher-forced verify step in speculation mode, for scoring the
    /// speculative path's numerics (KL checks): `tokens` as verify rows (GDN
    /// deferred commit, replaying the previous step's `n_replay` rows first),
    /// every row then committed, as if all drafts were accepted. Eager.
    pub fn spec_forced_step(&mut self, tokens: &[u32], n_replay: usize) -> Result<crate::StepOut> {
        let r = tokens.len();
        self.prepare(tokens)?;
        self.host.gdn_seqs.as_mut_slice()[3] = n_replay as i32;
        self.spec = true;
        let complete = self.ple.reader().table().complete_device_ptr();
        let res = unsafe {
            (|| -> Result<()> {
                self.stream.wait_value32(complete, 1, WaitCond::Eq)?;
                self.launch_forward(r, &mut None)?;
                self.ple_commit(r)?;
                Ok(())
            })()
        };
        self.spec = false;
        res?;
        self.sync()?;
        self.pos += r;
        self.read_out(r)
    }
}

/// The MTP head over the last engine step's `r` rows: row i pairs the
/// target's X of position `p + i` with `next[i]` (the token at p + i + 1), at
/// position p + i. The head's top 64 per row land in `head.top_logit` / `top_id`.
/// Synchronous. Used by prefill and by teacher-forced checks of the draft head.
///
/// # Safety
/// `r` must be the engine's last step's row count (at most 16).
pub unsafe fn mtp_rows(eng: &Engine, head: &DraftHead, next: &[i32], p: usize, r: usize) -> Result<()> {
    // SAFETY: plain device copies into the head's own buffers.
    let up = |d: u64, b: &[u8]| -> Result<()> {
        let r_ = unsafe { dgx_gpu::sys::cuMemcpyHtoD_v2(d, b.as_ptr().cast(), b.len()) };
        if r_ != dgx_gpu::sys::CUresult::CUDA_SUCCESS {
            return Err(Error::Other(format!("cuMemcpyHtoD: {r_:?}")));
        }
        Ok(())
    };
    let tok: Vec<u8> = next.iter().flat_map(|t| t.to_le_bytes()).collect();
    up(head.tokens.device_ptr(), &tok)?;
    let seqs: Vec<u8> = [0i32, r as i32, p as i32, 0].iter().flat_map(|t| t.to_le_bytes()).collect();
    up(head.qsa_seqs.device_ptr(), &seqs)?;
    let r_ = unsafe { dgx_gpu::sys::cuMemcpyDtoD_v2(head.x.device_ptr(), eng.b.x.device_ptr(), r * XW * 2) };
    if r_ != dgx_gpu::sys::CUresult::CUDA_SUCCESS {
        return Err(Error::Other(format!("cuMemcpyDtoD: {r_:?}")));
    }
    let (tl, ti) = (head.top_logit.device_ptr(), head.top_id.device_ptr());
    unsafe { head.enqueue_rows(&eng.stream, r, 1, tl, ti).map_err(|e| Error::Other(e.to_string()))? };
    eng.sync()?;
    Ok(())
}

/// One MTP draft step from row `row` of the head's last output: the head's
/// multi-stream state of that row with `token` at `pos` (the round's draft
/// step 1 shape). Synchronous; for teacher-forced checks of the draft head.
///
/// # Safety
/// `row` must be a row of the head's last call.
pub unsafe fn mtp_step_from_row(eng: &Engine, head: &DraftHead, row: usize, token: i32, pos: usize) -> Result<()> {
    let cp = |dst: u64, src: u64, n: usize| -> Result<()> {
        let r_ = unsafe { dgx_gpu::sys::cuMemcpyDtoD_v2(dst, src, n) };
        if r_ != dgx_gpu::sys::CUresult::CUDA_SUCCESS {
            return Err(Error::Other(format!("cuMemcpyDtoD: {r_:?}")));
        }
        Ok(())
    };
    if row > 0 {
        cp(head.x.device_ptr(), head.x.device_ptr() + (row * XW * 2) as u64, XW * 2)?;
    }
    let up = |d: u64, b: &[u8]| -> Result<()> {
        let r_ = unsafe { dgx_gpu::sys::cuMemcpyHtoD_v2(d, b.as_ptr().cast(), b.len()) };
        if r_ != dgx_gpu::sys::CUresult::CUDA_SUCCESS {
            return Err(Error::Other(format!("cuMemcpyHtoD: {r_:?}")));
        }
        Ok(())
    };
    up(head.tokens.device_ptr(), &token.to_le_bytes())?;
    let seqs: Vec<u8> = [0i32, 1, pos as i32, 0].iter().flat_map(|t| t.to_le_bytes()).collect();
    up(head.qsa_seqs.device_ptr(), &seqs)?;
    let (tl, ti) = (head.top_logit.device_ptr(), head.top_id.device_ptr());
    unsafe { head.enqueue_rows(&eng.stream, 1, 1, tl, ti).map_err(|e| Error::Other(e.to_string()))? };
    eng.sync()?;
    Ok(())
}

/// Points the head's MTP KV at the engine's MTP page pool (the current lane's
/// table row and ring) when the engine has one, so the prompt pass
/// ([`Engine::prefill_mtp_kv`]) and the head share it.
fn use_engine_pool(eng: &Engine, head: &mut DraftHead) -> Result<()> {
    if let Some((kv, ck, ring, table, tw)) = eng.mtp_kv_ptrs() {
        head.use_kv_pool(kv, ck, ring, table, tw as usize);
    }
    if let Some(e) = eng.rope_entries() {
        head.use_rope_entries(&eng.module, e + (eng.lane * 16) as u64).map_err(|e| Error::Other(e.to_string()))?;
    }
    Ok(())
}

/// Device address of the engine's X rows after a step ([r][XW] BF16), for the
/// MTP-over-prompt measurements.
pub fn step_x_ptr(eng: &Engine) -> u64 {
    eng.b.x.device_ptr()
}

/// MultiRound's draft depth while two or more lanes run: the single-lane depth,
/// with the 0.7 confidence stop deciding how deep each lane drafts. A round that
/// would verify more rows than the graph covers (32; DGX_ROUND_ROWS 48 or 64) has
/// its deepest lanes' last drafts dropped by round_lanes.
///
/// Why the batch depth equals the single-lane depth: on prose, the
/// confidence stop keeps drafts short, so a deeper limit changes little
/// there. On copy-heavy text, drafts are almost always right, so deeper
/// drafts commit more tokens per lane-round. Verifying 32 rows costs only
/// moderately more than verifying 16, so the deeper limit pays for itself
/// on such text. On a workload with little copying, the limit matters less,
/// because the confidence stop already ends most drafts there
/// early.
pub const BATCH_DEPTH: u32 = SINGLE_DEPTH;

/// How each lane drafts while two or more lanes run: up to `depth` drafts,
/// stopped early by the draft confidence stop at `conf_stop` (None: the
/// single-lane threshold; Some(0.0): no stop).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BatchDraft {
    pub depth: u32,
    pub conf_stop: Option<f32>,
}

/// MultiRound's drafting rule while two or more lanes run.
pub const BATCH: BatchDraft = BatchDraft { depth: BATCH_DEPTH, conf_stop: None };

/// MultiRound's defaults for one lane (measured with one lane running):
/// depth 8 with the draft-head confidence stop at 0.7 gives +4% on prose and
/// +16% on copy-heavy prompts against depth 4 with the cost model.
pub const SINGLE_DEPTH: u32 = 8;
pub const CONF_STOP: f32 = 0.7;

/// What [`MultiRound::poll`] saw: per lane, tokens emitted since the last
/// poll, and the last mailbox op the device has applied.
#[derive(Debug, Default, Clone)]
pub struct LaneEvents {
    pub tokens: Vec<Vec<u32>>,
    pub applied: u32,
    /// Rounds that finished in this poll.
    pub rounds: Vec<u32>,
    /// Per lane, per token in `tokens`: its logprob (NaN if outside its row's
    /// top 64) and the 20 most likely tokens with their logprobs.
    pub logprobs: Vec<Vec<(f32, Vec<(u32, f32)>)>>,
    /// Device error bits (dgx_spec::round::ERR_*). Nonzero means a round ran
    /// without its forward or catch-up: its tokens are wrong. Stop serving.
    pub error: u32,
    /// Per-lane device error bits (`dgx_spec::round::LERR_*`): (lane index, bits), one entry per
    /// lane with a bit set; empty when no lane failed. The host fails that lane's request and
    /// keeps the others ([`error`](Self::error) is for errors with no lane).
    pub lane_error: Vec<(usize, u32)>,
}

/// Every lane of the engine (`Options::lanes`) decoded in shared speculative
/// rounds: one graph, captured once, runs all lanes' verify rows in
/// one forward ([`Engine::launch_forward_seqs`], lane s = sequence s), then
/// the MTP catch-up and draft loop over the lanes that run (the loop's head
/// rows compacted, a SWITCH on their count). Lanes start and stop through
/// the round mailbox ([`start`](Self::start), [`stop`](Self::stop)); an off
/// lane has no rows. The graph launches on the engine stream, so a lane's
/// layer-major prefill ([`Engine::prefill_begin`] .. [`Engine::prefill_mtp_kv`])
/// can run between rounds, with its PLE rows handed over in launch order
/// ([`push_prefill_ple`](Self::push_prefill_ple)) and its START gated on the
/// stream behind it.
pub struct MultiRound {
    pub bufs: RoundBufs,
    pub head: DraftHead,
    pub driver: RoundDriver,
    /// Copy drafts' index (None: off); [`start`](Self::start) indexes a lane's prompt.
    pub copy: Option<CopyIndex>,
    exec: GraphExec,
    _streams: [Stream; 4],
    lanes: usize,
    in_flight: u32,
    launched: u32,
    /// Ops the device has applied, as last published.
    pub applied: u32,
    /// The device error bits `poll` last logged (0 after [`reset_round_errors`](Self::reset_round_errors)).
    error_logged: u32,
    /// Per lane: started and not stopped (host view).
    running: Vec<bool>,
    /// Per lane: the next start is grammar-constrained.
    constrained: Vec<bool>,
    /// Rounds [`pump`](Self::pump) keeps queued (default 2). 1 when every graph
    /// launch blocks until the graph ends, as under compute-sanitizer: a queued
    /// round waits for PLE rows the host submits only when it polls.
    pub queue: u32,
    _scratch: (DeviceBuffer<u16>, DeviceBuffer<u32>),
    /// Census (debug-poison builds only): armed by the worker's poison hook.
    #[cfg(feature = "debug-poison")]
    pub census: Option<Census>,
    /// Test builds only: [`poll`](Self::poll) waits up to this long between taking a round's tokens and reading `applied`,
    /// until the next round in flight has published, as if the host thread stood still there.
    #[cfg(feature = "debug-poison")]
    pub hold_poll: Option<std::time::Duration>,
    /// Test builds only: polls in which the next round published during that wait.
    #[cfg(feature = "debug-poison")]
    pub held_polls: u32,
}

/// Census (feature `debug-poison`): what the round graph computed for one lane, with no host sync. After each
/// round's graph launch, [`MultiRound::pump_max`] enqueues stream-ordered copies of the round's row count and row ->
/// sequence map (RoundState), `sample_prep`'s rows (SampleRow), lm_head's top-64 (top_logit, top_idx) and the lm_head
/// input rows (block_in), and the lane's layer-0 GDN state, into pinned host memory, one slot per round (SLOTS deep).
/// Opt-in: the worker arms it only with DGX_DEBUG_POISON_CENSUS=1; a census error is logged and disarms it, never
/// failing a round or a lane. Rows are capped at min(max_rows, MAX_ROWS). Round t's copies are ordered before
/// round t + 1's graph, so [`MultiRound::poll`] reads round t's slot once round t + 1 has finished: nothing waits. Each
/// finished round also gets a ring line for the lane (its ring status and tokens, read where the driver reads them, and
/// the driver's non-finite list before the host takes it). Prints at most ROUNDS recorded rounds, then disarms.
#[cfg(feature = "debug-poison")]
pub struct Census {
    pub lane: usize,
    left: u32,
    rows: usize,
    hid: usize,
    slot_round: [u32; Census::SLOTS],
    hdr: dgx_gpu::HostBuffer<u32>,
    srow: dgx_gpu::HostBuffer<dgx_spec::sample::SampleRow>,
    top: dgx_gpu::HostBuffer<f32>,
    tidx: dgx_gpu::HostBuffer<u32>,
    lmin: dgx_gpu::HostBuffer<u16>,
    /// The lane's layer-0 GDN state (BF16, GDN_STATE per slot): the poison hook's target.
    gdn: dgx_gpu::HostBuffer<u16>,
}

#[cfg(feature = "debug-poison")]
impl Census {
    const SLOTS: usize = 8;
    const ROUNDS: u32 = 12;

    fn new(eng: &Engine, lane: usize) -> Result<Self> {
        // Rows: no more than RoundState::row_seq and sample_prep's rows hold (MAX_ROWS), nor than the engine's
        // top_logit / top_idx / block_in hold (max_rows).
        let (r, hid) = (eng.opts.max_rows.min(dgx_spec::round::MAX_ROWS), crate::HID);
        Ok(Self {
            lane,
            left: Self::ROUNDS,
            rows: r,
            hid,
            slot_round: [0; Self::SLOTS],
            hdr: dgx_gpu::HostBuffer::alloc_zeroed(&eng.ctx, Self::SLOTS * (1 + r))?,
            srow: dgx_gpu::HostBuffer::alloc_zeroed(&eng.ctx, Self::SLOTS * r)?,
            top: dgx_gpu::HostBuffer::alloc_zeroed(&eng.ctx, Self::SLOTS * r * crate::LM_TOPK)?,
            tidx: dgx_gpu::HostBuffer::alloc_zeroed(&eng.ctx, Self::SLOTS * r * crate::LM_TOPK)?,
            lmin: dgx_gpu::HostBuffer::alloc_zeroed(&eng.ctx, Self::SLOTS * r * hid)?,
            gdn: dgx_gpu::HostBuffer::alloc_zeroed(&eng.ctx, Self::SLOTS * crate::GDN_STATE)?,
        })
    }

    /// Enqueues round `t`'s copies on the engine stream, right after its graph launch.
    fn record(&mut self, eng: &Engine, bufs: &RoundBufs, t: u32) -> Result<()> {
        use dgx_gpu::sys::{CUresult::CUDA_SUCCESS, cuMemcpyDtoDAsync_v2};
        use dgx_spec::round::RoundState;
        let (r, s) = (self.rows, (t as usize) % Self::SLOTS);
        self.slot_round[s] = t;
        let tk = crate::LM_TOPK;
        let srow_b = std::mem::size_of::<dgx_spec::sample::SampleRow>();
        let hdr = self.hdr.device_ptr() + (s * (1 + r) * 4) as u64;
        let g = crate::GDN_STATE;
        let copies: [(u64, u64, usize); 7] = [
            (self.gdn.device_ptr() + (s * g * 2) as u64, eng.st.gdn_state.device_ptr() + (self.lane * g * 2) as u64, g * 2),
            (hdr, bufs.at(std::mem::offset_of!(RoundState, rows) as u64), 4),
            (hdr + 4, bufs.at(std::mem::offset_of!(RoundState, row_seq) as u64), r * 4),
            (self.srow.device_ptr() + (s * r * srow_b) as u64, bufs.rows_ptr(), r * srow_b),
            (self.top.device_ptr() + (s * r * tk * 4) as u64, eng.b.top_logit.device_ptr(), r * tk * 4),
            (self.tidx.device_ptr() + (s * r * tk * 4) as u64, eng.b.top_idx.device_ptr(), r * tk * 4),
            (self.lmin.device_ptr() + (s * r * self.hid * 2) as u64, eng.b.block_in.device_ptr(), r * self.hid * 2),
        ];
        for (dst, src, n) in copies {
            // SAFETY: mapped pinned host memory and live device buffers of at least `n` bytes, stream-ordered.
            let rc = unsafe { cuMemcpyDtoDAsync_v2(dst, src, n, eng.stream.raw()) };
            if rc != CUDA_SUCCESS {
                return Err(Error::Other(format!("census copy: {rc:?}")));
            }
        }
        Ok(())
    }

    /// NaN, -Inf, +Inf, finite, finite distinct, finite min and max.
    fn spread(v: impl Iterator<Item = f32>) -> String {
        let (mut nan, mut ninf, mut pinf, mut fin) = (0usize, 0usize, 0usize, Vec::new());
        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        for x in v {
            if x.is_nan() {
                nan += 1;
            } else if x == f32::NEG_INFINITY {
                ninf += 1;
            } else if x == f32::INFINITY {
                pinf += 1;
            } else {
                fin.push(x.to_bits());
                lo = lo.min(x);
                hi = hi.max(x);
            }
        }
        let n = fin.len();
        fin.sort_unstable();
        fin.dedup();
        format!("NaN {nan}, -Inf {ninf}, +Inf {pinf}, finite {n}, finite distinct {}, finite min {lo:e}, finite max {hi:e}", fin.len())
    }

    /// Prints round `t`'s slot (its copies are complete: a later round has finished).
    fn report(&mut self, t: u32) {
        let (r, s) = (self.rows, (t as usize) % Self::SLOTS);
        if self.slot_round[s] != t || self.left == 0 {
            return;
        }
        self.left -= 1;
        let hdr = &self.hdr.as_slice()[s * (1 + r)..(s + 1) * (1 + r)];
        let n = (hdr[0] as usize).min(r);
        let mine: Vec<usize> = (0..n).filter(|&i| hdr[1 + i] as i32 == self.lane as i32).collect();
        let g = crate::GDN_STATE;
        let gnan = self.gdn.as_slice()[s * g..(s + 1) * g].iter().filter(|&&b| b & 0x7f80 == 0x7f80 && b & 0x007f != 0).count();
        eprintln!("debug-poison census: round {t} lane {}: {n} rows in the round; lane rows {mine:?}; layer-0 GDN state NaN {gnan} of {g}", self.lane);
        let tk = crate::LM_TOPK;
        for &i in &mine {
            let d = &self.srow.as_slice()[s * r + i];
            let top = &self.top.as_slice()[(s * r + i) * tk..(s * r + i + 1) * tk];
            let ids = &self.tidx.as_slice()[(s * r + i) * tk..(s * r + i + 1) * tk];
            let x = &self.lmin.as_slice()[(s * r + i) * self.hid..(s * r + i + 1) * self.hid];
            eprintln!(
                "debug-poison census: round {t} lane {} row {i}: mode {} status {} argmax {}; top0 {} {:e}; top-64 {}; lm_in {}",
                self.lane,
                d.mode,
                d.status,
                d.argmax,
                ids[0],
                top[0],
                Self::spread(top.iter().copied()),
                Self::spread(x.iter().map(|&b| f32::from_bits((b as u32) << 16)))
            );
        }
    }
}

impl MultiRound {
    /// Census (debug-poison builds): arms the census for `lane` (the worker's poison hook calls it). Never fails
    /// the caller: a diagnostic must not change the outcome, so an allocation error is logged and the census stays off.
    #[cfg(feature = "debug-poison")]
    pub fn census_arm(&mut self, eng: &Engine, lane: usize) {
        match Census::new(eng, lane) {
            Ok(c) => {
                eprintln!("debug-poison census: armed for lane {lane} ({} rounds, {} slots, rows {})", Census::ROUNDS, Census::SLOTS, c.rows);
                self.census = Some(c);
            }
            Err(e) => eprintln!("debug-poison census: NOT armed for lane {lane}: {e}"),
        }
    }

    /// Captures the round graph for all lanes, every lane off. The engine must
    /// have the MTP pool and `max_rows >= lanes x (max_depth + 1)`.
    pub fn new(eng: &mut Engine, head: DraftHead, max_depth: u32, stop: f32) -> Result<Self> {
        Self::new_batch(eng, head, max_depth, BATCH, stop)
    }

    /// [`new`](Self::new) with the depth cap for two or more lanes on (and the
    /// confidence stop for them as for one lane).
    pub fn new_with(eng: &mut Engine, head: DraftHead, max_depth: u32, batch_depth: u32, stop: f32) -> Result<Self> {
        Self::new_batch(eng, head, max_depth, BatchDraft { depth: batch_depth, conf_stop: None }, stop)
    }

    /// [`new`](Self::new) with the drafting rule for two or more lanes on.
    pub fn new_batch(eng: &mut Engine, mut head: DraftHead, max_depth: u32, batch: BatchDraft, stop: f32) -> Result<Self> {
        let lanes = eng.opts.lanes;
        let batch_depth = batch.depth;
        // Depth: `max_depth` while one lane runs, `batch.depth` from two lanes on. The
        // rows a round can verify: on x (cap + 1) for every lane count, and the
        // round after a second lane joins (the first still at max_depth). Beyond the
        // engine's rows, round_prep drops the deepest lanes' last drafts until a round fits.
        let cap_for = |on: usize| if on <= 1 { max_depth } else { max_depth.min(batch_depth) } as usize;
        // Copy drafts: up to the engine's rows per sequence - 1 for a lane, within
        // the rows the other lanes leave (round_copy splits them).
        let copy = copy_drafts(eng, lanes, (eng.opts.seq_rows - 1) as u32)?;
        let copy_rows = copy.as_ref().map_or(0, |(_, c)| c.wide as usize + lanes);
        let want = (1..=lanes).map(|on| on * (cap_for(on) + 1)).chain([max_depth as usize + lanes, copy_rows]).max().unwrap();
        // DGX_ROUND_ROWS: 32 by default; 48 or 64 add the padded row tiers
        // (dgx_spec::round::RowTiers), if the engine has the rows and the head the sequences.
        let round_rows = dgx_spec::round::round_rows_env();
        let max_rows = want.min(eng.opts.max_rows).min(round_rows);
        assert!(
            head.max_seqs() >= max_rows,
            "the draft head's catch-up covers {} rows; the round verifies up to {max_rows} (DGX_ROUND_ROWS {round_rows})",
            head.max_seqs()
        );
        check_depth(eng, max_depth);
        head.seq_rows = eng.opts.seq_rows;
        head.reserve_pieces(lanes).map_err(|e| Error::Other(format!("draft head pieces for {lanes} lanes: {e}")))?;
        // rc48-l64: every lane needs its own row; drafts beyond the cap are not needed at setup. round_lanes applies a
        // START (n_drafts 0) and then trims drafts until the next round fits rnd_cap (kernels/round.cu round_lanes, the
        // cap_rows loop), before round_publish and the next round_prep's RND_ERR_ROWS check, so with lanes <= max_rows a
        // lane at max_depth plus joining lanes always fits. (rc48: max_depth + lanes <= max_rows.)
        assert!(
            lanes <= max_rows,
            "{lanes} lanes, depth {max_depth} (batch {batch_depth}): a round verifies up to {max_rows} rows, under one per lane; the engine has {}",
            eng.opts.max_rows
        );
        eng.lane = 0;
        let (kv, ck, ring, table, tw) = eng.mtp_kv_ptrs().ok_or_else(|| Error::Other("MultiRound needs the engine's MTP pool".into()))?;
        // Lane 0's table row and ring are the bases: sequence s = lane s.
        head.use_kv_pool(kv, ck, ring, table, tw as usize);
        if let Some(e) = eng.rope_entries() {
            head.use_rope_entries(&eng.module, e).map_err(|e| Error::Other(e.to_string()))?;
        }
        eng.ple.defer = true;
        let ctx = eng.ctx.clone();
        let module = eng.module.clone();
        let f = |n: &std::ffi::CStr| module.function(n).map_err(gpu);
        let mut bufs = RoundBufs::new(&ctx, lanes, VOCAB as i32).map_err(gpu)?;
        bufs.draft_step0_in_init = true;
        bufs.cand_src = (eng.b.top_logit.device_ptr(), eng.b.top_idx.device_ptr());
        bufs.lse_src = eng.b.lse.device_ptr();
        bufs.full_src = eng.b.logits.device_ptr();
        // `stop` is the draft confidence stop (the draft head's top-1 probability).
        bufs.conf_stop = stop;
        bufs.max_rows = max_rows as u32;
        check_padding(eng, &bufs);
        bufs.reset_lanes(max_depth, 0.0).map_err(gpu)?;
        bufs.copy = copy.as_ref().map(|(_, c)| *c);
        let copy = copy.map(|(ix, _)| ix);
        eng.spec = true;

        let streams = [Stream::new(&ctx)?, Stream::new(&ctx)?, Stream::new(&ctx)?, Stream::new(&ctx)?];
        // The compacted draft rows (one per running lane, round_catchup_out_rows): every lane, up to MAX_SEQ.
        let xtmp = DeviceBuffer::<u16>::alloc(&ctx, dgx_spec::round::MAX_SEQ.max(32) * XW).map_err(gpu)?;
        let mut commit_in = DeviceBuffer::<u32>::alloc(&ctx, 3 * lanes).map_err(gpu)?;
        commit_in.memset_u8(0)?;

        let (inputs, ple_commit, commit_inputs) = (f(names::ROUND_ENGINE_INPUTS)?, f(names::PLE_COMMIT)?, f(names::ROUND_PLE_COMMIT_INPUTS)?);
        let ple_done = f(names::PLE_ROUND_DONE)?;
        let ple_tab = eng.ple.reader().table().device_ptr();
        let conf = f(names::ROUND_DRAFT_CONF)?;
        let (hl, hld) = (head.logits_ptr().0, head.logits_ptr().1 as i32);
        // The draft loop runs the head over the running lanes' rows only (compacted: lane s
        // at its rank among them), the catch-up leaving their states in that order.
        let (c_in, c_x, c_out, c_back, d_in, d_out) = (
            f(names::ROUND_CATCHUP_INPUTS)?,
            f(names::ROUND_CATCHUP_X)?,
            f(names::ROUND_CATCHUP_OUT_ROWS)?,
            f(names::ROUND_CATCHUP_X_BACK)?,
            f(names::ROUND_DRAFT_INPUTS_ROWS)?,
            f(names::ROUND_DRAFT_OUT_ROWS)?,
        );
        let st = bufs.state.device_ptr();
        let (h_tok, h_gdn, h_qsa, h_ple) = (eng.host.tokens.device_ptr(), eng.host.gdn_seqs.device_ptr(), eng.host.qsa_seqs.device_ptr(), eng.host.ple_seq.device_ptr());
        let complete = eng.ple.reader().table().complete_device_ptr();
        let (normed, hist) = (eng.b.normed.device_ptr(), eng.b.hist.device_ptr());
        let ci = commit_in.device_ptr();
        let (srs, slot, crows) = (ci, ci + (lanes * 4) as u64, ci + (2 * lanes * 4) as u64);
        let (ex, ldx) = (eng.b.x.device_ptr(), XW as i32);
        let (hx, ht, hq, tl, ti, xt) = (head.x.device_ptr(), head.tokens.device_ptr(), head.qsa_seqs.device_ptr(), head.top_logit.device_ptr(), head.top_id.device_ptr(), xtmp.device_ptr());
        let (dl, di) = (bufs.dcand.0.device_ptr(), bufs.dcand.1.device_ptr());
        // One thread per lane (kernels/round.cu: "Grid 1 x RND_MAX_SEQ").
        let one = LaunchConfig::linear(1, dgx_spec::round::MAX_SEQ as u32).with_pdl(true);
        let per_lane = LaunchConfig { grid: (lanes as u32, X_ROW_BLOCKS, 1), ..LaunchConfig::linear(1, 256) }.with_pdl(true);

        let graph = {
            let eng_ref: &Engine = eng;
            let head_ref = &head;
            bufs.capture(
                &eng_ref.module,
                [&streams[0], &eng_ref.stream, &streams[1], &streams[2]],
                max_rows,
                &mut |_, _| {},
                &mut |s| unsafe {
                    // Without PDL: the forward's descriptors are complete before anything after it starts.
                    s.launch(&inputs, &LaunchConfig::linear(1, dgx_spec::round::MAX_SEQ as u32), &mut args![st, h_tok, h_gdn, h_qsa, h_ple]).unwrap();
                    s.wait_value32(complete, 1, WaitCond::Eq).unwrap();
                },
                &mut |s, r| unsafe {
                    if r == 0 {
                        // Every lane off: only release the round's (empty) PLE round.
                        s.launch(&ple_done, &LaunchConfig::linear(1, 32), &mut args![ple_tab, 0u32]).unwrap();
                        return;
                    }
                    eng_ref.launch_forward_seqs(r, lanes).unwrap();
                },
                &mut |s| unsafe {
                    // The PLE history of each lane's accepted rows, then the MTP catch-up over them.
                    s.launch(&commit_inputs, &one, &mut args![st, ci]).unwrap();
                    let g = LaunchConfig { grid: (lanes as u32, (XW / 512) as u32, 1), ..LaunchConfig::linear(1, 256) }.with_pdl(true);
                    s.launch(&ple_commit, &g, &mut args![normed, srs, slot, crows, hist]).unwrap();
                    let h = s.conditional_handle(0).unwrap();
                    let hh = h.0;
                    s.launch(&c_in, &one, &mut args![st, ht, hq, hh]).unwrap();
                    // Branch i catches up i rows over all lanes (0: every lane off).
                    for (i, body) in s.add_conditional(h, CondKind::Switch(max_rows as u32 + 1)).unwrap().iter().enumerate().skip(1) {
                        let b = &streams[3];
                        b.begin_capture_into(body).unwrap();
                        b.launch(&c_x, &catchup_x_grid(max_rows), &mut args![st, ex, ldx, hx]).unwrap();
                        head_ref.enqueue_rows(b, i, lanes, tl, ti).unwrap();
                        b.end_capture_into().unwrap();
                    }
                    s.launch(&c_out, &per_lane, &mut args![st, tl, ti, dl, di, hx, xt]).unwrap();
                    s.launch(&c_back, &per_lane, &mut args![xt, hx]).unwrap();
                    s.launch(&conf, &LaunchConfig::linear(lanes as u32, 256).with_pdl(true), &mut args![st, hl, hld, 1i32]).unwrap();
                },
                &mut |s| unsafe {
                    // A draft step costs what the running lanes need: d_in sets the SWITCH to their
                    // count K, and branch K runs the head over K rows (0: every lane off, no step).
                    let h = s.conditional_handle(0).unwrap();
                    let hh = h.0;
                    s.launch(&d_in, &one, &mut args![st, ht, hq, hh]).unwrap();
                    for (k, body) in s.add_conditional(h, CondKind::Switch(lanes as u32 + 1)).unwrap().iter().enumerate().skip(1) {
                        let b = &streams[3];
                        b.begin_capture_into(body).unwrap();
                        head_ref.enqueue_rows(b, k, lanes, tl, ti).unwrap();
                        b.end_capture_into().unwrap();
                    }
                    // Back to lane order: dcand[s] and conf[s] from row k of lane s.
                    s.launch(&d_out, &LaunchConfig::linear(lanes as u32, 256).with_pdl(true), &mut args![st, hl, hld, tl, ti, dl, di]).unwrap();
                },
            )
            .map_err(gpu)?
        };
        let exec = graph.instantiate().map_err(gpu)?;
        // Upload before the first launch, which could otherwise block (GraphExec::upload).
        exec.upload(&eng.stream)?;
        let mut driver = RoundDriver::for_lanes(eng.ple.hasher().clone(), lanes, max_depth);
        // Padded rounds: PLE rows padded to the forward's rows; the cost model may plan rounds up to max_rows.
        driver.tiers = bufs.tiers();
        driver.model.rows_cap = max_rows.max(dgx_spec::round::DEFAULT_ROWS);
        // One lane: max_depth with the confidence stop (or the cost model without
        // one); two or more: `batch` (its cap word).
        driver.adapt = !(stop > 0.0);
        let batch_word = dgx_spec::round::cap_word(max_depth.min(batch_depth), batch.conf_stop);
        driver.caps_by_lanes = Some((0..=lanes).map(|on| if on <= 1 { if stop > 0.0 { max_depth } else { 0 } } else { batch_word }).collect());
        Ok(Self { bufs, head, driver, copy, exec, _streams: streams, lanes, in_flight: 0, launched: 0, applied: 0, error_logged: 0, running: vec![false; lanes], constrained: vec![false; lanes], queue: rounds_queued(), _scratch: (xtmp, commit_in),
            #[cfg(feature = "debug-poison")]
            census: None,
            #[cfg(feature = "debug-poison")]
            hold_poll: None,
            #[cfg(feature = "debug-poison")]
            held_polls: 0,
        })
    }

    pub fn lanes(&self) -> usize {
        self.lanes
    }

    /// After `prefill_begin` of a lane's pass: hands the pass's PLE rows to the
    /// round driver, which submits them in launch order.
    pub fn push_prefill_ple(&mut self, eng: &mut Engine) {
        for rows in eng.ple.take_deferred() {
            self.driver.push_rows(rows);
        }
        self.driver.flush(eng.ple.reader());
    }

    /// Starts `lane` once its state covers `tokens[..n - 1]` (every prefill pass
    /// and its MTP pass enqueued): the next round after the stream passes this
    /// point runs `tokens[n - 1]` at position n - 1. Returns the op's seq.
    pub fn start(&mut self, eng: &Engine, lane: usize, tokens: &[u32], params: SampleSeq, cap: u32) -> Result<u32> {
        // One token is a lane with nothing prefilled: its token runs at position 0 (len 0),
        // with no MTP pairs yet; the catch-up after the first round writes them (RC47 item 3).
        assert!(lane < self.lanes && !tokens.is_empty());
        let n = tokens.len();
        let last_token = first_round_token(tokens)?;
        let mut caps: Vec<u32> = self.bufs.caps.as_slice()[..self.lanes].to_vec();
        caps[lane] = cap.min(self.driver.max_depth);
        self.bufs.set_caps(&caps);
        let constrained = self.constrained[lane];
        // A constrained lane's mask is stale until the host publishes the first one.
        unsafe { std::ptr::write_volatile(&mut self.bufs.mask_seq.as_mut_slice()[lane], 0) };
        let op = dgx_spec::round::LaneOp {
            op: dgx_spec::round::OP_START | if constrained { dgx_spec::round::OP_CONSTRAINED } else { 0 },
            lane: lane as u32,
            state_slot: lane as u32,
            ple_slot: lane as u32,
            page_row: lane as u32,
            len: (n - 1) as u32,
            last_token,
            cap,
            top_k: params.top_k,
            temperature: params.temperature,
            top_p: params.top_p,
            min_p: params.min_p,
            gate: 1,
            seed: params.seed,
            ..Default::default()
        };
        // The lane's copy index, in stream order before the gate (so before the
        // round that starts the lane appends to it).
        if let Some(ix) = self.copy.as_mut() {
            ix.start_lane(&eng.stream, lane, tokens)?;
        }
        let seq = self.bufs.post(op);
        // The gate opens when the stream reaches this point, behind the lane's prefill.
        let r = unsafe { dgx_gpu::sys::cuStreamWriteValue32_v2(eng.stream.raw(), self.bufs.gate.device_ptr() + (lane * 4) as u64, seq, 0) };
        if r != dgx_gpu::sys::CUresult::CUDA_SUCCESS {
            return Err(Error::Other(format!("cuStreamWriteValue32: {r:?}")));
        }
        self.driver.lane_started(lane, seq, tokens.iter().map(|&t| t as i32).collect());
        self.running[lane] = true;
        Ok(seq)
    }

    /// Whether `lane`'s next [`start`](Self::start) is grammar-constrained: no
    /// drafts, and each token under the mask the host publishes for it
    /// ([`mask_slot`](Self::mask_slot), [`publish_mask`](Self::publish_mask)).
    /// The lane runs a round only when its mask covers its next token; until
    /// then it sits rounds out without holding the others back.
    pub fn set_constrained(&mut self, lane: usize, constrained: bool) {
        self.constrained[lane] = constrained;
    }

    /// The lane's token budget for its next run: copy drafts verify no
    /// more than `tokens` emitted tokens since the start allow (0: no limit). Set
    /// it before [`start`](Self::start).
    pub fn set_room(&mut self, lane: usize, tokens: u32) {
        self.bufs.room.as_mut_slice()[lane] = tokens;
    }

    /// Device stop for the lane's next run: with `Some(ids)` (at most
    /// [`STOP_IDS`](dgx_spec::round::STOP_IDS)), the round that emits one of `ids`
    /// or reaches the lane's [`room`](Self::set_room) cuts its tokens there and
    /// the lane stops on the device, its state ending at its committed length
    /// ([`held`](Self::held)); None turns it off. Set it before
    /// [`start`](Self::start).
    pub fn set_dstop(&mut self, lane: usize, ids: Option<&[u32]>) {
        use dgx_spec::round::STOP_IDS;
        let slot = &mut self.bufs.stop_ids.as_mut_slice()[lane * STOP_IDS..(lane + 1) * STOP_IDS];
        slot.fill(-1);
        if let Some(ids) = ids {
            assert!(ids.len() <= STOP_IDS, "at most {STOP_IDS} device stop ids");
            for (d, &t) in slot.iter_mut().zip(ids) {
                *d = t as i32;
            }
        }
        self.bufs.dstop_on.as_mut_slice()[lane] = ids.is_some() as u32;
    }

    /// For a lane that stopped on the device ([`set_dstop`](Self::set_dstop)):
    /// its committed length and the GDN rows still to fold
    /// ([`Engine::fold_lane`]), from the newest published round. None while it
    /// has not (or never will, without a device stop).
    pub fn held(&self, lane: usize) -> Option<(u32, u32)> {
        let nr = self.bufs.next.as_slice().as_ptr();
        // SAFETY: the published block is host-mapped plain old data; a held lane's
        // fields no longer change until its next start.
        unsafe {
            let held = std::ptr::read_volatile(&(*nr).held[lane]);
            (held != 0).then(|| (std::ptr::read_volatile(&(*nr).len[lane]), std::ptr::read_volatile(&(*nr).replay[lane])))
        }
    }

    /// Lane `lane`'s token mask (vocabulary bits, set = allowed; host-mapped).
    /// Write it, then [`publish_mask`](Self::publish_mask).
    pub fn mask_slot(&mut self, lane: usize) -> &mut [u32] {
        let w = dgx_spec::round::mask_words(VOCAB as i32);
        &mut self.bufs.lane_masks.as_mut_slice()[lane * w..(lane + 1) * w]
    }

    /// The mask in [`mask_slot`](Self::mask_slot) is the one for the lane's
    /// next token, after `emitted` tokens since its start.
    pub fn publish_mask(&mut self, lane: usize, emitted: u32) {
        self.bufs.publish_mask(lane, emitted);
    }

    /// Stops `lane`; its slots are free once [`poll`](Self::poll) reports the
    /// returned op applied.
    pub fn stop(&mut self, lane: usize) -> u32 {
        self.running[lane] = false;
        self.bufs.post(dgx_spec::round::LaneOp { op: dgx_spec::round::OP_STOP, lane: lane as u32, ..Default::default() })
    }

    /// The cumulative draft stop: a lane also stops drafting once the
    /// product of its drafts' probabilities (`cum_q`, kernels/mtp.cu) falls below
    /// `stop`, next to the per-draft confidence stop. 0 (the default) turns it off.
    /// One value for every lane count (RoundState.stop). Call before the first lane
    /// starts: it rewrites the round state as constructed.
    pub fn set_cum_stop(&mut self, stop: f32) -> Result<()> {
        assert!(!self.busy() && self.bufs.posted == 0, "set_cum_stop before any lane starts");
        self.bufs.reset_lanes(self.driver.max_depth, stop).map_err(gpu)
    }

    /// Whether the device has work: a lane on, or ops not yet applied.
    pub fn busy(&self) -> bool {
        self.running.iter().any(|&o| o) || self.driver.on.iter().any(|&o| o) || self.bufs.posted > self.applied
    }

    /// Keeps [`queue`](Self::queue) rounds queued while there is work; never blocks.
    pub fn pump(&mut self, eng: &mut Engine) -> Result<()> {
        self.pump_max(eng, self.queue)
    }

    /// [`pump`](Self::pump) with at most `max` rounds queued. While a prefill pass
    /// is being enqueued, 1: two queued round graphs nearly fill the stream's
    /// launch queue, and a pass launch that blocks on it stops the host from
    /// polling, which the queued rounds need for their PLE rows (a deadlock).
    pub fn pump_max(&mut self, eng: &mut Engine, max: u32) -> Result<()> {
        while self.in_flight < max && self.busy() {
            // Queue the round's PLE entry and submit the rows already known before
            // the launch: under compute-sanitizer a graph launch returns only when
            // the graph ends, and the graph waits for those rows.
            self.driver.launched(self.launched + 1);
            self.driver.flush(eng.ple.reader());
            if let Some(why) = &self.driver.reader_error {
                // A graph launched now would wait for rows no reader will publish.
                return Err(Error::Other(format!("PLE reader: {why}")));
            }
            self.exec.launch(&eng.stream)?;
            self.launched += 1;
            self.in_flight += 1;
            #[cfg(feature = "debug-poison")]
            if let Some(c) = self.census.as_mut()
                && c.left > 0
            {
                if let Err(e) = c.record(eng, &self.bufs, self.launched) {
                    // Never fail the round for the diagnostic: log once and disarm.
                    eprintln!("debug-poison census: disarmed at round {}: {e}", self.launched);
                    self.census = None;
                }
            }
        }
        self.driver.flush(eng.ple.reader());
        match &self.driver.reader_error {
            Some(why) => Err(Error::Other(format!("PLE reader: {why}"))),
            None => Ok(()),
        }
    }

    /// Polls until no round is in flight (e.g. before a host-synchronising
    /// call on the engine stream); returns what the rounds emitted.
    pub fn drain(&mut self, eng: &mut Engine) -> Result<LaneEvents> {
        // `applied` starts at the ops applied so far (as `poll` reports it), not 0: with no round in flight the device
        // applied nothing new, and a caller waiting for an op seq must still see the ops earlier rounds applied
        // (the worker reset's STOPs are applied by the rounds its first drain finishes).
        let mut ev = LaneEvents { tokens: vec![Vec::new(); self.lanes], applied: self.applied, ..Default::default() };
        let t0 = std::time::Instant::now();
        let limit = round_watchdog_long();
        while self.in_flight > 0 {
            let e = self.poll(eng);
            for (a, b) in ev.tokens.iter_mut().zip(e.tokens) {
                a.extend(b);
            }
            if ev.logprobs.is_empty() {
                ev.logprobs = vec![Vec::new(); self.lanes];
            }
            for (a, b) in ev.logprobs.iter_mut().zip(e.logprobs) {
                a.extend(b);
            }
            ev.rounds.extend(e.rounds);
            ev.applied = e.applied;
            ev.error |= e.error;
            ev.lane_error.extend(e.lane_error);
            if t0.elapsed() > limit {
                return Err(Error::Other(format!("MultiRound::drain: {} rounds still in flight after {} s", self.in_flight, limit.as_secs())));
            }
            std::hint::spin_loop();
        }
        Ok(ev)
    }

    /// Handles finished rounds (tokens, PLE submission, caps); never blocks.
    pub fn poll(&mut self, eng: &mut Engine) -> LaneEvents {
        let done = self.driver.poll(&mut self.bufs, Some(eng.ple.reader()));
        self.in_flight -= done.len() as u32;
        #[cfg(feature = "debug-poison")]
        if let Some(c) = self.census.as_mut() {
            for &t in &done {
                // The ring line: what the driver read for the lane in round t (host memory only).
                if c.left > 0 {
                    let l = c.lane;
                    eprintln!(
                        "debug-poison ring: round {t} lane {l}: status {:?}; tokens {:?}; driver failed {:?}; on {}",
                        self.bufs.status(t, l),
                        self.bufs.emitted(t, l),
                        self.driver.failed,
                        self.driver.on.get(l).copied().unwrap_or(false)
                    );
                }
                // Round t finished, so round t - 1's copies (ordered before round t's graph) are complete.
                if t > 1 {
                    c.report(t - 1);
                }
            }
            if c.left == 0 {
                self.census = None;
            }
        }
        #[cfg(feature = "debug-poison")]
        if let (Some(limit), Some(&t)) = (self.hold_poll, done.last())
            && self.in_flight > 0
        {
            let t0 = std::time::Instant::now();
            while self.bufs.next_round(t + 1).is_none() && t0.elapsed() < limit {
                std::hint::spin_loop();
            }
            self.held_polls += u32::from(self.bufs.next_round(t + 1).is_some());
        }
        // `applied` goes with the tokens of the rounds in `done`: a caller frees a lane once its STOP is applied, and no
        // later poll may then bring tokens of that lane. So the value is the one the driver read with each round, never the
        // published block as it stands now: the next round may have written it already. No lane waits for ever: each round
        // brings its own value, and while an op is open `busy` keeps rounds coming.
        if !done.is_empty() {
            self.applied = self.driver.applied;
        }
        let tokens = self.driver.fresh.iter_mut().map(|f| f.drain(..).map(|t| t as u32).collect()).collect();
        let logprobs = self.driver.fresh_lp.iter_mut().map(|f| f.drain(..).map(|(l, top)| (l, top.into_iter().map(|(i, p)| (i as u32, p)).collect())).collect()).collect();
        let error = self.driver.error;
        // Once per error value: the word is sticky until reset_round_errors, and a drain polls in a tight loop.
        if error != 0 && error != self.error_logged {
            self.error_logged = error;
            eprintln!("MultiRound: device error bits {error:#x} (round rows outside the captured graph); the rounds' output is invalid");
        }
        // Lanes that a round gave no token (the driver collects each once, with the reason); there is no per-lane catch-up word on the device, so a catch-up overflow is always a global error.
        let lane_error = std::mem::take(&mut self.driver.failed);
        LaneEvents { tokens, applied: self.applied, rounds: done, logprobs, error, lane_error }
    }

    /// Host hook: the worker calls this after it has failed every request and drained
    /// the rounds following an error with no lane attribution. It re-zeroes the round state's
    /// sticky error word (RoundState::error, RND_ERR_*), stream-ordered after the drained rounds,
    /// and forgets any failed lanes not yet taken. The host's copy (`driver.error`) is the
    /// caller's to clear. An `Err` is a CUDA API error: the process exits (no in-process re-init).
    pub fn reset_round_errors(&mut self, eng: &mut Engine) -> Result<()> {
        use dgx_gpu::sys::{CUresult::CUDA_SUCCESS, cuMemsetD32Async};
        let p = self.bufs.at(std::mem::offset_of!(dgx_spec::round::RoundState, error) as u64);
        // SAFETY: a u32 field of the live round state buffer.
        let rc = unsafe { cuMemsetD32Async(p, 0, 1, eng.stream.raw()) };
        if rc != CUDA_SUCCESS {
            return Err(Error::Other(format!("reset_round_errors: cuMemsetD32Async {rc:?}")));
        }
        // Bounded: a hung stream ends in the worker's reset-failed exit, never a hang.
        eng.sync_bounded(std::time::Duration::from_secs(30))?;
        self.driver.failed.clear();
        self.driver.error = 0;
        self.error_logged = 0;
        Ok(())
    }

    /// Host hook: the worker calls this once it has stopped `lane`'s request for the
    /// error `bits` (`dgx_spec::round::LERR_*`). Nothing to clear on the device today: a
    /// non-finite lane has no device word (the sampler's status is per round and the driver
    /// reports a lane once), and a catch-up overflow has no per-lane word (it is global and
    /// resets the worker instead).
    pub fn clear_lane_error(&mut self, _lane: usize, _bits: u32) {}

    /// Test builds only (feature `debug-poison`; worker-reset test): sets the round state's sticky error word
    /// to RND_ERR_ROWS, stream-ordered, so the next round publishes a device error with no lane, as a round past the
    /// captured graph's rows would.
    #[cfg(feature = "debug-poison")]
    pub fn debug_raise_round_error(&mut self, eng: &mut Engine) -> Result<()> {
        use dgx_gpu::sys::{CUresult::CUDA_SUCCESS, cuMemsetD32Async};
        let p = self.bufs.at(std::mem::offset_of!(dgx_spec::round::RoundState, error) as u64);
        let rc = unsafe { cuMemsetD32Async(p, dgx_spec::round::ERR_ROWS, 1, eng.stream.raw()) };
        if rc != CUDA_SUCCESS {
            return Err(Error::Other(format!("debug_raise_round_error: {rc:?}")));
        }
        Ok(())
    }

    /// Rounds launched and not yet polled.
    pub fn in_flight(&self) -> u32 {
        self.in_flight
    }

    /// Rounds launched since construction.
    pub fn rounds_launched(&self) -> u32 {
        self.launched
    }

    /// Call with `true` before a lane's prefill pass (and its MTP pass) and with
    /// `false` after: the pass then joins its own PLE round, while the round
    /// graph keeps the speculation mode it was captured with.
    pub fn prefill_guard(&self, eng: &mut Engine, prefill: bool) {
        set_prefill_mode(eng, prefill);
    }
}

/// The token that a lane's first round runs. The rows before it go through a prefill pass; this one goes to the
/// kernels as it is, so an id outside the table of embeddings is refused here, before the lane changes.
fn first_round_token(tokens: &[u32]) -> Result<i32> {
    match tokens.last() {
        Some(&t) if (t as usize) < crate::VOCAB => Ok(t as i32),
        Some(t) => Err(Error::Other(format!("token {t} of {}", crate::VOCAB))),
        None => Err(Error::Other("a lane starts without a token".into())),
    }
}

/// Sets the engine's mode for a layer-major prefill pass between rounds: the
/// pass must wait for its own PLE round (spec off); the round graph's spec
/// mode was fixed at capture.
pub fn set_prefill_mode(eng: &mut Engine, prefill: bool) {
    eng.spec = !prefill;
}

/// QSA layer `qi`'s KV cache and the current lane's page-table row:
/// (kv, table, table width). For KV comparisons in tests.
pub fn target_kv(eng: &Engine, qi: usize) -> (u64, u64, usize) {
    let (kv, _, _, table, tw) = eng.qsa_ptrs(qi);
    (kv, table, tw as usize)
}

#[cfg(test)]
mod tests {
    use super::first_round_token;
    use crate::VOCAB;

    #[test]
    fn a_first_token_outside_the_table_is_refused() {
        assert_eq!(first_round_token(&[7, VOCAB as u32 - 1]).unwrap(), VOCAB as i32 - 1);
        assert_eq!(first_round_token(&[0]).unwrap(), 0);
        for t in [VOCAB as u32, i32::MAX as u32, u32::MAX] {
            assert_eq!(first_round_token(&[7, t]).unwrap_err().to_string(), format!("token {t} of {VOCAB}"));
        }
        assert!(first_round_token(&[]).is_err());
    }
}
