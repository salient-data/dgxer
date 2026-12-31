//! First boot: checkpoint safetensors -> packed device regions.
//!
//! Jobs are placed whole into pinned staging slots ([`SLOTS`] x [`SLOT_BYTES`]).
//! A slot's sources become `O_DIRECT` reads (adjacent tensors in the same
//! shard merge into one read, split into requests of at most
//! [`uring::MAX_REQUEST`]). When a slot's reads complete, its jobs run on the
//! stream: the packing kernels read the slot through its device mapping, and
//! copies go straight from the slot to the region. A slot is refilled once the
//! event recorded after its jobs has completed.

use std::collections::HashMap;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::sync::Arc;
use std::time::Instant;

use dgx_gpu::{Context, Event, Function, HostBuffer, LaunchConfig, Module, Stream, args, sys};
use dgx_kernels::{dense, names as knames};
use dgx_model::CheckpointIndex;
use dgx_moe::{
    A_UNITS, B_UNITS, EXPERT_BYTES, EXPERT_GU_BYTES, HIDDEN, INTER, SHARED_BYTES, SHARED_GU_BYTES, SHARED_SCALE_BLOCKS, names as mnames,
};

use crate::plan::{DRAFT_ROWS, DRAFT_STAGE_BYTES, DraftHeadPlan, Plan, Work};
use crate::uring::{self, Ring};
use crate::{Entry, Error, Region, Result, Weights, cuda};

pub const SLOTS: usize = 4;
pub const SLOT_BYTES: u64 = 256 << 20;
/// Sources in the same shard closer than this share one read.
const MERGE_GAP: u64 = 1 << 20;
const QUEUE_DEPTH: u32 = 64;

/// Wall time of a load.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub bytes_read: u64,
    pub seconds: f64,
}

impl Stats {
    pub fn gb_per_s(&self) -> f64 {
        self.bytes_read as f64 / self.seconds / 1e9
    }
}

pub(crate) struct Packers {
    fp8: Function,
    fp8_pow2: Function,
    /// Per-channel FP8 codes into the strip layout (Qwen4 builds only; Qwen3.8 builds do not compile it).
    fp8_codes: Option<Function>,
    fp8x2: Function,
    /// `gemv_pack_bf16` and `moe_pack_bf16` (the bf16 dense mode, [`crate::plan::DenseFormat::Bf16`]).
    bf16: Function,
    moe_bf16: Function,
    mx_to_bf16: Function,
    block_scales_pow2: Function,
    nvfp4: Function,
    block_scales: Function,
    moe_fp8: Function,
    mtp_expert: Function,
    head_amax: Function,
    head_quant: Function,
}

impl Packers {
    pub(crate) fn load(module: &Arc<Module>) -> Result<Self> {
        Ok(Self {
            fp8: module.function(knames::GEMV_PACK_FP8)?,
            fp8_pow2: module.function(knames::GEMV_PACK_FP8_POW2)?,
            fp8_codes: if dgx_shapes::IS_QWEN4 { Some(module.function(knames::GEMV_PACK_FP8_CODES)?) } else { None },
            fp8x2: module.function(knames::GEMV_PACK_FP8X2)?,
            bf16: module.function(knames::GEMV_PACK_BF16)?,
            moe_bf16: module.function(mnames::PACK_BF16)?,
            mx_to_bf16: module.function(knames::MXFP8_TO_BF16)?,
            block_scales_pow2: module.function(mnames::FP8_BLOCK_SCALES_POW2)?,
            nvfp4: module.function(mnames::PACK_NVFP4)?,
            block_scales: module.function(mnames::FP8_BLOCK_SCALES)?,
            moe_fp8: module.function(mnames::PACK_FP8)?,
            mtp_expert: module.function(knames::MTP_PACK_EXPERT)?,
            head_amax: module.function(knames::MTP_HEAD_AMAX)?,
            head_quant: module.function(knames::MTP_HEAD_QUANT)?,
        })
    }
}

#[derive(Clone, Copy)]
struct Read {
    shard: usize,
    file_start: u64,
    file_end: u64,
    slot_pos: u64,
}

#[derive(PartialEq)]
enum State {
    Free,
    Reading,
    Busy,
}

struct Slot {
    state: State,
    jobs: Vec<(usize, Vec<u64>)>,
    reads: Vec<Read>,
    pending: usize,
    event: Event,
    seq: u64,
}

/// Places a job's sources after the slot's existing reads. Returns the new
/// reads and each source's position, or None if the job does not fit.
fn place(
    index: &CheckpointIndex,
    reads: &[Read],
    srcs: &[crate::plan::Src],
) -> Result<Option<(Vec<Read>, Vec<u64>)>> {
    let mut reads = reads.to_vec();
    let mut pos = Vec::with_capacity(srcs.len());
    for s in srcs {
        let t = index.get(&s.tensor).ok_or_else(|| Error::Tensor(s.tensor.clone(), "missing".into()))?;
        let (off, end) = (t.offset + s.start, t.offset + s.start + s.len);
        let used = reads.last().map_or(0, |r| r.slot_pos + r.file_end - r.file_start);
        match reads.last_mut() {
            Some(r) if r.shard == t.shard && off >= r.file_start && off <= r.file_end + MERGE_GAP => {
                let new_end = r.file_end.max(uring::align_up(end));
                if r.slot_pos + new_end - r.file_start > SLOT_BYTES {
                    return Ok(None);
                }
                r.file_end = new_end;
                pos.push(r.slot_pos + off - r.file_start);
            }
            _ => {
                let (a0, a1) = (uring::align_down(off), uring::align_up(end));
                let at = uring::align_up(used);
                if at + a1 - a0 > SLOT_BYTES {
                    return Ok(None);
                }
                reads.push(Read { shard: t.shard, file_start: a0, file_end: a1, slot_pos: at });
                pos.push(at + off - a0);
            }
        }
    }
    Ok(Some((reads, pos)))
}

fn grid_for(items: usize) -> LaunchConfig {
    LaunchConfig::linear((items.div_ceil(256) as u32).min(48 * 32), 256)
}

/// Loads `plan` from the checkpoint into newly allocated regions.
pub fn load(
    ctx: &Arc<Context>,
    module: &Arc<Module>,
    stream: &Stream,
    index: &CheckpointIndex,
    plan: &Plan,
) -> Result<(Weights, Stats)> {
    let t0 = Instant::now();
    let packers = Packers::load(module)?;
    // The draft head's rows, staged until every one is in, then its NVFP4 codes.
    let head_scratch = if plan.draft_head.is_some() { DRAFT_STAGE_BYTES + DRAFT_ROWS as u64 * dgx_shapes::HIDDEN as u64 * 9 / 16 + 8 } else { 0 };
    let mx_bytes = plan.mx_scratch_bytes();
    let weights = Weights::alloc(ctx, plan.manifest.clone(), SLOTS as u64 * SLOT_BYTES + head_scratch + mx_bytes)?;
    let draft_rows = match plan.draft_head {
        Some(_) => Some(dgx_gpu::DeviceBuffer::<u8>::alloc(ctx, DRAFT_STAGE_BYTES as usize)?),
        None => None,
    };
    // Padding rows of partial strips must be zero.
    let dense = &weights.regions[Region::Dense as usize];
    cuda(unsafe { sys::cuMemsetD8Async(dense.device_ptr(), 0, dense.bytes(), stream.raw()) }, "cuMemsetD8Async")?;
    let staging = HostBuffer::<u8>::alloc_zeroed(ctx, SLOTS * SLOT_BYTES as usize)?;
    let shared_scales = dgx_gpu::DeviceBuffer::<f32>::alloc(ctx, 3 * SHARED_SCALE_BLOCKS)?;
    // BF16 1.0 (0x3F80) block scales for per-channel FP8 T8 tiles (largest matrix: SHARED_SCALE_BLOCKS blocks).
    let ones = {
        let v = vec![0x3F80u16; SHARED_SCALE_BLOCKS];
        let b = dgx_gpu::DeviceBuffer::<u16>::alloc(ctx, SHARED_SCALE_BLOCKS)?;
        cuda(unsafe { sys::cuMemcpyHtoD_v2(b.device_ptr(), v.as_ptr().cast(), 2 * v.len()) }, "cuMemcpyHtoD")?;
        b
    };
    // BF16 expansion of the MXFP8 piece being packed (jobs run in order on one stream).
    let mx_scratch = match mx_bytes {
        0 => None,
        n => Some(dgx_gpu::DeviceBuffer::<u8>::alloc(ctx, n as usize)?),
    };
    // Shared16 (bf16 dense mode): moe_pack_bf16 reads its sources as uint4, but a safetensors tensor is only 8-byte
    // aligned in the file (Qwen4 nvidia 8e5a3e90: 66 of 123 shared-expert tensors at offset 8 mod 16; an earlier pack run died
    // with CUDA_ERROR_MISALIGNED_ADDRESS). A source that is not 16-byte aligned is copied here first, in stream order.
    let t16_stage = {
        let jobs = plan.jobs.iter().filter(|j| matches!(j.work, Work::Shared16 { .. }));
        match jobs.map(|j| j.srcs.iter().map(|s| s.len.next_multiple_of(256)).sum::<u64>()).max() {
            None => None,
            Some(n) => Some(dgx_gpu::DeviceBuffer::<u8>::alloc(ctx, n as usize)?),
        }
    };

    let files: Vec<File> = index.shards.iter().map(|s| uring::open_direct_read(&s.path)).collect::<Result<_>>()?;
    let mut ring = Ring::new(QUEUE_DEPTH)?;
    let mut slots: Vec<Slot> = (0..SLOTS)
        .map(|_| Ok(Slot { state: State::Free, jobs: vec![], reads: vec![], pending: 0, event: Event::new(ctx)?, seq: 0 }))
        .collect::<Result<_>>()?;
    let mut scale2: HashMap<usize, Vec<f32>> = HashMap::new();
    let mut next = 0usize;
    let mut seq = 0u64;
    let mut stats = Stats::default();
    let host = staging.as_slice().as_ptr() as *mut u8;
    let dev = staging.device_ptr();

    loop {
        // Fill every free slot.
        for si in 0..SLOTS {
            if slots[si].state != State::Free || next >= plan.jobs.len() {
                continue;
            }
            let slot = &mut slots[si];
            slot.jobs.clear();
            slot.reads.clear();
            while next < plan.jobs.len() {
                match place(index, &slot.reads, &plan.jobs[next].srcs)? {
                    Some((reads, pos)) => {
                        slot.reads = reads;
                        slot.jobs.push((next, pos));
                        next += 1;
                    }
                    None if slot.jobs.is_empty() => {
                        return Err(Error::Tensor(format!("job {next}"), "larger than a staging slot".into()));
                    }
                    None => break,
                }
            }
            slot.pending = 0;
            for (ri, r) in slot.reads.iter().enumerate() {
                let mut o = r.file_start;
                while o < r.file_end {
                    let len = uring::MAX_REQUEST.min(r.file_end - o);
                    let buf = unsafe { host.add(si * SLOT_BYTES as usize + (r.slot_pos + o - r.file_start) as usize) };
                    let tag = ((si as u64) << 48) | ((ri as u64) << 24) | ((o - r.file_start) / uring::ALIGN);
                    unsafe { ring.read(files[r.shard].as_raw_fd(), buf, len as u32, o, tag)? };
                    slot.pending += 1;
                    o += len;
                }
                stats.bytes_read += r.file_end - r.file_start;
            }
            slot.state = State::Reading;
            seq += 1;
            slot.seq = seq;
        }
        let reading = slots.iter().any(|s| s.state == State::Reading);
        if !reading {
            // Nothing in flight on the disk: wait for the oldest GPU slot, or finish.
            match slots.iter_mut().filter(|s| s.state == State::Busy).min_by_key(|s| s.seq) {
                Some(s) => {
                    s.event.synchronize()?;
                    s.state = State::Free;
                    continue;
                }
                None => break,
            }
        }
        for d in ring.wait()? {
            let si = (d.tag >> 48) as usize;
            let ri = ((d.tag >> 24) & 0xff_ffff) as usize;
            let o = slots[si].reads[ri].file_start + (d.tag & 0xff_ffff) * uring::ALIGN;
            let r = slots[si].reads[ri];
            let want = uring::MAX_REQUEST.min(r.file_end - o);
            let file_len = index.shards[r.shard].file_len;
            let need = want.min(file_len.saturating_sub(o));
            if d.result < 0 || (d.result as u64) < need {
                let path = index.shards[r.shard].path.display().to_string();
                return Err(Error::Io(path, std::io::Error::other(format!("read at {o}: result {}", d.result))));
            }
            slots[si].pending -= 1;
            if slots[si].pending == 0 {
                let base_h = unsafe { host.add(si * SLOT_BYTES as usize) };
                let base_d = dev + si as u64 * SLOT_BYTES;
                for (j, pos) in &slots[si].jobs {
                    let scratch = Scratch {
                        shared_scales: &shared_scales,
                        draft_rows: draft_rows.as_ref(),
                        mx: mx_scratch.as_ref(),
                        ones: &ones,
                        t16_stage: t16_stage.as_ref(),
                    };
                    run_job(&weights, plan, &packers, stream, &scratch, &mut scale2, *j, pos, base_h, base_d)?;
                }
                slots[si].event.record(stream)?;
                slots[si].state = State::Busy;
            }
        }
        // A free slot may be needed next round: retire finished GPU work in order.
        if slots.iter().all(|s| s.state != State::Free) && next < plan.jobs.len() {
            if let Some(s) = slots.iter_mut().filter(|s| s.state == State::Busy).min_by_key(|s| s.seq) {
                s.event.synchronize()?;
                s.state = State::Free;
            }
        }
    }
    if let (Some(h), Some(rows)) = (plan.draft_head, draft_rows) {
        build_draft_head(ctx, &weights, &packers, stream, h, &rows)?;
    }
    stream.synchronize()?;
    put_scale2(&weights.manifest.entries, scale2, |e, v| {
        let dst = weights.regions[e.region as usize].device_ptr() + e.offset;
        cuda(unsafe { sys::cuMemcpyHtoD_v2(dst, v.as_ptr().cast(), v.len() * 4) }, "cuMemcpyHtoD")
    })?;
    stats.seconds = t0.elapsed().as_secs_f64();
    Ok((weights, stats))
}

/// Hands each layer's `weight_scale_2` table to `put`, which copies it to the GPU. For Qwen3.8 it refuses a
/// table that [`same_gate_up_scale`] refuses, before `put` sees it. No other code brings these tables into the weights.
fn put_scale2(entries: &[Entry], tables: HashMap<usize, Vec<f32>>, mut put: impl FnMut(&Entry, &[f32]) -> Result<()>) -> Result<()> {
    for (entry, v) in tables {
        let e = &entries[entry];
        if !dgx_shapes::IS_QWEN4 {
            same_gate_up_scale(&e.name, &v)?;
        }
        put(e, &v)?;
    }
    Ok(())
}

/// Refuses a layer in which an expert's gate and up projections have different `weight_scale_2`. The Qwen3.8 prefill
/// runs both in one pass and scales both with gate's value (moe_prefill.cu, `s2gu`), so a different value for up would
/// give wrong prompt states without any error. `s2` holds [expert][gate, up, down].
fn same_gate_up_scale(entry: &str, s2: &[f32]) -> Result<()> {
    match s2.chunks_exact(3).position(|e| e[0].to_bits() != e[1].to_bits()) {
        None => Ok(()),
        Some(x) => Err(Error::Tensor(
            entry.into(),
            format!(
                "expert {x}: weight_scale_2 is {} for gate_proj and {} for up_proj; this engine needs the same value for both",
                s2[3 * x],
                s2[3 * x + 1]
            ),
        )),
    }
}

#[cfg(test)]
mod gate_up_scale_tests {
    use std::collections::HashMap;

    use super::{put_scale2, same_gate_up_scale};
    use crate::{Entry, Region};

    #[test]
    fn a_layer_with_different_gate_and_up_scales_is_refused() {
        let mut s2 = vec![0.25f32, 0.25, 0.5, 1.5, 1.5, 0.125];
        assert!(same_gate_up_scale("L7.moe.scale2", &s2).is_ok(), "down may differ");
        s2[4] = f32::from_bits(1.5f32.to_bits() + 1);
        let e = same_gate_up_scale("L7.moe.scale2", &s2).unwrap_err().to_string();
        assert!(e.contains("L7.moe.scale2") && e.contains("expert 1"), "{e}");
    }

    /// The loader's own path to the GPU: a layer with two scales stops the load of Qwen3.8 and is not copied. Qwen4's prefill
    /// has a scale for each of the two, and its layers are copied as they are.
    #[test]
    fn the_loader_refuses_such_a_layer_before_it_copies_it() {
        let entries = [Entry { name: "L7.moe.scale2".into(), region: Region::Dense, offset: 64, bytes: 24 }];
        let load = |table: Vec<f32>| {
            let mut copied = Vec::new();
            let r = put_scale2(&entries, HashMap::from([(0, table)]), |e, v| {
                copied.push((e.offset, v.to_vec()));
                Ok(())
            });
            (r.map_err(|e| e.to_string()), copied)
        };
        let same = vec![0.25f32, 0.25, 0.5, 1.5, 1.5, 0.125];
        assert_eq!(load(same.clone()), (Ok(()), vec![(64, same)]));
        let differs = vec![0.25f32, 0.25, 0.5, 1.5, 1.25, 0.125];
        let (r, copied) = load(differs.clone());
        if dgx_shapes::IS_QWEN4 {
            assert_eq!((r, copied), (Ok(()), vec![(64, differs)]));
        } else {
            assert!(r.unwrap_err().contains("expert 1") && copied.is_empty(), "{copied:?}");
        }
    }
}

/// Device buffers the jobs work in.
struct Scratch<'a> {
    shared_scales: &'a dgx_gpu::DeviceBuffer<f32>,
    draft_rows: Option<&'a dgx_gpu::DeviceBuffer<u8>>,
    /// BF16 expansion of an MXFP8 piece (present when the plan has MXFP8 jobs).
    mx: Option<&'a dgx_gpu::DeviceBuffer<u8>>,
    /// [`SHARED_SCALE_BLOCKS`] BF16 ones: the block scales of per-channel FP8 T8 tiles.
    ones: &'a dgx_gpu::DeviceBuffer<u16>,
    /// 16-byte aligned copies of a Shared16 job's sources (present when the plan has Shared16 jobs).
    t16_stage: Option<&'a dgx_gpu::DeviceBuffer<u8>>,
}

/// An E4M3 (fn) code as BF16 bits, exactly: its f32 has at most 4 significant bits, so the low half is zero.
pub(crate) fn ple_code_bf16(c: u8) -> u16 {
    let f = dgx_ple::fp8_e4m3fn_to_f32(c).to_bits();
    debug_assert!(f & 0xFFFF == 0, "E4M3 code {c:#04x} is not a BF16 value");
    (f >> 16) as u16
}

/// `mxfp8_to_bf16` of `n` elements at `w` (scales at `sc`) into `out`.
fn expand_mxfp8(p: &Packers, stream: &Stream, w: sys::CUdeviceptr, sc: sys::CUdeviceptr, n: usize, out: sys::CUdeviceptr) -> Result<()> {
    let nn = n as i64;
    let cfg = LaunchConfig::linear((n.div_ceil(256) as u32).min(48 * 32), 256);
    unsafe { stream.launch(&p.mx_to_bf16, &cfg, &mut args![w, sc, nn, out])? };
    Ok(())
}

/// One Shared16 job: the BF16 gate, up and down sources `srcs` (device pointer, bytes) into the T16 tiles at `dst`, as
/// dgx_moe::MoeKernels16::pack_expert: gate-up slices (INTER / 16, K = HIDDEN), then down (HIDDEN / 32, K = INTER) at
/// the gate-up bytes. moe_pack_bf16 loads uint4 from its sources, and a safetensors tensor is only 8-byte aligned in the
/// file, so a source that is not 16-byte aligned is first copied into `stage` (stream order; jobs run in order on
/// one stream, so the next job's copies follow this job's kernels). Returns the pointers the kernels read.
pub(crate) fn pack_shared16(
    moe_bf16: &Function,
    stream: &Stream,
    stage: Option<&dgx_gpu::DeviceBuffer<u8>>,
    dst: sys::CUdeviceptr,
    srcs: [(sys::CUdeviceptr, u64); 3],
) -> Result<[sys::CUdeviceptr; 3]> {
    let mut at = 0u64;
    let mut src16 = [0 as sys::CUdeviceptr; 3];
    for (s, &(p, n)) in src16.iter_mut().zip(&srcs) {
        *s = if p % 16 == 0 {
            p
        } else {
            let st = stage.expect("Shared16 job with a misaligned source and no staging buffer");
            assert!(at + n <= st.bytes() as u64, "Shared16 staging buffer too small");
            let d = st.device_ptr() + at;
            cuda(unsafe { sys::cuMemcpyDtoDAsync_v2(d, p, n as usize, stream.raw()) }, "cuMemcpyDtoDAsync")?;
            at += n.next_multiple_of(256);
            d
        };
    }
    let gu_bytes = ((INTER / 16) * (HIDDEN / 32) * 2048) as u64;
    let null: sys::CUdeviceptr = 0;
    for (d, lo, hi, slices, k) in [(dst, src16[0], src16[1], INTER / 16, HIDDEN), (dst + gu_bytes, src16[2], null, HIDDEN / 32, INTER)] {
        let total = slices * (k / 32) * 128;
        let cfg = LaunchConfig::linear(total.div_ceil(256) as u32, 256);
        let (s, kk) = (slices as i32, k as i32);
        unsafe { stream.launch(moe_bf16, &cfg, &mut args![d, lo, hi, s, kk])? };
    }
    Ok(src16)
}

#[allow(clippy::too_many_arguments)]
fn run_job(
    w: &Weights,
    plan: &Plan,
    p: &Packers,
    stream: &Stream,
    scratch: &Scratch,
    scale2: &mut HashMap<usize, Vec<f32>>,
    j: usize,
    pos: &[u64],
    base_h: *mut u8,
    base_d: sys::CUdeviceptr,
) -> Result<()> {
    let job = &plan.jobs[j];
    let entry_ptr = |e: usize| {
        let en = &w.manifest.entries[e];
        w.regions[en.region as usize].device_ptr() + en.offset
    };
    let src_d = |i: usize| base_d + pos[i];
    let src_h = |i: usize| unsafe { base_h.add(pos[i] as usize) };
    let aligned = |i: usize, a: u64| {
        if src_d(i) % a != 0 {
            return Err(Error::Tensor(job.srcs[i].tensor.clone(), format!("not {a}-byte aligned in the file")));
        }
        Ok(())
    };
    match job.work {
        Work::Fp8 { w: we, s, k, rows, strip0 } => {
            aligned(0, 2)?;
            let (src, n, kk, lds, dst, sc, s0) =
                (src_d(0), rows as i32, k as i32, k as i64, entry_ptr(we), entry_ptr(s), strip0 as i32);
            let cfg = LaunchConfig {
                grid: dense::pack_grid(rows, k),
                block: (dense::PACK_THREADS, 1, 1),
                shared_mem_bytes: 0,
                pdl: false,
            };
            unsafe { stream.launch(&p.fp8, &cfg, &mut args![src, n, kk, lds, dst, sc, s0])? };
        }
        Work::Fp8x2 { w: we, s, k, rows, strip0, strips } => {
            aligned(0, 2)?;
            let (src, n, kk, lds, s0) = (src_d(0), rows as i32, k as i32, k as i64, strip0 as i32);
            let (dst, sc) = (entry_ptr(we), entry_ptr(s));
            // The lo term follows the hi term (dgx_kernels::dense::x2).
            let (dst_lo, sc_lo) = (dst + dense::packed_bytes(strips, k) as u64, sc + (dense::scale_count(strips, k) * 4) as u64);
            let cfg = LaunchConfig {
                grid: dense::pack_grid(rows, k),
                block: (dense::PACK_THREADS, 1, 1),
                shared_mem_bytes: 0,
                pdl: false,
            };
            unsafe { stream.launch(&p.fp8x2, &cfg, &mut args![src, n, kk, lds, dst, sc, dst_lo, sc_lo, s0])? };
        }
        Work::Bf16 { w: we, k, rows, strip0 } => {
            aligned(0, 2)?;
            let (src, n, kk, lds, dst, s0) = (src_d(0), rows as i32, k as i32, k as i64, entry_ptr(we), strip0 as i32);
            // Grid and block as gemv_pack_fp8 (dgx_kernels::knames::GEMV_PACK_BF16).
            let cfg = LaunchConfig {
                grid: dense::pack_grid(rows, k),
                block: (dense::PACK_THREADS, 1, 1),
                shared_mem_bytes: 0,
                pdl: false,
            };
            unsafe { stream.launch(&p.bf16, &cfg, &mut args![src, n, kk, lds, dst, s0])? };
        }
        Work::Shared16 { entry, slot } => {
            for i in 0..3 {
                aligned(i, 2)?;
            }
            let dst = entry_ptr(entry) + (slot * dgx_moe::SHARED16_BYTES) as u64;
            let srcs = [0, 1, 2].map(|i| (src_d(i), job.srcs[i].len));
            pack_shared16(&p.moe_bf16, stream, scratch.t16_stage, dst, srcs)?;
        }
        Work::Mxfp8 { w: we, s, k, rows, strip0 } => {
            let mx = scratch.mx.expect("MXFP8 job without scratch").device_ptr();
            expand_mxfp8(p, stream, src_d(0), src_d(1), rows * k, mx)?;
            let (n, kk, lds, dst, sc, s0) = (rows as i32, k as i32, k as i64, entry_ptr(we), entry_ptr(s), strip0 as i32);
            let cfg = LaunchConfig {
                grid: dense::pack_grid(rows, k),
                block: (dense::PACK_THREADS, 1, 1),
                shared_mem_bytes: 0,
                pdl: false,
            };
            unsafe { stream.launch(&p.fp8_pow2, &cfg, &mut args![mx, n, kk, lds, dst, sc, s0])? };
        }
        Work::Fp8Codes { w: we, s, k, rows, strip0 } => {
            let f = p.fp8_codes.as_ref().ok_or_else(|| Error::Tensor(job.srcs[0].tensor.clone(), "per-channel FP8 needs a Qwen4 build".into()))?;
            let (src, n, kk, lds, dst, sc, s0) = (src_d(0), rows as i32, k as i32, k as i64, entry_ptr(we), entry_ptr(s), strip0 as i32);
            let cfg = LaunchConfig { grid: dense::pack_grid(rows, k), block: (dense::PACK_THREADS, 1, 1), shared_mem_bytes: 0, pdl: false };
            unsafe { stream.launch(f, &cfg, &mut args![src, n, kk, lds, dst, sc, s0])? };
        }
        Work::RowScalesBf16 { entry, at } => {
            // BF16 -> f32 is exact: the BF16 bits become the high half of the f32.
            let n = job.srcs[0].len as usize / 2;
            let mut v = vec![0f32; n];
            for (i, o) in v.iter_mut().enumerate() {
                let mut b = [0u8; 2];
                unsafe { std::ptr::copy_nonoverlapping(src_h(0).add(2 * i), b.as_mut_ptr(), 2) };
                *o = f32::from_bits((u16::from_le_bytes(b) as u32) << 16);
            }
            cuda(unsafe { sys::cuMemcpyHtoD_v2(entry_ptr(entry) + at, v.as_ptr().cast(), 4 * n) }, "cuMemcpyHtoD")?;
        }
        Work::CopyF32Bf16 { entry, at } => {
            let n = job.srcs[0].len as usize / 4;
            let mut v = vec![0u16; n];
            for (i, o) in v.iter_mut().enumerate() {
                let mut b = [0u8; 4];
                unsafe { std::ptr::copy_nonoverlapping(src_h(0).add(4 * i), b.as_mut_ptr(), 4) };
                let u = f32::from_le_bytes(b).to_bits();
                *o = if f32::from_bits(u).is_nan() { ((u >> 16) | 0x40) as u16 } else { ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16 };
            }
            let dst = entry_ptr(entry) + at;
            cuda(unsafe { sys::cuMemcpyHtoD_v2(dst, v.as_ptr().cast(), 2 * n) }, "cuMemcpyHtoD")?;
        }
        Work::Copy { entry, at } => {
            let mut dst = entry_ptr(entry) + at;
            for (i, s) in job.srcs.iter().enumerate() {
                let len = s.len as usize;
                cuda(unsafe { sys::cuMemcpyHtoDAsync_v2(dst, src_h(i).cast(), len, stream.raw()) }, "cuMemcpyHtoDAsync")?;
                dst += s.len;
            }
        }
        Work::Experts { experts, scale2: s2e, slot0, n, src } => {
            let total = w.manifest.entries[s2e].bytes as usize / 4;
            let s2 = scale2.entry(s2e).or_insert_with(|| vec![0f32; total]);
            for x in 0..n {
                let i = 9 * x;
                for t in [0, 1, 3, 4, 6, 7] {
                    aligned(i + t, 4)?;
                }
                for (q, t) in [2, 5, 8].into_iter().enumerate() {
                    let mut b = [0u8; 4];
                    unsafe { std::ptr::copy_nonoverlapping(src_h(i + t), b.as_mut_ptr(), 4) };
                    let g = f32::from_le_bytes(b);
                    // ModelOpt multiplies by weight_scale_2; compressed-tensors divides by weight_global_scale, so
                    // the stored multiplier is its F32 reciprocal (PACK-PLAN 2a; may differ from a division by 1 ulp).
                    s2[(slot0 + x) * 3 + q] = src.scale2(g);
                }
                let dst = entry_ptr(experts) + ((slot0 + x) * EXPERT_BYTES) as u64;
                let dst_dn = dst + EXPERT_GU_BYTES as u64;
                let (gw, gs, uw, us, dw, ds) = (src_d(i), src_d(i + 1), src_d(i + 3), src_d(i + 4), src_d(i + 6), src_d(i + 7));
                let null: sys::CUdeviceptr = 0;
                let (gu_slices, dn_slices, k_gu, k_dn) = (A_UNITS as i32, B_UNITS as i32, HIDDEN as i32, INTER as i32);
                unsafe {
                    stream.launch(&p.nvfp4, &grid_for(EXPERT_GU_BYTES / 16), &mut args![dst, gw, gs, uw, us, gu_slices, k_gu])?;
                    stream.launch(
                        &p.nvfp4,
                        &grid_for((EXPERT_BYTES - EXPERT_GU_BYTES) / 16),
                        &mut args![dst_dn, dw, ds, null, null, dn_slices, k_dn],
                    )?;
                }
            }
        }
        Work::Shared { .. } | Work::SharedMx { .. } => {
            let (entry, mx, slot) = match job.work {
                Work::SharedMx { entry } => (entry, true, 0),
                Work::Shared { entry, slot } => (entry, false, slot),
                _ => unreachable!(),
            };
            // BF16 gate, up, down: the sources, or their MXFP8 expansion in scratch.
            let part = (HIDDEN * INTER * 2) as u64;
            let wsrc = |i: usize| -> sys::CUdeviceptr {
                if mx { scratch.mx.expect("MXFP8 job without scratch").device_ptr() + i as u64 * part } else { src_d(i) }
            };
            if mx {
                for i in 0..3 {
                    expand_mxfp8(p, stream, src_d(2 * i), src_d(2 * i + 1), HIDDEN * INTER, wsrc(i))?;
                }
            } else {
                for i in 0..3 {
                    aligned(i, 2)?;
                }
            }
            let s = |i: usize| scratch.shared_scales.device_ptr() + (i * SHARED_SCALE_BLOCKS * 4) as u64;
            let (h32, i32_) = (HIDDEN as i32, INTER as i32);
            let block_scales = if mx { &p.block_scales_pow2 } else { &p.block_scales };
            unsafe {
                for (i, (rows, cols)) in [(i32_, h32), (i32_, h32), (h32, i32_)].into_iter().enumerate() {
                    let cfg = LaunchConfig { grid: ((cols / 128) as u32, (rows / 128) as u32, 1), ..LaunchConfig::linear(1, 256) };
                    let (wp, sp) = (wsrc(i), s(i));
                    stream.launch(block_scales, &cfg, &mut args![wp, rows, cols, sp])?;
                }
                let dst = entry_ptr(entry) + (slot * SHARED_BYTES) as u64;
                let dst_dn = dst + SHARED_GU_BYTES as u64;
                let null: sys::CUdeviceptr = 0;
                let (w0, s0, w1, s1, w2, s2p) = (wsrc(0), s(0), wsrc(1), s(1), wsrc(2), s(2));
                let (gu_slices, dn_slices) = (A_UNITS as i32, B_UNITS as i32);
                stream.launch(&p.moe_fp8, &grid_for(SHARED_GU_BYTES / 16), &mut args![dst, w0, s0, w1, s1, gu_slices, h32])?;
                stream.launch(
                    &p.moe_fp8,
                    &grid_for((SHARED_BYTES - SHARED_GU_BYTES) / 16),
                    &mut args![dst_dn, w2, s2p, null, null, dn_slices, i32_],
                )?;
            }
        }
        Work::PleKv { entry, fp8 } => {
            let u16s = |i: usize| {
                if fp8 {
                    // E4M3 has 3 mantissa bits and exponents 2^-9 .. 2^8: every code (and NaN) is a BF16 value, so
                    // the top half of its f32 is exact.
                    let n = job.srcs[i].len as usize;
                    let b = unsafe { std::slice::from_raw_parts(src_h(i), n) };
                    return b.iter().map(|&c| ple_code_bf16(c)).collect::<Vec<u16>>();
                }
                let n = job.srcs[i].len as usize / 2;
                let mut v = vec![0u16; n];
                unsafe { std::ptr::copy_nonoverlapping(src_h(i), v.as_mut_ptr().cast::<u8>(), 2 * n) };
                v
            };
            let tiled = dgx_ple::kv_weights::tile(&u16s(0), &u16s(1));
            cuda(unsafe { sys::cuMemcpyHtoD_v2(entry_ptr(entry), tiled.as_ptr().cast(), tiled.len() * 2) }, "cuMemcpyHtoD")?;
        }
        Work::T8Codes { entry, slot } => {
            let dst = entry_ptr(entry) + (slot * SHARED_BYTES) as u64;
            let one = scratch.ones.device_ptr();
            let (g, u, d) = (src_d(0), src_d(1), src_d(2));
            unsafe { stream.launch(&p.mtp_expert, &grid_for(SHARED_BYTES / 16), &mut args![dst, g, u, d, one, one, one])? };
        }
        Work::MtpExpert { entry, slot } => {
            for i in 3..6 {
                aligned(i, 2)?;
            }
            let dst = entry_ptr(entry) + (slot * SHARED_BYTES) as u64;
            let (g, u, d, sg, su, sd) = (src_d(0), src_d(1), src_d(2), src_d(3), src_d(4), src_d(5));
            unsafe { stream.launch(&p.mtp_expert, &grid_for(SHARED_BYTES / 16), &mut args![dst, g, u, d, sg, su, sd])? };
        }
        Work::DraftRows { at } => {
            let rows = scratch.draft_rows.expect("draft rows without a staging buffer");
            let dst = rows.device_ptr() + at;
            let len = job.srcs[0].len as usize;
            cuda(unsafe { sys::cuMemcpyHtoDAsync_v2(dst, src_h(0).cast(), len, stream.raw()) }, "cuMemcpyHtoDAsync")?;
        }
        Work::DraftRowsMx { at, rows } => {
            let staged = scratch.draft_rows.expect("draft rows without a staging buffer");
            expand_mxfp8(p, stream, src_d(0), src_d(1), rows * HIDDEN, staged.device_ptr() + at)?;
        }
    }
    Ok(())
}

/// The draft head from the staged rows: global amax, NVFP4 codes and scales,
/// then the T4 tiles (as dgx_spec::draft::DraftHead::build_head).
fn build_draft_head(
    ctx: &Arc<Context>,
    w: &Weights,
    p: &Packers,
    stream: &Stream,
    h: DraftHeadPlan,
    rows: &dgx_gpu::DeviceBuffer<u8>,
) -> Result<()> {
    let entry_ptr = |e: usize| {
        let en = &w.manifest.entries[e];
        w.regions[en.region as usize].device_ptr() + en.offset
    };
    let codes = DRAFT_ROWS * dgx_shapes::HIDDEN;
    let mut amax = dgx_gpu::DeviceBuffer::<u32>::alloc(ctx, 1)?;
    amax.memset_u8(0)?;
    let w4 = dgx_gpu::DeviceBuffer::<u8>::alloc(ctx, codes / 2)?;
    let s4 = dgx_gpu::DeviceBuffer::<u8>::alloc(ctx, codes / 16)?;
    let (r, a, wp, sp, gp, t) = (rows.device_ptr(), amax.device_ptr(), w4.device_ptr(), s4.device_ptr(), entry_ptr(h.gscale), entry_ptr(h.tiles));
    let (null, ns, kk): (sys::CUdeviceptr, i32, i32) = (0, (DRAFT_ROWS / 32) as i32, dgx_shapes::HIDDEN as i32);
    unsafe {
        stream.launch(&p.head_amax, &LaunchConfig::linear(48 * 8, 256), &mut args![r, a])?;
        stream.launch(&p.head_quant, &LaunchConfig::linear(48 * 16, 256), &mut args![r, a, wp, sp, gp])?;
        stream.launch(&p.nvfp4, &LaunchConfig::linear(48 * 16, 256), &mut args![t, wp, sp, null, null, ns, kk])?;
    }
    stream.synchronize()?;
    Ok(())
}

/// CPU check: the per-channel FP8 pack is exact.
#[cfg(test)]
mod rowscale_tests {
    use super::ple_code_bf16;

    /// Every E4M3 code widens to BF16 without rounding (ple_kv's BF16 tiles hold the codes exactly).
    #[test]
    fn e4m3_codes_are_bf16_values() {
        for c in 0..=255u8 {
            let want = dgx_ple::fp8_e4m3fn_to_f32(c);
            let got = f32::from_bits((ple_code_bf16(c) as u32) << 16);
            assert!(got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()), "code {c:#04x}: {got} != {want}");
        }
    }

    /// The packed weight's value, code x block scale 1 x row scale in FP32 (the kernels' order), equals the source's
    /// fp8 x bf16 value exactly, for every finite code and every BF16 scale whose product is a normal f32 or zero:
    /// at most 4 x 8 significant bits, so the f32 product never rounds. 0 mismatches.
    #[test]
    fn code_times_rowscale_is_exact() {
        let (mut checked, mut bad) = (0u64, 0u64);
        for c in 0..=255u8 {
            let q = dgx_ple::fp8_e4m3fn_to_f32(c);
            if !q.is_finite() {
                continue;
            }
            for sb in 0..=u16::MAX {
                let s = f32::from_bits((sb as u32) << 16); // RowScalesBf16's widening
                let exact = q as f64 * s as f64;
                if !s.is_finite() || !(exact == 0.0 || (exact.abs() >= f32::MIN_POSITIVE as f64 && exact.abs() <= f32::MAX as f64)) {
                    continue;
                }
                checked += 1;
                if ((q * 1.0f32) * s) as f64 != exact {
                    bad += 1;
                }
            }
        }
        assert_eq!(bad, 0, "{bad} of {checked} products round");
        assert!(checked > 10_000_000, "{checked}");
    }
}

#[cfg(test)]
mod draft_rows_mx_tests {
    use super::*;
    use crate::plan::{DRAFT_BASE, N_SPECIAL, SPECIAL0};

    /// GPU test (run with --ignored): `Work::DraftRowsMx`'s expansion against the CPU rule, for the added tokens' rows
    /// (from [`SPECIAL0`]) and the last ordinary rows. The sources are a whole `lm_head` and its scales, each at 8 mod 16 as a
    /// tensor in a file can be, with content only in the rows read and their neighbours, so a wrong row or a wrong scale
    /// offset gives wrong values. `tests/plan_nvidia.rs` checks that the plan's jobs have these offsets.
    #[test]
    #[ignore]
    fn added_token_rows_expand_like_the_cpu_rule() {
        let ctx = Context::new(0).unwrap();
        let module = Module::load(&ctx, dgx_kernels::under_test().image()).unwrap();
        let stream = Stream::new(&ctx).unwrap();
        let p = Packers::load(&module).unwrap();
        let k = HIDDEN;
        // Every finite E4M3 code, and scales 2^-27 .. 2^20: each product is a normal BF16 value or zero.
        let code = |row: usize, i: usize| {
            let b = (row.wrapping_mul(167) ^ i.wrapping_mul(37) ^ (i >> 7)) as u8;
            if b & 0x7F == 0x7F { b ^ 2 } else { b }
        };
        let scale = |row: usize, g: usize| 100 + ((row * 13 + g * 5) % 48) as u8;
        let total = SPECIAL0 + N_SPECIAL + 8;
        let mut w = dgx_gpu::DeviceBuffer::<u8>::alloc(&ctx, total * k + 16).unwrap();
        let mut sc = dgx_gpu::DeviceBuffer::<u8>::alloc(&ctx, total * k / 32 + 16).unwrap();
        w.memset_u8(0).unwrap();
        sc.memset_u8(0).unwrap();
        let (wp, sp) = (w.device_ptr() + 8, sc.device_ptr() + 8);
        let up = |at: sys::CUdeviceptr, v: &[u8]| {
            cuda(unsafe { sys::cuMemcpyHtoD_v2(at, v.as_ptr().cast(), v.len()) }, "cuMemcpyHtoD").unwrap();
        };
        for (r0, r1) in [(DRAFT_BASE - 40, DRAFT_BASE + 8), (SPECIAL0 - 8, total)] {
            let codes: Vec<u8> = (r0..r1).flat_map(|r| (0..k).map(move |i| code(r, i))).collect();
            let scales: Vec<u8> = (r0..r1).flat_map(|r| (0..k / 32).map(move |g| scale(r, g))).collect();
            up(wp + (r0 * k) as u64, &codes);
            up(sp + (r0 * k / 32) as u64, &scales);
        }
        for (first, rows) in [(SPECIAL0, N_SPECIAL), (DRAFT_BASE - 32, 32)] {
            let mut out = dgx_gpu::DeviceBuffer::<u16>::alloc(&ctx, rows * k).unwrap();
            out.memset_u8(0xA5).unwrap();
            expand_mxfp8(&p, &stream, wp + (first * k) as u64, sp + (first * k / 32) as u64, rows * k, out.device_ptr()).unwrap();
            stream.synchronize().unwrap();
            let mut got = vec![0u16; rows * k];
            out.copy_to_host(&mut got).unwrap();
            for r in 0..rows {
                for i in 0..k {
                    let row = first + r;
                    let v = dgx_ple::fp8_e4m3fn_to_f32(code(row, i)) * 2f32.powi(scale(row, i / 32) as i32 - 127);
                    assert_eq!(v.to_bits() & 0xFFFF, 0, "the product is a BF16 value");
                    assert_eq!(got[r * k + i], (v.to_bits() >> 16) as u16, "row {row} column {i}");
                }
            }
        }
    }
}

#[cfg(test)]
mod shared16_stage_tests {
    use super::*;

    /// Regression test (GPU; needs a GPU, run with --ignored). The nvidia Qwen4 checkpoint stores 66 of its 123
    /// shared-expert tensors at file offset 8 mod 16, and moe_pack_bf16 loads uint4 from its sources, so packing straight
    /// from the file faulted (CUDA_ERROR_MISALIGNED_ADDRESS). pack_shared16 must stage such sources and produce the
    /// host reference's T16 bytes (dgx_moe::host_t16) bit for bit, whatever each source's alignment.
    #[test]
    #[ignore]
    fn shared16_misaligned_sources_pack_like_the_host() {
        let ctx = Context::new(0).unwrap();
        let module = Module::load(&ctx, dgx_kernels::under_test().image()).unwrap();
        let stream = Stream::new(&ctx).unwrap();
        let f = module.function(mnames::PACK_BF16).unwrap();
        let n = INTER * HIDDEN;
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut random = |len: usize| -> Vec<u16> {
            (0..len)
                .map(|_| {
                    seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                    let b = (seed >> 48) as u16;
                    if b & 0x7F80 == 0x7F80 { b & !0x4000 } else { b } // finite BF16 values only
                })
                .collect()
        };
        let (g, u, d) = (random(n), random(n), random(n));
        let want = dgx_moe::host_t16(&g, &u, &d);
        let bytes = (n * 2) as u64;
        let pitch = bytes + 256;
        let src = dgx_gpu::DeviceBuffer::<u8>::alloc(&ctx, (3 * pitch + 256) as usize).unwrap();
        // The production sizing: each staged source at a 256-byte multiple.
        let stage = dgx_gpu::DeviceBuffer::<u8>::alloc(&ctx, (3 * bytes.next_multiple_of(256)) as usize).unwrap();
        let cases: [(&str, [u64; 3], bool); 4] = [
            ("all three at 8 mod 16 (the checkpoint's case)", [8, 8, 8], true),
            ("gate aligned, up at 8, down aligned", [0, 8, 0], true),
            ("2-byte aligned only (2, 10, 6 mod 16)", [2, 10, 6], true),
            ("all aligned, no staging buffer", [0, 0, 0], false),
        ];
        for (what, offs, staged) in cases {
            let mut srcs = [(0 as sys::CUdeviceptr, bytes); 3];
            for (i, (v, s)) in [&g, &u, &d].into_iter().zip(srcs.iter_mut()).enumerate() {
                let p = src.device_ptr() + i as u64 * pitch + offs[i];
                cuda(unsafe { sys::cuMemcpyHtoD_v2(p, v.as_ptr().cast(), bytes as usize) }, "cuMemcpyHtoD").unwrap();
                *s = (p, bytes);
            }
            let mut dst = dgx_gpu::DeviceBuffer::<u8>::alloc(&ctx, dgx_moe::SHARED16_BYTES).unwrap();
            dst.memset_u8(0xA5).unwrap();
            let read = pack_shared16(&f, &stream, if staged { Some(&stage) } else { None }, dst.device_ptr(), srcs).unwrap();
            stream.synchronize().unwrap();
            let mut got = vec![0u8; dgx_moe::SHARED16_BYTES];
            dst.copy_to_host(&mut got).unwrap();
            let nstaged = read.iter().zip(&srcs).filter(|(r, s)| **r != s.0).count();
            for (r, s) in read.iter().zip(&srcs) {
                assert_eq!(r % 16, 0, "{what}: the kernel reads a source at {r:#x}, not 16-byte aligned");
                assert_eq!(*r == s.0, s.0 % 16 == 0, "{what}: an aligned source was staged or a misaligned one was not");
            }
            let bad = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            println!("{what}: {nstaged} sources staged, {bad} of {} bytes differ from host_t16", want.len());
            assert_eq!(bad, 0, "{what}: the T16 bytes differ from the host reference");
        }
    }
}
