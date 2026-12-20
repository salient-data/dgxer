//! The weight loader: reads the checkpoint's tensors, packs them into the
//! layouts the decode kernels read, and places them in a few `cuMemAlloc`
//! regions. Also writes and reads the packed weight file (`.dgxw`), which
//! holds those regions byte for byte so later boots skip the packing.
//!
//! - [`plan`] lists every packed weight (a [`Manifest`] entry) and the jobs
//!   that produce it from checkpoint tensors.
//! - [`cold`] runs the jobs: `O_DIRECT` reads through io_uring into pinned
//!   staging, then GPU packing kernels that read the staging directly.
//! - [`dgxw`] writes the regions to a `.dgxw` file and loads them back.
//!
//! The packing kernels are the ones the kernel families test with:
//! `gemv_pack_fp8` (FP8 strip layout, kernels/stream.cuh), `moe_pack_nvfp4`,
//! `moe_fp8_block_scales` and `moe_pack_fp8` (kernels/moe.cu), and
//! `dgx_ple::kv_weights::tile`. The BF16-dense pack ([`plan::build_with`]
//! with [`plan::DenseFormat::Fp8x2`]) adds `gemv_pack_fp8x2` (kernels/gemv.cu).

pub mod cold;
pub mod dgxw;
pub mod plan;
pub mod uring;

use std::collections::HashMap;
use std::sync::Arc;

use dgx_gpu::{Context, DeviceBuffer, sys::CUdeviceptr};

/// Version of the packed layouts as a whole. Bump it whenever any packer's
/// output changes; a `.dgxw` file with another version is refused.
/// Version 2: MTP routed experts in T8 and the NVFP4 draft head.
/// Version 3: strip-layout copies of the shared experts for prefill
/// (`moe.shared_gu`, `moe.shared_down`).
pub const LAYOUT_VERSION: u32 = 3;

/// Memory left to the OS and the server after every region is allocated.
pub const RESERVE_BYTES: u64 = 8 << 30;

/// Alignment of every manifest entry inside its region.
pub const ENTRY_ALIGN: u64 = 256;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Gpu(#[from] dgx_gpu::Error),
    #[error(transparent)]
    Index(#[from] dgx_model::index::IndexError),
    #[error("{0}: {1}")]
    Io(String, std::io::Error),
    #[error("checkpoint tensor {0}: {1}")]
    Tensor(String, String),
    #[error(
        "not enough memory: the regions and staging need {need_gb:.1} GB and the reserve {reserve_gb:.1} GB, \
         MemAvailable is {avail_gb:.1} GB"
    )]
    Memory { need_gb: f64, reserve_gb: f64, avail_gb: f64 },
    #[error("{0}: not a packed weight file for this engine: {1}")]
    Format(String, String),
}

pub type Result<T> = std::result::Result<T, Error>;

/// A device memory region; one `cuMemAlloc` each.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Region {
    /// Every dense weight: FP8 packed weights and scales, BF16 vectors,
    /// routers, shared experts, PLE projections.
    Dense = 0,
    /// The routed NVFP4 experts.
    Experts = 1,
    /// The BF16 token embedding table.
    Embed = 2,
    /// The MTP layer's FP8 routed experts in their checkpoint format, kept for
    /// a later kernel to repack (see [`plan`]).
    MtpExperts = 3,
}

pub const REGIONS: [Region; 4] = [Region::Dense, Region::Experts, Region::Embed, Region::MtpExperts];

impl Region {
    pub fn name(self) -> &'static str {
        ["dense", "experts", "embed", "mtp_experts"][self as usize]
    }
    pub fn from_index(i: u8) -> Option<Self> {
        REGIONS.get(i as usize).copied()
    }
}

/// One packed weight: `bytes` bytes at `offset` in `region`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub name: String,
    pub region: Region,
    pub offset: u64,
    pub bytes: u64,
}

/// Every packed weight and the size of each region.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Manifest {
    pub entries: Vec<Entry>,
    pub region_bytes: [u64; 4],
    by_name: HashMap<String, usize>,
}

impl Manifest {
    /// Appends an entry at the end of its region; returns its index.
    pub fn add(&mut self, name: impl Into<String>, region: Region, bytes: u64) -> usize {
        let name = name.into();
        let r = region as usize;
        let offset = self.region_bytes[r].next_multiple_of(ENTRY_ALIGN);
        self.region_bytes[r] = offset + bytes;
        self.push(Entry { name, region, offset, bytes })
    }

    fn push(&mut self, e: Entry) -> usize {
        let i = self.entries.len();
        assert!(self.by_name.insert(e.name.clone(), i).is_none(), "duplicate manifest entry {}", e.name);
        self.entries.push(e);
        i
    }

    /// Rebuilds a manifest from stored entries and region sizes.
    pub fn from_parts(entries: Vec<Entry>, region_bytes: [u64; 4]) -> Self {
        let mut m = Self { region_bytes, ..Self::default() };
        for e in entries {
            m.push(e);
        }
        m
    }

    pub fn get(&self, name: &str) -> Option<&Entry> {
        self.by_name.get(name).map(|&i| &self.entries[i])
    }

    pub fn total_bytes(&self) -> u64 {
        self.region_bytes.iter().sum()
    }

    /// Whether the target model's dense GEMV weights are FP8x2 (the BF16-dense
    /// pack, [`plan::DenseFormat::Fp8x2`]).
    pub fn dense_x2(&self) -> bool {
        self.get(plan::DENSE_X2_MARKER).is_some()
    }

    /// Whether the pack holds native BF16 dense weights (the bf16 dense mode, [`plan::DenseFormat::Bf16`]).
    pub fn dense_bf16(&self) -> bool {
        self.get(plan::DENSE_BF16_MARKER).is_some()
    }
}

/// The device regions and the manifest that names their contents.
pub struct Weights {
    pub manifest: Manifest,
    /// One buffer per [`Region`], in [`REGIONS`] order.
    pub regions: Vec<DeviceBuffer<u8>>,
}

impl Weights {
    /// Allocates the regions of `manifest`, refusing to start unless
    /// MemAvailable covers them, `extra` bytes (staging) and the reserve.
    pub fn alloc(ctx: &Arc<Context>, manifest: Manifest, extra: u64) -> Result<Self> {
        check_memory(manifest.total_bytes() + extra)?;
        let regions = REGIONS
            .iter()
            .map(|&r| DeviceBuffer::<u8>::alloc(ctx, manifest.region_bytes[r as usize] as usize))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(Self { manifest, regions })
    }

    /// Device address of a packed weight.
    pub fn ptr(&self, name: &str) -> Option<CUdeviceptr> {
        self.manifest.get(name).map(|e| self.regions[e.region as usize].device_ptr() + e.offset)
    }

    /// Copies a packed weight to the host (tests and checks).
    pub fn read(&self, name: &str) -> Result<Vec<u8>> {
        let e = self.manifest.get(name).ok_or_else(|| Error::Tensor(name.into(), "not in the manifest".into()))?;
        let mut v = vec![0u8; e.bytes as usize];
        let src = self.regions[e.region as usize].device_ptr() + e.offset;
        cuda(unsafe { dgx_gpu::sys::cuMemcpyDtoH_v2(v.as_mut_ptr().cast(), src, v.len()) }, "cuMemcpyDtoH")?;
        Ok(v)
    }
}

/// `MemAvailable` from /proc/meminfo, in bytes.
pub fn mem_available() -> Result<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").map_err(|e| Error::Io("/proc/meminfo".into(), e))?;
    s.lines()
        .find_map(|l| l.strip_prefix("MemAvailable:"))
        .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<u64>().ok())
        .map(|kb| kb * 1024)
        .ok_or_else(|| Error::Io("/proc/meminfo".into(), std::io::Error::other("no MemAvailable line")))
}

/// Refuses to proceed unless `need` bytes plus [`RESERVE_BYTES`] fit in MemAvailable.
pub fn check_memory(need: u64) -> Result<()> {
    check_memory_against(need, mem_available()?)
}

pub fn check_memory_against(need: u64, avail: u64) -> Result<()> {
    if need + RESERVE_BYTES > avail {
        let gb = |b: u64| b as f64 / 1e9;
        return Err(Error::Memory { need_gb: gb(need), reserve_gb: gb(RESERVE_BYTES), avail_gb: gb(avail) });
    }
    Ok(())
}

pub(crate) fn cuda(r: dgx_gpu::sys::CUresult, call: &'static str) -> Result<()> {
    if r == dgx_gpu::sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(Error::Gpu(dgx_gpu::Error { call, code: r as i32, name: format!("{r:?}") }))
    }
}
