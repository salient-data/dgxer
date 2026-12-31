//! Helpers shared by the kernel reference tests: fixture reading, BF16 and
//! FP8 conversion, and tolerance checks.
#![allow(dead_code)]

use std::sync::Arc;

use dgx_gpu::{Context, DeviceBuffer, Module};

/// One stale KV token row of `vals` values: FP8 E4M3 NaN (0x7f), or in BF16 NaN alternating with Inf. A reused page
/// can hold such values past its write position (#736).
pub fn stale_row(vals: usize, bf16: bool) -> Vec<u8> {
    if bf16 {
        (0..vals).flat_map(|j| (if j % 2 == 0 { 0x7fc0u16 } else { 0x7f80 }).to_le_bytes()).collect()
    } else {
        vec![0x7f; vals]
    }
}

/// Builds KV page `dst` of the device cache `kv` the way a completion-hit follow-up gets it, and checks the result is
/// `want` (the page's final bytes on the host, stale past the write position).
/// 1. Page `src` holds the cached completion: `want` with slots `split..end` stale (the follow-up has not run yet).
/// 2. Page `dst` starts stale everywhere (a reused page).
/// 3. One whole-page device copy `src` -> `dst`, as `Engine::copy_kv_page` makes it (cuMemcpyDtoD of the page).
/// 4. The follow-up writes slots `split..end` of `dst` (its new tokens).
/// A page holds `nkv` heads of `page` slots of `row` bytes, head-major.
#[allow(clippy::too_many_arguments)]
pub fn cow_page(kv: &DeviceBuffer<u8>, want: &[u8], stale: &[u8], src: usize, dst: usize, nkv: usize, page: usize, split: usize, end: usize) {
    use dgx_gpu::sys::{CUresult::CUDA_SUCCESS, cuMemcpyDtoD_v2, cuMemcpyDtoH_v2, cuMemcpyHtoD_v2};
    let row = stale.len();
    let bytes = nkv * page * row;
    assert_eq!(want.len(), bytes);
    assert!(split <= end && end <= page);
    let at = |p: usize, h: usize, s: usize| kv.device_ptr() + (p * bytes + (h * page + s) * row) as u64;
    let mut cached = want.to_vec();
    for h in 0..nkv {
        for s in split..end {
            cached[(h * page + s) * row..][..row].copy_from_slice(stale);
        }
    }
    let stale_page: Vec<u8> = stale.iter().copied().cycle().take(bytes).collect();
    let mut got = vec![0u8; bytes];
    unsafe {
        assert_eq!(cuMemcpyHtoD_v2(at(src, 0, 0), cached.as_ptr().cast(), bytes), CUDA_SUCCESS);
        assert_eq!(cuMemcpyHtoD_v2(at(dst, 0, 0), stale_page.as_ptr().cast(), bytes), CUDA_SUCCESS);
        assert_eq!(cuMemcpyDtoD_v2(at(dst, 0, 0), at(src, 0, 0), bytes), CUDA_SUCCESS);
        for h in 0..nkv {
            for s in split..end {
                assert_eq!(cuMemcpyHtoD_v2(at(dst, h, s), want[(h * page + s) * row..].as_ptr().cast(), row), CUDA_SUCCESS);
            }
        }
        assert_eq!(cuMemcpyDtoH_v2(got.as_mut_ptr().cast(), at(dst, 0, 0), bytes), CUDA_SUCCESS);
    }
    assert!(got == want, "the copied page differs from the intended one");
}

pub fn setup() -> (Arc<Context>, Arc<Module>) {
    let ctx = Context::new(0).expect("CUDA context");
    let module = Module::load(&ctx, dgx_kernels::under_test().image()).expect("load fatbin");
    (ctx, module)
}

pub fn fixture(name: &str) -> Vec<u8> {
    let path = format!("{}/tests/data/{}{name}", env!("CARGO_MANIFEST_DIR"), dgx_shapes::FIXTURE_SUBDIR);
    std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}; see crates/TEST-FIXTURES.md"))
}

pub struct Reader<'a>(pub &'a [u8]);

impl Reader<'_> {
    pub fn take(&mut self, n: usize) -> &[u8] {
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        a
    }
    pub fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    pub fn i32(&mut self) -> i32 {
        i32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    pub fn u16s(&mut self, n: usize) -> Vec<u16> {
        self.take(2 * n).chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
    }
    pub fn i32s(&mut self, n: usize) -> Vec<i32> {
        self.take(4 * n).chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
    }
    pub fn f32s(&mut self, n: usize) -> Vec<f32> {
        self.take(4 * n).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    }
    pub fn bytes(&mut self, n: usize) -> Vec<u8> {
        self.take(n).to_vec()
    }
    pub fn done(&self) -> bool {
        self.0.is_empty()
    }
}

pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Rounds to nearest, ties to even. A NaN stays a NaN: the addition below would carry 0x7fffffff, the GPU's NaN, over to -0.
pub fn f32_to_bf16(x: f32) -> u16 {
    let u = x.to_bits();
    if x.is_nan() {
        return (u >> 16) as u16 | 0x40;
    }
    ((u + (((u >> 16) & 1) + 0x7fff)) >> 16) as u16
}

/// FP8 E4M3 (fn variant: no infinities, 0x7f / 0xff are NaN) to f32.
pub fn fp8_to_f32(b: u8) -> f32 {
    let s = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 3) & 0xf) as i32;
    let m = (b & 7) as f32;
    if e == 0 { s * m / 8.0 * 2f32.powi(-6) } else { s * (1.0 + m / 8.0) * 2f32.powi(e - 7) }
}

/// Uploads `data` into a fresh device buffer.
pub fn upload<T: Copy>(ctx: &Arc<Context>, data: &[T]) -> DeviceBuffer<T> {
    let mut b = DeviceBuffer::alloc(ctx, data.len().max(1)).unwrap();
    b.copy_from_host(data).unwrap();
    b
}

pub fn zeros<T: Copy>(ctx: &Arc<Context>, n: usize) -> DeviceBuffer<T> {
    let mut b = DeviceBuffer::alloc(ctx, n.max(1)).unwrap();
    b.memset_u8(0).unwrap();
    b
}

/// Error statistics of `got` against `want`.
#[derive(Debug)]
pub struct Diff {
    pub max_abs: f32,
    pub rms_ref: f32,
    pub rel_rms: f32,
    pub bad: usize,
    pub n: usize,
}

/// Every element must satisfy |got - want| <= rtol * |want| + atol * rms(want).
pub fn compare(got: &[f32], want: &[f32], rtol: f32, atol: f32) -> Diff {
    assert_eq!(got.len(), want.len());
    let n = want.len();
    let rms_ref = (want.iter().map(|x| (x * x) as f64).sum::<f64>() / n.max(1) as f64).sqrt() as f32;
    let mut max_abs = 0f32;
    let mut err2 = 0f64;
    let mut bad = 0;
    for (&g, &w) in got.iter().zip(want) {
        let d = (g - w).abs();
        if !(d <= rtol * w.abs() + atol * rms_ref) {
            bad += 1;
        }
        max_abs = max_abs.max(if d.is_nan() { f32::INFINITY } else { d });
        err2 += (d as f64) * (d as f64);
    }
    let rel_rms = ((err2 / n.max(1) as f64).sqrt() as f32) / rms_ref.max(1e-30);
    Diff { max_abs, rms_ref, rel_rms, bad, n }
}

pub fn bf16s(v: &[u16]) -> Vec<f32> {
    v.iter().map(|&b| bf16_to_f32(b)).collect()
}
