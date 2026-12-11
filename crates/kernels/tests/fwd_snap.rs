//! `fwd_snap_rows`: prefix-cache snapshot rows inside a prefill pass, against a
//! host copy. A pass of 300 rows from position 64 with snapshots every 128
//! positions has boundaries at row counts 64, 192 (positions 128, 256); slot -1
//! skips one.

mod common;

use common::*;
use dgx_gpu::{LaunchConfig, Stream, args};
use dgx_kernels::names;

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn fwd_snap_rows_copies_ring_and_history() {
    let (n, ld, pos0, se) = (300usize, 512usize, 64usize, 128usize);
    let src: Vec<u16> = (0..n * ld).map(|i| (i * 2654435761usize % 65521) as u16).collect();
    let (ctx, module) = setup();
    let stream = Stream::new(&ctx).unwrap();
    let f = module.function(names::FWD_SNAP_ROWS).unwrap();
    let src_d = upload(&ctx, &src);
    let slots = [1i32, -1, 0];  // boundary 0 -> slot 1, boundary 1 skipped, (2 is past the pass)
    let slot_d = upload(&ctx, &slots);
    for (rows, ring_mod, col0, width) in [(16usize, 16i32, 384usize, 128usize), (9, 0, 0, 512)] {
        let stride = rows * width;
        let dst = zeros::<u16>(&ctx, 2 * stride);
        let (sp, ldi, c0, w, p0, sei, slp, ri, rm, dp, ds) =
            (src_d.device_ptr(), ld as i32, col0 as i32, width as i32, pos0 as i32, se as i32, slot_d.device_ptr(), rows as i32, ring_mod, dst.device_ptr(), stride as i64);
        let cfg = LaunchConfig { grid: (2, rows as u32, 1), block: (128, 1, 1), shared_mem_bytes: 0, pdl: true };
        unsafe { stream.launch(&f, &cfg, &mut args![sp, ldi, c0, w, p0, sei, slp, ri, rm, dp, ds]).unwrap() };
        stream.synchronize().unwrap();
        let got = dst.to_vec().unwrap();
        // Boundary 0: row count 64, slot 1.
        let rk = 64;
        for i in 0..rows {
            let row = rk - rows + i;
            let at = if ring_mod > 0 { (pos0 + row) % ring_mod as usize } else { i };
            assert_eq!(&got[stride + at * width..][..width], &src[row * ld + col0..][..width], "rows {rows}: copy row {i}");
        }
        assert!(got[..stride].iter().all(|&x| x == 0), "slot 0 untouched (boundary 1 skipped)");
    }
}
