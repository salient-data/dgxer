//! The round graph with the real PLE reader in its forward: the join (wait on
//! the reader's complete flag between the two SWITCHes), ple_gather and
//! ple_round_done, with the toy target and draft. The host driver feeds the
//! reader from the rings (draft-time prefetch) while rounds run back to back.

use std::sync::Arc;
use std::time::{Duration, Instant};

use dgx_gpu::{Context, DeviceBuffer, LaunchConfig, Module, Stream, WaitCond, args};
use dgx_kernels::names;
use dgx_model::{CheckpointIndex, ModelConfig, default_checkpoint_dir};
use dgx_ple::table::DirectBuf;
use dgx_ple::{NgramHasher, PleReader, PleTable, ReaderConfig, RowFormat};
use dgx_spec::driver::RoundDriver;
use dgx_spec::round::RoundBufs;
use dgx_spec::sample::SampleSeq;

const VOCAB: i32 = 248_320;

fn mix(a: u32, b: u32, c: u32) -> u32 {
    let mut h = a.wrapping_mul(0x9E3779B1) ^ b.wrapping_add(0x7F4A7C15).wrapping_mul(0x85EBCA77) ^ c.wrapping_add(0x165667B1).wrapping_mul(0xC2B2AE3D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B3C6D);
    h ^= h >> 12;
    h
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn rounds_with_ple_join_and_draft_prefetch() {
    let dir = default_checkpoint_dir().expect("checkpoint");
    let idx = CheckpointIndex::open(&dir).unwrap();
    let eos = ModelConfig::from_file(&dir.join("config.json")).unwrap().text_config.eos_token_id;
    let hasher = NgramHasher::from_checkpoint(&idx, eos).unwrap();
    let table = Arc::new(PleTable::open(&idx).unwrap());
    let ctx = Context::new(0).unwrap();
    let module = Module::load(&ctx, dgx_kernels::under_test().image()).unwrap();
    let streams = [Stream::new(&ctx).unwrap(), Stream::new(&ctx).unwrap(), Stream::new(&ctx).unwrap(), Stream::new(&ctx).unwrap()];
    let mut reader = PleReader::start(&ctx, table.clone(), ReaderConfig { cache_bytes: 64 << 20, reader_cpu: None, sqpoll_cpus: None, ..Default::default() }).unwrap();

    let n = 2;
    let prompts: Vec<Vec<i32>> = vec![vec![11, 22, 33, 44], vec![7, 8]];
    let mut b = RoundBufs::new(&ctx, n, VOCAB).unwrap();
    let params: Vec<SampleSeq> = (0..n).map(|s| SampleSeq { temperature: 0.0, seed: s as u64, ..Default::default() }).collect();
    let last: Vec<i32> = prompts.iter().map(|p| *p.last().unwrap()).collect();
    let len: Vec<u32> = prompts.iter().map(|p| p.len() as u32 - 1).collect();
    b.reset(&params, &last, &len, &[4, 6], 8, 0.0).unwrap();

    // The gather follows the table's row format, as in the engine: one thread per uint4 of a token, and the cache's slot is one row.
    let slot_bytes = table.format.slot_bytes();
    let gather_name = match table.format {
        RowFormat::Fp8 { .. } if dgx_shapes::IS_QWEN4 => names::PLE_GATHER_F8,
        RowFormat::Fp8 { .. } | RowFormat::Bf16 => names::PLE_GATHER,
        RowFormat::Nvfp4 { .. } => panic!("this test has no gather for a checkpoint with NVFP4 rows"),
    };
    let gather_threads = (dgx_shapes::NGRAM_HEADS * slot_bytes / 16) as u32;
    let e8 = DeviceBuffer::<u8>::alloc(&ctx, 32 * dgx_shapes::NGRAM_HEADS * slot_bytes).unwrap();
    let (gather, done, target, draft) = (
        module.function(gather_name).unwrap(),
        module.function(names::PLE_ROUND_DONE).unwrap(),
        module.function(names::ROUND_STUB_TARGET).unwrap(),
        module.function(names::ROUND_STUB_DRAFT).unwrap(),
    );
    let t = reader.table();
    let (complete, cache, slots, tab) = (t.complete_device_ptr(), reader.cache_device_ptr(), t.slots_device_ptr(), t.device_ptr());
    let (st, cl, ci, dl, di, e8p) = (b.state.device_ptr(), b.cand.0.device_ptr(), b.cand.1.device_ptr(), b.dcand.0.device_ptr(), b.dcand.1.device_ptr(), e8.device_ptr());
    let ns = n as u32;
    // Each draft step stands in for the MTP head: 1 ms.
    let spin = 1_000_000u64;
    let exec = b
        .capture(
            &module,
            [&streams[0], &streams[1], &streams[2], &streams[3]],
            32,
            &mut |_, _| {},
            &mut |s| s.wait_value32(complete, 1, WaitCond::Eq).unwrap(),
            &mut |s, r| unsafe {
                let rows = (r * 16) as u32;
                if r == 0 {
                    s.launch(&done, &LaunchConfig::linear(1, 32), &mut args![tab, rows]).unwrap();
                    return;
                }
                s.launch(&gather, &LaunchConfig::linear(r as u32, gather_threads), &mut args![cache, slots, e8p]).unwrap();
                s.launch(&done, &LaunchConfig::linear(1, 32), &mut args![tab, rows]).unwrap();
                s.launch(&target, &LaunchConfig::linear(r as u32, 64).with_pdl(true), &mut args![st, cl, ci, VOCAB]).unwrap();
            },
            &mut |_| {},
            &mut |s| unsafe {
                s.launch(&draft, &LaunchConfig::linear(ns, 64).with_pdl(true), &mut args![st, dl, di, VOCAB, 20i32, spin]).unwrap();
            },
        )
        .unwrap()
        .instantiate()
        .unwrap();

    let mut drv = RoundDriver::new(hasher, prompts.clone(), 8);
    drv.adapt = false;
    reader.submit_round(drv.first_round_rows()).unwrap();

    // Phase 1: one round at a time; the gathered rows equal direct reads.
    let s = &streams[0];
    let mut buf = DirectBuf::new();
    let mut expect_rows = drv.first_round_rows();
    for round in 1..=6u32 {
        exec.launch(s).unwrap();
        s.synchronize().unwrap();
        let got = e8.to_vec().unwrap();
        for (i, &row) in expect_rows.iter().enumerate() {
            let want = table.read_row_direct(row as u64, &mut buf).unwrap();
            assert_eq!(&got[i * slot_bytes..][..slot_bytes], &want[..slot_bytes], "round {round}, entry {i}");
        }
        let fin = drv.poll(&mut b, Some(&mut reader));
        assert_eq!(fin, vec![round]);
        expect_rows = drv.last_rows.clone();
    }

    // Phase 2: 40 rounds launched at once; the host only polls.
    let rounds = 40u32;
    let t0 = Instant::now();
    for _ in 0..rounds {
        exec.launch(s).unwrap();
    }
    let mut finished = 0;
    while finished < rounds {
        finished += drv.poll(&mut b, Some(&mut reader)).len() as u32;
        assert!(t0.elapsed() < Duration::from_secs(20), "rounds stalled at {finished}");
        std::hint::spin_loop();
    }
    s.synchronize().unwrap();
    let wall = t0.elapsed().as_secs_f64() * 1e6 / rounds as f64;
    assert_eq!(reader.table().error(), 0);
    assert_eq!(reader.table().consumed(), 6 + rounds);

    // Greedy chains.
    for (q, p) in prompts.iter().enumerate() {
        let h = &drv.history[q];
        let (mut tok, mut pos) = (*p.last().unwrap(), p.len() as u32 - 1);
        for (i, &got) in h[p.len()..].iter().enumerate() {
            tok = (mix(tok as u32, pos, 0) % VOCAB as u32) as i32;
            pos += 1;
            assert_eq!(got, tok, "seq {q} token {i}");
        }
    }
    // Device gaps between rounds (end of t to start of t + 1).
    let log = b.log.as_slice();
    let mut gaps: Vec<f64> = (8..6 + rounds as usize)
        .map(|t| {
            let (a, c) = (log[(t % 64) * 4 + 2], log[((t + 1) % 64) * 4]);
            (c as f64 - a as f64) / 1e3
        })
        .collect();
    gaps.sort_by(f64::total_cmp);
    let st = reader.stats();
    eprintln!(
        "{rounds} rounds back to back: {wall:.0} us per round (wall); tokens {:?}; draft rows prefetched {}, PLE hits {} misses {}; \
         device gap between rounds median {:.1} us, max {:.1} us",
        drv.history.iter().map(|h| h.len()).collect::<Vec<_>>(),
        drv.prefetched_rows,
        st.hits,
        st.misses,
        gaps[gaps.len() / 2],
        gaps[gaps.len() - 1]
    );
    let to_accept: Vec<f64> = (8..6 + rounds as usize).map(|t| (log[(t % 64) * 4 + 1] - log[(t % 64) * 4]) as f64 / 1e3).collect();
    let loop_us: Vec<f64> = (8..6 + rounds as usize).map(|t| (log[(t % 64) * 4 + 2] - log[(t % 64) * 4 + 1]) as f64 / 1e3).collect();
    eprintln!(
        "PLE submit -> complete p50 {:.0} us max {:.0} us; round start -> accept mean {:.0} us; draft loop mean {:.0} us",
        st.latency.quantile(0.5),
        st.latency.max_us,
        to_accept.iter().sum::<f64>() / to_accept.len() as f64,
        loop_us.iter().sum::<f64>() / loop_us.len() as f64
    );
    assert!(drv.prefetched_rows > 0);
    reader.stop().unwrap();
}
