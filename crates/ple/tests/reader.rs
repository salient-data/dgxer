//! The PLE reader subsystem end to end on the GPU: reader thread, row cache,
//! round table, and the graph side (cuStreamWaitValue32 on the ready counter,
//! ple_gather, ple_round_done).

use std::sync::Arc;
use std::time::{Duration, Instant};

use dgx_gpu::{Context, DeviceBuffer, Event, Function, LaunchConfig, Module, Stream, WaitCond, args};
use dgx_kernels::names;
use dgx_model::{CheckpointIndex, ModelConfig, default_checkpoint_dir};
use dgx_ple::table::DirectBuf;
use dgx_ple::{CONTEXT_LEN, NUM_HEADS, NgramHasher, PleReader, PleTable, ROW_BYTES, ReaderConfig, RowFormat};

/// The largest token of a build. A table's own token is NUM_HEADS times the format's `slot_bytes`.
const TOKEN_BYTES: usize = NUM_HEADS * ROW_BYTES;

struct Env {
    ctx: Arc<Context>,
    gather: Function,
    done: Function,
    stream_read: Function,
    table: Arc<PleTable>,
    hasher: NgramHasher,
}

fn env() -> Env {
    let ctx = Context::new(0).unwrap();
    let module = Module::load(&ctx, dgx_kernels::under_test().image()).unwrap();
    let dir = default_checkpoint_dir().expect("checkpoint");
    let idx = CheckpointIndex::open(&dir).unwrap();
    let table = Arc::new(PleTable::open(&idx).unwrap());
    // The engine's choice: the Qwen4 build has a gather of its own for FP8 rows.
    let gather = match table.format {
        RowFormat::Fp8 { .. } if dgx_shapes::IS_QWEN4 => names::PLE_GATHER_F8,
        RowFormat::Nvfp4 { .. } => panic!("this test gathers FP8 and BF16 rows only"),
        _ => names::PLE_GATHER,
    };
    let eos = ModelConfig::from_file(&dir.join("config.json")).unwrap().text_config.eos_token_id;
    Env {
        gather: module.function(gather).unwrap(),
        done: module.function(names::PLE_ROUND_DONE).unwrap(),
        stream_read: module.function(names::STREAM_READ).unwrap(),
        table,
        hasher: NgramHasher::from_checkpoint(&idx, eos).unwrap(),
        ctx,
    }
}

impl Env {
    /// Bytes of one gathered row.
    fn slot(&self) -> usize {
        self.table.format.slot_bytes()
    }

    /// The gather copies 16 bytes a thread.
    fn gather_cfg(&self, tokens: u32) -> LaunchConfig {
        LaunchConfig::linear(tokens, (NUM_HEADS * self.slot() / 16) as u32)
    }

    /// The graph side of one round of `tokens` tokens: wait for every row,
    /// gather into `e8`, release the round.
    fn enqueue_round(&self, s: &Stream, r: &PleReader, tokens: u32, e8: u64) {
        let n = tokens * NUM_HEADS as u32;
        let t = r.table();
        s.wait_value32(t.complete_device_ptr(), 1, WaitCond::Eq).unwrap();
        let (cache, slots, tab) = (r.cache_device_ptr(), t.slots_device_ptr(), t.device_ptr());
        unsafe {
            s.launch(&self.gather, &self.gather_cfg(tokens), &mut args![cache, slots, e8]).unwrap();
            s.launch(&self.done, &LaunchConfig::linear(1, 32), &mut args![tab, n]).unwrap();
        }
    }

    /// Checks gathered rows against independent O_DIRECT reads of the same ids.
    fn check_rows(&self, rows: &[i64], got: &[u8], what: &str) {
        let mut buf = DirectBuf::new();
        for (i, &row) in rows.iter().enumerate() {
            let want = self.table.read_row_direct(row as u64, &mut buf).unwrap();
            let n = self.slot();
            assert_eq!(&got[i * n..][..n], &want[..n], "{what}: entry {i}, row {row}");
        }
    }
}

/// Requests of a recorded serving token stream: prompt then completion, and the prompt's length.
fn recorded_requests(n: usize) -> Vec<(Vec<i64>, usize)> {
    let path = std::env::var("DGX_PLE_TOKENS").expect("set DGX_PLE_TOKENS to a JSONL file with prompt_token_ids and token_ids");
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{path}: {e}"))
        .lines()
        .take(n)
        .map(|l| {
            let v: serde_json::Value = serde_json::from_str(l).unwrap();
            let ids = |k: &str| v[k].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect::<Vec<_>>();
            let prompt = ids("prompt_token_ids");
            let n = prompt.len();
            ([prompt, ids("token_ids")].concat(), n)
        })
        .collect()
}

/// Splits a request into rounds as the engine would: the prompt in prefill
/// chunks of 32 tokens, then the completion in verify rounds of 1-4 rows.
/// Returns each round's row ids (16 per token).
fn rounds_of(h: &NgramHasher, tokens: &[i64], prompt_len: usize) -> Vec<Vec<i64>> {
    let mut out = Vec::new();
    let mut pos = 0;
    let mut k = 0;
    while pos < tokens.len() {
        let len = if pos < prompt_len { 32.min(prompt_len - pos) } else { [1, 4, 2, 3][k % 4].min(tokens.len() - pos) };
        k += 1;
        let ctx: [i64; CONTEXT_LEN] = std::array::from_fn(|j| {
            let p = pos as i64 - CONTEXT_LEN as i64 + j as i64;
            if p < 0 { h.eos } else { tokens[p as usize] }
        });
        let mut ids = Vec::new();
        h.chunk_row_ids(&tokens[pos..pos + len], ctx, &mut ids);
        out.push(ids.concat());
        pos += len;
    }
    out
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn recorded_stream_gathers_the_rows_direct_reads_return() {
    let e = env();
    // A 2 MB cache (12.5K rows) is far below the stream's distinct rows, so
    // slots are evicted and reused throughout.
    let cfg = ReaderConfig { cache_bytes: 2 << 20, reader_cpu: None, poison: Some(0xEE), ..Default::default() };
    let mut r = PleReader::start(&e.ctx, e.table.clone(), cfg).unwrap();
    let reqs = recorded_requests(3);
    let rounds: Vec<Vec<i64>> = reqs.iter().flat_map(|(t, p)| rounds_of(&e.hasher, t, *p)).collect();
    let total_rows: usize = rounds.iter().map(|x| x.len()).sum();
    let e8 = DeviceBuffer::<u8>::alloc(&e.ctx, total_rows * ROW_BYTES).unwrap();
    let s = Stream::new(&e.ctx).unwrap();

    // Everything is queued at once: the reader runs ahead of the GPU, which
    // takes rounds as the table releases them.
    let t0 = Instant::now();
    let mut off = 0;
    let mut last = 0;
    for rows in &rounds {
        last = r.submit_round(rows.clone()).unwrap();
        e.enqueue_round(&s, &r, (rows.len() / NUM_HEADS) as u32, e8.device_ptr() + off as u64);
        off += rows.len() * e.slot();
    }
    s.synchronize().unwrap();
    let secs = t0.elapsed().as_secs_f64();
    assert_eq!(r.table().consumed(), last);
    assert_eq!(r.table().error(), 0);

    let got = e8.to_vec().unwrap();
    e.check_rows(&rounds.concat(), &got, "recorded stream");
    let st = r.stats();
    eprintln!(
        "{} requests, {} rounds, {} tokens, {} rows in {secs:.2} s: {} hits, {} misses, {} reads, {} evictions",
        reqs.len(),
        rounds.len(),
        total_rows / NUM_HEADS,
        total_rows,
        st.hits,
        st.misses,
        st.reads,
        st.evictions
    );
    assert!(st.evictions > 0, "the test must exercise eviction");
    assert_eq!(st.rounds as usize, rounds.len());
    r.stop().unwrap();
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn graph_replay_waits_for_delayed_reads() {
    const TOKENS: u32 = 4;
    const DELAY: Duration = Duration::from_millis(40);
    let e = env();
    // Every read is held back 40 ms. The cache starts poisoned and is small
    // (160 KB, 1,024 slots), so stale rows of earlier rounds sit in reused slots.
    let cfg = ReaderConfig {
        cache_bytes: 160 << 10,
        reader_cpu: None,
        read_delay: DELAY,
        poison: Some(0xEE),
        ..Default::default()
    };
    let mut r = PleReader::start(&e.ctx, e.table.clone(), cfg).unwrap();
    let e8 = DeviceBuffer::<u8>::alloc(&e.ctx, TOKENS as usize * TOKEN_BYTES).unwrap();
    let s = Stream::new(&e.ctx).unwrap();
    s.begin_capture().unwrap();
    e.enqueue_round(&s, &r, TOKENS, e8.device_ptr());
    let graph = s.end_capture().unwrap();
    let exec = graph.instantiate().unwrap();

    let mut seed = 0x5EEDu64;
    let mut prev: Vec<i64> = Vec::new();
    let mut tok = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) % 248_320) as i64
    };
    for round in 1..=8u32 {
        // Fresh tokens, except that odd rounds repeat half of the previous
        // round's rows, so hits and in-flight misses mix in one round.
        let tokens: Vec<i64> = (0..TOKENS + 2).map(|_| tok()).collect();
        let mut ids = Vec::new();
        e.hasher.chunk_row_ids(&tokens[2..], [tokens[0], tokens[1]], &mut ids);
        let mut rows = ids.concat();
        if round % 2 == 1 && !prev.is_empty() {
            rows[..32].copy_from_slice(&prev[..32]);
        }

        // Launch the replay first: it must block on the ready counter.
        let t0 = Instant::now();
        exec.launch(&s).unwrap();
        std::thread::sleep(Duration::from_millis(5));
        assert_eq!(r.table().consumed(), round - 1, "round {round}: replay ran before its round was submitted");
        let v = r.submit_round(rows.clone()).unwrap();
        assert_eq!(v, round);
        // While any row is unread the GPU must still be waiting.
        while r.table().ready() < rows.len() as u32 && r.table().consumed() != round {
            assert_eq!(r.table().consumed(), round - 1, "round {round}: consumed with {} rows ready", r.table().ready());
            std::hint::spin_loop();
        }
        s.synchronize().unwrap();
        let waited = t0.elapsed();
        assert_eq!((r.table().consumed(), r.table().error()), (round, 0));
        e.check_rows(&rows, &e8.to_vec().unwrap(), &format!("round {round}"));
        let misses = r.stats().misses;
        eprintln!("round {round}: replay returned after {:.1} ms; misses so far {misses}", waited.as_secs_f64() * 1e3);
        if round % 2 == 0 {
            assert!(waited >= DELAY, "round {round} finished before its delayed reads");
        }
        prev = rows;
    }

    // Control: the same gather without the wait node reads the slots before
    // the delayed rows land, and the check above would catch it.
    let tokens: Vec<i64> = (0..TOKENS + 2).map(|_| tok()).collect();
    let mut ids = Vec::new();
    e.hasher.chunk_row_ids(&tokens[2..], [tokens[0], tokens[1]], &mut ids);
    let rows = ids.concat();
    r.submit_round(rows.clone()).unwrap();
    let (cache, slots, out) = (r.cache_device_ptr(), r.table().slots_device_ptr(), e8.device_ptr());
    unsafe { s.launch(&e.gather, &e.gather_cfg(TOKENS), &mut args![cache, slots, out]).unwrap() };
    s.synchronize().unwrap();
    let early = e8.to_vec().unwrap();
    let wrong = (0..rows.len())
        .filter(|&i| {
            let mut buf = DirectBuf::new();
            let want = e.table.read_row_direct(rows[i] as u64, &mut buf).unwrap();
            early[i * e.slot()..][..e.slot()] != want[..e.slot()]
        })
        .count();
    eprintln!("control without the wait: {wrong} of {} rows wrong", rows.len());
    assert!(wrong > 0, "the control should read unready rows");
    exec.launch(&s).unwrap();
    s.synchronize().unwrap();
    e.check_rows(&rows, &e8.to_vec().unwrap(), "after the control");
    r.stop().unwrap();
}

/// Reading: how long after the wait's end a round's reset can start, at the least. A round of the engine runs more
/// kernels between them than the gather alone.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn time_from_the_waits_end_to_the_reset() {
    const ROUNDS: usize = 400;
    let e = env();
    let cfg = ReaderConfig { cache_bytes: 16 << 20, reader_cpu: None, ..Default::default() };
    let mut r = PleReader::start(&e.ctx, e.table.clone(), cfg).unwrap();
    let e8 = DeviceBuffer::<u8>::alloc(&e.ctx, 32 * TOKEN_BYTES).unwrap();
    let s = Stream::new(&e.ctx).unwrap();
    let (a, b, c) = (Event::new(&e.ctx).unwrap(), Event::new(&e.ctx).unwrap(), Event::new(&e.ctx).unwrap());
    for tokens in [1u32, 32] {
        let (mut empty, mut us) = (Vec::new(), Vec::new());
        for round in 0..ROUNDS as i64 + 20 {
            // Few distinct tokens: the rows are in the cache, so the GPU's side sets the time.
            let ids: Vec<i64> = (0..i64::from(tokens) + 2).map(|i| 1000 + (i * 7 + round) % 40).collect();
            let mut rows = Vec::new();
            e.hasher.chunk_row_ids(&ids[2..], [ids[0], ids[1]], &mut rows);
            r.submit_round(rows.concat()).unwrap();
            let t = r.table();
            let (cache, slots, tab, n) = (r.cache_device_ptr(), t.slots_device_ptr(), t.device_ptr(), tokens * NUM_HEADS as u32);
            s.wait_value32(t.complete_device_ptr(), 1, WaitCond::Eq).unwrap();
            // Two events with nothing between them: what the reading itself costs.
            a.record(&s).unwrap();
            b.record(&s).unwrap();
            unsafe { s.launch(&e.gather, &e.gather_cfg(tokens), &mut args![cache, slots, e8.device_ptr()]).unwrap() };
            c.record(&s).unwrap();
            unsafe { s.launch(&e.done, &LaunchConfig::linear(1, 32), &mut args![tab, n]).unwrap() };
            s.synchronize().unwrap();
            // The first launches load the kernels' code.
            if round >= 20 {
                empty.push(b.elapsed_ms_since(&a).unwrap() * 1e3);
                us.push(c.elapsed_ms_since(&b).unwrap() * 1e3);
            }
        }
        us.sort_by(f32::total_cmp);
        empty.sort_by(f32::total_cmp);
        println!(
            "wait to reset, {tokens} tokens: at least {:.1} us, median {:.1}, 99th percentile {:.1}, of {ROUNDS}; two events alone: median {:.1}",
            us[0], us[ROUNDS / 2], us[ROUNDS * 99 / 100], empty[ROUNDS / 2]
        );
    }
    assert_eq!(r.table().error(), 0);
    r.stop().unwrap();
}

/// p50/p99 of a decode round's PLE reads (one token, 16 cold rows) while the
/// GPU streams weights at full bandwidth. Run under the GPU lock:
/// `flock .gpu-bench.lock cargo test --release -p dgx-ple --test reader -- --ignored --nocapture`.
#[test]
#[ignore]
fn decode_read_latency_under_weight_streaming() {
    let e = env();
    // PLE_SQPOLL=0 turns SQPOLL off; PLE_SQPOLL_CPUS=a,b pins its threads.
    let mut cfg = ReaderConfig { cache_bytes: 256 << 20, ..Default::default() };
    if std::env::var("PLE_SQPOLL").is_ok_and(|v| v == "0") {
        cfg.sqpoll = false;
    }
    if let Ok(v) = std::env::var("PLE_SQPOLL_CPUS") {
        cfg.sqpoll_cpus = Some(v.split(',').map(|x| x.parse().unwrap()).collect());
    }
    eprintln!("sqpoll {} cpus {:?}, reader cpu {:?}", cfg.sqpoll, cfg.sqpoll_cpus, cfg.reader_cpu);
    let mut r = PleReader::start(&e.ctx, e.table.clone(), cfg).unwrap();
    let e8 = DeviceBuffer::<u8>::alloc(&e.ctx, TOKEN_BYTES).unwrap();
    let s = Stream::new(&e.ctx).unwrap();

    // Background load: dgx_stream_read over 1 GiB, back to back, on its own stream.
    let load = Stream::new(&e.ctx).unwrap();
    let src = DeviceBuffer::<u8>::alloc(&e.ctx, 1 << 30).unwrap();
    let sink = DeviceBuffer::<u32>::alloc(&e.ctx, 96).unwrap();
    let (src_p, n_vec, sink_p) = (src.device_ptr(), (1u64 << 30) / 16, sink.device_ptr());
    let cfg_load = LaunchConfig::linear(96, 512);
    let ev = (dgx_gpu::Event::new(&e.ctx).unwrap(), dgx_gpu::Event::new(&e.ctx).unwrap());
    ev.0.record(&load).unwrap();
    let n_load = 1200; // several seconds of reads, longer than the rounds
    for _ in 0..n_load {
        unsafe { load.launch(&e.stream_read, &cfg_load, &mut args![src_p, n_vec, sink_p]).unwrap() };
    }
    ev.1.record(&load).unwrap();

    std::thread::sleep(Duration::from_millis(20));
    let clock = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=clocks.sm", "--format=csv,noheader"])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    let mut seed = 77u64;
    let rounds = 1500;
    let t0 = Instant::now();
    for _ in 0..rounds {
        let mut t = [0i64; 3];
        for x in &mut t {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *x = ((seed >> 33) % 248_320) as i64;
        }
        let v = r.submit_round(e.hasher.row_ids(t[2], [t[1], t[0]]).to_vec()).unwrap();
        e.enqueue_round(&s, &r, 1, e8.device_ptr());
        while r.table().consumed() != v {
            std::hint::spin_loop();
        }
    }
    let wall = t0.elapsed().as_secs_f64();
    ev.1.synchronize().unwrap();
    let load_ms = ev.1.elapsed_ms_since(&ev.0).unwrap() as f64;
    let gbs = n_load as f64 * (1u64 << 30) as f64 / (load_ms * 1e6);
    let st = r.stats();
    // Histogram quantiles: within dgx_ple::latency::REL_ERR (3.2%) of the exact ones; max is exact.
    let q = |p: f64| st.latency.quantile(p);
    eprintln!(
        "SM clock {clock}; background stream_read {gbs:.0} GB/s; {rounds} decode rounds in {wall:.2} s \
         ({} misses, {} hits): read latency p50 {:.0} us, p90 {:.0} us, p99 {:.0} us, max {:.0} us",
        st.misses,
        st.hits,
        q(0.5),
        q(0.9),
        q(0.99),
        st.latency.max_us
    );
    assert!(load_ms > wall * 1e3 + 20.0, "the background load ended before the rounds did");
    assert!(q(0.99) <= 1000.0, "p99 {} us exceeds one draft step", q(0.99));
}
