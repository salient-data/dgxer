//! The MTP draft draw and the round layout behind a kernel that writes one of their inputs late.
//!
//! The decode round launches both kernels with the early-launch flag, so each may start before the kernel ahead of it has
//! finished, and must wait before it reads what that kernel writes. Here the kernel ahead is `dgx_late_copy_u32`: it
//! lets the next kernel start at once, spins for about a millisecond, and only then replaces the old values (zeros) of
//! one input. The same kernel has just read those old values, so that a cache may hold them. The results must equal, bit
//! for bit, those of a launch that waits for everything. The data is synthetic: no checkpoint and no fixture.
//!
//! Every input is proven twice. The old values must give other results than the good ones, and a control,
//! `dgx_early_copy_u32`, which reads the late data without a wait, must see old values. Both kernels exist for every
//! model. Every test launches CUDA: run them under the GPU lock.

use std::mem::{offset_of, size_of_val};
use std::sync::{Arc, Mutex, MutexGuard};

use dgx_gpu::{CondKind, Context, DeviceBuffer, Function, GraphExec, LaunchConfig, Module, Stream, args};
use dgx_kernels::names;
use dgx_spec::round::RoundState;
use dgx_spec::sample::{MAX_CAND, MODE_GREEDY, MODE_LIST, SampleRow, SampleSeq};

/// Clock cycles the late write waits: about a millisecond.
const CYCLES: u32 = 2_000_000;
const REPEATS: usize = 32;
/// Fills outputs before each launch, so that a word the kernel does not write compares equal.
const UNSET: u32 = 0xa5a5_a5a5;

/// One test at a time: a graph capture fails if another thread waits for the context.
static GPU: Mutex<()> = Mutex::new(());

struct Env {
    stream: Stream,
    late: Function,
    early: Function,
    module: Arc<Module>,
    ctx: Arc<Context>,
    _gpu: MutexGuard<'static, ()>,
}

/// Words of device memory that the kernel under test reads.
struct Input {
    name: &'static str,
    /// Where the kernel reads them.
    at: u64,
    words: Vec<u32>,
    good: DeviceBuffer<u32>,
    zeros: DeviceBuffer<u32>,
    /// What the control read.
    seen: DeviceBuffer<u32>,
}

/// The launches of one test. None of them waits for the device.
struct Launches<'a> {
    /// Fills the outputs with [`UNSET`] and waits. It touches no input.
    reset: &'a dyn Fn(),
    /// The kernel under test, without the early-launch flag and with nothing written late.
    wait: &'a dyn Fn(),
    /// Input `i` written late, then the kernel under test with the early-launch flag.
    late: &'a dyn Fn(usize),
    /// Input `i` written late, then the early copy of it.
    control: &'a dyn Fn(usize),
    /// The results. It waits.
    out: &'a dyn Fn() -> Vec<u32>,
}

/// The 32-bit words of values that have no padding bytes, or whose padding is zeroed.
fn words<T: Copy>(v: &[T]) -> Vec<u32> {
    assert!(size_of_val(v).is_multiple_of(4) && align_of::<T>() >= 4);
    // SAFETY: the values are initialised, padding included, and aligned for u32.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u32>(), size_of_val(v) / 4) }.to_vec()
}

impl Env {
    fn new() -> Self {
        let gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let ctx = Context::new(0).unwrap();
        let module = Module::load(&ctx, dgx_kernels::under_test().image()).unwrap();
        let (late, early) = (module.function(names::LATE_COPY_U32).unwrap(), module.function(names::EARLY_COPY_U32).unwrap());
        Self { stream: Stream::new(&ctx).unwrap(), late, early, module, ctx, _gpu: gpu }
    }

    fn sync(&self) {
        self.stream.synchronize().unwrap();
    }

    fn upload(&self, words: &[u32]) -> DeviceBuffer<u32> {
        let mut d = DeviceBuffer::alloc(&self.ctx, words.len()).unwrap();
        d.copy_from_host(words).unwrap();
        d
    }

    fn input(&self, name: &'static str, at: u64, words: Vec<u32>) -> Input {
        assert!(words.iter().any(|&w| w != 0), "{name}: the good values must differ from the old ones");
        let (good, zeros, seen) = (self.upload(&words), self.upload(&vec![0; words.len()]), self.upload(&vec![UNSET; words.len()]));
        Input { name, at, words, good, zeros, seen }
    }

    /// Launches the copy that lets the next kernel start, waits `cycles`, and then writes. One block per SM.
    fn copy_on(&self, stream: &Stream, from: u64, to: u64, n: usize, cycles: u32) {
        let n = n as u32;
        // SAFETY: the callers give two device ranges of n words.
        unsafe { stream.launch(&self.late, &LaunchConfig::linear(48, 256), &mut args![from, to, n, cycles]).unwrap() };
    }

    fn late_write(&self, i: &Input) {
        self.copy_on(&self.stream, i.good.device_ptr(), i.at, i.words.len(), CYCLES);
    }

    fn early_read(&self, i: &Input) {
        let (from, to, n) = (i.at, i.seen.device_ptr(), i.words.len() as u32);
        // SAFETY: both ranges hold n words.
        unsafe { self.stream.launch(&self.early, &LaunchConfig::linear(48, 256).with_pdl(true), &mut args![from, to, n]).unwrap() };
    }

    /// Copies n words and waits.
    fn set(&self, from: u64, to: u64, n: usize) {
        self.copy_on(&self.stream, from, to, n, 0);
        self.sync();
    }

    /// Fills an input with its good or its old values, and waits.
    fn put(&self, i: &Input, good: bool) {
        self.set(if good { i.good.device_ptr() } else { i.zeros.device_ptr() }, i.at, i.words.len());
    }

    /// Writes each of `inputs` late in turn. `in_outs` are the inputs that the kernel also writes.
    fn check(&self, what: &str, inputs: &[Input], in_outs: &[usize], l: &Launches) {
        assert!(!inputs.is_empty(), "{what}: no inputs");
        for i in inputs {
            self.put(i, true);
        }
        (l.reset)();
        (l.wait)();
        self.sync();
        let want = (l.out)();
        for (i, input) in inputs.iter().enumerate() {
            let mut control_saw_old = 0;
            for k in 0..REPEATS {
                // The kernel reads the old values of this input and the good ones of the others.
                for (j, other) in inputs.iter().enumerate() {
                    self.put(other, j != i);
                }
                (l.reset)();
                (l.wait)();
                self.sync();
                assert!((l.out)() != want, "{what}, {}: old values give the same results, so this input tests nothing", input.name);
                // This input stays as it is: a rewrite here could drop its old values from a cache.
                for &j in in_outs.iter().filter(|&&j| j != i) {
                    self.put(&inputs[j], true);
                }
                (l.reset)();
                (l.late)(i);
                self.sync();
                assert!((l.out)() == want, "{what}: {} written late, repeat {k}: other results than a launch that waits", input.name);

                self.put(input, false);
                self.set(self.upload(&vec![UNSET; input.words.len()]).device_ptr(), input.seen.device_ptr(), input.words.len());
                (l.control)(i);
                self.sync();
                let seen = input.seen.to_vec().unwrap();
                control_saw_old += usize::from(seen.iter().zip(&input.words).any(|(&s, &good)| s == 0 && good != 0));
            }
            eprintln!("{what}, {}: {REPEATS} repeats equal; the control read old data in {control_saw_old}", input.name);
            assert!(control_saw_old > 0, "{what}, {}: the control never read old data, so the write was not late", input.name);
        }
    }
}

/// Sequences the draft step draws for, the draft index of the step, and the ring entries of a sequence.
const SEQS: usize = 4;
const STEP: u32 = 3;
const STRIDE: usize = 8;
const ROW_START: [u32; SEQS] = [2, 9, 16, 23];
/// Target rows: past the last `ROW_START + STEP`.
const ROWS: usize = 32;
/// The second sequence drafts nothing (its drafts are copied).
const SKIP: [u32; SEQS] = [0, 1, 0, 0];
/// The sequence whose row is greedy: it takes the row's argmax. The others draw from their candidate lists.
const GREEDY: usize = 2;

/// Inputs: the sequences, sample_prep's rows, the step word, the skip words and the cumulative q. Left out: the ring
/// stride, a scalar. The other buffers are only written.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn mtp_draft_pick_reads_every_input_after_it_is_written() {
    let env = Env::new();
    let f = env.module.function(names::MTP_DRAFT_PICK).unwrap();
    let seqs: [SampleSeq; SEQS] = std::array::from_fn(|s| SampleSeq {
        row_start: ROW_START[s],
        pos0: 100 + s as u32,
        temperature: 1.0,
        top_p: 1.0,
        seed: 0x9e37_79b9_7f4a_7c15 + s as u64,
        ..Default::default()
    });
    let total = (MAX_CAND * (MAX_CAND + 1) / 2) as f32;
    let rows: [SampleRow; SEQS] = std::array::from_fn(|s| SampleRow {
        mode: if s == GREEDY { MODE_GREEDY } else { MODE_LIST },
        status: 0,
        argmax: 700 + s as i32,
        n: MAX_CAND as i32,
        temp: 1.0,
        m: 0.0,
        thr_key: 0,
        inv_z: 0.0,
        ids: std::array::from_fn(|l| (1000 * s + l + 1) as i32),
        p: std::array::from_fn(|l| (l + 1) as f32 / total),
    });
    let good: [(&'static str, Vec<u32>); 5] = [
        ("seqs", words(&seqs)),
        ("rows", words(&rows)),
        ("step", vec![STEP]),
        ("skip", SKIP.to_vec()),
        ("cum_q", vec![0.5f32.to_bits(); SEQS]),
    ];
    let live: Vec<DeviceBuffer<u32>> = good.iter().map(|(_, w)| env.upload(&vec![0; w.len()])).collect();
    let inputs: Vec<Input> = good.into_iter().zip(&live).map(|((name, w), b)| env.input(name, b.device_ptr(), w)).collect();

    // tokens, q_ids, q_p, next_tok, ring.
    let outputs: Vec<DeviceBuffer<u32>> =
        [ROWS, ROWS * MAX_CAND, ROWS * MAX_CAND, SEQS, SEQS * STRIDE].iter().map(|&n| env.upload(&vec![UNSET; n])).collect();
    let unset = env.upload(&vec![UNSET; ROWS * MAX_CAND]);

    let p: Vec<u64> = live.iter().map(|b| b.device_ptr()).collect();
    let o: Vec<u64> = outputs.iter().map(|b| b.device_ptr()).collect();
    let launch = |pdl: bool| {
        let cfg = LaunchConfig::linear(SEQS as u32, 64).with_pdl(pdl);
        let stride = STRIDE as i32;
        // SAFETY: every row the kernel writes, with old or good values, is below ROWS, and every ring entry below
        // SEQS * STRIDE.
        unsafe {
            env.stream
                .launch(&f, &cfg, &mut args![p[0], p[1], p[2], o[0], o[1], o[2], o[3], p[4], o[4], stride, p[3]])
                .unwrap()
        };
    };
    let reset = || {
        for b in &outputs {
            env.set(unset.device_ptr(), b.device_ptr(), b.len());
        }
    };
    let out = || {
        let mut v: Vec<u32> = outputs.iter().flat_map(|b| b.to_vec().unwrap()).collect();
        v.extend(live[4].to_vec().unwrap());
        v
    };

    // With the good values the greedy sequence takes its argmax, and the others, but the skipped one, one of their own
    // candidates.
    for i in &inputs {
        env.put(i, true);
    }
    reset();
    launch(false);
    env.sync();
    let next = outputs[3].to_vec().unwrap();
    for (s, &tok) in next.iter().enumerate() {
        if SKIP[s] != 0 {
            assert_eq!(tok, UNSET, "sequence {s} is skipped");
        } else if s == GREEDY {
            assert_eq!(tok, 700 + s as u32, "sequence {s} is greedy");
        } else {
            assert!((1000 * s as u32 + 1..=1000 * s as u32 + MAX_CAND as u32).contains(&tok), "sequence {s} drew {tok}");
        }
    }

    env.check(
        "mtp_draft_pick",
        &inputs,
        &[4],
        &Launches {
            reset: &reset,
            wait: &|| launch(false),
            late: &|i| {
                env.late_write(&inputs[i]);
                launch(true);
            },
            control: &|i| {
                env.late_write(&inputs[i]);
                env.early_read(&inputs[i]);
            },
            out: &out,
        },
    );
}

/// The SWITCH bodies of the test graph: the branches of 0 to 32 rows.
const BRANCHES: u32 = 33;
/// Lanes of the test round.
const LANES: usize = 4;

/// A field of RoundState: its name, its first word and its words.
macro_rules! field {
    ($st:expr, $f:ident) => {
        (stringify!($f), offset_of!(RoundState, $f) / 4, size_of_val(&$st.$f) / 4)
    };
}

/// Four lanes, the second one off: 3 + 2 + 1 = 6 rows.
fn round_state(max_rows: u32, pad_min: u32, error: u32) -> Box<RoundState> {
    let mut st = RoundState::zeroed();
    st.round = 7;
    st.n_seqs = LANES as u32;
    st.max_rows = max_rows;
    st.pad_min = pad_min;
    st.error = error;
    st.run[..LANES].copy_from_slice(&[1, 0, 1, 1]);
    st.n_drafts[..LANES].copy_from_slice(&[2, 3, 1, 0]);
    st.len[..LANES].copy_from_slice(&[10, 20, 30, 40]);
    st.last_token[..LANES].copy_from_slice(&[501, 502, 503, 504]);
    for (i, v) in st.draft_tok.iter_mut().enumerate() {
        *v = 2000 + i as i32;
    }
    for (i, v) in st.draft_q_ids.iter_mut().enumerate() {
        *v = 1 + i as i32;
    }
    for (i, v) in st.draft_q_p.iter_mut().enumerate() {
        *v = (1 + i % MAX_CAND) as f32 / 4096.0;
    }
    st
}

/// One state and the inputs that are written late in it. `fields` are RoundState fields; `in_outs` index the inputs
/// (the fields, then `params` if `with_params`) that the kernel also writes. `rows` and `error` are what the kernel
/// publishes with the good values, and `branch` what it gives both SWITCHes.
struct Round {
    what: &'static str,
    state: Box<RoundState>,
    fields: Vec<(&'static str, usize, usize)>,
    with_params: bool,
    in_outs: &'static [usize],
    rows: u32,
    branch: u32,
    error: u32,
}

fn round_case(env: &Env, c: Round) {
    let f = env.module.function(names::ROUND_PREP).unwrap();
    let image = words(std::slice::from_ref(&*c.state));
    let state = env.upload(&image);
    let params: [SampleSeq; dgx_spec::round::MAX_SEQ] = std::array::from_fn(|s| SampleSeq {
        temperature: 0.5 + s as f32,
        top_k: 20,
        top_p: 0.9,
        min_p: 0.05,
        seed: 99 + s as u64,
        ..Default::default()
    });
    let params = words(&params);
    let live_params = env.upload(&vec![0; params.len()]);
    // The params stay good when they are not an input.
    if !c.with_params {
        env.set(env.upload(&params).device_ptr(), live_params.device_ptr(), params.len());
    }

    let at = |word: usize| state.device_ptr() + 4 * word as u64;
    let mut inputs: Vec<Input> =
        c.fields.iter().map(|&(name, off, n)| env.input(name, at(off), image[off..off + n].to_vec())).collect();
    if c.with_params {
        inputs.push(env.input("params", live_params.device_ptr(), params.clone()));
    }

    // What the kernel only writes, and what it reads and writes.
    let written = [
        field!(c.state, rows),
        field!(c.state, seqs),
        field!(c.state, tokens),
        field!(c.state, row_seq),
        field!(c.state, vq_tok),
        field!(c.state, vq_ids),
        field!(c.state, vq_p),
        field!(c.state, qsa_seqs),
    ];
    let updated = [field!(c.state, round), field!(c.state, error)];
    let unset = env.upload(&vec![UNSET; written.iter().map(|w| w.2).max().unwrap()]);
    let (seen_a, seen_b) = (env.upload(&[UNSET]), env.upload(&[UNSET]));
    // Body n of a SWITCH records n + 1.
    let marks = env.upload(&(1..=BRANCHES).collect::<Vec<u32>>());
    let side = Stream::new(&env.ctx).unwrap();

    let capture = |nodes: &dyn Fn()| -> GraphExec {
        env.stream.begin_capture().unwrap();
        nodes();
        env.stream.end_capture().unwrap().instantiate().unwrap()
    };
    // The round's first kernel and its two forward SWITCHes; with `late`, that input is written just ahead of it.
    let graph = |late: Option<usize>| {
        capture(&|| {
            // A default past every body: a kernel that sets nothing runs none.
            let ha = env.stream.conditional_handle(BRANCHES).unwrap();
            let hb = env.stream.conditional_handle(BRANCHES).unwrap();
            if let Some(i) = late {
                env.late_write(&inputs[i]);
            }
            let cfg = LaunchConfig::linear(1, dgx_spec::round::MAX_SEQ as u32).with_pdl(late.is_some());
            let (st, q, a, b) = (state.device_ptr(), live_params.device_ptr(), ha.0, hb.0);
            // SAFETY: a whole RoundState and MAX_SEQ params; old and good values keep every row and slot in range.
            unsafe { env.stream.launch(&f, &cfg, &mut args![st, q, a, b]).unwrap() };
            for (handle, seen) in [(ha, &seen_a), (hb, &seen_b)] {
                let bodies = env.stream.add_conditional(handle, CondKind::Switch(BRANCHES)).unwrap();
                for (n, body) in bodies.iter().enumerate() {
                    side.begin_capture_into(body).unwrap();
                    env.copy_on(&side, marks.device_ptr() + 4 * n as u64, seen.device_ptr(), 1, 0);
                    side.end_capture_into().unwrap();
                }
            }
        })
    };
    let wait = graph(None);
    let late: Vec<GraphExec> = (0..inputs.len()).map(|i| graph(Some(i))).collect();
    let control: Vec<GraphExec> = (0..inputs.len())
        .map(|i| {
            capture(&|| {
                env.late_write(&inputs[i]);
                env.early_read(&inputs[i]);
            })
        })
        .collect();

    let reset = || {
        for &(_, off, n) in &written {
            env.set(unset.device_ptr(), at(off), n);
        }
        env.set(unset.device_ptr(), seen_a.device_ptr(), 1);
        env.set(unset.device_ptr(), seen_b.device_ptr(), 1);
    };
    let out = || {
        let s = state.to_vec().unwrap();
        let mut v: Vec<u32> = written.iter().chain(&updated).flat_map(|&(_, off, n)| s[off..off + n].to_vec()).collect();
        v.extend(seen_a.to_vec().unwrap());
        v.extend(seen_b.to_vec().unwrap());
        v
    };

    // With the good values the kernel lays out the expected rows and takes the expected branch.
    for i in &inputs {
        env.put(i, true);
    }
    reset();
    wait.launch(&env.stream).unwrap();
    env.sync();
    let s = state.to_vec().unwrap();
    assert_eq!(s[offset_of!(RoundState, rows) / 4], c.rows, "{}: rows", c.what);
    assert_eq!(s[offset_of!(RoundState, error) / 4], c.error, "{}: error", c.what);
    assert_eq!([seen_a.to_vec().unwrap()[0], seen_b.to_vec().unwrap()[0]], [c.branch + 1; 2], "{}: branch", c.what);
    // The check below starts from the state as uploaded.
    env.set(env.upload(&image).device_ptr(), state.device_ptr(), image.len());

    env.check(
        c.what,
        &inputs,
        c.in_outs,
        &Launches {
            reset: &reset,
            wait: &|| wait.launch(&env.stream).unwrap(),
            late: &|i| late[i].launch(&env.stream).unwrap(),
            control: &|i| control[i].launch(&env.stream).unwrap(),
            out: &out,
        },
    );
}

/// Every RoundState field the kernel loads, and the params, in two states: a padded round, and a round over its row cap,
/// the only one that reads the cap and the error word. Left out: the two SWITCH handles, scalars.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn round_prep_reads_every_input_after_it_is_written() {
    let env = Env::new();
    // 6 rows padded to 10.
    let st = round_state(32, 10, 0);
    let fields = vec![
        field!(st, round),
        field!(st, n_seqs),
        field!(st, run),
        field!(st, n_drafts),
        field!(st, pad_min),
        field!(st, len),
        field!(st, last_token),
        field!(st, draft_tok),
        field!(st, draft_q_ids),
        field!(st, draft_q_p),
    ];
    round_case(
        &env,
        Round { what: "round_prep, padded", state: st, fields, with_params: true, in_outs: &[0], rows: 6, branch: 10, error: 0 },
    );

    // 6 rows over a cap of 4: the kernel adds bit 1 to the error word, which holds bit 2 from the round before.
    let st = round_state(4, 0, 2);
    let fields = vec![field!(st, round), field!(st, error), field!(st, max_rows)];
    round_case(
        &env,
        Round { what: "round_prep, over the cap", state: st, fields, with_params: false, in_outs: &[0, 1], rows: 6, branch: 6, error: 3 },
    );
}
