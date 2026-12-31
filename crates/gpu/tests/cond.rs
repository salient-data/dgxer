//! Conditional graph nodes (WHILE, SWITCH, nested) and executable-graph
//! update on this GPU and driver, with the toy kernels of kernels/graphcond.cu.
//! The round graph depends on all of them (spec risk: "CUDA conditional graph
//! nodes ... misbehave on driver 580").

use std::sync::Arc;

use dgx_gpu::{CondHandle, CondKind, Context, Event, Function, Graph, HostBuffer, LaunchConfig, Module, Stream, args};
use dgx_kernels::names;

struct Env {
    ctx: Arc<Context>,
    set: Function,
    step: Function,
    mark: Function,
    store: Function,
}

/// Serialises the tests: a stream capture fails if another thread synchronises
/// the context meanwhile (DeviceBuffer copies do).
static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn env() -> Env {
    let ctx = Context::new(0).unwrap();
    let m = Module::load(&ctx, dgx_kernels::under_test().image()).unwrap();
    Env {
        set: m.function(names::COND_SET).unwrap(),
        step: m.function(names::COND_WHILE_STEP).unwrap(),
        mark: m.function(names::COND_MARK).unwrap(),
        store: m.function(names::COND_STORE).unwrap(),
        ctx,
    }
}

fn one(pdl: bool) -> LaunchConfig {
    LaunchConfig::linear(1, 32).with_pdl(pdl)
}

/// Device-mapped words the host sets between launches (no graph updates).
/// u[0..4] entry values, u[4..8] counters, u[8..12] limits, u[16..32] marks,
/// u[32..] the step log; f[0..4] running products, f[4..8] stop thresholds.
struct Words {
    u: HostBuffer<u32>,
    f: HostBuffer<f32>,
}

impl Words {
    fn new(ctx: &Arc<Context>) -> Self {
        Self { u: HostBuffer::alloc_zeroed(ctx, 96).unwrap(), f: HostBuffer::alloc_zeroed(ctx, 8).unwrap() }
    }
    fn up(&self, i: usize) -> u64 {
        self.u.device_ptr() + 4 * i as u64
    }
    fn fp(&self, i: usize) -> u64 {
        self.f.device_ptr() + 4 * i as u64
    }
    fn reset(&mut self) {
        self.u.as_mut_slice().fill(0);
        self.f.as_mut_slice().fill(0.0);
    }
}

/// Captures, on `s` (capturing), the draft-loop shape: set the WHILE entry
/// value from u[k], then WHILE { step loop k }, then mark u[16 + k] += 1.
/// `aux` captures the body.
fn draft_loop(e: &Env, s: &Stream, aux: &Stream, w: &Words, k: usize, factor: f32, pdl: bool) -> CondHandle {
    let h = s.conditional_handle(0).unwrap();
    let hh = h.0;
    let entry = w.up(k);
    unsafe { s.launch(&e.set, &one(pdl), &mut args![hh, entry]).unwrap() };
    let body = s.add_conditional(h, CondKind::While).unwrap();
    assert_eq!(body.len(), 1);
    let (counter, log, limit, cum, stop) = (w.up(4 + k), w.up(32 + 16 * k), w.up(8 + k), w.fp(k), w.fp(4 + k));
    aux.begin_capture_into(&body[0]).unwrap();
    unsafe { aux.launch(&e.step, &one(pdl), &mut args![hh, counter, log, limit, cum, factor, stop]).unwrap() };
    aux.end_capture_into().unwrap();
    let mark = w.up(16 + k);
    unsafe { s.launch(&e.mark, &one(pdl), &mut args![mark, 0u32, 1u32]).unwrap() };
    h
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn while_loop_follows_device_values_across_replays() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let e = env();
    let (s, aux) = (Stream::new(&e.ctx).unwrap(), Stream::new(&e.ctx).unwrap());
    let mut w = Words::new(&e.ctx);
    for pdl in [false, true] {
        s.begin_capture().unwrap();
        draft_loop(&e, &s, &aux, &w, 0, 0.8, pdl);
        let exec = s.end_capture().unwrap().instantiate().unwrap();
        // (entry, limit, stop, passes): pass c runs, then the loop continues
        // while c < limit and 0.8^c >= stop.
        for (entry, lim, stp, want) in [(1u32, 5u32, 0.0f32, 5u32), (1, 8, 0.3, 6), (0, 8, 0.0, 0), (1, 1, 0.0, 1), (1, 16, 0.0, 16), (1, 8, 0.9, 1)] {
            w.reset();
            w.u.as_mut_slice()[0] = entry;
            w.u.as_mut_slice()[8] = lim;
            w.f.as_mut_slice()[0] = 1.0;
            w.f.as_mut_slice()[4] = stp;
            exec.launch(&s).unwrap();
            s.synchronize().unwrap();
            let u = w.u.as_slice();
            assert_eq!(u[4], want, "pdl {pdl}: entry {entry}, limit {lim}, stop {stp}");
            assert!((0..want as usize).all(|i| u[32 + i] == i as u32 + 1), "passes in order");
            assert_eq!(u[16], 1, "the node's successor ran once");
        }
    }
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn switch_runs_the_selected_branch() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let e = env();
    let (s, aux) = (Stream::new(&e.ctx).unwrap(), Stream::new(&e.ctx).unwrap());
    let mut w = Words::new(&e.ctx);
    s.begin_capture().unwrap();
    let h = s.conditional_handle(0).unwrap();
    let (hh, sel) = (h.0, w.up(0));
    unsafe { s.launch(&e.set, &one(true), &mut args![hh, sel]).unwrap() };
    let bodies = s.add_conditional(h, CondKind::Switch(4)).unwrap();
    assert_eq!(bodies.len(), 4);
    let out = w.up(16);
    for (b, body) in bodies.iter().enumerate() {
        aux.begin_capture_into(body).unwrap();
        // Branch b runs b + 1 kernels, some with PDL.
        for i in 0..=b {
            unsafe { aux.launch(&e.mark, &one(i % 2 == 1), &mut args![out, b as u32, 1u32]).unwrap() };
        }
        aux.end_capture_into().unwrap();
    }
    let exec = s.end_capture().unwrap().instantiate().unwrap();
    for v in [0u32, 3, 1, 2, 7] {
        w.reset();
        w.u.as_mut_slice()[0] = v;
        exec.launch(&s).unwrap();
        s.synchronize().unwrap();
        let want: Vec<u32> = (0..4).map(|b| if b == v { b + 1 } else { 0 }).collect();
        assert_eq!(&w.u.as_slice()[16..20], &want[..], "value {v}");
    }
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn while_loops_nested_in_switch_branches() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    // The round's shape: SWITCH on the row count, each branch with its own
    // forward and its own draft WHILE loop.
    let e = env();
    let (s, aux, aux2) = (Stream::new(&e.ctx).unwrap(), Stream::new(&e.ctx).unwrap(), Stream::new(&e.ctx).unwrap());
    let mut w = Words::new(&e.ctx);
    let ex = |w: &mut Words, sel: u32| {
        s.begin_capture().unwrap();
        let h = s.conditional_handle(0).unwrap();
        let (hh, selp) = (h.0, w.up(12));
        unsafe { s.launch(&e.set, &one(true), &mut args![hh, selp]).unwrap() };
        let bodies = s.add_conditional(h, CondKind::Switch(3)).unwrap();
        for (b, body) in bodies.iter().enumerate() {
            aux.begin_capture_into(body).unwrap();
            draft_loop(&e, &aux, &aux2, w, b, 0.5 + 0.2 * b as f32, true);
            aux.end_capture_into().unwrap();
        }
        let exec = s.end_capture().unwrap().instantiate().unwrap();
        let _ = sel;
        exec
    };
    let exec = ex(&mut w, 0);
    for sel in [2u32, 0, 1, 2] {
        w.reset();
        let u = w.u.as_mut_slice();
        u[12] = sel;
        u[..3].fill(1);
        u[8..11].fill(10);
        w.f.as_mut_slice()[..3].fill(1.0);
        w.f.as_mut_slice()[4..7].fill(0.2);
        exec.launch(&s).unwrap();
        s.synchronize().unwrap();
        // factor 0.5 / 0.7 / 0.9 until the product drops below 0.2: 3, 5, 10 (limit) passes.
        let passes = [3u32, 5, 10];
        let u = w.u.as_slice();
        for b in 0..3 {
            let want = if b as u32 == sel { passes[b] } else { 0 };
            assert_eq!(u[4 + b], want, "branch {b} with selector {sel}");
            assert_eq!(u[16 + b], (b as u32 == sel) as u32);
        }
    }
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn exec_update_swaps_kernel_arguments_in_a_graph_with_conditionals() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let e = env();
    let (s, aux) = (Stream::new(&e.ctx).unwrap(), Stream::new(&e.ctx).unwrap());
    let mut w = Words::new(&e.ctx);
    let capture = |w: &Words, factor: f32| -> Graph {
        s.begin_capture().unwrap();
        draft_loop(&e, &s, &aux, w, 0, factor, true);
        s.end_capture().unwrap()
    };
    let exec = capture(&w, 0.5).instantiate().unwrap();
    let run = |w: &mut Words| {
        w.reset();
        w.u.as_mut_slice()[0] = 1;
        w.u.as_mut_slice()[8] = 20;
        w.f.as_mut_slice()[0] = 1.0;
        w.f.as_mut_slice()[4] = 0.1;
        exec.launch(&s).unwrap();
        s.synchronize().unwrap();
        w.u.as_slice()[4]
    };
    assert_eq!(run(&mut w), 4, "0.5^c >= 0.1 for c <= 3: 4 passes");
    assert!(exec.update(&capture(&w, 0.9)).unwrap(), "same topology must update");
    assert_eq!(run(&mut w), 20, "0.9^c >= 0.1 up to c = 21: the limit of 20 passes applies");
    // A different topology (an extra kernel) is refused and leaves the graph intact.
    s.begin_capture().unwrap();
    draft_loop(&e, &s, &aux, &w, 0, 0.5, true);
    let m = w.up(20);
    unsafe { s.launch(&e.mark, &one(true), &mut args![m, 0u32, 1u32]).unwrap() };
    let other = s.end_capture().unwrap();
    assert!(!exec.update(&other).unwrap());
    assert_eq!(run(&mut w), 20, "the refused update left the 0.9 graph");
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn while_pass_overhead() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    // Cost of one WHILE pass with a single tiny kernel in the body.
    let e = env();
    let (s, aux) = (Stream::new(&e.ctx).unwrap(), Stream::new(&e.ctx).unwrap());
    let mut w = Words::new(&e.ctx);
    s.begin_capture().unwrap();
    // Each replay zeroes the step counter on the device. A host write between
    // queued launches lands before the GPU runs them, so the counter would keep
    // counting across replays (one pass per replay, and the step log written
    // past its 64 words).
    let counter = w.up(4);
    unsafe { s.launch(&e.store, &one(true), &mut args![counter, 0u32]).unwrap() };
    draft_loop(&e, &s, &aux, &w, 0, 1.0, true);
    let exec = s.end_capture().unwrap().instantiate().unwrap();
    let (e0, e1) = (Event::new(&e.ctx).unwrap(), Event::new(&e.ctx).unwrap());
    let mut times = Vec::new();
    for passes in [1u32, 9] {
        w.reset();
        w.u.as_mut_slice()[0] = 1;
        w.u.as_mut_slice()[8] = passes;
        w.f.as_mut_slice()[0] = 1.0;
        exec.launch(&s).unwrap();
        s.synchronize().unwrap();
        let n = 200;
        e0.record(&s).unwrap();
        for _ in 0..n {
            exec.launch(&s).unwrap();
        }
        e1.record(&s).unwrap();
        e1.synchronize().unwrap();
        times.push(e1.elapsed_ms_since(&e0).unwrap() as f64 * 1e3 / n as f64);
    }
    eprintln!("graph with 1 WHILE pass: {:.1} us; 9 passes: {:.1} us; {:.2} us per extra pass", times[0], times[1], (times[1] - times[0]) / 8.0);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn stream_wait_value_is_refused_inside_a_conditional_body() {
    // cuStreamWaitValue32 captures into a conditional body but the graph does
    // not instantiate (driver 580: memop nodes are not allowed in bodies), so
    // the round puts its PLE join between two SWITCH nodes instead.
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let e = env();
    let (s, aux) = (Stream::new(&e.ctx).unwrap(), Stream::new(&e.ctx).unwrap());
    let w = Words::new(&e.ctx);
    s.begin_capture().unwrap();
    let h = s.conditional_handle(0).unwrap();
    let bodies = s.add_conditional(h, CondKind::Switch(2)).unwrap();
    aux.begin_capture_into(&bodies[1]).unwrap();
    aux.wait_value32(w.up(1), 7, dgx_gpu::WaitCond::Geq).unwrap();
    aux.end_capture_into().unwrap();
    let g = s.end_capture().unwrap();
    assert!(g.instantiate().is_err());
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn stream_wait_value_between_two_switches() {
    // SWITCH_A(v) -> wait(word == 1) -> SWITCH_B(v), both set from one value:
    // the round's layer 0, PLE join, rest of the forward.
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let e = env();
    let (s, aux) = (Stream::new(&e.ctx).unwrap(), Stream::new(&e.ctx).unwrap());
    let mut w = Words::new(&e.ctx);
    s.begin_capture().unwrap();
    let (ha, hb) = (s.conditional_handle(0).unwrap(), s.conditional_handle(0).unwrap());
    let sel = w.up(0);
    for h in [ha, hb] {
        let hh = h.0;
        unsafe { s.launch(&e.set, &one(false), &mut args![hh, sel]).unwrap() };
    }
    let out = w.up(16);
    let a = s.add_conditional(ha, CondKind::Switch(3)).unwrap();
    for (i, body) in a.iter().enumerate() {
        aux.begin_capture_into(body).unwrap();
        unsafe { aux.launch(&e.mark, &one(true), &mut args![out, i as u32, 1u32]).unwrap() };
        aux.end_capture_into().unwrap();
    }
    s.wait_value32(w.up(1), 1, dgx_gpu::WaitCond::Eq).unwrap();
    let b = s.add_conditional(hb, CondKind::Switch(3)).unwrap();
    for (i, body) in b.iter().enumerate() {
        aux.begin_capture_into(body).unwrap();
        unsafe { aux.launch(&e.mark, &one(true), &mut args![out, 4 + i as u32, 1u32]).unwrap() };
        aux.end_capture_into().unwrap();
    }
    let exec = s.end_capture().unwrap().instantiate().unwrap();
    for v in [2u32, 0] {
        w.reset();
        w.u.as_mut_slice()[0] = v;
        exec.launch(&s).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(30));
        let u = w.u.as_slice();
        assert_eq!((u[16 + v as usize], u[20 + v as usize]), (1, 0), "branch A ran, B waits");
        unsafe { std::ptr::write_volatile(&mut w.u.as_mut_slice()[1], 1) };
        s.synchronize().unwrap();
        let u = w.u.as_slice();
        let want: Vec<u32> = (0..8).map(|i| ((i % 4) as u32 == v && i % 4 < 3) as u32).collect();
        assert_eq!(&u[16..24], &want[..], "value {v}");
    }
}
