//! The nodes of the round graph, down into the bodies of its loops and switches, with nothing in the model's place. It
//! names no setting that a version of the capture may lack, so it can run on two versions and compare them.

use dgx_gpu::{Context, Module, Stream, with_bodies};
use dgx_kernels::{names, under_test};
use dgx_spec::round::{CopyRound, RoundBufs};

const VOCAB: i32 = 248_320;

/// The nodes of the graph and of each body, in the order of the capture, for the forms of the round that a server captures: rows, drafts by copying, draft 0 from the catch-up. The addresses of the
/// copy index and of the log-sums are made up: these graphs are never launched.
pub fn forms(module: &std::sync::Arc<Module>, streams: &[Stream; 4], b: &mut RoundBufs) -> Vec<(String, Vec<usize>)> {
    let mut out = Vec::new();
    for rows in [8, 32, 40, 64] {
        for (copy, step0) in [(false, false), (true, false), (false, true), (true, true)] {
            b.max_rows = rows as u32;
            b.lse_src = 4096;
            b.draft_step0_in_init = step0;
            b.copy = copy.then_some(CopyRound { hist: 4096, table: 4096, hlen: 4096, ctx_max: 1024, k: 9, nb_log2: 8, width: 8, c_min: 2, seq_max: 31, wide: 16 });
            let [s, t, u, v] = streams;
            let (g, bodies) = with_bodies(|| b.capture(module, [s, t, u, v], rows, &mut |_, _| {}, &mut |_| {}, &mut |_, _| {}, &mut |_| {}, &mut |_| {})).unwrap();
            let nodes = std::iter::once(g.node_count()).chain(bodies.iter().map(|b| b.node_count())).collect::<Result<Vec<_>, _>>().unwrap();
            out.push((format!("rows {rows} copy {copy} step0 {step0}"), nodes));
        }
    }
    out
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn the_nodes_of_every_form() {
    let ctx = Context::new(0).unwrap();
    let module = Module::load(&ctx, under_test().image()).unwrap();
    if module.function(names::MTP_DRAFT_PICK).is_err() {
        println!("ROUND NODES: skipped, this build has no drafter");
        return;
    }
    let streams = std::array::from_fn(|_| Stream::new(&ctx).unwrap());
    let mut b = RoundBufs::new(&ctx, 8, VOCAB).unwrap();
    for (form, n) in forms(&module, &streams, &mut b) {
        println!("ROUND NODES: {form}: {} in {} graphs: {n:?}", n.iter().sum::<usize>(), n.len());
    }
}
