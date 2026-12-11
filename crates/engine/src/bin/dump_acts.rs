//! Dumps the engine's own activations in the reference activations' format,
//! so an offline check can compare them with the reference tensor by tensor.
//!
//! Per reference prompt (the reference activations directory), the engine runs the prompt
//! in steps of 8 rows, then the 16 teacher-forced decode forwards, exactly as
//! `parity` does but without injecting anything. Every tapped tensor is kept
//! at the rows the reference stores; the inputs of recurrent sublayers
//! (`*.attn_hc.block_input`, `layers.1.ple.in`) at every row. Output, per
//! prompt, under `--out DIR/<prompt file stem>/`: `<tensor>.npy` (BF16 as
//! uint16, `mlp_out` as float32), `stored_pos.npy` (sequence positions of
//! the stored rows, ascending), `tokens.npy` (every token fed).
//!
//! ```text
//! dump_acts --out DIR [--dgxw FILE] [--prompts N] [--kv16]
//! ```
//! Needs the whole model (about 80 GB): run under the GPU lock.

use std::collections::{BTreeSet, HashMap};
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::Result;
use dgx_engine::{Options, TapData};
use dgx_parity::refact::{Index, RefActivations};

#[path = "common/load.rs"]
mod load;

fn arg<T: std::str::FromStr>(args: &[String], flag: &str, default: T) -> T {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Writes a C-order .npy file of `rows` x `width` elements of `descr` (`<u2`, `<f4`, `<i8`).
fn write_npy(path: &Path, descr: &str, shape: &[usize], bytes: &[u8]) -> Result<()> {
    let dims = shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", ");
    let dims = if shape.len() == 1 { format!("{dims},") } else { dims };
    let mut h = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': ({dims}), }}");
    let total = 10 + h.len() + 1;
    h.push_str(&" ".repeat(total.next_multiple_of(64) - total));
    h.push('\n');
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(b"\x93NUMPY\x01\x00")?;
    f.write_all(&(h.len() as u16).to_le_bytes())?;
    f.write_all(h.as_bytes())?;
    f.write_all(bytes)?;
    Ok(())
}

/// Rows of one tensor: element bytes, width, and dtype.
struct Acc {
    bytes: Vec<u8>,
    width: usize,
    rows: usize,
    f32: bool,
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dgxw: PathBuf = arg(&args, "--dgxw", PathBuf::from(std::env::var("HOME")? + "/.cache/dgxer/qwen38-flash-next.dgxw"));
    let out: PathBuf = arg(&args, "--out", PathBuf::new());
    anyhow::ensure!(!out.as_os_str().is_empty(), "--out DIR is required");
    let n_prompts: usize = arg(&args, "--prompts", 64);
    let rows = 8;
    let opts = Options { max_ctx: 4096, max_rows: rows, kv_fp8: !args.iter().any(|a| a == "--kv16"), ..Options::default() };
    eprintln!("{opts:?}");
    let mut eng = load::engine_from_dgxw(&dgxw, opts)?;
    let refdir = PathBuf::from("results/ref-activations");
    let index = Index::open(&refdir)?;
    for (pi, e) in index.prompts.iter().take(n_prompts).enumerate() {
        let r = RefActivations::open(&refdir.join(&e.file))?;
        let fwd = r.i64("forward_index")?.data;
        let rix = r.i64("row_index")?.data;
        let prompt: Vec<u32> = r.i64("prompt_token_ids")?.data.iter().map(|&t| t as u32).collect();
        let generated: Vec<u32> = r.i64("generated_token_ids")?.data.iter().map(|&t| t as u32).collect();
        let np = prompt.len();
        // Sequence position of each stored row: prefill row i is position i;
        // decode forward f feeds generated[f - 1] at position np + f - 1.
        let stored: BTreeSet<usize> =
            fwd.iter().zip(&rix).map(|(&f, &x)| if f == 0 { x as usize } else { np + f as usize - 1 }).collect();
        let mut seq: Vec<u32> = prompt.clone();
        seq.extend(&generated[..generated.len() - 1]);
        let mut accs: HashMap<String, Acc> = HashMap::new();
        eng.reset()?;
        let mut g0 = 0usize;
        let mut chunks: Vec<&[u32]> = prompt.chunks(rows).collect();
        for t in &seq[np..] {
            chunks.push(std::slice::from_ref(t));
        }
        for chunk in chunks {
            let mut tap = |name: &str, n: usize, width: usize, data: TapData| -> bool {
                if matches!(data, TapData::I32(_)) {
                    return false;
                }
                let all = name.ends_with(".attn_hc.block_input") || name.ends_with(".ple.in");
                let a = accs.entry(name.to_string()).or_insert_with(|| Acc {
                    bytes: Vec::new(),
                    width,
                    rows: 0,
                    f32: matches!(data, TapData::F32(_)),
                });
                for m in 0..n {
                    if !all && !stored.contains(&(g0 + m)) {
                        continue;
                    }
                    match &data {
                        TapData::Bf16(v) => v[m * width..(m + 1) * width].iter().for_each(|x| a.bytes.extend(x.to_le_bytes())),
                        TapData::F32(v) => v[m * width..(m + 1) * width].iter().for_each(|x| a.bytes.extend(x.to_le_bytes())),
                        TapData::I32(_) => unreachable!(),
                    }
                    a.rows += 1;
                }
                false
            };
            eng.step(chunk, Some(&mut tap))?;
            g0 += chunk.len();
        }
        let dir = out.join(Path::new(&e.file).file_stem().unwrap());
        std::fs::create_dir_all(&dir)?;
        for (name, a) in &accs {
            write_npy(&dir.join(format!("{name}.npy")), if a.f32 { "<f4" } else { "<u2" }, &[a.rows, a.width], &a.bytes)?;
        }
        let sp: Vec<u8> = stored.iter().flat_map(|&p| (p as i64).to_le_bytes()).collect();
        write_npy(&dir.join("stored_pos.npy"), "<i8", &[stored.len()], &sp)?;
        let tk: Vec<u8> = seq.iter().flat_map(|&t| (t as i64).to_le_bytes()).collect();
        write_npy(&dir.join("tokens.npy"), "<i8", &[seq.len()], &tk)?;
        eprintln!("[{}/{}] {} ({} tokens, {} stored rows)", pi + 1, n_prompts.min(index.prompts.len()), e.id, seq.len(), stored.len());
    }
    Ok(())
}
