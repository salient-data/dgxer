//! What the check at the server's start counts beside the weights: the key-value pool with the snapshots, the engine's
//! other buffers with the process, and with image input on the vision tower and the pictures' host memory. A start that
//! the sum refuses is told what to change to get room.
//!
//! With image input on, the reserve ([`RESERVE_BYTES`]) must stay free too, and a start that does not fit is refused. With
//! image input off only a start whose weights do not fit is refused. Releases up to v1.13 counted the weights alone there, so a
//! start that the sum speaks against may have worked: it goes on, and is told the same as a refused one ([`said`]).

use std::path::Path;

use anyhow::{Context as _, Result};
use dgx_engine::vision::{buffer_bytes, weight_bytes};
use dgx_engine::{Options, PAGE, Working};
use dgx_loader::{RESERVE_BYTES, VisionMemory, required_with_vision};
use dgx_model::{ModelConfig, config::LayerType};
use dgx_server::vision::VisionConfig;

/// The pass size that the check's advice names for `pass_rows`.
const SMALL_PASS_ROWS: usize = 8192;
/// The row cache that the check's advice names for `ple_cache_bytes`.
const SMALL_ROW_CACHE: u64 = 1_000_000_000;

/// The pages of a pool of `kv_tokens` tokens. Never under one full context of `max_ctx` tokens and its open page.
pub fn kv_pages(kv_tokens: usize, max_ctx: usize) -> usize {
    kv_tokens.div_ceil(PAGE).max(context_pages(max_ctx))
}

/// The pages of one full context.
fn context_pages(max_ctx: usize) -> usize {
    max_ctx.div_ceil(PAGE) + 1
}

/// What of the server's and the pack's settings the sizes follow, beside [`Options`].
#[derive(Debug, Clone, Copy)]
pub struct Shape {
    /// The pool has a draft layer.
    pub draft: bool,
    /// The pack's dense format is BF16.
    pub bf16: bool,
    /// The most prompt rows of one pass (`pass_rows`).
    pub pass_rows: usize,
    /// The pinned n-gram row cache in bytes (`ple_cache_bytes`).
    pub row_cache: u64,
    /// The tower's output width.
    pub width: usize,
    /// The patches the tower takes a step.
    pub step_rows: usize,
}

/// The memory of an engine with these options, beside its weights. With image input off the tower and the pictures are 0.
pub fn server_memory(vision: &VisionConfig, layer_types: &[LayerType], opts: &Options, shape: Shape) -> VisionMemory {
    let Shape { draft, bf16, pass_rows, row_cache, width, step_rows } = shape;
    let (mut tower, mut pictures) = (0, 0);
    if vision.enabled {
        // The setting has no maximum; far above any machine the sizes would wrap.
        let patches = vision.most_patches().min(1 << 32);
        tower = weight_bytes(width) + buffer_bytes(patches, step_rows, width) + dgx_engine::media::device_bytes(opts.max_ctx, opts.lanes.max(1));
        pictures = vision.host_bytes();
    }
    VisionMemory {
        pool: dgx_engine::pool_bytes(layer_types, draft, opts),
        tower: tower as u64,
        engine: dgx_engine::working(layer_types, opts, pass_rows, bf16, row_cache).total(),
        pictures,
    }
}

/// The least MemAvailable for a start that takes `need` bytes to load the weights and `memory` beside them: with image
/// input on the whole sum, off the sum without the reserve. Loading the weights asks for the reserve in both cases.
fn least(vision: &VisionConfig, need: u64, memory: VisionMemory) -> u64 {
    let all = required_with_vision(need, memory);
    if vision.enabled { all } else { (all - RESERVE_BYTES).max(need.saturating_add(RESERVE_BYTES)) }
}

fn gib(b: u64) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

/// What the check says when `need`, the bytes that loading the weights takes, and [`server_memory`] do not fit in
/// `avail` bytes of MemAvailable: the sum, then one line for each way to get room, each with what it gives by the same
/// sum at these settings. A way that is already used up is left out. None when it fits.
pub fn refusal(need: u64, vision: &VisionConfig, layer_types: &[LayerType], opts: &Options, shape: Shape, avail: u64) -> Option<String> {
    let memory = server_memory(vision, layer_types, opts, shape);
    if least(vision, need, memory) <= avail {
        return None;
    }
    let refused = if vision.enabled {
        dgx_loader::check_memory_with_vision(need, memory, avail).err()?.to_string()
    } else {
        format!(
            "not enough memory: the server needs {:.1} GiB and {:.1} GiB are available (weights and staging {:.1}, key-value pool with snapshots {:.1}, the engine's other buffers and the process {:.1})",
            gib(least(vision, need, memory)),
            gib(avail),
            gib(need),
            gib(memory.pool),
            gib(memory.engine)
        )
    };
    let sum = |pages: usize, shape: Shape| {
        let opts = Options { kv_pages: Some(pages), ..opts.clone() };
        least(vision, need, server_memory(vision, layer_types, &opts, shape))
    };
    let lanes = opts.lanes.max(1);
    let context = context_pages(opts.max_ctx);
    let pages = opts.kv_pages.unwrap_or(lanes * context);
    let now = sum(pages, shape);
    // Rounded up: a shortfall of a few MB is not "0.0 GiB".
    let short = |b: u64| (gib(b) * 10.0).ceil() / 10.0;

    let mut lines = vec![refused, "To get room:".to_string()];
    lines.push(format!("close other programs: {:.1} GiB are missing", short(now - avail)));
    let passes = Shape { pass_rows: shape.pass_rows.min(SMALL_PASS_ROWS), ..shape };
    if sum(pages, passes) < now {
        let gives = gib(now - sum(pages, passes));
        lines.push(format!("pass_rows = {SMALL_PASS_ROWS}  # gives {gives:.1} GiB; long prompts may then be read more slowly"));
    }
    let cache = Shape { row_cache: shape.row_cache.min(SMALL_ROW_CACHE), ..shape };
    if sum(pages, cache) < now {
        let gives = gib(now - sum(pages, cache));
        lines.push(format!("ple_cache_bytes = {SMALL_ROW_CACHE}  # gives {gives:.1} GiB; more n-gram rows are then read from disk"));
    }
    let smallest = sum(context, shape);
    if smallest > avail {
        let or = if vision.enabled { "; or leave image input off (vision = false)" } else { "" };
        lines.push(format!("no kv_tokens fits: with the smallest, {}, {:.1} GiB are still missing{or}", context * PAGE, short(smallest - avail)));
    } else {
        // The sum grows with the pages; `pages` itself does not fit.
        let (mut fits, mut over) = (context, pages);
        while over - fits > 1 {
            let mid = fits + (over - fits) / 2;
            if sum(mid, shape) <= avail {
                fits = mid;
            } else {
                over = mid;
            }
        }
        lines.push(format!(
            "kv_tokens = {}  # gives {:.1} GiB, the largest that fits with the other settings unchanged; full contexts of {} tokens: {}",
            fits * PAGE,
            gib(now - sum(fits, shape)),
            opts.max_ctx,
            (fits / context).min(lanes)
        ));
    }
    Some(lines.join("\n"))
}

/// What a start with image input off says when it fits, but not with the whole reserve. None otherwise.
pub fn note(need: u64, vision: &VisionConfig, memory: VisionMemory, avail: u64) -> Option<String> {
    let all = required_with_vision(need, memory);
    (!vision.enabled && least(vision, need, memory) <= avail && avail < all).then(|| {
        format!(
            "{:.1} GiB are available and the server takes up to {:.1}, so less than {:.0} GiB stay free for everything else. Close other programs, or set a smaller kv_tokens",
            gib(avail),
            gib(all - RESERVE_BYTES),
            gib(RESERVE_BYTES)
        )
    })
}

/// What the start is told, as a refusal and as a note; one of them at most. With image input off a start goes on as long as the
/// weights and the reserve fit, which is all that releases up to v1.13 asked for: the text of [`refusal`] is then a note.
fn said(need: u64, vision: &VisionConfig, layer_types: &[LayerType], opts: &Options, shape: Shape, avail: u64) -> (Option<String>, Option<String>) {
    match refusal(need, vision, layer_types, opts, shape, avail) {
        None => (None, note(need, vision, server_memory(vision, layer_types, opts, shape), avail)),
        Some(text) if vision.enabled || need.saturating_add(RESERVE_BYTES) > avail => (Some(text), None),
        Some(text) => (None, Some(format!("{text}\nThe start goes on, and the server can run out of memory."))),
    }
}

/// The check's sum for one start.
#[derive(Debug)]
pub struct Examined {
    pub memory: VisionMemory,
    /// The sum in bytes, with the reserve. With image input on it is the least MemAvailable with which the check passes.
    pub needed: u64,
    /// Why a start would be refused now, against MemAvailable, with the ways to get room.
    pub refusal: Option<String>,
    /// What a start that goes on is told now: the same text, or that little memory stays free.
    pub note: Option<String>,
    /// `needed` by part, in bytes.
    pub parts: [(&'static str, u64); 10],
    /// The pool's pages, and the pages of one full context.
    pub pool_pages: usize,
    pub context_pages: usize,
}

/// The check's sum by part: `weights` and the `staging` buffers that load them, `memory` with its engine part split as
/// `working`, and the reserve.
fn parts(weights: u64, staging: u64, memory: VisionMemory, working: Working) -> [(&'static str, u64); 10] {
    [
        ("weights", weights),
        ("staging", staging),
        ("conversations", memory.pool),
        ("images", memory.tower),
        ("passes", working.passes),
        ("lanes", working.lanes),
        ("row_cache", working.row_cache),
        ("overhead", working.process),
        ("reading", memory.pictures),
        ("reserve", dgx_loader::RESERVE_BYTES),
    ]
}

/// The sum for the weights packed at `packed`, from the checkpoint in `dir`, with these settings, held against
/// MemAvailable.
pub fn examine(vision: &VisionConfig, dir: &Path, packed: &Path, opts: &Options, pass_rows: usize, step_rows: usize) -> Result<Examined> {
    let revision = dir.file_name().context("the checkpoint directory has no name")?.to_string_lossy();
    let manifest = dgx_loader::dgxw::read_manifest(packed, &revision)?;
    let layers = ModelConfig::from_file(&dir.join("config.json"))?.text_config.layer_types;
    // The tower's headers only: a checkpoint without its shard fails here, with the file's name.
    let width = if vision.enabled { dgx_loader::vision::plan(dir)?.out_width } else { 0 };
    let shape = Shape {
        draft: manifest.get("mtp.fc_hidden").is_some(),
        bf16: manifest.dense_bf16(),
        pass_rows,
        row_cache: dgx_ple::ReaderConfig::default().cache_bytes as u64,
        width,
        step_rows,
    };
    let need = dgx_loader::dgxw::load_bytes(&manifest);
    let avail = dgx_loader::mem_available()?;
    let working = dgx_engine::working(&layers, opts, pass_rows, shape.bf16, shape.row_cache);
    let context = context_pages(opts.max_ctx);
    let memory = server_memory(vision, &layers, opts, shape);
    let (refusal, note) = said(need, vision, &layers, opts, shape, avail);
    Ok(Examined {
        memory,
        needed: required_with_vision(need, memory),
        refusal,
        note,
        parts: parts(manifest.total_bytes(), need - manifest.total_bytes(), memory, working),
        pool_pages: opts.kv_pages.unwrap_or(opts.lanes.max(1) * context),
        context_pages: context,
    })
}

/// Before anything is allocated for the engine: refuses a start that [`said`] refuses, and prints its note. None with image
/// input off, where the engine needs none of these numbers.
pub fn check(vision: &VisionConfig, dir: &Path, packed: &Path, opts: &Options, pass_rows: usize, step_rows: usize) -> Result<Option<VisionMemory>> {
    let Examined { memory, refusal, note, .. } = examine(vision, dir, packed, opts, pass_rows, step_rows)?;
    if let Some(text) = refusal {
        anyhow::bail!(text);
    }
    if let Some(text) = note {
        eprintln!("dgx-serve-cuda: {text}");
    }
    Ok(vision.enabled.then_some(memory))
}

#[cfg(test)]
mod tests {
    use super::*;
    use dgx_loader::check_memory_with_vision;

    const GIB: u64 = 1 << 30;
    const ON: fn() -> VisionConfig = || VisionConfig { enabled: true, ..VisionConfig::default() };

    fn layers() -> Vec<LayerType> {
        (0..48).map(|l| if l % 4 == 3 { LayerType::FullAttention } else { LayerType::LinearAttention }).collect()
    }

    /// The options of a server of 8 lanes with a pool of `kv_tokens`.
    fn options(kv_tokens: usize) -> Options {
        Options { max_ctx: 262_144, lanes: 8, snapshots: 16, kv_pages: Some(kv_tokens / 64), vision: true, ..Options::default() }
    }

    const SHAPE: Shape = Shape { draft: true, bf16: false, pass_rows: 16_384, row_cache: 2_000_000_000, width: 2560, step_rows: 4096 };

    fn memory(kv_tokens: usize) -> VisionMemory {
        server_memory(&ON(), &layers(), &options(kv_tokens), SHAPE)
    }

    /// The settings of the run that measured: 8 lanes, 16 snapshots, a pool of 1M tokens. An idle Qwen3.8 server with
    /// the NVFP4 pack took 102.24 GiB; the check's sum without the pictures and the reserve is within 2 GiB of it.
    #[test]
    #[cfg(not(dgx_muse))] // the measured servers ran Qwen models
    fn the_sum_is_near_what_a_server_took() {
        let layers: Vec<LayerType> =
            (0..dgx_shapes::LAYERS).map(|l| if l % 4 == 3 { LayerType::FullAttention } else { LayerType::LinearAttention }).collect();
        let shape = Shape { width: if dgx_shapes::IS_QWEN4 { 2048 } else { 2560 }, ..SHAPE };
        let memory = server_memory(&ON(), &layers, &options(1_000_000), shape);
        let gib = |b: u64| b as f64 / GIB as f64;
        let computed = gib(memory.engine - dgx_engine::PROCESS_BYTES);
        if dgx_shapes::IS_QWEN4 {
            // The prompt passes, the lanes' state and the row cache, summed by hand from the allocations.
            assert!((computed - 6.37).abs() < 0.05, "{computed}");
        } else {
            assert!((computed - 7.61).abs() < 0.05, "{computed}");
            // The NVFP4 pack of the run, and the loader's staging.
            let sum = gib(76_616_265_732 + GIB + memory.pool + memory.tower + memory.engine);
            assert!((sum - 102.24).abs() < 2.0, "{sum}");
        }
    }

    #[test]
    fn the_pool_alone_can_refuse_a_start() {
        let (need, fits) = (70 * GIB, memory(1_000_000));
        // Just under the limit: everything and the reserve fit exactly.
        let avail = need + fits.pool + fits.tower + fits.engine + fits.pictures + RESERVE_BYTES;
        assert!(check_memory_with_vision(need, fits, avail).is_ok());
        assert!(check_memory_with_vision(need, fits, avail - 1).is_err());
        // Twice the pool, and nothing else changed: refused, and the pool is why.
        let large = memory(2_000_000);
        assert_eq!((large.tower, large.engine, large.pictures), (fits.tower, fits.engine, fits.pictures));
        let e = check_memory_with_vision(need, large, avail).unwrap_err().to_string();
        assert!(e.contains("key-value pool"), "{e}");
        assert!(check_memory_with_vision(need, VisionMemory { pool: 0, ..large }, avail).is_ok());
    }

    /// The sum of a start with `need` for the weights, at this pool size and these settings.
    fn sum(need: u64, kv_tokens: usize, shape: Shape) -> u64 {
        required_with_vision(need, server_memory(&ON(), &layers(), &options(kv_tokens), shape))
    }

    fn told(need: u64, kv_tokens: usize, shape: Shape, avail: u64) -> Option<String> {
        refusal(need, &ON(), &layers(), &options(kv_tokens), shape, avail)
    }

    /// The pool size of the advice's `kv_tokens` line.
    fn named(text: &str) -> usize {
        let line = text.lines().find_map(|l| l.strip_prefix("kv_tokens = ")).unwrap();
        line.split_whitespace().next().unwrap().parse().unwrap()
    }

    /// The largest pool that the settings allow, and one whose bytes would come out small in 64 bits: the usual refusal,
    /// which names the pool that fits.
    #[test]
    fn a_pool_of_any_size_gets_the_usual_refusal() {
        let (need, kv) = (70 * GIB, 1_000_000);
        let avail = sum(need, kv, SHAPE);
        for tokens in [crate::config::MOST_KV_TOKENS as usize, 18_014_398_509_481_984, usize::MAX] {
            let text = told(need, tokens, SHAPE, avail).unwrap_or_else(|| panic!("{tokens} tokens fit"));
            assert_eq!(named(&text), kv, "{text}");
        }
    }

    fn tenth(b: u64) -> String {
        format!("{:.1} GiB", b as f64 / GIB as f64)
    }

    #[test]
    fn a_refusal_names_the_ways_to_get_room_in_order_with_what_each_gives() {
        let (need, kv) = (70 * GIB, 1_000_000);
        let now = sum(need, kv, SHAPE);
        assert_eq!(told(need, kv, SHAPE, now), None, "it fits to the byte");
        let avail = now - 3 * GIB;
        let text = told(need, kv, SHAPE, avail).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        let starts = ["not enough memory for image input: ", "To get room:", "close other programs: ", "pass_rows = 8192  # ", "ple_cache_bytes = 1000000000  # ", "kv_tokens = "];
        assert_eq!(lines.len(), starts.len(), "{text}");
        for (line, start) in lines.iter().zip(starts) {
            assert!(line.starts_with(start), "{line:?} does not start with {start:?}");
        }
        assert_eq!(lines[2], "close other programs: 3.0 GiB are missing");
        let passes = now - sum(need, kv, Shape { pass_rows: 8192, ..SHAPE });
        let cache = now - sum(need, kv, Shape { row_cache: 1_000_000_000, ..SHAPE });
        assert_eq!(cache, 1_000_000_000, "the row cache is counted byte for byte");
        assert!(passes > GIB, "{passes}");
        assert!(lines[3].contains(&tenth(passes)) && lines[4].contains(&tenth(cache)), "{text}");

        // The named pool fits, in whole pages; one page more does not.
        let n = named(&text);
        assert_eq!(n % 64, 0);
        assert!(sum(need, n, SHAPE) <= avail && sum(need, n + 64, SHAPE) > avail, "{n}");
        assert_eq!(told(need, n, SHAPE, avail), None);
        assert!(told(need, n + 64, SHAPE, avail).is_some());
        assert!(lines[5].contains(&tenth(now - sum(need, n, SHAPE))), "{text}");
        assert!(lines[5].ends_with(&format!("full contexts of 262144 tokens: {}", n / 262_208)), "{text}");

        // A few bytes short is not "0.0 GiB" missing.
        assert!(told(need, kv, SHAPE, now - 1).unwrap().contains("close other programs: 0.1 GiB are missing"));
    }

    #[test]
    fn a_way_that_is_used_up_is_left_out() {
        let small = Shape { pass_rows: 8192, row_cache: 500_000_000, ..SHAPE };
        let need = 70 * GIB;
        let text = told(need, 1_000_000, small, sum(need, 1_000_000, small) - GIB).unwrap();
        assert!(!text.contains("pass_rows") && !text.contains("ple_cache_bytes"), "{text}");
        assert!(text.contains("close other programs") && text.contains("\nkv_tokens = "), "{text}");
    }

    #[test]
    fn where_no_pool_size_fits_it_says_so_and_what_else_helps() {
        let need = 70 * GIB;
        let least = 4097 * 64;
        let avail = sum(need, least, SHAPE) - 2 * GIB;
        // With a larger pool and with the smallest one, which cannot be lowered.
        for kv in [1_000_000, least] {
            let text = told(need, kv, SHAPE, avail).unwrap();
            assert!(!text.contains("\nkv_tokens = "), "{text}");
            let last = text.lines().last().unwrap();
            assert_eq!(last, "no kv_tokens fits: with the smallest, 262208, 2.0 GiB are still missing; or leave image input off (vision = false)");
            assert!(text.contains("pass_rows = 8192") && text.contains("ple_cache_bytes = 1000000000"), "{text}");
        }
        // The smallest just fits: it is named.
        let text = told(need, 1_000_000, SHAPE, sum(need, least, SHAPE)).unwrap();
        assert_eq!(named(&text), least);
    }

    #[test]
    fn the_parts_add_up_to_the_sum_of_the_check() {
        let (weights, staging) = (70 * GIB, GIB);
        let opts = options(1_000_000);
        for shape in [SHAPE, Shape { pass_rows: 8192, row_cache: 1_000_000_000, bf16: true, ..SHAPE }] {
            let memory = server_memory(&ON(), &layers(), &opts, shape);
            let working = dgx_engine::working(&layers(), &opts, shape.pass_rows, shape.bf16, shape.row_cache);
            let parts = parts(weights, staging, memory, working);
            assert_eq!(parts.iter().map(|(_, b)| b).sum::<u64>(), required_with_vision(weights + staging, memory));
        }
    }

    #[test]
    fn a_pool_holds_a_full_context_at_least() {
        assert_eq!(kv_pages(1_000_000, 262_144), 15_625);
        assert_eq!(kv_pages(1, 262_144), 4097);
        assert_eq!(kv_pages(1, 1_048_576), 16_385);
    }

    /// The options and the sum of a server without image input.
    fn off(kv_tokens: usize) -> (VisionConfig, Options, VisionMemory) {
        let (off, opts) = (VisionConfig::default(), Options { vision: false, ..options(kv_tokens) });
        let memory = server_memory(&off, &layers(), &opts, SHAPE);
        (off, opts, memory)
    }

    #[test]
    fn with_image_input_off_the_pool_counts_and_pictures_do_not() {
        let (_, _, memory) = off(1_000_000);
        assert_eq!((memory.tower, memory.pictures), (0, 0));
        assert!(memory.pool > GIB && memory.engine > GIB, "{memory:?}");
        assert!(off(2_000_000).2.pool > memory.pool + GIB);
    }

    /// Below the sum without the reserve the ways to get room are named; above it a start only cuts into the reserve.
    #[test]
    fn with_image_input_off_the_reserve_is_a_note_and_the_rest_a_limit() {
        let need = 70 * GIB;
        let (vision, opts, memory) = off(1_000_000);
        let all = required_with_vision(need, memory);
        let told = |avail: u64| (refusal(need, &vision, &layers(), &opts, SHAPE, avail), note(need, &vision, memory, avail));
        assert_eq!(told(all), (None, None));
        let (no, note) = told(all - 1);
        assert!(no.is_none() && note.unwrap().contains("less than 8 GiB stay free"));
        let edge = all - RESERVE_BYTES;
        assert!(edge > need + RESERVE_BYTES, "the pool is the limit here, not the weights");
        assert!(told(edge).0.is_none() && told(edge).1.is_some());
        let (no, note) = told(edge - 1);
        let no = no.unwrap();
        assert!(note.is_none() && no.starts_with("not enough memory: the server needs ") && !no.contains("image input"), "{no}");
        assert!(no.contains("close other programs: 0.1 GiB are missing"), "{no}");
        // The pool that the advice names starts, and one page more does not.
        let fits = |kv: usize| refusal(need, &vision, &layers(), &Options { kv_pages: Some(kv / 64), ..opts.clone() }, SHAPE, edge - 1).is_none();
        assert!(fits(named(&no)) && !fits(named(&no) + 64), "{no}");
    }

    /// With image input off a start that v1.12.2 let through goes on, and is told what a refusal would say. With image input on
    /// the same shortage is refused, as before.
    #[test]
    fn with_image_input_off_a_start_that_the_pool_does_not_fit_goes_on_with_the_same_text() {
        let need = 70 * GIB;
        let (vision, opts, memory) = off(1_000_000);
        let all = required_with_vision(need, memory);
        let told = |avail: u64| said(need, &vision, &layers(), &opts, SHAPE, avail);
        let text = |avail: u64| refusal(need, &vision, &layers(), &opts, SHAPE, avail).unwrap();
        // Everything fits; only the reserve is short; the pool does not fit.
        assert_eq!(told(all), (None, None));
        assert!(matches!(told(all - RESERVE_BYTES), (None, Some(t)) if t.contains("less than 8 GiB stay free")));
        let weights = need + RESERVE_BYTES;
        for avail in [all - RESERVE_BYTES - 1, weights] {
            let (no, note) = told(avail);
            let note = note.unwrap();
            assert!(no.is_none() && note.starts_with(&text(avail)) && note.contains("\nTo get room:\n"), "{note}");
            assert!(note.ends_with("\nThe start goes on, and the server can run out of memory."), "{note}");
        }
        // The weights' own limit is older than this sum, and stays.
        assert_eq!(told(weights - 1), (Some(text(weights - 1)), None));

        let (on, opts) = (ON(), options(1_000_000));
        let all = sum(need, 1_000_000, SHAPE);
        let told = |avail: u64| said(need, &on, &layers(), &opts, SHAPE, avail);
        assert_eq!(told(all), (None, None));
        assert!(matches!(told(all - 1), (Some(t), None) if t.starts_with("not enough memory for image input: ")));
    }

    /// Take MR and take M4 of v1.11: how far MemAvailable fell while a server with image input off answered with a full pool,
    /// in GiB. The sum without the reserve and without the staging, which is free again by then, is near it.
    #[test]
    #[cfg(not(dgx_muse))] // the measured servers ran Qwen models
    fn with_image_input_off_the_sum_is_near_what_five_servers_took() {
        let layers: Vec<LayerType> =
            (0..dgx_shapes::LAYERS).map(|l| if l % 4 == 3 { LayerType::FullAttention } else { LayerType::LinearAttention }).collect();
        // The packed weights in bytes, the context, the pool's tokens, and the GiB taken.
        let took: &[(u64, usize, usize, f64)] = if dgx_shapes::IS_QWEN4 {
            &[(22_582_132_736, 262_144, 1_000_000, 43.5), (22_582_132_736, 1_048_576, 1_200_000, 49.6), (22_223_519_744, 262_144, 1_000_000, 43.2)]
        } else {
            &[(75_499_569_152, 262_144, 1_000_000, 97.4), (76_620_234_752, 262_144, 1_000_000, 98.5)]
        };
        let mut far = Vec::new();
        for &(pack, max_ctx, kv_tokens, took) in took {
            let opts = Options { max_ctx, vision: false, kv_pages: Some(kv_pages(kv_tokens, max_ctx)), ..options(kv_tokens) };
            let memory = server_memory(&VisionConfig::default(), &layers, &opts, SHAPE);
            let sum = super::gib(pack + memory.pool + memory.engine);
            println!("{pack} bytes, {kv_tokens} tokens: {sum:.2} GiB counted, {took} GiB taken");
            if (sum - took).abs() >= 2.5 {
                far.push((pack, kv_tokens, sum, took));
            }
        }
        assert!(far.is_empty(), "{far:?}");
    }

    /// Every built-in Qwen recipe starts on a DGX Spark that serves nothing else, with image input off. MemAvailable was 117.4 GiB
    /// an hour after a restart of the machine (30 December 2026, 10:35), and 108.8 GiB was the least that takes left behind on a
    /// machine in use for days (the same day, 07:12). Nothing is refused and nothing is said on the first one.
    #[test]
    #[cfg(not(dgx_muse))]
    fn every_recipe_starts_on_a_fresh_and_on_a_used_machine() {
        let layers: Vec<LayerType> =
            (0..dgx_shapes::LAYERS).map(|l| if l % 4 == 3 { LayerType::FullAttention } else { LayerType::LinearAttention }).collect();
        // The recipe, its packed weights in bytes, max_model_len, kv_tokens, and a BF16 pack.
        let recipes: &[(&str, u64, usize, usize, bool)] = if dgx_shapes::IS_QWEN4 {
            &[
                ("qwen4-nvfp4", 22_582_132_736, 262_144, 1_000_000, false),
                ("qwen4-nvfp4-1m", 22_582_132_736, 1_048_576, 1_200_000, false),
                ("qwen4-fp4local", 22_223_519_744, 262_144, 1_000_000, false),
                ("qwen4-bf16", 25_786_580_992, 262_144, 1_000_000, true),
            ]
        } else {
            &[("qwen38-fp4local", 75_499_569_152, 262_144, 1_000_000, false), ("qwen38-nvfp4", 76_620_234_752, 262_144, 1_000_000, false)]
        };
        let (fresh, used) = ((117.4 * GIB as f64) as u64, (108.8 * GIB as f64) as u64);
        for &(name, pack, max_ctx, kv_tokens, bf16) in recipes {
            let opts = Options { max_ctx, vision: false, kv_pages: Some(kv_pages(kv_tokens, max_ctx)), ..options(kv_tokens) };
            let (vision, shape, need) = (VisionConfig::default(), Shape { bf16, ..SHAPE }, pack + GIB);
            let memory = server_memory(&vision, &layers, &opts, shape);
            println!("{name}: the ways to get room below {:.1} GiB, a note below {:.1} GiB", super::gib(least(&vision, need, memory)), super::gib(required_with_vision(need, memory)));
            for avail in [fresh, used] {
                assert_eq!(refusal(need, &vision, &layers, &opts, shape, avail), None, "{name}");
            }
            assert_eq!(note(need, &vision, memory, fresh), None, "{name}");
        }
    }

    /// Without a pool to speak of the weights' own check stays the limit: it asks for the reserve.
    #[test]
    fn the_weights_own_check_is_never_undercut() {
        let nothing = VisionMemory { pool: 0, tower: 0, engine: 0, pictures: 0 };
        assert_eq!(least(&VisionConfig::default(), 70 * GIB, nothing), 78 * GIB);
        assert_eq!(least(&ON(), 70 * GIB, nothing), 78 * GIB);
    }

    #[test]
    fn a_limit_above_any_machine_is_refused_not_wrapped() {
        let huge = VisionConfig { max_image_pixels: i64::MAX as u64, ..ON() };
        let memory = server_memory(&huge, &layers(), &options(1_000_000), SHAPE);
        assert!(memory.tower > 1 << 40, "{}", memory.tower);
        assert!(check_memory_with_vision(70 * GIB, memory, 1 << 40).is_err());
    }
}
