//! What the check at the server's start counts with image input on, beside the weights: the key-value pool with
//! the snapshots, the vision tower, the engine's other buffers with the process, and the pictures' host memory. With
//! image input off none of it is counted. A start that the sum refuses is told what to change to get room.

use std::path::Path;

use anyhow::{Context as _, Result};
use dgx_engine::vision::{buffer_bytes, weight_bytes};
use dgx_engine::{Options, PAGE, Working};
use dgx_loader::VisionMemory;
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

/// The memory of an engine with these options and image input. None with image input off.
pub fn vision_memory(vision: &VisionConfig, layer_types: &[LayerType], opts: &Options, shape: Shape) -> Option<VisionMemory> {
    let Shape { draft, bf16, pass_rows, row_cache, width, step_rows } = shape;
    if !vision.enabled {
        return None;
    }
    // The setting has no maximum; far above any machine the sizes would wrap.
    let patches = vision.most_patches().min(1 << 32);
    let lanes = opts.lanes.max(1);
    let tower = weight_bytes(width) + buffer_bytes(patches, step_rows, width) + dgx_engine::media::device_bytes(opts.max_ctx, lanes);
    Some(VisionMemory {
        pool: dgx_engine::pool_bytes(layer_types, draft, opts),
        tower: tower as u64,
        engine: dgx_engine::working(layer_types, opts, pass_rows, bf16, row_cache).total(),
        pictures: vision.host_bytes(),
    })
}

/// What the check says when `need`, the bytes that loading the weights takes, and [`vision_memory`] do not fit in
/// `avail` bytes of MemAvailable: the sum, then one line for each way to get room, each with what it gives by the same
/// sum at these settings. A way that is already used up is left out. None when it fits, or with image input off.
pub fn refusal(need: u64, vision: &VisionConfig, layer_types: &[LayerType], opts: &Options, shape: Shape, avail: u64) -> Option<String> {
    let memory = vision_memory(vision, layer_types, opts, shape)?;
    let refused = dgx_loader::check_memory_with_vision(need, memory, avail).err()?;
    let sum = |pages: usize, shape: Shape| {
        let opts = Options { kv_pages: Some(pages), ..opts.clone() };
        vision_memory(vision, layer_types, &opts, shape).map_or(u64::MAX, |memory| dgx_loader::required_with_vision(need, memory))
    };
    let lanes = opts.lanes.max(1);
    let context = context_pages(opts.max_ctx);
    let pages = opts.kv_pages.unwrap_or(lanes * context);
    let now = sum(pages, shape);
    let gib = |b: u64| b as f64 / f64::from(1u32 << 30);
    // Rounded up: a shortfall of a few MB is not "0.0 GiB".
    let short = |b: u64| (gib(b) * 10.0).ceil() / 10.0;

    let mut lines = vec![refused.to_string(), "To get room:".to_string()];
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
    let least = sum(context, shape);
    if least > avail {
        lines.push(format!(
            "no kv_tokens fits: with the smallest, {}, {:.1} GiB are still missing; or leave image input off (vision = false)",
            context * PAGE,
            short(least - avail)
        ));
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

/// The check's sum for one start.
#[derive(Debug)]
pub struct Examined {
    pub memory: VisionMemory,
    /// The least MemAvailable in bytes with which the check passes.
    pub needed: u64,
    /// [`refusal`] against MemAvailable as it is now.
    pub refusal: Option<String>,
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
/// MemAvailable. None, and nothing read, with image input off.
pub fn examine(vision: &VisionConfig, dir: &Path, packed: &Path, opts: &Options, pass_rows: usize, step_rows: usize) -> Result<Option<Examined>> {
    if !vision.enabled {
        return Ok(None);
    }
    let revision = dir.file_name().context("the checkpoint directory has no name")?.to_string_lossy();
    let manifest = dgx_loader::dgxw::read_manifest(packed, &revision)?;
    let layers = ModelConfig::from_file(&dir.join("config.json"))?.text_config.layer_types;
    // The tower's headers only: a checkpoint without its shard fails here, with the file's name.
    let width = dgx_loader::vision::plan(dir)?.out_width;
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
    Ok(vision_memory(vision, &layers, opts, shape).map(|memory| Examined {
        memory,
        needed: dgx_loader::required_with_vision(need, memory),
        refusal: refusal(need, vision, &layers, opts, shape, avail),
        parts: parts(manifest.total_bytes(), need - manifest.total_bytes(), memory, working),
        pool_pages: opts.kv_pages.unwrap_or(opts.lanes.max(1) * context),
        context_pages: context,
    }))
}

/// Before anything is allocated for the engine: refuses with [`refusal`] if the sum does not fit in memory. None, and
/// nothing read, with image input off.
pub fn check(vision: &VisionConfig, dir: &Path, packed: &Path, opts: &Options, pass_rows: usize, step_rows: usize) -> Result<Option<VisionMemory>> {
    let Some(Examined { memory, refusal, .. }) = examine(vision, dir, packed, opts, pass_rows, step_rows)? else { return Ok(None) };
    if let Some(text) = refusal {
        anyhow::bail!(text);
    }
    Ok(Some(memory))
}

#[cfg(test)]
mod tests {
    use super::*;
    use dgx_loader::{RESERVE_BYTES, check_memory_with_vision, required_with_vision};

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
        vision_memory(&ON(), &layers(), &options(kv_tokens), SHAPE).unwrap()
    }

    /// The settings of the run that measured: 8 lanes, 16 snapshots, a pool of 1M tokens. An idle Qwen3.8 server with
    /// the NVFP4 pack took 102.24 GiB; the check's sum without the pictures and the reserve is within 2 GiB of it.
    #[test]
    #[cfg(not(dgx_muse))] // the measured servers ran Qwen models
    fn the_sum_is_near_what_a_server_took() {
        let layers: Vec<LayerType> =
            (0..dgx_shapes::LAYERS).map(|l| if l % 4 == 3 { LayerType::FullAttention } else { LayerType::LinearAttention }).collect();
        let shape = Shape { width: if dgx_shapes::IS_QWEN4 { 2048 } else { 2560 }, ..SHAPE };
        let memory = vision_memory(&ON(), &layers, &options(1_000_000), shape).unwrap();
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
        required_with_vision(need, vision_memory(&ON(), &layers(), &options(kv_tokens), shape).unwrap())
    }

    fn told(need: u64, kv_tokens: usize, shape: Shape, avail: u64) -> Option<String> {
        refusal(need, &ON(), &layers(), &options(kv_tokens), shape, avail)
    }

    /// The pool size of the advice's `kv_tokens` line.
    fn named(text: &str) -> usize {
        let line = text.lines().find_map(|l| l.strip_prefix("kv_tokens = ")).unwrap();
        line.split_whitespace().next().unwrap().parse().unwrap()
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
            let memory = vision_memory(&ON(), &layers(), &opts, shape).unwrap();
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

    #[test]
    fn with_image_input_off_nothing_is_counted() {
        let off = VisionConfig::default();
        assert!(vision_memory(&off, &layers(), &options(1_000_000), SHAPE).is_none());
        assert!(refusal(70 * GIB, &off, &layers(), &options(1_000_000), SHAPE, 0).is_none());
        // Nothing is read either: these paths do not exist.
        assert!(check(&off, Path::new("/nowhere/rev"), Path::new("/nowhere/x.dgxw"), &options(1_000_000), 16_384, 4096).unwrap().is_none());
        assert!(examine(&off, Path::new("/nowhere/rev"), Path::new("/nowhere/x.dgxw"), &options(1_000_000), 16_384, 4096).unwrap().is_none());
    }

    #[test]
    fn a_limit_above_any_machine_is_refused_not_wrapped() {
        let huge = VisionConfig { max_image_pixels: i64::MAX as u64, ..ON() };
        let memory = vision_memory(&huge, &layers(), &options(1_000_000), SHAPE).unwrap();
        assert!(memory.tower > 1 << 40, "{}", memory.tower);
        assert!(check_memory_with_vision(70 * GIB, memory, 1 << 40).is_err());
    }
}
