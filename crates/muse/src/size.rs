//! The memory of a Muse Glimmer server, counted before anything is loaded. A start whose key-value pool does not fit is refused here: the loader alone
//! counts the weights and its reserve, and a server that takes more than the machine has is ended by the system, other programs with it.

use std::path::Path;

use anyhow::Context;
use dgx_engine::{Options, PAGE};
use dgx_kernels::muse as k;
use dgx_loader::RESERVE_BYTES;
use dgx_shapes::HIDDEN;

use crate::cache::{GLOBAL, WINDOWED};
use crate::draft::{RING_BYTES, TAPPED, pass::Pass};
use crate::forward::PAGE_BYTES;
use crate::prompt::Prompt;
use crate::round_forward::MOST_AHEAD;
use crate::{VOCAB, window};

/// What a server takes beside its weights, its pool and the buffers counted here: the driver, the kernels, the process and the graph of the shared
/// rounds. The two servers of take 7B, without that graph, took about 1.4 and 1.8 GiB.
pub const PROCESS_BYTES: u64 = 3 << 30;

/// The global layers' pool, which the scheduler divides, with the page of nobody.
pub fn pool_bytes(pages: usize) -> u64 {
    layers_bytes(GLOBAL, pages)
}

/// `pages` pages and the page of nobody in `layers` layers. A sum beyond 64 bits stays at the largest number: it must never
/// come out small.
fn layers_bytes(layers: usize, pages: usize) -> u64 {
    (pages as u64).saturating_add(1).saturating_mul((layers * PAGE_BYTES) as u64)
}

/// The pages of the window layers' pool, without the page of nobody: enough for the worst case, so no request waits for one. Prompt passes count with the
/// longest kind, whatever `pass_rows` is.
pub fn window_pages(opts: &Options) -> usize {
    window::pages(opts.lanes.max(1), opts.snapshots, k::GEMM_ROWS, MOST_AHEAD)
}

pub fn window_bytes(opts: &Options) -> u64 {
    layers_bytes(WINDOWED, window_pages(opts))
}

/// The buffers of the decode path and of prompt passes of the longest kind, whatever `pass_rows` is.
pub fn buffer_bytes() -> u64 {
    // Of a row: the logits, then the values between the kernels, in 4 bytes each at most.
    let decode = k::GEMV_ROWS * 4 * (VOCAB + 12 * HIDDEN + k::PART_ROW);
    (Prompt::bytes(k::GEMM_ROWS) + decode) as u64
}

/// The buffers of a server with a drafter: the blocks' pass, the rings of the lanes and of the snapshots, and the states of the rows of both paths.
pub fn draft_bytes(opts: &Options) -> u64 {
    let row = 2 * (TAPPED + k::draft::TOKEN);
    let rings = (opts.lanes.max(1) as u64).saturating_add(opts.snapshots.max(1) as u64).saturating_mul(RING_BYTES as u64);
    rings.saturating_add((Pass::BYTES + (k::GEMM_ROWS + k::GEMV_ROWS) * row) as u64)
}

/// The pages of a pool, as [`crate::Engine::new`] takes them.
pub fn pages(opts: &Options) -> usize {
    opts.kv_pages.unwrap_or(opts.lanes.max(1) * context_pages(opts))
}

fn context_pages(opts: &Options) -> usize {
    opts.max_ctx.div_ceil(PAGE) + 1
}

/// What a start takes for the parts that not every server has. 0 without them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Extra {
    /// The drafter's weights and buffers.
    pub drafter: u64,
    /// The picture encoder's weights and buffers, and the store of finished rows.
    pub images: u64,
    /// Host memory for pictures that are being read.
    pub reading: u64,
}

/// The settings of image input that the sizes follow.
#[derive(Clone, Copy, Debug)]
pub struct Sight {
    /// Patches of the largest picture.
    pub patches: usize,
    /// Host memory for pictures that are being read.
    pub reading: u64,
}

/// `sight` is None where only the store counts, because the caller has no encoder.
fn image_bytes(opts: &Options, sight: Option<Sight>) -> u64 {
    let store = if opts.vision { crate::sight::store_bytes(opts.max_ctx) } else { 0 };
    store + sight.map_or(0, |s| (crate::vision::weight_bytes() + crate::vision::buffer_bytes(s.patches.min(crate::vision::MOST_PATCHES))) as u64)
}

/// The least MemAvailable for a start with `pages` pages for the conversations, whatever `opts` says of them. `weights`: what loading them takes.
pub fn needed(weights: u64, extra: Extra, opts: &Options, pages: usize) -> u64 {
    [extra.drafter, extra.images, extra.reading, pool_bytes(pages), window_bytes(opts), buffer_bytes(), PROCESS_BYTES, RESERVE_BYTES].into_iter().fold(weights, u64::saturating_add)
}

/// Why a start with these options does not fit into `avail` bytes, and what helps. None when it fits.
pub fn refusal(weights: u64, extra: Extra, opts: &Options, avail: u64) -> Option<String> {
    let pages = pages(opts);
    let need = needed(weights, extra, opts, pages);
    if need <= avail {
        return None;
    }
    let gib = |b: u64| b as f64 / f64::from(1u32 << 30);
    let part = |bytes: u64, what: &str| if bytes > 0 { format!("{:.1} for {what}, ", gib(bytes)) } else { String::new() };
    let own = part(extra.drafter, "the drafter") + &part(extra.images + extra.reading, "pictures");
    let mut text = format!(
        "not enough memory: this start needs {:.1} GiB: {:.1} to load the weights, {own}{:.1} for the conversations ({} tokens), {:.1} for the last tokens of {} sessions and {} saved states, {:.1} for buffers and the process, and {:.1} that stay free; MemAvailable is {:.1} GiB. ",
        gib(need),
        gib(weights),
        gib(pool_bytes(pages)),
        pages.saturating_mul(PAGE),
        gib(window_bytes(opts)),
        opts.lanes.max(1),
        opts.snapshots,
        gib(buffer_bytes() + PROCESS_BYTES),
        gib(RESERVE_BYTES),
        gib(avail)
    );
    let fits = (avail.saturating_sub(needed(weights, extra, opts, 0)) / (GLOBAL * PAGE_BYTES) as u64) as usize;
    if fits >= context_pages(opts) {
        text += &format!("Set kv_tokens to {} or less, or close other programs", fits * PAGE);
    } else {
        text += &format!("One context of {} tokens does not fit: close other programs, or lower max_model_len and kv_tokens", opts.max_ctx);
    }
    if extra.images > 0 {
        text += &format!(". Without image input (vision = false) it needs {:.1} GiB less", gib(extra.images + extra.reading));
    }
    Some(text)
}

/// What `--check-memory` prints for a server with these settings.
pub struct Examined {
    /// The least MemAvailable for the start, by part.
    pub parts: Vec<(&'static str, u64)>,
    pub pool_pages: usize,
    pub context_pages: usize,
    /// Why a start now does not fit.
    pub refusal: Option<String>,
}

impl Examined {
    /// The bytes of a part, 0 for one that this server does not have.
    pub fn part(&self, name: &str) -> u64 {
        self.parts.iter().filter(|(n, _)| *n == name).map(|(_, bytes)| bytes).sum()
    }

    pub fn needed(&self) -> u64 {
        self.parts.iter().fold(0, |sum, (_, bytes)| sum.saturating_add(*bytes))
    }
}

/// The sum for the weights packed at `packed`, from the checkpoint in `dir`, held against MemAvailable. `drafter`: its checkpoint and packed file. `sight`: None
/// for an engine without the picture encoder. It reads the heads of the packed files only.
pub fn examine(dir: &Path, packed: &Path, drafter: Option<(&Path, &Path)>, opts: &Options, sight: Option<Sight>) -> anyhow::Result<Examined> {
    let head = |dir: &Path, packed: &Path| -> anyhow::Result<_> {
        let revision = dir.file_name().context("the checkpoint's folder has no name")?.to_string_lossy();
        Ok(dgx_loader::dgxw::read_manifest(packed, &revision)?)
    };
    let manifest = head(dir, packed)?;
    let weights = dgx_loader::dgxw::load_bytes(&manifest);
    // Its weights go through the same staging memory, once the big model's have left it.
    let own = drafter.map(|(dir, packed)| Ok::<_, anyhow::Error>(head(dir, packed)?.total_bytes().saturating_add(draft_bytes(opts)))).transpose()?;
    let pages = pages(opts);
    let extra = Extra { drafter: own.unwrap_or(0), images: image_bytes(opts, sight), reading: sight.map_or(0, |s| s.reading) };
    let refusal = refusal(weights, extra, opts, dgx_loader::mem_available()?);
    Ok(Examined {
        parts: [
            ("weights", manifest.total_bytes()),
            ("staging", weights - manifest.total_bytes()),
            ("conversations", pool_bytes(pages)),
            ("windows", window_bytes(opts)),
            ("passes", buffer_bytes()),
            ("overhead", PROCESS_BYTES),
            ("reserve", RESERVE_BYTES),
        ]
        .into_iter()
        .chain(own.map(|bytes| ("drafter", bytes)))
        .chain(opts.vision.then_some([("images", extra.images), ("reading", extra.reading)]).into_iter().flatten())
        .collect(),
        pool_pages: pages,
        context_pages: context_pages(opts),
        refusal,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;
    const LAYERS: usize = dgx_shapes::LAYERS;
    /// The packed file of the NVFP4 checkpoint.
    const PACK: u64 = 15_673_511_936;
    const NO: Extra = Extra { drafter: 0, images: 0, reading: 0 };

    fn options(max_ctx: usize, kv_tokens: usize) -> Options {
        Options { max_ctx, lanes: 1, kv_pages: Some(kv_tokens / PAGE), ..Options::default() }
    }

    /// Take 7B, 29 December: MemAvailable fell by 32,144 MiB and by 18,326 MiB at the starts of its two servers. The sum may not lie below what a
    /// server took, and not more than 3 GiB above: these passes had 2,048 rows, and the graph of the rounds was not there yet. Those servers had one pool
    /// for all layers, so it is counted here by hand in the place of today's two.
    #[test]
    fn the_sum_is_near_what_two_servers_took() {
        for (kv_tokens, took) in [(294_912, 32_144u64 << 20), (16_384, 18_326 << 20)] {
            let (opts, pages) = (options(kv_tokens, kv_tokens), kv_tokens / PAGE);
            let one_pool = (LAYERS * (pages + 1) * PAGE_BYTES) as u64;
            let sum = needed(PACK, NO, &opts, pages) - RESERVE_BYTES - pool_bytes(pages) - window_bytes(&opts) + one_pool;
            let over = (sum as f64 - took as f64) / GIB as f64;
            println!("{kv_tokens} tokens: {:.2} GiB counted, {:.2} GiB taken; buffers {:.2}", sum as f64 / GIB as f64, took as f64 / GIB as f64, buffer_bytes() as f64 / GIB as f64);
            assert!((0.0..3.0).contains(&over), "{kv_tokens} tokens: {over:.2} GiB above");
        }
    }

    #[test]
    fn a_pool_that_does_not_fit_is_refused_with_one_that_does() {
        let (weights, opts) = (PACK + GIB, options(262_144, 1_000_000));
        let need = needed(weights, NO, &opts, 15_625);
        assert_eq!(refusal(weights, NO, &opts, need), None, "it fits to the byte");
        let text = refusal(weights, NO, &opts, need - 1).unwrap();
        assert!(text.contains("Set kv_tokens to 999936 or less"), "{text}");
        // The named pool fits.
        let avail = need - 7 * GIB; // about 5.4 GiB of the pool's 12.4 stay, and one context takes 3.3
        let text = refusal(weights, NO, &opts, avail).unwrap();
        let named: usize = text.split("kv_tokens to ").nth(1).unwrap().split(' ').next().unwrap().parse().unwrap();
        assert_eq!(refusal(weights, NO, &options(262_144, named), avail), None);
        assert!(refusal(weights, NO, &options(262_144, named + PAGE), avail).is_some());
    }

    /// The drafter's part by hand, and a start that has room for the big model alone.
    #[test]
    fn a_drafter_counts() {
        let opts = Options { max_ctx: 4096, lanes: 8, snapshots: 16, kv_pages: Some(1024), ..Options::default() };
        let own = 1_872_306_176 + draft_bytes(&opts);
        let with = Extra { drafter: own, ..NO };
        println!("the drafter: {:.3} GiB, {:.3} of them buffers", own as f64 / GIB as f64, draft_bytes(&opts) as f64 / GIB as f64);
        // 24 rings of 40 MiB, the states and keys of 4,160 rows, and the blocks' buffers.
        let rest = draft_bytes(&opts) - 24 * (40 << 20) - 4160 * (66_560 + 20_480);
        // 128 places of 308,480 bytes, the head's sums of 64, 120 places of the selector, and the lists.
        assert_eq!(rest, 128 * 308_480 + 64 * 202_048 * 4 + 120 * 608 + 4 * (32 + 1 + 128 + 120));
        let avail = needed(PACK + GIB, with, &opts, 1024);
        assert_eq!(refusal(PACK + GIB, with, &opts, avail), None);
        assert_eq!(refusal(PACK + GIB, NO, &opts, avail - own), None);
        let text = refusal(PACK + GIB, with, &opts, avail - 1).unwrap();
        assert!(text.contains("for the drafter"), "{text}");
        assert!(!refusal(PACK + GIB, NO, &opts, avail - own - 1).unwrap().contains("drafter"));
    }

    /// By hand: the store has 6,656 values for each token; the encoder's sizes are checked beside it.
    #[test]
    fn pictures_count_only_when_they_are_on() {
        let off = options(262_144, 1_000_000);
        let on = Options { vision: true, ..off.clone() };
        let sight = Sight { patches: 16_384, reading: 6 * GIB };
        assert_eq!((image_bytes(&off, None), image_bytes(&on, None)), (0, 262_144 * 13_312));
        let images = image_bytes(&on, Some(sight));
        assert_eq!(images, 262_144 * 13_312 + 3_845_277_696 + 487_622_656);
        println!("pictures: {:.2} GiB", images as f64 / GIB as f64);
        let extra = Extra { images, reading: 6 * GIB, ..NO };
        let avail = needed(PACK + GIB, extra, &on, 15_625);
        assert_eq!(avail, needed(PACK + GIB, NO, &off, 15_625) + images + 6 * GIB);
        assert_eq!(refusal(PACK + GIB, extra, &on, avail), None);
        let text = refusal(PACK + GIB, extra, &on, avail - 1).unwrap();
        assert!(text.contains("for pictures") && text.contains("(vision = false)"), "{text}");
        assert!(!refusal(PACK + GIB, NO, &off, GIB).unwrap().contains("vision"));
    }

    #[test]
    fn a_machine_without_room_for_one_context_is_told_so() {
        // A context of 262,144 tokens takes 4,097 pages. With room for exactly these the text names a smaller pool, with a byte less it cannot.
        let opts = options(262_144, 1_000_000);
        let avail = needed(PACK + GIB, NO, &opts, 0) + 4097 * (GLOBAL * PAGE_BYTES) as u64;
        assert!(refusal(PACK + GIB, NO, &opts, avail).unwrap().contains("Set kv_tokens to 262208 or less"));
        let text = refusal(PACK + GIB, NO, &opts, avail - 1).unwrap();
        assert!(text.contains("One context of 262144 tokens does not fit") && !text.contains("or less"), "{text}");
        // Less than the weights alone.
        assert!(refusal(PACK + GIB, NO, &options(4096, 4096 + 64), GIB).is_some());
    }

    /// By hand: 8 lanes of 35 pages, a pass of 4,096 rows, 33 pages for each snapshot, and the page of nobody.
    #[test]
    fn the_window_pool_does_not_grow_with_the_conversations() {
        let opts = Options { lanes: 8, snapshots: 64, ..options(262_144, 1_000_000) };
        assert_eq!(window_pages(&opts), 8 * 35 + 64 + 64 * 33);
        assert_eq!(window_bytes(&opts), 39 * 2457 * 65_536);
        let more = Options { kv_pages: Some(100_000), ..opts.clone() };
        assert_eq!(window_bytes(&more), window_bytes(&opts));
        let gib = |b: u64| b as f64 / GIB as f64;
        println!("1,000,000 tokens: {:.2} GiB for the conversations, {:.2} for the windows; one pool took {:.2}", gib(pool_bytes(15_625)), gib(window_bytes(&opts)), gib((LAYERS * 15_626 * PAGE_BYTES) as u64));
    }

    /// A pool, or saved states, of any size: the sum never falls when they grow, and a start that cannot fit is refused. The
    /// first number of tokens is one whose bytes come out as 851,968 in 64 bits.
    #[test]
    fn a_sum_beyond_64_bits_does_not_fit() {
        let avail = 121 * GIB;
        for tokens in [18_014_398_509_481_984, 1_385_722_962_267_840, 1 << 36, usize::MAX] {
            let text = refusal(PACK, NO, &options(262_144, tokens), avail).unwrap_or_else(|| panic!("{tokens} tokens fit"));
            assert!(text.contains("Set kv_tokens to "), "{text}");
        }
        for snapshots in [1 << 16, 281_474_976_710_688, usize::MAX] {
            let opts = Options { snapshots, ..options(262_144, 1_000_000) };
            assert!(refusal(PACK, NO, &opts, avail).is_some(), "{snapshots} saved states fit");
            assert!(draft_bytes(&opts) > avail);
        }
        let sizes: Vec<usize> = (0..usize::BITS).map(|b| 1 << b).chain([usize::MAX]).collect();
        assert!(sizes.is_sorted_by_key(|p| pool_bytes(*p)));
        assert!(sizes.is_sorted_by_key(|s| window_bytes(&Options { snapshots: *s, ..options(4096, 4096) })));
        assert_eq!(pool_bytes(1 << 30), 13 * ((1 << 30) + 1) * 65_536, "the largest pool that the settings allow");
    }

    #[test]
    fn without_a_pool_size_each_lane_has_a_whole_context() {
        let opts = Options { max_ctx: 4096, lanes: 8, kv_pages: None, ..Options::default() };
        assert_eq!(pages(&opts), 8 * 65);
    }
}
