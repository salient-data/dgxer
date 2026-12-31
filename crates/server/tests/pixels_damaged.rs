//! Damaged pictures through what a request runs them through: `vision::parse_image` for the header,
//! `pixels::resized_rgb` for the pixels, and `pixels::patches_bf16`, which the engine calls on them.
//! Each file must end in patches or in a short one-line error (the API's 400), with no panic and no
//! more heap than `decode_bytes_bound` allows. In the runs with a time limit it must also end within
//! a second; a file that claims the largest size can take longer (the "Time" notes of `pixels`).
//!
//! The base files are made here, in several kinds and sizes per format, and two are Pillow's. Five
//! kinds of damage, from a fixed seed: cut files, one changed bit, 1 to 8 changed bytes, two blocks
//! of bytes swapped, and a wrong size in the header.
//!
//! * `damaged_files_never_panic_or_outgrow_their_bound` is the quick run.
//! * `the_long_run_of_damaged_files` (ignored) does the same with at least 20000 distinct files a
//!   format. A damaged header there, as in the quick run, claims at most 1 megapixel or more than
//!   the server reads.
//! * `the_largest_claims_stay_within_the_bound` (ignored) claims the largest size the server reads;
//!   each case may take several GiB.
//! * `damaged_pictures_never_panic_or_outgrow_their_bound` (ignored) does the quick run with the
//!   pictures of `DGX_PIXEL_REF`, the smallest of each kind.

use std::alloc::{GlobalAlloc, Layout, System};
use std::borrow::Cow;
use std::cell::Cell;
use std::collections::{BTreeMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use dgx_server::pixels::{ImageSpec, decode_bytes_bound, exif_orientation, patches_bf16, preprocess, resized_rgb};
use dgx_server::vision::testing::data_uri;
use dgx_server::vision::{self, ImageFormat, VisionConfig};

thread_local! {
    static LIVE: Cell<isize> = const { Cell::new(0) };
    static PEAK: Cell<isize> = const { Cell::new(0) };
}

/// The system allocator, counting the heap bytes each thread holds and the most it has held.
struct Counting;

fn count(bytes: isize) {
    let _ = LIVE.try_with(|live| {
        live.set(live.get() + bytes);
        let _ = PEAK.try_with(|peak| peak.set(peak.get().max(live.get())));
    });
}

// SAFETY: every call is passed on to the system allocator unchanged. `realloc` keeps its default,
// which allocates, copies and frees, so both blocks are counted while both live.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size() as isize);
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(layout.size() as isize);
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        count(-(layout.size() as isize));
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Runs `work` and returns its result, or `None` if it panicked, with the most heap it held.
fn measure<T>(work: impl FnOnce() -> T) -> (Option<T>, u64) {
    let before = LIVE.get();
    PEAK.set(before);
    let result = catch_unwind(AssertUnwindSafe(work)).ok();
    (result, (PEAK.get() - before).max(0) as u64)
}

// ── the base files ───────────────────────────────────────────────────────────

/// The sizes of the built files: the smallest, odd sides, and a few hundred pixels.
const SIZES: [(u32, u32); 4] = [(1, 1), (17, 9), (40, 24), (301, 203)];

// Pillow 10.2's, of a 40x24 gradient with a rectangle: real encoder output, with full scan data.
// Baseline 4:2:0 with EXIF orientation 6, and progressive.
const JPEG_BASELINE: &str = concat!(
    "/9j/4AAQSkZJRgABAQAAAQABAAD/4QAiRXhpZgAATU0AKgAAAAgAAQESAAMAAAABAAYAAAAAAAD/2wBDAAoHBwgHBgoICAgL",
    "CgoLDhgQDg0NDh0VFhEYIx8lJCIfIiEmKzcvJik0KSEiMEExNDk7Pj4+JS5ESUM8SDc9Pjv/2wBDAQoLCw4NDhwQEBw7KCIo",
    "Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozv/wAARCAAYACgDASIAAhEBAxEB/8QA",
    "GQABAQEBAQEAAAAAAAAAAAAAAAQGBQEH/8QAGhAAAwEAAwAAAAAAAAAAAAAAAAMEYQViov/EABcBAQEBAQAAAAAAAAAAAAAA",
    "AAQGBQf/xAAgEQAABgIDAQEAAAAAAAAAAAAAAQIDBBEFEyExURIi/9oADAMBAAIRAxEAPwD5iqDDrK4Lv5L1QYaBUGGph0sS",
    "tm4rqq5Mu78MAayBpqjGbVwXfyeqgw16oMJlQYCz6WIuvSVXd8mfVemKeBkDV2Y4qoMBpVQYCSOXyKZqd+exOqDCtUGAA1uK",
    "HC4ryxYqDCtUGAAluKFNFeWLFQYAAhuKsULTy/kf/9k=",
);
const JPEG_PROGRESSIVE: &str = concat!(
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAoHBwgHBgoICAgLCgoLDhgQDg0NDh0VFhEYIx8lJCIfIiEmKzcvJik0KSEiMEEx",
    "NDk7Pj4+JS5ESUM8SDc9Pjv/2wBDAQoLCw4NDhwQEBw7KCIoOzs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7",
    "Ozs7Ozs7Ozs7Ozs7Ozv/wgARCAAYACgDASIAAhEBAxEB/8QAGQABAQEBAQEAAAAAAAAAAAAAAAMFBAEG/8QAFwEBAQEBAAAA",
    "AAAAAAAAAAAABQMEBv/aAAwDAQACEAMQAAAB+Y676GrPm+684KcTSEpzsR4W1SCdhJD/xAAXEAADAQAAAAAAAAAAAAAAAAAA",
    "AQID/9oACAEBAAEFAlAsBYCgUCgUCgUCgUCgUCgUH//EABoRAAIDAQEAAAAAAAAAAAAAAAACAQMRBCH/2gAIAQMBAT8BXowo",
    "6NFv8KnkqeRXnD//xAAaEQACAwEBAAAAAAAAAAAAAAAAAQIDEgQT/9oACAECAQE/AeNQt1s71CrOD1HJjkzTP//EABQQAQAA",
    "AAAAAAAAAAAAAAAAADD/2gAIAQEABj8Cf//EABcQAAMBAAAAAAAAAAAAAAAAAABhoTD/2gAIAQEAAT8hFkGTVVVVX//aAAwD",
    "AQACAAMAAAAQNqMge9//xAAZEQEAAgMAAAAAAAAAAAAAAAABABEgMVH/2gAIAQMBAT8QalMbZnZgTX//xAAaEQADAAMBAAAA",
    "AAAAAAAAAAABESEAMVEQ/9oACAECAQE/EIQ0lSNvhyUJt0nS6cN+yFmf/8QAFhABAQEAAAAAAAAAAAAAAAAAYQAQ/9oACAEB",
    "AAE/ED3uOOOOOOOOOOOO/9k=",
);

/// An EXIF block (big-endian TIFF) whose one entry is orientation 6.
const EXIF_6: &[u8] = b"MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x06\0\0\0\0\0\0";
const XMP_6: &str = "<x:xmpmeta><rdf:Description tiff:Orientation=\"6\"/></x:xmpmeta>";

/// `bytes`, which vary along both axes.
fn samples(bytes: usize) -> Vec<u8> {
    (0..bytes).map(|i| (i * 7 + i / 41 * 13) as u8).collect()
}

/// A PNG with `metadata` chunks after its header.
fn png_file((width, height): (u32, u32), color: png::ColorType, depth: png::BitDepth, metadata: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, width, height);
    encoder.set_color(color);
    encoder.set_depth(depth);
    let row_bits = width as usize * color.samples() * depth as usize;
    let mut data = samples(row_bits.div_ceil(8) * height as usize);
    if color == png::ColorType::Indexed {
        encoder.set_palette(vec![0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255]);
        encoder.set_trns(vec![255, 128, 0]);
        data.iter_mut().for_each(|i| *i %= 4);
    }
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(&data).unwrap();
    writer.finish().unwrap();
    for (kind, body) in metadata {
        let mut chunk = (body.len() as u32).to_be_bytes().to_vec();
        chunk.extend_from_slice(*kind);
        chunk.extend_from_slice(body);
        chunk.extend_from_slice(&[0; 4]);
        // After the signature and IHDR.
        out.splice(33..33, chunk);
    }
    repair_png_crcs(&mut out);
    out
}

/// An interlaced 8-bit RGB PNG. The encoder cannot write one, so the seven passes go into stored
/// deflate blocks here.
fn png_interlaced((width, height): (u32, u32)) -> Vec<u8> {
    let pixels = samples(3 * (width * height) as usize);
    let mut rows = Vec::new();
    for (x0, y0, dx, dy) in [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)] {
        if x0 >= width {
            continue;
        }
        for y in (y0..height).step_by(dy) {
            rows.push(0);
            for x in (x0..width).step_by(dx) {
                let at = 3 * (y * width + x) as usize;
                rows.extend_from_slice(&pixels[at..at + 3]);
            }
        }
    }
    let mut zlib = vec![0x78, 0x01];
    let blocks = rows.len().div_ceil(0xFFFF);
    for (i, block) in rows.chunks(0xFFFF).enumerate() {
        zlib.push(u8::from(i + 1 == blocks));
        zlib.extend_from_slice(&(block.len() as u16).to_le_bytes());
        zlib.extend_from_slice(&(!(block.len() as u16)).to_le_bytes());
        zlib.extend_from_slice(block);
    }
    let (a, b) = rows.iter().fold((1u32, 0u32), |(a, b), &v| {
        let a = (a + u32::from(v)) % 65_521;
        (a, (b + a) % 65_521)
    });
    zlib.extend_from_slice(&(b << 16 | a).to_be_bytes());
    let header = [width.to_be_bytes().as_slice(), &height.to_be_bytes(), &[8, 2, 0, 0, 1]].concat();
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    for (kind, body) in [(b"IHDR", header), (b"IDAT", zlib), (b"IEND", Vec::new())] {
        out.extend_from_slice(&(body.len() as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(&body);
        out.extend_from_slice(&[0; 4]);
    }
    repair_png_crcs(&mut out);
    out
}

#[derive(Clone, Copy)]
struct Jpeg {
    components: usize,
    /// The first component at twice the resolution of the others (4:2:0).
    subsampled: bool,
    progressive: bool,
    /// The colour transform of an Adobe marker.
    adobe: Option<u8>,
    /// A restart marker after every two MCUs.
    restart: bool,
}

/// The entropy-coded bytes of a scan.
#[derive(Default)]
struct Bits {
    out: Vec<u8>,
    held: u32,
    count: u32,
}

impl Bits {
    fn put(&mut self, value: u32, bits: u32) {
        for i in (0..bits).rev() {
            self.held = self.held << 1 | (value >> i & 1);
            self.count += 1;
            if self.count == 8 {
                self.out.push(self.held as u8);
                if self.held as u8 == 0xFF {
                    self.out.push(0);
                }
                (self.held, self.count) = (0, 0);
            }
        }
    }

    /// Fills the last byte with ones.
    fn align(&mut self) {
        while self.count != 0 {
            self.put(1, 1);
        }
    }

    /// The extra bits of a coefficient, and how many there are.
    fn coefficient(value: i32) -> (u32, u32) {
        let size = 32 - value.unsigned_abs().leading_zeros();
        ((if value >= 0 { value } else { value + (1 << size) - 1 }) as u32, size)
    }
}

/// A JPEG of random coefficients: a DC value and up to six AC values in each block, every quantiser
/// 8. Every DC code is 4 bits and every AC code 8.
fn jpeg_file((width, height): (u32, u32), kind: Jpeg) -> Vec<u8> {
    let segment = |b: &mut Vec<u8>, code: u8, body: &[u8]| {
        b.extend_from_slice(&[0xFF, code]);
        b.extend_from_slice(&(body.len() as u16 + 2).to_be_bytes());
        b.extend_from_slice(body);
    };
    // The AC symbols: end of block, sixteen zeros, and every run of zeros with every size.
    let symbols: Vec<u8> = [0x00, 0xF0].into_iter().chain((0..16u8).flat_map(|run| (1..=10u8).map(move |size| run << 4 | size))).collect();
    let code = |symbol: u8| symbols.iter().position(|&s| s == symbol).unwrap() as u32;
    let factor = |c: usize| if kind.subsampled && c == 0 { 2u32 } else { 1 };
    let largest = factor(0);
    let (across, down) = (width.div_ceil(8 * largest), height.div_ceil(8 * largest));
    // Each component's blocks, in raster order over the MCUs' grid.
    let mut random = Random::new(width as usize * 7 + kind.components);
    let planes: Vec<Vec<[i32; 64]>> = (0..kind.components)
        .map(|c| {
            (0..across * factor(c) * down * factor(c))
                .map(|_| {
                    let mut block = [0i32; 64];
                    block[0] = random.below(121) as i32 - 60;
                    for _ in 0..random.below(7) {
                        block[1 + random.below(63)] = random.below(41) as i32 - 20;
                    }
                    block
                })
                .collect()
        })
        .collect();

    let mut b = vec![0xFF, 0xD8];
    if let Some(transform) = kind.adobe {
        segment(&mut b, 0xEE, &[b'A', b'd', b'o', b'b', b'e', 0, 100, 0, 0, 0, 0, transform]);
    }
    let mut quant = vec![8u8; 65];
    quant[0] = 0;
    segment(&mut b, 0xDB, &quant);
    let mut frame = vec![8];
    frame.extend_from_slice(&(height as u16).to_be_bytes());
    frame.extend_from_slice(&(width as u16).to_be_bytes());
    frame.push(kind.components as u8);
    for c in 0..kind.components {
        frame.extend_from_slice(&[c as u8 + 1, (factor(c) * 0x11) as u8, 0]);
    }
    segment(&mut b, if kind.progressive { 0xC2 } else { 0xC0 }, &frame);
    let mut dc = vec![0u8; 17];
    dc[4] = 12;
    dc.extend(0..12u8);
    segment(&mut b, 0xC4, &dc);
    let mut ac = vec![0u8; 17];
    ac[0] = 0x10;
    ac[8] = symbols.len() as u8;
    ac.extend_from_slice(&symbols);
    segment(&mut b, 0xC4, &ac);
    if kind.restart {
        segment(&mut b, 0xDD, &[0, 2]);
    }

    let dc_value = |bits: &mut Bits, block: &[i32; 64], last: &mut i32| {
        let (extra, size) = Bits::coefficient(block[0] - *last);
        *last = block[0];
        bits.put(size, 4);
        bits.put(extra, size);
    };
    let ac_values = |bits: &mut Bits, block: &[i32; 64]| {
        let mut zeros = 0;
        for &value in &block[1..] {
            if value == 0 {
                zeros += 1;
                continue;
            }
            while zeros > 15 {
                bits.put(code(0xF0), 8);
                zeros -= 16;
            }
            let (extra, size) = Bits::coefficient(value);
            bits.put(code(zeros << 4 | size as u8), 8);
            bits.put(extra, size);
            zeros = 0;
        }
        if zeros > 0 {
            bits.put(code(0x00), 8);
        }
    };

    // The scan of all components: DC and AC, or in a progressive file the DC alone.
    let mut scan = vec![kind.components as u8];
    (1..=kind.components as u8).for_each(|id| scan.extend_from_slice(&[id, 0]));
    scan.extend_from_slice(&[0, if kind.progressive { 0 } else { 63 }, 0]);
    segment(&mut b, 0xDA, &scan);
    let mut bits = Bits::default();
    let mut last = vec![0i32; kind.components];
    for mcu in 0..across * down {
        if kind.restart && mcu > 0 && mcu % 2 == 0 {
            bits.align();
            bits.out.extend_from_slice(&[0xFF, 0xD0 + ((mcu / 2 - 1) % 8) as u8]);
            last.fill(0);
        }
        for (c, plane) in planes.iter().enumerate() {
            for v in 0..factor(c) {
                for h in 0..factor(c) {
                    let (x, y) = (mcu % across * factor(c) + h, mcu / across * factor(c) + v);
                    let block = &plane[(y * across * factor(c) + x) as usize];
                    dc_value(&mut bits, block, &mut last[c]);
                    if !kind.progressive {
                        ac_values(&mut bits, block);
                    }
                }
            }
        }
    }
    bits.align();
    b.append(&mut bits.out);
    // A progressive file's AC values, one component a scan, over its own blocks.
    if kind.progressive {
        assert!(!kind.restart);
        for (c, plane) in planes.iter().enumerate() {
            segment(&mut b, 0xDA, &[1, c as u8 + 1, 0, 1, 63, 0]);
            let own = |side: u32| (side * factor(c)).div_ceil(largest).div_ceil(8);
            for y in 0..own(height) {
                for x in 0..own(width) {
                    ac_values(&mut bits, &plane[(y * across * factor(c) + x) as usize]);
                }
            }
            bits.align();
            b.append(&mut bits.out);
        }
    }
    b.extend_from_slice(&[0xFF, 0xD9]);
    b
}

#[derive(Clone, Copy, PartialEq)]
enum Gif {
    Plain,
    /// Three frames: the second smaller than the screen, the third with its own palette.
    Animated,
    Interlaced,
}

fn gif_file((width, height): (u32, u32), kind: Gif) -> Vec<u8> {
    let (width, height) = (width as u16, height as u16);
    let palette = [0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255];
    let mut out = Vec::new();
    let mut encoder = gif::Encoder::new(&mut out, width, height, &palette).unwrap();
    for shift in 0..if kind == Gif::Animated { 3 } else { 1 } {
        let inset = u16::from(shift == 1 && width > 2 && height > 2);
        let (w, h) = (width - 2 * inset, height - 2 * inset);
        let indices: Vec<u8> = (0..usize::from(w) * usize::from(h)).map(|i| ((i / 7 + shift) % 4) as u8).collect();
        let frame = gif::Frame {
            width: w,
            height: h,
            left: inset,
            top: inset,
            buffer: Cow::Owned(indices),
            transparent: Some(3),
            interlaced: kind == Gif::Interlaced,
            palette: (shift == 2).then(|| palette.to_vec()),
            ..gif::Frame::default()
        };
        encoder.write_frame(&frame).unwrap();
    }
    drop(encoder);
    out
}

/// A still WebP, with an EXIF orientation where it has alpha.
fn webp_file((width, height): (u32, u32), lossy: bool, alpha: bool) -> Vec<u8> {
    let mut out = Vec::new();
    let mut encoder = image_webp::WebPEncoder::new(&mut out);
    let mut params = image_webp::EncoderParams::default();
    params.use_lossy = lossy;
    params.lossy_quality = 70;
    encoder.set_params(params);
    let (color, bytes) = if alpha { (image_webp::ColorType::Rgba8, 4) } else { (image_webp::ColorType::Rgb8, 3) };
    if alpha {
        encoder.set_exif_metadata(EXIF_6.to_vec());
    }
    encoder.encode(&samples(bytes * (width * height) as usize), width, height, color).unwrap();
    out
}

/// The picture chunks of a still file as both frames of an animation.
fn animated_webp((width, height): (u32, u32), lossy: bool, alpha: bool) -> Vec<u8> {
    let still = webp_file((width, height), lossy, alpha);
    let chunk = |name: &[u8]| {
        let at = find(&still, name).unwrap();
        let len = u32::from_le_bytes([still[at + 4], still[at + 5], still[at + 6], still[at + 7]]) as usize;
        still[at..at + 8 + len + (len & 1)].to_vec()
    };
    let names: &[&[u8]] = match (lossy, alpha) {
        (false, _) => &[b"VP8L"],
        (true, true) => &[b"ALPH", b"VP8 "],
        (true, false) => &[b"VP8 "],
    };
    let le24 = |v: u32| v.to_le_bytes()[..3].to_vec();
    // The canvas, with the flags for alpha and animation; then the frames: position, size, duration.
    let flags = if alpha { 0x12 } else { 0x02 };
    let header = [vec![flags, 0, 0, 0], le24(width - 1), le24(height - 1)].concat();
    let picture: Vec<u8> = names.iter().flat_map(|name| chunk(name)).collect();
    let frame = [le24(0), le24(0), le24(width - 1), le24(height - 1), le24(100), vec![0], picture].concat();
    let mut body = b"WEBP".to_vec();
    for (name, data) in [(b"VP8X", header), (b"ANIM", vec![0; 6]), (b"ANMF", frame.clone()), (b"ANMF", frame)] {
        body.extend_from_slice(name);
        body.extend_from_slice(&(data.len() as u32).to_le_bytes());
        body.extend_from_slice(&data);
        body.resize(body.len() + (data.len() & 1), 0);
    }
    [b"RIFF".to_vec(), (body.len() as u32).to_le_bytes().to_vec(), body].concat()
}

fn base_files() -> Vec<(String, Vec<u8>)> {
    let pillow = |text: &str| vision::decode_base64(text).unwrap();
    let mut progressive_xmp = pillow(JPEG_PROGRESSIVE);
    let mut app1 = vec![0xFF, 0xE1];
    let body = format!("http://ns.adobe.com/xap/1.0/\0{XMP_6}");
    app1.extend_from_slice(&(body.len() as u16 + 2).to_be_bytes());
    app1.extend_from_slice(body.as_bytes());
    progressive_xmp.splice(2..2, app1);
    let itxt = format!("XML:com.adobe.xmp\0\0\0\0\0{XMP_6}").into_bytes();

    let mut files = vec![("baseline-exif".to_string(), pillow(JPEG_BASELINE)), ("progressive-xmp".to_string(), progressive_xmp)];
    let plain = Jpeg { components: 3, subsampled: false, progressive: false, adobe: None, restart: false };
    for size in SIZES {
        use png::{BitDepth, ColorType};
        let built = [
            ("rgb", png_file(size, ColorType::Rgb, BitDepth::Eight, &[(b"eXIf", EXIF_6.to_vec())])),
            ("rgba", png_file(size, ColorType::Rgba, BitDepth::Eight, &[])),
            ("palette", png_file(size, ColorType::Indexed, BitDepth::Eight, &[])),
            ("grey-1", png_file(size, ColorType::Grayscale, BitDepth::One, &[])),
            ("grey-alpha-16", png_file(size, ColorType::GrayscaleAlpha, BitDepth::Sixteen, &[(b"iTXt", itxt.clone())])),
            ("interlaced", png_interlaced(size)),
            ("grey", jpeg_file(size, Jpeg { components: 1, ..plain })),
            ("colour", jpeg_file(size, plain)),
            ("colour-420-restart", jpeg_file(size, Jpeg { subsampled: true, restart: true, ..plain })),
            ("progressive-420", jpeg_file(size, Jpeg { subsampled: true, progressive: true, ..plain })),
            ("cmyk", jpeg_file(size, Jpeg { components: 4, adobe: Some(0), ..plain })),
            ("ycck", jpeg_file(size, Jpeg { components: 4, adobe: Some(2), ..plain })),
            ("one-frame", gif_file(size, Gif::Plain)),
            ("three-frames", gif_file(size, Gif::Animated)),
            ("interlaced-frame", gif_file(size, Gif::Interlaced)),
            ("lossless", webp_file(size, false, false)),
            ("lossless-alpha-exif", webp_file(size, false, true)),
            ("lossy", webp_file(size, true, false)),
            ("lossy-alpha-exif", webp_file(size, true, true)),
            ("animated-lossless", animated_webp(size, false, true)),
            ("animated-lossy", animated_webp(size, true, false)),
            ("animated-lossy-alpha", animated_webp(size, true, true)),
        ];
        files.extend(built.map(|(name, data)| (format!("{name}-{}x{}", size.0, size.1), data)));
    }
    files
}

// ── damage ───────────────────────────────────────────────────────────────────

/// Cases of each kind of damage for one format.
struct Counts {
    cuts: usize,
    bits: usize,
    bytes: usize,
    swaps: usize,
    sizes: usize,
}

const QUICK: Counts = Counts { cuts: 600, bits: 800, bytes: 800, swaps: 500, sizes: 600 };
const LONG: Counts = Counts { cuts: 6_000, bits: 6_000, bytes: 6_000, swaps: 6_000, sizes: 8_000 };
/// The largest size a wrong header claims, unless it claims more than the server reads.
const CLAIM: u64 = 1 << 20;
/// What one file may take.
const SLOW: Duration = Duration::from_secs(1);
/// After this, a case is taken to hang: the process ends, naming it.
const HUNG: Duration = Duration::from_secs(120);

/// xorshift64.
struct Random(u64);

impl Random {
    fn new(case: usize) -> Self {
        Self(0x9E37_79B9_7F4A_7C15 ^ (case as u64 + 1))
    }

    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

/// Recomputes every PNG chunk's CRC, so that a changed byte gets past the checksum to the parser.
fn repair_png_crcs(data: &mut [u8]) {
    let mut at = 8;
    while let Some(head) = data.get(at..at + 8) {
        let len = u32::from_be_bytes([head[0], head[1], head[2], head[3]]) as usize;
        let end = (at + 8).saturating_add(len);
        if end.saturating_add(4) > data.len() {
            break;
        }
        let crc = !data[at + 4..end].iter().fold(!0u32, |mut c, &b| {
            c ^= u32::from(b);
            for _ in 0..8 {
                c = (c >> 1) ^ (0xEDB8_8320 & (c & 1).wrapping_neg());
            }
            c
        });
        data[end..end + 4].copy_from_slice(&crc.to_be_bytes());
        at = end + 4;
    }
}

/// A side for a wrong header: near the real one, a power of two, or anything.
fn side(real: u32, random: &mut Random) -> u32 {
    match random.below(8) {
        0 => 0,
        1 => 1,
        2 => real.saturating_sub(1),
        3 => real + 1,
        4 => real * 2,
        5 => 1 << random.below(17),
        6 => [0x3FFF, 0xFFFF, 0x00FF_FFFF, u32::MAX][random.below(4)],
        _ => random.below(2_048) as u32,
    }
}

/// A wrong width and height that `format` can hold: at most [`CLAIM`] pixels, or more than the
/// server reads.
fn wrong_size(format: ImageFormat, width: u32, height: u32, random: &mut Random) -> (u32, u32) {
    let largest = match format {
        ImageFormat::Png => u32::MAX,
        ImageFormat::Jpeg | ImageFormat::Gif => 0xFFFF,
        ImageFormat::Webp => 0x3FFF,
    };
    let (w, mut h) = (side(width, random).min(largest), side(height, random).min(largest));
    let area = u64::from(w) * u64::from(h);
    if area > CLAIM && area <= vision::MAX_SOURCE_PIXELS {
        h = (CLAIM / u64::from(w)) as u32;
    }
    (w, h)
}

/// One bit changed, half the time in the first 256 bytes.
fn change_bit(data: &mut [u8], random: &mut Random) {
    let span = if random.below(2) == 0 { data.len().min(256) } else { data.len() };
    let at = random.below(span);
    data[at] ^= 1 << random.below(8);
}

/// 1 to 8 bytes changed, half the time all in the first 256.
fn change_bytes(data: &mut [u8], random: &mut Random) {
    let span = if random.below(2) == 0 { data.len().min(256) } else { data.len() };
    for _ in 0..1 + random.below(8) {
        let at = random.below(span);
        data[at] ^= 1 + random.below(255) as u8;
    }
}

/// `data` with two blocks of any lengths swapped, half the time both in the first 256 bytes.
fn swap_blocks(data: &[u8], random: &mut Random) -> Vec<u8> {
    let span = if random.below(2) == 0 { data.len().min(256) } else { data.len() };
    loop {
        let mut at: [usize; 4] = std::array::from_fn(|_| random.below(span + 1));
        at.sort_unstable();
        let [a, b, c, d] = at;
        let swapped = [&data[..a], &data[c..d], &data[b..c], &data[a..b], &data[d..]].concat();
        if swapped != data {
            return swapped;
        }
    }
}

/// Writes `value` over the bytes at `at`, `bytes` wide.
fn put(data: &mut [u8], at: usize, bytes: usize, value: u32, big_endian: bool) {
    let le = value.to_le_bytes();
    if let Some(field) = data.get_mut(at..at + bytes) {
        field.copy_from_slice(&le[..bytes]);
        if big_endian {
            field.reverse();
        }
    }
}

fn find(data: &[u8], what: &[u8]) -> Option<usize> {
    data.windows(what.len()).position(|w| w == what)
}

/// Writes `width` and `height` into the header of `data`. A GIF and a WebP hold the size twice:
/// `which` 0 writes the screen or canvas, 1 the frame, 2 both.
fn claim(data: &mut [u8], format: ImageFormat, width: u32, height: u32, which: usize) {
    match format {
        ImageFormat::Png => {
            put(data, 16, 4, width, true);
            put(data, 20, 4, height, true);
            repair_png_crcs(data);
        }
        ImageFormat::Jpeg => {
            // The frame header: marker, length, precision, then height and width.
            let frame = find(data, &[0xFF, 0xC0]).or_else(|| find(data, &[0xFF, 0xC2]));
            if let Some(at) = frame {
                put(data, at + 5, 2, height, true);
                put(data, at + 7, 2, width, true);
            }
        }
        ImageFormat::Gif => {
            if which != 1 {
                put(data, 6, 2, width, false);
                put(data, 8, 2, height, false);
            }
            // The first image descriptor of a frame at the screen's corner.
            if which != 0
                && let Some(at) = data.get(13..).and_then(|d| find(d, &[0x2C, 0, 0, 0, 0])).map(|at| at + 13)
            {
                put(data, at + 5, 2, width, false);
                put(data, at + 7, 2, height, false);
            }
        }
        ImageFormat::Webp => {
            // The canvas is in VP8X, the frame in VP8L or VP8.
            let canvas = find(data, b"VP8X").map(|at| at + 8);
            if which != 1
                && let Some(at) = canvas
            {
                put(data, at + 4, 3, width.wrapping_sub(1), false);
                put(data, at + 7, 3, height.wrapping_sub(1), false);
            }
            if which == 0 && canvas.is_some() {
                return;
            }
            if let Some(at) = find(data, b"VP8L").map(|at| at + 9) {
                let bits = (width.wrapping_sub(1) & 0x3FFF) | (height.wrapping_sub(1) & 0x3FFF) << 14;
                put(data, at, 4, bits, false);
            } else if let Some(at) = find(data, b"VP8 ").map(|at| at + 8) {
                put(data, at + 6, 2, width, false);
                put(data, at + 8, 2, height, false);
            }
        }
    }
}

// ── the run ──────────────────────────────────────────────────────────────────

/// The case at work and when it started, for the thread that ends a run that hangs.
type Current = Arc<Mutex<(String, Instant)>>;

#[derive(Default)]
struct Tally {
    cases: usize,
    /// Different files among the cases.
    distinct: HashSet<u64>,
    accepted: usize,
    refused: usize,
    /// Panics, allocations over a bound, slow cases, errors that are not one short line, and pixels
    /// whose size is not the span's.
    faults: usize,
    /// The largest share of its bound a case allocated, and the most bytes any case held.
    share: f64,
    most: u64,
    slowest: (Duration, String),
    current: Option<Current>,
}

impl Tally {
    fn fault(&mut self, case: &str, what: &str) {
        if self.faults < 20 {
            println!("{case}: {what}");
        }
        self.faults += 1;
    }

    fn error(&mut self, case: &str, error: &str) {
        self.refused += 1;
        if error.is_empty() || error.len() > 300 || error.contains('\n') {
            self.fault(case, &format!("not a short one-line error: {error:?}"));
        }
    }
}

/// What one file came to.
enum Outcome {
    Read,
    Refused(String),
    Fault(String),
}

/// One file as a request brings it, and the most heap its decode held, with its share of the bound.
fn decode_file(data: &[u8], url: &str, cfg: &VisionConfig) -> (Outcome, u64, f64) {
    // The header check reads the EXIF and XMP of every file whose header it accepts; here, of all.
    let (span, held) = measure(|| {
        let _ = exif_orientation(data);
        vision::parse_image(url, cfg)
    });
    // Linear in the file: the decoded bytes, the shared copy of them, the padded copy the digest
    // makes (up to three times, while it grows) and the metadata.
    let allowance = 6 * data.len() as u64 + (64 << 10);
    if held > allowance {
        return (Outcome::Fault(format!("parse_image held {held} bytes, allowance {allowance}")), held, 0.0);
    }
    let span = match span {
        None => return (Outcome::Fault("parse_image panicked".into()), held, 0.0),
        Some(Err(e)) => return (Outcome::Refused(e), 0, 0.0),
        Some(Ok(span)) => span,
    };
    let spec = ImageSpec::of(&span, cfg);
    let bound = match decode_bytes_bound(&spec) {
        Ok(bound) => bound,
        Err(e) => return (Outcome::Fault(format!("accepted, but it has no bound: {e}")), held, 0.0),
    };
    let (result, held) = measure(|| {
        let rgb = resized_rgb(&span.data, &spec)?;
        let patches = patches_bf16(&rgb.data, rgb.width, rgb.height)?;
        Ok::<_, String>((rgb.width, rgb.height, patches.len()))
    });
    let share = held as f64 / bound as f64;
    let outcome = match result {
        _ if held > bound => Outcome::Fault(format!("the decode held {held} bytes, bound {bound}")),
        None => Outcome::Fault("the decode panicked".into()),
        Some(Err(e)) => Outcome::Refused(e),
        Some(Ok((width, height, _))) => {
            let [_, rows, columns] = span.grid_thw;
            if (width, height) == (columns as usize * vision::PATCH as usize, rows as usize * vision::PATCH as usize) {
                Outcome::Read
            } else {
                Outcome::Fault(format!("resized to {width}x{height}, the span's grid {:?}", span.grid_thw))
            }
        }
    };
    (outcome, held, share)
}

/// [`decode_file`] on the clock, counted into `tally`. Returns whether the file was read.
fn try_file(data: &[u8], cfg: &VisionConfig, tally: &mut Tally, case: &str) -> bool {
    tally.cases += 1;
    let mut hasher = DefaultHasher::new();
    data.hash(&mut hasher);
    tally.distinct.insert(hasher.finish());
    let url = data_uri("image/png", data);
    if let Some(current) = &tally.current {
        *current.lock().unwrap() = (case.to_string(), Instant::now());
    }
    let started = Instant::now();
    let (mut outcome, held, share) = decode_file(data, &url, cfg);
    let mut took = started.elapsed();
    // A busy machine can stretch one run: a slow file is timed once more.
    if took > SLOW {
        let again = Instant::now();
        outcome = decode_file(data, &url, cfg).0;
        took = took.min(again.elapsed());
    }
    if took > tally.slowest.0 {
        tally.slowest = (took, case.to_string());
    }
    tally.most = tally.most.max(held);
    tally.share = tally.share.max(share);
    if took > SLOW && tally.current.is_some() {
        tally.fault(case, &format!("took {took:?}"));
    }
    match outcome {
        Outcome::Read => {
            tally.accepted += 1;
            return true;
        }
        Outcome::Refused(e) => tally.error(case, &e),
        Outcome::Fault(what) => tally.fault(case, &what),
    }
    false
}

/// Ends the process if one case stays at work for [`HUNG`]. It stops when the sender is dropped.
fn watch(current: Current) -> mpsc::Sender<()> {
    let (stop, stopped) = mpsc::channel();
    std::thread::spawn(move || {
        while stopped.recv_timeout(Duration::from_secs(1)) == Err(mpsc::RecvTimeoutError::Timeout) {
            let (case, since) = current.lock().unwrap().clone();
            if since.elapsed() > HUNG {
                eprintln!("HUNG: {case}, for {:?}", since.elapsed());
                std::process::exit(101);
            }
        }
    });
    stop
}

/// Damages `bases` in the five ways, format by format, `counts` cases of each. With `small`, damage
/// that makes a header claim between [`CLAIM`] and the server's limit is left out, as such a claim
/// costs hundreds of MB. Returns each format's number of different files.
fn run(bases: &[(String, Vec<u8>)], small: bool, counts: &Counts) -> Vec<usize> {
    let cfg = VisionConfig { enabled: true, max_image_pixels: 1 << 20, ..VisionConfig::default() };
    let mut formats: BTreeMap<&str, Vec<(ImageFormat, &str, &[u8], u32, u32)>> = BTreeMap::new();
    for (name, data) in bases {
        let mut whole = Tally::default();
        assert!(try_file(data, &cfg, &mut whole, name) && whole.faults == 0, "{name}: the base file is not read");
        let (format, width, height) = vision::image_size(data).unwrap();
        formats.entry(format.name()).or_default().push((format, name, data, width, height));
    }
    assert_eq!(formats.len(), 4, "PNG, JPEG, GIF and WebP files are needed");

    let current: Current = Arc::new(Mutex::new((String::new(), Instant::now())));
    let _watch = watch(current.clone());
    let too_dear = |bad: &[u8]| {
        let claimed = vision::image_size(bad).map_or(0, |(_, w, h)| u64::from(w) * u64::from(h));
        small && claimed > CLAIM && claimed <= vision::MAX_SOURCE_PIXELS
    };
    let started = Instant::now();
    let (mut faults, mut distinct) = (0, Vec::new());
    for (format_name, files) in &formats {
        let mut tally = Tally { current: Some(current.clone()), ..Tally::default() };
        // Cuts: every length of a short file, or the first bytes one by one and then evenly. A
        // file with fewer lengths than its share gets the rest as cuts with changed bytes.
        let each = counts.cuts.div_ceil(files.len());
        for &(_, name, data, ..) in files {
            for i in 0..each {
                if data.len() <= each && i >= data.len() {
                    let mut random = Random::new(i);
                    let mut bad = data[..1 + random.below(data.len() - 1)].to_vec();
                    change_bytes(&mut bad, &mut random);
                    try_file(&bad, &cfg, &mut tally, &format!("{format_name} {name} cut and changed, case {i}"));
                    continue;
                }
                let head = each / 2;
                let at = if data.len() <= each || i < head { i } else { head + (i - head) * (data.len() - head) / (each - head) };
                try_file(&data[..at], &cfg, &mut tally, &format!("{format_name} {name} cut to {at}"));
            }
        }
        let cuts = tally.cases;
        // Changed bits, changed bytes and swapped blocks. Half the PNG cases get their checksums repaired.
        let mut left_out = 0;
        let mut damaged = |kind: &str, count: usize, tally: &mut Tally| {
            let before = tally.cases;
            for case in 0..count {
                let (format, name, data, ..) = files[case % files.len()];
                let mut random = Random::new(case);
                let mut bad = data.to_vec();
                match kind {
                    "one bit" => change_bit(&mut bad, &mut random),
                    "bytes" => change_bytes(&mut bad, &mut random),
                    _ => bad = swap_blocks(data, &mut random),
                }
                if format == ImageFormat::Png && random.below(2) == 0 {
                    repair_png_crcs(&mut bad);
                }
                if too_dear(&bad) {
                    left_out += 1;
                    continue;
                }
                try_file(&bad, &cfg, tally, &format!("{format_name} {name} {kind}, case {case}"));
            }
            tally.cases - before
        };
        let bits = damaged("one bit", counts.bits, &mut tally);
        let bytes = damaged("bytes", counts.bytes, &mut tally);
        let swapped = damaged("swapped", counts.swaps, &mut tally);
        let before = tally.cases;
        for case in 0..counts.sizes {
            let (format, name, data, width, height) = files[case % files.len()];
            let mut random = Random::new(case);
            let (w, h) = wrong_size(format, width, height, &mut random);
            let mut bad = data.to_vec();
            let which = random.below(3);
            claim(&mut bad, format, w, h, which);
            // A field can hold another size than asked: a WebP width of 0 is written as 16384.
            if too_dear(&bad) {
                left_out += 1;
                continue;
            }
            try_file(&bad, &cfg, &mut tally, &format!("{format_name} {name} claims {w}x{h}, case {case}"));
        }
        println!(
            "{format_name}: {} bases, {} files, {} different ({cuts} cut, {bits} one bit, {bytes} bytes, {swapped} swapped, \
             {} wrong size; {left_out} left out): {} decoded, {} refused, {} faults; slowest {:?} ({}); largest memory {} \
             bytes, at most {:.1}% of a bound",
            files.len(),
            tally.cases,
            tally.distinct.len(),
            tally.cases - before,
            tally.accepted,
            tally.refused,
            tally.faults,
            tally.slowest.0,
            tally.slowest.1,
            tally.most,
            tally.share * 100.0
        );
        faults += tally.faults;
        distinct.push(tally.distinct.len());
    }
    println!("{:.1} s", started.elapsed().as_secs_f64());
    assert_eq!(faults, 0, "see the lines above");
    distinct
}

#[test]
fn damaged_files_never_panic_or_outgrow_their_bound() {
    run(&base_files(), true, &QUICK);
}

/// A case the long run found: zune-jpeg ends this message with a newline, and the 400 must still be
/// one line.
#[test]
fn a_decoder_message_with_a_newline_becomes_one_line() {
    let (_, data) = base_files().into_iter().find(|(name, _)| name == "progressive-xmp").unwrap();
    let bad = swap_blocks(&data, &mut Random::new(5207));
    let cfg = VisionConfig { enabled: true, ..VisionConfig::default() };
    let span = vision::parse_image(&data_uri("image/jpeg", &bad), &cfg).unwrap();
    let error = preprocess(&span.data, &ImageSpec::of(&span, &cfg)).unwrap_err();
    assert!(error.contains("Not enough bytes") && !error.contains('\n') && !error.ends_with(' '), "{error:?}");

    // The header reader quotes a chunk's name, which is the file's bytes.
    let mut bad = webp_file((1, 1), true, false);
    let at = find(&bad, b"VP8 ").unwrap();
    bad[at + 3] = b'\n';
    let error = vision::parse_image(&data_uri("image/webp", &bad), &cfg).unwrap_err();
    assert!(error.contains(r"unknown chunk 'VP8\n'") && !error.contains(char::is_control), "{error:?}");
}

#[test]
#[ignore = "the long run: DGX_MODEL=qwen38 cargo test --release -p dgx-server --test pixels_damaged -- --ignored the_long_run --show-output"]
fn the_long_run_of_damaged_files() {
    let distinct = run(&base_files(), true, &LONG);
    assert!(distinct.iter().all(|&n| n >= 20_000), "different files per format: {distinct:?}");
}

#[test]
#[ignore = "needs pictures: set DGX_PIXEL_REF"]
fn damaged_pictures_never_panic_or_outgrow_their_bound() {
    let folder = std::env::var_os("DGX_PIXEL_REF").expect("DGX_PIXEL_REF is not set");
    let mut paths: Vec<_> = std::fs::read_dir(folder).unwrap().map(|e| e.unwrap().path()).collect();
    paths.sort();
    // The smallest picture of each format and kind; in `012-jpg444.jpg` the kind is `jpg444`.
    let mut bases: BTreeMap<(&str, String), Vec<u8>> = BTreeMap::new();
    for path in paths {
        let data = std::fs::read(&path).unwrap();
        let Ok((format, ..)) = vision::image_size(&data) else { continue };
        let name = path.file_name().unwrap().to_string_lossy();
        let kind = name.split_once('-').map_or(&*name, |(_, rest)| rest);
        let kind = kind.split('.').next().unwrap_or(kind).to_string();
        let kept = bases.entry((format.name(), kind)).or_insert_with(|| data.clone());
        if data.len() < kept.len() {
            *kept = data;
        }
    }
    run(&bases.into_iter().map(|((_, kind), data)| (kind, data)).collect::<Vec<_>>(), false, &QUICK);
}

#[test]
#[ignore = "allocates several GiB"]
fn the_largest_claims_stay_within_the_bound() {
    let cfg = VisionConfig { enabled: true, ..VisionConfig::default() };
    let side = vision::MAX_SOURCE_PIXELS.isqrt() as u32;
    let mut faults = 0;
    // One size of each kind: the claim replaces it.
    for (name, data) in base_files().into_iter().filter(|(name, _)| name.ends_with("40x24") || !name.contains('x') || name.ends_with("xmp")) {
        let (format, ..) = vision::image_size(&data).unwrap();
        let mut bad = data.clone();
        claim(&mut bad, format, side, side, 2);
        let (_, width, height) = vision::image_size(&bad).unwrap();
        assert_eq!((width, height), (side, side), "{name}");
        // No watching thread and so no time limit: a picture of this size takes seconds.
        let mut tally = Tally::default();
        try_file(&bad, &cfg, &mut tally, &name);
        println!(
            "{} {name}: {side}x{side} from {} bytes: {}, {} bytes held, {:.1}% of the bound, {:.1} s",
            format.name(),
            bad.len(),
            if tally.accepted == 1 { "decoded" } else { "refused" },
            tally.most,
            tally.share * 100.0,
            tally.slowest.0.as_secs_f64()
        );
        faults += tally.faults;
    }
    assert_eq!(faults, 0, "see the lines above");
}
