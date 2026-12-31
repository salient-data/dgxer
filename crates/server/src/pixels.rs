//! Image input, pixel side: an encoded image to the vision tower's patches. CPU only.
//!
//! The reference is the published path: Pillow loads the image (open, EXIF orientation, convert to
//! RGB, transparency on white) and the published Qwen2-VL image processor prepares it with
//! torchvision (`smart_resize`, bicubic resize with antialiasing on uint8, `(x - 127.5) / 127.5`,
//! patches). [`preprocess`] does the same steps in the same order. For Muse Glimmer the size ([`vision::resized_size`]),
//! the filter ([`FILTER`]) and the order of the patches are its own; the numbers below are those of the Qwen models.
//!
//! What matches:
//!
//! * PNG: every colour type and bit depth, palette and `tRNS`, with Pillow's conversions to 8 bits
//!   (16-bit grey is clipped at 255; the other 16-bit types keep the high byte).
//! * GIF: the first frame on its canvas. Lossless WebP.
//! * The resize, as PyTorch 2.14 computes it on aarch64 (fixed-point weights, one rounding per
//!   pass). A reference on another build or CPU may differ by 1 or 2 levels of 255.
//!
//! On 200 test pictures of up to 1.1 megapixels (Pillow 13.0, torch 2.14 on aarch64) the decoded
//! pixels and the patches were identical to the reference's, JPEG and lossy WebP included.
//!
//! What can differ:
//!
//! * JPEG and lossy WebP: zune-jpeg is not libjpeg-turbo and image-webp is not libwebp, so inverse
//!   transform, chroma upsampling and colour conversion are not guaranteed to round alike.
//! * Animated WebP: the first frame is composed by image-webp, not by libwebp.
//! * GIF: a first frame that reaches outside the screen is an error (Pillow enlarges the image,
//!   which would not be the size the request was checked with).
//! * A cut file is an error, also where a decoder could fill in the rest.
//! * Orientation is read from EXIF and from uncompressed XMP, not from compressed XMP or from a
//!   PNG "Raw profile type exif" text chunk.
//! * Only PNG, JPEG, GIF and WebP ([`crate::vision::image_size`]); the reference opens more.
//!
//! An image with EXIF orientation 5 to 8 is turned before the resize.
//! [`crate::vision::parse_image`] swaps the sides the same way, so [`Patches::grid_thw`] equals the
//! span's grid.
//!
//! # Memory
//!
//! The most heap one picture takes, for the costliest kind of each format, at two square sizes:
//!
//! * 4096x4096, the default output limit of 16777216 pixels: [`resized_rgb`] and then
//!   [`patches_bf16`], as a request runs them. Measured.
//! * 13377x13377, the largest accepted size (179 megapixels), made smaller to that limit:
//!   decoding ([`decode_rgb`]), and the whole. The second stage (the resize, with the decoded
//!   picture) takes 717 MiB and is measured at this size. Decoding is measured at two smaller
//!   sizes and extrapolated by pixels.
//!
//! | Format | Costliest kind | 4096x4096 | 13377x13377 decoding | 13377x13377 whole | What bounds it |
//! |--------|----------------|----------:|---------------------:|------------------:|----------------|
//! | PNG | 16-bit RGBA, turned by EXIF, interlaced or not | 240 MiB | 1879 MiB | 1879 MiB | buffers sized by the header; `png::Limits` |
//! | JPEG | progressive CMYK, turned | 249 MiB | 2649 MiB | 2649 MiB | the pixel limit alone: zune-jpeg takes no memory limit |
//! | GIF | any (measured: interlaced, transparent) | 240 MiB | 683 MiB | 717 MiB | the first frame inside the screen; `gif::MemoryLimit` |
//! | WebP | animated, with alpha or lossless | 240 MiB | 2048 MiB | 2048 MiB | a VP8 frame of another size is refused; `set_memory_limit` |
//! | [`decode_bytes_bound`] | | 852 MiB | | 4372 MiB | |
//!
//! tests/pixels_memory.rs measures these. In every row the pixel limit
//! ([`vision::MAX_SOURCE_PIXELS`]) is checked from the header before anything is decoded. A
//! [`DecodePool`] of two runs two at once, and only as far as their [`decode_bytes_bound`]s fit its
//! byte budget, [`largest_decode_bound`]. The encoded file is held besides.
//!
//! The table's bound is the square's. Long, narrow pictures reach a few percent more. A larger
//! output limit (`--vision-max-image-pixels`) raises the resized image's part, and the budget with it.
//!
//! # Time
//!
//! A damaged or cut file can take long where its header claims a large picture. A 760-byte JPEG that
//! claims 13377x13377 took 1.2 s, and one of 789 bytes 1.0 s (release build at low priority).

use std::borrow::Cow;
use std::io::Cursor;
use std::num::NonZeroU64;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::Semaphore;
use tokio::time::Instant;
use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

use crate::pictures::HostBudget;
#[cfg(not(dgx_muse))]
use crate::vision::MERGE;
use crate::vision::{self, FACTOR, ImageFormat, MediaSpan, PATCH, VisionConfig};

/// Frames a still image is repeated into (`temporal_patch_size`).
const TEMPORAL: usize = 2;
/// f32 values of one patch: 3 channels x 2 frames x [`PATCH`] x [`PATCH`].
pub const PATCH_VALUES: usize = 3 * TEMPORAL * (PATCH * PATCH) as usize;
/// Images decoded at once by a default [`DecodePool`].
pub const DEFAULT_DECODES: usize = 2;
/// Bytes a decoder may use per source pixel: its output (at most 8, 16-bit RGBA) and its own
/// planes (progressive JPEG coefficients of four components take 8).
const DECODE_BYTES_PER_PIXEL: u64 = 16;
/// Bytes a decoder may use whatever the image size (tables, windows, colour profiles).
const DECODER_FIXED_BYTES: u64 = 16 << 20;
/// What a decoder may add to each side: whole JPEG blocks.
const DECODER_PAD: u64 = 32;

/// What the caller knows of an image before its pixels are decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageSpec {
    /// Width and height in the file's header, before any EXIF rotation.
    pub width: u32,
    pub height: u32,
    /// The `smart_resize` bounds of the resized image. A source above `max_pixels` is made
    /// smaller; the source's own limit is [`vision::MAX_SOURCE_PIXELS`].
    pub min_pixels: u64,
    pub max_pixels: u64,
}

impl ImageSpec {
    /// The spec of an accepted image under the server's settings.
    pub fn of(span: &MediaSpan, cfg: &VisionConfig) -> Self {
        Self { width: span.width, height: span.height, min_pixels: vision::min_pixels(), max_pixels: cfg.max_image_pixels }
    }

    /// The resized (height, width) of an image of `height` x `width`.
    fn resized(&self, height: u32, width: u32) -> Result<(u32, u32), String> {
        vision::resized_size(height, width, self.min_pixels, self.max_pixels)
    }

    /// Refuses a size the server must not allocate for, before anything is decoded.
    fn check(&self) -> Result<(), String> {
        let (w, h) = (self.width, self.height);
        if w == 0 || h == 0 {
            return Err(format!("the image has a zero side ({w}x{h})"));
        }
        let pixels = u64::from(w) * u64::from(h);
        if pixels > vision::MAX_SOURCE_PIXELS {
            return Err(format!("the image is {w}x{h} ({pixels} pixels), above the cap of {} pixels", vision::MAX_SOURCE_PIXELS));
        }
        self.resized(h, w).map(drop)
    }
}

/// One image as the vision tower takes it.
#[derive(Debug, Clone)]
pub struct Patches {
    /// `h * w` patches of [`PATCH_VALUES`] values, in 2x2 merge-block order; in a patch the
    /// values run by channel, frame, row, column. For Muse Glimmer the patches go row by row over the
    /// whole picture, and in a patch by frame, channel, row, column.
    pub data: Vec<f32>,
    /// (t, h, w) in patches.
    pub grid_thw: [u32; 3],
}

/// 8-bit RGB pixels, row by row: `height * width * 3` bytes. Public, with the two stages of
/// [`preprocess`], for the test against the reference.
#[doc(hidden)]
#[derive(Debug)]
pub struct Rgb {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

/// Decodes `data` and prepares it for the vision tower. The file must have the size `spec` gives.
///
/// This is CPU work of up to seconds for a large image; servers call it through a [`DecodePool`].
pub fn preprocess(data: &[u8], spec: &ImageSpec) -> Result<Patches, String> {
    patches_from_rgb(decode_rgb(data, spec)?, spec.min_pixels, spec.max_pixels)
}

/// The first half of [`preprocess`]: the image's pixels, turned upright, transparency on white.
#[doc(hidden)]
pub fn decode_rgb(data: &[u8], spec: &ImageSpec) -> Result<Rgb, String> {
    spec.check()?;
    let (format, width, height) = vision::image_size(data)?;
    same_size(format, (width, height), (spec.width, spec.height))?;
    let image = decode(data, format, width, height)?;
    Ok(orient(image, exif_orientation(data)))
}

/// The second half of [`preprocess`]: `smart_resize` within the bounds, the resize and the patches.
#[doc(hidden)]
pub fn patches_from_rgb(image: Rgb, min_pixels: u64, max_pixels: u64) -> Result<Patches, String> {
    let size = image.width.checked_mul(image.height).and_then(|n| n.checked_mul(3));
    let (Ok(width), Ok(height), true) = (u32::try_from(image.width), u32::try_from(image.height), size == Some(image.data.len())) else {
        return Err(format!("{} bytes are not a {}x{} RGB image", image.data.len(), image.width, image.height));
    };
    let (rh, rw) = vision::resized_size(height, width, min_pixels, max_pixels)?;
    Ok(patchify(&resize(image, rw as usize, rh as usize)))
}

/// [`decode_rgb`] and the resize of [`preprocess`], without the patches: the pixels a request takes to the engine, 3
/// bytes each. Both sides of the result are multiples of [`FACTOR`].
pub fn resized_rgb(data: &[u8], spec: &ImageSpec) -> Result<Rgb, String> {
    let image = decode_rgb(data, spec)?;
    let size = |side: usize| u32::try_from(side).map_err(|_| format!("a side of {side} pixels is too long"));
    let (rh, rw) = spec.resized(size(image.height)?, size(image.width)?)?;
    Ok(resize(image, rw as usize, rh as usize))
}

/// The patches of a resized picture as BF16 bits, one u16 per value, in the order of [`Patches::data`]. `rgb` holds
/// `height` rows of `width` RGB pixels; both sides are multiples of [`FACTOR`].
pub fn patches_bf16(rgb: &[u8], width: usize, height: usize) -> Result<Vec<u16>, String> {
    let factor = FACTOR as usize;
    let size = width.checked_mul(height).and_then(|n| n.checked_mul(3));
    if width == 0 || height == 0 || width % factor != 0 || height % factor != 0 || size != Some(rgb.len()) {
        return Err(format!("{} bytes are not a {width}x{height} RGB picture with sides in multiples of {factor}", rgb.len()));
    }
    // A pixel byte has 256 values.
    let table: [u16; 256] = std::array::from_fn(|v| f32_to_bf16(normalised(v as u8)));
    Ok(patch_values(rgb, width, height, |v| table[usize::from(v)]))
}

/// The rule of `dgx_loader::vision::f32_to_bf16` (round to nearest, ties to even), copied: this crate does not depend on
/// the loader, which needs the GPU crates.
fn f32_to_bf16(x: f32) -> u16 {
    let u = x.to_bits();
    if x.is_nan() {
        return ((u >> 16) | 0x40) as u16;
    }
    ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16
}

/// A bound on the bytes [`preprocess`] allocates for an image of `spec` (the encoded bytes,
/// which the caller already holds, are not counted). An error for an image it would refuse. The
/// decoder's share is an allowance per pixel, not a measurement; zune-jpeg takes no memory limit.
pub fn decode_bytes_bound(spec: &ImageSpec) -> Result<u64, String> {
    spec.check()?;
    let (rh, rw) = spec.resized(spec.height, spec.width)?;
    let (w, h, rw, rh) = (u64::from(spec.width), u64::from(spec.height), u64::from(rw), u64::from(rh));
    // The decoded image and its rotated copy.
    let images = w.saturating_mul(h).saturating_mul(6);
    // The rows between the two resize passes, for either orientation.
    let between = rw.saturating_mul(h).max(rh.saturating_mul(w)).saturating_mul(3);
    // The resized image (3 bytes a pixel) and its patches (24 bytes a pixel).
    let out = rw.saturating_mul(rh).saturating_mul(27);
    Ok(decoder_budget(spec.width, spec.height).saturating_add(images).saturating_add(between).saturating_add(out))
}

/// The memory limit handed to a decoder. The sides are padded to whole JPEG blocks.
fn decoder_budget(width: u32, height: u32) -> u64 {
    (u64::from(width) + DECODER_PAD)
        .saturating_mul(u64::from(height) + DECODER_PAD)
        .saturating_mul(DECODE_BYTES_PER_PIXEL)
        .saturating_add(DECODER_FIXED_BYTES)
}

fn budget_bytes(width: u32, height: u32) -> usize {
    usize::try_from(decoder_budget(width, height)).unwrap_or(usize::MAX)
}

// ── decode ───────────────────────────────────────────────────────────────────

/// The pixels of `data` as RGB, transparency on white, not yet rotated. `width` and `height`
/// must already be within the caller's cap: every allocation here is sized by them.
///
/// The decoder crates return errors for bad data. A panic inside one is not caught here; under a
/// [`DecodePool`] it fails that request only (the build unwinds).
fn decode(data: &[u8], format: ImageFormat, width: u32, height: u32) -> Result<Rgb, String> {
    let data = match format {
        ImageFormat::Png => decode_png(data, width, height),
        ImageFormat::Jpeg => decode_jpeg(data, width, height),
        ImageFormat::Gif => decode_gif(data, width, height),
        ImageFormat::Webp => decode_webp(data, width, height),
    }
    // A decoder's own message may hold newlines (zune-jpeg ends some with one).
    .map_err(|e| e.trim_end().replace(['\n', '\r'], " "))?;
    Ok(Rgb { width: width as usize, height: height as usize, data })
}

fn same_size(format: ImageFormat, found: (u32, u32), expected: (u32, u32)) -> Result<(), String> {
    if found == expected {
        return Ok(());
    }
    Err(format!("the {} image declares {}x{} pixels, expected {}x{}", format.name(), found.0, found.1, expected.0, expected.1))
}

/// `a * b / 255`, rounded as Pillow rounds it.
fn mul_div_255(a: u8, b: u8) -> u8 {
    let t = u32::from(a) * u32::from(b) + 128;
    (((t >> 8) + t) >> 8) as u8
}

/// A colour with alpha `a` pasted on white, as Pillow's `paste` with a mask does it.
fn over_white(rgb: [u8; 3], a: u8) -> [u8; 3] {
    rgb.map(|c| {
        let t = u32::from(c) * u32::from(a) + 255 * (255 - u32::from(a)) + 128;
        (((t >> 8) + t) >> 8) as u8
    })
}

/// Pillow opens 16-bit grey as mode `I;16`, and its conversion to RGB clips at 255 instead of
/// scaling.
fn sixteen_bit_grey(sample: u16) -> u8 {
    sample.min(255) as u8
}

fn decode_png(data: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
    let broken = |e: png::DecodingError| format!("the PNG image could not be decoded: {e}");
    let limits = png::Limits { bytes: budget_bytes(width, height) };
    let mut decoder = png::Decoder::new_with_limits(Cursor::new(data), limits);
    decoder.set_transformations(png::Transformations::IDENTITY);
    // No colour profile is applied here and no text is used, so neither is read or kept: they would take memory the
    // picture does not need. (The orientation of an XMP text is read from the file itself.)
    decoder.set_ignore_iccp_chunk(true);
    decoder.set_ignore_text_chunk(true);
    let mut reader = decoder.read_info().map_err(broken)?;
    let info = reader.info();
    same_size(ImageFormat::Png, (info.width, info.height), (width, height))?;
    let color = info.color_type;
    let depth = info.bit_depth as usize;
    let palette: Vec<u8> = info.palette.as_deref().unwrap_or_default().to_vec();
    let trns: Option<Vec<u8>> = info.trns.as_deref().map(<[u8]>::to_vec);
    let channels = match color {
        png::ColorType::Grayscale | png::ColorType::Indexed => 1,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
    };
    let (w, h) = (width as usize, height as usize);
    let row_bytes = (w * channels * depth).div_ceil(8);
    if reader.output_buffer_size() != Some(row_bytes * h) {
        return Err("the PNG image's decoded size does not fit its header".into());
    }
    let mut raw = vec![0u8; row_bytes * h];
    // Undoes the filters and the interlacing; for an animated PNG this is the default image.
    reader.next_frame(&mut raw).map_err(broken)?;

    let sample = |row: &[u8], i: usize| -> u16 {
        match depth {
            16 => u16::from_be_bytes([row[2 * i], row[2 * i + 1]]),
            8 => u16::from(row[i]),
            d => {
                let bit = i * d;
                u16::from((row[bit / 8] >> (8 - d - bit % 8)) & ((1 << d) - 1))
            }
        }
    };
    let high = |row: &[u8], i: usize| -> u8 {
        let s = sample(row, i);
        if depth == 16 { (s >> 8) as u8 } else { s as u8 }
    };
    // The low byte of the `i`th value of a `tRNS` colour key; Pillow compares no more. Below 16
    // bits the decoder has already cut the key down to those bytes.
    let key = |i: usize| trns.as_deref().and_then(|t| t.get(if depth == 16 { 2 * i + 1 } else { i })).copied();

    let mut out = Vec::with_capacity(w * h * 3);
    for row in raw.chunks_exact(row_bytes) {
        for x in 0..w {
            let (rgb, alpha) = match color {
                png::ColorType::Grayscale => {
                    let s = sample(row, x);
                    let v = match depth {
                        1 => (s * 255) as u8,
                        2 => (s * 85) as u8,
                        4 => (s * 17) as u8,
                        16 => sixteen_bit_grey(s),
                        _ => s as u8,
                    };
                    // Pillow compares the key as stored (not scaled with the pixels); for 1-bit
                    // images any key but 0 means white.
                    let clear = key(0).is_some_and(|k| v == if depth == 1 { if k != 0 { 255 } else { 0 } } else { k });
                    ([v; 3], if clear { 0 } else { 255 })
                }
                png::ColorType::Rgb => {
                    let rgb = [high(row, 3 * x), high(row, 3 * x + 1), high(row, 3 * x + 2)];
                    // Also for 16 bits: the key's low byte against the pixel's high byte, as Pillow does.
                    let clear = (0..3).all(|c| key(c) == Some(rgb[c]));
                    (rgb, if clear { 0 } else { 255 })
                }
                png::ColorType::Indexed => {
                    let i = usize::from(sample(row, x));
                    let rgb = palette.get(3 * i..3 * i + 3).map_or([0; 3], |c| [c[0], c[1], c[2]]);
                    (rgb, trns.as_deref().and_then(|t| t.get(i)).copied().unwrap_or(255))
                }
                png::ColorType::GrayscaleAlpha => ([high(row, 2 * x); 3], high(row, 2 * x + 1)),
                png::ColorType::Rgba => ([high(row, 4 * x), high(row, 4 * x + 1), high(row, 4 * x + 2)], high(row, 4 * x + 3)),
            };
            out.extend_from_slice(&over_white(rgb, alpha));
        }
    }
    Ok(out)
}

/// Walks a JPEG's marker segments up to the first scan, handing each `(code, payload)` to `each`.
/// Returns where the scan's data starts, or `None` if the file ends before it.
fn jpeg_segments<'a>(data: &'a [u8], mut each: impl FnMut(u8, &'a [u8])) -> Option<usize> {
    let mut i = 2;
    loop {
        // Bytes that are no marker are skipped, as libjpeg does.
        while *data.get(i)? != 0xFF {
            i += 1;
        }
        while *data.get(i)? == 0xFF {
            i += 1;
        }
        let code = *data.get(i)?;
        i += 1;
        match code {
            0x00 | 0x01 | 0xD0..=0xD8 => continue,
            0xD9 => return None,
            _ => {}
        }
        let len = data.get(i..i + 2).map(|b| usize::from(u16::from_be_bytes([b[0], b[1]])))?;
        if len < 2 {
            return None;
        }
        let payload = data.get(i + 2..i + len)?;
        if code == 0xDA {
            return Some(i + len);
        }
        each(code, payload);
        i += len;
    }
}

/// An end-of-image marker after the first scan's start. Entropy-coded data cannot hold one.
fn jpeg_is_whole(data: &[u8]) -> bool {
    jpeg_segments(data, |_, _| {}).is_some_and(|at| data[at..].windows(2).any(|w| w == [0xFF, 0xD9]))
}

/// libjpeg's YCbCr to RGB conversion (16-bit fixed point).
fn ycbcr_to_rgb(y: u8, cb: u8, cr: u8) -> [u8; 3] {
    const fn fix(x: f64) -> i32 {
        (x * 65536.0 + 0.5) as i32
    }
    const HALF: i32 = 1 << 15;
    let (y, cb, cr) = (i32::from(y), i32::from(cb) - 128, i32::from(cr) - 128);
    let r = y + ((fix(1.402) * cr + HALF) >> 16);
    let g = y + ((HALF - fix(0.34414) * cb - fix(0.71414) * cr) >> 16);
    let b = y + ((fix(1.772) * cb + HALF) >> 16);
    [r, g, b].map(|v| v.clamp(0, 255) as u8)
}

fn decode_jpeg(data: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
    if !jpeg_is_whole(data) {
        return Err("the JPEG image is cut short: it has no scan with an end-of-image marker".into());
    }
    let broken = |e: zune_jpeg::errors::DecodeErrors| format!("the JPEG image could not be decoded: {e:?}");
    // No colour profile and no extended XMP is used here, so none is kept (the crate would hold 16 MiB of each).
    let options = DecoderOptions::default().set_max_width(width as usize).set_max_height(height as usize).jpeg_set_max_metadata_size(0);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(data), options);
    decoder.decode_headers().map_err(broken)?;
    let info = decoder.info().ok_or("the JPEG image has no frame header")?;
    same_size(ImageFormat::Jpeg, (u32::from(info.width), u32::from(info.height)), (width, height))?;
    // Four-channel files are asked for unconverted and converted below, as Pillow would.
    let input = decoder.input_colorspace().ok_or("the JPEG image has no colour space")?;
    let (wanted, channels) = match input {
        ColorSpace::Luma => (ColorSpace::Luma, 1),
        ColorSpace::CMYK => (ColorSpace::CMYK, 4),
        ColorSpace::YCCK => (ColorSpace::YCCK, 4),
        _ => (ColorSpace::RGB, 3),
    };
    decoder.set_options(options.jpeg_set_out_colorspace(wanted));
    let raw = decoder.decode().map_err(broken)?;
    let pixels = width as usize * height as usize;
    if raw.len() != pixels * channels {
        return Err("the JPEG image's decoded size does not fit its header".into());
    }
    Ok(match wanted {
        ColorSpace::Luma => raw.iter().flat_map(|&v| [v; 3]).collect(),
        // Pillow takes every four-channel JPEG as Adobe's inverted CMYK, then converts
        // `R = K' - C * K' / 255`, where K' is the stored K.
        ColorSpace::CMYK => raw.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]].map(|s| p[3].saturating_sub(mul_div_255(255 - s, p[3])))).collect(),
        // libjpeg turns YCCK into CMY as 255 - RGB and Pillow inverts that back.
        ColorSpace::YCCK => raw.chunks_exact(4).flat_map(|p| ycbcr_to_rgb(p[0], p[1], p[2]).map(|c| p[3].saturating_sub(mul_div_255(c, p[3])))).collect(),
        _ => raw,
    })
}

/// image-webp decodes a `VP8 ` frame at the size the frame's own header gives. It compares that
/// size with the canvas or the animation frame only afterwards, so a small file can make it
/// allocate far more than the image's size allows; for an animation frame with alpha it does not
/// compare at all, and panics. This refuses such a mismatch first, as libwebp does.
///
/// `width` x `height` is the image's size; the chunk looked at is the one the decoder reads.
fn check_webp_frame(data: &[u8], width: u32, height: u32) -> Result<(), String> {
    // A file without `VP8X` takes its size from its frame's header.
    if data.get(12..16) != Some(b"VP8X") {
        return Ok(());
    }
    let animated = data.get(20).is_some_and(|flags| flags & 0x02 != 0);
    // The bytes from a chunk header at `at`: its name, its data, and where the next one starts.
    fn chunk(data: &[u8], at: usize) -> Option<(&[u8], &[u8], usize)> {
        let head = data.get(at..at.checked_add(8)?)?;
        let len = u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as usize;
        let body = &data[at + 8..(at + 8).saturating_add(len).min(data.len())];
        Some((&data[at..at + 4], body, (at + 8).saturating_add(len).saturating_add(len & 1)))
    }
    let fits = |frame: &[u8], width: u32, height: u32| {
        // A key frame: the tag's low bit clear, the start code, then 14-bit width and height.
        let ok = frame.get(..10).is_some_and(|h| {
            let side = |at: usize| u32::from(u16::from_le_bytes([h[at], h[at + 1]]) & 0x3FFF);
            h[0] & 1 == 0 && h[3..6] == [0x9D, 0x01, 0x2A] && side(6) == width && side(8) == height
        });
        if ok { Ok(()) } else { Err(format!("the WebP image's VP8 frame does not have its size of {width}x{height}")) }
    };
    let wanted: &[u8] = if animated { b"ANMF" } else { b"VP8 " };
    let mut at = 12;
    let body = loop {
        match chunk(data, at) {
            Some((name, body, _)) if name == wanted => break body,
            Some((.., next)) => at = next,
            // No frame to decode: the decoder says what is missing.
            None => return Ok(()),
        }
    };
    if !animated {
        return fits(body, width, height);
    }
    // An animation frame: position, size less one, duration and flags, then its chunks.
    let side = |at: usize| body.get(at..at + 3).map(|b| u32::from_le_bytes([b[0], b[1], b[2], 0]) + 1);
    let (Some(width), Some(height)) = (side(6), side(9)) else { return Ok(()) };
    match chunk(body, 16) {
        Some((b"VP8 ", frame, _)) => fits(frame, width, height),
        // The decoder takes the chunk after the alpha for the frame, whatever its name.
        Some((b"ALPH", _, next)) => chunk(body, next).map_or(Ok(()), |(_, frame, _)| fits(frame, width, height)),
        _ => Ok(()),
    }
}

fn decode_webp(data: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
    let declared = data.get(4..8).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize);
    if declared.is_none_or(|n| n.saturating_add(8) > data.len()) {
        return Err("the WebP image is cut short".into());
    }
    let broken = |e: image_webp::DecodingError| format!("the WebP image could not be decoded: {e}");
    let mut decoder = image_webp::WebPDecoder::new(Cursor::new(data)).map_err(broken)?;
    decoder.set_memory_limit(budget_bytes(width, height));
    same_size(ImageFormat::Webp, decoder.dimensions(), (width, height))?;
    check_webp_frame(data, width, height)?;
    // libwebp starts an animation's canvas transparent, whatever background the file names.
    if decoder.is_animated() {
        decoder.set_background_color([0; 4]).map_err(broken)?;
    }
    let alpha = decoder.has_alpha();
    let channels = if alpha { 4 } else { 3 };
    let size = width as usize * height as usize * channels;
    if decoder.output_buffer_size() != Some(size) {
        return Err("the WebP image's decoded size does not fit its header".into());
    }
    let mut raw = vec![0u8; size];
    decoder.read_image(&mut raw).map_err(broken)?;
    if !alpha {
        return Ok(raw);
    }
    Ok(raw.chunks_exact(4).flat_map(|p| over_white([p[0], p[1], p[2]], p[3])).collect())
}

fn decode_gif(data: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
    let broken = |e: gif::DecodingError| format!("the GIF image could not be decoded: {e}");
    let mut options = gif::DecodeOptions::new();
    options.set_color_output(gif::ColorOutput::Indexed);
    let limit = NonZeroU64::new(decoder_budget(width, height)).unwrap_or(NonZeroU64::MIN);
    options.set_memory_limit(gif::MemoryLimit::Bytes(limit));
    let mut decoder = options.read_info(data).map_err(broken)?;
    same_size(ImageFormat::Gif, (u32::from(decoder.width()), u32::from(decoder.height())), (width, height))?;
    let global = decoder.global_palette().map(<[u8]>::to_vec);
    // `read_into_buffer` undoes interlacing. The crate refuses a frame with no palette at all,
    // which Pillow reads as grey.
    let frame = decoder.next_frame_info().map_err(broken)?.ok_or("the GIF image has no frame")?;
    let (left, top) = (usize::from(frame.left), usize::from(frame.top));
    let (fw, fh) = (usize::from(frame.width), usize::from(frame.height));
    let transparent = frame.transparent;
    let local = frame.palette.clone();
    let (w, h) = (width as usize, height as usize);
    if left + fw > w || top + fh > h {
        return Err(format!("the GIF image's first frame ({fw}x{fh} at {left},{top}) reaches outside its {w}x{h} screen"));
    }
    let mut indices = vec![0u8; fw * fh];
    decoder.read_into_buffer(&mut indices).map_err(broken)?;

    let palette = local.or(global).unwrap_or_default();
    // Pillow reads a grey-ramp palette as a grey image, where the index is the value.
    let grey = palette.chunks_exact(3).enumerate().all(|(i, c)| c == [i as u8; 3]);
    let color = |i: u8| -> [u8; 3] {
        if Some(i) == transparent {
            [255; 3]
        } else if grey {
            [i; 3]
        } else {
            let at = 3 * usize::from(i);
            palette.get(at..at + 3).map_or([0; 3], |c| [c[0], c[1], c[2]])
        }
    };
    // Around the frame Pillow leaves the transparent index, or else index 0 (not the background).
    let mut out = color(transparent.unwrap_or(0)).repeat(w * h);
    for (y, row) in indices.chunks_exact(fw.max(1)).enumerate() {
        for (x, &i) in row.iter().enumerate() {
            out[((top + y) * w + left + x) * 3..][..3].copy_from_slice(&color(i));
        }
    }
    Ok(out)
}

// ── orientation ──────────────────────────────────────────────────────────────

/// EXIF segments of a split block are joined up to this. The orientation is in the block's first directory.
const MAX_JOINED_EXIF: usize = 1 << 20;

/// The orientation (1 to 8) Pillow's `exif_transpose` would apply: the EXIF tag, or the XMP one
/// when EXIF has none. 1 for no orientation and for broken metadata.
pub fn exif_orientation(data: &[u8]) -> u8 {
    // Borrowed from the file, so that a large block takes no memory.
    let mut exif: Option<Cow<[u8]>> = None;
    let mut xmp: Option<&[u8]> = None;
    if data.starts_with(&[0xFF, 0xD8]) {
        jpeg_segments(data, |code, body| {
            if code != 0xE1 {
                return;
            }
            if let Some(rest) = body.strip_prefix(b"Exif\0\0") {
                // Pillow joins the segments of a split EXIF block.
                match &mut exif {
                    None => exif = Some(Cow::Borrowed(rest)),
                    Some(block) if block.len() < MAX_JOINED_EXIF => block.to_mut().extend_from_slice(rest),
                    Some(_) => {}
                }
            } else if let Some(rest) = body.strip_prefix(b"http://ns.adobe.com/xap/1.0/\0") {
                xmp = Some(rest);
            }
        });
    } else if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        let mut at = 8;
        while let Some(head) = data.get(at..at + 8) {
            let len = u32::from_be_bytes([head[0], head[1], head[2], head[3]]) as usize;
            let Some(body) = data.get(at + 8..(at + 8).saturating_add(len)) else { break };
            match &head[4..8] {
                b"eXIf" => exif = Some(Cow::Borrowed(body)),
                b"iTXt" => {
                    // keyword, 0, compression flag and method, language, 0, translated, 0, text
                    if let Some([0, _, rest @ ..]) = body.strip_prefix(b"XML:com.adobe.xmp\0") {
                        xmp = rest.splitn(3, |&b| b == 0).nth(2).or(xmp);
                    }
                }
                b"IEND" => break,
                _ => {}
            }
            at += 12 + len;
        }
    } else if data.starts_with(b"RIFF") {
        let mut at = 12;
        while let Some(head) = data.get(at..at + 8) {
            let len = u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as usize;
            let Some(body) = data.get(at + 8..(at + 8).saturating_add(len)) else { break };
            match &head[..4] {
                b"EXIF" => exif = Some(Cow::Borrowed(body)),
                b"XMP " => xmp = Some(body),
                _ => {}
            }
            at += 8 + len + (len & 1);
        }
    }
    let tag = exif.as_deref().and_then(|e| tiff_orientation(e.strip_prefix(b"Exif\0\0").unwrap_or(e)));
    match tag.or_else(|| xmp.and_then(xmp_orientation)) {
        Some(v @ 1..=8) => v as u8,
        _ => 1,
    }
}

/// The orientation tag of a TIFF block's first directory. `None` when it has none (XMP is then
/// consulted); a block with no TIFF header at all counts as upright.
fn tiff_orientation(t: &[u8]) -> Option<u32> {
    let little = match t.get(..4) {
        Some(b"II*\0") => true,
        Some(b"MM\0*") => false,
        _ => return Some(1),
    };
    let u16_at = |at: usize| -> Option<u32> {
        let b = t.get(at..at.checked_add(2)?)?;
        let b = [b[0], b[1]];
        Some(u32::from(if little { u16::from_le_bytes(b) } else { u16::from_be_bytes(b) }))
    };
    let u32_at = |at: usize| -> Option<u32> {
        let b = t.get(at..at.checked_add(4)?)?;
        let b = [b[0], b[1], b[2], b[3]];
        Some(if little { u32::from_le_bytes(b) } else { u32::from_be_bytes(b) })
    };
    let directory = u32_at(4)? as usize;
    let mut found = None;
    for entry in 0..u16_at(directory)? as usize {
        let at = directory.checked_add(2 + 12 * entry)?;
        if t.get(at..at.checked_add(12)?).is_none() {
            break;
        }
        if u16_at(at)? != 0x0112 {
            continue;
        }
        // One SHORT or LONG (signed or not); anything else turns nothing.
        found = Some(match (u16_at(at + 2)?, u32_at(at + 4)?) {
            (3 | 8, 1) => u16_at(at + 8)?,
            (4 | 9, 1) => u32_at(at + 8)?,
            _ => 1,
        });
    }
    found
}

/// The digit of the first `tiff:Orientation="N"` or `<tiff:Orientation>N`.
fn xmp_orientation(xmp: &[u8]) -> Option<u32> {
    const NAME: &[u8] = b"tiff:Orientation";
    (0..xmp.len()).find_map(|i| {
        let rest = xmp[i..].strip_prefix(NAME)?;
        let value = rest.strip_prefix(b"=\"").or_else(|| rest.strip_prefix(b">"))?;
        char::from(*value.first()?).to_digit(10)
    })
}

/// Turns the pixels upright, as Pillow's `exif_transpose` does.
fn orient(image: Rgb, orientation: u8) -> Rgb {
    if !(2..=8).contains(&orientation) {
        return image;
    }
    let (w, h) = (image.width, image.height);
    let (width, height) = if orientation >= 5 { (h, w) } else { (w, h) };
    let mut data = vec![0u8; image.data.len()];
    for y in 0..height {
        for x in 0..width {
            let (sx, sy) = match orientation {
                2 => (w - 1 - x, y),
                3 => (w - 1 - x, h - 1 - y),
                4 => (x, h - 1 - y),
                5 => (y, x),
                6 => (y, h - 1 - x),
                7 => (w - 1 - y, h - 1 - x),
                _ => (w - 1 - y, x),
            };
            data[(y * width + x) * 3..][..3].copy_from_slice(&image.data[(sy * w + sx) * 3..][..3]);
        }
    }
    Rgb { width, height, data }
}

// ── resize ───────────────────────────────────────────────────────────────────

/// The fixed-point weights of one resize pass: for each output position, a run of source
/// positions and their weights.
struct Weights {
    first: Vec<usize>,
    count: Vec<usize>,
    /// Slots per output position in `weights`.
    stride: usize,
    weights: Vec<i16>,
    /// The weights are scaled by `2^precision`.
    precision: u32,
}

/// The cubic convolution kernel with a = -0.5, the one PyTorch uses when antialiasing.
fn cubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// The Lanczos kernel with three lobes.
fn lanczos(x: f64) -> f64 {
    let sinc = |x: f64| if x == 0.0 { 1.0 } else { (x * std::f64::consts::PI).sin() / (x * std::f64::consts::PI) };
    if x.abs() < 3.0 { sinc(x) * sinc(x / 3.0) } else { 0.0 }
}

/// How a picture is resized: a kernel, and how many pixels it reaches to each side.
#[derive(Clone, Copy)]
struct Filter {
    kernel: fn(f64) -> f64,
    reach: f64,
}

#[cfg_attr(dgx_muse, allow(dead_code))]
const BICUBIC: Filter = Filter { kernel: cubic, reach: 2.0 };
#[cfg_attr(not(dgx_muse), allow(dead_code))]
const LANCZOS: Filter = Filter { kernel: lanczos, reach: 3.0 };
/// The filter of the model's own preprocessor. Muse Glimmer's settings name Lanczos. The reference takes bicubic in its
/// place where its library is too old for Lanczos on tensors.
const FILTER: Filter = if cfg!(dgx_muse) { LANCZOS } else { BICUBIC };

impl Weights {
    /// PyTorch's `_upsample_bicubic2d_aa` for uint8, one axis of `input` to `output` pixels
    /// (`align_corners` off): the kernel is stretched by the scale when shrinking, the weights
    /// of each output pixel are normalised to 1 in f64, then turned into i16 with the most
    /// fraction bits (below 22) at which the largest weight of the axis still fits.
    fn new(input: usize, output: usize, filter: Filter) -> Self {
        let scale = input as f64 / output as f64;
        let stretch = scale.max(1.0);
        let support = filter.reach * stretch;
        let stride = support.ceil() as usize * 2 + 1;
        let (mut first, mut count) = (Vec::with_capacity(output), Vec::with_capacity(output));
        let mut exact = vec![0.0f64; output * stride];
        for (i, slot) in exact.chunks_exact_mut(stride).enumerate() {
            let center = scale * (i as f64 + 0.5);
            let from = ((center - support + 0.5) as i64).max(0) as usize;
            let to = ((center + support + 0.5) as i64).min(input as i64) as usize;
            let run = &mut slot[..to - from];
            for (j, w) in run.iter_mut().enumerate() {
                *w = (filter.kernel)(((from + j) as f64 - center + 0.5) / stretch);
            }
            let total: f64 = run.iter().sum();
            if total != 0.0 {
                run.iter_mut().for_each(|w| *w /= total);
            }
            first.push(from);
            count.push(to - from);
        }
        let largest = exact.iter().copied().fold(0.0f64, f64::max);
        let mut precision = 0;
        while precision < 22 && ((0.5 + largest * f64::from(1u32 << (precision + 1))) as i64) < 1 << 15 {
            precision += 1;
        }
        let one = f64::from(1u32 << precision);
        let weights = exact.iter().map(|&w| (w * one + if w < 0.0 { -0.5 } else { 0.5 }) as i16).collect();
        Self { first, count, stride, weights, precision }
    }

    /// The first source position of output `i` and the weights from there.
    fn of(&self, i: usize) -> (usize, &[i16]) {
        (self.first[i], &self.weights[i * self.stride..][..self.count[i]])
    }

    /// The accumulator's start: one half, to round.
    fn half(&self) -> i32 {
        1 << (self.precision - 1)
    }

    fn level(&self, acc: i32) -> u8 {
        (acc >> self.precision).clamp(0, 255) as u8
    }
}

fn resize_horizontal(image: &Rgb, width: usize, filter: Filter) -> Rgb {
    let axis = Weights::new(image.width, width, filter);
    let mut data = vec![0u8; width * image.height * 3];
    for (source, out) in image.data.chunks_exact(image.width * 3).zip(data.chunks_exact_mut(width * 3)) {
        for (x, pixel) in out.chunks_exact_mut(3).enumerate() {
            let (first, weights) = axis.of(x);
            let mut acc = [axis.half(); 3];
            for (&w, s) in weights.iter().zip(source[first * 3..].chunks_exact(3)) {
                for (a, &v) in acc.iter_mut().zip(s) {
                    *a += i32::from(w) * i32::from(v);
                }
            }
            for (o, a) in pixel.iter_mut().zip(acc) {
                *o = axis.level(a);
            }
        }
    }
    Rgb { width, height: image.height, data }
}

fn resize_vertical(image: &Rgb, height: usize, filter: Filter) -> Rgb {
    let axis = Weights::new(image.height, height, filter);
    let row = image.width * 3;
    let mut data = vec![0u8; row * height];
    let mut acc = vec![0i32; row];
    for (y, out) in data.chunks_exact_mut(row).enumerate() {
        let (first, weights) = axis.of(y);
        acc.fill(axis.half());
        for (k, &w) in weights.iter().enumerate() {
            for (a, &s) in acc.iter_mut().zip(&image.data[(first + k) * row..][..row]) {
                *a += i32::from(w) * i32::from(s);
            }
        }
        for (o, &a) in out.iter_mut().zip(&acc) {
            *o = axis.level(a);
        }
    }
    Rgb { width: image.width, height, data }
}

/// Horizontal pass first, each pass rounded and clamped to uint8; a side that keeps its length
/// has no pass.
fn resize_with(image: Rgb, width: usize, height: usize, filter: Filter) -> Rgb {
    let image = if width == image.width { image } else { resize_horizontal(&image, width, filter) };
    if height == image.height { image } else { resize_vertical(&image, height, filter) }
}

/// [`resize_with`] and the model's own [`FILTER`].
fn resize(image: Rgb, width: usize, height: usize) -> Rgb {
    resize_with(image, width, height, FILTER)
}

// ── patches ──────────────────────────────────────────────────────────────────

/// Normalised patches of an image whose sides are multiples of [`FACTOR`], in the order of [`Patches::data`].
fn patchify(image: &Rgb) -> Patches {
    let data = patch_values(&image.data, image.width, image.height, normalised);
    let patches = |side: usize| (side / PATCH as usize) as u32;
    Patches { data, grid_thw: [1, patches(image.height), patches(image.width)] }
}

fn normalised(v: u8) -> f32 {
    (f32::from(v) - 127.5) / 127.5
}

/// `value` of every pixel byte of the `width` x `height` RGB picture `rgb`, in Muse Glimmer's order: the patches row by
/// row over the whole picture, each by frame, channel, row, column. Both frames hold the same picture.
#[cfg(dgx_muse)]
fn patch_values<T>(rgb: &[u8], width: usize, height: usize, value: impl Fn(u8) -> T) -> Vec<T> {
    let patch = PATCH as usize;
    let mut data = Vec::with_capacity(rgb.len() * TEMPORAL);
    for top in (0..height).step_by(patch) {
        for left in (0..width).step_by(patch) {
            for _ in 0..TEMPORAL {
                for c in 0..3 {
                    for y in top..top + patch {
                        let line = &rgb[(y * width + left) * 3..][..patch * 3];
                        data.extend(line.chunks_exact(3).map(|p| value(p[c])));
                    }
                }
            }
        }
    }
    data
}

/// `value` of every pixel byte of the `width` x `height` RGB picture `rgb`: merge blocks row by row, the 2x2 patches of
/// a block row by row, each patch by channel, frame, row, column.
#[cfg(not(dgx_muse))]
fn patch_values<T>(rgb: &[u8], width: usize, height: usize, value: impl Fn(u8) -> T) -> Vec<T> {
    let (patch, merge) = (PATCH as usize, MERGE as usize);
    let (grid_w, grid_h) = (width / patch, height / patch);
    let mut data = Vec::with_capacity(grid_h * grid_w * PATCH_VALUES);
    for block in 0..(grid_h / merge) * (grid_w / merge) {
        let (block_row, block_col) = (block / (grid_w / merge), block % (grid_w / merge));
        for inner in 0..merge * merge {
            let top = (block_row * merge + inner / merge) * patch;
            let left = (block_col * merge + inner % merge) * patch;
            for c in 0..3 {
                for _ in 0..TEMPORAL {
                    for y in top..top + patch {
                        let line = &rgb[(y * width + left) * 3..][..patch * 3];
                        data.extend(line.chunks_exact(3).map(|p| value(p[c])));
                    }
                }
            }
        }
    }
    data
}

// ── the pool ─────────────────────────────────────────────────────────────────

/// Runs [`preprocess`] or [`resized_rgb`], a fixed number of images at once, each on a thread of its own. Not on tokio's
/// blocking threads: a caller may itself wait on one, and enough such callers would leave none for their own images.
///
/// It also has a budget of host memory, the [`largest_decode_bound`] of the accepted pictures. A decode takes the
/// [`decode_bytes_bound`] of its picture before it starts, and its thread gives it back when it ends. So one of the
/// largest pictures is decoded alone, and small ones run at once, as far as the slots go. The wait for bytes is first come,
/// first served: a large picture that waits holds back those that come after it.
#[derive(Clone)]
pub struct DecodePool {
    slots: Arc<Semaphore>,
    bytes: HostBudget,
    watch: Option<Watch>,
}

/// See [`DecodePool::watched`].
type Watch = Arc<dyn Fn(&[u8]) + Send + Sync>;

/// Why a job of the pool did not give a result.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Stop {
    /// No bytes or no slot within the time the caller gave.
    NoRoom,
    /// This server's failure: no thread, or a panic in the decode.
    Failed(String),
}

impl Stop {
    fn text(self) -> String {
        match self {
            Stop::NoRoom => "image decoding failed: no room in time".into(),
            Stop::Failed(e) => e,
        }
    }
}

/// The wait of a caller that has no time limit.
fn forever() -> Duration {
    Duration::from_secs(u64::MAX)
}

/// A ceiling on [`decode_bytes_bound`] over every picture of every shape that is accepted between these two output
/// limits: the [`DecodePool`]'s byte budget, and what the check at the server's start counts for decoding. It is within
/// a few percent of the largest bound.
///
/// It takes each term of the bound at its largest. With `A` = [`vision::MAX_SOURCE_PIXELS`] and `L` the longest side
/// that `A` pixels and the aspect limit allow: a source has at most `A` pixels and sides that sum to `L + A / L`; the
/// rows between the resize passes are at most `sqrt(out A) + 32 L` pixels; and `out`, the resized pixels, is at most
/// the output limit or, where that is higher, the source rounded to blocks.
pub fn largest_decode_bound(min_pixels: u64, max_pixels: u64) -> u64 {
    let max_pixels = vision::largest_output(max_pixels);
    let area = vision::MAX_SOURCE_PIXELS;
    let ratio = vision::longest_ratio(max_pixels);
    let long = ((area as f64 * ratio).sqrt().ceil() as u64).min(area);
    let sides = long + area.div_ceil(long);
    let block = u64::from(FACTOR);
    // Sides rounded to the nearest block are at most half a block longer.
    let rounded = area + block / 2 * sides + block * block / 4;
    let shrunk = max_pixels.min(rounded);
    // A side that would be shorter than one block stays one block.
    let narrow = block.saturating_mul(((shrunk as f64 * ratio).sqrt().ceil() as u64).max(block));
    // A source below the smallest resized image: both sides grow, each rounded up to a block.
    let smallest = min_pixels as f64;
    let grown = (smallest + block as f64 * smallest.sqrt() * (ratio.sqrt() + 1.0 / ratio.sqrt())).ceil() as u64;
    let grown = grown.saturating_add(block * block);
    let out = shrunk.max(narrow).max(grown);
    let between = ((shrunk.max(min_pixels) as f64 * area as f64).sqrt().ceil() as u64).saturating_add(block.saturating_mul(long));
    let source = area.saturating_add(DECODER_PAD * sides).saturating_add(DECODER_PAD * DECODER_PAD);
    let decoder = source.saturating_mul(DECODE_BYTES_PER_PIXEL).saturating_add(DECODER_FIXED_BYTES);
    decoder.saturating_add(area * 6).saturating_add(between.saturating_mul(3)).saturating_add(out.saturating_mul(27))
}

impl Default for DecodePool {
    fn default() -> Self {
        Self::new(DEFAULT_DECODES)
    }
}

impl DecodePool {
    /// A pool that decodes at most `at_once` images at a time (at least one).
    pub fn new(at_once: usize) -> Self {
        let slots = Arc::new(Semaphore::new(at_once.clamp(1, Semaphore::MAX_PERMITS)));
        let bytes = HostBudget::new(largest_decode_bound(vision::min_pixels(), vision::DEFAULT_MAX_IMAGE_PIXELS));
        Self { slots, bytes, watch: None }
    }

    /// For tests: the size of the byte budget.
    #[doc(hidden)]
    pub fn total_bytes(&self) -> u64 {
        self.bytes.total_bytes()
    }

    /// The same pool for a server whose pictures are made smaller only above `max_pixels`, not above
    /// [`vision::DEFAULT_MAX_IMAGE_PIXELS`]: its byte budget is the [`largest_decode_bound`] at that limit.
    pub fn for_output_limit(mut self, max_pixels: u64) -> Self {
        self.bytes = HostBudget::new(largest_decode_bound(vision::min_pixels(), max_pixels));
        self
    }

    /// For tests: the same pool with a byte budget of `bytes`.
    #[doc(hidden)]
    pub fn budget(mut self, bytes: u64) -> Self {
        self.bytes = HostBudget::new(bytes);
        self
    }

    /// For tests: `watch` sees each picture [`DecodePool::resize`] is about to decode, on the decoding thread. One that
    /// waits or panics stands for a decoder that does.
    #[doc(hidden)]
    pub fn watched(at_once: usize, watch: impl Fn(&[u8]) + Send + Sync + 'static) -> Self {
        Self { watch: Some(Arc::new(watch)), ..Self::new(at_once) }
    }

    /// [`preprocess`] in this pool. Dropping the future while it waits gives up its turn; dropping
    /// it while it decodes leaves the decode to finish, and its slot and bytes are free when it has.
    pub async fn decode(&self, data: Arc<[u8]>, spec: ImageSpec) -> Result<Patches, String> {
        let bytes = decode_bytes_bound(&spec)?;
        self.run_within(bytes, &mut forever(), move || preprocess(&data, &spec)).await.map_err(Stop::text)?
    }

    /// [`resized_rgb`] in this pool, by the rules of [`DecodePool::decode`].
    pub async fn resize(&self, data: Arc<[u8]>, spec: ImageSpec) -> Result<Rgb, String> {
        self.try_resize(data, spec, &mut forever()).await.map_err(Stop::text)?
    }

    /// [`DecodePool::resize`] that waits for its turn at most `left`, and takes the time it waited from `left`. It keeps
    /// the two kinds of error apart: the outer one is this server's, the inner one the picture's.
    pub(crate) async fn try_resize(&self, data: Arc<[u8]>, spec: ImageSpec, left: &mut Duration) -> Result<Result<Rgb, String>, Stop> {
        let bytes = match decode_bytes_bound(&spec) {
            Ok(bytes) => bytes,
            Err(e) => return Ok(Err(e)),
        };
        let watch = self.watch.clone();
        self.run_within(bytes, left, move || {
            if let Some(watch) = &watch {
                watch(&data);
            }
            resized_rgb(&data, &spec)
        })
        .await
    }

    /// Runs `job` on a thread of its own once it has `bytes` of the budget and then a slot.
    ///
    /// Nothing here waits in a circle. Slots are held only by decode threads, and bytes by decode threads and by callers
    /// that have them and wait for a slot. A decode thread waits for nothing, so it ends and gives both back.
    async fn run_within<T: Send + 'static>(
        &self,
        bytes: u64,
        left: &mut Duration,
        job: impl FnOnce() -> T + Send + 'static,
    ) -> Result<T, Stop> {
        let from = Instant::now();
        let turn = tokio::time::timeout(*left, async {
            let room = self.bytes.take(bytes, Duration::MAX).await?;
            let slot = self.slots.clone().acquire_owned().await.ok()?;
            Some((room, slot))
        })
        .await;
        *left = left.saturating_sub(from.elapsed());
        let (room, slot) = turn.ok().flatten().ok_or(Stop::NoRoom)?;
        let (done, result) = tokio::sync::oneshot::channel();
        let work = move || {
            let out = std::panic::catch_unwind(AssertUnwindSafe(job));
            // Held by the job, not by the caller: they bound the work that is really running.
            drop((room, slot));
            let _ = done.send(out);
        };
        std::thread::Builder::new()
            .name("dgx-decode".into())
            .spawn(work)
            .map_err(|e| Stop::Failed(format!("image decoding failed: no thread: {e}")))?;
        match result.await {
            Ok(Ok(out)) => Ok(out),
            // The panic's own message is on stderr.
            Ok(Err(_)) | Err(_) => Err(Stop::Failed("image decoding failed: the decoder stopped".into())),
        }
    }

    /// [`DecodePool::run_within`] for a job that is no picture.
    #[cfg(test)]
    async fn run<T: Send + 'static>(&self, job: impl FnOnce() -> T + Send + 'static) -> Result<T, String> {
        self.run_within(1, &mut forever(), job).await.map_err(Stop::text)
    }
}

impl std::fmt::Debug for DecodePool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DecodePool").field("free", &self.slots.available_permits()).finish()
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::vision::testing as headers;

    // ── hand-written encoders ──

    fn crc32(data: &[u8]) -> u32 {
        !data.iter().fold(!0u32, |mut c, &b| {
            c ^= u32::from(b);
            for _ in 0..8 {
                c = (c >> 1) ^ (0xEDB8_8320 & (c & 1).wrapping_neg());
            }
            c
        })
    }

    /// A zlib stream of one stored (uncompressed) deflate block.
    fn zlib_stored(data: &[u8]) -> Vec<u8> {
        let len = u16::try_from(data.len()).unwrap();
        let mut z = vec![0x78, 0x01, 0x01];
        z.extend_from_slice(&len.to_le_bytes());
        z.extend_from_slice(&(!len).to_le_bytes());
        z.extend_from_slice(data);
        let (a, b) = data.iter().fold((1u32, 0u32), |(a, b), &x| {
            let a = (a + u32::from(x)) % 65521;
            (a, (b + a) % 65521)
        });
        z.extend_from_slice(&(b << 16 | a).to_be_bytes());
        z
    }

    fn png_chunk(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut named = kind.to_vec();
        named.extend_from_slice(body);
        let mut c = (body.len() as u32).to_be_bytes().to_vec();
        c.extend_from_slice(&named);
        c.extend_from_slice(&crc32(&named).to_be_bytes());
        c
    }

    /// A PNG of `rows` (packed samples, no filter bytes) with `extra` chunks before the data.
    fn png(width: u32, height: u32, depth: u8, color: u8, rows: &[u8], extra: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let mut header = width.to_be_bytes().to_vec();
        header.extend_from_slice(&height.to_be_bytes());
        header.extend_from_slice(&[depth, color, 0, 0, 0]);
        let mut filtered = Vec::new();
        for row in rows.chunks_exact(rows.len() / height as usize) {
            filtered.push(0);
            filtered.extend_from_slice(row);
        }
        let mut b = b"\x89PNG\r\n\x1a\n".to_vec();
        b.extend(png_chunk(b"IHDR", &header));
        for (kind, body) in extra {
            b.extend(png_chunk(kind, body));
        }
        b.extend(png_chunk(b"IDAT", &zlib_stored(&filtered)));
        b.extend(png_chunk(b"IEND", &[]));
        b
    }

    /// A GIF frame: its place on the screen, its palette indices and its transparent index.
    struct Frame<'a> {
        left: u16,
        top: u16,
        width: u16,
        height: u16,
        indices: &'a [u8],
        transparent: Option<u8>,
    }

    /// A GIF89a with a global palette of four colours. The LZW data clears the table before every
    /// two literals, so every code is 3 bits.
    fn gif(width: u16, height: u16, palette: [[u8; 3]; 4], frames: &[Frame]) -> Vec<u8> {
        let mut b = b"GIF89a".to_vec();
        b.extend_from_slice(&width.to_le_bytes());
        b.extend_from_slice(&height.to_le_bytes());
        b.extend_from_slice(&[0x81, 0, 0]);
        b.extend(palette.iter().flatten());
        for f in frames {
            if let Some(t) = f.transparent {
                b.extend_from_slice(&[0x21, 0xF9, 4, 1, 0, 0, t, 0]);
            }
            b.push(0x2C);
            for v in [f.left, f.top, f.width, f.height] {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b.extend_from_slice(&[0, 2]);
            let mut codes = Vec::new();
            for pair in f.indices.chunks(2) {
                codes.push(4);
                codes.extend_from_slice(pair);
            }
            codes.push(5);
            let mut data = Bits::default();
            codes.iter().for_each(|&c| data.put(u32::from(c), 3));
            let data = data.finish();
            b.push(data.len() as u8);
            b.extend(data);
            b.push(0);
        }
        b.push(0x3B);
        b
    }

    /// Bits packed least significant first (GIF and VP8L).
    #[derive(Default)]
    struct Bits {
        bytes: Vec<u8>,
        used: u32,
    }

    impl Bits {
        fn put(&mut self, value: u32, bits: u32) {
            for i in 0..bits {
                if self.used % 8 == 0 {
                    self.bytes.push(0);
                }
                *self.bytes.last_mut().unwrap() |= ((value >> i & 1) as u8) << (self.used % 8);
                self.used += 1;
            }
        }

        fn finish(self) -> Vec<u8> {
            self.bytes
        }
    }

    fn riff_chunk(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut c = kind.to_vec();
        c.extend_from_slice(&(body.len() as u32).to_le_bytes());
        c.extend_from_slice(body);
        c.resize(c.len() + (body.len() & 1), 0);
        c
    }

    fn riff(chunks: &[Vec<u8>]) -> Vec<u8> {
        let body = chunks.concat();
        let mut b = b"RIFF".to_vec();
        b.extend_from_slice(&(4 + body.len() as u32).to_le_bytes());
        b.extend_from_slice(b"WEBP");
        b.extend(body);
        b
    }

    /// A `VP8L` chunk for RGBA pixels with at most two values per channel: no transforms, no
    /// colour cache, and "simple" prefix codes, so a pixel costs one bit per two-valued channel.
    fn vp8l(width: u32, height: u32, pixels: &[[u8; 4]]) -> Vec<u8> {
        let mut b = Bits::default();
        b.put(0x2F, 8);
        b.put(width - 1, 14);
        b.put(height - 1, 14);
        b.put(u32::from(pixels.iter().any(|p| p[3] != 255)), 1);
        // Version, then no transform, no colour cache, one group of prefix codes.
        b.put(0, 3 + 3);
        let order = [1, 0, 2, 3];
        let values = order.map(|c| {
            let mut v: Vec<u8> = pixels.iter().map(|p| p[c]).collect();
            v.sort_unstable();
            v.dedup();
            assert!(v.len() <= 2);
            v
        });
        for v in &values {
            b.put(1, 1);
            b.put(v.len() as u32 - 1, 1);
            b.put(1, 1);
            v.iter().for_each(|&s| b.put(u32::from(s), 8));
        }
        // The distance code: simple, one symbol, the 1-bit symbol 0.
        b.put(1, 4);
        for p in pixels {
            for (&c, v) in order.iter().zip(&values) {
                if v.len() == 2 {
                    b.put(u32::from(p[c] == v[1]), 1);
                }
            }
        }
        riff_chunk(b"VP8L", &b.finish())
    }

    fn segment(b: &mut Vec<u8>, code: u8, body: &[u8]) {
        b.extend_from_slice(&[0xFF, code]);
        b.extend_from_slice(&(body.len() as u16 + 2).to_be_bytes());
        b.extend_from_slice(body);
    }

    /// A JPEG whose 8x8 blocks are each one value per component: every quantiser is 8, so a
    /// block's DC coefficient is its value - 128, and all other coefficients are zero. One scan,
    /// no subsampling; `progressive` writes it as a progressive DC scan. `adobe` is the colour
    /// transform of an Adobe marker. `blocks` are in raster order.
    fn jpeg<const N: usize>(width: u16, height: u16, adobe: Option<u8>, progressive: bool, blocks: &[[u8; N]]) -> Vec<u8> {
        let mut b = vec![0xFF, 0xD8];
        if let Some(transform) = adobe {
            segment(&mut b, 0xEE, &[b'A', b'd', b'o', b'b', b'e', 0, 100, 0, 0, 0, 0, transform]);
        }
        let mut quant = vec![8u8; 65];
        quant[0] = 0;
        segment(&mut b, 0xDB, &quant);
        let mut frame = vec![8];
        frame.extend_from_slice(&height.to_be_bytes());
        frame.extend_from_slice(&width.to_be_bytes());
        frame.push(N as u8);
        (1..=N as u8).for_each(|id| frame.extend_from_slice(&[id, 0x11, 0]));
        segment(&mut b, if progressive { 0xC2 } else { 0xC0 }, &frame);
        // DC: twelve 4-bit codes, category n is code n. AC: one 1-bit code, end of block.
        let mut dc = vec![0u8; 17];
        dc[4] = 12;
        dc.extend(0..12u8);
        segment(&mut b, 0xC4, &dc);
        let mut ac = vec![0u8; 18];
        ac[0] = 0x10;
        ac[1] = 1;
        segment(&mut b, 0xC4, &ac);
        let mut scan = vec![N as u8];
        (1..=N as u8).for_each(|id| scan.extend_from_slice(&[id, 0]));
        scan.extend_from_slice(&[0, if progressive { 0 } else { 63 }, 0]);
        segment(&mut b, 0xDA, &scan);

        let mut bits: Vec<bool> = Vec::new();
        let mut put = |value: u32, n: u32| (0..n).rev().for_each(|i| bits.push(value >> i & 1 == 1));
        let mut last = [0i32; N];
        for block in blocks {
            for c in 0..N {
                let value = i32::from(block[c]) - 128;
                let diff = value - last[c];
                last[c] = value;
                let category = 32 - diff.unsigned_abs().leading_zeros();
                put(category, 4);
                put(if diff >= 0 { diff } else { diff + (1 << category) - 1 } as u32, category);
                if !progressive {
                    put(0, 1);
                }
            }
        }
        bits.resize(bits.len().next_multiple_of(8), true);
        for byte in bits.chunks_exact(8) {
            let byte = byte.iter().fold(0u8, |a, &bit| a << 1 | u8::from(bit));
            b.push(byte);
            if byte == 0xFF {
                b.push(0);
            }
        }
        b.extend_from_slice(&[0xFF, 0xD9]);
        b
    }

    /// A TIFF block with one directory entry: the orientation.
    fn tiff(little: bool, orientation: u16) -> Vec<u8> {
        let u16b = |v: u16| if little { v.to_le_bytes() } else { v.to_be_bytes() };
        let u32b = |v: u32| if little { v.to_le_bytes() } else { v.to_be_bytes() };
        let mut t = if little { b"II*\0".to_vec() } else { b"MM\0*".to_vec() };
        t.extend(u32b(8));
        t.extend(u16b(1));
        t.extend(u16b(0x0112));
        t.extend(u16b(3));
        t.extend(u32b(1));
        t.extend(u16b(orientation));
        t.extend([0, 0]);
        t.extend(u32b(0));
        t
    }

    fn pixels_of(data: &[u8]) -> Result<Vec<u8>, String> {
        let (format, w, h) = vision::image_size(data)?;
        decode(data, format, w, h).map(|i| i.data)
    }

    fn grey(values: &[u8]) -> Vec<u8> {
        values.iter().flat_map(|&v| [v; 3]).collect()
    }

    fn close(got: &[u8], want: &[u8], tolerance: u8) {
        assert_eq!(got.len(), want.len());
        assert!(got.iter().zip(want).all(|(a, b)| a.abs_diff(*b) <= tolerance), "{got:?} is not within {tolerance} of {want:?}");
    }

    fn spec(width: u32, height: u32) -> ImageSpec {
        ImageSpec { width, height, min_pixels: 1, max_pixels: 1 << 22 }
    }

    // ── decoding ──

    #[test]
    fn png_grey_and_truecolour_at_every_depth() {
        let decoded = |w, depth, color, rows: &[u8]| pixels_of(&png(w, 1, depth, color, rows, &[])).unwrap();
        assert_eq!(decoded(2, 1, 0, &[0b1000_0000]), grey(&[255, 0]));
        assert_eq!(decoded(4, 2, 0, &[0b00_01_10_11]), grey(&[0, 85, 170, 255]));
        assert_eq!(decoded(2, 4, 0, &[0x5A]), grey(&[85, 170]));
        assert_eq!(decoded(2, 8, 0, &[7, 200]), grey(&[7, 200]));
        // 16-bit grey is clipped, not scaled.
        assert_eq!(decoded(2, 16, 0, &[0x00, 0x7F, 0x12, 0x34]), grey(&[127, 255]));
        assert_eq!(decoded(2, 8, 2, &[1, 2, 3, 4, 5, 6]), [1, 2, 3, 4, 5, 6]);
        assert_eq!(decoded(1, 16, 2, &[1, 9, 2, 9, 3, 9]), [1, 2, 3]);
    }

    #[test]
    fn png_palette_at_every_depth() {
        let palette: &[u8] = &[10, 20, 30, 40, 50, 60];
        let decoded = |w, depth, rows: &[u8]| pixels_of(&png(w, 1, depth, 3, rows, &[(b"PLTE", palette)])).unwrap();
        let both = [40, 50, 60, 10, 20, 30];
        assert_eq!(decoded(2, 1, &[0b1000_0000]), both);
        assert_eq!(decoded(2, 2, &[0b01_00_0000]), both);
        assert_eq!(decoded(2, 4, &[0x10]), both);
        assert_eq!(decoded(2, 8, &[1, 0]), both);
        // An index past the palette is black.
        assert_eq!(decoded(1, 8, &[9]), [0, 0, 0]);
    }

    #[test]
    fn alpha_goes_on_white() {
        let rgba = [0, 0, 0, 0, 0, 0, 0, 255, 200, 100, 0, 128];
        let want = [255, 255, 255, 0, 0, 0, 227, 177, 127];
        assert_eq!(pixels_of(&png(3, 1, 8, 6, &rgba, &[])).unwrap(), want);
        let wide: Vec<u8> = rgba.iter().flat_map(|&v| [v, 7]).collect();
        assert_eq!(pixels_of(&png(3, 1, 16, 6, &wide, &[])).unwrap(), want);
        assert_eq!(pixels_of(&png(2, 1, 8, 4, &[0, 0, 0, 128], &[])).unwrap(), grey(&[255, 127]));
        assert_eq!(pixels_of(&png(2, 1, 16, 4, &[0, 1, 0, 1, 0, 1, 128, 1], &[])).unwrap(), grey(&[255, 127]));
    }

    #[test]
    fn png_transparency_chunks() {
        let decoded = |w, depth, color, rows: &[u8], extra: &[(&[u8; 4], &[u8])]| pixels_of(&png(w, 1, depth, color, rows, extra)).unwrap();
        assert_eq!(decoded(2, 8, 0, &[7, 200], &[(b"tRNS", &[0, 7])]), grey(&[255, 200]));
        // The 4-bit key is not scaled with the pixels, so it does not match.
        assert_eq!(decoded(2, 4, 0, &[0x50], &[(b"tRNS", &[0, 5])]), grey(&[85, 0]));
        assert_eq!(decoded(2, 8, 2, &[1, 2, 3, 3, 2, 1], &[(b"tRNS", &[0, 1, 0, 2, 0, 3])]), [255, 255, 255, 3, 2, 1]);
        let palette: &[u8] = &[10, 20, 30, 40, 50, 60];
        assert_eq!(decoded(2, 8, 3, &[0, 1], &[(b"PLTE", palette), (b"tRNS", &[0])]), [255, 255, 255, 40, 50, 60]);
    }

    #[test]
    fn jpeg_grey_baseline_and_progressive() {
        let row: Vec<u8> = [[10u8; 8], [200; 8]].concat();
        close(&pixels_of(&jpeg(16, 8, None, false, &[[10], [200]])).unwrap(), &grey(&row.repeat(8)), 1);
        // A progressive file without its AC scans is smoothed between blocks, as libjpeg does, so
        // only equal blocks stay flat.
        close(&pixels_of(&jpeg(16, 8, None, true, &[[200], [200]])).unwrap(), &grey(&[200; 128]), 1);
    }

    #[test]
    fn jpeg_colour_spaces() {
        let one = |data: Vec<u8>, want: [u8; 3]| close(&pixels_of(&data).unwrap(), &want.repeat(64), 2);
        for progressive in [false, true] {
            one(jpeg(8, 8, None, progressive, &[[76, 85, 255]]), [254, 0, 0]);
        }
        // Adobe CMYK (transform 0) and YCCK (transform 2), stored as Adobe writes them.
        one(jpeg(8, 8, Some(0), false, &[[255, 0, 255, 128]]), [128, 0, 128]);
        one(jpeg(8, 8, Some(2), false, &[[128, 128, 128, 255]]), [127, 127, 127]);
    }

    #[test]
    fn webp_lossless_with_and_without_alpha() {
        let opaque = riff(&[vp8l(2, 1, &[[1, 2, 3, 255], [4, 5, 6, 255]])]);
        assert_eq!(pixels_of(&opaque).unwrap(), [1, 2, 3, 4, 5, 6]);
        let clear = riff(&[vp8l(2, 1, &[[0, 0, 0, 0], [200, 100, 0, 128]])]);
        assert_eq!(pixels_of(&clear).unwrap(), [255, 255, 255, 227, 177, 127]);
    }

    const PALETTE: [[u8; 3]; 4] = [[9, 8, 7], [255, 0, 0], [0, 255, 0], [0, 0, 255]];

    #[test]
    fn gif_first_frame_on_its_canvas() {
        let frame = |left, width, indices, transparent| Frame { left, top: 0, width, height: 1, indices, transparent };
        // Outside the frame: index 0.
        let data = gif(3, 1, PALETTE, &[frame(1, 2, &[1, 2][..], None)]);
        assert_eq!(pixels_of(&data).unwrap(), [9, 8, 7, 255, 0, 0, 0, 255, 0]);
        // With a transparent index, that index and the outside are white.
        let data = gif(3, 1, PALETTE, &[frame(1, 2, &[1, 2][..], Some(2))]);
        assert_eq!(pixels_of(&data).unwrap(), [255, 255, 255, 255, 0, 0, 255, 255, 255]);
        // Later frames are not read.
        let many: Vec<Frame> = (0..1000).map(|i| frame(0, 1, if i == 0 { &[3][..] } else { &[1][..] }, None)).collect();
        assert_eq!(pixels_of(&gif(1, 1, PALETTE, &many)).unwrap(), [0, 0, 255]);
        // A grey-ramp palette makes the index the value.
        let ramp = [[0; 3], [1; 3], [2; 3], [3; 3]];
        assert_eq!(pixels_of(&gif(2, 1, ramp, &[frame(0, 2, &[3, 1][..], None)])).unwrap(), grey(&[3, 1]));
        let e = pixels_of(&gif(2, 1, PALETTE, &[frame(1, 2, &[1, 2][..], None)])).unwrap_err();
        assert!(e.contains("outside"), "{e}");
    }

    // ── orientation ──

    #[test]
    fn every_orientation_on_a_2x3_image() {
        // a b / c d / e f
        let [a, b, c, d, e, f] = [10, 20, 30, 40, 50, 60];
        let upright: [(u32, u32, [u8; 6]); 8] = [
            (2, 3, [a, b, c, d, e, f]),
            (2, 3, [b, a, d, c, f, e]),
            (2, 3, [f, e, d, c, b, a]),
            (2, 3, [e, f, c, d, a, b]),
            (3, 2, [a, c, e, b, d, f]),
            (3, 2, [e, c, a, f, d, b]),
            (3, 2, [f, d, b, e, c, a]),
            (3, 2, [b, d, f, a, c, e]),
        ];
        for (n, (width, height, values)) in (1u16..).zip(upright) {
            for little in [true, false] {
                let exif = tiff(little, n);
                let data = png(2, 3, 8, 0, &[a, b, c, d, e, f], &[(b"eXIf", &exif)]);
                assert_eq!(u16::from(exif_orientation(&data)), n);
                let image = orient(decode(&data, ImageFormat::Png, 2, 3).unwrap(), exif_orientation(&data));
                assert_eq!((image.width as u32, image.height as u32), (width, height), "orientation {n}");
                assert_eq!(image.data, grey(&values), "orientation {n}");
            }
        }
    }

    #[test]
    fn orientation_of_jpeg_and_webp_metadata() {
        let exif = [b"Exif\0\0".as_slice(), &tiff(false, 6)].concat();
        let xmp = b"<x:xmpmeta><rdf:Description tiff:Orientation=\"3\"/></x:xmpmeta>";
        let app1 = |blocks: &[&[u8]]| {
            let mut j = vec![0xFF, 0xD8];
            blocks.iter().for_each(|b| segment(&mut j, 0xE1, b));
            segment(&mut j, 0xDA, &[0]);
            j
        };
        let xmp_app1 = [b"http://ns.adobe.com/xap/1.0/\0".as_slice(), xmp].concat();
        assert_eq!(exif_orientation(&app1(&[&exif])), 6);
        assert_eq!(exif_orientation(&app1(&[&xmp_app1])), 3);
        assert_eq!(exif_orientation(&app1(&[&xmp_app1, &exif])), 6, "the EXIF tag wins");
        for block in [exif.clone(), tiff(true, 6)] {
            assert_eq!(exif_orientation(&riff(&[riff_chunk(b"EXIF", &block)])), 6);
        }
        assert_eq!(exif_orientation(&riff(&[riff_chunk(b"XMP ", b"<tiff:Orientation>8</tiff:Orientation>")])), 8);
    }

    #[test]
    fn broken_metadata_turns_nothing_and_never_panics() {
        let whole = tiff(true, 6);
        for n in 0..=whole.len() {
            let data = png(1, 1, 8, 0, &[0], &[(b"eXIf", &whole[..n])]);
            assert!([1, 6].contains(&exif_orientation(&data)));
        }
        for at in 0..whole.len() {
            let mut bad = whole.clone();
            bad[at] = 0xFF;
            exif_orientation(&png(1, 1, 8, 0, &[0], &[(b"eXIf", &bad)]));
        }
        assert_eq!(exif_orientation(&png(1, 1, 8, 0, &[0], &[(b"eXIf", &tiff(true, 9))])), 1);
        assert_eq!(exif_orientation(&png(1, 1, 8, 0, &[0], &[(b"eXIf", b"junk")])), 1);
    }

    // ── resize ──

    fn image(width: usize, values: &[u8]) -> Rgb {
        Rgb { width, height: values.len() / width, data: grey(values) }
    }

    fn resize_bicubic(image: Rgb, width: usize, height: usize) -> Rgb {
        resize_with(image, width, height, BICUBIC)
    }

    #[test]
    fn resize_identity_and_constants() {
        let values = [3, 1, 4, 1, 5, 9];
        assert_eq!(resize_bicubic(image(3, &values), 3, 2).data, grey(&values));
        for (w, h) in [(1, 1), (2, 7), (16, 3), (64, 64), (5, 400)] {
            for value in [0, 1, 127, 254, 255] {
                let out = resize_bicubic(image(7, &[value; 35]), w, h);
                assert_eq!(out.data, grey(&vec![value; w * h]), "{value} to {w}x{h}");
            }
        }
        assert_eq!(resize_bicubic(image(1, &[77]), 32, 32).data, grey(&[77; 1024]));
    }

    #[test]
    fn resize_halves_by_hand() {
        // Two pixels to one: equal weights of one half.
        assert_eq!(resize_bicubic(image(2, &[10, 13]), 1, 1).data, grey(&[12]));
        // Each pass rounds: (0 + 1 + 1) / 2 = 1, then (1 + 0 + 1) / 2 = 1, although the mean is 1/4.
        assert_eq!(resize_bicubic(image(2, &[0, 1, 0, 0]), 1, 1).data, grey(&[1]));
        // Four to two: the weights are 111, 111, 29 and -9 parts of 242, mirrored.
        assert_eq!(resize_bicubic(image(4, &[0, 0, 255, 255]), 2, 1).data, grey(&[21, 234]));
        assert_eq!(resize_bicubic(image(1, &[0, 0, 255, 255]), 1, 2).data, grey(&[21, 234]));
    }

    // ── patches ──

    /// Muse Glimmer: the patches row by row over the whole picture, each twice by colour.
    #[test]
    #[cfg(dgx_muse)]
    fn patches_go_row_by_row_and_time_before_colour() {
        // Red is the column, green the row. 84 x 56 pixels: 4 rows of 6 patches.
        let rows: Vec<u8> = (0..56u8).flat_map(|y| (0..84u8).flat_map(move |x| [x, y, x ^ y])).collect();
        let rgb = Rgb { width: 84, height: 56, data: rows };
        let out = patchify(&rgb);
        assert_eq!((out.grid_thw, out.data.len()), ([1, 4, 6], 24 * 1176));
        for (n, patch) in out.data.chunks_exact(1176).enumerate() {
            let (row, col) = (n / 6, n % 6);
            for (i, &got) in patch.iter().enumerate() {
                // Two frames of 588 values, each of three colours of 196.
                let (c, y, x) = (i % 588 / 196, i % 196 / 14, i % 14);
                let (x, y) = ((col * 14 + x) as u8, (row * 14 + y) as u8);
                assert_eq!(got, (f32::from([x, y, x ^ y][c]) - 127.5) / 127.5, "patch ({row},{col}) value {i}");
            }
        }
    }

    /// Lanczos with three lobes, halving a step: the weights of source pixels at -2.5 to 2.5 from the centre, by hand.
    #[test]
    fn lanczos_weights_by_hand() {
        let w = Weights::new(12, 6, LANCZOS);
        let (first, weights) = w.of(3);
        // Stretched by two, the kernel reaches 6 pixels to each side of 7.0: pixels 1 to 12, of which 11 is the last.
        assert_eq!((first, weights.len()), (1, 11));
        let exact = |x: f64| {
            let (a, b) = (std::f64::consts::PI * x, std::f64::consts::PI * x / 3.0);
            a.sin() / a * b.sin() / b
        };
        let all: Vec<f64> = (1..12).map(|p| exact((f64::from(p) + 0.5 - 7.0) / 2.0)).collect();
        let total: f64 = all.iter().sum();
        let one = f64::from(1u32 << w.precision);
        for (got, want) in weights.iter().zip(&all) {
            assert!((f64::from(*got) - want / total * one).abs() <= 0.5 + 1e-9, "{got} for {}", want / total * one);
        }
    }

    #[test]
    #[cfg(not(dgx_muse))]
    fn patches_in_merge_block_order() {
        // Red is the column, green the row.
        let rows: Vec<u8> = (0..64u8).flat_map(|y| (0..64u8).flat_map(move |x| [x, y, x ^ y])).collect();
        let out = preprocess(&png(64, 64, 8, 2, &rows, &[]), &spec(64, 64)).unwrap();
        assert_eq!(out.grid_thw, [1, 4, 4]);
        assert_eq!(out.data.len(), 16 * PATCH_VALUES);
        let order: [(usize, usize); 16] = [
            (0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3), (1, 2), (1, 3),
            (2, 0), (2, 1), (3, 0), (3, 1), (2, 2), (2, 3), (3, 2), (3, 3),
        ];
        for (patch, (row, col)) in out.data.chunks_exact(PATCH_VALUES).zip(order) {
            for (i, &got) in patch.iter().enumerate() {
                let (c, y, x) = (i / 512, i % 256 / 16, i % 16);
                let (x, y) = ((col * 16 + x) as u8, (row * 16 + y) as u8);
                let want = [x, y, x ^ y][c];
                assert_eq!(got, (f32::from(want) - 127.5) / 127.5, "patch ({row},{col}) value {i}");
            }
        }
        assert_eq!((-1.0, 1.0), ((0.0f32 - 127.5) / 127.5, (255.0f32 - 127.5) / 127.5));
    }

    #[test]
    fn a_rotated_image_has_the_turned_grid() {
        let data = png(64, 128, 8, 0, &[5; 64 * 128], &[(b"eXIf", &tiff(true, 6))]);
        assert_eq!(preprocess(&data, &spec(64, 128)).unwrap().grid_thw, [1, 4, 8]);
    }

    #[test]
    fn the_span_and_the_patches_have_the_same_grid() {
        let cfg = VisionConfig::default();
        for orientation in 1..=8u16 {
            let data = png(400, 96, 8, 0, &[5; 400 * 96], &[(b"eXIf", &tiff(true, orientation))]);
            let span = vision::parse_image(&headers::data_uri("image/png", &data), &cfg).unwrap();
            let out = preprocess(&span.data, &ImageSpec::of(&span, &cfg)).unwrap();
            assert_eq!(out.grid_thw, span.grid_thw, "orientation {orientation}");
            assert_eq!(span.grid_thw[1] > span.grid_thw[2], orientation >= 5, "orientation {orientation}");
        }
    }

    /// A `VP8 ` chunk whose key frame header says `width` x `height`, with no picture behind it.
    fn vp8_header(width: u16, height: u16) -> Vec<u8> {
        let mut frame = vec![0x10, 0, 0, 0x9D, 0x01, 0x2A];
        frame.extend_from_slice(&width.to_le_bytes());
        frame.extend_from_slice(&height.to_le_bytes());
        riff_chunk(b"VP8 ", &frame)
    }

    #[test]
    fn a_webp_frame_of_another_size_is_refused() {
        // A 40x24 canvas; the flags are those of a still picture and of an animation with alpha.
        let canvas = |flags: u8| riff_chunk(b"VP8X", &[flags, 0, 0, 0, 39, 0, 0, 23, 0, 0]);
        let refused = |data: Vec<u8>| {
            let error = preprocess(&data, &spec(40, 24)).unwrap_err();
            assert!(error.contains("does not have its size of 40x24"), "{error}");
        };
        refused(riff(&[canvas(0), vp8_header(16_383, 16_383)]));
        // One frame at 0,0, 40x24, 100 ms, then its alpha and picture: the picture is larger.
        let header = [0, 0, 0, 0, 0, 0, 39, 0, 0, 23, 0, 0, 100, 0, 0, 0];
        let frame = [header.to_vec(), riff_chunk(b"ALPH", &[0; 4]), vp8_header(41, 25)].concat();
        refused(riff(&[canvas(0x12), riff_chunk(b"ANIM", &[0; 6]), riff_chunk(b"ANMF", &frame)]));
    }

    // ── limits ──

    #[test]
    fn a_source_above_the_resize_bound_is_made_smaller() {
        let data = png(128, 96, 8, 0, &[7; 128 * 96], &[]);
        let small = ImageSpec { width: 128, height: 96, min_pixels: 1, max_pixels: 64 * 64 };
        assert_eq!(preprocess(&data, &small).unwrap().grid_thw, [1, 2, 4]);
        assert!(decode_bytes_bound(&small).unwrap() > 128 * 96 * 6);
    }

    #[test]
    fn huge_and_wrong_claims_are_refused() {
        let cap = VisionConfig::default().max_image_pixels;
        let claims = [
            headers::png(65_535, 65_535),
            headers::jpeg(65_535, 65_535, 0xC0),
            headers::gif(65_535, 65_535),
            headers::webp_vp8x(65_535, 65_535),
        ];
        for data in claims {
            let huge = ImageSpec { width: 65_535, height: 65_535, min_pixels: 1, max_pixels: cap };
            assert!(preprocess(&data, &huge).unwrap_err().contains("above the cap"));
            assert!(decode_bytes_bound(&huge).is_err());
            assert!(preprocess(&data, &spec(2, 2)).unwrap_err().contains("declares 65535x65535"));
        }
        assert!(preprocess(b"", &spec(2, 2)).is_err());
        assert!(preprocess(&headers::png(2, 2), &spec(0, 2)).unwrap_err().contains("zero side"));
        let (long, error) = if cfg!(dgx_muse) { (200_000, "too long and narrow") } else { (1000, "aspect ratio") };
        assert!(preprocess(&headers::png(long, 2), &spec(long, 2)).unwrap_err().contains(error));
        // A header with no pixel data behind it.
        for data in [headers::png(8, 8), headers::jpeg(8, 8, 0xC0), headers::gif(8, 8), headers::webp_vp8x(8, 8)] {
            assert!(preprocess(&data, &spec(8, 8)).is_err());
        }
    }

    #[test]
    fn cut_files_are_errors_and_never_panic() {
        let cuts = |data: &[u8], w, h, must_fail: usize| {
            assert!(preprocess(data, &spec(w, h)).is_ok());
            for n in 0..data.len() {
                let out = preprocess(&data[..n], &spec(w, h));
                assert!(n >= must_fail || out.is_err(), "{n} of {} bytes decoded", data.len());
            }
        };
        let p = png(4, 4, 8, 2, &[9; 48], &[(b"eXIf", &tiff(true, 3))]);
        // The last 20 bytes are the checksums and the end chunk.
        cuts(&p, 4, 4, p.len() - 20);
        let j = jpeg(8, 8, None, false, &[[90, 100, 110]]);
        cuts(&j, 8, 8, j.len());
        let w = riff(&[vp8l(2, 2, &[[1, 2, 3, 4], [5, 6, 7, 8], [1, 2, 3, 4], [5, 6, 7, 8]])]);
        cuts(&w, 2, 2, w.len());
        let g = gif(2, 2, PALETTE, &[Frame { left: 0, top: 0, width: 2, height: 2, indices: &[0, 1, 2, 3], transparent: None }]);
        // Up to the image descriptor: header, screen and palette.
        cuts(&g, 2, 2, 25);
    }

    #[test]
    fn the_byte_bound_covers_the_output() {
        let s = spec(640, 480);
        let (rh, rw) = s.resized(480, 640).unwrap();
        let patch_bytes = u64::from(rh / PATCH) * u64::from(rw / PATCH) * PATCH_VALUES as u64 * 4;
        assert!(decode_bytes_bound(&s).unwrap() > patch_bytes + 640 * 480 * 6);
        assert!(decode_bytes_bound(&spec(65_535, 65_535)).is_err());
    }

    // ── the pool ──

    #[tokio::test]
    async fn a_dropped_request_gives_its_permit_back() {
        let pool = DecodePool::new(1);
        let (release, wait) = std::sync::mpsc::channel::<()>();
        let first = pool.run(move || {
            let _ = wait.recv();
        });
        // Long enough to start the job; then the caller goes away.
        assert!(tokio::time::timeout(Duration::from_millis(50), first).await.is_err());
        // The job still runs, so it still holds the only permit, and a caller that gives up while
        // waiting takes none.
        assert_eq!(pool.slots.available_permits(), 0);
        assert!(tokio::time::timeout(Duration::from_millis(10), pool.run(|| ())).await.is_err());
        release.send(()).unwrap();
        assert_eq!(tokio::time::timeout(Duration::from_secs(5), pool.run(|| 7)).await, Ok(Ok(7)));
    }

    #[tokio::test]
    async fn a_panicking_decode_ends_only_its_own_request() {
        let pool = DecodePool::new(1);
        // In the place of a decode: the same pool, blocking thread and permit.
        let out: Result<(), String> = pool.run(|| panic!("a decoder panics, on purpose")).await;
        let error = out.unwrap_err();
        assert!(error.starts_with("image decoding failed"), "{error}");
        // The only permit came back, and the next request is decoded.
        assert_eq!(pool.slots.available_permits(), 1);
        let data: Arc<[u8]> = png(32, 32, 8, 0, &[255; 1024], &[]).into();
        assert!(pool.decode(data, spec(32, 32)).await.is_ok());
    }

    #[tokio::test]
    async fn the_pool_decodes() {
        let data: Arc<[u8]> = png(32, 32, 8, 0, &[255; 1024], &[]).into();
        let out = DecodePool::default().decode(data, spec(32, 32)).await.unwrap();
        assert_eq!(out.grid_thw, [1, 2, 2]);
        assert!(out.data.iter().all(|&v| v == 1.0));
    }
}
