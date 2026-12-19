//! Image input, server side: request parsing, validation and token counting.
//! CPU only: the GPU engine does not see images.
//!
//!
//! With [`VisionConfig::enabled`] (the `--vision` flag; off by default), the
//! chat, Anthropic and Responses routes accept images sent inline as
//! `data:image/<type>;base64,<data>` URIs. For each image the server decodes
//! the base64, reads the width and height from the PNG, JPEG, GIF or WebP
//! header (no pixel decoding yet), applies the per-image pixel cap, computes
//! the Qwen2-VL `smart_resize` grid and so the image's token count, and
//! applies the per-request media-token cap. The rendered prompt holds
//! `<|vision_start|>`, one `<|image_pad|>` per image token and
//! `<|vision_end|>` where the image stood, so token counts (`/tokenize`,
//! `/v1/messages/count_tokens`) include the image. Each accepted image is kept
//! as a [`MediaSpan`] beside the prompt, for the vision tower to fill.
//!
//! The vision tower is not built yet, so a generation request that carries an
//! accepted image is answered with HTTP 501 ([`NOT_BUILT`]). With vision off,
//! every route behaves as before: image parts become the omitted note
//! ([`crate::api::omitted`]).
//!
//! Policies this module enforces:
//!
//! 1. Caps, configurable per install: [`VisionConfig::max_image_pixels`]
//!    (default 4,194,304 pixels, 4,096 image tokens) per image and
//!    [`VisionConfig::max_media_tokens`] (default 16,384) per request. Above
//!    either the request is rejected with a 400 that names the cap; an image is
//!    never downscaled to fit, so the client knows what the model saw.
//! 2. Video is sent as frames (ordinary images); video parts keep the omitted
//!    note, and there is no `video_url` route.
//! 3. Remote image URLs are off: an `http(s)` URL is a 400 ([`REMOTE_DISABLED`]).
//!
//! Images are read in user and tool messages, where the chat template puts
//! them. An image in a system or assistant message keeps the omitted note, as
//! with vision off (the template rejects images in a system message).

use std::sync::Arc;

use crate::template::ChatTemplate;

/// Pixels per side of a vision patch (`patch_size`).
pub const PATCH: u32 = 16;
/// Patches merged per side into one LLM token (`spatial_merge_size`).
pub const MERGE: u32 = 2;
/// Side of the pixel square behind one LLM token: `smart_resize` rounds both
/// sides to a multiple of it.
pub const FACTOR: u32 = PATCH * MERGE;
/// The smallest resized image (`min_pixels` of the checkpoint's preprocessor):
/// smaller images are scaled up to it, 64 tokens. The default of [`min_pixels`].
pub const MIN_PIXELS: u64 = 65_536;
/// Default per-image cap: 4 MP, 4,096 image tokens.
pub const DEFAULT_MAX_IMAGE_PIXELS: u64 = 4_194_304;
/// Default per-request cap on image tokens.
pub const DEFAULT_MAX_MEDIA_TOKENS: usize = 16_384;
/// `smart_resize` rejects images whose long side is more than this many times
/// the short side. The default of [`max_aspect_ratio`].
pub const MAX_ASPECT_RATIO: f64 = 200.0;

/// The smallest resized image in pixels: `DGX_VISION_MIN_PIXELS`, else [`MIN_PIXELS`] (read once).
pub fn min_pixels() -> u64 {
    static V: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *V.get_or_init(|| dgx_model::env_setting("DGX_VISION_MIN_PIXELS", MIN_PIXELS))
}

/// The largest accepted aspect ratio: `DGX_VISION_MAX_ASPECT`, else [`MAX_ASPECT_RATIO`] (read once).
pub fn max_aspect_ratio() -> f64 {
    static V: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *V.get_or_init(|| dgx_model::env_setting("DGX_VISION_MAX_ASPECT", MAX_ASPECT_RATIO))
}

/// The 400 message for an `http(s)` image URL (remote images are never fetched).
pub const REMOTE_DISABLED: &str =
    "remote image URLs are disabled on this server; send the image inline as a data:image/<type>;base64,<data> URI";

/// The start of the 501 message a generation request with an accepted image gets.
pub const NOT_BUILT: &str = "image input is parsed but the vision tower is not built yet";

/// The literal the checkpoint's chat template emits for one image part.
pub const IMAGE_PLACEHOLDER: &str = "<|vision_start|><|image_pad|><|vision_end|>";

/// Server-level image-input settings (`--vision`, `--vision-max-image-pixels`,
/// `--vision-max-media-tokens`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionConfig {
    /// Accept images; off by default, which keeps every route text-only.
    pub enabled: bool,
    /// Largest image accepted, in pixels of the image as sent (width x height).
    pub max_image_pixels: u64,
    /// Most image tokens one request may carry, summed over its images.
    pub max_media_tokens: usize,
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self { enabled: false, max_image_pixels: DEFAULT_MAX_IMAGE_PIXELS, max_media_tokens: DEFAULT_MAX_MEDIA_TOKENS }
    }
}

impl VisionConfig {
    /// Applies one of the vision flags; returns false when `arg` is not one.
    /// `value` yields the flag's value.
    pub fn parse_flag(&mut self, arg: &str, value: impl FnOnce() -> anyhow::Result<String>) -> anyhow::Result<bool> {
        match arg {
            "--vision" => self.enabled = true,
            "--vision-max-image-pixels" => self.max_image_pixels = value()?.trim().parse()?,
            "--vision-max-media-tokens" => self.max_media_tokens = value()?.trim().parse()?,
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Rejects caps the resize cannot honour.
    pub fn validate(&self) -> anyhow::Result<()> {
        let min = min_pixels();
        anyhow::ensure!(
            self.max_image_pixels >= min,
            "--vision-max-image-pixels must be at least {min} (the smallest resized image), got {}",
            self.max_image_pixels
        );
        anyhow::ensure!(self.max_media_tokens >= 1, "--vision-max-media-tokens must be at least 1");
        Ok(())
    }

    /// The image tokens of the largest accepted image.
    pub fn max_image_tokens(&self) -> u64 {
        self.max_image_pixels / u64::from(FACTOR * FACTOR)
    }
}

// ── data: URIs and base64 ────────────────────────────────────────────────────

/// Rejects an image URL that is not an inline `data:` URI, without decoding
/// it: `http(s)` with [`REMOTE_DISABLED`], any other scheme with a note that
/// only `data:` URIs are accepted.
pub fn check_inline(url: &str) -> Result<(), String> {
    let lower = url.get(..8).unwrap_or(url).to_ascii_lowercase();
    if lower.starts_with("data:") {
        Ok(())
    } else if lower.starts_with("http://") || lower.starts_with("https://") {
        Err(REMOTE_DISABLED.into())
    } else {
        Err("image URLs must be inline data:image/<type>;base64,<data> URIs".into())
    }
}

/// The bytes of an image `data:` URI: `data:image/<type>[;param...];base64,<data>`.
pub fn decode_data_uri(url: &str) -> Result<Vec<u8>, String> {
    check_inline(url)?;
    let rest = &url[5..];
    let (meta, payload) = rest.split_once(',').ok_or("the data: URI has no ',' before its data")?;
    let mut fields = meta.split(';');
    let media_type = fields.next().unwrap_or_default().trim();
    if !media_type.to_ascii_lowercase().starts_with("image/") {
        return Err(format!("the data: URI's media type must be image/<type>, got '{media_type}'"));
    }
    if !fields.any(|f| f.trim().eq_ignore_ascii_case("base64")) {
        return Err("the data: URI must be base64-encoded (data:image/<type>;base64,<data>)".into());
    }
    decode_base64(payload)
}

/// Standard base64 (RFC 4648 alphabet, padded or not); ASCII whitespace, which
/// some clients wrap lines with, is ignored.
pub fn decode_base64(payload: &str) -> Result<Vec<u8>, String> {
    let r = if payload.bytes().any(|b| b.is_ascii_whitespace()) {
        let compact: Vec<u8> = payload.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
        base64::decode(compact)
    } else {
        base64::decode(payload)
    };
    r.map_err(|e| format!("the image's base64 data is invalid: {e}"))
}

// ── image headers ────────────────────────────────────────────────────────────

/// An image container the header reader knows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageFormat {
    Png,
    Jpeg,
    Gif,
    Webp,
}

impl ImageFormat {
    pub fn name(self) -> &'static str {
        match self {
            Self::Png => "PNG",
            Self::Jpeg => "JPEG",
            Self::Gif => "GIF",
            Self::Webp => "WebP",
        }
    }
}

/// The format, width and height of an encoded image, read from its header
/// only. A zero side, a truncated header or an unknown format is an error.
pub fn image_size(b: &[u8]) -> Result<(ImageFormat, u32, u32), String> {
    let (fmt, (w, h)) = if b.starts_with(b"\x89PNG\r\n\x1a\n") {
        (ImageFormat::Png, png_size(b)?)
    } else if b.starts_with(&[0xFF, 0xD8]) {
        (ImageFormat::Jpeg, jpeg_size(b)?)
    } else if b.starts_with(b"GIF87a") || b.starts_with(b"GIF89a") {
        (ImageFormat::Gif, gif_size(b)?)
    } else if b.len() >= 12 && &b[0..4] == b"RIFF" && &b[8..12] == b"WEBP" {
        (ImageFormat::Webp, webp_size(b)?)
    } else {
        return Err("the image is not a PNG, JPEG, GIF or WebP file".into());
    };
    if w == 0 || h == 0 {
        return Err(format!("the {} image has a zero side ({w}x{h})", fmt.name()));
    }
    Ok((fmt, w, h))
}

fn be16(b: &[u8], at: usize) -> u32 {
    u32::from(u16::from_be_bytes([b[at], b[at + 1]]))
}

fn le16(b: &[u8], at: usize) -> u32 {
    u32::from(u16::from_le_bytes([b[at], b[at + 1]]))
}

fn le24(b: &[u8], at: usize) -> u32 {
    u32::from(b[at]) | u32::from(b[at + 1]) << 8 | u32::from(b[at + 2]) << 16
}

/// PNG: the IHDR chunk, which must come first, holds width and height (big endian).
fn png_size(b: &[u8]) -> Result<(u32, u32), String> {
    if b.len() < 24 || &b[12..16] != b"IHDR" {
        return Err("the PNG image has no IHDR header".into());
    }
    let w = u32::from_be_bytes([b[16], b[17], b[18], b[19]]);
    let h = u32::from_be_bytes([b[20], b[21], b[22], b[23]]);
    Ok((w, h))
}

/// JPEG: walks the marker segments to the first start-of-frame. Baseline
/// (SOF0), extended sequential (SOF1) and progressive (SOF2) frames are
/// accepted; the lossless, hierarchical and arithmetic-coded ones are not.
fn jpeg_size(b: &[u8]) -> Result<(u32, u32), String> {
    let truncated = || "the JPEG image ends before its frame header".to_string();
    let mut i = 2;
    loop {
        // A marker: 0xFF (any number of fill bytes), then the code.
        if *b.get(i).ok_or_else(truncated)? != 0xFF {
            return Err(format!("the JPEG image has no marker at byte {i}"));
        }
        while b.get(i) == Some(&0xFF) {
            i += 1;
        }
        let code = *b.get(i).ok_or_else(truncated)?;
        i += 1;
        match code {
            // Markers without a length: TEM, RST0-7, SOI.
            0x01 | 0xD0..=0xD8 => continue,
            0xD9 => return Err("the JPEG image ends (EOI) before its frame header".into()),
            _ => {}
        }
        if i + 2 > b.len() {
            return Err(truncated());
        }
        let len = be16(b, i) as usize;
        if len < 2 {
            return Err(format!("the JPEG image has a bad segment length at byte {i}"));
        }
        match code {
            0xC0..=0xC2 => {
                // length(2) precision(1) height(2) width(2)
                if i + 7 > b.len() {
                    return Err(truncated());
                }
                return Ok((be16(b, i + 5), be16(b, i + 3)));
            }
            0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => {
                return Err(format!("the JPEG image uses an unsupported encoding (SOF{})", code - 0xC0));
            }
            _ => i += len,
        }
    }
}

/// GIF: the logical screen's width and height (little endian).
fn gif_size(b: &[u8]) -> Result<(u32, u32), String> {
    if b.len() < 10 {
        return Err("the GIF image ends before its logical screen descriptor".into());
    }
    Ok((le16(b, 6), le16(b, 8)))
}

/// WebP: the first chunk is `VP8 ` (lossy), `VP8L` (lossless) or `VP8X`
/// (extended: the canvas size).
fn webp_size(b: &[u8]) -> Result<(u32, u32), String> {
    let short = |what: &str| format!("the WebP image ends before its {what} header");
    if b.len() < 16 {
        return Err(short("chunk"));
    }
    match &b[12..16] {
        b"VP8 " => {
            // Chunk data at 20: a 3-byte frame tag, the start code 9d 01 2a, then
            // 14-bit width and height (the top 2 bits are the scale).
            if b.len() < 30 {
                return Err(short("VP8"));
            }
            if b[23..26] != [0x9D, 0x01, 0x2A] {
                return Err("the WebP image's VP8 frame has no start code".into());
            }
            Ok((le16(b, 26) & 0x3FFF, le16(b, 28) & 0x3FFF))
        }
        b"VP8L" => {
            // Chunk data at 20: the signature 0x2f, then 14 bits width - 1 and
            // 14 bits height - 1, least significant bit first.
            if b.len() < 25 {
                return Err(short("VP8L"));
            }
            if b[20] != 0x2F {
                return Err("the WebP image's VP8L stream has no signature".into());
            }
            let bits = u32::from_le_bytes([b[21], b[22], b[23], b[24]]);
            Ok(((bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1))
        }
        b"VP8X" => {
            // Chunk data at 20: flags (1), reserved (3), canvas width - 1 (24 bits),
            // canvas height - 1 (24 bits).
            if b.len() < 30 {
                return Err(short("VP8X"));
            }
            Ok((le24(b, 24) + 1, le24(b, 27) + 1))
        }
        c => Err(format!("the WebP image starts with an unknown chunk '{}'", String::from_utf8_lossy(c))),
    }
}

// ── resize and tokens ────────────────────────────────────────────────────────

/// Picks the resized `(height, width)` for an image before it reaches the vision tower.
///
/// Both sides become multiples of `factor`. The pixel count is kept between `min_pixels`
/// and `max_pixels`, and the aspect ratio must not exceed `max_aspect_ratio()`. Each side is
/// first rounded to the nearest multiple of `factor` (ties to even). If that area is too large,
/// the sides shrink by a common scale and round down. If it is too small, they grow by a common
/// scale and round up. All arithmetic is `f64`, in a fixed order, so the result matches the
/// reference preprocessor exactly.
///
/// Returns an error string for a zero side or an aspect ratio above the limit.
///
/// The rule and its worked examples are in `crates/server/docs/vision-image-resize.md`.
pub fn smart_resize(height: u32, width: u32, factor: u32, min_pixels: u64, max_pixels: u64)
    -> Result<(u32, u32), String>
{
    if height == 0 || width == 0 {
        return Err(format!("the image has a zero side ({}x{})", width, height));
    }

    let h = f64::from(height);
    let w = f64::from(width);
    let f = f64::from(factor);
    let pmin = min_pixels as f64;
    let pmax = max_pixels as f64;

    let limit = max_aspect_ratio();
    let ratio = h.max(w) / h.min(w);
    if ratio > limit {
        return Err(format!(
            "the image's aspect ratio must be at most {}:1, got {:.1}:1 ({}x{})",
            limit, ratio, width, height
        ));
    }

    let near_h = (h / f).round_ties_even() * f;
    let near_w = (w / f).round_ties_even() * f;
    let area = near_h * near_w;

    let (out_h, out_w) = if area > pmax {
        let k = ((h * w) / pmax).sqrt();
        let shrink = |s: f64| f.max(((s / k) / f).floor() * f);
        (shrink(h), shrink(w))
    } else if area < pmin {
        let k = (pmin / (h * w)).sqrt();
        let grow = |s: f64| ((s * k) / f).ceil() * f;
        (grow(h), grow(w))
    } else {
        (near_h, near_w)
    };

    Ok((out_h as u32, out_w as u32))
}

/// LLM tokens of a resized image: one per [`FACTOR`] x [`FACTOR`] pixels.
pub fn image_tokens(resized_height: u32, resized_width: u32) -> usize {
    (resized_height / FACTOR) as usize * (resized_width / FACTOR) as usize
}

// ── parsed media ─────────────────────────────────────────────────────────────

/// One accepted image of a request, kept beside its prompt for the tower.
#[derive(Debug, Clone)]
pub struct MediaSpan {
    /// Index in the prompt of the image's first `<|image_pad|>` token (the
    /// `<|vision_start|>` token is just before it).
    pub offset: usize,
    /// `<|image_pad|>` tokens: (resized height / 32) x (resized width / 32).
    pub tokens: usize,
    /// (t, h, w) in 16-pixel patches, as the processor's `image_grid_thw`.
    pub grid_thw: [u32; 3],
    pub format: ImageFormat,
    /// The image as sent.
    pub width: u32,
    pub height: u32,
    /// After `smart_resize`.
    pub resized_width: u32,
    pub resized_height: u32,
    /// SHA-256 of the encoded image bytes. It identifies the input; it is not a
    /// cache key (a cache key would need a digest of the preprocessed pixels).
    pub digest: [u8; 32],
    /// The encoded image (PNG, JPEG, GIF or WebP bytes).
    pub data: Arc<[u8]>,
}

impl MediaSpan {
    pub fn digest_hex(&self) -> String {
        self.digest.iter().map(|b| format!("{b:02x}")).collect()
    }
}

/// Decodes and checks one image URL against `cfg`: inline `data:` URI, a
/// known header, the per-image pixel cap (never downscaled past it), then the
/// resize. The span's `offset` is set when the prompt is encoded.
pub fn parse_image(url: &str, cfg: &VisionConfig) -> Result<MediaSpan, String> {
    let data = decode_data_uri(url)?;
    let (format, width, height) = image_size(&data)?;
    let pixels = u64::from(width) * u64::from(height);
    if pixels > cfg.max_image_pixels {
        return Err(format!(
            "the image is {width}x{height} ({pixels} pixels), above this server's per-image cap of {} pixels \
             (max_image_pixels, {} image tokens); images are not downscaled, so send a smaller one",
            cfg.max_image_pixels,
            cfg.max_image_tokens()
        ));
    }
    let (rh, rw) = smart_resize(height, width, FACTOR, min_pixels(), cfg.max_image_pixels)?;
    let digest = sha256(&data);
    Ok(MediaSpan {
        offset: 0,
        tokens: image_tokens(rh, rw),
        grid_thw: [1, rh / PATCH, rw / PATCH],
        format,
        width,
        height,
        resized_width: rw,
        resized_height: rh,
        digest,
        data: data.into(),
    })
}

/// The 400 message when a request's images, `total` tokens, pass the
/// per-request cap; `None` within it.
pub fn check_media_tokens(total: usize, cfg: &VisionConfig) -> Option<String> {
    (total > cfg.max_media_tokens).then(|| {
        format!(
            "the request's images take {total} media tokens, above this server's per-request cap of {} media tokens (max_media_tokens)",
            cfg.max_media_tokens
        )
    })
}

/// The 501 answer to a generation request with accepted images.
pub fn not_built_message(media: &[MediaSpan]) -> String {
    let tokens: usize = media.iter().map(|m| m.tokens).sum();
    format!(
        "{NOT_BUILT}: this server cannot generate from images yet ({} image(s), {tokens} media tokens accepted); \
         send the request without images, or count its tokens with /tokenize or /v1/messages/count_tokens",
        media.len()
    )
}

// ── translated content (Anthropic and Responses) ─────────────────────────────

/// A piece of an Anthropic or Responses message on its way to chat form:
/// text, or an image as a chat `image_url` part.
pub(crate) enum ContentPiece {
    Text(String),
    Image(serde_json::Value),
}

/// A chat `image_url` part for `url`.
pub(crate) fn image_url_part(url: &str) -> serde_json::Value {
    serde_json::json!({"type": "image_url", "image_url": {"url": url}})
}

/// Joins `pieces` with a blank line after `prefix`, as the Anthropic and
/// Responses routes join text blocks. Without an image the result is that
/// string, as before vision; with one it is a chat part list in which each
/// image stands where its omitted note would, with the same blank lines
/// around it (the chat template concatenates parts).
pub(crate) fn join_pieces(prefix: &str, pieces: Vec<ContentPiece>) -> serde_json::Value {
    use serde_json::{Value, json};
    if !pieces.iter().any(|p| matches!(p, ContentPiece::Image(_))) {
        let texts: Vec<String> = pieces.into_iter().filter_map(|p| if let ContentPiece::Text(t) = p { Some(t) } else { None }).collect();
        return Value::String(format!("{prefix}{}", texts.join("\n\n")));
    }
    let mut parts = Vec::new();
    let mut text = prefix.to_string();
    for (k, p) in pieces.into_iter().enumerate() {
        if k > 0 {
            text.push_str("\n\n");
        }
        match p {
            ContentPiece::Text(t) => text.push_str(&t),
            ContentPiece::Image(image) => {
                if !text.is_empty() {
                    parts.push(json!({"type": "text", "text": std::mem::take(&mut text)}));
                }
                parts.push(image);
            }
        }
    }
    if !text.is_empty() {
        parts.push(json!({"type": "text", "text": text}));
    }
    Value::Array(parts)
}

// ── the template's image placeholder ─────────────────────────────────────────

/// The chat template with its image placeholder replaced by a per-process
/// sentinel, so the server finds where each image part rendered (user text
/// that spells the placeholder stays text). Used only for requests that carry
/// an image; every other request renders with the unchanged template.
pub struct VisionTemplate {
    pub template: ChatTemplate,
    /// A random 128-bit nonce written in private-use characters.
    pub sentinel: String,
}

impl VisionTemplate {
    /// Builds the sentinel template from the chat template's source, which must
    /// emit [`IMAGE_PLACEHOLDER`].
    pub fn from_source(src: &str) -> anyhow::Result<Self> {
        anyhow::ensure!(src.contains(IMAGE_PLACEHOLDER), "the chat template never emits {IMAGE_PLACEHOLDER}, so --vision cannot place images");
        let sentinel = new_sentinel();
        let template = ChatTemplate::from_source(src.replace(IMAGE_PLACEHOLDER, &sentinel))?;
        Ok(Self { template, sentinel })
    }
}

/// `U+E000`, 32 private-use digits of a random 128-bit nonce, `U+E001`.
fn new_sentinel() -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    let mut s = String::from('\u{E000}');
    for _ in 0..2 {
        let mut h = RandomState::new().build_hasher();
        h.write_u128(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0));
        let mut x = h.finish();
        for _ in 0..16 {
            s.push(char::from_u32(0xE010 + (x & 0xF) as u32).unwrap_or('\u{E010}'));
            x >>= 4;
        }
    }
    s.push('\u{E001}');
    s
}

// ── SHA-256 ──────────────────────────────────────────────────────────────────

/// SHA-256 (FIPS 180-4) of `data`.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be,
        0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa,
        0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85,
        0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
        0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f,
        0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let mut msg = data.to_vec();
    let bit_len = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    let mut w = [0u32; 64];
    for block in msg.chunks_exact(64) {
        for (t, word) in block.chunks_exact(4).enumerate() {
            w[t] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for t in 16..64 {
            let s0 = w[t - 15].rotate_right(7) ^ w[t - 15].rotate_right(18) ^ (w[t - 15] >> 3);
            let s1 = w[t - 2].rotate_right(17) ^ w[t - 2].rotate_right(19) ^ (w[t - 2] >> 10);
            w[t] = w[t - 16].wrapping_add(s0).wrapping_add(w[t - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for t in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[t]).wrapping_add(w[t]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *x = x.wrapping_add(y);
        }
    }
    let mut out = [0u8; 32];
    for (o, x) in out.chunks_exact_mut(4).zip(h) {
        o.copy_from_slice(&x.to_be_bytes());
    }
    out
}

// ── test images ──────────────────────────────────────────────────────────────

/// Minimal image headers of a given size, for tests (here and in the HTTP
/// tests): enough bytes for [`image_size`], no pixel data.
pub mod testing {
    /// A PNG signature and IHDR chunk (8-bit RGB; the CRC is not checked).
    pub fn png(width: u32, height: u32) -> Vec<u8> {
        let mut b = b"\x89PNG\r\n\x1a\n".to_vec();
        b.extend_from_slice(&13u32.to_be_bytes());
        b.extend_from_slice(b"IHDR");
        b.extend_from_slice(&width.to_be_bytes());
        b.extend_from_slice(&height.to_be_bytes());
        b.extend_from_slice(&[8, 2, 0, 0, 0]);
        b.extend_from_slice(&[0, 0, 0, 0]);
        b
    }

    /// SOI, an APP0 (JFIF) segment, then a start-of-frame `sof` (0xC0 to 0xC2).
    pub fn jpeg(width: u16, height: u16, sof: u8) -> Vec<u8> {
        let mut b = vec![0xFF, 0xD8];
        b.extend_from_slice(&[0xFF, 0xE0, 0x00, 0x10]);
        b.extend_from_slice(b"JFIF\0");
        b.extend_from_slice(&[1, 1, 0, 0, 1, 0, 1, 0, 0]);
        b.extend_from_slice(&[0xFF, sof, 0x00, 0x11, 8]);
        b.extend_from_slice(&height.to_be_bytes());
        b.extend_from_slice(&width.to_be_bytes());
        b.extend_from_slice(&[3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
        b
    }

    /// A GIF89a header and logical screen descriptor.
    pub fn gif(width: u16, height: u16) -> Vec<u8> {
        let mut b = b"GIF89a".to_vec();
        b.extend_from_slice(&width.to_le_bytes());
        b.extend_from_slice(&height.to_le_bytes());
        b.extend_from_slice(&[0, 0, 0]);
        b
    }

    fn riff(chunk: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut b = b"RIFF".to_vec();
        b.extend_from_slice(&(4 + 8 + data.len() as u32).to_le_bytes());
        b.extend_from_slice(b"WEBP");
        b.extend_from_slice(chunk);
        b.extend_from_slice(&(data.len() as u32).to_le_bytes());
        b.extend_from_slice(data);
        b
    }

    /// A lossy WebP (`VP8 `) key-frame header.
    pub fn webp_vp8(width: u16, height: u16) -> Vec<u8> {
        let mut d = vec![0x10, 0x02, 0x00, 0x9D, 0x01, 0x2A];
        d.extend_from_slice(&width.to_le_bytes());
        d.extend_from_slice(&height.to_le_bytes());
        riff(b"VP8 ", &d)
    }

    /// A lossless WebP (`VP8L`) header.
    pub fn webp_vp8l(width: u32, height: u32) -> Vec<u8> {
        let bits = (width - 1) | (height - 1) << 14;
        let mut d = vec![0x2F];
        d.extend_from_slice(&bits.to_le_bytes());
        riff(b"VP8L", &d)
    }

    /// An extended WebP (`VP8X`) header with the canvas size.
    pub fn webp_vp8x(width: u32, height: u32) -> Vec<u8> {
        let mut d = vec![0, 0, 0, 0];
        d.extend_from_slice(&(width - 1).to_le_bytes()[..3]);
        d.extend_from_slice(&(height - 1).to_le_bytes()[..3]);
        riff(b"VP8X", &d)
    }

    /// `bytes` as a `data:` URI of type `mime`.
    pub fn data_uri(mime: &str, bytes: &[u8]) -> String {
        format!("data:{mime};base64,{}", base64::encode(bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::testing::*;
    use super::*;

    fn hex(d: [u8; 32]) -> String {
        d.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn base64_decodes_standard_padded_unpadded_and_wrapped() {
        assert_eq!(decode_base64("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(decode_base64("aGVsbG8").unwrap(), b"hello");
        assert_eq!(decode_base64("aGVs\r\nbG8=\n").unwrap(), b"hello");
        assert_eq!(decode_base64("").unwrap(), b"");
        assert_eq!(decode_base64("+/+/").unwrap(), [0xFB, 0xFF, 0xBF]);
        assert!(decode_base64("aGVsbG8*").unwrap_err().contains("base64 data is invalid"));
        assert!(decode_base64("-_-_").is_err(), "the URL-safe alphabet is not standard base64");
    }

    #[test]
    fn data_uris_are_parsed_and_checked() {
        let png = png(1, 1);
        assert_eq!(decode_data_uri(&data_uri("image/png", &png)).unwrap(), png);
        assert_eq!(decode_data_uri(&format!("DATA:image/PNG;charset=x;base64,{}", base64::encode(&png))).unwrap(), png);
        assert!(decode_data_uri("data:text/plain;base64,aGk=").unwrap_err().contains("must be image/<type>"));
        assert!(decode_data_uri("data:image/png,rawbytes").unwrap_err().contains("must be base64-encoded"));
        assert!(decode_data_uri("data:image/png;base64").unwrap_err().contains("no ','"));
    }

    #[test]
    fn remote_and_other_urls_are_rejected() {
        for u in ["https://example.com/a.png", "http://10.0.0.1/a.png", "HTTPS://EXAMPLE.COM/A.PNG"] {
            assert_eq!(check_inline(u).unwrap_err(), REMOTE_DISABLED, "{u}");
            assert_eq!(parse_image(u, &VisionConfig::default()).unwrap_err(), REMOTE_DISABLED, "{u}");
        }
        for u in ["file:///etc/passwd", "ftp://x/y.png", "", "aGVsbG8="] {
            assert!(check_inline(u).unwrap_err().contains("must be inline data:"), "{u}");
        }
        assert!(check_inline("data:image/png;base64,AAAA").is_ok());
    }

    #[test]
    fn png_header() {
        assert_eq!(image_size(&png(640, 480)).unwrap(), (ImageFormat::Png, 640, 480));
        assert_eq!(image_size(&png(70_000, 3)).unwrap(), (ImageFormat::Png, 70_000, 3));
        assert!(image_size(&png(640, 480)[..20]).unwrap_err().contains("IHDR"));
        assert!(image_size(&png(0, 480)).unwrap_err().contains("zero side"));
    }

    #[test]
    fn jpeg_header_sof0_sof1_sof2() {
        for sof in [0xC0, 0xC1, 0xC2] {
            assert_eq!(image_size(&jpeg(1920, 1080, sof)).unwrap(), (ImageFormat::Jpeg, 1920, 1080), "SOF{}", sof - 0xC0);
        }
        // Fill bytes before a marker are skipped.
        let mut j = jpeg(33, 17, 0xC0);
        j.splice(2..2, [0xFF, 0xFF]);
        assert_eq!(image_size(&j).unwrap(), (ImageFormat::Jpeg, 33, 17));
        assert!(image_size(&jpeg(10, 10, 0xC3)).unwrap_err().contains("unsupported encoding (SOF3)"));
        assert!(image_size(&jpeg(10, 10, 0xC0)[..12]).unwrap_err().contains("ends before"));
        assert!(image_size(&[0xFF, 0xD8, 0xFF, 0xD9]).unwrap_err().contains("EOI"));
    }

    #[test]
    fn gif_header() {
        assert_eq!(image_size(&gif(500, 300)).unwrap(), (ImageFormat::Gif, 500, 300));
        let mut g87 = gif(2, 3);
        g87[4] = b'7';
        assert_eq!(image_size(&g87).unwrap(), (ImageFormat::Gif, 2, 3));
        assert!(image_size(&gif(5, 5)[..9]).is_err());
    }

    #[test]
    fn webp_headers() {
        assert_eq!(image_size(&webp_vp8(1024, 768)).unwrap(), (ImageFormat::Webp, 1024, 768));
        assert_eq!(image_size(&webp_vp8l(16383, 1)).unwrap(), (ImageFormat::Webp, 16383, 1));
        assert_eq!(image_size(&webp_vp8l(300, 200)).unwrap(), (ImageFormat::Webp, 300, 200));
        assert_eq!(image_size(&webp_vp8x(5000, 70_000)).unwrap(), (ImageFormat::Webp, 5000, 70_000));
        let mut bad = webp_vp8(10, 10);
        bad[23] = 0;
        assert!(image_size(&bad).unwrap_err().contains("start code"));
    }

    #[test]
    fn unknown_formats_are_rejected() {
        for b in [&b"BM\x36\x00\x00\x00"[..], b"II*\x00", b"", b"\x00\x00\x00\x18ftypavif"] {
            assert!(image_size(b).unwrap_err().contains("not a PNG, JPEG, GIF or WebP"), "{b:?}");
        }
    }

    #[test]
    fn smart_resize_matches_the_reference() {
        // (height, width) -> (resized height, resized width, tokens), computed
        // with transformers' smart_resize formula (factor 32, min 65,536, max 4,194,304).
        let cases = [
            ((2048, 2048), (2048, 2048, 4096)),
            ((224, 224), (256, 256, 64)),
            ((1080, 1920), (1088, 1920, 2040)),
            ((48, 80), (224, 352, 77)),
            ((145, 28926), (128, 28896, 3612)),
            ((1, 1), (256, 256, 64)),
            ((100, 20000), (96, 20000, 1875)),
            ((768, 1024), (768, 1024, 768)),
            ((480, 640), (480, 640, 300)),
            ((4000, 3000), (2336, 1760, 4015)),
        ];
        for ((h, w), (rh, rw, n)) in cases {
            let r = smart_resize(h, w, FACTOR, MIN_PIXELS, DEFAULT_MAX_IMAGE_PIXELS).unwrap();
            assert_eq!(r, (rh, rw), "{h}x{w}");
            assert_eq!(image_tokens(r.0, r.1), n, "{h}x{w}");
        }
        assert_eq!(smart_resize(4000, 3000, FACTOR, MIN_PIXELS, 1_000_000).unwrap(), (1152, 864));
        assert!(smart_resize(10, 2001, FACTOR, MIN_PIXELS, DEFAULT_MAX_IMAGE_PIXELS).unwrap_err().contains("aspect ratio"));
        assert!(smart_resize(10, 2000, FACTOR, MIN_PIXELS, DEFAULT_MAX_IMAGE_PIXELS).is_ok(), "200:1 is allowed");
    }

    #[test]
    fn image_pixel_cap_exact_passes_one_over_fails() {
        let cfg = VisionConfig { enabled: true, ..VisionConfig::default() };
        let at = parse_image(&data_uri("image/png", &png(2048, 2048)), &cfg).unwrap();
        assert_eq!((at.tokens, at.grid_thw, at.format), (4096, [1, 128, 128], ImageFormat::Png));
        // 4,194,305 pixels: one over the cap.
        let e = parse_image(&data_uri("image/png", &png(4_194_305, 1)), &cfg).unwrap_err();
        assert!(e.contains("per-image cap of 4194304 pixels") && e.contains("max_image_pixels"), "{e}");
        let e = parse_image(&data_uri("image/png", &png(2049, 2048)), &cfg).unwrap_err();
        assert!(e.contains("2049x2048 (4196352 pixels)") && e.contains("4194304"), "{e}");
        // A configured cap is named.
        let small = VisionConfig { enabled: true, max_image_pixels: 1_000_000, ..VisionConfig::default() };
        assert!(parse_image(&data_uri("image/png", &png(1000, 1000)), &small).is_ok());
        let e = parse_image(&data_uri("image/png", &png(1001, 1000)), &small).unwrap_err();
        assert!(e.contains("per-image cap of 1000000 pixels") && e.contains("976 image tokens"), "{e}");
    }

    #[test]
    fn media_token_cap_exact_passes_one_over_fails() {
        let cfg = VisionConfig::default();
        assert_eq!(check_media_tokens(16_384, &cfg), None);
        let e = check_media_tokens(16_385, &cfg).unwrap();
        assert!(e.contains("16385 media tokens") && e.contains("per-request cap of 16384 media tokens (max_media_tokens)"), "{e}");
        let small = VisionConfig { max_media_tokens: 100, ..cfg };
        assert!(check_media_tokens(101, &small).unwrap().contains("cap of 100 media tokens"));
    }

    #[test]
    fn spans_carry_grid_and_digest() {
        let cfg = VisionConfig { enabled: true, ..VisionConfig::default() };
        let bytes = jpeg(1920, 1080, 0xC0);
        let s = parse_image(&data_uri("image/jpeg", &bytes), &cfg).unwrap();
        assert_eq!((s.width, s.height, s.resized_width, s.resized_height), (1920, 1080, 1920, 1088));
        assert_eq!((s.tokens, s.grid_thw), (2040, [1, 68, 120]));
        assert_eq!(s.digest, sha256(&bytes));
        assert_eq!(&*s.data, &bytes[..]);
        assert_eq!(s.digest_hex().len(), 64);
    }

    #[test]
    fn sha256_known_vectors() {
        assert_eq!(hex(sha256(b"")), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(hex(sha256(b"abc")), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(
            hex(sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_eq!(hex(sha256(&[b'a'; 1000])), "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3");
    }

    #[test]
    fn config_flags_and_validation() {
        let mut c = VisionConfig::default();
        assert!(!c.enabled);
        assert_eq!((c.max_image_pixels, c.max_media_tokens, c.max_image_tokens()), (4_194_304, 16_384, 4096));
        assert!(c.parse_flag("--vision", || unreachable!()).unwrap());
        assert!(c.parse_flag("--vision-max-image-pixels", || Ok("1000000".into())).unwrap());
        assert!(c.parse_flag("--vision-max-media-tokens", || Ok("2048".into())).unwrap());
        assert!(!c.parse_flag("--port", || unreachable!()).unwrap());
        assert_eq!(c, VisionConfig { enabled: true, max_image_pixels: 1_000_000, max_media_tokens: 2048 });
        assert!(c.parse_flag("--vision-max-media-tokens", || Ok("x".into())).is_err());
        c.validate().unwrap();
        assert!(VisionConfig { max_image_pixels: 65_535, ..c }.validate().is_err());
        assert!(VisionConfig { max_media_tokens: 0, ..c }.validate().is_err());
    }

    #[test]
    fn pieces_join_as_text_without_images_and_as_parts_with_them() {
        use serde_json::json;
        let t = |s: &str| ContentPiece::Text(s.into());
        assert_eq!(join_pieces("", vec![t("a"), t("b")]), json!("a\n\nb"));
        assert_eq!(join_pieces("Error: ", vec![t("a"), t("b")]), json!("Error: a\n\nb"));
        assert_eq!(join_pieces("", vec![]), json!(""));
        let img = || ContentPiece::Image(image_url_part("data:image/png;base64,AAAA"));
        assert_eq!(
            join_pieces("", vec![t("a"), img(), t("b")]),
            json!([{"type": "text", "text": "a\n\n"}, image_url_part("data:image/png;base64,AAAA"), {"type": "text", "text": "\n\nb"}])
        );
        assert_eq!(join_pieces("", vec![img()]), json!([image_url_part("data:image/png;base64,AAAA")]));
        assert_eq!(
            join_pieces("Error: ", vec![img(), img()]),
            json!([{"type": "text", "text": "Error: "}, image_url_part("data:image/png;base64,AAAA"), {"type": "text", "text": "\n\n"}, image_url_part("data:image/png;base64,AAAA")])
        );
    }

    #[test]
    fn the_sentinel_template_replaces_only_the_image_placeholder() {
        let src = "{% for m in messages %}{% for p in m.content %}{% if p.type == 'image' %}{{ '<|vision_start|><|image_pad|><|vision_end|>' }}{% else %}{{ p.text }}{% endif %}{% endfor %}{% endfor %}";
        let v = VisionTemplate::from_source(src).unwrap();
        assert!(v.sentinel.starts_with('\u{E000}') && v.sentinel.ends_with('\u{E001}') && v.sentinel.chars().count() == 34);
        let msgs = serde_json::json!([{"content": [{"type": "text", "text": "a <|vision_start|><|image_pad|><|vision_end|> b "}, {"type": "image"}]}]);
        let out = v.template.render(&msgs, None, &serde_json::Map::new()).unwrap();
        assert_eq!(out, format!("a {IMAGE_PLACEHOLDER} b {}", v.sentinel));
        assert!(VisionTemplate::from_source("{{ 'no images' }}").is_err());
    }
}

/// The worked examples of `crates/server/docs/vision-image-resize.md`, one test per row.
#[cfg(test)]
mod resize_spec_tests {
    use super::*;

    const F: u32 = 32;
    const PMIN: u64 = 65_536;
    const PMAX: u64 = 4_194_304;

    #[test]
    fn square_1000_rounds_to_992() {
        assert_eq!(smart_resize(1000, 1000, F, PMIN, PMAX), Ok((992, 992)));
    }

    #[test]
    fn small_100_grows_to_256() {
        assert_eq!(smart_resize(100, 100, F, PMIN, PMAX), Ok((256, 256)));
    }

    #[test]
    fn small_48_by_80_ties_to_even_then_grows() {
        assert_eq!(smart_resize(48, 80, F, PMIN, PMAX), Ok((224, 352)));
    }

    #[test]
    fn large_4000_by_3000_shrinks() {
        assert_eq!(smart_resize(4000, 3000, F, PMIN, PMAX), Ok((2336, 1760)));
    }

    #[test]
    fn zero_side_is_an_error() {
        assert_eq!(
            smart_resize(0, 5, F, PMIN, PMAX),
            Err("the image has a zero side (5x0)".to_string())
        );
    }

    #[test]
    fn aspect_ratio_over_limit_is_an_error() {
        assert_eq!(
            smart_resize(10, 2001, F, PMIN, PMAX),
            Err("the image's aspect ratio must be at most 200:1, got 200.1:1 (2001x10)".to_string())
        );
    }
}
