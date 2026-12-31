//! `dgx_server::pixels` against what the reference (Pillow and the Qwen2-VL processor) made of the
//! same pictures.
//!
//! * `DGX_PIXEL_REF/NAME`: the encoded picture, `NAME` with the file's ending; in a name like
//!   `012-jpg444.jpg` the text between the number and the dot is its kind.
//! * `DGX_PIXEL_OUT/index.json`: `{NAME: {width, height, t, h, w}}`, width and height of the
//!   decoded, upright picture and the grid in patches; `{NAME: {error}}` for a picture the
//!   reference refused. Names starting `ref-` belong to another check and are skipped.
//! * `DGX_PIXEL_OUT/NAME.rgb`: the reference's pixels before the resize (u8, height x width x 3,
//!   upright, transparency on white).
//! * `DGX_PIXEL_OUT/NAME.u8`: the reference's patches as pixel values 0..255, `[P][PATCH_VALUES]`.
//! * `DGX_PIXEL_OUT/NAME.bf16`, Muse Glimmer only: the same patches as the reference's own BF16 values.
//!
//! The reference of a Muse Glimmer build is the published `MuseGlimmerImageProcessor`; for that build two more files are compared:
//! `DGX_PIXEL_SIZES`, the reference's size in cells for many picture sizes, and `DGX_PIXEL_PROMPTS`, the token ids of
//! prompts with pictures.
//!
//! Each picture is compared three ways, so that a decoder difference is not blamed on the resize:
//! the decoded pixels; the resize and patch order applied to the reference's pixels; and the whole
//! path.

use std::collections::BTreeMap;
use std::path::PathBuf;

use dgx_server::pixels::{ImageSpec, Patches, Rgb, decode_rgb, patches_bf16, patches_from_rgb, preprocess, resized_rgb};
use dgx_server::vision::{self, ImageFormat};

/// The server's default bound on a resized image.
const MAX_IMAGE_PIXELS: u64 = vision::DEFAULT_MAX_IMAGE_PIXELS;

/// Pictures the reference reads and this code may refuse (for example a cut file), each with its
/// reason.
#[cfg(not(dgx_muse))]
const MAY_REFUSE: &[(&str, &str)] = &[];
#[cfg(dgx_muse)]
const MAY_REFUSE: &[(&str, &str)] = &[("40-refused200000x28.png", "5409 tokens, and the model was made for 4096")];

/// The largest and the mean absolute difference allowed, in levels of 255.
type Limit = (u8, f64);

// PNG, GIF and lossless WebP decode to exact values, orientation and transparency included.
const DECODE_LOSSLESS: Limit = (0, 0.0);
// JPEG and lossy WebP decoders round the inverse transform, the chroma upsampling and the colour
// conversion each in their own way. With one level on each plane and two on upsampled chroma,
// `B = Y + 1.772 Cb` moves by up to 1 + 1.772 * 2 = 4.5, plus its own rounding: 6 levels. Rounding
// errors have both signs, so the mean stays near one level. A decoder that upsamples chroma with
// another filter would exceed the maximum at sharp colour edges, as it should.
const DECODE_LOSSY: Limit = (6, 1.0);
// The resize has two passes that each round once: another rounding moves a value by at most one
// level per pass, and by less than half a level on average.
#[cfg(not(dgx_muse))]
const RESIZE: Limit = (2, 0.5);
// For Muse Glimmer the limit was set to equal, after the resize for the other models had shown no difference.
#[cfg(dgx_muse)]
const RESIZE: Limit = (0, 0.0);
// The whole path: a lossless decode adds nothing. A lossy decoder's difference can be stretched by
// each bicubic pass by the sum of its absolute weights, at most 1.25: 6 levels become 10.
#[cfg(not(dgx_muse))]
const BOTH_LOSSY: Limit = (10, 1.5);
// Lanczos: the sum of the absolute weights is at most 1.552, so 6 levels become 10 and then 16.
#[cfg(dgx_muse)]
const BOTH_LOSSY: Limit = (16, 1.5);

const STEPS: [&str; 3] = ["decode", "resize", "both"];

#[derive(Debug, Clone, Copy, Default)]
struct Difference {
    max: u8,
    mean: f64,
}

/// What the pictures of one kind came to: the worst of each step.
#[derive(Default)]
struct Kind {
    pictures: usize,
    failed: usize,
    worst: [Difference; 3],
}

fn spec_of(data: &[u8]) -> Result<ImageSpec, String> {
    let (_, width, height) = vision::image_size(data)?;
    Ok(ImageSpec { width, height, min_pixels: vision::min_pixels(), max_pixels: MAX_IMAGE_PIXELS })
}

/// The text between the number and the dot of `012-jpg444.jpg`.
fn kind_of(name: &str) -> &str {
    let rest = name.split_once('-').map_or(name, |(_, rest)| rest);
    rest.split('.').next().unwrap_or(rest)
}

fn is_lossy(data: &[u8]) -> bool {
    match vision::image_size(data) {
        Ok((ImageFormat::Jpeg, ..)) => true,
        Ok((ImageFormat::Webp, ..)) => data.windows(4).any(|w| w == b"VP8 "),
        _ => false,
    }
}

fn difference(got: &[u8], want: &[u8]) -> Result<Difference, String> {
    if got.len() != want.len() || want.is_empty() {
        return Err(format!("{} values, the reference has {}", got.len(), want.len()));
    }
    let max = got.iter().zip(want).map(|(a, b)| a.abs_diff(*b)).max().unwrap_or(0);
    let sum: u64 = got.iter().zip(want).map(|(a, b)| u64::from(a.abs_diff(*b))).sum();
    Ok(Difference { max, mean: sum as f64 / want.len() as f64 })
}

/// Compares the grids, then the patches as pixel values (the normalisation undone).
fn patch_difference(got: &Patches, grid: [u64; 3], want: &[u8]) -> Result<Difference, String> {
    if got.grid_thw.map(u64::from) != grid {
        return Err(format!("grid {:?}, the reference has {grid:?}", got.grid_thw));
    }
    let values: Vec<u8> = got.data.iter().map(|&v| (v * 127.5 + 127.5).round() as u8).collect();
    difference(&values, want)
}

#[test]
#[ignore = "needs reference pictures: set DGX_PIXEL_REF and DGX_PIXEL_OUT"]
fn pictures_match_the_reference() {
    let folder = |name: &str| PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("{name} is not set")));
    let (pictures, out) = (folder("DGX_PIXEL_REF"), folder("DGX_PIXEL_OUT"));
    let read = |path: PathBuf| std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let index: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&read(out.join("index.json"))).unwrap();

    let mut kinds: BTreeMap<String, Kind> = BTreeMap::new();
    let mut failed = Vec::new();
    let (mut compared, mut refused_by_reference) = (0, 0);
    for (name, entry) in index.iter().filter(|(name, _)| !name.starts_with("ref-")) {
        let data = match std::fs::read(pictures.join(name)) {
            Ok(data) => data,
            Err(e) => {
                println!("{name}: no picture ({e})");
                failed.push(name.clone());
                continue;
            }
        };
        let whole = spec_of(&data).and_then(|spec| preprocess(&data, &spec));
        if let Some(error) = entry.get("error") {
            let ours = match whole {
                Ok(got) => format!("we read it, grid {:?}", got.grid_thw),
                Err(e) => format!("we refuse it too ({e})"),
            };
            println!("{name}: the reference refuses it ({error}); {ours}");
            refused_by_reference += 1;
            continue;
        }
        compared += 1;

        let want_rgb = read(out.join(format!("{name}.rgb")));
        let want_patches = read(out.join(format!("{name}.u8")));
        let number = |key: &str| entry[key].as_u64().unwrap_or_else(|| panic!("{name}: no {key} in the index"));
        let (width, height) = (number("width") as usize, number("height") as usize);
        let grid = [number("t"), number("h"), number("w")];
        let kind = kind_of(name);
        let limits = if is_lossy(&data) { [DECODE_LOSSY, RESIZE, BOTH_LOSSY] } else { [DECODE_LOSSLESS, RESIZE, RESIZE] };
        let may_refuse = MAY_REFUSE.iter().find(|(n, _)| *n == name.as_str()).map(|&(_, why)| why);

        // The outer error is a refusal, the inner one a result that does not fit the reference's.
        let decoded = spec_of(&data).and_then(|spec| decode_rgb(&data, &spec)).map(|got| {
            if (got.width, got.height) != (width, height) {
                return Err(format!("{}x{}, the reference has {width}x{height}", got.width, got.height));
            }
            difference(&got.data, &want_rgb)
        });
        let resized = patches_from_rgb(Rgb { width, height, data: want_rgb.clone() }, vision::min_pixels(), MAX_IMAGE_PIXELS)
            .map(|got| patch_difference(&got, grid, &want_patches));
        let whole = whole.map(|got| patch_difference(&got, grid, &want_patches));
        // The reference's BF16 values against ours, from the reference's pixels.
        let bits = cfg!(dgx_muse) && {
            let want: Vec<u16> = read(out.join(format!("{name}.bf16"))).chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
            let rgb = unpatched(&want_patches, grid);
            patches_bf16(&rgb, grid[2] as usize * vision::PATCH as usize, grid[1] as usize * vision::PATCH as usize).unwrap() != want
        };

        let summary = kinds.entry(kind.to_string()).or_default();
        summary.pictures += 1;
        let mut ok = true;
        let mut line = format!("{name} {width}x{height}:");
        for (i, result) in [decoded, resized, whole].into_iter().enumerate() {
            match result {
                Ok(Ok(d)) => {
                    let over = d.max > limits[i].0 || d.mean > limits[i].1;
                    ok &= !over;
                    line += &format!(" {} max {} mean {:.4}{};", STEPS[i], d.max, d.mean, if over { " OVER" } else { "" });
                    summary.worst[i].max = summary.worst[i].max.max(d.max);
                    summary.worst[i].mean = summary.worst[i].mean.max(d.mean);
                }
                Ok(Err(e)) => {
                    ok = false;
                    line += &format!(" {} DIFFERS ({e});", STEPS[i]);
                }
                Err(e) => match may_refuse {
                    Some(why) => line += &format!(" {} refused as listed, {why} ({e});", STEPS[i]),
                    None => {
                        ok = false;
                        line += &format!(" {} REFUSED, the reference reads it ({e});", STEPS[i]);
                    }
                },
            }
        }
        if bits {
            ok = false;
            line += " BF16 DIFFERS;";
        }
        println!("{line}");
        if !ok {
            summary.failed += 1;
            failed.push(name.clone());
        }
    }

    println!("\nby kind (worst max and worst mean of its pictures):");
    for (kind, s) in &kinds {
        let steps: Vec<String> = STEPS.iter().zip(s.worst).map(|(step, d)| format!("{step} {} / {:.4}", d.max, d.mean)).collect();
        println!("{kind}: {} pictures, {} failed; {}", s.pictures, s.failed, steps.join(", "));
    }
    println!("{compared} pictures compared, {refused_by_reference} refused by the reference");
    assert!(compared > 0, "no picture was compared");
    assert!(failed.is_empty(), "{} pictures failed: {failed:?}", failed.len());
}

/// The resized RGB pixels that patches of this grid were cut from, in Muse Glimmer's order: row by row, and in a patch by
/// frame, colour, row, column. Both frames must hold the same pixels.
fn unpatched(patches: &[u8], [_, h, w]: [u64; 3]) -> Vec<u8> {
    let (p, h, w) = (vision::PATCH as usize, h as usize, w as usize);
    let mut rgb = vec![0; 3 * p * p * h * w];
    for (k, patch) in patches.chunks_exact(6 * p * p).enumerate() {
        assert!(patch[..3 * p * p] == patch[3 * p * p..], "patch {k}: two different frames");
        for (i, &v) in patch[..3 * p * p].iter().enumerate() {
            let (c, y, x) = (i / (p * p), i / p % p, i % p);
            rgb[((k / w * p + y) * w * p + k % w * p + x) * 3 + c] = v;
        }
    }
    rgb
}

/// Muse Glimmer: the size in cells of every picture size in the reference's table, and which sizes are refused.
#[cfg(dgx_muse)]
#[test]
#[ignore = "needs reference pictures: set DGX_PIXEL_SIZES"]
fn sizes_match_the_reference() {
    let path = std::env::var_os("DGX_PIXEL_SIZES").expect("DGX_PIXEL_SIZES is not set");
    let rows: Vec<(u32, u32, Option<u32>, Option<u32>)> = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let side = vision::FACTOR;
    let wrong: Vec<_> = rows
        .iter()
        .filter(|&&(h, w, p, q)| vision::resized_size(h, w, vision::min_pixels(), MAX_IMAGE_PIXELS).ok() != p.zip(q).map(|(p, q)| (p * side, q * side)))
        .collect();
    println!("{} sizes compared, {} refused by both or above the limit, {} differ", rows.len(), rows.iter().filter(|r| r.2.is_none()).count(), wrong.len());
    assert!(rows.len() > 20_000);
    assert!(wrong.is_empty(), "{} sizes differ, the first: {:?}", wrong.len(), &wrong[..wrong.len().min(5)]);
}

/// Muse Glimmer: a prompt with pictures has the reference's token ids. `DGX_PIXEL_PROMPTS` names the reference's file and
/// `DGX_MUSE_CHECKPOINT` the folder with the tokenizer.
#[cfg(dgx_muse)]
#[test]
#[ignore = "needs reference pictures: set DGX_PIXEL_PROMPTS and DGX_MUSE_CHECKPOINT"]
fn prompts_match_the_reference() {
    let folder = |name: &str| PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("{name} is not set")));
    let tokenizer = dgx_server::tokenizer::Tokenizer::from_file(&folder("DGX_MUSE_CHECKPOINT").join("tokenizer.json")).unwrap();
    let prompts: Vec<serde_json::Value> = serde_json::from_slice(&std::fs::read(folder("DGX_PIXEL_PROMPTS")).unwrap()).unwrap();
    assert!(!prompts.is_empty());
    for p in &prompts {
        let numbers = |key: &str| -> Vec<usize> { p[key].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect() };
        let text = p["pieces"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect::<Vec<_>>().join("\u{1}");
        let (ids, first) = tokenizer.encode_with_media(&text, "\u{1}", &numbers("tokens")).unwrap();
        println!("{} token ids, pictures from {first:?}", ids.len());
        assert_eq!(ids.iter().map(|&i| i as usize).collect::<Vec<_>>(), numbers("ids"));
    }
}

/// The loader's rule (crates/loader/src/vision.rs, `f32_to_bf16`), for finite values.
fn bf16(x: f32) -> u16 {
    let u = x.to_bits();
    ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16
}

/// The BF16 patches of the resized pixels are the BF16 bits of [`preprocess`]'s patches. None: the picture is refused,
/// by both.
fn same_as_preprocess(data: &[u8], spec: &ImageSpec) -> Option<usize> {
    let (rgb, whole) = (resized_rgb(data, spec), preprocess(data, spec));
    let (rgb, whole) = match (rgb, whole) {
        (Ok(rgb), Ok(whole)) => (rgb, whole),
        (rgb, whole) => {
            assert_eq!(rgb.err(), whole.err(), "one refuses what the other reads");
            return None;
        }
    };
    let got = patches_bf16(&rgb.data, rgb.width, rgb.height).unwrap();
    assert_eq!(got.len(), whole.data.len());
    assert!(got.iter().zip(&whole.data).all(|(&g, &w)| g == bf16(w)), "{}x{}", spec.width, spec.height);
    Some(got.len())
}

#[test]
fn bf16_patches_are_the_bits_of_the_patches() {
    // Sizes below and above the bounds, so that the resize makes some larger and some smaller.
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut random = move |n: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % n
    };
    for _ in 0..40 {
        let (width, height) = (16 + random(700) as u32, 16 + random(700) as u32);
        let pixels: Vec<u8> = (0..width * height * 3).map(|_| random(256) as u8).collect();
        let mut data = Vec::new();
        let mut encoder = png::Encoder::new(&mut data, width, height);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(&pixels).unwrap();
        writer.finish().unwrap();
        let spec = ImageSpec { width, height, min_pixels: vision::min_pixels(), max_pixels: 65_536 + random(1 << 18) };
        assert!(same_as_preprocess(&data, &spec).is_some(), "{width}x{height} was refused");
    }
}

#[test]
fn bf16_of_every_pixel_value() {
    // One picture of one block and one value: every number of its patches is that value.
    const SIDE: usize = vision::FACTOR as usize;
    let of = |v: u8| {
        let got = patches_bf16(&[v; SIDE * SIDE * 3], SIDE, SIDE).unwrap();
        assert!(got.len() == 2 * SIDE * SIDE * 3 && got.iter().all(|&g| g == got[0]));
        got[0]
    };
    assert_eq!((of(0), of(127), of(128), of(255)), (0xBF80, 0xBB81, 0x3B81, 0x3F80));
    let value = |bits: u16| f32::from_bits(u32::from(bits) << 16);
    for v in 0..=255u8 {
        let (got, x) = (of(v), (f32::from(v) - 127.5) / 127.5);
        let off = |bits: u16| (value(bits) - x).abs();
        assert!(off(got) <= off(got - 1) && off(got) <= off(got + 1), "{v}: not the nearest BF16");
    }
}

#[test]
fn bf16_patches_refuse_what_is_no_resized_picture() {
    let side = vision::FACTOR as usize;
    let half = side / 2;
    for (len, width, height) in
        [(0, 0, 0), (side * side * 3 - 1, side, side), (half * side * 3, half, side), (side * 3 * half * 3, side, 3 * half), (12, usize::MAX, side)]
    {
        assert!(patches_bf16(&vec![0; len], width, height).is_err(), "{len} bytes as {width}x{height}");
    }
}

#[test]
#[ignore = "needs reference pictures: set DGX_PIXEL_REF"]
fn bf16_patches_of_the_recorded_pictures() {
    let dir = PathBuf::from(std::env::var_os("DGX_PIXEL_REF").expect("DGX_PIXEL_REF is not set"));
    let (mut same, mut refused, mut values) = (0, 0, 0);
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        let data = std::fs::read(&path).unwrap();
        match spec_of(&data).ok().and_then(|spec| same_as_preprocess(&data, &spec)) {
            Some(n) => (same, values) = (same + 1, values + n),
            None => refused += 1,
        }
    }
    println!("{same} pictures bit-equal ({values} values), {refused} refused by both");
    assert!(same > 0, "no picture was compared");
}
