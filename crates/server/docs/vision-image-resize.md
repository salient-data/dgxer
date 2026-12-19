# Spec: the image resize rule for vision input (smart_resize)

`smart_resize` in `crates/server/src/vision.rs` implements this rule. It was written from this spec.

## Purpose

The server counts an image's tokens before the vision tower sees it. It must pick the same resized size as the
checkpoint's published image preprocessor. A token count that differs by one breaks the prompt layout. So the output
must equal that preprocessor's output on every input, bit for bit. For that reason this spec fixes the floating-point
arithmetic, step by step. The order of the operations is part of the contract, not a style choice.

## Signature

A public free function in `crates/server/src/vision.rs`:

    pub fn smart_resize(height: u32, width: u32, factor: u32, min_pixels: u64, max_pixels: u64)
        -> Result<(u32, u32), String>

It returns `(resized_height, resized_width)` on success. It reads the aspect limit `A` from `max_aspect_ratio()`
(an `f64`; default 200.0).

## Notation

- `H`, `W`: the input height and width. `f`: the factor. `Pmin`, `Pmax`: the pixel bounds.
- All arithmetic below is IEEE-754 binary64 (`f64`). Convert each integer input to `f64` exactly (`f64::from` for
  `u32`; `as f64` for the `u64` bounds). Each step is one correctly rounded operation, in the order written.
- `rte(x)`: round to the nearest integer, ties to even (`f64::round_ties_even`). For example, 1.5 gives 2 and 2.5 gives 2.
- `floor`, `ceil`, `sqrt`: the `f64` methods.

## Rules, in order

1. **Zero side.** If `H == 0` or `W == 0`, return `Err` with exactly: `the image has a zero side ({W}x{H})`.
   (The width comes first in the message.)
2. **Aspect limit.** Compute `ratio = max(H, W) / min(H, W)` in `f64`. If `ratio > A`, return `Err` with exactly:
   `the image's aspect ratio must be at most {A}:1, got {ratio:.1}:1 ({W}x{H})`. Here `{A}` is the `f64`'s default
   `Display`, so 200.0 prints as `200`, and `{ratio:.1}` has one decimal.
3. **Nearest multiple.** For each side `s` (H, then W): `n(s) = rte(s / f) * f`. That is one division, the rounding,
   then one multiplication.
4. **Too large.** If `n(H) * n(W) > Pmax`, with the product and the comparison in `f64`:
   - `k = sqrt((H * W) / Pmax)`. Multiply H by W first, then divide by Pmax, then take the square root.
   - Each side: `max(f, floor((s / k) / f) * f)`. Divide s by k, then divide that by f, then floor, then multiply by f.
     The result is never below `f`.
5. **Too small.** Otherwise, if `n(H) * n(W) < Pmin`:
   - `k = sqrt(Pmin / (H * W))`. Multiply H by W first, then divide Pmin by the product, then take the square root.
   - Each side: `ceil((s * k) / f) * f`. Multiply s by k, then divide by f, then ceil, then multiply by f.
6. **Otherwise** the sides are `n(H)` and `n(W)`.
7. Convert each side to `u32` with `as u32`. Each value is a whole number by now. Return `(height, width)`.

Rule 4 is checked first. A size that is exactly `Pmax` or exactly `Pmin` falls through to rule 6.

## Worked examples (f = 32, Pmin = 65,536, Pmax = 4,194,304, A = 200)

| input (H x W) | rule | output (H, W) |
|---|---|---|
| 1000 x 1000 | 6: 31.25 rounds to 31, so 992 | (992, 992) |
| 100 x 100 | 5: n = 96, and 96 x 96 < Pmin; k = 2.56; 256 / 32 = 8 | (256, 256) |
| 48 x 80 | 5: 1.5 rounds to 2 and 2.5 rounds to 2, so 64 x 64 < Pmin; k = 4.13118...; 6.197 ceils to 7, 10.33 to 11 | (224, 352) |
| 4000 x 3000 | 4: n = 4000 x 3008 > Pmax; k = 1.691456...; 73.9 floors to 73, 55.4 to 55 | (2336, 1760) |
| 0 x 5 | 1 | Err "the image has a zero side (5x0)" |
| 10 x 2001 | 2: ratio 200.1 | Err "the image's aspect ratio must be at most 200:1, got 200.1:1 (2001x10)" |

The tests in `vision.rs` (`resize_spec_tests`) check each row.

## Not part of this rule

The per-image pixel cap, the token count (one token per f x f pixels) and the grid are separate functions in the same
file.
