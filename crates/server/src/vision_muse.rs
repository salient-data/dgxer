//! The size of a picture for Muse Glimmer: how many cells of 28 x 28 pixels it becomes, one token each. Compiled only with
//! `DGX_MODEL=muse`.
//!
//! Written from dgxer's own description of what the reference does, and checked against a table made with
//! Python (`vision_muse_sizes.json`). The picture's side ratio is not kept exactly, and nothing is padded.

/// The most cells of one picture that the model was made for.
pub const MAX_CELLS: u64 = 4096;

/// The size (rows, columns) in cells of a picture of `height` x `width` pixels, at most `most` cells.
///
/// The exact size in cells, made smaller to `most` cells where it is larger, gives up to four candidates: each side
/// rounded down or up. The one whose side ratio is nearest to the picture's wins. Two are often equally near, for a
/// square picture always; then the first in [`set_order`] wins, as in the reference. A long narrow picture can have no
/// candidate: then each side is rounded, and it is refused where that gives more than `most` cells.
pub fn cells(height: u32, width: u32, most: u64) -> Result<(u32, u32), String> {
    if height == 0 || width == 0 {
        return Err(format!("the image has a zero side ({width}x{height})"));
    }
    let (h, w) = (f64::from(height), f64::from(width));
    let side = f64::from(super::vision::FACTOR);
    let (mut a, mut b) = (h / side, w / side);
    let ratio = b / a;
    if a * b > most as f64 {
        a = (most as f64 / ratio).sqrt();
        b = a * ratio;
    }
    let (down, up) = ((a.floor() as u64, b.floor() as u64), (a.ceil() as u64, b.ceil() as u64));
    let fits = |&(p, q): &(u64, u64)| p > 0 && q > 0 && p * q <= most;
    let off = |(p, q): (u64, u64)| (p as f64 / q as f64 - h / w).abs();
    let mut best: Option<(u64, u64)> = None;
    for c in set_order([down, (down.0, up.1), (up.0, down.1), up]).into_iter().flatten().filter(fits) {
        if best.is_none_or(|b| off(c) < off(b)) {
            best = Some(c);
        }
    }
    let (p, q) = best.unwrap_or_else(|| ((a.round_ties_even() as u64).max(1), (b.round_ties_even() as u64).max(1)));
    if p * q > most {
        return Err(format!("the image is too long and narrow ({width}x{height}): it would take {} image tokens, and one image has at most {most}", p * q));
    }
    Ok((p as u32, q as u32))
}

/// A side ratio that every picture of more than `most` cells stays below, or it is refused: its long side is less than
/// `most` + 1 cells after the picture was made smaller.
pub fn longest_ratio(most: u64) -> f64 {
    ((most + 1) * (most + 1)) as f64 / most as f64
}

/// The order in which Python walks a set of these pairs, entered one after the other: a table of 8 places, each pair at
/// the first free place that its hash leads to.
fn set_order(pairs: [(u64, u64); 4]) -> [Option<(u64, u64)>; 8] {
    let mut places = [None; 8];
    for pair in pairs {
        if places.contains(&Some(pair)) {
            continue;
        }
        let hash = pair_hash(pair);
        let (mut at, mut left) = ((hash % 8) as usize, hash);
        while places[at].is_some() {
            left >>= 5;
            at = ((5 * at as u64 + 1).wrapping_add(left) % 8) as usize;
        }
        places[at] = Some(pair);
    }
    places
}

/// CPython's hash of a pair of small integers, as 64 bits without a sign (since Python 3.8).
fn pair_hash((p, q): (u64, u64)) -> u64 {
    const P1: u64 = 11_400_714_785_074_694_791;
    const P2: u64 = 14_029_467_366_897_019_727;
    const P5: u64 = 2_870_177_450_012_600_261;
    let mut x = P5;
    for v in [p, q] {
        x = x.wrapping_add(v.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1);
    }
    x.wrapping_add(2 ^ P5 ^ 3_527_539)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_by_hand() {
        for (h, w, want) in [
            (28, 28, (1, 1)),
            (1, 1, (1, 1)),
            (280, 560, (10, 20)),
            (1792, 1792, (64, 64)),
            (3584, 3584, (64, 64)), // made smaller
            (512, 512, (19, 19)),   // both neighbours are equally near: the set's order goes up
            (1024, 1024, (37, 37)),
            (1, 28 * 4096, (1, 4096)),
        ] {
            assert_eq!(cells(h, w, MAX_CELLS), Ok(want), "{h}x{w}");
        }
        assert!(cells(0, 5, MAX_CELLS).unwrap_err().contains("zero side"));
        assert!(cells(10, 200_000, MAX_CELLS).unwrap_err().contains("too long and narrow"));
    }

    /// Sizes from a Python program of the same rule, whose sets give the order of equally near
    /// sizes: height, width, rows, columns; no rows and columns where the picture is refused.
    #[test]
    fn sizes_are_pythons() {
        let rows: Vec<(u32, u32, Option<u32>, Option<u32>)> = serde_json::from_str(include_str!("vision_muse_sizes.json")).unwrap();
        assert!(rows.len() > 300 && rows.iter().any(|r| r.2.is_none()));
        for (h, w, p, q) in rows {
            assert_eq!(cells(h, w, MAX_CELLS).ok(), p.zip(q), "{h}x{w}");
        }
    }

    #[test]
    fn a_size_has_one_to_4096_cells() {
        for h in (1..6000).step_by(97) {
            for w in (1..6000).step_by(89) {
                let (p, q) = cells(h, w, MAX_CELLS).unwrap();
                assert!((1..=MAX_CELLS).contains(&(u64::from(p) * u64::from(q))), "{h}x{w}: {p}x{q}");
            }
        }
    }
}
