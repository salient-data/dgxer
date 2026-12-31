//! The byte budget of `pixels::DecodePool`. No picture is decoded: each decode stops in the pool's
//! watch until the test lets it go, and then ends at its first byte. No test depends on how fast the
//! machine is: a decode that must wait is polled once, and the pool then shows its free slots.

use std::future::Future;
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use dgx_server::pixels::{DecodePool, ImageSpec, Rgb, decode_bytes_bound, largest_decode_bound};
use dgx_server::vision;
use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};

/// A picture of the largest accepted square, a medium one and a small one.
const LARGE: u32 = 13_377;
/// Muse Glimmer's budget has more room beside the largest one, for longer pictures.
const MEDIUM: u32 = if cfg!(dgx_muse) { 8192 } else { 2048 };
const SMALL: u32 = 64;
/// How long a test waits for what must happen, so that a fault ends it.
const DEADLINE: Duration = Duration::from_secs(120);

fn spec(side: u32) -> ImageSpec {
    ImageSpec { width: side, height: side, min_pixels: vision::min_pixels(), max_pixels: vision::DEFAULT_MAX_IMAGE_PIXELS }
}

/// A pool of two slots whose decodes wait in its watch: what each was given comes out of the
/// receiver when it starts, and each message of the sender lets one go on. A decode of `b"panic"`
/// panics then.
fn pool() -> (DecodePool, UnboundedReceiver<Vec<u8>>, mpsc::Sender<()>) {
    let (entered, started) = unbounded_channel();
    let (release, wait) = mpsc::channel::<()>();
    let wait = Arc::new(Mutex::new(wait));
    let pool = DecodePool::watched(2, move |data| {
        let _ = entered.send(data.to_vec());
        let _ = wait.lock().unwrap().recv();
        assert!(data != b"panic", "a decoder panics, on purpose");
    });
    (pool, started, release)
}

fn decode(pool: &DecodePool, data: &'static [u8], side: u32) -> impl Future<Output = Result<Rgb, String>> + use<> {
    let pool = pool.clone();
    async move { pool.resize(data.into(), spec(side)).await }
}

/// Polls `future` once: it takes what it can get without waiting, and stands in line for the rest.
macro_rules! poll_once {
    ($future:ident) => {
        tokio::select! {
            biased;
            _ = &mut $future => panic!("the decode is done at once"),
            _ = std::future::ready(()) => {}
        }
    };
}

async fn next(started: &mut UnboundedReceiver<Vec<u8>>) -> Vec<u8> {
    tokio::time::timeout(DEADLINE, started.recv()).await.expect("no decode started").unwrap()
}

/// The decode ran and ended: these files are no pictures.
async fn ends(future: impl Future<Output = Result<Rgb, String>>) -> String {
    tokio::time::timeout(DEADLINE, future).await.expect("the decode did not end").unwrap_err()
}

/// How many of the two slots are free.
fn free_slots(pool: &DecodePool) -> String {
    format!("{pool:?}")
}

#[tokio::test]
async fn two_of_the_largest_never_overlap() {
    let (pool, mut started, release) = pool();
    let (first, second) = (decode(&pool, b"first", LARGE), decode(&pool, b"second", LARGE));
    tokio::pin!(first, second);
    poll_once!(first);
    assert_eq!(next(&mut started).await, b"first");
    poll_once!(second);
    assert_eq!(free_slots(&pool), "DecodePool { free: 1 }", "the second one has a slot: it decodes beside the first");
    release.send(()).unwrap();
    ends(first).await;
    release.send(()).unwrap();
    ends(second).await;
    assert_eq!(next(&mut started).await, b"second");
}

/// The longest side the header of each format can hold.
const FORMATS: [(&str, u32); 4] = [("PNG", u32::MAX), ("JPEG", 65_535), ("GIF", 65_535), ("WebP", 16_383)];

/// The largest bound, with its width and height, over the accepted pictures whose sides are at most `longest`, at the
/// output limit `max_pixels`. It tries every shorter side, with the longest other sides that the pixel and aspect limits
/// allow (32 of them, for the rounding to blocks) and with a square, both ways round.
fn largest_of(max_pixels: u64, longest: u32) -> (u64, u64, u64) {
    let area = vision::MAX_SOURCE_PIXELS;
    let mut largest = (0, 0, 0);
    for short in 1..=area.isqrt() {
        let ratio = short as f64 * vision::longest_ratio(max_pixels);
        let ratio = if cfg!(dgx_muse) { ratio.ceil() as u64 - 1 } else { ratio as u64 };
        let long = (area / short).min(ratio).min(u64::from(longest));
        for long in (long.saturating_sub(31).max(short)..=long).chain([short]) {
            for (w, h) in [(long, short), (short, long)] {
                let spec = ImageSpec { width: w as u32, height: h as u32, min_pixels: vision::min_pixels(), max_pixels };
                let bound = decode_bytes_bound(&spec).unwrap_or_else(|e| panic!("{w}x{h} is accepted: {e}"));
                if bound > largest.0 {
                    largest = (bound, w, h);
                }
            }
        }
    }
    largest
}

#[test]
fn no_accepted_picture_has_a_bound_above_the_budget() {
    // From the smallest output limit a server takes to the largest the setting takes.
    let limits = [vision::min_pixels(), 1 << 20, vision::DEFAULT_MAX_IMAGE_PIXELS, vision::MAX_SOURCE_PIXELS, 1 << 30, i64::MAX as u64];
    for max_pixels in limits {
        let budget = largest_decode_bound(vision::min_pixels(), max_pixels);
        let mut found = 0;
        for (format, longest) in FORMATS {
            let (bound, width, height) = largest_of(max_pixels, longest);
            println!("output limit {max_pixels}: {format} {width}x{height} bound {} MiB, budget {} MiB", bound >> 20, budget >> 20);
            assert!(bound <= budget, "{format} {width}x{height} at {max_pixels}: {bound} > {budget}");
            found = found.max(bound);
        }
        assert!(budget <= found + found / 50, "the budget {budget} is more than 2 % above the largest bound {found}");
    }
}

/// Muse Glimmer has no larger output limit than its default.
#[tokio::test]
#[cfg(not(dgx_muse))]
async fn a_larger_output_limit_raises_the_budget() {
    let (pool, mut started, release) = pool();
    let pool = pool.for_output_limit(i64::MAX as u64);
    let (first, second) = (decode(&pool, b"first", LARGE), decode(&pool, b"second", LARGE));
    tokio::pin!(first, second);
    poll_once!(first);
    poll_once!(second);
    // Two that are decoded alone at the default limit fit this budget together.
    let mut both = [next(&mut started).await, next(&mut started).await];
    both.sort();
    assert_eq!(both, [b"first".to_vec(), b"second".to_vec()]);
    release.send(()).unwrap();
    release.send(()).unwrap();
    ends(first).await;
    ends(second).await;
}

#[tokio::test]
async fn two_small_ones_run_at_once() {
    let (pool, mut started, release) = pool();
    let (first, second) = (decode(&pool, b"first", SMALL), decode(&pool, b"second", SMALL));
    tokio::pin!(first, second);
    poll_once!(first);
    poll_once!(second);
    // Both are in the watch before either is let go.
    let mut both = [next(&mut started).await, next(&mut started).await];
    both.sort();
    assert_eq!(both, [b"first".to_vec(), b"second".to_vec()]);
    assert_eq!(free_slots(&pool), "DecodePool { free: 0 }");
    release.send(()).unwrap();
    release.send(()).unwrap();
    ends(first).await;
    ends(second).await;
}

#[tokio::test]
async fn a_large_one_that_waits_holds_back_those_after_it() {
    let (pool, mut started, release) = pool();
    // The first one takes more than the large one leaves free; the one after would fit beside it.
    let small = decode(&pool, b"small", MEDIUM);
    let (large, after) = (decode(&pool, b"large", LARGE), decode(&pool, b"after", SMALL));
    tokio::pin!(small, large, after);
    poll_once!(small);
    assert_eq!(next(&mut started).await, b"small");
    poll_once!(large);
    poll_once!(after);
    assert_eq!(free_slots(&pool), "DecodePool { free: 1 }", "a later one passed the large one");
    release.send(()).unwrap();
    ends(small).await;
    release.send(()).unwrap();
    ends(large).await;
    assert_eq!(next(&mut started).await, b"large");
    release.send(()).unwrap();
    ends(after).await;
    assert_eq!(next(&mut started).await, b"after");
}

#[tokio::test]
async fn a_panic_gives_the_bytes_back() {
    let (pool, mut started, release) = pool();
    release.send(()).unwrap();
    let error = ends(decode(&pool, b"panic", LARGE)).await;
    assert!(error.starts_with("image decoding failed"), "{error}");
    assert_eq!(next(&mut started).await, b"panic");
    release.send(()).unwrap();
    ends(decode(&pool, b"next", LARGE)).await;
    assert_eq!(next(&mut started).await, b"next");
}

#[tokio::test]
async fn a_dropped_request_gives_the_bytes_back_when_its_thread_ends() {
    let (pool, mut started, release) = pool();
    let mut first = Box::pin(decode(&pool, b"first", LARGE));
    poll_once!(first);
    assert_eq!(next(&mut started).await, b"first");
    drop(first);
    let second = decode(&pool, b"second", LARGE);
    tokio::pin!(second);
    poll_once!(second);
    assert_eq!(free_slots(&pool), "DecodePool { free: 1 }", "the thread of the dropped request still has the bytes");
    release.send(()).unwrap();
    release.send(()).unwrap();
    ends(second).await;
    assert_eq!(next(&mut started).await, b"second");
}
