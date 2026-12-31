//! Pictures from a request to an engine that takes them, on all three routes, with a stand-in for that engine. CPU only.
//! It needs a Qwen3.8 checkpoint for its tokenizer and chat template; without one each test prints "skipped".

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use dgx_server::api::AppState;
use dgx_server::engine::{Engine, EngineEvent, GenerateRequest, RequestHandle, RequestId};
use dgx_server::mock::{MockEngine, MockMode};
use dgx_server::pictures::{HostBudget, HostBytes, PictureId, PictureIndex, PictureInput, Pixels};
use dgx_server::pixels::{DecodePool, ImageSpec, resized_rgb};
use dgx_server::tokenizer::Tokenizer;
use dgx_server::vision::{self, VisionConfig};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

/// What the stand-in was given: the prompt and the pictures, kept as an engine keeps them.
struct Seen {
    prompt: Vec<u32>,
    pictures: Vec<PictureInput>,
}

/// The mock engine, taking pictures.
struct Stand {
    inner: Arc<MockEngine>,
    index: Arc<PictureIndex>,
    seen: Mutex<Vec<Seen>>,
    /// When set, the rows of held pictures are gone by the time a request arrives.
    lose_rows: AtomicBool,
}

impl Engine for Stand {
    fn submit(self: Arc<Self>, mut req: GenerateRequest) -> anyhow::Result<RequestHandle> {
        let pictures = std::mem::take(&mut req.pictures);
        let lost = self.lose_rows.load(Ordering::SeqCst) && pictures.iter().any(|p| matches!(p.pixels, Pixels::Held(_)));
        self.seen.lock().unwrap().push(Seen { prompt: req.prompt.clone(), pictures });
        if lost {
            let (events, rx) = tokio::sync::mpsc::unbounded_channel();
            events.send(EngineEvent::Unavailable("the picture's rows are gone; retry".into())).unwrap();
            return Ok(RequestHandle::new(0, rx, self));
        }
        self.inner.clone().submit(req)
    }
    fn cancel(&self, id: RequestId) {
        self.inner.cancel(id);
    }
    fn running(&self) -> usize {
        self.inner.running()
    }
    fn describe(&self) -> String {
        self.inner.describe()
    }
    fn pictures(&self) -> Option<Arc<PictureIndex>> {
        Some(self.index.clone())
    }
}

struct Fixture {
    app: axum::Router,
    st: Arc<AppState>,
    stand: Arc<Stand>,
    tok: Tokenizer,
}

impl Fixture {
    fn seen(&self) -> Vec<Seen> {
        std::mem::take(&mut *self.stand.seen.lock().unwrap())
    }

    /// All of the picture memory is free. It waits up to `wait` for that.
    async fn memory_is_free(&self, wait: Duration) -> bool {
        self.st.picture_memory.take(u64::MAX, wait).await.is_some()
    }

    fn id(&self, t: &str) -> u32 {
        self.tok.token_to_id(t).unwrap_or_else(|| panic!("no {t}"))
    }

    /// The id the server gives the picture `png`.
    fn picture_id(&self, png: &[u8]) -> PictureId {
        let span = vision::parse_image(&uri(png), &self.st.cfg.vision).unwrap();
        PictureId { digest: span.digest, h: span.grid_thw[1] / 2, w: span.grid_thw[2] / 2 }
    }
}

fn ckpt() -> Option<PathBuf> {
    let d = dgx_model::default_checkpoint_dir()?;
    d.join("tokenizer.json").exists().then_some(d)
}

/// A server with image input on, whose engine takes pictures. `set` changes its state before the routes have it.
fn fixture(set: impl FnOnce(&mut AppState)) -> Option<Fixture> {
    let Some(d) = ckpt() else {
        eprintln!("skipped: no checkpoint");
        return None;
    };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let ids = tok.encode("ok");
    let inner = dgx_server::mock_engine(&tok, MockMode::Script(Arc::new(move |_: &[u32]| ids.clone())), Duration::ZERO).unwrap();
    let stand = Arc::new(Stand { inner, index: Arc::default(), seen: Mutex::default(), lose_rows: AtomicBool::new(false) });
    let vision = VisionConfig { enabled: true, ..VisionConfig::default() };
    let mut st = dgx_server::app_state_with_vision(&d, stand.clone(), "m", 262_144, vision).unwrap();
    set(Arc::get_mut(&mut st).unwrap());
    Some(Fixture { app: dgx_server::api::router(st.clone()), st, stand, tok })
}

/// The budgets the server's state is built with are those the check at its start counts.
#[test]
fn the_start_check_counts_the_budgets_the_server_has() {
    let Some(d) = ckpt() else {
        eprintln!("skipped: no checkpoint");
        return;
    };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    // Muse Glimmer takes no limit above its default.
    for max_image_pixels in [VisionConfig::default().max_image_pixels, if cfg!(dgx_muse) { 1_000_000 } else { 1 << 30 }] {
        let engine = dgx_server::mock_engine(&tok, MockMode::Script(Arc::new(|_: &[u32]| Vec::new())), Duration::ZERO).unwrap();
        let vision = VisionConfig { enabled: true, max_image_pixels, ..VisionConfig::default() };
        let st = dgx_server::app_state_with_vision(&d, engine, "m", 262_144, vision).unwrap();
        let budgets = st.picture_memory.total_bytes() + st.decode_pool.total_bytes();
        // A budget is whole units of 64 KiB.
        assert!(budgets <= vision.host_bytes() && vision.host_bytes() - budgets < 64 << 10, "{budgets} {}", vision.host_bytes());
    }
}

/// A PNG whose pixels differ from place to place and from `seed` to `seed`.
fn picture(width: u32, height: u32, seed: u32) -> Vec<u8> {
    let factor = seed.wrapping_mul(2_654_435_761) | 1;
    let pixels: Vec<u8> = (0..width * height * 3).map(|i| (i.wrapping_mul(factor) >> 9) as u8).collect();
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, width, height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(&pixels).unwrap();
    writer.finish().unwrap();
    out
}

/// A picture with a good header and half its bytes.
fn damaged() -> Vec<u8> {
    let whole = picture(320, 320, 9);
    whole[..whole.len() / 2].to_vec()
}

fn uri(png: &[u8]) -> String {
    format!("data:image/png;base64,{}", base64::encode(png))
}

fn image(png: &[u8]) -> Value {
    json!({"type": "image_url", "image_url": {"url": uri(png)}})
}

fn text(t: &str) -> Value {
    json!({"type": "text", "text": t})
}

fn chat(pictures: &[&[u8]]) -> Value {
    let mut content = vec![text("What is this?")];
    content.extend(pictures.iter().map(|p| image(p)));
    json!({"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": content}]})
}

fn request(path: &str, body: &Value) -> Request<Body> {
    Request::post(path).header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()
}

/// The status, the `Retry-After` header and the body as text.
async fn post(app: &axum::Router, path: &str, body: &Value) -> (StatusCode, Option<String>, String) {
    let resp = app.clone().oneshot(request(path, body)).await.unwrap();
    let status = resp.status();
    let retry = resp.headers().get("retry-after").map(|v| v.to_str().unwrap().to_string());
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, retry, String::from_utf8_lossy(&bytes).into_owned())
}

fn message(body: &str) -> String {
    serde_json::from_str::<Value>(body).unwrap()["error"]["message"].as_str().unwrap().to_string()
}

/// The pixels the engine must get for `png`.
fn pixels_of(png: &[u8]) -> Vec<u8> {
    let (_, width, height) = vision::image_size(png).unwrap();
    let spec = ImageSpec { width, height, min_pixels: vision::min_pixels(), max_pixels: vision::DEFAULT_MAX_IMAGE_PIXELS };
    resized_rgb(png, &spec).unwrap().data
}

fn new_pixels(p: &PictureInput) -> &[u8] {
    match &p.pixels {
        Pixels::New(rgb, _) => rgb,
        Pixels::Held(_) => panic!("held, not decoded"),
    }
}

/// The ids around a picture in the prompt, and the one of each of its tokens.
const START: &str = if cfg!(dgx_muse) { "<|image_start|>" } else { "<|vision_start|>" };
const PAD: &str = if cfg!(dgx_muse) { "<|patch|>" } else { "<|image_pad|>" };
const END: &str = if cfg!(dgx_muse) { "<|image_end|>" } else { "<|vision_end|>" };

/// The picture's tokens are the image pads at its place in the prompt, between the start and the end marker.
fn stands_in(f: &Fixture, prompt: &[u32], p: &PictureInput) {
    let (start, pad, end) = (f.id(START), f.id(PAD), f.id(END));
    let run = &prompt[p.start..p.start + p.tokens()];
    assert!(run.iter().all(|&t| t == pad), "not all image pads at {}", p.start);
    assert_eq!((prompt[p.start - 1], prompt[p.start + p.tokens()]), (start, end));
}

#[tokio::test]
async fn two_pictures_reach_the_engine_at_their_places() {
    let Some(f) = fixture(|_| {}) else { return };
    let (first, second) = (picture(640, 480, 1), picture(320, 320, 2));
    let call = json!({"id": "c1", "type": "function", "function": {"name": "shot", "arguments": "{}"}});
    let body = json!({"model": "m", "max_tokens": 5, "messages": [
        {"role": "user", "content": [text("A"), image(&first)]},
        {"role": "assistant", "content": null, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": [text("B"), image(&second)]}]});
    let (s, _, r) = post(&f.app, "/v1/chat/completions", &body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let seen = f.seen();
    assert_eq!(seen.len(), 1);
    let [a, b] = &seen[0].pictures[..] else { panic!("{} pictures", seen[0].pictures.len()) };
    let sizes = if cfg!(dgx_muse) { (17, 23, 12, 12) } else { (15, 20, 10, 10) };
    assert_eq!((a.id.h, a.id.w, b.id.h, b.id.w), sizes);
    assert!(a.start + a.tokens() < b.start);
    for (p, png) in [(a, &first), (b, &second)] {
        stands_in(&f, &seen[0].prompt, p);
        assert!(new_pixels(p) == pixels_of(png), "other pixels");
    }
}

/// One request with the picture `png` for each route that generates from messages.
fn routes(png: &[u8]) -> [(&'static str, Value); 3] {
    let data = base64::encode(png);
    [
        ("/v1/chat/completions", chat(&[png])),
        ("/v1/messages", json!({"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}, text("x")]}]})),
        ("/v1/responses", json!({"model": "m", "max_output_tokens": 5, "input": [{"type": "message", "role": "user", "content": [
            {"type": "input_image", "image_url": uri(png)}, {"type": "input_text", "text": "x"}]}]})),
    ]
}

/// Each route submits from a blocking thread. On a runtime worker the wait for the decode would panic.
async fn every_route_hands_its_pictures_over() {
    let Some(f) = fixture(|_| {}) else { return };
    let png = picture(320, 320, 3);
    let mut streamed = chat(&[&png]);
    streamed["stream"] = json!(true);
    let mut bodies = routes(&png).to_vec();
    bodies.push(("/v1/chat/completions", streamed));
    for (path, body) in &bodies {
        let (s, _, r) = post(&f.app, path, body).await;
        assert_eq!(s, StatusCode::OK, "{path}: {r}");
        let seen = f.seen();
        assert_eq!(seen.len(), 1, "{path}");
        assert_eq!(seen[0].pictures.len(), 1, "{path}");
        stands_in(&f, &seen[0].prompt, &seen[0].pictures[0]);
        assert!(new_pixels(&seen[0].pictures[0]) == pixels_of(&png), "{path}: other pixels");
    }
}

#[tokio::test]
async fn every_route_on_a_runtime_of_one_thread() {
    every_route_hands_its_pictures_over().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn every_route_on_a_runtime_of_workers() {
    every_route_hands_its_pictures_over().await;
}

#[tokio::test]
async fn rows_lost_after_the_hold_are_a_503_on_every_route() {
    let Some(f) = fixture(|_| {}) else { return };
    let png = picture(320, 320, 14);
    drop(f.stand.index.insert(f.picture_id(&png)));
    f.stand.lose_rows.store(true, Ordering::SeqCst);
    for (path, mut body) in routes(&png) {
        let (s, retry, r) = post(&f.app, path, &body).await;
        assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE, "{path}: {r}");
        assert!(retry.is_some() && message(&r).contains("rows are gone"), "{path}: {r}");
        // A stream has its 200 before the engine answers: the stream ends with the route's error.
        body["stream"] = json!(true);
        let (s, _, r) = post(&f.app, path, &body).await;
        assert_eq!(s, StatusCode::OK, "{path}: {r}");
        let error = match path {
            "/v1/chat/completions" => "\"code\":503",
            "/v1/messages" => "overloaded_error",
            _ => "event: response.failed",
        };
        assert!(r.contains(error) && r.contains("rows are gone"), "{path}: {r}");
        assert_eq!(f.seen().len(), 2, "{path}");
    }
}

/// A pool that counts the pictures it decodes.
fn counting() -> (DecodePool, Arc<AtomicUsize>) {
    let decodes = Arc::new(AtomicUsize::new(0));
    let seen = decodes.clone();
    let pool = DecodePool::watched(2, move |_| {
        seen.fetch_add(1, Ordering::SeqCst);
    });
    (pool, decodes)
}

#[tokio::test]
async fn a_held_picture_is_not_decoded_and_two_equal_ones_are_decoded_once() {
    let (pool, decodes) = counting();
    let Some(f) = fixture(|st| st.decode_pool = pool) else { return };
    let (held, twice) = (damaged(), picture(320, 320, 4));
    let id = f.picture_id(&held);
    drop(f.stand.index.insert(id));
    let (s, _, r) = post(&f.app, "/v1/chat/completions", &chat(&[&held, &twice, &twice])).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert_eq!(decodes.load(Ordering::SeqCst), 1);
    let seen = f.seen();
    let [a, b, c] = &seen[0].pictures[..] else { panic!("{} pictures", seen[0].pictures.len()) };
    assert!(matches!(a.pixels, Pixels::Held(_)));
    assert_eq!(a.id, id);
    assert!(new_pixels(b) == pixels_of(&twice) && new_pixels(c) == new_pixels(b));
    assert!(b.start < c.start && b.id == c.id);
    for p in [a, b, c] {
        stands_in(&f, &seen[0].prompt, p);
    }
    // The request's hold keeps the rows until the engine is done with the picture.
    assert!(!f.stand.index.evict(&id));
    drop(seen);
    assert!(f.stand.index.evict(&id));
}

#[tokio::test]
async fn a_damaged_picture_is_a_400_and_nothing_reaches_the_engine() {
    let (pool, decodes) = counting();
    let Some(f) = fixture(|st| st.decode_pool = pool) else { return };
    let (good, bad) = (picture(320, 320, 5), damaged());
    let body = json!({"model": "m", "max_tokens": 5, "messages": [
        {"role": "user", "content": [image(&good)]},
        {"role": "user", "content": [text("x"), image(&bad)]}]});
    let (s, _, r) = post(&f.app, "/v1/chat/completions", &body).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
    assert!(message(&r).starts_with("messages.1.content.1: image 2 of the request: "), "{r}");
    assert!(f.seen().is_empty());
    assert!(f.memory_is_free(Duration::from_millis(100)).await);
    let anthropic = json!({"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64::encode(&bad)}}]}]});
    let (s, _, r) = post(&f.app, "/v1/messages", &anthropic).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
    assert!(r.contains("invalid_request_error") && message(&r).contains("image 1 of the request: "), "{r}");
    // Every other check of the request comes before the decode.
    let before = decodes.load(Ordering::SeqCst);
    let mut wrong = chat(&[&bad]);
    wrong["n"] = json!(2);
    let (s, _, r) = post(&f.app, "/v1/chat/completions", &wrong).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
    assert!(!r.contains("of the request"), "{r}");
    assert_eq!(decodes.load(Ordering::SeqCst), before);
}

#[tokio::test]
async fn a_panic_in_a_decode_ends_only_its_request() {
    let (poisoned, good) = (picture(320, 320, 6), picture(320, 320, 7));
    let marker = poisoned.clone();
    let pool = DecodePool::watched(1, move |data| assert!(data != marker, "a decoder panics, on purpose"));
    let Some(f) = fixture(|st| st.decode_pool = pool) else { return };
    let (s, _, r) = post(&f.app, "/v1/chat/completions", &chat(&[&good, &poisoned])).await;
    assert_eq!(s, StatusCode::INTERNAL_SERVER_ERROR, "{r}");
    assert!(message(&r).starts_with("image decoding failed"), "{r}");
    assert!(f.seen().is_empty());
    assert!(f.memory_is_free(Duration::from_millis(100)).await);
    // The pool has one slot: the next request shows that it came back.
    let (s, _, r) = post(&f.app, "/v1/chat/completions", &chat(&[&good])).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert_eq!(f.seen()[0].pictures.len(), 1);
}

#[tokio::test]
async fn a_wait_for_a_decoder_beyond_the_limit_is_a_503() {
    // Two headers that claim about the largest size: each takes all of the pool's bytes.
    let (first, second) = (vision::testing::png(13_377, 13_377), vision::testing::png(13_376, 13_376));
    let (entered, mut in_decode) = tokio::sync::mpsc::unbounded_channel();
    let (release, wait) = mpsc::channel::<()>();
    let wait = Mutex::new(wait);
    let (held, other) = (first.clone(), second.clone());
    // The first one's decode waits for `release` and then stops before it allocates anything.
    let pool = DecodePool::watched(2, move |data| {
        assert!(data != other, "the second large picture is decoded beside the first");
        if data == held {
            let _ = entered.send(());
            let _ = wait.lock().unwrap().recv();
            panic!("a decoder panics, on purpose");
        }
    });
    let Some(f) = fixture(|st| {
        st.decode_pool = pool;
        st.picture_wait = Duration::from_millis(200);
    }) else {
        return;
    };
    let (app, body) = (f.app.clone(), chat(&[&first]));
    let running = tokio::spawn(async move { post(&app, "/v1/chat/completions", &body).await });
    tokio::time::timeout(Duration::from_secs(120), in_decode.recv()).await.expect("no decode started").unwrap();
    let (s, retry, r) = post(&f.app, "/v1/chat/completions", &chat(&[&second])).await;
    assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE, "{r}");
    assert!(retry.is_some() && message(&r).contains("reading other large pictures"), "{r}");
    assert!(f.seen().is_empty());
    release.send(()).unwrap();
    let (s, _, r) = running.await.unwrap();
    assert_eq!(s, StatusCode::INTERNAL_SERVER_ERROR, "{r}");
    // The pool's bytes and both shares of the picture memory are back.
    let (s, _, r) = post(&f.app, "/v1/chat/completions", &chat(&[&picture(320, 320, 40)])).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    drop(f.seen());
    assert!(f.memory_is_free(Duration::from_millis(100)).await);
}

#[tokio::test]
async fn no_room_for_the_pictures_is_a_503_after_the_wait() {
    let (pool, decodes) = counting();
    let Some(f) = fixture(|st| {
        st.decode_pool = pool;
        st.picture_wait = Duration::from_millis(200);
    }) else {
        return;
    };
    let png = picture(320, 320, 8);
    let all = f.st.picture_memory.take(u64::MAX, Duration::from_millis(100)).await.unwrap();
    let (s, retry, r) = post(&f.app, "/v1/chat/completions", &chat(&[&png])).await;
    assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE, "{r}");
    assert!(retry.is_some() && message(&r).contains("reading other large pictures"), "{r}");
    assert!(f.seen().is_empty());
    assert_eq!(decodes.load(Ordering::SeqCst), 0);
    // A held picture needs no room.
    let hold = f.stand.index.insert(f.picture_id(&png));
    let (s, _, r) = post(&f.app, "/v1/chat/completions", &chat(&[&png])).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    // Nor does one that the engine has and that nothing holds.
    drop((hold, f.seen()));
    let (s, _, r) = post(&f.app, "/v1/chat/completions", &chat(&[&png])).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    drop((all, f.seen()));
    let (s, _, r) = post(&f.app, "/v1/chat/completions", &chat(&[&picture(320, 320, 10)])).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    // The room comes back with the pictures: the engine still has these.
    assert!(!f.memory_is_free(Duration::from_millis(50)).await);
    drop(f.seen());
    assert!(f.memory_is_free(Duration::from_millis(100)).await);
}

/// The busy answer, streamed or not: the status, `Retry-After` and the words, each route in its own error form.
#[tokio::test]
async fn no_room_is_a_503_in_each_routes_own_form() {
    let Some(f) = fixture(|st| st.picture_wait = Duration::from_millis(100)) else { return };
    let png = picture(320, 320, 17);
    let _all = f.st.picture_memory.take(u64::MAX, Duration::from_millis(100)).await.unwrap();
    for (path, mut body) in routes(&png) {
        for stream in [false, true] {
            body["stream"] = json!(stream);
            let (s, retry, r) = post(&f.app, path, &body).await;
            assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE, "{path}: {r}");
            assert_eq!(retry.as_deref(), Some("5"), "{path}: {r}");
            assert_eq!(message(&r), "the server is reading other large pictures; send the request again in a few seconds", "{path}");
            let v: Value = serde_json::from_str(&r).unwrap();
            if path == "/v1/messages" {
                assert_eq!((v["type"].as_str(), v["error"]["type"].as_str()), (Some("error"), Some("overloaded_error")), "{r}");
            } else {
                assert_eq!((v["error"]["type"].as_str(), v["error"]["code"].as_u64()), (Some("ServiceUnavailableError"), Some(503)), "{r}");
            }
        }
    }
    assert!(f.seen().is_empty());
}

/// A grey picture of the largest accepted size, small as a file.
fn largest_grey(value: u8) -> Vec<u8> {
    const SIDE: u32 = 13_377;
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, SIDE, SIDE);
    encoder.set_color(png::ColorType::Grayscale);
    encoder.set_compression(png::Compression::Fast);
    let mut writer = encoder.write_header().unwrap();
    let mut stream = writer.stream_writer().unwrap();
    let row = vec![value; SIDE as usize];
    for _ in 0..SIDE {
        std::io::Write::write_all(&mut stream, &row).unwrap();
    }
    stream.finish().unwrap();
    writer.finish().unwrap();
    out
}

/// Several of the largest pictures at once, with the server's own budgets and a short wait: the ones that find no room
/// get the busy answer, the same request sent again gets its answer, and the conversation with that picture goes on.
/// One is decoded at a time, so this holds under 1 GiB.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_busy_server_answers_the_request_sent_again() {
    let Some(f) = fixture(|st| st.picture_wait = Duration::from_millis(100)) else { return };
    let clients: Vec<_> = (0..4)
        .map(|k| {
            let (app, png) = (f.app.clone(), largest_grey(40 * k + 20));
            tokio::spawn(async move {
                let body = chat(&[&png]);
                let until = std::time::Instant::now() + Duration::from_secs(300);
                let mut refused = 0;
                loop {
                    let (s, _, r) = post(&app, "/v1/chat/completions", &body).await;
                    if s == StatusCode::OK {
                        let answer: Value = serde_json::from_str(&r).unwrap();
                        return (png, answer["choices"][0]["message"].clone(), refused);
                    }
                    assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE, "{r}");
                    assert!(std::time::Instant::now() < until, "no answer after {refused} refusals");
                    refused += 1;
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
            })
        })
        .collect();
    let mut refused = 0;
    let mut answered = Vec::new();
    for client in clients {
        let (png, answer, times) = client.await.unwrap();
        refused += times;
        answered.push((png, answer));
    }
    assert!(refused > 0, "no request was refused, so none was sent again");
    drop(f.seen());
    for (png, answer) in answered {
        let mut body = chat(&[&png]);
        body["messages"].as_array_mut().unwrap().extend([answer, json!({"role": "user", "content": "and now?"})]);
        let until = std::time::Instant::now() + Duration::from_secs(300);
        loop {
            let (s, _, r) = post(&f.app, "/v1/chat/completions", &body).await;
            if s == StatusCode::OK {
                break;
            }
            assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE, "{r}");
            assert!(std::time::Instant::now() < until, "the conversation does not go on");
        }
        let seen = f.seen();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].pictures.len(), 1);
        stands_in(&f, &seen[0].prompt, &seen[0].pictures[0]);
    }
    assert!(f.memory_is_free(Duration::from_secs(5)).await);
}

#[tokio::test]
async fn a_client_that_leaves_during_a_decode_gives_the_bytes_back() {
    let (entered, in_decode) = mpsc::channel::<()>();
    let (release, wait) = mpsc::channel::<()>();
    let (entered, wait) = (Mutex::new(entered), Mutex::new(wait));
    // The first decode waits until `release` is dropped; later ones then pass.
    let pool = DecodePool::watched(1, move |_| {
        let _ = entered.lock().unwrap().send(());
        let _ = wait.lock().unwrap().recv();
    });
    let Some(f) = fixture(|st| st.decode_pool = pool) else { return };
    let png = picture(320, 320, 11);
    let client = tokio::spawn(f.app.clone().oneshot(request("/v1/chat/completions", &chat(&[&png]))));
    let until = std::time::Instant::now() + Duration::from_secs(20);
    while in_decode.try_recv().is_err() {
        assert!(std::time::Instant::now() < until, "no decode started");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(!f.memory_is_free(Duration::from_millis(20)).await, "the request holds its room");
    client.abort();
    assert!(client.await.unwrap_err().is_cancelled());
    // The decode still runs, and the room is free already.
    assert!(f.memory_is_free(Duration::from_secs(5)).await);
    drop(release);
    let (s, _, r) = post(&f.app, "/v1/chat/completions", &chat(&[&picture(320, 320, 12)])).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let seen = f.seen();
    assert_eq!(seen.len(), 1, "the request whose client left reached the engine");
}

#[tokio::test]
async fn a_client_that_leaves_while_it_waits_for_room_is_dropped() {
    let (pool, decodes) = counting();
    let Some(f) = fixture(|st| st.decode_pool = pool) else { return };
    let all = f.st.picture_memory.take(u64::MAX, Duration::from_millis(100)).await.unwrap();
    let client = tokio::spawn(f.app.clone().oneshot(request("/v1/chat/completions", &chat(&[&picture(320, 320, 13)]))));
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert!(!client.is_finished());
    client.abort();
    assert!(client.await.unwrap_err().is_cancelled());
    tokio::time::sleep(Duration::from_millis(100)).await;
    drop(all);
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(f.memory_is_free(Duration::from_millis(100)).await);
    assert_eq!(decodes.load(Ordering::SeqCst), 0);
    assert!(f.seen().is_empty());
}

#[tokio::test]
async fn models_report_vision_for_an_engine_that_takes_pictures() {
    let Some(f) = fixture(|_| {}) else { return };
    let resp = f.app.clone().oneshot(Request::get("/v1/models").body(Body::empty()).unwrap()).await.unwrap();
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    let models: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(models["data"][0]["vision"], json!(true), "{models}");
}

/// Half of a picture memory that holds two 320 x 320 pictures: room for one of them.
const ROOM_FOR_ONE: u64 = 5 << 16;

/// A server whose picture memory holds two such pictures, with all of it taken in two shares of one picture each, and a
/// request that waits there with a picture the engine has and a new one.
struct Waiting {
    f: Fixture,
    cached: PictureId,
    shares: [Arc<HostBytes>; 2],
    client: tokio::task::JoinHandle<(StatusCode, Option<String>, String)>,
    since: std::time::Instant,
    decodes: Arc<AtomicUsize>,
}

async fn waiting(wait: Duration) -> Option<Waiting> {
    let (pool, decodes) = counting();
    let f = fixture(|st| {
        st.decode_pool = pool;
        st.picture_memory = HostBudget::new(2 * ROOM_FOR_ONE);
        st.picture_wait = wait;
    })?;
    let (old, new) = (picture(320, 320, 15), picture(320, 320, 16));
    let cached = f.picture_id(&old);
    drop(f.stand.index.insert(cached));
    let share = || f.st.picture_memory.take(ROOM_FOR_ONE, Duration::from_millis(100));
    let shares = [share().await.unwrap(), share().await.unwrap()];
    let (app, body) = (f.app.clone(), chat(&[&old, &new]));
    let since = std::time::Instant::now();
    let client = tokio::spawn(async move { post(&app, "/v1/chat/completions", &body).await });
    tokio::time::sleep(Duration::from_millis(700)).await;
    assert!(!client.is_finished(), "the request does not wait for room");
    Some(Waiting { f, cached, shares, client, since, decodes })
}

#[tokio::test]
async fn nothing_is_held_while_a_request_waits_for_room() {
    let Some(w) = waiting(Duration::from_secs(60)).await else { return };
    assert!(w.f.stand.index.evict(&w.cached), "the waiting request holds rows that the engine may need");
    // The engine has them again before the room is there: they are not decoded.
    drop(w.f.stand.index.insert(w.cached));
    drop(w.shares);
    let (s, _, r) = w.client.await.unwrap();
    assert_eq!(s, StatusCode::OK, "{r}");
    let seen = w.f.seen();
    assert!(matches!(seen[0].pictures[0].pixels, Pixels::Held(_)));
    assert!(matches!(seen[0].pictures[1].pixels, Pixels::New(..)));
    assert_eq!(w.decodes.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_picture_gone_after_the_wait_is_counted_and_takes_room_too() {
    let Some(w) = waiting(Duration::from_secs(60)).await else { return };
    assert!(w.f.stand.index.evict(&w.cached), "the waiting request holds rows that the engine may need");
    let [first, second] = w.shares;
    // Room for the new picture alone: not enough any more.
    drop(first);
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert!(!w.client.is_finished(), "the request went on without room for both pictures");
    assert_eq!(w.decodes.load(Ordering::SeqCst), 0);
    drop(second);
    let (s, _, r) = w.client.await.unwrap();
    assert_eq!(s, StatusCode::OK, "{r}");
    let seen = w.f.seen();
    assert_eq!(seen[0].pictures.len(), 2);
    for p in &seen[0].pictures {
        assert!(matches!(p.pixels, Pixels::New(..)));
        stands_in(&w.f, &seen[0].prompt, p);
    }
    assert_eq!(w.decodes.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn starting_again_does_not_start_the_wait_again() {
    let wait = Duration::from_secs(2);
    let Some(w) = waiting(wait).await else { return };
    tokio::time::sleep(Duration::from_millis(600)).await;
    assert!(w.f.stand.index.evict(&w.cached), "the waiting request holds rows that the engine may need");
    let [first, _second] = w.shares;
    drop(first);
    let (s, _, r) = w.client.await.unwrap();
    let took = w.since.elapsed();
    assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE, "{r}");
    // A second wait of its own would end after 3.3 s at the earliest.
    assert!(took >= wait && took < Duration::from_millis(3000), "{took:?}");
    assert!(w.f.seen().is_empty());
}

#[tokio::test]
async fn a_large_request_gives_back_its_turn_before_it_waits_for_pictures() {
    let Some(f) = fixture(|_| {}) else { return };
    // A field no route reads makes the body large without a long prompt.
    let padding = "x".repeat(9 << 20);
    let other = json!({"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": "hi"}], "padding": padding});
    for (path, mut body) in routes(&picture(320, 320, 17)) {
        body["padding"] = json!(padding);
        let all = f.st.picture_memory.take(u64::MAX, Duration::from_millis(100)).await.unwrap();
        let app = f.app.clone();
        let client = tokio::spawn(async move { post(&app, path, &body).await });
        // Its place is taken, and the turn is free again.
        let until = std::time::Instant::now() + Duration::from_secs(20);
        while (f.st.large_places.available_permits(), f.st.large_prep.available_permits()) != (7, 1) {
            assert!(std::time::Instant::now() < until, "{path}: the waiting request keeps the turn");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let next = tokio::time::timeout(Duration::from_secs(20), post(&f.app, "/v1/chat/completions", &other)).await;
        let (s, _, r) = next.expect("another large request waits behind the pictures");
        assert_eq!(s, StatusCode::OK, "{path}: {r}");
        assert!(!client.is_finished(), "{path}");
        drop(all);
        let (s, _, r) = client.await.unwrap();
        assert_eq!(s, StatusCode::OK, "{path}: {r}");
        assert_eq!(f.st.large_places.available_permits(), 8, "{path}");
        drop(f.seen());
    }
}
