//! The per-stream output budget with the mock engine: a paused reader is cancelled at its budget while healthy
//! readers finish, and a client that disconnects (while queued, during decode) leaves nothing running. CPU only.
//!
//! The producer below does what a route's generation task does with `drive_stream`: each engine token becomes one
//! SSE event of the size a token with top-20 logprobs has, and a refused send cancels the request through its handle.

use std::sync::Arc;
use std::time::{Duration, Instant};

use dgx_server::engine::{Engine, EngineEvent, GenerateRequest, QueueLimits, SamplingParams, TokenLogprobs};
use dgx_server::mock::{MockConfig, MockEngine, MockMode};
use dgx_server::stream_budget::{FRAME_OVERHEAD, SseBody, SseTx, channel, openai_terminal};
use serde_json::json;
use tokio_stream::StreamExt;

const IM_END: u32 = 99_999;

fn engine(tokens: usize, lanes: Option<usize>, delay: Duration) -> Arc<MockEngine> {
    MockEngine::new(MockConfig {
        mode: MockMode::Script(Arc::new(move |_: &[u32]| (1..=tokens as u32).collect())),
        per_token_delay: delay,
        im_start: 1,
        im_end: IM_END,
        user_header: vec![],
        lanes,
        queue: QueueLimits::default(),
    })
}

fn request(max_tokens: u32) -> GenerateRequest {
    GenerateRequest { prompt: vec![1, 2, 3], params: SamplingParams { max_tokens, logprobs: Some(20), ..SamplingParams::default() }, grammar: None }
}

/// The data of a chat chunk carrying one token's top-20 logprobs, as `chat_logprobs` builds it.
fn chunk_data(id: u32, l: &TokenLogprobs) -> String {
    let top: Vec<_> = l.top.iter().map(|(t, lp)| json!({"token": format!("tok{t}"), "logprob": lp, "bytes": format!("tok{t}").as_bytes()})).collect();
    json!({"id": "chatcmpl-x", "object": "chat.completion.chunk", "created": 0, "model": "m",
           "choices": [{"index": 0, "delta": {"content": "x"}, "logprobs": {"content": [{"token": format!("tok{id}"), "logprob": l.logprob,
           "bytes": [1, 2], "top_logprobs": top}]}, "finish_reason": null}]})
    .to_string()
}

/// A route's generation task: engine tokens in, SSE events out. Returns the tokens it forwarded.
async fn produce(engine: Arc<MockEngine>, max_tokens: u32, tx: SseTx) -> usize {
    let mut handle = engine.submit(request(max_tokens)).unwrap();
    let mut n = 0;
    while let Some(ev) = handle.next().await {
        match ev {
            EngineEvent::Token { id, logprobs } => {
                let l = logprobs.expect("logprobs were asked for");
                if !tx.send_data(chunk_data(id, &l)) {
                    handle.cancel();
                    break;
                }
                n += 1;
            }
            _ => break,
        }
    }
    if !tx.is_closed() {
        tx.send_data("[DONE]".into());
    }
    n
}

async fn drain(mut body: SseBody) -> usize {
    let mut n = 0;
    while body.next().await.is_some() {
        n += 1;
    }
    n
}

async fn until(what: &str, mut ok: impl FnMut() -> bool) {
    let t = Instant::now();
    while !ok() {
        assert!(t.elapsed() < Duration::from_secs(10), "timed out waiting for {what}");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

#[test]
fn a_top20_logprobs_event_is_about_1_6_kilobytes() {
    // Measured 12-17: 1,655 bytes with framing (seven-character tokens, their bytes as JSON integer arrays).
    let l = TokenLogprobs { logprob: -0.1, top: (0..20).map(|i| (1000 + i, -(i as f32))).collect() };
    let n = chunk_data(5, &l).len() + FRAME_OVERHEAD;
    assert!((1_400..2_000).contains(&n), "{n} bytes");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn paused_reader_is_cancelled_at_its_budget_while_healthy_readers_finish() {
    let limit = 256 * 1024;
    let eng = engine(100_000, None, Duration::ZERO);
    // Seven healthy readers: 1,500 tokens each (about 5 MB of events), drained as they arrive. Their budget is
    // above all they could ever queue, so a slow scheduling turn cannot trip them.
    let healthy_limit = 8 << 20;
    let mut healthy = Vec::new();
    for _ in 0..7 {
        let (tx, body) = channel(healthy_limit, openai_terminal());
        let reader = tokio::spawn(drain(body));
        let e = eng.clone();
        healthy.push((tokio::spawn(async move { (produce(e, 1_500, tx.clone()).await, tx.over_budget(), tx.high_water()) }), reader));
    }
    // One paused reader: asks for 100,000 tokens (about 300 MB of events) and never polls its body.
    let (ptx, pbody) = channel(limit, openai_terminal());
    let paused = {
        let (e, tx) = (eng.clone(), ptx.clone());
        tokio::spawn(async move { produce(e, 100_000, tx).await })
    };

    let forwarded = paused.await.unwrap();
    assert!(ptx.over_budget(), "the paused stream went over budget");
    assert!(forwarded < 200, "cancelled after {forwarded} tokens (about {} fit)", limit / 3_000);
    assert!(ptx.high_water() <= limit + 8_192, "high water {} is the budget plus the one event that crossed it", ptx.high_water());
    assert!(dgx_server::stream_budget::cancelled_total() >= 1);
    // The engine request stopped: nothing is running once the healthy ones are done too.
    for (producer, reader) in healthy {
        let (n, over, high) = producer.await.unwrap();
        assert_eq!(n, 1_500, "a healthy stream got every token");
        assert!(!over && high < healthy_limit, "a healthy stream stayed in its budget ({high} bytes)");
        assert_eq!(reader.await.unwrap(), 1_500 + 1, "its reader saw every token event and the end");
    }
    until("the paused request to stop", || eng.running() == 0).await;
    // The paused body, read at last: its backlog, then the error event and [DONE], then the end.
    let sent = ptx.events_sent() as usize;
    drop(ptx);
    assert_eq!(drain(pbody).await, sent + 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_disconnect_during_decode_stops_the_request() {
    let eng = engine(100_000, None, Duration::from_micros(200));
    let (tx, body) = channel(16 << 20, openai_terminal());
    let t = tokio::spawn(produce(eng.clone(), 100_000, tx));
    until("the request to start", || eng.running() == 1).await;
    drop(body);
    let forwarded = t.await.unwrap();
    assert!(forwarded < 100_000);
    until("the request to stop", || eng.running() == 0).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_disconnect_while_queued_leaves_the_queue_empty_and_the_running_request_alone() {
    let eng = engine(100_000, Some(1), Duration::from_micros(200));
    let (tx1, body1) = channel(16 << 20, openai_terminal());
    let first = tokio::spawn(produce(eng.clone(), 100_000, tx1));
    until("the first request to run", || eng.running() == 1).await;
    // The second waits for the only lane (the prefill stage of a real engine: no token yet).
    let (tx2, body2) = channel(16 << 20, openai_terminal());
    let second = tokio::spawn(produce(eng.clone(), 100_000, tx2));
    until("the second request to queue", || eng.waiting() == 1).await;
    drop(body2);
    second.abort();
    let _ = second.await;
    until("the queue to empty", || eng.waiting() == 0).await;
    assert_eq!(eng.running(), 1, "the running request was not touched");
    drop(body1);
    let _ = first.await;
    until("the first request to stop", || eng.running() == 0).await;
}

/// The old behaviour, as a self-contained copy: an unbounded queue in front of a reader that never polls takes
/// every event, so memory grows with the completion. The budgeted channel stops at its limit.
#[test]
fn the_old_unbounded_queue_grows_without_bound_and_the_budgeted_one_does_not() {
    let l = TokenLogprobs { logprob: -0.1, top: (0..20).map(|i| (1000 + i, -(i as f32))).collect() };
    let data = chunk_data(5, &l);
    let (old_tx, _old_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
    let mut old_bytes = 0usize;
    for _ in 0..20_000 {
        old_bytes += data.len();
        old_tx.send(data.clone()).unwrap();
    }
    let limit = 1 << 20;
    assert_eq!(old_bytes, 20_000 * data.len(), "the old queue refused nothing");
    assert!(old_bytes > 16 * limit, "20,000 events queued without a refusal: {old_bytes} bytes");

    let (tx, _body) = channel(limit, openai_terminal());
    let mut accepted = 0;
    for _ in 0..20_000 {
        if tx.send_data(data.clone()) {
            accepted += 1;
        }
    }
    assert!(accepted > 0 && accepted <= limit / data.len() && tx.over_budget(), "{accepted} events accepted under {limit} bytes");
    assert!(tx.outstanding() <= limit);
}
