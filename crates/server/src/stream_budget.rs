//! A per-stream budget of outstanding output bytes for the SSE routes.
//!
//! The route's generation task turns each engine event into one or more SSE events and queues them for the HTTP
//! body. When a client stays connected but stops reading, hyper stops polling the body and the queue grows with
//! every token (a token with top-20 logprobs is about 1.6 KB). [`channel`] makes that queue's sender and body a pair
//! that counts the bytes between them: [`SseTx::send_data`] and [`SseTx::send_event`] add each event's serialized
//! size, and polling [`SseBody`] subtracts it.
//!
//! When a send would take the outstanding bytes over the budget, the stream is over budget: the event is not
//! queued, the route's terminal events (one error event that names the budget, then the end of the stream, in the
//! route's own envelope) are queued past the budget, and every later send returns false. A false send is what the
//! routes already treat as a disconnected client, so `drive_full` cancels the request through its handle. Nothing
//! here waits: the check is one atomic add at send time, so the engine's poller and the GPU are never blocked.
//!
//! The size of an event is exact for its payload: the length of the JSON string the route built, plus the event
//! name, plus [`FRAME_OVERHEAD`] for the `data: ` and `\n\n` framing. Budget 0 turns the check off (the counts and
//! the high-water mark still run).

use std::convert::Infallible;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::task::{Context, Poll};

use axum::response::sse::Event;
use tokio::sync::mpsc;
use tokio_stream::Stream;

/// The default budget of one stream: 16 MiB. See SETTINGS.md (`stream_budget_bytes`) for the sizing.
pub const DEFAULT_STREAM_BUDGET_BYTES: usize = 16 << 20;

/// Bytes added to each event's data and name for the SSE framing (`event: `, `data: `, newlines).
pub const FRAME_OVERHEAD: usize = 16;

/// The budget: `DGX_STREAM_BUDGET_BYTES`, else [`DEFAULT_STREAM_BUDGET_BYTES`] (read once). 0: no budget.
pub fn stream_budget_bytes() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| dgx_model::env_setting("DGX_STREAM_BUDGET_BYTES", DEFAULT_STREAM_BUDGET_BYTES))
}

/// Process-wide counters of the budget, for `/metrics`.
struct Stats {
    high_water: AtomicUsize,
    cancelled: AtomicU64,
}

static STATS: Stats = Stats { high_water: AtomicUsize::new(0), cancelled: AtomicU64::new(0) };

/// Most outstanding bytes any stream has held since the process started.
pub fn high_water_bytes() -> usize {
    STATS.high_water.load(Ordering::Relaxed)
}

/// Streams cancelled for going over budget.
pub fn cancelled_total() -> u64 {
    STATS.cancelled.load(Ordering::Relaxed)
}

/// The `/metrics` lines of the budget.
pub fn metrics_text() -> String {
    format!(
        "# HELP dgx_stream_budget_bytes The per-stream budget of outstanding SSE output bytes (0: none).\n# TYPE dgx_stream_budget_bytes gauge\n\
         dgx_stream_budget_bytes {}\n\
         # HELP dgx_stream_outstanding_bytes_max Most bytes any one stream has had queued and unread.\n# TYPE dgx_stream_outstanding_bytes_max gauge\n\
         dgx_stream_outstanding_bytes_max {}\n\
         # HELP dgx_stream_budget_cancelled_total Streams cancelled because the client did not read within the budget.\n# TYPE dgx_stream_budget_cancelled_total counter\n\
         dgx_stream_budget_cancelled_total {}\n",
        stream_budget_bytes(),
        high_water_bytes(),
        cancelled_total()
    )
}

/// The route's terminal events for an over-budget stream, from the message and the number of events sent so far.
pub type Terminal = Box<dyn Fn(&str, u64) -> Vec<Event> + Send + Sync>;

struct Shared {
    limit: usize,
    outstanding: AtomicUsize,
    high_water: AtomicUsize,
    sent: AtomicU64,
    tripped: AtomicBool,
    terminal: Terminal,
}

/// An event with the bytes it was counted as (0: a terminal event, outside the budget).
type Item = (Event, usize);

/// The sending half: cloneable, one per task that writes to the stream.
#[derive(Clone)]
pub struct SseTx {
    tx: mpsc::UnboundedSender<Item>,
    sh: Arc<Shared>,
}

/// The receiving half, the body of the `Sse` response.
pub struct SseBody {
    rx: mpsc::UnboundedReceiver<Item>,
    sh: Arc<Shared>,
}

/// A stream with `limit` bytes of budget (0: none) whose over-budget ending is `terminal`.
pub fn channel(limit: usize, terminal: Terminal) -> (SseTx, SseBody) {
    let (tx, rx) = mpsc::unbounded_channel();
    let sh = Arc::new(Shared {
        limit,
        outstanding: AtomicUsize::new(0),
        high_water: AtomicUsize::new(0),
        sent: AtomicU64::new(0),
        tripped: AtomicBool::new(false),
        terminal,
    });
    (SseTx { tx, sh: sh.clone() }, SseBody { rx, sh })
}

impl SseTx {
    /// Queues an event with only data. False: the client is gone or the stream is over budget (stop generating).
    pub fn send_data(&self, data: String) -> bool {
        self.send(None, data)
    }

    /// Queues a named event. False as [`Self::send_data`].
    pub fn send_event(&self, name: &str, data: String) -> bool {
        self.send(Some(name), data)
    }

    fn send(&self, name: Option<&str>, data: String) -> bool {
        let sh = &self.sh;
        if sh.tripped.load(Ordering::Acquire) {
            return false;
        }
        let n = data.len() + name.map_or(0, str::len) + FRAME_OVERHEAD;
        let mut ev = Event::default();
        if let Some(name) = name {
            ev = ev.event(name);
        }
        let ev = ev.data(data);
        let now = sh.outstanding.fetch_add(n, Ordering::AcqRel) + n;
        sh.high_water.fetch_max(now, Ordering::Relaxed);
        STATS.high_water.fetch_max(now, Ordering::Relaxed);
        if sh.limit > 0 && now > sh.limit {
            sh.outstanding.fetch_sub(n, Ordering::AcqRel);
            self.trip();
            return false;
        }
        if self.tx.send((ev, n)).is_err() {
            sh.outstanding.fetch_sub(n, Ordering::AcqRel);
            return false;
        }
        sh.sent.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Marks the stream over budget, once: counts it and queues the terminal events outside the budget.
    fn trip(&self) {
        let sh = &self.sh;
        if sh.tripped.swap(true, Ordering::AcqRel) {
            return;
        }
        STATS.cancelled.fetch_add(1, Ordering::Relaxed);
        let msg = format!(
            "the stream's output budget of {} bytes was exceeded because the client is not reading fast enough; the request was cancelled (budget: DGX_STREAM_BUDGET_BYTES)",
            sh.limit
        );
        for ev in (sh.terminal)(&msg, sh.sent.load(Ordering::Relaxed)) {
            let _ = self.tx.send((ev, 0));
        }
    }

    /// Counts `held` bytes the route keeps for its next event (logprobs waiting for a chunk) with the queued ones:
    /// false, after the same over-budget ending as a send, when the two together pass the budget.
    pub fn check_held(&self, held: usize) -> bool {
        let sh = &self.sh;
        if sh.tripped.load(Ordering::Acquire) {
            return false;
        }
        if sh.limit > 0 && sh.outstanding.load(Ordering::Acquire) + held > sh.limit {
            self.trip();
            return false;
        }
        true
    }

    /// The client has gone (the body was dropped) or the stream went over budget.
    pub fn is_closed(&self) -> bool {
        self.tx.is_closed() || self.sh.tripped.load(Ordering::Acquire)
    }

    /// Resolves when the body is dropped.
    pub async fn closed(&self) {
        self.tx.closed().await
    }

    /// Most bytes this stream has had queued and unread.
    pub fn high_water(&self) -> usize {
        self.sh.high_water.load(Ordering::Relaxed)
    }

    /// Bytes queued and unread now.
    pub fn outstanding(&self) -> usize {
        self.sh.outstanding.load(Ordering::Acquire)
    }

    /// Events queued so far (not counting the terminal events of an over-budget ending).
    pub fn events_sent(&self) -> u64 {
        self.sh.sent.load(Ordering::Relaxed)
    }

    /// Whether the stream went over budget.
    pub fn over_budget(&self) -> bool {
        self.sh.tripped.load(Ordering::Acquire)
    }
}

impl Stream for SseBody {
    type Item = Result<Event, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match self.rx.poll_recv(cx) {
            Poll::Ready(Some((ev, n))) => {
                if n > 0 {
                    self.sh.outstanding.fetch_sub(n, Ordering::AcqRel);
                }
                Poll::Ready(Some(Ok(ev)))
            }
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }
}

/// What [`crate::api::until_closed`] waits on: a sender that reports when its receiver is dropped.
pub trait ClosedSignal {
    fn closed_signal(&self) -> impl Future<Output = ()> + Send;
}

impl<T: Send> ClosedSignal for mpsc::UnboundedSender<T> {
    fn closed_signal(&self) -> impl Future<Output = ()> + Send {
        self.closed()
    }
}

impl ClosedSignal for SseTx {
    fn closed_signal(&self) -> impl Future<Output = ()> + Send {
        self.closed()
    }
}

/// The over-budget ending of the OpenAI routes (chat and completions): an error event, then `[DONE]`.
pub fn openai_terminal() -> Terminal {
    Box::new(|msg, _| {
        let err = serde_json::json!({"error": {"message": msg, "type": "stream_budget_exceeded", "code": 408}});
        vec![Event::default().data(err.to_string()), Event::default().data("[DONE]")]
    })
}

/// The over-budget ending of `/v1/messages`: one `error` event (the Anthropic envelope).
pub fn anthropic_terminal() -> Terminal {
    Box::new(|msg, _| {
        let err = serde_json::json!({"type": "error", "error": {"type": "stream_budget_exceeded", "message": msg}});
        vec![Event::default().event("error").data(err.to_string())]
    })
}

/// The over-budget ending of `/v1/responses`: one `response.failed` event, numbered after the events sent so far.
/// `failed` is the response object (status `failed`) the route builds from its base.
pub fn responses_terminal(failed: impl Fn(&str) -> serde_json::Value + Send + Sync + 'static) -> Terminal {
    Box::new(move |msg, seq| {
        let ev = serde_json::json!({"type": "response.failed", "sequence_number": seq, "response": failed(msg)});
        vec![Event::default().event("response.failed").data(ev.to_string())]
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio_stream::StreamExt;

    fn tx_body(limit: usize) -> (SseTx, SseBody) {
        channel(limit, openai_terminal())
    }

    #[test]
    fn counts_exact_bytes_and_subtracts_on_poll() {
        let (tx, mut body) = tx_body(0);
        assert!(tx.send_data("x".repeat(100)));
        assert!(tx.send_event("ping", "{}".into()));
        assert_eq!(tx.outstanding(), 100 + FRAME_OVERHEAD + 2 + 4 + FRAME_OVERHEAD);
        let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
        rt.block_on(async {
            body.next().await.unwrap().unwrap();
            body.next().await.unwrap().unwrap();
        });
        assert_eq!(tx.outstanding(), 0);
        assert_eq!(tx.high_water(), 100 + FRAME_OVERHEAD + 2 + 4 + FRAME_OVERHEAD);
    }

    #[test]
    fn over_budget_ends_with_one_error_then_done_and_refuses_more() {
        let (tx, mut body) = tx_body(1000);
        let mut ok = 0;
        while tx.send_data("y".repeat(300)) {
            ok += 1;
            assert!(ok < 100, "never tripped");
        }
        assert!(tx.over_budget() && tx.is_closed());
        assert_eq!(ok, 3, "3 x 316 = 948 fits, the 4th crosses 1000");
        // Later sends, including the route's own terminal events, are refused: no second error.
        assert!(!tx.send_data("[DONE]".into()));
        assert!(!tx.send_event("error", "{}".into()));
        drop(tx);
        let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
        let n = rt.block_on(async {
            let mut n = 0;
            while body.next().await.is_some() {
                n += 1;
            }
            n
        });
        assert_eq!(n, 3 + 2, "three events, one error event, [DONE], then the end");
    }

    #[test]
    fn held_bytes_count_with_the_queued_ones() {
        let (tx, mut body) = tx_body(1000);
        assert!(tx.send_data("a".repeat(300)));
        assert!(tx.check_held(600), "316 queued + 600 held fits");
        assert!(!tx.over_budget());
        assert!(!tx.check_held(700), "316 + 700 passes 1000");
        assert!(tx.over_budget() && tx.is_closed());
        assert!(!tx.check_held(0) && !tx.send_data("b".into()), "refused after the ending");
        drop(tx);
        let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
        let n = rt.block_on(async {
            let mut n = 0;
            while body.next().await.is_some() {
                n += 1;
            }
            n
        });
        assert_eq!(n, 1 + 2, "the queued event, one error event, [DONE]");
        // Budget 0: held bytes are never refused.
        let (tx, _b) = tx_body(0);
        assert!(tx.check_held(usize::MAX / 2));
    }

    #[test]
    fn budget_zero_never_trips_and_dropped_body_is_a_closed_client() {
        let (tx, body) = tx_body(0);
        for _ in 0..1000 {
            assert!(tx.send_data("z".repeat(10_000)));
        }
        assert!(!tx.over_budget());
        drop(body);
        assert!(tx.is_closed());
        assert!(!tx.send_data("late".into()));
        assert_eq!(tx.outstanding(), 1000 * (10_000 + FRAME_OVERHEAD), "a refused send leaves the count as it was");
    }
}
