//! The server's parts that differ for Muse Glimmer. Compiled only with `DGX_MODEL=muse`.

use std::sync::Arc;
use std::time::Duration;

use crate::engine::QueueLimits;
use crate::mock::{MockConfig, MockEngine, MockMode};
use crate::parser::ParseOptions;
use crate::parser_muse::{MuseGrammar, StreamParser, Zone};
use crate::stop::{Piece, StopFilter};
use crate::tokenizer::Tokenizer;
use serde_json::Value;

// ── the generation driver ────────────────────────────────────────────────────

/// What the driver of a chat request (`api::drive_inner`) does for Muse only. `/v1/completions` returns raw text and has
/// none of it.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Chat {
    /// The request hides reasoning: no token before the answer, and none of a later thinking message, has a logprobs entry.
    pub(crate) hide_before_answer: bool,
    /// The request allows one call and the model chooses whether to call: the first tool message ends the generation.
    pub(crate) one_call: bool,
}

/// What one token does to the driver's output.
#[derive(Debug, Default)]
pub(crate) struct Step {
    /// The pieces now safe to release, in the order generated.
    pub(crate) released: Vec<Piece>,
    /// This token has no logprobs entry.
    pub(crate) hide: bool,
    /// The tokens held until now were the header: none of them has a logprobs entry.
    pub(crate) hide_held: bool,
    /// The one call that the request allows is complete: the generation ends.
    pub(crate) call_done: bool,
}

/// Where each generated token stands in the answer, as a second parser without tools tells it. A stop string applies to
/// the bodies of commentary, user and tool messages only: reasoning passes the stop filter by, and a header or a special
/// token is never matched. So a stop string does not reach from one message into the next.
///
/// A header that the model writes inside a body (` to=NAME` right before `<|message|>`) is known as one only at that
/// token. Until then it is body text, and a stop string can match it.
pub(crate) struct Zones {
    chat: Chat,
    /// The request's tools, as the reply's parser has them.
    tools: Vec<Value>,
    parser: StreamParser,
    /// The first header's pieces while the text may still be an answer without one. For each: it is a special token, and
    /// it came before `min_tokens`.
    head: Vec<(Piece, bool, bool)>,
    /// A body other than reasoning has begun.
    answered: bool,
}

/// `piece` through the stop filter; `early`: it came before `min_tokens`, so nothing is matched in it.
fn filtered(filter: &mut StopFilter, piece: Piece, marker: bool, early: bool) -> Vec<Piece> {
    if early { filter.pass(piece) } else { filter.push(piece, marker) }
}

impl Zones {
    pub(crate) fn new(chat: Chat, tools: Vec<Value>) -> Self {
        Zones { chat, tools, parser: StreamParser::new(ParseOptions::default()), head: Vec::new(), answered: false }
    }

    /// Takes one token: `piece` is its text, `special` says that it is a special token, `early` that it came before
    /// `min_tokens`.
    pub(crate) fn push(&mut self, g: &MuseGrammar, filter: &mut StopFilter, piece: Piece, id: u32, special: bool, early: bool) -> Step {
        let calls = self.parser.call_count();
        let delta = self.parser.push_token(g, id, &piece.text);
        let zone = self.parser.zone();
        let mut step = Step::default();
        if self.chat.one_call {
            // A second call in the same message: the piece that opens it is not released.
            if calls > 0 && self.parser.in_call() {
                step.call_done = true;
                return step;
            }
            step.call_done = self.parser.call_count() > 0 && !self.parser.in_tool_message();
        }
        if zone == Zone::Undecided {
            self.head.push((piece, special, early));
            return step;
        }
        // Text that ends a wait for the header, or an end token that turns it into content, makes the held text the answer.
        let held_answer = !self.head.is_empty() && (delta.content.is_some() || (zone == Zone::Text && !special));
        let shown = self.answered || held_answer || (zone == Zone::Text && !special);
        self.answered |= held_answer || zone == Zone::Text;
        // Thinking can also follow a commentary message.
        step.hide = self.chat.hide_before_answer && (!shown || zone == Zone::Reasoning);
        if held_answer {
            for (p, marker, early) in std::mem::take(&mut self.head) {
                step.released.extend(filtered(filter, p, marker, early));
            }
            if filter.matched.is_some() {
                return step;
            }
        } else if !self.head.is_empty() {
            step.released.extend(std::mem::take(&mut self.head).into_iter().map(|(p, _, _)| p));
            step.hide_held = self.chat.hide_before_answer;
        }
        if zone == Zone::Reasoning {
            filter.thought();
        }
        if special || zone != Zone::Text {
            step.released.extend(filter.end_message());
            step.released.push(piece);
        } else {
            step.released.extend(filtered(filter, piece, false, early));
        }
        step
    }

    /// The end of an output that no token decides, with the text that the detokenizer still holds (empty: none). A first
    /// header still waited for was cut: its pieces pass the stop filter by, as a header's do. `tail` can still make it
    /// the answer, as a character cut in the middle does, and so can the end itself ([`StreamParser::is_an_answer`]).
    pub(crate) fn tail(&mut self, g: &MuseGrammar, filter: &mut StopFilter, tail: Piece) -> Step {
        if !self.head.is_empty() {
            self.parser.push_text(g, &tail.text);
        }
        let zone = match self.parser.zone() {
            Zone::Undecided if self.parser.is_an_answer(&self.tools) => Zone::Text,
            zone => zone,
        };
        let mut step = Step::default();
        if zone == Zone::Undecided {
            step.released.extend(std::mem::take(&mut self.head).into_iter().map(|(p, _, _)| p));
            step.hide_held = self.chat.hide_before_answer;
            if !tail.text.is_empty() {
                step.released.push(tail);
            }
            return step;
        }
        for (p, marker, early) in std::mem::take(&mut self.head) {
            step.released.extend(filtered(filter, p, marker, early));
        }
        if tail.text.is_empty() || filter.matched.is_some() {
        } else if zone == Zone::Text {
            step.released.extend(filter.push(tail, false));
        } else {
            step.released.extend(filter.end_message());
            step.released.push(tail);
        }
        step
    }
}

/// The generated tokens before the `<|eom|>` that ends the first message to `self`, or before the `<|message|>` of a
/// header written inside it. All of them when it never ended so (as for Qwen's thinking that never closed); 0 when no
/// message to `self` was read.
pub(crate) fn reasoning_tokens(g: &MuseGrammar, tok: &Tokenizer, ids: &[u32]) -> usize {
    let (eom, message) = (tok.token_to_id("<|eom|>"), tok.token_to_id("<|message|>"));
    let mut parser = StreamParser::new(ParseOptions::default());
    let mut reasoned = false;
    for (i, &id) in ids.iter().enumerate() {
        parser.push_token(g, id, &tok.decode(&[id]));
        if parser.in_reasoning() {
            reasoned = true;
        } else if reasoned && (Some(id) == eom || Some(id) == message) {
            return i;
        }
    }
    if reasoned { ids.len() } else { 0 }
}

// ── the mock engine ──────────────────────────────────────────────────────────

/// [`crate::mock_engine_queued`] for Muse's turns, `<|start|>user<|message|>...<|eot|>`.
pub fn mock_engine_queued(tok: &Tokenizer, mode: MockMode, per_token_delay: Duration, lanes: Option<usize>, queue: QueueLimits) -> anyhow::Result<Arc<MockEngine>> {
    let id = |name: &str| tok.token_to_id(name).ok_or_else(|| anyhow::anyhow!("no {name}"));
    let mut user_header = tok.encode("user");
    user_header.push(id("<|message|>")?);
    Ok(MockEngine::new(MockConfig { mode, per_token_delay, im_start: id("<|start|>")?, im_end: tok.im_end, user_header, lanes, queue }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser_muse::STOP_MATCHED;
    use crate::vision::VisionConfig;

    const TEXT: u32 = 0;
    const START: u32 = 1;
    const MESSAGE: u32 = 2;
    const EOM: u32 = 3;
    const EOT: u32 = 4;
    const END: u32 = 5;

    /// The token of a sample's piece: a protocol spelling has its id, anything else is text.
    fn id_of(piece: &str) -> u32 {
        match piece {
            "<|start|>" => START,
            "<|message|>" => MESSAGE,
            "<|eom|>" => EOM,
            "<|eot|>" => EOT,
            _ => TEXT,
        }
    }

    /// What a chat request's driver releases for the tokens `pieces` under `stops`.
    struct Run {
        /// The answer that the reply's parser makes of it, as the client reads it.
        content: Option<String>,
        /// The released text without the special tokens.
        text: String,
        matched: Option<String>,
        /// The pieces that keep a logprobs entry.
        logged: Vec<String>,
        /// The number of the token that ended a one-call request.
        call_done: Option<usize>,
    }

    fn run(chat: Chat, stops: &[&str], pieces: &[&str]) -> Run {
        run_with(Vec::new(), chat, stops, pieces)
    }

    fn run_with(tools: Vec<Value>, chat: Chat, stops: &[&str], pieces: &[&str]) -> Run {
        let g = MuseGrammar::from_ids([START, MESSAGE, EOM, EOT, END], [START, MESSAGE, EOM, EOT, END]);
        let mut filter = StopFilter::new(stops.iter().map(|s| s.to_string()).collect(), false);
        let mut zones = Zones::new(chat, tools.clone());
        // As the driver: one entry for each token not yet released.
        let mut entries: std::collections::VecDeque<bool> = Default::default();
        let (mut released, mut logged, mut call_done) = (Vec::new(), Vec::new(), None);
        let mut give = |pieces: Vec<Piece>, entries: &mut std::collections::VecDeque<bool>| {
            for p in pieces {
                if p.id.is_some() && entries.pop_front() == Some(true) {
                    logged.push(p.text.clone());
                }
                released.push(p);
            }
        };
        for (n, piece) in pieces.iter().enumerate() {
            let id = id_of(piece);
            entries.push_back(true);
            let step = zones.push(&g, &mut filter, Piece { id: Some(id), text: piece.to_string() }, id, id != TEXT, false);
            if step.hide_held {
                entries.iter_mut().for_each(|e| *e = false);
            }
            if step.hide && let Some(e) = entries.back_mut() {
                *e = false;
            }
            give(step.released, &mut entries);
            if step.call_done {
                call_done = Some(n);
            }
            if filter.matched.is_some() || call_done.is_some() {
                break;
            }
        }
        if filter.matched.is_none() {
            let mut last = zones.tail(&g, &mut filter, Piece { id: None, text: String::new() });
            if last.hide_held {
                entries.iter_mut().for_each(|e| *e = false);
            }
            last.released.extend(filter.flush());
            give(last.released, &mut entries);
        }
        let text = released.iter().filter(|p| p.id.is_none_or(|i| i == TEXT)).map(|p| p.text.as_str()).collect();
        // As the routes: every released piece, then the mark of a stop string, then the end.
        let mut reply = StreamParser::new(ParseOptions { no_tools: tools.is_empty(), tools, ..ParseOptions::default() });
        for p in &released {
            match p.id {
                Some(id) => reply.push_token(&g, id, &p.text),
                None => reply.push_text(&g, &p.text),
            };
        }
        if filter.matched.is_some() {
            reply.push_token(&g, STOP_MATCHED, "");
        }
        reply.finish(&g, "");
        Run { content: reply.result().content, text, matched: filter.matched.clone(), logged, call_done }
    }

    const REASONED: [&str; 11] =
        [" to=self", "<|message|>", "the user", "<|eom|>", "<|start|>", "assistant to=user", "<|message|>", "the", " user", " asks", "<|eot|>"];

    #[test]
    fn a_stop_string_matches_no_header_no_special_token_and_no_reasoning() {
        // Each stands in a header or a special token, and nowhere in the answer's body.
        for stop in ["to=", "self", "assistant", "eom", "eot", "<|", "|>"] {
            let r = run(Chat::default(), &[stop], &REASONED);
            assert_eq!((r.matched, r.text.as_str()), (None, " to=selfthe userassistant to=userthe user asks"), "{stop:?}");
        }
        // "user" stands in the reasoning, the header and the body: the body's is the one.
        let r = run(Chat::default(), &["user"], &REASONED);
        assert_eq!((r.matched.as_deref(), r.text.as_str()), (Some("user"), " to=selfthe userassistant to=userthe "));
    }

    #[test]
    fn a_stop_string_of_blanks_waits_for_the_answer_only_after_reasoning() {
        let thought = [" to=self", "<|message|>", "r", "<|eom|>", "<|start|>", "assistant to=user", "<|message|>", "\n\n", "One", "\n\n", "Two"];
        assert!(run(Chat::default(), &["\n\n"], &thought).text.ends_with("\n\nOne"));
        let r = run(Chat::default(), &["\n\n"], &["\n\n", "One"]);
        assert_eq!((r.matched.as_deref(), r.text.as_str()), (Some("\n\n"), ""));
    }

    #[test]
    fn a_header_still_waited_for_is_the_answer_only_with_an_end_token() {
        let r = run(Chat::default(), &["to"], &["to", "<|eot|>"]);
        assert_eq!((r.matched.as_deref(), r.text.as_str()), (Some("to"), ""));
        let r = run(Chat::default(), &["zz"], &["to", "<|eot|>"]);
        assert_eq!((r.matched, r.text.as_str()), (None, "to"));
        // Without one it is a cut header: no stop string is matched in it, and a request that hides reasoning logs none of
        // it. (The reply's parser drops it.)
        let r = run(Chat::default(), &["to"], &["to"]);
        assert_eq!((r.matched, r.logged), (None, vec!["to".to_string()]));
        let hiding = Chat { hide_before_answer: true, ..Chat::default() };
        assert_eq!(run(hiding, &[], &["to"]).logged, Vec::<String>::new());
    }

    #[test]
    fn a_held_text_with_white_space_in_its_name_is_the_answer_at_the_end() {
        let pieces = ["to=", "1", "\n", "hello", " world"];
        let hiding = Chat { hide_before_answer: true, ..Chat::default() };
        for chat in [Chat::default(), hiding] {
            // The end shows that the text is the answer: it is returned, and each token has its logprobs entry.
            let r = run(chat, &[], &pieces);
            assert_eq!((r.matched, r.content.as_deref()), (None, Some("to=1\nhello world")));
            assert_eq!(r.logged, pieces);
            // A stop string is matched in it, and the text before it stays.
            let r = run(chat, &["hello"], &pieces);
            assert_eq!((r.matched.as_deref(), r.content.as_deref()), (Some("hello"), Some("to=1\n")));
            assert_eq!(r.logged, ["to=", "1", "\n"]);
            // One that the end cuts short is text.
            let r = run(chat, &["world!"], &pieces);
            assert_eq!((r.matched, r.content.as_deref()), (None, Some("to=1\nhello world")));
        }
    }

    #[test]
    fn a_cut_header_with_the_name_of_an_offered_tool_stays_a_header() {
        let tool = |name: &str| serde_json::json!({"type": "function", "function": {"name": name, "parameters": {}}});
        let pieces = [" to=", "get", " weather"];
        let hiding = Chat { hide_before_answer: true, ..Chat::default() };
        // No stop string is matched in it, no token of it is logged for a request that hides reasoning, and the reply has none of it.
        let r = run_with(vec![tool("get weather now")], hiding, &["weather"], &pieces);
        assert_eq!((r.matched, r.content, r.logged), (None, None, Vec::new()));
        // The same text is the answer when no offered tool has such a name.
        let r = run_with(vec![tool("get_weather")], hiding, &["weather"], &pieces);
        assert_eq!((r.matched.as_deref(), r.content.as_deref()), (Some("weather"), Some(" to=get ")));
    }

    #[test]
    fn a_request_that_hides_reasoning_logs_nothing_before_the_answer() {
        let chat = Chat { hide_before_answer: true, ..Chat::default() };
        assert_eq!(run(chat, &[], &REASONED).logged, ["the", " user", " asks", "<|eot|>"]);
        assert_eq!(run(chat, &[], &["Hello", " you", "<|eot|>"]).logged, ["Hello", " you", "<|eot|>"]);
        assert_eq!(run(chat, &[], &["to", "<|eot|>"]).logged, ["to", "<|eot|>"]);
        assert_eq!(run(chat, &[], &[" to=self", "<|message|>", "cut"]).logged, Vec::<String>::new());
        assert_eq!(run(Chat::default(), &[], &REASONED).logged.len(), REASONED.len());
        // Thinking behind a commentary message is hidden too, the messages around it are not.
        let later = [" to=commentary", "<|message|>", "I look.", "<|eom|>", "<|start|>", "assistant to=self", "<|message|>", "a secret", "<|eom|>", "<|start|>", "assistant to=user", "<|message|>", "Hi", "<|eot|>"];
        let logged = run(chat, &[], &later).logged;
        assert!(logged.iter().any(|x| x == "I look.") && logged.iter().any(|x| x == "Hi"), "{logged:?}");
        assert!(!logged.iter().any(|x| x.contains("secret")), "{logged:?}");
    }

    #[test]
    fn a_one_call_request_ends_with_its_first_tool_message() {
        let one = Chat { one_call: true, ..Chat::default() };
        let call = "<atem:invoke name=\"f\">\n</atem:invoke>";
        let two_messages = [" to=f", "<|message|>", call, "<|eom|>", "<|start|>", "assistant to=f", "<|message|>", call, "<|eot|>"];
        assert_eq!(run(one, &[], &two_messages).call_done, Some(3));
        assert_eq!(run(Chat::default(), &[], &two_messages).call_done, None);
        // A second call in the same message is not released.
        let one_message = [" to=f", "<|message|>", call, "\n", "<atem:", "invoke name=\"", "g\">", "</atem:invoke>", "<|eot|>"];
        let r = run(one, &[], &one_message);
        assert_eq!(r.call_done, Some(5));
        assert!(r.text.ends_with("</atem:invoke>\n<atem:"), "{:?}", r.text);
    }

    #[test]
    fn reasoning_tokens_end_at_the_eom_of_a_self_message() {
        let Some(dir) = dgx_model::default_checkpoint_dir().filter(|d| d.join("tokenizer.json").exists()) else {
            return eprintln!("no checkpoint; skipped");
        };
        let tok = Tokenizer::from_file(&dir.join("tokenizer.json")).unwrap();
        let g = MuseGrammar::new(&tok).unwrap();
        let before = " to=self<|message|>I plan.";
        let reply = tok.encode(&format!("{before}<|eom|><|start|>assistant to=user<|message|>Hi<|eot|>"));
        assert_eq!(reasoning_tokens(&g, &tok, &reply), tok.encode(before).len());
        // A reply cut inside its reasoning, or ended there.
        for open in [before.to_string(), format!("{before}<|eot|>")] {
            let ids = tok.encode(&open);
            assert_eq!(reasoning_tokens(&g, &tok, &ids), ids.len(), "{open:?}");
        }
        // No message to self.
        for none in [" to=commentary<|message|>I plan.<|eom|><|start|>assistant to=user<|message|>Hi<|eot|>", " to=se", "Hi<|eot|>"] {
            assert_eq!(reasoning_tokens(&g, &tok, &tok.encode(none)), 0, "{none:?}");
        }
    }

    #[test]
    fn image_input_starts_and_a_larger_picture_limit_does_not() {
        let Some(dir) = dgx_model::default_checkpoint_dir().filter(|d| d.join("tokenizer.json").exists()) else {
            return eprintln!("no checkpoint; skipped");
        };
        let tok = Tokenizer::from_file(&dir.join("tokenizer.json")).unwrap();
        let engine = crate::mock_engine(&tok, MockMode::Echo { eos_after_echo: true }, Duration::ZERO).unwrap();
        let vision = VisionConfig { enabled: true, ..VisionConfig::default() };
        assert!(crate::app_state(&dir, engine.clone(), "m", 4096).unwrap().vision.is_none());
        assert!(crate::app_state_with_vision(&dir, engine.clone(), "m", 4096, vision).unwrap().vision.is_some());
        let larger = VisionConfig { max_image_pixels: vision.max_image_pixels + 1, ..vision };
        let e = crate::app_state_with_vision(&dir, engine, "m", 4096, larger).err().expect("refused").to_string();
        assert!(!e.contains('\n') && e.contains("--vision-max-image-pixels") && e.contains("4,096 image tokens"), "{e}");
    }
}

/// What the routes note in a request's [`crate::engine::Shown`], token by token. Without the checkpoint's tokenizer the tests
/// of the routes return early with a note.
#[cfg(test)]
mod shown_tests {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};

    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use axum::response::Response;
    use serde_json::{Value, json};
    use tokio::sync::mpsc;
    use tower::ServiceExt;

    use super::*;
    use crate::engine::{Engine, EngineEvent, FinishReason, GenerateRequest, RequestHandle, RequestId, Shown};

    const Y: bool = true;
    const N: bool = false;

    type Given = (mpsc::UnboundedSender<EngineEvent>, Arc<Shown>);

    /// An engine whose tokens the test sends itself.
    #[derive(Default)]
    struct ByHand {
        next_id: AtomicU64,
        given: Mutex<Option<Given>>,
    }

    impl Engine for ByHand {
        fn submit(self: Arc<Self>, _req: GenerateRequest) -> anyhow::Result<RequestHandle> {
            let (tx, rx) = mpsc::unbounded_channel();
            let id = self.next_id.fetch_add(1, Ordering::Relaxed);
            let handle = RequestHandle::new(id, rx, self.clone());
            *self.given.lock().unwrap() = Some((tx, handle.shown()));
            Ok(handle)
        }
        fn cancel(&self, _id: RequestId) {}
        fn running(&self) -> usize {
            0
        }
        fn describe(&self) -> String {
            "by-hand".into()
        }
    }

    struct Rig {
        tok: Tokenizer,
        engine: Arc<ByHand>,
        app: axum::Router,
    }

    async fn until(what: &str, done: impl Fn() -> bool) {
        for _ in 0..10_000 {
            if done() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        panic!("{what}: not after 10 s");
    }

    impl Rig {
        fn new() -> Option<Self> {
            let Some(dir) = dgx_model::default_checkpoint_dir().filter(|d| d.join("tokenizer.json").exists()) else {
                eprintln!("no checkpoint; skipped");
                return None;
            };
            let engine = Arc::new(ByHand::default());
            let app = crate::api::router(crate::app_state(&dir, engine.clone(), "m", 4096).unwrap());
            Some(Rig { tok: Tokenizer::from_file(&dir.join("tokenizer.json")).unwrap(), engine, app })
        }

        /// Sends a request to `path`, and gives its engine side when it has been submitted.
        async fn ask(&self, path: &str, body: Value) -> (Given, tokio::task::JoinHandle<Response>) {
            let req = Request::post(path).header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
            let app = self.app.clone();
            // The task keeps the response, so a stream's client stays.
            let reply = tokio::spawn(async move { app.oneshot(req).await.unwrap() });
            until("submitted", || self.engine.given.lock().unwrap().is_some()).await;
            let given = self.engine.given.lock().unwrap().take().unwrap();
            (given, reply)
        }

        /// Streams `text`, whose parts say whether each of their tokens shows the client something.
        async fn check(&self, path: &str, body: Value, text: &[(&str, bool)]) {
            let ids: Vec<(u32, bool)> = text.iter().flat_map(|(part, shows)| self.tok.encode(part).into_iter().map(|id| (id, *shows))).collect();
            self.check_ids(path, body, &ids).await;
        }

        async fn check_ids(&self, path: &str, mut body: Value, ids: &[(u32, bool)]) {
            body["stream"] = json!(true);
            let ((tx, cell), reply) = self.ask(path, body.clone()).await;
            until("streams", || cell.look().is_some()).await;
            assert_eq!(cell.look(), Some((0, 0)), "{path}: nothing yet");
            let (mut got, mut last) = (Vec::new(), 0);
            for (n, &(id, _)) in (1u32..).zip(ids) {
                tx.send(EngineEvent::Token { id, logprobs: None }).unwrap();
                until("handled", || cell.look().is_some_and(|(handled, _)| handled == n)).await;
                let (_, seen) = cell.look().unwrap();
                assert!(seen == n || seen == last, "{path}: token {n}, seen {seen} after {last}");
                last = seen;
                got.push(seen == n);
            }
            let want: Vec<bool> = ids.iter().map(|&(_, shows)| shows).collect();
            let names: Vec<String> = ids.iter().map(|&(id, _)| self.tok.decode(&[id])).collect();
            assert_eq!(got, want, "{path} {body}: {names:?}");
            assert_eq!(reply.await.unwrap().status(), StatusCode::OK);
        }
    }

    fn chat() -> Value {
        json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 200})
    }

    fn raw() -> Value {
        json!({"prompt": "hi", "max_tokens": 200})
    }

    #[test]
    fn a_token_counts_as_seen_only_when_text_went_out_with_it() {
        let c = Shown::default();
        c.text();
        c.handled(1);
        assert_eq!(c.look(), None, "the request does not stream");
        c.streams();
        assert_eq!(c.look(), Some((1, 1)));
        c.handled(2);
        assert_eq!(c.look(), Some((2, 1)));
        c.text();
        assert_eq!(c.look(), Some((2, 1)), "the token is not handled yet");
        c.handled(3);
        assert_eq!(c.look(), Some((3, 3)));
    }

    /// The header, with which the chat route sends its role chunk, and the end tokens show nothing. Reasoning counts where the
    /// reply carries it.
    #[tokio::test]
    async fn the_routes_note_the_bodies_and_not_the_headers() {
        let Some(rig) = Rig::new() else { return };
        let thought = |shows| {
            [
                (" to=self", N),
                ("<|message|>", N),
                ("I plan", shows),
                ("<|eom|>", N),
                ("<|start|>", N),
                ("assistant to=user", N),
                ("<|message|>", N),
                ("Hi there", Y),
                ("<|eot|>", N),
            ]
        };
        rig.check("/v1/chat/completions", chat(), &thought(Y)).await;
        let mut hidden = chat();
        hidden["include_reasoning"] = json!(false);
        rig.check("/v1/chat/completions", hidden, &thought(N)).await;
        rig.check("/v1/messages", chat(), &thought(N)).await;
        let mut asked = chat();
        asked["thinking"] = json!({"type": "adaptive"});
        rig.check("/v1/messages", asked, &thought(Y)).await;
        rig.check("/v1/responses", json!({"input": "hi", "max_output_tokens": 200}), &thought(Y)).await;
        // Raw text: all but an end token, also when the request goes on behind it.
        let mut on = raw();
        on["ignore_eos"] = json!(true);
        rig.check("/v1/completions", on, &[("Hi there", Y), ("<|eot|>", N), ("<|start|>", Y), ("assistant", Y)]).await;
    }

    #[tokio::test]
    async fn a_character_in_parts_shows_with_its_last_token() {
        let Some(rig) = Rig::new() else { return };
        let ids = ["🦜", "🪿", "𓆏", "𐎀"].map(|c| rig.tok.encode(c)).into_iter().find(|ids| ids.len() > 1).expect("a character of several tokens");
        let parts: Vec<(u32, bool)> = ids.iter().enumerate().map(|(i, &id)| (id, i + 1 == ids.len())).collect();
        rig.check_ids("/v1/completions", raw(), &parts).await;
        let head = rig.tok.encode(" to=user<|message|>").into_iter().map(|id| (id, N));
        rig.check_ids("/v1/chat/completions", chat(), &head.chain(parts).collect::<Vec<_>>()).await;
    }

    #[tokio::test]
    async fn text_held_for_a_stop_string_shows_when_it_is_released() {
        let Some(rig) = Rig::new() else { return };
        let mut body = raw();
        body["stop"] = json!(["Hi there friend"]);
        rig.check("/v1/completions", body, &[("Hi", N), (" there", N), (" you", Y)]).await;
    }

    #[tokio::test]
    async fn a_tool_call_that_is_held_shows_nothing() {
        let Some(rig) = Rig::new() else { return };
        let mut body = chat();
        body["tools"] = json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}]);
        let call = "<atem:function_calls>\n<atem:invoke name=\"f\">\n</atem:invoke>\n</atem:function_calls>";
        rig.check("/v1/chat/completions", body, &[(" to=f", N), ("<|message|>", N), (call, N)]).await;
    }

    #[tokio::test]
    async fn a_request_without_streaming_says_so() {
        let Some(rig) = Rig::new() else { return };
        let hi = rig.tok.encode("Hi")[0];
        for (path, body) in
            [("/v1/chat/completions", chat()), ("/v1/completions", raw()), ("/v1/messages", chat()), ("/v1/responses", json!({"input": "hi", "max_output_tokens": 200}))]
        {
            let ((tx, cell), reply) = rig.ask(path, body).await;
            tx.send(EngineEvent::Token { id: hi, logprobs: None }).unwrap();
            tx.send(EngineEvent::Finished(FinishReason::Length)).unwrap();
            assert_eq!(reply.await.unwrap().status(), StatusCode::OK, "{path}");
            assert_eq!(cell.look(), None, "{path}");
        }
    }
}
