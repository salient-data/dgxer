//! Which tool result each picture stands in, on the three routes, with image input on: the prompt the route would
//! hand to the engine and the pictures' data beside it, for results sent in call order and out of it. Generation with
//! a picture stops at a 501, so these read [`crate::api::render_chat`]'s answer. The route tests run on the model of
//! the checkpoint (dgx_model::default_checkpoint_dir, or `$DGX_CHECKPOINT`; build for the same model); without one
//! each says it was skipped. Two tests need no checkpoint.

use std::sync::Arc;
use std::time::Duration;

use serde_json::{Map, Value, json};

use crate::api::{AppState, ChatFormat, check_placed_pictures, in_prompt_order, qwen4_pictures, render_chat, vision_content};
use crate::encoder_qwen4::{Settings, encode};
use crate::tokenizer::Tokenizer;
use crate::vision::{VisionConfig, testing};

/// The side of each result's square pictures, by call: one, none, two, one.
const SIDES: [&[u32]; 4] = [&[256], &[], &[384, 512], &[640]];
/// The image tokens of a square picture of this side.
fn tokens(side: u32) -> usize {
    match side {
        _ if !cfg!(dgx_muse) => (side / 32).pow(2) as usize,
        256 => 100,
        384 => 196,
        512 => 361,
        640 => 529,
        _ => panic!("{side}"),
    }
}

/// The ids before a picture and of each of its tokens.
const START: &str = if cfg!(dgx_muse) { "<|image_start|>" } else { "<|vision_start|>" };
const PAD: &str = if cfg!(dgx_muse) { "<|patch|>" } else { "<|image_pad|>" };

/// The order the results are sent in.
const ORDERS: [[usize; 4]; 3] = [[0, 1, 2, 3], [3, 2, 1, 0], [2, 0, 3, 1]];

struct Fixture {
    st: Arc<AppState>,
    tok: Tokenizer,
}

fn fixture() -> Option<Fixture> {
    let Some(d) = dgx_model::default_checkpoint_dir().filter(|d| d.join("tokenizer.json").exists()) else {
        eprintln!("skipped: no checkpoint");
        return None;
    };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let engine = crate::mock_engine(&tok, crate::mock::MockMode::Script(Arc::new(|_: &[u32]| Vec::new())), Duration::ZERO).unwrap();
    let vision = VisionConfig { enabled: true, ..VisionConfig::default() };
    let st = crate::app_state_with_vision(&d, engine, "m", 262_144, vision).unwrap();
    Some(Fixture { st, tok })
}

fn uri(side: u32) -> String {
    testing::data_uri("image/png", &testing::png(side, side))
}

/// Result `c`'s parts: its name, then its pictures, each part as `text` and `picture` write them for a route.
fn parts(c: usize, text: &str, picture: impl Fn(u32) -> Value) -> Value {
    let mut p = vec![json!({"type": text, "text": format!("result {c}")})];
    p.extend(SIDES[c].iter().map(|&s| picture(s)));
    Value::Array(p)
}

fn chat(order: [usize; 4]) -> Value {
    let mut messages = vec![
        json!({"role": "user", "content": "go"}),
        json!({"role": "assistant", "content": null, "tool_calls": (0..4).map(|c| json!({"id": format!("c{c}"), "type": "function", "function": {"name": "shot", "arguments": "{}"}})).collect::<Vec<_>>()}),
    ];
    messages.extend(order.map(|c| json!({"role": "tool", "tool_call_id": format!("c{c}"), "content": parts(c, "text", |s| json!({"type": "image_url", "image_url": {"url": uri(s)}}))})));
    json!({"messages": messages})
}

fn anthropic(order: [usize; 4]) -> Map<String, Value> {
    let picture = |s: u32| json!({"type": "image", "source": {"type": "url", "url": uri(s)}});
    let v = json!({"model": "m", "max_tokens": 5, "messages": [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": (0..4).map(|c| json!({"type": "tool_use", "id": format!("c{c}"), "name": "shot", "input": {}})).collect::<Vec<_>>()},
        {"role": "user", "content": order.map(|c| json!({"type": "tool_result", "tool_use_id": format!("c{c}"), "content": parts(c, "text", picture)}))},
    ]});
    v.as_object().unwrap().clone()
}

fn responses(order: [usize; 4]) -> Map<String, Value> {
    let mut input = vec![json!({"role": "user", "content": "go"})];
    input.extend((0..4).map(|c| json!({"type": "function_call", "call_id": format!("c{c}"), "name": "shot", "arguments": "{}"})));
    input.extend(order.map(|c| json!({"type": "function_call_output", "call_id": format!("c{c}"), "output": parts(c, "input_text", |s| json!({"type": "input_image", "image_url": uri(s)}))})));
    json!({"model": "m", "input": input}).as_object().unwrap().clone()
}

impl Fixture {
    /// The results stand in call order, each with its own pictures, and the pictures' data is in the order of their
    /// places in the prompt.
    fn check(&self, body: &Value, what: &str) {
        let prep = render_chat(&self.st, body, usize::MAX).unwrap_or_else(|e| panic!("{what}: {}", e.message));
        let text = self.tok.decode(&prep.prompt);
        let open = match self.st.cfg.chat_format {
            _ if cfg!(dgx_muse) => "<|start|>tool shot<|message|>",
            ChatFormat::Qwen4 => "<|im_start|>tool\n",
            _ => "<tool_response>",
        };
        let blocks: Vec<&str> = text.split(open).skip(1).collect();
        assert_eq!(blocks.len(), 4, "{what}: {text}");
        for (c, block) in blocks.iter().enumerate() {
            assert!(block.contains(&format!("result {c}")), "{what}: block {c}: {block}");
            let pads: Vec<usize> = block.split(START).skip(1).map(|p| p.matches(PAD).count()).collect();
            let want: Vec<usize> = SIDES[c].iter().map(|&s| tokens(s)).collect();
            assert_eq!(pads, want, "{what}: block {c}");
        }
        let got: Vec<(u32, usize)> = prep.media.iter().map(|m| (m.width, m.tokens)).collect();
        let want: Vec<(u32, usize)> = SIDES.concat().iter().map(|&s| (s, tokens(s))).collect();
        assert_eq!(got, want, "{what}: the pictures' data");
        assert_eq!(prep.media_places.len(), prep.media.len(), "{what}: places");
        for (m, &(i, j)) in prep.media.iter().zip(&prep.media_places) {
            let url = body["messages"][i]["content"][j]["image_url"]["url"].as_str().unwrap_or_else(|| panic!("{what}: no picture at {i}, {j}"));
            let named = crate::vision::parse_image(url, &self.st.cfg.vision).unwrap();
            assert_eq!(named.width, m.width, "{what}: the part at {i}, {j}");
        }
        let (start, pad) = (self.tok.token_to_id(START).unwrap(), self.tok.token_to_id(PAD).unwrap());
        let places: Vec<usize> = (1..prep.prompt.len()).filter(|&i| prep.prompt[i - 1] == start && prep.prompt[i] == pad).collect();
        assert_eq!(prep.media.iter().map(|m| m.offset).collect::<Vec<_>>(), places, "{what}: offsets");
    }
}

#[test]
fn chat_route_pictures_stay_with_their_result() {
    let Some(f) = fixture() else { return };
    for order in ORDERS {
        f.check(&chat(order), &format!("chat {order:?}"));
    }
}

#[test]
fn anthropic_route_pictures_stay_with_their_result() {
    let Some(f) = fixture() else { return };
    for order in ORDERS {
        let body = crate::anthropic::chat_body(&f.st, &anthropic(order), true).unwrap_or_else(|_| panic!("anthropic {order:?}"));
        f.check(&body, &format!("anthropic {order:?}"));
    }
}

#[test]
fn responses_route_pictures_stay_with_their_result() {
    let Some(f) = fixture() else { return };
    for order in ORDERS {
        let body = crate::responses::chat_body(&responses(order), f.st.cfg.chat_format, true).unwrap_or_else(|_| panic!("responses {order:?}"));
        f.check(&body, &format!("responses {order:?}"));
    }
}

/// The Qwen4 encoder takes its token counts from [`qwen4_pictures`]'s list, in that list's order: picture k of the
/// list stands in the segment `pictures[k]` names, after the text that came before it in the request.
#[test]
fn qwen4_places_the_listed_pictures_where_they_came_from() {
    let picture = |s: u32| json!({"type": "image_url", "image_url": {"url": uri(s)}});
    let text = |t: &str| json!({"type": "text", "text": t});
    let call = |id: &str| json!({"id": id, "type": "function", "function": {"name": "shot", "arguments": "{}"}});
    let messages = json!([
        {"role": "system", "content": [picture(256)]},
        {"role": "user", "content": [text("p0"), picture(256), {"type": "video"}, text("p1"), {"image": uri(384)}]},
        {"role": "assistant", "content": [picture(256)], "tool_calls": [call("a"), call("b")]},
        {"role": "tool", "tool_call_id": "b", "content": [text("p2"), picture(512)]},
        {"role": "tool", "tool_call_id": "a", "content": [text("p3"), picture(640)]},
    ]);
    let read = qwen4_pictures(messages.as_array().unwrap(), &VisionConfig::default()).unwrap_or_else(|e| panic!("{}", e.message));
    let (media, places): (Vec<_>, Vec<_>) = read.into_iter().unzip();
    assert_eq!(places, [(1, 1), (1, 4), (3, 1), (4, 1)]);
    let counts: Vec<usize> = media.iter().map(|m| m.tokens).collect();
    assert_eq!(counts, [256, 384, 512, 640].map(tokens));
    let py = crate::pyjson::Py::from_json(&messages);
    let crate::pyjson::Py::List(py) = py else { panic!("not a list") };
    let e = encode(&py, None, &Settings { pictures: Some(&counts), ..Settings::default() }).unwrap();
    assert_eq!(e.pictures.len(), media.len());
    for (k, &at) in e.pictures.iter().enumerate() {
        assert_eq!(e.segments[at].text.matches("<|image_pad|>").count(), media[k].tokens, "picture {k}");
        let before = e.segments[..at].iter().rev().find(|s| !s.special && s.text.starts_with('p')).unwrap();
        assert_eq!(before.text, format!("p{k}"), "picture {k}");
    }
    assert!(e.pictures[3] < e.pictures[2], "the results are rendered in call order: {:?}", e.pictures);
}

/// Only a part of type `image` names a picture: another part with a `picture` key does not.
#[test]
fn a_text_part_with_a_picture_key_names_no_picture() {
    let picture = |s: u32| json!({"type": "image_url", "image_url": {"url": uri(s)}});
    let request = json!([{"role": "user", "content": [picture(256), picture(384)]}]);
    let (_, media, _) = vision_content(request.as_array().unwrap(), &VisionConfig::default()).unwrap_or_else(|e| panic!("{}", e.message));
    let msgs = json!([{"role": "user", "content": [{"type": "text", "text": "x", "picture": 1}, {"type": "image", "picture": 0}, {"type": "image", "picture": 1}]}]);
    assert_eq!(in_prompt_order(&msgs, media).iter().map(|m| m.width).collect::<Vec<_>>(), [256, 384]);
}

/// A prompt whose ids at a picture's place are not that picture's is a 500.
#[test]
fn a_prompt_with_a_misplaced_picture_is_a_500() {
    let Some(f) = fixture() else { return };
    let body = json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri(256)}}]}]});
    let prep = render_chat(&f.st, &body, usize::MAX).unwrap_or_else(|e| panic!("{}", e.message));
    check_placed_pictures(&f.tok, &prep.prompt, &prep.media).unwrap_or_else(|e| panic!("{}", e.message));
    let at = prep.media[0].offset;
    let mut wrong = vec![prep.media[0].clone()];
    for offset in [0, at - 1, at + 1, prep.prompt.len()] {
        wrong[0].offset = offset;
        let e = check_placed_pictures(&f.tok, &prep.prompt, &wrong).unwrap_err();
        assert_eq!(e.status.as_u16(), 500, "offset {offset}");
    }
    for i in [at - 1, at + 3, at + prep.media[0].tokens] {
        let mut prompt = prep.prompt.clone();
        prompt[i] = 0;
        assert_eq!(check_placed_pictures(&f.tok, &prompt, &prep.media).unwrap_err().status.as_u16(), 500, "id {i}");
    }
}
