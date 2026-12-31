//! Acceptance tests of Muse Glimmer's encoder and parser together, written from dgxer's own description of the format before the parser
//! existed and without sight of it. They use only its public interface, with the checkpoint's own tokenizer.
//! All need DGX_MUSE_CHECKPOINT, the checkpoint's directory: `cargo test ... -- --include-ignored muse`.

use std::path::PathBuf;

use serde_json::{Value, json};

use crate::encoder_muse::{Settings, encode};
use crate::parser::{Delta, ParseOptions, Parsed, ParsedCall};
use crate::parser_muse::{MuseGrammar, StreamParser};
use crate::pyjson::Py;
use crate::tokenizer::{Detokenizer, Tokenizer};

fn checkpoint() -> PathBuf {
    PathBuf::from(std::env::var("DGX_MUSE_CHECKPOINT").expect("DGX_MUSE_CHECKPOINT is not set"))
}

fn tokenizer() -> Tokenizer {
    let file = checkpoint().join("tokenizer.json");
    let mut tok = Tokenizer::from_file(&file).unwrap();
    tok.load_data_mode(&file).unwrap();
    tok
}

fn add(all: &mut Parsed, d: Delta) {
    let join = |to: &mut Option<String>, new: Option<String>| {
        if let Some(n) = new {
            to.get_or_insert_default().push_str(&n);
        }
    };
    join(&mut all.reasoning, d.reasoning);
    join(&mut all.content, d.content);
    if !d.tool_calls.is_empty() {
        all.tool_calls.get_or_insert_default().extend(d.tool_calls);
    }
}

/// The parse of an answer given as ids: token by token, and again with every token's text in single characters. Both must
/// agree with each other and with what the stream gave out. Also `in_call` at the end.
fn parse(tok: &Tokenizer, ids: &[u32], opt: &ParseOptions) -> (Parsed, bool) {
    let g = MuseGrammar::new(tok).unwrap();
    let read = |single: bool| {
        let (mut p, mut d, mut all) = (StreamParser::new(opt.clone()), Detokenizer::new(), Parsed::default());
        for &id in ids {
            let text = d.push(tok, id);
            if single && !tok.is_special(id) {
                text.chars().for_each(|c| add(&mut all, p.push_text(&g, c.encode_utf8(&mut [0; 4]))));
            } else {
                add(&mut all, p.push(&g, tok, id, &text));
            }
        }
        let tail = d.flush(tok);
        add(&mut all, p.finish(&g, &tail));
        assert_eq!(all, p.result(), "the stream and the result differ");
        (p.result(), p.in_call())
    };
    let (whole, single) = (read(false), read(true));
    assert_eq!(whole, single, "tokens and single characters differ");
    whole
}

/// An answer the encoder wrote for the history, parsed and encoded again, gives the same ids: else the next turn of a
/// session misses the prompt cache.
#[test]
#[ignore = "needs DGX_MUSE_CHECKPOINT"]
fn an_answer_parsed_and_encoded_again_has_the_same_ids() {
    let tok = tokenizer();
    let all = crate::encoder_muse::recorded().expect("this test needs the recorded cases (crates/TEST-FIXTURES.md)");
    let get = |d: &Py, k: &str| match d {
        Py::Dict(d) => d.iter().find(|x| x.0 == k).map(|x| x.1.clone()),
        _ => None,
    };
    let s = |p: &str| Py::Str(p.to_string());
    let ids = |m: &[Py], tools: Option<&[Py]>, prompt: bool| {
        encode(m, tools, &Settings { reasoning_effort: None, current_date: "2026-12-28", schema: None, add_generation_prompt: prompt, pictures: None }).ok().map(|x| tok.encode_segments(&x.segments).unwrap())
    };
    let (mut n, mut wrong, mut renamed) = (0, Vec::new(), Vec::new());
    for (name, case) in &all {
        let request = get(case, "request").unwrap();
        let Some(Py::List(messages)) = get(&request, "messages") else { continue };
        let tools = match get(&request, "tools") {
            Some(Py::List(t)) => Some(t),
            _ => None,
        };
        for k in 0..messages.len() {
            // The model never writes a recipient that a request states itself.
            if get(&messages[k], "role") != Some(s("assistant")) || get(&messages[k], "recipient").is_some() {
                continue;
            }
            // After another assistant message no answer is asked for, and that message's end token depends on this one.
            if k > 0 && get(&messages[k - 1], "role") == Some(s("assistant")) {
                continue;
            }
            let (Some(before), Some(with)) = (ids(&messages[..k], tools.as_deref(), true), ids(&messages[..=k], tools.as_deref(), false)) else { continue };
            if !with.starts_with(&before) {
                renamed.push(name.as_str());
                continue;
            }
            let listed = tools.as_ref().map(|t| serde_json::from_str(&Py::List(t.clone()).dumps()).unwrap()).unwrap_or_default();
            let (p, open) = parse(&tok, &with[before.len()..], &ParseOptions { tools: listed, ..Default::default() });
            let mut m = vec![("role".to_string(), s("assistant"))];
            m.extend(p.reasoning.iter().map(|t| ("reasoning_content".to_string(), s(t))));
            m.extend(p.content.iter().map(|t| ("content".to_string(), s(t))));
            if let Some(calls) = &p.tool_calls {
                let one = |c: &ParsedCall| Py::Dict(vec![("function".into(), Py::Dict(vec![("name".into(), s(&c.name)), ("arguments".into(), s(&c.arguments))]))]);
                m.push(("tool_calls".into(), Py::List(calls.iter().map(one).collect())));
            }
            let mut again = messages[..k].to_vec();
            again.push(Py::Dict(m));
            n += 1;
            // This value holds the text that ends a call, so the format itself cannot tell where it ends.
            let same = !open && ids(&again, tools.as_deref(), false).as_ref() == Some(&with);
            if same == (name == "escapes/atem-in-value") {
                wrong.push(format!("{name} message {k}: {p:?}\n  wrote {:?}", tok.decode(&with[before.len()..])));
            }
        }
    }
    println!("{n} answers");
    // Two calls with one id: the template gives the earlier result the later call's name.
    assert_eq!(renamed, ["results/same-id-twice"], "the prompt is no start of the history");
    assert!(wrong.is_empty(), "{} of {n} answers differ:\n{}", wrong.len(), wrong.join("\n"));
    assert!(n >= 40, "only {n} answers were found");
}

fn tools(names: &[&str]) -> Vec<Value> {
    let p = json!({"type": "object", "properties": {"s": {"type": "string"}, "n": {"type": "integer"}, "b": {"type": "boolean"}, "l": {"type": "array"}, "e": {"type": ["string", "integer"]}}});
    names.iter().map(|n| json!({"type": "function", "function": {"name": n, "parameters": p}})).collect()
}

const CALL: &str = "<|message|><atem:function_calls>\n<atem:invoke name=\"";
const END: &str = "</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";

#[test]
#[ignore = "needs DGX_MUSE_CHECKPOINT"]
fn each_rule_of_the_description_holds() {
    let tok = tokenizer();
    let c = |name: &str, args: &str| vec![(name.to_string(), args.to_string(), false)];
    type Want<'a> = (&'a str, String, &'a [&'a str], &'a str, &'a str, Vec<(String, String, bool)>);
    let own = &["f", "Bash"][..];
    let want: Vec<Want> = vec![
        ("reasoning, then the answer", " to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>Hi<|eot|>".into(), own, "plan", "Hi", vec![]),
        ("commentary, then a call", format!(" to=commentary<|message|>I look.<|eom|><|start|>assistant to=f{CALL}f\">\n<atem:parameter name=\"s\">x{END}<|eot|>"), own, "", "I look.", c("f", r#"{"s": "x"}"#)),
        ("no recipient", "<|message|>plan<|eot|>".into(), own, "plan", "", vec![]),
        ("developer", " to=developer<|message|>note<|eom|><|start|>assistant to=user<|message|>Hi<|eot|>".into(), own, "", "Hi", vec![]),
        ("no header", "Hello, to=user is text".into(), own, "", "Hello, to=user is text", vec![]),
        ("no start before a header", " to=self<|message|>plan to=user<|message|>Hi<|eot|>".into(), own, "plan", "Hi", vec![]),
        ("no start before a call", format!(" to=commentary<|message|>I look. to=f{CALL}f\">\n<atem:parameter name=\"s\">x{END}<|eot|>"), own, "", "I look.", c("f", r#"{"s": "x"}"#)),
        ("to= in a text", " to=user<|message|>set a to=5 now<|eot|>".into(), own, "", "set a to=5 now", vec![]),
        ("to= at a text's end", " to=user<|message|>write to=bob<|eot|>".into(), own, "", "write to=bob", vec![]),
        ("to= at the output's end", " to=user<|message|>write to=bob".into(), own, "", "write to=bob", vec![]),
        ("another role", " to=user<|message|>Hi<|eom|><|start|>user<|message|>Me too<|eot|>".into(), own, "", "Hi", vec![]),
        ("two texts", " to=commentary<|message|>a<|eom|><|start|>assistant to=user<|message|>b<|eot|>".into(), own, "", "ab", vec![]),
        ("two reasonings", " to=self<|message|>a<|eom|><|start|>assistant to=self<|message|> b<|eom|>".into(), own, "a b", "", vec![]),
        ("a closing tag in a value", format!(" to=f{CALL}f\">\n<atem:parameter name=\"s\">a</atem:parameter> b{END}<|eot|>"), own, "", "", c("f", r#"{"s": "a</atem:parameter> b"}"#)),
        ("white space in a value", format!(" to=f{CALL}f\">\n<atem:parameter name=\"s\">\n  a \n{END}<|eot|>"), own, "", "", c("f", r#"{"s": "\n  a \n"}"#)),
        ("an empty value", format!(" to=f{CALL}f\">\n<atem:parameter name=\"s\">{END}<|eot|>"), own, "", "", c("f", r#"{"s": ""}"#)),
        ("no parameter", format!(" to=f{CALL}f\">\n</atem:invoke>\n</atem:function_calls><|eot|>"), own, "", "", c("f", "{}")),
        (
            "types",
            format!(" to=f{CALL}f\">\n<atem:parameter name=\"n\">3</atem:parameter>\n<atem:parameter name=\"b\">true</atem:parameter>\n<atem:parameter name=\"l\">[1, \"a\"]</atem:parameter>\n<atem:parameter name=\"s\">4</atem:parameter>\n<atem:parameter name=\"e\">5{END}<|eot|>"),
            own,
            "",
            "",
            c("f", r#"{"n": 3, "b": true, "l": [1, "a"], "s": "4", "e": "5"}"#),
        ),
        ("a value that is not of its type", format!(" to=f{CALL}f\">\n<atem:parameter name=\"n\">three{END}<|eot|>"), own, "", "", c("f", r#"{"n": "three"}"#)),
        ("entities in a name", format!(" to=a&b{CALL}a&amp;b\">\n<atem:parameter name=\"s\">&amp;{END}<|eot|>"), &["a&b"], "", "", c("a&b", r#"{"s": "&amp;"}"#)),
        (
            "two calls in one block",
            format!(" to=f{CALL}f\">\n<atem:parameter name=\"s\">1</atem:parameter>\n</atem:invoke>\n<atem:invoke name=\"Bash\">\n<atem:parameter name=\"s\">2{END}<|eot|>"),
            own,
            "",
            "",
            [c("f", r#"{"s": "1"}"#), c("Bash", r#"{"s": "2"}"#)].concat(),
        ),
        (
            "two messages with calls",
            format!(" to=f{CALL}f\">\n<atem:parameter name=\"s\">1{END}<|eom|><|start|>assistant to=Bash{CALL}Bash\">\n<atem:parameter name=\"s\">2{END}<|eot|>"),
            own,
            "",
            "",
            [c("f", r#"{"s": "1"}"#), c("Bash", r#"{"s": "2"}"#)].concat(),
        ),
        ("a doubled name", format!(" to=Bash.Bash{CALL}Bash.Bash\">\n<atem:parameter name=\"s\">1{END}<|eot|>"), &["Bash", "Bash.x"], "", "", c("Bash", r#"{"s": "1"}"#)),
        ("a name with a part after the dot", format!(" to=Bash.run{CALL}Bash.run\">\n<atem:parameter name=\"s\">1{END}<|eot|>"), own, "", "", c("Bash", r#"{"s": "1"}"#)),
        ("a dotted name beside dotted tools", format!(" to=Bash.y{CALL}Bash.y\">\n<atem:parameter name=\"s\">1{END}<|eot|>"), &["Bash", "Bash.x"], "", "", c("Bash.y", r#"{"s": "1"}"#)),
        ("a tool's own dotted name", format!(" to=Bash.x{CALL}Bash.x\">\n<atem:parameter name=\"s\">1{END}<|eot|>"), &["Bash", "Bash.x"], "", "", c("Bash.x", r#"{"s": "1"}"#)),
        ("no readable call", " to=f<|message|>just text<|eot|>".into(), own, "", "just text", vec![]),
        ("a call without an end token", format!(" to=f{CALL}f\">\n<atem:parameter name=\"s\">x{END}"), own, "", "", c("f", r#"{"s": "x"}"#)),
        ("cut in the name", format!(" to=self<|message|>plan<|eom|><|start|>assistant to=f{CALL}B"), own, "plan", "", vec![]),
        ("cut in the header", " to=self<|message|>plan<|eom|><|start|>assistant to=us".into(), own, "plan", "", vec![]),
        ("nothing", "<|eot|>".into(), own, "", "", vec![]),
    ];
    let mut wrong = Vec::new();
    for (what, answer, names, reasoning, content, calls) in &want {
        let (p, _) = parse(&tok, &tok.encode(answer), &ParseOptions { tools: tools(names), ..Default::default() });
        let got: Vec<_> = p.tool_calls.iter().flatten().map(|c| (c.name.clone(), c.arguments.clone(), c.cut)).collect();
        if p.reasoning.as_deref().unwrap_or("") != *reasoning || p.content.as_deref().unwrap_or("") != *content || got != *calls {
            wrong.push(format!("{what}: {p:?}"));
        }
    }
    assert!(wrong.is_empty(), "{} of {} rules fail:\n{}", wrong.len(), want.len(), wrong.join("\n"));
}

#[test]
#[ignore = "needs DGX_MUSE_CHECKPOINT"]
fn the_options_and_a_cut_call_act_as_for_qwen() {
    let tok = tokenizer();
    let body = format!("<atem:function_calls>\n<atem:invoke name=\"f\">\n<atem:parameter name=\"s\">x{END}");
    let ids = tok.encode(&format!(" to=f<|message|>{body}<|eot|>"));
    let opt = ParseOptions { tools: tools(&["f"]), ..Default::default() };
    let (p, open) = parse(&tok, &ids, &ParseOptions { suppress_tool_calls: true, ..opt.clone() });
    assert_eq!((p, open), (Parsed::default(), false));
    let (p, open) = parse(&tok, &ids, &ParseOptions { no_tools: true, ..Default::default() });
    assert_eq!((p.content, p.tool_calls, open), (Some(body), None, false));
    // The output ends inside the second value: the first is whole.
    let cut = tok.encode(&format!(" to=f{CALL}f\">\n<atem:parameter name=\"n\">3</atem:parameter>\n<atem:parameter name=\"s\">rm -r"));
    let (p, open) = parse(&tok, &cut, &opt);
    let calls = p.tool_calls.expect("a cut call");
    assert!(open && calls.len() == 1 && calls[0].cut && calls[0].name == "f" && calls[0].arguments.starts_with(r#"{"n": 3"#), "{calls:?}");
    let (p, open) = parse(&tok, &tok.encode(&format!(" to=f{CALL}f\">\n<atem:parameter name=\"s\">x{END}")), &opt);
    assert!(!open && !p.tool_calls.unwrap()[0].cut);
}

/// Text already certain is given out at once, and the state says where the next token goes.
#[test]
#[ignore = "needs DGX_MUSE_CHECKPOINT"]
fn text_comes_as_it_arrives() {
    let tok = tokenizer();
    let g = MuseGrammar::new(&tok).unwrap();
    let id = |t: &str| tok.hf().token_to_id(t).unwrap();
    let mut p = StreamParser::new(ParseOptions { tools: tools(&["f"]), ..Default::default() });
    p.push_text(&g, " to=self");
    p.push(&g, &tok, id("<|message|>"), "");
    assert!(p.in_reasoning() && !p.in_content() && !p.in_call());
    assert_eq!(p.push_text(&g, "a plan.").reasoning.as_deref(), Some("a plan."));
    p.push(&g, &tok, id("<|eom|>"), "");
    p.push(&g, &tok, id("<|start|>"), "");
    p.push_text(&g, "assistant to=user");
    assert!(!p.in_content());
    p.push(&g, &tok, id("<|message|>"), "");
    assert!(p.in_content() && !p.in_reasoning());
    // A text that starts like a header is given out when it is longer than any name.
    let long = format!(" to={}", "x".repeat(2000));
    let mut given = String::new();
    for c in long.chars() {
        given += &p.push_text(&g, c.encode_utf8(&mut [0; 4])).content.unwrap_or_default();
    }
    assert!(given.len() > 1400 && long.starts_with(&given), "{} bytes given out", given.len());
    let rest = p.push_text(&g, " ").content.unwrap_or_default();
    assert_eq!(given + &rest + " ", long + " ", "nothing is lost");
    p.push_text(&g, "y");
    // A control token's spelling as text ends nothing.
    assert_eq!(p.push_text(&g, "a<|eot|>b").content.as_deref(), Some("a<|eot|>b"));
    assert!(p.in_content());
    p.push(&g, &tok, id("<|eot|>"), "");
    assert_eq!(p.finish(&g, ""), Delta::default());
}

/// The server stops at the ids that the checkpoint's generation_config.json names. `<|eom|>` ends a message, not the answer.
#[test]
#[ignore = "needs DGX_MUSE_CHECKPOINT"]
fn the_stop_ids_are_the_checkpoints() {
    let tok = tokenizer();
    let read = |f: &str| -> Value { serde_json::from_slice(&std::fs::read(checkpoint().join(f)).unwrap()).unwrap() };
    let mut stop = crate::stop_ids(&read("generation_config.json"), &tok);
    let model = read("config.json")["text_config"]["eos_token_id"].as_u64().unwrap() as u32;
    assert!(stop.contains(&model), "the model's own end token does not stop: {stop:?}");
    let named = |t: &str| tok.hf().token_to_id(t).unwrap();
    assert!(!stop.contains(&named("<|eom|>")));
    let mut want = vec![named("<|end_of_text|>"), named("<|eot|>")];
    assert_eq!(crate::stop_ids(&Value::Null, &tok), [tok.im_end, tok.endoftext], "without the file's ids");
    (stop.sort_unstable(), want.sort_unstable());
    assert_eq!(stop, want);
}
