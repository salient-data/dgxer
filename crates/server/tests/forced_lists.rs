//! A forced tool call (`tool_choice` with a name, or `required`) holds only values that the tool's schema allows, however
//! the schema writes a list of values: in the parameter, behind `$ref`, in an option of `anyOf`, with null or numbers in it.
//! And a parameter whose JSON schema refers to the tool's definitions is no error.
//!
//! The tests need the checkpoint's tokenizer and template (dgx_model::default_checkpoint_dir) and skip without them. They
//! use the public interface alone, so that they also run on a version without the rule, where they must fail.

mod common;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use dgx_server::grammar::{GrammarCompiler, GrammarSpec};
use dgx_server::mock::MockMode;
use dgx_server::tokenizer::Tokenizer;
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

fn ckpt() -> Option<PathBuf> {
    dgx_model::default_checkpoint_dir().filter(|d| d.join("tokenizer.json").exists())
}

/// A tool's `parameters` with the one parameter `v`.
fn parameters(v: &Value) -> Value {
    json!({"type": "object", "properties": {"v": v}, "required": ["v"], "$defs": {
        "Color": {"enum": ["red", "green"], "title": "Color", "type": "string"},
        "Size": {"enum": [1, 2, 30], "title": "Size", "type": "integer"},
        "Item": {"type": "object", "properties": {"id": {"type": "integer"}, "color": {"$ref": "#/$defs/Color"}}, "required": ["id"], "additionalProperties": false},
        "Tree": {"type": "object", "properties": {"n": {"type": "integer"}, "kids": {"type": "array", "items": {"$ref": "#/$defs/Tree"}}}, "required": ["n"], "additionalProperties": false}}})
}

/// The call of the tool `t` with `v` written as `value`.
fn call(value: &str) -> String {
    if cfg!(dgx_muse) {
        format!(" to=t<|message|><atem:function_calls>\n<atem:invoke name=\"t\">\n<atem:parameter name=\"v\">{value}</atem:parameter>\n</atem:invoke>\n</atem:function_calls>")
    } else {
        format!("<tool_call>\n<function=t>\n<parameter=v>\n{value}\n</parameter>\n</function>\n</tool_call>")
    }
}

/// (name, the parameter's schema, texts that must pass and the values they are, texts that must not pass).
fn kinds() -> Vec<(&'static str, Value, Vec<(&'static str, Value)>, Vec<&'static str>)> {
    let class = |name: &str| json!({"$ref": format!("#/$defs/{name}")});
    let optional = |v: Value| json!({"anyOf": [v, {"type": "null"}], "default": null});
    let color = class("Color");
    vec![
        ("texts", json!({"type": "string", "enum": ["red", "green"]}), vec![("red", json!("red"))], vec!["blue", "\"red\"", "re"]),
        ("numbers with a type", json!({"type": "integer", "enum": [0, 90]}), vec![("90", json!(90))], vec!["45", "\"90\""]),
        ("numbers without a type", json!({"enum": [0, 90, 1.5]}), vec![("90", json!(90)), ("1.5", json!(1.5))], vec!["45", "\"90\"", "null"]),
        ("null in the list", json!({"type": ["string", "null"], "enum": ["red", null]}), vec![("red", json!("red")), ("null", json!(null))], vec!["blue", "None"]),
        ("optional list", json!({"anyOf": [{"type": "string", "enum": ["red"]}, {"type": "null"}]}), vec![("red", json!("red")), ("null", json!(null))], vec!["blue", "\"red\""]),
        ("reference", color.clone(), vec![("green", json!("green"))], vec!["blue", "\"green\""]),
        ("allOf", json!({"allOf": [color], "default": "red"}), vec![("red", json!("red"))], vec!["blue"]),
        ("const", json!({"type": "string", "const": "red"}), vec![("red", json!("red"))], vec!["green"]),
        ("optional class of texts", optional(color.clone()), vec![("red", json!("red")), ("null", json!(null))], vec!["blue", "\"red\""]),
        ("optional class of numbers", optional(class("Size")), vec![("30", json!(30)), ("null", json!(null))], vec!["3", "x"]),
        ("optional class", optional(class("Item")), vec![("{\"id\": 1, \"color\": \"red\"}", json!({"id": 1, "color": "red"})), ("null", json!(null))], vec!["{\"id\": \"x\"}", "x"]),
        ("optional list of a class", optional(json!({"type": "array", "items": color})), vec![("[\"red\"]", json!(["red"])), ("null", json!(null))], vec!["[\"blue\"]", "[1]"]),
        ("OpenAPI's nullable", json!({"type": "string", "enum": ["red"], "nullable": true}), vec![("red", json!("red")), ("null", json!(null))], vec!["blue", "None"]),
        ("OpenAPI's nullable beside a limit", json!({"type": "integer", "enum": [1, 5], "minimum": 2, "nullable": true}), vec![("5", json!(5)), ("null", json!(null))], vec!["1", "7"]),
        ("numbers under a maximum, and a text", json!({"anyOf": [{"type": "integer", "enum": [5, 20], "maximum": 10}, {"const": "auto"}]}), vec![("5", json!(5)), ("auto", json!("auto"))], vec!["20", "7"]),
        ("a maximum around numbers and a text", json!({"maximum": 10, "anyOf": [{"type": "integer", "enum": [5, 20]}, {"const": "auto"}]}), vec![("5", json!(5)), ("auto", json!("auto"))], vec!["20"]),
        ("numbers between two bounds, and a text", json!({"enum": [1, 5, 20, "auto"], "exclusiveMinimum": 1, "exclusiveMaximum": 20}), vec![("5", json!(5)), ("auto", json!("auto"))], vec!["1", "20"]),
        ("numbers with a divisor, and a text", json!({"enum": [5, 20, "auto"], "multipleOf": 4}), vec![("20", json!(20)), ("auto", json!("auto"))], vec!["5"]),
        ("the text null and no null", json!({"type": "string", "enum": ["null", "red"]}), vec![("null", json!("null"))], vec!["None"]),
        ("a list and one constant", json!({"enum": ["red", "blue"], "const": "red"}), vec![("red", json!("red"))], vec!["blue"]),
        ("a value of two options", json!({"oneOf": [{"enum": ["red", "blue"]}, {"enum": ["red", 1]}]}), vec![("blue", json!("blue")), ("1", json!(1))], vec!["red"]),
        ("a value against the type", json!({"type": "string", "enum": ["red", 5]}), vec![("red", json!("red"))], vec!["5"]),
        ("a constant beside whole numbers", json!({"anyOf": [{"type": "integer"}, {"const": "auto"}]}), vec![("5", json!(5)), ("\"auto\"", json!("auto"))], vec!["\"x\"", "x"]),
        ("a number beside a text", json!({"anyOf": [{"type": "string"}, {"const": 1}]}), vec![("2", json!("2")), ("x", json!("x"))], vec![]),
        ("numbers behind a reference", json!({"$ref": "#/$defs/Size"}), vec![("30", json!(30))], vec!["3", "300"]),
        ("a value that begins another", json!({"type": "string", "enum": ["<", "<<", ">"]}), vec![("<", json!("<")), ("<<", json!("<<")), (">", json!(">"))], vec!["<<<", "="]),
        ("a value that goes on in a new line", json!({"type": "string", "enum": ["a", "a\nb"]}), vec![("a", json!("a")), ("a\nb", json!("a\nb"))], vec!["b", "a\n"]),
        ("an empty text", json!({"type": "string", "enum": ["", "a"]}), vec![("", json!("")), ("a", json!("a"))], vec!["b"]),
        ("a text and a number", json!({"enum": ["1", 2]}), vec![("1", json!("1")), ("2", json!(2))], vec!["3"]),
        ("list of a class of values", json!({"type": "array", "items": color}), vec![("[\"red\", \"green\"]", json!(["red", "green"]))], vec!["[\"blue\"]", "red"]),
        ("list of a class", json!({"type": "array", "items": {"$ref": "#/$defs/Item"}}), vec![("[{\"id\": 1, \"color\": \"red\"}]", json!([{"id": 1, "color": "red"}]))], vec!["[{\"id\": 1, \"color\": \"blue\"}]", "[1]"]),
        ("dictionary of a class", json!({"type": "object", "additionalProperties": {"$ref": "#/$defs/Item"}}), vec![("{\"a\": {\"id\": 1}}", json!({"a": {"id": 1}}))], vec!["{\"a\": 1}"]),
        ("list of a class that holds itself", json!({"type": "array", "items": {"$ref": "#/$defs/Tree"}}), vec![("[{\"n\": 1, \"kids\": [{\"n\": 2}]}]", json!([{"n": 1, "kids": [{"n": 2}]}]))], vec!["[{\"n\": 1, \"kids\": [3]}]"]),
        ("free text", json!({"type": "string"}), vec![("any text", json!("any text"))], vec![]),
    ]
}

/// Whether the grammar lets the whole reply pass and end; an error when it cannot be built.
fn passes(grammars: &GrammarCompiler, tok: &Tokenizer, spec: &GrammarSpec, reply: &str) -> Result<bool, String> {
    let mut m = grammars.compile(spec).map_err(|e| format!("{e:#}").lines().next().unwrap_or_default().to_string())?;
    for id in tok.encode(reply) {
        if !m.mask().map_err(|e| format!("{e:#}").lines().next().unwrap_or_default().to_string())?.is_allowed(id) {
            return Ok(false);
        }
        m.consume(id).unwrap();
    }
    Ok(m.mask().unwrap().is_allowed(tok.im_end))
}

#[test]
fn each_kind_of_list_is_enforced() {
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let grammars = GrammarCompiler::new(&tok).unwrap();
    let mut wrong = Vec::new();
    for (kind, v, inside, outside) in kinds() {
        let spec = GrammarSpec::NamedTool { name: "t".into(), parameters: parameters(&v) };
        for (text, want) in inside.iter().map(|(x, _)| (*x, true)).chain(outside.iter().map(|x| (*x, false))) {
            match passes(&grammars, &tok, &spec, &call(text)) {
                Ok(got) if got == want => {}
                Ok(_) => wrong.push(format!("{kind}: {text:?} {}", if want { "is stopped" } else { "passes" })),
                Err(e) => wrong.push(format!("{kind}: {text:?}: {e}")),
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// A listed text that names another parameter in the markup of a call would reach the program cut: the request is refused, and
/// the message names the tool, the parameter and the text. Other texts with these characters stay, also one with a closing tag
/// inside: the reader goes to the last one.
#[test]
fn a_listed_text_with_call_markup_is_refused() {
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let grammars = GrammarCompiler::new(&tok).unwrap();
    let (close, inside) = if cfg!(dgx_muse) {
        ("a</atem:parameter>\n<atem:parameter name=\"w\">b", "a</atem:parameter>b")
    } else {
        ("a\n</parameter>\n<parameter=w>\nb", "a\n</parameter>\nb")
    };
    let tools = |text: &str| {
        let mut parameters = parameters(&json!({"type": "string", "enum": ["red", text]}));
        parameters["properties"]["w"] = json!({"type": "string"});
        [GrammarSpec::NamedTool { name: "t".into(), parameters: parameters.clone() }, GrammarSpec::AnyTools(vec![("t".into(), parameters)])]
    };
    for spec in tools(close) {
        let e = grammars.compile(&spec).err().map(|e| format!("{e:#}")).unwrap_or_default();
        assert!(e.contains("\"t\"") && e.contains("\"v\"") && e.contains(&format!("{close:?}")), "{e}");
    }
    for text in ["A & B", "<b>", "a < b", "</p>", "x &amp; y", inside] {
        for spec in tools(text) {
            grammars.compile(&spec).unwrap_or_else(|e| panic!("{text}: {e:#}"));
        }
    }
}

/// Only the schema's own `properties` are parameters of a forced call, as in version 1.13. A tool that has them behind a
/// reference, in options or under any name gets a call without parameters, also when it says what no grammar holds.
#[test]
fn a_tool_without_properties_of_its_own_gets_an_empty_call() {
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let grammars = GrammarCompiler::new(&tok).unwrap();
    let part = json!({"type": "object", "properties": {"v": {"type": "string", "enum": ["red"]}}, "required": ["v"]});
    let other = json!({"type": "object", "properties": {"w": {"type": "integer"}}});
    let empty = call("red").replace(if cfg!(dgx_muse) { "<atem:parameter name=\"v\">red</atem:parameter>\n" } else { "<parameter=v>\nred\n</parameter>\n" }, "");
    for parameters in [
        json!({"$ref": "#/$defs/P", "$defs": {"P": part}}), json!({"allOf": [part, other]}), json!({"anyOf": [part, other], "discriminator": {"propertyName": "v"}}),
        json!({"oneOf": [part, part]}), json!({"type": "object", "additionalProperties": {"type": "string"}}), json!({"type": "object", "properties": {}, "required": ["v"]}),
        json!({"type": "object", "not": {"required": ["v"]}, "if": part, "x-note": 1}), json!({"type": "object"}), json!({}),
    ] {
        for spec in [GrammarSpec::NamedTool { name: "t".into(), parameters: parameters.clone() }, GrammarSpec::AnyTools(vec![("t".into(), parameters.clone())])] {
            assert_eq!(passes(&grammars, &tok, &spec, &empty), Ok(true), "{parameters}");
            assert_eq!(passes(&grammars, &tok, &spec, &call("red")), Ok(false), "{parameters}");
        }
    }
}

/// Listed texts beside JSON, one of them behind a reference: no grammar here holds a call to both, so the request is refused
/// and names the parameter.
#[test]
fn listed_texts_beside_json_are_refused() {
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let grammars = GrammarCompiler::new(&tok).unwrap();
    let class = |name: &str| json!({"$ref": format!("#/$defs/{name}")});
    for v in [
        json!({"anyOf": [class("Color"), {"type": "integer"}]}),
        json!({"anyOf": [{"anyOf": [class("Item"), {"type": "null"}]}, {"const": "auto"}]}),
        json!({"type": "integer", "anyOf": [class("Size"), {"const": "red"}]}),
    ] {
        let parameters = parameters(&v);
        for spec in [GrammarSpec::NamedTool { name: "t".into(), parameters: parameters.clone() }, GrammarSpec::AnyTools(vec![("u".into(), json!({})), ("t".into(), parameters)])] {
            let e = grammars.compile(&spec).err().map(|e| format!("{e:#}")).unwrap_or_default();
            assert!(e.contains("\"t\"") && e.contains("\"v\"") && e.contains("listed texts"), "{v}: {e:?}");
        }
    }
}

/// A model may write null, true and false in capitals. In a list they pass when the reader takes them for the listed value,
/// and a listed text or number that is written the same way goes first. That holds where the schema names text or no type, as
/// in allOf; where it names other types alone, null is written as JSON writes it.
#[cfg(not(dgx_muse))]
#[test]
fn a_listed_null_passes_in_capitals() {
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let grammars = GrammarCompiler::new(&tok).unwrap();
    for (v, text, want) in [
        (json!({"allOf": [{"$ref": "#/$defs/Color"}], "nullable": true}), "NULL", true),
        (json!({"allOf": [{"$ref": "#/$defs/Color"}], "nullable": true}), "None", false),
        (json!({"anyOf": [{"$ref": "#/$defs/Color"}, {"type": "null"}]}), "null", true),
        (json!({"anyOf": [{"$ref": "#/$defs/Color"}, {"type": "null"}]}), "NULL", false),
        (json!({"$ref": "#/$defs/Color"}), "NULL", false),
        (json!({"allOf": [{"type": "boolean"}]}), "True", true),
        (json!({"allOf": [{"type": "boolean"}]}), "2", false),
    ] {
        let spec = GrammarSpec::NamedTool { name: "t".into(), parameters: parameters(&v) };
        assert_eq!(passes(&grammars, &tok, &spec, &call(text)), Ok(want), "{v}: {text}");
    }
}

/// llguidance allows 2,000 items in a parser row, and a list has one for each value unless it is a single terminal.
#[test]
fn a_long_list_is_enforced() {
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let grammars = GrammarCompiler::new(&tok).unwrap();
    for n in [100, 1_000, 1_001, 10_000] {
        let values: Vec<String> = (0..n).map(|i| format!("value-{i:06}")).collect();
        let spec = GrammarSpec::NamedTool { name: "t".into(), parameters: parameters(&json!({"type": "string", "enum": values})) };
        let t = Instant::now();
        grammars.compile(&spec).unwrap();
        println!("a list of {n} values: built in {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
        assert_eq!(passes(&grammars, &tok, &spec, &call(&format!("value-{:06}", n - 1))), Ok(true), "{n}");
        assert_eq!(passes(&grammars, &tok, &spec, &call("value-999999")), Ok(false), "{n}");
    }
}

async fn post(app: &axum::Router, path: &str, body: &Value) -> (StatusCode, String) {
    let req = Request::post(path).header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
    let r = app.clone().oneshot(req).await.unwrap();
    let status = r.status();
    (status, String::from_utf8_lossy(&r.into_body().collect().await.unwrap().to_bytes()).into_owned())
}

/// The arguments of the one call in a stream of events, put together from its parts, for all three routes.
fn streamed_arguments(events: &str) -> String {
    let mut out = String::new();
    for e in events.lines().filter_map(|l| serde_json::from_str::<Value>(l.strip_prefix("data: ")?).ok()) {
        for call in e["choices"][0]["delta"]["tool_calls"].as_array().into_iter().flatten() {
            out += call["function"]["arguments"].as_str().unwrap_or_default();
        }
        if e["type"] == "response.function_call_arguments.delta" {
            out += e["delta"].as_str().unwrap_or_default();
        }
        out += e["delta"]["partial_json"].as_str().unwrap_or_default();
    }
    out
}

/// The program gets the value that the grammar let through, on every route, by name and by `required`, streamed or not.
#[tokio::test]
async fn a_forced_value_reaches_the_program_as_its_schema_says() {
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let mut wrong = Vec::new();
    for (kind, v, inside, _) in kinds() {
        for (text, want) in inside {
            let ids = tok.encode(&call(text));
            let engine = dgx_server::mock_engine(&tok, MockMode::Script(Arc::new(move |_: &[u32]| ids.clone())), Duration::ZERO).unwrap();
            let app = dgx_server::api::router(common::app_state_thinking_off(&d, engine, "m", 262_144).unwrap());
            let (schema, user) = (parameters(&v), json!([{"role": "user", "content": "x"}]));
            for named in [true, false] {
                let chat = if named { json!({"type": "function", "function": {"name": "t"}}) } else { json!("required") };
                let responses = if named { json!({"type": "function", "name": "t"}) } else { json!("required") };
                let messages = if named { json!({"type": "tool", "name": "t"}) } else { json!({"type": "any"}) };
                for (path, mut body) in [
                    ("/v1/chat/completions", json!({"messages": user, "max_tokens": 300, "tool_choice": chat, "tools": [{"type": "function", "function": {"name": "t", "parameters": schema}}]})),
                    ("/v1/responses", json!({"input": "x", "max_output_tokens": 300, "tool_choice": responses, "tools": [{"type": "function", "name": "t", "parameters": schema}]})),
                    ("/v1/messages", json!({"model": "m", "messages": user, "max_tokens": 300, "tool_choice": messages, "tools": [{"name": "t", "input_schema": schema}]})),
                ] {
                    let at = format!("{kind}, {text:?}, {path}, named {named}");
                    let (s, r) = post(&app, path, &body).await;
                    let r: Value = serde_json::from_str(&r).unwrap_or(Value::Null);
                    let arguments = match path {
                        "/v1/chat/completions" => r["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].clone(),
                        "/v1/responses" => r["output"].as_array().into_iter().flatten().find(|o| o["type"] == "function_call").map_or(Value::Null, |o| o["arguments"].clone()),
                        _ => r["content"].as_array().into_iter().flatten().find(|o| o["type"] == "tool_use").map_or(Value::Null, |o| o["input"].clone()),
                    };
                    let got = arguments.as_str().and_then(|a| serde_json::from_str(a).ok()).unwrap_or(arguments);
                    if s != StatusCode::OK || got != json!({"v": want}) {
                        wrong.push(format!("{at}: {s} {got} {}", r["error"]["message"]));
                    }
                    body["stream"] = json!(true);
                    let (s, r) = post(&app, path, &body).await;
                    let got = streamed_arguments(&r);
                    if s != StatusCode::OK || serde_json::from_str::<Value>(&got).ok() != Some(json!({"v": want})) {
                        wrong.push(format!("{at}, streamed: {s} {got:?}"));
                    }
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}
