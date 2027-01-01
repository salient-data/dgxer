//! No tools make the server work without an end: options and references let a schema of a few hundred bytes stand for any
//! amount of schemas and values. Their check and the reading of a call are limited by a count of steps.
//!
//! The tests need the checkpoint's tokenizer (dgx_model::default_checkpoint_dir) and skip without it. They use the public
//! interface alone, so that they also run on a version without the limit, where they must fail. Work that does not end
//! would hold its thread and its memory until the end of the process, so such a case ends the process at once.

mod common;

use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use dgx_server::grammar::{GrammarCompiler, GrammarSpec};
use dgx_server::parser::ParseOptions;
#[cfg(not(dgx_muse))]
use dgx_server::parser::{Qwen3Grammar as Marks, StreamParser};
#[cfg(dgx_muse)]
use dgx_server::parser_muse::{MuseGrammar as Marks, StreamParser};
use dgx_server::tokenizer::{Detokenizer, Tokenizer};
use serde_json::{Map, Value, json};

/// More processor time than any case may take, also in a build without optimization. The clock would also count what other
/// programs of a busy machine take.
const SOON: Duration = Duration::from_secs(3);

/// The same for one schema of [`towers`], where the tests are built as the server is.
const EACH: Duration = if cfg!(debug_assertions) { SOON } else { Duration::from_millis(1_500) };

/// The most memory that this process held since the last `new`, in KiB.
fn resident(new: bool) -> usize {
    if new {
        std::fs::write("/proc/self/clear_refs", "5").unwrap();
    }
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find(|l| l.starts_with(if new { "VmRSS:" } else { "VmHWM:" })).unwrap();
    line.split_whitespace().nth(1).unwrap().parse().unwrap()
}

/// One test at a time: the processor time is the process's.
fn alone() -> MutexGuard<'static, ()> {
    static ONE: Mutex<()> = Mutex::new(());
    ONE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The processor time of this process, all its threads together, in steps of 10 ms.
fn used() -> Duration {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap();
    let fields: Vec<&str> = stat.rsplit_once(')').unwrap().1.split_whitespace().collect();
    Duration::from_millis(10 * (fields[11].parse::<u64>().unwrap() + fields[12].parse::<u64>().unwrap()))
}

fn ckpt() -> Option<PathBuf> {
    dgx_model::default_checkpoint_dir().filter(|d| d.join("tokenizer.json").exists())
}

/// What `work` gives, and its processor time.
fn soon<T: Send + 'static>(name: &str, work: impl FnOnce() -> T + Send + 'static) -> (T, Duration) {
    let (tx, rx) = std::sync::mpsc::channel();
    let (t0, before) = (Instant::now(), used());
    std::thread::spawn(move || tx.send(work()));
    loop {
        let end = rx.recv_timeout(Duration::from_millis(50));
        let time = used() - before;
        // A thread that only waits uses no processor time, so the clock ends such a case.
        if time > SOON || t0.elapsed() > 20 * SOON {
            eprintln!("FAILED: {name}: {time:?} of processor time after {:?}", t0.elapsed());
            std::process::exit(101);
        }
        match end {
            Ok(r) => return (r, time),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => panic!("{name}: a panic"),
            Err(_) => {}
        }
    }
}

fn reference(name: impl std::fmt::Display) -> Value {
    json!({"$ref": format!("#/$defs/{name}")})
}

/// `n` schemas, each with two references to the next one.
fn chain(key: &str, n: usize) -> Value {
    let mut defs: Map<String, Value> = (0..n).map(|i| (format!("C{i}"), json!({key: [reference(format!("C{}", i + 1)), reference(format!("C{}", i + 1))]}))).collect();
    defs.insert(format!("C{n}"), json!({"type": "object"}));
    json!({"type": "object", "$ref": "#/$defs/C0", "$defs": defs})
}

/// `n` schemas inside one another: each the value of `key` in the one around it.
fn nested(key: &str, n: usize) -> Value {
    (0..n).fold(json!({"type": "string"}), |inner, _| match key {
        "properties" => json!({"type": "object", "properties": {"a": inner}}),
        "items" => json!({"type": "array", "items": inner}),
        _ => json!({key: [inner, {"type": "null"}]}),
    })
}

/// Definitions that llguidance joins with something in each parameter that refers to them: 300 parameters that refer to eight
/// levels of options beside a `type`, and the same references in the places where a schema holds another.
fn joined() -> Vec<(String, Value)> {
    let mut defs: Map<String, Value> = (0..8).map(|i| (format!("C{i}"), json!({"anyOf": [reference(format!("C{}", i + 1)), reference(format!("C{}", i + 1))]}))).collect();
    defs.insert("C8".into(), json!({"type": "object"}));
    let beside = json!({"type": "object", "$ref": "#/$defs/C0"});
    let places = [
        ("a parameter", beside.clone()),
        ("allOf", json!({"type": "object", "allOf": [reference("C0"), reference("C0")]})),
        ("items", json!({"type": "array", "items": beside})),
        ("additionalProperties", json!({"type": "object", "additionalProperties": beside})),
    ];
    let of = |schema: &Value| (0..300).map(|i| (format!("a{i}"), schema.clone())).collect::<Map<_, _>>();
    places.iter().map(|(place, schema)| (format!("300 times joined options in {place}"), json!({"type": "object", "properties": of(schema), "$defs": defs}))).collect()
}

/// Parameters that grow when `nullable` is written as JSON Schema writes it.
fn nullable() -> Vec<(String, Value)> {
    let mut defs: Map<String, Value> = (0..1_900).map(|i| (format!("C{i}"), json!({"nullable": true, "$ref": format!("#/$defs/C{}", i + 1)}))).collect();
    defs.insert("C1900".into(), json!({"type": "integer"}));
    let row = json!({"type": "integer", "$ref": "#/$defs/C0"});
    vec![
        ("30 nullable parts of one allOf".into(), json!({"type": "object", "properties": {"a": {"type": "integer", "allOf": vec![json!({"nullable": true, "allOf": [{}]}); 30]}}})),
        ("1,900 nullable references in a row".into(), json!({"type": "object", "properties": {"a": row}, "$defs": defs})),
    ]
}

/// `deep` schemas inside one another, each `wide` times in the one around it: one form for each keyword that can hold schemas
/// or values, and for each pair of them, which take turns. What a keyword cannot hold so often without a copy of the text stands
/// behind references.
fn towers(wide: usize, deep: usize) -> Vec<(String, Value)> {
    const FORMS: [&str; 11] = ["type", "types", "items", "prefixItems", "properties", "additionalProperties", "allOf", "anyOf", "oneOf", "enum", "const"];
    let around = |form: &str, inner: Value| match form {
        "type" => json!({"type": vec!["array"; wide], "items": inner}),
        "types" => json!({"type": vec!["object"; wide], "properties": {"a": inner}}),
        "items" => json!({"items": inner}),
        "prefixItems" => json!({"type": "array", "prefixItems": vec![inner; wide]}),
        "properties" => json!({"type": "object", "properties": (0..wide).map(|i| (format!("p{i}"), inner.clone())).collect::<Map<_, _>>()}),
        "additionalProperties" => json!({"type": ["object", "null"], "additionalProperties": inner}),
        "enum" => json!({"enum": (0..wide).collect::<Vec<_>>(), "anyOf": [inner]}),
        "const" => json!({"const": vec![0; wide], "allOf": [inner]}),
        key => json!({key: vec![inner; wide]}),
    };
    let mut all = Vec::new();
    for (i, a) in FORMS.iter().enumerate() {
        for b in &FORMS[i..] {
            for end in [json!({"type": "integer"}), json!({"enum": ["a", "b"]})] {
                let defs: Map<String, Value> = (0..deep)
                    .map(|l| (format!("L{l}"), around(if l % 2 == 0 { a } else { b }, if l + 1 == deep { end.clone() } else { reference(format!("L{}", l + 1)) })))
                    .collect();
                all.push((format!("{wide} wide, {deep} deep, {a} and {b} to {end}"), json!({"type": "object", "properties": {"a": reference("L0")}, "$defs": defs})));
                // The same written out, as far as the request may hold it.
                let mut whole = end.clone();
                for l in (0..deep.min(14)).rev() {
                    let next = around(if l % 2 == 0 { a } else { b }, whole.clone());
                    if next.to_string().len() > 100_000 {
                        break;
                    }
                    whole = next;
                }
                all.push((format!("{wide} wide, {deep} deep, {a} and {b} to {end}, written out"), json!({"type": "object", "properties": {"a": whole}})));
            }
        }
    }
    all
}

/// A tool with `n` parameters that are all written like the one of `schema`.
fn many(schema: &Value, n: usize) -> Value {
    let mut all = schema.clone();
    let one = all["properties"]["a"].clone();
    all["properties"] = (0..n).map(|i| (format!("p{i}"), one.clone())).collect::<Map<_, _>>().into();
    all
}

/// The most parameters like the one of `schema` that one tool may have: its schema may be 256 KiB long.
fn most_of(schema: &Value) -> usize {
    let one = schema["properties"]["a"].to_string().len() + r#""p12345":,"#.len();
    ((256 << 10) - many(schema, 0).to_string().len()) / one
}

/// Schemas of one parameter that hold much of one thing behind type names that multiply, or behind many references: keywords
/// that nobody knows, the text of a reference, a long value, other references, the text of a name.
fn much_of_one_thing() -> Vec<(String, Value)> {
    let behind = |inner: Value| (0..6).fold(inner, |s, _| json!({"type": vec!["array"; 6], "items": s}));
    let object = |a: Value, defs: Value| json!({"type": "object", "properties": {"a": a}, "$defs": defs});
    let long = "n".repeat(20_000);
    let mut words: Map<String, Value> = (0..400).map(|i| (format!("word{i}"), json!(0))).collect();
    words.insert("type".into(), json!("integer"));
    // Each reference to the definition is written in its own way, in an example, which says nothing about a value.
    let written = |n: usize| (0..n).map(|i| reference(format!("D/anyOf/{}0/anyOf/{}0", "0".repeat(i % 45), "0".repeat(i / 45)))).collect::<Vec<_>>();
    let own = |value: Value| json!({"D": {"anyOf": [{"anyOf": [value]}]}, "E": {"type": "integer", "examples": written(1_200)}});
    vec![
        ("400 unknown keywords".into(), object(behind(words.into()), json!({}))),
        ("a reference of 20,000 letters".into(), object(behind(reference(&long)), json!({&long: {"type": "integer"}}))),
        ("a name of 20,000 letters".into(), object(json!({"allOf": [{"type": vec!["object"; 300], "properties": {&long: {}}}, {"properties": {&long: {}}}]}), json!({}))),
        ("1,200 spellings of a reference to a value of 20,000 numbers".into(), object(reference("E"), own(json!({"const": vec![0; 20_000]})))),
        ("1,200 spellings of a reference to 1,500 references".into(), object(reference("E"), own(json!({"type": "integer", "examples": vec![reference("E"); 1_500]})))),
    ]
}

/// One long list behind `n` references, each written in its own way: leading zeros in the number of an option. The references
/// stand in parameters of an object and not in options, which an earlier limit counts.
fn spelled(n: usize, list: Value) -> Value {
    let written = |i: usize| reference(format!("D/anyOf/{}0/anyOf/{}0", "0".repeat(i % 45), "0".repeat(i / 45)));
    let names: Map<String, Value> = (0..n).map(|i| (format!("p{i}"), written(i))).collect();
    json!({"type": "object", "properties": {"a": {"type": "object", "properties": names}}, "$defs": {"D": {"anyOf": [{"anyOf": [list]}]}}})
}

/// 8,000 type names, and 8,000 numbers.
fn long_lists() -> [(&'static str, Value); 2] {
    [("type names", json!({"type": vec!["boolean"; 8_000]})), ("numbers", json!({"enum": (0..8_000).collect::<Vec<_>>()}))]
}

/// Parameters schemas that stand for much more than they say.
fn growing() -> Vec<(String, Value)> {
    let mut all = Vec::new();
    for key in ["allOf", "anyOf", "oneOf"] {
        let twice = |to: &str| json!({key: [{"$ref": to}, {"$ref": to}]});
        all.push((format!("a circle of {key}"), json!({"type": "object", "$ref": "#/$defs/L", "$defs": {"L": twice("#/$defs/L")}})));
        all.push((format!("a circle of {key} at the top"), json!({"type": "object", key: [{"$ref": "#"}, {"$ref": "#"}]})));
        all.push((format!("a circle of {key} in a parameter"), json!({"type": "object", "properties": {"a": reference("L")}, "$defs": {"L": twice("#/$defs/L")}})));
        for n in [8, 12, 22, 60, 1_000] {
            all.push((format!("{n} levels of {key}"), chain(key, n)));
        }
        all.push((format!("60 {key} inside one another"), json!({"type": "object", "properties": {"a": nested(key, 60)}})));
        all.push((format!("60 {key} inside one another at the top"), nested(key, 60)));
    }
    for key in ["properties", "items"] {
        all.push((format!("60 {key} inside one another"), json!({"type": "object", "properties": {"a": nested(key, 60)}})));
    }
    // each list with each other one
    let list = |i: usize| json!({"properties": {"a": {"enum": (0..400).map(|k| i * 400 + k).collect::<Vec<_>>()}}, "required": ["a"]});
    all.push(("60 options with a list each".into(), json!({"type": "object", "oneOf": (0..60).map(list).collect::<Vec<_>>()})));
    let half = |from: usize| json!({"properties": {"a": {"enum": (from..from + 9_000).collect::<Vec<_>>()}}, "required": ["a"]});
    all.push(("two long lists".into(), json!({"type": "object", "oneOf": [half(0), half(9_000)]})));
    // one large definition for each parameter
    let large = json!({"type": "object", "properties": (0..1_500).map(|i| (format!("p{i}"), json!({"type": "integer"}))).collect::<Map<_, _>>()});
    let parameters: Map<String, Value> = (0..1_000).map(|i| (format!("a{i}"), reference("Large"))).collect();
    all.push(("a large definition in 1,000 parameters".into(), json!({"type": "object", "properties": parameters.clone(), "$defs": {"Large": large.clone()}})));
    all.push(("the same in an option".into(), json!({"type": "object", "anyOf": [{"properties": parameters}, {"required": ["a1"]}], "$defs": {"Large": large}})));
    // options that are joined with each other
    let pair = |i: usize| json!({"anyOf": [{"required": [format!("x{i}")]}, {"required": [format!("y{i}")]}]});
    // many names beside options that ask for nothing
    for nothing in [json!(true), json!({})] {
        let names: Vec<String> = (0..10_000).map(|i| format!("n{i}")).collect();
        all.push((format!("10,000 names beside 20,000 times {nothing}"), json!({"type": "object", "required": names, "allOf": vec![nothing; 20_000]})));
    }
    // a listed text that holds every short row of one letter
    let row = json!({"type": "string", "enum": [format!("&{}", "x".repeat(200_000))]});
    all.push(("a long row of one letter".into(), json!({"type": "object", "properties": {"a": row}})));
    // options that end at once, behind many references
    for end in [json!(true), json!({})] {
        for key in ["allOf", "anyOf", "oneOf"] {
            all.push((format!("500 references to {key} with 45,000 times {end}"), json!({"type": "object", "properties": {"a": {key: vec![reference("D"); 500]}}, "$defs": {"D": {key: vec![&end; 45_000]}}})));
        }
    }
    // each of many values against each of many parts
    let many = json!({"Big": {"anyOf": vec![reference("E"); 199]}, "E": {"enum": vec![0; 1_000]}});
    for part in [json!({}), json!({"const": 0})] {
        let parts: Vec<Value> = std::iter::once(reference("Big")).chain(vec![part.clone(); 20_000]).collect();
        all.push((format!("199,000 values beside 20,000 times {part}"), json!({"type": "object", "properties": {"a": {"allOf": parts}}, "$defs": many})));
    }
    // a long value, compared and read again for each of many references
    let long = json!({"const": (0..20_000).collect::<Vec<_>>()});
    for key in ["anyOf", "allOf"] {
        all.push((format!("{key} of 3,000 references to a const of 20,000 numbers"), json!({"type": "object", "properties": {"a": {"type": "integer", key: vec![reference("L"); 3_000]}}, "$defs": {"L": long.clone()}})));
    }
    // a long value in an option beside many values: it is walked for each of them
    let lists = json!({"A": {"anyOf": vec![reference("E"); 400]}, "E": {"enum": (0..1_000).map(|i| format!("s{i}")).collect::<Vec<_>>()}});
    let beside = json!({"allOf": [reference("A")], "anyOf": [{"type": "string"}, {"const": vec![0; 30_000]}]});
    all.push(("400,000 texts beside a const of 30,000 numbers".into(), json!({"type": "object", "properties": {"a": beside}, "$defs": lists})));
    // type names, which stand for values too
    let names = json!({"type": vec!["boolean"; 5_000]});
    all.push(("5,000 references to 5,000 type names".into(), json!({"type": "object", "properties": {"a": {"allOf": vec![reference("B"); 5_000]}}, "$defs": {"B": names}})));
    let mut types = vec!["null"; 30_000];
    types.push("string");
    let texts: Vec<String> = (0..30_000).map(|i| format!("s{i}")).collect();
    all.push(("30,000 texts beside 30,000 type names".into(), json!({"type": "object", "properties": {"a": {"enum": texts, "type": types}}})));
    // one long value for each reference: its text may not be copied each time
    for (name, long) in [("a text of 1 MB", json!("x".repeat(1_000_000))), ("30,000 control characters", json!(vec!["\u{1}"; 30_000]))] {
        all.push((format!("1,400 references to {name}"), json!({"type": "object", "properties": {"a": {"anyOf": vec![reference("S"); 1_400]}}, "$defs": {"S": {"const": long}}})));
    }
    all.extend(joined());
    all.extend(nullable());
    all.extend(long_lists().into_iter().map(|(what, list)| (format!("2,000 spellings of a reference to {what}"), spelled(2_000, list))));
    all.push(("60 pairs of options".into(), json!({"type": "object", "properties": {"x1": {"type": "string"}}, "allOf": (0..60).map(pair).collect::<Vec<_>>()})));
    // The reader and the grammar follow what stands inside a parameter further than what stands at the top.
    let top = |(name, schema): &(String, Value)| {
        let mut inner = schema.clone();
        let defs = inner.as_object_mut()?.remove("$defs").unwrap_or_else(|| json!({}));
        schema.get("properties").is_none().then(|| (format!("{name}, inside a parameter"), json!({"type": "object", "properties": {"a": inner}, "$defs": defs})))
    };
    let inside: Vec<_> = all.iter().filter_map(top).collect();
    all.extend(inside);
    all
}

/// Where the work grows with the length of a text, each at about the largest size that a request may have: the name of the
/// tool, its parameters schema, and the parameters of a call that the model writes.
fn long_ones() -> Vec<(&'static str, String, Value, Vec<(String, String)>)> {
    let object = |properties: Value, defs: Value| json!({"type": "object", "properties": properties, "$defs": defs});
    let numbered = |n: usize, one: Value| (0..n).map(|i| (format!("p{i}"), one.clone())).collect::<Map<_, _>>();
    let value = |k: &str, v: &str| vec![(k.to_string(), v.to_string())];
    let a = |n: usize| "a".repeat(n);
    let t = || "t".to_string();
    let mut all = Vec::new();
    for (what, kind) in [
        ("a type name of 200,000 letters", json!(a(200_000))),
        ("a type name of 200,000 blanks", json!(" ".repeat(200_000))),
        ("200 type names of 1,000 letters", json!(vec![a(1_000); 200])),
    ] {
        let defs = json!({"S": {"type": kind}, "P": {"enum": [true, false], "allOf": vec![reference("S"); 63]}});
        all.push((what, t(), object(numbered(600, reference("P")).into(), defs.clone()), value("p0", "true")));
        all.push((what, t(), object(json!({"p0": {"type": "array", "items": reference("P")}}), defs), value("p0", &json!(vec![true; 20_000]).to_string())));
    }
    // The same definitions for each of 600 parameters of one call: behind a spent count the types are read without one.
    let every = || (0..600).map(|i| (format!("p{i}"), "true".to_string())).collect::<Vec<_>>();
    for (what, one) in [
        ("600 parameters in the call, with a type name of 200,000 blanks", json!({"type": " ".repeat(200_000)})),
        ("600 parameters in the call, with 45,000 options", json!({"anyOf": vec![json!({}); 45_000]})),
        ("600 parameters in the call, with 45,000 options in a circle", json!({"anyOf": std::iter::once(reference("S")).chain(vec![json!({}); 45_000]).collect::<Vec<_>>()})),
    ] {
        let defs = json!({"S": one, "P": {"enum": [true, false], "allOf": vec![reference("S"); 63]}});
        all.push((what, t(), object(numbered(600, reference("P")).into(), defs), every()));
    }
    let defs = json!({"S": {"const": a(32_000)}, "A": {"anyOf": vec![reference("S"); 950]}});
    let parts: Vec<Value> = std::iter::once(reference("A")).chain(vec![reference("S"); 950]).collect();
    all.push(("a listed text of 32,000 letters in 950 lists", t(), object(json!({"p": {"allOf": parts}}), defs), value("p", &a(32_000))));
    let marked = |n: usize| json!({"type": "string", "enum": (0..n).map(|i| format!("<{i}")).collect::<Vec<_>>()});
    for name in [500_000, 5_000_000] {
        all.push(("20,000 texts with markup, and a long name of the tool", a(name), object(json!({"p": marked(20_000)}), json!({})), value("p", "<0")));
    }
    all.push(("10,000 texts with markup, and a long name of the parameter", t(), object(json!({a(100_000): marked(10_000)}), json!({})), value(&a(100_000), "<0")));
    let tags = json!({"type": "string", "enum": [format!("<parameter=q>{}", "</function>".repeat(20_000))]});
    all.push(("a text with 20,000 tags, and a long name of the tool", a(5_000_000), object(json!({"p": tags}), json!({})), value("p", "x")));
    all.push(("8,000 parameters, and a long name of the tool", a(5_000_000), object(numbered(8_000, json!({"type": "string"})).into(), json!({})), value("p0", "x")));
    // Each text holds every one of the names.
    let names: Vec<String> = (0..2_600).map(|i| [i / 676, i / 26 % 26, i % 26].map(|d| char::from(b'a' + d as u8)).iter().collect()).collect();
    let mut properties: Map<String, Value> = names.iter().map(|n| (n.clone(), json!({}))).collect();
    properties.insert("p".into(), json!({"type": "string", "enum": (0..10).map(|i| format!("{i}<parameter{}", names.concat())).collect::<Vec<_>>()}));
    all.push(("10 texts that hold the names of 2,600 parameters", t(), object(properties.into(), json!({})), value("p", "x")));
    let mut required = object(numbered(9_000, json!({})).into(), json!({}));
    required["required"] = (0..9_000).rev().map(|i| format!("p{i}")).collect();
    let call = (0..9_000).map(|i| (format!("p{i}"), "x".to_string())).collect();
    all.push(("9,000 required parameters, all of them in the call", t(), required, call));
    // A reference with many parts: each part is looked up, and copied for that.
    let deep = (0..55).fold(json!({"enum": ["x", "y"]}), |inner, _| json!({"x": inner}));
    let way = reference(&format!("D{}", "/x".repeat(55)));
    let defs = json!({"D": deep, "R": {"allOf": vec![way; 1_400]}});
    all.push(("1,400 references of 55 parts in 300 parameters", t(), object(numbered(300, reference("R")).into(), defs), value("p0", "x")));
    all
}

fn tool(name: &str, parameters: &Value) -> [Value; 1] {
    [json!({"type": "function", "function": {"name": name, "parameters": parameters}})]
}

/// [`read_of`] for the tool `t`.
fn read(tok: &Tokenizer, parameters: &Value, values: &[(&str, &str)]) -> (Vec<Value>, Duration) {
    read_of("t", tok, parameters, values)
}

/// The arguments of the calls of the tool `name` that the reader finds in a reply with one call, token by token, and the longest time
/// that one token took it.
fn read_of(name: &str, tok: &Tokenizer, parameters: &Value, values: &[(&str, &str)]) -> (Vec<Value>, Duration) {
    let text: String = values.iter().map(|(k, v)| if cfg!(dgx_muse) { format!("<atem:parameter name=\"{k}\">{v}</atem:parameter>\n") } else { format!("<parameter={k}>\n{v}\n</parameter>\n") }).collect();
    let reply = if cfg!(dgx_muse) {
        format!(" to={name}<|message|><atem:function_calls>\n<atem:invoke name=\"{name}\">\n{text}</atem:invoke>\n</atem:function_calls>")
    } else {
        format!("<tool_call>\n<function={name}>\n{text}</function>\n</tool_call>")
    };
    let (calls, longest, _) = read_reply(&reply, tok, &tool(name, parameters));
    (calls, longest)
}

/// The arguments of the calls in `reply`, read token by token, with the time of the longest step and of all steps.
fn read_reply(reply: &str, tok: &Tokenizer, tools: &[Value]) -> (Vec<Value>, Duration, Duration) {
    let marks = Marks::new(tok).unwrap();
    let (mut p, mut decoder) = (StreamParser::new(ParseOptions { tools: tools.to_vec(), ..Default::default() }), Detokenizer::new());
    let (mut longest, mut whole) = (Duration::ZERO, Duration::ZERO);
    for id in tok.encode(reply) {
        let text = decoder.push(tok, id);
        let t0 = Instant::now();
        p.push(&marks, tok, id, &text);
        longest = longest.max(t0.elapsed());
        whole += t0.elapsed();
    }
    let tail = decoder.flush(tok);
    let t0 = Instant::now();
    p.finish(&marks, &tail);
    longest = longest.max(t0.elapsed());
    whole += t0.elapsed();
    (p.result().tool_calls.unwrap_or_default().iter().map(|c| serde_json::from_str(c.sent_arguments()).unwrap()).collect(), longest, whole)
}

/// Every keyword that can hold schemas or values, alone and with each other one: many wide and ten deep, and one wide and sixty
/// deep. The check of a forced call and the reading of a call are both done soon, and without much memory.
#[test]
fn no_pair_of_keywords_grows_without_an_end() {
    let _alone = alone();
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let tok = Arc::new(Tokenizer::from_file(&d.join("tokenizer.json")).unwrap());
    let grammars = Arc::new(GrammarCompiler::new(&tok).unwrap());
    let (mut made, mut longest, mut most) = (0, [Duration::ZERO; 2], 0);
    let all: Vec<_> = [(10, 10), (1, 60), (100, 3)].into_iter().flat_map(|(w, d)| towers(w, d)).collect();
    let count = all.len();
    for (name, parameters) in all {
        let (g, spec) = (grammars.clone(), GrammarSpec::NamedTool { name: "t".into(), parameters: parameters.clone() });
        let before = resident(true);
        let (word, forced) = soon(&name, move || g.compile(&spec).map(|_| ()).map_err(|e| format!("{e:#}")));
        let t = tok.clone();
        let ((calls, _), read) = soon(&name, move || read(&t, &parameters, &[("a", "0")]));
        let memory = resident(false).saturating_sub(before);
        assert_eq!(calls.len(), 1, "{name}");
        assert!(forced < EACH && read < EACH && memory < 200 << 10, "{name}: forced {forced:?}, read {read:?}, {} MiB more", memory >> 10);
        made += usize::from(word.is_ok());
        longest = [longest[0].max(forced), longest[1].max(read)];
        most = most.max(memory);
    }
    println!("{count} schemas, {made} made, the others refused; at most {longest:?} and {} MiB", most >> 10);
    assert!(made * 10 > count, "only {made} of {count} are made: the rest says nothing about the grammar");
}

/// The same with many parameters, each of them small enough for every limit of one schema: 10, 100, and as many as a tool may
/// have. The count of work is one for all of them. Measured is the check alone: the library then takes each parameter for
/// itself, as it always did, and has a limit of its own for the time.
#[test]
fn many_parameters_do_not_grow_without_an_end() {
    let _alone = alone();
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let grammars = Arc::new(GrammarCompiler::new(&Tokenizer::from_file(&d.join("tokenizer.json")).unwrap()).unwrap());
    let (mut count, mut made, mut slowest, mut most, mut bad) = (0, 0, (Duration::ZERO, String::new()), (0, String::new()), Vec::new());
    let towers = [(4, 9), (10, 3)].into_iter().flat_map(|(w, d)| towers(w, d)).filter(|(name, _)| name.contains("integer"));
    for (name, schema) in much_of_one_thing().into_iter().chain(towers) {
        let top = most_of(&schema);
        for n in [10, 100, top].into_iter().filter(|n| *n <= top).collect::<std::collections::BTreeSet<_>>() {
            let (g, spec) = (grammars.clone(), GrammarSpec::NamedTool { name: "t".into(), parameters: many(&schema, n) });
            let (name, before) = (format!("{n} parameters, {name}"), resident(true));
            let (word, time) = soon(&name, move || g.check(&spec).map_err(|e| format!("{e:#}")));
            let memory = resident(false).saturating_sub(before) >> 10;
            if time >= EACH || memory >= 200 {
                bad.push(format!("{name}: {time:?}, {memory} MiB more, {}", word.as_ref().map_or_else(|e| e.chars().take(80).collect::<String>(), |_| "made".into())));
            }
            (count, made) = (count + 1, made + usize::from(word.is_ok()));
            slowest = slowest.max((time, name.clone()));
            most = most.max((memory, name));
        }
    }
    println!("{count} tools, {made} made, the others refused; slowest {slowest:?}, most memory in MiB {most:?}");
    assert!(bad.is_empty(), "{} of {count}:\n{}", bad.len(), bad.join("\n"));
    assert!(made * 10 > count, "only {made} of {count} are made: the rest says nothing about the grammar");
}

/// A tool with `sharing` parameters that all list `text`, and the parameter `y`.
fn shared_text(text: String, sharing: usize) -> Value {
    let mut properties: Map<String, Value> = (0..sharing).map(|i| (format!("p{i}"), reference("T"))).collect();
    properties.insert("y".into(), json!({"type": "string"}));
    json!({"type": "object", "properties": properties, "$defs": {"T": {"type": "string", "enum": [text, "b"]}}})
}

/// One thing that many others ask for, which is to be read once, as [`long_ones`], and the arguments that the call has.
fn asked_for_often() -> Vec<(&'static str, String, Value, Vec<(String, String)>, Value)> {
    let mut all = Vec::new();
    // Many open tags before one close tag, with blanks behind it, or inside the tag that follows. The parameters share one text.
    let blanks = |n: usize| " ".repeat(n);
    for (what, tags, behind, sharing) in [
        ("8,500 open tags before one close tag and 120,000 blanks", 8_500, blanks(120_000) + "x", 1),
        ("the same text in four parameters", 8_500, blanks(120_000) + "x", 4),
        ("2,000 open tags before one close tag and 30,000 blanks, in 16 parameters", 2_000, blanks(30_000) + "x", 16),
        ("8,500 open tags before one close tag, then a tag with 120,000 blanks, in four parameters", 8_500, format!("<{}x", blanks(120_000)), 4),
    ] {
        let text = format!("a{}</parameter>{behind}", "\n<parameter=y>".repeat(tags));
        all.push((what, "t".to_string(), shared_text(text, sharing), vec![("p0".to_string(), "b".to_string())], json!({"p0": "b"})));
    }
    // Many function tags while an open tag waits for its close tag, with blanks in the open tag, or before it.
    let functions = "</function>".repeat(10_000);
    for (what, text) in [
        ("10,000 function tags behind an open tag with 120,000 blanks", format!("a\n<parameter={}y>{functions}</parameter>x", blanks(120_000))),
        ("10,000 function tags behind a close tag, 120,000 blanks and an open tag", format!("a\n<parameter=z></parameter>{}<parameter=y>{functions}</parameter>x", blanks(120_000))),
    ] {
        all.push((what, "t".to_string(), shared_text(text, 4), vec![("p0".to_string(), "b".to_string())], json!({"p0": "b"})));
    }
    // A `type` that is no name, beside many values that each have other spellings.
    let odd = json!({"p": {"type": {"x": vec![0; 20_000]}, "enum": vec![true; 4_000]}});
    all.push(("4,000 values beside a type that holds 20,000 numbers", "t".to_string(), json!({"type": "object", "properties": odd}), vec![("p".to_string(), "true".to_string())], json!({"p": true})));
    all
}

/// Long names, long texts and many of them cost the check of a forced call and the reading of a call no more than the rest.
/// Measured is the check alone, as above; the reading is measured token by token.
#[test]
fn long_texts_do_not_grow_without_an_end() {
    let _alone = alone();
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let tok = Arc::new(Tokenizer::from_file(&d.join("tokenizer.json")).unwrap());
    let grammars = Arc::new(GrammarCompiler::new(&tok).unwrap());
    let mut bad = Vec::new();
    for (what, name, parameters, values, arguments) in long_ones().into_iter().map(|(a, b, c, d)| (a, b, c, d, None)).chain(asked_for_often().into_iter().map(|(a, b, c, d, e)| (a, b, c, d, Some(e)))) {
        let (g, spec) = (grammars.clone(), GrammarSpec::NamedTool { name: name.clone(), parameters: parameters.clone() });
        let before = resident(true);
        let (word, forced) = soon(what, move || g.check(&spec).map_err(|e| format!("{e:#}").chars().take(60).collect::<String>()));
        let memory = resident(false).saturating_sub(before) >> 10;
        let values: Vec<(&str, &str)> = values.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        let (calls, longest) = read_of(&name, &tok, &parameters, &values);
        println!("{what}: forced {:.0} ms, {memory} MiB, {word:?}; the longest step of the reading {:.0} ms", forced.as_secs_f64() * 1e3, longest.as_secs_f64() * 1e3);
        // Muse's reader takes no header that long for one of a call.
        let read = cfg!(dgx_muse) && name.len() > 512 || calls.len() == 1 && calls[0].as_object().unwrap().len() == values.len();
        let read = read && arguments.is_none_or(|a| calls[0] == a);
        if !read {
            bad.push(format!("{what}: the call was not read"));
        }
        if forced >= EACH || longest >= EACH || memory >= 200 {
            bad.push(format!("{what}: forced {forced:?}, read {longest:?}, {memory} MiB"));
        }
    }
    #[cfg(not(dgx_muse))]
    {
        // A call without `<tool_call>`, whose open tag has no `>` while function tags come; the last one closes it and the call.
        let (name, blanks) = ("t", " ".repeat(60_000));
        let value = format!("<function={name}>\n<parameter={blanks}{}>\nb\n</parameter>\n</function>", "<function=z".repeat(40_000));
        let (calls, _, whole) = read_reply(&value, &tok, &tool(name, &json!({"type": "object", "properties": {"p": {"type": "string"}}})));
        println!("40,000 function tags in an open tag without an end: read in {:.0} ms", whole.as_secs_f64() * 1e3);
        if whole >= EACH || calls != [json!({"<function=z".repeat(40_000): "b"})] {
            bad.push(format!("40,000 function tags in an open tag without an end: {} calls, {whole:?}", calls.len()));
        }
    }
    assert!(bad.is_empty(), "{}:\n{}", bad.len(), bad.join("\n"));
}

/// A very long name of the tool or of a parameter, with or without function tags in it, costs the check no more than its length.
#[test]
fn very_long_names_cost_their_length() {
    let _alone = alone();
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let grammars = Arc::new(GrammarCompiler::new(&Tokenizer::from_file(&d.join("tokenizer.json")).unwrap()).unwrap());
    let tags = if cfg!(dgx_muse) { "</atem:invoke>" } else { "</function>" }.repeat(20_000);
    let mut bad = Vec::new();
    for (what, name, parameter, text) in [
        ("2,000,000 blanks, a tag of a parameter and 20,000 function tags in the tool's name", format!("{}><parameter=p>{tags}", " ".repeat(2_000_000)), "p".into(), "<".into()),
        ("2,000,000 blanks in the tool's name, 20,000 function tags in the text", " ".repeat(2_000_000) + "t", "p".into(), format!("<{tags}")),
        ("1,000,000 letters in the tool's name, 20,000 function tags in the parameter's", "a".repeat(1_000_000), format!("x>{tags}"), "<".into()),
        ("1,000,000 blanks and 20,000 function tags in the parameter's name", "t".into(), format!("{}x>{tags}", " ".repeat(1_000_000)), "<".into()),
        ("1,023 letters in the tool's name, 20,000 function tags in the text", "a".repeat(1_023), "p".into(), format!("<{tags}")),
    ] {
        let parameters: Value = json!({"type": "object", "properties": Map::from_iter([(parameter, json!({"type": "string", "enum": [text]}))])});
        let (g, spec) = (grammars.clone(), GrammarSpec::NamedTool { name, parameters });
        let (word, time) = soon(what, move || g.check(&spec).map_err(|e| format!("{e:#}").chars().take(60).collect::<String>()));
        println!("{what}: {:.0} ms, {word:?}", time.as_secs_f64() * 1e3);
        if time >= EACH {
            bad.push(format!("{what}: {time:?}"));
        }
    }
    assert!(bad.is_empty(), "{}:\n{}", bad.len(), bad.join("\n"));
}

/// The estimate of what the grammar library writes out looks at each list once for every spelling of a reference to it. It has
/// an end of its own, 300,000 looks. With 36 spellings of 8,000 names it is not reached, with 45 it is, and the message is that
/// of too much work. Before it, no other limit holds.
#[test]
fn many_spellings_of_one_reference_end_in_the_estimate() {
    let _alone = alone();
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let grammars = Arc::new(GrammarCompiler::new(&Tokenizer::from_file(&d.join("tokenizer.json")).unwrap()).unwrap());
    for (what, list) in long_lists() {
        for n in [5, 36, 45, 400, 2_000] {
            let name = format!("{n} spellings of a reference to {what}");
            let (g, spec) = (grammars.clone(), GrammarSpec::NamedTool { name: "t".into(), parameters: spelled(n, list.clone()) });
            let before = resident(true);
            let (word, time) = soon(&name, move || g.compile(&spec).map_or_else(|e| format!("{e:#}").lines().next().unwrap_or_default().chars().take(110).collect(), |_| "made".to_string()));
            let memory = resident(false).saturating_sub(before) >> 10;
            println!("{name}: {:.0} ms, {memory} MiB, {word}", time.as_secs_f64() * 1e3);
            assert!(time < EACH && memory < 200, "{name}: {time:?}, {memory} MiB more");
            assert_eq!(word.contains("too many options and references"), n >= 45, "{name}: {word}");
        }
    }
}

/// The grammar of a forced call is made or refused soon, for one tool and for as many as a request may have.
#[test]
fn a_forced_call_is_checked_soon() {
    let _alone = alone();
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let grammars = Arc::new(GrammarCompiler::new(&Tokenizer::from_file(&d.join("tokenizer.json")).unwrap()).unwrap());
    for (name, parameters) in growing() {
        let bytes = parameters.to_string().len();
        let count = (200_000 / bytes).clamp(1, 300);
        let tools = (0..count).map(|i| (format!("t{i}"), parameters.clone())).collect();
        let specs = [GrammarSpec::NamedTool { name: "t".into(), parameters }, GrammarSpec::OneOfTools(tools)];
        for (spec, n) in specs.into_iter().zip([1, count]) {
            let grammars = grammars.clone();
            let (word, time) = soon(&format!("{name}, {n} tools"), move || grammars.compile(&spec).map_or_else(|e| format!("{e:#}").lines().next().unwrap_or_default().chars().take(90).collect(), |_| "made".to_string()));
            println!("{name}, {n} tools, {bytes} bytes each: {:.0} ms, {word}", time.as_secs_f64() * 1e3);
        }
    }
}

/// A call of such a tool that the request did not force is read soon, and the parameters that the schema names itself keep
/// their types. Of a schema that is a reference, the reader takes the parameters that stand there.
#[test]
fn a_call_is_read_soon() {
    let _alone = alone();
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let tok = Arc::new(Tokenizer::from_file(&d.join("tokenizer.json")).unwrap());
    for (name, parameters) in growing() {
        let mut own = parameters.clone();
        own["properties"]["n"] = json!({"type": "integer"});
        let typed = parameters.get("$ref").is_none();
        for (name, parameters, typed) in [(name.clone(), parameters, false), (format!("{name}, beside a parameter of its own"), own, typed)] {
            let tok = tok.clone();
            let ((calls, longest), _) = soon(&name, move || read(&tok, &parameters, &[("a", "0"), ("n", "5")]));
            println!("{name}: {:.1} ms", longest.as_secs_f64() * 1e3);
            assert_eq!(calls.len(), 1, "{name}");
            assert!(!typed || calls[0]["n"] == 5, "{name}: {calls:?}");
        }
    }
}

/// Behind the limit a call keeps the types that the tool's own parameters had before there was a limit.
#[test]
fn a_call_with_too_much_work_keeps_its_types() {
    let _alone = alone();
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    // One short text, allowed by 64 references to one long list, beside a number.
    let words: Vec<String> = (0..4_095).map(|i| format!("w{i}")).chain(["ok".to_string()]).collect();
    let narrow = json!({"type": "object", "required": ["n", "x"], "$defs": {"Word": {"enum": words}},
        "properties": {"n": {"type": "integer"}, "x": {"type": "string", "enum": ["ok"], "allOf": vec![reference("Word"); 64]}}});
    // 100 parameters that share one list of 10,000 numbers.
    let names: Vec<String> = (0..100).map(|i| format!("p{i:02}")).collect();
    let mut shared: Map<String, Value> = names.iter().map(|n| (n.clone(), reference("N"))).collect();
    shared.extend([("n".to_string(), json!({"type": "integer"})), ("s".to_string(), json!({"type": "string"})), ("z".to_string(), json!({"type": ["string", "null"]}))]);
    let shared = json!({"type": "object", "properties": shared, "$defs": {"N": {"enum": (0..10_000).collect::<Vec<_>>()}}});
    let values: Vec<(&str, &str)> = names.iter().map(|n| (n.as_str(), "5")).chain([("n", "7"), ("s", "5"), ("z", "null")]).collect();
    let mut want: Map<String, Value> = names.iter().map(|n| (n.clone(), json!(5))).collect();
    want.extend([("n".to_string(), json!(7)), ("s".to_string(), json!("5")), ("z".to_string(), json!(null))]);
    for (name, parameters, values, want) in [("64 references", narrow, vec![("n", "5"), ("x", "ok")], json!({"n": 5, "x": "ok"})), ("100 parameters", shared, values, Value::Object(want))] {
        let (calls, longest) = read(&tok, &parameters, &values);
        println!("{name}: {:.1} ms", longest.as_secs_f64() * 1e3);
        assert_eq!(calls, [want], "{name}");
    }
}

/// The limit grows with the call: a long list keeps its types. (It had them before there was a limit, too.)
#[test]
fn a_long_list_stays_typed() {
    let _alone = alone();
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let parameters = json!({"type": "object", "required": ["rows"],
        "properties": {"rows": {"anyOf": [{"type": "array", "items": reference("Row")}, {"type": "null"}], "default": null}, "ids": {"type": "array", "items": {"type": "integer"}}},
        "$defs": {"Color": {"enum": ["red", "green", "blue", "black"], "type": "string"},
            "Row": {"type": "object", "properties": {"id": {"type": "integer"}, "color": {"anyOf": [reference("Color"), {"type": "null"}]}, "note": {"type": "string"}}, "required": ["id"]}}});
    let rows: Vec<Value> = (0..5_000).map(|i| json!({"id": i, "color": if i % 3 == 0 { json!(null) } else { json!("blue") }, "note": "a"})).collect();
    let ids: Vec<usize> = (0..8_000).collect();
    let want = json!({"rows": rows, "ids": ids});
    let (a, b) = (want["rows"].to_string(), want["ids"].to_string());
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let (calls, longest) = read(&tok, &parameters, &[("rows", &a), ("ids", &b)]);
    println!("{} bytes, the longest step {:.1} ms", a.len() + b.len(), longest.as_secs_f64() * 1e3);
    assert!(calls == [want], "the long lists lost their types");
}

/// What people write is not refused for its size in the count: notes beside references, an object with very many names, and
/// two lists that hold together.
#[test]
fn ordinary_schemas_are_not_refused() {
    let _alone = alone();
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let grammars = GrammarCompiler::new(&Tokenizer::from_file(&d.join("tokenizer.json")).unwrap()).unwrap();
    let mut all = Vec::new();
    for (key, note) in [("nullable", json!(false)), ("deprecated", json!(true)), ("x-order", json!(3)), ("example", json!({"id": 1}))] {
        let mut defs: Map<String, Value> = (0..12).map(|i| (format!("C{i}"), json!({key: note, "$ref": format!("#/$defs/C{}", i + 1)}))).collect();
        defs.insert("C12".into(), json!({"type": "object", "properties": {"id": {"type": "integer"}}, key: note}));
        let list = json!({"type": "array", "items": {"$ref": "#/$defs/C0", key: note}});
        all.push((format!("{key} beside 13 references"), json!({"type": "object", "properties": {"a": list}, "$defs": defs})));
    }
    let names: Map<String, Value> = (0..2_000).map(|i| (format!("p{i}"), json!({"type": "string"}))).collect();
    all.push(("2,000 names".into(), json!({"type": "object", "properties": {"a": {"type": "object", "properties": names}}})));
    let codes = |from: usize| json!({"type": "string", "enum": (from..from + 160).map(|i| format!("sku{i:03}")).collect::<Vec<_>>()});
    all.push(("two lists of 160 codes".into(), json!({"type": "object", "properties": {"a": {"type": "array", "items": {"allOf": [codes(0), codes(80)]}}}})));
    // A definition with the name of a note, in a table of its own and in one inside another.
    for (place, defs) in [("$defs/common/xml", json!({"$defs": {"common": {"xml": {"type": "string"}}}})), ("x-defs/Item", json!({"x-defs": {"Item": {"type": "integer"}}}))] {
        let mut a = json!({"type": "object", "properties": {"n": {"$ref": format!("#/{place}")}}});
        a.as_object_mut().unwrap().extend(defs.as_object().unwrap().clone());
        all.push((format!("a reference to {place}"), json!({"type": "object", "properties": {"a": a}})));
    }
    let common = json!({"common": {"xml": {"type": "string"}, "x-id": {"type": "integer"}}});
    let a = json!({"type": "object", "properties": {"n": reference("common/xml"), "m": reference("common/x-id")}});
    all.push(("references into a table of the tool".into(), json!({"type": "object", "properties": {"a": a}, "$defs": common})));
    for (name, parameters) in all {
        let made = grammars.compile(&GrammarSpec::NamedTool { name: "t".into(), parameters });
        assert!(made.is_ok(), "{name}: {:#}", made.err().unwrap());
    }
}

/// What is over the limit is the client's fault, in words that help.
#[test]
fn too_much_work_is_refused_with_its_reason() {
    let _alone = alone();
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let grammars = GrammarCompiler::new(&Tokenizer::from_file(&d.join("tokenizer.json")).unwrap()).unwrap();
    let values = growing().into_iter().find(|(name, _)| name.starts_with("199,000 values") && name.contains("const")).unwrap();
    for (name, parameters) in joined().into_iter().chain([values]) {
        let e = grammars.compile(&GrammarSpec::NamedTool { name: "t".into(), parameters }).err().map(|e| format!("{e:#}")).unwrap_or_default();
        assert!(e.contains("too many options and references"), "{name}: {e:?}");
    }
}
