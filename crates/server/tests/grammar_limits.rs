//! A request grammar must never abort the server.
//!
//! llguidance lowers a Lark grammar recursively, one set of stack frames per rule in a reference chain. A chain of 1,000
//! rules (a chain grammar, about 25 KB of request) overflowed a tokio worker's 2 MiB stack and aborted the
//! process: SIGABRT, which no handler catches. Each case runs in a child process (this test binary, re-run with
//! DGX174_CHILD set), which compiles the grammar on a thread of a given stack (2 MiB, as a tokio worker's, unless the
//! case says otherwise); the parent requires the child to exit normally and report the grammar as compiled or refused.
//!
//! Needs the Qwen4 tokenizer.json: DGX_TOKENIZER, else $DGX_CHECKPOINT/tokenizer.json. Without one each test prints
//! "no tokenizer; skipped" and passes.
//!
//! `measure` (ignored) is the sizing sweep behind the limits in `dgx_server::grammar::limits`: DGX174_MEASURE lists
//! cases as `kind:n:stack_mib` (comma-separated); each prints one "DGX174 CHILD" line with the outcome and the compile
//! time, or the child's abort.

use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use dgx_server::grammar::{GrammarCompiler, GrammarSpec, limits};
use dgx_server::tokenizer::Tokenizer;
use serde_json::{Value as Json, json};

const TOKIO_STACK_MIB: usize = 2;

/// A chain grammar: `start` names every rule, and each rule references the next (`rK: "wK" rK+1?`).
fn chain(n: usize) -> String {
    let alts: Vec<String> = (0..n).map(|i| format!("r{i}")).collect();
    let defs: Vec<String> = (0..n).map(|i| format!("r{i}: \"w{i}\" r{}?", (i + 1) % n)).collect();
    format!("start: {}\n{}\n", alts.join(" | "), defs.join("\n"))
}

/// A wide, shallow grammar: `start` names n rules, each a literal; no chains.
fn flat(n: usize) -> String {
    let alts: Vec<String> = (0..n).map(|i| format!("r{i}")).collect();
    let defs: Vec<String> = (0..n).map(|i| format!("r{i}: \"word{i}\"")).collect();
    format!("start: {}\n{}\n", alts.join(" | "), defs.join("\n"))
}

/// About `bytes` of Lark in 256 rules with long literals (wide and shallow).
fn big_lark(bytes: usize) -> String {
    let w = (bytes / 256).saturating_sub(16).max(1);
    let alts: Vec<String> = (0..256).map(|i| format!("r{i}")).collect();
    let defs: Vec<String> = (0..256).map(|i| format!("r{i}: \"{}{i}\"", "x".repeat(w))).collect();
    format!("start: {}\n{}\n", alts.join(" | "), defs.join("\n"))
}

/// A schema nesting arrays `n` deep (JSON depth 2n + 1).
fn deep_schema(n: usize) -> Json {
    let mut s = json!({"type": "integer"});
    for _ in 0..n {
        s = json!({"type": "array", "items": s});
    }
    s
}

/// An object schema with about `bytes` of string properties (each with a description).
fn wide_schema(bytes: usize) -> Json {
    let n = (bytes / 96).max(1);
    let props: serde_json::Map<String, Json> =
        (0..n).map(|i| (format!("p{i}"), json!({"type": "string", "description": format!("property {i} {}", "d".repeat(48))}))).collect();
    json!({"type": "object", "properties": props})
}

/// Chain variants that hide the chain from a scanner that does not lex as llguidance does.
/// Each is n rules deep for llguidance.
fn hidden_chain(kind: &str, n: usize) -> String {
    let last = |i: usize| i + 1 == n;
    let defs: Vec<String> = (0..n)
        .map(|i| match kind {
            // every element optional: a mask walk descends the chain
            "optchain" => if last(i) { format!("r{i}: \"w\"?") } else { format!("r{i}: \"w\"? r{}?", i + 1) },
            "toptchain" => if last(i) { format!("T{i}: \"w\"?") } else { format!("T{i}: \"w\"? T{}?", i + 1) },
            // terminals: a token chain (tokens cannot be circular, so the last ends it)
            "tchain" => if last(i) { format!("T{i}: \"w{i}\"") } else { format!("T{i}: \"w{i}\" T{}?", i + 1) },
            // hyphenated rule names, which the lexer allows
            "hyphen" => format!("r-{i}: \"w{i}\" r-{}?", (i + 1) % n),
            // a regex that spans a line: `fake:` is inside it
            "mlregex" => format!("r{i}: /w\nfake{i}: / r{}?", (i + 1) % n),
            // `r1Q` lexes as the rule r1, then the terminal Q
            "mixcase" => if last(i) { format!("r{i}: \"w{i}\"") } else { format!("r{i}: \"w{i}\" (r{}Q)?", i + 1) },
            _ => chain_rule(i, n),
        })
        .collect();
    let body = defs.join("\n");
    match kind {
        "tchain" | "toptchain" => format!("start: T0\n{body}\n"),
        "hyphen" => format!("start: r-0\n{body}\n"),
        "mixcase" => format!("start: r0\nQ: \"q\"\n{body}\n"),
        // a `#` comment holding `%json {`, which a scanner reading only `//` comments would skip to a closing brace
        "hashjson" => format!("start: r0 # %json {{\n{body}\n"),
        // the chain inside a nested %lark grammar
        "larkblock" => format!("start: %lark {{\nstart: r0\n{body}\n}}\n"),
        _ => format!("start: r0\n{body}\n"),
    }
}

fn chain_rule(i: usize, n: usize) -> String {
    format!("r{i}: \"w{i}\" r{}?", (i + 1) % n)
}

/// A JSON schema whose `$defs` chain n deep through `$ref` (each may stop with null), about 60 bytes a level.
fn ref_chain_schema(n: usize) -> Json {
    let defs: serde_json::Map<String, Json> = (0..n)
        .map(|i| {
            let next = if i + 1 == n { json!({"type": "integer"}) } else { json!({"$ref": format!("#/$defs/d{}", i + 1)}) };
            (format!("d{i}"), json!({"anyOf": [{"type": "null"}, next]}))
        })
        .collect();
    json!({"$defs": defs, "$ref": "#/$defs/d0"})
}

/// A request grammar from a JSON file (the `file` case, for probes): exactly one of {"lark": STRING},
/// {"json_schema": VALUE}, {"regex": STRING}, {"choice": [STRING, ...]}, {"named_tool": [NAME, PARAMS]},
/// {"any_tools": [[NAME, PARAMS], ...]}, {"one_of_tools": [[NAME, PARAMS], ...]}, {"json_object": true}.
fn spec_from_file(path: &str) -> GrammarSpec {
    let v: Json = serde_json::from_slice(&std::fs::read(path).expect("probe file reads")).expect("probe file is JSON");
    let tools = |a: &Json| -> Vec<(String, Json)> {
        a.as_array().expect("tool list").iter().map(|t| (t[0].as_str().expect("tool name").to_string(), t[1].clone())).collect()
    };
    let o = v.as_object().expect("probe file is an object");
    let (k, x) = o.iter().next().expect("one key");
    match k.as_str() {
        "lark" => GrammarSpec::Lark(x.as_str().expect("lark string").to_string()),
        "json_schema" => GrammarSpec::JsonSchema(x.clone()),
        "regex" => GrammarSpec::Regex(x.as_str().expect("regex string").to_string()),
        "choice" => GrammarSpec::Choice(x.as_array().expect("choice list").iter().map(|s| s.as_str().expect("choice string").to_string()).collect()),
        "named_tool" => GrammarSpec::NamedTool { name: x[0].as_str().expect("tool name").to_string(), parameters: x[1].clone() },
        "any_tools" => GrammarSpec::AnyTools(tools(x)),
        "one_of_tools" => GrammarSpec::OneOfTools(tools(x)),
        "json_object" => GrammarSpec::JsonObject,
        _ => panic!("unknown probe key {k}"),
    }
}

fn spec(kind: &str, n: usize) -> GrammarSpec {
    match kind {
        "chain" => GrammarSpec::Lark(chain(n)),
        // chain1: the chain entered from r0 alone (`start: r0`), so the first mask stays small; the K5 shape's start
        // names every rule, which llguidance's 2,000-items-per-row parser limit refuses at the first mask
        "chain1" | "tchain" | "hyphen" | "mlregex" | "mixcase" | "hashjson" | "larkblock" | "optchain" | "toptchain" => {
            GrammarSpec::Lark(hidden_chain(kind, n))
        }
        "json_ref_chain" => GrammarSpec::JsonSchema(ref_chain_schema(n)),
        // bare `$ref` hops (about 28 bytes a level), ending in an integer
        "json_bare_ref" => {
            let defs: serde_json::Map<String, Json> = (0..n)
                .map(|i| (format!("d{i}"), if i + 1 == n { json!({"type": "integer"}) } else { json!({"$ref": format!("#/$defs/d{}", i + 1)}) }))
                .collect();
            GrammarSpec::JsonSchema(json!({"$defs": defs, "$ref": "#/$defs/d0"}))
        }
        // the same hops, reached through a tool's parameter
        "param_bare_ref" => {
            let GrammarSpec::JsonSchema(chain) = spec("json_bare_ref", n) else { unreachable!() };
            let parameters = json!({"type": "object", "$defs": chain["$defs"], "properties": {"v": {"type": "array", "items": {"$ref": "#/$defs/d0"}}}, "required": ["v"]});
            GrammarSpec::NamedTool { name: "t".into(), parameters }
        }
        // one definition of about 10 KB, used by n parameters
        "param_uses" => {
            let values: Vec<String> = (0..1_000).map(|i| format!("w{i:05}")).collect();
            let properties: serde_json::Map<String, Json> = (0..n).map(|i| (format!("p{i}"), json!({"type": "array", "items": {"$ref": "#/$defs/E"}}))).collect();
            GrammarSpec::NamedTool { name: "t".into(), parameters: json!({"type": "object", "$defs": {"E": {"enum": values}}, "properties": properties}) }
        }
        // n parameters beside null, all of one definition with 1,000 options that lead back to it
        "param_wide" => {
            let options = vec![json!({"$ref": "#/$defs/W"}); 1_000];
            let properties: serde_json::Map<String, Json> = (0..n).map(|i| (format!("p{i}"), json!({"anyOf": [{"$ref": "#/$defs/W"}, {"type": "null"}]}))).collect();
            GrammarSpec::NamedTool { name: "t".into(), parameters: json!({"type": "object", "$defs": {"W": {"anyOf": options}}, "properties": properties}) }
        }
        // n nested groups around one literal
        "regex_nest" => GrammarSpec::Regex(format!("{}a{}", "(".repeat(n), ")".repeat(n))),
        // n nested parentheses in a Lark rule
        "lark_nest" => GrammarSpec::Lark(format!("start: {}\"a\"{}\n", "(".repeat(n), ")".repeat(n))),
        "flat" => GrammarSpec::Lark(flat(n)),
        "lark_bytes" => GrammarSpec::Lark(big_lark(n)),
        "json_depth" => GrammarSpec::JsonSchema(deep_schema(n)),
        "json_bytes" => GrammarSpec::JsonSchema(wide_schema(n)),
        "regex_bytes" => GrammarSpec::Regex((0..n / 7).map(|i| format!("w{i:05}")).collect::<Vec<_>>().join("|")),
        _ => panic!("unknown case kind {kind}"),
    }
}

fn tokenizer() -> Option<PathBuf> {
    std::env::var_os("DGX_TOKENIZER")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("DGX_CHECKPOINT").map(|c| PathBuf::from(c).join("tokenizer.json")))
        .filter(|p| p.is_file())
}

/// The child: compile one case on a thread of the case's stack and say what happened (an abort says nothing).
fn child(case: &str) {
    // `file:PATH:mib` reads the grammar from PATH (spec_from_file); PATH may not hold ':'
    let f: Vec<&str> = case.split(':').collect();
    let (kind, mib) = (f[0].to_string(), f[2].parse::<usize>().unwrap());
    let n = if kind == "file" { 0 } else { f[1].parse::<usize>().unwrap() };
    let path = tokenizer().expect("the parent checked the tokenizer");
    let tok = Tokenizer::from_file(&path).expect("tokenizer loads");
    let gc = GrammarCompiler::new(&tok).expect("grammar compiler");
    let im_end = tok.im_end;
    let s = if kind == "file" { spec_from_file(f[1]) } else { spec(&kind, n) };
    let out = std::thread::Builder::new()
        .stack_size(mib << 20)
        .spawn(move || {
            let t = Instant::now();
            let r = gc.compile(&s);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            match r {
                // the first mask and one token, on this (the caller's) stack, as the engine's worker runs them
                Ok(mut m) => {
                    let t = Instant::now();
                    // then up to 15 more tokens (an all-optional chain is walked deeper), stopping once only EOS is left
                    let mut first = 0;
                    let mut steps = 0;
                    let step = (|| -> Result<(), String> {
                        for k in 0..16 {
                            let v = m.mask().map_err(|e| format!("{e:#}"))?;
                            if k == 0 {
                                first = v.num_set();
                            }
                            // the end of message is allowed once the grammar accepts: never consume it
                            let Some(tok) = v.iter().find(|&t| t != im_end) else { break };
                            m.consume(tok).map_err(|e| format!("{e:#}"))?;
                            steps += 1;
                        }
                        Ok(())
                    })();
                    let ms2 = t.elapsed().as_secs_f64() * 1e3;
                    match step {
                        Ok(()) if steps > 0 => {
                            format!("compiled in {ms:.1} ms; first mask {first} allowed, one token consumed ({steps} in all), in {ms2:.1} ms")
                        }
                        Ok(()) => format!("compiled in {ms:.1} ms; first mask/consume failed in {ms2:.1} ms: no token allowed"),
                        Err(e) => format!("compiled in {ms:.1} ms; first mask/consume failed in {ms2:.1} ms: {e}"),
                    }
                }
                Err(e) => format!("refused in {ms:.1} ms: {e:#}"),
            }
        })
        .unwrap()
        .join()
        .unwrap();
    println!("DGX174 CHILD {case}: {out}");
}

/// Runs `case` in a child process: (exited normally with a report, the report or the abort).
fn run_child(test: &str, case: &str) -> (bool, String) {
    let exe = std::env::current_exe().unwrap();
    let o = Command::new(exe)
        .args(["--exact", test, "--nocapture", "--test-threads", "1", "--include-ignored"])
        .env("DGX174_CHILD", case)
        .output()
        .expect("child runs");
    let text = String::from_utf8_lossy(&o.stdout).into_owned() + &String::from_utf8_lossy(&o.stderr);
    // libtest writes "test NAME ... " before the child's own output, on the same line
    let line = text.lines().find_map(|l| l.find("DGX174 CHILD").map(|k| l[k..].to_string()));
    let ok = o.status.success() && line.is_some();
    let line = line.unwrap_or_else(|| format!("DGX174 CHILD {case}: no report; child {} (stack overflow: {})", o.status, text.contains("overflowed its stack")));
    println!("{line}");
    (ok, line)
}

/// Some(()) when the test should run here; prints the skip otherwise. A child runs its case and returns None.
fn parent(test: &str) -> Option<()> {
    if let Ok(case) = std::env::var("DGX174_CHILD") {
        child(&case);
        return None;
    }
    if tokenizer().is_none() {
        eprintln!("{test}: no tokenizer; skipped");
        return None;
    }
    Some(())
}

#[test]
fn a_long_rule_chain_never_aborts_the_server() {
    const T: &str = "a_long_rule_chain_never_aborts_the_server";
    if parent(T).is_none() {
        return;
    }
    // 1,000 aborted a 2 MiB stack in a probe
    let (ok, line) = run_child(T, &format!("chain:1000:{TOKIO_STACK_MIB}"));
    assert!(ok, "chain 1000 on a tokio-sized stack: the child did not exit normally with a report (an abort): {line}");
    // it compiles; its first mask is llguidance's row-size error (the K5 first-mask class), an error, not an abort
    assert!(line.contains(": compiled in "), "chain 1000: {line}");
    let (ok, line) = run_child(T, &format!("chain1:1000:{TOKIO_STACK_MIB}"));
    assert!(ok && line.contains("one token consumed"), "chain1 1000: {line}");
}

#[test]
fn a_long_ref_chain_never_aborts_the_server() {
    // AC 3 (12-17): llguidance lowers a JSON schema's $ref targets recursively, one set of frames per hop, and the
    // nesting limit does not count hops. 4,300 `anyOf [null, $ref next]` levels are 260 KB, under the byte limit, and
    // overflowed the 64 MiB compile thread (SIGABRT); on a 1 GiB stack the same schema compiles.
    const T: &str = "a_long_ref_chain_never_aborts_the_server";
    if parent(T).is_none() {
        return;
    }
    for case in [format!("json_ref_chain:4300:{TOKIO_STACK_MIB}"), format!("json_bare_ref:8000:{TOKIO_STACK_MIB}")] {
        let (ok, line) = run_child(T, &case);
        assert!(ok, "{case}: the child did not exit normally with a report (an abort): {line}");
    }
}

#[test]
fn the_ref_limit_holds_on_a_tokio_stack() {
    // json_bare_ref:n weighs n + 3 (the root, $defs and a definition, then one level a hop): at the limit it compiles
    // and is walked to its end; one hop more is refused before llguidance sees it
    const T: &str = "the_ref_limit_holds_on_a_tokio_stack";
    if parent(T).is_none() {
        return;
    }
    let k = limits::JSON_MAX_REF_DEPTH;
    for (case, want) in [
        (format!("json_bare_ref:{}:{TOKIO_STACK_MIB}", k - 3), "one token consumed".to_string()),
        (format!("json_bare_ref:{}:{TOKIO_STACK_MIB}", k - 2), format!("chains $ref definitions {} levels deep, nesting counted; the limit is {k}", k + 1)),
    ] {
        let (ok, line) = run_child(T, &case);
        assert!(ok && line.contains(&want), "{case}: want {want:?}: {line}");
    }
}

/// A parameter's reference reaches the tool's definitions, so their limits hold there too: a chain below the limit
/// compiles, one over it is refused, and so are definitions whose uses add up to more than the grammar may hold.
#[test]
fn definitions_behind_a_parameter_never_abort_the_server() {
    const T: &str = "definitions_behind_a_parameter_never_abort_the_server";
    if parent(T).is_none() {
        return;
    }
    let k = limits::JSON_MAX_REF_DEPTH;
    for (case, want) in [
        (format!("param_bare_ref:{}:{TOKIO_STACK_MIB}", k - 50), "one token consumed"),
        (format!("param_bare_ref:{}:{TOKIO_STACK_MIB}", k + 1), "levels deep, nesting counted; the limit is"),
        (format!("param_bare_ref:8000:{TOKIO_STACK_MIB}"), "refused in"),
        (format!("param_uses:10:{TOKIO_STACK_MIB}"), "one token consumed"),
        (format!("param_uses:1000:{TOKIO_STACK_MIB}"), "too many options and references"),
        (format!("param_wide:1000:{TOKIO_STACK_MIB}"), "refused in"),
    ] {
        let (ok, line) = run_child(T, &case);
        assert!(ok && line.contains(want), "{case}: want {want:?}: {line}");
    }
}

#[test]
fn the_limits_hold_on_a_tokio_stack() {
    // The compile runs on its own thread, so a chain at the limit compiles when the caller has 2 MiB (1,000 aborted
    // there before the limits existed); one rule more, and the widest flat grammar one rule over, are refused, not compiled.
    const T: &str = "the_limits_hold_on_a_tokio_stack";
    if parent(T).is_none() {
        return;
    }
    let n = limits::LARK_MAX_CHAIN; // chain(n) is start plus n rules: n + 1 deep
    let r = limits::LARK_MAX_RULES; // flat(r) defines start plus r rules
    for (case, want) in [
        (format!("chain1:{}:{TOKIO_STACK_MIB}", n - 1), "one token consumed".to_string()),
        (format!("chain1:{n}:{TOKIO_STACK_MIB}"), format!("chain is {} levels deep, nested groups counted (from start); the limit is {n}", n + 1)),
        (format!("chain:{n}:{TOKIO_STACK_MIB}"), format!("chain is {} levels deep, nested groups counted (from start); the limit is {n}", n + 1)),
        // compiles; its 19,999-way first row is over llguidance's 2,000 items, so the first mask is an error
        (format!("flat:{}:{TOKIO_STACK_MIB}", r - 1), ": compiled in ".to_string()),
        (format!("flat:{r}:{TOKIO_STACK_MIB}"), format!("defines {} rules and terminals; the limit is {r}", r + 1)),
    ] {
        let (ok, line) = run_child(T, &case);
        assert!(ok && line.contains(&want), "{case}: want {want:?}: {line}");
    }
}

#[test]
fn lark_scanner_reads_definitions_and_references() {
    let src = "?start: a | b // comment: x y\nb.2: \"x:y\" /re:g/ c\na: %json {\"type\": \"object\", \"properties\": {\"k:\": {}}}\n\
               c: <[123]> A\n   | \"z\" a\nA: \"q\"\n%ignore \" \"\n";
    let d = limits::lark_defs(src);
    let names: Vec<&str> = d.iter().map(|(n, _, _)| n.as_str()).collect();
    assert_eq!(names, ["start", "b", "a", "c", "A"], "{d:?}");
    assert_eq!(d[0].1, ["a", "b"]);
    assert_eq!(d[1].1, ["c"]);
    assert!(d[2].1.is_empty(), "{d:?}");
    assert_eq!(d[3].1, ["A", "a"]);
    // start -> a; start -> b -> c -> A: 4 deep (a is entered once, from start)
    assert_eq!(limits::lark_chain(&d), (4, "start".to_string()));
    // the K5 shape, a cycle r9 -> r0 included: start plus 10 rules
    assert_eq!(limits::lark_chain(&limits::lark_defs(&chain(10))).0, 11);
    // each hiding form is seen at its full depth (or deeper: the scan fails closed)
    for kind in ["tchain", "hyphen", "mlregex", "mixcase", "hashjson", "larkblock"] {
        let d = limits::lark_chain(&limits::lark_defs(&hidden_chain(kind, 50))).0;
        assert!(d >= 51, "{kind}: chain seen {d} deep, want >= 51");
    }
    // a header with attributes and a parametric rule are definitions
    let d = limits::lark_defs("start: a\na[capture=\"x\"]: b\nb::_ : \"z\"\n%override c.2: a\n");
    let names: Vec<&str> = d.iter().map(|(n, _, _)| n.as_str()).collect();
    assert_eq!(names, ["start", "a", "b", "c"], "{d:?}");
    // %json values of any JSON type, spanning lines and holding names, are skipped
    let d = limits::lark_defs("start: %json {\n\"x\": \"r0 }\"\n}\nr0: %json [1, {\"a\": \"}\"}]\n");
    assert_eq!(d.iter().map(|(n, r, _)| (n.as_str(), r.len())).collect::<Vec<_>>(), [("start", 0), ("r0", 0)], "{d:?}");
    // nesting: ( and [ groups, and a regex's groups on top of the group it sits in
    let d = limits::lark_defs("start: (\"a\" [b /((x)\\()/]) \"c\"\n| (\"d\")\nb: \"y\"\n");
    assert_eq!((d[0].2, d[1].2), (4, 0), "{d:?}");
    // start weighs 1 + 4, b 1
    assert_eq!(limits::lark_chain(&d), (6, "start".to_string()));
}

#[test]
fn size_and_depth_limits_refuse_one_over() {
    use limits::{JSON_MAX_BYTES, JSON_MAX_DEPTH, LARK_MAX_BYTES, TEXT_MAX_BYTES, check};
    let ok = |s: &GrammarSpec| check(s).is_ok();
    let err = |s: &GrammarSpec| check(s).unwrap_err();
    // a comment pads Lark without adding rules
    let lark = |n: usize| GrammarSpec::Lark(format!("start: \"a\"\n//{}", "x".repeat(n - 13)));
    assert!(ok(&lark(LARK_MAX_BYTES)));
    assert!(err(&lark(LARK_MAX_BYTES + 1)).contains(&format!("is {} bytes; the limit is {LARK_MAX_BYTES}", LARK_MAX_BYTES + 1)));
    assert!(ok(&GrammarSpec::Regex("a".repeat(TEXT_MAX_BYTES))));
    assert!(err(&GrammarSpec::Regex("a".repeat(TEXT_MAX_BYTES + 1))).contains("the regex is"));
    assert!(err(&GrammarSpec::Choice(vec!["a".repeat(TEXT_MAX_BYTES / 2), "b".repeat(TEXT_MAX_BYTES / 2 + 1)])).contains("the choice list is"));
    assert_eq!(limits::json_depth(&deep_schema(JSON_MAX_DEPTH - 1)), JSON_MAX_DEPTH);
    assert!(ok(&GrammarSpec::JsonSchema(deep_schema(JSON_MAX_DEPTH - 1))));
    assert!(err(&GrammarSpec::JsonSchema(deep_schema(JSON_MAX_DEPTH))).contains(&format!("nests {} levels deep; the limit is {JSON_MAX_DEPTH}", JSON_MAX_DEPTH + 1)));
    let big = wide_schema(JSON_MAX_BYTES + 4096);
    assert!(err(&GrammarSpec::JsonSchema(big.clone())).contains(&format!("the limit is {JSON_MAX_BYTES}")));
    assert!(err(&GrammarSpec::NamedTool { name: "f".into(), parameters: big }).contains("tool \"f\"'s parameters schema"));
    // each tool under the limit, together over it
    let half = wide_schema(JSON_MAX_BYTES / 2 + 4096);
    let tools = vec![("f".to_string(), half.clone()), ("g".to_string(), half)];
    assert!(err(&GrammarSpec::AnyTools(tools)).contains("the 2 tools' parameter schemas are"));
}

/// Lists of texts alone are held to the limit too: 256 parameters that refer to one text of 4 KiB.
#[test]
fn lists_of_texts_count_once_for_each_use() {
    use limits::check;
    let tool = |n: usize| {
        let properties: serde_json::Map<String, Json> = (0..n).map(|i| (format!("p{i}"), json!({"$ref": "#/$defs/L"}))).collect();
        GrammarSpec::NamedTool { name: "t".into(), parameters: json!({"type": "object", "properties": properties, "$defs": {"L": {"enum": ["a".repeat(4096)]}}}) }
    };
    assert_eq!(check(&tool(200)), Ok(()));
    let refused = check(&tool(256)).unwrap_err();
    assert!(refused.contains("the listed values") && refused.contains("bytes"), "{refused}");
}

/// A grammar over the parser's run-time limit is the client's fault; a token the grammar does not allow is ours.
#[test]
fn a_matcher_failure_says_whose_fault_it_is() {
    use dgx_server::engine::EngineEvent;
    use dgx_server::grammar::failure_event;
    let Some(path) = tokenizer() else { return eprintln!("no tokenizer; skipped") };
    let tok = Tokenizer::from_file(&path).unwrap();
    let gc = GrammarCompiler::new(&tok).unwrap();
    let event = |e: anyhow::Error| failure_event(format!("grammar: {e:#}"));

    // llguidance allows 2,000 items in a parser row; this grammar has one per rule once "w" is read
    let mut m = gc.compile(&GrammarSpec::Lark(flat(2_500))).unwrap();
    let e = (|| {
        for _ in 0..4 {
            let next = m.mask()?.iter().find(|&t| t != tok.im_end).expect("a token is allowed");
            m.consume(next)?;
        }
        anyhow::Ok(())
    })()
    .expect_err("the grammar passes the row limit");
    assert!(matches!(event(e), EngineEvent::Grammar(_)));

    let mut m = gc.compile(&GrammarSpec::Choice(vec!["ready".into()])).unwrap();
    let wrong = tok.encode("other")[0];
    assert!(!m.mask().unwrap().is_allowed(wrong));
    let got = event(m.consume(wrong).expect_err("the grammar does not allow this token"));
    assert!(matches!(&got, EngineEvent::Error(s) if s.contains("doesn't satisfy the grammar")), "{got:?}");
}

#[test]
#[ignore = "sizing sweep: set DGX174_MEASURE"]
fn measure() {
    const T: &str = "measure";
    if parent(T).is_none() {
        return;
    }
    let cases = std::env::var("DGX174_MEASURE").unwrap_or_default();
    for case in cases.split(',').filter(|c| !c.is_empty()) {
        run_child(T, case);
    }
}
