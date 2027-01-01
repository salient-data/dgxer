//! `dgxer report`: one text file that describes an installation, for a problem report.
//!
//! The file holds no key, prompt, reply, path, host name, user name or address. That follows from how it is made, not
//! from a search for private text afterwards: every line is a number, a yes or no, a version, or a word from a list in
//! this file. Text that a user, a client or another program wrote is never copied. A value that is on no list shows as
//! [`HIDDEN`], and a line of a server's log is only counted.
//!
//! The command writes the file and sends nothing.

use crate::native::{Check, Health, Level, RunRecord};
use crate::recipe::{Origin, Resolved, revision_group};
use crate::store::builtin_shown;
use anyhow::{Context as _, Result};
use std::collections::BTreeMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use toml::Value;

/// What stands in the place of a value that is on no list.
pub const HIDDEN: &str = "(set, not shown)";

/// The server's settings that hold a number, or true or false. Their values are shown.
pub const NUMBERS: &[&str] = &[
    "port", "max_model_len", "max_body_bytes", "retry_after_s", "sse_ping_s", "stream_budget_bytes", "max_waiting", "queue_timeout_s", "vision",
    "vision_max_image_pixels", "vision_max_decoded_bytes", "vision_min_pixels", "vision_max_aspect", "vision_steps_per_round", "lanes", "snapshots", "kv_tokens", "pass_rows",
    "prefill_rows_per_round", "prefill_first", "pack_admission", "admit_window_ms", "first_round_ahead", "prefill_quantum_ms", "reserve_max_new",
    "round_tokens", "default_lanes", "turn_cache", "prompt_snap", "decode_page_swap", "health_clean_rounds", "cache_insert_check",
    "nonspec_max_rows", "spec", "fixed_depth", "conf_stop", "batch_depth", "batch_conf_stop", "cum_stop", "copy_first", "lane_window",
    "round_soft_ms", "round_soft_alpha", "round_soft_rows", "round_soft_rows2", "round_soft_probe", "soft_48_to_64", "cost_alpha", "cost_prior",
    "rounds_queued", "round_watchdog_s", "round_watchdog_long_s", "copy", "copy_match", "copy_buckets_log2", "copy_c_min", "copy_max_lanes",
    "copy_shadow_min_len", "copy_shadow_min_emit", "copy_sampled_min_len", "copy_probe", "copy_mtp_reserve", "copy_proven_num", "copy_proven_den",
    "copy_silent_rounds", "min_tier_rows", "kv_bf16", "grid_stride", "hc_fuse", "moe_w4a16_tiled_min", "moe_residual", "moe_static_scale",
    "ple_history_copy", "ple_cache_bytes", "ple_cache_ways", "ple_rings", "ple_queue_depth", "ple_sqpoll", "ple_sqpoll_idle_ms", "ple_poll_ms",
];

/// The settings that hold a word, with the words that are shown.
pub const WORDS: &[(&str, &[&str])] = &[
    ("qwen4_default_effort", &["off", "low", "high", "xhigh"]),
    ("qwen4_dense_precision", &["fp8", "bf16"]),
    ("round_rows", &["32", "40", "48", "64"]),
    ("pf_topk", &["rc", "sb", "check"]),
    ("snap_retention", &["lru", "recent2"]),
    ("lane_cap", &["off", "on"]),
    ("moe_w4a16", &["0", "1", "off", "on", "false", "true", "no", "yes", "warp"]),
];

/// The settings that hold other text: a path, a name, an address or the key. Their values are never shown. `host` is
/// shown as one of three words ([`listens`]).
pub const TEXTS: &[&str] = &[
    "host", "checkpoint", "model", "packed", "chat_template", "tokenizer", "api_key", "api_key_file", "copy_width", "ple_rows", "ple_sqpoll_cpus",
    "ple_reader_cpu", "allowed_hosts", "drafter_checkpoint", "drafter_packed",
];

/// Phrases that are counted in a server's log. The lines that hold them are not copied.
pub const PHRASES: &[&str] = &[
    "panicked at", "device error", "worker reset done", "the PLE reader failed", "CUDA_ERROR_OUT_OF_MEMORY", "CUDA_ERROR_LAUNCH_FAILED",
    "left out of the prompt",
];

/// The leading version number of `s` ("7.0.0-1028-nvidia" gives "7.0.0-1028"): digits, with dots and dashes between them.
/// What follows can be a name that somebody gave a build of their own.
pub fn version_number(s: &str) -> String {
    let s = s.trim().trim_start_matches('v');
    let end = s.find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-')).unwrap_or(s.len());
    let v = s[..end].trim_end_matches(['.', '-']);
    if v.is_empty() || v.len() > 32 { "unknown".into() } else { v.into() }
}

/// `s` when it is one of `words`, else [`HIDDEN`].
fn word(s: &str, words: &[&str]) -> String {
    if words.contains(&s) { s.into() } else { HIDDEN.into() }
}

/// Who can reach a server bound to `host`.
pub fn listens(host: &str) -> &'static str {
    match host {
        "127.0.0.1" | "::1" | "[::1]" | "localhost" => "this machine only",
        "" | "0.0.0.0" | "::" | "[::]" => "every address",
        _ => "one other address",
    }
}

/// One `[serve]` setting as `name = value`, or None for a name that is not a setting: it can be anything.
pub fn setting_line(key: &str, v: &Value) -> Option<String> {
    let text = match v {
        Value::String(s) => s.trim().to_string(),
        Value::Integer(_) | Value::Float(_) | Value::Boolean(_) => v.to_string(),
        _ => String::new(),
    };
    let shown = if key == "host" {
        listens(&text).to_string()
    } else if NUMBERS.contains(&key) {
        let plain = text.parse::<bool>().is_ok() || text.parse::<f64>().is_ok_and(f64::is_finite);
        if plain { text } else { HIDDEN.into() }
    } else if let Some((_, words)) = WORDS.iter().find(|(k, _)| *k == key) {
        word(&text, words)
    } else if TEXTS.contains(&key) {
        HIDDEN.into()
    } else {
        return None;
    };
    Some(format!("{key} = {shown}"))
}

/// How this dgxer was installed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Install {
    Container,
    Source,
    /// A source tree, or a command copied out of the image.
    Other,
}

/// What a container's last state says: its state, exit code and whether the kernel ended it for memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ended {
    pub state: &'static str,
    pub code: i32,
    pub out_of_memory: bool,
}

/// The format of the `docker inspect` that [`parse_ended`] reads.
pub const ENDED_FORMAT: &str = "{{.State.Status}} {{.State.ExitCode}} {{.State.OOMKilled}}";

/// Reads [`ENDED_FORMAT`]'s line.
pub fn parse_ended(line: &str) -> Option<Ended> {
    let f: Vec<&str> = line.split_whitespace().collect();
    let [state, code, oom] = f.as_slice() else { return None };
    let state = ["created", "running", "paused", "restarting", "removing", "exited", "dead"].into_iter().find(|s| s == state)?;
    Some(Ended { state, code: code.parse().ok()?, out_of_memory: *oom == "true" })
}

/// One server that `dgxer start` recorded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Server {
    container: bool,
    listens: &'static str,
    port: u16,
    /// Seconds since its start.
    age_s: u64,
    running: bool,
    health: Option<u16>,
    /// The model and the longest context of the kernels it loaded.
    kernels: Option<(&'static str, u64)>,
    degraded: bool,
    waiting: bool,
    log: BTreeMap<&'static str, usize>,
}

/// Reads the server's `x-dgxer-kernels` header: "qwen4 up to 262144 tokens".
fn parse_kernels(s: &str) -> Option<(&'static str, u64)> {
    let f: Vec<&str> = s.split_whitespace().collect();
    let [family, "up", "to", n, "tokens"] = f.as_slice() else { return None };
    Some((crate::update::MODELS.iter().copied().find(|x| x == family)?, n.parse().ok()?))
}

/// How many lines of `log` hold each of [`PHRASES`]; a phrase that no line holds is left out.
pub fn count_phrases(log: &str) -> BTreeMap<&'static str, usize> {
    PHRASES.iter().map(|p| (*p, log.lines().filter(|l| l.contains(p)).count())).filter(|(_, n)| *n > 0).collect()
}

impl Server {
    /// From a run record, the answer of its `/health` and its log's text.
    pub fn new(r: &RunRecord, running: bool, health: Option<&Health>, log: &str, now: u64) -> Server {
        let has = |p: &str| health.is_some_and(|h| h.text.lines().any(|l| l.starts_with(p)));
        Server {
            container: r.container.is_some(),
            listens: listens(&r.host),
            port: r.port,
            age_s: now.saturating_sub(r.started),
            running,
            health: health.map(|h| h.code),
            kernels: health.and_then(|h| h.kernels.as_deref()).and_then(parse_kernels),
            degraded: has("degraded:"),
            waiting: has("waiting for KV pages:"),
            log: count_phrases(log),
        }
    }
}

/// Everything the report says, before it is text.
pub struct Facts<'a> {
    /// The release this dgxer was built as.
    pub version: &'a str,
    pub install: Install,
    pub recipe: &'a Resolved,
    /// The keys of the built-in recipes.
    pub built_in: &'a [&'a str],
    /// The commands run the servers in the image.
    pub container: bool,
    /// The image is a published release image.
    pub published_image: bool,
    pub checks: &'a [Check],
    /// `uname -r`.
    pub kernel: &'a str,
    /// The text of /etc/os-release.
    pub os_release: &'a str,
    pub driver: Option<&'a str>,
    pub docker: Option<&'a str>,
    /// The text of /proc/meminfo.
    pub meminfo: &'a str,
    pub weights: &'a Path,
    /// `weights.env`, when the weights are prepared.
    pub weights_env: Option<&'a BTreeMap<String, String>>,
    pub pack_bytes: Option<u64>,
    pub free_bytes: Option<u64>,
    /// How many environment variables start with `DGX_`.
    pub dgx_vars: usize,
    pub servers: &'a [Server],
    /// The last container of each model that dgxer started, when one is left.
    pub ended: &'a [(&'static str, Ended)],
}

fn yes(b: bool) -> &'static str {
    if b { "yes" } else { "no" }
}

fn gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / f64::from(1u32 << 30))
}

/// The distribution's id and version, from /etc/os-release.
fn os(text: &str) -> String {
    let get = |k: &str| text.lines().find_map(|l| l.strip_prefix(k)?.strip_prefix('=')).map(|v| v.trim_matches('"')).unwrap_or("");
    format!("{} {}", word(get("ID"), &["ubuntu", "debian", "dgxos"]), version_number(get("VERSION_ID")))
}

/// A line of /proc/meminfo, in GiB.
fn mem(text: &str, key: &str) -> String {
    let kib = text.lines().find_map(|l| l.strip_prefix(key)?.strip_prefix(':')?.split_whitespace().next()?.parse::<u64>().ok());
    kib.map(|k| gib(k.saturating_mul(1024))).unwrap_or_else(|| "unknown".into())
}

/// The report's text.
pub fn text(f: &Facts) -> String {
    let mut o = String::from("dgxer problem report\n");
    let mut line = |s: String| {
        o.push_str(&s);
        o.push('\n');
    };
    line("It holds no key, prompt, reply, path, name or address. Values that could hold one read \"(set, not shown)\".".into());

    line("\n[dgxer]".into());
    // A release's tag, or a development build's: a tag, a count of commits and a commit, without a name of a branch.
    line(format!("version: {}", version_number(f.version)));
    line(format!("release build: {}", yes(crate::plan::default_image(f.version) != "dgxer:dev")));
    line(format!("installed as: {}", match f.install {
        Install::Container => "container",
        Install::Source => "built from source",
        Install::Other => "not by install.sh",
    }));
    line(format!("servers run: {}", if f.container { "in the image" } else { "on the host" }));
    if f.container {
        line(format!("published image: {}", yes(f.published_image)));
    }

    line("\n[machine]".into());
    line(format!("system: {}", os(f.os_release)));
    line(format!("kernel: {}", version_number(f.kernel)));
    line(format!("NVIDIA driver: {}", f.driver.map(version_number).unwrap_or_else(|| "none found".into())));
    line(format!("docker: {}", f.docker.map(version_number).unwrap_or_else(|| "does not answer".into())));
    line(format!("memory: {} in all, {} available", mem(f.meminfo, "MemTotal"), mem(f.meminfo, "MemAvailable")));

    let r = f.recipe;
    line("\n[recipe]".into());
    let base = r.chain.iter().rev().find(|n| f.built_in.contains(&n.as_str()));
    line(match base {
        Some(b) if *b == r.name => format!("name: {}", builtin_shown(b)),
        Some(b) => format!("name: one of the user's own, which extends {}", builtin_shown(b)),
        None => "name: one of the user's own".into(),
    });
    line(format!("model: {}", word(r.str("model", "family").unwrap_or(""), crate::update::MODELS)));
    line(format!("checkpoint: {}", revision(r.str("model", "revision").unwrap_or(""))));
    if let Some((_, rev)) = r.drafter() {
        line(format!("drafter: {}", revision(&rev)));
    }
    line("settings (* = not from a built-in recipe):".into());
    let mut others = 0;
    for (k, (v, origin)) in r.tables.get("serve").into_iter().flatten() {
        let own = !matches!(origin, Origin::Recipe { from, .. } if from == "built-in");
        match setting_line(k, v) {
            Some(s) => line(format!("  {s}{}", if own { " *" } else { "" })),
            None => others += 1,
        }
    }
    if others > 0 {
        line(format!("  {others} more that this dgxer does not know"));
    }
    // Environment variables change settings too; the report says how many there are, and names none.
    line(format!("DGX_ variables in the environment: {}", f.dgx_vars));

    line("\n[weights]".into());
    line(format!("folder: {}", if f.weights.starts_with("/data") { "under /data" } else { "elsewhere" }));
    line(format!("prepared: {}", yes(f.weights_env.is_some())));
    if let Some(we) = f.weights_env {
        line(format!("prepared from: {}", revision(we.get("MODEL_REV").map(String::as_str).unwrap_or(""))));
        line(format!("packed file: {}", f.pack_bytes.map(|b| format!("{b} bytes")).unwrap_or_else(|| "missing".into())));
    }
    line(format!("free on that disk: {}", f.free_bytes.map(gib).unwrap_or_else(|| "unknown".into())));

    line("\n[doctor] (dgxer doctor prints the reasons)".into());
    for c in f.checks {
        line(format!("{}  {}", match c.level {
            Level::Ok => "ok  ",
            Level::Warn => "WARN",
            Level::Fail => "FAIL",
        }, c.name));
    }

    line("\n[servers]".into());
    if f.servers.is_empty() {
        line("none recorded by dgxer start".into());
    }
    for (i, s) in f.servers.iter().enumerate() {
        line(format!("server {}: {}, {}, started {} s ago", i + 1, if s.container { "container" } else { "native" }, if s.running { "running" } else { "not running" }, s.age_s));
        line(format!("  listens on: {}, port {}", s.listens, s.port));
        line(format!("  health: {}", s.health.map(|c| c.to_string()).unwrap_or_else(|| "no answer".into())));
        if let Some((family, n)) = s.kernels {
            line(format!("  kernels: {family} up to {n} tokens"));
        }
        line(format!("  after a worker reset: {}; a request waits for KV pages: {}", yes(s.degraded), yes(s.waiting)));
        for (p, n) in &s.log {
            line(format!("  log lines with \"{p}\": {n}"));
        }
    }
    for (family, e) in f.ended {
        line(format!("last {family} container: {}, exit code {}, ended for memory: {}", e.state, e.code, yes(e.out_of_memory)));
    }
    o
}

/// A checkpoint revision that dgxer supports, with its repository; another one is not named.
fn revision(rev: &str) -> String {
    match revision_group(rev).and_then(|g| g.iter().find(|(_, r)| *r == rev)) {
        Some((repo, r)) => format!("{repo} at {}", &r[..8]),
        None if rev.is_empty() => "none".into(),
        None => "one that this dgxer does not know".into(),
    }
}

/// Writes the report as a new file that only this user can read. It replaces no file.
pub fn write(path: &Path, text: &str) -> Result<()> {
    use std::os::unix::fs::OpenOptionsExt as _;
    let mut f = std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(path).with_context(|| format!("creating {}", path.display()))?;
    f.write_all(text.as_bytes()).with_context(|| format!("writing {}", path.display()))
}

/// The report's file when the command names none: `dgxer-report-<seconds>.txt` in `dir`.
pub fn default_path(dir: &Path, now: u64) -> PathBuf {
    dir.join(format!("dgxer-report-{now}.txt"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recipe::{RecipeFile, merge};

    /// Text that must never reach a report. It stands in every place that a user, a client or another program fills.
    const SECRET: &str = "zq7-private";

    /// The settings table of the server (crates/serving/src/config.rs): each setting's name and its kind's first word.
    fn table() -> Vec<(String, String)> {
        include_str!("../../serving/src/config.rs")
            .lines()
            .filter_map(|l| l.trim_start().strip_prefix("row(\""))
            .map(|l| {
                let (name, rest) = l.split_once("\", ").unwrap();
                (name.to_string(), rest.split(['(', ',']).next().unwrap().to_string())
            })
            .collect()
    }

    /// A setting that the server gains is on no list here, and this test asks for a decision about it.
    #[test]
    fn every_setting_of_the_server_is_on_one_list() {
        let t = table();
        assert!(t.len() > 80, "{} rows read", t.len());
        for (name, kind) in &t {
            let n = NUMBERS.contains(&name.as_str());
            let w = WORDS.iter().any(|(k, _)| k == name);
            let x = TEXTS.contains(&name.as_str());
            assert_eq!([n, w, x].iter().filter(|b| **b).count(), 1, "{name} is on {n} {w} {x} lists");
            let plain = matches!(kind.as_str(), "int" | "float" | "Kind::Bool" | "Kind::Presence");
            assert_eq!(n, plain, "{name} is a {kind}");
            assert!(kind != "Kind::Enum" || w, "{name} holds one of a few words");
        }
        assert_eq!(t.len(), NUMBERS.len() + WORDS.len() + TEXTS.len(), "a list names a setting that the server does not have");
        assert!(crate::native::SECRET_SETTINGS.iter().all(|s| TEXTS.contains(s)));
    }

    #[test]
    fn a_setting_shows_a_number_or_a_listed_word_and_nothing_else() {
        let s = |k: &str, v: Value| setting_line(k, &v);
        let t = |v: &str| Value::String(v.into());
        assert_eq!(s("lanes", Value::Integer(8)).unwrap(), "lanes = 8");
        assert_eq!(s("copy", Value::Boolean(true)).unwrap(), "copy = true");
        assert_eq!(s("lanes", t("4")).unwrap(), "lanes = 4");
        assert_eq!(s("lanes", t(SECRET)).unwrap(), format!("lanes = {HIDDEN}"));
        assert_eq!(s("lane_cap", t("off")).unwrap(), "lane_cap = off");
        assert_eq!(s("lane_cap", t(SECRET)).unwrap(), format!("lane_cap = {HIDDEN}"));
        assert_eq!(s("host", t("0.0.0.0")).unwrap(), "host = every address");
        assert_eq!(s("host", t("10.1.2.3")).unwrap(), "host = one other address");
        // A key that is a number is still a key.
        assert_eq!(s("api_key", Value::Integer(4711)).unwrap(), format!("api_key = {HIDDEN}"));
        // A name that is no setting is not repeated.
        assert_eq!(s(SECRET, Value::Integer(1)), None);
    }

    /// A phrase that no server writes would count nothing, for ever. Rust's own panic line and the driver's error names
    /// are in no source file of dgxer.
    #[test]
    fn the_counted_phrases_are_the_servers_own() {
        let src = [include_str!("../../serving/src/worker.rs"), include_str!("../../server/src/api.rs")];
        let logs: Vec<&str> = src.iter().flat_map(|s| s.lines()).filter(|l| l.contains("eprintln!(") || l.contains("format!(")).collect();
        for p in PHRASES.iter().filter(|p| **p != "panicked at" && !p.starts_with("CUDA_ERROR_")) {
            assert!(logs.iter().any(|l| l.contains(p)), "no log line of the server holds {p:?}");
        }
    }

    #[test]
    fn versions_lose_what_follows_the_number() {
        assert_eq!(version_number("7.0.0-1028-nvidia\n"), "7.0.0-1028");
        assert_eq!(version_number("v1.10"), "1.10");
        assert_eq!(version_number(&format!("6.1-{SECRET}")), "6.1");
        assert_eq!(version_number(SECRET), "unknown");
        assert_eq!(version_number(""), "unknown");
    }

    #[test]
    fn a_containers_end_is_read_from_three_fields() {
        assert_eq!(parse_ended("exited 71 false\n"), Some(Ended { state: "exited", code: 71, out_of_memory: false }));
        assert_eq!(parse_ended("exited 137 true").map(|e| e.out_of_memory), Some(true));
        assert_eq!(parse_ended(SECRET), None);
        assert_eq!(parse_ended(&format!("{SECRET} 0 false")), None);
    }

    /// Private text in every input, and none of it in the report.
    #[test]
    fn no_private_text_reaches_the_report() {
        let serve: String = table()
            .iter()
            .map(|(n, _)| format!("{n} = \"{SECRET}\"\n"))
            .chain([format!("zq7_private = \"{SECRET}\"\n")])
            .collect();
        let base = RecipeFile::parse("[recipe]\nname = \"qwen4\"\n[model]\nfamily = \"qwen4\"\nrevision = \"00b1f612ea8c24739c2fc38d010d92ce54349e22\"\n[serve]\nlanes = 8\n", "built-in", None).unwrap();
        let own = format!(
            "[recipe]\nname = \"{SECRET}\"\nextends = \"qwen4\"\ndescription = \"{SECRET}\"\n[model]\nrepo = \"{SECRET}\"\n[build]\nkernels_gencode = \"{SECRET}\"\n[prepare]\nout = \"/home/{SECRET}\"\n[container]\nimage = \"{SECRET}\"\n[serve]\n{serve}"
        );
        let own = RecipeFile::parse(&own, &format!("/home/{SECRET}.toml"), None).unwrap();
        let recipe = merge(&[&base, &own]).unwrap();
        let rec = RunRecord {
            recipe: SECRET.into(),
            pid: 1,
            exe: SECRET.into(),
            host: SECRET.into(),
            port: 8100,
            log: Some(SECRET.into()),
            config: SECRET.into(),
            started: 100,
            container: Some(SECRET.into()),
            image_id: Some(SECRET.into()),
            docker_options: Some(SECRET.into()),
            args: Some(vec![SECRET.into()]),
            cwd: Some(SECRET.into()),
            key_from: Some(SECRET.into()),
        };
        let health = Health { code: 200, text: format!("degraded: {SECRET}\n{SECRET}"), kernels: Some(format!("qwen4 {SECRET}")) };
        let log = format!("prompt {SECRET}\nthread '{SECRET}' panicked at {SECRET}\nreply {SECRET}\nwarning: left out of the prompt: {SECRET}\n");
        let servers = [Server::new(&rec, true, Some(&health), &log, 160)];
        let checks = [Check::new(Level::Fail, "weights", SECRET), Check::new(Level::Ok, "gpu", SECRET)];
        let we = BTreeMap::from([("MODEL_REV".to_string(), SECRET.to_string()), ("PACKED".to_string(), SECRET.to_string())]);
        let weights = PathBuf::from(format!("/home/{SECRET}"));
        let t = text(&Facts {
            version: &format!("v1.10-3-{SECRET}"),
            install: Install::Container,
            recipe: &recipe,
            built_in: &["qwen4"],
            container: true,
            published_image: false,
            checks: &checks,
            kernel: &format!("7.0.0-{SECRET}"),
            os_release: &format!("NAME=\"{SECRET}\"\nID={SECRET}\nVERSION_ID=\"24.04\"\n"),
            driver: Some(SECRET),
            docker: Some(SECRET),
            meminfo: &format!("MemTotal: 125829120 kB\nMemAvailable: {SECRET} kB\n"),
            weights: &weights,
            weights_env: Some(&we),
            pack_bytes: Some(5),
            free_bytes: Some(1 << 30),
            dgx_vars: 3,
            servers: &servers,
            ended: &[("qwen4", Ended { state: "exited", code: 70, out_of_memory: false })],
        });
        assert!(!t.to_lowercase().contains(SECRET) && !t.contains("zq7_private"), "{t}");
        // What the reader of a problem report needs is there.
        for want in [
            "version: 1.10-3",
            "release build: no",
            "memory: 120.0 GiB in all, unknown available",
            "name: one of the user's own, which extends qwen4-nvfp4",
            "  lanes = (set, not shown) *",
            "  1 more that this dgxer does not know",
            "DGX_ variables in the environment: 3",
            "prepared from: one that this dgxer does not know",
            "FAIL  weights",
            "server 1: container, running, started 60 s ago",
            "  listens on: one other address, port 8100",
            "  after a worker reset: yes; a request waits for KV pages: no",
            "  log lines with \"left out of the prompt\": 1",
            "  log lines with \"panicked at\": 1",
            "last qwen4 container: exited, exit code 70, ended for memory: no",
        ] {
            assert!(t.lines().any(|l| l == want), "no line {want:?} in:\n{t}");
        }
    }

    #[test]
    fn the_file_is_new_and_private() {
        use std::os::unix::fs::PermissionsExt as _;
        let d = std::env::temp_dir().join(format!("dgxer-report-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let p = default_path(&d, 7);
        assert!(p.ends_with("dgxer-report-7.txt"));
        write(&p, "one").unwrap();
        assert_eq!(std::fs::metadata(&p).unwrap().permissions().mode() & 0o777, 0o600);
        assert!(write(&p, "two").is_err(), "a report replaces no file");
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "one");
        let _ = std::fs::remove_dir_all(&d);
    }
}
