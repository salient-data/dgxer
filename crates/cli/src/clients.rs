//! The lines that point a coding tool at a running server, for the end of `dgxer setup` and for `dgxer connect`. They are
//! printed only: dgxer reads and writes no file of these tools. Each one reads the key from its file, so no key is shown.

use crate::native::probe_host;

/// The tools with their own block: the word for `dgxer connect`, the program's name, and what people call it.
pub const TOOLS: &[(&str, &str)] = &[("claude", "Claude Code"), ("codex", "Codex"), ("opencode", "OpenCode")];

/// The context that a server has when its settings name none.
pub const DEFAULT_CONTEXT: usize = 262_144;
/// Claude Code sums a session up when its prompt reaches this setting less 33,000 tokens (measured with 2.1.358). The step that
/// passes that size, the answer to it and the summary must fit above: with the room kept free here they have 105,000 tokens.
const COMPACT_ROOM: usize = 72_000;
/// The least that the setting takes.
const COMPACT_LEAST: usize = 100_000;

/// The lines that tell Claude Code how long a session may get on a server with `context` tokens. It does not ask a server for
/// that, and takes 1,000,000 for a model that it does not know.
fn compact_lines(context: Option<usize>) -> String {
    let Some(context) = context else {
        return format!(
            "# dgxer cannot tell this server's context: its settings file is missing or has changed since the start. Without a limit\n# a long session can end with \"Prompt is too long\": set CLAUDE_CODE_AUTO_COMPACT_WINDOW to max_model_len less {COMPACT_ROOM}.\n"
        );
    };
    let own = context.saturating_sub(COMPACT_ROOM) / 10_000 * 10_000;
    if context < COMPACT_LEAST {
        return format!(
            "# This server's context is {context} tokens. Claude Code's setting for that starts at {COMPACT_LEAST}, so none fits here:\n# use /compact early in a long session, or start the server with a larger max_model_len.\n"
        );
    }
    let note = if own < COMPACT_LEAST { ", the least that it takes. Use /compact before a large step" } else { "" };
    format!(
        "# This server's context is {context} tokens. Claude Code does not ask for it; this makes it sum up a long session in time{note}:\nexport CLAUDE_CODE_AUTO_COMPACT_WINDOW={}\n",
        own.max(COMPACT_LEAST)
    )
}

/// Where a client gets the server's API key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Key {
    /// The server asks for none.
    None,
    File(String),
    /// The recipe holds the key itself (`serve.api_key`). It is a secret, so a block says where it stands and does not show it.
    Recipe,
}

/// What a block needs to know about the server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Server {
    pub host: String,
    pub port: u16,
    /// The name that `GET /v1/models` lists.
    pub model: String,
    /// The longest prompt and answer together, in tokens (`max_model_len`). None: not known for the server that runs.
    pub context: Option<usize>,
    pub key: Key,
}

impl Server {
    pub fn url(&self) -> String {
        let h = probe_host(&self.host);
        if h.contains(':') { format!("http://[{h}]:{}", self.port) } else { format!("http://{h}:{}", self.port) }
    }

    /// The key as a shell word; any word does for a server without one.
    fn key(&self) -> String {
        match &self.key {
            Key::File(f) => format!("\"$(cat {})\"", crate::plan::shell_quote(f)),
            Key::Recipe => "'YOUR-KEY'".into(),
            Key::None => "none".into(),
        }
    }

    /// The block for `tool`, one of [`TOOLS`].
    pub fn block(&self, tool: &str) -> Option<String> {
        let (url, model, key) = (self.url(), &self.model, self.key());
        let block = match tool {
            "claude" => format!("export ANTHROPIC_BASE_URL={url}\nexport ANTHROPIC_API_KEY={key}\n{}claude\n", compact_lines(self.context)),
            "codex" => format!(
                "# In ~/.codex/config.toml:\nmodel = \"{model}\"\nmodel_provider = \"dgxer\"\n\n[model_providers.dgxer]\nname = \"dgxer\"\nbase_url = \"{url}/v1\"\nenv_key = \"DGXER_KEY\"\nwire_api = \"responses\"\n\n# Then:\nexport DGXER_KEY={key}\ncodex\n"
            ),
            "opencode" => format!(
                "# In opencode.json:\n{{\n  \"provider\": {{\n    \"dgxer\": {{\n      \"npm\": \"@ai-sdk/openai-compatible\",\n      \"options\": {{ \"baseURL\": \"{url}/v1\", \"apiKey\": \"{{env:DGXER_KEY}}\" }},\n      \"models\": {{ \"{model}\": {{}} }}\n    }}\n  }}\n}}\n\n# Then:\nexport DGXER_KEY={key}\nopencode --model dgxer/{model}\n"
            ),
            _ => return None,
        };
        Some(if self.key == Key::Recipe { format!("# The server asks for the key in its recipe (serve.api_key). Write it in the place of YOUR-KEY.\n{block}") } else { block })
    }

    /// A first request of the user's own. The key reaches curl on standard input, so it is in no command line.
    pub fn first_request(&self) -> String {
        let body = "'{\"model\": \"dgxer\", \"max_tokens\": 2048, \"messages\": [{\"role\": \"user\", \"content\": \"Say hello.\"}]}'";
        let url = format!("{}/v1/chat/completions", self.url());
        match &self.key {
            Key::File(_) | Key::Recipe => format!("printf 'header = \"Authorization: Bearer %s\"\\n' {} | curl -sS -K - {url} -H 'content-type: application/json' -d {body}", self.key()),
            Key::None => format!("curl -sS {url} -H 'content-type: application/json' -d {body}"),
        }
    }
}

/// Whether a program is on the `PATH`.
pub fn on_path(program: &str, path: &str) -> bool {
    use std::os::unix::fs::PermissionsExt as _;
    std::env::split_paths(path).any(|d| std::fs::metadata(d.join(program)).is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn server(key: Option<&str>) -> Server {
        Server { host: "0.0.0.0".into(), port: 8100, model: "qwen4-35b-nvidia".into(), context: Some(DEFAULT_CONTEXT), key: key.map_or(Key::None, |k| Key::File(k.into())) }
    }

    #[test]
    fn every_tool_has_a_block_that_reads_the_key_from_its_file() {
        let s = server(Some("/srv/ada/dgxer/api-key"));
        for (t, _) in TOOLS {
            let b = s.block(t).unwrap();
            assert!(b.contains("http://127.0.0.1:8100"), "{b}");
            assert!(b.contains("\"$(cat /srv/ada/dgxer/api-key)\""), "{b}");
        }
        assert!(s.block("other").is_none());
        assert!(server(None).block("claude").unwrap().contains("ANTHROPIC_API_KEY=none"));
    }

    /// Claude Code gets its limit from the server's own context, and a plain word where its setting cannot go that low.
    #[test]
    fn claude_gets_the_limit_that_fits_the_context() {
        let block = |context| Server { context: Some(context), ..server(None) }.block("claude").unwrap();
        for (context, want) in [(1_048_576, 970_000), (262_144, 190_000), (200_000, 120_000), (172_000, 100_000), (171_999, 100_000), (100_000, 100_000)] {
            let b = block(context);
            assert!(b.contains(&format!("\nexport CLAUDE_CODE_AUTO_COMPACT_WINDOW={want}\nclaude\n")) && b.contains(&format!("context is {context} tokens")), "{b}");
            assert_eq!(b.contains("/compact"), context < 172_000, "{b}");
        }
        let b = block(99_999);
        assert!(!b.contains("CLAUDE_CODE_AUTO_COMPACT_WINDOW") && b.contains("context is 99999 tokens") && b.contains("/compact") && b.ends_with("\nclaude\n"), "{b}");
        let b = Server { context: None, ..server(None) }.block("claude").unwrap();
        assert!(!b.contains("export CLAUDE_CODE") && b.contains("cannot tell this server's context") && b.ends_with("\nclaude\n"), "{b}");
        assert!(b.lines().all(|l| l.starts_with("# ") || l.starts_with("export ") || l == "claude"), "{b}");
        // Every line is a comment, a setting or the command, so the block can be pasted into a shell.
        for c in [99_999, 131_072, 262_144] {
            assert!(block(c).lines().all(|l| l.starts_with("# ") || l.starts_with("export ") || l == "claude"), "{}", block(c));
        }
    }

    /// The codex block is a TOML file, and the opencode block is JSON, once the comments are off.
    #[test]
    fn the_blocks_parse() {
        let s = server(Some("/k"));
        let codex = s.block("codex").unwrap();
        let t: toml::Table = codex.split("# Then:").next().unwrap().parse().unwrap();
        assert_eq!(t["model_providers"]["dgxer"]["wire_api"].as_str(), Some("responses"));
        let oc = s.block("opencode").unwrap();
        let json = oc.split("# Then:").next().unwrap().trim_start_matches("# In opencode.json:\n");
        let v: serde_json::Value = serde_json::from_str(json).unwrap();
        assert!(v["provider"]["dgxer"]["models"]["qwen4-35b-nvidia"].is_object());
    }

    #[test]
    fn a_key_in_the_recipe_is_named_and_not_taken_for_none() {
        let s = Server { key: Key::Recipe, ..server(None) };
        for (t, _) in TOOLS {
            let b = s.block(t).unwrap();
            assert!(b.starts_with("# The server asks for the key in its recipe (serve.api_key).") && b.contains("='YOUR-KEY'\n") && !b.contains("=none"), "{b}");
        }
        assert!(s.first_request().contains("Bearer %s\"\\n' 'YOUR-KEY' | curl"), "{}", s.first_request());
    }

    #[test]
    fn the_first_request_shows_no_key() {
        let r = server(Some("/k y/api-key")).first_request();
        assert!(r.contains("$(cat '/k y/api-key')") && r.contains("-K -") && !r.contains('\n'));
        assert!(!server(None).first_request().contains("Authorization"));
    }
}
