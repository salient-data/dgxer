//! The lines that point a coding tool at a running server, for the end of `dgxer setup` and for `dgxer connect`. They are
//! printed only: dgxer reads and writes no file of these tools. Each one reads the key from its file, so no key is shown.

use crate::native::probe_host;

/// The tools with their own block: the word for `dgxer connect`, the program's name, and what people call it.
pub const TOOLS: &[(&str, &str)] = &[("claude", "Claude Code"), ("codex", "Codex"), ("opencode", "OpenCode")];

/// What a block needs to know about the server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Server {
    pub host: String,
    pub port: u16,
    /// The name that `GET /v1/models` lists.
    pub model: String,
    /// None: the server asks for no key.
    pub key_file: Option<String>,
}

impl Server {
    pub fn url(&self) -> String {
        let h = probe_host(&self.host);
        if h.contains(':') { format!("http://[{h}]:{}", self.port) } else { format!("http://{h}:{}", self.port) }
    }

    /// The key as a shell word; any word does for a server without one.
    fn key(&self) -> String {
        match &self.key_file {
            Some(f) => format!("\"$(cat {})\"", crate::plan::shell_quote(f)),
            None => "none".into(),
        }
    }

    /// The block for `tool`, one of [`TOOLS`].
    pub fn block(&self, tool: &str) -> Option<String> {
        let (url, model, key) = (self.url(), &self.model, self.key());
        Some(match tool {
            "claude" => format!("export ANTHROPIC_BASE_URL={url}\nexport ANTHROPIC_API_KEY={key}\nclaude\n"),
            "codex" => format!(
                "# In ~/.codex/config.toml:\nmodel = \"{model}\"\nmodel_provider = \"dgxer\"\n\n[model_providers.dgxer]\nname = \"dgxer\"\nbase_url = \"{url}/v1\"\nenv_key = \"DGXER_KEY\"\nwire_api = \"responses\"\n\n# Then:\nexport DGXER_KEY={key}\ncodex\n"
            ),
            "opencode" => format!(
                "# In opencode.json:\n{{\n  \"provider\": {{\n    \"dgxer\": {{\n      \"npm\": \"@ai-sdk/openai-compatible\",\n      \"options\": {{ \"baseURL\": \"{url}/v1\", \"apiKey\": \"{{env:DGXER_KEY}}\" }},\n      \"models\": {{ \"{model}\": {{}} }}\n    }}\n  }}\n}}\n\n# Then:\nexport DGXER_KEY={key}\nopencode --model dgxer/{model}\n"
            ),
            _ => return None,
        })
    }

    /// A first request of the user's own. The key reaches curl on standard input, so it is in no command line.
    pub fn first_request(&self) -> String {
        let body = "'{\"model\": \"dgxer\", \"max_tokens\": 2048, \"messages\": [{\"role\": \"user\", \"content\": \"Say hello.\"}]}'";
        let url = format!("{}/v1/chat/completions", self.url());
        match &self.key_file {
            Some(f) => format!("printf 'header = \"Authorization: Bearer %s\"\\n' \"$(cat {})\" | curl -sS -K - {url} -H 'content-type: application/json' -d {body}", crate::plan::shell_quote(f)),
            None => format!("curl -sS {url} -H 'content-type: application/json' -d {body}"),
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
        Server { host: "0.0.0.0".into(), port: 8100, model: "qwen4-35b-nvidia".into(), key_file: key.map(String::from) }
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
    fn the_first_request_shows_no_key() {
        let r = server(Some("/k y/api-key")).first_request();
        assert!(r.contains("$(cat '/k y/api-key')") && r.contains("-K -") && !r.contains('\n'));
        assert!(!server(None).first_request().contains("Authorization"));
    }
}
