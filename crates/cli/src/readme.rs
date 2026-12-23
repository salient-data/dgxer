//! Reads the README's quickstart commands, so tests can check that the built-in recipes produce the same
//! checkpoint, prepare command and serve settings as the commands users copy from the README.

use anyhow::{Result, anyhow, bail};

/// One README quickstart: a fenced `bash` block that downloads a checkpoint, prepares it and serves it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Quickstart {
    pub repo: String,
    pub revision: String,
    /// The weights directory variable's value (`W=/data/...`).
    pub weights_dir: String,
    /// `tools/prepare-weights.sh`'s arguments, with the weights directory variable replaced by its value.
    pub prepare_args: Vec<String>,
    /// The `NAME=value` assignments before `tools/serve-engine.sh`, quotes removed, `$HOME` left as written.
    pub serve_env: Vec<(String, String)>,
}

fn unquote(s: &str) -> String {
    let s = s.trim();
    s.strip_prefix('"').and_then(|x| x.strip_suffix('"')).unwrap_or(s).to_string()
}

/// Splits a shell line into words: whitespace outside double quotes separates words; quotes are kept.
fn words(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quoted = false;
    for c in line.chars() {
        match c {
            '"' => {
                quoted = !quoted;
                cur.push(c);
            }
            c if c.is_whitespace() && !quoted => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// The fenced `bash` blocks of `text`, each as logical lines (backslash continuations joined, comments dropped).
fn bash_blocks(text: &str) -> Vec<Vec<String>> {
    let mut blocks = Vec::new();
    let mut cur: Option<Vec<String>> = None;
    let mut pending = String::new();
    for raw in text.lines() {
        let t = raw.trim_end();
        if cur.is_none() {
            if t.trim_start() == "```bash" {
                cur = Some(Vec::new());
            }
            continue;
        }
        if t.trim_start() == "```" {
            blocks.push(cur.take().unwrap());
            pending.clear();
            continue;
        }
        let line = t.trim_start();
        if line.starts_with('#') && pending.is_empty() {
            continue;
        }
        if let Some(body) = line.strip_suffix('\\') {
            pending.push_str(body);
            pending.push(' ');
            continue;
        }
        pending.push_str(line);
        cur.as_mut().unwrap().push(std::mem::take(&mut pending));
    }
    blocks
}

/// The commands of the block that downloads `repo` and runs `dgxer`: `(revision, dgxer commands)`.
pub fn recipe_quickstart(readme: &str, repo: &str) -> Result<(String, Vec<String>)> {
    for block in bash_blocks(readme) {
        let Some(dl) = block.iter().find(|l| l.starts_with("hf download ") && words(l).get(2).map(String::as_str) == Some(repo))
        else {
            continue;
        };
        let cmds: Vec<String> = block.iter().filter(|l| l.starts_with("dgxer ")).cloned().collect();
        if cmds.is_empty() {
            continue;
        }
        let w = words(dl);
        let rev = w.iter().position(|x| x == "--revision").and_then(|i| w.get(i + 1)).cloned();
        return Ok((rev.ok_or_else(|| anyhow!("README: hf download {repo} has no --revision"))?, cmds));
    }
    bail!("README: no bash block downloads {repo} and runs dgxer")
}

/// The manual steps' block that downloads `repo` and runs the scripts.
pub fn quickstart(readme: &str, repo: &str) -> Result<Quickstart> {
    for block in bash_blocks(readme) {
        let Some(dl) = block.iter().find(|l| l.starts_with("hf download ") && words(l).get(2).map(String::as_str) == Some(repo))
        else {
            continue;
        };
        if block.iter().any(|l| l.starts_with("dgxer ") || l.starts_with("bin/dgxer ")) {
            continue; // the recipe Quickstart (see recipe_quickstart), or the container image's
        }
        let w = words(dl);
        let revision = w
            .iter()
            .position(|x| x == "--revision")
            .and_then(|i| w.get(i + 1))
            .cloned()
            .ok_or_else(|| anyhow!("README: hf download {repo} has no --revision"))?;
        let prep = block
            .iter()
            .find(|l| l.starts_with("tools/prepare-weights.sh"))
            .ok_or_else(|| anyhow!("README: the {repo} block has no tools/prepare-weights.sh line"))?;
        let mut pw = words(prep);
        pw.remove(0);
        let out_var = pw
            .iter()
            .position(|x| x == "--out")
            .and_then(|i| pw.get(i + 1))
            .map(|v| unquote(v))
            .ok_or_else(|| anyhow!("README: the {repo} prepare line has no --out"))?;
        let var = out_var.strip_prefix('$').ok_or_else(|| anyhow!("README: --out {out_var} is not a variable"))?.to_string();
        let weights_dir = block
            .iter()
            .find_map(|l| l.strip_prefix(&format!("{var}=")).map(unquote))
            .ok_or_else(|| anyhow!("README: the {repo} block does not set {var}"))?;
        let prepare_args = pw.iter().map(|a| unquote(a).replace(&format!("${var}"), &weights_dir)).collect();
        let serve = block
            .iter()
            .find(|l| l.trim_end().ends_with("tools/serve-engine.sh"))
            .ok_or_else(|| anyhow!("README: the {repo} block has no tools/serve-engine.sh line"))?;
        let mut serve_env = Vec::new();
        for word in words(serve) {
            if word == "tools/serve-engine.sh" {
                break;
            }
            let (k, v) = word.split_once('=').ok_or_else(|| anyhow!("README: {word:?} before serve-engine.sh is not NAME=value"))?;
            serve_env.push((k.to_string(), unquote(v)));
        }
        return Ok(Quickstart { repo: repo.to_string(), revision, weights_dir, prepare_args, serve_env });
    }
    bail!("README: no bash block downloads {repo}")
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = "intro\n```bash\nW=/data/w\nmkdir -p \"$W\"\n# 1. download\nhf download org/m --revision abc\n\
        tools/prepare-weights.sh --image dgxer-prep:x --out \"$W\"\nset -a; . \"$W/weights.env\"; set +a\n\
        NAME=n IMAGE=i ENGINE=cuda EXTRA_ARGS=--pack-admission \\\n  PASS_ENV=\"A B\" \\\n  API_KEY_FILE=\"$HOME/k\" tools/serve-engine.sh\n```\n";

    #[test]
    fn reads_a_quickstart_block() {
        let q = quickstart(SAMPLE, "org/m").unwrap();
        assert_eq!(q.revision, "abc");
        assert_eq!(q.weights_dir, "/data/w");
        assert_eq!(q.prepare_args, vec!["--image", "dgxer-prep:x", "--out", "/data/w"]);
        assert_eq!(
            q.serve_env,
            vec![
                ("NAME".to_string(), "n".to_string()),
                ("IMAGE".into(), "i".into()),
                ("ENGINE".into(), "cuda".into()),
                ("EXTRA_ARGS".into(), "--pack-admission".into()),
                ("PASS_ENV".into(), "A B".into()),
                ("API_KEY_FILE".into(), "$HOME/k".into()),
            ]
        );
        assert!(quickstart(SAMPLE, "org/other").is_err());
    }
}
