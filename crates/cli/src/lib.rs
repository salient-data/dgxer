//! The `dgxer` command's library: recipes (named TOML files that hold every choice needed to build, prepare and
//! serve a model), their resolver and lock file, and the commands a recipe turns into.

pub mod clients;
pub mod fetch;
pub mod fixes;
pub mod lock;
pub mod native;
pub mod plan;
pub mod readme;
pub mod recipe;
pub mod report;
pub mod service;
pub mod settings;
pub mod setup;
pub mod sha256;
pub mod store;
pub mod syscheck;
pub mod rich;
pub mod screen;
pub mod term;
pub mod update;

/// Rows of text as columns: each column as wide as its widest cell (in characters), one space between columns, the
/// last column unpadded, one line per row.
pub fn aligned<const N: usize>(rows: &[[String; N]]) -> String {
    let mut w = [0usize; N];
    for r in rows {
        for (i, c) in r.iter().enumerate() {
            w[i] = w[i].max(c.chars().count());
        }
    }
    let mut out = String::new();
    for r in rows {
        let mut line = String::new();
        for (i, c) in r.iter().enumerate() {
            if i + 1 < N {
                line.push_str(&format!("{c:<width$} ", width = w[i]));
            } else {
                line.push_str(c);
            }
        }
        out.push_str(line.trim_end());
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::aligned;

    #[test]
    fn columns_line_up_whatever_the_cell_widths() {
        let row = |a: &str, b: &str, c: &str| [a.to_string(), b.to_string(), c.to_string()];
        let t = aligned(&[row("NAME", "SOURCE", "DESCRIPTION"), row("qwen4", "built-in", "Qwen4 FP8"), row("my-long-recipe-name", "user (shadows built-in)", "")]);
        let lines: Vec<&str> = t.lines().collect();
        assert_eq!(lines.len(), 3);
        // Every row's third column starts at the same character.
        let at = |l: &str, s: &str| l.find(s).unwrap();
        assert_eq!(at(lines[0], "DESCRIPTION"), at(lines[1], "Qwen4 FP8"));
        assert_eq!(at(lines[0], "SOURCE"), at(lines[2], "user (shadows built-in)"));
        assert_eq!(lines[0], "NAME                SOURCE                  DESCRIPTION");
        // An empty last cell leaves no trailing spaces.
        assert_eq!(lines[2], "my-long-recipe-name user (shadows built-in)");
    }
}
