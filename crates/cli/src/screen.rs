//! Which screen `dgxer setup` gets, and how the terminal is given back when a signal ends the program.
//!
//! Two back ends stand behind [`crate::term::Ui`]: a library that moves the cursor (lists with arrow keys, live bars), and
//! numbered questions in plain lines. The choice is made once, here.

use std::sync::OnceLock;

/// The narrowest terminal on which the library's lists stay readable.
pub const MIN_COLUMNS: u16 = 60;

/// What is known about the terminal.
#[derive(Debug, Clone, Default)]
pub struct Seen {
    pub stdin: bool,
    pub stdout: bool,
    pub stderr: bool,
    pub term: Option<String>,
    /// 0: the terminal does not say.
    pub columns: u16,
    /// `--plain`, or `DGXER_PLAIN`: for screen readers and for logs.
    pub plain: bool,
}

impl Seen {
    /// The library can draw here.
    pub fn draws(&self) -> bool {
        let moves = self.term.as_deref().is_some_and(|t| !t.is_empty() && t != "dumb");
        !self.plain && self.stdin && self.stdout && self.stderr && moves && self.columns >= MIN_COLUMNS
    }
}

/// `DGXER_PLAIN` asks for the numbered questions: every value but an empty one and 0.
pub fn plain_wanted(env: &dyn Fn(&str) -> Option<String>) -> bool {
    env("DGXER_PLAIN").is_some_and(|v| !v.is_empty() && v != "0")
}

/// The locale is UTF-8: the first of LC_ALL, LC_CTYPE and LANG that is set decides, as in the C library.
pub fn utf8(env: &dyn Fn(&str) -> Option<String>) -> bool {
    let v = ["LC_ALL", "LC_CTYPE", "LANG"].iter().find_map(|k| env(k).filter(|v| !v.is_empty())).unwrap_or_default().to_lowercase();
    v.ends_with("utf-8") || v.ends_with("utf8")
}

/// The symbol before the word of a check's result. The word always stands beside it.
pub fn symbol(word: &str, utf8: bool) -> &'static str {
    match (word, utf8) {
        ("ok", true) => "✓",
        ("ok", false) => "+",
        ("better", _) => "!",
        ("must", true) => "✗",
        ("must", false) => "x",
        (_, true) => "·",
        (_, false) => "-",
    }
}

/// The groups of the checks, in the order of the screen, with the names that `syscheck` gives them.
pub const GROUPS: &[(&str, &[&str])] = &[
    ("Hardware", &["gpu", "firmware"]),
    ("Software", &["driver", "system", "cuda", "docker", "toolkit", "start target", "clock"]),
    ("Memory", &["memory in total", "memory blocks", "swap", "huge pages", "kernel memory settings", "memory daemon", "display memory"]),
    ("Speed settings", &["GPU clock lock", "GPU clock", "GPU programs", "CPU governor", "CPU frequency"]),
    ("Disk", &["disk read-ahead"]),
];

/// The group of a check.
pub fn group_of(check: &str) -> Option<&'static str> {
    GROUPS.iter().find(|(_, names)| names.contains(&check)).map(|(g, _)| *g)
}

/// The terminal's settings from before the first question.
static SAVED: OnceLock<libc::termios> = OnceLock::new();

/// Keeps the terminal's settings, before the library changes them.
pub fn save_terminal() {
    // SAFETY: termios is plain data, and the pointer is valid for the call.
    unsafe {
        let mut t: libc::termios = std::mem::zeroed();
        if libc::tcgetattr(0, &mut t) == 0 {
            let _ = SAVED.set(t);
        }
    }
}

/// Gives the terminal back: its settings, and a visible cursor. Without [`save_terminal`] it does nothing. A signal handler
/// may call it: reading a set `OnceLock` is one atomic load, and tcsetattr and write are async-signal-safe.
pub fn give_back() {
    const SHOW_CURSOR: &[u8] = b"\x1b[?25h";
    if let Some(t) = SAVED.get() {
        // SAFETY: both pointers are valid for the calls.
        unsafe {
            libc::tcsetattr(0, libc::TCSANOW, t);
            libc::write(2, SHOW_CURSOR.as_ptr().cast(), SHOW_CURSOR.len());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_library_draws_only_on_a_terminal_that_can_move_the_cursor() {
        let good = Seen { stdin: true, stdout: true, stderr: true, term: Some("xterm-256color".into()), columns: 80, plain: false };
        assert!(good.draws());
        assert!(Seen { columns: MIN_COLUMNS, ..good.clone() }.draws());
        for bad in [
            Seen { stdin: false, ..good.clone() },
            Seen { stdout: false, ..good.clone() },
            Seen { stderr: false, ..good.clone() },
            Seen { term: None, ..good.clone() },
            Seen { term: Some("".into()), ..good.clone() },
            Seen { term: Some("dumb".into()), ..good.clone() },
            Seen { columns: MIN_COLUMNS - 1, ..good.clone() },
            Seen { columns: 0, ..good.clone() },
            Seen { plain: true, ..good.clone() },
        ] {
            assert!(!bad.draws(), "{bad:?}");
        }
    }

    #[test]
    fn plain_and_the_locale_come_from_the_environment() {
        for (v, want) in [(None, false), (Some(""), false), (Some("0"), false), (Some("1"), true), (Some("yes"), true)] {
            assert_eq!(plain_wanted(&|k| (k == "DGXER_PLAIN").then_some(v).flatten().map(String::from)), want, "{v:?}");
        }
        let with = |set: &'static [(&str, &str)]| utf8(&move |k| set.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string()));
        assert!(with(&[("LANG", "en_US.UTF-8")]));
        assert!(with(&[("LANG", "C"), ("LC_ALL", "C.utf8")]));
        assert!(!with(&[("LANG", "en_US.UTF-8"), ("LC_ALL", "C")]));
        assert!(with(&[("LANG", "en_US.UTF-8"), ("LC_ALL", "")]));
        assert!(!with(&[]));
    }

    #[test]
    fn no_check_stands_in_two_groups() {
        let all: Vec<&str> = GROUPS.iter().flat_map(|(_, n)| n.iter().copied()).collect();
        let mut once = all.clone();
        once.sort();
        once.dedup();
        assert_eq!(once.len(), all.len());
        assert_eq!(group_of("cuda"), Some("Software"));
        assert_eq!(group_of("something else"), None);
    }
}
