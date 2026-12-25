//! The questions and the progress line of `dgxer setup`, drawn by libraries on a terminal that can move the cursor
//! ([`crate::screen`] decides). Everything goes to stderr, where the library draws.
//!
//! Every question returns `ErrorKind::Interrupted` for Esc, for Ctrl-C, and for any signal that a handler took while it
//! waited. So no child process and no handled signal may end while a question is open.

use cliclack::{ProgressBar, StringCursor, Theme, ThemeState};
use console::{Style, Term};
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};

/// The look of every question. The library's own fallback for terminals without UTF-8 prints some characters outside ASCII and
/// reads only LANG, and without color it does not show on which marked row the cursor stands.
struct Look {
    utf8: bool,
}

impl Look {
    fn pick(&self, utf8: &'static str, ascii: &'static str) -> &'static str {
        if self.utf8 { utf8 } else { ascii }
    }

    fn bar(&self, state: &ThemeState) -> String {
        self.bar_color(state).apply_to(self.pick("│", "|")).to_string()
    }

    /// The sentence about the row under the cursor, on a line of its own.
    fn hint_line(&self, state: &ThemeState, active: bool, hint: &str) -> String {
        if !active || hint.is_empty() || !matches!(state, ThemeState::Active | ThemeState::Error(_)) {
            return String::new();
        }
        format!("{}        {}\n", self.bar(state), Style::new().dim().apply_to(cut(hint, columns().saturating_sub(10))))
    }

    fn framed(&self, state: &ThemeState, text: &str) -> String {
        text.lines().map(|l| format!("{}  {l}\n", self.bar(state))).collect()
    }
}

impl Theme for Look {
    fn state_symbol(&self, state: &ThemeState) -> String {
        let s = match state {
            ThemeState::Active => self.pick("◆", "?"),
            ThemeState::Cancel => self.pick("■", "x"),
            ThemeState::Submit => self.pick("◇", "o"),
            ThemeState::Error(_) => self.pick("▲", "!"),
        };
        self.state_symbol_color(state).apply_to(s).to_string()
    }

    fn radio_symbol(&self, state: &ThemeState, selected: bool) -> String {
        match state {
            ThemeState::Active if selected => Style::new().green().apply_to(self.pick("●", ">")).to_string(),
            ThemeState::Active => Style::new().dim().apply_to(self.pick("○", " ")).to_string(),
            _ => String::new(),
        }
    }

    fn checkbox_item(&self, state: &ThemeState, selected: bool, active: bool, label: &str, _hint: &str) -> String {
        let label = self.checkbox_style(state, selected, active).apply_to(label);
        match state {
            ThemeState::Active | ThemeState::Error(_) => {
                let cursor = if active { self.pick("❯", ">") } else { " " };
                let mark = if selected { Style::new().green().apply_to("[x]") } else { Style::new().apply_to("[ ]") };
                format!("{cursor} {mark} {label}")
            }
            _ if selected => label.to_string(),
            _ => String::new(),
        }
    }

    fn format_header(&self, state: &ThemeState, prompt: &str) -> String {
        let mut lines = prompt.lines();
        let first = format!("{}  {}\n", self.state_symbol(state), lines.next().unwrap_or_default());
        // The lines after the first say which keys to press: nobody needs them once the answer is given.
        match state {
            ThemeState::Active | ThemeState::Error(_) => first + &self.framed(state, &lines.collect::<Vec<_>>().join("\n")),
            _ => first,
        }
    }

    fn format_footer_with_message(&self, state: &ThemeState, message: &str) -> String {
        let end = self.pick("└", "+");
        let text = match state {
            ThemeState::Active => format!("{end}  {message}"),
            ThemeState::Cancel => end.to_string(),
            ThemeState::Submit => return self.bar(state) + "\n",
            // The library's words for a list without a marked row.
            ThemeState::Error(e) if e == "Input required" => format!("{end}  Mark at least one row with the space key."),
            ThemeState::Error(e) => format!("{end}  {e}"),
        };
        format!("{}\n", self.bar_color(state).apply_to(text.trim_end()))
    }

    fn format_scroll_indicator(&self, _state: &ThemeState, above: bool, below: bool) -> String {
        match (above, below) {
            (true, true) => "more rows above and below".into(),
            (true, false) => "more rows above".into(),
            (false, true) => "more rows below".into(),
            (false, false) => String::new(),
        }
    }

    fn format_select_item(&self, state: &ThemeState, selected: bool, label: &str, hint: &str) -> String {
        if matches!(state, ThemeState::Cancel | ThemeState::Submit) && !selected {
            return String::new();
        }
        self.framed(state, &self.radio_item(state, selected, label, "")) + &self.hint_line(state, selected, hint)
    }

    fn format_multiselect_item(&self, state: &ThemeState, selected: bool, active: bool, label: &str, hint: &str) -> String {
        if matches!(state, ThemeState::Cancel | ThemeState::Submit) && !selected {
            return String::new();
        }
        self.framed(state, &self.checkbox_item(state, selected, active, label, "")) + &self.hint_line(state, active, hint)
    }

    fn format_confirm(&self, state: &ThemeState, yes: bool) -> String {
        let between = if matches!(state, ThemeState::Active) { "/ " } else { "" };
        self.framed(state, &format!("{}{between}{}", self.radio_item(state, yes, "Yes", ""), self.radio_item(state, !yes, "No", "")))
    }

    fn format_input(&self, state: &ThemeState, cursor: &StringCursor) -> String {
        let style = self.input_style(state);
        match state {
            ThemeState::Active | ThemeState::Error(_) => self.framed(state, &self.cursor_with_style(cursor, &style)),
            _ => self.framed(state, &style.apply_to(cursor.to_string()).to_string()),
        }
    }

    fn format_placeholder(&self, state: &ThemeState, cursor: &StringCursor) -> String {
        let style = self.placeholder_style(state);
        match state {
            ThemeState::Active | ThemeState::Error(_) => self.framed(state, &self.cursor_with_style(cursor, &style)),
            ThemeState::Cancel => String::new(),
            ThemeState::Submit => self.framed(state, &style.apply_to(cursor.to_string()).to_string()),
        }
    }

    /// Only single progress lines are used, never the library's groups of them.
    fn format_progress_with_state(&self, msg: &str, _grouped: bool, _last: bool, state: &ThemeState) -> String {
        match state {
            ThemeState::Active => msg.to_string(),
            _ if msg.is_empty() => String::new(),
            _ => format!("{}  {msg}\n{}", self.state_symbol(state), self.bar(&ThemeState::Submit)),
        }
    }

    fn spinner_chars(&self) -> String {
        self.pick("◒◐◓◑", "|/-\\").into()
    }

    fn progress_chars(&self) -> String {
        "#-".into()
    }
}

/// The terminal shows characters outside ASCII.
static UTF8: AtomicBool = AtomicBool::new(false);

/// Sets the look of all questions. Call it once, before the first.
pub fn start(utf8: bool) {
    UTF8.store(utf8, Ordering::Relaxed);
    cliclack::set_theme(Look { utf8 });
}

fn columns() -> usize {
    usize::from(Term::stderr().size().1)
}

/// `s` in at most `n` characters.
fn cut(s: &str, n: usize) -> String {
    if s.chars().count() <= n { s.to_string() } else { s.chars().take(n.saturating_sub(3)).collect::<String>() + "..." }
}

/// How many rows of a list fit in the window beside the question, the hint and the last line. The library redraws by moving
/// the cursor up, which fails for a list taller than the window.
fn rows_that_fit() -> usize {
    usize::from(Term::stderr().size().0).saturating_sub(8).max(3)
}

/// A row to choose: its text, and a sentence that shows while the cursor is on it.
pub struct Offer {
    pub text: String,
    pub hint: String,
}

/// Asks for one or more rows. `marked`: the rows marked at the start. `refuse` says why a choice does not work. The answer has
/// the order of the list. `head`: the names of the columns. `need`: at least one.
pub fn several(question: &str, head: &str, offers: &[Offer], marked: &[usize], need: bool, refuse: &dyn Fn(&[usize]) -> Option<String>) -> io::Result<Vec<usize>> {
    let mut marked = marked.to_vec();
    // The rows begin six columns to the right of the question.
    let head = if head.is_empty() { String::new() } else { format!("\n      {}", cut(head, columns().saturating_sub(10))) };
    loop {
        let mut q = cliclack::multiselect(format!("{question}\nArrow keys move, space marks, Enter goes on, Esc stops.{head}")).max_rows(rows_that_fit()).initial_values(marked).required(need);
        for (i, o) in offers.iter().enumerate() {
            q = q.item(i, cut(&o.text, columns().saturating_sub(10)), &o.hint);
        }
        let v = q.interact()?;
        match refuse(&v) {
            None => return Ok(v),
            Some(why) => say(&why)?,
        }
        marked = v;
    }
}

/// Asks for one row.
pub fn one(question: &str, offers: &[Offer], first: usize) -> io::Result<usize> {
    let mut q = cliclack::select(format!("{question}\nArrow keys move, Enter chooses, Esc stops.")).max_rows(rows_that_fit()).initial_value(first);
    for (i, o) in offers.iter().enumerate() {
        q = q.item(i, cut(&o.text, columns().saturating_sub(10)), &o.hint);
    }
    q.interact()
}

pub fn yes(question: &str, default: bool) -> io::Result<bool> {
    cliclack::confirm(question).initial_value(default).interact()
}

/// Asks for a text. Enter gives `default`. `refuse` says why an answer does not work.
pub fn text(question: &str, default: &str, refuse: &dyn Fn(&str) -> Option<String>) -> io::Result<String> {
    loop {
        let t: String = cliclack::input(question).default_input(default).required(false).interact()?;
        let t = t.trim().to_string();
        match refuse(&t) {
            None => return Ok(t),
            Some(why) => say(&why)?,
        }
    }
}

/// Why an answer does not work, with the symbol and the word of a check that failed. The question comes again below it.
fn say(why: &str) -> io::Result<()> {
    let head = Style::new().red().apply_to(crate::screen::symbol("must", UTF8.load(Ordering::Relaxed)));
    Term::stderr().write_line(&format!("{head}  must  {why}"))
}

/// The bar of a download.
pub struct Download(indicatif::ProgressBar);

impl Download {
    /// `have` bytes of `total` are there already, from an earlier run.
    pub fn new(have: u64, total: u64) -> Download {
        // The old bytes must not count as speed. The bar takes them in while it is hidden, and only then its clock starts:
        // reset_eta() alone sets the clock back, but not the position that it counts from.
        let b = indicatif::ProgressBar::with_draw_target(Some(total), indicatif::ProgressDrawTarget::hidden()).with_position(have);
        b.tick();
        b.reset_eta();
        b.set_draw_target(indicatif::ProgressDrawTarget::stderr());
        let head = if columns() >= 76 { "Downloading " } else { "" };
        let style = indicatif::ProgressStyle::with_template(&format!("{{spinner}} {head}[{{wide_bar}}] {{bytes}}/{{total_bytes}} {{bytes_per_sec}} {{msg}}")).expect("a constant template");
        let look = Look { utf8: UTF8.load(Ordering::Relaxed) };
        b.set_style(style.tick_chars(&look.spinner_chars()).progress_chars(&look.progress_chars()));
        b.enable_steady_tick(std::time::Duration::from_millis(100));
        Download(b)
    }

    /// `waits`: why a file waits, for a time without speed.
    pub fn show(&self, have: u64, waits: Option<&str>, left: &dyn Fn(std::time::Duration) -> String) {
        self.0.set_position(have);
        let note = match waits {
            _ if self.0.per_sec() >= 1e4 => format!("{} left", left(self.0.eta())),
            Some(w) => cut(&format!("waiting: {w}"), columns().saturating_sub(46)),
            None => String::new(),
        };
        self.0.set_message(note);
    }

    #[cfg(test)]
    fn rate(&self) -> f64 {
        self.0.per_sec()
    }
}

impl Drop for Download {
    fn drop(&mut self) {
        self.0.finish_and_clear();
    }
}

/// A line that moves while a step runs. Without [`Work::done`] it disappears.
pub struct Work(ProgressBar);

impl Work {
    pub fn new(text: &str) -> Work {
        let b = cliclack::spinner();
        b.start(cut(text, columns().saturating_sub(4)));
        Work(b)
    }

    pub fn show(&self, text: &str) {
        self.0.set_message(cut(text, columns().saturating_sub(4)));
    }

    /// Leaves one line that stays.
    pub fn done(self, text: &str) {
        self.0.stop(text);
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        if !self.0.is_finished() {
            self.0.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bytes_of_an_earlier_run_are_no_speed() {
        let b = Download::new(30 << 30, 40 << 30);
        std::thread::sleep(std::time::Duration::from_millis(300));
        b.show((30 << 30) + (30 << 20), None, &|_| String::new());
        // The ticker records the new position within 0.1 s.
        std::thread::sleep(std::time::Duration::from_millis(250));
        let r = b.rate();
        assert!((1e6..1e9).contains(&r), "{r} bytes/s for 30 MiB in half a second");
    }
}
