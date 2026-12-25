//! What `dgxer setup` shows and asks: lines of text, questions with a default, one progress line, and a log file.
//!
//! Two back ends: lists with arrow keys and live bars ([`crate::rich`]) on a terminal that can move the cursor, else numbered
//! questions in plain lines. [`crate::screen`] decides once. No full screen. Results are words, never color alone. Color needs a terminal, no `NO_COLOR` and a `TERM` other than
//! `dumb`. A write that fails (the terminal is gone) is ignored: the work goes on or ends by its own rules.

use crate::rich::{self, Offer};
use crate::screen;
use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// Set by Ctrl-C, by SIGTERM and by a lost terminal, while a step runs.
static STOP: AtomicBool = AtomicBool::new(false);
/// A step runs that has to clean up after itself.
static BUSY: AtomicBool = AtomicBool::new(false);

/// What Ctrl-C prints when only a question waits.
const STOPPED: &str = "\nStopped. Nothing is lost: run dgxer setup again to go on.\n";

/// The signal handler. It uses only calls that are allowed in one.
extern "C" fn on_signal(_: libc::c_int) {
    if BUSY.load(Ordering::SeqCst) {
        STOP.store(true, Ordering::SeqCst);
        return;
    }
    screen::give_back();
    // SAFETY: write and _exit are async-signal-safe, and the text is a constant.
    unsafe {
        libc::write(2, STOPPED.as_ptr().cast(), STOPPED.len());
        libc::_exit(130);
    }
}

/// Installs the handler for Ctrl-C, SIGTERM and SIGHUP.
pub fn catch_signals() {
    let f = on_signal as extern "C" fn(libc::c_int);
    for s in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
        // SAFETY: the handler has the signature that signal() expects and lives as long as the program.
        unsafe { libc::signal(s, f as libc::sighandler_t) };
    }
}

/// A panic gives the terminal back before its message.
fn catch_panics() {
    let before = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |p| {
        screen::give_back();
        before(p);
    }));
}

/// While it lives, Ctrl-C sets [`stopped`] instead of ending the program.
pub struct Busy(());

impl Busy {
    pub fn new() -> Busy {
        BUSY.store(true, Ordering::SeqCst);
        Busy(())
    }
}

impl Default for Busy {
    fn default() -> Self {
        Busy::new()
    }
}

impl Drop for Busy {
    fn drop(&mut self) {
        BUSY.store(false, Ordering::SeqCst);
    }
}

/// Ctrl-C came while a step ran.
pub fn stopped() -> bool {
    STOP.load(Ordering::SeqCst)
}

/// A color, for a word that already says the same.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    Plain,
    Good,
    Warn,
    Bad,
    Dim,
}

/// The terminal, or what stands in for one.
pub struct Ui {
    /// None: nobody can be asked.
    input: Option<Box<dyn BufRead>>,
    out: Box<dyn Write>,
    log: Option<std::fs::File>,
    color: bool,
    /// The progress line can be drawn over.
    redraw: bool,
    width: usize,
    /// The characters of the progress line on the screen.
    live: usize,
    /// When the last progress line was printed where it cannot be drawn over.
    last_plain: Option<std::time::Instant>,
    /// Questions and moving lines come from [`crate::rich`], and `out` is stderr, where it draws.
    rich: bool,
    utf8: bool,
    /// The last line on the screen is a text, not a blank line or an answered question.
    text_above: bool,
    /// The columns' names of the list that comes next.
    head: String,
    work: Option<rich::Work>,
    bar: Option<rich::Download>,
}

/// The columns of the terminal on `fd`, 0 when it does not say.
fn columns(fd: i32) -> u16 {
    // SAFETY: winsize is plain data, and the pointer is valid for the call.
    let w = unsafe {
        let mut w: libc::winsize = std::mem::zeroed();
        if libc::ioctl(fd, libc::TIOCGWINSZ, &mut w) == 0 { w.ws_col } else { 0 }
    };
    w
}

impl Ui {
    /// The program's own terminal. `ask`: questions are allowed (they also need a terminal on both sides). `plain`: numbered
    /// questions in any case.
    pub fn real(ask: bool, plain: bool, env: &dyn Fn(&str) -> Option<String>) -> Ui {
        use std::io::IsTerminal as _;
        let (i, o) = (std::io::stdin().is_terminal(), std::io::stdout().is_terminal());
        let dumb = env("TERM").is_none_or(|t| t.is_empty() || t == "dumb");
        let no_color = env("NO_COLOR").is_some_and(|v| !v.is_empty());
        let (cols, utf8) = (columns(1), screen::utf8(env));
        let seen = screen::Seen { stdin: i, stdout: o, stderr: std::io::stderr().is_terminal(), term: env("TERM"), columns: cols, plain: plain || screen::plain_wanted(env) };
        let rich = ask && seen.draws();
        if rich {
            screen::save_terminal();
            catch_panics();
            rich::start(utf8);
        }
        Ui {
            input: (ask && i && o).then(|| Box::new(std::io::BufReader::new(std::io::stdin())) as Box<dyn BufRead>),
            out: if rich { Box::new(std::io::stderr()) } else { Box::new(std::io::stdout()) },
            log: None,
            color: o && !dumb && !no_color,
            redraw: o && !dumb,
            width: if cols == 0 { 80 } else { usize::from(cols).clamp(40, 80) },
            live: 0,
            last_plain: None,
            rich,
            utf8,
            text_above: false,
            head: String::new(),
            work: None,
            bar: None,
        }
    }

    /// For tests: scripted answers, and the text in a buffer.
    pub fn fake(input: Option<&str>, out: Box<dyn Write>) -> Ui {
        let input = input.map(|t| Box::new(std::io::Cursor::new(t.as_bytes().to_vec())) as Box<dyn BufRead>);
        Ui { input, out, log: None, color: false, redraw: false, width: 80, live: 0, last_plain: None, rich: false, utf8: false, text_above: false, head: String::new(), work: None, bar: None }
    }

    /// Lists move with the arrow keys.
    pub fn moves(&self) -> bool {
        self.rich
    }

    /// Somebody can be asked.
    pub fn can_ask(&self) -> bool {
        self.input.is_some()
    }

    /// Also writes to this file from now on.
    pub fn log_to(&mut self, f: std::fs::File) {
        self.log = Some(f);
    }

    /// One line for the log file only.
    pub fn log(&mut self, line: &str) {
        if let Some(f) = &mut self.log {
            let _ = writeln!(f, "{line}");
        }
    }

    fn put(&mut self, s: &str) {
        self.text_above = s != "\n";
        let _ = self.out.write_all(s.as_bytes());
        let _ = self.out.flush();
    }

    fn paint(&self, s: &str, t: Tone) -> String {
        let code = match t {
            _ if !self.color => return s.to_string(),
            Tone::Plain => return s.to_string(),
            Tone::Good => "32",
            Tone::Warn => "33",
            Tone::Bad => "31",
            Tone::Dim => "2",
        };
        format!("\x1b[{code}m{s}\x1b[0m")
    }

    /// A question of the library stands apart from a text above it.
    fn space(&mut self) {
        self.clear_live();
        if self.text_above {
            self.put("\n");
        }
    }

    /// The answer to a question of the library. Esc and Ctrl-C end the program, as Ctrl-C does at a plain question.
    fn answer<T>(&mut self, r: std::io::Result<T>) -> Option<T> {
        self.text_above = false;
        match r {
            Ok(v) => Some(v),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {
                self.log("stopped at a question");
                screen::give_back();
                self.put(STOPPED);
                std::process::exit(130);
            }
            Err(e) => {
                self.log(&format!("no answer: {e}"));
                None
            }
        }
    }

    /// Takes the progress line off the screen.
    fn clear_live(&mut self) {
        self.work = None;
        self.bar = None;
        if self.live > 0 {
            let blank = format!("\r{}\r", " ".repeat(self.live));
            self.put(&blank);
            self.live = 0;
        }
    }

    /// One line as it is. A command to copy goes here: it is never broken.
    pub fn line(&mut self, s: &str) {
        self.clear_live();
        self.log(s);
        self.put(&format!("{s}\n"));
    }

    /// One line for the screen alone: a model's reply is not kept in the log file.
    pub fn unlogged(&mut self, s: &str) {
        self.clear_live();
        self.put(&format!("{s}\n"));
    }

    /// `head`, then `text` in the column after it, broken at spaces to fit the width.
    pub fn item(&mut self, head: &str, tone: Tone, text: &str) {
        self.clear_live();
        self.log(&format!("{head}{text}"));
        let indent = head.chars().count();
        for (i, l) in wrap(text, self.width.saturating_sub(indent)).iter().enumerate() {
            let first = if i == 0 { self.paint(head, tone) } else { " ".repeat(indent) };
            self.put(&format!("{}\n", format!("{first}{l}").trim_end()));
        }
    }

    /// A paragraph, indented by two spaces.
    pub fn text(&mut self, s: &str) {
        self.item("  ", Tone::Plain, s);
    }

    pub fn blank(&mut self) {
        self.line("");
    }

    /// A step's heading.
    pub fn heading(&mut self, s: &str) {
        self.blank();
        self.line(s);
        self.blank();
    }

    /// The progress line: drawn over the last one on a terminal, else one line each 30 s.
    pub fn progress(&mut self, s: &str) {
        if self.rich {
            match &self.work {
                Some(w) => w.show(s.trim_start()),
                None => {
                    self.clear_live();
                    self.work = Some(rich::Work::new(s.trim_start()));
                }
            }
            return;
        }
        if !self.redraw {
            if self.last_plain.is_none_or(|t| t.elapsed() >= Duration::from_secs(30)) {
                self.last_plain = Some(std::time::Instant::now());
                self.put(&format!("{s}\n"));
            }
            return;
        }
        let s: String = s.chars().take(self.width.saturating_sub(1)).collect();
        let n = s.chars().count();
        let pad = " ".repeat(self.live.saturating_sub(n));
        self.put(&format!("\r{s}{pad}"));
        self.live = n;
    }

    /// How a download goes.
    pub fn download(&mut self, p: &crate::fetch::Progress) {
        if !self.rich {
            return self.progress(&p.line());
        }
        if self.bar.is_none() {
            self.clear_live();
            self.bar = Some(rich::Download::new(p.have, p.total));
        }
        if let Some(b) = &self.bar {
            b.show(p.have, p.waits.as_deref(), &crate::fetch::about);
        }
    }

    /// Ends a run of progress lines with a last line that stays.
    pub fn progress_done(&mut self, s: &str) {
        self.last_plain = None;
        self.line(s);
    }

    /// Reads one line, or None when the input has ended (Ctrl-D) or nobody can be asked.
    fn read(&mut self) -> Option<String> {
        let mut s = String::new();
        match self.input.as_mut()?.read_line(&mut s) {
            Ok(n) if n > 0 => Some(s.trim().to_string()),
            _ => None,
        }
    }

    /// Asks for a text. Enter gives `default`. None: the input ended.
    pub fn ask(&mut self, question: &str, default: &str) -> Option<String> {
        self.clear_live();
        if self.rich {
            self.space();
            let a = rich::text(question, default, &|_| None);
            let a = self.answer(a)?;
            self.log(&format!("  {question} [{default}]: {a}"));
            return Some(a);
        }
        let q = if default.is_empty() { format!("  {question}: ") } else { format!("  {question} [{default}]: ") };
        self.put(&q);
        let a = self.read()?;
        let a = if a.is_empty() { default.to_string() } else { a };
        self.log(&format!("{q}{a}"));
        Some(a)
    }

    /// Asks yes or no. Enter gives `default`; any other answer than yes or no asks again. None: the input ended.
    pub fn yes(&mut self, question: &str, default: bool) -> Option<bool> {
        if self.rich {
            self.space();
            let a = rich::yes(question, default);
            let a = self.answer(a)?;
            self.log(&format!("  {question} {}", if a { "yes" } else { "no" }));
            return Some(a);
        }
        loop {
            self.clear_live();
            let q = format!("  {question} {} ", if default { "[Y/n]" } else { "[y/N]" });
            self.put(&q);
            let a = self.read()?.to_lowercase();
            self.log(&format!("{q}{a}"));
            match a.as_str() {
                "" => return Some(default),
                "y" | "yes" => return Some(true),
                "n" | "no" => return Some(false),
                _ => self.text("Please answer y or n."),
            }
        }
    }
}

/// One row of a list to choose from.
pub struct Row {
    /// What a user can type instead of the row's number.
    pub name: String,
    pub text: String,
    /// A sentence about it, for a list that shows one row's at a time.
    pub hint: String,
    /// Why it cannot be chosen.
    pub closed: Option<String>,
}

/// A list's row with its number, and a star when Enter chooses it.
pub fn numbered(n: usize, default: bool, text: &str) -> String {
    format!("  {} {n:>2}  {text}", if default { '*' } else { ' ' })
}

/// The answer to a question about `n` offers: their indices, or None for an answer that is not clear.
fn picks(answer: &str, n: usize) -> Option<Vec<usize>> {
    match answer.trim().to_lowercase().as_str() {
        "" | "n" | "none" => Some(vec![]),
        "a" | "all" => Some((0..n).collect()),
        t => {
            let mut v: Vec<usize> = t.split([' ', ',']).filter(|w| !w.is_empty()).map(|w| w.parse::<usize>().ok().filter(|i| (1..=n).contains(i)).map(|i| i - 1)).collect::<Option<_>>()?;
            v.sort();
            v.dedup();
            Some(v)
        }
    }
}

/// Results, lists and choices. `dgxer setup` draws none of them itself.
impl Ui {
    /// One check of the machine with its result.
    pub fn check(&mut self, word: &str, tone: Tone, name: &str, value: &str) {
        let head = if self.rich { format!("{} {word:<8}", screen::symbol(word, self.utf8)) } else { format!("  {word:<8}") };
        self.item(&format!("{head} {name:<23} "), tone, value);
    }

    /// A list with its heading. `default`: the rows that Enter chooses.
    pub fn list(&mut self, head: &str, rows: &[Row], default: &[usize]) {
        if self.rich {
            // The question itself draws the rows that can be chosen.
            self.head = head.to_string();
            for r in rows {
                if let Some(why) = &r.closed {
                    self.item("        ", Tone::Warn, &format!("{} cannot be chosen: {why}", r.name));
                }
            }
            return;
        }
        self.line(&format!("        {head}"));
        for (i, r) in rows.iter().enumerate() {
            self.line(&numbered(i + 1, default.contains(&i), &r.text));
            if let Some(why) = &r.closed {
                self.item("        ", Tone::Warn, &format!("cannot be chosen: {why}"));
            }
        }
    }

    /// Asks for one or more rows of a list, by number or name, in the order of the answer. `refuse` says why a choice does
    /// not work. None: the input ended.
    pub fn choose(&mut self, question: &str, rows: &[Row], default: &[usize], refuse: &dyn Fn(&[usize]) -> Option<String>) -> Option<Vec<usize>> {
        if self.rich {
            self.space();
            let open: Vec<usize> = (0..rows.len()).filter(|i| rows[*i].closed.is_none()).collect();
            let offers: Vec<Offer> = open.iter().map(|i| Offer { text: rows[*i].text.clone(), hint: rows[*i].hint.clone() }).collect();
            let marked: Vec<usize> = (0..open.len()).filter(|k| default.contains(&open[*k])).collect();
            let back = |v: &[usize]| v.iter().map(|k| open[*k]).collect::<Vec<_>>();
            let head = std::mem::take(&mut self.head);
            let a = rich::several(question, &head, &offers, &marked, true, &|v| refuse(&back(v)));
            let v = back(&self.answer(a)?);
            self.log(&format!("  {question}: {}", v.iter().map(|i| rows[*i].name.as_str()).collect::<Vec<_>>().join(" ")));
            return Some(v);
        }
        let shown = default.iter().map(|i| (i + 1).to_string()).collect::<Vec<_>>().join(" ");
        loop {
            let t = self.ask(question, &shown)?;
            let one = |w: &str| w.parse::<usize>().ok().and_then(|n| n.checked_sub(1)).filter(|i| *i < rows.len()).or_else(|| rows.iter().position(|r| r.name == w));
            let found: Option<Vec<usize>> = t.split([' ', ',']).filter(|w| !w.is_empty()).map(one).collect();
            let Some(p) = found.filter(|p| !p.is_empty()) else {
                self.text(&format!("Please answer with numbers from 1 to {}.", rows.len()));
                continue;
            };
            let mut v: Vec<usize> = Vec::new();
            for i in p {
                if !v.contains(&i) {
                    v.push(i);
                }
            }
            let closed = v.iter().find_map(|i| rows[*i].closed.as_ref().map(|why| format!("{} cannot be chosen: {why}", rows[*i].name)));
            match closed.or_else(|| refuse(&v)) {
                Some(why) => self.text(&why),
                None => return Some(v),
            }
        }
    }

    /// Asks which of the numbered `offers` to take: all, some or, with Enter, none. None: the input ended.
    pub fn some_of(&mut self, question: &str, offers: &[String]) -> Option<Vec<usize>> {
        let n = offers.len();
        if self.rich {
            self.space();
            let rows: Vec<Offer> = offers.iter().map(|t| Offer { text: t.clone(), hint: String::new() }).collect();
            let a = rich::several(question, "", &rows, &[], false, &|_| None);
            let v = self.answer(a)?;
            self.log(&format!("  {question}: {v:?}"));
            return Some(v);
        }
        loop {
            let t = self.ask(&format!("{question}: all (a), some (their numbers), or none (Enter)"), "")?;
            match picks(&t, n) {
                Some(p) => return Some(p),
                None => self.text(&format!("Please answer a, or numbers from 1 to {n}.")),
            }
        }
    }

    /// Asks for one row of a short menu. Enter gives the first. None: the input ended.
    pub fn menu(&mut self, question: &str, rows: &[&str]) -> Option<usize> {
        self.clear_live();
        if self.rich {
            self.space();
            let offers: Vec<Offer> = rows.iter().map(|t| Offer { text: t.to_string(), hint: String::new() }).collect();
            let a = rich::one(question, &offers, 0);
            let i = self.answer(a)?;
            self.log(&format!("  {question} {}", rows[i]));
            return Some(i);
        }
        for (i, t) in rows.iter().enumerate() {
            self.line(&numbered(i + 1, i == 0, t));
        }
        loop {
            let t = self.ask(question, "1")?;
            match t.parse::<usize>() {
                Ok(n) if (1..=rows.len()).contains(&n) => return Some(n - 1),
                _ => self.text(&format!("Please answer with a number from 1 to {}.", rows.len())),
            }
        }
    }

    /// Asks for one of `names`, or the word none. Enter gives the first. The outer None: the input ended.
    pub fn one_of(&mut self, question: &str, names: &[String]) -> Option<Option<usize>> {
        if self.rich {
            let rows: Vec<&str> = names.iter().map(String::as_str).chain(["none"]).collect();
            return self.menu(question, &rows).map(|i| (i < names.len()).then_some(i));
        }
        loop {
            let t = self.ask(&format!("{question} A recipe's name, or none"), names.first().map(String::as_str).unwrap_or("none"))?;
            if t == "none" {
                return Some(None);
            }
            if let Some(i) = names.iter().position(|n| *n == t) {
                return Some(Some(i));
            }
            self.text(&format!("Please answer {} or none.", names.join(", ")));
        }
    }
}

/// Breaks `s` at spaces into lines of at most `width` characters. A longer word stays whole.
pub fn wrap(s: &str, width: usize) -> Vec<String> {
    let mut lines = vec![String::new()];
    for w in s.split_whitespace() {
        let last = lines.last_mut().expect("never empty");
        if last.is_empty() {
            last.push_str(w);
        } else if last.chars().count() + 1 + w.chars().count() <= width {
            last.push(' ');
            last.push_str(w);
        } else {
            lines.push(w.to_string());
        }
    }
    lines
}

/// `s` without control characters and at most `max` characters long, for text that came from elsewhere.
pub fn plain(s: &str, max: usize) -> String {
    let one: String = s.chars().map(|c| if c.is_control() { ' ' } else { c }).collect();
    let one = one.split_whitespace().collect::<Vec<_>>().join(" ");
    if one.chars().count() <= max { one } else { format!("{}...", one.chars().take(max.saturating_sub(3)).collect::<String>()) }
}

pub fn gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / f64::from(1u32 << 30))
}

/// A duration as people say it: `42 s`, `3 min 5 s`, `1 h 12 min`.
pub fn duration(d: Duration) -> String {
    match d.as_secs() {
        s @ 0..=59 => format!("{s} s"),
        s @ 60..=3599 => format!("{} min {} s", s / 60, s % 60),
        s => format!("{} h {} min", s / 3600, s % 3600 / 60),
    }
}

/// A bar of `cells` cells for `part` of `whole`.
pub fn bar(part: u64, whole: u64, cells: usize) -> String {
    let n = if whole == 0 { cells } else { (part.min(whole) as u128 * cells as u128 / whole as u128) as usize };
    format!("[{}{}]", "#".repeat(n), "-".repeat(cells - n))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[derive(Clone, Default)]
    struct Buf(Rc<RefCell<Vec<u8>>>);
    impl Write for Buf {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.0.borrow_mut().extend_from_slice(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    impl Buf {
        fn text(&self) -> String {
            String::from_utf8(self.0.borrow().clone()).unwrap()
        }
    }

    #[test]
    fn lines_break_at_spaces_and_a_long_word_stays_whole() {
        assert_eq!(wrap("one two three", 7), ["one two", "three"]);
        assert_eq!(wrap("a /very/long/path b", 5), ["a", "/very/long/path", "b"]);
        assert_eq!(wrap("", 5), [""]);
    }

    #[test]
    fn enter_takes_the_default_and_the_end_of_the_input_is_no_answer() {
        let b = Buf::default();
        let mut ui = Ui::fake(Some("\nx\nmaybe\ny\n"), Box::new(b.clone()));
        assert_eq!(ui.ask("Port", "8101").as_deref(), Some("8101"));
        assert_eq!(ui.ask("Port", "8101").as_deref(), Some("x"));
        // An unclear answer is asked again, never taken as the default.
        assert_eq!(ui.yes("Go on?", false), Some(true));
        assert_eq!(ui.yes("Go on?", true), None);
        assert!(b.text().contains("Please answer y or n."));
        assert!(!Ui::fake(None, Box::new(Buf::default())).can_ask());
    }

    #[test]
    fn an_unclear_answer_about_the_offers_picks_nothing_by_itself() {
        assert_eq!(picks("", 3), Some(vec![]));
        assert_eq!(picks("a", 3), Some(vec![0, 1, 2]));
        assert_eq!(picks("3, 1 1", 3), Some(vec![0, 2]));
        assert_eq!(picks("4", 3), None);
        assert_eq!(picks("0", 3), None);
        assert_eq!(picks("y", 3), None);
    }

    #[test]
    fn a_list_takes_numbers_and_names_and_refuses_what_is_closed() {
        let row = |name: &str, closed: Option<&str>| Row { name: name.into(), text: name.into(), hint: String::new(), closed: closed.map(Into::into) };
        let rows = [row("a", None), row("b", Some("no space")), row("c", None)];
        let b = Buf::default();
        let mut ui = Ui::fake(Some("9\n2\nc 1\nc,1 c\n\n"), Box::new(b.clone()));
        ui.list("Name", &rows, &[0]);
        // The last answer but one is refused by the caller once, the next one is taken in its own order.
        let first = std::cell::Cell::new(true);
        let refuse = |_: &[usize]| first.replace(false).then(|| "Choose fewer.".to_string());
        assert_eq!(ui.choose("Recipes", &rows, &[0], &refuse), Some(vec![2, 0]));
        assert_eq!(ui.choose("Recipes", &rows, &[0], &|_| None), Some(vec![0]));
        assert_eq!(ui.choose("Recipes", &rows, &[0], &|_| None), None);
        let t = b.text();
        for want in ["        Name\n", "  *  1  a\n", "     2  b\n        cannot be chosen: no space\n", "numbers from 1 to 3.", "b cannot be chosen: no space", "Choose fewer.", "  Recipes [1]: "] {
            assert!(t.contains(want), "no '{want}':\n{t}");
        }
    }

    #[test]
    fn a_menu_takes_a_number_and_enter_takes_the_first() {
        let b = Buf::default();
        let mut ui = Ui::fake(Some("4\n2\n\n"), Box::new(b.clone()));
        assert_eq!(ui.menu("Your choice", &["Start", "Change an answer", "Quit"]), Some(1));
        assert_eq!(ui.menu("Your choice", &["Start", "Quit"]), Some(0));
        assert_eq!(ui.menu("Your choice", &["Start", "Quit"]), None);
        assert!(b.text().contains("  *  1  Start\n     2  Change an answer\n     3  Quit\n  Your choice [1]: "));
        assert!(b.text().contains("a number from 1 to 3."));
    }

    #[test]
    fn one_of_several_or_none() {
        let names = ["a".to_string(), "b".to_string()];
        let mut ui = Ui::fake(Some("x\nb\n\nnone\n"), Box::new(Buf::default()));
        assert_eq!(ui.one_of("Which", &names), Some(Some(1)));
        assert_eq!(ui.one_of("Which", &names), Some(Some(0)));
        assert_eq!(ui.one_of("Which", &names), Some(None));
        assert_eq!(ui.one_of("Which", &names), None);
    }

    #[test]
    fn an_item_keeps_its_column_and_the_width() {
        let b = Buf::default();
        let mut ui = Ui::fake(None, Box::new(b.clone()));
        ui.item("  better  ", Tone::Warn, &"word ".repeat(40));
        let t = b.text();
        assert!(t.lines().count() > 2);
        assert!(t.lines().all(|l| l.chars().count() <= 80));
        assert!(t.lines().skip(1).all(|l| l.starts_with("          word")));
        assert!(!t.contains('\x1b'));
    }

    #[test]
    fn text_from_elsewhere_loses_its_control_characters() {
        assert_eq!(plain("a\x1b[31mb\nc", 40), "a [31mb c");
        assert_eq!(plain("abcdefghij", 8), "abcde...");
    }

    #[test]
    fn sizes_times_and_bars() {
        assert_eq!(gib(46_922_000_000), "43.7 GiB");
        assert_eq!(duration(Duration::from_secs(41)), "41 s");
        assert_eq!(duration(Duration::from_secs(185)), "3 min 5 s");
        assert_eq!(duration(Duration::from_secs(4320)), "1 h 12 min");
        assert_eq!(bar(61, 100, 20), "[############--------]");
        assert_eq!(bar(0, 0, 4), "[####]");
        assert_eq!(bar(9, 3, 4), "[####]");
    }
}
