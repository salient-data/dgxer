//! The download of `dgxer setup` against a server in this test: whole files, every error that a server or a network can
//! give, a stop and a second run. It uses the machine's `curl` and no network.

use dgx_cli::fetch::{Checkpoint, HubFile, Progress, Source, fetch};
use std::io::{BufRead as _, BufReader, Write as _};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

/// What curl asked for.
#[derive(Debug, Clone)]
struct Asked {
    path: String,
    /// The first byte of a request that goes on in a file.
    from: Option<usize>,
    token: Option<String>,
}

struct Answer {
    status: u16,
    headers: String,
    body: Vec<u8>,
    /// Close the connection after so many bytes of the body.
    cut: Option<usize>,
}

fn status(status: u16, headers: &str) -> Answer {
    Answer { status, headers: headers.into(), body: b"no".to_vec(), cut: None }
}

/// The file as a server with ranges sends it.
fn file(a: &Asked, data: &[u8]) -> Answer {
    match a.from {
        None => Answer { status: 200, headers: String::new(), body: data.to_vec(), cut: None },
        Some(n) if n >= data.len() => status(416, ""),
        Some(n) => Answer { status: 206, headers: format!("Content-Range: bytes {n}-{}/{}\r\n", data.len() - 1, data.len()), body: data[n..].to_vec(), cut: None },
    }
}

type Log = Arc<Mutex<Vec<Asked>>>;

/// Starts a server on a free port. `answer` gets each request and the number of requests for that path before it.
fn serve(answer: impl Fn(&Asked, usize) -> Answer + Send + Sync + 'static) -> (String, Log) {
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    let log: Log = Default::default();
    let (seen, answer) = (log.clone(), Arc::new(answer));
    std::thread::spawn(move || {
        for s in l.incoming().map_while(|s| s.ok()) {
            let (seen, answer) = (seen.clone(), answer.clone());
            std::thread::spawn(move || {
                let mut r = BufReader::new(s.try_clone().unwrap());
                let mut first = String::new();
                r.read_line(&mut first).unwrap();
                let mut a = Asked { path: first.split(' ').nth(1).unwrap_or("").into(), from: None, token: None };
                loop {
                    let mut h = String::new();
                    if r.read_line(&mut h).unwrap_or(0) == 0 || h.trim().is_empty() {
                        break;
                    }
                    let (k, v) = h.trim().split_once(':').unwrap();
                    match k.to_lowercase().as_str() {
                        "range" => a.from = v.trim().trim_start_matches("bytes=").trim_end_matches('-').parse().ok(),
                        "authorization" => a.token = Some(v.trim().into()),
                        _ => {}
                    }
                }
                let before = {
                    let mut g = seen.lock().unwrap();
                    let n = g.iter().filter(|x| x.path == a.path).count();
                    g.push(a.clone());
                    n
                };
                let x = answer(&a, before);
                let mut s = s;
                let _ = write!(s, "HTTP/1.1 {} X\r\n{}Content-Length: {}\r\nConnection: close\r\n\r\n", x.status, x.headers, x.body.len());
                let _ = s.write_all(&x.body[..x.cut.unwrap_or(x.body.len())]);
            });
        }
    });
    (url, log)
}

const DATA: &[u8] = b"0123456789abcdefghijklmnopqrstuvwxyz";

struct Dir(PathBuf);
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn checkpoint(name: &str, paths: &[&str]) -> (Checkpoint, Dir) {
    let dir = std::env::temp_dir().join(format!("dgxer-download-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let files = paths.iter().enumerate().map(|(i, p)| HubFile { path: p.to_string(), bytes: DATA.len() as u64, sha256: format!("{i:064x}") }).collect();
    (Checkpoint { repo: "nvidia/X".into(), revision: "00b1".into(), dir: dir.clone(), files }, Dir(dir))
}

fn source(base: &str, token: Option<&str>) -> Source {
    Source { base: base.into(), token: token.map(String::from) }
}

/// Fetches to the end and returns the result with the notes.
fn get(c: &Checkpoint, s: &Source) -> (anyhow::Result<bool>, Vec<String>) {
    let mut notes = Vec::new();
    let r = fetch(c, s, &mut |_| true, &mut |n| notes.push(n.to_string()));
    (r, notes)
}

fn whole(c: &Checkpoint) {
    assert!(c.missing().is_empty());
    for f in &c.files {
        assert_eq!(std::fs::read(c.dir.join("snapshots").join(&c.revision).join(&f.path)).unwrap(), DATA, "{}", f.path);
    }
    let left: Vec<_> = std::fs::read_dir(c.dir.join("blobs")).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().ends_with("-part")).collect();
    assert!(left.is_empty());
}

#[test]
fn every_file_arrives_and_a_second_run_asks_for_nothing() {
    let (url, log) = serve(|a, _| file(a, DATA));
    let (c, _d) = checkpoint("whole", &["a.json", "sub/b c.json", "c", "d", "e", "f"]);
    let mut last = Progress::default();
    let r = fetch(&c, &source(&url, Some("secret")), &mut |p| { last = p.clone(); true }, &mut |_| {});
    assert!(r.unwrap());
    whole(&c);
    assert_eq!(last.total, 6 * DATA.len() as u64);
    let n = log.lock().unwrap().len();
    assert_eq!(n, 6);
    assert!(log.lock().unwrap().iter().any(|a| a.path == "/nvidia/X/resolve/00b1/sub/b%20c.json"));
    // Nobody asked for the token, so it stayed here.
    assert!(log.lock().unwrap().iter().all(|a| a.token.is_none()));
    assert!(get(&c, &source(&url, None)).0.unwrap());
    assert_eq!(log.lock().unwrap().len(), n);
}

#[test]
fn a_cut_connection_goes_on_where_it_ended() {
    let (url, log) = serve(|a, n| Answer { cut: (n == 0).then_some(10), ..file(a, DATA) });
    let (c, _d) = checkpoint("cut", &["a"]);
    assert!(get(&c, &source(&url, None)).0.unwrap());
    whole(&c);
    assert_eq!(log.lock().unwrap().iter().map(|a| a.from).collect::<Vec<_>>(), [None, Some(10)]);
}

#[test]
fn a_stop_keeps_the_part_and_the_next_run_goes_on() {
    let (url, log) = serve(|a, _| file(a, DATA));
    let (c, _d) = checkpoint("stop", &["a"]);
    std::fs::create_dir_all(c.dir.join("blobs")).unwrap();
    std::fs::write(c.dir.join("blobs").join(format!("{:064x}.dgxer-part", 0)), &DATA[..7]).unwrap();
    // Stopped at the first look: whatever arrived until then stays.
    assert!(!fetch(&c, &source(&url, None), &mut |_| false, &mut |_| {}).unwrap());
    assert!(c.left() <= DATA.len() as u64 - 7);
    assert!(get(&c, &source(&url, None)).0.unwrap());
    whole(&c);
    assert!(log.lock().unwrap().iter().all(|a| a.from.is_some()), "no byte that was there was asked for again");
}

#[test]
fn a_server_without_ranges_sends_the_file_again() {
    let (url, _) = serve(|_, _| Answer { status: 200, headers: String::new(), body: DATA.to_vec(), cut: None });
    let (c, _d) = checkpoint("norange", &["a"]);
    std::fs::create_dir_all(c.dir.join("blobs")).unwrap();
    std::fs::write(c.dir.join("blobs").join(format!("{:064x}.dgxer-part", 0)), b"XXXXX").unwrap();
    assert!(get(&c, &source(&url, None)).0.unwrap());
    whole(&c);
}

#[test]
fn a_busy_server_is_asked_again_after_its_time() {
    let (url, log) = serve(|a, n| match n {
        0 => status(429, "Retry-After: 1\r\n"),
        1 => status(503, ""),
        _ => file(a, DATA),
    });
    let (c, _d) = checkpoint("busy", &["a"]);
    let t = std::time::Instant::now();
    let (r, notes) = get(&c, &source(&url, None));
    assert!(r.unwrap());
    whole(&c);
    assert!(t.elapsed().as_secs_f64() >= 1.0);
    assert_eq!(log.lock().unwrap().len(), 3);
    assert!(notes.iter().any(|n| n.contains("429")) && notes.iter().any(|n| n.contains("503")), "{notes:?}");
}

/// The page of a hotel's network has status 200. It must never be kept as a weight file.
#[test]
fn a_web_page_in_place_of_the_file_is_not_kept() {
    let page = || Answer { status: 200, headers: "Content-Type: text/html\r\n".into(), body: b"<html>log in</html>".to_vec(), cut: None };
    let (url, _) = serve(move |a, n| if n == 0 { page() } else { file(a, DATA) });
    let (c, _d) = checkpoint("page", &["a"]);
    let (r, notes) = get(&c, &source(&url, None));
    assert!(r.unwrap());
    whole(&c);
    assert!(notes.iter().any(|n| n.contains("login in a browser")), "{notes:?}");
}

#[test]
fn a_refusal_uses_the_login_of_this_machine_and_only_then() {
    let answer = |a: &Asked, _: usize| if a.token.as_deref() == Some("Bearer hf_ok") { file(a, DATA) } else { status(403, "") };
    let (url, log) = serve(answer);
    let (c, _d) = checkpoint("token", &["a", "b", "c", "d", "e"]);
    let (r, notes) = get(&c, &source(&url, Some("hf_ok")));
    assert!(r.unwrap());
    whole(&c);
    assert!(log.lock().unwrap()[0].token.is_none());
    assert_eq!(notes.iter().filter(|n| n.contains("asks for an account")).count(), 1);
    // Without one, and with a wrong one: it ends, names the page, and shows no token.
    for t in [None, Some("hf_wrong")] {
        let (c, _d) = checkpoint("refused", &["a", "b", "c", "d", "e"]);
        let e = format!("{:#}", get(&c, &source(&url, t)).0.unwrap_err());
        assert!(e.contains("huggingface.co/nvidia/X") && e.contains("403"), "{e}");
        assert!(!e.contains("hf_wrong"));
        assert_eq!(c.missing().len(), 5);
    }
}

#[test]
fn a_file_that_is_not_there_ends_the_download_at_once() {
    let (url, log) = serve(|a, _| if a.path.ends_with("/b") { status(404, "") } else { file(a, DATA) });
    let (c, _d) = checkpoint("missing", &["a", "b"]);
    let e = format!("{:#}", get(&c, &source(&url, None)).0.unwrap_err());
    assert!(e.starts_with("b: ") && e.contains("404"), "{e}");
    assert_eq!(log.lock().unwrap().iter().filter(|a| a.path.ends_with("/b")).count(), 1);
}

/// A file with a larger part than the file itself: the part is wrong, not the end of the file.
#[test]
fn a_part_that_is_too_long_is_thrown_away() {
    let (url, _) = serve(|a, _| file(a, DATA));
    let (c, _d) = checkpoint("long", &["a"]);
    std::fs::create_dir_all(c.dir.join("blobs")).unwrap();
    std::fs::write(c.dir.join("blobs").join(format!("{:064x}.dgxer-part", 0)), [b'x'; 99]).unwrap();
    assert!(get(&c, &source(&url, None)).0.unwrap());
    whole(&c);
}
