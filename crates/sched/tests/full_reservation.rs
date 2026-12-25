//! `reserve_max_new` (DGX_RESERVE_MAX_NEW) above the longest answer reserves every request's whole answer at admission, so
//! no answer can end with 'KV pages exhausted'. Many long answers run together on a pool that cannot hold them all. With
//! the default, which reserves 16,384 tokens at a time, some lanes run dry; with the full reservation none does, and
//! every request still runs to its limit.
//!
//! The setting is read once per process, so each case runs in a child process of this test.
use dgx_sched::{AdmitError, Config, LaneParams, Mailbox, Scheduler};
use std::process::Command;

const CASE: &str = "FULL_RESERVATION_CASE";
const REQUESTS: usize = 24;
const NEW: usize = 30_000;
const STEP: usize = 32;

fn prompt(id: usize) -> Vec<u32> {
    (0..200 + 113 * id as u32).map(|i| i.wrapping_mul(31).wrapping_add(id as u32 * 1_000_003) % 50_000).collect()
}

struct Run {
    id: usize,
    lane: usize,
    len: usize,
    end: usize,
}

/// Runs all requests, 8 lanes at most, and returns (answers that reached their limit, lanes that ran dry, most lanes at once).
fn drive() -> (usize, usize, usize) {
    let mut s = Scheduler::with_lanes(Config { pages: 1600, pages_per_lane: 600, snapshots: 24 }, 8);
    let mut mb = Box::<Mailbox>::default();
    let (mut next, mut full, mut dry, mut most) = (0, 0, 0, 0);
    let mut runs: Vec<Run> = Vec::new();
    while next < REQUESTS || !runs.is_empty() {
        while next < REQUESTS {
            let p = prompt(next);
            match s.admit_reserving(next as u64, &p, NEW) {
                Ok(a) => {
                    if let Some((src, _)) = a.cow {
                        s.cow_done(src);
                    }
                    if let Some(snap) = a.restore_from {
                        s.restored(snap);
                    }
                    s.start(&mut mb, a.lane, LaneParams::default());
                    runs.push(Run { id: next, lane: a.lane, len: p.len(), end: p.len() + NEW });
                    next += 1;
                }
                Err(AdmitError::NoPages | AdmitError::NoLane) => {
                    assert!(!runs.is_empty(), "request {next} does not fit an idle pool");
                    break;
                }
                Err(e) => panic!("request {next}: {e:?}"),
            }
        }
        most = most.max(runs.len());
        let u = s.pool_use();
        assert!(u.promised <= u.free + u.evictable, "promises the pool cannot keep: {u:?}");
        assert_eq!(u.unreserved(), u.free + u.evictable - u.promised);
        runs.retain_mut(|r| {
            r.len = (r.len + STEP).min(r.end);
            if s.grow(r.lane, r.len).is_none() {
                dry += 1;
                s.cancel(&mut mb, r.lane);
            } else if r.len == r.end {
                full += 1;
                s.finish(&mut mb, r.lane);
            } else {
                return true;
            }
            s.on_applied(mb.posted);
            assert!(r.id < REQUESTS);
            false
        });
    }
    (full, dry, most)
}

fn child(reserve: Option<&str>) -> (usize, usize, usize) {
    let mut c = Command::new(std::env::current_exe().unwrap());
    c.args(["--exact", "a_full_reservation_never_ends_an_answer_early", "--nocapture"]).env(CASE, "1").env_remove("DGX_RESERVE_MAX_NEW");
    if let Some(v) = reserve {
        c.env("DGX_RESERVE_MAX_NEW", v);
    }
    let o = c.output().unwrap();
    let text = String::from_utf8_lossy(&o.stdout).into_owned() + &String::from_utf8_lossy(&o.stderr);
    assert!(o.status.success(), "{text}");
    let line = text.lines().find_map(|l| l.split_once("CASE ")).expect("the child's result").1.to_string();
    let v: Vec<usize> = line.split(' ').map(|x| x.parse().unwrap()).collect();
    (v[0], v[1], v[2])
}

#[test]
fn a_full_reservation_never_ends_an_answer_early() {
    if std::env::var_os(CASE).is_some() {
        let (full, dry, most) = drive();
        println!("CASE {full} {dry} {most}");
        return;
    }
    let (full, dry, most) = child(None);
    assert_eq!(full + dry, REQUESTS);
    assert!(dry > 0, "the case must overload the pool at the default: {full} full, {dry} dry, {most} at once");
    let (full, dry, most) = child(Some("1048576"));
    assert_eq!((full, dry), (REQUESTS, 0), "{most} at once");
    assert!(most > 1, "long answers still run together: {most}");
}
