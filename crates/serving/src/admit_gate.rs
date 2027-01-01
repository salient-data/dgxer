//! When the worker tries the admission of a request that waits for KV pages, or for the insert check of its last turn.
//!
//! The worker's loop spins while rounds run, because the round driver needs its polls. A front request that was
//! refused for KV pages would be tried again at every pass of the loop, millions of times a second, and each try looks
//! its prompt up in the prefix cache. A refusal depends only on the scheduler and the queue, so the same try gives the
//! same answer until one of them changes. A follow-up whose last turn's insert check has not answered waits in the same
//! way for that answer. [`AdmitGate`] keeps the [`Mark`] of the state that refused, and holds
//! admission while the mark stays the same.
//!
//! The clock is passed in, so the rules are tested on the CPU.

use dgx_sched::sched::StateMark;
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

/// A held request is tried again after this time even if nothing changed. No admission should need it: one that comes
/// this way is a missed wake-up, and the worker logs it as a fault.
pub(crate) const TRY_AGAIN: Duration = Duration::from_secs(1);

/// The longest the worker sleeps on its channel while the front request is held and nothing decodes. What it then waits
/// for (an insert check's answer, a deadline, a closed connection, the PLE reader's state) is polled, not sent.
pub(crate) const PARK: Duration = Duration::from_millis(1);

/// How often [`gather`] says that it waits on purpose.
const SIGN: Duration = Duration::from_secs(1);

/// Everything that decides whether waiting requests can be admitted. Equal marks: the same answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Mark {
    pub sched: StateMark,
    /// The queue: its first and last request and its length. Requests join at the back with new ids.
    pub front: u64,
    pub back: u64,
    pub len: usize,
    /// Whether anything holds pages (an idle engine tries the request without the prefix cache, then fails it).
    pub busy: bool,
    /// Finished lanes whose insert check has not answered: a follow-up of such a turn waits for it.
    pub checks: usize,
    /// Lanes whose turn finished and whose STOP is not applied yet: a follow-up of such a turn waits for that too.
    pub ending: usize,
}

/// Why admission is tried.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Wake {
    /// No refusal is held.
    Open,
    /// The scheduler or the queue changed since the refusal.
    Change,
    /// The front request has waited as long as backfill stays open: the next refusal closes it.
    BackfillEnd,
    /// [`TRY_AGAIN`] has passed with no change.
    TimeLimit,
}

#[derive(Debug, Clone, Copy)]
struct Held {
    mark: Mark,
    tried: Instant,
    backfill_end: Option<Instant>,
}

#[derive(Debug, Default)]
pub(crate) struct AdmitGate {
    held: Option<Held>,
}

impl AdmitGate {
    /// Whether to try admission now, and why. None: the state that refused is unchanged.
    pub fn wake(&self, mark: Mark, now: Instant) -> Option<Wake> {
        let Some(h) = &self.held else { return Some(Wake::Open) };
        if h.mark != mark {
            Some(Wake::Change)
        } else if h.backfill_end.is_some_and(|t| now >= t) {
            Some(Wake::BackfillEnd)
        } else if now.saturating_duration_since(h.tried) >= TRY_AGAIN {
            Some(Wake::TimeLimit)
        } else {
            None
        }
    }

    /// Admission ended with a refusal for pages or a wait for an insert check; `mark` is the state after it. `backfill_end`: when backfill closes, if
    /// it is open.
    pub fn refused(&mut self, mark: Mark, now: Instant, backfill_end: Option<Instant>) {
        self.held = Some(Held { mark, tried: now, backfill_end });
    }

    /// Admission ended in another way.
    pub fn open(&mut self) {
        self.held = None;
    }
}

/// Waits for a message, at most `limit`. A closed channel returns at once; the caller's next read reports it.
pub(crate) fn park<T>(inbox: &Receiver<T>, limit: Duration) -> Option<T> {
    match inbox.recv_timeout(limit) {
        Ok(m) => Some(m),
        Err(RecvTimeoutError::Timeout | RecvTimeoutError::Disconnected) => None,
    }
}

/// Adds the messages of the next `limit` to `msgs`: the requests of a burst reach the channel a few ms apart, and those
/// that are admitted together share one pass. False: the channel is closed. `beat` is called at least every [`SIGN`]: the
/// wait is meant, and however long `admit_window_ms` makes it, the hang watch must not take it for a GPU that stands still.
pub(crate) fn gather<T>(inbox: &Receiver<T>, msgs: &mut Vec<T>, limit: Duration, beat: impl Fn()) -> bool {
    let until = Instant::now() + limit;
    loop {
        beat();
        let left = until.saturating_duration_since(Instant::now());
        match inbox.recv_timeout(left.min(SIGN)) {
            Ok(m) => msgs.push(m),
            Err(RecvTimeoutError::Timeout) if left > SIGN => {}
            Err(RecvTimeoutError::Timeout) => return true,
            Err(RecvTimeoutError::Disconnected) => return false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dgx_sched::sched::{AdmitError, Config, Scheduler};
    use dgx_sched::Mailbox;

    const BLOCK: usize = dgx_sched::BLOCK;

    /// A long wait for the rest of a burst gives a sign each second, and ends at its limit or with the channel.
    #[test]
    fn a_long_wait_for_a_burst_gives_signs() {
        let (tx, rx) = std::sync::mpsc::channel();
        let (beats, mut got) = (std::cell::Cell::new(0), Vec::new());
        let t = Instant::now();
        assert!(gather::<u32>(&rx, &mut got, Duration::from_millis(2500), || beats.set(beats.get() + 1)));
        assert!(t.elapsed() >= Duration::from_millis(2500) && got.is_empty());
        assert!(beats.get() >= 3, "{}", beats.get());
        tx.send(7).unwrap();
        drop(tx);
        assert!(!gather(&rx, &mut got, Duration::from_secs(60), || {}));
        assert_eq!(got, [7]);
    }

    fn prompt(seed: u32, n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| (i * 31 + seed * 1_000_003) % 50_000).collect()
    }

    /// The worker's queue and admission without an engine: the gate, then the scheduler's own admission.
    struct Loop {
        s: Scheduler,
        gate: AdmitGate,
        queue: Vec<(u64, Vec<u32>)>,
        tries: usize,
        wakes: Vec<Wake>,
        backfill_end: Option<Instant>,
    }

    impl Loop {
        /// One lane that holds most of the pool, and a request that has to wait for it.
        fn waiting() -> (Self, usize) {
            let mut s = Scheduler::with_lanes(Config { pages: 100, pages_per_lane: 90, snapshots: 4 }, 4);
            let lane = s.admit_reserving(1, &prompt(1, 60 * BLOCK), 1).unwrap().lane;
            let l = Self { s, gate: AdmitGate::default(), queue: vec![(2, prompt(2, 60 * BLOCK))], tries: 0, wakes: Vec::new(), backfill_end: None };
            (l, lane)
        }

        fn mark(&self) -> Mark {
            let id = |r: Option<&(u64, Vec<u32>)>| r.map_or(0, |r| r.0);
            Mark { sched: self.s.state_mark(), front: id(self.queue.first()), back: id(self.queue.last()), len: self.queue.len(), busy: true, checks: 0, ending: 0 }
        }

        /// One pass of the loop at `now`: true if the front request was admitted.
        fn pass(&mut self, now: Instant) -> bool {
            let Some((id, p)) = self.queue.first() else { return false };
            let Some(w) = self.gate.wake(self.mark(), now) else { return false };
            self.wakes.push(w);
            self.tries += 1;
            match self.s.admit_reserving(*id, p, 1) {
                Ok(_) => {
                    self.queue.remove(0);
                    self.gate.open();
                    true
                }
                Err(e) => {
                    assert_eq!(e, AdmitError::NoPages);
                    let m = self.mark();
                    self.gate.refused(m, now, self.backfill_end);
                    false
                }
            }
        }
    }

    #[test]
    fn a_thousand_passes_with_no_event_try_once() {
        let (mut l, _) = Loop::waiting();
        let t0 = Instant::now();
        for i in 0..1000 {
            assert!(!l.pass(t0 + Duration::from_micros(i)));
        }
        assert_eq!(l.tries, 1, "tries in 1,000 passes with no event");
    }

    #[test]
    fn a_page_release_admits_at_the_next_pass() {
        let (mut l, lane) = Loop::waiting();
        let mut mb = Box::<Mailbox>::default();
        let t0 = Instant::now();
        for i in 0..100 {
            assert!(!l.pass(t0 + Duration::from_micros(i)));
        }
        l.s.cancel(&mut mb, lane);
        l.s.on_applied(mb.posted);
        assert!(l.pass(t0 + Duration::from_micros(101)), "admitted at the first pass after the release");
        assert_eq!((l.tries, l.wakes.last()), (2, Some(&Wake::Change)));
    }

    #[test]
    fn an_arrival_a_cancel_and_an_expiry_each_try_once() {
        let (mut l, _) = Loop::waiting();
        let t0 = Instant::now();
        let passes = |l: &mut Loop, what: &str, want: usize| {
            for i in 0..50 {
                l.pass(t0 + Duration::from_micros(i));
            }
            assert_eq!(l.tries, want, "{what}");
            assert!(l.wakes[1..].iter().all(|&w| w == Wake::Change), "{what}: {:?}", l.wakes);
        };
        passes(&mut l, "the first refusal", 1);
        l.queue.push((3, prompt(3, 60 * BLOCK)));
        passes(&mut l, "a request arrives", 2);
        l.queue.push((4, prompt(4, 60 * BLOCK)));
        passes(&mut l, "another one", 3);
        l.queue.remove(1);
        passes(&mut l, "a request in the middle is cancelled", 4);
        l.queue.remove(0);
        passes(&mut l, "the front request expires", 5);
        // One leaves and one joins between two passes: the length is the same, the queue is not.
        l.queue.remove(0);
        l.queue.push((5, prompt(5, 60 * BLOCK)));
        passes(&mut l, "one leaves, one joins", 6);
    }

    #[test]
    fn an_idle_engine_and_an_answered_insert_check_are_changes() {
        let (l, _) = Loop::waiting();
        let (mut gate, t0, m) = (AdmitGate::default(), Instant::now(), Mark { checks: 1, ..l.mark() });
        gate.refused(m, t0, None);
        assert_eq!(gate.wake(m, t0), None, "held");
        assert_eq!(gate.wake(Mark { checks: 0, ..m }, t0), Some(Wake::Change));
        assert_eq!(gate.wake(Mark { busy: false, ..m }, t0), Some(Wake::Change));
        gate.open();
        assert_eq!(gate.wake(m, t0), Some(Wake::Open));
    }

    /// The worker's branch for a follow-up of a turn whose insert check is open (worker.rs, `waits_for_pending`).
    #[test]
    fn a_follow_up_of_an_open_insert_check_is_tried_once_and_again_at_the_answer() {
        let (l, _) = Loop::waiting();
        let (mut gate, t0, mut tries, mut admitted) = (AdmitGate::default(), Instant::now(), 0, None);
        for i in 0..1000 {
            let (now, checks) = (t0 + Duration::from_micros(i), usize::from(i < 700));   // the check answers at pass 700
            let mark = Mark { checks, ..l.mark() };
            if admitted.is_some() || gate.wake(mark, now).is_none() {
                continue;
            }
            tries += 1;
            gate.open();
            if checks > 0 { gate.refused(mark, now, None) } else { admitted = Some(i) }
        }
        assert_eq!((tries, admitted), (2, Some(700)), "one try, then one at the first pass after the answer");
    }

    #[test]
    fn the_time_limit_and_the_end_of_backfill_try_again_and_say_so() {
        let (mut l, _) = Loop::waiting();
        let t0 = Instant::now();
        let ms = Duration::from_millis;
        l.backfill_end = Some(t0 + ms(2500));
        for i in 0..4000 {
            if i == 2500 {
                l.backfill_end = None;
            }
            l.pass(t0 + ms(i));
        }
        // At 0, 1000 and 2000 ms, at 2500 (backfill closes), and 1 s after that.
        assert_eq!(l.wakes, [Wake::Open, Wake::TimeLimit, Wake::TimeLimit, Wake::BackfillEnd, Wake::TimeLimit]);
    }

    #[test]
    fn a_parked_worker_wakes_for_an_arrival_and_within_its_limit() {
        let (tx, rx) = std::sync::mpsc::channel::<u32>();
        let t = Instant::now();
        assert_eq!(park(&rx, Duration::from_millis(5)), None);
        assert!(t.elapsed() >= Duration::from_millis(5), "it sleeps");
        let sender = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            tx.send(7).unwrap();
        });
        let t = Instant::now();
        assert_eq!(park(&rx, Duration::from_secs(30)), Some(7));
        assert!(t.elapsed() < Duration::from_secs(15), "the arrival ends the sleep, not the limit");
        sender.join().unwrap();
        assert_eq!(park(&rx, Duration::from_secs(30)), None, "a closed channel returns at once");
    }
}
