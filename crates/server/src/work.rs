//! One count of the work that the schemas of a request's tools cause.
//!
//! References and options make a schema of a few hundred bytes stand for any amount of schemas and values. So each function
//! that visits, compares or copies parts of a schema says so here ([`spend`]), and its caller sets the limit for all of them
//! together ([`within`]). The same schema always costs the same. Only [`no_longer_than`] looks at a clock: it is the last stop,
//! for work that no function counts as what it costs.

use std::cell::Cell;
use std::time::Duration;

use serde_json::Value;

thread_local! {
    /// What is left of the count that runs on this thread. None: no count runs, and nothing is limited.
    static LEFT: Cell<Option<u64>> = const { Cell::new(None) };
    /// The end in time of the count that runs on this thread. None: no clock is looked at.
    static END: Cell<Option<End>> = const { Cell::new(None) };
}

#[derive(Clone, Copy)]
struct End {
    /// The processor time of this thread at which the count ends.
    at: Duration,
    /// How often it was asked for.
    asked: u32,
    /// It was reached, and ended the count.
    over: bool,
}

/// One of so many questions looks at the clock.
const LOOK_EVERY: u32 = 64;

/// The processor time that this thread has used. None where the system does not tell.
fn used() -> Option<Duration> {
    let all = std::fs::read_to_string("/proc/thread-self/schedstat").ok()?;
    all.split(' ').next()?.parse().ok().map(Duration::from_nanos)
}

/// What `work` gives, and whether the time ended it: a count inside it ends as if its limit were reached ([`give_up`]) once this
/// thread has used `time` of the processor for it. The end is seen at one of the next [`spend`] or [`in_time`].
pub(crate) fn no_longer_than<T>(time: Duration, work: impl FnOnce() -> T) -> (T, bool) {
    struct Before(Option<End>);
    impl Drop for Before {
        fn drop(&mut self) {
            END.set(self.0);
        }
    }
    let _before = Before(END.get());
    END.set(used().map(|now| End { at: now + time, asked: 0, over: false }));
    let result = work();
    (result, END.get().is_some_and(|end| end.over))
}

/// False: the time of [`no_longer_than`] is over, and the caller gives up. Always true outside of it. For loops that do not
/// [`spend`].
pub(crate) fn in_time() -> bool {
    let Some(mut end) = END.get() else { return true };
    end.asked = end.asked.wrapping_add(1);
    if end.asked % LOOK_EVERY == 0 && !spent() && used().is_some_and(|now| now > end.at) {
        end.over = true;
        give_up();
    }
    END.set(Some(end));
    !spent()
}

/// Puts the outer count back, also when `work` panics.
struct Outer {
    left: Option<u64>,
    limit: u64,
}

impl Drop for Outer {
    fn drop(&mut self) {
        let used = self.limit - LEFT.get().unwrap_or(0);
        LEFT.set(self.left.map(|l| l.saturating_sub(used)));
    }
}

/// What `work` gives, or None when it costs `limit` or more. Then its result is not to be used: the functions that count
/// give up with any answer. A count inside another one ends with the outer one at the latest.
pub(crate) fn within<T>(limit: u64, work: impl FnOnce() -> T) -> Option<T> {
    let left = LEFT.get();
    let limit = left.map_or(limit, |l| l.min(limit));
    let _outer = Outer { left, limit };
    LEFT.set(Some(limit));
    let result = work();
    (!spent()).then_some(result)
}

/// Counts `n` steps. False: the limit is reached, and the caller gives up.
pub(crate) fn spend(n: usize) -> bool {
    let Some(left) = LEFT.get() else { return true };
    LEFT.set(Some(left.saturating_sub(n as u64)));
    in_time() && !spent()
}

/// Ends the count that runs as if its limit were reached: for who cannot say how the work would go on.
pub(crate) fn give_up() {
    LEFT.set(LEFT.get().map(|_| 0));
}

/// The limit of the count that runs is reached.
pub(crate) fn spent() -> bool {
    LEFT.get() == Some(0)
}

/// How much there is of `v`: its values, and one more for each 32 bytes of text.
pub(crate) fn size(v: &Value) -> usize {
    1 + match v {
        Value::String(s) => s.len() / 32,
        Value::Array(a) => a.iter().map(size).sum(),
        Value::Object(o) => o.iter().map(|(k, v)| k.len() / 32 + size(v)).sum(),
        _ => 0,
    }
}

/// What `work` costs.
#[cfg(test)]
pub(crate) fn cost(work: impl FnOnce()) -> u64 {
    within(u64::MAX, || {
        work();
        u64::MAX - LEFT.get().unwrap_or(0)
    })
    .unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_count_ends_at_its_limit_and_leaves_the_outer_one() {
        assert!(spend(usize::MAX) && !spent(), "without a count nothing is limited");
        assert_eq!(within(10, || spend(9)), Some(true));
        assert_eq!(within(10, || spend(10)), None);
        let outer = within(10, || {
            assert_eq!(within(100, || spend(4)), Some(true));
            assert_eq!(within(3, || spend(5)), None, "its own limit");
            assert!(!spent(), "3 and 4 of 10 are gone");
            within(100, || spend(3))
        });
        assert_eq!(outer, None, "the inner count took the rest");
        assert!(!spent() && LEFT.get().is_none());
        assert!(std::panic::catch_unwind(|| within(5, || panic!("in the work"))).is_err());
        assert!(LEFT.get().is_none(), "no count is left behind");
    }

    #[test]
    fn a_count_ends_with_its_time() {
        let short = Duration::from_millis(30);
        assert_eq!(no_longer_than(short, || within(u64::MAX, || while spend(0) {})), (None, true), "work that counts nothing");
        assert_eq!(no_longer_than(short, || within(u64::MAX, || while in_time() {})), (None, true), "work that only asks");
        let long = Duration::from_secs(60);
        assert_eq!(no_longer_than(long, || within(1_000, || (0..999).all(|_| spend(1)))), (Some(true), false));
        assert_eq!(no_longer_than(long, || within(1_000, || (0..1_000).all(|_| spend(1)))), (None, false), "the count ended it");
        // One time for all: a part of 60 ms passes alone, and two of them do not pass together within 100 ms.
        let part = || {
            let end = used().unwrap() + Duration::from_millis(60);
            while used().unwrap() < end && in_time() {}
        };
        let parts = |n: usize| no_longer_than(Duration::from_millis(100), || within(u64::MAX, || (0..n).for_each(|_| part())));
        assert_eq!((parts(1), parts(2)), ((Some(()), false), (None, true)));
        assert!(in_time() && END.get().is_none() && LEFT.get().is_none(), "no end is left behind");
        assert!(within(10, in_time).unwrap(), "a count alone has no end in time");
    }

    #[test]
    fn the_size_of_a_schema() {
        assert_eq!(size(&json!({"type": "string"})), 2);
        assert_eq!(size(&json!({"enum": ["a", "b", 1], "description": "x".repeat(64)})), 1 + 4 + 3);
    }
}
