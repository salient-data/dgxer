//! Text first: whether the next piece of a prompt may run, or another decode round goes before it.
//!
//! A round can give a session tokens and its client nothing to read: a part of a character, text that is held back for a stop
//! string, a message's header, an end token. A piece of a prompt behind such a round doubles the client's wait. So another
//! round runs first, at most [`MOST_EXTRA`] of them. Only the server knows what was sent to the client
//! ([`LaneText::handled`], [`LaneText::seen`]).
//!
//! The rule needs a piece to be queued after the text of the round before it is known, so it also changes the order of the
//! two ([`piece_first`]).

use std::time::{Duration, Instant};

use dgx_server::engine::RequestId;

/// The most rounds that go before a piece for the sake of text, and the most invisible rounds in a row for which a lane asks.
///
/// The second limit is for a lane that shows nothing for long, such as hidden reasoning or a tool call that is held until it
/// is complete. It asks twice and then not again until it has shown text. Else it would slow down every piece of the prompt.
pub(crate) const MOST_EXTRA: u32 = 2;

/// The longest wait for the server to handle a round's tokens. The GPU has nothing to do meanwhile.
pub(crate) const LOOK_LIMIT: Duration = Duration::from_millis(5);

/// A decoding lane whose client reads a stream. All three are counts of the request's tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LaneText {
    pub lane: usize,
    pub id: RequestId,
    /// Given to the server.
    pub sent: u32,
    /// Handled by the server: what they show has gone to the client.
    pub handled: u32,
    /// The last one with which text went to the client; 0: none yet.
    pub seen: u32,
}

#[derive(Debug, Clone, Copy)]
struct Track {
    id: RequestId,
    /// `sent` when the lane was looked at last.
    sent: u32,
    /// Invisible rounds in a row.
    blind: u32,
}

/// What the rule did for one prompt.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TextCounts {
    /// Decisions.
    pub looks: u32,
    /// Rounds that went before a piece.
    pub extra: u32,
    /// Lanes whose tokens the server had not handled in time. They count as visible.
    pub late: u32,
    /// The time that the worker waited for the server.
    pub waited: Duration,
}

#[derive(Debug, Default)]
pub(crate) struct TextFirst {
    lanes: Vec<Option<Track>>,
    /// Rounds that went before the piece that is due.
    held: u32,
    counts: TextCounts,
}

impl TextFirst {
    /// A prompt opens: what the lanes have shown before does not count for its first piece, and nothing is left of a prompt
    /// that was cancelled. A lane that has shown nothing for long stays known as such.
    pub fn open(&mut self, now: &[LaneText]) {
        self.held = 0;
        self.counts = TextCounts::default();
        self.drop_ended(now);
        for l in now {
            let t = self.track(l);
            if l.seen > t.sent {
                t.blind = 0;
            }
            t.sent = l.sent;
        }
    }

    /// Reads the lanes (`read`) until the server has handled all that they were given, or until `limit`. A client that
    /// leaves meanwhile is no longer among the lanes that `read` gives.
    pub fn look(&mut self, limit: Duration, read: impl Fn() -> Vec<LaneText>) -> Vec<LaneText> {
        let start = Instant::now();
        loop {
            let now = read();
            let waited = start.elapsed();
            if waited >= limit || now.iter().all(|l| l.handled >= l.sent) {
                self.counts.waited += waited;
                return now;
            }
            std::thread::sleep(Duration::from_micros(50));
        }
    }

    /// After a finished round: whether the next piece may run. `now` has the lanes that decode and stream.
    ///
    /// A lane without a new token does not ask: its start is not applied yet, or it waits for a grammar's mask, and another
    /// round would not help it.
    pub fn piece_may_run(&mut self, now: &[LaneText]) -> bool {
        self.drop_ended(now);
        self.counts.looks += 1;
        let (mut asks, mut late_lanes) = (false, 0);
        for l in now {
            let t = self.track(l);
            if l.sent == t.sent {
                continue;
            }
            let late = l.handled < l.sent;
            late_lanes += u32::from(late);
            t.blind = if late || l.seen > t.sent { 0 } else { t.blind + 1 };
            t.sent = l.sent;
            asks |= (1..=MOST_EXTRA).contains(&t.blind);
        }
        self.counts.late += late_lanes;
        if asks && self.held < MOST_EXTRA {
            self.held += 1;
            self.counts.extra += 1;
            return false;
        }
        self.held = 0;
        true
    }

    /// The counts since the prompt opened.
    pub fn counts(&self) -> TextCounts {
        self.counts
    }

    /// A lane that has ended, or that another request has, starts anew.
    fn drop_ended(&mut self, now: &[LaneText]) {
        for (lane, t) in self.lanes.iter_mut().enumerate() {
            if t.is_some_and(|t| !now.iter().any(|l| l.lane == lane && l.id == t.id)) {
                *t = None;
            }
        }
    }

    fn track(&mut self, l: &LaneText) -> &mut Track {
        if self.lanes.len() <= l.lane {
            self.lanes.resize(l.lane + 1, None);
        }
        self.lanes[l.lane].get_or_insert(Track { id: l.id, sent: 0, blind: 0 })
    }
}

/// Whether the worker queues a granted piece now, before the next round. Without the rule, or without a session that decodes
/// (`writers`), it never does: the piece then follows in the loop's next pass, as on the other models.
///
/// `ended`: no round is queued, so the text of the last one is known.
pub(crate) fn piece_first(rule: bool, grant: bool, ended: bool, writers: bool) -> bool {
    rule && grant && ended && writers
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lanes that get three tokens in each round. `rounds`: for each round, for each lane, whether its client got text.
    fn run(rounds: &[&[bool]]) -> (Vec<bool>, u32) {
        let mut rule = TextFirst::default();
        let mut seen = [0u32; 8];
        let mut said = Vec::new();
        for (i, r) in rounds.iter().enumerate() {
            let sent = 3 * (i as u32 + 1);
            let now: Vec<LaneText> = r
                .iter()
                .enumerate()
                .map(|(lane, &visible)| {
                    if visible {
                        seen[lane] = sent - 1; // the round's last token shows nothing
                    }
                    LaneText { lane, id: 10 + lane as u64, sent, handled: sent, seen: seen[lane] }
                })
                .collect();
            said.push(rule.piece_may_run(&now));
        }
        assert_eq!((rule.counts().looks, rule.counts().late), (rounds.len() as u32, 0));
        (said, rule.counts().extra)
    }

    const Y: bool = true;
    const N: bool = false;

    #[test]
    fn visible_rounds_change_nothing() {
        assert_eq!(run(&[&[Y, Y], &[Y, Y], &[Y, Y]]), (vec![Y, Y, Y], 0));
        assert_eq!(run(&[&[], &[]]).0, [Y, Y], "nobody reads");
    }

    #[test]
    fn an_invisible_round_puts_another_one_before_the_piece() {
        assert_eq!(run(&[&[Y, Y], &[Y, N], &[Y, Y], &[Y, Y]]), (vec![Y, N, Y, Y], 1));
        assert_eq!(run(&[&[Y], &[N], &[N], &[Y]]).0, [Y, N, N, Y]);
    }

    #[test]
    fn a_lane_that_shows_nothing_for_long_asks_twice_and_then_not_again() {
        let mut rounds: Vec<&[bool]> = vec![&[N]; 100];
        assert_eq!(run(&rounds).1, 2, "100 invisible rounds cost two");
        rounds.push(&[Y]);
        rounds.push(&[N]);
        let (said, extra) = run(&rounds);
        assert_eq!(said[..4], [N, N, Y, Y]);
        assert!(said[2..101].iter().all(|&x| x));
        assert!(!said[101], "after text it asks again");
        assert_eq!(extra, 3);
    }

    #[test]
    fn lanes_that_ask_in_turn_cannot_hold_a_piece_for_more_than_two_rounds() {
        let (said, _) = run(&[&[N, Y, Y], &[Y, N, Y], &[Y, Y, N], &[N, Y, Y]]);
        assert_eq!(said, [N, N, Y, N]);
    }

    #[test]
    fn a_lane_without_a_new_token_does_not_ask() {
        let mut rule = TextFirst::default();
        let l = LaneText { lane: 2, id: 7, sent: 0, handled: 0, seen: 0 };
        assert!(rule.piece_may_run(&[l]), "its start is not applied yet");
        assert!(!rule.piece_may_run(&[LaneText { sent: 1, handled: 1, ..l }]));
        assert!(rule.piece_may_run(&[LaneText { sent: 1, handled: 1, ..l }]), "it sat this round out");
    }

    #[test]
    fn a_late_server_counts_as_visible() {
        let mut rule = TextFirst::default();
        assert!(rule.piece_may_run(&[LaneText { lane: 0, id: 1, sent: 4, handled: 3, seen: 0 }]));
        assert_eq!((rule.counts().extra, rule.counts().late), (0, 1));
        // Text of the tokens before does not count for the next round.
        assert!(!rule.piece_may_run(&[LaneText { lane: 0, id: 1, sent: 6, handled: 6, seen: 4 }]));
    }

    #[test]
    fn another_request_in_the_lane_starts_anew() {
        let mut rule = TextFirst::default();
        let blind = |id, sent| LaneText { lane: 0, id, sent, handled: sent, seen: 0 };
        assert_eq!([1, 2, 3].map(|n| rule.piece_may_run(&[blind(1, n)])), [N, N, Y]);
        assert!(!rule.piece_may_run(&[blind(2, 5)]), "the new request has not asked yet");
        assert!(rule.piece_may_run(&[]), "it has ended");
    }

    #[test]
    fn a_new_prompt_starts_without_the_last_ones_rounds_and_counts() {
        let mut rule = TextFirst::default();
        let blind = |lane, sent| LaneText { lane, id: lane as u64, sent, handled: sent, seen: 0 };
        assert_eq!([rule.piece_may_run(&[blind(0, 1)]), rule.piece_may_run(&[blind(0, 2)])], [N, N]);
        // Lane 0 shows nothing for long, which stays known; lane 1 showed text long ago.
        let other = |sent| LaneText { lane: 1, id: 1, sent, handled: sent, seen: 40 };
        rule.open(&[blind(0, 3), other(50)]);
        assert_eq!(rule.counts(), TextCounts::default());
        assert_eq!([rule.piece_may_run(&[blind(0, 4), other(51)]), rule.piece_may_run(&[blind(0, 5), other(52)])], [N, N], "lane 1 asks, with both rounds again");
        assert!(rule.piece_may_run(&[blind(0, 6), other(53)]));
        let mut rule = TextFirst::default();
        assert_eq!([1, 2, 3].map(|n| rule.piece_may_run(&[blind(0, n)])), [N, N, Y]);
        rule.open(&[blind(0, 3)]);
        assert!(rule.piece_may_run(&[blind(0, 4)]), "it does not ask again for the next prompt");
    }

    #[test]
    fn the_wait_ends_when_the_server_is_done_and_at_the_limit() {
        let lane = |handled| vec![LaneText { lane: 0, id: 1, sent: 3, handled, seen: 0 }];
        let mut rule = TextFirst::default();
        let long = Duration::from_secs(60);
        assert_eq!(rule.look(long, || lane(3)), lane(3));
        assert!(rule.look(long, Vec::new).is_empty(), "nobody to wait for");
        let calls = std::cell::Cell::new(0);
        let later = || {
            calls.set(calls.get() + 1);
            lane(calls.get().min(3))
        };
        assert_eq!((rule.look(long, later), calls.get()), (lane(3), 3));
        let before = rule.counts().waited;
        assert_eq!(rule.look(LOOK_LIMIT, || lane(2)), lane(2), "a server that never comes");
        assert!(rule.counts().waited - before >= LOOK_LIMIT);
        assert!(rule.piece_may_run(&lane(2)), "then the piece goes ahead");
    }

    /// The order in which the worker queues pieces (`P`) and rounds (`R`), and where it learns a round's text (`t`): its
    /// loop's calls with their GPU part left out. `shows`: whether each round shows text; None: no session decodes. A test in
    /// worker.rs holds the real calls to this order.
    fn order(on: bool, shows: Option<&[bool]>, pieces: usize) -> String {
        let mut rule = on.then(TextFirst::default);
        let writers = shows.is_some();
        let (mut out, mut grant, mut queued, mut left) = (String::new(), false, false, pieces);
        let (mut sent, mut seen) = (0, 0);
        let mut shows = shows.unwrap_or_default().iter();
        let mut piece = |out: &mut String, grant: &mut bool| {
            if *grant && left > 0 {
                out.push('P');
                *grant = false;
                left -= 1;
            }
            left > 0
        };
        if writers {
            out.push('R'); // queued before the prompt came
            queued = true;
        }
        loop {
            // prefill
            grant |= !writers;
            let more = piece(&mut out, &mut grant);
            // spec_round
            if queued {
                let Some(&visible) = shows.next() else { return out };
                out.push('t');
                queued = false;
                sent += 3;
                if visible {
                    seen = sent;
                }
                grant = rule.as_mut().is_none_or(|r| r.piece_may_run(&[LaneText { lane: 0, id: 1, sent, handled: sent, seen }]));
            }
            if piece_first(rule.is_some(), grant, !queued, writers) {
                piece(&mut out, &mut grant);
            }
            if writers {
                out.push('R');
                queued = true;
            } else if !more {
                return out;
            }
        }
    }

    #[test]
    fn a_prompt_alone_keeps_its_order() {
        assert_eq!(order(false, None, 5), "PPPPP");
        assert_eq!(order(true, None, 5), "PPPPP");
    }

    #[test]
    fn off_is_the_old_order_and_on_waits_for_the_text() {
        // Off: when a round's text is known, the next piece goes behind the round after it.
        assert_eq!(order(false, Some(&[Y, Y, Y]), 9), "RtRPtRPtRP");
        assert_eq!(order(false, Some(&[Y, N, N, Y]), 9), "RtRPtRPtRPtRP", "whatever the rounds show");
        // On: the piece goes behind the round whose text is known.
        assert_eq!(order(true, Some(&[Y, Y, Y]), 9), "RtPRtPRtPR");
        assert_eq!(order(true, Some(&[Y, N, Y]), 9), "RtPRtRtPR");
        assert_eq!(order(true, Some(&[Y, N, N, N, N]), 9), "RtPRtRtRtPRtPR", "at most two more");
    }
}
