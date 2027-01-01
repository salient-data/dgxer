//! Who gives up a snapshot when every slot is protected ([`PrefixCache::evict_protected`](crate::prefix::PrefixCache::evict_protected)): the single rules, and five
//! promises in random orders of requests.

use std::collections::HashMap;

use crate::lane::{LaneParams, Mailbox};
use crate::sched::{Admission, Config, RECENT_KEEP, Retention, Scheduler};

/// `n` tokens that differ from every other seed's.
fn text(seed: u64, n: usize) -> Vec<u32> {
    (0..n as u64)
        .map(|i| {
            let mut z = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(i.wrapping_mul(0xd1b5_4a32_d192_ed03));
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) % 248_000) as u32
        })
        .collect()
}

fn plus(p: &[u32], seed: u64, more: usize) -> Vec<u32> {
    p.iter().copied().chain(text(seed, more)).collect()
}

/// A server's scheduler with 8 lanes, and what each conversation has committed so far.
struct Run {
    s: Scheduler,
    mb: Box<Mailbox>,
    id: u64,
    said: HashMap<String, Vec<u32>>,
}

struct Live {
    a: Admission,
    name: String,
    prompt: Vec<u32>,
    reply: Vec<u32>,
}

impl Run {
    fn with(pages: u32, snapshots: u32) -> Self {
        let mut s = Scheduler::with_lanes(Config { pages, pages_per_lane: 4097, snapshots }, 8);
        s.retention = Retention::Recent2;
        Run { s, mb: Box::default(), id: 0, said: HashMap::new() }
    }

    fn new() -> Self {
        Self::with(15_625, 16)
    }

    /// Admits a request, and the engine has copied what it restores. None: refused.
    fn admit(&mut self, name: &str, prompt: Vec<u32>, reply: Vec<u32>) -> Option<Live> {
        self.id += 1;
        let a = self.s.admit_reserving(self.id, &prompt, reply.len()).ok()?;
        a.restore_from.into_iter().for_each(|s| self.s.restored(s));
        a.cow.into_iter().for_each(|(page, _)| self.s.cow_done(page));
        self.s.start(&mut self.mb, a.lane, LaneParams::default());
        Some(Live { a, name: name.into(), prompt, reply })
    }

    fn cancel(&mut self, l: Live) {
        self.s.cancel(&mut self.mb, l.a.lane);
        self.s.on_applied(self.mb.posted);
    }

    /// The turn ends as in the server's `cache_turn`: the last token of the reply was never fed.
    fn end(&mut self, l: Live) {
        let all: Vec<u32> = l.prompt.iter().chain(&l.reply).copied().collect();
        assert!(self.s.grow(l.a.lane, all.len()).is_some());
        let fed = &all[..all.len() - 1];
        match self.s.alloc_turn_snapshot(l.a.lane, fed) {
            Some(snap) => self.s.finish_completion(&mut self.mb, l.a.lane, fed, snap),
            None => self.s.finish(&mut self.mb, l.a.lane),
        }
        self.s.on_applied(self.mb.posted);
        self.said.insert(l.name, fed.to_vec());
    }

    /// A whole turn. Returns the restored tokens.
    fn turn(&mut self, name: &str, prompt: Vec<u32>, reply: usize) -> usize {
        let l = self.admit(name, prompt, text(80_000_000 + self.id, reply)).unwrap();
        let restored = l.a.restored;
        self.end(l);
        restored
    }

    /// `n` ended conversations of one turn.
    fn fill(&mut self, n: u64, prompt: usize) {
        (0..n).for_each(|k| {
            self.turn(&format!("f{k}"), text(100 + k, prompt), 330);
        });
    }

    /// What `prompt` would restore now. The cache is not changed.
    fn restores(&self, prompt: &[u32]) -> usize {
        let (mut c, mut p, mut s) = (self.s.cache.clone(), self.s.pages.clone(), self.s.snaps.clone());
        c.lookup(prompt, &mut p, &mut s).tokens
    }

    /// What the conversation's next prompt would restore, when it sends the reply back.
    fn next_restores(&self, name: &str) -> usize {
        self.said.get(name).map_or(0, |t| self.restores(&plus(t, 9, 30)))
    }

    /// How many of [`fill`](Self::fill)'s conversations still restore their whole turn.
    fn kept(&self, n: u64) -> usize {
        (0..n).map(|k| format!("f{k}")).filter(|f| self.next_restores(f) == self.said[f].len()).count()
    }

    /// Every page and slot returns.
    fn close(mut self) {
        let (pages, slots) = (self.s.pages.capacity(), self.s.snaps.capacity());
        self.s.cache.clear(&mut self.s.pages, &mut self.s.snaps);
        assert_eq!((self.s.pages.free_count(), self.s.snaps.free_count()), (pages, slots));
    }
}

/// Ended conversations hold every slot. A new short chat keeps its end all the same, and its next turn restores it.
#[test]
fn a_new_chat_is_cached_when_every_slot_is_protected() {
    let mut r = Run::new();
    r.fill(16, 400);
    assert_eq!((r.s.snaps.free_count(), r.kept(16)), (0, 16));
    r.turn("new", text(1, 900), 101);
    assert_eq!(r.next_restores("new"), 1000);
    assert_eq!(r.kept(16), 15, "one of the others paid for it");
    r.close();
}

/// The conversation restores its end, which its request still copies when its boundary needs a slot. The end cannot go,
/// so its older snapshot does, and no other conversation pays.
#[test]
fn a_session_with_two_snapshots_pays_with_the_one_that_is_not_being_copied() {
    let mut r = Run::new();
    r.turn("a", text(1, 2140), 101);
    assert_eq!(r.said["a"].len(), 2240, "the end lies on a page");
    r.fill(14, 400);
    let l = r.admit("a", plus(&r.said["a"], 2, 1960), text(3, 50)).unwrap();
    assert_eq!((l.a.restored, l.a.snapshots.len()), (2240, 1));
    assert_eq!(r.kept(14), 14);
    r.cancel(l);
    r.close();
}

/// The only cached snapshot is the one being copied: it stays, though a boundary goes without a slot.
#[test]
fn a_snapshot_being_copied_is_not_dropped_for_nothing() {
    let mut r = Run::with(15_625, 2);
    r.turn("a", text(1, 2140), 101);
    let other = r.admit("other", text(2, 2100), text(3, 50)).unwrap();
    let p = plus(&r.said["a"], 4, 1960);
    let l = r.admit("a", p.clone(), text(5, 50)).unwrap();
    r.cancel(l);
    assert!(r.restores(&p) >= 2048, "restores {}", r.restores(&p));
    r.cancel(other);
    r.close();
}

/// Y begins as X does, for 640 tokens. It is a session of its own and does not take X's snapshots as its own oldest.
#[test]
fn a_session_beside_another_one_is_not_its_owner() {
    let mut r = Run::new();
    let front = text(1, 640);
    r.turn("x", plus(&front, 2, 2360), 101);
    r.fill(14, 400);
    r.turn("y", plus(&front, 3, 2360), 101);
    assert_eq!(r.next_restores("x"), 3100);
    r.close();
}

/// Y's prompt is X's first 640 tokens and 20 of its own, so it leaves X inside a block and holds no full block of its own.
/// Y is a session of its own: the cheapest snapshot of all pays, not X's long boundary.
#[test]
fn a_short_prompt_that_leaves_a_session_inside_a_block_is_not_its_owner() {
    let mut r = Run::new();
    let front = text(1, 640);
    let x = plus(&front, 2, 31_580);
    r.turn("x", x.clone(), 101);
    r.fill(14, 400);
    let edited = plus(&x[..30_900], 5, 200);
    assert_eq!((r.s.snaps.free_count(), r.kept(14), r.restores(&edited), r.next_restores("x")), (0, 14, 30_720, 32_320));
    r.turn("y", plus(&front, 3, 20), 101);
    assert_eq!((r.restores(&edited), r.next_restores("x"), r.next_restores("y")), (30_720, 32_320, 760));
    assert_eq!(r.kept(14), 13, "the cheapest of the others paid");
    r.close();
}

/// A client sends an earlier prompt of its conversation again, for another answer. The prompt leaves nothing: all of it is
/// in the conversation, up to a token inside a block, or up to a block's end. So the conversation pays, and no other.
#[test]
fn an_earlier_prompt_sent_again_is_its_own_sessions() {
    for size in [3000, 2944] {
        let mut r = Run::new();
        let first = text(1, size);
        r.turn("x", first.clone(), 101);
        r.turn("x", plus(&r.said["x"], 2, 700), 101);
        r.fill(14, 400);
        assert_eq!((r.s.snaps.free_count(), r.kept(14)), (0, 14));
        r.turn("x", first, 201);
        assert_eq!(r.kept(14), 14, "a prompt of {size} tokens");
        assert_eq!(r.next_restores("x"), size + 200);
        r.close();
    }
}

/// With `keep_turns` too, a boundary that a running request copies stays when another prompt boundary needs a slot.
#[test]
fn keep_turns_does_not_drop_a_boundary_being_copied() {
    let mut r = Run::with(15_625, 2);
    r.s.keep_turns = true;
    let first = r.admit("a", text(1, 2140), text(2, 50)).unwrap();
    r.s.finish(&mut r.mb, first.a.lane);
    r.s.on_applied(r.mb.posted);
    let p = plus(&first.prompt, 4, 2060);
    assert_eq!(r.restores(&p), 2048);
    let other = r.admit("other", text(3, 2100), text(4, 50)).unwrap();
    let l = r.admit("a", p.clone(), text(5, 50)).unwrap();
    assert_eq!((l.a.restored, l.a.snapshots.len()), (2048, 0));
    r.cancel(l);
    assert_eq!(r.restores(&p), 2048);
    r.cancel(other);
    r.close();
}

/// The session's one cached snapshot is still being copied and its running request took one boundary: that makes two, so
/// the session pays with the boundary, and no other does.
#[test]
fn a_boundary_of_the_running_request_counts_beside_a_snapshot_being_copied() {
    let mut r = Run::new();
    r.turn("a", text(1, 1000), 89);
    assert_eq!(r.said["a"].len(), 1088, "the end lies on a block");
    r.fill(14, 400);
    let (prompt, reply) = (plus(&r.said["a"], 2, 1500), text(3, 101));
    r.id += 1;
    let a = r.s.admit_reserving(r.id, &prompt, reply.len()).unwrap();
    let copied = a.restore_from.unwrap();
    assert_eq!((a.restored, a.snapshots.len(), r.s.snaps.free_count()), (1088, 1, 0));
    r.s.start(&mut r.mb, a.lane, LaneParams::default());
    r.end(Live { a, name: "a".into(), prompt, reply });
    assert_eq!((r.kept(14), r.next_restores("a")), (14, 2688));
    r.s.restored(copied);
    r.close();
}

/// A turn below one block, and a turn that is cached already, ask for no slot.
#[test]
fn a_turn_that_the_cache_would_not_take_drops_nothing() {
    let mut r = Run::new();
    r.fill(16, 400);
    r.turn("tiny", text(5, 20), 10);
    assert_eq!(r.kept(16), 16);
    // The same request again, with the same answer.
    let said = r.said["f3"].clone();
    let l = r.admit("again", said[..400].to_vec(), said[400..].iter().copied().chain([1]).collect()).unwrap();
    r.end(l);
    assert_eq!(r.kept(16), 16);
    r.close();
}

/// A (100 tokens) goes first and raises the level to 100. B (110) came before that and C (80) after it, so B is the
/// cheaper one now.
#[test]
fn an_old_snapshot_gets_cheaper_than_a_new_one() {
    let mut r = Run::new();
    r.fill(14, 1700);
    r.turn("a", text(6, 70), 31);
    r.turn("b", text(7, 80), 31);
    r.turn("c", text(8, 70), 11);
    r.turn("d", text(10, 170), 31);
    let has = |n: &str| r.next_restores(n) > 0;
    assert_eq!((has("a"), has("b"), has("c"), has("d")), (false, false, true, true));
    r.close();
}

/// Of two ends of one text the older one saves 100 tokens only. It goes before another conversation's one end.
#[test]
fn the_price_counts_the_ends_before_a_snapshot() {
    let mut r = Run::new();
    r.turn("a", text(11, 1700), 101);
    r.turn("a", plus(&r.said["a"], 12, 50), 51);
    r.fill(14, 700);
    r.turn("n", text(13, 900), 101);
    assert_eq!(r.kept(14), 14);
    let whole = r.said["a"].len();
    assert!(r.next_restores("a") + 101 >= whole, "restores {} of {whole}", r.next_restores("a"));
    r.close();
}

/// A's boundary at 2,048 entered at level 0. Short chats raise the level past its price, so it goes, whatever only
/// passed it in between. A restore of the boundary itself keeps it.
#[test]
fn only_a_restore_renews_a_level() {
    for (what, between) in ["nothing", "a miss", "a restore of the end behind it", "a refused prompt", "a restore"].iter().zip(0..) {
        let mut r = Run::with(1000, 16);
        r.turn("a", text(1, 2100), 1501);
        r.fill(16, 1000);
        let a = r.said["a"].clone();
        let (p, want) = match between {
            1 => (a[..2048].to_vec(), Some(0)),
            2 => (plus(&a, 2, 20), Some(3600)),
            3 => (plus(&a[..2100], 2, 66_000), None),
            4 => (plus(&a[..2100], 2, 20), Some(2048)),
            _ => (Vec::new(), None),
        };
        if between > 0 {
            let l = r.admit("m", p, text(3, 50));
            assert_eq!(l.as_ref().map(|l| l.a.restored), want, "{what}");
            l.into_iter().for_each(|l| r.cancel(l));
        }
        for k in 0..22 {
            r.turn(&format!("g{k}"), text(300 + k, 1000), 330);
        }
        let got = r.restores(&plus(&a[..2100], 9, 30));
        assert_eq!(got, if between == 4 { 2048 } else { 0 }, "after {what}");
        r.close();
    }
}

/// The level belongs to the snapshots that are cached: an empty cache starts again at 0.
#[test]
fn an_empty_cache_has_level_0() {
    let mut r = Run::new();
    r.fill(20, 1000);
    assert!(r.s.cache.level() > 0);
    r.s.cache.clear(&mut r.s.pages, &mut r.s.snaps);
    assert_eq!(r.s.cache.level(), 0);
    r.close();
}

/// When a request whose prompt is still being read holds the other slots, only a common beginning is left. A finished turn
/// does not take it; a prompt's deepest boundary does, as the last resort.
#[test]
fn the_last_resort_is_for_a_deepest_boundary_only() {
    let mut r = Run::new();
    let front = text(1, 2100);
    for k in 0..3 {
        let l = r.admit("p", plus(&front, 10 + k, 200), text(70, 50)).unwrap();
        r.s.finish(&mut r.mb, l.a.lane);
        r.s.on_applied(r.mb.posted);
    }
    let long = r.s.admit_reserving(77, &text(2, 31_000), 50).unwrap(); // not started: its prefill has yet to fill the slots
    assert_eq!((long.snapshots.len(), r.s.snaps.free_count()), (15, 0));
    let probe = plus(&front, 20, 200);
    r.turn("chat", text(4, 900), 101);
    assert_eq!((r.next_restores("chat"), r.restores(&probe)), (0, 2048));
    let q = r.admit("q", text(5, 3000), text(6, 50)).unwrap();
    assert_eq!((q.a.snapshots.len(), r.restores(&probe)), (1, 0));
    r.cancel(q);
    r.s.cancel(&mut r.mb, long.lane);
    r.s.on_applied(r.mb.posted);
    r.close();
}

/// Once a long prompt is read, its interior boundaries are the first to go: for a finished turn, and for the deepest
/// boundary of another prompt. Its own deepest one and the common beginning stay.
#[test]
fn a_running_request_gives_up_its_interior_boundaries() {
    let mut r = Run::new();
    let front = text(1, 2100);
    for k in 0..3 {
        let l = r.admit("p", plus(&front, 10 + k, 200), text(70, 50)).unwrap();
        r.s.finish(&mut r.mb, l.a.lane);
        r.s.on_applied(r.mb.posted);
    }
    let long = r.admit("long", text(2, 31_000), text(3, 50)).unwrap();
    assert_eq!((long.a.snapshots.len(), r.s.snaps.free_count()), (15, 0));
    let probe = plus(&front, 20, 200);
    r.turn("chat", text(4, 900), 101);
    assert_eq!((r.next_restores("chat"), r.restores(&probe)), (1000, 2048));
    // Six more prompts with one boundary each run beside it: every one gets a slot, and the long one keeps its last.
    let others: Vec<Live> = (0..6).map(|k| r.admit("q", text(20 + k, 3000), text(6, 50)).unwrap()).collect();
    assert!(others.iter().all(|q| q.a.snapshots.len() == 1));
    assert_eq!((r.next_restores("chat"), r.restores(&probe)), (1000, 2048));
    let next = plus(&long.prompt, 30, 40);
    r.end(long);
    assert_eq!(r.restores(&next), 30_720, "the last boundary of 31,000 tokens");
    others.into_iter().for_each(|q| r.cancel(q));
    r.close();
}

/// Three new sessions of one client start one after another, each while the earlier ones answer, and 13 ended conversations
/// protect their snapshots. The last boundary of their common beginning stays, so a fourth session restores there. The
/// ended conversations pay for it, one slot more.
#[test]
fn a_common_beginning_stays_while_ended_conversations_can_pay() {
    let mut r = Run::new();
    r.fill(13, 400);
    assert_eq!(r.s.snaps.free_count(), 3);
    let front = text(1, 5189);
    let three: Vec<Live> = (0..3).map(|k| r.admit(&format!("s{k}"), plus(&front, 10 + k, 1811), text(70 + k, 101)).unwrap()).collect();
    assert_eq!(three.iter().map(|l| l.a.snapshots.len()).collect::<Vec<_>>(), [3, 1, 1], "the first one took every free slot");
    three.into_iter().for_each(|l| r.end(l));
    assert_eq!(r.restores(&plus(&front, 20, 1811)), 4096, "the last boundary of 5,189 common tokens");
    assert_eq!((0..3).map(|k| r.next_restores(&format!("s{k}"))).collect::<Vec<_>>(), [6144, 7100, 7100]);
    assert_eq!(r.kept(13), 10);
    r.close();
}

/// A session has ended, and five more with its beginning run beside each other. The cache takes the first of them for an
/// edit of the ended one, but two running prompts that leave a cached one at the same block are new sessions. So none of
/// them gives up the last boundary of the common beginning as its own oldest snapshot.
#[test]
fn new_sessions_beside_each_other_keep_the_beginning_of_an_ended_one() {
    let mut r = Run::new();
    r.fill(10, 400);
    let front = text(1, 5189);
    r.turn("first", plus(&front, 10, 1811), 101);
    let five: Vec<Live> = (0..5).map(|k| r.admit(&format!("s{k}"), plus(&front, 20 + k, 1811), text(70 + k, 101)).unwrap()).collect();
    assert!(five.iter().all(|l| l.a.restored == 4096));
    five.into_iter().for_each(|l| r.end(l));
    assert_eq!(r.restores(&plus(&front, 30, 1811)), 4096, "a further session");
    r.close();
}

/// A conversation of one boundary and one end, with 14 others that protect the other slots, and the beginning of its
/// edited prompts: they leave the first one behind 4,500 tokens.
fn one_to_edit() -> (Run, Vec<u32>) {
    let mut r = Run::new();
    r.fill(14, 400);
    let prompt = text(1, 5000);
    r.turn("chat", prompt.clone(), 101);
    assert_eq!((r.restores(&plus(&prompt[..4500], 2, 2500)), r.next_restores("chat"), r.s.snaps.free_count()), (4096, 5100, 0));
    (r, prompt[..4500].to_vec())
}

/// The user edits the prompt: one running prompt leaves the cached one. It pays with its own oldest snapshot, and no other
/// conversation loses one. This is a guard: it holds with and without the rule for new sessions beside each other
/// ([`PrefixCache::ends_shared_with`](crate::prefix::PrefixCache::ends_shared_with)), and does not show that rule.
#[test]
fn an_edited_prompt_pays_with_its_own_oldest_snapshot() {
    let (mut r, front) = one_to_edit();
    assert_eq!(r.turn("chat", plus(&front, 2, 2500), 101), 4096);
    assert_eq!((r.restores(&plus(&front, 3, 2500)), r.next_restores("chat"), r.kept(14)), (0, 7100, 14));
    r.close();
}

/// Two edits of one prompt that leave it at the same block and run at the same time look like two new sessions, so the
/// boundary before them stays. They want five snapshots then: that boundary, and for each edit the last boundary of its
/// prompt and its end. The conversation has two, the boundary and the end that the edits leave behind. So three come from
/// others, all of one price, and the least recently used go first:
/// 1. The first edit's boundary takes the place of the end left behind. Nobody else pays.
/// 2. The second edit's boundary: every snapshot is protected now, `f0` pays.
/// 3. The first edit's end: `f1` pays. A single edit would pay here with the boundary before it, its own oldest.
/// 4. The second edit's end: `f2` pays. The first one is cached now, so the second has no older snapshot of its own.
#[test]
fn two_running_edits_at_one_place_count_as_new_sessions() {
    let (mut r, front) = one_to_edit();
    let lost = |r: &Run| (0..14).map(|k| format!("f{k}")).filter(|f| r.next_restores(f) < r.said[f].len()).collect::<Vec<_>>();
    let one = r.admit("edit1", plus(&front, 2, 2500), text(70, 101)).unwrap();
    assert_eq!((lost(&r), r.next_restores("chat")), (vec![], 4096));
    let two = r.admit("edit2", plus(&front, 3, 2500), text(71, 101)).unwrap();
    assert_eq!(lost(&r), ["f0"]);
    r.end(one);
    assert_eq!((lost(&r), r.restores(&plus(&front, 4, 2500))), (vec!["f0".to_string(), "f1".into()], 4096));
    r.end(two);
    assert_eq!(lost(&r), ["f0", "f1", "f2"]);
    assert_eq!((r.restores(&plus(&front, 4, 2500)), r.next_restores("edit1"), r.next_restores("edit2")), (4096, 7100, 7100));
    r.close();
}

/// Draws: a linear congruential generator, its upper half.
fn draws(seed: u64) -> impl FnMut(usize) -> usize {
    let mut z = seed;
    move |m| {
        z = z.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
        ((z >> 33) as usize) % m
    }
}

/// Fourteen conversations in random orders, half of them with a common beginning of 5,189 tokens:
/// 1. a request takes a protected snapshot of another session only when no unprotected one can go;
/// 2. a session that had a snapshot still has one after its own turn;
/// 3. a prompt's deepest boundary gets a slot whenever a snapshot can go at all;
/// 4. the snapshot of the common beginning stays.
#[test]
fn four_promises_hold_in_random_orders() {
    let (mut paid, mut paid_prompt, mut turns, mut deepest, mut common) = (0, 0, 0, 0, 0);
    for seed in 1..=4u64 {
        let (mut draw, mut r) = (draws(seed), Run::new());
        let front = text(1, 5189);
        let probe = plus(&front, 3, 9);
        let (mut live, mut had): (Vec<Live>, bool) = (Vec::new(), false);
        for step in 0..400 {
            if live.len() == 8 || (!live.is_empty() && draw(2) == 0) {
                let l = live.remove(draw(live.len()));
                let (name, open, was) = (l.name.clone(), r.s.cache.open_holders(RECENT_KEEP, &r.s.snaps), r.s.cache.paid_by_others());
                let own = r.next_restores(&name);
                r.end(l);
                if r.s.cache.paid_by_others() > was {
                    paid += 1;
                    assert_eq!(open, 0, "promise 1, seed {seed}, step {step}: a turn");
                }
                turns += 1;
                assert!(own < 2048 || r.next_restores(&name) > 0, "promise 2, seed {seed}, step {step}: had {own}");
            } else {
                let free: Vec<usize> = (0..14).filter(|k| !live.iter().any(|l| l.name == format!("s{k}"))).collect();
                let k = free[draw(free.len())];
                let name = format!("s{k}");
                let first = if k.is_multiple_of(2) { front.clone() } else { Vec::new() };
                let known = r.said.get(&name).cloned().filter(|c| c.len() < 60_000 && draw(12) > 0).unwrap_or(first);
                let p = plus(&known, 1000 * seed + step, [40, 700, 2100, 9000][draw(4)] + draw(300));
                // On a copy, with what this prompt restores in use: is there a slot, or a snapshot that can go?
                let mut c = r.s.clone();
                let restored = c.cache.lookup(&p, &mut c.pages, &mut c.snaps).tokens;
                let (open, was) = (c.cache.open_holders(RECENT_KEEP, &c.snaps), r.s.cache.paid_by_others());
                let slot = c.snaps.free_count() > 0 || c.cache.evict_snapshot(&mut c.pages, &mut c.snaps);
                let l = r.admit(&name, p, text(2000 * seed + step, 60 + draw(400))).unwrap();
                if r.s.cache.paid_by_others() > was {
                    paid_prompt += 1;
                    assert_eq!(open, 0, "promise 1, seed {seed}, step {step}: a prompt");
                }
                let last = (l.prompt.len() - 1) / 2048 * 2048;
                if last > restored && restored.is_multiple_of(64) && slot {
                    deepest += 1;
                    assert!(l.a.snapshots.iter().any(|s| s.0 == last), "promise 3, seed {seed}, step {step}: {last} of {}", l.prompt.len());
                }
                live.push(l);
            }
            let now = r.restores(&probe);
            assert!(!had || now >= 4096, "promise 4, seed {seed}, step {step}: the common beginning restores {now}");
            had = now >= 4096 && r.s.cache.shared_front() >= 4096;
            common += usize::from(had);
        }
        live.into_iter().for_each(|l| r.cancel(l));
        r.close();
    }
    println!("cases seen: {paid} turns and {paid_prompt} prompts that others paid for, {turns} turns, {deepest} deepest boundaries, {common} steps with a common beginning");
    assert!(paid > 300 && paid_prompt > 200 && turns > 700 && deepest > 250 && common > 1000, "{paid} {paid_prompt} {turns} {deepest} {common}");
}

/// 5. Eight sessions with two snapshots each fill the 16 slots. In any order, none takes from another.
#[test]
fn eight_sessions_with_two_snapshots_take_nothing_from_each_other() {
    for seed in 1..=12u64 {
        let (mut draw, mut r) = (draws(seed), Run::new());
        for k in 0..8u64 {
            r.turn(&format!("s{k}"), text(100 * seed + k, 2100), 100);
        }
        assert_eq!((r.s.snaps.free_count(), r.s.cache.paid_by_others()), (0, 0));
        let mut live: Vec<Live> = Vec::new();
        for step in 0..200 {
            if live.len() == 8 || (!live.is_empty() && draw(2) == 0) {
                let l = live.remove(draw(live.len()));
                r.end(l);
            } else {
                let free: Vec<String> = (0..8).map(|k| format!("s{k}")).filter(|k| !live.iter().any(|l| &l.name == k)).collect();
                let name = &free[draw(free.len())];
                let p = plus(&r.said[name], 7000 * seed + step, [40, 700, 2100][draw(3)] + draw(200));
                live.push(r.admit(name, p, text(step, 60 + draw(400))).unwrap());
            }
            assert_eq!(r.s.cache.paid_by_others(), 0, "seed {seed}, step {step}");
        }
        live.into_iter().for_each(|l| r.cancel(l));
        r.close();
    }
}
