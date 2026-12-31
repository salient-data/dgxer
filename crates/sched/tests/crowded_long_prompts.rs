//! Several long prompts that arrive together, more than one of them with more snapshot boundaries than the pool has slots.
//! Each session sends a first turn and later a second one, which repeats the first prompt, leaves out what the model
//! thought, and goes on. So the finished turn itself does not match, and only a snapshot at a boundary of the prompt lets
//! the second turn begin where the first one's prompt ended. Without one the server reads the whole prompt again.
//!
//! The order is the worker's: one prompt is read at a time, a session that has been read answers while the next one is
//! read, and a finished turn asks for a slot with `alloc_turn_snapshot`.
use dgx_sched::sched::Retention;
use dgx_sched::{Config, LaneParams, Mailbox, Scheduler};

/// Tokens between two snapshots.
const EVERY: usize = 2048;
const THOUGHT: usize = 12;
const ANSWER: usize = 700;

fn tokens(seed: u32, n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| (i.wrapping_mul(2654435761) ^ seed.wrapping_mul(40503)) % 50_000).collect()
}

struct Shape {
    sessions: usize,
    prompt: usize,
    kv_tokens: usize,
    snapshots: u32,
    max_ctx: usize,
    /// Prompts that are read while the first session still answers.
    overlap: usize,
    /// The second prompt leaves out what the model thought, so it does not go on from the finished turn itself.
    thinks: bool,
}

/// Take 9D of Muse Glimmer: 8 sessions of about 261,000 tokens in a pool of 2,129,920, 16 slots.
const NINE_D: Shape = Shape { sessions: 8, prompt: 260_980, kv_tokens: 2_129_920, snapshots: 16, max_ctx: 262_144, overlap: 4, thinks: true };

struct Lab {
    s: Scheduler,
    mb: Box<Mailbox>,
    id: u64,
}

impl Lab {
    fn new(c: &Shape) -> Self {
        let ppl = c.max_ctx.div_ceil(64) + 1;
        let mut s = Scheduler::with_lanes(Config { pages: c.kv_tokens.div_ceil(64).max(ppl) as u32, pages_per_lane: ppl as u32, snapshots: c.snapshots }, 8);
        s.retention = Retention::Recent2;
        Self { s, mb: Box::default(), id: 0 }
    }

    /// (lane, restored, boundaries that its prefill fills), or None while the pool has no room.
    fn admit(&mut self, prompt: &[u32], most: usize) -> Option<(usize, usize, Vec<usize>)> {
        self.id += 1;
        let a = self.s.admit_reserving(self.id, prompt, most).ok()?;
        if let Some(snap) = a.restore_from {
            self.s.restored(snap);
        }
        if let Some((src, _)) = a.cow {
            self.s.cow_done(src);
        }
        self.s.start(&mut self.mb, a.lane, LaneParams::default());
        Some((a.lane, a.restored, a.snapshots.iter().map(|x| x.0).collect()))
    }

    fn finish(&mut self, lane: usize, prompt: &[u32], answer: &[u32]) {
        self.s.grow(lane, prompt.len() + answer.len()).expect("pages");
        let committed: Vec<u32> = prompt.iter().chain(&answer[..answer.len() - 1]).copied().collect();
        match self.s.alloc_turn_snapshot(lane, &committed) {
            Some(snap) => self.s.finish_completion(&mut self.mb, lane, &committed, snap),
            None => self.s.finish(&mut self.mb, lane),
        }
        self.s.on_applied(self.mb.posted);
    }
}

/// What each second turn could restore right behind the first turns, and what it restored when it was admitted, all of
/// them one behind the other. `slots`: the boundaries that each first turn's prefill was given.
struct Seen {
    slots: Vec<Vec<usize>>,
    behind_first: Vec<usize>,
    second: Vec<usize>,
    waited: usize,
}

fn drive(c: &Shape) -> Seen {
    let mut lab = Lab::new(c);
    let prompts: Vec<Vec<u32>> = (0..c.sessions as u32).map(|i| tokens(100 + i, c.prompt + i as usize)).collect();
    let answer = |i: usize| [tokens(500 + i as u32, THOUGHT), tokens(600 + i as u32, 4)].concat();
    let (mut lanes, mut slots, mut done) = (Vec::new(), Vec::new(), 0);
    for (i, p) in prompts.iter().enumerate() {
        // The first session ends while the prompt behind the `overlap` next ones waits, and then one more for each prompt.
        while i > c.overlap && done + c.overlap < i {
            lab.finish(lanes[done], &prompts[done], &answer(done));
            done += 1;
        }
        let (lane, restored, given) = lab.admit(p, 64).expect("room for every first turn");
        assert_eq!(restored, 0);
        lanes.push(lane);
        slots.push(given);
    }
    for i in done..c.sessions {
        lab.finish(lanes[i], &prompts[i], &answer(i));
    }
    let next: Vec<Vec<u32>> = prompts.iter().enumerate().map(|(i, p)| {
        let thought = if c.thinks { Vec::new() } else { tokens(500 + i as u32, THOUGHT) };
        [&p[..], &thought, &tokens(600 + i as u32, 4), &tokens(700 + i as u32, 60)].concat()
    }).collect();
    let behind_first = next.iter().map(|p| Lab { s: lab.s.clone(), mb: Box::default(), id: 99 }.admit(p, ANSWER).map_or(0, |a| a.1)).collect();
    let (mut second, mut waited, mut running) = (Vec::new(), 0, Vec::new());
    for p in &next {
        let got = loop {
            if let Some(got) = lab.admit(p, ANSWER) {
                break got;
            }
            // It waits until the oldest running one ends.
            waited += 1;
            let (lane, i): (usize, usize) = running.remove(0);
            lab.finish(lane, &next[i], &tokens(800 + i as u32, ANSWER));
        };
        running.push((got.0, second.len()));
        second.push(got.1);
    }
    Seen { slots, behind_first, second, waited }
}

/// The last boundary below a prompt's end.
fn deepest(prompt: usize) -> usize {
    (prompt - 1) / EVERY * EVERY
}

#[test]
fn eight_long_sessions_keep_the_end_of_their_prompts() {
    let seen = drive(&NINE_D);
    for (i, s) in seen.slots.iter().enumerate() {
        println!("session {i}: {} slots {:?}; behind the first turns {}, second turn {}", s.len(), s.first().zip(s.last()), seen.behind_first[i], seen.second[i]);
    }
    println!("{} second turns had to wait for pages", seen.waited);
    let want = deepest(NINE_D.prompt);
    assert!(seen.second.iter().all(|&r| r >= want), "second turns that read their prompt again: {:?}, each should restore {want}", seen.second);
}

/// Take 9D's whole order: behind the eight, a ninth and a tenth session of their own, each with both turns.
#[test]
fn two_more_sessions_behind_the_eight_keep_theirs() {
    let mut lab = Lab::new(&NINE_D);
    let prompts: Vec<Vec<u32>> = (0..8).map(|i| tokens(100 + i, NINE_D.prompt)).collect();
    let lanes: Vec<usize> = prompts.iter().map(|p| lab.admit(p, 64).expect("room").0).collect();
    lanes.iter().zip(&prompts).for_each(|(&l, p)| lab.finish(l, p, &tokens(6, 16)));
    for i in 8..10 {
        let p = tokens(100 + i, NINE_D.prompt);
        let a = lab.admit(&p, 64).expect("room");
        lab.finish(a.0, &p, &tokens(6, 16));
        let a = lab.admit(&[&p[..], &tokens(7, 64)].concat(), ANSWER).expect("room");
        assert_eq!(a.1, deepest(NINE_D.prompt), "session {i}");
        lab.finish(a.0, &p, &tokens(8, 16));
    }
}

/// Sessions with one beginning, all admitted before the first one ends, then a new one. Returns what the second turns and
/// the new session restore.
fn one_beginning(sessions: u32, front: usize, prompt: usize) -> (Vec<usize>, usize) {
    let mut lab = Lab::new(&NINE_D);
    let begin = tokens(1, front);
    let of = |i: u32| [&begin[..], &[60_000 + i], &tokens(100 + i, prompt - front)].concat();
    let prompts: Vec<Vec<u32>> = (0..sessions).map(of).collect();
    let lanes: Vec<usize> = prompts.iter().map(|p| lab.admit(p, 64).expect("room").0).collect();
    lanes.iter().zip(&prompts).for_each(|(&l, p)| lab.finish(l, p, &tokens(6, 16)));
    let restores = |p: &[u32]| Lab { s: lab.s.clone(), mb: Box::default(), id: 99 }.admit(p, 64).expect("room").1;
    (prompts.iter().map(|p| restores(&[&p[..], &tokens(7, 64)].concat())).collect(), restores(&of(50)))
}

/// Every session keeps the end of its own prompt, and a new one restores at the end of the shared text or one boundary
/// before it, where the first prompt held that. Version 1.12.2 is better in none of these shapes.
#[test]
fn a_new_session_still_finds_the_beginning_that_all_share() {
    let mut lost = Vec::new();
    for sessions in [2, 3, 4, 6, 8] {
        for front in [2_100, 5_000, 10_000, 20_000, 30_000, 100_000] {
            for own in [500, 3_000, 12_000, 20_000, 60_000, 150_000] {
                let prompt = front + own;
                let (second, new) = one_beginning(sessions, front, prompt);
                println!("SHAPE {sessions} {front} {own} {} {new}", second.iter().filter(|&&r| r >= deepest(prompt)).count());
                // The first prompt gets the 16 deepest boundaries, so with 60,000 tokens of its own none near the shared end.
                let had = own <= 20_000;
                if second.iter().any(|&r| r < deepest(prompt)) || had && new + EVERY < front / EVERY * EVERY {
                    lost.push(format!("{sessions} sessions, {front} shared + {own}: second turns {second:?}, a new session {new}"));
                }
            }
        }
    }
    println!("{} of 180 shapes lost something\n{}", lost.len(), lost.join("\n"));
    assert!(lost.is_empty());
}

/// The scheduler alone, which the worker does not do: it reads a prompt that is longer than a pass alone. Neither prompt
/// has been started, so neither gives up a slot, and the second one gets none.
#[test]
fn two_prompts_that_are_both_being_read_do_not_take_each_others_slots() {
    let mut s = Scheduler::with_lanes(Config { pages: 33_281, pages_per_lane: 4097, snapshots: 16 }, 8);
    s.retention = Retention::Recent2;
    let slots = [1, 2].map(|i| s.admit_reserving(i, &tokens(i as u32, 100_000), 64).expect("room").snapshots.len());
    assert_eq!(slots, [16, 0]);
}

/// What the worker does admit together: prompts that fit into one pass, 16,384 rows on Qwen and 2,048 on Muse Glimmer.
/// Each gets its last boundary, also beside running long prompts.
#[test]
fn prompts_of_one_pass_all_get_their_last_boundary() {
    for (long, together, each) in [(0, 8, 2_047), (1, 7, 2_300), (4, 4, 4_095), (6, 2, 8_191), (7, 1, 16_383)] {
        let mut lab = Lab::new(&NINE_D);
        for i in 0..long {
            assert!(!lab.admit(&tokens(100 + i, 100_000), 64).expect("room").2.is_empty());
        }
        for i in 0..together {
            let given = lab.s.admit_reserving(50 + i, &tokens(200 + i as u32, each + 1), 64).expect("room").snapshots;
            assert_eq!(given.last().map_or(0, |x| x.0), deepest(each + 1), "{long} long ones, prompt {i} of {together}");
        }
    }
}

/// A reading: from how many sessions and tokens on second turns are read again.
#[test]
#[ignore = "a table, not a check"]
fn table() {
    for (what, c) in [("as 9D", NINE_D), ("without thoughts", Shape { thinks: false, ..NINE_D }), ("four times the pool", Shape { kv_tokens: 4 * NINE_D.kv_tokens, ..NINE_D }), ("64 slots", Shape { snapshots: 64, ..NINE_D }), ("130 slots", Shape { snapshots: 130, ..NINE_D })] {
        let s = drive(&c);
        println!("{what}: slots {:?}; behind the first turns {:?}; second turns {:?}", s.slots.iter().map(Vec::len).collect::<Vec<_>>(), s.behind_first, s.second);
    }
    for overlap in [0, 1, 4, 8] {
        for prompt in [4_000, 8_000, 16_000, 24_000, 32_000, 40_000, 64_000, 128_000, 260_000] {
            let row: Vec<String> = [2, 3, 4, 6, 8]
                .map(|sessions| {
                    let s = drive(&Shape { sessions, prompt, overlap, ..NINE_D });
                    let kept = |v: &[usize]| v.iter().filter(|&&r| r >= deepest(prompt)).count();
                    format!("{}/{sessions} then {}/{sessions}", kept(&s.behind_first), kept(&s.second))
                })
                .into();
            println!("overlap {overlap}, {prompt:>6} tokens: {}", row.join("  |  "));
        }
    }
}
