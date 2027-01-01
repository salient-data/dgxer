//! What sessions restore from the prefix cache, over a grid of prompt lengths, shared beginnings and numbers of sessions,
//! against the values of version 1.12.2. A change of the cache rule must not make a case worse unknown: each case that is
//! worse than there stands in [`WORSE`] with its size. Up to 8 sessions that run together all keep their place.
//!
//! The order is the worker's: one prompt is read at a time, a session that has been read answers while the next one is
//! read, and a finished turn asks for a slot with `alloc_turn_snapshot`. The settings are the recipes': 8 lanes, 16
//! snapshots, a pool of 1,000,000 tokens.
use dgx_sched::sched::Retention;
use dgx_sched::{Config, LaneParams, Mailbox, Scheduler};

/// What version 1.12.2 restores behind other sessions, and the accepted cases that restore less.
#[path = "tables/filled.rs"]
mod filled;

/// Tokens that all prompts of a case begin with; `usize::MAX`: all but the last 100.
const SHARED: [usize; 5] = [0, 2_048, 10_000, 20_000, usize::MAX];
/// Tokens of a prompt, about. A shared beginning that is not shorter is left out.
const PROMPT: [usize; 5] = [5_000, 14_000, 32_000, 40_000, 60_000];
const SESSIONS: [usize; 8] = [2, 3, 4, 5, 6, 7, 8, 9];
const MODES: [Mode; 3] = [
    // All run together, and a client leaves out what the model thought: the next prompt goes on from the last prompt only.
    Mode { name: "together", together: true, echo: false },
    // All run together, and the next prompt goes on from the finished turn.
    Mode { name: "together, whole turns", together: true, echo: true },
    // Each one ends before the next begins.
    Mode { name: "one by one", together: false, echo: false },
];

#[derive(Clone, Copy)]
struct Mode {
    name: &'static str,
    together: bool,
    echo: bool,
}

/// Sessions of other clients that have ended before a case begins. Their snapshots are protected.
#[derive(Clone, Copy)]
struct Start {
    name: &'static str,
    sessions: u32,
    prompt: usize,
    turns: u32,
}

const STARTS: [Start; 2] = [
    // One snapshot each: three slots are free.
    Start { name: "13 short sessions", sessions: 13, prompt: 400, turns: 1 },
    // Two snapshots each and what is left of their older ones: no slot is free, and four can be had.
    Start { name: "6 long sessions", sessions: 6, prompt: 9_000, turns: 2 },
];

/// Text of its own for each seed: two texts never have an equal block.
fn tokens(seed: u32, n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| (i.wrapping_mul(2_654_435_761) ^ seed.wrapping_mul(40_503)) % 50_000).collect()
}

struct Lab {
    s: Scheduler,
    mb: Box<Mailbox>,
    id: u64,
}

impl Lab {
    fn new() -> Self {
        let mut s = Scheduler::with_lanes(Config { pages: 1_000_000 / 64, pages_per_lane: 4097, snapshots: 16 }, 8);
        s.retention = Retention::Recent2;
        Self { s, mb: Box::default(), id: 0 }
    }

    /// `start`'s cache: its sessions have ended, one after the other in each of their turns.
    fn behind(start: Start) -> Self {
        let mut lab = Self::new();
        let mut said: Vec<Vec<u32>> = (0..start.sessions).map(|k| tokens(3000 + k, start.prompt)).collect();
        for turn in 0..start.turns {
            for (k, text) in said.iter_mut().enumerate() {
                if turn > 0 {
                    text.extend(tokens(4000 + 100 * turn + k as u32, 700));
                }
                let answer = tokens(5000 + 100 * turn + k as u32, 100);
                let lane = lab.admit(text).expect("room").0;
                lab.finish(lane, text, &answer);
                text.extend(&answer[..99]);
            }
        }
        lab
    }

    fn copy(&self) -> Self {
        Self { s: self.s.clone(), mb: Box::default(), id: self.id + 100 }
    }

    /// (lane, restored tokens), or None while no lane or no page is free.
    fn admit(&mut self, prompt: &[u32]) -> Option<(usize, usize)> {
        self.id += 1;
        let a = self.s.admit_reserving(self.id, prompt, 100).ok()?;
        if let Some(snap) = a.restore_from {
            self.s.restored(snap);
        }
        if let Some((page, _)) = a.cow {
            self.s.cow_done(page);
        }
        self.s.start(&mut self.mb, a.lane, LaneParams::default());
        Some((a.lane, a.restored))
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

    /// Runs these prompts in their order, and gives what each restored.
    fn run(&mut self, prompts: &[Vec<u32>], answers: &[Vec<u32>], together: bool) -> Vec<usize> {
        let (mut running, mut out): (Vec<(usize, usize)>, Vec<usize>) = Default::default();
        for (i, p) in prompts.iter().enumerate() {
            let got = loop {
                if (together || running.is_empty())
                    && let Some(got) = self.admit(p)
                {
                    break got;
                }
                let (lane, k) = running.remove(0);
                self.finish(lane, &prompts[k], &answers[k]);
            };
            running.push((got.0, i));
            out.push(got.1);
        }
        for (lane, k) in running {
            self.finish(lane, &prompts[k], &answers[k]);
        }
        out
    }
}

/// Tokens that the second turns restore, in thousands of the sum over all sessions, and tokens that a new session with the
/// same beginning restores behind the first turns.
fn case(start: &Lab, shared: usize, prompt: usize, sessions: usize, mode: Mode) -> (usize, usize) {
    let front = tokens(1, shared);
    let first: Vec<Vec<u32>> = (0..sessions as u32).map(|i| [&front[..], &tokens(100 + i, prompt - shared + i as usize)].concat()).collect();
    let answers = |seed: u32| (0..sessions as u32).map(|i| tokens(seed + i, 40)).collect::<Vec<_>>();
    let (said, next_said) = (answers(500), answers(800));
    let mut lab = start.copy();
    lab.run(&first, &said, mode.together);
    let new = lab.copy().admit(&[&front[..], &tokens(77, 3000)].concat()).expect("room").1;
    let next: Vec<Vec<u32>> = (0..sessions).map(|i| [&first[i][..], if mode.echo { &said[i][..] } else { &[] }, &tokens(700 + i as u32, 60)].concat()).collect();
    let second: usize = lab.run(&next, &next_said, mode.together).iter().sum();
    (second.div_ceil(1000), new)
}

/// The rows of the grid: mode, shared tokens, prompt tokens.
fn grid() -> Vec<(Mode, usize, usize)> {
    let mut out = Vec::new();
    for m in MODES {
        for s in SHARED {
            for p in PROMPT {
                let s = if s == usize::MAX { p - 100 } else { s };
                if s < p {
                    out.push((m, s, p));
                }
            }
        }
    }
    out
}

fn row(start: &Lab, m: Mode, shared: usize, prompt: usize) -> Vec<(usize, usize)> {
    SESSIONS.iter().map(|&n| case(start, shared, prompt, n, m)).collect()
}

type Row = (&'static str, usize, usize, [(usize, usize); 8]);

/// What version 1.12.2 restores, from [`table`] on its source: mode, shared tokens, prompt tokens, and for 2 to 9 sessions
/// what [`case`] gives.
#[rustfmt::skip]
const V1_12_2: [Row; 66] = [
    ("together", 0, 5000, [(9, 0), (13, 0), (17, 0), (21, 0), (25, 0), (29, 0), (33, 0), (17, 0)]),
    ("together", 0, 14000, [(25, 0), (37, 0), (37, 0), (37, 0), (37, 0), (37, 0), (37, 0), (50, 0)]),
    ("together", 0, 32000, [(62, 0), (62, 0), (62, 0), (62, 0), (62, 0), (62, 0), (62, 0), (62, 0)]),
    ("together", 0, 40000, [(39, 0), (39, 0), (39, 0), (39, 0), (39, 0), (39, 0), (39, 0), (39, 0)]),
    ("together", 0, 60000, [(60, 0), (60, 0), (60, 0), (60, 0), (60, 0), (60, 0), (60, 0), (60, 0)]),
    ("together", 2048, 5000, [(9, 2048), (13, 2048), (17, 2048), (21, 2048), (25, 2048), (29, 2048), (33, 2048), (33, 2048)]),
    ("together", 2048, 14000, [(25, 2048), (37, 2048), (39, 2048), (41, 2048), (44, 2048), (46, 2048), (48, 2048), (50, 2048)]),
    ("together", 2048, 32000, [(62, 2048), (64, 2048), (66, 2048), (68, 2048), (70, 2048), (72, 2048), (74, 2048), (41, 2048)]),
    ("together", 2048, 40000, [(39, 0), (39, 0), (39, 0), (39, 0), (39, 0), (39, 0), (39, 0), (0, 0)]),
    ("together", 2048, 60000, [(60, 0), (60, 0), (60, 0), (60, 0), (60, 0), (60, 0), (60, 0), (0, 0)]),
    ("together", 10000, 14000, [(25, 8192), (37, 8192), (46, 8192), (54, 8192), (62, 8192), (70, 8192), (78, 8192), (87, 8192)]),
    ("together", 10000, 32000, [(62, 8192), (70, 8192), (78, 8192), (87, 8192), (95, 8192), (103, 8192), (111, 8192), (80, 6144)]),
    ("together", 10000, 40000, [(48, 8192), (56, 8192), (64, 8192), (72, 8192), (80, 8192), (89, 8192), (97, 8192), (33, 8192)]),
    ("together", 10000, 60000, [(60, 0), (60, 0), (60, 0), (60, 0), (60, 0), (60, 0), (60, 0), (0, 0)]),
    ("together", 20000, 32000, [(62, 18432), (80, 18432), (99, 18432), (117, 18432), (136, 18432), (154, 18432), (173, 18432), (177, 16384)]),
    ("together", 20000, 40000, [(58, 18432), (76, 18432), (95, 18432), (113, 18432), (132, 18432), (150, 18432), (168, 18432), (166, 18432)]),
    ("together", 20000, 60000, [(60, 0), (60, 0), (60, 0), (60, 0), (60, 0), (60, 0), (60, 0), (0, 0)]),
    ("together", 4900, 5000, [(9, 4096), (13, 4096), (17, 4096), (21, 4096), (25, 4096), (29, 4096), (33, 4096), (37, 4096)]),
    ("together", 13900, 14000, [(25, 12288), (37, 12288), (50, 12288), (62, 12288), (74, 12288), (87, 12288), (99, 12288), (111, 12288)]),
    ("together", 31900, 32000, [(62, 30720), (93, 30720), (123, 30720), (154, 30720), (185, 30720), (216, 30720), (246, 30720), (277, 30720)]),
    ("together", 39900, 40000, [(78, 38912), (117, 38912), (156, 38912), (195, 38912), (234, 38912), (273, 38912), (312, 38912), (351, 38912)]),
    ("together", 59900, 60000, [(119, 59392), (179, 59392), (238, 59392), (297, 59392), (357, 59392), (416, 59392), (476, 59392), (535, 59392)]),
    ("together, whole turns", 0, 5000, [(11, 0), (16, 0), (21, 0), (26, 0), (31, 0), (36, 0), (33, 0), (17, 0)]),
    ("together, whole turns", 0, 14000, [(29, 0), (41, 0), (55, 0), (69, 0), (83, 0), (97, 0), (111, 0), (123, 0)]),
    ("together, whole turns", 0, 32000, [(63, 0), (95, 0), (127, 0), (159, 0), (191, 0), (223, 0), (256, 0), (62, 0)]),
    ("together, whole turns", 0, 40000, [(79, 0), (119, 0), (160, 0), (200, 0), (240, 0), (280, 0), (320, 0), (39, 0)]),
    ("together, whole turns", 0, 60000, [(120, 0), (180, 0), (240, 0), (300, 0), (360, 0), (420, 0), (480, 0), (60, 0)]),
    ("together, whole turns", 2048, 5000, [(11, 2048), (16, 2048), (21, 2048), (26, 2048), (31, 2048), (36, 2048), (40, 2048), (39, 2048)]),
    ("together, whole turns", 2048, 14000, [(29, 2048), (41, 2048), (55, 2048), (69, 2048), (83, 2048), (97, 2048), (111, 2048), (113, 2048)]),
    ("together, whole turns", 2048, 32000, [(63, 2048), (95, 2048), (127, 2048), (159, 2048), (191, 2048), (223, 2048), (256, 2048), (41, 2048)]),
    ("together, whole turns", 2048, 40000, [(79, 0), (119, 0), (160, 0), (200, 0), (240, 0), (280, 0), (320, 0), (0, 0)]),
    ("together, whole turns", 2048, 60000, [(120, 0), (180, 0), (240, 0), (300, 0), (360, 0), (420, 0), (480, 0), (0, 0)]),
    ("together, whole turns", 10000, 14000, [(29, 8192), (41, 8192), (55, 8192), (69, 8192), (83, 8192), (97, 8192), (111, 8192), (121, 8192)]),
    ("together, whole turns", 10000, 32000, [(63, 8192), (95, 8192), (127, 8192), (159, 8192), (191, 8192), (223, 8192), (256, 8192), (133, 6144)]),
    ("together, whole turns", 10000, 40000, [(79, 8192), (119, 8192), (160, 8192), (200, 8192), (240, 8192), (280, 8192), (320, 8192), (33, 8192)]),
    ("together, whole turns", 10000, 60000, [(120, 0), (180, 0), (240, 0), (300, 0), (360, 0), (420, 0), (480, 0), (0, 0)]),
    ("together, whole turns", 20000, 32000, [(63, 18432), (95, 18432), (127, 18432), (159, 18432), (191, 18432), (223, 18432), (256, 18432), (273, 16384)]),
    ("together, whole turns", 20000, 40000, [(79, 18432), (119, 18432), (160, 18432), (200, 18432), (240, 18432), (280, 18432), (320, 18432), (274, 18432)]),
    ("together, whole turns", 20000, 60000, [(120, 0), (180, 0), (240, 0), (300, 0), (360, 0), (420, 0), (480, 0), (0, 0)]),
    ("together, whole turns", 4900, 5000, [(11, 4096), (16, 4096), (21, 4096), (26, 4096), (31, 4096), (36, 4096), (40, 4096), (44, 4096)]),
    ("together, whole turns", 13900, 14000, [(29, 12288), (41, 12288), (55, 12288), (69, 12288), (83, 12288), (97, 12288), (111, 12288), (125, 12288)]),
    ("together, whole turns", 31900, 32000, [(63, 30720), (95, 30720), (126, 30720), (157, 30720), (187, 30720), (218, 30720), (249, 30720), (278, 30720)]),
    ("together, whole turns", 39900, 40000, [(79, 38912), (119, 38912), (158, 38912), (197, 38912), (236, 38912), (275, 38912), (314, 38912), (352, 38912)]),
    ("together, whole turns", 59900, 60000, [(120, 59392), (180, 59392), (239, 59392), (299, 59392), (358, 59392), (418, 59392), (477, 59392), (536, 59392)]),
    ("one by one", 0, 5000, [(9, 0), (13, 0), (17, 0), (21, 0), (25, 0), (29, 0), (33, 0), (37, 0)]),
    ("one by one", 0, 14000, [(25, 0), (37, 0), (50, 0), (62, 0), (74, 0), (87, 0), (99, 0), (111, 0)]),
    ("one by one", 0, 32000, [(62, 0), (93, 0), (123, 0), (154, 0), (185, 0), (216, 0), (246, 0), (277, 0)]),
    ("one by one", 0, 40000, [(78, 0), (117, 0), (156, 0), (195, 0), (234, 0), (273, 0), (312, 0), (295, 0)]),
    ("one by one", 0, 60000, [(119, 0), (179, 0), (238, 0), (297, 0), (357, 0), (416, 0), (476, 0), (459, 0)]),
    ("one by one", 2048, 5000, [(9, 2048), (13, 2048), (17, 2048), (21, 2048), (25, 2048), (29, 2048), (33, 2048), (37, 2048)]),
    ("one by one", 2048, 14000, [(25, 2048), (37, 2048), (50, 2048), (62, 2048), (74, 2048), (87, 2048), (99, 2048), (111, 2048)]),
    ("one by one", 2048, 32000, [(33, 2048), (64, 2048), (95, 2048), (125, 2048), (156, 2048), (187, 2048), (218, 2048), (248, 2048)]),
    ("one by one", 2048, 40000, [(39, 0), (78, 0), (117, 0), (156, 0), (195, 0), (234, 0), (273, 0), (310, 0)]),
    ("one by one", 2048, 60000, [(60, 0), (119, 0), (179, 0), (238, 0), (297, 0), (357, 0), (416, 0), (474, 0)]),
    ("one by one", 10000, 14000, [(25, 8192), (37, 8192), (50, 8192), (62, 8192), (74, 8192), (87, 8192), (99, 8192), (111, 8192)]),
    ("one by one", 10000, 32000, [(39, 8192), (70, 8192), (101, 8192), (132, 8192), (162, 8192), (193, 8192), (224, 8192), (254, 8192)]),
    ("one by one", 10000, 40000, [(48, 8192), (87, 8192), (125, 8192), (164, 8192), (203, 8192), (242, 8192), (281, 8192), (318, 8192)]),
    ("one by one", 10000, 60000, [(60, 0), (119, 0), (179, 0), (238, 0), (297, 0), (357, 0), (416, 0), (474, 0)]),
    ("one by one", 20000, 32000, [(50, 18432), (80, 18432), (111, 18432), (142, 18432), (173, 18432), (203, 18432), (234, 18432), (265, 18432)]),
    ("one by one", 20000, 40000, [(58, 18432), (97, 18432), (136, 18432), (175, 18432), (213, 18432), (252, 18432), (291, 18432), (330, 18432)]),
    ("one by one", 20000, 60000, [(60, 0), (119, 0), (179, 0), (238, 0), (297, 0), (357, 0), (416, 0), (474, 0)]),
    ("one by one", 4900, 5000, [(9, 4096), (13, 4096), (17, 4096), (21, 4096), (25, 4096), (29, 4096), (33, 4096), (37, 4096)]),
    ("one by one", 13900, 14000, [(25, 12288), (37, 12288), (50, 12288), (62, 12288), (74, 12288), (87, 12288), (99, 12288), (111, 12288)]),
    ("one by one", 31900, 32000, [(62, 30720), (93, 30720), (123, 30720), (154, 30720), (185, 30720), (216, 30720), (246, 30720), (277, 30720)]),
    ("one by one", 39900, 40000, [(78, 38912), (117, 38912), (156, 38912), (195, 38912), (234, 38912), (273, 38912), (312, 38912), (351, 38912)]),
    ("one by one", 59900, 60000, [(119, 59392), (179, 59392), (238, 59392), (297, 59392), (357, 59392), (416, 59392), (476, 59392), (535, 59392)]),
];

/// Mode, shared tokens, prompt tokens, sessions, and what the case gives.
type Case = (&'static str, usize, usize, usize, (usize, usize));

/// Cases that restore less than version 1.12.2, and are accepted, with what they give now.
#[rustfmt::skip]
const WORSE: [Case; 3] = [
    // One session's turn finds no slot. With the shared beginning, an end and a turn for each session, 8 sessions want 17
    // of the 16 slots and 9 sessions want 19. Its next turn starts at a boundary of its last prompt, less than 2,100 tokens earlier.
    ("together, whole turns", 2048, 5000, 8, (39, 2048)),   // (40, 2048)
    ("together, whole turns", 2048, 14000, 9, (111, 2048)),   // (113, 2048)
    ("together, whole turns", 10000, 14000, 9, (118, 8192)),   // (121, 8192)
];

#[test]
fn no_case_is_worse_than_in_version_1_12_2_without_a_name() {
    let (mut unknown, mut gone) = (Vec::new(), Vec::new());
    let empty = Lab::new();
    for ((m, s, p), old) in grid().into_iter().zip(V1_12_2) {
        assert_eq!((m.name, s, p), (old.0, old.1, old.2), "the grid and the stored table");
        for ((n, now), old) in SESSIONS.into_iter().zip(row(&empty, m, s, p)).zip(old.3) {
            let named = WORSE.iter().find(|w| (w.0, w.1, w.2, w.3) == (m.name, s, p, n));
            let worse = now.0 < old.0 || now.1 < old.1;
            if worse && named.is_none_or(|w| now.0 < w.4.0 || now.1 < w.4.1) {
                unknown.push(format!("({:?}, {s}, {p}, {n}, {now:?}),   // {old:?}", m.name));
            }
            // Sessions that run together, one for each lane or fewer: each second turn starts at the last boundary of its
            // session's first prompt or later. (One by one the first session can lose its place: the cache takes the
            // second one, which begins alike, for an edit of it.)
            let ends: usize = (0..n).map(|i| (p + i - 1) / 2_048 * 2_048).sum();
            assert!(!m.together || n > 8 || now.0 >= ends.div_ceil(1000), "{:?}, {s}, {p}, {n} sessions: {} thousand tokens, want {ends}", m.name, now.0);
            if !worse && named.is_some() {
                gone.push(format!("({:?}, {s}, {p}, {n})", m.name));
            }
        }
    }
    assert!(unknown.is_empty(), "{} cases restore less than version 1.12.2 and are not in WORSE:\n{}", unknown.len(), unknown.join("\n"));
    assert!(gone.is_empty(), "no longer worse, so take them out of WORSE: {gone:?}");
}

/// The same grid behind other sessions ([`STARTS`]). The cases that restore less than version 1.12.2 are exactly those of
/// [`filled::WORSE`], with what they give: a case more, a case fewer or another value fails, so that a change of the rule
/// shows its whole effect here.
#[test]
fn behind_other_sessions_the_worse_cases_are_the_named_ones() {
    let mut worse = Vec::new();
    for (start, table) in STARTS.into_iter().zip(filled::V1_12_2) {
        let lab = Lab::behind(start);
        for ((m, s, p), old) in grid().into_iter().zip(table) {
            assert_eq!((m.name, s, p), (old.0, old.1, old.2), "the grid and the stored table");
            for ((n, now), old) in SESSIONS.into_iter().zip(row(&lab, m, s, p)).zip(old.3) {
                if now.0 < old.0 || now.1 < old.1 {
                    worse.push((start.name, m.name, s, p, n, now, old));
                }
            }
        }
    }
    let lines = |w: &[filled::Case]| w.iter().map(|c| format!("    {c:?},")).collect::<Vec<_>>();
    let (now, named) = (lines(&worse), lines(&filled::WORSE));
    let only = |a: &[String], b: &[String]| a.iter().filter(|l| !b.contains(l)).cloned().collect::<Vec<_>>().join("\n");
    assert!(now == named, "{} cases, named {}. Not named:\n{}\nNamed, but not so now:\n{}", now.len(), named.len(), only(&now, &named), only(&named, &now));
}

#[test]
#[ignore = "prints the tables, checks nothing"]
fn table() {
    for (name, lab) in std::iter::once(("empty", Lab::new())).chain(STARTS.map(|s| (s.name, Lab::behind(s)))) {
        println!("    // {name}");
        for (m, s, p) in grid() {
            println!("    ({:?}, {s}, {p}, {:?}),", m.name, row(&lab, m, s, p));
        }
    }
}
