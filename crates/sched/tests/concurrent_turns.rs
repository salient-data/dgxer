//! With four concurrent 32K conversations and a 16-slot snapshot pool, least-recently-used eviction can leave
//! three of four follow-up turns restoring nothing (cached 0), so they are prefilled from scratch. This drives the
//! scheduler through the same shape with its public API, as the worker does:
//! - the pool starts full of an earlier conversation's cached snapshots;
//! - four conversations A, B, C, D are admitted together (C and D share one prompt; the serial test calls them cc1..cc4);
//! - each finishes turn 1 in turn, caches its turn if it gets a slot, and its next turn is admitted at once
//!   while the others still run; then turn 3 the same way.
//!
//! Each follow-up must restore at least to its previous prompt's length. The table is printed
//! (`--nocapture`), and the test fails on any follow-up that restores less.
use dgx_sched::{Config, LaneParams, Mailbox, Scheduler};

const REPLY: usize = 32;
const USER: usize = 30;

fn tokens(seed: u32, n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| (i.wrapping_mul(2654435761) ^ seed.wrapping_mul(40503)) % 50_000).collect()
}

/// The scheduler as the worker builds it: `prompt_snap` is DGX_PROMPT_SNAP, which also sets `keep_turns`.
fn sched(prompt_snap: bool) -> Scheduler {
    let mut s = Scheduler::with_lanes(Config { pages: 6000, pages_per_lane: 540, snapshots: 16 }, 8);
    s.keep_turns = prompt_snap;
    s
}

/// The slot a finished turn's completion is cached in, as the worker's `cache_turn` asks for it: alloc_snapshot_for
/// with DGX_PROMPT_SNAP=1, alloc_snapshot without.
fn turn_slot(s: &mut Scheduler, lane: usize) -> Option<u32> {
    if s.keep_turns { s.alloc_snapshot_for(lane) } else { s.alloc_snapshot() }
}

struct Conv {
    lane: usize,
    prompt: Vec<u32>,
    reply_seed: u32,
}

fn admit(s: &mut Scheduler, mb: &mut Mailbox, id: u64, prompt: &[u32]) -> (usize, usize) {
    let a = s.admit(id, prompt).expect("admitted");
    if let Some(snap) = a.restore_from {
        s.restored(snap);
    }
    if let Some((src, _)) = a.cow {
        s.cow_done(src);
    }
    // The worker with DGX_PROMPT_SNAP=1 (start_lane): a prompt not restored to its end caches its prompt end
    // before the lane starts, in a slot from alloc_snapshot_for.
    if s.keep_turns && a.restored + 1 < prompt.len() {
        if let Some(snap) = s.alloc_snapshot_for(a.lane) {
            s.cache_prompt_end(a.lane, snap);
        }
    }
    s.start(mb, a.lane, LaneParams::default());
    (a.lane, a.restored)
}

/// Finishes the conversation's running turn (REPLY tokens generated) and returns the next turn's prompt.
fn finish_turn(s: &mut Scheduler, mb: &mut Mailbox, c: &Conv, turn: u32) -> Vec<u32> {
    let reply = tokens(c.reply_seed + turn, REPLY);
    s.grow(c.lane, c.prompt.len() + REPLY).expect("pages");
    let committed: Vec<u32> = c.prompt.iter().chain(&reply[..REPLY - 1]).copied().collect();
    match turn_slot(s, c.lane) {
        Some(snap) => s.finish_completion(mb, c.lane, &committed, snap),
        None => s.finish(mb, c.lane),
    }
    s.on_applied(mb.posted);
    let mut next = committed;
    next.push(reply[REPLY - 1]);
    next.extend(tokens(9000 + c.reply_seed * 7 + turn, USER));
    next
}

fn four_concurrent(prompt_snap: bool) -> Vec<String> {
    let mut s = sched(prompt_snap);
    let mut mb = Box::<Mailbox>::default();
    // An earlier conversation fills the pool with cached snapshots (15 boundaries and its completion).
    let w = tokens(1, 32_744);
    let (lane, _) = admit(&mut s, &mut mb, 1, &w);
    let wc = Conv { lane, prompt: w, reply_seed: 100 };
    finish_turn(&mut s, &mut mb, &wc, 1);
    // Turn 1 of A, B, C, D, admitted together (C and D: one prompt).
    let p = [tokens(11, 32_744), tokens(12, 32_737), tokens(13, 32_744), tokens(13, 32_744)];
    let mut convs: Vec<Conv> = Vec::new();
    let mut table: Vec<Vec<(usize, usize)>> = vec![Vec::new(); 4];
    for (i, prompt) in p.iter().enumerate() {
        let (lane, restored) = admit(&mut s, &mut mb, 10 + i as u64, prompt);
        table[i].push((prompt.len(), restored));
        convs.push(Conv { lane, prompt: prompt.clone(), reply_seed: 200 + i as u32 });
    }
    // Turns 2 and 3: each conversation's next turn is admitted as soon as its own turn finishes.
    let mut bad = Vec::new();
    for turn in 1..=2u32 {
        for i in 0..4 {
            let prev = convs[i].prompt.len();
            let next = finish_turn(&mut s, &mut mb, &convs[i], turn);
            let (lane, restored) = admit(&mut s, &mut mb, 100 * turn as u64 + i as u64, &next);
            table[i].push((next.len(), restored));
            if restored < prev {
                bad.push(format!("{} turn {}: restored {restored} < previous prompt {prev}", ["A", "B", "C", "D"][i], turn + 1));
            }
            convs[i].lane = lane;
            convs[i].prompt = next;
        }
    }
    for (i, t) in table.iter().enumerate() {
        println!("{}: {}", ["A", "B", "C", "D"][i], t.iter().map(|(n, r)| format!("{r}/{n}")).collect::<Vec<_>>().join("  "));
    }
    bad
}

#[test]
fn four_concurrent_32k_conversations_keep_their_turns_with_16_slots() {
    let bad = four_concurrent(true);
    assert!(bad.is_empty(), "follow-ups that lost their turn: {bad:?}");
}

/// A serial admission order: the server prefills one request at a time, so admissions are serial, here in the
/// order cc3, cc1, cc4 (with a 30,720-token hit on cc3's prompt), cc2. A cold 32K admission takes up to 15 boundary
/// slots and evicts cached snapshots to get them, including other conversations' cached turns.
fn serial_tc2_order(prompt_snap: bool) -> Vec<String> {
    let mut s = sched(prompt_snap);
    let mut mb = Box::<Mailbox>::default();
    let w = tokens(1, 32_744);
    let (lane, _) = admit(&mut s, &mut mb, 1, &w);
    finish_turn(&mut s, &mut mb, &Conv { lane, prompt: w, reply_seed: 100 }, 1);
    let pa = tokens(11, 32_744); // cc1
    let pb = tokens(12, 32_737); // cc2
    let pc = tokens(13, 32_744); // cc3
    let mut log = Vec::new();
    let mut bad = Vec::new();
    let mut check = |name: &str, restored: usize, prev: usize, log: &mut Vec<String>| {
        log.push(format!("{name}: restored {restored} (previous prompt {prev})"));
        if restored < prev {
            bad.push(format!("{name}: restored {restored} < {prev}"));
        }
    };
    let (lc, _) = admit(&mut s, &mut mb, 10, &pc); // cc3 turn 1
    let c = Conv { lane: lc, prompt: pc.clone(), reply_seed: 202 };
    let (la, _) = admit(&mut s, &mut mb, 11, &pa); // cc1 turn 1 (prefills after cc3's prefill)
    let a = Conv { lane: la, prompt: pa.clone(), reply_seed: 200 };
    let c2 = finish_turn(&mut s, &mut mb, &c, 1); // cc3 turn 1 ends
    let (ld, rd) = admit(&mut s, &mut mb, 12, &pc); // cc4 turn 1: cc3's boundaries
    log.push(format!("D turn 1: restored {rd}"));
    let d = Conv { lane: ld, prompt: pc.clone(), reply_seed: 203 };
    let a2 = finish_turn(&mut s, &mut mb, &a, 1); // cc1 turn 1 ends
    let (lc2, r) = admit(&mut s, &mut mb, 20, &c2); // cc3 turn 2
    check("C turn 2", r, pc.len(), &mut log);
    let d2 = finish_turn(&mut s, &mut mb, &d, 1); // cc4 turn 1 ends
    let (lb, _) = admit(&mut s, &mut mb, 13, &pb); // cc2 turn 1: cold, takes boundary slots
    let b = Conv { lane: lb, prompt: pb.clone(), reply_seed: 201 };
    let (la2, r) = admit(&mut s, &mut mb, 21, &a2); // cc1 turn 2
    check("A turn 2", r, pa.len(), &mut log);
    let (ld2, r) = admit(&mut s, &mut mb, 23, &d2); // cc4 turn 2
    check("D turn 2", r, pc.len(), &mut log);
    let b2 = finish_turn(&mut s, &mut mb, &b, 1);
    let (_, r) = admit(&mut s, &mut mb, 22, &b2); // cc2 turn 2
    check("B turn 2", r, pb.len(), &mut log);
    for (lane, p, name) in [(lc2, &c2, "C"), (la2, &a2, "A"), (ld2, &d2, "D")] {
        let next = finish_turn(&mut s, &mut mb, &Conv { lane, prompt: p.clone(), reply_seed: 300 }, 2);
        let (_, r) = admit(&mut s, &mut mb, 40, &next);
        check(&format!("{name} turn 3"), r, p.len(), &mut log);
    }
    for l in &log {
        println!("{l}");
    }
    bad
}

#[test]
fn serial_admissions_in_tc2_v3_order_keep_cached_turns() {
    let bad = serial_tc2_order(true);
    assert!(bad.is_empty(), "follow-ups that lost their turn: {bad:?}");
}

/// With DGX_PROMPT_SNAP off, eviction stays least recently used first, so both shapes still lose
/// turns: the default is unchanged.
#[test]
fn flag_off_keeps_rc44_eviction() {
    assert!(!four_concurrent(false).is_empty(), "flag off: expected rc44's lost turns in the concurrent shape");
    assert!(!serial_tc2_order(false).is_empty(), "flag off: expected rc44's lost turns in the serial shape");
}

/// With DGX_PROMPT_SNAP=1 every prefill caches its prompt end, so many short single-shot requests fill the pool with
/// completion tails (for example, about 330 short requests before a long multi-turn conversation). A cold 32K prompt must still get
/// boundary slots: admissions evict cached completions down to one per lane, so it gets at least 16 - 8 = 8, and a
/// request sharing its first 30K tokens restores at a boundary instead of re-prefilling from 0.
#[test]
fn short_request_flood_leaves_boundary_slots_for_a_cold_long_prompt() {
    let mut s = sched(true);
    let mut mb = Box::<Mailbox>::default();
    for i in 0..40u32 {
        let p = tokens(5000 + i, 300 + (i as usize % 7) * 40);
        let (lane, _) = admit(&mut s, &mut mb, 1000 + i as u64, &p);
        finish_turn(&mut s, &mut mb, &Conv { lane, prompt: p, reply_seed: 700 + i }, 1);
    }
    assert!(s.cache.completions() >= 16, "the flood should fill the pool with tails: {}", s.cache.completions());
    let long = tokens(77, 32_744);
    let a = s.admit(9000, &long).expect("admitted");
    let slots = a.snapshots.len();
    if let Some(snap) = a.restore_from {
        s.restored(snap);
    }
    s.start(&mut mb, a.lane, LaneParams::default());
    s.finish(&mut mb, a.lane);
    s.on_applied(mb.posted);
    let mut other = long[..30_720].to_vec();
    other.extend(tokens(78, 500));
    let b = s.admit(9001, &other).expect("admitted");
    println!("cold 32K after the flood: {slots} boundary slots; a request sharing 30,720 tokens restored {}", b.restored);
    assert!(slots >= 8, "a cold 32K prompt got {slots} boundary slots after the flood (want >= 8)");
    assert!(b.restored >= 16_384, "the shared-prefix request restored {} (want a boundary at or above 16,384)", b.restored);
}
