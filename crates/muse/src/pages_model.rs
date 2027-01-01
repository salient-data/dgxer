//! Gate G7a: the pages of many sessions, without a GPU. The real scheduler and the real page table run against a made-up device whose cache holds,
//! in place of keys, a fingerprint of all tokens up to that row. So a page that is freed too early, shared by mistake, not copied or put into the
//! wrong place gives a session another fingerprint than its own text has, and the next check of that session shows it.
//!
//! The order of the calls is the server's (`worker.rs`: admission, growth, the end of a turn). One layer stands for all 52: they share the table.
//!
//! The device does its work in the order in which the host gave it ([`Op`]). A prompt pass takes its session's row of the host's page table with it. A
//! round reads the device's own table, which the host changes in stream order too.
//!
//! Gate G9a: the same with the page pool of the window layers ([`Pool`]) beside the scheduler. Two window layers stand for all 39, because a prompt pass is
//! launched in parts: the first layer when it opens and the second one when it closes, with rounds of other sessions between them. A session checks only the
//! rows that its next row sees. A page that comes back is filled at once with a value that no text has.

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};

use dgx_sched::sched::Retention;
use dgx_sched::{AdmitError, Config, LaneParams, Mailbox, Scheduler};

use crate::cache::Tables;
use crate::rows::Seq;
use crate::window::{self, Change, Pool, low};
use crate::PAGE;

/// Rows ahead of the last length that the host has seen: two queued rounds of 16 rows.
const AHEAD: usize = 32;
/// Rows of a prompt pass at most. One pass is open at a time, as in the server.
const PASS: usize = 2048;
/// What a page of nobody holds after its release.
const GONE: u64 = 2;

/// What the model does wrong on purpose. Each must be found, else the model proves nothing.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Fault {
    None,
    /// The partly filled last page of a cached turn is not copied.
    NoCopy,
    /// It is copied to the page beside the right one.
    CopyBeside,
    /// The session writes into the cached page itself.
    WriteCached,
    /// The session starts one row behind what the cache holds.
    StartLate,
    /// Pages for growth go one entry too far down in the table.
    GrowthLow,
    /// The pages of an ended session are given away before its last round has ended on the device.
    FreeEarly,
    /// New pages come into the host's table only. The device's table does not get them.
    HostOnly,
    // The window layers' pool, G9a.
    /// A page goes 64 rows too early.
    WindowEarly,
    /// A snapshot does not hold its pages.
    SnapshotHoldsNothing,
    /// The partly filled last page of a snapshot is not copied.
    WindowNoCopy,
    /// At its end a session counts up to 14 rows that the device has cut.
    UncutLength,
    /// The length of the lane's last session counts for the new one.
    OldLength,
    /// New window pages come into the host's table only.
    WindowHostOnly,
    /// A pass gives its old pages up when it opens.
    PassOpensFree,
    /// The pages of an aborted pass never come back.
    AbortLeaks,
    /// A page with two holders goes when the first one lets go.
    FirstRelease,
    /// An aborted pass takes the pages with it that its session shares with others.
    AbortShared,
}

const FAULTS: [Fault; 7] = [Fault::NoCopy, Fault::CopyBeside, Fault::WriteCached, Fault::StartLate, Fault::GrowthLow, Fault::FreeEarly, Fault::HostOnly];
const WINDOW_FAULTS: [Fault; 10] = [
    Fault::WindowEarly,
    Fault::SnapshotHoldsNothing,
    Fault::WindowNoCopy,
    Fault::UncutLength,
    Fault::OldLength,
    Fault::WindowHostOnly,
    Fault::PassOpensFree,
    Fault::AbortLeaks,
    Fault::FirstRelease,
    Fault::AbortShared,
];

/// xorshift: the same run on every machine.
struct Random(u64);

impl Random {
    fn below(&mut self, m: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % m as u64) as usize
    }

    fn text(&mut self, n: usize) -> Vec<u32> {
        (0..n).map(|_| self.below(50_000) as u32).collect()
    }
}

/// The fingerprint of each prefix of `tokens`, never 0.
fn prints(tokens: &[u32]) -> Vec<u64> {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    tokens
        .iter()
        .map(|t| {
            h = (h ^ u64::from(*t)).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(23) | 1;
            h
        })
        .collect()
}

/// Work for the device. `by` is the row of the page table that a prompt pass brings with it; without one the device's own table counts, as in a round.
enum Op {
    Clear { lane: usize },
    Put { lane: usize, start: usize, entries: Vec<i32> },
    Copy { from: usize, to: usize },
    /// The session reads its rows from 0 on. Each must hold the fingerprint in `right`.
    Read { what: &'static str, lane: usize, by: Option<Vec<i32>>, right: Vec<u64> },
    Write { lane: usize, by: Option<Vec<i32>>, from: usize, values: Vec<u64> },
    // The same for the window layers. `right` begins at row `from`.
    WindowPut { lane: usize, entries: Vec<(usize, u32)> },
    WindowCopy { from: u32, to: u32 },
    WindowGone { pages: Vec<u32> },
    WindowRead { what: &'static str, layer: usize, lane: usize, by: Option<Vec<u32>>, from: usize, right: Vec<u64> },
    WindowWrite { layer: usize, lane: usize, by: Option<Vec<u32>>, from: usize, values: Vec<u64> },
}

struct Device {
    pages: Vec<[u64; PAGE]>,
    /// The page table that the rounds read, a row for each lane.
    table: Vec<Vec<i32>>,
    /// The pages of the two window layers, and their table.
    window: [Vec<[u64; PAGE]>; 2],
    window_table: Vec<Vec<u32>>,
    queue: VecDeque<Op>,
}

impl Device {
    /// Does all the work that is queued. Gives the first row that a session finds changed.
    fn work(&mut self) -> Result<(), String> {
        while let Some(op) = self.queue.pop_front() {
            match op {
                Op::Clear { lane } => self.table[lane].fill(0),
                Op::Put { lane, start, entries } => self.table[lane][start..][..entries.len()].copy_from_slice(&entries),
                Op::Copy { from, to } => self.pages[to] = self.pages[from],
                Op::Read { what, lane, by, right } => {
                    if let Some(at) = self.wrong(by.as_ref().unwrap_or(&self.table[lane]), &right) {
                        return Err(format!("{what}: lane {lane}: row {at} of {} is not the session's own", right.len()));
                    }
                }
                Op::Write { lane, by, from, values } => {
                    let row = by.unwrap_or_else(|| self.table[lane].clone());
                    self.write(&row, from, &values);
                }
                Op::WindowPut { lane, entries } => entries.into_iter().for_each(|(b, p)| self.window_table[lane][b] = p),
                Op::WindowCopy { from, to } => self.window.iter_mut().for_each(|w| w[to as usize] = w[from as usize]),
                Op::WindowGone { pages } => pages.into_iter().for_each(|p| self.window.iter_mut().for_each(|w| w[p as usize].fill(GONE))),
                Op::WindowRead { what, layer, lane, by, from, right } => {
                    let row = by.as_ref().unwrap_or(&self.window_table[lane]);
                    if let Some(i) = (from..).zip(&right).position(|(i, v)| self.window[layer][row[i / PAGE] as usize][i % PAGE] != *v) {
                        return Err(format!("{what}: lane {lane}, window layer {layer}: row {} of {from} to {} is not the session's own", from + i, from + right.len()));
                    }
                }
                Op::WindowWrite { layer, lane, by, from, values } => {
                    let row = by.unwrap_or_else(|| self.window_table[lane].clone());
                    self.window_write(layer, &row, from, &values);
                }
            }
        }
        Ok(())
    }

    /// Rows that have no page go nowhere. The session's next check finds that they are missing.
    fn window_write(&mut self, layer: usize, row: &[u32], from: usize, values: &[u64]) {
        for (i, v) in (from..).zip(values) {
            if row[i / PAGE] != window::NOBODY {
                self.window[layer][row[i / PAGE] as usize][i % PAGE] = *v;
            }
        }
    }

    /// Rows `from..` of a session, at the places that `row` of the page table names.
    fn write(&mut self, row: &[i32], from: usize, values: &[u64]) {
        for (i, v) in (from..).zip(values) {
            self.pages[row[i / PAGE] as usize][i % PAGE] = *v;
        }
    }

    /// The first of the rows that does not hold the session's own text.
    fn wrong(&self, row: &[i32], right: &[u64]) -> Option<usize> {
        right.iter().enumerate().position(|(i, v)| self.pages[row[i / PAGE] as usize][i % PAGE] != *v)
    }
}

struct Session {
    lane: usize,
    tokens: Vec<u32>,
    prompt: usize,
    /// Rows whose keys are in the cache.
    done: usize,
    max: usize,
    started: bool,
    /// Rows of the pass that has opened and not closed.
    pass: Option<usize>,
    /// Snapshots that the prompt's passes fill, by their position.
    boundaries: Vec<(usize, u32)>,
    /// Rounds whose length the host has not seen.
    unseen: usize,
    /// Fault `OldLength`: the length of the lane's last session, until it has done its harm.
    old: Option<usize>,
}

/// An ended session whose last round still runs: it writes these rows, by its old table row.
struct Late {
    row: Vec<i32>,
    window: Vec<u32>,
    from: usize,
}

#[derive(Default, Debug)]
struct Seen {
    admitted: usize,
    hits: usize,
    copies: usize,
    refused: usize,
    cached_turns: usize,
    cancelled: usize,
    late: usize,
    evicted: usize,
    crossed: usize,
    // Of the window layers.
    let_go: usize,
    boundaries: usize,
    aborted: usize,
    /// Of those: another session held a page of the aborted one.
    aborted_shared: usize,
    rejected_across: usize,
}

struct Model {
    s: Scheduler,
    mb: Box<Mailbox>,
    t: Tables,
    w: Pool,
    /// The host's table of the window layers.
    window_table: Vec<Vec<u32>>,
    /// The length of each lane's last session.
    last: Vec<usize>,
    d: Device,
    fault: Fault,
    run: Vec<Session>,
    late: Vec<Late>,
    seen: Seen,
}

impl Model {
    fn new(lanes: usize, pages: usize, width: usize, snapshots: u32, retention: Retention, strict: bool, fault: Fault) -> Self {
        let mut s = Scheduler::with_lanes(Config { pages: pages as u32, pages_per_lane: width as u32, snapshots }, lanes);
        s.retention = retention;
        let n = window::pages(lanes, snapshots as usize, PASS, AHEAD);
        let window_table = vec![vec![window::NOBODY; width]; lanes];
        let window = [vec![[0; PAGE]; n + 1], vec![[0; PAGE]; n + 1]];
        let d = Device { pages: vec![[0; PAGE]; pages + 1], table: vec![vec![0; width]; lanes], window, window_table: window_table.clone(), queue: VecDeque::new() };
        let w = Pool::new(lanes, snapshots as usize, n, strict);
        Model { s, mb: Box::default(), t: Tables::new(lanes, width, pages), w, window_table, last: vec![0; lanes], d, fault, run: Vec::new(), late: Vec::new(), seen: Seen::default() }
    }

    /// What the pool has decided, on the host at once and on the device behind the work that is queued. The copy comes first: its source may have gone.
    fn window(&mut self, lane: usize, c: Change) {
        if let Some((from, to)) = c.copy && self.fault != Fault::WindowNoCopy {
            self.d.queue.push_back(Op::WindowCopy { from, to });
        }
        c.entries.iter().for_each(|&(b, p)| self.window_table[lane][b] = p);
        if self.fault != Fault::WindowHostOnly {
            self.d.queue.push_back(Op::WindowPut { lane, entries: c.entries });
        }
        self.d.queue.push_back(Op::WindowGone { pages: c.freed });
    }

    /// W1 and W2.
    fn window_give(&mut self, i: usize, to: usize) -> Result<(), String> {
        let lane = self.run[i].lane;
        let c = self.w.give(lane, to).map_err(|e| e.to_string())?;
        self.window(lane, c);
        if let Some(old) = self.run[i].old.take() {
            self.window_free_to(lane, old);
        }
        Ok(())
    }

    /// W3.
    fn window_advance(&mut self, lane: usize, len: usize) {
        let c = self.w.advance(lane, len);
        self.seen.let_go += c.freed.len();
        self.window(lane, c);
        if self.fault == Fault::WindowEarly {
            self.window_free_to(lane, len + PAGE);
        }
    }

    /// For the faults: the pages go as if the session had `len` rows, and its real length stays.
    fn window_free_to(&mut self, lane: usize, len: usize) {
        let real = self.w.len(lane);
        let c = self.w.advance(lane, len.clamp(real, self.w.lanes[lane].end() * PAGE));
        self.w.lanes[lane].len = real;
        self.window(lane, c);
    }

    /// W4.
    fn window_save(&mut self, lane: usize, slot: u32, len: usize) {
        let c = self.w.save(slot as usize, lane, len);
        self.window(lane, c);
        if self.fault == Fault::SnapshotHoldsNothing {
            let pages = self.w.slots[slot as usize].pages.clone();
            let freed = self.w.drop_all(&pages);
            self.window(lane, Change { freed, ..Change::default() });
        }
    }

    /// W6: the pass of a cancelled session ends in the middle.
    fn window_abort(&mut self, lane: usize) {
        self.seen.aborted += 1;
        let own = self.w.lanes[lane].pages.clone();
        self.seen.aborted_shared += usize::from(self.w.lanes.iter().enumerate().any(|(l, h)| l != lane && h.pages.iter().any(|p| own.contains(p))));
        let c = if self.fault == Fault::AbortShared {
            own.iter().for_each(|&p| self.w.holders[p as usize] = 1);
            self.w.reset(lane)
        } else {
            self.w.abort(lane)
        };
        if self.fault == Fault::AbortLeaks {
            c.freed.iter().for_each(|&p| self.w.holders[p as usize] = 1);
            self.w.free.retain(|p| !c.freed.contains(p));
        }
        self.window(lane, c);
    }

    /// The device reads what the session's next row sees, in one window layer.
    fn window_read(&mut self, i: usize, what: &'static str, layer: usize) {
        let r = &self.run[i];
        let (from, by) = (low(r.done), (!r.started).then(|| self.window_table[r.lane].clone()));
        self.d.queue.push_back(Op::WindowRead { what, layer, lane: r.lane, by, from, right: prints(&r.tokens[..r.done]).split_off(from) });
    }

    fn window_write(&mut self, i: usize, layer: usize, values: Vec<u64>) {
        let r = &self.run[i];
        let by = (!r.started).then(|| self.window_table[r.lane].clone());
        self.d.queue.push_back(Op::WindowWrite { layer, lane: r.lane, by, from: r.done, values });
    }

    /// The second half of a session's open pass, and its end.
    fn close(&mut self, i: usize) -> Result<(), String> {
        let Some(n) = self.run[i].pass.take() else { return Ok(()) };
        let (lane, done) = (self.run[i].lane, self.run[i].done);
        self.window_read(i, "in the second half of its pass", 1);
        let values = prints(&self.run[i].tokens[..done + n]).split_off(done);
        self.window_write(i, 1, values);
        self.rows(i, n)?;
        // The snapshots inside the pass come before its old pages go.
        for (at, slot) in self.run[i].boundaries.clone() {
            if at > done && at <= done + n {
                self.window_save(lane, slot, at);
                self.seen.boundaries += 1;
            }
        }
        self.window_advance(lane, done + n);
        Ok(())
    }

    /// New pages for a lane, as `Engine::set_page_row`: at once in the host's table, and in the device's behind the work that is queued.
    fn put(&mut self, lane: usize, start: usize, pages: &[u32]) -> Result<(), String> {
        self.t.set(lane, start, pages).map_err(|e| e.to_string())?;
        if self.fault != Fault::HostOnly {
            self.d.queue.push_back(Op::Put { lane, start, entries: self.t.row(lane)[start..][..pages.len()].to_vec() });
        }
        Ok(())
    }

    /// The row that the session's next work brings with it: none once it decodes in rounds.
    fn by(&self, i: usize) -> Option<Vec<i32>> {
        (!self.run[i].started).then(|| self.t.row(self.run[i].lane).to_vec())
    }

    /// The session's pages are held, now. The device reads its rows when their turn comes.
    fn check(&mut self, i: usize, what: &'static str) -> Result<(), String> {
        let (r, row) = (&self.run[i], self.t.row(self.run[i].lane));
        if let Some(p) = row.iter().take(r.done.div_ceil(PAGE)).position(|p| *p == 0 || self.s.pages.refs(*p as u32 - 1) == 0) {
            return Err(format!("{what}: lane {}: entry {p} names a page that nobody holds", r.lane));
        }
        let read = Op::Read { what, lane: r.lane, by: self.by(i), right: prints(&r.tokens[..r.done]) };
        self.d.queue.push_back(read);
        // In the middle of a pass the rows of the first layer are ahead of those of the second one. They lie behind what is read here.
        self.window_read(i, what, 0);
        self.window_read(i, what, 1);
        // Some work stays queued across the host's next calls, as rounds and passes do.
        if self.d.queue.len() > 24 { self.d.work() } else { Ok(()) }
    }

    fn admit(&mut self, id: u64, prompt: Vec<u32>, max: usize) -> Result<bool, String> {
        let cached = self.s.cache.len();
        let a = match self.s.admit_reserving(id, &prompt, max) {
            Ok(a) => a,
            Err(AdmitError::NoLane | AdmitError::NoPages) => {
                self.seen.refused += 1;
                return Ok(false);
            }
            Err(e) => return Err(format!("{e:?}")),
        };
        self.seen.admitted += 1;
        self.seen.evicted += usize::from(self.s.cache.len() < cached);
        self.t.clear(a.lane);
        self.d.queue.push_back(Op::Clear { lane: a.lane });
        self.put(a.lane, 0, &a.pages)?;
        if self.fault == Fault::FirstRelease {
            self.w.lanes[a.lane].pages.iter().for_each(|&p| self.w.holders[p as usize] = 1);
        }
        let c = self.w.reset(a.lane);
        self.window(a.lane, c);
        if let Some(snap) = a.restore_from {
            let c = self.w.restore(a.lane, snap as usize).map_err(|e| e.to_string())?;
            self.window(a.lane, c);
            self.s.restored(snap);
            self.seen.hits += 1;
            self.seen.crossed += usize::from(a.restored > 2048);
        }
        if let Some((from, to)) = a.cow {
            let (from, to) = (from as usize + 1, to as usize + 1);
            match self.fault {
                Fault::NoCopy => {}
                Fault::CopyBeside => self.d.queue.push_back(Op::Copy { from, to: to % self.t.pages() + 1 }),
                Fault::WriteCached => self.put(a.lane, a.restored / PAGE, &[from as u32 - 1])?,
                _ => self.d.queue.push_back(Op::Copy { from, to }),
            }
            self.s.cow_done(from as u32 - 1);
            self.seen.copies += 1;
        }
        if self.w.len(a.lane) != a.restored {
            return Err(format!("lane {}: {} rows from the cache, and the window pages hold {}", a.lane, a.restored, self.w.len(a.lane)));
        }
        let late = usize::from(self.fault == Fault::StartLate && a.restored > 0 && a.restored + 1 < prompt.len());
        let old = (self.fault == Fault::OldLength).then_some(self.last[a.lane]);
        self.run.push(Session { lane: a.lane, prompt: prompt.len(), done: a.restored + late, tokens: prompt, max, started: false, pass: None, boundaries: a.snapshots, unseen: 0, old });
        self.check(self.run.len() - 1, "admitted")?;
        Ok(true)
    }

    /// The next `n` rows of a session, as a pass or a round writes them.
    fn rows(&mut self, i: usize, n: usize) -> Result<(), String> {
        self.check(i, "before its rows")?;
        let (by, r) = (self.by(i), &mut self.run[i]);
        self.t.check(r.lane, Seq { row: 0, rows: n, pos: r.done }, usize::MAX).map_err(|e| e.to_string())?;
        let all = prints(&r.tokens[..r.done + n]);
        self.d.queue.push_back(Op::Write { lane: r.lane, by, from: r.done, values: all[r.done..].to_vec() });
        r.done += n;
        Ok(())
    }

    /// The session goes on: a pass of its prompt, or a round of its answer.
    fn go(&mut self, i: usize, x: &mut Random) -> Result<(), String> {
        if self.run[i].pass.is_some() {
            return self.close(i);
        }
        let r = &self.run[i];
        let (lane, done) = (r.lane, r.done);
        let left = r.prompt - 1 - done.min(r.prompt - 1);
        if left > 0 {
            if let Some(other) = self.run.iter().position(|r| r.pass.is_some()) {
                self.close(other)?;
            }
            let n = left.min([64, PASS, 1 + x.below(PASS)][x.below(3)]);
            self.window_read(i, "in the first half of its pass", 0);
            self.window_give(i, done + n)?;
            if self.fault == Fault::PassOpensFree {
                self.window_free_to(lane, done + n);
            }
            let values = prints(&self.run[i].tokens[..done + n]).split_off(done);
            self.window_write(i, 0, values);
            self.run[i].pass = Some(n);
            return Ok(());
        }
        if !r.started {
            self.s.start(&mut self.mb, lane, LaneParams::default());
            self.run[i].started = true;
        }
        let n = 1 + x.below(8);
        for _ in 0..n {
            let start = self.s.page_rows[lane].len();
            match self.s.grow(lane, self.run[i].done + 1) {
                None => return Err(format!("lane {lane}: no page within its promise")),
                Some(new) if !new.is_empty() => {
                    let low = usize::from(self.fault == Fault::GrowthLow);
                    self.put(lane, start - low, &new)?;
                }
                Some(_) => {}
            }
            self.window_give(i, self.w.len(lane) + AHEAD)?;
            // One row of the text and up to 15 drafts that are rejected.
            let done = self.run[i].done;
            let mut values = prints(&self.run[i].tokens[..done + 1]).split_off(done);
            values.resize(1 + x.below(16), 7);
            self.seen.rejected_across += usize::from(done / PAGE != (done + values.len() - 1) / PAGE);
            self.window_write(i, 0, values.clone());
            self.window_write(i, 1, values);
            self.rows(i, 1)?;
            self.run[i].tokens.push(x.below(50_000) as u32);
            self.run[i].unseen += 1;
            if self.run[i].unseen == 2 || x.below(2) == 0 {
                self.see(i);
            }
        }
        Ok(())
    }

    /// The host sees the length of the session's last round.
    fn see(&mut self, i: usize) {
        self.run[i].unseen = 0;
        self.window_advance(self.run[i].lane, self.run[i].done);
    }

    /// The end of a session: with its turn cached, with its prompt cached, or cancelled. Gives its text.
    fn end(&mut self, i: usize, x: &mut Random, cancel: bool) -> Result<Vec<u32>, String> {
        self.check(i, "at its end")?;
        if self.run[i].pass.is_some() {
            self.window_abort(self.run[i].lane);
        } else if self.run[i].started {
            self.see(i);
            if self.fault == Fault::UncutLength {
                self.window_free_to(self.run[i].lane, self.run[i].done + 14);
            }
        }
        let r = self.run.swap_remove(i);
        let row = self.t.rows(&[r.lane]);
        self.last[r.lane] = r.done;
        if cancel || !r.started {
            self.s.cancel(&mut self.mb, r.lane);
            self.seen.cancelled += 1;
        } else if let Some(snap) = self.s.alloc_turn_snapshot(r.lane, &r.tokens[..r.done]) {
            self.window_save(r.lane, snap, r.done);
            self.s.finish_completion(&mut self.mb, r.lane, &r.tokens[..r.done], snap);
            self.seen.cached_turns += 1;
        } else {
            self.s.finish(&mut self.mb, r.lane);
        }
        // A session that never decoded has no round on the device. Another one may have one more round there, for up to 8 rows behind its end.
        if r.started && x.below(2) == 0 {
            self.late.push(Late { row, window: self.window_table[r.lane].clone(), from: r.done });
            self.seen.late += 1;
        }
        if self.fault == Fault::FreeEarly {
            self.s.on_applied(self.mb.posted);
        } else if self.late.is_empty() {
            // The device reports a stop only once all work before it is done.
            self.d.work()?;
            self.s.on_applied(self.mb.posted);
        }
        Ok(r.tokens)
    }

    /// The device ends the last rounds of ended sessions, and their pages come back.
    fn settle(&mut self) -> Result<(), String> {
        self.d.work()?;
        for l in std::mem::take(&mut self.late) {
            let room = (l.from..l.from + 8).take_while(|p| l.row.get(p / PAGE).is_some_and(|e| *e != 0)).count();
            self.d.write(&l.row, l.from, &vec![7; room]);
            let room = 8.min(l.window.len() * PAGE - l.from);
            (0..2).for_each(|layer| self.d.window_write(layer, &l.window, l.from, &vec![7; room]));
        }
        self.s.on_applied(self.mb.posted);
        Ok(())
    }

    fn all_pages_back(&mut self, x: &mut Random) -> Result<(), String> {
        while !self.run.is_empty() {
            self.end(0, x, true)?;
        }
        self.settle()?;
        let s = &mut self.s;
        let held = s.pages.evictable_count();
        if s.pages.free_count() + held != s.cfg.pages {
            return Err(format!("{} free and {held} cached of {} pages", s.pages.free_count(), s.cfg.pages));
        }
        s.cache.clear(&mut s.pages, &mut s.snaps);
        if (s.pages.free_count(), s.snaps.free_count()) != (s.cfg.pages, s.cfg.snapshots) {
            return Err(format!("{} of {} pages and {} of {} snapshots come back", s.pages.free_count(), s.cfg.pages, s.snaps.free_count(), s.cfg.snapshots));
        }
        (0..self.w.lanes.len()).for_each(|l| drop(self.w.reset(l)));
        (0..self.w.slots.len()).for_each(|s| drop(self.w.forget(s)));
        self.w.check();
        let n = window::pages(self.w.lanes.len(), self.w.slots.len(), PASS, AHEAD);
        if self.w.free() != n {
            return Err(format!("{} of {n} window pages come back", self.w.free()));
        }
        Ok(())
    }
}

/// One run of random operations. Gives what happened, or the first thing that is wrong.
fn run(seed: u64, steps: usize, fault: Fault) -> Result<Seen, String> {
    let mut x = Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    let lanes = 1 + (seed as usize - 1) % 8;
    let retention = if seed.is_multiple_of(3) { Retention::Lru } else { Retention::Recent2 };
    // Room for two to five of the longest sessions, so that the cache must give pages back.
    // A planted fault runs with the strict pool. Without one, every second run has the pool as the server has it.
    let strict = fault != Fault::None || seed.is_multiple_of(2);
    let mut m = Model::new(lanes, 220 + 60 * x.below(5), 100, [0, 4, 16][x.below(3).max(usize::from(seed < 9))], retention, strict, fault);
    let common = x.text(2300);
    let mut old: Vec<Vec<u32>> = Vec::new();
    for step in 0..steps {
        let at = |e: String| format!("seed {seed} step {step}: {e}");
        match x.below(13) {
            // The client of the open pass goes away.
            12 if x.below(3) == 0 && m.run.iter().any(|r| r.pass.is_some()) => {
                let i = m.run.iter().position(|r| r.pass.is_some()).expect("just found");
                m.end(i, &mut x, true).map_err(at)?;
            }
            0..=2 => {
                let mut p = match x.below(6) {
                    0 => x.text(0),
                    1 => common.clone(),
                    // The next turn, the same prompt again, or a turn that leaves the old text somewhere.
                    _ if !old.is_empty() => {
                        let t = &old[x.below(old.len())];
                        let cut = if x.below(3) == 0 { x.below(t.len()) } else { t.len() };
                        t[..cut].to_vec()
                    }
                    _ => x.text(0),
                };
                let more = [1, 63, 64, 65, 1 + x.below(300), 1 + x.below(2500)][x.below(6)];
                p.extend(x.text(more));
                p.truncate(5000);
                m.admit(step as u64, p, 1 + x.below(200)).map_err(at)?;
            }
            3..=9 if !m.run.is_empty() => {
                let i = x.below(m.run.len());
                if m.run[i].tokens.len() >= m.run[i].prompt + m.run[i].max {
                    old.push(m.end(i, &mut x, false).map_err(at)?);
                } else {
                    m.go(i, &mut x).map_err(at)?;
                }
            }
            10 if !m.run.is_empty() => {
                let i = x.below(m.run.len());
                let cancel = x.below(3) == 0;
                let text = m.end(i, &mut x, cancel).map_err(at)?;
                if !cancel {
                    old.push(text);
                }
            }
            _ => m.settle().map_err(at)?,
        }
        old.drain(..old.len().saturating_sub(12));
    }
    m.all_pages_back(&mut x).map_err(|e| format!("seed {seed} at the end: {e}"))?;
    Ok(m.seen)
}

#[test]
fn every_session_keeps_its_own_rows_through_random_turns() {
    let mut sum = [0usize; 14];
    // 48 runs took the rarest path 200 times, without room for a change of the cache.
    for seed in 1..=64 {
        let s = run(seed, 1500, Fault::None).unwrap();
        let window = [s.let_go, s.boundaries, s.aborted, s.aborted_shared, s.rejected_across];
        for (a, b) in sum.iter_mut().zip([s.admitted, s.hits, s.copies, s.refused, s.cached_turns, s.cancelled, s.late, s.evicted, s.crossed].into_iter().chain(window)) {
            *a += b;
        }
    }
    println!("G9a: window pages let go {}, snapshots inside a pass {}, aborted passes {}, of them with pages that another session held {}, rounds with rejected drafts across a page {}", sum[9], sum[10], sum[11], sum[12], sum[13]);
    println!("G7a: admitted {}, from the cache {}, copied last pages {}, refused {}, cached turns {}, cancelled {}, ended with a round on the device {}, admissions that emptied a part of the cache {}, restored above 2,048 tokens {}", sum[0], sum[1], sum[2], sum[3], sum[4], sum[5], sum[6], sum[7], sum[8]);
    // Each of these paths must have run often, or the test says nothing about it.
    assert!(sum.iter().all(|n| *n >= 200), "{sum:?}");
}

#[test]
fn each_planted_fault_of_the_pages_is_found() {
    for fault in FAULTS {
        let found: Vec<String> = (1..=48).filter_map(|seed| run(seed, 1500, fault).err()).collect();
        println!("G7a fault {fault:?}: found in {} of 48 runs; the first: {}", found.len(), found.first().map_or("-", String::as_str));
        assert!(found.len() >= 24, "{fault:?}: found in {} of 48 runs only", found.len());
    }
}

/// A fault may show in a session's rows or stop at an assertion of the pool. Both count, and the line says how often each came first.
#[test]
fn each_planted_fault_of_the_window_pages_is_found() {
    let mut few = Vec::new();
    for fault in WINDOW_FAULTS {
        let (mut rows, mut dry, mut pool, mut first) = (0, 0, 0, None);
        for seed in 1..=48 {
            // A pool that loses pages has to run dry, which takes longer.
            let steps = if fault == Fault::AbortLeaks { 6000 } else { 1500 };
            let e = match catch_unwind(AssertUnwindSafe(|| run(seed, steps, fault))) {
                Ok(Ok(_)) => continue,
                Ok(Err(e)) if e.contains("the pool of window pages is empty") => {
                    dry += 1;
                    e
                }
                Ok(Err(e)) => {
                    rows += 1;
                    e
                }
                Err(e) => {
                    pool += 1;
                    e.downcast_ref::<String>().cloned().unwrap_or_else(|| "an assertion".into())
                }
            };
            first.get_or_insert(e);
        }
        println!("G9a fault {fault:?}: found in {} of 48 runs: rows {rows}, dry pool {dry}, assertion {pool}; the first: {}", rows + dry + pool, first.as_deref().unwrap_or("-"));
        if rows + dry + pool < 24 || fault == Fault::AbortLeaks && dry < 24 {
            few.push(fault);
        }
    }
    assert!(few.is_empty(), "found in too few runs: {few:?}");
}
