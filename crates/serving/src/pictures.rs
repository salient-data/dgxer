//! Pictures in the worker: which encoder rows the engine has, and when the vision tower runs.
//!
//! A request with a new picture waits in a queue of its own until the tower has made its rows. Then it joins the requests
//! that wait for a lane, like one without pictures. Other requests go on in the meantime.
//!
//! The tower shares the engine's stream with the decode rounds. A queued round needs the host for its rows of the n-gram
//! table, so the host must never block (`dgx_engine`'s staging.rs). Hence [`Sight::advance`] waits for nothing, and it
//! keeps few launches queued: one batch of [`Sight::steps_per_round`] steps while anything decodes or a prompt is read, else
//! [`IDLE_STEPS`] in each of two batches. The worker calls it once per pass of its loop, with at most one round queued.
//!
//! The order: a request whose pictures need few steps ([`SMALL_STEPS`]) goes before older ones that need more. Between two
//! turns of large requests the small ones get at most [`PASS_STEPS`] that way, so a large one always has its turn. Among
//! small ones, and among large ones, the oldest goes first. A picture that has begun is never interrupted.
//!
//! [`Store`] shares out the engine's fixed number of rows. A picture's rows may lie in several parts. Rows stay after their
//! request, for the next request with the same picture, until others need the room. The oldest unused ones go first.
//! Everything that reads or writes rows is ordered on the one stream, so a part can be given to a new picture while work
//! that reads the old one is still queued.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, mpsc};

use tokio::sync::oneshot;

use dgx_engine::media::{LaneMedia, MediaRows, Picture, RopePlan};
use dgx_sched::media_key::{PictureKey, PictureNumbers};
use dgx_server::engine::EngineEvent;
use dgx_server::pictures::{Hold, HostBytes, PictureId, PictureIndex, PictureInput, Pixels};

/// Pixels on a side of the square that becomes one token.
const SIDE: usize = dgx_server::vision::FACTOR as usize;
/// The bytes of a token's resized RGB pixels.
const TOKEN_BYTES: usize = 3 * SIDE * SIDE;

/// Steps of the tower in one batch while the GPU has nothing else to do.
#[cfg(not(dgx_muse))]
const IDLE_STEPS: usize = 4;

/// A request is small if its pictures without rows need at most this many steps together: one Full HD screenshot, or five
/// pictures of a megapixel.
#[cfg(not(dgx_muse))]
const SMALL_STEPS: usize = 166;

/// The most steps that small requests get before an older large one, between two turns of large ones. A turn of a large
/// request is as long, or one picture if that takes longer.
#[cfg(not(dgx_muse))]
const PASS_STEPS: usize = 332;

// The same three for Muse Glimmer's encoder. A picture takes 52 steps up to 8,192 patches, 78 as a Full HD screenshot and 104
// at most, since a larger one is made smaller. So one picture of any size is small, and so are two of up to 8,192 patches.
// A step of the largest picture takes 66 ms on average and up to 137, and a request that comes waits for all steps in the
// queue: the slowest four in a row take 0.51 s beside other work, the slowest six 0.56.
#[cfg(dgx_muse)]
const IDLE_STEPS: usize = 2;
#[cfg(dgx_muse)]
const SMALL_STEPS: usize = 104;
#[cfg(dgx_muse)]
const PASS_STEPS: usize = 208;

/// The positions of a prompt's tokens up to the end of its last picture. Muse Glimmer has one axis and goes on by one for
/// each token, in a picture too.
fn positions(pictures: &[Picture]) -> Result<RopePlan, String> {
    let plan = RopePlan::new(pictures)?;
    if !cfg!(dgx_muse) {
        return Ok(plan);
    }
    Ok(RopePlan { rows: (0..plan.rows.len() as u32).map(|i| [i; 3]).collect(), delta: 0 })
}

/// A part of the store: `n` rows from `row0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Part {
    pub row0: usize,
    pub n: usize,
}

/// The rows that no picture has, as parts that do not touch.
struct Free(BTreeMap<usize, usize>);

impl Free {
    fn left(&self) -> usize {
        self.0.values().sum()
    }

    fn take(&mut self, mut n: usize) -> Vec<Part> {
        let mut out = Vec::new();
        while n > 0 {
            let (row0, len) = self.0.pop_first().expect("the caller compares with left()");
            let k = len.min(n);
            if k < len {
                self.0.insert(row0 + k, len - k);
            }
            out.push(Part { row0, n: k });
            n -= k;
        }
        out
    }

    fn give(&mut self, p: Part) {
        let (mut row0, mut n) = (p.row0, p.n);
        if let Some((&at, &len)) = self.0.range(..row0).next_back()
            && at + len == row0
        {
            self.0.remove(&at);
            (row0, n) = (at, n + len);
        }
        if let Some(len) = self.0.remove(&(row0 + n)) {
            n += len;
        }
        self.0.insert(row0, n);
    }
}

struct Kept {
    at: Vec<Part>,
    used: u64,
}

pub(crate) struct Store {
    rows: usize,
    free: Free,
    kept: HashMap<PictureId, Kept>,
    /// Rows that nobody new may get, until their last request is done.
    leaving: Vec<(Vec<Part>, Hold)>,
    index: Arc<PictureIndex>,
    clock: u64,
    /// The pictures' numbers in the prefix cache's keys. They outlive the rows.
    numbers: PictureNumbers,
}

fn rows_in(at: &[Part]) -> usize {
    at.iter().map(|p| p.n).sum()
}

impl Store {
    pub fn new(rows: usize, index: Arc<PictureIndex>) -> Self {
        Self { rows, free: Free(BTreeMap::from([(0, rows)])), kept: HashMap::new(), leaving: Vec::new(), index, clock: 0, numbers: PictureNumbers::default() }
    }

    /// The rows of `id`, if the store has them, now used.
    fn get(&mut self, id: &PictureId) -> Option<(Vec<Part>, Hold)> {
        let hold = self.index.hold(id)?;
        self.clock += 1;
        let k = self.kept.get_mut(id)?;
        k.used = self.clock;
        Some((k.at.clone(), hold))
    }

    /// Room for pictures of these sizes, for all of them or for none.
    fn reserve(&mut self, sizes: &[usize]) -> Option<Vec<Vec<Part>>> {
        let need: usize = sizes.iter().sum();
        let (done, leaving): (Vec<_>, Vec<_>) = std::mem::take(&mut self.leaving).into_iter().partition(|(_, h)| h.alone());
        self.leaving = leaving;
        done.into_iter().for_each(|(at, _)| self.give(at));
        let mut old: Vec<(u64, PictureId, usize)> =
            self.kept.iter().filter(|(id, _)| !self.index.is_held(id)).map(|(id, k)| (k.used, *id, rows_in(&k.at))).collect();
        if self.free.left() + old.iter().map(|o| o.2).sum::<usize>() < need {
            return None;
        }
        old.sort_unstable_by_key(|o| o.0);
        for (_, id, _) in old {
            if self.free.left() >= need {
                break;
            }
            // A request can have taken a hold since the look above: then its rows stay.
            if self.index.evict(&id) {
                let k = self.kept.remove(&id).expect("listed above");
                self.give(k.at);
            }
        }
        (self.free.left() >= need).then(|| sizes.iter().map(|&n| self.free.take(n)).collect())
    }

    fn give(&mut self, at: Vec<Part>) {
        at.into_iter().for_each(|p| self.free.give(p));
    }

    /// The rows of `id` are in `at` now.
    fn keep(&mut self, id: PictureId, at: Vec<Part>) -> Hold {
        self.clock += 1;
        let old = self.kept.insert(id, Kept { at, used: self.clock });
        assert!(old.is_none(), "a picture has rows twice");
        self.index.insert(id)
    }

    /// Nobody new gets the rows of `id`: a request with them had a value that is no number.
    pub fn forget(&mut self, id: &PictureId) {
        if let (Some(hold), Some(k)) = (self.index.forget(id), self.kept.remove(id)) {
            self.leaving.push((k.at, hold));
        }
    }

    /// The store's contents cannot be trusted any more, and no request that goes on has rows in it.
    /// The numbers stay: a key made before a reset must never fit another picture after it.
    fn clear(&mut self) {
        for id in self.kept.keys() {
            self.index.forget(id);
        }
        self.kept.clear();
        self.leaving.clear();
        self.free = Free(BTreeMap::from([(0, self.rows)]));
    }
}

enum Have {
    /// The rows, and what keeps them (None once the prompt is read).
    Rows(Vec<Part>, Option<Hold>),
    /// The resized pixels and their share of the host memory, and the room for the rows once the request has it.
    Pixels(Vec<u8>, Arc<HostBytes>, Option<Vec<Part>>),
    /// The tower has the pixels.
    Running,
}

struct Pic {
    start: usize,
    id: PictureId,
    have: Have,
}

impl Pic {
    fn tokens(&self) -> usize {
        self.id.h as usize * self.id.w as usize
    }
}

/// The pictures of one request.
pub(crate) struct ReqMedia {
    /// What the prefix cache sees in place of the prompt's ids: two pictures of one size have the same ids.
    pub key: Vec<u32>,
    plan: RopePlan,
    pics: Vec<Pic>,
    /// The request has had a turn as a large one. It stays large, however little is left.
    large: bool,
}

impl ReqMedia {
    /// None: no pictures. The error is the request's last event.
    pub fn new(prompt: &[u32], pictures: Vec<PictureInput>, store: Option<&mut Store>) -> Result<Option<Box<Self>>, EngineEvent> {
        if pictures.is_empty() {
            return Ok(None);
        }
        let fault = |why: String| EngineEvent::Error(format!("the prompt's pictures do not fit it: {why}"));
        let store = store.ok_or_else(|| fault("this engine takes none".into()))?;
        let grid = |p: &PictureInput| (p.start, p.id.h as usize, p.id.w as usize);
        let plan = positions(&pictures.iter().map(grid).map(|(start, h, w)| Picture { start, h, w }).collect::<Vec<_>>()).map_err(fault)?;
        if plan.rows.len() >= prompt.len() {
            return Err(fault(format!("one ends at token {} of a prompt of {}", plan.rows.len(), prompt.len())));
        }
        let keys: Vec<PictureKey> = pictures.iter().map(|p| (grid(p), p.id.digest)).map(|((start, h, w), digest)| PictureKey { start, h, w, digest }).collect();
        let mut pics = Vec::with_capacity(pictures.len());
        for p in pictures {
            let have = match p.pixels {
                Pixels::New(rgb, bytes) => {
                    if rgb.len() != TOKEN_BYTES * p.id.h as usize * p.id.w as usize {
                        return Err(fault(format!("{} bytes of pixels for {} x {} tokens", rgb.len(), p.id.h, p.id.w)));
                    }
                    Have::Pixels(rgb, bytes, None)
                }
                Pixels::Held(_) => {
                    let gone = || EngineEvent::Unavailable("a picture of this request is no longer in the server's memory; retry".into());
                    // The hold of these rows. The route's own can be of older ones: a picture that was read again has new rows.
                    let (at, hold) = store.get(&p.id).ok_or_else(gone)?;
                    Have::Rows(at, Some(hold))
                }
            };
            pics.push(Pic { start: p.start, id: p.id, have });
        }
        let key = store.numbers.cache_ids(prompt, &keys).ok_or_else(|| fault("the numbers for new pictures are used up; restart the server".into()))?;
        Ok(Some(Box::new(Self { key, plan, pics, large: false })))
    }

    /// The end of the last picture.
    pub fn end(&self) -> usize {
        self.plan.rows.len()
    }

    /// Every picture has its rows.
    pub fn ready(&self) -> bool {
        self.pics.iter().all(|p| matches!(p.have, Have::Rows(..)))
    }

    /// What the request's lane needs.
    pub fn lane(&self) -> LaneMedia {
        let mut rows = Vec::new();
        for p in &self.pics {
            let Have::Rows(at, _) = &p.have else { unreachable!("the request joined the queue for a lane before its pictures were ready") };
            let mut start = p.start;
            for a in at {
                rows.push(MediaRows { start, n: a.n, row0: a.row0 });
                start += a.n;
            }
        }
        LaneMedia { plan: self.plan.clone(), rows }
    }

    /// The prompt is read: the request needs its rows no more.
    pub fn release(&mut self) {
        for p in &mut self.pics {
            if let Have::Rows(_, hold) = &mut p.have {
                *hold = None;
            }
        }
    }

    pub fn holds_rows(&self) -> bool {
        self.pics.iter().any(|p| matches!(p.have, Have::Rows(_, Some(_)) | Have::Pixels(_, _, Some(_))))
    }

    pub fn ids(&self) -> impl Iterator<Item = &PictureId> {
        self.pics.iter().map(|p| &p.id)
    }
}

/// What [`Sight`] needs from the GPU. Nothing here waits.
pub(crate) trait Tower {
    /// The steps that a picture of this many patches takes.
    fn steps(&self, patches: usize) -> usize;
    /// Whether `begin` can start.
    fn ready(&mut self) -> anyhow::Result<bool>;
    /// A picture of `h` x `w` patches, as BF16 bits.
    fn begin(&mut self, patches: &[u16], h: u32, w: u32) -> anyhow::Result<()>;
    /// Queues the run's next step. True while more remain.
    fn step(&mut self) -> anyhow::Result<bool>;
    /// Queues the copy of the finished run's rows from `src` on into the store.
    fn copy(&mut self, src: usize, to: Part) -> anyhow::Result<()>;
    /// Marks the end of a batch of steps.
    fn mark(&mut self) -> anyhow::Result<()>;
    /// The marked batches that the GPU has not finished.
    fn queued(&mut self) -> anyhow::Result<usize>;
    /// Drops the run.
    fn abandon(&mut self);
}

enum Stage {
    /// The helper thread makes the patches and sends them here. A run that ends takes this with it, and then the thread
    /// drops what it has for the run: nothing stays behind for a request that left.
    Patches(oneshot::Receiver<Made>),
    /// They wait for the tower to take them.
    Begin(Vec<u16>),
    Steps,
}

struct Run {
    /// The request, and the picture's place in it.
    req: u64,
    pic: usize,
    id: PictureId,
    at: Vec<Part>,
    /// The picture's host memory stays counted until the tower has the patches.
    bytes: Option<Arc<HostBytes>>,
    stage: Stage,
}

struct Job {
    rgb: Vec<u8>,
    /// The pixels' share of the host memory. The run can end before the thread is done with them.
    bytes: Arc<HostBytes>,
    w: usize,
    h: usize,
    done: oneshot::Sender<Made>,
}

type Made = Result<Vec<u16>, String>;

/// What [`Sight::advance`] found.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Seen {
    /// Go on; the caller may have more to do now.
    Going,
    /// The oldest request's pictures find no room, because others hold rows.
    NoRoom,
    /// This request must end with this message.
    Failed(u64, String),
}

/// The request whose pictures the tower takes now, one after another.
#[derive(Clone, Copy)]
struct Turn {
    req: u64,
    large: bool,
    /// Steps until others may go first. 0: the turn is over.
    left: usize,
}

/// A picture that the tower has been given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Began {
    pub req: u64,
    pub steps: usize,
    /// Whether the request had its turn as a large one.
    pub large: bool,
}

/// The tower's schedule: one picture at a time, in the order that the module's description gives.
pub(crate) struct Sight {
    pub store: Store,
    /// Steps in the one batch beside a decode round (setting `vision_steps_per_round`).
    pub steps_per_round: usize,
    /// The last picture that began, for the log. The caller takes it.
    pub began: Option<Began>,
    run: Option<Run>,
    turn: Option<Turn>,
    /// Steps of the small requests that have gone before an older large one since the last turn of a large one.
    passed: usize,
    /// [`SMALL_STEPS`] and [`PASS_STEPS`]; a test can switch either rule off.
    small_steps: usize,
    pass_steps: usize,
    /// Test only: a small request without room stops the line, in place of letting the oldest go on.
    #[cfg(test)]
    passer_stops: bool,
    #[cfg(test)]
    runs: u64,
    jobs: mpsc::Sender<Job>,
}

impl Sight {
    /// `patches` turns resized RGB pixels, `w` x `h`, into the tower's BF16 patches. It runs on a thread of its own, because
    /// it takes tens of milliseconds for the largest picture.
    pub fn new(rows: usize, index: Arc<PictureIndex>, patches: fn(&[u8], usize, usize) -> Result<Vec<u16>, String>) -> std::io::Result<Self> {
        let (jobs, todo) = mpsc::channel::<Job>();
        std::thread::Builder::new().name("dgx-patches".into()).spawn(move || {
            for Job { rgb, bytes, w, h, done } in todo {
                // The run has ended.
                if done.is_closed() {
                    continue;
                }
                let made = std::panic::catch_unwind(|| patches(&rgb, w, h)).unwrap_or_else(|_| Err("preparing the picture failed".into()));
                drop(rgb);
                // Without the run this drops the patches here.
                let _ = done.send(made);
                drop(bytes);
            }
        })?;
        Ok(Self {
            store: Store::new(rows, index),
            steps_per_round: 1,
            began: None,
            run: None,
            turn: None,
            passed: 0,
            small_steps: SMALL_STEPS,
            pass_steps: PASS_STEPS,
            #[cfg(test)]
            passer_stops: false,
            #[cfg(test)]
            runs: 0,
            jobs,
        })
    }

    /// Whether the tower has a picture.
    #[cfg(test)]
    pub fn busy(&self) -> bool {
        self.run.is_some()
    }

    /// Goes on with the pictures of `queue`, oldest request first. `idle`: nothing decodes and no prompt is read.
    pub fn advance(&mut self, queue: &mut [(u64, &mut ReqMedia)], tower: &mut dyn Tower, idle: bool) -> anyhow::Result<Seen> {
        if self.run.is_none() && !self.begin_next(queue, &*tower)? {
            return Ok(Seen::NoRoom);
        }
        let Some(run) = self.run.as_mut() else { return Ok(Seen::Going) };
        let (req, h, w) = (run.req, run.id.h, run.id.w);
        if let Stage::Patches(made) = &mut run.stage {
            match made.try_recv() {
                Ok(Ok(p)) => run.stage = Stage::Begin(p),
                Ok(Err(e)) => {
                    self.abandon(req, tower);
                    return Ok(Seen::Failed(req, e));
                }
                Err(oneshot::error::TryRecvError::Empty) => return Ok(Seen::Going),
                Err(oneshot::error::TryRecvError::Closed) => anyhow::bail!("the thread that prepares pictures has ended"),
            }
        }
        if let Stage::Begin(p) = &run.stage {
            if !tower.ready()? {
                return Ok(Seen::Going);
            }
            if let Err(e) = tower.begin(p, 2 * h, 2 * w) {
                self.abandon(req, tower);
                return Ok(Seen::Failed(req, format!("the vision tower refused a picture: {e:#}")));
            }
            run.stage = Stage::Steps;
            run.bytes = None;
        }
        let (batches, steps) = if idle { (2, IDLE_STEPS) } else { (1, self.steps_per_round) };
        if tower.queued()? >= batches {
            return Ok(Seen::Going);
        }
        let mut more = true;
        for _ in 0..steps {
            more = tower.step()?;
            if !more {
                break;
            }
        }
        if !more {
            let run = self.run.take().expect("a run");
            let mut src = 0;
            for &p in &run.at {
                tower.copy(src, p)?;
                src += p.n;
            }
            let hold = self.store.keep(run.id, run.at.clone());
            let (_, m) = queue.iter_mut().find(|(r, _)| *r == run.req).expect("a request that leaves takes its run along (abandon)");
            m.pics[run.pic].have = Have::Rows(run.at, Some(hold));
            // The same picture at another place of the request, at once: a request whose turn is over then needs nothing more.
            let twins: Vec<usize> = (0..m.pics.len()).filter(|&i| m.pics[i].id == run.id && matches!(m.pics[i].have, Have::Pixels(..))).collect();
            let found = twins.into_iter().filter_map(|i| self.store.get(&run.id).map(|(at, hold)| (i, at, hold))).collect();
            self.settle(m, found);
        }
        tower.mark()?;
        Ok(Seen::Going)
    }

    /// The steps that the pictures of `m` still need. One that the store has by now needs none, and one that the request
    /// holds twice counts once.
    fn steps_left(&self, m: &ReqMedia, tower: &dyn Tower) -> usize {
        let new = |p: &Pic| matches!(p.have, Have::Pixels(..)) && !self.store.kept.contains_key(&p.id);
        let first = |i: usize| !m.pics[..i].iter().any(|q| q.id == m.pics[i].id && new(q));
        m.pics.iter().enumerate().filter(|&(i, p)| new(p) && first(i)).map(|(_, p)| tower.steps(4 * p.tokens())).sum()
    }

    /// Gives the tower the next picture of `queue`, if one needs it. False: no room.
    fn begin_next(&mut self, queue: &mut [(u64, &mut ReqMedia)], tower: &dyn Tower) -> anyhow::Result<bool> {
        // For each request that waits, its steps and whether it is large.
        let need: Vec<Option<(usize, bool)>> = queue
            .iter()
            .map(|(_, m)| (!m.ready()).then(|| self.steps_left(m, tower)).map(|n| (n, n > self.small_steps || m.large && n > 0)))
            .collect();
        let Some(oldest) = need.iter().position(Option::is_some) else { return Ok(true) };
        let first = |large: bool| need.iter().position(|n| n.is_some_and(|n| n.1 == large));
        let first_large = first(true);
        if first_large.is_none() {
            self.passed = 0;
        }
        let passes = |i: usize| first_large.is_some_and(|l| l < i);
        let steps_of = |i: usize| need[i].map_or(0, |n| n.0);
        // The turn goes on. Else the oldest small request, if it is the oldest of all or may still pass. Else the oldest.
        let under_way = self.turn.filter(|t| t.left > 0).and_then(|t| queue.iter().zip(&need).position(|(q, n)| q.0 == t.req && n.is_some()));
        let small = first(false).filter(|&i| !passes(i) || self.passed + steps_of(i) <= self.pass_steps);
        let mut i = under_way.or(small).unwrap_or(oldest);
        let (req, m) = &mut queue[i];
        let mut begun = self.start(*req, m, i > oldest)?;
        let next_best = !begun && i > oldest;
        #[cfg(test)]
        let next_best = next_best && !self.passer_stops;
        if next_best {
            // A request that passes others must not stop them, nor cost one of them its place for want of room.
            i = oldest;
            let (req, m) = &mut queue[i];
            begun = self.start(*req, m, false)?;
        }
        if !begun {
            return Ok(false);
        }
        // Without a run the store had the pictures.
        let Some(run) = &self.run else { return Ok(true) };
        let (req, steps) = (run.req, tower.steps(4 * run.id.h as usize * run.id.w as usize));
        let turn = match self.turn {
            Some(t) if t.req == req && t.left > 0 => t,
            _ if need[i].is_some_and(|n| n.1) => {
                self.passed = 0;
                queue[i].1.large = true;
                Turn { req, large: true, left: self.pass_steps }
            }
            _ => {
                // All its pictures count now, because the request is finished before another one begins.
                if passes(i) {
                    self.passed += steps_of(i);
                }
                Turn { req, large: false, left: steps_of(i) }
            }
        };
        self.turn = Some(Turn { left: turn.left.saturating_sub(steps), ..turn });
        self.began = Some(Began { req, steps, large: turn.large });
        Ok(true)
    }

    /// Gives the tower the next picture of a request, or finds that the store has them all by now. False: no room.
    /// `passes`: older requests wait. Without room the request then stays as it was. If it kept a hold on rows that it found,
    /// it could be the one that must give way to an older request.
    fn start(&mut self, req: u64, m: &mut ReqMedia, passes: bool) -> anyhow::Result<bool> {
        // Another request may have brought a picture in the meantime, or the same request may hold it twice.
        let mut found: Vec<(usize, Vec<Part>, Hold)> = Vec::new();
        for (i, p) in m.pics.iter().enumerate() {
            if matches!(p.have, Have::Pixels(..))
                && let Some((there, hold)) = self.store.get(&p.id)
            {
                found.push((i, there, hold));
            }
        }
        // Room for all the others at once: two requests that each wait for the other's rows would wait for ever.
        let mut want: Vec<usize> = Vec::new();
        for (i, p) in m.pics.iter().enumerate() {
            let twin = |q: &Pic| q.id == p.id && matches!(q.have, Have::Pixels(_, _, Some(_)));
            if matches!(p.have, Have::Pixels(_, _, None))
                && !found.iter().any(|f| f.0 == i)
                && !want.iter().any(|&j| m.pics[j].id == p.id)
                && !m.pics.iter().any(twin)
            {
                want.push(i);
            }
        }
        if !passes {
            self.settle(m, std::mem::take(&mut found));
        }
        if !want.is_empty() {
            let Some(room) = self.store.reserve(&want.iter().map(|&i| m.pics[i].tokens()).collect::<Vec<_>>()) else { return Ok(false) };
            for (i, part) in want.into_iter().zip(room) {
                if let Have::Pixels(_, _, at) = &mut m.pics[i].have {
                    *at = Some(part);
                }
            }
        }
        self.settle(m, found);
        let Some(pic) = m.pics.iter().position(|p| matches!(p.have, Have::Pixels(_, _, Some(_)))) else { return Ok(true) };
        let p = &mut m.pics[pic];
        let Have::Pixels(rgb, bytes, Some(at)) = std::mem::replace(&mut p.have, Have::Running) else { unreachable!() };
        #[cfg(test)]
        {
            self.runs += 1;
        }
        dgx_server::pictures::PICTURES_READ_TOTAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (done, made) = oneshot::channel();
        let job = Job { rgb, bytes: bytes.clone(), w: SIDE * p.id.w as usize, h: SIDE * p.id.h as usize, done };
        anyhow::ensure!(self.jobs.send(job).is_ok(), "the thread that prepares pictures has ended");
        self.run = Some(Run { req, pic, id: p.id, at, bytes: Some(bytes), stage: Stage::Patches(made) });
        Ok(true)
    }

    /// The request takes the rows that the store has for these of its pictures. Room that it had for them goes back.
    fn settle(&mut self, m: &mut ReqMedia, found: Vec<(usize, Vec<Part>, Hold)>) {
        for (i, there, hold) in found {
            if let Have::Pixels(_, _, Some(at)) = std::mem::replace(&mut m.pics[i].have, Have::Rows(there, Some(hold))) {
                self.store.give(at);
            }
        }
    }

    /// The tower's run ends if it is for `req`.
    fn abandon(&mut self, req: u64, tower: &mut dyn Tower) {
        if let Some(run) = self.run.take_if(|r| r.req == req) {
            if matches!(run.stage, Stage::Steps) {
                tower.abandon();
            }
            self.store.give(run.at);
        }
    }

    /// After a device error: no picture has rows, and none is on its way. Every request with pictures has ended.
    pub fn reset(&mut self, tower: &mut dyn Tower) {
        if self.run.take().is_some_and(|r| matches!(r.stage, Stage::Steps)) {
            tower.abandon();
        }
        (self.turn, self.passed) = (None, 0);
        self.store.clear();
    }

    /// Request `req` ends before its pictures are ready: its run and its room go back.
    pub fn drop_request(&mut self, req: u64, m: &mut ReqMedia, tower: &mut dyn Tower) {
        self.abandon(req, tower);
        for p in &mut m.pics {
            if let Have::Pixels(_, _, at) = &mut p.have
                && let Some(at) = at.take()
            {
                self.store.give(at);
            }
        }
    }
}

/// Which request must give way when the oldest one that waits for the tower finds no room ([`Seen::NoRoom`]).
/// `reading`: a request that waits for a lane, or whose prompt is read, holds rows, and will give them back. `holds`: for
/// each request that waits for the tower, oldest first, whether it holds rows. None: wait. The room is as large as the
/// context, so a request alone always fits. What is in its way is then a request behind it, or a request that a route
/// still prepares: that one arrives here or ends, because the wait for host memory has a limit.
pub(crate) fn gives_way(reading: bool, holds: &[bool]) -> Option<usize> {
    if reading {
        return None;
    }
    holds.iter().rposition(|&h| h).filter(|&i| i > 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tests of the order have limits and a step rule of their own, so that they check the same thing for every encoder:
    /// those of Qwen's encoder.
    const SMALL: usize = 166;
    const PASS: usize = 332;

    fn step_rule(patches: usize, step_rows: usize) -> usize {
        match patches.div_ceil(step_rows) {
            0 | 1 => 29,
            chunks => 83 * chunks,
        }
    }

    /// A tower whose runs take `len` steps, or with `len` 0 as many as [`step_rule`] says at `step_rows` patches a step.
    #[derive(Default)]
    struct Fake {
        len: usize,
        step_rows: usize,
        left: Option<usize>,
        begun: Vec<(u32, u32, u16)>,
        /// The patches of the last picture.
        patches: Vec<u16>,
        copies: Vec<(usize, Part)>,
        steps: usize,
        /// Batches marked and not finished; the most there were.
        queued: usize,
        most: usize,
        in_batch: usize,
        largest: usize,
        abandoned: usize,
        busy_upload: bool,
        refuse: bool,
    }

    impl Tower for Fake {
        fn steps(&self, patches: usize) -> usize {
            if self.len > 0 { self.len } else { step_rule(patches, self.step_rows) }
        }
        fn ready(&mut self) -> anyhow::Result<bool> {
            Ok(!self.busy_upload)
        }
        fn begin(&mut self, p: &[u16], h: u32, w: u32) -> anyhow::Result<()> {
            anyhow::ensure!(!self.refuse, "no");
            assert!(self.left.is_none(), "a run began over another");
            self.left = Some(self.steps((h * w) as usize));
            self.begun.push((h, w, p[0]));
            self.patches = p.to_vec();
            Ok(())
        }
        fn step(&mut self) -> anyhow::Result<bool> {
            let l = self.left.as_mut().expect("a step without a run");
            *l -= 1;
            (self.steps, self.in_batch) = (self.steps + 1, self.in_batch + 1);
            self.largest = self.largest.max(self.in_batch);
            Ok(*l > 0)
        }
        fn copy(&mut self, src: usize, to: Part) -> anyhow::Result<()> {
            assert_eq!(self.left, Some(0), "rows of an unfinished run");
            self.copies.push((src, to));
            Ok(())
        }
        fn mark(&mut self) -> anyhow::Result<()> {
            if self.left == Some(0) {
                self.left = None;
            }
            (self.queued, self.in_batch) = (self.queued + 1, 0);
            self.most = self.most.max(self.queued);
            Ok(())
        }
        fn queued(&mut self) -> anyhow::Result<usize> {
            Ok(self.queued)
        }
        fn abandon(&mut self) {
            self.left = None;
            self.abandoned += 1;
        }
    }

    fn id(k: u8, h: u32, w: u32) -> PictureId {
        PictureId { digest: [k; 32], h, w }
    }

    fn first(rgb: &[u8], w: usize, h: usize) -> Result<Vec<u16>, String> {
        assert_eq!(rgb.len(), 3 * w * h);
        match rgb[0] {
            255 => Err("bad pixels".into()),
            254 => panic!("a fault while a picture is prepared"),
            k => Ok(vec![k as u16]),
        }
    }

    /// A request with these pictures, one text token between them and one at the end.
    fn request(s: &mut Sight, bytes: &Arc<HostBytes>, ids: &[PictureId]) -> Result<Box<ReqMedia>, EngineEvent> {
        let (mut start, mut list) = (1, Vec::new());
        for &id in ids {
            let n = (id.h * id.w) as usize;
            let pixels = match s.store.index.hold(&id) {
                Some(h) => Pixels::Held(h),
                None => Pixels::New(vec![id.digest[0]; TOKEN_BYTES * n], bytes.clone()),
            };
            list.push(PictureInput { start, id, pixels });
            start += n + 1;
        }
        ReqMedia::new(&vec![5; start + 1], list, Some(&mut s.store)).map(|m| m.unwrap())
    }

    fn bytes() -> Arc<HostBytes> {
        let rt = tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap();
        rt.block_on(dgx_server::pictures::HostBudget::new(1 << 20).take(1, std::time::Duration::from_secs(1))).unwrap()
    }

    fn sight(rows: usize) -> Sight {
        Sight::new(rows, Arc::default(), first).unwrap()
    }

    /// Calls `advance` until it wants something or the queue's first request is ready. The GPU finishes one batch a call.
    fn run(s: &mut Sight, t: &mut Fake, queue: &mut [(u64, &mut ReqMedia)], idle: bool) -> Seen {
        for _ in 0..2_000_000 {
            if queue[0].1.ready() {
                return Seen::Going;
            }
            let seen = s.advance(queue, t, idle).unwrap();
            if seen != Seen::Going {
                return seen;
            }
            t.queued = t.queued.saturating_sub(1);
            std::thread::yield_now();
        }
        panic!("the picture never got ready");
    }

    /// Rows free, kept and leaving are the whole store, with no row twice.
    fn whole(s: &Store, rows: usize, elsewhere: &[Part]) {
        let mut all: Vec<Part> = s.free.0.iter().map(|(&row0, &n)| Part { row0, n }).collect();
        all.extend(s.kept.values().flat_map(|k| k.at.iter().copied()));
        all.extend(s.leaving.iter().flat_map(|l| l.0.iter().copied()));
        all.extend(elsewhere);
        all.sort_unstable_by_key(|p| p.row0);
        let end = all.iter().fold(0, |at, p| {
            assert_eq!(p.row0, at, "a gap or a row twice: {all:?}");
            at + p.n
        });
        assert_eq!(end, rows);
    }

    #[test]
    fn parts_join_when_they_come_back() {
        let mut f = Free(BTreeMap::from([(0, 100)]));
        let (a, b, c) = (f.take(30), f.take(30), f.take(30));
        f.give(a[0]);
        f.give(c[0]);
        assert_eq!((f.0.len(), f.left()), (2, 70));
        let split = f.take(50);
        assert_eq!(split, [Part { row0: 0, n: 30 }, Part { row0: 60, n: 20 }]);
        f.give(b[0]);
        split.into_iter().for_each(|p| f.give(p));
        assert_eq!(f.0, BTreeMap::from([(0, 100)]));
    }

    #[test]
    fn a_new_picture_runs_once_and_the_next_request_with_it_needs_no_run() {
        let (mut s, b) = (sight(1000), bytes());
        let mut t = Fake { len: 29, ..Fake::default() };
        // The same picture twice, and one of another size between them.
        let (x, y) = (id(1, 8, 8), id(2, 4, 16));
        let mut m = request(&mut s, &b, &[x, y, x]).unwrap();
        assert_eq!(run(&mut s, &mut t, &mut [(7, &mut m)], false), Seen::Going);
        assert_eq!(t.begun, [(16, 16, 1), (8, 32, 2)]);
        assert_eq!((t.steps, t.largest, t.most), (58, 1, 1), "beside decoding: one step a batch, one batch at a time");
        let l = m.lane();
        assert_eq!(l.rows.iter().map(|r| (r.start, r.n)).collect::<Vec<_>>(), [(1, 64), (66, 64), (131, 64)]);
        assert!(l.rows[0].row0 == l.rows[2].row0 && l.rows[0].row0 != l.rows[1].row0);
        assert_eq!(l.plan.rows.len(), 195);
        assert!(m.key[1] != m.key[66] && m.key[1..65] == m.key[131..195] && m.key[0] == 5);
        m.release();
        assert!(!m.holds_rows());
        let again = request(&mut s, &b, &[y]).unwrap();
        assert!(again.ready() && !s.busy());
        assert_eq!(again.lane().rows[0].row0, l.rows[1].row0);
        whole(&s.store, 1000, &[]);
    }

    #[test]
    fn an_idle_gpu_gets_larger_batches() {
        let (mut s, b) = (sight(1000), bytes());
        let mut t = Fake { len: 29, ..Fake::default() };
        let mut m = request(&mut s, &b, &[id(1, 8, 8)]).unwrap();
        assert_eq!(run(&mut s, &mut t, &mut [(7, &mut m)], true), Seen::Going);
        assert_eq!((t.steps, t.largest), (29, IDLE_STEPS));
        // A GPU that finishes nothing gets no more than two batches.
        let mut t = Fake { len: 29, ..Fake::default() };
        let mut m = request(&mut s, &b, &[id(2, 8, 8)]).unwrap();
        while t.most < 2 {
            s.advance(&mut [(8, &mut m)], &mut t, true).unwrap();
        }
        for _ in 0..100 {
            s.advance(&mut [(8, &mut m)], &mut t, true).unwrap();
        }
        assert_eq!((t.most, t.steps), (2, 2 * IDLE_STEPS));
        // What a request that comes now has to wait for: Muse's steps are longer, so there are fewer.
        assert_eq!(t.steps, if cfg!(dgx_muse) { 4 } else { 8 });
    }

    #[test]
    fn beside_decoding_there_is_one_batch_of_as_many_steps_as_set() {
        assert_eq!(sight(8).steps_per_round, 1, "the default is one step");
        for n in 1..=4 {
            let (mut s, b) = (sight(1000), bytes());
            s.steps_per_round = n;
            let mut t = Fake { len: 29, ..Fake::default() };
            let mut m = request(&mut s, &b, &[id(1, 8, 8)]).unwrap();
            assert_eq!(run(&mut s, &mut t, &mut [(7, &mut m)], false), Seen::Going);
            assert_eq!((t.steps, t.largest, t.most), (29, n, 1));
            // A GPU that finishes nothing gets no second batch.
            let mut t = Fake { len: 29, ..Fake::default() };
            let mut m = request(&mut s, &b, &[id(2, 8, 8)]).unwrap();
            while t.steps == 0 {
                s.advance(&mut [(8, &mut m)], &mut t, false).unwrap();
            }
            for _ in 0..100 {
                s.advance(&mut [(8, &mut m)], &mut t, false).unwrap();
            }
            assert_eq!((t.most, t.steps), (1, n));
        }
    }

    /// The usual screenshots, from the resize and the step count that the server uses. The table is in the plan and the report.
    #[cfg(not(dgx_muse))]
    #[test]
    fn which_screenshots_are_small() {
        use dgx_engine::vision::step_count;
        use dgx_server::vision::{DEFAULT_MAX_IMAGE_PIXELS, FACTOR, MIN_PIXELS, PATCH, smart_resize};
        for (w, h, patches, steps) in [(1920, 1080, 8160, 166), (2560, 1440, 14_400, 332), (2880, 1800, 20_160, 415), (3840, 2160, 32_640, 664)] {
            let (rh, rw) = smart_resize(h, w, FACTOR, MIN_PIXELS, DEFAULT_MAX_IMAGE_PIXELS).unwrap();
            let p = (rh / PATCH * (rw / PATCH)) as usize;
            // dgx-serve-cuda's STEP_ROWS.
            let n = step_count(p, 4096);
            println!("{w} x {h}: read as {rw} x {rh}, {p} patches, {n} steps, {}", if n <= SMALL_STEPS { "small" } else { "large" });
            assert_eq!((p, n), (patches, steps), "{w} x {h}");
        }
        assert_eq!((SMALL_STEPS, PASS_STEPS), (SMALL, PASS), "the tests of the order use the server's limits");
        assert!((1..200).all(|n| step_rule(4 * n, 4) == step_count(4 * n, 4)), "and its step rule");
    }

    /// The steps of the usual pictures, from the resize and the step count that the server uses, and what they make small.
    #[cfg(dgx_muse)]
    #[test]
    fn which_requests_are_small() {
        use dgx_engine::vision::step_count;
        use dgx_server::vision::{DEFAULT_MAX_IMAGE_PIXELS, FACTOR, MIN_PIXELS, PATCH, smart_resize};
        let steps = |w, h| {
            let (rh, rw) = smart_resize(h, w, FACTOR, MIN_PIXELS, DEFAULT_MAX_IMAGE_PIXELS).unwrap();
            let p = (rh / PATCH * (rw / PATCH)) as usize;
            (p, step_count(p, 4096))
        };
        for (w, h, patches, n) in [(560, 280, 800, 52), (1920, 1080, 10_764, 78), (2560, 1440, 16_320, 104), (3840, 2160, 16_320, 104), (1792, 1792, 16_384, 104)] {
            assert_eq!(steps(w, h), (patches, n), "{w} x {h}");
        }
        assert!((1..=16_384).all(|p| step_count(p, 4096) <= SMALL_STEPS), "one picture alone is small");
        assert!(2 * step_count(8192, 4096) <= SMALL_STEPS && step_count(8192, 4096) + steps(1920, 1080).1 > SMALL_STEPS);
        assert_eq!(PASS_STEPS, 2 * SMALL_STEPS);
    }

    struct Rnd(u64);

    impl Rnd {
        fn new(seed: u64) -> Self {
            Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
        }
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 11) % n as u64) as usize
        }
    }

    /// Steps of a request whose pictures have these sizes in tokens, on a tower with 4 patches (one token) a step: 29 for one
    /// token, else 83 for each. So 2 is as long as a Full HD screenshot, 12 as a picture of 12 megapixels.
    fn cost(pics: &[u32]) -> usize {
        pics.iter().map(|&n| step_rule(4 * n as usize, 4)).sum()
    }

    /// The schedule with the tests' limits.
    fn ordered(rows: usize) -> Sight {
        Sight { small_steps: SMALL, pass_steps: PASS, ..sight(rows) }
    }

    /// Requests that wait for the tower beside decoding, with room for all of them.
    struct Line {
        s: Sight,
        t: Fake,
        b: Arc<HostBytes>,
        seeing: Vec<(u64, Box<ReqMedia>)>,
        /// The pictures of each request that has arrived; its number is its place here.
        all: Vec<Vec<u32>>,
        /// Each picture that began, and the steps done before it.
        began: Vec<(Began, usize)>,
        made: u64,
    }

    impl Line {
        fn new() -> Self {
            let t = Fake { step_rows: 4, ..Fake::default() };
            Self { s: ordered(1 << 16), t, b: bytes(), seeing: Vec::new(), all: Vec::new(), began: Vec::new(), made: 0 }
        }

        fn arrive(&mut self, pics: &[u32]) -> usize {
            let mut ids = Vec::new();
            for &w in pics {
                self.made += 1;
                let mut digest = [1; 32];
                digest[1..9].copy_from_slice(&self.made.to_le_bytes());
                ids.push(PictureId { digest, h: 1, w });
            }
            let m = request(&mut self.s, &self.b, &ids).unwrap();
            self.seeing.push((self.all.len() as u64, m));
            self.all.push(pics.to_vec());
            self.all.len() - 1
        }

        /// One step more. False: no request waits.
        fn go(&mut self) -> bool {
            self.seeing.retain(|(_, m)| !m.ready());
            if self.seeing.is_empty() {
                return false;
            }
            let before = self.t.steps;
            while self.t.steps == before {
                let mut q: Vec<(u64, &mut ReqMedia)> = self.seeing.iter_mut().map(|(r, m)| (*r, &mut **m)).collect();
                assert_eq!(self.s.advance(&mut q, &mut self.t, false).unwrap(), Seen::Going);
                if let Some(b) = self.s.began.take() {
                    self.began.push((b, before));
                }
                self.t.queued = 0;
                std::thread::yield_now();
            }
            true
        }

        fn large(&self, req: usize) -> bool {
            cost(&self.all[req]) > SMALL
        }

        fn has_begun(&self, req: usize) -> bool {
            self.began.iter().any(|b| b.0.req == req as u64)
        }

        /// For each picture that began, whether a turn of a large request starts with it. Worked out here from the order and
        /// the sizes, not from what the schedule says about itself.
        fn turns(&self) -> Vec<bool> {
            let mut now: Option<(u64, usize)> = None;
            let mut out = Vec::new();
            for (b, _) in &self.began {
                let goes_on = matches!(now, Some((req, had)) if req == b.req && had < PASS);
                let large = self.large(b.req as usize);
                out.push(large && !goes_on);
                now = large.then(|| (b.req, if goes_on { now.unwrap().1 } else { 0 } + b.steps));
            }
            out
        }
    }

    /// Mark C1, over random arrivals: once a small request is here, at most one turn of a large one starts before it, if it and
    /// the small ones in front that have not begun need at most PASS. Gives the number of such requests, and the longest
    /// wait in steps of those and of the small ones with more in front.
    fn small_ones_wait_for_one_turn(l: &mut Line, seed: u64) -> Result<(usize, usize, usize), String> {
        let mut r = Rnd::new(seed);
        // Request, pictures begun and steps done when it came, whether the mark covers it.
        let mut came: Vec<(usize, usize, usize, bool)> = Vec::new();
        l.arrive(&[12]);
        l.arrive(&[12]);
        while l.all.len() < 40 || !l.seeing.is_empty() {
            if l.all.len() < 40 && r.below(240) == 0 {
                let kinds: [&[u32]; 9] = [&[1], &[2], &[1, 1], &[1, 1, 1, 1, 1], &[3], &[12], &[16], &[1; 12], &[2, 2, 2]];
                let small = r.below(3) > 0;
                let req = l.arrive(kinds[if small { r.below(4) } else { 4 + r.below(5) }]);
                assert_eq!(small, !l.large(req));
                if small {
                    let front: usize = l.seeing.iter().map(|s| s.0 as usize).filter(|&q| !l.large(q) && !l.has_begun(q)).map(|q| cost(&l.all[q])).sum();
                    came.push((req, l.began.len(), l.t.steps, front <= PASS));
                }
            }
            if !l.go() && l.all.len() < 40 {
                l.arrive(&[12]);
            }
        }
        let turns = l.turns();
        let (mut covered, mut longest, mut longest_behind) = (0, 0, 0);
        for (req, from, steps, in_mark) in came {
            let at = l.began.iter().position(|b| b.0.req == req as u64).expect("every request had its turn");
            let (before, wait) = (turns[from..at].iter().filter(|&&t| t).count(), l.began[at].1 - steps);
            if !in_mark {
                longest_behind = longest_behind.max(wait);
                continue;
            }
            (covered, longest) = (covered + 1, longest.max(wait));
            if before > 1 {
                return Err(format!("seed {seed}: {before} turns of large requests before request {req}"));
            }
        }
        Ok((covered, longest, longest_behind))
    }

    #[test]
    fn a_small_request_waits_for_one_large_turn_at_most() {
        let (mut covered, mut longest, mut behind) = (0, 0, 0);
        for seed in 0..40 {
            let mut l = Line::new();
            let (c, w, b) = small_ones_wait_for_one_turn(&mut l, seed).unwrap();
            (covered, longest, behind) = (covered + c, longest.max(w), behind.max(b));
            // Mark C3: nobody passes a request of its own class.
            for large in [false, true] {
                let mut order: Vec<u64> = l.began.iter().map(|b| b.0.req).filter(|&q| l.large(q as usize) == large).collect();
                order.dedup();
                let mut sorted = order.clone();
                sorted.sort_unstable();
                sorted.dedup();
                assert_eq!(order, sorted, "seed {seed}, large {large}");
            }
        }
        println!("{covered} small requests in the mark, the longest wait {longest} steps; with more small ones in front {behind} steps");
        assert!(covered > 300, "only {covered}");
        // The control: without small requests going first, the mark is missed.
        let missed = (0..40).filter(|&seed| {
            let mut l = Line::new();
            l.s.small_steps = 0;
            small_ones_wait_for_one_turn(&mut l, seed).is_err()
        });
        assert!(missed.count() > 0, "the mark holds without the rule");
    }

    /// Mark C2: small requests without end, and four turns of large ones. Before each turn at most PASS go to small ones.
    fn large_ones_have_their_turns(l: &mut Line, seed: u64) -> Result<(), String> {
        let mut r = Rnd::new(seed);
        let larges: [&[u32]; 3] = [&[12], &[12, 12], &[3]];
        larges.iter().for_each(|p| _ = l.arrive(p));
        let own: usize = larges.iter().map(|p| cost(p)).sum();
        while l.t.steps < own + 4 * PASS {
            while l.seeing.iter().filter(|s| !l.large(s.0 as usize)).count() < 4 {
                let small: [&[u32]; 3] = [&[1], &[2], &[1, 1, 1]];
                l.arrive(small[r.below(3)]);
            }
            l.go();
        }
        let (mut passed, mut turns) = (0, 0);
        for ((b, _), turn) in l.began.iter().zip(l.turns()) {
            if turn {
                (passed, turns) = (0, turns + 1);
            } else if !l.large(b.req as usize) && turns < 4 {
                passed += b.steps;
                if passed > PASS {
                    return Err(format!("seed {seed}: {passed} steps of small requests before turn {}", turns + 1));
                }
            }
        }
        if turns == 4 { Ok(()) } else { Err(format!("seed {seed}: {turns} turns of 4")) }
    }

    #[test]
    fn small_requests_without_end_do_not_stop_the_large_ones() {
        for seed in 0..20 {
            large_ones_have_their_turns(&mut Line::new(), seed).unwrap();
            // The control: without the limit the large ones never have a turn.
            let mut l = Line::new();
            l.s.pass_steps = usize::MAX;
            assert!(large_ones_have_their_turns(&mut l, seed).is_err());
        }
    }

    /// Mark C4: with one class alone, each request in the order of its arrival, picture after picture, as before v1.12.
    #[test]
    fn requests_of_one_class_alone_keep_their_order() {
        let small: [&[u32]; 4] = [&[2], &[1, 1, 1], &[1], &[1, 1, 1, 1, 1]];
        let large: [&[u32]; 4] = [&[12], &[1; 14], &[2, 2, 2], &[16, 3]];
        for (kinds, is_large) in [(small, false), (large, true)] {
            let mut l = Line::new();
            let (mut want, mut at) = (Vec::new(), 0);
            for (req, pics) in kinds.iter().chain(&kinds).enumerate() {
                assert_eq!(l.arrive(pics), req);
                assert_eq!(l.large(req), is_large);
                for &n in *pics {
                    want.push((Began { req: req as u64, steps: cost(&[n]), large: is_large }, at));
                    at += cost(&[n]);
                }
            }
            while l.go() {}
            assert_eq!((&l.began, l.t.steps), (&want, at));
        }
    }

    /// Mark C5: small and large requests in a store that one large request nearly fills, with shared pictures and cancels.
    /// Every request ends, no row is lost or given twice, and none is refused after it has begun. Gives the requests that were
    /// refused, and the times that a small one went before an older large one.
    fn a_full_store(seed: u64, passer_stops: bool) -> Result<(usize, usize), String> {
        const ROWS: usize = 24;
        let (mut r, b) = (Rnd::new(seed), bytes());
        let (mut s, mut t) = (ordered(ROWS), Fake { step_rows: 4, ..Fake::default() });
        s.passer_stops = passer_stops;
        let (mut seeing, mut reading): (Vec<(u64, Box<ReqMedia>)>, Vec<Box<ReqMedia>>) = Default::default();
        let (mut next, mut begun): (u64, Vec<u64>) = (0, Vec::new());
        let (mut refused, mut passed, mut last, mut still) = (0, 0, (0, 0, 0), 0);
        while next < 60 || !seeing.is_empty() || !reading.is_empty() {
            if next < 60 && seeing.len() < 6 && r.below(200) == 0 {
                let kinds: [&[u32]; 8] = [&[1], &[2], &[1, 1], &[1, 1, 1, 1], &[16, 5], &[12, 3], &[16], &[3, 3, 3]];
                // Six pictures of each size, so that requests share some.
                let ids: Vec<PictureId> = kinds[r.below(8)].iter().map(|&w| id((6 * w as usize + r.below(6)) as u8, 1, w)).collect();
                seeing.push((next, request(&mut s, &b, &ids).map_err(|e| format!("{e:?}"))?));
                next += 1;
            }
            let waits = matches!(&s.run, Some(r) if matches!(r.stage, Stage::Patches(_)));
            if !waits && r.below(20_000) == 0 && !seeing.is_empty() {
                let (req, mut m) = seeing.remove(r.below(seeing.len()));
                s.drop_request(req, &mut m, &mut t);
            }
            let before = s.passed;
            let mut q: Vec<(u64, &mut ReqMedia)> = seeing.iter_mut().map(|(r, m)| (*r, &mut **m)).collect();
            match s.advance(&mut q, &mut t, r.below(2) == 0).unwrap() {
                Seen::Going => {}
                Seen::Failed(..) => return Err("nothing fails here".into()),
                Seen::NoRoom => {
                    let holds: Vec<bool> = seeing.iter().map(|(_, m)| m.holds_rows()).collect();
                    if let Some(i) = gives_way(!reading.is_empty(), &holds) {
                        let (req, mut m) = seeing.remove(i);
                        if begun.contains(&req) {
                            return Err(format!("seed {seed}: request {req} is refused after it has begun"));
                        }
                        s.drop_request(req, &mut m, &mut t);
                        refused += 1;
                    }
                }
            }
            passed += (s.passed > before) as usize;
            begun.extend(s.began.take().map(|b| b.req));
            t.queued = t.queued.saturating_sub(r.below(2));
            while let Some(i) = seeing.iter().position(|(_, m)| m.ready()) {
                reading.push(seeing.remove(i).1);
            }
            if !reading.is_empty() && r.below(100) == 0 {
                reading.remove(0).release();
            }
            let mut out: Vec<Part> = s.run.iter().flat_map(|r| r.at.clone()).collect();
            for (_, m) in &seeing {
                out.extend(m.pics.iter().filter_map(|p| if let Have::Pixels(_, _, Some(at)) = &p.have { Some(at.clone()) } else { None }).flatten());
            }
            whole(&s.store, ROWS, &out);
            // Turns that wait for the helper thread do not count: they take as long as the machine likes.
            let now = (t.steps, next, seeing.len() + reading.len());
            still = if now != last { 0 } else { still + !waits as usize };
            last = now;
            if still > 50_000 {
                return Err(format!("seed {seed}: stuck with {} requests", seeing.len()));
            }
        }
        Ok((refused, passed))
    }

    #[test]
    fn a_small_request_that_goes_first_costs_nobody_a_refusal() {
        let (mut refused, mut passed) = (0, 0);
        for seed in 0..40 {
            let (r, p) = a_full_store(seed, false).unwrap();
            (refused, passed) = (refused + r, passed + p);
        }
        println!("{passed} times a small request went before an older large one; {refused} requests refused, none after it had begun");
        assert!(passed > 40 && refused > 0, "the store was never short: {passed} passed, {refused} refused");
        // The control: when a small request without room stops the line, requests wait for ever or are refused.
        // The helper thread's timing changes the sequence, so 40 seeds can all go well. It stops at the first that does not.
        assert!((0..1000).any(|seed| a_full_store(seed, true).is_err()), "the mark holds without the rule");
    }

    #[test]
    fn the_oldest_unused_picture_leaves_first_and_a_held_one_stays() {
        let (mut s, b) = (sight(192), bytes());
        let mut t = Fake { len: 1, ..Fake::default() };
        let ids = [1, 2, 3, 4].map(|k| id(k, 8, 8));
        let mut held = request(&mut s, &b, &[ids[0]]).unwrap();
        run(&mut s, &mut t, &mut [(1, &mut held)], true);
        for (req, x) in [(2, ids[1]), (3, ids[2])] {
            let mut m = request(&mut s, &b, &[x]).unwrap();
            run(&mut s, &mut t, &mut [(req, &mut m)], true);
        }
        // The second is used again, so the third is the oldest that nothing holds.
        drop(request(&mut s, &b, &[ids[1]]).unwrap());
        let mut m = request(&mut s, &b, &[ids[3]]).unwrap();
        run(&mut s, &mut t, &mut [(4, &mut m)], true);
        assert_eq!(ids.map(|x| s.store.kept.contains_key(&x)), [true, true, false, true]);
        // No room for two: nothing is dropped for a request that does not fit anyway.
        let mut big = request(&mut s, &b, &[id(9, 8, 16)]).unwrap();
        assert_eq!(run(&mut s, &mut t, &mut [(5, &mut big)], true), Seen::NoRoom);
        assert_eq!(s.store.kept.len(), 3);
        held.release();
        assert_eq!(run(&mut s, &mut t, &mut [(5, &mut big)], true), Seen::Going);
        assert_eq!(big.lane().rows.iter().map(|r| r.n).sum::<usize>(), 128);
        whole(&s.store, 192, &[]);
    }

    #[test]
    fn a_request_that_leaves_gives_everything_back() {
        use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
        /// Whether the helper thread may deliver. In stage 0 it does so only after the request has left: `advance` looks for
        /// the patches in the same call that asks for them, and a fast thread would already have begun the run.
        static DELIVERS: AtomicBool = AtomicBool::new(false);
        fn when_let(rgb: &[u8], w: usize, h: usize) -> Result<Vec<u16>, String> {
            while !DELIVERS.load(SeqCst) {
                std::thread::yield_now();
            }
            first(rgb, w, h)
        }
        for stage in 0..3 {
            DELIVERS.store(stage > 0, SeqCst);
            let (mut s, b) = (Sight::new(300, Arc::default(), when_let).unwrap(), bytes());
            let mut t = Fake { len: 9, busy_upload: stage == 1, ..Fake::default() };
            let mut m = request(&mut s, &b, &[id(1, 8, 8), id(2, 8, 8)]).unwrap();
            s.advance(&mut [(1, &mut m)], &mut t, false).unwrap();
            while stage == 1 && !matches!(s.run.as_ref().unwrap().stage, Stage::Begin(_)) || stage == 2 && t.steps < 3 {
                s.advance(&mut [(1, &mut m)], &mut t, false).unwrap();
                t.queued = 0;
            }
            s.drop_request(1, &mut m, &mut t);
            drop(m);
            assert!(!s.busy());
            assert_eq!((t.abandoned, s.store.free.left()), ((stage == 2) as usize, 300), "stage {stage}");
            DELIVERS.store(true, SeqCst);
            // The next picture is not taken for the dropped one, whose patches may still arrive.
            t.busy_upload = false;
            let mut n = request(&mut s, &b, &[id(3, 4, 4)]).unwrap();
            assert_eq!(run(&mut s, &mut t, &mut [(2, &mut n)], false), Seen::Going);
            assert_eq!(t.begun.last(), Some(&(8, 8, 3)));
            whole(&s.store, 300, &[]);
        }
    }

    #[test]
    fn pictures_of_requests_that_left_do_not_pile_up() {
        /// Patches of 64 MiB, after a while.
        fn slow(_: &[u8], _: usize, _: usize) -> Result<Vec<u16>, String> {
            std::thread::sleep(std::time::Duration::from_millis(40));
            Ok(vec![1; 32 << 20])
        }
        let anonymous_mib = || {
            let s = std::fs::read_to_string("/proc/self/status").unwrap();
            let l = s.lines().find(|l| l.starts_with("RssAnon")).unwrap();
            l.split_whitespace().nth(1).unwrap().parse::<u64>().unwrap() >> 10
        };
        let (mut s, b) = (Sight::new(300, Arc::default(), slow).unwrap(), bytes());
        let mut t = Fake { len: 9, ..Fake::default() };
        let before = anonymous_mib();
        for k in 0..8 {
            let mut m = request(&mut s, &b, &[id(k, 8, 8)]).unwrap();
            s.advance(&mut [(k as u64, &mut m)], &mut t, false).unwrap();
            s.drop_request(k as u64, &mut m, &mut t);
        }
        // Longer than eight pictures take. No other picture comes that could clear away what is left.
        std::thread::sleep(std::time::Duration::from_millis(1500));
        let more = anonymous_mib().saturating_sub(before);
        assert!(more < 160, "{more} MiB stay after eight requests that left");
    }

    #[test]
    fn the_share_of_a_request_that_left_is_kept_until_its_pixels_are_freed() {
        use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
        static BEGUN: AtomicBool = AtomicBool::new(false);
        static GO_ON: AtomicBool = AtomicBool::new(false);
        fn waits(_: &[u8], _: usize, _: usize) -> Result<Vec<u16>, String> {
            BEGUN.store(true, SeqCst);
            while !GO_ON.load(SeqCst) {
                std::thread::yield_now();
            }
            Ok(vec![1])
        }
        let rt = tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap();
        let budget = dgx_server::pictures::HostBudget::new(1 << 20);
        let whole = |ms| rt.block_on(budget.take(1 << 20, std::time::Duration::from_millis(ms)));
        let b = whole(100).unwrap();
        let mut s = Sight::new(300, Arc::default(), waits).unwrap();
        let mut t = Fake { len: 9, ..Fake::default() };
        let mut m = request(&mut s, &b, &[id(1, 8, 8)]).unwrap();
        s.advance(&mut [(1, &mut m)], &mut t, false).unwrap();
        while !BEGUN.load(SeqCst) {
            std::thread::yield_now();
        }
        s.drop_request(1, &mut m, &mut t);
        drop((m, b));
        let early = whole(20).is_some();
        GO_ON.store(true, SeqCst);
        assert!(!early, "the helper thread still had the pixels");
        assert!(whole(10_000).is_some(), "the share never came back");
    }

    #[test]
    fn a_picture_that_cannot_be_prepared_ends_its_request_alone() {
        let (mut s, b) = (sight(300), bytes());
        for (k, refuse, want) in [(255, false, "bad pixels"), (254, false, "preparing the picture failed"), (1, true, "the vision tower refused a picture: no")] {
            let mut t = Fake { len: 9, refuse, ..Fake::default() };
            let mut m = request(&mut s, &b, &[id(k, 8, 8), id(2, 8, 8)]).unwrap();
            assert_eq!(run(&mut s, &mut t, &mut [(1, &mut m)], false), Seen::Failed(1, want.into()));
            s.drop_request(1, &mut m, &mut t);
            assert_eq!(s.store.free.left(), 300);
        }
        let mut t = Fake { len: 9, ..Fake::default() };
        let mut m = request(&mut s, &b, &[id(2, 8, 8)]).unwrap();
        assert_eq!(run(&mut s, &mut t, &mut [(2, &mut m)], false), Seen::Going);
    }

    #[test]
    fn forgotten_rows_stay_with_their_request_and_the_picture_runs_again() {
        let (mut s, b) = (sight(128), bytes());
        let mut t = Fake { len: 2, ..Fake::default() };
        let x = id(1, 8, 8);
        let mut m = request(&mut s, &b, &[x]).unwrap();
        run(&mut s, &mut t, &mut [(1, &mut m)], false);
        s.store.forget(&x);
        s.store.forget(&x);
        whole(&s.store, 128, &[]);
        let mut n = request(&mut s, &b, &[x]).unwrap();
        assert!(!n.ready());
        run(&mut s, &mut t, &mut [(2, &mut n)], false);
        assert_ne!(m.lane().rows[0].row0, n.lane().rows[0].row0);
        // A request that holds the picture twice: both places have its rows at once, so it loses nothing.
        n.release();
        s.store.forget(&x);
        m.release();
        let mut twice = request(&mut s, &b, &[x, x]).unwrap();
        while !matches!(twice.pics[0].have, Have::Rows(..)) {
            s.advance(&mut [(3, &mut twice)], &mut t, false).unwrap();
            t.queued = 0;
        }
        s.store.forget(&x);
        assert_eq!(run(&mut s, &mut t, &mut [(3, &mut twice)], false), Seen::Going);
        whole(&s.store, 128, &[]);
    }

    /// A route has looked a picture up. Before its request arrives, the picture is forgotten (or the store reset) and read
    /// again for another request. The late request gets the new rows, and they stay its own while it waits.
    #[test]
    fn a_late_request_keeps_the_rows_it_was_given() {
        for reset in [false, true] {
            let (mut s, b) = (sight(128), bytes());
            let mut t = Fake { len: 5, ..Fake::default() };
            let (x, y, z) = (id(1, 8, 8), id(2, 8, 8), id(3, 8, 8));
            let mut m = request(&mut s, &b, &[x]).unwrap();
            run(&mut s, &mut t, &mut [(1, &mut m)], false);
            let hold = s.store.index.hold(&x).unwrap();
            drop(m);
            if reset {
                s.reset(&mut t);
            } else {
                s.store.forget(&x);
            }
            let mut m = request(&mut s, &b, &[x]).unwrap();
            run(&mut s, &mut t, &mut [(2, &mut m)], false);
            drop(m);
            let list = vec![PictureInput { start: 1, id: x, pixels: Pixels::Held(hold) }];
            let late = ReqMedia::new(&[5; 66], list, Some(&mut s.store)).unwrap().unwrap();
            let mine = late.lane().rows[0].row0;
            // Two more pictures want room: together with the late request's they do not fit.
            for (req, other) in [(3, y), (4, z)] {
                let mut m = request(&mut s, &b, &[other]).unwrap();
                run(&mut s, &mut t, &mut [(req, &mut m)], false);
                assert!(m.ready() && m.lane().rows[0].row0 != mine, "reset {reset}: another picture has the late request's rows");
            }
            whole(&s.store, 128, &[]);
        }
    }

    /// The same picture keeps its key, also while a request holds it, and no other picture gets that key after a reset.
    #[test]
    fn a_pictures_key_outlives_a_reset() {
        let (mut s, mut t, b) = (sight(300), Fake::default(), bytes());
        let [x, y] = [id(1, 8, 8), id(2, 8, 8)];
        let running = request(&mut s, &b, &[x]).unwrap();
        assert_eq!(request(&mut s, &b, &[x]).unwrap().key, running.key);
        s.reset(&mut t);
        let other = request(&mut s, &b, &[y]).unwrap();
        assert!((1..65).all(|i| other.key[i] != running.key[i]), "every token of the picture differs");
        assert_eq!(request(&mut s, &b, &[x]).unwrap().key, running.key);
    }

    #[test]
    fn a_list_that_does_not_fit_the_prompt_is_an_error() {
        let (mut s, b) = (sight(128), bytes());
        let pic = |start, len| vec![PictureInput { start, id: id(1, 8, 8), pixels: Pixels::New(vec![0; len], b.clone()) }];
        let new = |s: &mut Sight, n: usize, p| ReqMedia::new(&vec![5; n], p, Some(&mut s.store));
        let full = TOKEN_BYTES * 64;
        assert!(new(&mut s, 66, pic(1, full)).unwrap().is_some());
        // The last token must be text: the first round feeds it.
        assert!(matches!(new(&mut s, 65, pic(1, full)), Err(EngineEvent::Error(_))));
        assert!(matches!(new(&mut s, 66, pic(1, full - 1)), Err(EngineEvent::Error(_))));
        assert!(matches!(ReqMedia::new(&[5; 66], pic(1, full), None), Err(EngineEvent::Error(_))));
        assert!(ReqMedia::new(&[5; 66], Vec::new(), None).unwrap().is_none());
        // A hold on rows that the engine forgot before the request arrived.
        let hold = s.store.index.insert(id(1, 8, 8));
        s.store.index.forget(&id(1, 8, 8));
        let late = vec![PictureInput { start: 1, id: id(1, 8, 8), pixels: Pixels::Held(hold) }];
        assert!(matches!(new(&mut s, 66, late), Err(EngineEvent::Unavailable(_))));
    }

    /// From the encoded file to the tower, by the server's own resize and patches: a PNG of 200 x 100 pixels, each quarter in
    /// one colour.
    #[cfg(dgx_muse)]
    #[test]
    fn a_picture_reaches_the_tower_in_the_models_own_cells() {
        use dgx_server::pixels::{ImageSpec, PATCH_VALUES, patches_bf16, resized_rgb};
        use dgx_server::vision::{DEFAULT_MAX_IMAGE_PIXELS, min_pixels};
        const QUARTERS: &str = "\
            89504e470d0a1a0a0000000d49484452000000c80000006408020000004ce4e85c0000012d4944415478daedd2310dc03010 \
            04b09b3377ce1cfe0a88b2fa503800960cc1992c4a998f9a3162892596586289855862892596586221965862892596588825 \
            9658628925166289259658628985586289259658622196586289259658882596586289251662892596586289855862892596 \
            58622196586289259658882596586289251662892596586289855862892596586289a58b5862892596586221965862892596 \
            5834f6194aff0d25b1c4124b2cb1c412cb18b1c4124b2cb1c4422cb1c4124b2cb1104b2cb1c4124b2cc4124b2cb1c4120bb1 \
            c4124b2cb1c4422cb1c4124b2cb1104b2cb1c4124b2cc4124b2cb1c4120bb1c4124b2cb1c4422cb1c4124b2cb1104b2cb1c4 \
            124b2cc4124b2cb1c4120bb1c4124b2cb1c4422cb1c4124b2cb1c432462cb1c4124b2cb1a83c395001fa64fbf2ad00000000 \
            49454e44ae426082 \
            ";
        let hex: Vec<u8> = QUARTERS.bytes().filter(u8::is_ascii_hexdigit).collect();
        let png: Vec<u8> = hex.chunks(2).map(|d| u8::from_str_radix(std::str::from_utf8(d).unwrap(), 16).unwrap()).collect();
        let spec = ImageSpec { width: 200, height: 100, min_pixels: min_pixels(), max_pixels: DEFAULT_MAX_IMAGE_PIXELS };
        let rgb = resized_rgb(&png, &spec).unwrap();
        assert_eq!((rgb.width, rgb.height), (8 * 28, 4 * 28));
        let (mut s, mut t) = (Sight::new(100, Arc::default(), patches_bf16).unwrap(), Fake { len: 3, ..Fake::default() });
        let picture = PictureInput { start: 2, id: id(9, 4, 8), pixels: Pixels::New(rgb.data, bytes()) };
        let mut m = ReqMedia::new(&[5; 35], vec![picture], Some(&mut s.store)).unwrap().unwrap();
        assert_eq!(run(&mut s, &mut t, &mut [(1, &mut m)], true), Seen::Going);
        assert_eq!((t.begun[0].0, t.begun[0].1, t.patches.len()), (8, 16, 8 * 16 * PATCH_VALUES));
        // The four corners: patches go row by row over the picture, colours one after the other within a frame.
        let value = |v: u8| (f32::from(v) - 127.5) / 127.5;
        for (patch, colour) in [(0, [255, 0, 10]), (15, [0, 255, 20]), (7 * 16, [30, 40, 255]), (8 * 16 - 1, [200, 180, 0])] {
            for frame in 0..2 {
                for (c, v) in colour.into_iter().enumerate() {
                    let got = f32::from_bits(u32::from(t.patches[patch * PATCH_VALUES + (3 * frame + c) * 196]) << 16);
                    assert!((got - value(v)).abs() < 0.003, "patch {patch}, frame {frame}, colour {c}: {got}");
                }
            }
        }
        let lane = m.lane();
        assert_eq!(lane.rows.iter().map(|r| (r.start, r.n)).collect::<Vec<_>>(), [(2, 32)]);
        assert_eq!((lane.plan.rows, lane.plan.delta), ((0..34).map(|i| [i; 3]).collect(), 0), "one position for each token");
    }

    #[test]
    fn who_gives_way() {
        assert_eq!(gives_way(true, &[false, true]), None, "a prompt that is read gives its rows back");
        assert_eq!(gives_way(false, &[false, true, true, false]), Some(2), "the youngest that holds rows");
        assert_eq!(gives_way(false, &[true, false]), None, "the oldest never ends for its own rows");
        assert_eq!(gives_way(false, &[false, false]), None, "a request that is not here yet holds them");
    }

    #[test]
    fn a_reset_leaves_an_empty_store_and_the_next_picture_runs() {
        let (mut s, b) = (sight(128), bytes());
        let mut t = Fake { len: 5, ..Fake::default() };
        let (x, y) = (id(1, 8, 8), id(2, 8, 8));
        let mut m = request(&mut s, &b, &[x]).unwrap();
        run(&mut s, &mut t, &mut [(1, &mut m)], false);
        let mut n = request(&mut s, &b, &[y]).unwrap();
        let before = t.steps;
        while t.steps == before {
            s.advance(&mut [(2, &mut n)], &mut t, false).unwrap();
            t.queued = 0;
        }
        // A route has looked the first picture up, and its request arrives after the reset.
        let late = Pixels::Held(s.store.index.hold(&x).unwrap());
        drop((m, n));
        s.reset(&mut t);
        assert_eq!((t.abandoned, s.busy(), s.store.free.left()), (1, false, 128));
        let list = vec![PictureInput { start: 1, id: x, pixels: late }];
        assert!(matches!(ReqMedia::new(&[5; 66], list, Some(&mut s.store)), Err(EngineEvent::Unavailable(_))));
        t.queued = 0;
        let mut m = request(&mut s, &b, &[x]).unwrap();
        assert!(!m.ready());
        assert_eq!(run(&mut s, &mut t, &mut [(3, &mut m)], false), Seen::Going);
        whole(&s.store, 128, &[]);
    }

    /// Many requests over few pictures in a small store, with cancels, forgotten pictures and prompts that are read late:
    /// every request ends, and no row is ever lost or given twice.
    #[test]
    fn no_request_waits_for_ever() {
        const ROWS: usize = 256;
        let b = bytes();
        let (mut done, mut gave_way) = (0, 0);
        for seed in 0..60u64 {
            let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            let mut rnd = |n: u64| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 11) % n
            };
            let (mut s, mut t) = (sight(ROWS), Fake { len: 3, ..Fake::default() });
            let (mut seeing, mut reading): (Vec<(u64, Box<ReqMedia>)>, Vec<Box<ReqMedia>>) = Default::default();
            let (mut next, mut turns, mut prepared) = (0u64, 0u64, 0);
            while next < 40 || !seeing.is_empty() || !reading.is_empty() {
                turns += 1;
                assert!(turns < 4_000_000, "seed {seed}: stuck with {} requests", seeing.len());
                if next < 40 && seeing.len() < 5 && rnd(4) == 0 {
                    let ids: Vec<PictureId> = (0..1 + rnd(3)).map(|_| [id(1, 4, 4), id(2, 8, 8), id(3, 8, 9), id(4, 5, 13), id(5, 8, 10), id(6, 4, 8)][rnd(6) as usize]).collect();
                    if ids.iter().map(|i| (i.h * i.w) as usize + 1).sum::<usize>() < ROWS {
                        match request(&mut s, &b, &ids) {
                            Ok(m) => seeing.push((next, m)),
                            Err(e) => panic!("{e:?}"),
                        }
                    }
                    next += 1;
                }
                // Turns that only wait for the helper thread take as long as the machine likes: a run is cancelled or its
                // picture forgotten in the first of them, not in each, so that the count below does not depend on its speed.
                let waits = prepared == s.runs && matches!(&s.run, Some(r) if matches!(r.stage, Stage::Patches(_)));
                prepared = s.runs;
                if !waits && rnd(400) == 0 && !seeing.is_empty() {
                    let (req, mut m) = seeing.remove(rnd(seeing.len() as u64) as usize);
                    s.drop_request(req, &mut m, &mut t);
                }
                if !waits && rnd(300) == 0 {
                    s.store.forget(&id(2, 8, 8));
                }
                let mut q: Vec<(u64, &mut ReqMedia)> = seeing.iter_mut().map(|(r, m)| (*r, &mut **m)).collect();
                match s.advance(&mut q, &mut t, rnd(2) == 0).unwrap() {
                    Seen::Going => {}
                    Seen::Failed(..) => panic!("nothing fails here"),
                    Seen::NoRoom => {
                        let holds: Vec<bool> = seeing.iter().map(|(_, m)| m.holds_rows()).collect();
                        if let Some(i) = gives_way(!reading.is_empty(), &holds) {
                            let (req, mut m) = seeing.remove(i);
                            s.drop_request(req, &mut m, &mut t);
                            gave_way += 1;
                        }
                    }
                }
                t.queued = t.queued.saturating_sub(rnd(2) as usize);
                while let Some(i) = seeing.iter().position(|(_, m)| m.ready()) {
                    let m = seeing.remove(i).1;
                    let l = m.lane();
                    assert_eq!(l.rows.iter().map(|r| r.n).sum::<usize>(), m.pics.iter().map(Pic::tokens).sum::<usize>());
                    reading.push(m);
                }
                if !reading.is_empty() && rnd(20) == 0 {
                    reading.remove(0).release();
                    done += 1;
                }
                let mut out: Vec<Part> = s.run.iter().flat_map(|r| r.at.clone()).collect();
                for (_, m) in &seeing {
                    out.extend(m.pics.iter().filter_map(|p| if let Have::Pixels(_, _, Some(at)) = &p.have { Some(at.clone()) } else { None }).flatten());
                }
                whole(&s.store, ROWS, &out);
            }
        }
        assert!(done > 1500, "{done} requests done, {gave_way} gave way");
    }
}
