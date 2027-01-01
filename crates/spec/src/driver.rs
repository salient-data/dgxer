//! The host side of back-to-back rounds: it never blocks the GPU. It polls the
//! round graph's device-mapped rings and:
//!
//! - appends each round's emitted tokens to the sequences' histories;
//! - prefetches PLE rows of the next round's row 0 (the last emitted token)
//!   as soon as the round accepts, and of every draft token the moment it is
//!   sampled (the draft ring), so their reads overlap the draft loop;
//! - when a round publishes its successor's rows ([`NextRound`]), submits
//!   that round's PLE rows to the reader (mostly cache hits by then);
//! - feeds the cost model from the round's device timestamps and acceptance
//!   counts, and writes new depth caps for the following rounds.
//!
//! Lanes: a sequence is a lane; [`lane_started`](RoundDriver::lane_started)
//! records a START posted to the mailbox, and the lane joins once a round
//! publishes that op as applied. With [`ple_fifo`](RoundDriver::ple_fifo) on,
//! PLE rounds are submitted in the stream's launch order, which may interleave
//! rounds with other PLE consumers (a lane's layer-major prefill): the caller
//! reports each round launch ([`launched`](RoundDriver::launched)) and each
//! other consumer's rows ([`push_rows`](RoundDriver::push_rows)) in that order.

use std::collections::VecDeque;

use dgx_ple::{NUM_HEADS, NgramHasher, PleReader};

use crate::depth::{CostModel, Reexplore};
use crate::round::{self, DRAFT_RING, NextRound, RING_DEPTH, RoundBufs, RowTiers};
use crate::sample::{STATUS_NONFINITE, STATUS_OK};

/// Soft row cap: a host-side controller that keeps padded-body rounds under a 200 ms round-time limit. It keeps
/// an EWMA (weight `alpha`) of the predicted 64-row-body time over padded-body rounds only: a 64-body round counts at its
/// measured time (verify + draft), a 48-body round at its time times [`SOFT_48_TO_64`]. Two tiers:
/// - EWMA above `budget_ms`: round_lanes trims rounds to `rows` (48), copied drafts first ([`RoundBufs::set_soft_rows`]).
/// - EWMA above `budget_ms` x [`SOFT_48_TO_64`] (a 48-body round predicted over `budget_ms`): rounds are trimmed to
///   `rows2` (32, exact bodies only). No padded round then runs, so the EWMA gets no new samples: after `probe` rounds
///   at `rows2` the cap drops back to `rows`, and the next padded round decides again.
/// Otherwise it does not cap.
/// Why a prediction: a padded round's time depends on what it verifies, not on its row count (measured: code 199 ms,
/// copy-diverse text 167 ms at the same 64-row body), and slow work runs slow 48-body rounds first.
/// Why two tiers: in one measurement, 3 of 5215 48-body rounds took 200.0 to 200.6 ms (prose and writing workloads,
/// whose 48-body medians are 190 and 186 ms), which a 48-row cap alone does not touch.
/// The soft cap is off unless DGX_ROUND_SOFT_MS sets a budget: there is no default budget. An offline replay of
/// recorded round times chose alpha 0.3 (the default of DGX_ROUND_SOFT_ALPHA) and a budget of 180 ms
/// (DGX_ROUND_SOFT_MS=180); neither has been confirmed by a run on the GPU.
#[derive(Debug, Clone)]
pub struct SoftCap {
    pub budget_ms: f64,
    pub alpha: f64,
    pub rows: u32,
    /// Second tier (0: none).
    pub rows2: u32,
    /// Rounds at `rows2` before the cap drops back to `rows`.
    pub probe: u32,
    /// Rounds run at `rows2` since it was set.
    pub held: u32,
    pub ewma: Option<f64>,
    /// The soft cap last written (0: none).
    pub set: u32,
    /// Times the cap was switched on or off.
    pub switches: u64,
}

/// A 48-row body's time to a 64-row body's, on the same work (measured medians: code 177 to 199 ms,
/// copy-diverse text 145-152 to 167 ms). The default of [`soft_48_to_64`].
pub const SOFT_48_TO_64: f64 = 1.12;

/// The 48-to-64 body ratio: `DGX_SOFT_48_TO_64`, else [`SOFT_48_TO_64`] (read once).
pub fn soft_48_to_64() -> f64 {
    static V: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *V.get_or_init(|| dgx_model::env_setting("DGX_SOFT_48_TO_64", SOFT_48_TO_64))
}

impl SoftCap {
    /// DGX_ROUND_SOFT_MS (budget; unset, unparsable or 0: off), DGX_ROUND_SOFT_ALPHA (default 0.3), DGX_ROUND_SOFT_ROWS
    /// (default 48), DGX_ROUND_SOFT_ROWS2 (default 32; 0: no second tier), DGX_ROUND_SOFT_PROBE (default 32 rounds).
    pub fn from_env() -> Option<Self> {
        let f = |k: &str| std::env::var(k).ok().and_then(|v| v.trim().parse::<f64>().ok());
        let budget_ms = f("DGX_ROUND_SOFT_MS").filter(|&v| v > 0.0)?;
        let u = |k: &str, d: u32| f(k).map_or(d, |v| v as u32);
        Some(Self::new(budget_ms, f("DGX_ROUND_SOFT_ALPHA").unwrap_or(0.3), u("DGX_ROUND_SOFT_ROWS", 48))
            .with_tier2(u("DGX_ROUND_SOFT_ROWS2", 32), u("DGX_ROUND_SOFT_PROBE", 32)))
    }

    /// One tier (`rows`) only; [`SoftCap::with_tier2`] adds the second.
    pub fn new(budget_ms: f64, alpha: f64, rows: u32) -> Self {
        Self { budget_ms, alpha, rows, rows2: 0, probe: 0, held: 0, ewma: None, set: 0, switches: 0 }
    }

    pub fn with_tier2(mut self, rows2: u32, probe: u32) -> Self {
        self.rows2 = rows2;
        self.probe = probe.max(1);
        self
    }

    /// One finished round: `fwd_rows` the forward body it ran, `ms` its verify + draft time. Returns the soft cap to
    /// write when it changes.
    pub fn observe(&mut self, fwd_rows: usize, ms: f64) -> Option<u32> {
        if fwd_rows <= round::EXACT_ROWS {
            // At the second tier no padded round runs: after `probe` rounds, back to the first tier to look again.
            if self.rows2 > 0 && self.set == self.rows2 {
                self.held += 1;
                if self.held >= self.probe {
                    return self.write(self.rows);
                }
            }
            return None;
        }
        let ratio = soft_48_to_64();
        let pred = if fwd_rows > 48 { ms } else { ms * ratio };
        let e = self.ewma.map_or(pred, |e| (1.0 - self.alpha) * e + self.alpha * pred);
        self.ewma = Some(e);
        let want = if self.rows2 > 0 && e > self.budget_ms * ratio {
            self.rows2
        } else if e > self.budget_ms {
            self.rows
        } else {
            0
        };
        self.write(want)
    }

    fn write(&mut self, want: u32) -> Option<u32> {
        (want != self.set).then(|| {
            self.set = want;
            self.held = 0;
            self.switches += 1;
            want
        })
    }
}

/// Draft statistics of one method: (lane, round) runs that verified at least one draft token, the tokens
/// proposed for verification, and the ones accepted.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MethodTally {
    pub runs: u64,
    pub proposed: u64,
    pub accepted: u64,
}

/// Per-lane, per-round draft accounting, kept per method so the aggregate is consistent:
/// `aggregate() == mtp + copy` in all three fields. Only proposals of positive width count; a proposal
/// of width 0 verified nothing and is no run. `proposed` is the width sent for verification (the round
/// has already trimmed the draft), and `accepted` is at most `proposed`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpecTally {
    pub mtp: MethodTally,
    pub copy: MethodTally,
    /// Per draft position j: runs whose draft at j was accepted, per method. Sums equal `accepted`.
    pub mtp_pos: [u64; TALLY_POSITIONS],
    pub copy_pos: [u64; TALLY_POSITIONS],
    /// The widest proposal verified so far, either method (at most [`TALLY_POSITIONS`]).
    pub widest: usize,
}

/// Draft positions a [`SpecTally`] tracks: above the widest copy draft (round::MAX_DRAFT is 31).
pub const TALLY_POSITIONS: usize = 32;

impl SpecTally {
    /// One finished (lane, round): `drafts` tokens were verified, `accepted` of them accepted.
    pub fn record(&mut self, copy: bool, drafts: usize, accepted: usize) {
        if drafts == 0 {
            return;
        }
        let drafts = drafts.min(TALLY_POSITIONS);
        let accepted = accepted.min(drafts);
        let (m, pos) = if copy { (&mut self.copy, &mut self.copy_pos) } else { (&mut self.mtp, &mut self.mtp_pos) };
        m.runs += 1;
        m.proposed += drafts as u64;
        m.accepted += accepted as u64;
        for p in pos.iter_mut().take(accepted) {
            *p += 1;
        }
        self.widest = self.widest.max(drafts);
    }

    /// Accepted drafts per position over both methods: the first `len` positions (at most [`TALLY_POSITIONS`]).
    /// With `len >= widest` the sum equals `aggregate().accepted`.
    pub fn aggregate_per_pos(&self, len: usize) -> Vec<u64> {
        (0..len.min(TALLY_POSITIONS)).map(|j| self.mtp_pos[j] + self.copy_pos[j]).collect()
    }

    /// MTP and copy together.
    pub fn aggregate(&self) -> MethodTally {
        MethodTally {
            runs: self.mtp.runs + self.copy.runs,
            proposed: self.mtp.proposed + self.copy.proposed,
            accepted: self.mtp.accepted + self.copy.accepted,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

pub struct RoundDriver {
    hasher: NgramHasher,
    /// Per sequence: prompt and emitted tokens.
    pub history: Vec<Vec<i32>>,
    pub model: CostModel,
    pub max_depth: u32,
    /// The next round whose results are awaited (1-based).
    pub next_round: u32,
    /// The last lane op that the rounds collected so far have applied. A later round may have applied more.
    pub applied: u32,
    /// Drafts proposed for the round now running, per sequence.
    drafts_in: Vec<usize>,
    /// Per sequence: those drafts were copied (round_copy), not MTP's.
    copy_in: Vec<bool>,
    output_done: bool,
    prefetched: Vec<usize>,
    /// Statistics: rows prefetched from the draft ring, rounds submitted.
    pub prefetched_rows: u64,
    pub submitted_rounds: u64,
    /// Whether to adapt the caps (off: the caps stay as set).
    pub adapt: bool,
    /// The PLE rows most recently submitted (tests compare them with the gather).
    pub last_rows: Vec<i64>,
    /// Per draft position j (index j - 1): rounds that verified a draft at j,
    /// and rounds whose draft at j was accepted.
    pub reached: Vec<u64>,
    pub accepted: Vec<u64>,
    /// Draft tokens proposed for verification, over every (lane, round), both methods
    /// (equals `tally.aggregate().proposed`).
    pub drafted: u64,
    /// Per-method run, proposed and accepted counts; the source of the published counters.
    pub tally: SpecTally,
    /// Copy drafts: (lane, round) pairs that verified copied drafts,
    /// the drafts and the accepted ones. They stay out of the MTP statistics
    /// ([`reached`](Self::reached), the cost model, the lane cap).
    pub copy_rounds: u64,
    pub copy_drafted: u64,
    pub copy_accepted: u64,
    /// The device error bits of the last published round (round::ERR_*).
    pub error: u32,
    /// Running lanes that a round gave no token, with their error bits (`round::LERR_*`), not yet taken by the host. Each
    /// lane once.
    pub failed: Vec<(usize, u32)>,
    /// Per round, sequence 0: (position of the round's last sampled token,
    /// the drafts proposed after it). For draft-by-draft comparisons. Empty unless
    /// [`draft_log_cap`](Self::draft_log_cap) is set: the server stores nothing.
    pub draft_log: Vec<(u32, Vec<i32>)>,
    /// Most rounds `draft_log` keeps (the first ones). 0, the default: none are kept. Diagnostic tools and
    /// tests set it before the rounds they compare.
    pub draft_log_cap: usize,
    /// Lanes the round now awaited runs.
    pub on: Vec<bool>,
    /// Per lane: a posted START (op seq, the sequence's tokens) not yet applied.
    pending: Vec<Option<(u32, Vec<i32>)>>,
    /// Per lane: tokens emitted since the caller last took them.
    pub fresh: Vec<Vec<i32>>,
    /// Per lane, with logprobs on: each fresh token's (logprob, top ids and logprobs).
    pub fresh_lp: Vec<Vec<(f32, Vec<(i32, f32)>)>>,
    /// PLE submission in launch order (None: each round's rows go to the
    /// reader as soon as they are known, rounds only).
    pub ple_fifo: Option<VecDeque<PleEntry>>,
    /// FIFO mode: rounds whose rows are known but not yet submitted.
    known_rows: Vec<(u32, Vec<i64>)>,
    /// Depth cap by the number of lanes on (index = lanes on), applied to every
    /// lane after each round, as a [`round::cap_word`]; an entry of 0 leaves the
    /// caps to the cost model ([`adapt`](Self::adapt)) or as set. MultiRound's
    /// rule and its measurements: dgx_engine::round_forward::BATCH_DEPTH.
    pub caps_by_lanes: Option<Vec<u32>>,
    /// When Some, every finished round appends (round, rows verified, verify µs,
    /// draft µs, the soft row cap in force after it: 0 none) from the device stamps, for round-time traces.
    pub stamp_log: Option<Vec<(u32, usize, f64, f64, u32)>>,
    /// With `stamp_log` on, every finished round also appends (round, per lane
    /// that ran: (lane, context length before the round, drafts verified,
    /// drafts accepted)), for acceptance-by-lane traces.
    pub lane_log: Vec<(u32, Vec<(u8, u32, u8, u8)>)>,
    lanes_seen: Vec<(u8, u32, u8, u8)>,
    /// With `stamp_log` on, the published copy statistics ([`round::CSTAT_WORDS`] cumulative counters) after
    /// each finished round in which they changed.
    pub copy_log: Vec<(u32, [u32; round::CSTAT_WORDS])>,
    copy_last: [u32; round::CSTAT_WORDS],
    /// Soft row cap ([`SoftCap`]; None: off, the default). From DGX_ROUND_SOFT_MS (budget ms; unset or 0: off).
    pub soft: Option<SoftCap>,
    /// Lane-adaptive depth while two or more lanes run (None: the
    /// `caps_by_lanes` rule's depth for every lane). Some((lo, hi, thr)): a lane
    /// whose mean accepted drafts over its last [`lane_window`] rounds is below thr
    /// drafts at most lo, otherwise hi (a new lane starts at hi). The rule's
    /// confidence bits are kept. Off (None) unless DGX_LANE_CAP is set:
    /// DGX_LANE_CAP=on uses [`LANE_CAP`], DGX_LANE_CAP=lo,hi,thr sets the values
    /// (a value that does not parse also gives [`LANE_CAP`]), DGX_LANE_CAP=off keeps it off.
    pub lane_cap: Option<(u32, u32, f32)>,
    lane_acc: Vec<VecDeque<u8>>,
    /// Per lane, `adapt` path only: probes a draft depth after a run of rounds at depth 0.
    reexplore: Vec<Reexplore>,
    /// PLE predecessors read in place (the default). False (DGX_PLE_HISTORY_COPY set):
    /// the path that copies the history per hashed token, kept for A/B runs.
    split_rows: bool,
    /// The round graph's forward branches (padded row tiers): a padded round's PLE rows
    /// are padded to the rows its forward runs ([`RowTiers::pad_rows`]), which the
    /// forward's PLE join checks. Default: no padding (max_rows <= 32, no pad_min).
    pub tiers: RowTiers,
    /// Why the PLE reader refused a round (it failed or stopped): None while it takes rounds. Once set, the driver
    /// submits nothing more; the host (`MultiRound::pump_max`) turns it into an error. This replaces a panic.
    pub reader_error: Option<String>,
}

/// Rounds of a lane's acceptance history that [`RoundDriver::lane_cap`] averages. The default of [`lane_window`].
pub const LANE_WINDOW: usize = 8;

/// The lane cap's window: `DGX_LANE_WINDOW` rounds (at least 1), else [`LANE_WINDOW`] (read once).
pub fn lane_window() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| dgx_model::env_setting("DGX_LANE_WINDOW", LANE_WINDOW).max(1))
}
/// The lane cap's parameters when it is enabled (a 4-lane measurement against no cap: greedy prose +2.9%,
/// copy +0.2%). It is OFF by default: release testing ran with DGX_LANE_CAP=off, so the code default
/// equals the tested configuration. DGX_LANE_CAP=on
/// enables these values; DGX_LANE_CAP=a,b,c sets them.
pub const LANE_CAP: (u32, u32, f32) = (3, 8, 2.0);

/// One PLE consumer on the stream, in launch order.
#[derive(Debug, Clone)]
pub enum PleEntry {
    /// Round t; its rows are known once round t - 1 publishes.
    Round(u32),
    /// Rows already known (another consumer's).
    Rows(Vec<i64>),
}

impl RoundDriver {
    pub fn new(hasher: NgramHasher, prompts: Vec<Vec<i32>>, max_depth: u32) -> Self {
        let n = prompts.len();
        Self {
            hasher,
            history: prompts,
            model: CostModel::default(),
            max_depth,
            next_round: 1,
            applied: 0,
            drafts_in: vec![0; n],
            copy_in: vec![false; n],
            output_done: false,
            prefetched: vec![0; n],
            prefetched_rows: 0,
            submitted_rounds: 0,
            adapt: true,
            last_rows: Vec::new(),
            reached: vec![0; round::MAX_DRAFT],
            accepted: vec![0; round::MAX_DRAFT],
            drafted: 0,
            tally: SpecTally::default(),
            copy_rounds: 0,
            copy_drafted: 0,
            copy_accepted: 0,
            error: 0,
            failed: Vec::new(),
            draft_log: Vec::new(),
            draft_log_cap: 0,
            on: vec![true; n],
            pending: vec![None; n],
            fresh: vec![Vec::new(); n],
            fresh_lp: vec![Vec::new(); n],
            ple_fifo: None,
            known_rows: Vec::new(),
            caps_by_lanes: None,
            stamp_log: None,
            lane_log: Vec::new(),
            lanes_seen: Vec::new(),
            copy_log: Vec::new(),
            copy_last: [0; round::CSTAT_WORDS],
            soft: SoftCap::from_env(),
            split_rows: std::env::var_os("DGX_PLE_HISTORY_COPY").is_none(),
            lane_cap: match std::env::var("DGX_LANE_CAP") {
                Ok(v) if v == "off" => None,
                Ok(v) if v == "on" => Some(LANE_CAP),
                Ok(v) => {
                    let p: Vec<&str> = v.split(',').collect();
                    (|| Some((p.first()?.parse().ok()?, p.get(1)?.parse().ok()?, p.get(2)?.parse().ok()?)))().or(Some(LANE_CAP))
                }
                Err(_) => None,
            },
            lane_acc: vec![VecDeque::new(); n],
            reexplore: vec![Reexplore::default(); n],
            tiers: RowTiers::default(),
            reader_error: None,
        }
    }

    /// A driver for `lanes` lanes, all off, with in-order PLE submission.
    pub fn for_lanes(hasher: NgramHasher, lanes: usize, max_depth: u32) -> Self {
        let mut d = Self::new(hasher, vec![Vec::new(); lanes], max_depth);
        d.on = vec![false; lanes];
        d.ple_fifo = Some(VecDeque::new());
        // Round 1 runs no lanes: an empty PLE round.
        d.known_rows.push((1, Vec::new()));
        d
    }

    /// A START for `lane` was posted as op `seq`; `tokens` is the sequence so
    /// far (its last token is the lane's first verify row).
    pub fn lane_started(&mut self, lane: usize, seq: u32, tokens: Vec<i32>) {
        self.pending[lane] = Some((seq, tokens));
    }

    /// A round graph was launched (FIFO mode): round number `t`.
    pub fn launched(&mut self, t: u32) {
        self.ple_fifo.as_mut().expect("FIFO mode").push_back(PleEntry::Round(t));
    }

    /// Another PLE consumer's rows, launched now (FIFO mode).
    pub fn push_rows(&mut self, rows: Vec<i64>) {
        self.ple_fifo.as_mut().expect("FIFO mode").push_back(PleEntry::Rows(rows));
    }

    /// Submits the FIFO's head while its rows are known: round t's rows are
    /// known once round t - 1 has published.
    pub fn flush(&mut self, reader: &mut PleReader) {
        if self.reader_error.is_some() {
            return;
        }
        let Some(q) = self.ple_fifo.as_mut() else { return };
        while let Some(e) = q.front() {
            let rows = match e {
                PleEntry::Rows(r) => r.clone(),
                PleEntry::Round(t) => match self.known_rows.iter().position(|(k, _)| k == t) {
                    Some(i) => self.known_rows.remove(i).1,
                    None => break,
                },
            };
            q.pop_front();
            if let Err(e) = reader.submit_round(rows) {
                // The reader failed or stopped: record why (the host fails the worker) instead of panicking.
                self.reader_error = Some(e.to_string());
                return;
            }
            self.submitted_rounds += 1;
        }
    }

    /// PLE row ids of `tok` following `seq` (its last two tokens as predecessors).
    fn rows_after(&self, seq: &[i32], tok: i32) -> [i64; NUM_HEADS] {
        self.rows_after_split(seq, &[], tok)
    }

    /// PLE row ids of `tok` following `head` then `tail`, without joining them:
    /// only the last two tokens of the joined sequence are read, so the cost
    /// does not grow with the history.
    fn rows_after_split(&self, head: &[i32], tail: &[i32], tok: i32) -> [i64; NUM_HEADS] {
        let at = |k: usize| {
            if k <= tail.len() {
                tail[tail.len() - k] as i64
            } else if k - tail.len() <= head.len() {
                head[head.len() - (k - tail.len())] as i64
            } else {
                self.hasher.eos
            }
        };
        self.hasher.row_ids(tok as i64, [at(1), at(2)])
    }

    /// Row ids of round 1: each sequence's last prompt token (padded as [`tiers`](Self::tiers) pads the round).
    pub fn first_round_rows(&self) -> Vec<i64> {
        let mut out: Vec<i64> = self
            .history
            .iter()
            .filter(|h| !h.is_empty())
            .flat_map(|h| self.rows_after(&h[..h.len() - 1], h[h.len() - 1]))
            .collect();
        self.tiers.pad_rows(&mut out);
        out
    }

    /// Row ids of the round after `nr`: per lane it runs, its last token, then its
    /// drafts; then the padding rows of a padded round ([`tiers`](Self::tiers)).
    pub fn round_rows(&self, nr: &NextRound) -> Vec<i64> {
        let mut out = self.round_rows_unpadded(nr);
        self.tiers.pad_rows(&mut out);
        out
    }

    fn round_rows_unpadded(&self, nr: &NextRound) -> Vec<i64> {
        let mut out = Vec::new();
        for (s, h) in self.history.iter().enumerate() {
            if nr.lane_on[s] == 0 {
                continue;
            }
            let toks = nr.tokens(s);
            assert_eq!(toks[0], *h.last().unwrap(), "seq {s}: row 0 is the last emitted token");
            let head = &h[..h.len() - 1];
            if !self.split_rows {
                let mut virt = head.to_vec();
                for &t in &toks {
                    out.extend(self.rows_after(&virt, t));
                    virt.push(t);
                }
                continue;
            }
            for (i, &t) in toks.iter().enumerate() {
                out.extend(self.rows_after_split(head, &toks[..i], t));
            }
        }
        out
    }

    /// Counts one lane's round into [`reached`](Self::reached) and [`accepted`](Self::accepted): `drafts` tokens were
    /// verified (at most [`round::MAX_DRAFT`]), and the first `accepted` of them accepted.
    fn count_places(&mut self, drafts: usize, accepted: usize) {
        for j in 0..drafts.min(accepted + 1) {
            self.reached[j] += 1;
            self.accepted[j] += (j < accepted) as u64;
        }
    }

    /// Records lane 0's drafts for a round into `draft_log`, only while it holds fewer than `draft_log_cap` rounds.
    pub fn log_draft(&mut self, len: u32, drafts: &[i32]) {
        if self.draft_log.len() < self.draft_log_cap {
            self.draft_log.push((len, drafts.to_vec()));
        }
    }

    /// Takes what running lane `s` gave in round `t`: the sampler's `status` and the tokens. Counts them, and adds the PLE
    /// rows of the last one to `rows`. False if the round gave the lane no token, whatever the status says. Then the host
    /// fails that request alone ([`failed`](Self::failed)), and nothing is counted: the lane's history stays as it was.
    ///
    /// This cannot stop the device: the same round's draft step, and the rounds already queued, have used the lane's last
    /// token before the host reads the status.
    fn lane_output(&mut self, t: u32, s: usize, status: i32, toks: &[i32], rows: &mut Vec<i64>) -> bool {
        if status != STATUS_OK || toks.is_empty() {
            let bits = if status == STATUS_NONFINITE { round::LERR_NONFINITE } else { round::LERR_NO_TOKEN };
            if !self.failed.iter().any(|&(lane, _)| lane == s) {
                eprintln!("round {t}: lane {s} has no output: sampler status {status}, {} tokens", toks.len());
                self.failed.push((s, bits));
            }
            return false;
        }
        self.fresh[s].extend_from_slice(toks);
        self.drafted += self.drafts_in[s] as u64;
        let (d, a) = (self.drafts_in[s], toks.len() - 1);
        if self.stamp_log.is_some() {
            self.lanes_seen.push((s as u8, self.history[s].len() as u32, d as u8, a as u8));
        }
        self.tally.record(self.copy_in[s], d, a);
        self.copy_rounds = self.tally.copy.runs;
        self.copy_drafted = self.tally.copy.proposed;
        self.copy_accepted = self.tally.copy.accepted;
        // Copied drafts are near-certain on verbatim text: kept out of
        // MTP's acceptance, which sets its depth.
        if !self.copy_in[s] {
            self.model.observe_accept(d, a);
            let h = &mut self.lane_acc[s];
            h.push_back(a as u8);
            if h.len() > lane_window() {
                h.pop_front();
            }
            self.count_places(d, a);
        }
        self.history[s].extend_from_slice(toks);
        // The last emitted token is the next round's row 0: read
        // its rows while this round's draft loop runs.
        let h = &self.history[s];
        rows.extend(self.rows_after(&h[..h.len() - 1], h[h.len() - 1]));
        true
    }

    /// Handles whatever the rings show; returns the rounds that finished.
    pub fn poll(&mut self, b: &mut RoundBufs, mut reader: Option<&mut PleReader>) -> Vec<u32> {
        let mut done = Vec::new();
        loop {
            let t = self.next_round;
            // 1. The round's emitted tokens.
            if !self.output_done {
                if !(0..b.n_seqs).all(|s| b.output(t, s).is_some()) {
                    break;
                }
                if b.lse_src != 0 && !(0..b.n_seqs).all(|s| b.logprobs(t, s).is_some()) {
                    break;
                }
                let mut rows = Vec::new();
                for s in 0..b.n_seqs {
                    if !self.on[s] {
                        continue;
                    }
                    // The tags are current (checked above), so both entries are this round's.
                    let out = b.output(t, s).unwrap();
                    let toks = out.tokens();
                    if !self.lane_output(t, s, out.status, toks, &mut rows) {
                        continue;
                    }
                    if b.lse_src != 0 {
                        let lp = b.logprobs(t, s).unwrap();
                        for i in 0..(lp.n as usize).min(toks.len()) {
                            self.fresh_lp[s].push((lp.logprob[i], (0..crate::round::TOP_LP).map(|k| (lp.top_id[i][k], lp.top_lp[i][k])).collect()));
                        }
                    }
                }
                if let Some(r) = reader.as_deref_mut() {
                    self.prefetched_rows += rows.len() as u64;
                    let _ = r.prefetch(rows);
                }
                self.output_done = true;
            }
            // 2. Drafts of this round's loop, as they appear.
            if let Some(r) = reader.as_deref_mut() {
                let ring = b.draft_ring.as_slice();
                // SAFETY: device-written words; read volatile.
                let header = unsafe { std::ptr::read_volatile(&ring[b.n_seqs * DRAFT_RING]) };
                if header == t as i32 {
                    let mut rows = Vec::new();
                    for s in (0..b.n_seqs).filter(|&s| self.on[s]) {
                        loop {
                            let j = self.prefetched[s];
                            if j >= round::MAX_DRAFT {
                                break;
                            }
                            let tok = unsafe { std::ptr::read_volatile(&ring[s * DRAFT_RING + j]) };
                            if tok < 0 {
                                break;
                            }
                            if self.split_rows {
                                rows.extend(self.rows_after_split(&self.history[s], &ring[s * DRAFT_RING..s * DRAFT_RING + j], tok));
                            } else {
                                let mut virt = self.history[s].clone();
                                virt.extend((0..j).map(|i| ring[s * DRAFT_RING + i]));
                                rows.extend(self.rows_after(&virt, tok));
                            }
                            self.prefetched[s] += 1;
                        }
                    }
                    if !rows.is_empty() {
                        self.prefetched_rows += rows.len() as u64;
                        let _ = r.prefetch(rows);
                    }
                }
            }
            // 3. The next round's rows, the cost model, the caps.
            // This waits for the tag of round t itself, and every round writes the one block of `RoundBufs::next`. In the Qwen builds, round t + 1
            // waits on the device for its table rows, and the host submits them after it has read round t. A round with 0 rows waits too: the wait
            // stands outside the branch by the number of rows, and the host submits an empty list. The one block depends on that wait. A model whose
            // rounds do not wait for the host needs a slot for each round (`RoundBufs::rounds`): without it a round that ends before the host has
            // read the one before leaves this loop waiting for good.
            let Some(nr) = b.next_round(t) else { break };
            // Taken here, before `flush` below lets round t + 1 go on. After that the block may hold round t + 1's `applied`
            // under round t's tag, because the tag is written last.
            self.applied = nr.applied;
            self.error |= nr.error;
            // Lanes the round after t runs: starts it applied join with their tokens.
            for s in 0..b.n_seqs {
                if let Some((seq, _)) = &self.pending[s]
                    && *seq <= nr.applied
                {
                    self.history[s] = self.pending[s].take().unwrap().1;
                    self.lane_acc[s].clear();
                    self.reexplore[s].reset();
                }
            }
            self.last_rows = self.round_rows(&nr);
            if self.ple_fifo.is_some() {
                self.known_rows.push((t + 1, self.last_rows.clone()));
                if let Some(r) = reader.as_deref_mut() {
                    self.flush(r);
                }
            } else if let Some(r) = reader.as_deref_mut() {
                match r.submit_round(self.last_rows.clone()) {
                    Ok(_) => self.submitted_rounds += 1,
                    Err(e) => self.reader_error = Some(e.to_string()),
                }
            }
            // The round's three device stamps, copied out so `b` is free for the soft cap's write below.
            let st = {
                let l = &b.log.as_slice()[(t as usize % RING_DEPTH) * 4..][..3];
                [l[0], l[1], l[2]]
            };
            let rows: usize = (0..b.n_seqs).filter(|&s| self.on[s]).map(|s| 1 + self.drafts_in[s]).sum();
            let ctx = self.history.iter().map(|h| h.len()).max().unwrap_or(0);
            if st[1] > st[0] && st[2] >= st[1] {
                // The cost of the rows the forward ran: a padded round's tier.
                let fwd_rows = if rows <= self.tiers.cap() { self.tiers.pick(rows).1 } else { rows };
                self.model.observe_verify(fwd_rows, ctx, (st[1] - st[0]) as f64 / 1e3);
                // Draft-loop steps: MTP's drafts only (copied drafts need no step).
                let steps = (0..b.n_seqs).filter(|&s| nr.copy[s] == 0).map(|s| nr.n_drafts[s] as usize).max().unwrap_or(0);
                self.model.observe_draft(steps, (st[2] - st[1]) as f64 / 1e3);
                if let Some(sc) = self.soft.as_mut()
                    && let Some(want) = sc.observe(fwd_rows, (st[2] - st[0]) as f64 / 1e6)
                {
                    b.set_soft_rows(want);
                }
                let soft = self.soft.as_ref().map_or(0, |c| c.set);
                if let Some(l) = self.stamp_log.as_mut() {
                    l.push((t, rows, (st[1] - st[0]) as f64 / 1e3, (st[2] - st[1]) as f64 / 1e3, soft));
                }
            }
            if self.stamp_log.is_some() {
                let lanes = std::mem::take(&mut self.lanes_seen);
                self.lane_log.push((t, lanes));
                if nr.cstat != self.copy_last {
                    self.copy_last = nr.cstat;
                    self.copy_log.push((t, nr.cstat));
                }
            }
            for s in 0..b.n_seqs {
                self.drafts_in[s] = nr.n_drafts[s] as usize;
                self.copy_in[s] = nr.copy[s] != 0;
                self.on[s] = nr.lane_on[s] != 0;
            }
            if self.on[0] {
                self.log_draft(nr.len[0], &nr.drafts[..nr.n_drafts[0] as usize]);
            }
            let on = self.on.iter().filter(|&&o| o).count();
            let rule = self.caps_by_lanes.as_ref().and_then(|by| by.get(on).or(by.last()).copied()).unwrap_or(0);
            // No row left for a draft: the running lanes' bonus rows fill the round's row cap (round_lanes' cap_eff:
            // the soft cap when 32 <= soft < rows_cap, else rows_cap), so round_lanes would drop every draft the MTP
            // loop makes. Caps 0 keep the loop from running (round_commit drafts only with cap > 0); the catch-up,
            // which keeps the MTP KV current, still runs. Verified rows are unchanged.
            let soft_set = self.soft.as_ref().map_or(0, |c| c.set) as usize;
            let row_cap = if soft_set >= round::EXACT_ROWS && soft_set < self.model.rows_cap { soft_set } else { self.model.rows_cap };
            if on >= row_cap {
                b.set_caps(&vec![0; b.n_seqs]);
            } else if rule > 0 && on >= 2 && self.lane_cap.is_some() {
                let (lo, hi, thr) = self.lane_cap.unwrap();
                let caps: Vec<u32> = (0..b.n_seqs)
                    .map(|s| {
                        let h = &self.lane_acc[s];
                        let mean = if h.is_empty() { f32::INFINITY } else { h.iter().map(|&a| a as f32).sum::<f32>() / h.len() as f32 };
                        let d = if mean < thr { lo } else { hi };
                        d.min(rule & round::CAP_DEPTH).min(self.max_depth) | (rule & !round::CAP_DEPTH)
                    })
                    .collect();
                b.set_caps(&caps);
            } else if rule > 0 {
                let cap = (rule & round::CAP_DEPTH).min(self.max_depth) | (rule & !round::CAP_DEPTH);
                b.set_caps(&vec![cap; b.n_seqs]);
            } else if self.adapt {
                let caps: Vec<u32> = (0..b.n_seqs)
                    .map(|s| {
                        if !self.on[s] {
                            return 0;
                        }
                        let others: usize = (0..b.n_seqs).filter(|&o| o != s && self.on[o]).map(|o| 1 + self.drafts_in[o]).sum();
                        let best = self.model.best_cap(self.history[s].len(), others, self.max_depth as usize);
                        // Depth 0 verifies no drafts, so acceptance would never update: probe now and then.
                        self.reexplore[s].cap(best, self.max_depth as usize) as u32
                    })
                    .collect();
                b.set_caps(&caps);
            }
            self.output_done = false;
            self.prefetched.iter_mut().for_each(|p| *p = 0);
            self.next_round = t + 1;
            done.push(t);
        }
        done
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hasher() -> NgramHasher {
        NgramHasher {
            multipliers: [0x5851_f42d_4c95_7f2d, -0x2545_f491_4f6c_dd1d, 0x1405_7b7e_f767_814f],
            offsets: std::array::from_fn(|h| 1000 * h as i64),
            sizes: std::array::from_fn(|h| 997 + 2 * h as i64),
            eos: 7,
        }
    }

    // `fixed_depth` goes up to the widest draft of a round, so every place of one has its counters.
    #[test]
    fn every_place_of_the_widest_draft_is_counted() {
        let widest = round::MAX_DRAFT;
        let mut d = RoundDriver::new(hasher(), vec![Vec::new()], widest as u32);
        d.count_places(widest, widest);
        d.count_places(widest, 3);
        d.count_places(0, 0);
        assert_eq!((d.reached.iter().sum::<u64>(), d.accepted.iter().sum::<u64>()), (widest as u64 + 4, widest as u64 + 3));
        assert_eq!((d.reached[widest - 1], d.accepted[widest - 1]), (1, 1));
        assert_eq!((d.reached[3], d.accepted[3]), (2, 1));
    }

    // A running lane without a token fails alone, whatever the sampler's status: nothing of it is counted, and the other
    // lane's tokens are taken as in any round.
    #[test]
    fn a_running_lane_without_a_token_fails_alone_and_is_not_counted() {
        use crate::sample::{STATUS_LANE_OFF, STATUS_NEED_FULL, STATUS_NO_TOKEN};
        for (status, bits) in [
            (STATUS_NO_TOKEN, round::LERR_NO_TOKEN),
            (STATUS_NEED_FULL, round::LERR_NO_TOKEN),
            (STATUS_LANE_OFF, round::LERR_NO_TOKEN),
            (STATUS_OK, round::LERR_NO_TOKEN),
            (STATUS_NONFINITE, round::LERR_NONFINITE),
        ] {
            // Two lanes in two rounds. `with_bad`: lane 0 runs in both without a token. Else only lane 1 runs, and its counts
            // are the expected ones.
            let run = |with_bad: bool| {
                let mut d = RoundDriver::new(hasher(), vec![vec![5, 6], vec![8, 9]], 8);
                d.drafts_in = vec![3, 3];
                let mut rows = Vec::new();
                for t in 1..=2 {
                    if with_bad {
                        assert!(!d.lane_output(t, 0, status, &[], &mut rows), "status {status}");
                    }
                    assert!(d.lane_output(t, 1, STATUS_OK, &[10, 11, 12], &mut rows));
                }
                (d, rows)
            };
            let ((mut bad, rows), (good, want)) = (run(true), run(false));
            assert_eq!(std::mem::take(&mut bad.failed), [(0, bits)], "status {status}: once, for the lane alone");
            assert!(good.failed.is_empty());
            assert_eq!((&bad.history[0][..], bad.fresh[0].len(), bad.lane_acc[0].len()), (&[5, 6][..], 0, 0), "status {status}");
            assert_eq!(rows, want, "status {status}");
            let of = |d: &RoundDriver| (d.history[1].clone(), d.fresh[1].clone(), d.drafted, d.tally.mtp, d.reached.clone(), d.accepted.clone(), d.lane_acc[1].clone());
            assert_eq!(of(&bad), of(&good), "status {status}: the other lane and all counts are as without the bad lane");
            assert_eq!((good.drafted, good.fresh[1].len()), (6, 6));
        }
    }

    // Service mode (the default) keeps no draft ids, however many rounds run.
    #[test]
    fn draft_log_is_off_by_default() {
        let mut d = RoundDriver::new(hasher(), vec![Vec::new()], 8);
        let drafts = [1, 2, 3, 4, 5, 6, 7, 8];
        for i in 0..1_000_000u32 {
            d.log_draft(i, &drafts);
        }
        assert!(d.draft_log.is_empty());
        assert_eq!(d.draft_log.capacity(), 0, "no allocation either");
    }

    #[test]
    fn draft_log_keeps_the_first_cap_rounds_when_asked() {
        let mut d = RoundDriver::new(hasher(), vec![Vec::new()], 8);
        d.draft_log_cap = 100;
        for i in 0..10_000u32 {
            d.log_draft(i, &[i as i32, 7]);
        }
        assert_eq!(d.draft_log.len(), 100);
        assert_eq!(d.draft_log[0], (0, vec![0, 7]));
        assert_eq!(d.draft_log[99], (99, vec![99, 7]));
    }

    // The split form must equal hashing after the joined sequence, which is
    // what the history-copying path computes.
    #[test]
    fn split_rows_equal_joined_rows() {
        let d = RoundDriver::new(hasher(), vec![Vec::new()], 8);
        let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % n) as i32
        };
        for _ in 0..20_000 {
            // Small vocabulary so EOS (7) and repeats occur often; negative
            // tokens exercise the signed wrapping arithmetic.
            let tok = |n: &mut dyn FnMut(u64) -> i32| if n(5) == 0 { -n(1 << 20) } else { n(12) };
            let head: Vec<i32> = (0..next(4)).map(|_| tok(&mut next)).collect();
            let tail: Vec<i32> = (0..next(4)).map(|_| tok(&mut next)).collect();
            let t = tok(&mut next);
            let joined = [head.as_slice(), tail.as_slice()].concat();
            assert_eq!(d.rows_after_split(&head, &tail, t), d.rows_after(&joined, t), "head {head:?} tail {tail:?} tok {t}");
        }
    }
}

#[cfg(test)]
mod bench {
    use super::*;

    // Host cost per round: 6 lanes, 8 drafts each, as the draft ring's
    // prefetch hashes them, with the history copy and without.
    // cargo test --release -p dgx-spec --lib driver::bench -- --ignored --nocapture
    #[test]
    #[ignore]
    fn draft_prefetch_rows_per_round() {
        let d = RoundDriver::new(tests_hasher(), vec![Vec::new()], 8);
        for ctx in [2_048usize, 32_768, 131_072, 262_144] {
            let hist: Vec<Vec<i32>> = (0..6).map(|l| (0..ctx as i32).map(|i| (i * 31 + l) % 65_536).collect()).collect();
            let ring: Vec<i32> = (0..6 * DRAFT_RING as i32).map(|i| i * 7 % 65_536).collect();
            let rounds = if ctx > 100_000 { 50 } else { 400 };
            let mut sink = 0i64;
            let t = std::time::Instant::now();
            for _ in 0..rounds {
                for (s, h) in hist.iter().enumerate() {
                    for j in 0..8 {
                        let mut virt = h.clone();
                        virt.extend((0..j).map(|i| ring[s * DRAFT_RING + i]));
                        sink ^= d.rows_after(&virt, ring[s * DRAFT_RING + j])[0];
                    }
                }
            }
            let old = t.elapsed().as_secs_f64() * 1e6 / rounds as f64;
            let t = std::time::Instant::now();
            for _ in 0..rounds {
                for (s, h) in hist.iter().enumerate() {
                    for j in 0..8 {
                        sink ^= d.rows_after_split(h, &ring[s * DRAFT_RING..s * DRAFT_RING + j], ring[s * DRAFT_RING + j])[0];
                    }
                }
            }
            let new = t.elapsed().as_secs_f64() * 1e6 / rounds as f64;
            println!("ctx {ctx:>7}: history copy {old:>9.1} us/round, split {new:>6.2} us/round (sink {})", sink & 1);
        }
    }

    fn tests_hasher() -> NgramHasher {
        NgramHasher { multipliers: [3, 5, 7], offsets: [0; NUM_HEADS], sizes: [1 << 20; NUM_HEADS], eos: 7 }
    }
}

#[cfg(test)]
mod tally_tests {
    use super::{MethodTally, SpecTally};

    fn t(runs: u64, proposed: u64, accepted: u64) -> MethodTally {
        MethodTally { runs, proposed, accepted }
    }

    // The reported defect: a round with only a copy proposal of 4 tokens, 3 accepted, used to add
    // (runs, proposed, accepted) = (0, 4, 0) to the aggregate; it must add (1, 4, 3).
    #[test]
    fn copy_only_round_counts_in_aggregate() {
        let mut x = SpecTally::default();
        x.record(true, 4, 3);
        assert_eq!(x.copy, t(1, 4, 3));
        assert_eq!(x.mtp, t(0, 0, 0));
        assert_eq!(x.aggregate(), t(1, 4, 3));
    }

    // A copy of the old per-round arithmetic (the code before this fix): `drafted` took every lane, while `reached`
    // and `accepted` took MTP lanes only. Returns (runs = reached[0], proposed = drafted, accepted = sum).
    fn old_counts(rounds: &[(bool, usize, usize)]) -> (u64, u64, u64) {
        let (mut reached0, mut drafted, mut accepted) = (0u64, 0u64, 0u64);
        for &(copy, d, a) in rounds {
            drafted += d as u64;
            if !copy {
                for j in 0..d.min(a + 1) {
                    if j == 0 {
                        reached0 += 1;
                    }
                    accepted += (j < a) as u64;
                }
            }
        }
        (reached0, drafted, accepted)
    }

    #[test]
    fn old_arithmetic_miscounted_copy_only_round_new_tally_does_not() {
        let round = [(true, 4usize, 3usize)];
        // The defect: the old aggregate had proposed 4 but no run and no accepted tokens.
        assert_eq!(old_counts(&round), (0, 4, 0));
        let mut x = SpecTally::default();
        for &(copy, d, a) in &round {
            x.record(copy, d, a);
        }
        assert_eq!(x.aggregate(), t(1, 4, 3));
    }

    #[test]
    fn mtp_only_round() {
        let mut x = SpecTally::default();
        x.record(false, 5, 2);
        assert_eq!(x.mtp, t(1, 5, 2));
        assert_eq!(x.copy, t(0, 0, 0));
        assert_eq!(x.aggregate(), t(1, 5, 2));
    }

    // Two lanes in one round: lane 0 MTP, lane 1 copy.
    #[test]
    fn mixed_methods_on_different_lanes() {
        let mut x = SpecTally::default();
        x.record(false, 3, 3);
        x.record(true, 4, 1);
        assert_eq!(x.mtp, t(1, 3, 3));
        assert_eq!(x.copy, t(1, 4, 1));
        assert_eq!(x.aggregate(), t(2, 7, 4));
    }

    // One lane, consecutive rounds: copy, then MTP, then copy again.
    #[test]
    fn mixed_methods_on_the_same_lane_over_rounds() {
        let mut x = SpecTally::default();
        x.record(true, 4, 4);
        x.record(false, 2, 0);
        x.record(true, 4, 0);
        assert_eq!(x.mtp, t(1, 2, 0));
        assert_eq!(x.copy, t(2, 8, 4));
        let a = x.aggregate();
        assert_eq!(a, t(3, 10, 4));
        assert_eq!(a.runs, x.mtp.runs + x.copy.runs);
        assert_eq!(a.proposed, x.mtp.proposed + x.copy.proposed);
        assert_eq!(a.accepted, x.mtp.accepted + x.copy.accepted);
    }

    // A proposal of width 0 verified nothing: it is no run, for either method.
    #[test]
    fn zero_width_is_no_run() {
        let mut x = SpecTally::default();
        x.record(false, 0, 0);
        x.record(true, 0, 0);
        assert_eq!(x, SpecTally::default());
        assert_eq!(x.aggregate(), t(0, 0, 0));
    }

    // The driver records the width that was sent for verification (a draft the round trimmed is not in it),
    // so a trimmed 8-token draft that verified 3 tokens counts 3 proposed.
    #[test]
    fn trimmed_draft_counts_its_verified_width() {
        let mut x = SpecTally::default();
        x.record(false, 3, 3);
        assert_eq!(x.mtp, t(1, 3, 3));
        // A trimmed-to-zero draft is a zero-width proposal.
        x.record(false, 0, 0);
        assert_eq!(x.mtp, t(1, 3, 3));
    }

    // Accepted never exceeds proposed (the bonus token is not a draft).
    #[test]
    fn accepted_is_clamped_to_proposed() {
        let mut x = SpecTally::default();
        x.record(true, 2, 5);
        assert_eq!(x.copy, t(1, 2, 2));
    }

    #[test]
    fn per_position_sum_equals_accepted_for_mixed_rounds() {
        let mut x = SpecTally::default();
        x.record(false, 3, 2);
        x.record(true, 12, 9);
        x.record(true, 4, 0);
        x.record(false, 8, 8);
        let a = x.aggregate();
        let len = 8.max(x.widest);
        let pos = x.aggregate_per_pos(len);
        assert_eq!(pos.iter().sum::<u64>(), a.accepted);
        assert_eq!(a.accepted, 2 + 9 + 8);
        // Position 0 was accepted by 3 of the 4 runs (the copy run with 0 accepted is the exception).
        assert_eq!(pos[0], 3);
        assert_eq!(pos[8], 1);
        assert_eq!(pos.len(), 12);
        // Never above the runs.
        assert!(pos.iter().all(|&v| v <= a.runs));
        // Per method as well.
        assert_eq!(x.mtp_pos.iter().sum::<u64>(), x.mtp.accepted);
        assert_eq!(x.copy_pos.iter().sum::<u64>(), x.copy.accepted);
    }

    #[test]
    fn reset_clears_everything() {
        let mut x = SpecTally::default();
        x.record(false, 3, 1);
        x.record(true, 4, 3);
        x.reset();
        assert_eq!(x, SpecTally::default());
        x.record(true, 1, 1);
        assert_eq!(x.aggregate(), t(1, 1, 1));
    }
}

#[cfg(test)]
mod soft_cap_tests {
    use super::SoftCap;

    #[test]
    fn caps_after_slow_padded_rounds_and_releases_after_fast_ones() {
        let mut c = SoftCap::new(180.0, 0.3, 48);
        // Rounds of 32 rows or fewer never move it.
        assert_eq!(c.observe(32, 500.0), None);
        assert_eq!(c.ewma, None);
        // Copy-diverse-like 64-body rounds (167 ms): no cap.
        for _ in 0..10 {
            assert_eq!(c.observe(64, 167.0), None);
        }
        // Code-like 48-body rounds at 177 ms predict 198 ms at 64 rows: the cap comes on within a few rounds.
        let on = (0..10).position(|_| c.observe(48, 177.0) == Some(48)).expect("never capped");
        assert!(on <= 3, "capped only after {} slow rounds", on + 1);
        assert_eq!(c.set, 48);
        // Fast 48-body rounds again (140 ms, 157 predicted): released.
        assert!((0..20).any(|_| c.observe(48, 140.0) == Some(0)), "never released");
        assert_eq!((c.set, c.switches), (0, 2));
    }

    #[test]
    fn second_tier_caps_at_32_and_probes_back() {
        let mut c = SoftCap::new(180.0, 0.3, 48).with_tier2(32, 4);
        // Code-like 48-body rounds (177 ms, 198 predicted): the first tier only.
        for _ in 0..10 {
            c.observe(48, 177.0);
        }
        assert_eq!(c.set, 48);
        // Prose-like 48-body rounds (190 ms, 213 predicted, over 180 x 1.12): the second tier.
        assert!((0..10).any(|_| c.observe(48, 190.0) == Some(32)), "never reached 32");
        // Exact rounds only while at 32; after 4 of them the cap drops back to 48.
        assert_eq!((0..3).filter_map(|_| c.observe(32, 120.0)).count(), 0);
        assert_eq!(c.observe(24, 110.0), Some(48));
        // A slow padded round sends it back to 32; fast ones (copy-diverse, 145 ms at 48) release it fully.
        assert_eq!(c.observe(48, 190.0), Some(32));
        assert_eq!((0..4).filter_map(|_| c.observe(32, 120.0)).last(), Some(48));
        assert!((0..20).any(|_| c.observe(48, 145.0) == Some(0)), "never released");
        // Without a second tier, the same rounds stop at 48.
        let mut one = SoftCap::new(180.0, 0.3, 48);
        assert!((0..20).all(|_| one.observe(48, 190.0) != Some(32)));
        assert_eq!(one.set, 48);
    }
}
