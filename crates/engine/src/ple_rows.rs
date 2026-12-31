//! PLE rows through the PLE reader subsystem (`dgx_ple::PleReader`).
//!
//! Per step the host hashes the 16 n-gram row ids of each token and submits
//! them as one round; the reader thread reads misses with io_uring O_DIRECT
//! while the GPU runs the embedding and layer 0. The forward joins the round
//! before `ple_gather` (`cuStreamWaitValue32(complete == 1)`) and releases it
//! after (`ple_round_done`), so a graph replay never gathers an unread row.
use std::sync::Arc;

use dgx_gpu::{Context, sys::CUdeviceptr};
use dgx_ple::{CONTEXT_LEN, NUM_HEADS, NgramHasher, PleReader, PleTable, ReaderConfig, RowFormat};

use crate::{Error, Result};

pub struct PleRows {
    hasher: NgramHasher,
    reader: PleReader,
    /// Per lane: `[tok[t-1], tok[t-2]]` of the lane's next token.
    contexts: Vec<[i64; CONTEXT_LEN]>,
    /// When set, [`submit`](Self::submit) queues each round's row ids instead of
    /// handing them to the reader: the speculative round driver, which submits
    /// rounds in its graphs' launch order, drains them with [`take_deferred`](Self::take_deferred).
    pub defer: bool,
    deferred: Vec<Vec<i64>>,
    format: RowFormat,
    /// The most tokens one round may carry (the round table's capacity over `NUM_HEADS`).
    max_round_tokens: usize,
}

impl PleRows {
    /// `max_round_tokens`: the most tokens one round carries (a whole prompt for prefill).
    ///
    /// The overflow reserve is capped at [`dgx_ple::reader::DEFAULT_OVERFLOW_SLOTS`] rows: for tools whose rounds
    /// may carry a whole context. A round that needs more (more rows beyond the ways of their sets than that) fails
    /// the reader with an error. The server uses [`with_round_bound`](Self::with_round_bound).
    pub fn new(ctx: &Arc<Context>, hasher: NgramHasher, table: PleTable, max_round_tokens: usize) -> Result<Self> {
        let overflow = (max_round_tokens * NUM_HEADS).min(dgx_ple::reader::DEFAULT_OVERFLOW_SLOTS);
        Self::start(ctx, hasher, table, max_round_tokens, overflow)
    }

    /// As [`new`](Self::new) for a caller that guarantees no round carries more than `max_round_tokens` tokens
    /// (the reader refuses a larger one with an error). The overflow reserve is `max_round_tokens * 16` slots, the
    /// most distinct rows such a round holds, so a round always completes, whatever its row ids: a client cannot
    /// pick tokens that exhaust it. Pinned memory: that many slots (32 MiB at 16,384 tokens and 128-byte rows,
    /// 64 MiB at 256-byte rows).
    pub fn with_round_bound(ctx: &Arc<Context>, hasher: NgramHasher, table: PleTable, max_round_tokens: usize) -> Result<Self> {
        Self::start(ctx, hasher, table, max_round_tokens, max_round_tokens * NUM_HEADS)
    }

    fn start(ctx: &Arc<Context>, hasher: NgramHasher, table: PleTable, max_round_tokens: usize, overflow: usize) -> Result<Self> {
        // The stall supervisor flags a submitted round that makes no progress for as long as MultiRound::drain
        // allows rounds in flight (`round_watchdog_long_s`), so a long prefill pass is not a stall.
        let cfg = ReaderConfig {
            max_round_rows: max_round_tokens * NUM_HEADS,
            overflow_slots: Some(overflow),
            stall: Some(crate::round_forward::round_watchdog_long()),
            ..ReaderConfig::default()
        };
        let format = table.format;
        let reader = PleReader::start(ctx, Arc::new(table), cfg).map_err(|e| Error::Other(format!("PLE reader: {e}")))?;
        Ok(Self { hasher, reader, contexts: Vec::new(), defer: false, deferred: Vec::new(), format, max_round_tokens })
    }

    /// The most tokens one round may carry: a round of more is refused with an error when it is built
    /// ([`submit`](Self::submit), [`submit_seqs`](Self::submit_seqs), and the pass check in `Engine::open_pass`),
    /// before any wait is queued.
    pub fn max_round_tokens(&self) -> usize {
        self.max_round_tokens
    }

    fn check_round_tokens(&self, rows: usize) -> Result<()> {
        if rows > self.max_round_tokens * NUM_HEADS {
            return Err(Error::Other(format!(
                "PLE round of {} tokens exceeds the bound of {} tokens that the reader's round table and overflow reserve are sized for",
                rows / NUM_HEADS,
                self.max_round_tokens
            )));
        }
        Ok(())
    }

    /// How the table's rows are stored (FP8, or NVFP4 for FP4-Local; BF16 for Qwen4).
    pub fn format(&self) -> RowFormat {
        self.format
    }

    /// The global scale the key/value kernels take: the FP8 table's scale, or
    /// the NVFP4 table's weight_scale_2 (at Qwen4 the gather takes it). A BF16 table (Qwen4) has no scale; the Qwen4 kernels ignore their
    /// scale argument, and 1.0 stands in.
    pub fn kv_scale(&self) -> f32 {
        match self.format {
            RowFormat::Fp8 { scale_bf16 } => f32::from_bits((scale_bf16 as u32) << 16),
            RowFormat::Nvfp4 { scale2 } => scale2,
            RowFormat::Bf16 => 1.0,
        }
    }

    /// Whether rows are NVFP4 in a Qwen3.8 build: the `*_nvfp4` gather and key/value kernels, which keep the rows
    /// packed up to the multiplication.
    pub fn nvfp4(&self) -> bool {
        !dgx_shapes::IS_QWEN4 && matches!(self.format, RowFormat::Nvfp4 { .. })
    }

    /// Whether rows are NVFP4 in a Qwen4 build: `ple_gather_nvfp4_bf16` expands them to BF16 tokens, which the plain
    /// key/value kernels read.
    pub fn nvfp4_at_qwen4(&self) -> bool {
        dgx_shapes::IS_QWEN4 && matches!(self.format, RowFormat::Nvfp4 { .. })
    }

    /// Whether rows are FP8 in a Qwen4 build: the `*_f8` gather and key/value kernels (128-byte rows, 2048-byte
    /// tokens). At Qwen3.8 the plain kernels already read FP8 rows.
    pub fn fp8_at_qwen4(&self) -> bool {
        dgx_shapes::IS_QWEN4 && matches!(self.format, RowFormat::Fp8 { .. })
    }

    /// Device address of the row cache (`ple_gather`'s `cache`).
    pub fn cache_ptr(&self) -> CUdeviceptr {
        self.reader.cache_device_ptr()
    }

    /// Device address of the current round's slots (`ple_gather`'s `slots`).
    pub fn slots_ptr(&self) -> CUdeviceptr {
        self.reader.table().slots_device_ptr()
    }

    /// Device address of the round table (`ple_round_done`'s `table`).
    pub fn table_ptr(&self) -> CUdeviceptr {
        self.reader.table().device_ptr()
    }

    /// Queues the wait for the current round on `stream`: it passes once the reader has published every row.
    pub fn wait_round(&self, stream: &dgx_gpu::Stream) -> dgx_gpu::Result<()> {
        stream.wait_value32(self.reader.table().complete_device_ptr(), 1, dgx_gpu::WaitCond::Eq)
    }

    /// The reader, for the speculative round driver.
    pub fn reader(&mut self) -> &mut PleReader {
        &mut self.reader
    }

    /// Why the PLE reader is no longer serving (a failed read, a panic, a stall the supervisor flagged), or None.
    pub fn failed(&self) -> Option<String> {
        self.reader.failed()
    }

    /// The reader's failure cell, to share with the server's health check and watchdog.
    pub fn failure(&self) -> Arc<dgx_ple::ReaderFailure> {
        self.reader.failure()
    }

    /// The reader's round table, shared (the server's exit watch releases its device waits after a failure).
    pub fn round_table(&self) -> Arc<dgx_ple::RoundTable> {
        self.reader.table_arc()
    }

    pub fn hasher(&self) -> &NgramHasher {
        &self.hasher
    }

    fn context(&mut self, lane: usize) -> &mut [i64; CONTEXT_LEN] {
        if self.contexts.len() <= lane {
            self.contexts.resize(lane + 1, self.hasher.start_context());
        }
        &mut self.contexts[lane]
    }

    /// Starts a new sequence on `lane`.
    pub fn reset(&mut self, lane: usize) {
        *self.context(lane) = self.hasher.start_context();
    }

    /// Starts `lane` after `prefix` (a prefix-cache hit): the context its next token sees.
    pub fn set_prefix(&mut self, lane: usize, prefix: &[u32]) {
        let mut c = self.hasher.start_context();
        for &t in &prefix[prefix.len().saturating_sub(CONTEXT_LEN)..] {
            c = [t as i64, c[0]];
        }
        *self.context(lane) = c;
    }

    /// The rounds queued while [`defer`](Self::defer) is set, oldest first.
    pub fn take_deferred(&mut self) -> Vec<Vec<i64>> {
        std::mem::take(&mut self.deferred)
    }

    /// Submits the round of `tokens` (the next positions of `lane`'s sequence).
    /// Submits one round for several lanes: each lane's tokens (the next positions of
    /// that lane), rows in the order given.
    pub fn submit_seqs(&mut self, seqs: &[(usize, &[u32])]) -> Result<()> {
        let mut rows = Vec::new();
        for &(lane, tokens) in seqs {
            let mut c = *self.context(lane);
            for &t in tokens {
                rows.extend_from_slice(&self.hasher.row_ids(t as i64, c));
                c = [t as i64, c[0]];
            }
            *self.context(lane) = c;
        }
        self.check_round_tokens(rows.len())?;
        if self.defer {
            self.deferred.push(rows);
            return Ok(());
        }
        self.reader.submit_round(rows).map_err(|e| Error::Other(format!("PLE reader: {e}")))?;
        Ok(())
    }

    pub fn submit(&mut self, lane: usize, tokens: &[u32]) -> Result<()> {
        let mut rows = Vec::with_capacity(tokens.len() * NUM_HEADS);
        let mut c = *self.context(lane);
        for &t in tokens {
            rows.extend_from_slice(&self.hasher.row_ids(t as i64, c));
            c = [t as i64, c[0]];
        }
        *self.context(lane) = c;
        self.check_round_tokens(rows.len())?;
        if self.defer {
            self.deferred.push(rows);
            return Ok(());
        }
        self.reader.submit_round(rows).map_err(|e| Error::Other(format!("PLE reader: {e}")))?;
        Ok(())
    }
}
