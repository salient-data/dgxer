//! PLE rows through the PLE reader subsystem (`dgx_ple::PleReader`).
//!
//! Per step the host hashes the 16 n-gram row ids of each token and submits
//! them as one round; the reader thread reads misses with io_uring O_DIRECT
//! while the GPU runs the embedding and layer 0. The forward joins the round
//! before `ple_gather` (`cuStreamWaitValue32(ready >= 16 R)`) and releases it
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
}

impl PleRows {
    /// `max_round_tokens`: the most tokens one round carries (a whole prompt for prefill).
    pub fn new(ctx: &Arc<Context>, hasher: NgramHasher, table: PleTable, max_round_tokens: usize) -> Result<Self> {
        let cfg = ReaderConfig { max_round_rows: max_round_tokens * NUM_HEADS, ..ReaderConfig::default() };
        let format = table.format;
        let reader = PleReader::start(ctx, Arc::new(table), cfg).map_err(|e| Error::Other(format!("PLE reader: {e}")))?;
        Ok(Self { hasher, reader, contexts: Vec::new(), defer: false, deferred: Vec::new(), format })
    }

    /// How the table's rows are stored (FP8, or NVFP4 for FP4-Local).
    pub fn format(&self) -> RowFormat {
        self.format
    }

    /// The global scale the key/value kernels take: the FP8 table's scale, or
    /// the NVFP4 table's weight_scale_2.
    pub fn kv_scale(&self) -> f32 {
        match self.format {
            RowFormat::Fp8 { scale_bf16 } => f32::from_bits((scale_bf16 as u32) << 16),
            RowFormat::Nvfp4 { scale2 } => scale2,
        }
    }

    /// Whether rows are NVFP4 (the `*_nvfp4` gather and key/value kernels).
    pub fn nvfp4(&self) -> bool {
        matches!(self.format, RowFormat::Nvfp4 { .. })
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

    /// Device address of the round's ready counter (the forward waits on it).
    pub fn ready_ptr(&self) -> CUdeviceptr {
        self.reader.table().ready_device_ptr()
    }

    /// The reader, for the speculative round driver.
    pub fn reader(&mut self) -> &mut PleReader {
        &mut self.reader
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
        if self.defer {
            self.deferred.push(rows);
            return Ok(());
        }
        self.reader.submit_round(rows).map_err(|e| Error::Other(format!("PLE reader: {e}")))?;
        Ok(())
    }
}
