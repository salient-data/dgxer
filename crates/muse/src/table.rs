//! The place of the Qwen models' n-gram table. The server's worker asks an engine whether its table reader still serves;
//! Muse Glimmer has no table, so it always does.

use std::sync::Arc;

use dgx_ple::ReaderFailure;

#[derive(Clone, Default)]
pub struct NoTable {
    /// Read by nothing here; the worker sets it around a host-decoded step.
    pub defer: bool,
    failure: Arc<ReaderFailure>,
}

impl NoTable {
    pub fn failed(&self) -> Option<String> {
        None
    }

    /// A cell that nobody writes.
    pub fn failure(&self) -> Arc<ReaderFailure> {
        self.failure.clone()
    }

    pub fn round_table(&self) -> Self {
        self.clone()
    }

    pub fn release_waits(&self) {}

    pub fn reader(&mut self) -> &mut Self {
        self
    }

    pub fn table(&self) -> &Self {
        self
    }

    pub fn version(&self) -> u32 {
        0
    }

    pub fn consumed(&self) -> u32 {
        0
    }

    pub fn ready(&self) -> u32 {
        0
    }

    pub fn is_complete(&self) -> bool {
        true
    }
}
