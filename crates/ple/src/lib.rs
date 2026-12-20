//! The PLE n-gram memory: row-id hashing and row reads from the checkpoint.
//! The pinned row cache, the io_uring reader thread and the per-round index
//! table the round graph waits on.

pub mod cache;
pub mod hash;
pub mod kv_weights;
pub mod latency;
pub mod reader;
pub mod round;
pub mod stall;
pub mod table;
pub mod trace;
pub mod wait;

#[cfg(test)]
mod rig;

pub use hash::{CONTEXT_LEN, NUM_HEADS, NgramHasher};
pub use table::{NV_ROW_BYTES, PleTable, ROW_BYTES, RowFormat, e2m1_to_f32, fp8_e4m3fn_to_f32};
pub use reader::{PleReader, ReaderConfig, ReaderError, ReaderFailure, ReaderStats};
pub use round::RoundTable;
