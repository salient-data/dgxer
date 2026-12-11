//! The speculative round. So far: the host-side layout of the sampling and
//! acceptance kernels' inputs and outputs (kernels/sample.cu) and of the MTP
//! draft head (kernels/mtp.cu).

pub mod depth;
pub mod draft;
pub mod driver;
pub mod mtp;
pub mod round;
pub mod sample;
