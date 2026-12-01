//! Development tools for Photon: fuzzing, benchmarks and golden images.
//!
//! These binaries are not part of the browser product surface. They generate
//! deterministic corpora and measure the real software pipeline.

pub mod bench;
pub mod fuzz;
pub mod golden;
