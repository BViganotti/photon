//! Photon Studio: an embedded loopback workbench for the software GPU.
//!
//! The HTTP server, JSON codec, UI assets and API live in this crate. It binds
//! to loopback only and ships no external assets or runtime dependencies.

pub mod api;
pub mod assets;
pub mod http;
pub mod json;
pub mod selftest;
pub mod server;

pub use api::StudioState;
pub use server::{serve, start, RunningStudio};
