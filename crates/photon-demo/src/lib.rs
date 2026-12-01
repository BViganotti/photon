//! Photon Run: a deterministic low-poly game rendered entirely by the Photon
//! software GPU. The crate owns the simulation, procedural assets, 5x7 HUD
//! font and frame hashing used by tests and the Studio.

pub mod assets;
pub mod font;
pub mod game;

pub use font::{Font, HudMesh};
pub use game::{
    Entity, EntityKind, Game, Input, Particle, DEFAULT_HEIGHT, DEFAULT_WIDTH, FIXED_DT,
    TICKS_PER_SECOND,
};
