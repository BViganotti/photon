//! Photon GPU: instruction set, assembler, deterministic executor and the
//! texture sampling interface used by texture units.

pub mod asm;
pub mod exec;
pub mod isa;
pub mod mathfn;

pub use exec::{execute, ExecError, Execution, Inputs, Limits, NoTextures, TextureSource};
pub use isa::{
    mask_for_width, Instr, IsaError, Lit, Op, Program, Src, Stage, Swizzle, INPUT_SLOTS,
    OUTPUT_SLOTS, REG_COUNT,
};

/// Re-export the math vector type so downstream crates can use one type.
pub use photon_math::{Mat2, Mat3, Mat4, Vec2, Vec3, Vec4};
