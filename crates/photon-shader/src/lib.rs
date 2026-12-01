//! Photon shader language: lexer, parser, type checker, reference interpreter,
//! GPU code generator and linker.

pub mod ast;
pub mod codegen;
pub mod error;
pub mod eval;
pub mod lexer;
pub mod link;
pub mod parser;
pub mod types;

pub use ast::{Type, *};
pub use codegen::{generate, StageLayout};
pub use error::{LinkError, SResult, ShaderError};
pub use eval::{evaluate, EvalError, EvalOutput, NoTextureBinding, TextureBinding, Value};
pub use link::{compile_stage, link, Linked, StageProgram, VaryingLink};
pub use parser::parse;
pub use types::{analyze, Analyzed};
