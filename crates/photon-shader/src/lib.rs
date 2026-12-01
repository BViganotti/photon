//! Photon shader language: lexer, parser, type checker, reference interpreter,
//! GPU code generator and linker.

pub mod ast;
pub mod error;
pub mod lexer;
pub mod parser;

pub use ast::{Type, *};
pub use error::{LinkError, SResult, ShaderError};
pub use parser::parse;
