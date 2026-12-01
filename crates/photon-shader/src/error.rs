//! Shader diagnostics.
//!
//! Every compile error names the stage and the exact 1-based line and column in
//! the original source. Linker errors may aggregate one error per stage.

use std::fmt;

use photon_gpu::Stage;

/// A shader compile/link error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShaderError {
    /// Stage the error belongs to.
    pub stage: Stage,
    /// 1-based line.
    pub line: u32,
    /// 1-based column (Unicode scalar position, not bytes).
    pub col: u32,
    /// Human-readable message.
    pub message: String,
}

impl ShaderError {
    /// Construct an error.
    pub fn new(stage: Stage, line: u32, col: u32, message: impl Into<String>) -> Self {
        Self {
            stage,
            line,
            col,
            message: message.into(),
        }
    }
}

impl fmt::Display for ShaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} shader {}:{}: {}",
            self.stage, self.line, self.col, self.message
        )
    }
}

impl std::error::Error for ShaderError {}

/// Result alias for a single-stage compile.
pub type SResult<T> = Result<T, ShaderError>;

/// A link failure with one or more diagnostics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkError {
    /// Collected errors, stage-tagged.
    pub errors: Vec<ShaderError>,
}

impl LinkError {
    /// A single-error link failure.
    pub fn one(error: ShaderError) -> Self {
        Self {
            errors: vec![error],
        }
    }
}

impl fmt::Display for LinkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, error) in self.errors.iter().enumerate() {
            if i != 0 {
                f.write_str("; ")?;
            }
            write!(f, "{error}")?;
        }
        Ok(())
    }
}

impl std::error::Error for LinkError {}
