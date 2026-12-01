//! The Photon scene layer: programs, textures, meshes, command buffers and a
//! renderer that runs linked shaders on the software GPU and rasterizes them.
//!
//! A [`Scene`] owns meshes and programs plus a [`CommandBuffer`]. Rendering is
//! deterministic: shader execution, clipping, coverage and blending all use the
//! same fixed conventions every run.

pub mod camera;
pub mod command;
pub mod mesh;
pub mod program;
pub mod reference;
pub mod renderer;
pub mod showcase;
pub mod texture;

pub use camera::Camera;
pub use command::{Command, CommandBuffer, DrawCall, DrawTrace, RenderReport, RenderResult, Scene};
pub use mesh::{Mesh, MeshBuilder};
pub use program::Program;
pub use renderer::{DrawReport, Renderer};
pub use texture::{FilterMode, Texture2D, WrapMode};

use std::fmt;

use photon_gpu::ExecError;
use photon_raster::RasterError;

/// A typed scene, resource or shader-execution error.
#[derive(Clone, Debug, PartialEq)]
pub enum SceneError {
    /// A mesh failed validation.
    BadMesh(String),
    /// A program or draw call is inconsistent.
    BadProgram(String),
    /// An index in a command buffer is out of range.
    BadIndex {
        /// What the index refers to.
        kind: &'static str,
        /// The offending index.
        index: usize,
        /// Available resource count.
        count: usize,
    },
    /// A uniform is declared but never bound.
    MissingUniform(String),
    /// A sampler is declared but has no texture.
    MissingTexture(String),
    /// A uniform value has the wrong type.
    UniformType {
        /// Uniform name.
        name: String,
        /// Declared type name.
        expected: String,
        /// Supplied type name.
        found: String,
    },
    /// The vertex stage failed or did not produce a position.
    VertexStage {
        /// Vertex index within the draw.
        index: u32,
        /// Execution error.
        message: String,
    },
    /// The fragment stage failed or did not produce a color.
    FragmentStage {
        /// Pixel x.
        x: u32,
        /// Pixel y.
        y: u32,
        /// Execution error.
        message: String,
    },
    /// The rasterizer rejected framebuffer or pipeline state.
    Raster(RasterError),
    /// A texture could not be created.
    Texture(String),
    /// A feature is not available in the selected renderer.
    Unsupported(String),
}

impl fmt::Display for SceneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SceneError::BadMesh(message) => write!(f, "invalid mesh: {message}"),
            SceneError::BadProgram(message) => write!(f, "invalid program: {message}"),
            SceneError::BadIndex { kind, index, count } => {
                write!(f, "{kind} index {index} is out of range ({count} available)")
            }
            SceneError::MissingUniform(name) => write!(f, "uniform `{name}` is not bound"),
            SceneError::MissingTexture(name) => write!(f, "texture `{name}` is not bound"),
            SceneError::UniformType {
                name,
                expected,
                found,
            } => write!(
                f,
                "uniform `{name}` is declared as {expected} but bound as {found}"
            ),
            SceneError::VertexStage { index, message } => {
                write!(f, "vertex {index}: {message}")
            }
            SceneError::FragmentStage { x, y, message } => {
                write!(f, "fragment ({x}, {y}): {message}")
            }
            SceneError::Raster(error) => write!(f, "rasterizer error: {error}"),
            SceneError::Texture(message) => write!(f, "texture error: {message}"),
            SceneError::Unsupported(message) => write!(f, "unsupported: {message}"),
        }
    }
}

impl std::error::Error for SceneError {}

impl From<RasterError> for SceneError {
    fn from(error: RasterError) -> Self {
        SceneError::Raster(error)
    }
}

impl From<ExecError> for SceneError {
    fn from(error: ExecError) -> Self {
        SceneError::BadProgram(error.to_string())
    }
}
