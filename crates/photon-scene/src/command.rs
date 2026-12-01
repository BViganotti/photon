//! Command buffers and scenes.

use std::collections::BTreeMap;

use photon_raster::{DrawStats, Framebuffer, PixelRecord, PipelineState};
use photon_shader::Value;

use crate::mesh::Mesh;
use crate::program::Program;
use crate::renderer::{DrawReport, Renderer};
use crate::texture::Texture2D;
use crate::SceneError;

/// One draw with its per-draw overrides.
#[derive(Clone, Debug)]
pub struct DrawCall {
    /// Index into [`Scene::meshes`].
    pub mesh: usize,
    /// Index into [`Scene::programs`].
    pub program: usize,
    /// Fixed-function state. A zero-sized viewport means "full framebuffer".
    pub state: PipelineState,
    /// Uniform overrides for this draw.
    pub uniforms: BTreeMap<String, Value>,
    /// Texture overrides for this draw.
    pub textures: BTreeMap<String, Texture2D>,
    /// Human-readable label shown in draw-call traces.
    pub label: String,
}

impl DrawCall {
    /// A draw with default pipeline state and no overrides.
    pub fn new(mesh: usize, program: usize) -> Self {
        Self {
            mesh,
            program,
            state: PipelineState::default(),
            uniforms: BTreeMap::new(),
            textures: BTreeMap::new(),
            label: String::new(),
        }
    }

    /// Set the trace label for this draw.
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = label.into();
        self
    }

    /// Replace the pipeline state.
    pub fn with_state(mut self, state: PipelineState) -> Self {
        self.state = state;
        self
    }

    /// Add a uniform override.
    pub fn with_uniform(mut self, name: impl Into<String>, value: Value) -> Self {
        self.uniforms.insert(name.into(), value);
        self
    }

    /// Add a texture override.
    pub fn with_texture(mut self, name: impl Into<String>, texture: Texture2D) -> Self {
        self.textures.insert(name.into(), texture);
        self
    }

    /// Set a uniform override in place.
    pub fn set_uniform(&mut self, name: impl Into<String>, value: Value) {
        self.uniforms.insert(name.into(), value);
    }

    /// Set a texture override in place.
    pub fn set_texture(&mut self, name: impl Into<String>, texture: Texture2D) {
        self.textures.insert(name.into(), texture);
    }
}

/// A recorded command.
#[derive(Clone, Debug)]
pub enum Command {
    /// Clear color, depth and stencil.
    Clear {
        /// Clear color.
        color: [u8; 4],
        /// Clear depth.
        depth: f32,
        /// Clear stencil.
        stencil: u8,
    },
    /// Draw a mesh.
    Draw(DrawCall),
}

/// An ordered list of commands.
#[derive(Clone, Debug, Default)]
pub struct CommandBuffer {
    /// Recorded commands.
    pub commands: Vec<Command>,
}

impl CommandBuffer {
    /// An empty command buffer.
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a clear.
    pub fn clear(&mut self, color: [u8; 4], depth: f32, stencil: u8) -> &mut Self {
        self.commands.push(Command::Clear {
            color,
            depth,
            stencil,
        });
        self
    }

    /// Record a draw.
    pub fn draw(&mut self, call: DrawCall) -> &mut Self {
        self.commands.push(Command::Draw(call));
        self
    }

    /// Number of commands.
    pub fn len(&self) -> usize {
        self.commands.len()
    }

    /// Whether there are no commands.
    pub fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }
}

/// One row of a draw-call trace.
#[derive(Clone, Debug)]
pub struct DrawTrace {
    /// Label copied from the draw call.
    pub label: String,
    /// Mesh index.
    pub mesh: usize,
    /// Program index.
    pub program: usize,
    /// Statistics for this draw.
    pub report: DrawReport,
}

/// A rendered scene: aggregate report, draw trace and per-pixel provenance.
#[derive(Clone, Debug)]
pub struct RenderResult {
    /// Aggregate statistics.
    pub report: RenderReport,
    /// Per-draw statistics in command order.
    pub trace: Vec<DrawTrace>,
    /// The last draw/triangle that shaded each pixel, row-major.
    pub provenance: Vec<Option<PixelRecord>>,
}

/// Aggregated statistics for a rendered scene.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RenderReport {
    /// Draws executed.
    pub draws: u64,
    /// Rasterizer statistics.
    pub stats: DrawStats,
    /// Vertex shader invocations.
    pub vertex_invocations: u64,
    /// Fragment shader invocations.
    pub fragment_invocations: u64,
    /// Vertex shader instructions.
    pub vertex_steps: u64,
    /// Fragment shader instructions.
    pub fragment_steps: u64,
    /// Texture samples.
    pub texture_samples: u64,
}

impl RenderReport {
    fn add(&mut self, report: DrawReport) {
        self.draws += 1;
        self.stats += report.stats;
        self.vertex_invocations += report.vertex_invocations;
        self.fragment_invocations += report.fragment_invocations;
        self.vertex_steps += report.vertex_steps;
        self.fragment_steps += report.fragment_steps;
        self.texture_samples += report.texture_samples;
    }
}

/// A scene owns its meshes and programs and records a command buffer.
#[derive(Clone, Debug, Default)]
pub struct Scene {
    /// Meshes referenced by draw calls.
    pub meshes: Vec<Mesh>,
    /// Programs referenced by draw calls.
    pub programs: Vec<Program>,
    /// Recorded commands.
    pub commands: CommandBuffer,
    /// Execution limits used when rendering.
    pub limits: photon_gpu::Limits,
}

impl Scene {
    /// An empty scene with default execution limits.
    pub fn new() -> Self {
        Self {
            meshes: Vec::new(),
            programs: Vec::new(),
            commands: CommandBuffer::new(),
            limits: photon_gpu::Limits::default(),
        }
    }

    /// Add a mesh and return its index.
    pub fn add_mesh(&mut self, mesh: Mesh) -> usize {
        self.meshes.push(mesh);
        self.meshes.len() - 1
    }

    /// Add a program and return its index.
    pub fn add_program(&mut self, program: Program) -> usize {
        self.programs.push(program);
        self.programs.len() - 1
    }

    /// Mutable access to a program.
    pub fn program_mut(&mut self, index: usize) -> Option<&mut Program> {
        self.programs.get_mut(index)
    }

    /// Mutable access to a mesh.
    pub fn mesh_mut(&mut self, index: usize) -> Option<&mut Mesh> {
        self.meshes.get_mut(index)
    }

    /// Record a clear.
    pub fn clear(&mut self, color: [u8; 4], depth: f32, stencil: u8) -> &mut Self {
        self.commands.clear(color, depth, stencil);
        self
    }

    /// Record a draw and return its command index.
    pub fn draw(&mut self, call: DrawCall) -> usize {
        self.commands.draw(call);
        self.commands.len() - 1
    }

    /// Check all indices and mesh attribute ranges.
    pub fn validate(&self) -> Result<(), SceneError> {
        for (index, mesh) in self.meshes.iter().enumerate() {
            mesh.validate().map_err(|error| match error {
                SceneError::BadMesh(message) => {
                    SceneError::BadMesh(format!("mesh {index}: {message}"))
                }
                other => other,
            })?;
        }
        for command in &self.commands.commands {
            if let Command::Draw(call) = command {
                if call.mesh >= self.meshes.len() {
                    return Err(SceneError::BadIndex {
                        kind: "mesh",
                        index: call.mesh,
                        count: self.meshes.len(),
                    });
                }
                if call.program >= self.programs.len() {
                    return Err(SceneError::BadIndex {
                        kind: "program",
                        index: call.program,
                        count: self.programs.len(),
                    });
                }
            }
        }
        Ok(())
    }

    /// Execute the command buffer into a framebuffer.
    pub fn render(&self, framebuffer: &mut Framebuffer) -> Result<RenderReport, SceneError> {
        self.render_with_trace(framebuffer).map(|(report, _)| report)
    }

    /// Execute the command buffer and return a per-draw trace.
    pub fn render_with_trace(
        &self,
        framebuffer: &mut Framebuffer,
    ) -> Result<(RenderReport, Vec<DrawTrace>), SceneError> {
        let result = self.render_with_provenance(framebuffer)?;
        Ok((result.report, result.trace))
    }

    /// Execute the command buffer and record per-pixel provenance.
    pub fn render_with_provenance(
        &self,
        framebuffer: &mut Framebuffer,
    ) -> Result<RenderResult, SceneError> {
        self.validate()?;
        let mut renderer = Renderer::new(self.limits);
        let mut report = RenderReport::default();
        let mut trace = Vec::new();
        let mut provenance = vec![None; framebuffer.pixels()];
        let width = framebuffer.width();
        let height = framebuffer.height();
        for command in &self.commands.commands {
            match command {
                Command::Clear {
                    color,
                    depth,
                    stencil,
                } => framebuffer.clear(*color, *depth, *stencil),
                Command::Draw(call) => {
                    let mesh = &self.meshes[call.mesh];
                    let program = &self.programs[call.program];
                    let mut state = call.state;
                    if state.viewport.width == 0 || state.viewport.height == 0 {
                        state.viewport = photon_raster::Viewport::full(width, height);
                    }
                    let draw_index = trace.len() as u32;
                    let draw = renderer.draw_with_provenance(
                        framebuffer,
                        program,
                        mesh,
                        &state,
                        &call.uniforms,
                        &call.textures,
                        &mut provenance,
                        draw_index,
                    )?;
                    report.add(draw);
                    trace.push(DrawTrace {
                        label: call.label.clone(),
                        mesh: call.mesh,
                        program: call.program,
                        report: draw,
                    });
                }
            }
        }
        Ok(RenderResult {
            report,
            trace,
            provenance,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::Mesh;
    use crate::program::Program;
    use photon_math::Vec4;

    fn fullscreen_program() -> Program {
        Program::compile(
            "fullscreen",
            r#"
            attribute vec3 a_position;
            varying vec2 v_uv;
            void main() {
                v_uv = a_position.xy * 0.5 + 0.5;
                gl_Position = vec4(a_position, 1.0);
            }
            "#,
            r#"
            uniform vec4 u_tint;
            varying vec2 v_uv;
            void main() {
                gl_FragColor = vec4(v_uv, 0.5, 1.0) * u_tint;
            }
            "#,
        )
        .unwrap()
    }

    fn fullscreen_mesh() -> Mesh {
        let mut mesh = Mesh::default();
        mesh.positions = vec![
            photon_math::Vec3::new(-1.0, -1.0, 0.0),
            photon_math::Vec3::new(3.0, -1.0, 0.0),
            photon_math::Vec3::new(-1.0, 3.0, 0.0),
        ];
        mesh.normals = vec![photon_math::Vec3::new(0.0, 0.0, 1.0); 3];
        mesh.uvs = vec![photon_math::Vec2::ZERO; 3];
        mesh.colors = vec![Vec4::ONE; 3];
        mesh.indices = vec![0, 1, 2];
        mesh
    }

    #[test]
    fn renders_a_fullscreen_triangle() {
        let mut scene = Scene::new();
        let mesh = scene.add_mesh(fullscreen_mesh());
        let mut program = fullscreen_program();
        program
            .set_uniform("u_tint", Value::vec4(1.0, 1.0, 1.0, 1.0))
            .unwrap();
        let program_index = scene.add_program(program);
        scene.clear([0, 0, 0, 255], 1.0, 0);
        scene.draw(DrawCall::new(mesh, program_index));
        let mut fb = Framebuffer::new(32, 24).unwrap();
        let report = scene.render(&mut fb).unwrap();
        assert_eq!(report.draws, 1);
        assert_eq!(report.stats.triangles_submitted, 1);
        assert_eq!(report.stats.fragments, 32 * 24);
        let color = fb.color_at(16, 12).unwrap();
        assert!(color[0] > 100 && color[1] > 100 && color[2] > 100, "{color:?}");
        let again = scene.render(&mut fb).unwrap();
        assert_eq!(report, again);
        assert_eq!(fb.color_hash(), {
            let mut fb2 = Framebuffer::new(32, 24).unwrap();
            scene.render(&mut fb2).unwrap();
            fb2.color_hash()
        });
    }

    #[test]
    fn per_draw_uniform_override_wins() {
        let mut scene = Scene::new();
        let mesh = scene.add_mesh(fullscreen_mesh());
        let mut program = fullscreen_program();
        program.set_uniform("u_tint", Value::vec4(1.0, 0.0, 0.0, 1.0)).unwrap();
        let program_index = scene.add_program(program);
        scene.draw(
            DrawCall::new(mesh, program_index)
                .with_uniform("u_tint", Value::vec4(0.0, 1.0, 0.0, 1.0)),
        );
        let mut fb = Framebuffer::new(8, 8).unwrap();
        scene.render(&mut fb).unwrap();
        let color = fb.color_at(4, 4).unwrap();
        assert_eq!(color[2], 0);
        assert!(color[1] > 0);
    }

    #[test]
    fn missing_resources_are_typed() {
        let mut scene = Scene::new();
        let mesh = scene.add_mesh(fullscreen_mesh());
        let program = scene.add_program(fullscreen_program());
        scene.draw(DrawCall::new(mesh, program));
        let mut fb = Framebuffer::new(4, 4).unwrap();
        assert_eq!(
            scene.render(&mut fb),
            Err(SceneError::MissingUniform("u_tint".into()))
        );
        let mut scene = Scene::new();
        scene.add_mesh(fullscreen_mesh());
        scene.draw(DrawCall::new(0, 0));
        assert!(matches!(
            scene.validate(),
            Err(SceneError::BadIndex { kind: "program", .. })
        ));
        scene.commands.commands.clear();
        scene.draw(DrawCall::new(4, 0));
        assert!(matches!(
            scene.validate(),
            Err(SceneError::BadIndex { kind: "mesh", .. })
        ));
    }

    #[test]
    fn provenance_records_the_winning_draw_and_triangle() {
        let mut scene = Scene::new();
        let mesh = scene.add_mesh(fullscreen_mesh());
        let mut program = fullscreen_program();
        program
            .set_uniform("u_tint", Value::vec4(1.0, 1.0, 1.0, 1.0))
            .unwrap();
        let program_index = scene.add_program(program);
        scene.clear([0, 0, 0, 255], 1.0, 0);
        let mut state = PipelineState::for_framebuffer(16, 12);
        state.depth.test = false;
        scene.draw(
            DrawCall::new(mesh, program_index)
                .with_label("first")
                .with_state(state),
        );
        scene.draw(
            DrawCall::new(mesh, program_index)
                .with_label("second")
                .with_state(state),
        );
        let mut framebuffer = Framebuffer::new(16, 12).unwrap();
        let result = scene.render_with_provenance(&mut framebuffer).unwrap();
        assert_eq!(result.provenance.len(), 16 * 12);
        assert_eq!(result.trace.len(), 2);
        for record in &result.provenance {
            let record = record.expect("fullscreen coverage");
            assert_eq!(record.draw, 1, "the second draw won");
            assert_eq!(record.triangle, 0);
        }
    }

    #[test]
    fn command_buffer_order_is_preserved() {
        let mut scene = Scene::new();
        let mesh = scene.add_mesh(fullscreen_mesh());
        let program_index = scene.add_program(fullscreen_program());
        scene.clear([10, 20, 30, 255], 1.0, 0);
        scene.draw(
            DrawCall::new(mesh, program_index)
                .with_uniform("u_tint", Value::vec4(1.0, 1.0, 1.0, 1.0)),
        );
        assert_eq!(scene.commands.len(), 2);
        let mut fb = Framebuffer::new(4, 4).unwrap();
        scene.render(&mut fb).unwrap();
        assert_eq!(scene.commands.commands.len(), 2);
    }
}
