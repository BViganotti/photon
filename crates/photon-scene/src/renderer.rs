//! Shader execution and rasterization for one draw.

use std::collections::BTreeMap;

use photon_gpu::{execute, Inputs, Limits, TextureSource};
use photon_math::Vec4;
use photon_raster::{
    draw_arrays_with_provenance, DrawStats, Fragment, FragmentShader, Framebuffer, PixelRecord,
    PipelineState, Vertex, VARYING_SLOTS,
};
use photon_shader::{StageProgram, Type, Value};

use crate::mesh::Mesh;
use crate::program::{uniform_type_accepts, Program};
use crate::texture::Texture2D;
use crate::SceneError;

/// Statistics for one draw.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DrawReport {
    /// Rasterizer statistics.
    pub stats: DrawStats,
    /// Vertex shader invocations.
    pub vertex_invocations: u64,
    /// Fragment shader invocations.
    pub fragment_invocations: u64,
    /// Instructions executed by vertex shaders.
    pub vertex_steps: u64,
    /// Instructions executed by fragment shaders.
    pub fragment_steps: u64,
    /// Texture samples in both stages.
    pub texture_samples: u64,
}

impl std::ops::AddAssign for DrawReport {
    fn add_assign(&mut self, other: Self) {
        self.stats += other.stats;
        self.vertex_invocations += other.vertex_invocations;
        self.fragment_invocations += other.fragment_invocations;
        self.vertex_steps += other.vertex_steps;
        self.fragment_steps += other.fragment_steps;
        self.texture_samples += other.texture_samples;
    }
}

/// Executes linked programs over meshes and rasterizes the result.
#[derive(Clone, Copy, Debug)]
pub struct Renderer {
    /// Per-invocation execution limits.
    pub limits: Limits,
}

impl Default for Renderer {
    fn default() -> Self {
        Self {
            limits: Limits::default(),
        }
    }
}

impl Renderer {
    /// A renderer with custom execution limits.
    pub fn new(limits: Limits) -> Self {
        Self { limits }
    }

    /// Draw a mesh with a program.
    ///
    /// Uniform and texture maps override the program's defaults for this draw.
    pub fn draw(
        &mut self,
        framebuffer: &mut Framebuffer,
        program: &Program,
        mesh: &Mesh,
        state: &PipelineState,
        uniforms: &BTreeMap<String, Value>,
        textures: &BTreeMap<String, Texture2D>,
    ) -> Result<DrawReport, SceneError> {
        self.draw_inner(framebuffer, program, mesh, state, uniforms, textures, None, 0)
    }

    /// Draw a mesh and record per-pixel draw/triangle provenance.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_with_provenance(
        &mut self,
        framebuffer: &mut Framebuffer,
        program: &Program,
        mesh: &Mesh,
        state: &PipelineState,
        uniforms: &BTreeMap<String, Value>,
        textures: &BTreeMap<String, Texture2D>,
        provenance: &mut [Option<PixelRecord>],
        draw_index: u32,
    ) -> Result<DrawReport, SceneError> {
        self.draw_inner(
            framebuffer,
            program,
            mesh,
            state,
            uniforms,
            textures,
            Some(provenance),
            draw_index,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_inner(
        &mut self,
        framebuffer: &mut Framebuffer,
        program: &Program,
        mesh: &Mesh,
        state: &PipelineState,
        uniforms: &BTreeMap<String, Value>,
        textures: &BTreeMap<String, Texture2D>,
        provenance: Option<&mut [Option<PixelRecord>]>,
        draw_index: u32,
    ) -> Result<DrawReport, SceneError> {
        mesh.validate()?;
        let vertex_uniforms = build_uniforms(&program.linked.vertex, program, uniforms)?;
        let fragment_uniforms = build_uniforms(&program.linked.fragment, program, uniforms)?;
        let vertex_units = texture_units(&program.linked.vertex, program, textures)?;
        let fragment_units = texture_units(&program.linked.fragment, program, textures)?;
        let vertex_textures = UnitTextures {
            units: &vertex_units,
        };
        let fragment_textures = UnitTextures {
            units: &fragment_units,
        };

        let mut vertices = Vec::with_capacity(mesh.indices.len());
        let mut vertex_steps = 0u64;
        let mut vertex_samples = 0u64;
        for (invocation, &index) in mesh.indices.iter().enumerate() {
            let mut attributes = [Vec4::ZERO; 8];
            for attribute in &program.linked.vertex.analyzed.attributes {
                let slot = attribute.slot as usize;
                if slot >= attributes.len() {
                    return Err(SceneError::BadProgram(format!(
                        "attribute `{}` uses unsupported slot {slot}",
                        attribute.name
                    )));
                }
                attributes[slot] = fetch_attribute(mesh, index as usize, &attribute.name)?;
            }
            let execution = execute(
                &program.linked.vertex.program,
                &Inputs {
                    values: &attributes,
                    uniforms: &vertex_uniforms,
                    textures: &vertex_textures,
                },
                self.limits,
            )
            .map_err(|error| SceneError::VertexStage {
                index: invocation as u32,
                message: error.to_string(),
            })?;
            vertex_steps += execution.steps as u64;
            vertex_samples += execution.texture_samples as u64;
            let position = execution.output(0).ok_or_else(|| SceneError::VertexStage {
                index: invocation as u32,
                message: "vertex shader did not write gl_Position".to_string(),
            })?;
            let mut vertex = Vertex::new(position);
            for varying in &program.linked.varyings {
                let slot = varying.slot as usize;
                if slot < VARYING_SLOTS {
                    vertex.varyings[slot] = execution.output(varying.slot).unwrap_or(Vec4::ZERO);
                }
            }
            vertices.push(vertex);
        }

        let mut shader = GpuFragment {
            program,
            uniforms: &fragment_uniforms,
            textures: fragment_textures,
            limits: self.limits,
            error: None,
            steps: 0,
            samples: 0,
        };
        let stats = draw_arrays_with_provenance(
            framebuffer,
            state,
            &vertices,
            &mut shader,
            provenance,
            draw_index,
        )?;
        if let Some((x, y, message)) = shader.error {
            return Err(SceneError::FragmentStage { x, y, message });
        }
        Ok(DrawReport {
            stats,
            vertex_invocations: mesh.indices.len() as u64,
            fragment_invocations: stats.fragments,
            vertex_steps,
            fragment_steps: shader.steps,
            texture_samples: vertex_samples + shader.samples,
        })
    }
}

fn fetch_attribute(mesh: &Mesh, index: usize, name: &str) -> Result<Vec4, SceneError> {
    Ok(match name {
        "a_position" => mesh.position(index).extend(1.0),
        "a_normal" => mesh.normal(index).extend(0.0),
        "a_uv" => {
            let uv = mesh.uv(index);
            Vec4::new(uv.x, uv.y, 0.0, 0.0)
        }
        "a_color" => mesh.color(index),
        other => {
            return Err(SceneError::BadProgram(format!(
                "unsupported vertex attribute `{other}`"
            )))
        }
    })
}

fn build_uniforms(
    stage: &StageProgram,
    program: &Program,
    overrides: &BTreeMap<String, Value>,
) -> Result<Vec<Vec4>, SceneError> {
    let mut count = 0usize;
    for uniform in &stage.analyzed.uniforms {
        count = count.max(uniform.slot + uniform.ty.matrix_size().unwrap_or(1));
    }
    let mut slots = vec![Vec4::ZERO; count];
    for uniform in &stage.analyzed.uniforms {
        let value = overrides
            .get(&uniform.name)
            .or_else(|| program.uniform(&uniform.name))
            .ok_or_else(|| SceneError::MissingUniform(uniform.name.clone()))?;
        if !uniform_type_accepts(uniform.ty, value) {
            return Err(SceneError::UniformType {
                name: uniform.name.clone(),
                expected: uniform.ty.name().to_string(),
                found: value.ty.name().to_string(),
            });
        }
        let columns = uniform.ty.matrix_size().unwrap_or(1);
        for column in 0..columns {
            let mut lane = [0.0f32; 4];
            for (row, lane_value) in lane.iter_mut().enumerate() {
                *lane_value = if columns > 1 {
                    value.component(column * columns + row)
                } else {
                    value.component(row)
                };
            }
            if uniform.slot + column >= slots.len() {
                return Err(SceneError::BadProgram(format!(
                    "uniform `{}` exceeds the stage uniform buffer",
                    uniform.name
                )));
            }
            slots[uniform.slot + column] = Vec4::from_array(lane);
        }
        if uniform.ty == Type::Void {
            return Err(SceneError::BadProgram(format!(
                "uniform `{}` has type void",
                uniform.name
            )));
        }
    }
    Ok(slots)
}

fn texture_units<'a>(
    stage: &StageProgram,
    program: &'a Program,
    overrides: &'a BTreeMap<String, Texture2D>,
) -> Result<Vec<&'a Texture2D>, SceneError> {
    let mut units = Vec::with_capacity(stage.analyzed.samplers.len());
    for name in &stage.analyzed.samplers {
        let texture = overrides
            .get(name)
            .or_else(|| program.texture(name))
            .ok_or_else(|| SceneError::MissingTexture(name.clone()))?;
        units.push(texture);
    }
    Ok(units)
}

struct UnitTextures<'a> {
    units: &'a [&'a Texture2D],
}

impl TextureSource for UnitTextures<'_> {
    fn sample(&self, sampler: u16, u: f32, v: f32, lod: Option<f32>) -> [f32; 4] {
        self.units
            .get(sampler as usize)
            .map(|texture| texture.sample(u, v, lod))
            .unwrap_or([0.0, 0.0, 0.0, 1.0])
    }
}

struct GpuFragment<'a> {
    program: &'a Program,
    uniforms: &'a [Vec4],
    textures: UnitTextures<'a>,
    limits: Limits,
    error: Option<(u32, u32, String)>,
    steps: u64,
    samples: u64,
}

impl FragmentShader for GpuFragment<'_> {
    fn shade(&mut self, fragment: &Fragment) -> Option<Vec4> {
        if self.error.is_some() {
            return None;
        }
        let mut values = fragment.varyings;
        values[15] = fragment.coord;
        match execute(
            &self.program.linked.fragment.program,
            &Inputs {
                values: &values,
                uniforms: self.uniforms,
                textures: &self.textures,
            },
            self.limits,
        ) {
            Ok(execution) => {
                self.steps += execution.steps as u64;
                self.samples += execution.texture_samples as u64;
                if execution.discarded {
                    return None;
                }
                match execution.output(0) {
                    Some(color) => Some(color),
                    None => {
                        self.error = Some((
                            fragment.x,
                            fragment.y,
                            "fragment shader did not write gl_FragColor".to_string(),
                        ));
                        None
                    }
                }
            }
            Err(error) => {
                self.error = Some((fragment.x, fragment.y, error.to_string()));
                None
            }
        }
    }
}
