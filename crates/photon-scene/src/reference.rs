//! An independent scene oracle: AST-interpreted shaders plus the `f64`
//! reference rasterizer.
//!
//! This path shares the parser/checker with the GPU pipeline but executes the
//! shader AST directly and scan-converts in floating point. It is the oracle
//! used by the 50-scene differential corpus and by the Studio's reference view.
//! Opaque draws are supported; blending and stencil are rejected explicitly
//! rather than approximated.

use std::collections::BTreeMap;

use photon_image::Image;
use photon_math::{Vec2, Vec4};
use photon_raster::reference::{
    reference_triangles_into, RefVertex, ReferenceFragment, ReferenceShader, ReferenceState,
    ReferenceTarget,
};
use photon_raster::{clip_triangle, CullMode, Framebuffer, FrontFace, ScreenVertex, Viewport};
use photon_shader::eval::{evaluate, TextureBinding};
use photon_shader::{Analyzed, StageProgram, Type, Value};

use crate::command::{Command, DrawCall};
use crate::mesh::Mesh;
use crate::program::Program;
use crate::texture::Texture2D;
use crate::{Scene, SceneError};

/// The result of a reference render.
#[derive(Clone, Debug)]
pub struct ReferenceImage {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// RGBA8 colors.
    pub color: Vec<[u8; 4]>,
    /// Depth values in `[0, 1]`.
    pub depth: Vec<f32>,
    /// Pixels shaded by at least one surviving fragment.
    pub covered: Vec<bool>,
    /// Number of shaded fragments.
    pub shaded: u64,
}

impl ReferenceImage {
    /// Read a color pixel.
    pub fn color_at(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        Some(self.color[y as usize * self.width as usize + x as usize])
    }

    /// Read a depth pixel.
    pub fn depth_at(&self, x: u32, y: u32) -> Option<f32> {
        if x >= self.width || y >= self.height {
            return None;
        }
        Some(self.depth[y as usize * self.width as usize + x as usize])
    }

    /// Tightly packed RGBA bytes.
    pub fn rgba(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.color.len() * 4);
        for pixel in &self.color {
            out.extend_from_slice(pixel);
        }
        out
    }

    /// A copy as an image.
    pub fn to_image(&self) -> Result<Image, photon_image::ImageError> {
        Image::from_rgba(self.width, self.height, self.rgba())
    }

    /// Compare against a GPU framebuffer.
    pub fn difference(&self, framebuffer: &Framebuffer, threshold: u8) -> ImageDifference {
        let mut difference = ImageDifference::default();
        let mut pixels = 0u32;
        for y in 0..self.height.min(framebuffer.height()) {
            for x in 0..self.width.min(framebuffer.width()) {
                let expected = self.color_at(x, y).unwrap_or([0; 4]);
                let actual = framebuffer.color_at(x, y).unwrap_or([0; 4]);
                let mut delta = 0u8;
                for lane in 0..4 {
                    delta = delta.max(expected[lane].abs_diff(actual[lane]));
                }
                difference.max_channel = difference.max_channel.max(delta);
                difference.sum_channel += delta as u64;
                pixels += 1;
                if delta > threshold {
                    difference.different += 1;
                }
            }
        }
        difference.pixels = pixels;
        difference
    }
}

/// Aggregate per-channel difference statistics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImageDifference {
    /// Number of compared pixels.
    pub pixels: u32,
    /// Pixels whose largest channel delta exceeds the threshold.
    pub different: u32,
    /// Largest channel delta seen.
    pub max_channel: u8,
    /// Sum of all per-pixel maximum channel deltas.
    pub sum_channel: u64,
}

impl ImageDifference {
    /// Fraction of pixels over the threshold.
    pub fn fraction(&self) -> f32 {
        if self.pixels == 0 {
            0.0
        } else {
            self.different as f32 / self.pixels as f32
        }
    }
}

/// Render a scene with the independent oracle.
pub fn render_reference(
    scene: &Scene,
    framebuffer: &Framebuffer,
) -> Result<ReferenceImage, SceneError> {
    scene.validate()?;
    let width = framebuffer.width();
    let height = framebuffer.height();
    let mut target = ReferenceTarget::new(width, height);
    let mut fragment_error: Option<String> = None;

    for command in &scene.commands.commands {
        match command {
            Command::Clear {
                color,
                depth,
                stencil: _,
            } => {
                for pixel in &mut target.color {
                    *pixel = *color;
                }
                for value in &mut target.depth {
                    *value = (*depth as f64).clamp(0.0, 1.0);
                }
                for covered in &mut target.covered {
                    *covered = false;
                }
                target.passed = 0;
            }
            Command::Draw(call) => {
                validate_state(call)?;
                let program = &scene.programs[call.program];
                let mesh = &scene.meshes[call.mesh];
                let mut state = call.state;
                if state.viewport.width == 0 || state.viewport.height == 0 {
                    state.viewport = Viewport::full(width, height);
                }
                let vertex_uniforms = uniform_map(&program.linked.vertex, program, call)?;
                let fragment_uniforms = uniform_map(&program.linked.fragment, program, call)?;
                let vertex_textures = textures_for(&program.linked.vertex, program, call)?;
                let fragment_textures = textures_for(&program.linked.fragment, program, call)?;

                let triangles = build_triangles(
                    mesh,
                    program,
                    &state.viewport,
                    &vertex_uniforms,
                    &vertex_textures,
                )?;
                let mut shader = AstShader {
                    analyzed: &program.linked.fragment.analyzed,
                    uniforms: fragment_uniforms,
                    varyings: program
                        .linked
                        .varyings
                        .iter()
                        .map(|varying| (varying.name.clone(), varying.ty, varying.slot as usize))
                        .collect(),
                    textures: fragment_textures,
                    error: None,
                };
                reference_triangles_into(
                    &mut target,
                    &triangles,
                    ReferenceState {
                        depth: state.depth.test,
                        cull_back: state.cull != CullMode::None,
                        front_face_ccw: state.front_face == FrontFace::Ccw,
                    },
                    &mut shader,
                );
                if let Some(error) = shader.error {
                    fragment_error = Some(error);
                }
            }
        }
    }
    if let Some(message) = fragment_error {
        return Err(SceneError::FragmentStage {
            x: 0,
            y: 0,
            message,
        });
    }

    Ok(ReferenceImage {
        width,
        height,
        color: target.color,
        depth: target.depth.into_iter().map(|value| value as f32).collect(),
        covered: target.covered,
        shaded: target.passed,
    })
}

fn validate_state(call: &DrawCall) -> Result<(), SceneError> {
    let state = &call.state;
    if state.blend != photon_raster::BlendMode::None {
        return Err(SceneError::Unsupported(
            "the reference renderer does not implement blending".into(),
        ));
    }
    if state.stencil.enabled {
        return Err(SceneError::Unsupported(
            "the reference renderer does not implement stencil".into(),
        ));
    }
    if state.scissor.is_some() {
        return Err(SceneError::Unsupported(
            "the reference renderer does not implement scissoring".into(),
        ));
    }
    if state.depth.test != state.depth.write {
        return Err(SceneError::Unsupported(
            "the reference renderer needs depth test and write to match".into(),
        ));
    }
    if state.color_write != [true; 4] {
        return Err(SceneError::Unsupported(
            "the reference renderer does not implement color masks".into(),
        ));
    }
    Ok(())
}

fn build_triangles(
    mesh: &Mesh,
    program: &Program,
    viewport: &Viewport,
    uniforms: &BTreeMap<String, Value>,
    textures: &BoundTextures<'_>,
) -> Result<Vec<[RefVertex; 3]>, SceneError> {
    let mut triangles = Vec::new();
    for triangle in mesh.indices.chunks_exact(3) {
        let mut vertices = [photon_raster::Vertex::new(Vec4::ZERO); 3];
        for (slot, &index) in triangle.iter().enumerate() {
            let mut globals = uniforms.clone();
            for attribute in &program.linked.vertex.analyzed.attributes {
                globals.insert(
                    attribute.name.clone(),
                    attribute_value(mesh, index as usize, &attribute.name),
                );
            }
            let output = evaluate(&program.linked.vertex.analyzed, globals, textures).map_err(
                |error| SceneError::VertexStage {
                    index,
                    message: error.to_string(),
                },
            )?;
            let position = output
                .global("gl_Position")
                .ok_or_else(|| SceneError::VertexStage {
                    index,
                    message: "vertex shader did not write gl_Position".into(),
                })?
                .lanes4();
            let mut vertex = photon_raster::Vertex::new(Vec4::new(
                position[0],
                position[1],
                position[2],
                position[3],
            ));
            for varying in &program.linked.varyings {
                let lanes = output
                    .global(&varying.name)
                    .map(Value::lanes4)
                    .unwrap_or([0.0; 4]);
                vertex.varyings[varying.slot as usize] =
                    Vec4::new(lanes[0], lanes[1], lanes[2], lanes[3]);
            }
            vertices[slot] = vertex;
        }

        let clipped = clip_triangle(vertices);
        for i in 1..clipped.count.saturating_sub(1) {
            let mut reference = [RefVertex::new(Vec2::ZERO, 0.0, 0.0); 3];
            let mut degenerate = false;
            for (slot, vertex) in [
                &clipped.vertices[0],
                &clipped.vertices[i],
                &clipped.vertices[i + 1],
            ]
            .into_iter()
            .enumerate()
            {
                let screen = ScreenVertex::from_clip(vertex, *viewport);
                if screen.inv_w <= 0.0
                    || !screen.position.x.is_finite()
                    || !screen.position.y.is_finite()
                {
                    degenerate = true;
                    break;
                }
                let mut entry = RefVertex::new(
                    screen.position,
                    screen.inv_w as f64,
                    screen.depth as f64,
                );
                for varying in &program.linked.varyings {
                    let source = screen.varyings[varying.slot as usize];
                    entry.varyings[varying.slot as usize] = [
                        source.x as f64,
                        source.y as f64,
                        source.z as f64,
                        source.w as f64,
                    ];
                }
                reference[slot] = entry;
            }
            if !degenerate {
                triangles.push(reference);
            }
        }
    }
    Ok(triangles)
}

fn uniform_map(
    stage: &StageProgram,
    program: &Program,
    draw: &DrawCall,
) -> Result<BTreeMap<String, Value>, SceneError> {
    let mut map = BTreeMap::new();
    for uniform in &stage.analyzed.uniforms {
        let value = draw
            .uniforms
            .get(&uniform.name)
            .or_else(|| program.uniform(&uniform.name))
            .ok_or_else(|| SceneError::MissingUniform(uniform.name.clone()))?
            .clone();
        map.insert(uniform.name.clone(), value);
    }
    Ok(map)
}

fn textures_for<'a>(
    stage: &'a StageProgram,
    program: &'a Program,
    draw: &'a DrawCall,
) -> Result<BoundTextures<'a>, SceneError> {
    let mut units = Vec::with_capacity(stage.analyzed.samplers.len());
    for name in &stage.analyzed.samplers {
        let texture = draw
            .textures
            .get(name)
            .or_else(|| program.texture(name))
            .ok_or_else(|| SceneError::MissingTexture(name.clone()))?;
        units.push((name.as_str(), texture));
    }
    Ok(BoundTextures { units })
}

fn attribute_value(mesh: &Mesh, index: usize, name: &str) -> Value {
    match name {
        "a_position" => Value::from_vec3(mesh.position(index)),
        "a_normal" => Value::from_vec3(mesh.normal(index)),
        "a_uv" => Value::from_vec2(mesh.uv(index)),
        "a_color" => Value::from_vec4(mesh.color(index)),
        _ => Value::zero(Type::Vec4),
    }
}

struct BoundTextures<'a> {
    units: Vec<(&'a str, &'a Texture2D)>,
}

impl TextureBinding for BoundTextures<'_> {
    fn sample(&self, sampler: &str, u: f32, v: f32, lod: Option<f32>) -> [f32; 4] {
        self.units
            .iter()
            .find(|(name, _)| *name == sampler)
            .map(|(_, texture)| texture.sample(u, v, lod))
            .unwrap_or([0.0, 0.0, 0.0, 1.0])
    }
}

struct AstShader<'a> {
    analyzed: &'a Analyzed,
    uniforms: BTreeMap<String, Value>,
    varyings: Vec<(String, Type, usize)>,
    textures: BoundTextures<'a>,
    error: Option<String>,
}

impl ReferenceShader for AstShader<'_> {
    fn shade(&mut self, fragment: &ReferenceFragment) -> Option<[f64; 4]> {
        let mut globals = self.uniforms.clone();
        for (name, ty, slot) in &self.varyings {
            let lanes = fragment.varyings[*slot];
            globals.insert(
                name.clone(),
                Value::new(
                    *ty,
                    vec![
                        lanes[0] as f32,
                        lanes[1] as f32,
                        lanes[2] as f32,
                        lanes[3] as f32,
                    ],
                ),
            );
        }
        globals.insert(
            "gl_FragCoord".to_string(),
            Value::vec4(
                fragment.coord[0] as f32,
                fragment.coord[1] as f32,
                fragment.coord[2] as f32,
                fragment.coord[3] as f32,
            ),
        );
        let output = match evaluate(self.analyzed, globals, &self.textures) {
            Ok(output) => output,
            Err(error) => {
                self.error = Some(error.to_string());
                return None;
            }
        };
        if output.discarded {
            return None;
        }
        let color = match output.global("gl_FragColor") {
            Some(value) => value.lanes4(),
            None => {
                self.error = Some("fragment shader did not write gl_FragColor".into());
                return None;
            }
        };
        Some([
            color[0] as f64,
            color[1] as f64,
            color[2] as f64,
            color[3] as f64,
        ])
    }
}
