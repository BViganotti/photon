//! Deterministic malformed-input fuzzing.
//!
//! Two independent corpora are generated: 1,000 shader sources that must be
//! rejected by the parser/checker/codegen/linker, and 1,000 malformed scenes
//! that must be rejected by typed scene, mesh, uniform or framebuffer errors.
//! Panics and accidental successes are reported as failures.

use std::panic::{catch_unwind, AssertUnwindSafe};

use photon_gpu::Stage;
use photon_math::{Mat4, Vec3, Vec4};
use photon_raster::Framebuffer;
use photon_scene::{DrawCall, Mesh, Program, Scene, SceneError};
use photon_shader::{link, Value};

/// Default number of cases per corpus.
pub const CASES: usize = 1_000;

const VALID_VERTEX: &str = "attribute vec3 a_position;
uniform mat4 u_mvp;
varying vec2 v_uv;
void main() {
    v_uv = a_position.xy;
    gl_Position = u_mvp * vec4(a_position, 1.0);
}";

const VALID_FRAGMENT: &str = "uniform vec4 u_tint;
varying vec2 v_uv;
void main() {
    gl_FragColor = vec4(v_uv, 0.0, 1.0) * u_tint;
}";

/// The result of one fuzz corpus.
#[derive(Clone, Debug, Default)]
pub struct FuzzReport {
    /// Corpus name.
    pub name: &'static str,
    /// Cases attempted.
    pub cases: usize,
    /// Cases rejected with a typed error.
    pub rejected: usize,
    /// Cases that unexpectedly succeeded.
    pub accepted: usize,
    /// Cases that panicked.
    pub panics: usize,
    /// Up to ten diagnostics for unexpected cases.
    pub samples: Vec<String>,
}

impl FuzzReport {
    /// Whether every case was rejected cleanly.
    pub fn clean(&self) -> bool {
        self.cases > 0 && self.rejected == self.cases && self.accepted == 0 && self.panics == 0
    }
}

/// Run both corpora.
pub fn run(cases: usize) -> (FuzzReport, FuzzReport) {
    (shader_fuzz(cases), scene_fuzz(cases))
}

/// Fuzz shader compilation and linking.
pub fn shader_fuzz(cases: usize) -> FuzzReport {
    let mut report = FuzzReport {
        name: "malformed shaders",
        cases,
        ..FuzzReport::default()
    };
    for index in 0..cases {
        let (vertex, fragment, category) = shader_case(index);
        let result = catch_unwind(AssertUnwindSafe(|| link(&vertex, &fragment)));
        match result {
            Ok(Err(error)) => {
                if error.errors.is_empty() {
                    report.accepted += 1;
                    push_sample(&mut report, format!("case {index} ({category}): empty error list"));
                } else {
                    report.rejected += 1;
                }
            }
            Ok(Ok(_)) => {
                report.accepted += 1;
                push_sample(
                    &mut report,
                    format!("case {index} ({category}): unexpectedly compiled"),
                );
            }
            Err(_) => {
                report.panics += 1;
                push_sample(&mut report, format!("case {index} ({category}): panicked"));
            }
        }
    }
    report
}

/// Fuzz scene validation and rendering.
pub fn scene_fuzz(cases: usize) -> FuzzReport {
    let mut report = FuzzReport {
        name: "malformed scenes",
        cases,
        ..FuzzReport::default()
    };
    for index in 0..cases {
        let category = index % 10;
        let result = catch_unwind(AssertUnwindSafe(|| scene_case(index)));
        match result {
            Ok(Err(_)) => report.rejected += 1,
            Ok(Ok(())) => {
                report.accepted += 1;
                push_sample(
                    &mut report,
                    format!("case {index} (category {category}): unexpectedly rendered"),
                );
            }
            Err(_) => {
                report.panics += 1;
                push_sample(&mut report, format!("case {index} (category {category}): panicked"));
            }
        }
    }
    report
}

fn push_sample(report: &mut FuzzReport, sample: String) {
    if report.samples.len() < 10 {
        report.samples.push(sample);
    }
}

fn shader_case(index: usize) -> (String, String, &'static str) {
    let variant = index / 5;
    match index % 5 {
        0 => {
            // Undefined identifiers, alternating stage.
            let name = format!("missing_{variant}_{}", index % 17);
            if index % 2 == 0 {
                (
                    format!("void main() {{ gl_Position = vec4({name}, 0.0, 0.0, 1.0); }}"),
                    VALID_FRAGMENT.to_string(),
                    "undefined identifier",
                )
            } else {
                (
                    VALID_VERTEX.to_string(),
                    format!("void main() {{ gl_FragColor = vec4({name}, 0.0, 0.0, 1.0); }}"),
                    "undefined identifier",
                )
            }
        }
        1 => {
            // Insert a character the lexer cannot accept.
            let base = if index % 2 == 0 {
                VALID_VERTEX
            } else {
                VALID_FRAGMENT
            };
            let cut = 1 + (variant * 37 + index) % (base.len() - 2);
            let mut source = String::with_capacity(base.len() + 1);
            source.push_str(&base[..cut]);
            source.push('@');
            source.push_str(&base[cut..]);
            pair_for(index, source, "invalid token")
        }
        2 => {
            // Truncated source; main is last, so every proper prefix is invalid.
            let base = if index % 2 == 0 {
                VALID_VERTEX
            } else {
                VALID_FRAGMENT
            };
            let cut = 1 + (variant * 53 + index * 7) % (base.len() - 1);
            pair_for(index, base[..cut].to_string(), "truncated source")
        }
        3 => {
            // Type, arity and swizzle errors.
            const VERTEX_ERRORS: [&str; 10] = [
                "void main() { gl_Position = vec4(1.0, 2.0); }",
                "void main() { gl_Position = vec5(1.0, 2.0, 3.0, 4.0, 5.0); }",
                "void main() { gl_Position = vec4(1.0).k; }",
                "void main() { float x = vec3(1.0); gl_Position = vec4(x); }",
                "void main() { gl_Position = mat4(1.0); }",
                "void main() { return 1.0; }",
                "void main(int seed) { gl_Position = vec4(1.0); }",
                "void main() { float x = 1.0; x.y = 2.0; gl_Position = vec4(x); }",
                "void main() { gl_Position = vec4(vec2(1.0).z); }",
                "void main() { gl_Position = vec4(1.0); gl_Position.qq = 2.0; }",
            ];
            const FRAGMENT_ERRORS: [&str; 10] = [
                "void main() { gl_FragColor = vec4(1.0, 2.0); }",
                "void main() { gl_FragColor = vec5(1.0, 2.0, 3.0, 4.0, 5.0); }",
                "void main() { gl_FragColor = vec4(1.0).k; }",
                "void main() { float x = vec3(1.0); gl_FragColor = vec4(x); }",
                "void main() { gl_FragColor = mat4(1.0); }",
                "void main() { return 1.0; }",
                "void main(int seed) { gl_FragColor = vec4(1.0); }",
                "void main() { float x = 1.0; x.y = 2.0; gl_FragColor = vec4(x); }",
                "void main() { gl_FragColor = vec4(vec2(1.0).z); }",
                "void main() { gl_FragColor = vec4(1.0); gl_FragColor.qq = 2.0; }",
            ];
            let source = if index % 2 == 0 {
                VERTEX_ERRORS[variant % VERTEX_ERRORS.len()]
            } else {
                FRAGMENT_ERRORS[variant % FRAGMENT_ERRORS.len()]
            };
            pair_for(index, source.to_string(), "type or arity error")
        }
        _ => {
            // Structural corruption: remove a brace, add one, or duplicate main.
            let base = if index % 2 == 0 {
                VALID_VERTEX
            } else {
                VALID_FRAGMENT
            };
            let source = match variant % 4 {
                0 => {
                    let position = base.find('{').unwrap_or(0);
                    let mut source = base.to_string();
                    source.remove(position);
                    source
                }
                1 => {
                    let position = base.rfind('}').unwrap_or(base.len() - 1);
                    let mut source = base.to_string();
                    source.remove(position);
                    source
                }
                2 => format!("{base}\n}}"),
                _ => format!("{base}\n{base}"),
            };
            pair_for(index, source, "structural error")
        }
    }
}

fn pair_for(index: usize, source: String, category: &'static str) -> (String, String, &'static str) {
    if index % 2 == 0 {
        (source, VALID_FRAGMENT.to_string(), category)
    } else {
        (VALID_VERTEX.to_string(), source, category)
    }
}

fn scene_case(index: usize) -> Result<(), SceneError> {
    let category = index % 10;
    let variant = index / 10;
    match category {
        0 => {
            // Index out of range in a mesh.
            let mut mesh = unit_triangle();
            mesh.indices = vec![0, 1, 3 + variant as u32];
            render_mesh(mesh, valid_program())
        }
        1 => {
            // Attribute array length mismatch.
            let mut mesh = unit_triangle();
            let bad_lengths = [1usize, 2, 4, 5];
            mesh.normals = vec![Vec3::new(0.0, 1.0, 0.0); bad_lengths[variant % bad_lengths.len()]];
            render_mesh(mesh, valid_program())
        }
        2 => {
            // Index count is not a multiple of three.
            let mut mesh = unit_triangle();
            mesh.indices = vec![0, 1, 2, 0, 1];
            render_mesh(mesh, valid_program())
        }
        3 => {
            // Draw references a missing mesh.
            let mut scene = Scene::new();
            scene.add_mesh(unit_triangle());
            let program = scene.add_program(valid_program());
            scene.draw(DrawCall::new(2 + variant, program));
            render(scene)
        }
        4 => {
            // Draw references a missing program.
            let mut scene = Scene::new();
            let mesh = scene.add_mesh(unit_triangle());
            scene.add_program(valid_program());
            scene.draw(DrawCall::new(mesh, 3 + variant));
            render(scene)
        }
        5 => {
            // Declared uniform is never bound.
            let mut program = Program::compile(
                "missing-uniform",
                "attribute vec3 a_position; uniform mat4 u_mvp; void main(){ gl_Position = u_mvp * vec4(a_position, 1.0); }",
                "uniform vec4 u_required; void main(){ gl_FragColor = u_required; }",
            )
            .expect("static program");
            program.set_mat4("u_mvp", Mat4::IDENTITY)?;
            render_program(unit_triangle(), program)
        }
        6 => {
            // Declared sampler is never bound.
            let mut program = Program::compile(
                "missing-texture",
                "attribute vec3 a_position; uniform mat4 u_mvp; void main(){ gl_Position = u_mvp * vec4(a_position, 1.0); }",
                "uniform sampler2D u_tex; void main(){ gl_FragColor = texture(u_tex, vec2(0.5)); }",
            )
            .expect("static program");
            program.set_mat4("u_mvp", Mat4::IDENTITY)?;
            render_program(unit_triangle(), program)
        }
        7 => {
            // Per-draw uniform override has the wrong type.
            let mut program = valid_program();
            program.set_vec4("u_tint", 1.0, 1.0, 1.0, 1.0)?;
            let mut scene = Scene::new();
            let mesh = scene.add_mesh(unit_triangle());
            let program = scene.add_program(program);
            scene.draw(
                DrawCall::new(mesh, program)
                    .with_uniform("u_tint", Value::float(0.5 + variant as f32)),
            );
            render(scene)
        }
        8 => {
            // Invalid framebuffer dimensions.
            let (width, height) = match variant % 3 {
                0 => (0, 16),
                1 => (16, 0),
                _ => (4096, 4097),
            };
            Framebuffer::new(width, height).map(|_| ()).map_err(SceneError::Raster)
        }
        _ => {
            // Mesh with no positions but valid indices.
            let mut mesh = Mesh::default();
            mesh.indices = vec![0, 1, 2];
            render_mesh(mesh, valid_program())
        }
    }
}

fn valid_program() -> Program {
    let mut program = Program::compile(
        "fuzz-valid",
        "attribute vec3 a_position; uniform mat4 u_mvp; void main(){ gl_Position = u_mvp * vec4(a_position, 1.0); }",
        "uniform vec4 u_tint; void main(){ gl_FragColor = u_tint; }",
    )
    .expect("static program");
    program
        .set_mat4("u_mvp", Mat4::IDENTITY)
        .expect("identity matrix");
    program
        .set_vec4("u_tint", 0.5, 0.7, 0.9, 1.0)
        .expect("tint");
    program
}

fn unit_triangle() -> Mesh {
    let mut mesh = Mesh::default();
    mesh.positions = vec![
        Vec3::new(-0.8, -0.8, 0.0),
        Vec3::new(0.8, -0.8, 0.0),
        Vec3::new(0.0, 0.8, 0.0),
    ];
    mesh.normals = vec![Vec3::new(0.0, 0.0, 1.0); 3];
    mesh.uvs = vec![photon_math::Vec2::ZERO; 3];
    mesh.colors = vec![Vec4::ONE; 3];
    mesh.indices = vec![0, 1, 2];
    mesh
}

fn render_mesh(mesh: Mesh, program: Program) -> Result<(), SceneError> {
    render_program(mesh, program)
}

fn render_program(mesh: Mesh, program: Program) -> Result<(), SceneError> {
    let mut scene = Scene::new();
    let mesh = scene.add_mesh(mesh);
    let program = scene.add_program(program);
    scene.clear([0, 0, 0, 255], 1.0, 0);
    scene.draw(DrawCall::new(mesh, program));
    render(scene)
}

fn render(scene: Scene) -> Result<(), SceneError> {
    let mut framebuffer = Framebuffer::new(32, 24).map_err(SceneError::Raster)?;
    scene.render(&mut framebuffer).map(|_| ())
}

/// A `Stage` from a case index, exposed for tooling that wants to fuzz one
/// stage directly.
pub fn stage_for(index: usize) -> Stage {
    if index % 2 == 0 {
        Stage::Vertex
    } else {
        Stage::Fragment
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_thousand_malformed_shaders_are_rejected() {
        let report = shader_fuzz(CASES);
        assert_eq!(report.cases, 1000);
        assert!(report.clean(), "{report:?}");
    }

    #[test]
    fn a_thousand_malformed_scenes_are_rejected() {
        let report = scene_fuzz(CASES);
        assert_eq!(report.cases, 1000);
        assert!(report.clean(), "{report:?}");
    }

    #[test]
    fn identical_seeds_produce_identical_reports() {
        let first = shader_fuzz(50);
        let second = shader_fuzz(50);
        assert_eq!(first.rejected, second.rejected);
        assert_eq!(first.accepted, second.accepted);
        assert_eq!(first.panics, second.panics);
    }
}
