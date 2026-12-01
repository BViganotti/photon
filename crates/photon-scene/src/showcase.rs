//! A 50-scene analytic corpus used by the differential tests and golden tools.
//!
//! Five procedural meshes are crossed with five shading models and two camera
//! variants. Every scene uses one opaque draw and is rendered through the full
//! GPU pipeline and through the AST + f64 reference oracle.

use photon_math::{Mat4, Vec3};
use photon_shader::Value;

use crate::mesh::Mesh;
use crate::program::Program;
use crate::texture::{FilterMode, Texture2D, WrapMode};
use photon_raster::{BlendMode, PipelineState};

use crate::{Camera, DrawCall, Scene, SceneError};

/// Scene width in pixels.
pub const WIDTH: u32 = 48;
/// Scene height in pixels.
pub const HEIGHT: u32 = 36;
/// Number of scenes in the corpus.
pub const SCENES: usize = 50;
/// Background color.
pub const CLEAR: [u8; 4] = [12, 16, 24, 255];

const VERTEX_SHADER: &str = r#"
    attribute vec3 a_position;
    attribute vec3 a_normal;
    attribute vec2 a_uv;
    uniform mat4 u_mvp;
    varying vec2 v_uv;
    varying vec3 v_normal;
    void main() {
        v_uv = a_uv;
        v_normal = a_normal;
        gl_Position = u_mvp * vec4(a_position, 1.0);
    }
"#;

const MATERIALS: [&str; 5] = [
    // Interpolated normal gradient modulated by u.
    r#"
        uniform vec4 u_tint;
        varying vec2 v_uv;
        varying vec3 v_normal;
        void main() {
            vec3 n = normalize(v_normal);
            vec3 color = n * 0.5 + 0.5;
            float g = 0.25 + 0.75 * v_uv.x;
            gl_FragColor = vec4(color * g, 1.0) * u_tint;
        }
    "#,
    // Lambert plus rim light.
    r#"
        uniform vec3 u_base;
        uniform vec3 u_light;
        varying vec3 v_normal;
        void main() {
            vec3 n = normalize(v_normal);
            float diffuse = max(dot(n, normalize(u_light)), 0.0);
            float rim = pow(1.0 - abs(n.z), 3.0);
            gl_FragColor = vec4(u_base * (0.2 + 0.8 * diffuse) + vec3(0.25 * rim), 1.0);
        }
    "#,
    // Procedural checker from UV cells.
    r#"
        uniform vec3 u_base;
        uniform vec4 u_tint;
        varying vec2 v_uv;
        void main() {
            float cells = mod(floor(v_uv.x * 5.0) + floor(v_uv.y * 5.0), 2.0);
            vec3 color = mix(u_base, vec3(1.0) - u_base, cells);
            gl_FragColor = vec4(color, 1.0) * u_tint;
        }
    "#,
    // Texture sampling with nearest filtering and repeat wrapping.
    r#"
        uniform sampler2D u_tex;
        uniform vec4 u_tint;
        varying vec2 v_uv;
        void main() {
            gl_FragColor = texture(u_tex, v_uv) * u_tint;
        }
    "#,
    // Stipple discard plus directional shading.
    r#"
        uniform vec4 u_tint;
        varying vec2 v_uv;
        varying vec3 v_normal;
        void main() {
            if (fract(v_uv.x * 6.0) < 0.3) {
                discard;
            }
            float diffuse = max(dot(normalize(v_normal), vec3(0.4, 0.8, 0.3)), 0.0);
            gl_FragColor = vec4(u_tint.rgb * (0.25 + 0.75 * diffuse), 1.0);
        }
    "#,
];

/// Build one showcase scene. Returns the scene and the program index.
pub fn scene(index: usize) -> Result<(Scene, usize), SceneError> {
    assert!(index < SCENES);
    let geometry = index % 5;
    let material = (index / 5) % 5;
    let variant = index / 25;

    let mut scene = Scene::new();
    let mesh = scene.add_mesh(make_mesh(geometry, index)?);

    let mut program = Program::compile(
        format!("scene-{index}"),
        VERTEX_SHADER,
        MATERIALS[material],
    )
    .map_err(|error| SceneError::BadProgram(error.to_string()))?;

    let fov = std::f32::consts::FRAC_PI_3;
    let eye = Vec3::new(0.0, 0.9 + 0.2 * variant as f32, 0.7);
    let target = Vec3::new(0.0, -0.05, -3.6);
    let camera = Camera::new(eye, target, fov, 0.1, 40.0);
    let model = Mat4::trs(
        Vec3::new(0.0, 0.0, -3.8 - 0.35 * variant as f32),
        Vec3::new(
            if geometry == 0 {
                std::f32::consts::FRAC_PI_2 + 0.04 * (index % 3) as f32
            } else {
                0.08 + 0.11 * (index % 3) as f32
            },
            if geometry == 0 {
                0.18 * ((index % 3) as f32 - 1.0)
            } else {
                0.31 * index as f32 + 0.2
            },
            0.05 * (index % 5) as f32,
        ),
        Vec3::new(2.0, 2.0, 2.0),
    );
    let mvp = camera.view_projection(WIDTH as f32 / HEIGHT as f32) * model;
    program.set_mat4("u_mvp", mvp)?;

    let phase = index as f32 * 0.7;
    let tint = [
        0.55 + 0.35 * phase.sin(),
        0.55 + 0.35 * (phase + 1.9).cos(),
        0.55 + 0.35 * (phase + 4.1).sin(),
        1.0,
    ];
    match material {
        0 => {
            program
                .set_uniform("u_tint", Value::vec4(tint[0], tint[1], tint[2], 0.55))
                ?;
        }
        1 => {
            program
                .set_uniform(
                    "u_base",
                    Value::vec3(0.25 + 0.2 * phase.cos(), 0.4, 0.65 - 0.15 * phase.sin()),
                )
                ?;
            program
                .set_uniform(
                    "u_light",
                    Value::vec3(0.4 + 0.2 * variant as f32, 1.0, 0.6),
                )
                ?;
        }
        2 => {
            program
                .set_uniform(
                    "u_base",
                    Value::vec3(0.15 + 0.1 * phase.cos(), 0.3, 0.55),
                )
                ?;
            program
                .set_uniform(
                    "u_tint",
                    Value::vec4(tint[0], tint[1], tint[2], 1.0),
                )
                ?;
        }
        3 => {
            program
                .set_uniform(
                    "u_tint",
                    Value::vec4(0.8 + 0.2 * tint[0], 0.8 + 0.2 * tint[1], 0.8 + 0.2 * tint[2], 1.0),
                )
                ?;
            let texture = Texture2D::checker(
                8,
                3 + geometry as u32,
                [230, 90, 60, 255],
                [40, 90, 200, 255],
            )
            .map_err(|error| SceneError::Texture(error.to_string()))?
            .with_filter(FilterMode::Nearest)
            .with_wrap(WrapMode::Repeat);
            program.set_texture("u_tex", texture)?;
        }
        _ => {
            program
                .set_uniform(
                    "u_tint",
                    Value::vec4(tint[0], tint[1], tint[2], 1.0),
                )
                ?;
        }
    }

    let program_index = scene.add_program(program);
    scene.clear(CLEAR, 1.0, 0);
    let mut call = DrawCall::new(mesh, program_index);
    if material == 0 {
        // Ten scenes exercise source-over alpha blending against the clear.
        let mut state = PipelineState::for_framebuffer(WIDTH, HEIGHT);
        state.blend = BlendMode::Alpha;
        call = call.with_state(state);
    }
    scene.draw(call);
    Ok((scene, program_index))
}

fn make_mesh(geometry: usize, index: usize) -> Result<Mesh, SceneError> {
    let mesh = match geometry {
        0 => Mesh::plane(2.8, 2.8, 4, 4),
        1 => Mesh::cube(1.7),
        2 => Mesh::sphere(1.0, 12, 8),
        3 => Mesh::torus(0.95, 0.32, 12, 8),
        _ => Mesh::cone(0.85, 1.7, 12 + (index % 3) as u32),
    }?;
    Ok(mesh)
}
