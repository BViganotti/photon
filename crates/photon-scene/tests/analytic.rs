//! 50 analytic scenes rendered through the full pipeline and through the
//! independent oracle in `photon_scene::reference` (AST interpreter plus the
//! f64 rasterizer). Five mesh generators and five shading models are crossed
//! over two camera variants.

use std::panic::{catch_unwind, AssertUnwindSafe};

use photon_math::{Mat4, Vec3};
use photon_raster::Framebuffer;
use photon_scene::reference::render_reference;
use photon_scene::{Camera, DrawCall, FilterMode, Mesh, Program, Scene, Texture2D, WrapMode};
use photon_shader::Value;

const WIDTH: u32 = 48;
const HEIGHT: u32 = 36;
const CLEAR: [u8; 4] = [12, 16, 24, 255];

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

#[test]
fn fifty_analytic_scenes_match_the_reference() {
    let mut total_mismatches = 0usize;
    for index in 0..50 {
        let result = catch_unwind(AssertUnwindSafe(|| check_scene(index)));
        match result {
            Ok(mismatches) => total_mismatches += mismatches,
            Err(payload) => {
                let message = if let Some(text) = payload.downcast_ref::<String>() {
                    text.clone()
                } else if let Some(text) = payload.downcast_ref::<&str>() {
                    (*text).to_string()
                } else {
                    "unknown panic".to_string()
                };
                panic!("analytic scene {index} failed: {message}");
            }
        }
    }
    // Sanity check for the whole corpus rather than a per-pixel one.
    assert_eq!(total_mismatches, 0);
}

/// Render one scene both ways and return the number of meaningfully different
/// pixels. Panics with a descriptive message on any structural failure.
fn check_scene(index: usize) -> usize {
    let (scene, program_index) = build_scene(index);
    let mut framebuffer = Framebuffer::new(WIDTH, HEIGHT).expect("framebuffer");
    let first = scene.render(&mut framebuffer).expect("gpu render");

    // Rendering twice from the same command buffer must be bit-identical.
    let mut again = Framebuffer::new(WIDTH, HEIGHT).expect("framebuffer");
    let second = scene.render(&mut again).expect("second gpu render");
    assert_eq!(first, second, "scene {index}: report is not deterministic");
    assert_eq!(
        framebuffer.color_hash(),
        again.color_hash(),
        "scene {index}: framebuffer is not deterministic"
    );

    let reference = render_reference(&scene, &framebuffer).expect("reference render");
    let covered = reference
        .color
        .iter()
        .zip(&reference.covered)
        .filter(|(_, covered)| **covered)
        .count();
    assert!(
        covered > (WIDTH * HEIGHT / 24) as usize,
        "scene {index}: only {covered} pixels were shaded"
    );

    let mut mismatches = 0;
    let mut worst = 0u8;
    for (pixel, expected) in reference.color.iter().enumerate() {
        let x = (pixel as u32) % WIDTH;
        let y = (pixel as u32) / WIDTH;
        let actual = framebuffer.color_at(x, y).expect("pixel");
        let mut delta = 0u8;
        for lane in 0..4 {
            let difference = actual[lane].abs_diff(expected[lane]);
            delta = delta.max(difference);
        }
        worst = worst.max(delta);
        // A difference of one unit is float rounding; anything larger counts.
        if delta > 1 {
            mismatches += 1;
        }
    }
    let allowed = (WIDTH as usize * HEIGHT as usize) / 100;
    assert!(
        mismatches <= allowed,
        "scene {index} (program {program_index}): {mismatches} pixels differ by more than \
         1 LSB (worst channel delta {worst}, allowed {allowed})"
    );
    mismatches
}

fn build_scene(index: usize) -> (Scene, usize) {
    assert!(index < 50);
    let geometry = index % 5;
    let material = (index / 5) % 5;
    let variant = index / 25;

    let mut scene = Scene::new();
    let mesh = scene.add_mesh(make_mesh(geometry, index));

    let mut program =
        Program::compile(format!("scene-{index}"), VERTEX_SHADER, MATERIALS[material])
            .expect("scene shader compiles");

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
    program.set_mat4("u_mvp", mvp).expect("u_mvp");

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
                .set_uniform("u_tint", Value::vec4(tint[0], tint[1], tint[2], 1.0))
                .expect("u_tint");
        }
        1 => {
            program
                .set_uniform(
                    "u_base",
                    Value::vec3(0.25 + 0.2 * phase.cos(), 0.4, 0.65 - 0.15 * phase.sin()),
                )
                .expect("u_base");
            program
                .set_uniform(
                    "u_light",
                    Value::vec3(0.4 + 0.2 * variant as f32, 1.0, 0.6),
                )
                .expect("u_light");
        }
        2 => {
            program
                .set_uniform(
                    "u_base",
                    Value::vec3(0.15 + 0.1 * phase.cos(), 0.3, 0.55),
                )
                .expect("u_base");
            program
                .set_uniform(
                    "u_tint",
                    Value::vec4(tint[0], tint[1], tint[2], 1.0),
                )
                .expect("u_tint");
        }
        3 => {
            program
                .set_uniform(
                    "u_tint",
                    Value::vec4(0.8 + 0.2 * tint[0], 0.8 + 0.2 * tint[1], 0.8 + 0.2 * tint[2], 1.0),
                )
                .expect("u_tint");
            let texture = Texture2D::checker(
                8,
                3 + geometry as u32,
                [230, 90, 60, 255],
                [40, 90, 200, 255],
            )
            .expect("checker")
            .with_filter(FilterMode::Nearest)
            .with_wrap(WrapMode::Repeat);
            program.set_texture("u_tex", texture).expect("u_tex");
        }
        _ => {
            program
                .set_uniform(
                    "u_tint",
                    Value::vec4(tint[0], tint[1], tint[2], 1.0),
                )
                .expect("u_tint");
        }
    }

    let program_index = scene.add_program(program);
    scene.clear(CLEAR, 1.0, 0);
    scene.draw(DrawCall::new(mesh, program_index));
    (scene, program_index)
}

fn make_mesh(geometry: usize, index: usize) -> Mesh {
    match geometry {
        0 => Mesh::plane(2.8, 2.8, 4, 4),
        1 => Mesh::cube(1.7),
        2 => Mesh::sphere(1.0, 12, 8),
        3 => Mesh::torus(0.95, 0.32, 12, 8),
        _ => Mesh::cone(0.85, 1.7, 12 + (index % 3) as u32),
    }
    .expect("procedural mesh")
}

