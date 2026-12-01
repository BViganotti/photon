//! 50 analytic scenes rendered through the full pipeline and through an
//! independent oracle.
//!
//! The oracle shares the parser and type checker but evaluates the shader AST
//! directly and scan-converts in `f64` with [`photon_raster::reference`]. It
//! never touches the GPU executor or the fixed-point rasterizer. Scenes vary
//! geometry, material, model transform and camera so that every combination of
//! five mesh generators and five shading models is exercised twice.
//!
//! Clipping reuses `photon_raster::clip`, which is already covered by its own
//! unit tests; the comparison here targets interpolation, shading, depth and
//! coverage, which are implemented independently.

use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};

use photon_math::{Mat4, Vec2, Vec3, Vec4};
use photon_raster::reference::{
    reference_triangles, RefVertex, ReferenceFragment, ReferenceShader, ReferenceState,
    ReferenceTarget,
};
use photon_raster::{clip_triangle, Framebuffer, ScreenVertex, Viewport, VARYING_SLOTS};
use photon_scene::{Camera, DrawCall, FilterMode, Mesh, Program, Scene, Texture2D, WrapMode};
use photon_shader::eval::{evaluate, TextureBinding};
use photon_shader::{Analyzed, StageProgram, Type, Value};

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

/// Render a single-draw scene with the AST interpreter and the `f64` oracle.
fn render_reference(
    scene: &Scene,
    gpu: &Framebuffer,
) -> Result<ReferenceTarget, String> {
    let draw = scene
        .commands
        .commands
        .iter()
        .find_map(|command| match command {
            photon_scene::Command::Draw(call) => Some(call),
            _ => None,
        })
        .ok_or_else(|| "scene has no draw".to_string())?;
    if scene.commands.len() != 2 {
        return Err("reference renderer expects one clear and one draw".into());
    }
    let program = &scene.programs[draw.program];
    let mesh = &scene.meshes[draw.mesh];
    let mut state = draw.state;
    if state.viewport.width == 0 || state.viewport.height == 0 {
        state.viewport = Viewport::full(gpu.width(), gpu.height());
    }

    let vertex_uniforms = uniform_map(&program.linked.vertex, program, draw);
    let fragment_uniforms = uniform_map(&program.linked.fragment, program, draw);
    let vertex_textures = textures_for(&program.linked.vertex, program, draw);
    let fragment_textures = textures_for(&program.linked.fragment, program, draw);

    let mut triangles = Vec::new();
    for triangle in mesh.indices.chunks_exact(3) {
        let mut vertices = [photon_raster::Vertex::new(Vec4::ZERO); 3];
        for (slot, &index) in triangle.iter().enumerate() {
            let mut globals = vertex_uniforms.clone();
            for attribute in &program.linked.vertex.analyzed.attributes {
                globals.insert(
                    attribute.name.clone(),
                    attribute_value(mesh, index as usize, &attribute.name),
                );
            }
            let output = evaluate(
                &program.linked.vertex.analyzed,
                globals,
                &vertex_textures,
            )
            .map_err(|error| format!("vertex {index}: {error}"))?;
            let position = output
                .global("gl_Position")
                .ok_or_else(|| "vertex shader did not write gl_Position".to_string())?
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
                let screen = ScreenVertex::from_clip(vertex, state.viewport);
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
    };
    let mut target = reference_triangles(
        gpu.width(),
        gpu.height(),
        &triangles,
        ReferenceState {
            depth: state.depth.test,
            cull_back: false,
            front_face_ccw: true,
        },
        &mut shader,
    );
    if state.depth.write {
        // The oracle already writes depth under `state.depth`.
    }
    // The oracle starts transparent; compose it over the clear color.
    for (index, covered) in target.covered.iter().enumerate() {
        if !*covered {
            target.color[index] = clear_color(scene).unwrap_or(CLEAR);
        }
    }
    let _ = VARYING_SLOTS;
    Ok(target)
}

fn clear_color(scene: &Scene) -> Option<[u8; 4]> {
    scene.commands.commands.iter().find_map(|command| match command {
        photon_scene::Command::Clear { color, .. } => Some(*color),
        _ => None,
    })
}

fn uniform_map(
    stage: &StageProgram,
    program: &Program,
    draw: &DrawCall,
) -> BTreeMap<String, Value> {
    let mut map = BTreeMap::new();
    for uniform in &stage.analyzed.uniforms {
        let value = draw
            .uniforms
            .get(&uniform.name)
            .or_else(|| program.uniform(&uniform.name))
            .unwrap_or_else(|| panic!("uniform `{}` is not bound", uniform.name))
            .clone();
        map.insert(uniform.name.clone(), value);
    }
    map
}

fn textures_for<'a>(
    stage: &'a StageProgram,
    program: &'a Program,
    draw: &'a DrawCall,
) -> BoundTextures<'a> {
    let units = stage
        .analyzed
        .samplers
        .iter()
        .map(|name| {
            let texture = draw
                .textures
                .get(name)
                .or_else(|| program.texture(name))
                .unwrap_or_else(|| panic!("texture `{name}` is not bound"));
            (name.as_str(), texture)
        })
        .collect();
    BoundTextures { units }
}

fn attribute_value(mesh: &Mesh, index: usize, name: &str) -> Value {
    match name {
        "a_position" => Value::from_vec3(mesh.position(index)),
        "a_normal" => Value::from_vec3(mesh.normal(index)),
        "a_uv" => Value::from_vec2(mesh.uv(index)),
        "a_color" => Value::from_vec4(mesh.color(index)),
        other => panic!("unknown attribute `{other}`"),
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
        let output = evaluate(self.analyzed, globals, &self.textures)
            .unwrap_or_else(|error| panic!("reference fragment failed: {error}"));
        if output.discarded {
            return None;
        }
        let color = output
            .global("gl_FragColor")
            .unwrap_or_else(|| panic!("fragment shader did not write gl_FragColor"))
            .lanes4();
        Some([
            color[0] as f64,
            color[1] as f64,
            color[2] as f64,
            color[3] as f64,
        ])
    }
}
