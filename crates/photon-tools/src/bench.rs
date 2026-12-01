//! Real measurements of the software pipeline. No synthetic numbers.

use std::hint::black_box;
use std::time::Instant;

use photon_gpu::{execute, Inputs, Limits};
use photon_image::Image;
use photon_math::{Mat4, Vec3, Vec4};
use photon_raster::{
    rasterize_screen_triangle, DrawStats, Fragment, FragmentShader, Framebuffer, PipelineState,
    ScreenVertex,
};
use photon_scene::reference::render_reference;
use photon_scene::{Camera, DrawCall, FilterMode, Mesh, Program, Scene, Texture2D, WrapMode};

/// One measured result.
#[derive(Clone, Debug)]
pub struct BenchResult {
    /// Benchmark name.
    pub name: &'static str,
    /// Measured value.
    pub value: f64,
    /// Unit label.
    pub unit: &'static str,
    /// Context such as counts or frame size.
    pub detail: String,
}

/// All benchmark results.
#[derive(Clone, Debug, Default)]
pub struct BenchReport {
    /// Results in execution order.
    pub results: Vec<BenchResult>,
}

impl BenchReport {
    /// Print a fixed-width table.
    pub fn print_table(&self) {
        println!("{:<24} {:>12} {:<10} {}", "benchmark", "value", "unit", "detail");
        println!("{}", "-".repeat(86));
        for result in &self.results {
            println!(
                "{:<24} {:>12.2} {:<10} {}",
                result.name, result.value, result.unit, result.detail
            );
        }
    }

    /// Serialize the report as JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::from("{\"benchmarks\":[");
        for (index, result) in self.results.iter().enumerate() {
            if index != 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"name\":\"{}\",\"value\":{:.4},\"unit\":\"{}\",\"detail\":\"{}\"}}",
                result.name,
                result.value,
                result.unit,
                result.detail.replace('"', "'")
            ));
        }
        out.push_str("]}");
        out
    }
}

/// Run the standard benchmark suite. Release builds are strongly recommended.
pub fn run() -> BenchReport {
    let mut report = BenchReport::default();
    report.results.push(shader_execution());
    report.results.push(raster_fill());
    report.results.push(scene_frame());
    report.results.push(game_frame());
    report.results.push(png_encode());
    report.results.push(reference_frame());
    report
}

fn shader_execution() -> BenchResult {
    let program = Program::compile(
        "bench-shader",
        r#"
        attribute vec3 a_position;
        attribute vec3 a_normal;
        uniform mat4 u_mvp;
        varying vec3 v_normal;
        void main() {
            v_normal = a_normal;
            gl_Position = u_mvp * vec4(a_position, 1.0);
        }
        "#,
        "void main() { gl_FragColor = vec4(1.0); }",
    )
    .expect("bench shader compiles");
    let mut attributes = [Vec4::ZERO; 8];
    attributes[0] = Vec4::new(0.3, 0.7, 0.1, 1.0);
    attributes[1] = Vec4::new(0.0, 1.0, 0.0, 0.0);
    let uniforms = [
        Vec4::new(1.0, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 1.0, 0.0, 0.0),
        Vec4::new(0.0, 0.0, 1.0, 0.0),
        Vec4::new(0.0, 0.0, 0.0, 1.0),
    ];
    let inputs = Inputs::new(&attributes, &uniforms);
    let limits = Limits::default();
    let mut accumulator = 0.0f32;
    for _ in 0..2_000 {
        let execution = execute(&program.linked.vertex.program, &inputs, limits).expect("execute");
        accumulator += execution.output(0).expect("position").x;
    }
    let iterations = 200_000u32;
    let started = Instant::now();
    let mut steps = 0u64;
    for _ in 0..iterations {
        let execution = execute(&program.linked.vertex.program, &inputs, limits).expect("execute");
        steps += execution.steps as u64;
        accumulator += execution.output(0).expect("position").x;
    }
    let elapsed = started.elapsed().as_secs_f64();
    black_box(accumulator);
    BenchResult {
        name: "vertex_shader",
        value: iterations as f64 / elapsed / 1e6,
        unit: "M inv/s",
        detail: format!(
            "{} instructions/invocation, {:.1} M instr/s",
            steps / iterations as u64,
            steps as f64 / elapsed / 1e6
        ),
    }
}

struct Flat;

impl FragmentShader for Flat {
    fn shade(&mut self, _fragment: &Fragment) -> Option<Vec4> {
        Some(Vec4::ONE)
    }
}

fn raster_fill() -> BenchResult {
    let width = 512u32;
    let height = 512u32;
    let mut framebuffer = Framebuffer::new(width, height).expect("framebuffer");
    let mut state = PipelineState::for_framebuffer(width, height);
    state.depth.test = false;
    let mut shader = Flat;
    let triangle = [
        ScreenVertex {
            position: photon_math::Vec2::new(-2.0, -2.0),
            inv_w: 1.0,
            depth: 0.5,
            ..ScreenVertex::default()
        },
        ScreenVertex {
            position: photon_math::Vec2::new(width as f32 + 2.0, -2.0),
            inv_w: 1.0,
            depth: 0.5,
            ..ScreenVertex::default()
        },
        ScreenVertex {
            position: photon_math::Vec2::new(-2.0, height as f32 + 2.0),
            inv_w: 1.0,
            depth: 0.5,
            ..ScreenVertex::default()
        },
    ];
    let mut stats = DrawStats::default();
    for _ in 0..3 {
        rasterize_screen_triangle(&mut framebuffer, &state, &triangle, &mut shader, &mut stats);
    }
    let iterations = 40u32;
    stats = DrawStats::default();
    let started = Instant::now();
    for _ in 0..iterations {
        rasterize_screen_triangle(&mut framebuffer, &state, &triangle, &mut shader, &mut stats);
    }
    let elapsed = started.elapsed().as_secs_f64();
    let pixels = stats.fragments as f64;
    BenchResult {
        name: "raster_fill",
        value: pixels / elapsed / 1e6,
        unit: "Mpix/s",
        detail: format!(
            "{width}x{height}, {} fragments, {:.2} ms/frame",
            stats.fragments,
            elapsed / iterations as f64 * 1000.0
        ),
    }
}

fn studio_program() -> Program {
    let mut program = Program::compile(
        "bench-scene",
        r#"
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
        "#,
        r#"
        uniform sampler2D u_tex;
        uniform vec3 u_light;
        uniform vec4 u_tint;
        varying vec2 v_uv;
        varying vec3 v_normal;
        void main() {
            vec4 texel = texture(u_tex, v_uv);
            float diffuse = max(dot(normalize(v_normal), normalize(u_light)), 0.0);
            float rim = pow(1.0 - abs(normalize(v_normal).z), 2.5);
            vec3 color = texel.rgb * (0.25 + 0.75 * diffuse) + vec3(0.22 * rim);
            gl_FragColor = vec4(color, 1.0) * u_tint;
        }
        "#,
    )
    .expect("scene shader compiles");
    let camera = Camera::new(
        Vec3::new(0.0, 0.9, 4.2),
        Vec3::ZERO,
        45.0f32.to_radians(),
        0.05,
        100.0,
    );
    program
        .set_mat4(
            "u_mvp",
            camera.view_projection(320.0 / 240.0) * Mat4::rotation_y(0.6),
        )
        .expect("mvp");
    program
        .set_texture(
            "u_tex",
            Texture2D::checker(16, 4, [230, 90, 60, 255], [40, 120, 210, 255])
                .expect("checker")
                .with_filter(FilterMode::Linear)
                .with_wrap(WrapMode::Repeat),
        )
        .expect("texture");
    program
        .set_vec3("u_light", 0.35, 1.0, 0.55)
        .expect("light");
    program
        .set_vec4("u_tint", 1.0, 1.0, 1.0, 1.0)
        .expect("tint");
    program
}

fn scene_frame() -> BenchResult {
    let mut scene = Scene::new();
    let mesh = scene.add_mesh(Mesh::sphere(1.0, 24, 16).expect("sphere"));
    let program = scene.add_program(studio_program());
    scene.clear([13, 16, 26, 255], 1.0, 0);
    scene.draw(DrawCall::new(mesh, program));
    let mut framebuffer = Framebuffer::new(320, 240).expect("framebuffer");
    scene.render(&mut framebuffer).expect("warmup");
    let iterations = 25u32;
    let started = Instant::now();
    let mut last = photon_scene::RenderReport::default();
    for _ in 0..iterations {
        last = scene.render(&mut framebuffer).expect("render");
    }
    let elapsed = started.elapsed().as_secs_f64();
    BenchResult {
        name: "scene_frame",
        value: elapsed / iterations as f64 * 1000.0,
        unit: "ms/frame",
        detail: format!(
            "320x240 sphere, {} triangles, {} fragments, {:.1} fps",
            last.stats.triangles_submitted,
            last.stats.fragments,
            iterations as f64 / elapsed
        ),
    }
}

fn game_frame() -> BenchResult {
    let mut game = photon_demo::Game::default_size().expect("game");
    game.render().expect("warmup");
    let iterations = 8u32;
    let started = Instant::now();
    for _ in 0..iterations {
        game.render().expect("render");
    }
    let elapsed = started.elapsed().as_secs_f64();
    let report = game.report();
    BenchResult {
        name: "photon_run_frame",
        value: elapsed / iterations as f64 * 1000.0,
        unit: "ms/frame",
        detail: format!(
            "320x200, {} draws, {} triangles, {} fragments, {:.1} fps",
            report.draws,
            report.stats.triangles_submitted,
            report.stats.fragments,
            iterations as f64 / elapsed
        ),
    }
}

fn png_encode() -> BenchResult {
    let width = 512u32;
    let height = 512u32;
    let mut rgba = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            rgba.extend_from_slice(&[
                (x >> 1) as u8,
                (y >> 1) as u8,
                ((x ^ y) & 0xff) as u8,
                255,
            ]);
        }
    }
    let image = Image::from_rgba(width, height, rgba).expect("image");
    let warm = image.to_png();
    let iterations = 12u32;
    let started = Instant::now();
    let mut bytes = 0usize;
    for _ in 0..iterations {
        bytes = image.to_png().len();
    }
    let elapsed = started.elapsed().as_secs_f64();
    BenchResult {
        name: "png_encode",
        value: (width * height * iterations) as f64 / elapsed / 1e6,
        unit: "Mpix/s",
        detail: format!(
            "512x512 stored-deflate, {:.1} KB/frame (warm {:.1} KB)",
            bytes as f64 / 1024.0,
            warm.len() as f64 / 1024.0
        ),
    }
}

fn reference_frame() -> BenchResult {
    let (scene, _) = photon_scene::showcase::scene(0).expect("showcase scene");
    let mut framebuffer = Framebuffer::new(
        photon_scene::showcase::WIDTH,
        photon_scene::showcase::HEIGHT,
    )
    .expect("framebuffer");
    scene.render(&mut framebuffer).expect("gpu render");
    render_reference(&scene, &framebuffer).expect("reference warmup");
    let iterations = 20u32;
    let started = Instant::now();
    let mut shaded = 0;
    for _ in 0..iterations {
        let image = render_reference(&scene, &framebuffer).expect("reference");
        shaded = image.shaded;
    }
    let elapsed = started.elapsed().as_secs_f64();
    BenchResult {
        name: "reference_frame",
        value: elapsed / iterations as f64 * 1000.0,
        unit: "ms/frame",
        detail: format!(
            "48x36 AST + f64 oracle, {} shaded fragments",
            shaded
        ),
    }
}
