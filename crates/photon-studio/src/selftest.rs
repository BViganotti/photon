//! In-process checks surfaced by the Studio's Diagnostics tab.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::Instant;

use photon_image::Image;
use photon_math::{Mat4, Vec2, Vec3, Vec4};
use photon_raster::reference::reference_coverage;
use photon_raster::{
    rasterize_screen_triangle, DrawStats, Fragment, FragmentShader, Framebuffer, PipelineState,
    ScreenVertex,
};
use photon_scene::reference::render_reference;
use photon_scene::{Camera, DrawCall, Mesh, Program, Scene};

use crate::json::Json;

/// Run every check and return a JSON report.
pub fn run() -> Json {
    let mut checks = Vec::new();
    checks.push(check("png_roundtrip", png_roundtrip));
    checks.push(check("raster_oracle", raster_oracle));
    checks.push(check("shader_scene_oracle", shader_scene_oracle));
    checks.push(check("game_step_determinism", game_step_determinism));
    checks.push(check("deterministic_math", deterministic_math));
    let passed = checks.iter().filter(|check| check.ok).count();
    let failed = checks.len() - passed;
    Json::obj([
        ("ok", Json::Bool(failed == 0)),
        ("checks", Json::Array(checks.iter().map(Check::json).collect())),
        (
            "summary",
            Json::obj([
                ("passed", Json::Number(passed as f64)),
                ("failed", Json::Number(failed as f64)),
                ("total", Json::Number(checks.len() as f64)),
            ]),
        ),
    ])
}

struct Check {
    name: &'static str,
    ok: bool,
    ms: f64,
    detail: String,
}

impl Check {
    fn json(&self) -> Json {
        Json::obj([
            ("name", Json::str(self.name)),
            ("ok", Json::Bool(self.ok)),
            ("ms", Json::Number(self.ms)),
            ("detail", Json::str(self.detail.clone())),
        ])
    }
}

fn check(name: &'static str, body: fn() -> Result<String, String>) -> Check {
    let started = Instant::now();
    let result = catch_unwind(AssertUnwindSafe(body));
    let ms = started.elapsed().as_secs_f64() * 1000.0;
    match result {
        Ok(Ok(detail)) => Check {
            name,
            ok: true,
            ms,
            detail,
        },
        Ok(Err(detail)) => Check {
            name,
            ok: false,
            ms,
            detail,
        },
        Err(payload) => {
            let detail = if let Some(text) = payload.downcast_ref::<String>() {
                text.clone()
            } else if let Some(text) = payload.downcast_ref::<&str>() {
                (*text).to_string()
            } else {
                "panicked".to_string()
            };
            Check {
                name,
                ok: false,
                ms,
                detail,
            }
        }
    }
}

fn png_roundtrip() -> Result<String, String> {
    let mut rgba = Vec::new();
    for y in 0..9u8 {
        for x in 0..7u8 {
            rgba.extend_from_slice(&[x * 30, y * 25, (x + y) * 12, 255]);
        }
    }
    let image = Image::from_rgba(7, 9, rgba).map_err(|error| error.to_string())?;
    let encoded = image.to_png();
    let decoded = Image::from_png(&encoded).map_err(|error| error.to_string())?;
    if decoded != image {
        return Err("decoded PNG differs from the source image".into());
    }
    Ok(format!("7x9 PNG roundtrip, {} encoded bytes", encoded.len()))
}

struct Mask;

impl FragmentShader for Mask {
    fn shade(&mut self, _fragment: &Fragment) -> Option<Vec4> {
        Some(Vec4::ONE)
    }
}

fn raster_oracle() -> Result<String, String> {
    let width = 64u32;
    let height = 48u32;
    let mut state = PipelineState::for_framebuffer(width, height);
    state.depth.test = false;
    let mut seed = 0x51A7_2026u32;
    let mut rng = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        seed
    };
    let mut mismatches = 0usize;
    let mut samples = 0usize;
    for _ in 0..64 {
        let mut points = [[0.0f64; 2]; 3];
        for point in &mut points {
            point[0] = ((rng() % (width * 4 + 1)) as f64 / 4.0 - 2.0).round() / 256.0 * 256.0;
            point[1] = ((rng() % (height * 4 + 1)) as f64 / 4.0 - 2.0).round() / 256.0 * 256.0;
            point[0] = (point[0] * 256.0).round() / 256.0;
            point[1] = (point[1] * 256.0).round() / 256.0;
        }
        let expected = reference_coverage(points, width, height);
        let mut framebuffer = Framebuffer::new(width, height).map_err(|error| error.to_string())?;
        let mut shader = Mask;
        let mut stats = DrawStats::default();
        let mut screen = [ScreenVertex::default(); 3];
        for index in 0..3 {
            screen[index].position = Vec2::new(points[index][0] as f32, points[index][1] as f32);
            screen[index].inv_w = 1.0;
            screen[index].depth = 0.5;
        }
        rasterize_screen_triangle(&mut framebuffer, &state, &screen, &mut shader, &mut stats);
        for y in 0..height {
            for x in 0..width {
                let actual = framebuffer
                    .color_at(x, y)
                    .map(|color| color[3] != 0)
                    .unwrap_or(false);
                let expected = expected[y as usize * width as usize + x as usize];
                if actual {
                    samples += 1;
                }
                if actual != expected {
                    mismatches += 1;
                }
            }
        }
    }
    if mismatches != 0 {
        return Err(format!("{mismatches} coverage samples disagree with the f64 oracle"));
    }
    Ok(format!("64 random triangles, {samples} covered samples, 0 mismatches"))
}

fn shader_scene_oracle() -> Result<String, String> {
    let mut program = Program::compile(
        "selftest",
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
        r#"
        uniform vec3 u_base;
        varying vec3 v_normal;
        void main() {
            float d = max(dot(normalize(v_normal), vec3(0.3, 1.0, 0.4)), 0.0);
            gl_FragColor = vec4(u_base * (0.25 + 0.75 * d), 1.0);
        }
        "#,
    )
    .map_err(|error| error.to_string())?;
    let camera = Camera::new(
        Vec3::new(0.0, 0.9, 3.4),
        Vec3::ZERO,
        50.0f32.to_radians(),
        0.05,
        80.0,
    );
    let width = 48u32;
    let height = 36u32;
    let model = Mat4::rotation_y(0.55) * Mat4::rotation_x(0.2);
    program
        .set_mat4(
            "u_mvp",
            camera.view_projection(width as f32 / height as f32) * model,
        )
        .map_err(|error| error.to_string())?;
    program
        .set_vec3("u_base", 0.25, 0.65, 0.95)
        .map_err(|error| error.to_string())?;
    let mut scene = Scene::new();
    let mesh = scene.add_mesh(Mesh::cube(1.6).map_err(|error| error.to_string())?);
    let program_index = scene.add_program(program);
    scene.clear([11, 13, 20, 255], 1.0, 0);
    scene.draw(DrawCall::new(mesh, program_index).with_label("selftest cube"));
    let mut framebuffer = Framebuffer::new(width, height).map_err(|error| error.to_string())?;
    let report = scene.render(&mut framebuffer).map_err(|error| error.to_string())?;
    let reference = render_reference(&scene, &framebuffer).map_err(|error| error.to_string())?;
    let difference = reference.difference(&framebuffer, 1);
    if difference.different != 0 {
        return Err(format!(
            "{} pixels differ from the AST + f64 reference (max channel {})",
            difference.different, difference.max_channel
        ));
    }
    Ok(format!(
        "{} fragments, {} triangles, reference matches exactly",
        report.stats.fragments, report.stats.triangles_submitted
    ))
}

fn game_step_determinism() -> Result<String, String> {
    let mut a = photon_demo::Game::new(96, 64).map_err(|error| error.to_string())?;
    let mut b = photon_demo::Game::new(96, 64).map_err(|error| error.to_string())?;
    for frame in 0..12 {
        let input = photon_demo::Game::scripted_input(frame);
        a.step(input);
        b.step(input);
        if a.state_hash() != b.state_hash() {
            return Err(format!("games diverged at tick {frame}"));
        }
    }
    Ok(format!("12 fixed ticks, hash {:016x}", a.state_hash()))
}

fn deterministic_math() -> Result<String, String> {
    let mut worst = 0.0f32;
    for value in [-3.0f32, -1.0, 0.0, 0.5, 1.0, 2.5, 6.0] {
        let sine = photon_gpu::mathfn::sin(value);
        let cosine = photon_gpu::mathfn::cos(value);
        worst = worst.max((sine - value.sin()).abs());
        worst = worst.max((cosine - value.cos()).abs());
        if !sine.is_finite() || !cosine.is_finite() {
            return Err("non-finite transcendental result".into());
        }
    }
    if worst > 2e-4 {
        return Err(format!("transcendental error {worst} exceeds 2e-4"));
    }
    Ok(format!("7 angles, worst |error| {worst:.2e}"))
}
