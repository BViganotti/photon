//! Studio API: shader compilation, deterministic renders, pixel inspection,
//! reference comparison, Photon Run control and the self-test dashboard.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

use photon_gpu::asm::disassemble;
use photon_image::Image;
use photon_math::{Mat2, Mat3, Mat4, Vec3};
use photon_raster::{Framebuffer, PixelRecord};
use photon_scene::reference::{render_reference, ReferenceImage};
use photon_scene::{
    Camera, DrawCall, DrawTrace, FilterMode, Mesh, Program, RenderReport, Scene, SceneError,
    Texture2D, WrapMode,
};
use photon_shader::{LinkError, Type, Value};

use crate::http::{Request, Response};
use crate::json::Json;
use crate::selftest;

/// Default vertex shader shown in the editor.
pub const DEFAULT_VERTEX: &str = r#"attribute vec3 a_position;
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

/// Default fragment shader shown in the editor.
pub const DEFAULT_FRAGMENT: &str = r#"uniform sampler2D u_tex;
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
"#;

const CLEAR: [u8; 4] = [13, 16, 26, 255];
const MAX_LAB_PIXELS: u32 = 480 * 480;
const LAB_MIN: u32 = 64;
const LAB_MAX: u32 = 480;

/// The shared Studio session.
pub struct StudioState {
    inner: Mutex<Session>,
    started: Instant,
}

struct Session {
    vertex: String,
    fragment: String,
    lab: Option<LabFrame>,
    game: Option<photon_demo::Game>,
}

struct LabFrame {
    scene: Scene,
    framebuffer: Framebuffer,
    report: RenderReport,
    trace: Vec<DrawTrace>,
    compile: CompileInfo,
    reference: Option<ReferenceImage>,
    provenance: Vec<Option<PixelRecord>>,
    width: u32,
    height: u32,
}

#[derive(Clone)]
struct CompileInfo {
    vertex: StageInfo,
    fragment: StageInfo,
    varyings: Vec<VaryingRow>,
}

#[derive(Clone)]
struct StageInfo {
    isa: String,
    instructions: usize,
    uniforms: Vec<UniformRow>,
    samplers: Vec<String>,
    attributes: Vec<UniformRow>,
}

#[derive(Clone)]
struct UniformRow {
    name: String,
    ty: String,
    slot: u16,
}

#[derive(Clone)]
struct VaryingRow {
    name: String,
    ty: String,
    slot: u16,
}

/// An API failure with a status code.
struct ApiError {
    status: u16,
    message: String,
}

impl ApiError {
    fn bad(message: impl Into<String>) -> Self {
        Self {
            status: 400,
            message: message.into(),
        }
    }

    fn not_ready(message: impl Into<String>) -> Self {
        Self {
            status: 409,
            message: message.into(),
        }
    }

    fn internal(message: impl Into<String>) -> Self {
        Self {
            status: 500,
            message: message.into(),
        }
    }
}

impl From<SceneError> for ApiError {
    fn from(error: SceneError) -> Self {
        ApiError::internal(error.to_string())
    }
}

impl From<photon_raster::RasterError> for ApiError {
    fn from(error: photon_raster::RasterError) -> Self {
        ApiError::internal(error.to_string())
    }
}

impl StudioState {
    /// Create an empty Studio session.
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(Session {
                vertex: DEFAULT_VERTEX.to_string(),
                fragment: DEFAULT_FRAGMENT.to_string(),
                lab: None,
                game: None,
            }),
            started: Instant::now(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Session> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Route one API request.
    pub fn handle(&self, request: &Request) -> Response {
        let route = (request.method.as_str(), request.path.as_str());
        let result = match route {
            ("GET", "/api/status") => Ok(self.status()),
            ("POST", "/api/compile") => self.compile(request),
            ("POST", "/api/render") => self.render(request),
            ("POST", "/api/inspect") => self.inspect(request),
            ("GET", "/api/game/frame") => self.game_frame(),
            ("POST", "/api/game/step") => self.game_step(request),
            ("POST", "/api/game/reset") => self.game_reset(request),
            ("POST", "/api/selftest") => Ok(selftest::run()),
            _ => {
                return Response::error(404, format!("no route for {} {}", request.method, request.path))
            }
        };
        match result {
            Ok(value) => Response::json(&value),
            Err(error) => Response::error(error.status, error.message),
        }
    }

    fn status(&self) -> Json {
        let session = self.lock();
        Json::obj([
            ("ok", Json::Bool(true)),
            ("name", Json::str("photon-studio")),
            ("version", Json::str(env!("CARGO_PKG_VERSION"))),
            (
                "profile",
                Json::str(if cfg!(debug_assertions) {
                    "debug"
                } else {
                    "release"
                }),
            ),
            ("uptime_ms", Json::Number(self.started.elapsed().as_millis() as f64)),
            ("default_vertex", Json::str(DEFAULT_VERTEX)),
            ("default_fragment", Json::str(DEFAULT_FRAGMENT)),
            (
                "current",
                Json::obj([
                    ("vertex", Json::str(session.vertex.clone())),
                    ("fragment", Json::str(session.fragment.clone())),
                ]),
            ),
            (
                "limits",
                Json::obj([
                    ("min_size", Json::Number(LAB_MIN as f64)),
                    ("max_size", Json::Number(LAB_MAX as f64)),
                    ("max_pixels", Json::Number(MAX_LAB_PIXELS as f64)),
                    ("max_game_steps", Json::Number(60.0)),
                ]),
            ),
            (
                "features",
                Json::array([
                    Json::str("linked GLSL-like shaders"),
                    Json::str("GPU ISA disassembly"),
                    Json::str("pixel inspector"),
                    Json::str("AST + f64 reference comparison"),
                    Json::str("draw-call trace"),
                    Json::str("deterministic Photon Run"),
                    Json::str("self-test dashboard"),
                ]),
            ),
            (
                "test_commands",
                Json::array([
                    Json::str("cargo test --workspace"),
                    Json::str("cargo run --release -p photon-tools -- fuzz"),
                    Json::str("cargo run --release -p photon-tools -- bench"),
                ]),
            ),
        ])
    }

    fn compile(&self, request: &Request) -> Result<Json, ApiError> {
        let body = parse_body(request)?;
        let mut session = self.lock();
        let vertex = string_member(&body, "vertex").unwrap_or_else(|| session.vertex.clone());
        let fragment = string_member(&body, "fragment").unwrap_or_else(|| session.fragment.clone());
        let program = match Program::compile("studio", &vertex, &fragment) {
            Ok(program) => program,
            Err(error) => return Ok(compile_error(&error)),
        };
        session.vertex = vertex;
        session.fragment = fragment;
        Ok(Json::obj([
            ("ok", Json::Bool(true)),
            ("compile", compile_json(&program)),
        ]))
    }

    fn render(&self, request: &Request) -> Result<Json, ApiError> {
        let body = parse_body(request)?;
        let mut session = self.lock();
        let vertex = string_member(&body, "vertex").unwrap_or_else(|| session.vertex.clone());
        let fragment = string_member(&body, "fragment").unwrap_or_else(|| session.fragment.clone());
        let width = integer_member(&body, "width").unwrap_or(320);
        let height = integer_member(&body, "height").unwrap_or(240);
        let mesh_name = string_member(&body, "mesh").unwrap_or_else(|| "cube".to_string());
        let yaw = number_member(&body, "yaw").unwrap_or(35.0);
        let pitch = number_member(&body, "pitch").unwrap_or(16.0);
        let distance = number_member(&body, "distance").unwrap_or(4.4);
        let spin = number_member(&body, "spin").unwrap_or(20.0);
        let want_reference = bool_member(&body, "reference").unwrap_or(false);
        validate_size(width, height)?;

        let program = match Program::compile("studio", &vertex, &fragment) {
            Ok(program) => program,
            Err(error) => return Ok(compile_error(&error)),
        };
        let frame = render_lab(program, &mesh_name, width, height, yaw, pitch, distance, spin, want_reference)?;
        let image = png_data_url(&frame.framebuffer)?;
        let reference_url = match &frame.reference {
            Some(reference) => Some(png_data_url_image(reference)?),
            None => None,
        };
        let difference = frame.reference.as_ref().map(|reference| {
            reference.difference(&frame.framebuffer, 1)
        });
        let json = Json::obj([
            ("ok", Json::Bool(true)),
            ("width", Json::Number(width as f64)),
            ("height", Json::Number(height as f64)),
            ("image", Json::str(image)),
            (
                "reference_image",
                reference_url.map(Json::str).unwrap_or(Json::Null),
            ),
            (
                "difference",
                difference
                    .map(|difference| {
                        Json::obj([
                            ("pixels", Json::Number(difference.pixels as f64)),
                            ("different", Json::Number(difference.different as f64)),
                            ("max_channel", Json::Number(difference.max_channel as f64)),
                            ("sum_channel", Json::Number(difference.sum_channel as f64)),
                            ("fraction", Json::Number(difference.fraction() as f64)),
                        ])
                    })
                    .unwrap_or(Json::Null),
            ),
            ("frame_hash", hash_json(frame.framebuffer.color_hash())),
            ("depth_hash", hash_json(frame.framebuffer.depth_hash())),
            ("report", report_json(frame.report)),
            ("trace", trace_json(&frame.trace)),
            ("compile", compile_json_info(&frame.compile)),
            ("clear", Json::array(CLEAR.map(|value| Json::Number(value as f64)))),
        ]);
        session.vertex = vertex;
        session.fragment = fragment;
        session.lab = Some(frame);
        Ok(json)
    }

    fn inspect(&self, request: &Request) -> Result<Json, ApiError> {
        let body = parse_body(request)?;
        let x = integer_member(&body, "x").ok_or_else(|| ApiError::bad("missing `x`"))?;
        let y = integer_member(&body, "y").ok_or_else(|| ApiError::bad("missing `y`"))?;
        let session = self.lock();
        let frame = session
            .lab
            .as_ref()
            .ok_or_else(|| ApiError::not_ready("render a frame first"))?;
        if x >= frame.width || y >= frame.height {
            return Err(ApiError::bad(format!(
                "pixel ({x}, {y}) is outside the {}x{} frame",
                frame.width, frame.height
            )));
        }
        let color = frame
            .framebuffer
            .color_at(x, y)
            .ok_or_else(|| ApiError::bad("pixel is outside the framebuffer"))?;
        let depth = frame.framebuffer.depth_at(x, y).unwrap_or(1.0);
        let stencil = frame.framebuffer.stencil_at(x, y).unwrap_or(0);
        let record = frame
            .provenance
            .get(y as usize * frame.width as usize + x as usize)
            .copied()
            .flatten();
        let draw_call = record.map(|record| {
            let trace = frame.trace.get(record.draw as usize);
            let mesh = trace.map(|row| row.mesh).unwrap_or(0);
            let program = trace.map(|row| row.program).unwrap_or(0);
            Json::obj([
                ("draw", Json::Number(record.draw as f64)),
                (
                    "label",
                    Json::str(trace.map(|row| row.label.clone()).unwrap_or_default()),
                ),
                ("mesh", Json::Number(mesh as f64)),
                ("program", Json::Number(program as f64)),
                (
                    "program_name",
                    Json::str(
                        frame
                            .scene
                            .programs
                            .get(program)
                            .map(|program| program.name.clone())
                            .unwrap_or_default(),
                    ),
                ),
                ("triangle", Json::Number(record.triangle as f64)),
                (
                    "triangles",
                    Json::Number(
                        frame
                            .scene
                            .meshes
                            .get(mesh)
                            .map(|mesh| mesh.triangle_count())
                            .unwrap_or(0) as f64,
                    ),
                ),
            ])
        });
        let reference = frame.reference.as_ref().and_then(|reference| {
            let color = reference.color_at(x, y)?;
            Some(Json::obj([
                ("rgba", Json::array(color.map(|value| Json::Number(value as f64)))),
                ("hex", Json::str(hex_color(color))),
                (
                    "depth",
                    reference
                        .depth_at(x, y)
                        .map(|value| Json::Number(value as f64))
                        .unwrap_or(Json::Null),
                ),
            ]))
        });
        Ok(Json::obj([
            ("ok", Json::Bool(true)),
            ("x", Json::Number(x as f64)),
            ("y", Json::Number(y as f64)),
            ("rgba", Json::array(color.map(|value| Json::Number(value as f64)))),
            ("hex", Json::str(hex_color(color))),
            ("depth", Json::Number(depth as f64)),
            ("stencil", Json::Number(stencil as f64)),
            ("draw_call", draw_call.unwrap_or(Json::Null)),
            ("reference", reference.unwrap_or(Json::Null)),
            (
                "note",
                Json::str("coordinates are top-left origin, sample centers at +0.5"),
            ),
        ]))
    }

    fn ensure_game(session: &mut Session) -> Result<&mut photon_demo::Game, ApiError> {
        if session.game.is_none() {
            session.game = Some(
                photon_demo::Game::default_size()
                    .map_err(|error| ApiError::internal(error.to_string()))?,
            );
        }
        Ok(session.game.as_mut().expect("game was initialized"))
    }

    fn game_frame(&self) -> Result<Json, ApiError> {
        let mut session = self.lock();
        let game = Self::ensure_game(&mut session)?;
        game.render()
            .map_err(|error| ApiError::internal(error.to_string()))?;
        game_response(game)
    }

    fn game_step(&self, request: &Request) -> Result<Json, ApiError> {
        let body = parse_body_or_empty(request)?;
        let steps = integer_member(&body, "steps").unwrap_or(1).clamp(1, 60);
        let steer = number_member(&body, "steer").unwrap_or(0.0).clamp(-1.0, 1.0) as f32;
        let boost = bool_member(&body, "boost").unwrap_or(false);
        let mut session = self.lock();
        let game = Self::ensure_game(&mut session)?;
        let input = photon_demo::Input { steer, boost };
        for _ in 0..steps {
            game.step(input);
        }
        game.render()
            .map_err(|error| ApiError::internal(error.to_string()))?;
        game_response(game)
    }

    fn game_reset(&self, request: &Request) -> Result<Json, ApiError> {
        let body = parse_body_or_empty(request)?;
        let width = integer_member(&body, "width").unwrap_or(320);
        let height = integer_member(&body, "height").unwrap_or(200);
        if !(160..=640).contains(&width) || !(120..=480).contains(&height) {
            return Err(ApiError::bad("game size must be within 160x120 and 640x480"));
        }
        if width as usize * height as usize > MAX_LAB_PIXELS as usize {
            return Err(ApiError::bad("game resolution is too large"));
        }
        let mut session = self.lock();
        let mut game = photon_demo::Game::new(width, height)
            .map_err(|error| ApiError::internal(error.to_string()))?;
        game.render()
            .map_err(|error| ApiError::internal(error.to_string()))?;
        session.game = Some(game);
        game_response(session.game.as_ref().expect("game"))
    }
}

fn validate_size(width: u32, height: u32) -> Result<(), ApiError> {
    if !(LAB_MIN..=LAB_MAX).contains(&width) || !(LAB_MIN..=LAB_MAX).contains(&height) {
        return Err(ApiError::bad(format!(
            "width and height must be within {LAB_MIN}..{LAB_MAX}"
        )));
    }
    if width * height > MAX_LAB_PIXELS {
        return Err(ApiError::bad(format!(
            "framebuffer is too large ({} pixels, max {MAX_LAB_PIXELS})",
            width * height
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_lab(
    program: Program,
    mesh_name: &str,
    width: u32,
    height: u32,
    yaw: f32,
    pitch: f32,
    distance: f32,
    spin: f32,
    want_reference: bool,
) -> Result<LabFrame, ApiError> {
    let mesh = mesh_for(mesh_name)?;
    let distance = distance.clamp(1.5, 30.0);
    let pitch = pitch.clamp(-85.0, 85.0);
    let yaw_radians = yaw.to_radians();
    let pitch_radians = pitch.to_radians();
    let direction = Vec3::new(
        photon_gpu::mathfn::cos(pitch_radians) * photon_gpu::mathfn::sin(yaw_radians),
        photon_gpu::mathfn::sin(pitch_radians),
        photon_gpu::mathfn::cos(pitch_radians) * photon_gpu::mathfn::cos(yaw_radians),
    );
    let camera = Camera::new(
        direction * distance + Vec3::new(0.0, 0.2, 0.0),
        Vec3::new(0.0, 0.0, 0.0),
        45.0f32.to_radians(),
        0.05,
        200.0,
    );
    let aspect = width as f32 / height as f32;
    let view = camera.view();
    let projection = camera.projection(aspect);
    let view_projection = projection * view;
    let model = Mat4::rotation_y(spin.to_radians()) * Mat4::rotation_x(0.24);
    let mut program = program;
    apply_defaults(
        &mut program,
        view_projection,
        view,
        projection,
        model,
        width,
        height,
        spin,
    )?;
    let compile = compile_from_program(&program);

    let mut scene = Scene::new();
    let mesh_index = scene.add_mesh(mesh);
    let program_index = scene.add_program(program);
    scene.clear(CLEAR, 1.0, 0);
    scene.draw(
        DrawCall::new(mesh_index, program_index).with_label(format!("mesh:{mesh_name}")),
    );
    let mut framebuffer = Framebuffer::new(width, height)?;
    let result = scene
        .render_with_provenance(&mut framebuffer)
        .map_err(|error| ApiError::internal(error.to_string()))?;
    let report = result.report;
    let trace = result.trace;
    let provenance = result.provenance;
    let reference = if want_reference {
        Some(
            render_reference(&scene, &framebuffer)
                .map_err(|error| ApiError::internal(error.to_string()))?,
        )
    } else {
        None
    };
    Ok(LabFrame {
        scene,
        framebuffer,
        report,
        trace,
        compile,
        reference,
        provenance,
        width,
        height,
    })
}

#[allow(clippy::too_many_arguments)]
fn apply_defaults(
    program: &mut Program,
    view_projection: Mat4,
    view: Mat4,
    projection: Mat4,
    model: Mat4,
    width: u32,
    height: u32,
    time: f32,
) -> Result<(), ApiError> {
    let mut uniforms: BTreeMap<String, Type> = BTreeMap::new();
    let mut samplers = BTreeSet::new();
    for stage in [&program.linked.vertex, &program.linked.fragment] {
        for uniform in &stage.analyzed.uniforms {
            uniforms.entry(uniform.name.clone()).or_insert(uniform.ty);
        }
        for sampler in &stage.analyzed.samplers {
            samplers.insert(sampler.clone());
        }
    }
    let checker = Texture2D::checker(16, 4, [235, 96, 62, 255], [38, 120, 210, 255])
        .map_err(|error| ApiError::internal(error.to_string()))?
        .with_filter(FilterMode::Linear)
        .with_wrap(WrapMode::Repeat);
    for name in samplers {
        program
            .set_texture(&name, checker.clone())
            .map_err(|error| ApiError::internal(error.to_string()))?;
    }
    for (name, ty) in uniforms {
        let lower = name.to_ascii_lowercase();
        let value = match ty {
            Type::Mat4 => {
                let matrix = if lower.contains("mvp") || lower.contains("viewproj") {
                    view_projection
                } else if lower.contains("model") {
                    model
                } else if lower == "u_view" || lower.ends_with("_view") {
                    view
                } else if lower.contains("proj") {
                    projection
                } else {
                    Mat4::IDENTITY
                };
                Value::from_mat4(matrix)
            }
            Type::Mat3 => Value::from_mat3(Mat3::IDENTITY),
            Type::Mat2 => Value::from_mat2(Mat2::IDENTITY),
            Type::Vec4 => {
                if lower.contains("tint") || lower.contains("color") {
                    Value::vec4(1.0, 1.0, 1.0, 1.0)
                } else {
                    Value::vec4(0.5, 0.5, 0.5, 1.0)
                }
            }
            Type::Vec3 => {
                if lower.contains("light") {
                    Value::vec3(0.35, 1.0, 0.55)
                } else if lower.contains("base") || lower.contains("color") {
                    Value::vec3(0.24, 0.62, 0.92)
                } else {
                    Value::vec3(0.5, 0.5, 0.5)
                }
            }
            Type::Vec2 => {
                if lower.contains("resolution") || lower.contains("screen") {
                    Value::vec2(width as f32, height as f32)
                } else {
                    Value::vec2(1.0, 1.0)
                }
            }
            Type::Float => {
                if lower.contains("time") {
                    Value::float(time)
                } else if lower.contains("glow") {
                    Value::float(0.25)
                } else {
                    Value::float(0.5)
                }
            }
            Type::Int => Value::int(1),
            Type::Bool => Value::bool(true),
            Type::Sampler2D => continue,
            Type::Void => continue,
        };
        program
            .set_uniform(&name, value)
            .map_err(|error| ApiError::internal(error.to_string()))?;
    }
    Ok(())
}

fn mesh_for(name: &str) -> Result<Mesh, ApiError> {
    let mesh = match name {
        "cube" => Mesh::cube(1.6),
        "sphere" => Mesh::sphere(1.0, 20, 12),
        "torus" => Mesh::torus(0.85, 0.32, 20, 12),
        "plane" => Mesh::plane(2.6, 2.6, 6, 6),
        "cone" => Mesh::cone(1.0, 1.8, 20),
        other => {
            return Err(ApiError::bad(format!(
                "unknown mesh `{other}`; try cube, sphere, torus, plane or cone"
            )))
        }
    };
    mesh.map_err(|error| ApiError::internal(error.to_string()))
}

fn compile_from_program(program: &Program) -> CompileInfo {
    let stage = |stage: &photon_shader::StageProgram| StageInfo {
        isa: disassemble(&stage.program),
        instructions: stage.program.instructions.len(),
        uniforms: stage
            .analyzed
            .uniforms
            .iter()
            .map(|uniform| UniformRow {
                name: uniform.name.clone(),
                ty: uniform.ty.name().to_string(),
                slot: uniform.slot as u16,
            })
            .collect(),
        samplers: stage.analyzed.samplers.clone(),
        attributes: stage
            .analyzed
            .attributes
            .iter()
            .map(|attribute| UniformRow {
                name: attribute.name.clone(),
                ty: attribute.ty.name().to_string(),
                slot: attribute.slot as u16,
            })
            .collect(),
    };
    CompileInfo {
        vertex: stage(&program.linked.vertex),
        fragment: stage(&program.linked.fragment),
        varyings: program
            .linked
            .varyings
            .iter()
            .map(|varying| VaryingRow {
                name: varying.name.clone(),
                ty: varying.ty.name().to_string(),
                slot: varying.slot,
            })
            .collect(),
    }
}

fn compile_json(program: &Program) -> Json {
    compile_json_info(&compile_from_program(program))
}

fn compile_json_info(info: &CompileInfo) -> Json {
    let stage = |stage: &StageInfo| {
        Json::obj([
            ("isa", Json::str(stage.isa.clone())),
            ("instructions", Json::Number(stage.instructions as f64)),
            ("uniforms", rows_json(&stage.uniforms)),
            ("samplers", Json::array(stage.samplers.iter().map(|name| Json::str(name.clone())))),
            ("attributes", rows_json(&stage.attributes)),
        ])
    };
    Json::obj([
        ("vertex", stage(&info.vertex)),
        ("fragment", stage(&info.fragment)),
        (
            "varyings",
            Json::array(info.varyings.iter().map(|varying| {
                Json::obj([
                    ("name", Json::str(varying.name.clone())),
                    ("type", Json::str(varying.ty.clone())),
                    ("slot", Json::Number(varying.slot as f64)),
                ])
            })),
        ),
    ])
}

fn rows_json(rows: &[UniformRow]) -> Json {
    Json::array(rows.iter().map(|row| {
        Json::obj([
            ("name", Json::str(row.name.clone())),
            ("type", Json::str(row.ty.clone())),
            ("slot", Json::Number(row.slot as f64)),
        ])
    }))
}

fn compile_error(error: &LinkError) -> Json {
    Json::obj([
        ("ok", Json::Bool(false)),
        (
            "error",
            Json::str("shader compilation failed"),
        ),
        (
            "errors",
            Json::array(error.errors.iter().map(|error| {
                Json::obj([
                    (
                        "stage",
                        Json::str(match error.stage {
                            photon_gpu::Stage::Vertex => "vertex",
                            photon_gpu::Stage::Fragment => "fragment",
                        }),
                    ),
                    ("line", Json::Number(error.line as f64)),
                    ("column", Json::Number(error.col as f64)),
                    ("message", Json::str(error.message.clone())),
                ])
            })),
        ),
    ])
}

fn report_json(report: RenderReport) -> Json {
    Json::obj([
        ("draws", Json::Number(report.draws as f64)),
        ("triangles", Json::Number(report.stats.triangles_submitted as f64)),
        ("rasterized", Json::Number(report.stats.triangles_rasterized as f64)),
        ("clipped", Json::Number(report.stats.triangles_clipped as f64)),
        ("fragments", Json::Number(report.stats.fragments as f64)),
        ("passed", Json::Number(report.stats.fragments_passed as f64)),
        ("discarded", Json::Number(report.stats.fragments_discarded as f64)),
        ("vertex_invocations", Json::Number(report.vertex_invocations as f64)),
        ("fragment_invocations", Json::Number(report.fragment_invocations as f64)),
        ("vertex_steps", Json::Number(report.vertex_steps as f64)),
        ("fragment_steps", Json::Number(report.fragment_steps as f64)),
        ("texture_samples", Json::Number(report.texture_samples as f64)),
    ])
}

fn trace_json(trace: &[DrawTrace]) -> Json {
    Json::array(trace.iter().map(|row| {
        Json::obj([
            ("label", Json::str(row.label.clone())),
            ("mesh", Json::Number(row.mesh as f64)),
            ("program", Json::Number(row.program as f64)),
            ("triangles", Json::Number(row.report.stats.triangles_submitted as f64)),
            ("fragments", Json::Number(row.report.stats.fragments as f64)),
            ("passed", Json::Number(row.report.stats.fragments_passed as f64)),
            ("discarded", Json::Number(row.report.stats.fragments_discarded as f64)),
            ("vertex_steps", Json::Number(row.report.vertex_steps as f64)),
            ("fragment_steps", Json::Number(row.report.fragment_steps as f64)),
            ("texture_samples", Json::Number(row.report.texture_samples as f64)),
        ])
    }))
}

fn game_response(game: &photon_demo::Game) -> Result<Json, ApiError> {
    let image = png_data_url(game.framebuffer())?;
    let report = game.report();
    let trace = game.trace();
    Ok(Json::obj([
        ("ok", Json::Bool(true)),
        ("image", Json::str(image)),
        ("frame_hash", hash_json(game.frame_hash())),
        ("state", Json::obj([
            ("frame", Json::Number(game.frame as f64)),
            ("time", Json::Number(game.time as f64)),
            ("score", Json::Number(game.score as f64)),
            ("hull", Json::Number(game.hull as f64)),
            ("game_over", Json::Bool(game.game_over)),
            ("distance", Json::Number(game.distance as f64)),
            ("speed", Json::Number(game.speed as f64)),
            ("ship_x", Json::Number(game.ship_x as f64)),
            ("crystals", Json::Number(game.crystals as f64)),
            ("hits", Json::Number(game.hits as f64)),
            ("entities", Json::Number(game.entities.len() as f64)),
            ("particles", Json::Number(game.particles.len() as f64)),
            ("width", Json::Number(game.width as f64)),
            ("height", Json::Number(game.height as f64)),
        ])),
        ("report", report_json(report)),
        (
            "trace",
            Json::array(trace.iter().take(32).map(|row| {
                Json::obj([
                    ("label", Json::str(row.label.clone())),
                    ("triangles", Json::Number(row.report.stats.triangles_submitted as f64)),
                    ("fragments", Json::Number(row.report.stats.fragments as f64)),
                ])
            })),
        ),
    ]))
}

fn parse_body(request: &Request) -> Result<Json, ApiError> {
    if request.body.is_empty() {
        return Err(ApiError::bad("request body is empty; expected JSON"));
    }
    request
        .json()
        .map_err(|error| ApiError::bad(error.to_string()))
}

fn parse_body_or_empty(request: &Request) -> Result<Json, ApiError> {
    if request.body.is_empty() {
        return Ok(Json::Null);
    }
    request
        .json()
        .map_err(|error| ApiError::bad(error.to_string()))
}

fn string_member(body: &Json, name: &str) -> Option<String> {
    body.get(name).and_then(Json::as_str).map(str::to_string)
}

fn number_member(body: &Json, name: &str) -> Option<f32> {
    body.get(name)
        .and_then(Json::as_f64)
        .filter(|value| value.is_finite())
        .map(|value| value as f32)
}

fn integer_member(body: &Json, name: &str) -> Option<u32> {
    let value = body.get(name)?.as_f64()?;
    if !value.is_finite() || value < 0.0 || value > u32::MAX as f64 {
        return None;
    }
    Some(value as u32)
}

fn bool_member(body: &Json, name: &str) -> Option<bool> {
    body.get(name).and_then(Json::as_bool)
}

fn hash_json(value: u64) -> Json {
    Json::str(format!("{value:016x}"))
}

fn png_data_url(framebuffer: &Framebuffer) -> Result<String, ApiError> {
    let image = Image::from_rgba(
        framebuffer.width(),
        framebuffer.height(),
        framebuffer.rgba(),
    )
    .map_err(|error| ApiError::internal(error.to_string()))?;
    Ok(format!("data:image/png;base64,{}", base64(&image.to_png())))
}

fn png_data_url_image(image: &ReferenceImage) -> Result<String, ApiError> {
    let image = image
        .to_image()
        .map_err(|error| ApiError::internal(error.to_string()))?;
    Ok(format!("data:image/png;base64,{}", base64(&image.to_png())))
}

fn hex_color(color: [u8; 4]) -> String {
    format!("#{:02x}{:02x}{:02x}{:02x}", color[0], color[1], color[2], color[3])
}

fn base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let first = chunk[0];
        let second = chunk.get(1).copied().unwrap_or(0);
        let third = chunk.get(2).copied().unwrap_or(0);
        out.push(TABLE[(first >> 2) as usize] as char);
        out.push(TABLE[(((first & 0x03) << 4) | (second >> 4)) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[(((second & 0x0f) << 2) | (third >> 6)) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(third & 0x3f) as usize] as char
        } else {
            '='
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::Request;

    fn post(path: &str, body: &str) -> Request {
        Request {
            method: "POST".into(),
            path: path.into(),
            query: String::new(),
            headers: BTreeMap::new(),
            body: body.as_bytes().to_vec(),
        }
    }

    fn get(path: &str) -> Request {
        Request {
            method: "GET".into(),
            path: path.into(),
            query: String::new(),
            headers: BTreeMap::new(),
            body: Vec::new(),
        }
    }

    fn body(response: &Response) -> Json {
        Json::parse(std::str::from_utf8(&response.body).unwrap()).unwrap()
    }

    #[test]
    fn base64_matches_known_vectors() {
        assert_eq!(base64(b""), "");
        assert_eq!(base64(b"f"), "Zg==");
        assert_eq!(base64(b"fo"), "Zm8=");
        assert_eq!(base64(b"foo"), "Zm9v");
        assert_eq!(base64(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn status_lists_defaults_and_limits() {
        let state = StudioState::new();
        let response = state.handle(&get("/api/status"));
        assert_eq!(response.status, 200);
        let value = body(&response);
        assert_eq!(value.get("ok").and_then(Json::as_bool), Some(true));
        assert!(value.get("default_vertex").and_then(Json::as_str).unwrap().contains("gl_Position"));
    }

    #[test]
    fn compile_reports_isa_and_errors() {
        let state = StudioState::new();
        let response = state.handle(&post(
            "/api/compile",
            &Json::obj([
                ("vertex", Json::str(DEFAULT_VERTEX)),
                ("fragment", Json::str(DEFAULT_FRAGMENT)),
            ])
            .stringify(),
        ));
        let value = body(&response);
        assert_eq!(value.get("ok").and_then(Json::as_bool), Some(true));
        let isa = value
            .get("compile")
            .and_then(|compile| compile.get("fragment"))
            .and_then(|fragment| fragment.get("isa"))
            .and_then(Json::as_str)
            .unwrap();
        assert!(isa.to_ascii_lowercase().contains("tex"), "{isa}");

        let bad = state.handle(&post(
            "/api/compile",
            &Json::obj([
                ("vertex", Json::str(DEFAULT_VERTEX)),
                (
                    "fragment",
                    Json::str("void main() { gl_FragColor = vec4(missing_name); }"),
                ),
            ])
            .stringify(),
        ));
        let value = body(&bad);
        assert_eq!(value.get("ok").and_then(Json::as_bool), Some(false));
        let error = &value.get("errors").and_then(Json::as_array).unwrap()[0];
        assert_eq!(error.get("stage").and_then(Json::as_str), Some("fragment"));
        assert!(error.get("line").and_then(Json::as_f64).unwrap() >= 1.0);
    }

    #[test]
    fn render_then_inspect_returns_the_shaded_pixel() {
        let state = StudioState::new();
        let red_fragment = r#"
            void main() { gl_FragColor = vec4(1.0, 0.0, 0.0, 1.0); }
        "#;
        let response = state.handle(&post(
            "/api/render",
            &Json::obj([
                ("vertex", Json::str(DEFAULT_VERTEX)),
                ("fragment", Json::str(red_fragment)),
                ("mesh", Json::str("cube")),
                ("width", Json::Number(64.0)),
                ("height", Json::Number(64.0)),
                ("reference", Json::Bool(true)),
            ])
            .stringify(),
        ));
        let value = body(&response);
        assert_eq!(
            value.get("ok").and_then(Json::as_bool),
            Some(true),
            "{}",
            String::from_utf8_lossy(&response.body)
        );
        assert!(value.get("image").and_then(Json::as_str).unwrap().starts_with("data:image/png;base64,"));
        assert!(value.get("reference_image").and_then(Json::as_str).is_some());
        let difference = value.get("difference").unwrap();
        assert_eq!(difference.get("different").and_then(Json::as_f64), Some(0.0));

        let inspect = state.handle(&post(
            "/api/inspect",
            &Json::obj([("x", Json::Number(32.0)), ("y", Json::Number(32.0))]).stringify(),
        ));
        let pixel = body(&inspect);
        assert_eq!(pixel.get("ok").and_then(Json::as_bool), Some(true));
        let rgba = pixel.get("rgba").and_then(Json::as_array).unwrap();
        assert_eq!(rgba[0].as_f64(), Some(255.0));
        assert_eq!(rgba[1].as_f64(), Some(0.0));
        let draw = pixel.get("draw_call").expect("provenance");
        assert_eq!(draw.get("label").and_then(Json::as_str), Some("mesh:cube"));
        assert_eq!(draw.get("program_name").and_then(Json::as_str), Some("studio"));
        assert!(draw.get("triangle").and_then(Json::as_f64).unwrap() < 12.0);
    }

    #[test]
    fn rejects_out_of_range_pixels_and_sizes() {
        let state = StudioState::new();
        let response = state.handle(&post(
            "/api/inspect",
            &Json::obj([("x", Json::Number(0.0)), ("y", Json::Number(0.0))]).stringify(),
        ));
        assert_eq!(response.status, 409);

        let response = state.handle(&post(
            "/api/render",
            &Json::obj([
                ("vertex", Json::str(DEFAULT_VERTEX)),
                ("fragment", Json::str(DEFAULT_FRAGMENT)),
                ("width", Json::Number(5000.0)),
                ("height", Json::Number(64.0)),
            ])
            .stringify(),
        ));
        assert_eq!(response.status, 400);
    }

    #[test]
    fn game_steps_are_deterministic_across_sessions() {
        let a = StudioState::new();
        let b = StudioState::new();
        let request = post(
            "/api/game/step",
            &Json::obj([
                ("steps", Json::Number(2.0)),
                ("steer", Json::Number(0.4)),
            ])
            .stringify(),
        );
        let first = body(&a.handle(&request));
        let second = body(&b.handle(&request));
        assert_eq!(
            first.get("frame_hash").and_then(Json::as_str),
            second.get("frame_hash").and_then(Json::as_str)
        );
        assert_eq!(
            first.get("state").and_then(|state| state.get("hull")),
            second.get("state").and_then(|state| state.get("hull"))
        );
    }
}
