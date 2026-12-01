//! Public-API coverage for JSON, routing, rendering, inspection and game reset.

use std::collections::BTreeMap;

use photon_studio::http::Request;
use photon_studio::json::Json;
use photon_studio::StudioState;

fn get(path: &str) -> Request {
    Request {
        method: "GET".into(),
        path: path.into(),
        query: String::new(),
        headers: BTreeMap::new(),
        body: Vec::new(),
    }
}

fn post(path: &str, body: impl Into<Vec<u8>>) -> Request {
    Request {
        method: "POST".into(),
        path: path.into(),
        query: String::new(),
        headers: BTreeMap::new(),
        body: body.into(),
    }
}

fn body(response: &photon_studio::http::Response) -> Json {
    Json::parse(std::str::from_utf8(&response.body).expect("utf8")).expect("json")
}

fn render_red(state: &StudioState) -> Json {
    let request = photon_studio::json::Json::obj([
        ("vertex", Json::str(photon_studio::api::DEFAULT_VERTEX)),
        (
            "fragment",
            Json::str("void main() { gl_FragColor = vec4(1.0, 0.0, 0.0, 1.0); }"),
        ),
        ("width", Json::Number(64.0)),
        ("height", Json::Number(64.0)),
        ("reference", Json::Bool(true)),
    ])
    .stringify();
    body(&state.handle(&post("/api/render", request)))
}

// @@TEST json_nested_unicode_roundtrip
#[test]
fn json_nested_unicode_roundtrip() {
    let source = r#"{"name":"Photon \u00e9 \ud83d\ude80","nested":{"array":[1,2.5,true,null]}}"#;
    let value = Json::parse(source).expect("parse");
    let text = value.stringify();
    let again = Json::parse(&text).expect("reparse");
    assert_eq!(value, again);
    assert_eq!(value.get("name").and_then(Json::as_str), Some("Photon é 🚀"));
}

// @@TEST json_rejects_malformed_and_deep_input
#[test]
fn json_rejects_malformed_and_deep_input() {
    for source in ["", "{", "[1,]", "{} trailing", "01", "\"unterminated"] {
        assert!(Json::parse(source).is_err(), "{source:?}");
    }
    assert!(Json::parse("1e999").is_err());
    let deep = format!("{}{}", "[".repeat(80), "]".repeat(80));
    assert!(Json::parse(&deep).is_err());
}

// @@TEST status_reports_defaults_and_limits
#[test]
fn status_reports_defaults_and_limits() {
    let state = StudioState::new();
    let value = body(&state.handle(&get("/api/status")));
    assert_eq!(value.get("ok").and_then(Json::as_bool), Some(true));
    assert_eq!(value.get("name").and_then(Json::as_str), Some("photon-studio"));
    assert!(value
        .get("default_vertex")
        .and_then(Json::as_str)
        .unwrap()
        .contains("gl_Position"));
    let limits = value.get("limits").unwrap();
    assert_eq!(limits.get("max_pixels").and_then(Json::as_f64), Some(230_400.0));
    assert!(value.get("features").and_then(Json::as_array).unwrap().len() >= 5);
}

// @@TEST compile_error_reports_exact_stage_line_and_column
#[test]
fn compile_error_reports_exact_stage_line_and_column() {
    let state = StudioState::new();
    let request = Json::obj([
        ("vertex", Json::str(photon_studio::api::DEFAULT_VERTEX)),
        (
            "fragment",
            Json::str("void main() {\n  gl_FragColor = vec4(missing_name);\n}"),
        ),
    ])
    .stringify();
    let value = body(&state.handle(&post("/api/compile", request)));
    assert_eq!(value.get("ok").and_then(Json::as_bool), Some(false));
    let error = &value.get("errors").and_then(Json::as_array).unwrap()[0];
    assert_eq!(error.get("stage").and_then(Json::as_str), Some("fragment"));
    assert_eq!(error.get("line").and_then(Json::as_f64), Some(2.0));
    assert_eq!(error.get("column").and_then(Json::as_f64), Some(23.0));
}

// @@TEST render_reference_and_inspect_provenance
#[test]
fn render_reference_and_inspect_provenance() {
    let state = StudioState::new();
    let value = render_red(&state);
    assert_eq!(value.get("ok").and_then(Json::as_bool), Some(true));
    assert!(value.get("image").and_then(Json::as_str).unwrap().starts_with("data:image/png"));
    let difference = value.get("difference").unwrap();
    assert_eq!(difference.get("different").and_then(Json::as_f64), Some(0.0));
    let inspect = body(&state.handle(&post(
        "/api/inspect",
        Json::obj([("x", Json::Number(32.0)), ("y", Json::Number(32.0))]).stringify(),
    )));
    assert_eq!(inspect.get("hex").and_then(Json::as_str), Some("#ff0000ff"));
    let draw = inspect.get("draw_call").unwrap();
    assert_eq!(draw.get("label").and_then(Json::as_str), Some("mesh:cube"));
    assert_eq!(draw.get("program_name").and_then(Json::as_str), Some("studio"));
}

// @@TEST inspect_requires_a_frame_and_valid_coordinates
#[test]
fn inspect_requires_a_frame_and_valid_coordinates() {
    let state = StudioState::new();
    let early = state.handle(&post(
        "/api/inspect",
        Json::obj([("x", Json::Number(0.0)), ("y", Json::Number(0.0))]).stringify(),
    ));
    assert_eq!(early.status, 409);
    render_red(&state);
    let outside = state.handle(&post(
        "/api/inspect",
        Json::obj([("x", Json::Number(1000.0)), ("y", Json::Number(0.0))]).stringify(),
    ));
    assert_eq!(outside.status, 400);
    assert_eq!(
        body(&outside).get("ok").and_then(Json::as_bool),
        Some(false)
    );
}

// @@TEST game_reset_validates_and_resizes
#[test]
fn game_reset_validates_and_resizes() {
    let state = StudioState::new();
    let invalid = state.handle(&post(
        "/api/game/reset",
        Json::obj([("width", Json::Number(10.0)), ("height", Json::Number(10.0))]).stringify(),
    ));
    assert_eq!(invalid.status, 400);
    let valid = body(&state.handle(&post(
        "/api/game/reset",
        Json::obj([("width", Json::Number(160.0)), ("height", Json::Number(120.0))]).stringify(),
    )));
    assert_eq!(valid.get("ok").and_then(Json::as_bool), Some(true));
    let game = valid.get("state").unwrap();
    assert_eq!(game.get("width").and_then(Json::as_f64), Some(160.0));
    assert_eq!(game.get("height").and_then(Json::as_f64), Some(120.0));
    assert_eq!(game.get("hull").and_then(Json::as_f64), Some(3.0));
}

// @@TEST selftest_runs_every_check
#[test]
fn selftest_runs_every_check() {
    let state = StudioState::new();
    let value = body(&state.handle(&post("/api/selftest", Vec::new())));
    assert_eq!(value.get("ok").and_then(Json::as_bool), Some(true));
    let checks = value.get("checks").and_then(Json::as_array).unwrap();
    assert_eq!(checks.len(), 5);
    assert!(checks.iter().all(|check| check.get("ok").and_then(Json::as_bool) == Some(true)));
    let summary = value.get("summary").unwrap();
    assert_eq!(summary.get("failed").and_then(Json::as_f64), Some(0.0));
    assert_eq!(summary.get("total").and_then(Json::as_f64), Some(5.0));
}

// @@TEST unknown_routes_and_bad_json_are_typed
#[test]
fn unknown_routes_and_bad_json_are_typed() {
    let state = StudioState::new();
    let missing = state.handle(&get("/api/nope"));
    assert_eq!(missing.status, 404);
    let bad = state.handle(&post("/api/render", "{"));
    assert_eq!(bad.status, 400);
    assert!(body(&bad).get("error").and_then(Json::as_str).is_some());
    let empty = state.handle(&post("/api/render", Vec::new()));
    assert_eq!(empty.status, 400);
}
