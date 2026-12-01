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

