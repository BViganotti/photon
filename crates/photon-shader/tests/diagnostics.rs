//! Exact source locations for compiler diagnostics.

use photon_gpu::Stage;
use photon_shader::compile_stage;

#[test]
fn undeclared_identifier_reports_exact_line_and_column() {
    let source = "void main() {\n  gl_FragColor = vec4(missing_name);\n}\n";
    let error = compile_stage(Stage::Fragment, source).unwrap_err();
    assert_eq!(error.line, 2, "{}", error.message);
    assert_eq!(error.col, 23, "{}", error.message);
    assert!(error.message.contains("missing_name"), "{}", error.message);
}

#[test]
fn lexer_error_reports_the_offending_character() {
    let source = "void main() {\n    gl_Position = vec4(1.0) $ 2.0;\n}";
    let error = compile_stage(Stage::Vertex, source).unwrap_err();
    assert_eq!(error.line, 2);
    assert!(error.col >= 27, "column {}: {}", error.col, error.message);
}

#[test]
fn parser_error_reports_the_unexpected_token() {
    let source = "void main() {\n  gl_Position = vec4(1.0, 0.0\n}";
    let error = compile_stage(Stage::Vertex, source).unwrap_err();
    assert_eq!(error.line, 3);
    assert!(error.message.to_lowercase().contains("expected"), "{}", error.message);
}

#[test]
fn link_errors_are_stage_tagged() {
    let vertex = "varying vec2 v_uv; void main(){ v_uv = vec2(1.0); gl_Position = vec4(1.0); }";
    let fragment = "varying vec3 v_uv; void main(){ gl_FragColor = vec4(v_uv, 1.0); }";
    let error = photon_shader::link(vertex, fragment).unwrap_err();
    assert!(!error.errors.is_empty());
    assert!(error.errors.iter().any(|error| error.stage == Stage::Fragment));
}
