//! Public-API coverage for linking, layout, AST evaluation and lowering.

use std::collections::BTreeMap;

use photon_gpu::asm::disassemble;
use photon_gpu::Stage;
use photon_shader::eval::{evaluate, NoTextureBinding};
use photon_shader::{compile_stage, link};

// @@TEST varying_slots_follow_vertex_declaration_order
#[test]
fn varying_slots_follow_vertex_declaration_order() {
    let vertex = r#"
        attribute vec3 a_position;
        varying vec2 v_uv;
        varying vec3 v_color;
        varying vec4 v_extra;
        void main() {
            v_uv = a_position.xy;
            v_color = a_position;
            v_extra = vec4(a_position, 1.0);
            gl_Position = vec4(a_position, 1.0);
        }
    "#;
    let fragment = r#"
        varying vec2 v_uv;
        varying vec3 v_color;
        void main() { gl_FragColor = vec4(v_uv, v_color.x, 1.0); }
    "#;
    let linked = link(vertex, fragment).expect("link");
    assert_eq!(linked.varying_slot("v_uv"), Some(1));
    assert_eq!(linked.varying_slot("v_color"), Some(2));
    assert_eq!(linked.varying_slot("v_extra"), Some(3));
    assert_eq!(linked.varyings.len(), 3);
}

// @@TEST missing_output_reports_the_fragment_stage
#[test]
fn missing_output_reports_the_fragment_stage() {
    let error = link(
        "void main() { gl_Position = vec4(1.0); }",
        "void main() { float x = 1.0; }",
    )
    .unwrap_err();
    assert!(error.errors.iter().any(|error| error.stage == Stage::Fragment));
    assert!(error.errors.iter().any(|error| error.message.contains("gl_FragColor")));
}

