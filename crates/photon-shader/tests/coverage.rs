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

// @@TEST uniform_slots_pack_matrix_columns
#[test]
fn uniform_slots_pack_matrix_columns() {
    let stage = compile_stage(
        Stage::Fragment,
        "uniform mat4 u_m; uniform vec3 u_v; uniform float u_f; void main(){ gl_FragColor = vec4(u_f); }",
    )
    .expect("compile");
    let slots: Vec<(String, usize)> = stage
        .analyzed
        .uniforms
        .iter()
        .map(|uniform| (uniform.name.clone(), uniform.slot))
        .collect();
    assert_eq!(slots, vec![("u_m".into(), 0), ("u_v".into(), 4), ("u_f".into(), 5)]);
}

// @@TEST const_initializers_reach_the_ast_evaluator
#[test]
fn const_initializers_reach_the_ast_evaluator() {
    let stage = compile_stage(
        Stage::Fragment,
        "const float SCALE = 2.0; const vec3 TINT = vec3(0.25, 0.5, 0.75);
         void main(){ gl_FragColor = vec4(TINT * SCALE, 1.0); }",
    )
    .expect("compile");
    let output = evaluate(&stage.analyzed, BTreeMap::new(), &NoTextureBinding).expect("eval");
    let color = output.global("gl_FragColor").expect("color").lanes4();
    assert_eq!(color, [0.5, 1.0, 1.5, 1.0]);
}

// @@TEST loops_break_and_continue_match_expected_values
#[test]
fn loops_break_and_continue_match_expected_values() {
    let stage = compile_stage(
        Stage::Fragment,
        r#"
        void main() {
            float sum = 0.0;
            for (int i = 0; i < 6; i = i + 1) {
                if (i == 2) { continue; }
                if (i == 5) { break; }
                sum = sum + 1.0;
            }
            int n = 0;
            while (n < 3) { n = n + 1; }
            gl_FragColor = vec4(sum, float(n), 0.0, 1.0);
        }
        "#,
    )
    .expect("compile");
    let output = evaluate(&stage.analyzed, BTreeMap::new(), &NoTextureBinding).expect("eval");
    assert_eq!(
        output.global("gl_FragColor").expect("color").lanes4(),
        [4.0, 3.0, 0.0, 1.0]
    );
}

// @@TEST user_functions_are_inlined_before_codegen
#[test]
fn user_functions_are_inlined_before_codegen() {
    let linked = link(
        r#"
        attribute vec3 a_position;
        vec3 twice(vec3 value) { return value + value; }
        void main() { gl_Position = vec4(twice(a_position), 1.0); }
        "#,
        "void main() { gl_FragColor = vec4(1.0); }",
    )
    .expect("link");
    let isa = disassemble(&linked.vertex.program);
    assert!(!isa.to_ascii_lowercase().contains("call"), "{isa}");
    assert!(isa.to_ascii_lowercase().contains("add"), "{isa}");
}

// @@TEST explicit_texture_lod_lowers_to_texlod
#[test]
fn explicit_texture_lod_lowers_to_texlod() {
    let stage = compile_stage(
        Stage::Fragment,
        "uniform sampler2D u_tex;
         void main(){ gl_FragColor = textureLod(u_tex, vec2(0.5), 2.0); }",
    )
    .expect("compile");
    let isa = disassemble(&stage.program).to_ascii_lowercase();
    assert!(isa.contains("texlod"), "{isa}");
    assert_eq!(stage.analyzed.samplers, vec!["u_tex".to_string()]);
}

// @@TEST int_promotion_and_zero_initialized_locals
#[test]
fn int_promotion_and_zero_initialized_locals() {
    let stage = compile_stage(
        Stage::Fragment,
        "void main(){ float uninitialized; int i = 2; float y = i + 1.0;
         gl_FragColor = vec4(uninitialized, y, 0.0, 1.0); }",
    )
    .expect("compile");
    let output = evaluate(&stage.analyzed, BTreeMap::new(), &NoTextureBinding).expect("eval");
    assert_eq!(
        output.global("gl_FragColor").expect("color").lanes4(),
        [0.0, 3.0, 0.0, 1.0]
    );
}
