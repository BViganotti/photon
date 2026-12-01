//! Stage linking: consistent varying slots, per-stage uniform layout and
//! validated vertex/fragment pairs.
//!
//! The linker assigns varying slots from the vertex shader's declaration order
//! (slot 0 is reserved for `gl_Position` / `gl_FragColor`). The fragment shader
//! must declare the same varying with the same type to read it.

use std::collections::BTreeMap;

use photon_gpu::{Program, Stage};

use crate::codegen::{generate, StageLayout};
use crate::error::{LinkError, SResult, ShaderError};
use crate::parser::parse;
use crate::ast::Type;
use crate::types::{analyze, Analyzed};

/// A compiled stage with its source-level metadata.
#[derive(Clone, Debug)]
pub struct StageProgram {
    /// Type-checked source.
    pub analyzed: Analyzed,
    /// Slot assignment used by the generated code.
    pub layout: StageLayout,
    /// Validated GPU program.
    pub program: Program,
}

/// A varying shared by both stages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VaryingLink {
    /// Source name.
    pub name: String,
    /// Shared type.
    pub ty: Type,
    /// Shared slot (1..=15).
    pub slot: u16,
}

/// A linked shader pair ready to run.
#[derive(Clone, Debug)]
pub struct Linked {
    /// Vertex stage.
    pub vertex: StageProgram,
    /// Fragment stage.
    pub fragment: StageProgram,
    /// Varyings with matching slots, in vertex declaration order.
    pub varyings: Vec<VaryingLink>,
}

impl Linked {
    /// Number of vec4 slots the vertex stage reads from its uniform buffer.
    pub fn vertex_uniform_count(&self) -> usize {
        uniform_count(&self.vertex.analyzed)
    }

    /// Number of vec4 slots the fragment stage reads from its uniform buffer.
    pub fn fragment_uniform_count(&self) -> usize {
        uniform_count(&self.fragment.analyzed)
    }

    /// Shared varying slot by name.
    pub fn varying_slot(&self, name: &str) -> Option<u16> {
        self.varyings
            .iter()
            .find(|v| v.name == name)
            .map(|v| v.slot)
    }
}

fn uniform_count(analyzed: &Analyzed) -> usize {
    analyzed
        .uniforms
        .iter()
        .map(|u| u.slot + u.ty.matrix_size().unwrap_or(1))
        .max()
        .unwrap_or(0)
}

/// Compile a single stage using an automatically derived layout. This is used
/// by editor previews and tests; linked programs should use [`link`].
pub fn compile_stage(stage: Stage, source: &str) -> SResult<StageProgram> {
    let analyzed = analyze(parse(stage, source)?)?;
    let layout = StageLayout::auto(&analyzed);
    let program = generate(&analyzed, &layout)?;
    Ok(StageProgram {
        analyzed,
        layout,
        program,
    })
}

/// Parse, check, link and code-generate a vertex/fragment pair.
pub fn link(vertex_source: &str, fragment_source: &str) -> Result<Linked, LinkError> {
    let mut errors = Vec::new();
    let vertex_ast = match parse(Stage::Vertex, vertex_source) {
        Ok(ast) => Some(ast),
        Err(error) => {
            errors.push(error);
            None
        }
    };
    let fragment_ast = match parse(Stage::Fragment, fragment_source) {
        Ok(ast) => Some(ast),
        Err(error) => {
            errors.push(error);
            None
        }
    };
    if errors.len() > 2 {
        return Err(LinkError { errors });
    }
    let vertex = match vertex_ast {
        Some(ast) => match analyze(ast) {
            Ok(analyzed) => Some(analyzed),
            Err(error) => {
                errors.push(error);
                None
            }
        },
        None => None,
    };
    let fragment = match fragment_ast {
        Some(ast) => match analyze(ast) {
            Ok(analyzed) => Some(analyzed),
            Err(error) => {
                errors.push(error);
                None
            }
        },
        None => None,
    };
    if !errors.is_empty() {
        return Err(LinkError { errors });
    }
    let vertex = vertex.expect("checked vertex stage");
    let fragment = fragment.expect("checked fragment stage");

    // Varying slots come from vertex declaration order. Slot 0 is the clip
    // position, so user varyings start at 1.
    let mut vertex_varyings: BTreeMap<String, (Type, u16, crate::ast::Span)> = BTreeMap::new();
    let mut varyings = Vec::new();
    for (index, varying) in vertex.varyings.iter().enumerate() {
        let slot = index as u16 + 1;
        vertex_varyings.insert(
            varying.name.clone(),
            (
                varying.ty,
                slot,
                vertex.globals[&varying.name].span,
            ),
        );
        varyings.push(VaryingLink {
            name: varying.name.clone(),
            ty: varying.ty,
            slot,
        });
    }
    for varying in &fragment.varyings {
        match vertex_varyings.get(&varying.name) {
            None => {
                let span = fragment.globals[&varying.name].span;
                errors.push(ShaderError::new(
                    Stage::Fragment,
                    span.line,
                    span.col,
                    format!(
                        "varying `{}` is read by the fragment shader but not declared in the vertex shader",
                        varying.name
                    ),
                ));
            }
            Some((ty, _, _)) if *ty != varying.ty => {
                let span = fragment.globals[&varying.name].span;
                errors.push(ShaderError::new(
                    Stage::Fragment,
                    span.line,
                    span.col,
                    format!(
                        "varying `{}` is {} in the fragment shader but {} in the vertex shader",
                        varying.name, varying.ty, ty
                    ),
                ));
            }
            Some(_) => {}
        }
    }
    if !errors.is_empty() {
        return Err(LinkError { errors });
    }

    let mut vertex_layout = StageLayout::auto(&vertex);
    let mut fragment_layout = StageLayout::auto(&fragment);
    for varying in &vertex.varyings {
        let slot = vertex_varyings[&varying.name].1;
        vertex_layout
            .varying_slots
            .insert(varying.name.clone(), slot);
    }
    for varying in &fragment.varyings {
        let slot = vertex_varyings[&varying.name].1;
        fragment_layout
            .varying_slots
            .insert(varying.name.clone(), slot);
    }

    let vertex_program = match generate(&vertex, &vertex_layout) {
        Ok(program) => program,
        Err(error) => return Err(LinkError::one(error)),
    };
    let fragment_program = match generate(&fragment, &fragment_layout) {
        Ok(program) => program,
        Err(error) => return Err(LinkError::one(error)),
    };

    Ok(Linked {
        vertex: StageProgram {
            analyzed: vertex,
            layout: vertex_layout,
            program: vertex_program,
        },
        fragment: StageProgram {
            analyzed: fragment,
            layout: fragment_layout,
            program: fragment_program,
        },
        varyings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const VS: &str = r#"
        attribute vec3 a_position;
        attribute vec2 a_uv;
        uniform mat4 u_mvp;
        varying vec2 v_uv;
        varying vec3 v_color;
        void main() {
            v_uv = a_uv;
            v_color = vec3(0.5);
            gl_Position = u_mvp * vec4(a_position, 1.0);
        }
    "#;

    const FS: &str = r#"
        uniform sampler2D u_tex;
        varying vec2 v_uv;
        varying vec3 v_color;
        void main() {
            gl_FragColor = texture(u_tex, v_uv) * vec4(v_color, 1.0);
        }
    "#;

    #[test]
    fn links_matching_varyings() {
        let linked = link(VS, FS).unwrap();
        assert_eq!(linked.varyings.len(), 2);
        assert_eq!(linked.varyings[0].slot, 1);
        assert_eq!(linked.varyings[1].slot, 2);
        assert_eq!(linked.varying_slot("v_color"), Some(2));
        assert_eq!(
            linked.vertex.layout.varying_slots["v_uv"],
            linked.fragment.layout.varying_slots["v_uv"]
        );
        assert_eq!(linked.vertex_uniform_count(), 4);
        assert_eq!(linked.fragment_uniform_count(), 0);
    }

    #[test]
    fn missing_fragment_varying_is_reported() {
        let fs = "varying vec2 v_missing;\nvoid main() { gl_FragColor = vec4(v_missing, 0.0, 1.0); }\n";
        let error = link(VS, fs).unwrap_err();
        assert_eq!(error.errors.len(), 1);
        assert!(error.errors[0].message.contains("not declared"));
        assert_eq!(error.errors[0].stage, Stage::Fragment);
    }

    #[test]
    fn varying_type_mismatch_is_reported() {
        let fs = "varying vec3 v_uv;\nvoid main() { gl_FragColor = vec4(v_uv, 1.0); }\n";
        let error = link(VS, fs).unwrap_err();
        assert!(error.errors[0].message.contains("vec3"));
        assert!(error.errors[0].message.contains("vec2"));
    }

    #[test]
    fn vertex_only_varyings_are_allowed() {
        let fs = "void main() { gl_FragColor = vec4(1.0); }\n";
        let linked = link(VS, fs).unwrap();
        assert_eq!(linked.varyings.len(), 2);
    }

    #[test]
    fn both_stage_errors_are_collected() {
        let vs = "void main() { gl_Position = vec4(missing); }\n";
        let fs = "void main() { gl_FragColor = vec4(missing); }\n";
        let error = link(vs, fs).unwrap_err();
        assert_eq!(error.errors.len(), 2);
    }

    #[test]
    fn fragment_uniforms_stay_stage_local() {
        let fs = r#"
            uniform float u_time;
            varying vec2 v_uv;
            void main() { gl_FragColor = vec4(v_uv * u_time, 0.0, 1.0); }
        "#;
        let linked = link(VS, fs).unwrap();
        assert_eq!(linked.fragment.layout.uniform_slots["u_time"], 0);
        assert!(!linked
            .vertex
            .layout
            .uniform_slots
            .contains_key("u_time"));
    }

    #[test]
    fn fragment_without_vertex_varying_matching_order_keeps_slots() {
        let vs = r#"
            attribute vec3 a_position;
            varying vec3 v_a;
            varying float v_b;
            void main() { v_a = vec3(1.0); v_b = 2.0; gl_Position = vec4(a_position, 1.0); }
        "#;
        let fs = r#"
            varying float v_b;
            varying vec3 v_a;
            void main() { gl_FragColor = vec4(v_a * v_b, 1.0); }
        "#;
        let linked = link(vs, fs).unwrap();
        assert_eq!(linked.fragment.layout.varying_slots["v_a"], 1);
        assert_eq!(linked.fragment.layout.varying_slots["v_b"], 2);
    }
}
