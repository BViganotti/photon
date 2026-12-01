//! A linked shader program with its default uniform and texture bindings.

use std::collections::BTreeMap;

use photon_shader::{link, LinkError, Linked, Type, Value};

use crate::texture::Texture2D;
use crate::SceneError;

/// A linked vertex/fragment program and its default resources.
///
/// Uniform and texture bindings here act as defaults; a [`DrawCall`] can
/// override them for a single draw without mutating the program.
///
/// [`DrawCall`]: crate::DrawCall
#[derive(Clone, Debug)]
pub struct Program {
    /// Diagnostic name.
    pub name: String,
    /// Linked stages and varying metadata.
    pub linked: Linked,
    uniforms: BTreeMap<String, Value>,
    textures: BTreeMap<String, Texture2D>,
}

impl Program {
    /// Compile and link two shader sources.
    pub fn compile(name: impl Into<String>, vertex: &str, fragment: &str) -> Result<Self, LinkError> {
        let linked = link(vertex, fragment)?;
        Ok(Self::from_linked(name, linked))
    }

    /// Wrap an already linked program.
    pub fn from_linked(name: impl Into<String>, linked: Linked) -> Self {
        Self {
            name: name.into(),
            linked,
            uniforms: BTreeMap::new(),
            textures: BTreeMap::new(),
        }
    }

    /// Set a default uniform value.
    ///
    /// The uniform must be declared in at least one stage. If both stages
    /// declare it, both declarations must accept the value.
    pub fn set_uniform(&mut self, name: impl Into<String>, value: Value) -> Result<(), SceneError> {
        let name = name.into();
        let mut found = false;
        for stage in [&self.linked.vertex, &self.linked.fragment] {
            for uniform in &stage.analyzed.uniforms {
                if uniform.name != name {
                    continue;
                }
                found = true;
                if !uniform_type_accepts(uniform.ty, &value) {
                    return Err(SceneError::UniformType {
                        name,
                        expected: uniform.ty.name().to_string(),
                        found: value.ty.name().to_string(),
                    });
                }
            }
            if stage.analyzed.samplers.iter().any(|sampler| *sampler == name) {
                return Err(SceneError::BadProgram(format!(
                    "`{name}` is a sampler; bind a texture instead"
                )));
            }
        }
        if !found {
            return Err(SceneError::BadProgram(format!(
                "uniform `{name}` is not declared by `{}`",
                self.name
            )));
        }
        self.uniforms.insert(name, value);
        Ok(())
    }

    /// Set a float uniform.
    pub fn set_float(&mut self, name: impl Into<String>, value: f32) -> Result<(), SceneError> {
        self.set_uniform(name, Value::float(value))
    }

    /// Set a vec2 uniform.
    pub fn set_vec2(&mut self, name: impl Into<String>, x: f32, y: f32) -> Result<(), SceneError> {
        self.set_uniform(name, Value::vec2(x, y))
    }

    /// Set a vec3 uniform.
    pub fn set_vec3(&mut self, name: impl Into<String>, x: f32, y: f32, z: f32) -> Result<(), SceneError> {
        self.set_uniform(name, Value::vec3(x, y, z))
    }

    /// Set a vec4 uniform.
    pub fn set_vec4(&mut self, name: impl Into<String>, x: f32, y: f32, z: f32, w: f32) -> Result<(), SceneError> {
        self.set_uniform(name, Value::vec4(x, y, z, w))
    }

    /// Set a mat4 uniform.
    pub fn set_mat4(&mut self, name: impl Into<String>, matrix: photon_math::Mat4) -> Result<(), SceneError> {
        self.set_uniform(name, Value::from_mat4(matrix))
    }

    /// Default value for a uniform.
    pub fn uniform(&self, name: &str) -> Option<&Value> {
        self.uniforms.get(name)
    }

    /// Bind a default texture to a sampler uniform.
    pub fn set_texture(&mut self, name: impl Into<String>, texture: Texture2D) -> Result<(), SceneError> {
        let name = name.into();
        let declared = [&self.linked.vertex, &self.linked.fragment]
            .iter()
            .any(|stage| stage.analyzed.samplers.iter().any(|sampler| *sampler == name));
        if !declared {
            return Err(SceneError::BadProgram(format!(
                "sampler `{name}` is not declared by `{}`",
                self.name
            )));
        }
        self.textures.insert(name, texture);
        Ok(())
    }

    /// Default texture for a sampler.
    pub fn texture(&self, name: &str) -> Option<&Texture2D> {
        self.textures.get(name)
    }

    /// Remove a default uniform.
    pub fn remove_uniform(&mut self, name: &str) -> Option<Value> {
        self.uniforms.remove(name)
    }

    /// Remove a default texture.
    pub fn remove_texture(&mut self, name: &str) -> Option<Texture2D> {
        self.textures.remove(name)
    }

    /// Names of all bound default uniforms.
    pub fn uniform_names(&self) -> impl Iterator<Item = &str> {
        self.uniforms.keys().map(String::as_str)
    }

    /// Names of all bound default textures.
    pub fn texture_names(&self) -> impl Iterator<Item = &str> {
        self.textures.keys().map(String::as_str)
    }
}

pub(crate) fn uniform_type_accepts(ty: Type, value: &Value) -> bool {
    if value.ty == ty {
        return true;
    }
    // Ints are stored as FP32 and promote to float, matching the analyzer's
    // implicit int-to-float conversion.
    value.ty == Type::Int && ty == Type::Float
}

#[cfg(test)]
mod tests {
    use super::*;

    const VS: &str = r#"
        attribute vec3 a_position;
        uniform mat4 u_mvp;
        varying vec2 v_uv;
        void main() {
            v_uv = a_position.xy;
            gl_Position = u_mvp * vec4(a_position, 1.0);
        }
    "#;
    const FS: &str = r#"
        uniform sampler2D u_tex;
        uniform float u_time;
        varying vec2 v_uv;
        void main() { gl_FragColor = texture(u_tex, v_uv) + vec4(u_time); }
    "#;

    #[test]
    fn binds_uniforms_and_textures() {
        let mut program = Program::compile("test", VS, FS).unwrap();
        program
            .set_mat4("u_mvp", photon_math::Mat4::IDENTITY)
            .unwrap();
        program.set_float("u_time", 0.5).unwrap();
        assert_eq!(program.uniform("u_time").unwrap().scalar(), 0.5);
        assert!(program.uniform("u_mvp").is_some());
        let texture = Texture2D::solid(2, 2, [255, 0, 0, 255]).unwrap();
        program.set_texture("u_tex", texture).unwrap();
        assert!(program.texture("u_tex").is_some());
        assert!(program.set_float("u_tex", 1.0).is_err());
        assert!(program.set_float("u_missing", 1.0).is_err());
        assert!(program.set_texture("u_time", Texture2D::solid(1, 1, [0; 4]).unwrap()).is_err());
    }

    #[test]
    fn rejects_wrong_uniform_types() {
        let mut program = Program::compile("test", VS, FS).unwrap();
        let error = program.set_float("u_mvp", 1.0).unwrap_err();
        assert!(matches!(error, SceneError::UniformType { .. }));
        let error = program.set_vec3("u_time", 1.0, 2.0, 3.0).unwrap_err();
        assert!(matches!(error, SceneError::UniformType { .. }));
    }

    #[test]
    fn int_promotes_to_float() {
        let mut program = Program::compile(
            "test",
            "void main() { gl_Position = vec4(0.0, 0.0, 0.0, 1.0); }",
            "uniform float u_x; void main() { gl_FragColor = vec4(u_x); }",
        )
        .unwrap();
        program
            .set_uniform("u_x", Value::int(3))
            .unwrap();
        assert_eq!(program.uniform("u_x").unwrap().scalar(), 3.0);
    }
}
