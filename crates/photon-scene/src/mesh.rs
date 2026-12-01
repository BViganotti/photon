//! Meshes: fixed vertex attributes, indexed triangles and procedural shapes.

use photon_math::{Vec2, Vec3, Vec4};

use crate::SceneError;

/// An indexed triangle mesh with the fixed Photon attribute set.
///
/// Attribute arrays other than positions may be empty, in which case the
/// renderer supplies defaults (normal `+Y`, uv zero, white color).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    /// Vertex positions.
    pub positions: Vec<Vec3>,
    /// Vertex normals.
    pub normals: Vec<Vec3>,
    /// Texture coordinates.
    pub uvs: Vec<Vec2>,
    /// Vertex colors.
    pub colors: Vec<Vec4>,
    /// Triangle indices.
    pub indices: Vec<u32>,
}

impl Mesh {
    /// Number of vertices.
    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    /// Number of triangles.
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Position with a zero fallback.
    pub fn position(&self, index: usize) -> Vec3 {
        self.positions.get(index).copied().unwrap_or(Vec3::ZERO)
    }

    /// Normal with a `+Y` fallback.
    pub fn normal(&self, index: usize) -> Vec3 {
        self.normals
            .get(index)
            .copied()
            .unwrap_or(Vec3::new(0.0, 1.0, 0.0))
    }

    /// UV with a zero fallback.
    pub fn uv(&self, index: usize) -> Vec2 {
        self.uvs.get(index).copied().unwrap_or(Vec2::ZERO)
    }

    /// Color with a white fallback.
    pub fn color(&self, index: usize) -> Vec4 {
        self.colors.get(index).copied().unwrap_or(Vec4::ONE)
    }

    /// Check attribute lengths and index ranges.
    pub fn validate(&self) -> Result<(), SceneError> {
        for (name, length) in [
            ("normals", self.normals.len()),
            ("uvs", self.uvs.len()),
            ("colors", self.colors.len()),
        ] {
            if length != 0 && length != self.positions.len() {
                return Err(SceneError::BadMesh(format!(
                    "{} has {length} entries for {} vertices",
                    name,
                    self.positions.len()
                )));
            }
        }
        if self.indices.len() % 3 != 0 {
            return Err(SceneError::BadMesh(
                "index count is not a multiple of three".into(),
            ));
        }
        for &index in &self.indices {
            if index as usize >= self.positions.len() {
                return Err(SceneError::BadMesh(format!(
                    "index {index} is out of range for {} vertices",
                    self.positions.len()
                )));
            }
        }
        Ok(())
    }

    /// Start building a mesh.
    pub fn builder() -> MeshBuilder {
        MeshBuilder::default()
    }

    /// A flat XZ plane centered at the origin, facing `+Y`.
    pub fn plane(width: f32, depth: f32, segments_x: u32, segments_z: u32) -> Result<Self, SceneError> {
        let segments_x = segments_x.max(1);
        let segments_z = segments_z.max(1);
        let mut builder = MeshBuilder::default();
        for z in 0..=segments_z {
            for x in 0..=segments_x {
                let u = x as f32 / segments_x as f32;
                let v = z as f32 / segments_z as f32;
                builder.vertex(
                    Vec3::new((u - 0.5) * width, 0.0, (v - 0.5) * depth),
                    Vec3::new(0.0, 1.0, 0.0),
                    Vec2::new(u, v),
                    Vec4::ONE,
                );
            }
        }
        let row = segments_x + 1;
        for z in 0..segments_z {
            for x in 0..segments_x {
                let a = z * row + x;
                let b = a + 1;
                let c = a + row;
                let d = c + 1;
                builder.triangle(a, c, b);
                builder.triangle(b, c, d);
            }
        }
        builder.build()
    }

    /// An axis-aligned cube with per-face normals and uvs.
    pub fn cube(size: f32) -> Result<Self, SceneError> {
        let s = size * 0.5;
        let mut builder = MeshBuilder::default();
        let faces: [(Vec3, Vec3, Vec3); 6] = [
            (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 0.0, -1.0), Vec3::new(0.0, 1.0, 0.0)),
            (Vec3::new(-1.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.0, 1.0, 0.0)),
            (Vec3::new(0.0, 1.0, 0.0), Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 0.0, -1.0)),
            (Vec3::new(0.0, -1.0, 0.0), Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0)),
            (Vec3::new(0.0, 0.0, 1.0), Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0)),
            (Vec3::new(0.0, 0.0, -1.0), Vec3::new(-1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0)),
        ];
        for (normal, u_axis, v_axis) in faces {
            let center = normal * s;
            let u = u_axis * s;
            let v = v_axis * s;
            let base = builder.positions.len() as u32;
            for (du, dv) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                builder.vertex(
                    center + u * du + v * dv,
                    normal,
                    Vec2::new((du + 1.0) * 0.5, (dv + 1.0) * 0.5),
                    Vec4::ONE,
                );
            }
            builder.triangle(base, base + 1, base + 2);
            builder.triangle(base, base + 2, base + 3);
        }
        builder.build()
    }

    /// A UV sphere with outward winding.
    pub fn sphere(radius: f32, segments: u32, rings: u32) -> Result<Self, SceneError> {
        let segments = segments.max(3);
        let rings = rings.max(2);
        let mut builder = MeshBuilder::default();
        for ring in 0..=rings {
            let v = ring as f32 / rings as f32;
            let theta = v * std::f32::consts::PI;
            let (sin_theta, cos_theta) = theta.sin_cos();
            for segment in 0..=segments {
                let u = segment as f32 / segments as f32;
                let phi = u * std::f32::consts::TAU;
                let (sin_phi, cos_phi) = phi.sin_cos();
                let normal = Vec3::new(sin_theta * cos_phi, cos_theta, sin_theta * sin_phi);
                builder.vertex(normal * radius, normal, Vec2::new(u, v), Vec4::ONE);
            }
        }
        let row = segments + 1;
        for ring in 0..rings {
            for segment in 0..segments {
                let a = ring * row + segment;
                let b = a + 1;
                let c = a + row;
                let d = c + 1;
                builder.triangle(a, b, c);
                builder.triangle(b, d, c);
            }
        }
        builder.build()
    }

    /// A cone with a base cap, centered at the origin.
    pub fn cone(radius: f32, height: f32, segments: u32) -> Result<Self, SceneError> {
        let segments = segments.max(3);
        let half = height * 0.5;
        let mut builder = MeshBuilder::default();
        let apex = builder.vertex(
            Vec3::new(0.0, half, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec2::new(0.5, 1.0),
            Vec4::ONE,
        );
        let slope = radius / height;
        for segment in 0..=segments {
            let u = segment as f32 / segments as f32;
            let phi = u * std::f32::consts::TAU;
            let (sin_phi, cos_phi) = phi.sin_cos();
            let normal = Vec3::new(cos_phi, slope, sin_phi).normalize();
            builder.vertex(
                Vec3::new(radius * cos_phi, -half, radius * sin_phi),
                normal,
                Vec2::new(u, 0.0),
                Vec4::ONE,
            );
        }
        for segment in 0..segments {
            let a = 1 + segment;
            let b = a + 1;
            builder.triangle(apex, b, a);
        }
        let base_center = builder.vertex(
            Vec3::new(0.0, -half, 0.0),
            Vec3::new(0.0, -1.0, 0.0),
            Vec2::new(0.5, 0.5),
            Vec4::ONE,
        );
        let ring_start = 1 + segments + 1;
        for segment in 0..=segments {
            let u = segment as f32 / segments as f32;
            let phi = u * std::f32::consts::TAU;
            let (sin_phi, cos_phi) = phi.sin_cos();
            builder.vertex(
                Vec3::new(radius * cos_phi, -half, radius * sin_phi),
                Vec3::new(0.0, -1.0, 0.0),
                Vec2::new(cos_phi * 0.5 + 0.5, sin_phi * 0.5 + 0.5),
                Vec4::ONE,
            );
        }
        for segment in 0..segments {
            let a = ring_start + segment;
            let b = a + 1;
            builder.triangle(base_center, a, b);
        }
        builder.build()
    }

    /// A torus in the XZ plane.
    pub fn torus(major: f32, minor: f32, major_segments: u32, minor_segments: u32) -> Result<Self, SceneError> {
        let major_segments = major_segments.max(3);
        let minor_segments = minor_segments.max(3);
        let mut builder = MeshBuilder::default();
        for i in 0..=major_segments {
            let u = i as f32 / major_segments as f32;
            let theta = u * std::f32::consts::TAU;
            let (sin_theta, cos_theta) = theta.sin_cos();
            for j in 0..=minor_segments {
                let v = j as f32 / minor_segments as f32;
                let phi = v * std::f32::consts::TAU;
                let (sin_phi, cos_phi) = phi.sin_cos();
                let normal = Vec3::new(cos_theta * cos_phi, sin_phi, sin_theta * cos_phi);
                let position = Vec3::new(
                    (major + minor * cos_phi) * cos_theta,
                    minor * sin_phi,
                    (major + minor * cos_phi) * sin_theta,
                );
                builder.vertex(position, normal, Vec2::new(u, v), Vec4::ONE);
            }
        }
        let row = minor_segments + 1;
        for i in 0..major_segments {
            for j in 0..minor_segments {
                let a = i * row + j;
                let b = a + 1;
                let c = a + row;
                let d = c + 1;
                builder.triangle(a, c, b);
                builder.triangle(b, c, d);
            }
        }
        builder.build()
    }
}

/// Incremental mesh construction.
#[derive(Clone, Debug, Default)]
pub struct MeshBuilder {
    /// Positions accumulated so far.
    pub positions: Vec<Vec3>,
    /// Normals accumulated so far.
    pub normals: Vec<Vec3>,
    /// UVs accumulated so far.
    pub uvs: Vec<Vec2>,
    /// Colors accumulated so far.
    pub colors: Vec<Vec4>,
    /// Indices accumulated so far.
    pub indices: Vec<u32>,
}

impl MeshBuilder {
    /// Add a vertex and return its index.
    pub fn vertex(&mut self, position: Vec3, normal: Vec3, uv: Vec2, color: Vec4) -> u32 {
        let index = self.positions.len() as u32;
        self.positions.push(position);
        self.normals.push(normal);
        self.uvs.push(uv);
        self.colors.push(color);
        index
    }

    /// Add a triangle.
    pub fn triangle(&mut self, a: u32, b: u32, c: u32) {
        self.indices.extend_from_slice(&[a, b, c]);
    }

    /// Add a quad as two triangles.
    pub fn quad(&mut self, a: u32, b: u32, c: u32, d: u32) {
        self.triangle(a, b, c);
        self.triangle(a, c, d);
    }

    /// Finish and validate the mesh.
    pub fn build(self) -> Result<Mesh, SceneError> {
        let mesh = Mesh {
            positions: self.positions,
            normals: self.normals,
            uvs: self.uvs,
            colors: self.colors,
            indices: self.indices,
        };
        mesh.validate()?;
        Ok(mesh)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plane_has_expected_counts_and_normals() {
        let plane = Mesh::plane(4.0, 2.0, 2, 1).unwrap();
        assert_eq!(plane.vertex_count(), 6);
        assert_eq!(plane.triangle_count(), 4);
        assert_eq!(plane.normal(0), Vec3::new(0.0, 1.0, 0.0));
        assert_eq!(plane.position(5), Vec3::new(2.0, 0.0, 1.0));
        assert!(plane.indices.iter().all(|&index| index < 6));
        plane.validate().unwrap();
    }

    #[test]
    fn cube_faces_are_consistent() {
        let cube = Mesh::cube(2.0).unwrap();
        assert_eq!(cube.vertex_count(), 24);
        assert_eq!(cube.triangle_count(), 12);
        for triangle in cube.indices.chunks_exact(3) {
            let a = cube.positions[triangle[0] as usize];
            let b = cube.positions[triangle[1] as usize];
            let c = cube.positions[triangle[2] as usize];
            let normal = (b - a).cross(c - a).normalize();
            let declared = cube.normals[triangle[0] as usize];
            assert!(normal.dot(declared) > 0.9, "{normal:?} vs {declared:?}");
        }
    }

    #[test]
    fn sphere_and_cone_are_valid() {
        let sphere = Mesh::sphere(1.0, 8, 4).unwrap();
        assert_eq!(sphere.triangle_count(), 8 * 4 * 2);
        for position in &sphere.positions {
            assert!((position.length() - 1.0).abs() < 1e-5);
        }
        let cone = Mesh::cone(1.0, 2.0, 8).unwrap();
        assert_eq!(cone.triangle_count(), 16);
        cone.validate().unwrap();
        let torus = Mesh::torus(1.0, 0.25, 6, 4).unwrap();
        assert_eq!(torus.triangle_count(), 48);
        torus.validate().unwrap();
    }

    #[test]
    fn validation_rejects_bad_meshes() {
        let mut mesh = Mesh::default();
        mesh.positions = vec![Vec3::ZERO];
        mesh.indices = vec![0, 1, 2];
        assert!(matches!(mesh.validate(), Err(SceneError::BadMesh(_))));
        let mut mesh = Mesh::default();
        mesh.positions = vec![Vec3::ZERO; 3];
        mesh.normals = vec![Vec3::ZERO];
        mesh.indices = vec![0, 1, 2];
        assert!(matches!(mesh.validate(), Err(SceneError::BadMesh(_))));
        assert!(Mesh::plane(1.0, 1.0, 0, 0).is_ok());
    }
}
