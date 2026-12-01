//! Homogeneous clipping and viewport mapping.

use photon_math::{Vec2, Vec4};

use crate::{Vertex, VARYING_SLOTS, Viewport};

/// Maximum vertices produced by clipping a triangle against six planes.
pub const MAX_CLIPPED_VERTICES: usize = 9;

/// A triangle after plane clipping, stored inline.
#[derive(Clone, Copy, Debug)]
pub struct ClipTriangle {
    /// Clipped vertices.
    pub vertices: [Vertex; MAX_CLIPPED_VERTICES],
    /// Number of valid entries in `vertices` (0..=9).
    pub count: usize,
}

/// A vertex after perspective divide and viewport mapping.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScreenVertex {
    /// Window-space position in pixels (not yet snapped to subpixels).
    pub position: Vec2,
    /// Reciprocal clip-space w, used for perspective-correct interpolation.
    pub inv_w: f32,
    /// Window-space depth in `[0, 1]`.
    pub depth: f32,
    /// Varying slots.
    pub varyings: [Vec4; VARYING_SLOTS],
}

impl Default for ScreenVertex {
    fn default() -> Self {
        Self {
            position: Vec2::ZERO,
            inv_w: 1.0,
            depth: 0.0,
            varyings: [Vec4::ZERO; VARYING_SLOTS],
        }
    }
}

impl ScreenVertex {
    /// Map a clipped vertex through the viewport.
    pub fn from_clip(vertex: &Vertex, viewport: Viewport) -> Self {
        let w = vertex.clip.w;
        let inv_w = if w > 0.0 { 1.0 / w } else { 0.0 };
        let ndc = Vec4::new(
            vertex.clip.x * inv_w,
            vertex.clip.y * inv_w,
            vertex.clip.z * inv_w,
            1.0,
        );
        let width = viewport.width as f32;
        let height = viewport.height as f32;
        let position = Vec2::new(
            viewport.x as f32 + (ndc.x * 0.5 + 0.5) * width,
            viewport.y as f32 + (0.5 - ndc.y * 0.5) * height,
        );
        Self {
            position,
            inv_w,
            depth: ndc.z * 0.5 + 0.5,
            varyings: vertex.varyings,
        }
    }
}

// Clip-space half-spaces, all with "inside" defined as distance >= 0.
const PLANES: [Vec4; 6] = [
    Vec4::new(1.0, 0.0, 0.0, 1.0),  // x >= -w
    Vec4::new(-1.0, 0.0, 0.0, 1.0), // x <= w
    Vec4::new(0.0, 1.0, 0.0, 1.0),  // y >= -w
    Vec4::new(0.0, -1.0, 0.0, 1.0), // y <= w
    Vec4::new(0.0, 0.0, 1.0, 1.0),  // z >= -w (near)
    Vec4::new(0.0, 0.0, -1.0, 1.0), // z <= w (far)
];

fn lerp_vertex(a: &Vertex, b: &Vertex, t: f32) -> Vertex {
    let mut varyings = [Vec4::ZERO; VARYING_SLOTS];
    for (slot, value) in varyings.iter_mut().enumerate() {
        *value = a.varyings[slot].lerp(b.varyings[slot], t);
    }
    Vertex {
        clip: a.clip.lerp(b.clip, t),
        varyings,
    }
}

/// Clip a triangle against the six frustum planes.
///
/// The result is a convex polygon with at most [`MAX_CLIPPED_VERTICES`]
/// vertices. Varyings are interpolated linearly in homogeneous space, which is
/// correct for vertex attributes that vary linearly across the triangle.
pub fn clip_triangle(triangle: [Vertex; 3]) -> ClipTriangle {
    let mut input = [Vertex::new(Vec4::ZERO); MAX_CLIPPED_VERTICES];
    input[..3].copy_from_slice(&triangle);
    let mut input_count = 3usize;
    let mut scratch = [Vertex::new(Vec4::ZERO); MAX_CLIPPED_VERTICES];
    let mut scratch_count;

    for plane in PLANES {
        scratch_count = 0;
        if input_count == 0 {
            break;
        }
        for i in 0..input_count {
            let a = input[i];
            let b = input[(i + 1) % input_count];
            let da = plane.dot(a.clip);
            let db = plane.dot(b.clip);
            let a_inside = da >= 0.0;
            let b_inside = db >= 0.0;
            if a_inside && scratch_count < MAX_CLIPPED_VERTICES {
                scratch[scratch_count] = a;
                scratch_count += 1;
            }
            if a_inside != b_inside && scratch_count < MAX_CLIPPED_VERTICES {
                let denominator = da - db;
                let t = if denominator.abs() > f32::EPSILON {
                    (da / denominator).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                scratch[scratch_count] = lerp_vertex(&a, &b, t);
                scratch_count += 1;
            }
        }
        input[..scratch_count].copy_from_slice(&scratch[..scratch_count]);
        input_count = scratch_count;
    }

    let mut output = ClipTriangle {
        vertices: [Vertex::new(Vec4::ZERO); MAX_CLIPPED_VERTICES],
        count: input_count,
    };
    output.vertices[..input_count].copy_from_slice(&input[..input_count]);
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vertex(x: f32, y: f32, z: f32, w: f32, varying: f32) -> Vertex {
        Vertex::with_varying(
            Vec4::new(x, y, z, w),
            Vec4::new(varying, varying * 2.0, 0.0, 1.0),
        )
    }

    fn viewport() -> Viewport {
        Viewport::full(100, 50)
    }

    #[test]
    fn inside_triangle_survives() {
        let tri = [
            vertex(-0.5, -0.5, 0.0, 1.0, 1.0),
            vertex(0.5, -0.5, 0.0, 1.0, 2.0),
            vertex(0.0, 0.5, 0.0, 1.0, 3.0),
        ];
        let clipped = clip_triangle(tri);
        assert_eq!(clipped.count, 3);
    }

    #[test]
    fn vertex_behind_near_plane_is_clipped() {
        // One vertex in front of the eye (w = 1) and two behind it (w = -1).
        let tri = [
            vertex(0.0, 0.0, 0.0, 1.0, 4.0),
            vertex(0.0, 0.0, 0.0, -1.0, 0.0),
            vertex(0.0, 0.0, 0.0, -1.0, 2.0),
        ];
        let clipped = clip_triangle(tri);
        // The near plane z >= -w cuts both behind vertices; the surviving
        // polygon is degenerate (all w = 0 at the plane) but non-empty.
        assert!(clipped.count <= 4);
        for vertex in &clipped.vertices[..clipped.count] {
            assert!(vertex.clip.w >= -1e-6);
        }
    }

    #[test]
    fn clipped_varyings_interpolate() {
        // Only the x <= w plane cuts: vertex at x=3 w=1 is outside, vertices at
        // x=0 w=1 survive; the intersection at x=1 carries t = 1/3 of the way
        // from the inside vertex to the outside one.
        let tri = [
            vertex(0.0, 0.0, 0.0, 1.0, 0.0),
            vertex(3.0, 0.0, 0.0, 1.0, 3.0),
            vertex(0.0, 0.0, 0.0, 1.0, 0.0),
        ];
        let clipped = clip_triangle(tri);
        // The right plane cuts the triangle in two places, producing a quad.
        assert_eq!(clipped.count, 4);
        let mut found = false;
        for vertex in &clipped.vertices[..clipped.count] {
            if (vertex.clip.x - 1.0).abs() < 1e-5 {
                assert!((vertex.varyings[1].x - 1.0).abs() < 1e-5);
                found = true;
            }
        }
        assert!(found);
    }

    #[test]
    fn fully_outside_triangle_is_empty() {
        let tri = [
            vertex(2.0, 0.0, 0.0, 1.0, 0.0),
            vertex(3.0, 0.0, 0.0, 1.0, 0.0),
            vertex(2.0, 1.0, 0.0, 1.0, 0.0),
        ];
        assert_eq!(clip_triangle(tri).count, 0);
    }

    #[test]
    fn viewport_mapping_flips_y() {
        let vp = viewport();
        let top = ScreenVertex::from_clip(&vertex(0.0, 1.0, 0.0, 1.0, 0.0), vp);
        let bottom = ScreenVertex::from_clip(&vertex(0.0, -1.0, 0.0, 1.0, 0.0), vp);
        assert_eq!(top.position, Vec2::new(50.0, 0.0));
        assert_eq!(bottom.position, Vec2::new(50.0, 50.0));
        let near = ScreenVertex::from_clip(&vertex(0.0, 0.0, -1.0, 1.0, 0.0), vp);
        let far = ScreenVertex::from_clip(&vertex(0.0, 0.0, 1.0, 1.0, 0.0), vp);
        assert!((near.depth - 0.0).abs() < 1e-6);
        assert!((far.depth - 1.0).abs() < 1e-6);
        assert!((near.inv_w - 1.0).abs() < 1e-6);
    }
}
