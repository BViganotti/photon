//! Public-API coverage for vectors, matrices and projections.

use photon_math::{clamp, smoothstep, Mat2, Mat3, Mat4, Vec2, Vec3, Vec4};

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-5
}

fn close4(a: Vec4, b: Vec4) -> bool {
    close(a.x, b.x) && close(a.y, b.y) && close(a.z, b.z) && close(a.w, b.w)
}

// @@TEST perspective_maps_near_to_far
#[test]
fn perspective_maps_near_to_far() {
    let projection = Mat4::perspective(60.0f32.to_radians(), 1.5, 0.1, 100.0);
    let near = projection.mul_vec4(Vec4::new(0.0, 0.0, -0.1, 1.0));
    let far = projection.mul_vec4(Vec4::new(0.0, 0.0, -100.0, 1.0));
    assert!(close(near.perspective_divide().z, -1.0), "{near:?}");
    assert!(close(far.perspective_divide().z, 1.0), "{far:?}");
}

