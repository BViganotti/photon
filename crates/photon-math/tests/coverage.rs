//! Public-API coverage for vectors, matrices and projections.

use photon_math::{clamp, smoothstep, Mat2, Mat3, Mat4, Vec2, Vec3, Vec4};

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-5
}

fn close4(a: Vec4, b: Vec4) -> bool {
    close(a.x, b.x) && close(a.y, b.y) && close(a.z, b.z) && close(a.w, b.w)
}

// @@TEST mat4_transform_and_inverse
#[test]
fn mat4_transform_and_inverse() {
    let model = Mat4::translation(Vec3::new(3.0, -2.0, 7.0))
        * Mat4::rotation_y(0.7)
        * Mat4::scale(Vec3::new(2.0, 2.0, 2.0));
    let point = Vec4::new(1.0, 2.0, -1.0, 1.0);
    let roundtrip = model.inverse().mul_vec4(model.mul_vec4(point));
    assert!(close4(roundtrip, point), "{roundtrip:?}");
    assert!(close(model.determinant(), 8.0), "{}", model.determinant());
}

