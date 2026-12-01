//! Public-API coverage for vectors, matrices and projections.

use photon_math::{clamp, smoothstep, Mat2, Mat3, Mat4, Vec2, Vec3, Vec4};

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-5
}

fn close4(a: Vec4, b: Vec4) -> bool {
    close(a.x, b.x) && close(a.y, b.y) && close(a.z, b.z) && close(a.w, b.w)
}

// @@TEST vec4_perspective_divide
#[test]
fn vec4_perspective_divide() {
    let divided = Vec4::new(2.0, 4.0, 6.0, 2.0).perspective_divide();
    assert_eq!(divided, Vec3::new(1.0, 2.0, 3.0));
    let untouched = Vec4::new(2.0, 4.0, 6.0, 0.0).perspective_divide();
    assert_eq!(untouched, Vec3::new(2.0, 4.0, 6.0));
    assert_eq!(Vec4::new(1.0, 2.0, 3.0, 4.0).xyz(), Vec3::new(1.0, 2.0, 3.0));
    assert_eq!(Vec4::new(1.0, 2.0, 3.0, 4.0).xy(), Vec2::new(1.0, 2.0));
}

