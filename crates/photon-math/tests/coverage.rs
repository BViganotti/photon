//! Public-API coverage for vectors, matrices and projections.

use photon_math::{clamp, smoothstep, Mat2, Mat3, Mat4, Vec2, Vec3, Vec4};

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-5
}

fn close4(a: Vec4, b: Vec4) -> bool {
    close(a.x, b.x) && close(a.y, b.y) && close(a.z, b.z) && close(a.w, b.w)
}

// @@TEST vec2_arithmetic_and_interpolation
#[test]
fn vec2_arithmetic_and_interpolation() {
    let a = Vec2::new(3.0, 4.0);
    assert!(close(a.length(), 5.0));
    assert_eq!(a.normalize(), Vec2::new(0.6, 0.8));
    assert_eq!(Vec2::new(1.0, 5.0).min(Vec2::new(3.0, 2.0)), Vec2::new(1.0, 2.0));
    assert_eq!(Vec2::new(1.0, 5.0).max(Vec2::new(3.0, 2.0)), Vec2::new(3.0, 5.0));
    assert_eq!(Vec2::new(0.0, 10.0).lerp(Vec2::new(10.0, 0.0), 0.25), Vec2::new(2.5, 7.5));
    assert_eq!(Vec2::new(1.0, 2.0).extend(3.0), Vec3::new(1.0, 2.0, 3.0));
}

