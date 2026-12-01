//! Public-API coverage for vectors, matrices and projections.

use photon_math::{clamp, smoothstep, Mat2, Mat3, Mat4, Vec2, Vec3, Vec4};

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-5
}

fn close4(a: Vec4, b: Vec4) -> bool {
    close(a.x, b.x) && close(a.y, b.y) && close(a.z, b.z) && close(a.w, b.w)
}

// @@TEST vec3_cross_and_reflect
#[test]
fn vec3_cross_and_reflect() {
    assert_eq!(Vec3::X.cross(Vec3::Y), Vec3::Z);
    assert_eq!(Vec3::Y.cross(Vec3::Z), Vec3::X);
    let incident = Vec3::new(1.0, -1.0, 0.0);
    let reflected = incident.reflect(Vec3::Y);
    assert!(close(reflected.x, 1.0) && close(reflected.y, 1.0), "{reflected:?}");
    assert!(close(Vec3::new(2.0, 0.0, 0.0).normalize().length(), 1.0));
}

