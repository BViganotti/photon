//! Public-API coverage for vectors, matrices and projections.

use photon_math::{clamp, smoothstep, Mat2, Mat3, Mat4, Vec2, Vec3, Vec4};

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-5
}

fn close4(a: Vec4, b: Vec4) -> bool {
    close(a.x, b.x) && close(a.y, b.y) && close(a.z, b.z) && close(a.w, b.w)
}

// @@TEST orthographic_and_smooth_helpers
#[test]
fn orthographic_and_smooth_helpers() {
    let projection = Mat4::orthographic(-2.0, 2.0, -1.0, 1.0, 0.0, 10.0);
    let left = projection.mul_vec4(Vec4::new(-2.0, -1.0, 0.0, 1.0));
    let right = projection.mul_vec4(Vec4::new(2.0, 1.0, -10.0, 1.0));
    assert!(close(left.x, -1.0) && close(left.y, -1.0), "{left:?}");
    assert!(close(right.x, 1.0) && close(right.y, 1.0), "{right:?}");
    assert_eq!(clamp(5.0, 0.0, 1.0), 1.0);
    assert_eq!(smoothstep(0.0, 1.0, 0.5), 0.5);
    assert_eq!(smoothstep(0.0, 1.0, -1.0), 0.0);
}
