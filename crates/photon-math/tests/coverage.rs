//! Public-API coverage for vectors, matrices and projections.

use photon_math::{clamp, smoothstep, Mat2, Mat3, Mat4, Vec2, Vec3, Vec4};

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-5
}

fn close4(a: Vec4, b: Vec4) -> bool {
    close(a.x, b.x) && close(a.y, b.y) && close(a.z, b.z) && close(a.w, b.w)
}

// @@TEST mat2_and_mat3_inverse_roundtrip
#[test]
fn mat2_and_mat3_inverse_roundtrip() {
    let m2 = Mat2::from_rows([[2.0, 1.0], [1.0, 3.0]]);
    let identity2 = m2.mul_mat2(m2.inverse());
    assert!(close(identity2.to_rows()[0][0], 1.0));
    assert!(close(identity2.to_rows()[0][1], 0.0));
    let m3 = Mat3::from_rows([[2.0, 0.0, 1.0], [1.0, 3.0, 0.0], [0.0, 1.0, 4.0]]);
    let identity3 = m3.mul_mat3(m3.inverse());
    for row in 0..3 {
        for column in 0..3 {
            let expected = if row == column { 1.0 } else { 0.0 };
            assert!(close(identity3.to_rows()[row][column], expected));
        }
    }
}

