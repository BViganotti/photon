//! Public-API coverage for vectors, matrices and projections.

use photon_math::{clamp, smoothstep, Mat2, Mat3, Mat4, Vec2, Vec3, Vec4};

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-5
}

fn close4(a: Vec4, b: Vec4) -> bool {
    close(a.x, b.x) && close(a.y, b.y) && close(a.z, b.z) && close(a.w, b.w)
}

// @@TEST look_at_places_target_at_center
#[test]
fn look_at_places_target_at_center() {
    let camera = Mat4::look_at(
        Vec3::new(4.0, 1.0, 3.0),
        Vec3::new(0.5, -0.5, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
    );
    let view = camera.mul_vec4(Vec4::new(0.5, -0.5, 0.0, 1.0));
    assert!(close(view.x, 0.0) && close(view.y, 0.0), "{view:?}");
    assert!(view.z < 0.0, "{view:?}");
}

