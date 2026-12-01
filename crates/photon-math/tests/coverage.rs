//! Public-API coverage for vectors, matrices and projections.

use photon_math::{clamp, smoothstep, Mat2, Mat3, Mat4, Vec2, Vec3, Vec4};

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-5
}

fn close4(a: Vec4, b: Vec4) -> bool {
    close(a.x, b.x) && close(a.y, b.y) && close(a.z, b.z) && close(a.w, b.w)
}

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

#[test]
fn vec3_cross_and_reflect() {
    assert_eq!(Vec3::X.cross(Vec3::Y), Vec3::Z);
    assert_eq!(Vec3::Y.cross(Vec3::Z), Vec3::X);
    let incident = Vec3::new(1.0, -1.0, 0.0);
    let reflected = incident.reflect(Vec3::Y);
    assert!(close(reflected.x, 1.0) && close(reflected.y, 1.0), "{reflected:?}");
    assert!(close(Vec3::new(2.0, 0.0, 0.0).normalize().length(), 1.0));
}

#[test]
fn vec4_perspective_divide() {
    let divided = Vec4::new(2.0, 4.0, 6.0, 2.0).perspective_divide();
    assert_eq!(divided, Vec3::new(1.0, 2.0, 3.0));
    let untouched = Vec4::new(2.0, 4.0, 6.0, 0.0).perspective_divide();
    assert_eq!(untouched, Vec3::new(2.0, 4.0, 6.0));
    assert_eq!(Vec4::new(1.0, 2.0, 3.0, 4.0).xyz(), Vec3::new(1.0, 2.0, 3.0));
    assert_eq!(Vec4::new(1.0, 2.0, 3.0, 4.0).xy(), Vec2::new(1.0, 2.0));
}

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

#[test]
fn perspective_maps_near_to_far() {
    let projection = Mat4::perspective(60.0f32.to_radians(), 1.5, 0.1, 100.0);
    let near = projection.mul_vec4(Vec4::new(0.0, 0.0, -0.1, 1.0));
    let far = projection.mul_vec4(Vec4::new(0.0, 0.0, -100.0, 1.0));
    assert!(close(near.perspective_divide().z, -1.0), "{near:?}");
    assert!(close(far.perspective_divide().z, 1.0), "{far:?}");
}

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
