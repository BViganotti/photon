//! A simple perspective camera.

use photon_math::{Mat4, Vec3};

/// A right-handed look-at camera with an OpenGL-style perspective projection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    /// Eye position.
    pub eye: Vec3,
    /// Look-at target.
    pub target: Vec3,
    /// Up direction.
    pub up: Vec3,
    /// Vertical field of view in radians.
    pub fov_y: f32,
    /// Near clip distance.
    pub near: f32,
    /// Far clip distance.
    pub far: f32,
}

impl Camera {
    /// A camera at `eye` looking at `target`.
    pub fn new(eye: Vec3, target: Vec3, fov_y: f32, near: f32, far: f32) -> Self {
        Self {
            eye,
            target,
            up: Vec3::new(0.0, 1.0, 0.0),
            fov_y,
            near,
            far,
        }
    }

    /// Override the up vector.
    pub fn with_up(mut self, up: Vec3) -> Self {
        self.up = up;
        self
    }

    /// View matrix.
    pub fn view(&self) -> Mat4 {
        Mat4::look_at(self.eye, self.target, self.up)
    }

    /// Projection matrix for an aspect ratio.
    pub fn projection(&self, aspect: f32) -> Mat4 {
        Mat4::perspective(self.fov_y, aspect.max(1e-4), self.near, self.far)
    }

    /// View-projection matrix.
    pub fn view_projection(&self, aspect: f32) -> Mat4 {
        self.projection(aspect) * self.view()
    }

    /// View-projection-model matrix.
    pub fn mvp(&self, model: Mat4, aspect: f32) -> Mat4 {
        self.view_projection(aspect) * model
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use photon_math::Vec4;

    #[test]
    fn target_projects_to_center() {
        let camera = Camera::new(
            Vec3::new(0.0, 0.0, 5.0),
            Vec3::ZERO,
            std::f32::consts::FRAC_PI_3,
            0.1,
            100.0,
        );
        let clip = camera.view_projection(1.5).mul_vec4(Vec4::new(0.0, 0.0, 0.0, 1.0));
        assert!(clip.w > 0.0);
        let ndc = clip.perspective_divide();
        assert!(ndc.x.abs() < 1e-5, "{ndc:?}");
        assert!(ndc.y.abs() < 1e-5, "{ndc:?}");
        assert!(ndc.z > -1.0 && ndc.z < 1.0, "{ndc:?}");
    }

    #[test]
    fn mvp_applies_model_first() {
        let camera = Camera::new(
            Vec3::new(0.0, 0.0, 5.0),
            Vec3::ZERO,
            std::f32::consts::FRAC_PI_3,
            0.1,
            100.0,
        );
        let model = Mat4::translation(Vec3::new(1.0, 0.0, 0.0));
        let direct = camera.view_projection(1.0) * model;
        assert_eq!(camera.mvp(model, 1.0), direct);
        let clip = camera.mvp(model, 1.0).mul_vec4(Vec4::new(0.0, 0.0, 0.0, 1.0));
        assert!(clip.x > 0.0);
    }
}
