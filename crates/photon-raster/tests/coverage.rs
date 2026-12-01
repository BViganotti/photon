//! Public-API coverage for clipping, coverage, depth, stencil and blending.

use photon_math::{Vec2, Vec4};
use photon_raster::{
    clip_triangle, rasterize_screen_triangle, BlendMode, CompareFunc, CullMode, DrawStats,
    Fragment, FragmentShader, Framebuffer, FrontFace, PipelineState, Rect, ScreenVertex,
    StencilOp, Vertex, Viewport,
};

struct Solid(Vec4);

impl FragmentShader for Solid {
    fn shade(&mut self, _fragment: &Fragment) -> Option<Vec4> {
        Some(self.0)
    }
}

fn screen(x: f32, y: f32) -> ScreenVertex {
    ScreenVertex {
        position: Vec2::new(x, y),
        inv_w: 1.0,
        depth: 0.5,
        ..ScreenVertex::default()
    }
}

fn draw(fb: &mut Framebuffer, state: &PipelineState, color: Vec4) -> DrawStats {
    let triangle = [screen(-10.0, -10.0), screen(100.0, -10.0), screen(-10.0, 100.0)];
    let mut shader = Solid(color);
    let mut stats = DrawStats::default();
    rasterize_screen_triangle(fb, state, &triangle, &mut shader, &mut stats);
    stats
}

// @@TEST clip_keeps_inside_and_rejects_outside_triangles
#[test]
fn clip_keeps_inside_and_rejects_outside_triangles() {
    let inside = [
        Vertex::new(Vec4::new(-0.5, -0.5, 0.0, 1.0)),
        Vertex::new(Vec4::new(0.5, -0.5, 0.0, 1.0)),
        Vertex::new(Vec4::new(0.0, 0.5, 0.0, 1.0)),
    ];
    assert_eq!(clip_triangle(inside).count, 3);
    let outside = [
        Vertex::new(Vec4::new(2.0, 0.0, 0.0, 1.0)),
        Vertex::new(Vec4::new(3.0, 0.0, 0.0, 1.0)),
        Vertex::new(Vec4::new(2.5, 1.0, 0.0, 1.0)),
    ];
    assert_eq!(clip_triangle(outside).count, 0);
    let crossing = [
        Vertex::new(Vec4::new(-2.0, -1.0, 0.0, 1.0)),
        Vertex::new(Vec4::new(2.0, -1.0, 0.0, 1.0)),
        Vertex::new(Vec4::new(0.0, 1.0, 0.0, 1.0)),
    ];
    let clipped = clip_triangle(crossing);
    assert!(clipped.count >= 3, "{}", clipped.count);
}

