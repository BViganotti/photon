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

// @@TEST shared_diagonal_is_covered_exactly_once
#[test]
fn shared_diagonal_is_covered_exactly_once() {
    let mut fb = Framebuffer::new(8, 8).unwrap();
    let state = PipelineState::for_framebuffer(8, 8);
    let mut shader = Solid(Vec4::ONE);
    let mut stats = DrawStats::default();
    let a = screen(0.0, 0.0);
    let b = screen(8.0, 0.0);
    let c = screen(0.0, 8.0);
    let d = screen(8.0, 8.0);
    rasterize_screen_triangle(&mut fb, &state, &[a, b, c], &mut shader, &mut stats);
    rasterize_screen_triangle(&mut fb, &state, &[b, d, c], &mut shader, &mut stats);
    assert_eq!(stats.fragments, 64);
    for y in 0..8 {
        for x in 0..8 {
            assert_eq!(fb.color_at(x, y).map(|color| color[3]), Some(255), "{x},{y}");
        }
    }
}

// @@TEST depth_less_rejects_equal_and_farther_fragments
#[test]
fn depth_less_rejects_equal_and_farther_fragments() {
    let mut fb = Framebuffer::new(1, 1).unwrap();
    let mut state = PipelineState::for_framebuffer(1, 1);
    state.depth.test = true;
    state.depth.write = true;
    state.depth.func = CompareFunc::Less;
    draw(&mut fb, &state, Vec4::new(1.0, 0.0, 0.0, 1.0));
    let mut closer = [screen(-10.0, -10.0), screen(100.0, -10.0), screen(-10.0, 100.0)];
    for vertex in &mut closer {
        vertex.depth = 0.25;
    }
    let mut shader = Solid(Vec4::new(0.0, 1.0, 0.0, 1.0));
    let mut stats = DrawStats::default();
    rasterize_screen_triangle(&mut fb, &state, &closer, &mut shader, &mut stats);
    assert_eq!(fb.color_at(0, 0), Some([0, 255, 0, 255]));
    let mut farther = [screen(-10.0, -10.0), screen(100.0, -10.0), screen(-10.0, 100.0)];
    for vertex in &mut farther {
        vertex.depth = 0.75;
    }
    let mut blue = Solid(Vec4::new(0.0, 0.0, 1.0, 1.0));
    rasterize_screen_triangle(&mut fb, &state, &farther, &mut blue, &mut stats);
    assert_eq!(fb.color_at(0, 0), Some([0, 255, 0, 255]));
    assert_eq!(fb.depth_at(0, 0), Some(0.25));
}

// @@TEST stencil_replace_then_compare
#[test]
fn stencil_replace_then_compare() {
    let mut fb = Framebuffer::new(1, 1).unwrap();
    let mut state = PipelineState::for_framebuffer(1, 1);
    state.depth.test = false;
    state.stencil.enabled = true;
    state.stencil.func = CompareFunc::Always;
    state.stencil.reference = 2;
    state.stencil.pass = StencilOp::Replace;
    draw(&mut fb, &state, Vec4::new(0.2, 0.2, 0.2, 1.0));
    assert_eq!(fb.stencil_at(0, 0), Some(2));
    state.stencil.func = CompareFunc::Equal;
    state.stencil.pass = StencilOp::IncrementWrap;
    draw(&mut fb, &state, Vec4::new(0.8, 0.1, 0.1, 1.0));
    assert_eq!(fb.stencil_at(0, 0), Some(3));
    assert_eq!(fb.color_at(0, 0), Some([204, 26, 26, 255]));
    state.stencil.reference = 9;
    state.stencil.pass = StencilOp::Keep;
    draw(&mut fb, &state, Vec4::new(0.0, 1.0, 0.0, 1.0));
    assert_eq!(fb.color_at(0, 0), Some([204, 26, 26, 255]));
}

// @@TEST alpha_blend_is_source_over
#[test]
fn alpha_blend_is_source_over() {
    let mut fb = Framebuffer::new(1, 1).unwrap();
    fb.clear([0, 0, 255, 255], 1.0, 0);
    let mut state = PipelineState::for_framebuffer(1, 1);
    state.depth.test = false;
    state.blend = BlendMode::Alpha;
    draw(&mut fb, &state, Vec4::new(1.0, 0.0, 0.0, 0.5));
    assert_eq!(fb.color_at(0, 0), Some([128, 0, 128, 255]));
}

// @@TEST additive_and_multiply_blending
#[test]
fn additive_and_multiply_blending() {
    let mut fb = Framebuffer::new(1, 1).unwrap();
    fb.clear([64, 32, 0, 255], 1.0, 0);
    let mut state = PipelineState::for_framebuffer(1, 1);
    state.depth.test = false;
    state.blend = BlendMode::Additive;
    draw(&mut fb, &state, Vec4::new(32.0 / 255.0, 32.0 / 255.0, 0.0, 0.0));
    assert_eq!(fb.color_at(0, 0), Some([96, 64, 0, 255]));
    state.blend = BlendMode::Multiply;
    draw(&mut fb, &state, Vec4::new(0.5, 0.5, 1.0, 1.0));
    assert_eq!(fb.color_at(0, 0), Some([48, 32, 0, 255]));
}

// @@TEST color_write_masks_preserve_other_channels
#[test]
fn color_write_masks_preserve_other_channels() {
    let mut fb = Framebuffer::new(1, 1).unwrap();
    fb.clear([10, 20, 30, 255], 1.0, 0);
    let mut state = PipelineState::for_framebuffer(1, 1);
    state.depth.test = false;
    state.color_write = [true, false, false, true];
    draw(&mut fb, &state, Vec4::new(0.5, 0.5, 0.5, 0.5));
    assert_eq!(fb.color_at(0, 0), Some([128, 20, 30, 128]));
}

// @@TEST scissor_and_viewport_clip_the_fill
#[test]
fn scissor_and_viewport_clip_the_fill() {
    let mut fb = Framebuffer::new(8, 8).unwrap();
    let mut state = PipelineState::for_framebuffer(8, 8);
    state.viewport = Viewport {
        x: 2,
        y: 2,
        width: 4,
        height: 4,
    };
    state.scissor = Some(Rect {
        x: 3,
        y: 3,
        width: 1,
        height: 1,
    });
    state.depth.test = false;
    draw(&mut fb, &state, Vec4::ONE);
    for y in 0..8 {
        for x in 0..8 {
            let expected = if x == 3 && y == 3 { [255, 255, 255, 255] } else { [0, 0, 0, 0] };
            assert_eq!(fb.color_at(x, y), Some(expected), "{x},{y}");
        }
    }
}

// @@TEST culling_uses_the_screen_space_winding
#[test]
fn culling_uses_the_screen_space_winding() {
    let mut fb = Framebuffer::new(8, 8).unwrap();
    let mut state = PipelineState::for_framebuffer(8, 8);
    state.depth.test = false;
    state.front_face = FrontFace::Ccw;
    let triangle = [screen(0.0, 0.0), screen(8.0, 0.0), screen(0.0, 8.0)];
    let mut shader = Solid(Vec4::ONE);
    let mut stats = DrawStats::default();
    state.cull = CullMode::Back;
    rasterize_screen_triangle(&mut fb, &state, &triangle, &mut shader, &mut stats);
    assert_eq!(stats.fragments, 0, "positive screen area is back-facing for CCW");
    state.cull = CullMode::Front;
    rasterize_screen_triangle(&mut fb, &state, &triangle, &mut shader, &mut stats);
    assert_eq!(stats.fragments, 28);
}
