//! Fixed-point triangle scan conversion and per-fragment pipeline operations.

use photon_math::Vec4;

use crate::clip::ScreenVertex;
use crate::framebuffer::Framebuffer;
use crate::{
    BlendMode, CullMode, Fragment, FragmentShader, FrontFace, PipelineState, StencilOp,
    PixelRecord, StencilState, SUBPIXEL_ONE, VARYING_SLOTS,
};

/// Statistics accumulated over a draw or a set of draws.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DrawStats {
    /// Input triangles considered.
    pub triangles_submitted: u64,
    /// Triangles completely clipped away.
    pub triangles_clipped: u64,
    /// Screen-space triangles actually scan-converted (after clipping and
    /// fan triangulation, excluding culled and degenerate triangles).
    pub triangles_rasterized: u64,
    /// Pixel samples covered by a triangle.
    pub fragments: u64,
    /// Samples that passed stencil, depth and the fragment shader.
    pub fragments_passed: u64,
    /// Samples discarded by the fragment shader.
    pub fragments_discarded: u64,
}

impl std::ops::AddAssign for DrawStats {
    fn add_assign(&mut self, other: Self) {
        self.triangles_submitted += other.triangles_submitted;
        self.triangles_clipped += other.triangles_clipped;
        self.triangles_rasterized += other.triangles_rasterized;
        self.fragments += other.fragments;
        self.fragments_passed += other.fragments_passed;
        self.fragments_discarded += other.fragments_discarded;
    }
}

fn to_fixed(value: f32) -> i64 {
    let clamped = (value as f64).clamp(-1_000_000.0, 1_000_000.0);
    (clamped * SUBPIXEL_ONE as f64).round() as i64
}

fn edge(a: [i64; 2], b: [i64; 2], p: [i64; 2]) -> i64 {
    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
}

fn is_top_left(a: [i64; 2], b: [i64; 2]) -> bool {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    // With clockwise screen-space winding and y down, include top edges
    // (horizontal, running right) and left edges (running up). A shared edge
    // has opposite directions in its two triangles, so exactly one includes it.
    dy < 0 || (dy == 0 && dx > 0)
}

fn clamp01(value: f32) -> f32 {
    if value.is_nan() {
        0.0
    } else {
        value.clamp(0.0, 1.0)
    }
}

fn quantize(value: f32) -> u8 {
    (clamp01(value) * 255.0 + 0.5) as u8
}

fn blend_color(mode: BlendMode, src: Vec4, dst: [u8; 4]) -> [u8; 4] {
    let d = Vec4::new(
        dst[0] as f32 / 255.0,
        dst[1] as f32 / 255.0,
        dst[2] as f32 / 255.0,
        dst[3] as f32 / 255.0,
    );
    let s = Vec4::new(clamp01(src.x), clamp01(src.y), clamp01(src.z), clamp01(src.w));
    let out = match mode {
        BlendMode::None => s,
        BlendMode::Alpha => Vec4::new(
            s.x * s.w + d.x * (1.0 - s.w),
            s.y * s.w + d.y * (1.0 - s.w),
            s.z * s.w + d.z * (1.0 - s.w),
            s.w + d.w * (1.0 - s.w),
        ),
        BlendMode::Additive => Vec4::new(
            s.x + d.x,
            s.y + d.y,
            s.z + d.z,
            s.w + d.w,
        ),
        BlendMode::Multiply => Vec4::new(s.x * d.x, s.y * d.y, s.z * d.z, s.w * d.w),
    };
    [quantize(out.x), quantize(out.y), quantize(out.z), quantize(out.w)]
}

fn apply_stencil(state: &StencilState, value: u8, op: StencilOp) -> u8 {
    let new = op.apply(value, state.reference);
    (new & state.write_mask) | (value & !state.write_mask)
}

/// Scan-convert one triangle already in window space.
///
/// Positions are snapped to 1/256 pixel. Coverage uses integer edge functions
/// and the top-left rule, so adjacent triangles neither overlap nor leave gaps.
/// Varyings are perspective-correct; depth and `gl_FragCoord.w` are interpolated
/// linearly in screen space.
pub fn rasterize_screen_triangle<F: FragmentShader>(
    framebuffer: &mut Framebuffer,
    state: &PipelineState,
    triangle: &[ScreenVertex; 3],
    shader: &mut F,
    stats: &mut DrawStats,
) {
    rasterize_screen_triangle_with_provenance(framebuffer, state, triangle, shader, stats, None)
}

/// Scan-convert one triangle and record which draw/triangle shaded each pixel.
pub fn rasterize_screen_triangle_with_provenance<F: FragmentShader>(
    framebuffer: &mut Framebuffer,
    state: &PipelineState,
    triangle: &[ScreenVertex; 3],
    shader: &mut F,
    stats: &mut DrawStats,
    mut provenance: Option<(&mut [Option<PixelRecord>], PixelRecord)>,
) {
    let mut vertices = *triangle;
    let fixed: [[i64; 2]; 3] = std::array::from_fn(|i| {
        [to_fixed(vertices[i].position.x), to_fixed(vertices[i].position.y)]
    });
    let area = edge(fixed[0], fixed[1], fixed[2]);
    if area == 0 {
        return;
    }
    let front_facing = match state.front_face {
        FrontFace::Ccw => area < 0,
        FrontFace::Cw => area > 0,
    };
    match state.cull {
        CullMode::None => {}
        CullMode::Back if !front_facing => return,
        CullMode::Front if front_facing => return,
        _ => {}
    }

    // Normalize to positive area so all interior edge values are non-negative.
    if area < 0 {
        vertices.swap(1, 2);
    }
    let fixed: [[i64; 2]; 3] = std::array::from_fn(|i| {
        [to_fixed(vertices[i].position.x), to_fixed(vertices[i].position.y)]
    });
    let area = area.abs();
    if area == 0 {
        return;
    }
    stats.triangles_rasterized += 1;

    let viewport = state.viewport;
    let (mut x0, mut y0) = (i64::MAX, i64::MAX);
    let (mut x1, mut y1) = (i64::MIN, i64::MIN);
    for vertex in &vertices {
        x0 = x0.min(vertex.position.x.floor() as i64);
        y0 = y0.min(vertex.position.y.floor() as i64);
        x1 = x1.max(vertex.position.x.ceil() as i64);
        y1 = y1.max(vertex.position.y.ceil() as i64);
    }
    let mut bound_x0 = viewport.x as i64;
    let mut bound_y0 = viewport.y as i64;
    let mut bound_x1 = bound_x0 + viewport.width as i64;
    let mut bound_y1 = bound_y0 + viewport.height as i64;
    if let Some(scissor) = state.scissor {
        bound_x0 = bound_x0.max(scissor.x as i64);
        bound_y0 = bound_y0.max(scissor.y as i64);
        bound_x1 = bound_x1.min(scissor.x as i64 + scissor.width as i64);
        bound_y1 = bound_y1.min(scissor.y as i64 + scissor.height as i64);
    }
    bound_x0 = bound_x0.max(0);
    bound_y0 = bound_y0.max(0);
    bound_x1 = bound_x1.min(framebuffer.width() as i64);
    bound_y1 = bound_y1.min(framebuffer.height() as i64);
    if bound_x0 >= bound_x1 || bound_y0 >= bound_y1 {
        return;
    }
    let x_start = x0.max(bound_x0);
    let x_end = x1.min(bound_x1);
    let y_start = y0.max(bound_y0);
    let y_end = y1.min(bound_y1);
    if x_start >= x_end || y_start >= y_end {
        return;
    }

    let top_left = [
        is_top_left(fixed[1], fixed[2]),
        is_top_left(fixed[2], fixed[0]),
        is_top_left(fixed[0], fixed[1]),
    ];
    let inv_area = 1.0 / area as f64;
    let inv_w0 = vertices[0].inv_w;
    let inv_w1 = vertices[1].inv_w;
    let inv_w2 = vertices[2].inv_w;
    let depth0 = vertices[0].depth;
    let depth1 = vertices[1].depth;
    let depth2 = vertices[2].depth;
    let mut over_w = [[Vec4::ZERO; VARYING_SLOTS]; 3];
    for (i, vertex) in vertices.iter().enumerate() {
        for slot in 0..VARYING_SLOTS {
            over_w[i][slot] = vertex.varyings[slot] * vertex.inv_w;
        }
    }

    for y in y_start..y_end {
        let py = y * SUBPIXEL_ONE + SUBPIXEL_ONE / 2;
        for x in x_start..x_end {
            let px = x * SUBPIXEL_ONE + SUBPIXEL_ONE / 2;
            let p = [px, py];
            let e0 = edge(fixed[1], fixed[2], p);
            let e1 = edge(fixed[2], fixed[0], p);
            let e2 = edge(fixed[0], fixed[1], p);
            if e0 < 0 || e1 < 0 || e2 < 0 {
                continue;
            }
            if (e0 == 0 && !top_left[0])
                || (e1 == 0 && !top_left[1])
                || (e2 == 0 && !top_left[2])
            {
                continue;
            }
            stats.fragments += 1;

            let b0 = (e0 as f64 * inv_area) as f32;
            let b1 = (e1 as f64 * inv_area) as f32;
            let b2 = (e2 as f64 * inv_area) as f32;
            let inv_w = b0 * inv_w0 + b1 * inv_w1 + b2 * inv_w2;
            if !(inv_w > 0.0) || !inv_w.is_finite() {
                continue;
            }
            let depth = b0 * depth0 + b1 * depth1 + b2 * depth2;
            if !depth.is_finite() {
                continue;
            }
            let mut varyings = [Vec4::ZERO; VARYING_SLOTS];
            for slot in 0..VARYING_SLOTS {
                let weighted = over_w[0][slot] * b0 + over_w[1][slot] * b1 + over_w[2][slot] * b2;
                varyings[slot] = weighted / inv_w;
            }

            let pixel_x = x as u32;
            let pixel_y = y as u32;

            if state.stencil.enabled {
                let stored = *framebuffer.stencil_mut(pixel_x, pixel_y);
                let reference = state.stencil.reference & state.stencil.read_mask;
                let value = stored & state.stencil.read_mask;
                if !state.stencil.func.test_u8(reference, value) {
                    let next = apply_stencil(&state.stencil, stored, state.stencil.fail);
                    *framebuffer.stencil_mut(pixel_x, pixel_y) = next;
                    continue;
                }
            }

            if state.depth.test {
                let stored = *framebuffer.depth_mut(pixel_x, pixel_y);
                if !state.depth.func.test(depth, stored) {
                    if state.stencil.enabled {
                        let stored = *framebuffer.stencil_mut(pixel_x, pixel_y);
                        let next =
                            apply_stencil(&state.stencil, stored, state.stencil.depth_fail);
                        *framebuffer.stencil_mut(pixel_x, pixel_y) = next;
                    }
                    continue;
                }
            }

            let fragment = Fragment {
                x: pixel_x,
                y: pixel_y,
                coord: Vec4::new(pixel_x as f32 + 0.5, pixel_y as f32 + 0.5, depth, inv_w),
                varyings,
                front_facing,
            };
            let color = match shader.shade(&fragment) {
                Some(color) => color,
                None => {
                    stats.fragments_discarded += 1;
                    continue;
                }
            };

            if state.stencil.enabled {
                let stored = *framebuffer.stencil_mut(pixel_x, pixel_y);
                let next = apply_stencil(&state.stencil, stored, state.stencil.pass);
                *framebuffer.stencil_mut(pixel_x, pixel_y) = next;
            }
            if state.depth.test && state.depth.write {
                *framebuffer.depth_mut(pixel_x, pixel_y) = depth;
            }
            let destination = *framebuffer.color_mut(pixel_x, pixel_y);
            let blended = blend_color(state.blend, color, destination);
            let mut out = destination;
            for channel in 0..4 {
                if state.color_write[channel] {
                    out[channel] = blended[channel];
                }
            }
            *framebuffer.color_mut(pixel_x, pixel_y) = out;
            stats.fragments_passed += 1;
            if let Some((records, record)) = provenance.as_mut() {
                let index = pixel_y as usize * framebuffer.width() as usize + pixel_x as usize;
                if let Some(slot) = records.get_mut(index) {
                    *slot = Some(*record);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clip::{clip_triangle, ScreenVertex};
    use crate::{draw, DepthState, Fragment, FragmentShader, Vertex, Viewport};
    use photon_math::{Vec2, Vec4};

    struct Solid(Vec4);

    impl FragmentShader for Solid {
        fn shade(&mut self, _fragment: &Fragment) -> Option<Vec4> {
            Some(self.0)
        }
    }

    fn screen(position: Vec2, inv_w: f32, depth: f32, slot1: Vec4) -> ScreenVertex {
        let mut vertex = ScreenVertex {
            position,
            inv_w,
            depth,
            varyings: [Vec4::ZERO; VARYING_SLOTS],
        };
        vertex.varyings[1] = slot1;
        vertex
    }

    #[test]
    fn top_left_rule_covers_every_sample_once() {
        // Two triangles sharing the anti-diagonal of a 7x7 quad. Every pixel
        // must be covered exactly once.
        let mut fb = Framebuffer::new(7, 7).unwrap();
        let state = PipelineState::for_framebuffer(7, 7);
        let mut shader = Solid(Vec4::new(1.0, 1.0, 1.0, 1.0));
        let mut stats = DrawStats::default();
        let a = screen(Vec2::new(0.0, 0.0), 1.0, 0.5, Vec4::ZERO);
        let b = screen(Vec2::new(7.0, 0.0), 1.0, 0.5, Vec4::ZERO);
        let c = screen(Vec2::new(0.0, 7.0), 1.0, 0.5, Vec4::ZERO);
        let d = screen(Vec2::new(7.0, 7.0), 1.0, 0.5, Vec4::ZERO);
        rasterize_screen_triangle(&mut fb, &state, &[a, b, c], &mut shader, &mut stats);
        rasterize_screen_triangle(&mut fb, &state, &[b, d, c], &mut shader, &mut stats);
        assert_eq!(stats.fragments, 49);
        for y in 0..7 {
            for x in 0..7 {
                assert_eq!(fb.color_at(x, y), Some([255, 255, 255, 255]), "{x},{y}");
            }
        }
    }

    #[test]
    fn perspective_correct_varying() {
        // A screen-space triangle with w = 1 at two vertices and w = 3 at the
        // third. At the screen-space centroid, perspective-correct interpolation
        // of a varying equal to 1/w at each vertex must recover 1/mean(w), not
        // the arithmetic mean of the varying.
        let mut fb = Framebuffer::new(1, 1).unwrap();
        let mut state = PipelineState::for_framebuffer(1, 1);
        state.depth.test = false;
        let iw = [1.0f32, 1.0, 1.0 / 3.0];
        let positions = [
            Vec2::new(-1.0, -1.0),
            Vec2::new(3.0, -1.0),
            Vec2::new(-1.0, 3.0),
        ];
        let tri = std::array::from_fn(|i| {
            screen(positions[i], iw[i], 0.5, Vec4::splat(iw[i]))
        });
        struct ReadVarying(f32, bool);
        impl FragmentShader for ReadVarying {
            fn shade(&mut self, fragment: &Fragment) -> Option<Vec4> {
                self.0 = fragment.varyings[1].x;
                self.1 = true;
                Some(Vec4::ONE)
            }
        }
        let mut shader = ReadVarying(0.0, false);
        let mut stats = DrawStats::default();
        rasterize_screen_triangle(&mut fb, &state, &tri, &mut shader, &mut stats);
        assert!(shader.1);
        // The single pixel center (0.5, 0.5) has screen barycentrics
        // (0.25, 0.375, 0.375) for these vertices.
        let denom = 0.25 * 1.0 + 0.375 * 1.0 + 0.375 * (1.0 / 3.0);
        let expected =
            (0.25 * 1.0 + 0.375 * 1.0 + 0.375 * (1.0 / 3.0) * (1.0 / 3.0)) / denom;
        assert!(
            (shader.0 - expected).abs() < 2e-3,
            "got {} expected {expected}",
            shader.0
        );
        // The affine result would be 0.75, so this really checks the divide.
        assert!((shader.0 - (8.0 / 9.0)).abs() < 2e-3);
    }

    #[test]
    fn depth_test_and_writes() {
        let mut fb = Framebuffer::new(1, 1).unwrap();
        let state = PipelineState::for_framebuffer(1, 1);
        let tri = [
            screen(Vec2::new(-2.0, -2.0), 1.0, 0.75, Vec4::ZERO),
            screen(Vec2::new(4.0, -2.0), 1.0, 0.75, Vec4::ZERO),
            screen(Vec2::new(-2.0, 4.0), 1.0, 0.75, Vec4::ZERO),
        ];
        let mut back = Solid(Vec4::new(1.0, 0.0, 0.0, 1.0));
        let mut front = Solid(Vec4::new(0.0, 1.0, 0.0, 1.0));
        let mut stats = DrawStats::default();
        rasterize_screen_triangle(&mut fb, &state, &tri, &mut back, &mut stats);
        assert_eq!(fb.color_at(0, 0), Some([255, 0, 0, 255]));
        let mut near = tri;
        for vertex in &mut near {
            vertex.depth = 0.25;
        }
        rasterize_screen_triangle(&mut fb, &state, &near, &mut front, &mut stats);
        assert_eq!(fb.color_at(0, 0), Some([0, 255, 0, 255]));
        assert_eq!(fb.depth_at(0, 0), Some(0.25));
        // A farther triangle fails the Less test.
        rasterize_screen_triangle(&mut fb, &state, &near, &mut back, &mut stats);
        assert_eq!(fb.color_at(0, 0), Some([0, 255, 0, 255]));
        assert_eq!(stats.fragments_passed, 2);
    }

    #[test]
    fn blend_modes() {
        assert_eq!(
            blend_color(
                BlendMode::Alpha,
                Vec4::new(1.0, 0.0, 0.0, 0.5),
                [0, 0, 255, 255]
            ),
            [128, 0, 128, 255]
        );
        assert_eq!(
            blend_color(
                BlendMode::Additive,
                Vec4::new(0.5, 0.25, 0.0, 0.0),
                [64, 0, 0, 255]
            ),
            [192, 64, 0, 255]
        );
        assert_eq!(
            blend_color(BlendMode::Multiply, Vec4::splat(0.5), [128, 128, 128, 255]),
            [64, 64, 64, 128]
        );
    }

    #[test]
    fn stencil_and_discard() {
        let mut fb = Framebuffer::new(1, 1).unwrap();
        let mut state = PipelineState::for_framebuffer(1, 1);
        state.depth.test = false;
        state.stencil.enabled = true;
        let tri = [
            screen(Vec2::new(-2.0, -2.0), 1.0, 0.5, Vec4::ZERO),
            screen(Vec2::new(4.0, -2.0), 1.0, 0.5, Vec4::ZERO),
            screen(Vec2::new(-2.0, 4.0), 1.0, 0.5, Vec4::ZERO),
        ];
        struct Discard;
        impl FragmentShader for Discard {
            fn shade(&mut self, _fragment: &Fragment) -> Option<Vec4> {
                None
            }
        }
        let mut shader = Discard;
        let mut stats = DrawStats::default();
        rasterize_screen_triangle(&mut fb, &state, &tri, &mut shader, &mut stats);
        assert_eq!(fb.stencil_at(0, 0), Some(0));
        assert_eq!(stats.fragments_discarded, 1);
        state.stencil.pass = crate::StencilOp::Replace;
        state.stencil.reference = 1;
        let mut solid = Solid(Vec4::ONE);
        rasterize_screen_triangle(&mut fb, &state, &tri, &mut solid, &mut stats);
        assert_eq!(fb.stencil_at(0, 0), Some(1));
        assert_eq!(fb.color_at(0, 0), Some([255, 255, 255, 255]));
    }

    #[test]
    fn clip_then_draw_matches_direct() {
        // A triangle crossing the right clip plane must be clipped, not warped.
        let mut fb = Framebuffer::new(20, 20).unwrap();
        let mut state = PipelineState::for_framebuffer(20, 20);
        state.depth.test = false;
        let tri = [
            Vertex::new(Vec4::new(-0.5, -0.5, 0.0, 1.0)),
            Vertex::new(Vec4::new(3.0, -0.5, 0.0, 1.0)),
            Vertex::new(Vec4::new(-0.5, 0.5, 0.0, 1.0)),
        ];
        let clipped = clip_triangle(tri);
        assert_eq!(clipped.count, 4);
        let mut shader = Solid(Vec4::new(1.0, 1.0, 1.0, 1.0));
        let mut stats = DrawStats::default();
        let indices = [0u32, 1, 2];
        draw(
            &mut fb,
            &state,
            &[tri[0], tri[1], tri[2]],
            &indices,
            &mut shader,
        )
        .unwrap();
        let mut reference_fb = Framebuffer::new(20, 20).unwrap();
        let screen = clipped.vertices[..clipped.count]
            .iter()
            .map(|vertex| ScreenVertex::from_clip(vertex, state.viewport))
            .collect::<Vec<_>>();
        for i in 1..screen.len() - 1 {
            rasterize_screen_triangle(
                &mut reference_fb,
                &state,
                &[screen[0], screen[i], screen[i + 1]],
                &mut shader,
                &mut stats,
            );
        }
        assert_eq!(fb.color_hash(), reference_fb.color_hash());
    }

    #[test]
    fn subpixel_tie_is_watertight() {
        // A pixel center exactly on a shared vertical edge belongs to exactly
        // one of the two triangles.
        let mut fb = Framebuffer::new(4, 4).unwrap();
        let mut state = PipelineState::for_framebuffer(4, 4);
        state.depth.test = false;
                let left = [
            screen(Vec2::new(0.0, 0.0), 1.0, 0.5, Vec4::ZERO),
            screen(Vec2::new(4.0, 0.0), 1.0, 0.5, Vec4::ZERO),
            screen(Vec2::new(4.0, 4.0), 1.0, 0.5, Vec4::ZERO),
        ];
        let right = [
            screen(Vec2::new(0.0, 0.0), 1.0, 0.5, Vec4::ZERO),
            screen(Vec2::new(4.0, 4.0), 1.0, 0.5, Vec4::ZERO),
            screen(Vec2::new(0.0, 4.0), 1.0, 0.5, Vec4::ZERO),
        ];
        let mut shader = Solid(Vec4::ONE);
        let mut stats = DrawStats::default();
        rasterize_screen_triangle(&mut fb, &state, &left, &mut shader, &mut stats);
        rasterize_screen_triangle(&mut fb, &state, &right, &mut shader, &mut stats);
        assert_eq!(stats.fragments, 16);
        for x in 0..4 {
            for y in 0..4 {
                assert_eq!(fb.color_at(x, y), Some([255, 255, 255, 255]), "{x},{y}");
            }
        }
    }

    #[test]
    fn viewport_edge_clamping_is_safe() {
        let mut fb = Framebuffer::new(8, 8).unwrap();
        let mut state = PipelineState::for_framebuffer(8, 8);
        state.depth.test = false;
        state.viewport = Viewport {
            x: 1,
            y: 1,
            width: 4,
            height: 4,
        };
        let tri = [
            screen(Vec2::new(-1e6, -1e6), 1.0, 0.5, Vec4::ZERO),
            screen(Vec2::new(1e6, -1e6), 1.0, 0.5, Vec4::ZERO),
            screen(Vec2::new(0.0, 1e6), 1.0, 0.5, Vec4::ZERO),
        ];
        let mut shader = Solid(Vec4::ONE);
        let mut stats = DrawStats::default();
        rasterize_screen_triangle(&mut fb, &state, &tri, &mut shader, &mut stats);
        assert!(stats.fragments > 0);
        // The viewport is 1..5, so 0 and 5 are untouched and 4 is inside.
        assert_eq!(fb.color_at(0, 0), Some([0, 0, 0, 0]));
        assert_eq!(fb.color_at(5, 5), Some([0, 0, 0, 0]));
        assert_eq!(fb.color_at(4, 4), Some([255, 255, 255, 255]));
        assert_eq!(fb.color_at(2, 2), Some([255, 255, 255, 255]));
    }

    #[test]
    fn depth_clear_is_respected() {
        let mut fb = Framebuffer::new(1, 1).unwrap();
        fb.clear_depth_stencil(0.2, 7);
        let state = PipelineState::for_framebuffer(1, 1);
        let tri = [
            screen(Vec2::new(-2.0, -2.0), 1.0, 0.5, Vec4::ZERO),
            screen(Vec2::new(3.0, -2.0), 1.0, 0.5, Vec4::ZERO),
            screen(Vec2::new(-2.0, 3.0), 1.0, 0.5, Vec4::ZERO),
        ];
        let mut shader = Solid(Vec4::ONE);
        let mut stats = DrawStats::default();
        rasterize_screen_triangle(&mut fb, &state, &tri, &mut shader, &mut stats);
        assert_eq!(fb.color_at(0, 0), Some([0, 0, 0, 0]));
        assert_eq!(fb.depth_at(0, 0), Some(0.2));
        assert_eq!(fb.stencil_at(0, 0), Some(7));
    }

    #[test]
    fn depth_state_defaults() {
        let state = DepthState::default();
        assert!(state.test);
        assert!(state.write);
        assert_eq!(state.func, crate::CompareFunc::Less);
    }
}
