//! Photon software rasterizer.
//!
//! The pipeline takes clip-space triangles, clips them against the six frustum
//! planes, maps them to a viewport and fills them with a fixed-point (24.8)
//! coverage test using the top-left fill rule. Varyings are interpolated with
//! perspective correction. Depth, stencil, blending and color write masks are
//! applied per fragment.
//!
//! [`reference`] contains a deliberately separate scan-converter used as a test
//! oracle. It works in `f64` and shares no code with the real rasterizer.

pub mod clip;
pub mod framebuffer;
pub mod raster;
pub mod reference;

pub use clip::{clip_triangle, ClipTriangle, ScreenVertex};
pub use framebuffer::{Framebuffer, Rect};
pub use raster::{rasterize_screen_triangle, rasterize_screen_triangle_with_provenance, DrawStats};
pub use reference::{reference_coverage, reference_triangles, reference_triangles_into};

use std::fmt;

use photon_math::Vec4;

/// Number of vec4 varying slots carried by a vertex or fragment.
pub const VARYING_SLOTS: usize = 16;
/// Fixed-point subpixel precision: 8 fractional bits.
pub const SUBPIXEL_BITS: u32 = 8;
/// One pixel in fixed-point units.
pub const SUBPIXEL_ONE: i64 = 1 << SUBPIXEL_BITS;
/// Maximum framebuffer width or height.
pub const MAX_DIMENSION: u32 = 4096;
/// Maximum number of pixels in a framebuffer.
pub const MAX_PIXELS: usize = 16 * 1024 * 1024;

/// The draw and triangle that last shaded a pixel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PixelRecord {
    /// Draw index within the scene command stream.
    pub draw: u32,
    /// Triangle index within the draw.
    pub triangle: u32,
}

/// A typed rasterizer error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RasterError {
    /// The framebuffer size is invalid or too large.
    BadDimensions,
    /// An index references a vertex that does not exist.
    BadIndex(u32),
    /// The viewport is empty or outside the framebuffer.
    BadViewport,
    /// The scissor rectangle is invalid.
    BadScissor,
}

impl fmt::Display for RasterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RasterError::BadDimensions => f.write_str("invalid framebuffer dimensions"),
            RasterError::BadIndex(index) => write!(f, "vertex index {index} is out of range"),
            RasterError::BadViewport => f.write_str("invalid viewport"),
            RasterError::BadScissor => f.write_str("invalid scissor rectangle"),
        }
    }
}

impl std::error::Error for RasterError {}

/// A vertex leaving the vertex stage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vertex {
    /// Clip-space position. `w` must be positive inside the frustum.
    pub clip: Vec4,
    /// Varying slots; slot 0 is unused by the rasterizer.
    pub varyings: [Vec4; VARYING_SLOTS],
}

impl Vertex {
    /// A vertex with clip position and zero varyings.
    pub fn new(clip: Vec4) -> Self {
        Self {
            clip,
            varyings: [Vec4::ZERO; VARYING_SLOTS],
        }
    }

    /// A vertex with a clip position and one varying in slot 1.
    pub fn with_varying(clip: Vec4, varying: Vec4) -> Self {
        let mut vertex = Self::new(clip);
        vertex.varyings[1] = varying;
        vertex
    }
}

/// A fragment presented to the fragment stage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fragment {
    /// Window-space x (pixel center).
    pub x: u32,
    /// Window-space y (pixel center).
    pub y: u32,
    /// `gl_FragCoord`: `(x + 0.5, y + 0.5, depth, 1 / w)`.
    pub coord: Vec4,
    /// Perspective-correct varying slots, indexed like [`Vertex::varyings`].
    pub varyings: [Vec4; VARYING_SLOTS],
    /// Whether the triangle was front-facing before culling.
    pub front_facing: bool,
}

/// A fragment stage implementation.
pub trait FragmentShader {
    /// Shade one fragment. Returning `None` discards it, including its depth
    /// and stencil writes.
    fn shade(&mut self, fragment: &Fragment) -> Option<Vec4>;
}

/// A rectangular window region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Viewport {
    /// Left edge in pixels.
    pub x: i32,
    /// Top edge in pixels.
    pub y: i32,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
}

impl Viewport {
    /// The full framebuffer.
    pub fn full(width: u32, height: u32) -> Self {
        Self {
            x: 0,
            y: 0,
            width,
            height,
        }
    }
}

/// Which triangle winding is considered front-facing in NDC (y up).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrontFace {
    /// Counter-clockwise is front.
    Ccw,
    /// Clockwise is front.
    Cw,
}

/// Which triangle faces are discarded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CullMode {
    /// Draw both faces.
    None,
    /// Discard back faces.
    Back,
    /// Discard front faces.
    Front,
}

/// Depth comparison functions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompareFunc {
    /// Never passes.
    Never,
    /// Passes when the new value is lower.
    Less,
    /// Passes when the new value is lower or equal.
    Lequal,
    /// Passes when the values are equal.
    Equal,
    /// Passes when the values differ.
    NotEqual,
    /// Passes when the new value is greater or equal.
    Gequal,
    /// Passes when the new value is greater.
    Greater,
    /// Always passes.
    Always,
}

impl CompareFunc {
    fn test(self, new: f32, old: f32) -> bool {
        match self {
            CompareFunc::Never => false,
            CompareFunc::Less => new < old,
            CompareFunc::Lequal => new <= old,
            CompareFunc::Equal => new == old,
            CompareFunc::NotEqual => new != old,
            CompareFunc::Gequal => new >= old,
            CompareFunc::Greater => new > old,
            CompareFunc::Always => true,
        }
    }

    fn test_u8(self, new: u8, old: u8) -> bool {
        match self {
            CompareFunc::Never => false,
            CompareFunc::Less => new < old,
            CompareFunc::Lequal => new <= old,
            CompareFunc::Equal => new == old,
            CompareFunc::NotEqual => new != old,
            CompareFunc::Gequal => new >= old,
            CompareFunc::Greater => new > old,
            CompareFunc::Always => true,
        }
    }
}

/// Stencil operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StencilOp {
    /// Keep the current value.
    Keep,
    /// Write zero.
    Zero,
    /// Write the stencil reference value.
    Replace,
    /// Increment, wrapping 255 to 0.
    IncrementWrap,
    /// Decrement, wrapping 0 to 255.
    DecrementWrap,
    /// Increment, clamping at 255.
    IncrementClamp,
    /// Decrement, clamping at 0.
    DecrementClamp,
    /// Bitwise invert.
    Invert,
}

impl StencilOp {
    fn apply(self, value: u8, reference: u8) -> u8 {
        match self {
            StencilOp::Keep => value,
            StencilOp::Zero => 0,
            StencilOp::Replace => reference,
            StencilOp::IncrementWrap => value.wrapping_add(1),
            StencilOp::DecrementWrap => value.wrapping_sub(1),
            StencilOp::IncrementClamp => value.saturating_add(1),
            StencilOp::DecrementClamp => value.saturating_sub(1),
            StencilOp::Invert => !value,
        }
    }
}

/// Depth test configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthState {
    /// Whether the depth test runs.
    pub test: bool,
    /// Whether passing fragments write depth.
    pub write: bool,
    /// Comparison function.
    pub func: CompareFunc,
    /// Clear value for new framebuffers.
    pub clear: f32,
}

impl Default for DepthState {
    fn default() -> Self {
        Self {
            test: true,
            write: true,
            func: CompareFunc::Less,
            clear: 1.0,
        }
    }
}

/// Stencil test configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StencilState {
    /// Whether the stencil test runs.
    pub enabled: bool,
    /// Comparison function.
    pub func: CompareFunc,
    /// Reference value.
    pub reference: u8,
    /// Mask applied to both reference and stored values before comparing.
    pub read_mask: u8,
    /// Mask applied to writes.
    pub write_mask: u8,
    /// Operation when the stencil test fails.
    pub fail: StencilOp,
    /// Operation when stencil passes but depth fails.
    pub depth_fail: StencilOp,
    /// Operation when both tests pass.
    pub pass: StencilOp,
}

impl Default for StencilState {
    fn default() -> Self {
        Self {
            enabled: false,
            func: CompareFunc::Always,
            reference: 0,
            read_mask: 0xFF,
            write_mask: 0xFF,
            fail: StencilOp::Keep,
            depth_fail: StencilOp::Keep,
            pass: StencilOp::Keep,
        }
    }
}

/// Color blending modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlendMode {
    /// Overwrite the destination with the source color.
    None,
    /// Source-over alpha blending.
    Alpha,
    /// Add source and destination, clamped.
    Additive,
    /// Multiply source and destination.
    Multiply,
}

/// Fixed-function pipeline state for one draw.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PipelineState {
    /// Pixel viewport.
    pub viewport: Viewport,
    /// Optional scissor rectangle.
    pub scissor: Option<Rect>,
    /// Face culling.
    pub cull: CullMode,
    /// Front face winding.
    pub front_face: FrontFace,
    /// Depth test.
    pub depth: DepthState,
    /// Stencil test.
    pub stencil: StencilState,
    /// Blending.
    pub blend: BlendMode,
    /// Per-channel color writes.
    pub color_write: [bool; 4],
}

impl Default for PipelineState {
    fn default() -> Self {
        Self {
            viewport: Viewport {
                x: 0,
                y: 0,
                width: 0,
                height: 0,
            },
            scissor: None,
            cull: CullMode::None,
            front_face: FrontFace::Ccw,
            depth: DepthState::default(),
            stencil: StencilState::default(),
            blend: BlendMode::None,
            color_write: [true; 4],
        }
    }
}

impl PipelineState {
    /// State with a full-framebuffer viewport and conservative defaults.
    pub fn for_framebuffer(width: u32, height: u32) -> Self {
        Self {
            viewport: Viewport::full(width, height),
            ..Self::default()
        }
    }
}

/// Draw indexed triangles through the fixed-function pipeline.
pub fn draw<F: FragmentShader>(
    framebuffer: &mut Framebuffer,
    state: &PipelineState,
    vertices: &[Vertex],
    indices: &[u32],
    shader: &mut F,
) -> Result<DrawStats, RasterError> {
    validate_state(framebuffer, state)?;
    if indices.len() % 3 != 0 {
        return Err(RasterError::BadIndex(indices.len() as u32));
    }
    let mut stats = DrawStats::default();
    for (triangle_index, triangle) in indices.chunks_exact(3).enumerate() {
        for &index in triangle {
            if index as usize >= vertices.len() {
                return Err(RasterError::BadIndex(index));
            }
        }
        let tri = [
            vertices[triangle[0] as usize],
            vertices[triangle[1] as usize],
            vertices[triangle[2] as usize],
        ];
        submit_triangle(
            framebuffer,
            state,
            tri,
            shader,
            &mut stats,
            None,
            PixelRecord {
                draw: 0,
                triangle: triangle_index as u32,
            },
        );
    }
    Ok(stats)
}

/// Draw non-indexed triangles through the fixed-function pipeline.
pub fn draw_arrays<F: FragmentShader>(
    framebuffer: &mut Framebuffer,
    state: &PipelineState,
    vertices: &[Vertex],
    shader: &mut F,
) -> Result<DrawStats, RasterError> {
    draw_arrays_with_provenance(framebuffer, state, vertices, shader, None, 0)
}

/// Draw non-indexed triangles and record per-pixel provenance.
pub fn draw_arrays_with_provenance<F: FragmentShader>(
    framebuffer: &mut Framebuffer,
    state: &PipelineState,
    vertices: &[Vertex],
    shader: &mut F,
    mut provenance: Option<&mut [Option<PixelRecord>]>,
    draw: u32,
) -> Result<DrawStats, RasterError> {
    validate_state(framebuffer, state)?;
    if vertices.len() % 3 != 0 {
        return Err(RasterError::BadIndex(vertices.len() as u32));
    }
    let mut stats = DrawStats::default();
    for (triangle_index, triangle) in vertices.chunks_exact(3).enumerate() {
        submit_triangle(
            framebuffer,
            state,
            [triangle[0], triangle[1], triangle[2]],
            shader,
            &mut stats,
            provenance.as_deref_mut(),
            PixelRecord {
                draw,
                triangle: triangle_index as u32,
            },
        );
    }
    Ok(stats)
}

fn submit_triangle<F: FragmentShader>(
    framebuffer: &mut Framebuffer,
    state: &PipelineState,
    triangle: [Vertex; 3],
    shader: &mut F,
    stats: &mut DrawStats,
    mut provenance: Option<&mut [Option<PixelRecord>]>,
    record: PixelRecord,
) {
    let clipped = clip_triangle(triangle);
    if clipped.count == 0 {
        stats.triangles_clipped += 1;
        return;
    }
    stats.triangles_submitted += 1;
    // Fan-triangulate the clipped polygon.
    for i in 1..clipped.count.saturating_sub(1) {
        let screen = [
            ScreenVertex::from_clip(&clipped.vertices[0], state.viewport),
            ScreenVertex::from_clip(&clipped.vertices[i], state.viewport),
            ScreenVertex::from_clip(&clipped.vertices[i + 1], state.viewport),
        ];
        if screen.iter().any(|v| {
            v.inv_w <= 0.0 || !v.position.x.is_finite() || !v.position.y.is_finite()
        }) {
            continue;
        }
        let trace = provenance
            .as_deref_mut()
            .map(|records| (records, record));
        rasterize_screen_triangle_with_provenance(framebuffer, state, &screen, shader, stats, trace);
    }
}

fn validate_state(framebuffer: &Framebuffer, state: &PipelineState) -> Result<(), RasterError> {
    let viewport = state.viewport;
    if viewport.width == 0 || viewport.height == 0 {
        return Err(RasterError::BadViewport);
    }
    let x1 = viewport.x as i64 + viewport.width as i64;
    let y1 = viewport.y as i64 + viewport.height as i64;
    if viewport.x < 0
        || viewport.y < 0
        || x1 > framebuffer.width() as i64
        || y1 > framebuffer.height() as i64
    {
        return Err(RasterError::BadViewport);
    }
    if let Some(scissor) = state.scissor {
        let sx1 = scissor.x as i64 + scissor.width as i64;
        let sy1 = scissor.y as i64 + scissor.height as i64;
        if scissor.width == 0
            || scissor.height == 0
            || scissor.x < 0
            || scissor.y < 0
            || sx1 > framebuffer.width() as i64
            || sy1 > framebuffer.height() as i64
        {
            return Err(RasterError::BadScissor);
        }
    }
    if !state.depth.clear.is_finite() {
        return Err(RasterError::BadViewport);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Solid(Vec4);

    impl FragmentShader for Solid {
        fn shade(&mut self, _fragment: &Fragment) -> Option<Vec4> {
            Some(self.0)
        }
    }

    fn screen_tri(
        positions: [[f32; 2]; 3],
        varyings: [[f32; 4]; 3],
        width: u32,
        height: u32,
    ) -> ([ScreenVertex; 3], PipelineState) {
        let state = PipelineState::for_framebuffer(width, height);
        let mut vertices = [ScreenVertex::default(); 3];
        for i in 0..3 {
            vertices[i] = ScreenVertex {
                position: photon_math::Vec2::new(positions[i][0], positions[i][1]),
                inv_w: 1.0,
                depth: 0.5,
                varyings: std::array::from_fn(|slot| {
                    if slot == 1 {
                        Vec4::from_array(varyings[i])
                    } else {
                        Vec4::ZERO
                    }
                }),
            };
        }
        (vertices, state)
    }

    #[test]
    fn full_triangle_coverage() {
        let mut fb = Framebuffer::new(16, 16).unwrap();
        let (tri, state) = screen_tri(
            [[0.0, 0.0], [16.0, 0.0], [0.0, 16.0]],
            [[0.0; 4]; 3],
            16,
            16,
        );
        let mut stats = DrawStats::default();
        let mut shader = Solid(Vec4::new(1.0, 0.0, 0.0, 1.0));
        rasterize_screen_triangle(&mut fb, &state, &tri, &mut shader, &mut stats);
        // Pixels with x + y <= 14; the 16 diagonal samples belong to the
        // adjacent triangle under the top-left rule.
        assert_eq!(stats.fragments, 120);
        assert_eq!(fb.color_at(0, 0), Some([255, 0, 0, 255]));
        assert_eq!(fb.color_at(14, 0), Some([255, 0, 0, 255]));
        assert_eq!(fb.color_at(15, 0), Some([0, 0, 0, 0]));
        assert_eq!(fb.color_at(15, 15), Some([0, 0, 0, 0]));
    }

    #[test]
    fn shared_edge_is_covered_once() {
        let mut fb = Framebuffer::new(10, 10).unwrap();
        let mut shader = Solid(Vec4::new(1.0, 1.0, 1.0, 1.0));
        let state = PipelineState::for_framebuffer(10, 10);
        let a = ScreenVertex::from_clip(
            &Vertex::new(Vec4::new(-1.0, -1.0, 0.0, 1.0)),
            state.viewport,
        );
        let b = ScreenVertex::from_clip(
            &Vertex::new(Vec4::new(1.0, -1.0, 0.0, 1.0)),
            state.viewport,
        );
        let c = ScreenVertex::from_clip(
            &Vertex::new(Vec4::new(-1.0, 1.0, 0.0, 1.0)),
            state.viewport,
        );
        let d = ScreenVertex::from_clip(
            &Vertex::new(Vec4::new(1.0, 1.0, 0.0, 1.0)),
            state.viewport,
        );
        let mut stats = DrawStats::default();
        // ABC and BDC share the diagonal B-C; the second triangle must not
        // double-shade or leave the other half empty.
        rasterize_screen_triangle(&mut fb, &state, &[a, b, c], &mut shader, &mut stats);
        rasterize_screen_triangle(&mut fb, &state, &[b, d, c], &mut shader, &mut stats);
        assert_eq!(stats.fragments, 100);
        for y in 0..10 {
            for x in 0..10 {
                assert_eq!(fb.color_at(x, y), Some([255, 255, 255, 255]));
            }
        }
    }

    #[test]
    fn viewport_scissor_and_clear() {
        let mut fb = Framebuffer::new(8, 8).unwrap();
        fb.clear([0, 0, 0, 255], 1.0, 0);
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
            width: 2,
            height: 2,
        });
        let mut shader = Solid(Vec4::new(0.0, 1.0, 0.0, 1.0));
        let verts = [
            Vertex::new(Vec4::new(-1.0, -1.0, 0.0, 1.0)),
            Vertex::new(Vec4::new(1.0, -1.0, 0.0, 1.0)),
            Vertex::new(Vec4::new(-1.0, 1.0, 0.0, 1.0)),
        ];
        let indices = [0u32, 1, 2];
        draw(&mut fb, &state, &verts, &indices, &mut shader).unwrap();
        // The viewport is 2..6 and the scissor is 3..5. The triangle covers
        // the lower-left half: (3, 4) is inside, (4, 3) is outside.
        assert_eq!(fb.color_at(3, 4), Some([0, 255, 0, 255]));
        assert_eq!(fb.color_at(3, 3), Some([0, 0, 0, 255]));
        assert_eq!(fb.color_at(4, 3), Some([0, 0, 0, 255]));
        assert_eq!(fb.color_at(4, 4), Some([0, 0, 0, 255]));
        assert_eq!(fb.color_at(2, 2), Some([0, 0, 0, 255]));
    }

    #[test]
    fn rejected_state_is_typed() {
        let mut fb = Framebuffer::new(4, 4).unwrap();
        let mut shader = Solid(Vec4::ONE);
        let state = PipelineState::for_framebuffer(4, 4);
        let verts = [Vertex::new(Vec4::new(0.0, 0.0, 0.0, 1.0))];
        assert_eq!(
            draw(&mut fb, &state, &verts, &[0, 1, 2], &mut shader),
            Err(RasterError::BadIndex(1))
        );
        let mut state = PipelineState::for_framebuffer(4, 4);
        state.viewport.width = 8;
        assert_eq!(
            draw(&mut fb, &state, &verts, &[0, 0, 0], &mut shader),
            Err(RasterError::BadViewport)
        );
    }
}
