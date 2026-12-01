//! An independent `f64` scan-converter used as a test oracle.
//!
//! This module shares the conventions of the real rasterizer (top-left rule,
//! perspective-correct varyings, OpenGL depth range) but not its code: it works
//! in floating point, scans each triangle's bounding box from scratch and
//! evaluates a caller-supplied shader in `f64`.
//!
//! Positions are snapped to the same 1/256 pixel grid before coverage so that
//! both paths agree on which samples a triangle owns; this lets image
//! comparisons isolate interpolation and shading differences from subpixel
//! coverage conventions.

use photon_math::Vec2;

use crate::BlendMode;

use crate::VARYING_SLOTS;

/// A vertex for the reference renderer, in window space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RefVertex {
    /// Window-space position.
    pub position: Vec2,
    /// Reciprocal clip-space w.
    pub inv_w: f64,
    /// Window-space depth in `[0, 1]`.
    pub depth: f64,
    /// Varying slots.
    pub varyings: [[f64; 4]; VARYING_SLOTS],
}

impl RefVertex {
    /// A vertex with zero varyings.
    pub fn new(position: Vec2, inv_w: f64, depth: f64) -> Self {
        Self {
            position,
            inv_w,
            depth,
            varyings: [[0.0; 4]; VARYING_SLOTS],
        }
    }
}

/// A fragment produced by the reference rasterizer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReferenceFragment {
    /// Pixel x.
    pub x: u32,
    /// Pixel y.
    pub y: u32,
    /// `gl_FragCoord` equivalent.
    pub coord: [f64; 4],
    /// Perspective-correct varyings.
    pub varyings: [[f64; 4]; VARYING_SLOTS],
    /// Whether the triangle is front-facing.
    pub front_facing: bool,
}

/// A reference fragment shader.
pub trait ReferenceShader {
    /// Return a linear RGBA color, or `None` to discard the fragment.
    fn shade(&mut self, fragment: &ReferenceFragment) -> Option<[f64; 4]>;
}

/// Reference pipeline switches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReferenceState {
    /// Test and write depth.
    pub depth: bool,
    /// Cull back faces using the winding in NDC (y up).
    pub cull_back: bool,
    /// Whether counter-clockwise is front.
    pub front_face_ccw: bool,
    /// Blend mode applied to shaded fragments.
    pub blend: BlendMode,
}

impl Default for ReferenceState {
    fn default() -> Self {
        Self {
            depth: true,
            cull_back: false,
            front_face_ccw: true,
            blend: BlendMode::None,
        }
    }
}

/// A reference render target.
#[derive(Clone, Debug)]
pub struct ReferenceTarget {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// RGBA8 colors.
    pub color: Vec<[u8; 4]>,
    /// Depth values.
    pub depth: Vec<f64>,
    /// Whether a sample was covered by any triangle.
    pub covered: Vec<bool>,
    /// Number of samples that passed the shader.
    pub passed: u64,
}

impl ReferenceTarget {
    /// A target cleared to transparent black and depth 1.
    pub fn new(width: u32, height: u32) -> Self {
        let pixels = width as usize * height as usize;
        Self {
            width,
            height,
            color: vec![[0, 0, 0, 0]; pixels],
            depth: vec![1.0; pixels],
            covered: vec![false; pixels],
            passed: 0,
        }
    }

    /// Read a color pixel.
    pub fn color_at(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        Some(self.color[y as usize * self.width as usize + x as usize])
    }

    /// Read depth.
    pub fn depth_at(&self, x: u32, y: u32) -> Option<f64> {
        if x >= self.width || y >= self.height {
            return None;
        }
        Some(self.depth[y as usize * self.width as usize + x as usize])
    }

    /// Raw RGBA bytes.
    pub fn rgba(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.color.len() * 4);
        for pixel in &self.color {
            out.extend_from_slice(pixel);
        }
        out
    }
}

fn snap(value: f64) -> f64 {
    (value * 256.0).round() / 256.0
}

fn edge(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
}

fn is_top_left(a: [f64; 2], b: [f64; 2]) -> bool {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    dy < 0.0 || (dy == 0.0 && dx > 0.0)
}

enum Coverage {
    Outside,
    Edge,
    Inside,
}

fn classify(edges: [f64; 3], top_left: [bool; 3]) -> Coverage {
    if edges.iter().any(|value| *value < 0.0) {
        return Coverage::Outside;
    }
    for (index, value) in edges.iter().enumerate() {
        if *value == 0.0 && !top_left[index] {
            return Coverage::Outside;
        }
    }
    if edges.iter().any(|value| *value == 0.0) {
        return Coverage::Edge;
    }
    Coverage::Inside
}

/// Compute the coverage mask of one triangle over a `width × height` grid.
///
/// Coordinates are exact; callers that want the 1/256 snapping convention of
/// the hardware path can snap before calling. Winding is normalized, so both
/// faces cover the same samples.
pub fn reference_coverage(triangle: [[f64; 2]; 3], width: u32, height: u32) -> Vec<bool> {
    let mut mask = vec![false; width as usize * height as usize];
    let mut tri = triangle;
    let area = edge(tri[0], tri[1], tri[2]);
    if area == 0.0 {
        return mask;
    }
    if area < 0.0 {
        tri.swap(1, 2);
    }
    let top_left = [
        is_top_left(tri[1], tri[2]),
        is_top_left(tri[2], tri[0]),
        is_top_left(tri[0], tri[1]),
    ];
    let min_x = tri.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
    let max_x = tri.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
    let min_y = tri.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
    let max_y = tri.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
    let x0 = (min_x - 0.5).floor().max(0.0) as i64;
    let x1 = ((max_x - 0.5).ceil() as i64).min(width as i64);
    let y0 = (min_y - 0.5).floor().max(0.0) as i64;
    let y1 = ((max_y - 0.5).ceil() as i64).min(height as i64);
    for y in y0..y1 {
        for x in x0..x1 {
            let p = [x as f64 + 0.5, y as f64 + 0.5];
            let edges = [
                edge(tri[1], tri[2], p),
                edge(tri[2], tri[0], p),
                edge(tri[0], tri[1], p),
            ];
            if !matches!(classify(edges, top_left), Coverage::Outside) {
                mask[y as usize * width as usize + x as usize] = true;
            }
        }
    }
    mask
}

/// Rasterize screen-space triangles and call a reference shader per sample.
pub fn reference_triangles<S: ReferenceShader>(
    width: u32,
    height: u32,
    triangles: &[[RefVertex; 3]],
    state: ReferenceState,
    shader: &mut S,
) -> ReferenceTarget {
    let mut target = ReferenceTarget::new(width, height);
    reference_triangles_into(&mut target, triangles, state, shader);
    target
}

/// Rasterize into an existing target, preserving color and depth from previous
/// draws. This is what a multi-draw scene oracle needs.
pub fn reference_triangles_into<S: ReferenceShader>(
    target: &mut ReferenceTarget,
    triangles: &[[RefVertex; 3]],
    state: ReferenceState,
    shader: &mut S,
) {
    let width = target.width;
    let height = target.height;
    for triangle in triangles {
        let mut tri = *triangle;
        for vertex in &mut tri {
            vertex.position.x = snap(vertex.position.x as f64) as f32;
            vertex.position.y = snap(vertex.position.y as f64) as f32;
        }
        let points = [
            [tri[0].position.x as f64, tri[0].position.y as f64],
            [tri[1].position.x as f64, tri[1].position.y as f64],
            [tri[2].position.x as f64, tri[2].position.y as f64],
        ];
        let mut area = edge(points[0], points[1], points[2]);
        if area == 0.0 || !area.is_finite() {
            continue;
        }
        let front_facing = if state.front_face_ccw {
            area < 0.0
        } else {
            area > 0.0
        };
        if state.cull_back && !front_facing {
            continue;
        }
        if area < 0.0 {
            tri.swap(1, 2);
            area = -area;
        }
        let points = [
            [tri[0].position.x as f64, tri[0].position.y as f64],
            [tri[1].position.x as f64, tri[1].position.y as f64],
            [tri[2].position.x as f64, tri[2].position.y as f64],
        ];
        let top_left = [
            is_top_left(points[1], points[2]),
            is_top_left(points[2], points[0]),
            is_top_left(points[0], points[1]),
        ];
        let min_x = points.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
        let max_x = points.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
        let min_y = points.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
        let max_y = points.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
        let x0 = (min_x - 0.5).floor().max(0.0) as i64;
        let x1 = ((max_x - 0.5).ceil() as i64).min(width as i64);
        let y0 = (min_y - 0.5).floor().max(0.0) as i64;
        let y1 = ((max_y - 0.5).ceil() as i64).min(height as i64);
        let mut over_w = [[[0.0f64; 4]; VARYING_SLOTS]; 3];
        for (i, vertex) in tri.iter().enumerate() {
            for slot in 0..VARYING_SLOTS {
                for lane in 0..4 {
                    over_w[i][slot][lane] = vertex.varyings[slot][lane] * vertex.inv_w;
                }
            }
        }
        for y in y0..y1 {
            for x in x0..x1 {
                let p = [x as f64 + 0.5, y as f64 + 0.5];
                let edges = [
                    edge(points[1], points[2], p),
                    edge(points[2], points[0], p),
                    edge(points[0], points[1], p),
                ];
                if matches!(classify(edges, top_left), Coverage::Outside) {
                    continue;
                }
                let b = [edges[0] / area, edges[1] / area, edges[2] / area];
                let inv_w = b[0] * tri[0].inv_w + b[1] * tri[1].inv_w + b[2] * tri[2].inv_w;
                if !(inv_w > 0.0) || !inv_w.is_finite() {
                    continue;
                }
                let depth = b[0] * tri[0].depth + b[1] * tri[1].depth + b[2] * tri[2].depth;
                if !depth.is_finite() {
                    continue;
                }
                let index = y as usize * width as usize + x as usize;
                // Match the hardware path's default `Less` compare: equal depths fail.
                if state.depth && depth >= target.depth[index] {
                    continue;
                }
                let mut varyings = [[0.0f64; 4]; VARYING_SLOTS];
                for slot in 0..VARYING_SLOTS {
                    for lane in 0..4 {
                        varyings[slot][lane] = (over_w[0][slot][lane] * b[0]
                            + over_w[1][slot][lane] * b[1]
                            + over_w[2][slot][lane] * b[2])
                            / inv_w;
                    }
                }
                let fragment = ReferenceFragment {
                    x: x as u32,
                    y: y as u32,
                    coord: [x as f64 + 0.5, y as f64 + 0.5, depth, inv_w],
                    varyings,
                    front_facing,
                };
                let color = match shader.shade(&fragment) {
                    Some(color) => color,
                    None => continue,
                };
                target.covered[index] = true;
                if state.depth {
                    target.depth[index] = depth;
                }
                let destination = target.color[index];
                let blended = match state.blend {
                    BlendMode::None => color,
                    BlendMode::Alpha => {
                        let d = destination.map(|value| value as f64 / 255.0);
                        [
                            color[0] * color[3] + d[0] * (1.0 - color[3]),
                            color[1] * color[3] + d[1] * (1.0 - color[3]),
                            color[2] * color[3] + d[2] * (1.0 - color[3]),
                            color[3] + d[3] * (1.0 - color[3]),
                        ]
                    }
                    BlendMode::Additive => {
                        let d = destination.map(|value| value as f64 / 255.0);
                        [
                            color[0] + d[0],
                            color[1] + d[1],
                            color[2] + d[2],
                            color[3] + d[3],
                        ]
                    }
                    BlendMode::Multiply => {
                        let d = destination.map(|value| value as f64 / 255.0);
                        [
                            color[0] * d[0],
                            color[1] * d[1],
                            color[2] * d[2],
                            color[3] * d[3],
                        ]
                    }
                };
                target.color[index] = [
                    quantize(blended[0]),
                    quantize(blended[1]),
                    quantize(blended[2]),
                    quantize(blended[3]),
                ];
                target.passed += 1;
            }
        }
    }
}

fn quantize(value: f64) -> u8 {
    if value.is_nan() {
        0
    } else {
        (value.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct White;

    impl ReferenceShader for White {
        fn shade(&mut self, _fragment: &ReferenceFragment) -> Option<[f64; 4]> {
            Some([1.0, 1.0, 1.0, 1.0])
        }
    }

    #[test]
    fn coverage_of_a_half_plane() {
        let mask = reference_coverage(
            [[0.0, 0.0], [8.0, 0.0], [0.0, 8.0]],
            8,
            8,
        );
        let count = mask.iter().filter(|&&covered| covered).count();
        // Pixels strictly below the diagonal; the 8 diagonal samples belong to
        // the other triangle under the top-left rule.
        assert_eq!(count, 28);
        assert!(mask[0]);
        assert!(mask[6 * 8]);
        assert!(!mask[7 * 8]);
        assert!(!mask[7 * 8 + 7]);
    }

    #[test]
    fn matches_the_hardware_path_on_random_triangles() {
        use crate::clip::ScreenVertex;
        use crate::raster::{rasterize_screen_triangle, DrawStats};
        use crate::{Fragment, FragmentShader, Framebuffer, PipelineState, VARYING_SLOTS};
        use photon_math::Vec2;

        struct MaskShader;
        impl FragmentShader for MaskShader {
            fn shade(&mut self, _fragment: &Fragment) -> Option<photon_math::Vec4> {
                Some(photon_math::Vec4::ONE)
            }
        }

        let width = 48u32;
        let height = 40u32;
        let mut state = PipelineState::for_framebuffer(width, height);
        state.depth.test = false;
        state.cull = crate::CullMode::None;
        let mut seed = 0x1234_5678u32;
        let mut rng = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed
        };
        let mut shader = MaskShader;
        for case in 0..1000 {
            let mut points = [[0.0f64; 2]; 3];
            for point in &mut points {
                point[0] = (rng() % (width * 4 + 1)) as f64 / 4.0 - 2.0;
                point[1] = (rng() % (height * 4 + 1)) as f64 / 4.0 - 2.0;
            }
            let mut screen = [ScreenVertex::default(); 3];
            for i in 0..3 {
                screen[i].position = Vec2::new(points[i][0] as f32, points[i][1] as f32);
                screen[i].inv_w = 1.0;
                screen[i].depth = 0.5;
                screen[i].varyings = [photon_math::Vec4::ZERO; VARYING_SLOTS];
            }
            let mut fb = Framebuffer::new(width, height).unwrap();
            let mut stats = DrawStats::default();
            rasterize_screen_triangle(&mut fb, &state, &screen, &mut shader, &mut stats);
            let reference = reference_coverage(points, width, height);
            for y in 0..height {
                for x in 0..width {
                    let index = (y * width + x) as usize;
                    let covered = fb.color_at(x, y).unwrap()[3] != 0;
                    assert_eq!(
                        covered, reference[index],
                        "case {case} pixel ({x},{y}) triangle {points:?}"
                    );
                }
            }
            assert_eq!(
                stats.fragments,
                reference.iter().filter(|&&covered| covered).count() as u64,
                "case {case} fragment count"
            );
        }
    }

    #[test]
    fn depth_and_discard() {
        let mut triangles = Vec::new();
        let mut far = [RefVertex::new(Vec2::new(-2.0, -2.0), 1.0, 0.9); 3];
        far[1].position = Vec2::new(6.0, -2.0);
        far[2].position = Vec2::new(-2.0, 6.0);
        let mut near = far;
        for vertex in &mut near {
            vertex.depth = 0.1;
        }
        triangles.push(far);
        triangles.push(near);
        struct RedOrDiscard;
        impl ReferenceShader for RedOrDiscard {
            fn shade(&mut self, fragment: &ReferenceFragment) -> Option<[f64; 4]> {
                if fragment.x == 1 && fragment.y == 1 {
                    None
                } else {
                    Some([1.0, 0.0, 0.0, 1.0])
                }
            }
        }
        let target = reference_triangles(4, 4, &triangles, ReferenceState::default(), &mut RedOrDiscard);
        assert_eq!(target.depth_at(0, 0), Some(0.1));
        assert_eq!(target.color_at(0, 0), Some([255, 0, 0, 255]));
        // Discarded fragments do not update color or depth.
        assert_eq!(target.color_at(1, 1), Some([0, 0, 0, 0]));
        assert_eq!(target.depth_at(1, 1), Some(1.0));
        let _ = White;
    }
}
