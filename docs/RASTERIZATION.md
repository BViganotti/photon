# Rasterization and the independent oracle

Photon's rasterizer turns homogeneous triangles into fragments with a fixed,
documented set of rules. A second implementation in `photon-raster::reference`
uses floating point and shares none of the scan-conversion code; it exists to
check coverage, interpolation and shading independently.

## From clip space to fragments

1. **Clip.** Each triangle is clipped against six half-spaces:
   `-w ≤ x ≤ w`, `-w ≤ y ≤ w`, `-w ≤ z ≤ w`. The result is a convex polygon of up
   to nine vertices (one original triangle plus one vertex per cut).
2. **Perspective divide.** For each clipped vertex:
   ```
   ndc  = clip.xyz / clip.w
   invW = 1 / clip.w
   ```
3. **Viewport.** Window coordinates use a top-left origin:
   ```
   x = viewport.x + (ndc.x * 0.5 + 0.5) * width
   y = viewport.y + (0.5 - ndc.y * 0.5) * height
   ```
4. **Depth.** Window depth is `ndc.z * 0.5 + 0.5`, so OpenGL's `[-1, 1]` maps to
   `[0, 1]`. The default depth function is `Less`.
5. **Fan triangulation.** A clipped polygon with `n` vertices becomes `n-2`
   triangles around its first vertex. Their winding and varying data are
   preserved.
6. **Snap.** Window positions are converted to 24.8 fixed point by rounding to
   the nearest 1/256 pixel. This happens before edge setup, so adjacent triangles
   that share an edge snap to exactly the same coordinates.
7. **Coverage.** Integer edge functions are evaluated at pixel centers
   `(x + 0.5, y + 0.5)`; the top-left rule decides edge ownership.
8. **Interpolate.** Depth and `1/w` are interpolated linearly in screen space.
   Varyings are interpolated as `varying / w`, then divided by interpolated
   `1/w` for perspective correctness.
9. **Fragment tests.** Stencil, depth, fragment shader, stencil pass op, depth
   write, blending and color mask.
10. **Framebuffer.** RGBA8 color, `f32` depth, `u8` stencil.

Degenerate triangles (area zero after snapping), `w ≤ 0`, non-finite positions,
non-finite depth and non-positive interpolated `1/w` are dropped rather than
producing undefined pixels.

## The top-left fill rule

After normalizing the triangle to a positive screen-space area:

- an edge is owned by the triangle when it is a **top** edge or a **left** edge;
- a horizontal top edge runs left-to-right;
- a non-horizontal left edge runs downward (in the y-down window space).

A sample exactly on a shared edge is therefore accepted by exactly one of the
two adjacent triangles. This is what makes a quad built from two triangles
watertight: the diagonal is covered once, not twice and not zero times.

Photon's normal form uses a y-down screen, so a counter-clockwise triangle in
NDC has a negative screen-space area. `FrontFace::Ccw` therefore tests
`area < 0`; culling is off by default and can reject back or front faces.

## Interpolation

For screen-space barycentrics `b0, b1, b2`:

```
inv_w    = b0 * inv_w0 + b1 * inv_w1 + b2 * inv_w2
depth    = b0 * depth0 + b1 * depth1 + b2 * depth2
varying  = (b0*v0*inv_w0 + b1*v1*inv_w1 + b2*v2*inv_w2) / inv_w
```

Depth is interpolated linearly in window space (`z/w` is already affine in
screen space). Varyings use the perspective-correct form. `gl_FragCoord` is
`(x+0.5, y+0.5, depth, inv_w)`.

## Fixed-function state

`PipelineState` contains:

| Field | Behavior |
|---|---|
| `viewport` | pixel rectangle; `0×0` is replaced with the full framebuffer by `Scene` |
| `scissor` | optional clip rectangle intersected with the viewport |
| `cull`, `front_face` | none/back/front using the area sign |
| `depth` | test, write, compare function, clear value |
| `stencil` | test, reference, masks, fail/depth-fail/pass ops |
| `blend` | none, source-over alpha, additive, multiply |
| `color_write` | per-channel RGBA write mask |

Compare functions: `Never`, `Less`, `Lequal`, `Equal`, `NotEqual`, `Gequal`,
`Greater`, `Always`. Stencil ops: `Keep`, `Zero`, `Replace`, `IncrementWrap`,
`DecrementWrap`, `IncrementClamp`, `DecrementClamp`, `Invert`.

Blend formulas (source `s`, destination `d`):

```
Alpha:    s.rgb * s.a + d.rgb * (1 - s.a),  s.a + d.a * (1 - s.a)
Additive: s + d
Multiply: s * d
```

Blending and color writes happen only after the fragment shader and all tests
pass. `discard` skips stencil-pass, depth-write, blending and color writes.

## Buffers and hashing

`Framebuffer` stores tightly packed RGBA8, f32 depth and u8 stencil buffers. It
rejects zero-sized, oversized (`>4096` per axis, `>16M` pixels) and malformed
requests with `RasterError`. `clear` resets all three. `color_hash` and
`depth_hash` are FNV-1a over the buffer bytes and are used by tests, games and
goldens.

## The independent oracle

`photon-raster::reference` is a separate scan-converter:

- it works in `f64`;
- it computes barycentrics from scratch instead of using the hardware edge
  functions;
- it snaps positions to the same 1/256 grid so image comparisons isolate
  shading/interpolation differences from subpixel conventions;
- it supports depth and culling, with the same strict `Less` rule as the
  hardware path;
- it calls a `ReferenceShader` callback per surviving fragment.

`reference_coverage` exposes the coverage mask directly. The test suite compares
it with the real rasterizer on **1,000 random triangles** and on a dedicated
watertightness case. The 50-scene corpus compares complete images.

`photon-scene::reference` combines the AST interpreter with this f64 rasterizer
to render a whole scene without the GPU executor or fixed-point path. It supports
depth, culling and the three blend modes. It explicitly rejects stencil,
scissoring, mismatched depth test/write and color masks rather than pretending
to model them.

## Why two implementations?

A pipeline that only compares against itself can be consistently wrong. The
oracle shares the parser and type checker (so both paths agree on language
semantics) but not code generation, execution, coverage or interpolation. This
catches:

- codegen bugs (wrong swizzle, missed write mask, bad matrix layout);
- executor bugs (slot confusion, branch handling, deterministic math drift);
- rasterizer bugs (edge rule, perspective divide, depth mapping);
- scene integration bugs (attribute/varying/uniform wiring).

The tests report pixels that differ by more than one LSB. The 50-scene corpus
currently passes with zero such pixels on the checked-in configuration; the
Studio displays the exact count for any user shader.

## Limits

| Limit | Value |
|---|---:|
| Maximum width/height | 4096 |
| Maximum pixels | 16,777,216 |
| Clip planes | 6 |
| Clipped polygon vertices | 9 |
| Subpixel bits | 8 (1/256) |
| Varying slots | 16 (8 user + reserved) |
| Fragment shader | bounded by executor limits |

The rasterizer itself does not allocate per triangle beyond fixed-size arrays;
the framebuffer is allocated once. Memory use is therefore predictable from the
framebuffer size and the command buffer.
