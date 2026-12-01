# Glossary

| Term | Meaning in Photon |
|---|---|
| **AST interpreter** | Execution of the type-checked shader tree without code generation; one of the two independent oracles |
| **attribute** | Fixed vertex input: position, normal, uv or color |
| **barycentric** | Weights of a point inside a triangle, used for interpolation |
| **clip space** | Homogeneous space before perspective divide; `z ∈ [-w, w]` |
| **coverage** | Whether a pixel sample is inside a triangle under the fill rule |
| **draw call** | One mesh + program + state + overrides, recorded in the command buffer |
| **f64 oracle** | The independent floating-point scan-converter in `photon-raster::reference` |
| **fixed point 24.8** | Positions with 8 fractional bits (1/256 pixel) used for coverage |
| **FNV-1a** | The hash used for framebuffers and game state |
| **fragment** | A covered sample that reaches the fragment shader and tests |
| **golden** | A checked-in PNG/hash pair for a showcase scene |
| **ISA** | Photon's vec4 instruction set architecture |
| **line/column** | 1-based source position attached to every diagnostic |
| **MVP** | Model-view-projection matrix |
| **pixel provenance** | The last draw and triangle that shaded a framebuffer pixel |
| **reference render** | AST interpreter + f64 rasterizer used to validate the GPU path |
| **render target** | The RGBA8 color, f32 depth and u8 stencil buffers |
| **scene** | Meshes, programs and a command buffer owned together |
| **shader stage** | Vertex or fragment program |
| **showcase** | The 50-scene analytic corpus in `photon-scene::showcase` |
| **swizzle** | Lane selection/reordering such as `.zyx` or `.xxxx` |
| **top-left rule** | The edge ownership convention that makes shared edges watertight |
| **uniform** | A stage-local vec4 slot bound by name; matrices span columns |
| **varying** | A value interpolated from vertex to fragment, linked by name/type |
| **watertight** | Adjacent triangles cover every shared-edge sample exactly once |
