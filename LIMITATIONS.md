# Limitations

Photon is complete against its Definition of Done, but it is deliberately not a
production GPU, a full GLSL implementation, or a high-performance renderer.
These are the honest boundaries.

## Performance

- Everything runs on one CPU thread in a Rust interpreter. There is no JIT,
  SIMD batch rasterizer, multithreading or GPU acceleration.
- At 320×200, Photon Run simulates at 60 Hz but renders around 12–18 fps on the
  development machine (about 58–85 ms/frame). The rasterizer can fill roughly
  110 Mpix/s in isolation; game frames spend most time in fragment shader
  interpretation.
- At 320×240 a single lit sphere renders around 81 fps in release.
- Debug builds are much slower. Use `--release` for the Studio, benchmarks and
  goldens.
- The PNG encoder emits stored deflate blocks, so files are larger than a
  compressed encoder would produce. Correctness and determinism were prioritized
  over compression ratio.

## Graphics features not implemented

- No anti-aliasing/MSAA, supersampling or post-processing.
- No shadow maps, ray tracing, global illumination, ambient occlusion or
  physically based materials.
- No HDR or floating-point render targets; one RGBA8 color target, f32 depth and
  u8 stencil.
- No multiple render targets, framebuffer objects, cube maps, 3D textures or
  texture arrays.
- No geometry/tessellation/compute shaders, instancing, indirect draws,
  occlusion queries or transform feedback.
- No sRGB conversion, dithering, gamma management or color spaces.
- No anisotropy; bilinear mip filtering only.
- No automatic mip selection from derivatives. `texture()` samples at LOD 0;
  `textureLod()` takes an explicit LOD.
- No stencil in the scene-level reference oracle (the rasterizer and its unit
  tests do implement stencil).
- No scissor/color-mask support in the scene-level reference oracle.

## Shader language subset

See [docs/SHADER_LANGUAGE.md](docs/SHADER_LANGUAGE.md) for the full list. The
important omissions:

- no structs, arrays, preprocessor, `#version`, `in`/`out`, layouts, uniform
  blocks or interface blocks;
- no `switch`, `do/while`, ternary `?:`, bitwise/shift operators or dynamic
  indexing;
- no sampler parameters, function overloading or recursion;
- integer values are stored as FP32; no integer division semantics;
- only the fixed attribute layout (`a_position`, `a_normal`, `a_uv`, `a_color`);
- `gl_FragColor` and `gl_Position` instead of user-defined stage outputs;
- locals are zero-initialized on purpose;
- no precision qualifiers.

Compiler limits are hard: 256 KiB source, 64 nesting levels, 32 functions, 8
parameters per function, 8 varyings, 16 samplers, 64 uniform vec4 slots and
65,536 instructions per invocation by default.

## Image formats

- Internal textures are RGBA8.
- PNG decoding supports non-interlaced 8-bit grayscale, grayscale+alpha, RGB,
  RGBA and indexed images with all five filters. 16-bit, interlaced and APNG
  files are rejected.
- TGA supports uncompressed and RLE true-color, grayscale and indexed images
  with the common origin/palette conventions. Unusual extensions are not
  implemented.
- No JPEG, WebP, KTX, DDS or compressed GPU formats.
- No texture upload UI or file loading in the Studio; meshes and textures are
  procedural or compiled into the program.

## Studio

- One process, one in-memory session, one editor state shared by all browser
  tabs. There is no project save/load or multi-user isolation.
- Loopback only, no TLS, no authentication, no CSRF tokens. The `Host` check
  blocks DNS rebinding, but the port must not be exposed publicly.
- The lab renders one mesh with one draw call. Custom meshes, scenes, multiple
  objects and per-draw state editing are available through the Rust API, not the
  UI.
- Uniforms are bound by a documented name heuristic. A shader that expects a
  specific uniform value must use one of those names or the Rust API.
- The browser canvas is a presentation surface. Clicking it inspects the last
  server frame; it does not rerender in the browser.
- No WebSocket streaming. Each game tick is an HTTP request.
- Lowercase HUD text is mapped to uppercase; the 5×7 font covers ASCII, not
  Unicode.

## Determinism boundaries

- Same binary, same inputs: bit-identical color/depth/stencil and game hashes.
- Debug versus release: color images and goldens match, but a one-ULP depth
  difference has been observed on one scene. Golden depth hashes are diagnostic,
  not asserted.
- Across CPU architectures/OSes: f32 arithmetic is IEEE, but compiler
  scheduling, FMA contraction and libm-based camera setup can change the last
  bit. The golden color manifest is the compatibility check.
- Studio uptime and benchmark timings are wall-clock and intentionally vary.
- Browser frame scheduling changes how often a game tick is requested, not the
  result of a tick.

## Scale and scope

- The workspace is roughly 26.3k lines including tests, the Studio UI, tools,
  docs comments and this documentation. The original plan estimated 15–18k; the
  extra size is mostly the differential corpora, malformed-input campaigns,
  JSON/HTTP implementation, provenance plumbing and the browser UI. No
  generated code, vendored crate or framework accounts for it.
- Meshes are small (hundreds of triangles), framebuffers are capped at 4096 per
  axis and 16M pixels, and scenes are in-memory.
- There is no CI workflow by requirement. Tests must be run locally (or by an
  external runner).
- The Playwright test needs a dev-only npm install and a Chromium download; the
  product itself has no runtime packages.

## Intentional non-goals

Photon does not aim to run existing GLSL, load glTF, replace a real GPU driver,
or be a general-purpose renderer. The value is the complete, inspectable,
testable path from shader text to pixels, with independent oracles and a browser
workbench.
