# Changelog

All notable changes to Photon are recorded here. The project is built in
milestones; each entry corresponds to a working, tested slice.

## [0.1.0] — 2026-12-01

The first complete Photon release: a software GPU, shader compiler, rasterizer,
game, browser Studio and development tools.

### Workspace

- Nine std-only crates: `photon-math`, `photon-gpu`, `photon-shader`,
  `photon-image`, `photon-raster`, `photon-scene`, `photon-demo`,
  `photon-studio`, `photon-tools`.
- No external crates, no CI workflows, MIT license, Makefile and documentation.
- 258 test functions at release, plus Playwright, fuzzing, benchmarks and
  golden images.

### Math

- `Vec2/3/4`, `Mat2/3/4`, component-wise operations, dot/cross, normalize,
  length, reflect and clamp helpers.
- Translation/rotation/scale, TRS, look-at, perspective and orthographic
  projections, inversion, transposition, perspective divide.
- AABB and ray helpers with tests for degenerate cases.

### GPU

- 32 vec4 FP32 registers, per-source swizzle/negate/abs, 4-lane destination
  masks, 45 opcodes, 64-bit core words plus optional 32-bit literals.
- Arithmetic, comparisons, dot/cross, deterministic `sin/cos/exp2/log2/pow`,
  nearest/bilinear texture sampling, input/uniform/output slots, branches,
  `CALL`/`RET`, fragment `DISCARD` and `END`.
- Assembler and disassembler with labels, validation and typed diagnostics.
- Binary encode/decode with roundtrip tests and rejection of truncation, bad
  registers, empty masks, unknown opcodes and bad targets.
- Bounded execution with step and call-depth limits; 100 fresh malformed
  bytecode streams never panic.

### Shader language and compiler

- Lexer with precise spans; recursive-descent parser with 64-level nesting
  limit.
- Types: `void`, `bool`, `int`, `float`, `vec2/3/4`, `mat2/3/4`, `sampler2D`.
- Qualifiers `const`, `uniform`, `attribute`, `varying`; fixed attributes;
  zero-initialized locals; no recursion.
- Statements: declarations, blocks, `if/else`, `for`, `while`, `break`,
  `continue`, `return`, `discard`.
- Builtins: dot, cross, normalize, length, distance, reflect, min/max/abs/floor/
  fract/sign, sqrt/inversesqrt, pow/mod, sin/cos/tan, exp/log, step/smoothstep,
  clamp/mix, texture/textureLod.
- Type checker with constructors, swizzles, int→float promotion, output checks,
  uniform/varying/sampler limits and exact line/column errors.
- Vec4 codegen with matrix lowering, branch patching, user-function inlining and
  register allocation.
- Linker with varying matching and stage-tagged errors.
- Independent AST interpreter used as a differential oracle.
- 100-program GPU-vs-AST corpus with scalar/vector/matrix/control-flow/texture
  coverage.

### Images and textures

- RGBA8 image buffer with pixel access and hashing helpers.
- CRC32, Adler32, stored-block zlib encoder, full inflate decoder for stored,
  fixed and dynamic Huffman blocks.
- PNG decoder for 8-bit non-interlaced grayscale, GA, RGB, RGBA and indexed
  images with all filters; PNG encoder with stored deflate.
- TGA decoder/encoder for uncompressed and RLE true-color, grayscale and indexed
  images.
- Malformed/truncated chunk, signature, filter and palette tests.

### Rasterizer

- Six-plane homogeneous clipping, fan triangulation and viewport mapping.
- 24.8 fixed-point coverage, top-left fill rule, watertight shared edges.
- Perspective-correct varyings, screen-linear depth and `1/w`.
- Culling, viewport/scissor clamping, depth test/write with eight compare
  functions, stencil with eight ops, alpha/additive/multiply blending and
  per-channel color masks.
- Independent f64 scan-converter and coverage oracle.
- Exact coverage agreement on 1,000 random triangles.
- Drawn draw/triangle provenance for the Studio pixel inspector.
- Fixed the oracle to use the hardware's strict `Less` depth rule and added
  source-over/additive/multiply blending to the oracle.

### Scene and reference renderer

- Programs with default uniforms/textures, per-draw overrides and typed binding
  errors.
- Texture2D with generated mip chains, nearest/bilinear filtering and
  repeat/clamp/mirror wrapping.
- Procedural meshes: plane, cube, sphere, cone, torus; fixed attribute set and
  validation.
- Camera, command buffer (`Clear`, `Draw`), aggregate report, per-draw trace and
  per-pixel provenance.
- Reusable scene oracle: AST interpreter + f64 rasterizer, with image difference
  metrics.
- 50-scene showcase corpus: five meshes × five materials × two cameras, with
  depth, textures, discards and 10 alpha-blended scenes. Zero pixels differ by
  more than one LSB from the oracle.

### Photon Run

- Deterministic fixed-timestep runner at 320×200.
- Procedural neon arena, textured floor/walls, dart ship, octahedral crystals,
  rotating obstacles, particle bursts and an alpha-blended HUD.
- 5×7 ASCII bitmap font with a generated 85×42 atlas.
- Crystals, hull, score, invulnerability, speed growth, boost and collision
  rules.
- Scripted input, 1,800-tick determinism test, rendered-frame determinism and
  FNV-1a frame hashes capturing image and simulation state.

### Studio

- Loopback HTTP/1.1 server with bounded headers/body, thread-per-connection,
  blocking accepted sockets, loopback `Host` validation and shutdown support.
- Hand-written JSON parser/serializer with escapes, surrogate pairs, depth and
  input limits.
- Shader Lab: editors, mesh/camera/resolution controls, compile/render,
  ISA disassembly, linked layout, diagnostics, pixel inspector, reference
  comparison, draw trace and frame hashes.
- Photon Run tab: play/pause/step/reset, steering/boost buttons and keyboard,
  telemetry, per-draw table.
- Diagnostics tab: five in-process oracle checks with timing and details.
- Embedded HTML/CSS/JS with no external assets or runtime packages.
- Playwright test edits a shader, renders, inspects `#ff0000ff`, checks the
  reference image, runs the game and passes the self-test.

### Tools

- `photon-tools fuzz`: 1,000 malformed shaders and 1,000 malformed scenes per
  campaign; reports accepted cases and panics.
- `photon-tools bench`: real measurements for vertex execution, raster fill,
  scene frames, game frames, PNG encoding and the reference oracle.
- `photon-tools goldens`: writes/verifies 50 PNGs and a color/depth manifest.
- CLI help and `--cases`, `--json`, `--out`, `--check` options.

### Documentation

- Rewritten README with screenshots and accurate quick start.
- Architecture, ISA, shader language, rasterization, Studio/API, game,
  determinism and testing documents.
- LIMITATIONS and FINAL_REPORT with measured numbers and honest boundaries.
- This changelog.

### Fixed during development

- HTTP responses were truncated when sockets inherited nonblocking mode from the
  listener; accepted sockets are now forced to blocking mode.
- The f64 oracle passed fragments at equal depth while the GPU used strict
  `Less`; the oracle now matches.
- A one-pixel reference mismatch on the Studio cube was traced to independent
  vertex snapping, not a pipeline bug; it is counted and shown honestly.
- Golden depth hashes differ by one ULP across debug/release on one scene while
  the images are identical; color is asserted, depth is diagnostic.
- The HUD title/score overlap was fixed by enlarging the top panel.

### Known limitations

See [LIMITATIONS.md](LIMITATIONS.md). The main ones are software rendering
performance, the GLSL subset, a single render target, the loopback-only Studio
session and cross-build depth-bit caveats.
