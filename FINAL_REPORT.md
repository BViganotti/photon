# Final report

**Project:** Photon — a software GPU, shader compiler, rasterizer, game and
browser workbench built from scratch in Rust.

**Version:** 0.1.0 · **Date:** 2026-12-01

**Repository:** https://github.com/BViganotti/photon (public)

**Status:** complete against the Definition of Done in `REQUIREMENTS.md`.

## What was built

Photon implements the whole path from source text to a displayed pixel:

- **Math:** vec2/3/4 and mat2/3/4, transforms, projections, inversion.
- **GPU:** a 45-opcode vec4 FP32 ISA with swizzles, masks, literals, branches,
  calls, texture instructions, a binary codec, an assembler/disassembler and a
  bounded deterministic executor.
- **Shaders:** a GLSL-like lexer, parser, type checker, vec4 code generator,
  linker and an independent AST interpreter with exact line/column diagnostics.
- **Images:** RGBA8 buffers, CRC32/Adler32, zlib encode/decode (stored, fixed and
  dynamic Huffman), PNG and TGA codecs.
- **Rasterization:** six-plane clipping, 24.8 fixed-point coverage, top-left
  rule, perspective-correct varyings, depth, stencil, three blend modes, color
  masks, viewport/scissor, culling and a separate f64 oracle.
- **Scene layer:** programs, uniform/texture binding, mipmapped textures,
  procedural meshes, camera, command buffer, per-draw trace, per-pixel
  provenance and a scene-level reference renderer.
- **Game:** Photon Run at 320×200 with a neon arena, ship, crystals, obstacles,
  particles, a 5×7 HUD font and deterministic frame hashes.
- **Studio:** loopback HTTP/JSON server with an embedded dark UI: shader lab,
  ISA listing, pixel inspector with the winning draw/triangle/program, reference
  comparison, draw trace, game controls and a self-test dashboard.
- **Tools:** fuzzing, benchmarks, golden generation/verification and a CLI.

## Definition of Done verification

| # | Requirement | Result | Evidence |
|---:|---|---|---|
| 1 | 100 shader programs vs independent evaluator | **Pass** | `crates/photon-shader/tests/corpus.rs` |
| 2 | 1,000 triangles vs reference coverage | **Pass** | `photon_raster::tests::matches_the_hardware_path_on_random_triangles` |
| 3 | 50 analytic scenes vs reference images | **Pass** | `crates/photon-scene/tests/analytic.rs`; 5 meshes × 5 materials × 2 cameras, including 10 blended scenes; zero pixels over 1 LSB |
| 4 | Deterministic game ≥320×200 from scripted input | **Pass** | `crates/photon-demo` tests: 320×200 frames, 1,800-tick state determinism, frame hashes |
| 5 | 1,000 malformed shaders/scenes fail cleanly | **Pass** | `photon-tools::fuzz`; 1000/1000 each, 0 accepted, 0 panics |
| 6 | Exact shader error line/column | **Pass** | `crates/photon-shader/tests/diagnostics.rs`, Studio API tests |
| 7 | Playwright edits shader, renders, inspects pixel | **Pass** | `tests/browser/studio.test.mjs`; latest run: `frame 9f162556b6c65e8d · game a69d7e3568e66080 · 5/5 checks` |
| 8 | Std-only, no GPU, browser product | **Pass** | path-only workspace dependencies, no WebGL/WebGPU, embedded UI, no CI |
| 9 | Release build warning-free | **Pass** | `cargo build --release --workspace` |
| 10 | Debug and release tests | **Pass** | 258 tests each, 0 failed |
| 11 | ISA roundtrip and malformed bytecode | **Pass** | `binary_roundtrip`, `rejects_*` |
| 12 | 100 decode/execute fuzz cases never panic | **Pass** | `crates/photon-gpu/tests/bytecode_fuzz.rs` |
| 13 | PNG/TGA roundtrip + malformed images | **Pass** | `photon-image` tests and coverage |
| 14 | Deterministic frame hashes repeat | **Pass** | game tests, goldens, recent renders |
| 15 | Inspector reports draw/triangle/shader | **Pass** | raster provenance → scene → `/api/inspect` `draw_call`; UI shows `mesh:cube #0 · tri 8/12 · studio` |
| 16 | Real benchmarks | **Pass** | `photon-tools bench` (table below) |
| 17 | Docs/CHANGELOG/LICENSE/LIMITATIONS/FINAL_REPORT | **Pass** | root files + `docs/` |
| 18 | 100+ commits, public repository | **Pass** | public `BViganotti/photon`, 100+ commits |
| 19 | No CI workflows | **Pass** | no `.github/workflows` |

## Test and tool output

```text
cargo test --workspace:         258 passed, 0 failed, 32 test binaries
cargo test --release --workspace: 258 passed, 0 failed
cargo build --release --workspace: finished with zero warnings
photon-tools fuzz:                 malformed shaders 1000/1000
                                   malformed scenes  1000/1000
                                   0 accepted, 0 panics
photon-tools goldens --check:      50/50 scenes verified
```

Test suites:

| Crate | Tests |
|---|---:|
| math | 14 |
| GPU | 40 |
| shader | 66 |
| image | 28 |
| raster | 35 |
| scene | 27 |
| demo | 16 |
| studio | 26 |
| tools | 6 |

The Playwright test edits the fragment shader to solid red, renders, clicks the
canvas, asserts `#ff0000ff`, enables the AST/f64 reference and asserts zero
differing pixels, runs the game, and requires all five Diagnostics checks to
pass.

## Benchmarks

One release run on the development machine (aarch64 macOS). Values vary with
hardware/load; the CLI measures the same loops on your machine.

| Benchmark | Result | Context |
|---|---:|---|
| Vertex shader | 4.82 M invocations/s | 24 instructions each, 115.7 M instr/s |
| Raster fill | 107.2 Mpix/s | 512×512, 1.22 ms/frame |
| Scene frame | 12.4 ms/frame | 320×240 sphere, 768 triangles, 80.6 fps |
| Photon Run frame | 57.6 ms/frame | 320×200, 11 draws, 117k fragments, 17.4 fps |
| PNG encode | 44.1 Mpix/s | 512×512 stored-deflate, ~1 MB/frame |
| Reference frame | 3.5 ms/frame | 48×36 AST + f64 oracle |

The game simulation is always 60 Hz; the render rate is intentionally reported
separately and never changes simulation results.

## Key engineering outcomes

- **Independent verification found real defects.** The f64 oracle exposed a
  depth-comparison mismatch (`<=` vs strict `Less`), and the image comparison
  surfaced a one-pixel vertex-snapping edge case rather than hiding it.
- **Provenance is recorded, not inferred.** The rasterizer writes the winning
  draw and triangle per pixel into a provenance buffer; the Studio inspector
  displays it with the program name.
- **The browser is not faking the render.** Every frame is a real framebuffer
  PNG; the UI copies bytes into a canvas with `drawImage`.
- **Failure is typed.** 2,000 malformed inputs, malformed bytecode and malformed
  images all return errors; no public path panics.
- **Determinism is documented, not overstated.** Same-binary runs are
  bit-identical. Color goldens match debug/release. Depth bits can differ by
  one ULP across profiles; the manifest records them but asserts color.

## Honest deviations and limits

- **Scope is larger than the 15–18k LOC plan.** The final workspace is about
  26.3k lines including 258 tests, the 1,300-line Studio UI, tools, comments and
  documentation. No generated or vendored code accounts for the difference; the
  extra size is mostly verification surface and the browser product.
- **The game renders below 60 fps.** At 320×200 it renders roughly 12–18 fps in
  release on the development machine while simulating 60 Hz. This is intrinsic
  to a scalar interpreter; the bench and limitations state it plainly.
- **The shader language is a careful subset,** not GLSL. No structs, arrays,
  preprocessor, dynamic indexing, billboard geometry or texture uploads.
- **The Studio is a single-user loopback session.** No TLS/auth or multi-user
  projects; the security model is "do not expose the port".
- **The scene-level oracle models depth, culling and blending but not stencil,
  scissor or color masks.** Those paths are covered by rasterizer unit tests.
- **No CI workflows,** by requirement. Verification is local and documented.
- **One-pixel edge differences are possible** between independent vertex shader
  paths in arbitrary Studio shaders. The Studio reports the exact count; the
  checked-in 50-scene corpus has zero pixels above one LSB.

## How to reproduce

```sh
git clone https://github.com/BViganotti/photon
cd photon
cargo build --release --workspace
cargo test --workspace
cargo test --release --workspace
cargo run --release -p photon-tools -- fuzz
cargo run --release -p photon-tools -- goldens --check
cargo run --release -p photon-tools -- bench
cargo run --release -p photon-studio
# open http://127.0.0.1:7417/

cd tests/browser && npm install && node studio.test.mjs
```

## Conclusion

Photon meets every Definition of Done item with runnable evidence: compiled
shaders match an independent interpreter, coverage matches an f64 oracle across
1,000 triangles, 50 scenes match image-wide, a game runs deterministically at
320×200, 2,000 malformed inputs fail cleanly, a browser Studio renders and
inspects real pixels, and the full test/benchmark/golden workflow is
reproducible from a public repository. The limitations above are the boundaries
of the implementation, not hidden caveats.
