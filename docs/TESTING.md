# Testing

Photon has 258 test functions in the workspace at the time of writing, plus the
Playwright acceptance test and the CLI fuzz/benchmark/golden tools. Tests are
ordinary Rust tests with no external test framework.

## Running

```sh
cargo test --workspace
cargo test --release --workspace
cargo build --release --workspace
cargo run --release -p photon-tools -- fuzz
cargo run --release -p photon-tools -- goldens --check
cd tests/browser && npm install && node studio.test.mjs
```

The debug demo tests render several real 320×200 frames and take roughly 15–20
seconds on a laptop. Use `--release` for faster rendering; the assertions are the
same.

## Suite map

| Suite | Tests | What it covers |
|---|---:|---|
| `photon-math` | 14 | vector/matrix products, inverses, projections, intersections, edge cases |
| `photon-gpu` | 40 | ISA roundtrip, validation, executor, control flow, math, 100 malformed bytecode streams |
| `photon-shader` | 66 | lexer/parser/checker/codegen/linker units, 100-program differential corpus, exact line/column diagnostics |
| `photon-image` | 28 | PNG filters/chunks, inflate, TGA, encoders, malformed files |
| `photon-raster` | 35 | clipping, coverage, top-left rule, perspective, depth, stencil, blend, f64 oracle, 1,000-triangle differential |
| `photon-scene` | 27 | programs, textures, meshes, camera, command buffer, renderer, provenance, 50-scene differential |
| `photon-demo` | 16 | font, assets, fixed step, collisions, 1,800-tick determinism, rendered frame hashes |
| `photon-studio` | 26 | JSON codec, HTTP parsing/serving, compile, render, inspect, game determinism, host check |
| `photon-tools` | 6 | 1,000 malformed shaders, 1,000 malformed scenes, golden manifest, golden corpus |

## Definition of Done mapping

| Requirement | Evidence |
|---|---|
| 100 shader programs vs independent evaluator | `crates/photon-shader/tests/corpus.rs` compiles 100 programs and compares GPU execution with `photon_shader::eval` |
| 1,000 triangles vs reference coverage | `photon_raster::tests::matches_the_hardware_path_on_random_triangles` compares exact covered samples with `reference_coverage` |
| 50 analytic scenes vs reference images | `photon_scene` corpus: 5 meshes × 5 materials × 2 cameras, including gradients, textures, depth and 10 alpha-blended scenes; compared with AST + f64 oracle |
| Deterministic game ≥320×200 | `photon-demo` renders at 320×200, checks two fresh runs frame-by-frame, 1,800 simulation ticks, collisions and HUD draws |
| 1,000 malformed shaders/scenes fail cleanly | `photon-tools` fuzz tests; every case is wrapped in `catch_unwind` and must return a typed error |
| Exact shader error line/column | `crates/photon-shader/tests/diagnostics.rs` asserts lexer, parser, checker and link positions |
| Playwright edits/renders/inspects | `tests/browser/studio.test.mjs` |
| Standard library only, no GPU | workspace has only path dependencies; `cargo tree` shows no third-party crates; no WebGL/WebGPU in the UI |
| Release build has no warnings | `cargo build --release --workspace` |
| Debug and release tests pass | `cargo test` and `cargo test --release` |
| ISA binary roundtrip / malformed bytecode | `isa::tests::binary_roundtrip`, `rejects_*`, `bytecode_fuzz.rs` |
| 100 decode/execute fuzz cases never panic | `crates/photon-gpu/tests/bytecode_fuzz.rs` decodes and (when valid) executes 100 mutated streams |
| PNG/TGA roundtrip and malformed images | `photon-image` tests for both codecs and zlib |
| Deterministic frame hashes | game state/frame hashes, goldens, repeat-render tests |
| Pixel inspector reports draw/triangle/shader | raster provenance → scene `RenderResult` → `/api/inspect` `draw_call`; asserted by the Studio API test |
| Real benchmarks | `photon-tools bench` measures real loops; no constants are printed |
| Docs/CHANGELOG/LICENSE/LIMITATIONS/FINAL_REPORT | repository root and `docs/` |
| 100+ commits, public push | see `FINAL_REPORT.md` and `git log` |
| No CI workflows | `.github/workflows` is absent by design |

## The 50-scene corpus

`photon_scene::showcase::scene(index)` builds 50 deterministic scenes:

- meshes: plane (as a wall), cube, sphere, torus, cone;
- materials: normal gradient with alpha blend, Lambert + rim, procedural
  checker, texture sampling, stipple discard;
- two camera/model variants.

Each scene is rendered twice (determinism), then through the GPU path and the
AST + f64 oracle. Every pixel must agree within one LSB; the test currently
counts zero pixels above that threshold. The same scenes generate the checked-in
goldens.

## Malformed-input campaign

`photon-tools fuzz` runs exactly 1,000 shader cases and 1,000 scene cases per
campaign:

Shader categories:

1. undefined identifiers, alternating stage;
2. invalid `@` token injected at varying positions;
3. truncation at varying lengths;
4. type, constructor, arity and swizzle errors;
5. structural corruption (missing/extra braces, duplicated `main`).

Scene categories:

1. mesh index out of range;
2. attribute array length mismatch;
3. index count not a multiple of three;
4. draw references a missing mesh;
5. draw references a missing program;
6. declared uniform never bound;
7. declared sampler never bound;
8. wrong uniform type in a draw override;
9. invalid framebuffer dimensions;
10. mesh with no positions but valid indices.

All 2,000 must return an error; successes and panics are reported separately and
fail the CLI. The checked-in tests run in well under a second in release and a
few seconds in debug.

## Goldens

`cargo run --release -p photon-tools -- goldens` writes:

- `docs/goldens/manifest.txt` — `index color_hash depth_hash width height`;
- `docs/goldens/scene-00.png` … `scene-49.png` — real framebuffer PNGs.

`goldens --check` re-renders every scene. Color, width and height must match; the
depth hash is recorded for diagnostics but not asserted across build profiles
because a one-ULP difference can occur with identical images.

## Playwright acceptance test

The test is dev-only (`tests/browser/package.json`). It starts the Studio if it
is not already reachable, uses headless Chromium, and asserts:

- the initial frame renders;
- editing the fragment shader to solid red changes the image;
- the center pixel inspector reports `#ff0000ff`;
- the ISA and trace are populated;
- the reference image matches exactly for the flat color;
- Photon Run produces a 16-digit hash and a non-empty canvas;
- the Diagnostics tab passes all checks.

## Benchmarks

One recorded run (`cargo run --release -p photon-tools -- bench`, aarch64 macOS
development machine). Numbers vary with hardware and load; the tool prints the
same measurements for your machine.

| Benchmark | Result | Context |
|---|---:|---|
| `vertex_shader` | 4.82 M invocations/s | 24 instructions each, 115.7 M instr/s |
| `raster_fill` | 107.2 Mpix/s | 512×512 fill, 1.22 ms/frame |
| `scene_frame` | 12.4 ms/frame | 320×240 sphere, 768 triangles, 30k fragments, 80.6 fps |
| `photon_run_frame` | 57.6 ms/frame | 320×200, 11 draws, 116k fragments, 17.4 fps |
| `png_encode` | 44.1 Mpix/s | 512×512 stored-deflate, ~1 MB/frame |
| `reference_frame` | 3.5 ms/frame | 48×36 AST + f64 oracle, 1.3k shaded fragments |

The game is simulation-deterministic at 60 Hz; its render rate on this software
pipeline is lower and depends on the machine. Rendering speed never changes the
simulation.

## Adding a test

- Keep deterministic tests independent of wall-clock time.
- For shader features, add to the differential corpus so both the GPU and AST
  paths are exercised.
- For rasterizer changes, compare against `reference_coverage` or
  `reference_triangles`.
- For scene/Studio changes, assert typed errors and JSON shape.
- Malformed input belongs in `photon-tools::fuzz` if it is part of the contract.
- Regenerate goldens only when the color output intentionally changes, and
  explain why in the commit/CHANGELOG.
