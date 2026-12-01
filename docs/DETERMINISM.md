# Determinism

Photon aims for reproducible frames, not "usually the same" frames. This
document separates what is bit-exact, what is tolerance-based, and where a
compiler or platform can legitimately change a bit.

## Sources of determinism

| Area | Mechanism |
|---|---|
| Simulation | fixed `1/60 s` step; no wall-clock time; no random seeding from entropy |
| RNG | xorshift32 seeded with a constant (`0x50484F54`) |
| Shader math | owned `sin/cos/exp2/log2/pow` in `photon-gpu::mathfn`; no libm in GPU shaders |
| Execution | one instruction at a time; bounded steps; deterministic input/uniform slots |
| Coverage | integer 24.8 fixed point; top-left rule; 1/256 position snapping |
| Interpolation | fixed order of multiply/add/divide; f32 varyings, f64 barycentric normalization in raster |
| Scene order | command buffer vector; draws execute in recorded order |
| Bindings | `BTreeMap`; no hash-map iteration order |
| Studio | one session mutex serializes frames |
| Hashing | FNV-1a over color bytes, depth bytes and state fields |
| Golden corpus | 50 fixed scenes, fixed camera/meshes/shaders |

There are no threads inside a draw, no atomics in the pipeline, no GPU driver,
no browser exposing different math, and no timing-dependent interpolation.

## Frame hashes

The game's `state_hash` folds:

```
frame, time, score, hull, game_over, distance, speed,
ship_x, ship_y, bank, invulnerability, crystals, hits,
entity count + each entity's kind/x/y/z/phase,
particle count + each particle's position/life
```

`frame_hash` mixes the framebuffer color hash, the depth hash (rotated) and the
state hash. The Studio and tests display/compare the 16-hex-digit result.

The golden manifest records a color hash and a depth hash per scene. Color is
asserted; depth is diagnostic only because debug and release builds can differ
by one ULP in an interpolated depth value while producing the identical image.
This was observed on one scene (a sphere at variant 1) during development:
PNG bytes were identical, one depth value differed in the last bit. Treating
that as a golden failure would have made the suite lie about images.

## What is bit-exact

- Two runs of the same binary with the same inputs produce identical color,
  depth and stencil bytes and identical game hashes.
- Two fresh `Game` instances stepped with the same input sequence produce the
  same state hash every tick (tested for 1,800 ticks).
- The 50-scene goldens have identical color hashes in debug and release builds on
  the development platform.
- The fixed-point rasterizer and the f64 oracle agree exactly on coverage for
  1,000 generated triangles (after the shared 1/256 snap).
- The 100-program shader corpus compares generated GPU output with the AST
  interpreter using the tolerance documented in `crates/photon-shader/tests/corpus.rs`.

## What is tolerance-based

The independent oracle is not bit-identical by construction:

- the GPU path executes generated vec4 instructions; the oracle walks the AST;
- the hardware rasterizer uses integer edges and f32 varyings; the oracle uses
  f64 barycentrics;
- `photon-gpu::mathfn` is an approximation, while the AST evaluator uses Rust's
  std math for transcendental builtins.

Tests therefore compare colors with a **one LSB** threshold per channel and
count pixels that exceed it. The 50-scene corpus allows up to 1% of pixels to
differ by more than one LSB but currently produces **zero** such pixels. The
Studio shows the exact number for arbitrary shaders and offers a reference PNG
for visual inspection.

## Cross-platform notes

- Rust f32 arithmetic is IEEE-754; no fast-math or reassociation is enabled.
- LLVM may still schedule operations differently across targets, and a fused
  multiply-add can change the last bit. Coverage snapping absorbs most of this;
  depth bits can still move by one ULP.
- `Mat4::perspective` uses the platform's `f32` tangent during camera setup. That
  is deterministic within a build and platform; it is not a claim of cross-ISA
  bit identity.
- The golden color manifest is the compatibility contract. If a future platform
  produces a different color hash, `photon-tools goldens --check` reports the
  scene number and both hashes instead of hiding it.

## Reproducing determinism checks

```sh
cargo test -p photon-demo scripted_runs_are_identical
cargo test -p photon-demo thirty_seconds_of_simulation_is_deterministic
cargo test -p photon-raster matches_the_hardware_path_on_random_triangles
cargo test -p photon-scene --test analytic
cargo run --release -p photon-tools -- goldens --check
```

The Playwright test checks that a flat-color shader renders the same red on the
GPU and reference paths, and that the game produces a stable 16-digit hash.

## Intentional non-determinism

Only presentation and diagnostics are allowed to vary:

- Studio uptime (`uptime_ms`) is wall-clock based.
- The Studio's render time in milliseconds and benchmark numbers depend on the
  machine and load.
- Browser animation frame scheduling changes how often a game tick is requested,
  not what a tick computes.
- Panic messages and OS-level TCP behavior are outside the model.

Nothing in the simulation, shader execution, rasterization or image encoding
uses wall-clock time.
