# Photon

**A software GPU, shader compiler, rasterizer and game — built from scratch in Rust, explored in the browser.**

Photon is a graphics processor implemented from first principles. It owns the
whole path from source text to lit pixels:

- a vec4 FP32 GPU instruction set with an assembler, binary codec and bounded
  deterministic executor;
- a GLSL-like shader language with a lexer, recursive-descent parser, type
  checker, code generator and stage linker;
- fixed-point triangle rasterization with clipping, a top-left fill rule,
  perspective-correct interpolation, depth, stencil and blending;
- RGBA8 textures with mip chains, nearest/bilinear filtering and wrap modes,
  fed by an original PNG and TGA codec;
- a command buffer, camera, mesh and render-pass layer;
- **Photon Run**, a deterministic low-poly game rendered entirely through the
  software pipeline;
- **Photon Studio**, a loopback browser workbench with a shader editor, ISA
  disassembly, pixel inspector, draw-call trace, reference comparison, game and
  self-test dashboard.

No GPU, no WebGL, no canvas-2D 3D rendering, no external crates, no CDN assets,
and no browser packages at runtime. The browser displays framebuffers produced
on the server by the Photon ISA. A development-only Playwright test drives the
UI.

Photon is the graphics sibling of [Silicon](https://github.com/BViganotti/silicon),
which builds a computer from scratch.

![Photon Studio shader lab](docs/screenshots/studio-lab.png)

## Quick start

```sh
cargo run --release -p photon-studio
```

Open **http://127.0.0.1:7417/**. Use `--port N` or `PHOTON_STUDIO_PORT` to
change the port. The server binds loopback only and serves original HTML, CSS
and JavaScript embedded in the binary.

## What the Studio can do

### Shader Lab

- Edit vertex and fragment shaders; compile and render with one action.
- See precise diagnostics (`stage line:column: message`) and the generated
  Photon ISA for both stages.
- Inspect uniform slots, samplers, attributes and linked varyings.
- Orbit a cube, sphere, torus, plane or cone at 160×120 to 480×320.
- Click any framebuffer pixel to read RGBA, hex, depth and stencil.
- Enable **Reference** to render the same scene with the independent AST
  interpreter plus the f64 scan-converter, and see the pixel difference.

![Reference comparison](docs/screenshots/studio-reference.png)

### Photon Run

A fixed-step 60 Hz runner with a neon arena, ship, crystals, obstacles,
particles and a 5×7 bitmap HUD. Every visible triangle is shaded by Photon.
Scripted input and FNV-1a frame hashes make runs reproducible.

![Photon Run](docs/screenshots/photon-run.png)

### Diagnostics

The in-process dashboard runs a subset of the real test suite: PNG roundtrip,
fixed-point coverage against the f64 oracle, a full scene against the AST
oracle, game-step determinism and deterministic transcendental math.

![Diagnostics](docs/screenshots/diagnostics.png)

## Guarantees

- **Standard library only.** Nine Rust crates, no dependencies.
- **Real pipeline.** The browser never shades the 3D scene; it receives PNGs and
  recorded draw statistics from the server.
- **Deterministic.** Single-threaded execution, fixed-point coverage, owned
  transcendental functions, fixed timestep and FNV-1a hashes.
- **Typed failure.** Malformed shaders, bytecode, images, meshes and scenes
  return errors; 1,000 malformed shaders and 1,000 malformed scenes are part of
  the test suite and must never panic.
- **Independent oracles.** 100 shader programs are compared with a separate AST
  interpreter; coverage is compared with an f64 rasterizer on 1,000 triangles;
  50 analytic scenes are compared image-wide against the oracle path.

## Workspace

| Crate | Responsibility |
|---|---|
| `photon-math` | `Vec2/3/4`, `Mat2/3/4`, transforms, projections, intersections |
| `photon-gpu` | ISA, assembly/disassembly, binary codec, executor, deterministic math |
| `photon-shader` | Lexer, parser, checker, codegen, linker, AST reference interpreter |
| `photon-image` | RGBA8 images, PNG, TGA, CRC32, zlib/deflate |
| `photon-raster` | Clipping, viewport, fixed-point rasterizer, depth/stencil/blend, f64 oracle |
| `photon-scene` | Programs, textures, meshes, camera, command buffer, GPU renderer, showcase corpus |
| `photon-demo` | Photon Run simulation, procedural assets, 5×7 font, frame hashes |
| `photon-studio` | Loopback HTTP/JSON server and embedded Studio UI |
| `photon-tools` | Fuzz campaigns, benchmarks, golden-image tooling, dev CLI |

## Commands

```sh
make test          # cargo test --workspace
make test-release  # cargo test --release --workspace
make studio        # launch the Studio in release mode
make bench         # measured shader, raster, scene, game, PNG and oracle benchmarks
make fuzz          # 1,000 malformed shaders + 1,000 malformed scenes
make goldens       # verify the 50 checked-in golden images
make e2e           # Playwright: edit shader, render, inspect pixel, run game
```

Direct tool usage:

```sh
cargo run --release -p photon-tools -- fuzz --cases 1000
cargo run --release -p photon-tools -- bench
cargo run --release -p photon-tools -- goldens --check
```

The checked-in golden manifest and PNGs live in `docs/goldens/`. Color hashes
are asserted; depth hashes are recorded for diagnostics because a one-ULP depth
difference is possible across debug and release builds even when the image is
identical.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [GPU instruction set](docs/ISA.md)
- [Shader language](docs/SHADER_LANGUAGE.md)
- [Rasterization and oracles](docs/RASTERIZATION.md)
- [Studio and API](docs/STUDIO.md)
- [Photon Run](docs/GAME.md)
- [Determinism](docs/DETERMINISM.md)
- [Testing](docs/TESTING.md)
- [Limitations](LIMITATIONS.md)
- [Final report](FINAL_REPORT.md)

## Requirements and scope

Photon builds and tests on stable Rust with no network access. It targets
macOS, Linux and Windows where the standard library is available. The Studio is
the product surface; the `photon-tools` CLI exists for fuzzing, benchmarks and
golden generation. See [LIMITATIONS.md](LIMITATIONS.md) for honest boundaries.

## License

MIT. See [LICENSE](LICENSE).
