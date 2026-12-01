# Photon

Photon is a graphics processor built from the bottom up: a shader compiler, a
vector GPU instruction set, a fixed-point rasterizer, texture units with mip
chains and samplers, depth/stencil/blending, a command buffer, and an original
low-poly game — all rendered by software and explored in a local browser Studio.

Photon is the sibling of [Silicon](https://github.com/BViganotti/silicon):
Silicon builds the computer, Photon builds the graphics processor.

There is no GPU, no WebGL, no external crate, no CDN asset, no network access
beyond `127.0.0.1`, and no screenshot pretending to be a pipeline. Every pixel
is produced by the Photon shader ISA executing on the CPU.

## Quick start

```sh
cargo run --release -p photon-studio
```

The launcher binds an ephemeral loopback port, opens the Studio in your browser,
and serves original HTML/CSS/JS embedded in the binary. The Studio includes:

- a GLSL-like vertex/fragment shader editor with live compile, diagnostics and
  ISA disassembly;
- a 3D scene viewer rendering through the Photon GPU;
- a click-to-inspect pixel debugger backed by real per-fragment pipeline history;
- a draw-call trace with vertex/raster/shading timing breakdowns;
- a reference-image comparison panel (GPU vs independent AST/f64 renderer);
- the deterministic demo game **Photon Run**, driven by scripted input.

## Guarantees

- Rust stable, standard library only. No crates, no JS packages at runtime, no
  external fonts or assets.
- Deterministic frames: fixed-point coverage, own deterministic transcendental
  functions, single-threaded pipeline, FNV-1a frame hashes.
- No panics on malformed shaders, scenes, command buffers or images: typed
  errors with line/column diagnostics.
- Real reference implementations: AST shader interpreter and independent f64
  rasterizer are compared against the compiled/GPU path in tests.

## Workspace

| Crate | Purpose |
|---|---|
| `photon-math` | `Vec2/3/4`, `Mat2/3/4`, projections, deterministic helpers |
| `photon-gpu` | GPU ISA, assembler/disassembler, executor, texture interface |
| `photon-shader` | shader language lexer, parser, type checker, AST interpreter, codegen, linker |
| `photon-image` | PNG/TGA codecs, images, mip chains, texture units and samplers |
| `photon-raster` | clipping, fixed-point rasterizer, depth/stencil/blend, reference rasterizer |
| `photon-scene` | command buffer, resources, render targets, scene graph, renderer |
| `photon-demo` | procedural low-poly game, scripted input, deterministic frame hashes |
| `photon-studio` | loopback HTTP server, JSON API and embedded Studio UI |
| `photon-tools` | fuzz runner, benchmarks, golden/spec tooling |

## Commands

```sh
make test       # workspace tests
make studio     # launch the Studio
make bench      # real measured benchmarks
make fuzz       # malformed-input campaign
make e2e        # Playwright Studio test
```

See [PLAN.md](PLAN.md), [REQUIREMENTS.md](REQUIREMENTS.md) and [docs/](docs/)
for architecture, ISA and pipeline semantics.

## License

MIT. See [LICENSE](LICENSE).
