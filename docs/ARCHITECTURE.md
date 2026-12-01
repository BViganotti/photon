# Architecture

Photon is a layered graphics system. Each layer is a separate crate with a
typed interface and its own tests; none of them calls into a GPU or a browser
graphics API.

```
 shader source (GLSL-like)
        │
        ▼
 photon-shader: lexer → parser → checker → codegen → linker
        │                                  │
        │                                  └── AST reference interpreter
        ▼
 photon-gpu: validated vec4 ISA program → deterministic executor
        │
        ▼
 photon-scene: program/texture/mesh bindings, uniforms, command buffer,
               camera, vertex fetch, per-fragment texture source
        │
        ▼
 photon-raster: clip → viewport → top-left fixed-point scan conversion
                → perspective-correct varyings → depth/stencil/blend
        │
        ▼
 photon-raster::Framebuffer (RGBA8 + f32 depth + u8 stencil)
        │
        ├── photon-image: PNG/TGA encode for the browser or files
        ├── photon-demo: Photon Run simulation and frame hashes
        └── photon-studio: JSON API + embedded HTML/CSS/JS
```

The independent oracles sit beside the main path and share as little code as
possible:

```
 source ──┬── photon-shader codegen → photon-gpu executor → photon-raster
          └── photon-shader AST eval ─────────────────────→ photon-raster::reference (f64)
```

## Crates and dependency direction

```
photon-math
   ▲
   ├── photon-gpu
   │      ▲
   │      └── photon-shader
   ├── photon-image
   └── photon-raster ── photon-image
          ▲
          └── photon-scene ── photon-shader, photon-gpu, photon-raster
                 ▲
                 ├── photon-demo
                 ├── photon-studio
                 └── photon-tools
```

- `photon-math` has no dependencies.
- `photon-gpu` depends only on math; it knows nothing about GLSL.
- `photon-shader` depends on math and the GPU ISA/codegen target.
- `photon-image` is independent codec code on top of math.
- `photon-raster` depends on math, GPU execution and images.
- `photon-scene` is the integration layer: it owns resources and drives draws.
- The three top crates are consumers: game, Studio and dev tools.

## Stages of a draw

1. **Compile and link.** `photon_shader::link(vertex, fragment)` parses and
   checks both stages, assigns uniform and varying slots, inlines user
   functions, and emits `StageProgram { analyzed, layout, program }`.
2. **Bind.** `Program` stores default uniforms and textures. A `DrawCall` can
   override either for one draw. Named bindings are resolved against metadata
   from the checker, so wrong types and undeclared names fail before execution.
3. **Vertex fetch.** `photon-scene` maps the fixed attributes
   (`a_position=0`, `a_normal=1`, `a_uv=2`, `a_color=3`) into vec4 input slots
   and executes the vertex program once per index.
4. **Assemble.** `gl_Position` (output slot 0) and linked varyings become a
   `photon_raster::Vertex`. The renderer validates mesh indices first.
5. **Clip and map.** `clip_triangle` clips the homogeneous triangle against six
   frustum planes, then `ScreenVertex::from_clip` applies perspective divide,
   viewport scale/offset and the `[-1,1] → [0,1]` depth map.
6. **Rasterize.** `rasterize_screen_triangle` snaps positions to 24.8 fixed
   point, computes edge functions, applies the top-left rule, interpolates
   depth and varyings with perspective correction, runs the fragment shader and
   applies depth/stencil/blend/write masks.
7. **Present.** The Studio converts the framebuffer to PNG and base64-embeds it
   in JSON. The browser copies those exact bytes into a `<canvas>` with
   `drawImage`; no 3D drawing or shading happens client-side.

## Scene ownership

`Scene` owns meshes, programs and a `CommandBuffer`. A draw references resources
by index. `Scene::validate` checks mesh attribute lengths, index ranges and draw
indices; `render_with_trace` renders and returns a per-draw `DrawTrace`.

The command buffer is intentionally small:

```rust
enum Command {
    Clear { color, depth, stencil },
    Draw(DrawCall),
}
```

Resources are immutable during a pass except for the framebuffer; dynamic
per-draw data travels through uniform/texture overrides. This makes game and
Studio frames reproducible from a command list.

## Fixed conventions

| Convention | Value |
|---|---|
| Attributes | `a_position` vec3, `a_normal` vec3, `a_uv` vec2, `a_color` vec4 |
| Clip position | output slot 0 |
| Fragment color | output slot 0 |
| `gl_FragCoord` | fragment input slot 15 |
| User varyings | slots 1..8, vertex declaration order |
| Uniform layout | stage-local vec4 slots, matrices occupy one slot per column |
| Clip space | OpenGL-style, `z ∈ [-w, w]` |
| Depth range | window depth in `[0, 1]`, `Less` by default |
| Viewport Y | top-left origin in window space |
| Coverage | 1/256 pixel position snapping, top-left fill rule |
| Face winding | CCW front by default, culling off by default |

## Error model

| Layer | Error type | Examples |
|---|---|---|
| Lexer/parser/checker/codegen | `ShaderError { stage, line, col, message }` | bad token, type mismatch, register pressure |
| Linker | `LinkError { errors: Vec<ShaderError> }` | missing main, varying mismatch |
| ISA | `IsaError` | truncation, bad target, bad register, unknown opcode |
| Executor | `ExecError` | step limit, bad input slot, call depth |
| Rasterizer | `RasterError` | bad dimensions, bad index, viewport/scissor |
| Scene | `SceneError` | bad mesh, missing uniform/texture, wrong type, stage failure |
| Image codecs | `ImageError` | bad signature, truncated chunk, unsupported format |
| Studio API | JSON `{ok:false,...}` + HTTP status | bad JSON, out-of-range pixel, missing render |

No public entry point panics on hostile input. Limits are explicit: shader
source size, nesting depth, checked nodes, execution steps, framebuffer pixels,
texture dimensions, body size and JSON nesting.

## Determinism

- The executor is a single-threaded interpreter over validated instructions.
- Transcendentals (`sin`, `cos`, `exp2`, `log2`, `pow`) are implemented in
  `photon-gpu::mathfn` without libm.
- Coverage and edge functions are integer fixed-point.
- The game advances at exactly `1/60 s` per `step`; rendering never mutates the
  simulation.
- Frame hashes are FNV-1a over RGBA bytes plus a state fold.
- The Studio serializes API work through one session mutex, so a browser request
  cannot interleave two renders.

See [DETERMINISM.md](DETERMINISM.md) for the cross-build caveat around f32
depth bits and the oracle tolerances.

## Studio server

`photon-studio` uses `std::net::TcpListener` and one thread per connection. The
listener is nonblocking so it can be shut down cleanly; accepted sockets are
forced back to blocking mode. Requests are capped at 64 KiB of headers and
2 MiB of body, only loopback `Host` values are accepted, and every response
closes the connection.

The UI is four files embedded with `include_str!`:

- `index.html` — semantic layout with three tabs;
- `style.css` — dark lab design, no web fonts;
- `app.js` — fetch calls, canvas presentation, inspector, game loop, self-test;
- `favicon.svg` — a small inline icon.

The JSON codec is implemented in `json.rs` and tested for escapes, surrogate
pairs, depth limits, non-finite numbers and trailing input.

## Where to start reading

1. `crates/photon-gpu/src/isa.rs` — instruction encoding and validation.
2. `crates/photon-gpu/src/exec.rs` — interpreter loop.
3. `crates/photon-shader/src/parser.rs` and `types.rs` — language front end.
4. `crates/photon-shader/src/codegen.rs` — vec4 lowering.
5. `crates/photon-raster/src/raster.rs` — coverage and fragment tests.
6. `crates/photon-scene/src/renderer.rs` — GPU execution adapter.
7. `crates/photon-demo/src/game.rs` — deterministic simulation and command list.
8. `crates/photon-studio/src/api.rs` — the browser-facing surface.
