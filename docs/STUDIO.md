# Studio and HTTP API

Photon Studio is the product surface: a loopback browser workbench backed by the
Rust software GPU. The server renders every frame; the browser is a display and
control surface. No WebGL, canvas 2D shading or external JavaScript is involved.

## Starting

```sh
cargo run --release -p photon-studio
# Photon Studio 0.1.0 on http://127.0.0.1:7417/
```

Options:

- `--port N` / `-p N` — bind a specific port.
- `PHOTON_STUDIO_PORT=N` — environment equivalent.
- `--help`.

The server binds `127.0.0.1` only. It also requires the HTTP `Host` header to name
`127.0.0.1`, `localhost` or `[::1]` (with or without the port), which blocks DNS
rebinding from a hostile web page.

## Tabs

### Shader Lab

- Vertex and fragment editors with the real language.
- Mesh (`cube`, `sphere`, `torus`, `plane`, `cone`), resolution (160×120 to
  480×320), yaw/pitch/distance/spin.
- Compile & Render: links both stages, executes on the GPU and rasterizes.
- Diagnostics with exact `line:column`.
- ISA disassembly and linked layout (uniforms, attributes, samplers, varyings).
- Pixel inspector: click a pixel to read RGBA, hex, depth, stencil, the winning
  draw/triangle/program and the reference value if available.

![Pixel inspector](screenshots/studio-pixel.png)
- Reference comparison: renders through `photon_scene::reference` (AST
  interpreter + f64 rasterizer) and reports differing pixels.
- Draw-call trace: per-draw triangles, fragments, passes, discards, shader steps
  and texture samples.

### Photon Run

Play/pause, single-step, reset, steering and boost. The keyboard controls are
arrows or A/D, Space to boost, P to pause and R to reset. Simulation steps are
fixed at 1/60 s; rendering is independent. Telemetry shows the FNV-1a frame hash,
score, hull, crystals, hits, distance, speed, entity/particle counts, and the
draws of the last frame.

### Diagnostics

Runs five checks inside the server:

| Check | What it proves |
|---|---|
| `png_roundtrip` | encode/decode of a real image is lossless |
| `raster_oracle` | 64 triangles match the f64 coverage oracle |
| `shader_scene_oracle` | a full shader scene matches AST + f64 exactly |
| `game_step_determinism` | two games agree tick by tick |
| `deterministic_math` | owned transcendentals are finite and accurate |

## API

All API responses are JSON. Errors use an HTTP status and

```json
{"ok": false, "error": "message"}
```

Compile failures are a successful HTTP request with `ok: false` and an `errors`
array, because they are an expected product outcome.

### `GET /api/status`

Returns version, build profile, limits, feature list, current editor sources and
the default shaders.

```json
{
  "ok": true,
  "name": "photon-studio",
  "version": "0.1.0",
  "profile": "release",
  "uptime_ms": 12345,
  "limits": {"min_size": 64, "max_size": 480, "max_pixels": 230400, "max_game_steps": 60},
  "default_vertex": "...",
  "default_fragment": "...",
  "current": {"vertex": "...", "fragment": "..."},
  "features": ["linked GLSL-like shaders", "..."],
  "test_commands": ["cargo test --workspace", "..."]
}
```

### `POST /api/compile`

Body:

```json
{"vertex": "...", "fragment": "..."}
```

Both fields are optional; omitted stages use the session's current source. On
success:

```json
{
  "ok": true,
  "compile": {
    "vertex": {
      "isa": "  ldin r0, 0\n  ...",
      "instructions": 29,
      "uniforms": [{"name": "u_mvp", "type": "mat4", "slot": 0}],
      "attributes": [{"name": "a_position", "type": "vec3", "slot": 0}],
      "samplers": []
    },
    "fragment": {"...": "..."},
    "varyings": [{"name": "v_uv", "type": "vec2", "slot": 1}]
  }
}
```

On failure:

```json
{
  "ok": false,
  "error": "shader compilation failed",
  "errors": [
    {"stage": "fragment", "line": 4, "column": 23, "message": "undeclared identifier `x`"}
  ]
}
```

### `POST /api/render`

Body fields (all optional except that a usable shader must result):

| Field | Default | Notes |
|---|---|---|
| `vertex`, `fragment` | session sources | shader text |
| `mesh` | `"cube"` | `cube`, `sphere`, `torus`, `plane`, `cone` |
| `width`, `height` | 320, 240 | 64..480 each, ≤230,400 pixels |
| `yaw`, `pitch` | 35, 16 | degrees |
| `distance` | 4.4 | clamped to 1.5..30 |
| `spin` | 20 | model rotation in degrees |
| `reference` | false | also run the AST + f64 oracle |

The camera orbits the origin; the mesh is centered at the origin with a small
X tilt. The clear color is `[13, 16, 26, 255]`.

Response:

```json
{
  "ok": true,
  "width": 320,
  "height": 240,
  "image": "data:image/png;base64,...",
  "reference_image": "data:image/png;base64,...",
  "difference": {"pixels": 76800, "different": 0, "max_channel": 0, "sum_channel": 0, "fraction": 0},
  "frame_hash": "a1b2c3d4e5f60718",
  "depth_hash": "....",
  "report": {
    "draws": 1, "triangles": 12, "rasterized": 12, "clipped": 0,
    "fragments": 36110, "passed": 27500, "discarded": 0,
    "vertex_invocations": 36, "fragment_invocations": 36110,
    "vertex_steps": 684, "fragment_steps": 1485000, "texture_samples": 27500
  },
  "trace": [
    {"label": "mesh:cube", "mesh": 0, "program": 0, "triangles": 12,
     "fragments": 36110, "passed": 27500, "discarded": 0,
     "vertex_steps": 684, "fragment_steps": 1485000, "texture_samples": 27500}
  ],
  "compile": {"...": "same shape as /api/compile"},
  "clear": [13, 16, 26, 255]
}
```

`image` is the real framebuffer encoded as a PNG (the encoder uses stored deflate
blocks). `reference_image` is present only when requested. The reference path is
supports depth, culling and alpha/additive/multiply blending. It reports an
error for stencil, scissor and color-mask states it does not model.

#### Default uniform and texture binding

The Studio must render arbitrary user shaders without a binding UI. It binds
every declared uniform using its name and type:

| Type / name | Bound value |
|---|---|
| `mat4` containing `mvp` or `viewproj` | view-projection × model |
| `mat4` containing `model` | model matrix |
| `mat4` named `u_view` / ending `_view` | camera view |
| `mat4` containing `proj` | projection |
| other `mat4` | identity |
| `mat3`, `mat2` | identity |
| `vec4` containing `tint` or `color` | white |
| other `vec4` | `(0.5, 0.5, 0.5, 1)` |
| `vec3` containing `light` | `(0.35, 1.0, 0.55)` |
| `vec3` containing `base` or `color` | `(0.24, 0.62, 0.92)` |
| other `vec3` | `(0.5, 0.5, 0.5)` |
| `vec2` containing `resolution`/`screen` | framebuffer size |
| other `vec2` | `(1, 1)` |
| `float` containing `time` | `spin` value |
| `float` containing `glow` | `0.25` |
| other `float` | `0.5` |
| `int`, `bool` | `1`, `true` |
| any `sampler2D` | 16×16 checker, linear, repeat |

This makes name-based demos convenient without pretending the values came from
the user.

### `POST /api/inspect`

Body: `{"x": 160, "y": 120}`. Coordinates are top-left origin; the sample is the
pixel center `(x+0.5, y+0.5)`. Requires a prior successful render (`409` if none,
`400` if outside).

```json
{
  "ok": true,
  "x": 160, "y": 120,
  "rgba": [255, 0, 0, 255],
  "hex": "#ff0000ff",
  "depth": 0.985657,
  "stencil": 0,
  "draw_call": {
    "draw": 0, "label": "mesh:cube", "mesh": 0, "program": 0,
    "program_name": "studio", "triangle": 7, "triangles": 12
  },
  "reference": {"rgba": [255, 0, 0, 255], "hex": "#ff0000ff", "depth": 0.985657},
  "note": "coordinates are top-left origin, sample centers at +0.5"
}
```

`draw_call` is the last draw/triangle that shaded the pixel, recorded by the
rasterizer (not reconstructed from colors). It is `null` for a pixel that no
draw covered. `reference` is `null` unless the last render requested it.

### `GET /api/game/frame`

Creates Photon Run on first use, renders the current state and returns a game
response.

### `POST /api/game/step`

Body: `{"steps": 1, "steer": 0.0, "boost": false}`. `steps` is clamped to 1..60,
`steer` to `[-1, 1]`. The same input is applied to every step, then one frame is
rendered.

### `POST /api/game/reset`

Body: `{"width": 320, "height": 200}` (optional; within 160×120..640×480 and the
pixel budget). Creates a fresh run and renders it.

Game response:

```json
{
  "ok": true,
  "image": "data:image/png;base64,...",
  "frame_hash": "12a0120a30e56006",
  "state": {
    "frame": 381, "time": 6.35, "score": 100, "hull": 3,
    "game_over": false, "distance": 73.9, "speed": 12.4,
    "ship_x": 1.2, "crystals": 1, "hits": 0,
    "entities": 12, "particles": 9, "width": 320, "height": 200
  },
  "report": {"draws": 26, "triangles": 648, "fragments": 117711, "...": "..."},
  "trace": [{"label": "arena floor", "triangles": 322, "fragments": 32588}]
}
```

### `POST /api/selftest`

Runs the Diagnostics checks and returns:

```json
{
  "ok": true,
  "checks": [{"name": "png_roundtrip", "ok": true, "ms": 0.03, "detail": "..."}],
  "summary": {"passed": 5, "failed": 0, "total": 5}
}
```

### Static routes

| Route | Content |
|---|---|
| `/` | embedded `index.html` |
| `/app.js` | embedded browser application |
| `/style.css` | embedded stylesheet |
| `/favicon.svg` | inline icon |
| `/api/health` | minimal liveness JSON |

## Limits and behavior

- Lab framebuffers are limited to 480×480 and 230,400 pixels.
- Requests are limited to 64 KiB of headers and 2 MiB of body.
- JSON nesting is limited to 64 levels.
- Responses use `Connection: close` and `Cache-Control: no-store`.
- One session mutex serializes renders; concurrent browser tabs share the same
  editor state and last frame.
- There is no authentication because the server is loopback-only. Do not expose
  the port publicly.

## Development test

`tests/browser/studio.test.mjs` uses Playwright (dev-only) to:

1. open the Studio and wait for the initial render;
2. replace the fragment shader with solid red;
3. click Compile & Render and assert the HTTP response;
4. click the canvas and assert the inspected pixel is `#ff0000ff`;
5. enable the reference and assert zero differing pixels;
6. open Photon Run and verify a non-empty frame and hash;
7. run the self-test dashboard and require all checks to pass.

Run it with `make e2e` or:

```sh
cd tests/browser
npm install
node studio.test.mjs
```
