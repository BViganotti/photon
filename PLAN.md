# Photon — Implementation Plan

Status: one-shot end-to-end build. Photon is a software GPU, its compiler and a
browser Studio, built with Rust's standard library only.

## Mission

Implement a graphics processor from scratch and run an original low-poly 3D game
on it:

- a vector FP32 GPU ISA with registers, uniforms, varyings, textures, branching
  and deterministic execution;
- a small GLSL-like shader language with lexer, parser, type checker, constant
  folding, code generation and linker;
- a fixed-function pipeline: vertex fetch, clipping, triangle setup, explicit
  top-left fill rules, perspective-correct interpolation, depth, stencil,
  blending, framebuffer;
- texture units: nearest/bilinear, wrap modes, mip levels, own PNG/TGA loader;
- a command buffer with draw calls, render targets and deterministic state;
- a Studio with shader editor, scene viewer, frame inspector, pixel debugger,
  draw-call trace, reference comparison and performance counters;
- **Photon Run**, a low-poly game rendered entirely by the software GPU, driven
  by scripted input with deterministic frame hashes.

## Non-goals

- No WebGL, WebGPU, canvas 2D drawing of the 3D scene, or GPU acceleration.
- No external crates, CDN assets, fonts, images or runtime downloads.
- No CLI-only surface. Command-line tools exist for fuzzing, benchmarks and
  golden generation; the product is the browser Studio.
- No ray tracing, shadows, skeletal animation or general-purpose compute.

## Layers (honest labels)

| Layer | Fidelity |
|---|---|
| GPU ISA/executor | full implementation, deterministic FP32, owned math functions |
| Shader compiler | real lexer/parser/type checker/codegen; no parser generators |
| Rasterizer | fixed-point 24.8 coverage, top-left rule, perspective-correct |
| Reference renderer | independent AST interpreter + f64 scanline rasterizer |
| Textures | real PNG (deflate/Huffman/filters) and TGA decoding, own encoders |
| Studio | real API; pixel inspector reads recorded pipeline history |

## Scope and LOC budget

| Part | Target LOC |
|---|---:|
| GPU ISA + execution | 2,200 |
| Shader language + compiler | 2,500 |
| Rasterizer + clipping + reference | 2,500 |
| Textures + samplers | 1,200 |
| Command buffer + scene graph | 1,000 |
| PNG/TGA + framebuffer | 900 |
| Studio server/API | 1,200 |
| Studio UI | 1,800 |
| Tests/fuzz/bench | 1,500 |

Total target: 15–18k LOC, 100+ commits.

## Milestones

1. **M1 — Math and GPU ISA.** Vector registers, instruction encoding, assembler,
   disassembler, executor, deterministic transcendental math, traps, tests.
2. **M2 — Shader language.** Lexer with positions, recursive-descent parser,
   types, scopes, control flow, functions, built-ins, precise diagnostics.
3. **M3 — Compiler and linker.** Vec4 codegen, uniform layout, varying linking,
   texture slots, branch patching, ISA listing, AST reference interpreter, 100
   shader programs compared against it.
4. **M4 — Rasterizer.** Clipping, culling, viewport, top-left fill rule,
   perspective interpolation, depth, stencil, blending, reference coverage on
   1,000 triangles.
5. **M5 — Images and textures.** CRC32, zlib inflate/deflate, PNG filters and
   chunks, TGA, PNG encoder, mip generation, wrap/filter modes.
6. **M6 — Pipeline and commands.** Vertex fetch, draw calls, render targets,
   state, scissor, draw trace, pixel history, blend modes, 50 analytic scenes
   against the independent reference renderer.
7. **M7 — Demo game.** Photon Run, procedural meshes and textures, low-poly
   arena, pickups, obstacles, particles, HUD, scripted input, frame hashes.
8. **M8 — Studio.** Embedded UI, shader editor, scene viewer, pixel debugger,
   draw-call trace, timing breakdown, reference comparison, self-test dashboard.
9. **M9 — Hardening.** 1,000 malformed shaders/scenes, PNG/TGA/ISA fuzz, real
   benchmarks, Playwright, docs, final report.

## Architecture

```
crates/
  photon-math/     Vec/Mat, projections
  photon-gpu/      ISA, binary encoding, asm, executor, deterministic math
  photon-shader/   lexer, ast, parser, types, eval, codegen, link, error
  photon-image/    crc32, inflate, deflate, png, tga, image, texture, sampler
  photon-raster/   clip, raster, framebuffer, blend, stencil, reference
  photon-scene/    resources, command buffer, renderer, scene graph, scenes
  photon-demo/     game, content, input script, HUD, frame hashes
  photon-studio/   http, json, routes, state, assets
  photon-tools/    fuzz, bench, self-test CLI
```

## Quality rules

- Every encoded instruction, register, texture coordinate and span is checked.
- Limits everywhere: source size, nesting depth, step count, texture dimensions,
  fragment count, trace entries, command bytes.
- Errors carry the shader stage, line and column.
- No test results are fabricated. Benchmarks measure real work.
- Every commit builds; tests stay green.

## Delivery

- Public repository `BViganotti/photon`, MIT license.
- No CI workflows.
- README, PLAN, REQUIREMENTS, AGENT_PROMPT, docs, CHANGELOG, LIMITATIONS and
  FINAL_REPORT.
- Playwright Studio smoke test.
