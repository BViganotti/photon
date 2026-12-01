# Photon — One-Shot Agent Prompt

You are the sole engineer for this repository, `photon`. Build it end to end in
one continuous run. Do not stop after planning or after the first demo.

Mission: implement a software GPU — shader compiler, instruction set,
rasterizer, texture units, depth/blending, framebuffer — and run a low-poly 3D
game on it in the browser. Photon is the sibling of Silicon: Silicon builds the
computer, Photon builds the graphics processor.

Deliver:

1. GPU ISA with vec4 FP32 registers, uniforms, varyings, textures, branching and
   deterministic execution.
2. A GLSL-like language: lexer, parser, type checker, AST reference interpreter,
   codegen to the GPU ISA, linker, uniform layout, precise line/column errors.
3. Fixed-function pipeline: vertex fetch, clipping, triangle setup, explicit
   top-left coverage rules, perspective-correct interpolation, depth, stencil,
   blending, framebuffer.
4. Texture units: nearest/bilinear, wrap modes, mip levels, own PNG/TGA loader
   and encoder.
5. Command buffer with draw calls, render targets and deterministic state.
6. Studio: shader editor, scene viewer, frame inspector, pixel debugger, draw
   call trace, reference comparison, performance counters.
7. Demo: an original low-poly 3D game rendered entirely by the GPU, with
   scripted input and deterministic frame hashes.
8. Tests: 100 shader programs vs reference evaluator, 1,000 triangles vs
   coverage reference, 50 analytic scenes vs reference images, 1,000 malformed
   inputs fail cleanly, Playwright Studio test.

Hard rules:

- Rust stable, standard library only. No external crates, no CDN, no external
  assets. Playwright is allowed only as a dev test driver.
- Browser Studio on 127.0.0.1 with embedded original HTML/CSS/JS. No CLI-only
  product.
- Deterministic, bounded memory, typed errors, no panics on malformed input.
- Real implementations. Never fake coverage, shader execution, references or
  benchmarks.
- Commit in meaningful slices; every commit builds and tests.
- No CI workflows.
- Write README, PLAN, REQUIREMENTS, docs, CHANGELOG, LIMITATIONS, FINAL_REPORT.
- If blocked, ship the smallest sound fallback, label it, and continue.

Finish only when `REQUIREMENTS.md`'s Definition of Done is true and the final
report lists LOC, commits, tests, benchmarks and gaps.
