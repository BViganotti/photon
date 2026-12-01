# Requirements

## Product

Photon is a local developer workbench and an embeddable Rust library: a software
GPU with its own shader language, rasterizer, texture units, command buffer and
an original game, all visible through a browser Studio served on `127.0.0.1`.

- Not a CLI product. The Studio is the product surface.
- Browser-only frontend, no framework and no build step.
- Server-side rendering by the Photon software GPU. The browser displays real
  framebuffers and recorded pipeline history; it does not fake 3D with canvas or
  WebGL.
- The core is usable and testable headlessly.
- Original work, original assets, original game.

## Language and dependencies

- Rust stable, Cargo workspace.
- No external crates, no vendored code, no runtime package downloads.
- Rust standard library only.
- No internet at runtime, no CDN, no external fonts/assets.
- Playwright is a development-only browser test driver, not a runtime
  dependency.

## Definition of Done

1. 100 shader programs match an independent CPU reference evaluator.
2. Triangle rasterization matches reference coverage rules on 1,000 generated
   triangles.
3. 50 analytic scenes — flat colors, gradients, textures, depth, blending —
   match reference images within a small tolerance.
4. A low-poly game renders deterministically at 320×200 or better from scripted
   input.
5. 1,000 malformed shaders/scenes fail cleanly, never panic.
6. A shader compilation error points to an exact line and column.
7. Playwright opens the Studio, edits a shader, renders a frame and inspects a
   pixel.
8. No external dependencies; no GPU; no CLI-only product.

## Additional quality gates

9. `cargo build --release` with zero warnings.
10. `cargo test` and `cargo test --release` pass.
11. GPU ISA binary encoding round-trips; malformed bytecode is rejected.
12. 100 decode/execute fuzz cases never panic.
13. PNG and TGA round-trip and malformed-image tests pass.
14. Deterministic frame hashes repeat across independent runs.
15. Studio pixel inspector reports draw call, triangle and shader from recorded
    pipeline history.
16. Real benchmarks measure frames, triangles and fragments per second.
17. README, docs, CHANGELOG, LICENSE, LIMITATIONS and FINAL_REPORT exist.
18. At least 100 commits; repository pushed or PUSH.md exists.
19. No CI workflows.

## Limits and safety

- Shader source ≤ 256 KiB; nesting ≤ 128; compile steps bounded.
- Vertex/fragment execution steps bounded per invocation.
- Texture dimensions ≤ 4096; decoded bytes bounded.
- Scene/command buffers bounded; invalid ids produce typed errors.
- Malformed input must return `Err`, not panic or abort.
