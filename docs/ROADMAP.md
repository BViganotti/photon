# Roadmap

Photon 0.1.0 meets its definition of done. These are plausible extensions, not
commitments. Anything that weakens the inspectable, std-only core is out of
scope.

## Near term

- A showcase gallery tab in the Studio with all 50 analytic scenes and their
  reference differences.
- A per-fragment history (not just the winning draw/triangle) exposed in the
  inspector.
- More shader builtins (`atan`, `asin`, `acos`, `exp2`, `log2` in the source
  language) with corpus coverage.
- A compressed PNG encoder (fixed/dynamic Huffman) behind the same API.
- A smaller optional `photon-studio` build without the demo crate.

## Medium term

- Instanced draws with a per-instance attribute stream.
- Multiple render targets and a framebuffer object abstraction.
- MSAA with a resolve pass and reference coverage.
- A simple scene description format for the Studio (no external assets).
- Deterministic parallel tile rasterization with per-tile command replay.
- A software JIT or SIMD path for the executor, benchmarked against the
  interpreter.

## Explicit non-goals

- WebGL/WebGPU/GPU driver integration.
- Running arbitrary GLSL or glTF.
- Ray tracing, global illumination, skeletal animation, physics engines.
- Multi-user hosting, TLS, accounts or cloud rendering.
- Replacing the independent oracles with self-comparison.

## Contribution rule

Every new pipeline feature needs either a differential/oracle test or a typed
malformed-input case. Every optimization needs a real before/after benchmark and
must not change frame hashes (or must update goldens deliberately).
