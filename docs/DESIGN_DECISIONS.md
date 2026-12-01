# Design decisions

Photon is a from-scratch graphics stack, not a wrapper around one. These are the
choices that shaped it, including the tradeoffs.

## A vec4 ISA, not a scalar ISA

Graphics data is naturally four-lane: positions, colors, normals, UVs. A vec4
register file maps directly to the work and keeps generated code short. Sources
carry swizzles, negation and absolute value; destinations carry write masks.
This is enough to lower GLSL-like expressions without a separate vector stack.

The cost is validation: every register, slot, swizzle, mask and branch target is
checked before execution. That validation is deliberately public and tested.

## Fixed-point coverage, floating-point shading

Coverage is an integer problem. Snapping positions to 24.8 and evaluating edge
functions at pixel centers makes shared edges watertight and makes the top-left
rule exact. Shading, depth interpolation and varyings stay in f32 because
forcing those into fixed point would lose precision and complicate the IR.

The gradient/differential coefficient approach was rejected: it would have made
the rasterizer harder to compare with an independent scan-converter and would
not improve correctness for the small triangles Photon renders.

## Two implementations on purpose

The compiler and executor are complex enough to be internally consistent while
wrong. The project therefore ships:

- an AST interpreter that shares the parser/checker but not codegen/execution;
- an f64 rasterizer that shares conventions but not scan-conversion code;
- a 100-program corpus, 1,000-triangle coverage test and 50-scene image test.

When the oracle disagreed, it found real bugs (strict `Less` depth semantics).
When it disagreed by one pixel on an edge, it was reported rather than hidden.

## Server-side rendering, browser as a display

The requirement was a browser product with no WebGL. Running the GPU in the
browser would have meant duplicating the renderer in JavaScript or shipping
WASM. Rendering on the server keeps one implementation, makes tests trivial and
lets the browser display the exact framebuffer. The cost is HTTP latency and no
client-side 3D interaction beyond controls.

## Standard library only

No `serde`, `tiny_http`, `image`, `png`, `clap` or `rand`. The JSON parser, HTTP
server, PNG/TGA codecs, PRNG and CLI parsing are small, auditable and fully
tested. This is slower to build but removes supply-chain and version risk and
makes the "from scratch" claim literal.

## Fixed attributes and linked varyings

A general vertex format would add fetch descriptors, strides and type tables to
the compiler and scene layer. Photon fixes four attributes and uses named
varyings in declaration order. This covers the game and Studio and keeps the
generated code and API small.

## Inline user functions

The ISA has `CALL`/`RET` and tests them, but the compiler inlines user functions
to avoid a calling convention in the vec4 register file. Recursion is rejected
by the checker. The result is simpler register allocation and predictable
instruction counts.

## One session, one loopback port

The Studio is a developer tool. A session mutex, one editor state and
loopback-only binding are sufficient. Authentication, TLS, multi-user projects
and WebSockets are explicitly out of scope; the security model is "do not expose
the port".

## Deterministic game loop

The game uses fixed `1/60 s` steps, a seeded xorshift PRNG, owned transcendentals
and FNV hashes. Rendering is a pure function of state. This makes regression
testing possible without screenshot diffing every frame and keeps the demo
honest: it is a real simulation, not a scripted animation.

## Goldens assert color, not depth bits

A one-ULP depth difference appeared between debug and release on one scene while
the PNG was identical. Asserting depth would have made the suite build-profile
dependent for no visual benefit. The manifest still records depth for
diagnostics, and the determinism document explains the boundary.

## What was deliberately not built

No MSAA, shadow maps, compute, instancing, texture upload UI, glTF, CI, or a
general GLSL parser. Each would add surface area without strengthening the
definition of done. The limitations document lists the consequences.
