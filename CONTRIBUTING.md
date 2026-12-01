# Contributing

Photon is a small, opinionated codebase. Contributions that preserve the
std-only, deterministic, inspectable design are welcome.

## Before you start

- Read [ARCHITECTURE.md](docs/ARCHITECTURE.md), [TESTING.md](docs/TESTING.md) and
  [LIMITATIONS.md](LIMITATIONS.md).
- Check the issue/PR for the intended scope. New pipeline features need an
  oracle test; new parsers/decoders need malformed-input tests.
- No external crates. If a dependency feels necessary, implement the small
  subset needed and test it.

## Build and test

```sh
cargo build --workspace
cargo test --workspace
cargo test --release --workspace
cargo build --release --workspace   # must be warning-free
```

For rendering changes:

```sh
cargo run --release -p photon-tools -- goldens --check
cargo run --release -p photon-tools -- fuzz
cargo run --release -p photon-tools -- bench
```

For Studio changes:

```sh
cd tests/browser
npm install
node studio.test.mjs
```

## Style

- Rust 2021, `rustfmt` defaults.
- Public items have doc comments; errors are typed and displayable.
- No panics on user input. `expect` is acceptable only for invariants that were
  just validated or for static test data.
- Prefer explicit fixed limits over unbounded allocation.
- Keep rendering single-threaded unless determinism is proven per tile.
- Browser JavaScript is vanilla ES2020, no build step, no external imports.
- CSS uses the existing variables and panel primitives.

## Tests

- Add a failing test first when fixing a bug.
- Use the f64 oracle for rasterizer changes and the AST interpreter for shader
  changes. Do not compare the GPU with itself.
- Keep deterministic tests free of wall-clock time and randomness.
- If a golden changes intentionally, regenerate the whole manifest and explain
  why in the commit and CHANGELOG.
- Malformed input belongs in the fuzz corpus if it is part of the contract.

## Commits

- Small, buildable commits with a scoped message (`raster: ...`,
  `studio: ...`, `docs: ...`).
- Every commit should pass `cargo test --workspace` (or the relevant crates).
- Do not add CI workflows; the project is intentionally local-first.
- Do not commit generated build artifacts, browser caches or editor files.

## Security

The Studio is loopback-only and unauthenticated. Do not add network exposure,
telemetry, remote fonts or remote assets. See [SECURITY.md](SECURITY.md).
