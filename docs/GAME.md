# Photon Run

Photon Run is the deterministic low-poly game rendered by the software GPU. Its
purpose is not to be a large game; it is a live proof that meshes, textures,
shaders, depth, blending, a HUD and a fixed-timestep loop all work together on
the real pipeline.

![Photon Run](screenshots/photon-run.png)

## Rules

- The ship flies down a neon arena at increasing speed.
- Crystals are worth **+100** score and increment the crystal counter.
- Obstacles cost **1 hull** and **75** score, and trigger a short
  invulnerability flash.
- The run ends at **0 hull**. The HUD shows the final score and crystal count.
- Hull starts at 3. The camera follows the ship laterally with a slight shake
  when hit.

## Simulation

| Property | Value |
|---|---|
| Timestep | exactly `1/60 s` |
| Ticks per simulated second | 60 |
| Base speed | 11 world units/s |
| Speed growth | `+0.02` per meter, capped at `+9` |
| Boost | `+2.5` speed |
| Ship lateral clamp | `±4.5` |
| Lanes | `-3.7, -1.85, 0, 1.85, 3.7` |
| Spawn distance | `z = -72` |
| Spawn interval | `0.48 .. 0.73 s` |
| Crystal collision | `|Δx| < 0.85`, `|Δy| < 1.1`, `|z - ship.z| < 0.9` |
| Obstacle collision | `|Δx| < 0.72`, `|Δy| < 0.95`, same z window |
| Particles | capped at 96 |
| Arena | ground plane + two long walls |
| Prewarm | 6 entities placed from z=-11 to z=-61 |

The simulation uses a deterministic xorshift generator seeded with `0x50484F54`
("PHOT"). Rendering never mutates the simulation: `step(input)` advances state,
`render()` builds and executes a command buffer from that state.

`Game::scripted_input(frame)` is the reproducible input policy used by tests and
the CLI. It alternates steering blocks and periodic boosts so runs exercise
pickups, obstacles and boundary clamps without a human.

## Rendering

Every frame rebuilds a command buffer:

1. clear color and depth;
2. arena floor (textured, UV-scrolled by distance);
3. two walls (textured);
4. player ship (vertex-colored, lit, blinking while invulnerable);
5. crystals and obstacles (per-entity model matrices, spin, glow);
6. particles (small cubes with fading tint);
7. HUD (one dynamic mesh, alpha blended, depth test off).

The HUD uses a generated 5×7 bitmap font atlas for ASCII 32..127 plus a solid
white cell for panels. Text quads are laid out in pixel coordinates and mapped
to clip space by a dedicated shader. Typical frames contain 20–30 draws and
100k–120k fragments at 320×200.

## Frame hashes

`Game::state_hash()` folds the time, score, hull, distance, speed, ship state,
counters, every entity lane and every particle lane with FNV-1a.

`Game::frame_hash()` combines:

- the framebuffer color hash (FNV-1a over RGBA bytes),
- the depth hash (rotated into the mix),
- the simulation state hash.

The Studio displays the 16-hex-digit result. Two independent runs with the same
tick sequence produce the same hashes. Cross-build caveat: a one-ULP depth
difference between debug and release is possible for some geometry even when the
image is identical; see [DETERMINISM.md](DETERMINISM.md).

## Assets

Everything is generated in code:

- **Ship:** eight flat-shaded triangles with cyan, amber and blue vertex colors.
- **Crystal:** eight triangles forming an octahedron with alternating faces.
- **Obstacle:** a 1.4-unit cube with dark red face colors.
- **Particles:** unit cubes scaled to 0.05–0.15 and tinted per burst.
- **Arena:** a 34×170 plane and two boxes, with a procedural 32×32 grid texture.
- **HUD:** 5×7 bitmap glyphs compiled into a texture at startup.
- **Font atlas:** nearest filtering, clamp wrapping, 85×42 pixels.

No files are loaded at runtime. The same assets are used by the Studio and the
headless tests.

## Controls

| Input | Action |
|---|---|
| Play / Pause button or `P` | start or stop the render loop |
| Step | advance one fixed tick and render |
| Reset or `R` | new run at 320×200 |
| Left / Right buttons, arrows, A / D | steer |
| Space or Boost | temporary speed increase |

The browser loop requests one simulation step per rendered frame; the server
renders as fast as the software pipeline allows. The simulated time remains
correct because each step is always exactly 1/60 s.

## Reproducing

```sh
cargo test -p photon-demo
cargo test -p photon-demo --release
cargo run --release -p photon-demo --example frame -- 400
```

The test suite checks:

- two games agree for every rendered frame;
- 1,800 ticks of scripted simulation agree tick by tick;
- exactly 60 steps equal one simulated second;
- crystal pickup and obstacle collision update score/hull/particles;
- the runner is reproducible across two fresh games;
- the HUD and world produce fragments and trace rows.

The example writes `/tmp/photon-run.png` and prints draws, triangles, fragments
and the frame hash.
