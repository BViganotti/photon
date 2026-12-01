//! The deterministic Photon Run simulation and renderer.

use photon_gpu::mathfn::{cos, sin};
use photon_math::{Mat4, Vec3};
use photon_raster::{BlendMode, Framebuffer, PipelineState};
use photon_scene::{Camera, DrawCall, DrawTrace, RenderReport, Scene, SceneError};
use photon_shader::Value;

use crate::assets::{self, Assets};
use crate::font::{Font, HudMesh};

/// Default playfield width.
pub const DEFAULT_WIDTH: u32 = 320;
/// Default playfield height.
pub const DEFAULT_HEIGHT: u32 = 200;
/// Fixed simulation timestep in seconds.
pub const FIXED_DT: f32 = 1.0 / 60.0;
/// Number of fixed steps per simulated second.
pub const TICKS_PER_SECOND: u32 = 60;

const LANES: [f32; 5] = [-3.7, -1.85, 0.0, 1.85, 3.7];
const SPAWN_Z: f32 = -72.0;
const SHIP_Z: f32 = 0.45;
const SHIP_Y: f32 = 0.2;
const MAX_PARTICLES: usize = 96;

/// One tick of player intent.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Input {
    /// Horizontal steering in `[-1, 1]`; positive steers right.
    pub steer: f32,
    /// Extra forward speed.
    pub boost: bool,
}

impl Input {
    /// A steering input without boost.
    pub fn steer(steer: f32) -> Self {
        Self {
            steer,
            boost: false,
        }
    }

    /// The same input with boost enabled.
    pub fn with_boost(mut self) -> Self {
        self.boost = true;
        self
    }
}

/// What an entity is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntityKind {
    /// A collectible crystal.
    Crystal,
    /// A solid obstacle that damages the hull.
    Obstacle,
}

impl EntityKind {
    /// Short lowercase name used in traces.
    pub fn name(self) -> &'static str {
        match self {
            EntityKind::Crystal => "crystal",
            EntityKind::Obstacle => "obstacle",
        }
    }
}

/// A crystal or obstacle in world space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Entity {
    /// Kind.
    pub kind: EntityKind,
    /// Horizontal position.
    pub x: f32,
    /// Vertical position.
    pub y: f32,
    /// Depth; increases toward the camera.
    pub z: f32,
    /// Per-entity animation phase.
    pub phase: f32,
    /// Whether the entity is still active.
    pub alive: bool,
}

/// A short-lived spark.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Particle {
    /// Position.
    pub position: Vec3,
    /// Velocity.
    pub velocity: Vec3,
    /// Remaining lifetime in seconds.
    pub life: f32,
    /// Initial lifetime.
    pub max_life: f32,
    /// Edge length in world units.
    pub size: f32,
    /// Linear RGB color.
    pub color: [f32; 3],
}

/// The full game state.
pub struct Game {
    /// Playfield width.
    pub width: u32,
    /// Playfield height.
    pub height: u32,
    /// Simulated seconds.
    pub time: f32,
    /// Fixed ticks elapsed.
    pub frame: u64,
    /// Distance travelled in meters.
    pub distance: f32,
    /// Current forward speed.
    pub speed: f32,
    /// Player score.
    pub score: u32,
    /// Remaining hull.
    pub hull: i32,
    /// Whether the run has ended.
    pub game_over: bool,
    /// Ship horizontal position.
    pub ship_x: f32,
    /// Ship vertical position.
    pub ship_y: f32,
    /// Visual bank angle in radians.
    pub bank: f32,
    /// Remaining invulnerability time.
    pub invulnerable: f32,
    /// Screen flash strength in `[0, 1]`.
    pub flash: f32,
    /// Live crystals and obstacles.
    pub entities: Vec<Entity>,
    /// Live particles.
    pub particles: Vec<Particle>,
    /// Number of crystals collected.
    pub crystals: u32,
    /// Number of obstacles hit.
    pub hits: u32,
    rng: Rng,
    spawn_timer: f32,
    scene: Scene,
    assets: Assets,
    font: Font,
    framebuffer: Framebuffer,
    report: RenderReport,
    trace: Vec<DrawTrace>,
}

impl Game {
    /// Create a new run at the given playfield size.
    pub fn new(width: u32, height: u32) -> Result<Self, SceneError> {
        let framebuffer = Framebuffer::new(width, height).map_err(SceneError::Raster)?;
        let font = Font::new().map_err(|error| SceneError::Texture(error.to_string()))?;
        let mut scene = Scene::new();
        let assets = assets::install(&mut scene, &font)?;
        // Prewarm the arena so the first seconds already contain targets.
        let mut entities = Vec::with_capacity(6);
        for (index, lane) in [-3.7f32, 1.85, 0.0, -1.85, 3.7, -3.7].into_iter().enumerate() {
            let kind = if index % 2 == 0 {
                EntityKind::Crystal
            } else {
                EntityKind::Obstacle
            };
            entities.push(Entity {
                kind,
                x: lane,
                y: if kind == EntityKind::Crystal { 0.55 } else { 0.35 },
                z: -11.0 - index as f32 * 10.0,
                phase: index as f32 * 1.7,
                alive: true,
            });
        }
        Ok(Self {
            width,
            height,
            time: 0.0,
            frame: 0,
            distance: 0.0,
            speed: 11.0,
            score: 0,
            hull: 3,
            game_over: false,
            ship_x: 0.0,
            ship_y: SHIP_Y,
            bank: 0.0,
            invulnerable: 0.0,
            flash: 0.0,
            entities,
            particles: Vec::new(),
            crystals: 0,
            hits: 0,
            rng: Rng::new(0x50_48_4f_54),
            spawn_timer: 0.6,
            scene,
            assets,
            font,
            framebuffer,
            report: RenderReport::default(),
            trace: Vec::new(),
        })
    }

    /// Create a game at the default 320x200 resolution.
    pub fn default_size() -> Result<Self, SceneError> {
        Self::new(DEFAULT_WIDTH, DEFAULT_HEIGHT)
    }

    /// The rendered color buffer.
    pub fn framebuffer(&self) -> &Framebuffer {
        &self.framebuffer
    }

    /// Statistics for the last rendered frame.
    pub fn report(&self) -> RenderReport {
        self.report
    }

    /// The last frame's draw-call trace.
    pub fn trace(&self) -> &[DrawTrace] {
        &self.trace
    }

    /// Restart the run, keeping the same resolution.
    pub fn restart(&mut self) {
        let width = self.width;
        let height = self.height;
        *self = Self::new(width, height).expect("restarting a previously valid game");
    }

    /// Advance one fixed tick without rendering.
    pub fn step(&mut self, input: Input) {
        let dt = FIXED_DT;
        self.frame += 1;
        self.time += dt;
        self.invulnerable = (self.invulnerable - dt).max(0.0);
        self.flash = (self.flash - dt * 2.5).max(0.0);

        let steer = input.steer.clamp(-1.0, 1.0);
        if !self.game_over {
            self.ship_x = (self.ship_x + steer * 7.2 * dt).clamp(-4.5, 4.5);
        }
        let target_bank = -steer * 0.45;
        self.bank += (target_bank - self.bank) * (dt * 9.0).min(1.0);

        let target_speed = if self.game_over {
            2.0
        } else {
            11.0 + (self.distance * 0.02).min(9.0) + if input.boost { 2.5 } else { 0.0 }
        };
        self.speed += (target_speed - self.speed) * (dt * 2.5).min(1.0);
        self.distance += self.speed * dt;

        if !self.game_over {
            self.spawn_timer -= dt;
            if self.spawn_timer <= 0.0 {
                self.spawn();
                self.spawn_timer = 0.48 + self.rng.unit() * 0.25;
            }
        }

        if !self.game_over && self.frame % 3 == 0 && self.particles.len() < MAX_PARTICLES {
            let jitter = sin(self.time * 21.0) * 0.06;
            self.particles.push(Particle {
                position: Vec3::new(self.ship_x + jitter, SHIP_Y - 0.02, SHIP_Z + 1.0),
                velocity: Vec3::new(jitter * 0.5, 0.35, 2.2),
                life: 0.42,
                max_life: 0.42,
                size: 0.055,
                color: [0.35, 0.9, 1.0],
            });
        }

        let mut effects: Vec<(Vec3, [f32; 3], u32)> = Vec::new();
        for entity in &mut self.entities {
            entity.z += self.speed * dt;
            entity.phase += dt;
            if entity.z > SHIP_Z + 2.2 {
                entity.alive = false;
                continue;
            }
            if (entity.z - SHIP_Z).abs() > 0.9 {
                continue;
            }
            let dx = (entity.x - self.ship_x).abs();
            let dy = (entity.y - self.ship_y).abs();
            match entity.kind {
                EntityKind::Crystal => {
                    if dx < 0.85 && dy < 1.1 {
                        entity.alive = false;
                        self.score = self.score.saturating_add(100);
                        self.crystals += 1;
                        effects.push((Vec3::new(entity.x, entity.y, entity.z), [0.4, 1.0, 1.0], 14));
                    }
                }
                EntityKind::Obstacle => {
                    if dx < 0.72 && dy < 0.95 && self.invulnerable <= 0.0 {
                        entity.alive = false;
                        self.hull -= 1;
                        self.hits += 1;
                        self.invulnerable = 1.4;
                        self.flash = 1.0;
                        self.score = self.score.saturating_sub(75);
                        effects.push((Vec3::new(entity.x, entity.y, entity.z), [1.0, 0.35, 0.2], 18));
                        if self.hull <= 0 {
                            self.game_over = true;
                        }
                    }
                }
            }
        }
        self.entities.retain(|entity| entity.alive);

        for (origin, color, count) in effects {
            self.burst(origin, color, count);
        }
        self.update_particles(dt);
    }

    fn spawn(&mut self) {
        let lane = LANES[(self.rng.next() % LANES.len() as u32) as usize];
        let kind = if self.rng.unit() < 0.52 {
            EntityKind::Crystal
        } else {
            EntityKind::Obstacle
        };
        let phase = self.rng.unit() * std::f32::consts::TAU;
        self.entities.push(Entity {
            kind,
            x: lane,
            y: if kind == EntityKind::Crystal {
                0.55
            } else {
                0.35
            },
            z: SPAWN_Z,
            phase,
            alive: true,
        });
        // Occasionally place a second crystal one lane over to form an arc.
        if kind == EntityKind::Crystal && self.rng.unit() < 0.3 {
            let shift = if lane < 0.0 { 1.85 } else { -1.85 };
            self.entities.push(Entity {
                kind,
                x: (lane + shift).clamp(-4.2, 4.2),
                y: 0.55,
                z: SPAWN_Z - 2.0,
                phase: phase + 1.7,
                alive: true,
            });
        }
    }

    fn burst(&mut self, origin: Vec3, color: [f32; 3], count: u32) {
        for index in 0..count {
            if self.particles.len() >= MAX_PARTICLES {
                break;
            }
            let angle = index as f32 * 0.523_598_8 + (self.rng.unit() - 0.5) * 0.4;
            let speed = 1.4 + (index % 4) as f32 * 0.55;
            let life = 0.55 + (index % 5) as f32 * 0.09;
            self.particles.push(Particle {
                position: origin + Vec3::new(0.0, 0.0, 0.05),
                velocity: Vec3::new(cos(angle) * speed, sin(angle) * speed + 0.6, 0.4),
                life,
                max_life: life,
                size: 0.06 + (index % 3) as f32 * 0.03,
                color,
            });
        }
    }

    fn update_particles(&mut self, dt: f32) {
        for particle in &mut self.particles {
            particle.life -= dt;
            particle.velocity.y -= 5.2 * dt;
            particle.position += particle.velocity * dt;
        }
        self.particles.retain(|particle| particle.life > 0.0);
    }

    /// A deterministic scripted input sequence.
    pub fn scripted_input(frame: u64) -> Input {
        let block = (frame / 42) % 10;
        let steer = match block {
            0 | 1 => 1.0,
            3 | 4 => -1.0,
            6 => 0.65,
            7 => -0.65,
            9 => 0.35,
            _ => 0.0,
        };
        Input {
            steer,
            boost: frame % 240 < 36,
        }
    }

    /// Step, render and return the frame hash.
    pub fn advance(&mut self, input: Input) -> Result<u64, SceneError> {
        self.step(input);
        self.render()?;
        Ok(self.frame_hash())
    }

    /// Rebuild the command buffer and render one frame.
    pub fn render(&mut self) -> Result<RenderReport, SceneError> {
        let aspect = self.width as f32 / self.height.max(1) as f32;
        let shake = self.flash * 0.09;
        let camera = Camera::new(
            Vec3::new(
                self.ship_x * 0.32 + sin(self.time * 61.0) * shake,
                1.4 + cos(self.time * 47.0) * shake * 0.5,
                4.9,
            ),
            Vec3::new(self.ship_x * 0.62, 0.15, -7.0),
            std::f32::consts::FRAC_PI_3,
            0.1,
            170.0,
        );
        let view_projection = camera.view_projection(aspect);

        let mut commands = photon_scene::CommandBuffer::new();
        commands.clear([5, 7, 14, 255], 1.0, 0);

        // Ground plane with a scrolling grid.
        let ground_mvp = view_projection * Mat4::translation(Vec3::new(0.0, -2.0, -58.0));
        let scroll = (self.distance * 0.14) % 1.0;
        commands.draw(
            DrawCall::new(self.assets.ground, self.assets.textured_program)
                .with_label("arena floor")
                .with_uniform("u_mvp", Value::from_mat4(ground_mvp))
                .with_uniform("u_uv_scale", Value::vec2(10.0, 48.0))
                .with_uniform("u_uv_offset", Value::vec2(0.0, scroll))
                .with_uniform("u_tint", Value::vec4(0.62, 0.78, 0.9, 1.0)),
        );

        // Two long walls frame the lane.
        for (side, label) in [(-1.0f32, "arena wall left"), (1.0f32, "arena wall right")] {
            let model = Mat4::translation(Vec3::new(side * 9.2, 3.4, -60.0))
                * Mat4::scale(Vec3::new(1.5, 12.0, 170.0));
            commands.draw(
                DrawCall::new(self.assets.wall, self.assets.textured_program)
                    .with_label(label)
                    .with_uniform("u_mvp", Value::from_mat4(view_projection * model))
                    .with_uniform("u_uv_scale", Value::vec2(4.0, 40.0))
                    .with_uniform("u_uv_offset", Value::vec2(0.0, scroll))
                    .with_uniform("u_tint", Value::vec4(0.32, 0.44, 0.6, 1.0)),
            );
        }

        // Player ship.
        let bob = sin(self.time * 3.4) * 0.04;
        let ship_model = Mat4::translation(Vec3::new(self.ship_x, SHIP_Y + bob, SHIP_Z))
            * Mat4::rotation_z(self.bank)
            * Mat4::scale(Vec3::new(1.35, 1.35, 1.35));
        let blink = if self.invulnerable > 0.0 && (self.time * 14.0) as u32 % 2 == 0 {
            0.35
        } else {
            1.0
        };
        commands.draw(
            DrawCall::new(self.assets.ship, self.assets.color_program)
                .with_label("player ship")
                .with_uniform("u_mvp", Value::from_mat4(view_projection * ship_model))
                .with_uniform("u_tint", Value::vec4(blink, blink, blink, 1.0))
                .with_uniform("u_glow", Value::float(0.3)),
        );

        for (index, entity) in self.entities.iter().enumerate() {
            let model = match entity.kind {
                EntityKind::Crystal => {
                    Mat4::translation(Vec3::new(entity.x, entity.y, entity.z))
                        * Mat4::rotation_y(self.time * 2.4 + entity.phase)
                        * Mat4::rotation_x(0.45)
                        * Mat4::scale(Vec3::new(0.62, 0.78, 0.62))
                }
                EntityKind::Obstacle => {
                    Mat4::translation(Vec3::new(entity.x, entity.y, entity.z))
                        * Mat4::rotation_y(self.time * 0.9 + entity.phase)
                        * Mat4::rotation_x(entity.phase * 0.7)
                        * Mat4::scale(Vec3::new(0.72, 0.72, 0.72))
                }
            };
            let (mesh, tint, glow) = match entity.kind {
                EntityKind::Crystal => {
                    (self.assets.crystal, Value::vec4(0.75, 1.0, 1.0, 1.0), 1.0)
                }
                EntityKind::Obstacle => {
                    (self.assets.obstacle, Value::vec4(1.0, 0.72, 0.65, 1.0), 0.04)
                }
            };
            commands.draw(
                DrawCall::new(mesh, self.assets.color_program)
                    .with_label(format!("{} {index}", entity.kind.name()))
                    .with_uniform("u_mvp", Value::from_mat4(view_projection * model))
                    .with_uniform("u_tint", tint)
                    .with_uniform("u_glow", Value::float(glow)),
            );
        }

        for (index, particle) in self.particles.iter().take(MAX_PARTICLES).enumerate() {
            let fade = (particle.life / particle.max_life).clamp(0.0, 1.0);
            let size = particle.size * (0.4 + 0.6 * fade);
            let model = Mat4::translation(particle.position) * Mat4::scale(Vec3::new(size, size, size));
            commands.draw(
                DrawCall::new(self.assets.particle, self.assets.color_program)
                    .with_label(format!("particle {index}"))
                    .with_uniform("u_mvp", Value::from_mat4(view_projection * model))
                    .with_uniform(
                        "u_tint",
                        Value::vec4(
                            particle.color[0] * fade,
                            particle.color[1] * fade,
                            particle.color[2] * fade,
                            1.0,
                        ),
                    )
                    .with_uniform("u_glow", Value::float(1.2)),
            );
        }

        // HUD overlay.
        let hud = self.build_hud();
        self.scene.meshes[self.assets.hud] = hud;
        let mut hud_state = PipelineState::for_framebuffer(self.width, self.height);
        hud_state.depth.test = false;
        hud_state.depth.write = false;
        hud_state.blend = BlendMode::Alpha;
        commands.draw(
            DrawCall::new(self.assets.hud, self.assets.hud_program)
                .with_label("hud")
                .with_state(hud_state)
                .with_uniform("u_screen", Value::vec2(self.width as f32, self.height as f32)),
        );

        self.scene.commands = commands;
        let (report, trace) = self.scene.render_with_trace(&mut self.framebuffer)?;
        self.report = report;
        self.trace = trace;
        Ok(report)
    }

    fn build_hud(&self) -> photon_scene::Mesh {
        let font = &self.font;
        let mut hud = HudMesh::new(font);
        let width = self.width as i32;
        let height = self.height as i32;

        hud.panel(0, 0, width, 25, [0.02, 0.04, 0.07, 0.78]);
        hud.panel(0, height - 17, width, 17, [0.02, 0.04, 0.07, 0.72]);

        hud.text(
            font,
            7,
            4,
            2,
            "PHOTON RUN",
            [0.45, 0.95, 1.0, 1.0],
        );
        let score = format!("SCORE {:06}", self.score);
        hud.text(
            font,
            7,
            18,
            1,
            &score,
            [0.82, 0.92, 1.0, 1.0],
        );

        let hull = format!("HULL {}", self.hull.max(0));
        let hull_width = font.text_width(&hull, 2) as i32;
        hud.text(
            font,
            width - 7 - hull_width,
            6,
            2,
            &hull,
            if self.hull <= 1 {
                [1.0, 0.45, 0.4, 1.0]
            } else {
                [0.55, 1.0, 0.8, 1.0]
            },
        );

        let distance = format!("DIST {:04} M", self.distance.max(0.0) as u32);
        hud.text(font, 7, height - 13, 1, &distance, [0.7, 0.85, 1.0, 1.0]);
        let speed = format!("SPEED {:02}", self.speed.max(0.0) as u32);
        let speed_width = font.text_width(&speed, 1) as i32;
        hud.text(
            font,
            width - 7 - speed_width,
            height - 13,
            1,
            &speed,
            [0.7, 0.85, 1.0, 1.0],
        );

        if self.game_over {
            hud.panel(0, height / 2 - 20, width, 40, [0.05, 0.02, 0.03, 0.82]);
            hud.centered_text(
                font,
                width / 2,
                height / 2 - 16,
                3,
                "GAME OVER",
                [1.0, 0.42, 0.38, 1.0],
            );
            let summary = format!("SCORE {}  CRYSTALS {}", self.score, self.crystals);
            hud.centered_text(
                font,
                width / 2,
                height / 2 + 8,
                1,
                &summary,
                [0.95, 0.9, 0.85, 1.0],
            );
        }

        hud.build()
    }

    /// A deterministic hash of the simulation state, including every entity
    /// and particle lane.
    pub fn state_hash(&self) -> u64 {
        let mut hash = 0xCBF2_9CE4_8422_2325u64;
        let mut mix = |value: u64| {
            hash ^= value;
            hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
        };
        mix(self.frame);
        mix(self.time.to_bits() as u64);
        mix(self.score as u64);
        mix(self.hull as u64);
        mix(self.game_over as u64);
        mix(self.distance.to_bits() as u64);
        mix(self.speed.to_bits() as u64);
        mix(self.ship_x.to_bits() as u64);
        mix(self.ship_y.to_bits() as u64);
        mix(self.bank.to_bits() as u64);
        mix(self.invulnerable.to_bits() as u64);
        mix(self.crystals as u64);
        mix(self.hits as u64);
        mix(self.entities.len() as u64);
        for entity in &self.entities {
            mix(entity.x.to_bits() as u64);
            mix(entity.y.to_bits() as u64);
            mix(entity.z.to_bits() as u64);
            mix(entity.phase.to_bits() as u64);
            mix(match entity.kind {
                EntityKind::Crystal => 1,
                EntityKind::Obstacle => 2,
            });
        }
        mix(self.particles.len() as u64);
        for particle in &self.particles {
            mix(particle.position.x.to_bits() as u64);
            mix(particle.position.y.to_bits() as u64);
            mix(particle.position.z.to_bits() as u64);
            mix(particle.life.to_bits() as u64);
        }
        hash
    }

    /// A deterministic hash of the color buffer, depth buffer and simulation
    /// state.
    pub fn frame_hash(&self) -> u64 {
        let mut hash = self.framebuffer.color_hash()
            ^ self.framebuffer.depth_hash().rotate_left(17)
            ^ self.state_hash().rotate_left(31);
        hash ^= hash >> 33;
        hash = hash.wrapping_mul(0xff51_afd7_ed55_8ccd);
        hash ^= hash >> 33;
        hash
    }

    /// Run the scripted demo for `frames` fixed ticks and return frame hashes.
    pub fn run_script(frames: u64) -> Result<Vec<u64>, SceneError> {
        let mut game = Self::default_size()?;
        let mut hashes = Vec::with_capacity(frames as usize);
        for frame in 0..frames {
            hashes.push(game.advance(Self::scripted_input(frame))?);
        }
        Ok(hashes)
    }
}

/// A small deterministic xorshift generator.
#[derive(Clone, Debug)]
struct Rng(u32);

impl Rng {
    fn new(seed: u32) -> Self {
        Self(seed | 1)
    }

    fn next(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }

    fn unit(&mut self) -> f32 {
        (self.next() >> 8) as f32 / 16_777_216.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scripted_runs_are_identical() {
        let mut a = Game::default_size().unwrap();
        let mut b = Game::default_size().unwrap();
        let mut hashes = Vec::new();
        for frame in 0..6 {
            let input = Game::scripted_input(frame);
            let hash_a = a.advance(input).unwrap();
            let hash_b = b.advance(input).unwrap();
            assert_eq!(hash_a, hash_b, "frame {frame}");
            hashes.push(hash_a);
        }
        assert_eq!(a.score, b.score);
        assert_eq!(a.hull, b.hull);
        assert_eq!(a.ship_x.to_bits(), b.ship_x.to_bits());
        assert_eq!(a.entities.len(), b.entities.len());
        assert!(hashes.windows(2).any(|pair| pair[0] != pair[1]));
        // The HUD and the world both produced fragments.
        assert!(a.report.draws >= 5);
        assert_eq!(a.trace().len() as u64, a.report.draws);
        assert!(a.trace().iter().any(|row| row.label == "hud"));
        assert!(a.trace().iter().any(|row| row.label == "player ship"));
    }

    #[test]
    fn collision_and_pickup_update_state() {
        let mut game = Game::default_size().unwrap();
        game.entities.clear();
        game.particles.clear();
        game.entities.push(Entity {
            kind: EntityKind::Crystal,
            x: game.ship_x,
            y: SHIP_Y,
            z: SHIP_Z,
            phase: 0.0,
            alive: true,
        });
        game.step(Input::default());
        assert_eq!(game.score, 100);
        assert_eq!(game.crystals, 1);
        assert!(game.particles.len() >= 12);

        let mut game = Game::default_size().unwrap();
        game.entities.clear();
        game.particles.clear();
        game.entities.push(Entity {
            kind: EntityKind::Obstacle,
            x: game.ship_x,
            y: SHIP_Y,
            z: SHIP_Z,
            phase: 0.0,
            alive: true,
        });
        game.step(Input::default());
        assert_eq!(game.hull, 2);
        assert_eq!(game.hits, 1);
        assert!(game.flash > 0.0);
        assert_eq!(game.entities.len(), 0);
    }

    #[test]
    fn fixed_step_is_exactly_sixty_hertz() {
        let mut game = Game::default_size().unwrap();
        for _ in 0..60 {
            game.step(Input::default());
        }
        assert_eq!(game.frame, 60);
        assert!((game.time - 1.0).abs() < 1e-5);
    }

    #[test]
    fn script_runner_is_reproducible() {
        assert_eq!(Game::run_script(2).unwrap(), Game::run_script(2).unwrap());
    }

    #[test]
    fn thirty_seconds_of_simulation_is_deterministic() {
        let mut a = Game::default_size().unwrap();
        let mut b = Game::default_size().unwrap();
        for frame in 0..1800 {
            let input = Game::scripted_input(frame);
            a.step(input);
            b.step(input);
            assert_eq!(a.state_hash(), b.state_hash(), "tick {frame}");
        }
        assert!(a.frame == 1800);
        assert!(a.crystals > 0 || a.hits > 0, "the script should encounter objects");
    }
}
