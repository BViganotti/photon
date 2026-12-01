//! Public-API coverage for the deterministic game.

use photon_demo::{Game, Input, DEFAULT_HEIGHT, DEFAULT_WIDTH, FIXED_DT};

fn fresh() -> Game {
    Game::default_size().expect("game")
}

// @@TEST default_size_and_fixed_step
#[test]
fn default_size_and_fixed_step() {
    let mut game = fresh();
    assert_eq!(game.width, DEFAULT_WIDTH);
    assert_eq!(game.height, DEFAULT_HEIGHT);
    assert_eq!((game.width, game.height), (320, 200));
    for _ in 0..60 {
        game.step(Input::default());
    }
    assert_eq!(game.frame, 60);
    assert!((game.time - 1.0).abs() < 1e-5);
    assert!((game.time - 60.0 * FIXED_DT).abs() < 1e-5);
}

// @@TEST restart_returns_to_a_fresh_run
#[test]
fn restart_returns_to_a_fresh_run() {
    let mut game = fresh();
    for _ in 0..120 {
        game.step(Game::scripted_input(game.frame));
    }
    assert!(game.distance > 0.0);
    game.restart();
    assert_eq!(game.frame, 0);
    assert_eq!(game.score, 0);
    assert_eq!(game.hull, 3);
    assert_eq!(game.distance, 0.0);
    assert!(!game.game_over);
    assert_eq!(game.entities.len(), 6, "prewarmed entities are restored");
}

// @@TEST scripted_input_exercises_both_directions_and_boost
#[test]
fn scripted_input_exercises_both_directions_and_boost() {
    let mut left = false;
    let mut right = false;
    let mut boost = false;
    for frame in 0..600 {
        let input = Game::scripted_input(frame);
        left |= input.steer < 0.0;
        right |= input.steer > 0.0;
        boost |= input.boost;
    }
    assert!(left && right, "the script must steer both ways");
    assert!(boost, "the script must boost");
    let idle = Game::scripted_input(600 * 2);
    assert_eq!(idle.steer, 0.0);
}

// @@TEST three_obstacle_hits_end_the_run
#[test]
fn three_obstacle_hits_end_the_run() {
    let mut game = fresh();
    game.entities.clear();
    game.particles.clear();
    for hit in 0..3 {
        game.invulnerable = 0.0;
        game.entities.push(photon_demo::Entity {
            kind: photon_demo::EntityKind::Obstacle,
            x: game.ship_x,
            y: game.ship_y,
            z: 0.45,
            phase: 0.0,
            alive: true,
        });
        game.step(Input::default());
        assert_eq!(game.hits, hit + 1);
    }
    assert_eq!(game.hull, 0);
    assert!(game.game_over);
}

// @@TEST particles_stay_bounded
#[test]
fn particles_stay_bounded() {
    let mut game = fresh();
    for _ in 0..600 {
        game.step(Game::scripted_input(game.frame));
    }
    assert!(game.particles.len() <= 96, "{}", game.particles.len());
    assert!(game.frame == 600);
}

// @@TEST hud_is_the_last_draw_in_a_rendered_frame
#[test]
fn hud_is_the_last_draw_in_a_rendered_frame() {
    let mut game = fresh();
    let report = game.render().expect("render");
    assert!(report.draws >= 5);
    assert_eq!(game.trace().len() as u64, report.draws);
    assert_eq!(game.trace().last().map(|row| row.label.as_str()), Some("hud"));
    assert_eq!(game.framebuffer().width(), 320);
    assert_eq!(game.framebuffer().height(), 200);
    assert!(report.stats.fragments > 10_000);
}

// @@TEST state_hashes_repeat_and_change_with_input
#[test]
fn state_hashes_repeat_and_change_with_input() {
    let mut a = fresh();
    let mut b = fresh();
    assert_eq!(a.state_hash(), b.state_hash());
    a.step(Input::steer(0.5));
    b.step(Input::steer(0.5));
    assert_eq!(a.state_hash(), b.state_hash());
    assert_ne!(a.state_hash(), fresh().state_hash());
    a.step(Input::steer(-0.5));
    b.step(Input::steer(0.5));
    assert_ne!(a.state_hash(), b.state_hash());
}
