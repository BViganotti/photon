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

