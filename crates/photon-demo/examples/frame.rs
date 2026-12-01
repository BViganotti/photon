//! Render one Photon Run frame and report timings. Development helper only.

use std::time::Instant;

use photon_demo::Game;

fn main() {
    let mut game = Game::default_size().expect("game");
    let compile = Instant::now();
    game.render().expect("first render");
    println!("first render: {:?}", compile.elapsed());

    let start = Instant::now();
    let frames: usize = std::env::args()
        .nth(1)
        .and_then(|value| value.parse().ok())
        .unwrap_or(10);
    for frame in 0..frames {
        game.step(Game::scripted_input(game.frame + 1));
        game.render().expect("render");
        if frame + 1 == frames {
            println!("score {} hull {} crystals {} hits {}", game.score, game.hull, game.crystals, game.hits);
        }
    }
    println!(
        "{frames} stepped frames: {:?} ({:?}/frame)",
        start.elapsed(),
        start.elapsed() / frames as u32
    );
    println!(
        "draws {}, triangles {}, fragments {}",
        game.report().draws,
        game.report().stats.triangles_submitted,
        game.report().stats.fragments
    );
    println!("frame hash {:016x}", game.frame_hash());

    let image = photon_image::Image::from_rgba(
        game.width,
        game.height,
        game.framebuffer().rgba(),
    )
    .expect("image");
    let path = std::env::temp_dir().join("photon-run.png");
    std::fs::write(&path, image.to_png()).expect("write png");
    println!("wrote {}", path.display());
}
