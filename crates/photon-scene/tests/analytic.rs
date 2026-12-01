//! 50 analytic showcase scenes rendered through the full GPU pipeline and the
//! independent AST + f64 oracle. Five mesh generators and five shading models
//! are crossed over two camera variants; every pixel must agree within one LSB.

use std::panic::{catch_unwind, AssertUnwindSafe};

use photon_raster::Framebuffer;
use photon_scene::reference::render_reference;
use photon_scene::showcase::{self, HEIGHT, SCENES, WIDTH};

#[test]
fn fifty_analytic_scenes_match_the_reference() {
    let mut total_mismatches = 0usize;
    for index in 0..SCENES {
        let result = catch_unwind(AssertUnwindSafe(|| check_scene(index)));
        match result {
            Ok(mismatches) => total_mismatches += mismatches,
            Err(payload) => {
                let message = if let Some(text) = payload.downcast_ref::<String>() {
                    text.clone()
                } else if let Some(text) = payload.downcast_ref::<&str>() {
                    (*text).to_string()
                } else {
                    "unknown panic".to_string()
                };
                panic!("analytic scene {index} failed: {message}");
            }
        }
    }
    assert_eq!(total_mismatches, 0);
}

/// Render one scene both ways and return the number of pixels that differ by
/// more than one LSB.
fn check_scene(index: usize) -> usize {
    let (scene, program_index) = showcase::scene(index).expect("scene builds");
    let mut framebuffer = Framebuffer::new(WIDTH, HEIGHT).expect("framebuffer");
    let first = scene.render(&mut framebuffer).expect("gpu render");

    let mut again = Framebuffer::new(WIDTH, HEIGHT).expect("framebuffer");
    let second = scene.render(&mut again).expect("second gpu render");
    assert_eq!(first, second, "scene {index}: report is not deterministic");
    assert_eq!(
        framebuffer.color_hash(),
        again.color_hash(),
        "scene {index}: framebuffer is not deterministic"
    );

    let reference = render_reference(&scene, &framebuffer).expect("reference render");
    let covered = reference.covered.iter().filter(|covered| **covered).count();
    assert!(
        covered > (WIDTH * HEIGHT / 24) as usize,
        "scene {index}: only {covered} pixels were shaded"
    );
    let difference = reference.difference(&framebuffer, 1);
    let allowed = (WIDTH as usize * HEIGHT as usize) / 100;
    assert!(
        difference.different as usize <= allowed,
        "scene {index} (program {program_index}): {} pixels differ by more than 1 LSB \
         (worst channel delta {}, allowed {allowed})",
        difference.different,
        difference.max_channel
    );
    difference.different as usize
}
