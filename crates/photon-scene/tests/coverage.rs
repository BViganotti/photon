//! Public-API coverage for resources, showcase scenes, camera and oracle.

use photon_math::{Mat4, Vec3};
use photon_raster::Framebuffer;
use photon_scene::reference::render_reference;
use photon_scene::showcase::{self, HEIGHT, SCENES, WIDTH};
use photon_scene::{
    Camera, Command, FilterMode, Mesh, SceneError, Texture2D, WrapMode,
};

// @@TEST every_showcase_scene_builds_and_validates
#[test]
fn every_showcase_scene_builds_and_validates() {
    assert_eq!(SCENES, 50);
    for index in 0..SCENES {
        let (scene, program) = showcase::scene(index).expect("scene");
        scene.validate().expect("validate");
        assert!(!scene.meshes.is_empty());
        assert!(program < scene.programs.len());
        assert_eq!(scene.commands.len(), 2);
    }
}

// @@TEST texture_mips_and_wrap_modes
#[test]
fn texture_mips_and_wrap_modes() {
    let texture = Texture2D::checker(8, 4, [255, 0, 0, 255], [0, 0, 255, 255])
        .expect("checker")
        .with_filter(FilterMode::Nearest);
    assert_eq!(texture.levels(), 4);
    assert_eq!(texture.width(), 8);
    assert_eq!(texture.image().width(), 8);
    let repeat = texture.clone().with_wrap(WrapMode::Repeat);
    assert_eq!(repeat.sample(1.05, 0.05, None), repeat.sample(0.05, 0.05, None));
    let clamp = texture.clone().with_wrap(WrapMode::Clamp);
    assert_eq!(clamp.sample(9.0, 0.5, None), clamp.sample(0.95, 0.5, None));
    let mirror = texture.with_wrap(WrapMode::Mirror);
    assert_eq!(mirror.sample(1.05, 0.05, None), mirror.sample(0.95, 0.05, None));
    let bilinear = Texture2D::solid(2, 2, [100, 100, 100, 255])
        .unwrap()
        .with_filter(FilterMode::Linear);
    assert_eq!(
        bilinear.sample(0.5, 0.5, None),
        [100.0 / 255.0, 100.0 / 255.0, 100.0 / 255.0, 1.0]
    );
}

