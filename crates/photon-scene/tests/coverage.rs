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

