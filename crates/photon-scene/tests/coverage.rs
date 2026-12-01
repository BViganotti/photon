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

// @@TEST mesh_generators_and_default_attributes
#[test]
fn mesh_generators_and_default_attributes() {
    assert_eq!(Mesh::plane(2.0, 2.0, 2, 2).unwrap().triangle_count(), 8);
    assert_eq!(Mesh::cube(2.0).unwrap().triangle_count(), 12);
    assert_eq!(Mesh::sphere(1.0, 8, 4).unwrap().triangle_count(), 64);
    assert_eq!(Mesh::cone(1.0, 2.0, 8).unwrap().triangle_count(), 16);
    assert_eq!(Mesh::torus(1.0, 0.25, 8, 4).unwrap().triangle_count(), 64);
    let mesh = Mesh::default();
    assert_eq!(mesh.normal(0), Vec3::Y);
    assert_eq!(mesh.uv(0), photon_math::Vec2::ZERO);
    assert_eq!(mesh.color(0), photon_math::Vec4::ONE);
    assert_eq!(mesh.position(0), Vec3::ZERO);
}

// @@TEST camera_target_projects_to_the_center
#[test]
fn camera_target_projects_to_the_center() {
    let camera = Camera::new(
        Vec3::new(2.0, 1.5, 5.0),
        Vec3::new(-1.0, 0.0, -2.0),
        50.0f32.to_radians(),
        0.1,
        100.0,
    );
    let clip = camera
        .view_projection(1.7)
        .mul_vec4(photon_math::Vec4::new(-1.0, 0.0, -2.0, 1.0));
    let ndc = clip.perspective_divide();
    assert!(ndc.x.abs() < 1e-4 && ndc.y.abs() < 1e-4, "{ndc:?}");
    let moved = camera.mvp(Mat4::translation(Vec3::new(0.0, 1.0, 0.0)), 1.7);
    let other = moved.mul_vec4(photon_math::Vec4::new(-1.0, 0.0, -2.0, 1.0));
    assert!(other.y > clip.y, "translation should move up in NDC");
}

// @@TEST showcase_render_is_deterministic
#[test]
fn showcase_render_is_deterministic() {
    let (scene, _) = showcase::scene(7).expect("scene");
    let mut first = Framebuffer::new(WIDTH, HEIGHT).unwrap();
    let mut second = Framebuffer::new(WIDTH, HEIGHT).unwrap();
    let a = scene.render(&mut first).unwrap();
    let b = scene.render(&mut second).unwrap();
    assert_eq!(a, b);
    assert_eq!(first.color_hash(), second.color_hash());
    assert!(a.stats.fragments > 100);
}

// @@TEST reference_blending_matches_the_gpu
#[test]
fn reference_blending_matches_the_gpu() {
    let (scene, _) = showcase::scene(0).expect("blended scene");
    let mut framebuffer = Framebuffer::new(WIDTH, HEIGHT).unwrap();
    scene.render(&mut framebuffer).unwrap();
    let reference = render_reference(&scene, &framebuffer).expect("reference");
    let difference = reference.difference(&framebuffer, 1);
    assert!(
        difference.different <= 2,
        "{} pixels differ (max {})",
        difference.different,
        difference.max_channel
    );
    assert!(reference.shaded > 100);
}

// @@TEST reference_rejects_stencil_instead_of_approximating
#[test]
fn reference_rejects_stencil_instead_of_approximating() {
    let (mut scene, _) = showcase::scene(0).expect("scene");
    for command in &mut scene.commands.commands {
        if let Command::Draw(call) = command {
            call.state.stencil.enabled = true;
        }
    }
    let framebuffer = Framebuffer::new(WIDTH, HEIGHT).unwrap();
    let error = render_reference(&scene, &framebuffer).unwrap_err();
    assert!(matches!(error, SceneError::Unsupported(_)), "{error}");
}

// @@TEST provenance_identifies_the_showcase_draw
#[test]
fn provenance_identifies_the_showcase_draw() {
    let (scene, _) = showcase::scene(4).expect("scene");
    let mut framebuffer = Framebuffer::new(WIDTH, HEIGHT).unwrap();
    let result = scene.render_with_provenance(&mut framebuffer).unwrap();
    assert_eq!(result.provenance.len(), (WIDTH * HEIGHT) as usize);
    let record = result
        .provenance
        .iter()
        .flatten()
        .next()
        .expect("some covered pixel");
    assert_eq!(record.draw, 0);
    assert_eq!(result.trace.len(), 1);
    assert!(record.triangle < result.trace[0].report.stats.triangles_submitted as u32);
}
