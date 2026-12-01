//! Procedural meshes, textures, shaders and program bindings for Photon Run.

use photon_image::ImageError;
use photon_math::{Vec2, Vec3, Vec4};
use photon_scene::{
    FilterMode, Mesh, MeshBuilder, Program, Scene, SceneError, Texture2D, WrapMode,
};

use crate::font::Font;

/// World texture vertex shader.
pub const TEXTURED_VERTEX: &str = r#"
    attribute vec3 a_position;
    attribute vec3 a_normal;
    attribute vec2 a_uv;
    uniform mat4 u_mvp;
    varying vec2 v_uv;
    varying vec3 v_normal;
    void main() {
        v_uv = a_uv;
        v_normal = a_normal;
        gl_Position = u_mvp * vec4(a_position, 1.0);
    }
"#;

/// World texture fragment shader with UV scroll and simple directional light.
pub const TEXTURED_FRAGMENT: &str = r#"
    uniform sampler2D u_tex;
    uniform vec2 u_uv_scale;
    uniform vec2 u_uv_offset;
    uniform vec4 u_tint;
    varying vec2 v_uv;
    varying vec3 v_normal;
    void main() {
        vec4 texel = texture(u_tex, v_uv * u_uv_scale + u_uv_offset);
        float light = 0.6 + 0.4 * max(dot(normalize(v_normal), normalize(vec3(0.2, 1.0, 0.35))), 0.0);
        gl_FragColor = vec4(texel.rgb * u_tint.rgb * light, texel.a * u_tint.a);
    }
"#;

/// Vertex-colored shader used by the ship, crystals, obstacles and particles.
pub const COLOR_VERTEX: &str = r#"
    attribute vec3 a_position;
    attribute vec3 a_normal;
    attribute vec4 a_color;
    uniform mat4 u_mvp;
    varying vec3 v_normal;
    varying vec4 v_color;
    void main() {
        v_normal = a_normal;
        v_color = a_color;
        gl_Position = u_mvp * vec4(a_position, 1.0);
    }
"#;

/// Fragment shader with diffuse lighting plus an emissive glow term.
pub const COLOR_FRAGMENT: &str = r#"
    uniform vec4 u_tint;
    uniform float u_glow;
    varying vec3 v_normal;
    varying vec4 v_color;
    void main() {
        float diffuse = max(dot(normalize(v_normal), normalize(vec3(0.35, 1.0, 0.2))), 0.0);
        vec3 lit = v_color.rgb * (0.42 + 0.58 * diffuse) + v_color.rgb * u_glow;
        gl_FragColor = vec4(lit, v_color.a) * u_tint;
    }
"#;

/// HUD vertex shader mapping pixel coordinates to clip space (y down).
pub const HUD_VERTEX: &str = r#"
    attribute vec3 a_position;
    attribute vec2 a_uv;
    attribute vec4 a_color;
    uniform vec2 u_screen;
    varying vec2 v_uv;
    varying vec4 v_color;
    void main() {
        v_uv = a_uv;
        v_color = a_color;
        vec2 ndc = a_position.xy / u_screen * 2.0 - 1.0;
        gl_Position = vec4(ndc.x, -ndc.y, 0.0, 1.0);
    }
"#;

/// HUD fragment shader: texture times vertex color.
pub const HUD_FRAGMENT: &str = r#"
    uniform sampler2D u_font;
    varying vec2 v_uv;
    varying vec4 v_color;
    void main() {
        gl_FragColor = texture(u_font, v_uv) * v_color;
    }
"#;

/// Scene indices for every shared resource.
#[derive(Clone, Debug)]
pub struct Assets {
    /// Textured world program.
    pub textured_program: usize,
    /// Vertex-colored world program.
    pub color_program: usize,
    /// HUD program.
    pub hud_program: usize,
    /// Ground plane.
    pub ground: usize,
    /// Long box used for the arena walls.
    pub wall: usize,
    /// The player ship.
    pub ship: usize,
    /// A collectible crystal.
    pub crystal: usize,
    /// An obstacle block.
    pub obstacle: usize,
    /// Unit cube used for particles.
    pub particle: usize,
    /// Dynamic HUD mesh.
    pub hud: usize,
    /// Shared grid texture.
    pub grid_texture: Texture2D,
}

/// Build programs, meshes and textures and register them in a scene.
pub fn install(scene: &mut Scene, font: &Font) -> Result<Assets, SceneError> {
    let grid = grid_texture().map_err(|error| SceneError::Texture(error.to_string()))?;

    let mut textured = Program::compile("world-textured", TEXTURED_VERTEX, TEXTURED_FRAGMENT)
        .map_err(|error| SceneError::BadProgram(error.to_string()))?;
    textured
        .set_texture("u_tex", grid.clone())
        .map_err(|error| SceneError::BadProgram(error.to_string()))?;
    textured.set_vec2("u_uv_scale", 1.0, 1.0)?;
    textured.set_vec2("u_uv_offset", 0.0, 0.0)?;
    textured.set_vec4("u_tint", 1.0, 1.0, 1.0, 1.0)?;

    let mut color = Program::compile("world-color", COLOR_VERTEX, COLOR_FRAGMENT)
        .map_err(|error| SceneError::BadProgram(error.to_string()))?;
    color.set_vec4("u_tint", 1.0, 1.0, 1.0, 1.0)?;
    color.set_float("u_glow", 0.0)?;

    let mut hud = Program::compile("hud", HUD_VERTEX, HUD_FRAGMENT)
        .map_err(|error| SceneError::BadProgram(error.to_string()))?;
    hud.set_texture("u_font", font.texture().clone())
        .map_err(|error| SceneError::BadProgram(error.to_string()))?;
    hud.set_vec2("u_screen", 1.0, 1.0)?;

    let ground = scene.add_mesh(
        Mesh::plane(34.0, 170.0, 8, 24)
            .map_err(|error| SceneError::BadMesh(error.to_string()))?,
    );
    let wall = scene.add_mesh(
        Mesh::cube(1.0).map_err(|error| SceneError::BadMesh(error.to_string()))?,
    );
    let ship = scene.add_mesh(ship_mesh());
    let crystal = scene.add_mesh(crystal_mesh());
    let obstacle = scene.add_mesh(obstacle_mesh());
    let particle = scene.add_mesh(
        Mesh::cube(1.0).map_err(|error| SceneError::BadMesh(error.to_string()))?,
    );
    let hud_mesh = scene.add_mesh(Mesh::default());

    let textured_program = scene.add_program(textured);
    let color_program = scene.add_program(color);
    let hud_program = scene.add_program(hud);

    Ok(Assets {
        textured_program,
        color_program,
        hud_program,
        ground,
        wall,
        ship,
        crystal,
        obstacle,
        particle,
        hud: hud_mesh,
        grid_texture: grid,
    })
}

/// A 32x32 dark grid tile with cyan seams.
pub fn grid_texture() -> Result<Texture2D, ImageError> {
    Texture2D::from_fn(32, 32, |u, v| {
        let x = (u * 32.0) as u32;
        let y = (v * 32.0) as u32;
        let major_x = x % 8 == 0;
        let major_y = y % 8 == 0;
        let minor = x % 4 == 0 || y % 4 == 0;
        if major_x && major_y {
            [70, 190, 210, 255]
        } else if major_x || major_y {
            [36, 92, 112, 255]
        } else if minor {
            [22, 34, 52, 255]
        } else {
            [12, 18, 30, 255]
        }
    })
    .map(|texture| {
        texture
            .with_filter(FilterMode::Nearest)
            .with_wrap(WrapMode::Repeat)
    })
}

fn push_triangle(
    builder: &mut MeshBuilder,
    points: [Vec3; 3],
    colors: [[f32; 4]; 3],
    uvs: [Vec2; 3],
) {
    let normal = (points[1] - points[0])
        .cross(points[2] - points[0])
        .normalize();
    let base = builder.positions.len() as u32;
    for i in 0..3 {
        builder.vertex(
            points[i],
            normal,
            uvs[i],
            Vec4::new(colors[i][0], colors[i][1], colors[i][2], colors[i][3]),
        );
    }
    builder.triangle(base, base + 1, base + 2);
}

/// A faceted dart with a neon nose, amber wings and a blue tail.
pub fn ship_mesh() -> Mesh {
    let mut builder = MeshBuilder::default();
    let cyan = [0.45, 1.0, 1.0, 1.0];
    let blue = [0.22, 0.55, 0.95, 1.0];
    let amber = [1.0, 0.68, 0.2, 1.0];
    let nose = Vec3::new(0.0, 0.0, -1.15);
    let top = Vec3::new(0.0, 0.26, 0.18);
    let bottom = Vec3::new(0.0, -0.2, 0.18);
    let left = Vec3::new(-0.82, 0.0, 0.48);
    let right = Vec3::new(0.82, 0.0, 0.48);
    let tail = Vec3::new(0.0, 0.0, 0.82);
    let z = Vec2::ZERO;
    push_triangle(&mut builder, [nose, top, left], [cyan, cyan, amber], [z, z, z]);
    push_triangle(&mut builder, [nose, left, bottom], [cyan, amber, blue], [z, z, z]);
    push_triangle(&mut builder, [nose, bottom, right], [cyan, blue, amber], [z, z, z]);
    push_triangle(&mut builder, [nose, right, top], [cyan, amber, cyan], [z, z, z]);
    push_triangle(&mut builder, [tail, left, top], [blue, amber, blue], [z, z, z]);
    push_triangle(&mut builder, [tail, bottom, left], [blue, blue, amber], [z, z, z]);
    push_triangle(&mut builder, [tail, right, bottom], [blue, amber, blue], [z, z, z]);
    push_triangle(&mut builder, [tail, top, right], [blue, blue, amber], [z, z, z]);
    builder.build().expect("ship mesh")
}

/// A six-sided crystal with alternating faces.
pub fn crystal_mesh() -> Mesh {
    let mut builder = MeshBuilder::default();
    let top = Vec3::new(0.0, 0.9, 0.0);
    let bottom = Vec3::new(0.0, -0.9, 0.0);
    let ring = [
        Vec3::new(0.45, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 0.45),
        Vec3::new(-0.45, 0.0, 0.0),
        Vec3::new(0.0, 0.0, -0.45),
    ];
    let bright = [0.55, 1.0, 1.0, 1.0];
    let deep = [0.15, 0.55, 0.85, 1.0];
    let z = Vec2::ZERO;
    for i in 0..4 {
        let a = ring[i];
        let b = ring[(i + 1) % 4];
        let color = if i % 2 == 0 { bright } else { deep };
        push_triangle(&mut builder, [top, a, b], [color, color, color], [z, z, z]);
        push_triangle(
            &mut builder,
            [bottom, b, a],
            [deep, color, color],
            [z, z, z],
        );
    }
    builder.build().expect("crystal mesh")
}

/// A dark faceted cube with red warning tones.
pub fn obstacle_mesh() -> Mesh {
    let mut mesh = Mesh::cube(1.4).expect("obstacle cube");
    for (face, color) in mesh.colors.chunks_mut(4).enumerate() {
        let shade = if face % 2 == 0 {
            [0.55, 0.12, 0.18, 1.0]
        } else {
            [0.34, 0.08, 0.14, 1.0]
        };
        for entry in color {
            *entry = Vec4::new(shade[0], shade[1], shade[2], shade[3]);
        }
    }
    mesh
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn procedural_assets_are_valid() {
        let ship = ship_mesh();
        assert_eq!(ship.triangle_count(), 8);
        ship.validate().unwrap();
        let crystal = crystal_mesh();
        assert_eq!(crystal.triangle_count(), 8);
        crystal.validate().unwrap();
        let obstacle = obstacle_mesh();
        assert_eq!(obstacle.triangle_count(), 12);
        obstacle.validate().unwrap();
        let texture = grid_texture().unwrap();
        assert_eq!(texture.width(), 32);
        assert_eq!(texture.levels(), 6);
    }

    #[test]
    fn all_pipelines_compile() {
        let font = Font::new().unwrap();
        Program::compile("t", TEXTURED_VERTEX, TEXTURED_FRAGMENT).unwrap();
        Program::compile("c", COLOR_VERTEX, COLOR_FRAGMENT).unwrap();
        Program::compile("h", HUD_VERTEX, HUD_FRAGMENT).unwrap();
        let mut scene = Scene::new();
        let assets = install(&mut scene, &font).unwrap();
        assert_eq!(scene.meshes.len(), 7);
        assert_eq!(scene.programs.len(), 3);
        assert_eq!(assets.ground, 0);
        assert_eq!(assets.hud, 6);
    }
}
