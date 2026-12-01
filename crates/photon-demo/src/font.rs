//! A 5x7 bitmap font with a generated atlas and a pixel-space HUD mesh builder.

use photon_image::{Image, ImageError};
use photon_math::{Vec2, Vec3, Vec4};
use photon_scene::{FilterMode, Mesh, MeshBuilder, Texture2D, WrapMode};

/// Glyph cell width in pixels.
pub const CELL_WIDTH: u32 = 5;
/// Glyph cell height in pixels.
pub const CELL_HEIGHT: u32 = 7;
/// Columns in the atlas.
const COLUMNS: u32 = 16;
/// Rows in the atlas (ASCII 32..=127).
const ROWS: u32 = 6;
/// Atlas width including one solid-white cell.
const ATLAS_WIDTH: u32 = COLUMNS * CELL_WIDTH + CELL_WIDTH;
/// Atlas height.
const ATLAS_HEIGHT: u32 = ROWS * CELL_HEIGHT;

/// A generated bitmap font atlas.
#[derive(Clone, Debug)]
pub struct Font {
    texture: Texture2D,
}

impl Font {
    /// Generate the atlas: one 5x7 cell per printable ASCII character plus a
    /// solid white cell used for panels and bars.
    pub fn new() -> Result<Self, ImageError> {
        let mut image = Image::new(ATLAS_WIDTH, ATLAS_HEIGHT)?;
        for code in 32u8..=127 {
            let glyph = glyph(code as char);
            let cell = (code as u32) - 32;
            let origin_x = (cell % COLUMNS) * CELL_WIDTH;
            let origin_y = (cell / COLUMNS) * CELL_HEIGHT;
            for (row, bits) in glyph.iter().enumerate() {
                for column in 0..CELL_WIDTH {
                    let mask = 1 << (CELL_WIDTH - 1 - column);
                    if bits & mask != 0 {
                        image.set_pixel(
                            origin_x + column,
                            origin_y + row as u32,
                            [235, 246, 255, 255],
                        );
                    }
                }
            }
        }
        // Solid white cell at the right edge.
        for y in 0..CELL_HEIGHT {
            for x in 0..CELL_WIDTH {
                image.set_pixel(
                    COLUMNS * CELL_WIDTH + x,
                    y,
                    [255, 255, 255, 255],
                );
            }
        }
        let texture = Texture2D::from_image(image)
            .with_filter(FilterMode::Nearest)
            .with_wrap(WrapMode::Clamp);
        Ok(Self { texture })
    }

    /// The font atlas.
    pub fn texture(&self) -> &Texture2D {
        &self.texture
    }

    /// Atlas size as `(width, height)`.
    pub fn atlas_size(&self) -> (u32, u32) {
        (ATLAS_WIDTH, ATLAS_HEIGHT)
    }

    /// UV rectangle of a character, as `[u0, v0, u1, v1]`.
    pub fn uv(&self, character: char) -> [f32; 4] {
        let code = character.to_ascii_uppercase() as u32;
        let cell = code.saturating_sub(32).min(95);
        let x = (cell % COLUMNS) * CELL_WIDTH;
        let y = (cell / COLUMNS) * CELL_HEIGHT;
        [
            x as f32 / ATLAS_WIDTH as f32,
            y as f32 / ATLAS_HEIGHT as f32,
            (x + CELL_WIDTH) as f32 / ATLAS_WIDTH as f32,
            (y + CELL_HEIGHT) as f32 / ATLAS_HEIGHT as f32,
        ]
    }

    /// UV rectangle of the solid white cell.
    pub fn white_uv(&self) -> [f32; 4] {
        let x = COLUMNS * CELL_WIDTH;
        [
            x as f32 / ATLAS_WIDTH as f32,
            0.0,
            (x + CELL_WIDTH) as f32 / ATLAS_WIDTH as f32,
            CELL_HEIGHT as f32 / ATLAS_HEIGHT as f32,
        ]
    }

    /// Width in pixels of a string at the given integer scale.
    pub fn text_width(&self, text: &str, scale: u32) -> u32 {
        let count = text.chars().count() as u32;
        if count == 0 {
            return 0;
        }
        (count * (CELL_WIDTH + 1) - 1) * scale
    }

    /// Height in pixels of a line at the given integer scale.
    pub fn text_height(&self, scale: u32) -> u32 {
        CELL_HEIGHT * scale
    }
}

/// Accumulates screen-space quads into a mesh for the HUD program.
pub struct HudMesh {
    builder: MeshBuilder,
    atlas_width: f32,
    atlas_height: f32,
}

impl HudMesh {
    /// A HUD mesh using the font's atlas dimensions.
    pub fn new(font: &Font) -> Self {
        let (width, height) = font.atlas_size();
        Self {
            builder: MeshBuilder::default(),
            atlas_width: width as f32,
            atlas_height: height as f32,
        }
    }

    /// Add a solid panel rectangle.
    pub fn panel(&mut self, x: i32, y: i32, width: i32, height: i32, color: [f32; 4]) {
        let uv = [
            80.0 / self.atlas_width,
            0.0,
            85.0 / self.atlas_width,
            7.0 / self.atlas_height,
        ];
        self.quad(x, y, width, height, uv, color);
    }

    /// Add one line of text and return its advance width in pixels.
    pub fn text(&mut self, font: &Font, x: i32, y: i32, scale: i32, text: &str, color: [f32; 4]) -> i32 {
        let scale = scale.max(1);
        let mut pen = x;
        for character in text.chars() {
            if character != ' ' {
                let uv = font.uv(character);
                self.quad(
                    pen,
                    y,
                    CELL_WIDTH as i32 * scale,
                    CELL_HEIGHT as i32 * scale,
                    uv,
                    color,
                );
            }
            pen += (CELL_WIDTH as i32 + 1) * scale;
        }
        pen - x - scale
    }

    /// Add centered text and return its advance width.
    pub fn centered_text(
        &mut self,
        font: &Font,
        center_x: i32,
        y: i32,
        scale: i32,
        text: &str,
        color: [f32; 4],
    ) -> i32 {
        let width = font.text_width(text, scale.max(1) as u32) as i32;
        self.text(font, center_x - width / 2, y, scale, text, color)
    }

    /// Add a quad in pixel coordinates with the top-left origin.
    pub fn quad(
        &mut self,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
        uv: [f32; 4],
        color: [f32; 4],
    ) {
        if width <= 0 || height <= 0 {
            return;
        }
        let (x0, y0) = (x as f32, y as f32);
        let (x1, y1) = ((x + width) as f32, (y + height) as f32);
        let [u0, v0, u1, v1] = uv;
        let corners = [
            (Vec2::new(x0, y0), Vec2::new(u0, v0)),
            (Vec2::new(x1, y0), Vec2::new(u1, v0)),
            (Vec2::new(x1, y1), Vec2::new(u1, v1)),
            (Vec2::new(x0, y1), Vec2::new(u0, v1)),
        ];
        let normal = Vec3::new(0.0, 0.0, 1.0);
        let color = Vec4::new(color[0], color[1], color[2], color[3]);
        let base = self.builder.positions.len() as u32;
        for (position, uv) in corners {
            self.builder.vertex(
                Vec3::new(position.x, position.y, 0.0),
                normal,
                uv,
                color,
            );
        }
        self.builder.quad(base, base + 1, base + 2, base + 3);
    }

    /// Finish the mesh.
    pub fn build(self) -> Mesh {
        Mesh {
            positions: self.builder.positions,
            normals: self.builder.normals,
            uvs: self.builder.uvs,
            colors: self.builder.colors,
            indices: self.builder.indices,
        }
    }
}

/// The 5x7 glyph patterns, most significant bit leftmost.
fn glyph(character: char) -> [u8; 7] {
    match character.to_ascii_uppercase() {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01111],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b00010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b10101, 0b01010],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        ':' => [0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00110, 0b00110],
        ',' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00110, 0b00110, 0b01100],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '_' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111],
        '/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
        '!' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00000, 0b00100],
        '?' => [0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b00000, 0b00100],
        '+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
        '%' => [0b11001, 0b11010, 0b00010, 0b00100, 0b01000, 0b01011, 0b10011],
        '<' => [0b00010, 0b00100, 0b01000, 0b10000, 0b01000, 0b00100, 0b00010],
        '>' => [0b01000, 0b00100, 0b00010, 0b00001, 0b00010, 0b00100, 0b01000],
        '=' => [0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000],
        '(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
        ')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
        '*' => [0b00000, 0b10101, 0b01110, 0b11111, 0b01110, 0b10101, 0b00000],
        _ => [0; 7],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atlas_contains_every_printable_character() {
        let font = Font::new().unwrap();
        assert_eq!(font.atlas_size(), (ATLAS_WIDTH, ATLAS_HEIGHT));
        for character in ['A', 'Z', '0', '9', ':', '-', '.', '?'] {
            let uv = font.uv(character);
            assert!(uv[0] >= 0.0 && uv[2] <= 1.0, "{character}: {uv:?}");
            assert!(uv[2] > uv[0] && uv[3] > uv[1]);
        }
        assert!(font.text_width("PHOTON", 2) > 0);
        assert_eq!(font.text_width("", 1), 0);
    }

    #[test]
    fn hud_mesh_has_a_quad_per_visible_glyph() {
        let font = Font::new().unwrap();
        let mut hud = HudMesh::new(&font);
        hud.panel(0, 0, 10, 10, [0.0, 0.0, 0.0, 0.5]);
        let width = hud.text(&font, 4, 4, 1, "AB C", [1.0; 4]);
        assert!(width > 0);
        let mesh = hud.build();
        mesh.validate().unwrap();
        // One panel plus three non-space glyphs.
        assert_eq!(mesh.triangle_count(), 4 * 2);
        assert_eq!(mesh.vertex_count(), 4 * 4);
    }
}
