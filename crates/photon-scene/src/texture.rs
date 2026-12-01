//! RGBA8 textures with deterministic mip chains and wrap/filter modes.

use photon_image::Image;

/// Texture coordinate wrapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WrapMode {
    /// Repeat the texture in both directions.
    Repeat,
    /// Clamp to the edge texel.
    Clamp,
    /// Mirror at integer boundaries.
    Mirror,
}

/// Texel filtering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilterMode {
    /// Nearest texel.
    Nearest,
    /// Bilinear filtering (trilinear across mip levels).
    Linear,
}

/// An RGBA8 2D texture with a generated mip chain.
#[derive(Clone, Debug)]
pub struct Texture2D {
    width: u32,
    height: u32,
    levels: Vec<Image>,
    wrap: WrapMode,
    filter: FilterMode,
    name: String,
}

impl Texture2D {
    /// A texture from an image, generating mips down to 1x1.
    pub fn from_image(image: Image) -> Self {
        let levels = generate_mips(&image);
        Self {
            width: image.width(),
            height: image.height(),
            levels,
            wrap: WrapMode::Repeat,
            filter: FilterMode::Linear,
            name: String::new(),
        }
    }

    /// A texture from raw RGBA bytes.
    pub fn from_rgba(width: u32, height: u32, rgba: Vec<u8>) -> Result<Self, photon_image::ImageError> {
        Ok(Self::from_image(Image::from_rgba(width, height, rgba)?))
    }

    /// A procedural texture built from a function of normalized coordinates.
    pub fn from_fn(
        width: u32,
        height: u32,
        mut shade: impl FnMut(f32, f32) -> [u8; 4],
    ) -> Result<Self, photon_image::ImageError> {
        let mut image = Image::new(width, height)?;
        for y in 0..height {
            for x in 0..width {
                let u = (x as f32 + 0.5) / width as f32;
                let v = (y as f32 + 0.5) / height as f32;
                image.set_pixel(x, y, shade(u, v));
            }
        }
        Ok(Self::from_image(image))
    }

    /// A two-color checkerboard.
    pub fn checker(size: u32, cells: u32, a: [u8; 4], b: [u8; 4]) -> Result<Self, photon_image::ImageError> {
        let cells = cells.max(1);
        Self::from_fn(size, size, |u, v| {
            let x = (u * cells as f32).floor() as u32;
            let y = (v * cells as f32).floor() as u32;
            if (x + y) % 2 == 0 {
                a
            } else {
                b
            }
        })
    }

    /// A solid color texture.
    pub fn solid(width: u32, height: u32, color: [u8; 4]) -> Result<Self, photon_image::ImageError> {
        Ok(Self::from_image(Image::filled(width, height, color)?))
    }

    /// Base width.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Base height.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Mip level count.
    pub fn levels(&self) -> usize {
        self.levels.len()
    }

    /// Base-level image.
    pub fn image(&self) -> &Image {
        &self.levels[0]
    }

    /// Name used in diagnostics.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Set a diagnostic name.
    pub fn set_name(&mut self, name: impl Into<String>) {
        self.name = name.into();
    }

    /// Set wrap mode.
    pub fn with_wrap(mut self, wrap: WrapMode) -> Self {
        self.wrap = wrap;
        self
    }

    /// Set filter mode.
    pub fn with_filter(mut self, filter: FilterMode) -> Self {
        self.filter = filter;
        self
    }

    /// Current wrap mode.
    pub fn wrap(&self) -> WrapMode {
        self.wrap
    }

    /// Current filter mode.
    pub fn filter(&self) -> FilterMode {
        self.filter
    }

    /// Sample normalized coordinates with optional explicit level of detail.
    pub fn sample(&self, u: f32, v: f32, lod: Option<f32>) -> [f32; 4] {
        if self.levels.is_empty() {
            return [0.0, 0.0, 0.0, 1.0];
        }
        let max_level = self.levels.len() - 1;
        let lod = lod.unwrap_or(0.0);
        let lod = if lod.is_finite() { lod.clamp(0.0, max_level as f32) } else { 0.0 };
        let base = lod.floor() as usize;
        let blend = lod - base as f32;
        let first = self.sample_level(base, u, v);
        if blend > 0.0 && self.filter == FilterMode::Linear {
            let second = self.sample_level((base + 1).min(max_level), u, v);
            [
                first[0] + (second[0] - first[0]) * blend,
                first[1] + (second[1] - first[1]) * blend,
                first[2] + (second[2] - first[2]) * blend,
                first[3] + (second[3] - first[3]) * blend,
            ]
        } else {
            first
        }
    }

    fn sample_level(&self, level: usize, u: f32, v: f32) -> [f32; 4] {
        let image = &self.levels[level.min(self.levels.len() - 1)];
        let width = image.width() as i64;
        let height = image.height() as i64;
        match self.filter {
            FilterMode::Nearest => {
                let x = (u * width as f32).floor() as i64;
                let y = (v * height as f32).floor() as i64;
                let texel = self.fetch(image, x, y);
                texel
            }
            FilterMode::Linear => {
                let x = u * width as f32 - 0.5;
                let y = v * height as f32 - 0.5;
                let x0 = x.floor();
                let y0 = y.floor();
                let fx = x - x0;
                let fy = y - y0;
                let x0 = x0 as i64;
                let y0 = y0 as i64;
                let c00 = self.fetch(image, x0, y0);
                let c10 = self.fetch(image, x0 + 1, y0);
                let c01 = self.fetch(image, x0, y0 + 1);
                let c11 = self.fetch(image, x0 + 1, y0 + 1);
                let mut out = [0.0f32; 4];
                for lane in 0..4 {
                    let top = c00[lane] + (c10[lane] - c00[lane]) * fx;
                    let bottom = c01[lane] + (c11[lane] - c01[lane]) * fx;
                    out[lane] = top + (bottom - top) * fy;
                }
                out
            }
        }
    }

    fn fetch(&self, image: &Image, x: i64, y: i64) -> [f32; 4] {
        let width = image.width() as i64;
        let height = image.height() as i64;
        let x = self.wrap_index(x, width);
        let y = self.wrap_index(y, height);
        match image.pixel(x, y) {
            Some(pixel) => [
                pixel[0] as f32 / 255.0,
                pixel[1] as f32 / 255.0,
                pixel[2] as f32 / 255.0,
                pixel[3] as f32 / 255.0,
            ],
            None => [0.0, 0.0, 0.0, 1.0],
        }
    }

    fn wrap_index(&self, value: i64, size: i64) -> u32 {
        if size <= 0 {
            return 0;
        }
        match self.wrap {
            WrapMode::Repeat => value.rem_euclid(size) as u32,
            WrapMode::Clamp => value.clamp(0, size - 1) as u32,
            WrapMode::Mirror => {
                let period = size * 2;
                let mut v = value.rem_euclid(period);
                if v >= size {
                    v = period - 1 - v;
                }
                v as u32
            }
        }
    }
}

fn generate_mips(base: &Image) -> Vec<Image> {
    let mut levels = vec![base.clone()];
    loop {
        let current = levels.last().expect("at least one level");
        let width = current.width();
        let height = current.height();
        if width == 1 && height == 1 {
            break;
        }
        let next_width = (width / 2).max(1);
        let next_height = (height / 2).max(1);
        let mut rgba = Vec::with_capacity(next_width as usize * next_height as usize * 4);
        for y in 0..next_height {
            for x in 0..next_width {
                let mut sum = [0u32; 4];
                let mut count = 0u32;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let sx = (x * 2 + dx).min(width - 1);
                        let sy = (y * 2 + dy).min(height - 1);
                        if let Some(pixel) = current.pixel(sx, sy) {
                            for lane in 0..4 {
                                sum[lane] += pixel[lane] as u32;
                            }
                            count += 1;
                        }
                    }
                }
                for lane in 0..4 {
                    rgba.push(((sum[lane] + count / 2) / count) as u8);
                }
            }
        }
        let image = Image::from_rgba(next_width, next_height, rgba).expect("valid mip size");
        levels.push(image);
    }
    levels
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mip_chain_is_complete() {
        let texture = Texture2D::solid(19, 7, [10, 20, 30, 255]).unwrap();
        assert_eq!(texture.levels(), 5);
        for level in 1..texture.levels() {
            let image = &texture.levels[level];
            assert!(image.width() <= 19 && image.height() <= 7);
        }
        assert_eq!(texture.levels[texture.levels() - 1].width(), 1);
        assert_eq!(texture.levels[texture.levels() - 1].height(), 1);
    }

    #[test]
    fn sampling_and_wrapping() {
        let mut image = Image::new(2, 1).unwrap();
        image.set_pixel(0, 0, [255, 0, 0, 255]);
        image.set_pixel(1, 0, [0, 255, 0, 255]);
        let texture = Texture2D::from_image(image)
            .with_filter(FilterMode::Nearest)
            .with_wrap(WrapMode::Repeat);
        assert_eq!(texture.sample(0.1, 0.5, None), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(texture.sample(0.6, 0.5, None), [0.0, 1.0, 0.0, 1.0]);
        assert_eq!(texture.sample(1.1, 0.5, None), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(texture.sample(-0.9, 0.5, None), [1.0, 0.0, 0.0, 1.0]);
        let clamp = texture.clone().with_wrap(WrapMode::Clamp);
        assert_eq!(clamp.sample(0.9, 0.5, None), [0.0, 1.0, 0.0, 1.0]);
        let mirror = texture.with_wrap(WrapMode::Mirror);
        assert_eq!(mirror.sample(1.1, 0.5, None), [0.0, 1.0, 0.0, 1.0]);
        assert_eq!(mirror.sample(-0.9, 0.5, None), [0.0, 1.0, 0.0, 1.0]);
    }

    #[test]
    fn bilinear_midpoint() {
        let mut image = Image::new(2, 1).unwrap();
        image.set_pixel(0, 0, [0, 0, 0, 255]);
        image.set_pixel(1, 0, [255, 255, 255, 255]);
        let texture = Texture2D::from_image(image).with_filter(FilterMode::Linear);
        let color = texture.sample(0.5, 0.5, None);
        assert!((color[0] - 0.5).abs() < 1e-6, "{color:?}");
        assert_eq!(color[3], 1.0);
    }

    #[test]
    fn explicit_lod_selects_mips() {
        let texture = Texture2D::checker(8, 2, [255, 0, 0, 255], [0, 0, 255, 255]).unwrap();
        assert_eq!(texture.levels(), 4);
        let base = texture.sample(0.1, 0.1, Some(0.0));
        let high = texture.sample(0.1, 0.1, Some(3.0));
        assert_ne!(base, high);
        assert_eq!(texture.sample(0.1, 0.1, Some(99.0)), texture.sample(0.5, 0.5, Some(3.0)));
    }
}
