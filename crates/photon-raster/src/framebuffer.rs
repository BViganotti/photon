//! Color, depth and stencil storage for a render target.

use crate::{RasterError, MAX_DIMENSION, MAX_PIXELS};

/// A rectangular pixel region, used for scissoring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    /// Left edge.
    pub x: i32,
    /// Top edge.
    pub y: i32,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
}

impl Rect {
    /// Whether a pixel is inside the rectangle.
    pub fn contains(&self, x: u32, y: u32) -> bool {
        x >= self.x as u32
            && y >= self.y as u32
            && x < self.x as u32 + self.width
            && y < self.y as u32 + self.height
    }
}

/// An RGBA8 color buffer with f32 depth and u8 stencil attachments.
#[derive(Clone, Debug)]
pub struct Framebuffer {
    width: u32,
    height: u32,
    color: Vec<[u8; 4]>,
    depth: Vec<f32>,
    stencil: Vec<u8>,
}

impl Framebuffer {
    /// A framebuffer cleared to transparent black with depth 1.0 and stencil 0.
    pub fn new(width: u32, height: u32) -> Result<Self, RasterError> {
        if width == 0 || height == 0 || width > MAX_DIMENSION || height > MAX_DIMENSION {
            return Err(RasterError::BadDimensions);
        }
        let pixels = width as usize * height as usize;
        if pixels > MAX_PIXELS {
            return Err(RasterError::BadDimensions);
        }
        Ok(Self {
            width,
            height,
            color: vec![[0, 0, 0, 0]; pixels],
            depth: vec![1.0; pixels],
            stencil: vec![0; pixels],
        })
    }

    /// Width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Pixel count.
    pub fn pixels(&self) -> usize {
        self.color.len()
    }

    /// Replace color, depth and stencil contents.
    pub fn clear(&mut self, color: [u8; 4], depth: f32, stencil: u8) {
        for pixel in &mut self.color {
            *pixel = color;
        }
        for value in &mut self.depth {
            *value = depth;
        }
        for value in &mut self.stencil {
            *value = stencil;
        }
    }

    /// Clear only color.
    pub fn clear_color(&mut self, color: [u8; 4]) {
        for pixel in &mut self.color {
            *pixel = color;
        }
    }

    /// Clear only depth and stencil.
    pub fn clear_depth_stencil(&mut self, depth: f32, stencil: u8) {
        for value in &mut self.depth {
            *value = depth;
        }
        for value in &mut self.stencil {
            *value = stencil;
        }
    }

    /// Read a color pixel.
    pub fn color_at(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        Some(self.color[y as usize * self.width as usize + x as usize])
    }

    /// Write a color pixel without depth testing. Used by UI overlays and tests.
    pub fn set_color(&mut self, x: u32, y: u32, color: [u8; 4]) -> bool {
        if x >= self.width || y >= self.height {
            return false;
        }
        self.color[y as usize * self.width as usize + x as usize] = color;
        true
    }

    /// Read depth.
    pub fn depth_at(&self, x: u32, y: u32) -> Option<f32> {
        if x >= self.width || y >= self.height {
            return None;
        }
        Some(self.depth[y as usize * self.width as usize + x as usize])
    }

    /// Read stencil.
    pub fn stencil_at(&self, x: u32, y: u32) -> Option<u8> {
        if x >= self.width || y >= self.height {
            return None;
        }
        Some(self.stencil[y as usize * self.width as usize + x as usize])
    }

    /// Raw color storage.
    pub fn color_buf(&self) -> &[[u8; 4]] {
        &self.color
    }

    /// Raw depth storage.
    pub fn depth_buf(&self) -> &[f32] {
        &self.depth
    }

    /// Raw stencil storage.
    pub fn stencil_buf(&self) -> &[u8] {
        &self.stencil
    }

    /// Copy tightly packed RGBA bytes into `out`.
    pub fn to_rgba(&self, out: &mut Vec<u8>) {
        out.clear();
        out.reserve(self.color.len() * 4);
        for pixel in &self.color {
            out.extend_from_slice(pixel);
        }
    }

    /// A tightly packed RGBA copy.
    pub fn rgba(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.to_rgba(&mut out);
        out
    }

    /// Apply a 32-bit ARGB hash of the color buffer (FNV-1a over RGBA bytes).
    pub fn color_hash(&self) -> u64 {
        let mut hash = 0xCBF2_9CE4_8422_2325u64;
        for pixel in &self.color {
            for &byte in pixel {
                hash ^= byte as u64;
                hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
            }
        }
        hash
    }

    /// A 32-bit hash of the depth buffer bits.
    pub fn depth_hash(&self) -> u64 {
        let mut hash = 0xCBF2_9CE4_8422_2325u64;
        for value in &self.depth {
            for byte in value.to_bits().to_le_bytes() {
                hash ^= byte as u64;
                hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
            }
        }
        hash
    }

    pub(crate) fn index(&self, x: u32, y: u32) -> usize {
        y as usize * self.width as usize + x as usize
    }

    pub(crate) fn color_mut(&mut self, x: u32, y: u32) -> &mut [u8; 4] {
        let index = self.index(x, y);
        &mut self.color[index]
    }

    pub(crate) fn depth_mut(&mut self, x: u32, y: u32) -> &mut f32 {
        let index = self.index(x, y);
        &mut self.depth[index]
    }

    pub(crate) fn stencil_mut(&mut self, x: u32, y: u32) -> &mut u8 {
        let index = self.index(x, y);
        &mut self.stencil[index]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storage_and_clear() {
        let mut fb = Framebuffer::new(3, 2).unwrap();
        assert_eq!(fb.pixels(), 6);
        assert_eq!(fb.color_at(0, 0), Some([0, 0, 0, 0]));
        assert_eq!(fb.depth_at(2, 1), Some(1.0));
        fb.set_color(1, 1, [1, 2, 3, 4]);
        assert_eq!(fb.color_at(1, 1), Some([1, 2, 3, 4]));
        assert_eq!(fb.color_at(3, 1), None);
        fb.clear([9, 8, 7, 6], 0.25, 3);
        assert_eq!(fb.color_at(0, 0), Some([9, 8, 7, 6]));
        assert_eq!(fb.depth_at(2, 1), Some(0.25));
        assert_eq!(fb.stencil_at(0, 1), Some(3));
        assert_eq!(fb.rgba().len(), 24);
    }

    #[test]
    fn hashes_detect_changes() {
        let mut fb = Framebuffer::new(4, 4).unwrap();
        let a = fb.color_hash();
        fb.set_color(1, 1, [1, 0, 0, 255]);
        let b = fb.color_hash();
        assert_ne!(a, b);
        *fb.depth_mut(0, 0) = 0.5;
        assert_ne!(fb.depth_hash(), Framebuffer::new(4, 4).unwrap().depth_hash());
    }

    #[test]
    fn invalid_sizes() {
        assert_eq!(Framebuffer::new(0, 1).unwrap_err(), RasterError::BadDimensions);
        assert_eq!(
            Framebuffer::new(MAX_DIMENSION + 1, 1).unwrap_err(),
            RasterError::BadDimensions
        );
    }

    #[test]
    fn rect_contains() {
        let rect = Rect {
            x: 2,
            y: 3,
            width: 2,
            height: 2,
        };
        assert!(rect.contains(2, 3));
        assert!(rect.contains(3, 4));
        assert!(!rect.contains(4, 4));
        assert!(!rect.contains(1, 3));
    }
}
