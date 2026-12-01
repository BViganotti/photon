//! Photon images: an RGBA8 buffer plus self-contained PNG and TGA codecs.
//!
//! Everything is implemented with the standard library. The PNG encoder emits
//! valid zlib streams made of stored deflate blocks; the decoder understands
//! stored, fixed-Huffman and dynamic-Huffman blocks, all five PNG filters and
//! the common 8-bit color types. All decoders are bounded and return typed
//! errors instead of panicking on malformed input.

pub mod crc;
pub mod png;
pub mod tga;
pub mod zlib;

use std::fmt;

pub use png::{decode_png, encode_png};
pub use tga::{decode_tga, encode_tga};

/// Maximum image width or height accepted by the codecs.
pub const MAX_DIMENSION: u32 = 4096;
/// Maximum number of pixels in an image.
pub const MAX_PIXELS: usize = 16 * 1024 * 1024;
/// Maximum compressed chunk or deflate stream size.
pub const MAX_STREAM_BYTES: usize = 64 * 1024 * 1024;

/// A typed image/codec error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImageError {
    /// The data ended before a complete structure was read.
    Truncated,
    /// The file signature is not recognized.
    BadSignature,
    /// A checksum failed.
    BadChecksum,
    /// A chunk or record is malformed.
    BadChunk(String),
    /// The deflate/zlib stream is invalid.
    BadStream(String),
    /// The format or feature is not supported.
    Unsupported(String),
    /// Dimensions or buffer sizes are invalid.
    BadDimensions,
    /// A resource limit was exceeded.
    LimitExceeded,
}

impl ImageError {
    fn chunk(message: impl Into<String>) -> Self {
        ImageError::BadChunk(message.into())
    }

    fn stream(message: impl Into<String>) -> Self {
        ImageError::BadStream(message.into())
    }
}

impl fmt::Display for ImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ImageError::Truncated => f.write_str("unexpected end of image data"),
            ImageError::BadSignature => f.write_str("unrecognized image signature"),
            ImageError::BadChecksum => f.write_str("image checksum mismatch"),
            ImageError::BadChunk(message) => write!(f, "malformed image chunk: {message}"),
            ImageError::BadStream(message) => write!(f, "malformed compressed stream: {message}"),
            ImageError::Unsupported(message) => write!(f, "unsupported image feature: {message}"),
            ImageError::BadDimensions => f.write_str("invalid image dimensions"),
            ImageError::LimitExceeded => f.write_str("image resource limit exceeded"),
        }
    }
}

impl std::error::Error for ImageError {}

/// An 8-bit RGBA image in row-major order.
#[derive(Clone, PartialEq, Eq)]
pub struct Image {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

impl fmt::Debug for Image {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Image {}x{} ({} bytes)", self.width, self.height, self.rgba.len())
    }
}

impl Image {
    /// A transparent black image.
    pub fn new(width: u32, height: u32) -> Result<Self, ImageError> {
        Self::filled(width, height, [0, 0, 0, 0])
    }

    /// An image filled with one color.
    pub fn filled(width: u32, height: u32, color: [u8; 4]) -> Result<Self, ImageError> {
        validate_dimensions(width, height)?;
        let pixels = width as usize * height as usize;
        let mut rgba = Vec::with_capacity(pixels * 4);
        for _ in 0..pixels {
            rgba.extend_from_slice(&color);
        }
        Ok(Self {
            width,
            height,
            rgba,
        })
    }

    /// An image from tightly packed RGBA bytes.
    pub fn from_rgba(width: u32, height: u32, rgba: Vec<u8>) -> Result<Self, ImageError> {
        validate_dimensions(width, height)?;
        let expected = width as usize * height as usize * 4;
        if rgba.len() != expected {
            return Err(ImageError::BadDimensions);
        }
        Ok(Self {
            width,
            height,
            rgba,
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

    /// Raw RGBA bytes.
    pub fn rgba(&self) -> &[u8] {
        &self.rgba
    }

    /// Mutable raw RGBA bytes.
    pub fn rgba_mut(&mut self) -> &mut [u8] {
        &mut self.rgba
    }

    /// Pixel count.
    pub fn pixels(&self) -> usize {
        self.width as usize * self.height as usize
    }

    /// Read a pixel, or `None` outside the image.
    pub fn pixel(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let index = (y as usize * self.width as usize + x as usize) * 4;
        Some([
            self.rgba[index],
            self.rgba[index + 1],
            self.rgba[index + 2],
            self.rgba[index + 3],
        ])
    }

    /// Write a pixel. Returns `false` when the coordinate is outside the image.
    pub fn set_pixel(&mut self, x: u32, y: u32, color: [u8; 4]) -> bool {
        if x >= self.width || y >= self.height {
            return false;
        }
        let index = (y as usize * self.width as usize + x as usize) * 4;
        self.rgba[index..index + 4].copy_from_slice(&color);
        true
    }

    /// Fill the whole image with a color.
    pub fn clear(&mut self, color: [u8; 4]) {
        for pixel in self.rgba.chunks_exact_mut(4) {
            pixel.copy_from_slice(&color);
        }
    }

    /// Nearest-neighbor sample with normalized coordinates. Coordinates outside
    /// `[0, 1]` repeat, matching the GPU texture unit's wrap mode.
    pub fn sample_nearest(&self, u: f32, v: f32) -> [u8; 4] {
        if self.width == 0 || self.height == 0 {
            return [0, 0, 0, 0];
        }
        let u = u - u.floor();
        let v = v - v.floor();
        let x = ((u * self.width as f32) as u32).min(self.width - 1);
        let y = ((v * self.height as f32) as u32).min(self.height - 1);
        self.pixel(x, y).unwrap_or([0, 0, 0, 0])
    }

    /// Encode as a PNG file.
    pub fn to_png(&self) -> Vec<u8> {
        encode_png(self)
    }

    /// Decode a PNG file.
    pub fn from_png(bytes: &[u8]) -> Result<Self, ImageError> {
        decode_png(bytes)
    }

    /// Encode as an uncompressed 32-bit TGA file.
    pub fn to_tga(&self) -> Result<Vec<u8>, ImageError> {
        encode_tga(self)
    }

    /// Decode a TGA file.
    pub fn from_tga(bytes: &[u8]) -> Result<Self, ImageError> {
        decode_tga(bytes)
    }
}

fn validate_dimensions(width: u32, height: u32) -> Result<(), ImageError> {
    if width == 0 || height == 0 || width > MAX_DIMENSION || height > MAX_DIMENSION {
        return Err(ImageError::BadDimensions);
    }
    let pixels = width as usize * height as usize;
    if pixels > MAX_PIXELS {
        return Err(ImageError::LimitExceeded);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_basics() {
        let mut image = Image::new(3, 2).unwrap();
        assert_eq!(image.pixels(), 6);
        assert!(image.set_pixel(2, 1, [1, 2, 3, 4]));
        assert_eq!(image.pixel(2, 1), Some([1, 2, 3, 4]));
        assert_eq!(image.pixel(3, 1), None);
        assert!(!image.set_pixel(3, 1, [0; 4]));
        image.clear([9, 8, 7, 6]);
        assert_eq!(image.pixel(0, 0), Some([9, 8, 7, 6]));
        assert!(Image::new(0, 1).is_err());
        assert!(Image::new(MAX_DIMENSION + 1, 1).is_err());
    }

    #[test]
    fn nearest_sampling_wraps() {
        let mut image = Image::new(2, 2).unwrap();
        image.set_pixel(0, 0, [1, 0, 0, 255]);
        image.set_pixel(1, 1, [2, 0, 0, 255]);
        assert_eq!(image.sample_nearest(0.1, 0.1), [1, 0, 0, 255]);
        assert_eq!(image.sample_nearest(0.6, 0.6), [2, 0, 0, 255]);
        assert_eq!(image.sample_nearest(-0.1, -0.1), [2, 0, 0, 255]);
        assert_eq!(image.sample_nearest(1.1, 1.1), [1, 0, 0, 255]);
    }
}
