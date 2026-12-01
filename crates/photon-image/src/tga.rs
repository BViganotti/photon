//! Targa (TGA) decoder and encoder.
//!
//! Supported decode: uncompressed and RLE true-color (24/32-bit), uncompressed
//! and RLE grayscale (8-bit), and uncompressed indexed color (8-bit indices
//! with a palette). The encoder always writes an uncompressed 32-bit
//! top-left-origin true-color image.

use crate::{validate_dimensions, Image, ImageError};

const HEADER_LEN: usize = 18;

/// Encode an image as an uncompressed 32-bit TGA.
pub fn encode_tga(image: &Image) -> Result<Vec<u8>, ImageError> {
    let width = image.width();
    let height = image.height();
    let pixels = image.pixels();
    let mut out = Vec::with_capacity(HEADER_LEN + pixels * 4);
    out.extend_from_slice(&[0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    out.extend_from_slice(&(width as u16).to_le_bytes());
    out.extend_from_slice(&(height as u16).to_le_bytes());
    out.push(32);
    // Bit 5 set: rows run top to bottom. Bit 4 clear: left to right.
    out.push(0x20);
    let rgba = image.rgba();
    for pixel in rgba.chunks_exact(4) {
        out.extend_from_slice(&[pixel[2], pixel[1], pixel[0], pixel[3]]);
    }
    Ok(out)
}

/// Decode a TGA file into RGBA8.
pub fn decode_tga(data: &[u8]) -> Result<Image, ImageError> {
    if data.len() < HEADER_LEN {
        return Err(ImageError::Truncated);
    }
    let id_length = data[0] as usize;
    let color_map_type = data[1];
    let image_type = data[2];
    let color_map_start = u16::from_le_bytes([data[3], data[4]]) as usize;
    let color_map_length = u16::from_le_bytes([data[5], data[6]]) as usize;
    let color_map_depth = data[7];
    let width = u16::from_le_bytes([data[12], data[13]]) as u32;
    let height = u16::from_le_bytes([data[14], data[15]]) as u32;
    let depth = data[16];
    let descriptor = data[17];
    validate_dimensions(width, height)?;
    let top_origin = descriptor & 0x20 != 0;
    let right_origin = descriptor & 0x10 != 0;

    let mut offset = HEADER_LEN + id_length;
    if offset > data.len() {
        return Err(ImageError::Truncated);
    }
    let has_palette = matches!(color_map_type, 1) || matches!(image_type, 1 | 9);
    let mut palette: Vec<[u8; 4]> = Vec::new();
    if has_palette {
        let entry_bytes = (color_map_depth as usize + 7) / 8;
        if !(15..=32).contains(&color_map_depth) || entry_bytes < 2 {
            return Err(ImageError::Unsupported(format!(
                "palette depth {color_map_depth}"
            )));
        }
        if color_map_length == 0 || color_map_start != 0 {
            return Err(ImageError::Unsupported("sparse palettes".into()));
        }
        let total = color_map_length
            .checked_mul(entry_bytes)
            .ok_or(ImageError::LimitExceeded)?;
        let end = offset.checked_add(total).ok_or(ImageError::Truncated)?;
        if end > data.len() {
            return Err(ImageError::Truncated);
        }
        for chunk in data[offset..end].chunks_exact(entry_bytes) {
            palette.push(decode_color(chunk, color_map_depth)?);
        }
        offset = end;
    }

    let (indexed, rle, grayscale, alpha_bits) = match image_type {
        1 => (true, false, false, 0),
        2 => (false, false, false, descriptor & 0x0F),
        3 => (false, false, true, 0),
        9 => (true, true, false, 0),
        10 => (false, true, false, descriptor & 0x0F),
        11 => (false, true, true, 0),
        other => {
            return Err(ImageError::Unsupported(format!(
                "TGA image type {other}"
            )))
        }
    };
    let sample_bytes = if indexed {
        1
    } else if grayscale {
        1
    } else if depth == 24 {
        3
    } else if depth == 32 {
        4
    } else {
        return Err(ImageError::Unsupported(format!("{depth}-bit true color")));
    };
    if !indexed && !grayscale && depth != 24 && depth != 32 {
        return Err(ImageError::Unsupported(format!("{depth}-bit pixels")));
    }
    let _ = alpha_bits;
    let pixels = width as usize * height as usize;
    let mut samples: Vec<[u8; 4]> = Vec::with_capacity(pixels);
    if rle {
        let mut cursor = offset;
        while samples.len() < pixels {
            if cursor >= data.len() {
                return Err(ImageError::Truncated);
            }
            let packet = data[cursor];
            cursor += 1;
            let count = (packet & 0x7F) as usize + 1;
            if samples.len() + count > pixels {
                return Err(ImageError::chunk("RLE packet overruns the image"));
            }
            if packet & 0x80 != 0 {
                if cursor + sample_bytes > data.len() {
                    return Err(ImageError::Truncated);
                }
                let color = decode_sample(&data[cursor..cursor + sample_bytes], indexed, grayscale, depth, &palette)?;
                cursor += sample_bytes;
                for _ in 0..count {
                    samples.push(color);
                }
            } else {
                let total = count
                    .checked_mul(sample_bytes)
                    .ok_or(ImageError::LimitExceeded)?;
                if cursor + total > data.len() {
                    return Err(ImageError::Truncated);
                }
                for _ in 0..count {
                    let color = decode_sample(
                        &data[cursor..cursor + sample_bytes],
                        indexed,
                        grayscale,
                        depth,
                        &palette,
                    )?;
                    cursor += sample_bytes;
                    samples.push(color);
                }
            }
        }
    } else {
        let total = pixels
            .checked_mul(sample_bytes)
            .ok_or(ImageError::LimitExceeded)?;
        if offset + total > data.len() {
            return Err(ImageError::Truncated);
        }
        for i in 0..pixels {
            let start = offset + i * sample_bytes;
            let color = decode_sample(
                &data[start..start + sample_bytes],
                indexed,
                grayscale,
                depth,
                &palette,
            )?;
            samples.push(color);
        }
    }

    let mut image = Image::new(width, height)?;
    let target = image.rgba_mut();
    let w = width as usize;
    for (index, color) in samples.iter().enumerate() {
        let (mut x, mut y) = (index % w, index / w);
        if right_origin {
            x = w - 1 - x;
        }
        if !top_origin {
            y = height as usize - 1 - y;
        }
        let start = (y * w + x) * 4;
        target[start..start + 4].copy_from_slice(color);
    }
    Ok(image)
}

fn decode_sample(
    bytes: &[u8],
    indexed: bool,
    grayscale: bool,
    depth: u8,
    palette: &[[u8; 4]],
) -> Result<[u8; 4], ImageError> {
    if indexed {
        let index = bytes[0] as usize;
        palette
            .get(index)
            .copied()
            .ok_or_else(|| ImageError::chunk("palette index out of range"))
    } else if grayscale {
        let v = bytes[0];
        Ok([v, v, v, 255])
    } else {
        decode_color(bytes, depth)
    }
}

fn decode_color(bytes: &[u8], depth: u8) -> Result<[u8; 4], ImageError> {
    match depth {
        24 => Ok([bytes[2], bytes[1], bytes[0], 255]),
        32 => Ok([bytes[2], bytes[1], bytes[0], bytes[3]]),
        15 | 16 => {
            let value = u16::from_le_bytes([bytes[0], bytes[1]]);
            let r = ((value >> 10) & 0x1F) as u8;
            let g = ((value >> 5) & 0x1F) as u8;
            let b = (value & 0x1F) as u8;
            let a = if depth == 16 && value & 0x8000 == 0 { 0 } else { 255 };
            Ok([expand5(r), expand5(g), expand5(b), a])
        }
        other => Err(ImageError::Unsupported(format!("{other}-bit color"))),
    }
}

fn expand5(value: u8) -> u8 {
    (value as u16 * 255 / 31) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern(width: u32, height: u32) -> Image {
        let mut image = Image::new(width, height).unwrap();
        for y in 0..height {
            for x in 0..width {
                image.set_pixel(
                    x,
                    y,
                    [(x * 9) as u8, (y * 17) as u8, (x + y) as u8, 200],
                );
            }
        }
        image
    }

    #[test]
    fn roundtrip() {
        let image = pattern(11, 7);
        let encoded = encode_tga(&image).unwrap();
        assert_eq!(encoded.len(), HEADER_LEN + 11 * 7 * 4);
        let decoded = decode_tga(&encoded).unwrap();
        assert_eq!(decoded.rgba(), image.rgba());
    }

    #[test]
    fn decodes_bottom_origin() {
        let mut image = Image::new(2, 2).unwrap();
        image.set_pixel(0, 0, [255, 0, 0, 255]);
        image.set_pixel(1, 0, [0, 255, 0, 255]);
        image.set_pixel(0, 1, [0, 0, 255, 255]);
        image.set_pixel(1, 1, [255, 255, 255, 255]);
        let mut encoded = encode_tga(&image).unwrap();
        encoded[17] = 0;
        let decoded = decode_tga(&encoded).unwrap();
        // Samples now run bottom-to-top: the first row becomes the bottom row.
        assert_eq!(decoded.pixel(0, 0), Some([0, 0, 255, 255]));
        assert_eq!(decoded.pixel(0, 1), Some([255, 0, 0, 255]));
        assert_eq!(decoded.pixel(1, 0), Some([255, 255, 255, 255]));
        assert_eq!(decoded.pixel(1, 1), Some([0, 255, 0, 255]));
    }

    #[test]
    fn decodes_rle_true_color() {
        // 4x1 image, one RLE run of four identical red pixels.
        let mut data = vec![0u8; HEADER_LEN];
        data[2] = 10;
        data[12..14].copy_from_slice(&4u16.to_le_bytes());
        data[14..16].copy_from_slice(&1u16.to_le_bytes());
        data[16] = 24;
        data[17] = 0x20;
        data.push(0x83);
        data.extend_from_slice(&[0, 0, 255]);
        let image = decode_tga(&data).unwrap();
        assert_eq!(image.width(), 4);
        assert_eq!(image.pixel(3, 0), Some([255, 0, 0, 255]));
    }

    #[test]
    fn decodes_grayscale_and_palette() {
        let mut data = vec![0u8; HEADER_LEN];
        data[2] = 3;
        data[12..14].copy_from_slice(&2u16.to_le_bytes());
        data[14..16].copy_from_slice(&1u16.to_le_bytes());
        data[16] = 8;
        data[17] = 0x20;
        data.extend_from_slice(&[10, 200]);
        let image = decode_tga(&data).unwrap();
        assert_eq!(image.pixel(0, 0), Some([10, 10, 10, 255]));
        assert_eq!(image.pixel(1, 0), Some([200, 200, 200, 255]));

        let mut data = vec![0u8; HEADER_LEN];
        data[1] = 1;
        data[2] = 1;
        data[5..7].copy_from_slice(&3u16.to_le_bytes());
        data[7] = 24;
        data[12..14].copy_from_slice(&3u16.to_le_bytes());
        data[14..16].copy_from_slice(&1u16.to_le_bytes());
        data[16] = 8;
        data[17] = 0x20;
        data.extend_from_slice(&[255, 0, 0, 0, 255, 0, 0, 0, 255]);
        data.extend_from_slice(&[2, 0, 1]);
        let image = decode_tga(&data).unwrap();
        // Palette entries are BGR, indices are [2, 0, 1].
        assert_eq!(image.pixel(0, 0), Some([255, 0, 0, 255]));
        assert_eq!(image.pixel(1, 0), Some([0, 0, 255, 255]));
        assert_eq!(image.pixel(2, 0), Some([0, 255, 0, 255]));
    }

    #[test]
    fn rejects_bad_files() {
        assert!(decode_tga(&[]).is_err());
        let mut data = vec![0u8; HEADER_LEN];
        data[2] = 2;
        data[12..14].copy_from_slice(&4u16.to_le_bytes());
        data[14..16].copy_from_slice(&4u16.to_le_bytes());
        data[16] = 32;
        assert!(decode_tga(&data).is_err());
        // RLE packet that claims more pixels than the image holds.
        let mut data = vec![0u8; HEADER_LEN];
        data[2] = 10;
        data[12..14].copy_from_slice(&2u16.to_le_bytes());
        data[14..16].copy_from_slice(&1u16.to_le_bytes());
        data[16] = 24;
        data.push(0x85);
        data.extend_from_slice(&[1, 2, 3]);
        assert!(decode_tga(&data).is_err());
    }
}
