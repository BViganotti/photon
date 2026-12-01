//! PNG decoder and encoder.
//!
//! Supported decode: 8-bit grayscale, grayscale+alpha, RGB, RGBA and indexed
//! color (palette) images with all five filter types and deflate compression.
//! Interlaced images and 16-bit samples are rejected with a typed error.
//!
//! The encoder writes 8-bit RGBA with per-row `Sub` filtering, which compresses
//! gradients better than unfiltered rows while keeping the code small.

use crate::crc::crc32;
use crate::zlib::{compress, decompress};
use crate::{validate_dimensions, Image, ImageError, MAX_STREAM_BYTES};

const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// Encode an image as PNG.
pub fn encode_png(image: &Image) -> Vec<u8> {
    let width = image.width();
    let height = image.height();
    let stride = width as usize * 4;
    // One filter byte per row plus RGBA pixels. Every row uses the Sub filter.
    let mut raw = Vec::with_capacity((stride + 1) * height as usize);
    let rgba = image.rgba();
    for y in 0..height as usize {
        raw.push(1);
        let row = &rgba[y * stride..(y + 1) * stride];
        for (x, &byte) in row.iter().enumerate() {
            let left = if x >= 4 { row[x - 4] } else { 0 };
            raw.push(byte.wrapping_sub(left));
        }
    }
    let idat = compress(&raw);
    let mut out = Vec::with_capacity(idat.len() + 64);
    out.extend_from_slice(&SIGNATURE);
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    write_chunk(&mut out, b"IHDR", &ihdr);
    write_chunk(&mut out, b"IDAT", &idat);
    write_chunk(&mut out, b"IEND", &[]);
    out
}

fn write_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut crc_input = Vec::with_capacity(4 + data.len());
    crc_input.extend_from_slice(kind);
    crc_input.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
}

struct Chunk<'a> {
    kind: [u8; 4],
    data: &'a [u8],
}

fn read_chunks(data: &[u8]) -> Result<Vec<Chunk<'_>>, ImageError> {
    if data.len() < 8 {
        return Err(ImageError::Truncated);
    }
    if data[..8] != SIGNATURE {
        return Err(ImageError::BadSignature);
    }
    let mut chunks = Vec::new();
    let mut offset = 8usize;
    while offset < data.len() {
        if offset + 8 > data.len() {
            return Err(ImageError::Truncated);
        }
        let length =
            u32::from_be_bytes([data[offset], data[offset + 1], data[offset + 2], data[offset + 3]])
                as usize;
        if length > MAX_STREAM_BYTES {
            return Err(ImageError::LimitExceeded);
        }
        let kind = [data[offset + 4], data[offset + 5], data[offset + 6], data[offset + 7]];
        let end = offset
            .checked_add(12)
            .and_then(|v| v.checked_add(length))
            .ok_or(ImageError::Truncated)?;
        if end > data.len() {
            return Err(ImageError::Truncated);
        }
        let body = &data[offset + 8..offset + 8 + length];
        let expected = u32::from_be_bytes([
            data[offset + 8 + length],
            data[offset + 9 + length],
            data[offset + 10 + length],
            data[offset + 11 + length],
        ]);
        let mut crc_input = Vec::with_capacity(4 + length);
        crc_input.extend_from_slice(&kind);
        crc_input.extend_from_slice(body);
        if crc32(&crc_input) != expected {
            return Err(ImageError::BadChecksum);
        }
        chunks.push(Chunk { kind, data: body });
        offset = end;
        if &chunks.last().expect("just pushed").kind == b"IEND" {
            break;
        }
    }
    if !chunks.iter().any(|chunk| &chunk.kind == b"IHDR") {
        return Err(ImageError::chunk("missing IHDR"));
    }
    if !chunks.iter().any(|chunk| &chunk.kind == b"IEND") {
        return Err(ImageError::chunk("missing IEND"));
    }
    Ok(chunks)
}

/// Decode a PNG file into RGBA8.
pub fn decode_png(data: &[u8]) -> Result<Image, ImageError> {
    let chunks = read_chunks(data)?;
    let ihdr = chunks
        .iter()
        .find(|chunk| &chunk.kind == b"IHDR")
        .ok_or_else(|| ImageError::chunk("missing IHDR"))?;
    if ihdr.data.len() != 13 {
        return Err(ImageError::chunk("IHDR has the wrong length"));
    }
    let width = u32::from_be_bytes([ihdr.data[0], ihdr.data[1], ihdr.data[2], ihdr.data[3]]);
    let height = u32::from_be_bytes([ihdr.data[4], ihdr.data[5], ihdr.data[6], ihdr.data[7]]);
    validate_dimensions(width, height)?;
    let depth = ihdr.data[8];
    let color_type = ihdr.data[9];
    let compression = ihdr.data[10];
    let filter = ihdr.data[11];
    let interlace = ihdr.data[12];
    if depth != 8 {
        return Err(ImageError::Unsupported(format!("bit depth {depth}")));
    }
    if compression != 0 || filter != 0 {
        return Err(ImageError::Unsupported("non-standard compression or filter".into()));
    }
    if interlace != 0 {
        return Err(ImageError::Unsupported("interlaced PNG".into()));
    }
    let channels = match color_type {
        0 => 1,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        other => return Err(ImageError::Unsupported(format!("color type {other}"))),
    };
    let mut palette: Option<Vec<[u8; 3]>> = None;
    let mut transparency: Vec<u8> = Vec::new();
    let mut idat = Vec::new();
    for chunk in &chunks {
        match &chunk.kind {
            b"PLTE" => {
                if chunk.data.len() % 3 != 0 || chunk.data.is_empty() || chunk.data.len() > 768 {
                    return Err(ImageError::chunk("invalid PLTE length"));
                }
                palette = Some(
                    chunk
                        .data
                        .chunks_exact(3)
                        .map(|rgb| [rgb[0], rgb[1], rgb[2]])
                        .collect(),
                );
            }
            b"tRNS" => transparency = chunk.data.to_vec(),
            b"IDAT" => {
                if idat.len() + chunk.data.len() > MAX_STREAM_BYTES {
                    return Err(ImageError::LimitExceeded);
                }
                idat.extend_from_slice(chunk.data);
            }
            b"IHDR" | b"IEND" => {}
            kind => {
                // Unknown ancillary chunks are skipped; unknown critical chunks
                // are a fatal format error.
                if kind[0].is_ascii_uppercase() {
                    return Err(ImageError::Unsupported(format!(
                        "critical chunk {}",
                        String::from_utf8_lossy(kind)
                    )));
                }
            }
        }
    }
    if idat.is_empty() {
        return Err(ImageError::chunk("missing IDAT"));
    }
    if color_type == 3 && palette.is_none() {
        return Err(ImageError::chunk("indexed image without PLTE"));
    }
    let stride = width as usize * channels as usize;
    let expected = stride
        .checked_add(1)
        .and_then(|row| row.checked_mul(height as usize))
        .ok_or(ImageError::LimitExceeded)?;
    let raw = decompress(&idat, expected).map_err(ImageError::stream)?;
    if raw.len() != expected {
        return Err(ImageError::Truncated);
    }
    let mut previous = vec![0u8; stride];
    let mut current = vec![0u8; stride];
    let mut image = Image::new(width, height)?;
    let target = image.rgba_mut();
    for y in 0..height as usize {
        let start = y * (stride + 1);
        let filter_type = raw[start];
        current.copy_from_slice(&raw[start + 1..start + 1 + stride]);
        unfilter(filter_type, &mut current, &previous, channels as usize)?;
        let row_out = y * stride_of(width);
        for x in 0..width as usize {
            let pixel = match color_type {
                0 => {
                    let v = current[x];
                    let alpha = transparency.first().copied().unwrap_or(255);
                    let a = if !transparency.is_empty() && v == transparency[0] { 0 } else { alpha };
                    [v, v, v, a]
                }
                2 => {
                    let base = x * 3;
                    let r = current[base];
                    let g = current[base + 1];
                    let b = current[base + 2];
                    let a = if transparency.len() >= 6 {
                        let tr = u16::from_be_bytes([transparency[0], transparency[1]]);
                        let tg = u16::from_be_bytes([transparency[2], transparency[3]]);
                        let tb = u16::from_be_bytes([transparency[4], transparency[5]]);
                        if r as u16 == tr && g as u16 == tg && b as u16 == tb {
                            0
                        } else {
                            255
                        }
                    } else {
                        255
                    };
                    [r, g, b, a]
                }
                3 => {
                    let index = current[x] as usize;
                    let palette = palette.as_ref().expect("checked palette");
                    if index >= palette.len() {
                        return Err(ImageError::chunk("palette index out of range"));
                    }
                    let color = palette[index];
                    let alpha = transparency.get(index).copied().unwrap_or(255);
                    [color[0], color[1], color[2], alpha]
                }
                4 => {
                    let base = x * 2;
                    let v = current[base];
                    [v, v, v, current[base + 1]]
                }
                _ => {
                    let base = x * 4;
                    [current[base], current[base + 1], current[base + 2], current[base + 3]]
                }
            };
            let i = row_out + x * 4;
            target[i..i + 4].copy_from_slice(&pixel);
        }
        std::mem::swap(&mut previous, &mut current);
    }
    Ok(image)
}

fn stride_of(width: u32) -> usize {
    width as usize * 4
}

fn unfilter(
    filter: u8,
    current: &mut [u8],
    previous: &[u8],
    bpp: usize,
) -> Result<(), ImageError> {
    match filter {
        0 => {}
        1 => {
            for i in bpp..current.len() {
                current[i] = current[i].wrapping_add(current[i - bpp]);
            }
        }
        2 => {
            for i in 0..current.len() {
                current[i] = current[i].wrapping_add(previous[i]);
            }
        }
        3 => {
            for i in 0..current.len() {
                let left = if i >= bpp { current[i - bpp] as u16 } else { 0 };
                let up = previous[i] as u16;
                current[i] = current[i].wrapping_add(((left + up) / 2) as u8);
            }
        }
        4 => {
            for i in 0..current.len() {
                let left = if i >= bpp { current[i - bpp] as i16 } else { 0 };
                let up = previous[i] as i16;
                let up_left = if i >= bpp { previous[i - bpp] as i16 } else { 0 };
                let p = left + up - up_left;
                let pa = (p - left).abs();
                let pb = (p - up).abs();
                let pc = (p - up_left).abs();
                let predictor = if pa <= pb && pa <= pc {
                    left
                } else if pb <= pc {
                    up
                } else {
                    up_left
                };
                current[i] = current[i].wrapping_add(predictor as u8);
            }
        }
        other => return Err(ImageError::chunk(format!("unknown filter type {other}"))),
    }
    Ok(())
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
                    [
                        (x * 13 + y * 7) as u8,
                        (x * 3) as u8,
                        (y * 11) as u8,
                        if (x + y) % 5 == 0 { 128 } else { 255 },
                    ],
                );
            }
        }
        image
    }

    #[test]
    fn roundtrip_rgba() {
        let image = pattern(17, 9);
        let encoded = encode_png(&image);
        let decoded = decode_png(&encoded).unwrap();
        assert_eq!(decoded.width(), 17);
        assert_eq!(decoded.height(), 9);
        assert_eq!(decoded.rgba(), image.rgba());
    }

    #[test]
    fn roundtrip_single_pixel() {
        let mut image = Image::new(1, 1).unwrap();
        image.set_pixel(0, 0, [1, 2, 3, 4]);
        let decoded = decode_png(&encode_png(&image)).unwrap();
        assert_eq!(decoded.pixel(0, 0), Some([1, 2, 3, 4]));
    }

    #[test]
    fn rejects_bad_signature_and_truncation() {
        assert!(decode_png(b"").is_err());
        assert!(decode_png(b"not a png").is_err());
        let encoded = encode_png(&pattern(4, 4));
        assert!(decode_png(&encoded[..encoded.len() - 4]).is_err());
        let mut corrupted = encoded.clone();
        corrupted[20] ^= 1;
        assert!(decode_png(&corrupted).is_err());
    }

    #[test]
    fn header_fields_are_sane() {
        let encoded = encode_png(&pattern(3, 2));
        assert_eq!(&encoded[..8], &SIGNATURE);
        let chunks = read_chunks(&encoded).unwrap();
        let kinds: Vec<[u8; 4]> = chunks.iter().map(|chunk| chunk.kind).collect();
        assert_eq!(kinds, vec![*b"IHDR", *b"IDAT", *b"IEND"]);
        assert_eq!(chunks[0].data[8], 8);
        assert_eq!(chunks[0].data[9], 6);
    }

    fn build_png(
        width: u32,
        height: u32,
        color_type: u8,
        channels: usize,
        filters: &[u8],
        rows: &[u8],
        extra: &[(&[u8; 4], Vec<u8>)],
    ) -> Vec<u8> {
        let stride = width as usize * channels;
        assert_eq!(rows.len(), stride * height as usize);
        let mut filtered = Vec::new();
        let mut previous = vec![0u8; stride];
        for y in 0..height as usize {
            let filter = filters[y as usize % filters.len()];
            filtered.push(filter);
            let row = &rows[y * stride..(y + 1) * stride];
            for x in 0..stride {
                let left = if x >= channels { row[x - channels] } else { 0 };
                let up = previous[x];
                let up_left = if x >= channels { previous[x - channels] } else { 0 };
                let value = match filter {
                    0 => row[x],
                    1 => row[x].wrapping_sub(left),
                    2 => row[x].wrapping_sub(up),
                    3 => row[x].wrapping_sub(((left as u16 + up as u16) / 2) as u8),
                    4 => {
                        let p = left as i16 + up as i16 - up_left as i16;
                        let pa = (p - left as i16).abs();
                        let pb = (p - up as i16).abs();
                        let pc = (p - up_left as i16).abs();
                        let predictor = if pa <= pb && pa <= pc {
                            left
                        } else if pb <= pc {
                            up
                        } else {
                            up_left
                        };
                        row[x].wrapping_sub(predictor)
                    }
                    other => panic!("bad filter {other}"),
                };
                filtered.push(value);
            }
            previous.copy_from_slice(row);
        }
        let mut out = Vec::new();
        out.extend_from_slice(&SIGNATURE);
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[8, color_type, 0, 0, 0]);
        write_chunk(&mut out, b"IHDR", &ihdr);
        for (kind, data) in extra {
            write_chunk(&mut out, kind, data);
        }
        write_chunk(&mut out, b"IDAT", &compress(&filtered));
        write_chunk(&mut out, b"IEND", &[]);
        out
    }

    #[test]
    fn decodes_all_filters_and_color_types() {
        // 3x4 RGB with every filter type in turn.
        let mut rgb = Vec::new();
        for y in 0..4u8 {
            for x in 0..3u8 {
                rgb.extend_from_slice(&[x * 20 + 1, y * 30 + 2, x * y + 3]);
            }
        }
        let png = build_png(3, 4, 2, 3, &[0, 1, 2, 3, 4], &rgb, &[]);
        let image = decode_png(&png).unwrap();
        for y in 0..4u32 {
            for x in 0..3u32 {
                let i = (y * 3 + x) as usize * 3;
                assert_eq!(
                    image.pixel(x, y),
                    Some([rgb[i], rgb[i + 1], rgb[i + 2], 255]),
                    "pixel {x},{y}"
                );
            }
        }

        // Grayscale + alpha, filter 4.
        let ga = [10u8, 255, 20, 128, 30, 0, 40, 200];
        let png = build_png(2, 2, 4, 2, &[4], &ga, &[]);
        let image = decode_png(&png).unwrap();
        assert_eq!(image.pixel(0, 0), Some([10, 10, 10, 255]));
        assert_eq!(image.pixel(1, 1), Some([40, 40, 40, 200]));

        // Indexed, filter 1 with a tRNS alpha table.
        let indices = [0u8, 1, 2, 1];
        let palette = vec![255u8, 0, 0, 0, 255, 0, 0, 0, 255];
        let alpha = vec![255u8, 64, 0];
        let png = build_png(
            2,
            2,
            3,
            1,
            &[1],
            &indices,
            &[(b"PLTE", palette), (b"tRNS", alpha)],
        );
        let image = decode_png(&png).unwrap();
        assert_eq!(image.pixel(0, 0), Some([255, 0, 0, 255]));
        assert_eq!(image.pixel(1, 0), Some([0, 255, 0, 64]));
        assert_eq!(image.pixel(0, 1), Some([0, 0, 255, 0]));
        assert_eq!(image.pixel(1, 1), Some([0, 255, 0, 64]));
    }

    #[test]
    fn rejects_malformed_headers() {
        let base = pattern(2, 2);
        let encoded = encode_png(&base);
        let chunks = read_chunks(&encoded).unwrap();
        // Interlaced flag.
        let mut ihdr = chunks[0].data.to_vec();
        ihdr[12] = 1;
        let mut out = Vec::new();
        out.extend_from_slice(&SIGNATURE);
        write_chunk(&mut out, b"IHDR", &ihdr);
        write_chunk(&mut out, b"IDAT", &compress(&[0; 4]));
        write_chunk(&mut out, b"IEND", &[]);
        assert!(decode_png(&out).is_err());
        // Unknown critical chunk.
        let mut out = Vec::new();
        out.extend_from_slice(&SIGNATURE);
        write_chunk(&mut out, b"IHDR", &chunks[0].data);
        write_chunk(&mut out, b"ZZZZ", &[]);
        write_chunk(&mut out, b"IDAT", &compress(&[0; 4]));
        write_chunk(&mut out, b"IEND", &[]);
        assert!(decode_png(&out).is_err());
    }
}
