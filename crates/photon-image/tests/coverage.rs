//! Public-API coverage for hashes, zlib, PNG, TGA and image buffers.

use photon_image::{crc, zlib, Image, ImageError};

// @@TEST crc_and_adler_match_known_vectors
#[test]
fn crc_and_adler_match_known_vectors() {
    assert_eq!(crc::crc32(b"123456789"), 0xCBF4_3926);
    assert_eq!(crc::crc32(b""), 0);
    assert_eq!(crc::adler32(b"Wikipedia"), 0x11E6_0398);
    assert_eq!(crc::adler32(b""), 1);
}

// @@TEST zlib_roundtrips_empty_and_large_buffers
#[test]
fn zlib_roundtrips_empty_and_large_buffers() {
    for length in [0usize, 1, 7, 255, 65_537, 100_000] {
        let data: Vec<u8> = (0..length).map(|index| (index * 31 + 7) as u8).collect();
        let compressed = zlib::compress(&data);
        assert!(!compressed.is_empty());
        let decoded = zlib::decompress(&compressed, data.len().max(1)).expect("decompress");
        assert_eq!(decoded, data, "length {length}");
    }
}

// @@TEST png_roundtrips_rgba_with_odd_dimensions
#[test]
fn png_roundtrips_rgba_with_odd_dimensions() {
    let mut image = Image::new(17, 9).expect("image");
    for y in 0..9 {
        for x in 0..17 {
            image.set_pixel(x, y, [x as u8 * 13, y as u8 * 27, (x + y) as u8 * 9, 128 + (x % 3) as u8]);
        }
    }
    let png = image.to_png();
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    let decoded = Image::from_png(&png).expect("decode");
    assert_eq!(decoded, image);
}

// @@TEST tga_roundtrips_true_color_and_alpha
#[test]
fn tga_roundtrips_true_color_and_alpha() {
    let mut image = Image::filled(11, 5, [10, 20, 30, 40]).expect("image");
    image.set_pixel(3, 2, [250, 5, 90, 255]);
    let tga = image.to_tga().expect("encode");
    let decoded = Image::from_tga(&tga).expect("decode");
    assert_eq!(decoded, image);
}

// @@TEST image_bounds_clear_and_nearest_sampling
#[test]
fn image_bounds_clear_and_nearest_sampling() {
    let mut image = Image::new(2, 2).expect("image");
    assert!(!image.set_pixel(2, 0, [1, 2, 3, 4]));
    assert!(!image.set_pixel(0, 2, [1, 2, 3, 4]));
    assert!(image.set_pixel(0, 0, [255, 0, 0, 255]));
    assert!(image.set_pixel(1, 0, [0, 255, 0, 255]));
    assert_eq!(image.sample_nearest(0.25, 0.25), [255, 0, 0, 255]);
    assert_eq!(image.sample_nearest(0.75, 0.25), [0, 255, 0, 255]);
    assert_eq!(image.sample_nearest(1.25, 0.25), [255, 0, 0, 255]);
    image.clear([9, 8, 7, 6]);
    assert_eq!(image.pixel(1, 1), Some([9, 8, 7, 6]));
    assert_eq!(image.pixel(2, 0), None);
}

// @@TEST malformed_png_is_rejected
#[test]
fn malformed_png_is_rejected() {
    assert!(matches!(Image::from_png(b"not a png"), Err(ImageError::BadSignature)));
    assert!(Image::from_png(b"\x89PNG\r\n\x1a\n").is_err());
    let mut png = Image::filled(4, 4, [1, 2, 3, 4]).unwrap().to_png();
    png.truncate(png.len() / 2);
    assert!(Image::from_png(&png).is_err());
}

// @@TEST malformed_tga_is_rejected
#[test]
fn malformed_tga_is_rejected() {
    assert!(Image::from_tga(&[]).is_err());
    assert!(Image::from_tga(&[0u8; 18]).is_err());
    let mut tga = Image::filled(4, 4, [1, 2, 3, 4]).unwrap().to_tga().unwrap();
    tga.truncate(20);
    assert!(Image::from_tga(&tga).is_err());
}

// @@TEST raw_rgba_length_is_validated
#[test]
fn raw_rgba_length_is_validated() {
    assert!(matches!(
        Image::from_rgba(2, 2, vec![0; 15]),
        Err(ImageError::BadDimensions)
    ));
    assert!(matches!(Image::new(0, 4), Err(ImageError::BadDimensions)));
    let image = Image::from_rgba(1, 1, vec![1, 2, 3, 4]).expect("valid");
    assert_eq!(image.rgba(), &[1, 2, 3, 4]);
    assert_eq!(image.pixels(), 1);
}
