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

