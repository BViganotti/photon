//! Minimal zlib/deflate implementation.
//!
//! The decoder supports stored, fixed-Huffman and dynamic-Huffman deflate
//! blocks, as required by PNG. The encoder emits stored blocks, which keeps the
//! writer small while producing a fully valid zlib stream.

use crate::crc::adler32;

const MAX_BITS: usize = 15;

/// Compress bytes into a zlib stream using stored deflate blocks.
pub fn compress(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + data.len() / 65_535 * 5 + 16);
    // CMF: deflate, 32 KiB window. FLG: no dictionary, check bits.
    out.push(0x78);
    out.push(0x01);
    let mut offset = 0usize;
    loop {
        let remaining = data.len() - offset;
        let len = remaining.min(65_535);
        let last = offset + len >= data.len();
        out.push(if last { 0x01 } else { 0x00 });
        let len16 = len as u16;
        out.extend_from_slice(&len16.to_le_bytes());
        out.extend_from_slice(&(!len16).to_le_bytes());
        out.extend_from_slice(&data[offset..offset + len]);
        offset += len;
        if last {
            break;
        }
    }
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

/// Decompress a zlib stream, failing if output would exceed `max_output`.
pub fn decompress(data: &[u8], max_output: usize) -> Result<Vec<u8>, String> {
    if data.len() < 6 {
        return Err("zlib stream is too short".to_string());
    }
    let cmf = data[0];
    let flg = data[1];
    if cmf & 0x0F != 8 {
        return Err("zlib compression method is not deflate".to_string());
    }
    if cmf >> 4 > 7 {
        return Err("zlib window size is invalid".to_string());
    }
    if ((cmf as u16) << 8 | flg as u16) % 31 != 0 {
        return Err("zlib header check bits are invalid".to_string());
    }
    if flg & 0x20 != 0 {
        return Err("zlib preset dictionaries are not supported".to_string());
    }
    let mut reader = BitReader {
        data,
        byte: 2,
        bit: 0,
    };
    let output = inflate(&mut reader, max_output)?;
    reader.align();
    if reader.byte + 4 != data.len() {
        return Err("zlib stream has trailing or missing bytes".to_string());
    }
    let expected = ((data[reader.byte] as u32) << 24)
        | ((data[reader.byte + 1] as u32) << 16)
        | ((data[reader.byte + 2] as u32) << 8)
        | data[reader.byte + 3] as u32;
    if adler32(&output) != expected {
        return Err("zlib Adler-32 mismatch".to_string());
    }
    Ok(output)
}

struct BitReader<'a> {
    data: &'a [u8],
    byte: usize,
    bit: u8,
}

impl<'a> BitReader<'a> {
    fn read_bit(&mut self) -> Result<u32, String> {
        if self.byte >= self.data.len() {
            return Err("unexpected end of deflate stream".to_string());
        }
        let value = (self.data[self.byte] >> self.bit) & 1;
        self.bit += 1;
        if self.bit == 8 {
            self.bit = 0;
            self.byte += 1;
        }
        Ok(value as u32)
    }

    fn read_bits(&mut self, count: u8) -> Result<u32, String> {
        let mut value = 0u32;
        for index in 0..count {
            value |= self.read_bit()? << index;
        }
        Ok(value)
    }

    fn align(&mut self) {
        if self.bit != 0 {
            self.bit = 0;
            self.byte += 1;
        }
    }

    fn read_bytes(&mut self, count: usize) -> Result<&'a [u8], String> {
        self.align();
        let end = self
            .byte
            .checked_add(count)
            .ok_or_else(|| "deflate length overflow".to_string())?;
        if end > self.data.len() {
            return Err("unexpected end of deflate stream".to_string());
        }
        let slice = &self.data[self.byte..end];
        self.byte = end;
        Ok(slice)
    }
}

struct Huffman {
    counts: [u16; MAX_BITS + 1],
    symbols: Vec<u16>,
}

impl Huffman {
    fn new(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; MAX_BITS + 1];
        for &length in lengths {
            if length as usize > MAX_BITS {
                return Err("deflate code length is too large".to_string());
            }
            counts[length as usize] += 1;
        }
        let mut left = 1i32;
        for length in 1..=MAX_BITS {
            left <<= 1;
            left -= counts[length] as i32;
            if left < 0 {
                return Err("over-subscribed deflate Huffman tree".to_string());
            }
        }
        let mut offsets = [0u16; MAX_BITS + 1];
        for length in 1..MAX_BITS {
            offsets[length + 1] = offsets[length] + counts[length];
        }
        let total = lengths.iter().filter(|&&length| length != 0).count();
        if total > lengths.len() {
            return Err("deflate Huffman tree is too large".to_string());
        }
        let mut symbols = vec![0u16; total];
        let mut next = offsets;
        for (symbol, &length) in lengths.iter().enumerate() {
            if length != 0 {
                let slot = next[length as usize] as usize;
                if slot >= symbols.len() {
                    return Err("deflate Huffman symbol overflow".to_string());
                }
                symbols[slot] = symbol as u16;
                next[length as usize] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, reader: &mut BitReader<'_>) -> Result<u16, String> {
        if self.symbols.is_empty() {
            return Err("deflate Huffman tree is empty".to_string());
        }
        let mut code = 0u32;
        let mut first = 0u32;
        let mut index = 0usize;
        for length in 1..=MAX_BITS {
            code |= reader.read_bit()?;
            let count = self.counts[length] as u32;
            if code < first + count {
                let slot = index + (code - first) as usize;
                return self
                    .symbols
                    .get(slot)
                    .copied()
                    .ok_or_else(|| "deflate Huffman symbol out of range".to_string());
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("invalid deflate Huffman code".to_string())
    }
}

fn fixed_literal_tree() -> Huffman {
    let mut lengths = vec![0u8; 288];
    for (symbol, length) in lengths.iter_mut().enumerate() {
        *length = match symbol {
            0..=143 => 8,
            144..=255 => 9,
            256..=279 => 7,
            _ => 8,
        };
    }
    Huffman::new(&lengths).expect("fixed literal tree is valid")
}

fn fixed_distance_tree() -> Huffman {
    Huffman::new(&[5u8; 32]).expect("fixed distance tree is valid")
}

const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
    131, 163, 195, 227, 258,
];
const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DISTANCE_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DISTANCE_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
    13, 13,
];

fn inflate(reader: &mut BitReader<'_>, max_output: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    loop {
        let last = reader.read_bit()?;
        let block_type = reader.read_bits(2)?;
        match block_type {
            0 => inflate_stored(reader, &mut out, max_output)?,
            1 => {
                let literals = fixed_literal_tree();
                let distances = fixed_distance_tree();
                inflate_huffman(reader, &mut out, max_output, &literals, &distances)?;
            }
            2 => {
                let (literals, distances) = read_dynamic_trees(reader)?;
                inflate_huffman(reader, &mut out, max_output, &literals, &distances)?;
            }
            _ => return Err("reserved deflate block type".to_string()),
        }
        if last == 1 {
            break;
        }
    }
    Ok(out)
}

fn inflate_stored(
    reader: &mut BitReader<'_>,
    out: &mut Vec<u8>,
    max_output: usize,
) -> Result<(), String> {
    reader.align();
    let len = reader.read_bits(16)? as usize;
    let nlen = reader.read_bits(16)? as usize;
    if len != (!nlen & 0xFFFF) {
        return Err("stored deflate block length check failed".to_string());
    }
    if out.len().saturating_add(len) > max_output {
        return Err("decompressed data exceeds the limit".to_string());
    }
    let bytes = reader.read_bytes(len)?;
    out.extend_from_slice(bytes);
    Ok(())
}

fn read_dynamic_trees(reader: &mut BitReader<'_>) -> Result<(Huffman, Huffman), String> {
    let literal_count = reader.read_bits(5)? as usize + 257;
    let distance_count = reader.read_bits(5)? as usize + 1;
    let code_count = reader.read_bits(4)? as usize + 4;
    if literal_count > 286 || distance_count > 32 || code_count > 19 {
        return Err("dynamic deflate counts are invalid".to_string());
    }
    const ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let mut code_lengths = [0u8; 19];
    for &slot in ORDER.iter().take(code_count) {
        code_lengths[slot] = reader.read_bits(3)? as u8;
    }
    let code_tree = Huffman::new(&code_lengths)?;
    let total = literal_count + distance_count;
    let mut lengths = Vec::with_capacity(total);
    while lengths.len() < total {
        let symbol = code_tree.decode(reader)?;
        match symbol {
            0..=15 => lengths.push(symbol as u8),
            16 => {
                let previous = *lengths
                    .last()
                    .ok_or_else(|| "deflate repeat code has no previous length".to_string())?;
                let repeat = reader.read_bits(2)? as usize + 3;
                if lengths.len() + repeat > total {
                    return Err("deflate code length repeat overflows".to_string());
                }
                for _ in 0..repeat {
                    lengths.push(previous);
                }
            }
            17 => {
                let repeat = reader.read_bits(3)? as usize + 3;
                if lengths.len() + repeat > total {
                    return Err("deflate zero repeat overflows".to_string());
                }
                lengths.extend(std::iter::repeat_n(0u8, repeat));
            }
            18 => {
                let repeat = reader.read_bits(7)? as usize + 11;
                if lengths.len() + repeat > total {
                    return Err("deflate long zero repeat overflows".to_string());
                }
                lengths.extend(std::iter::repeat_n(0u8, repeat));
            }
            _ => return Err("invalid deflate code length symbol".to_string()),
        }
    }
    if lengths[256] == 0 {
        return Err("deflate literal tree has no end-of-block symbol".to_string());
    }
    let literals = Huffman::new(&lengths[..literal_count])?;
    let distances = Huffman::new(&lengths[literal_count..])?;
    Ok((literals, distances))
}

fn inflate_huffman(
    reader: &mut BitReader<'_>,
    out: &mut Vec<u8>,
    max_output: usize,
    literals: &Huffman,
    distances: &Huffman,
) -> Result<(), String> {
    loop {
        let symbol = literals.decode(reader)?;
        match symbol {
            0..=255 => {
                if out.len() >= max_output {
                    return Err("decompressed data exceeds the limit".to_string());
                }
                out.push(symbol as u8);
            }
            256 => return Ok(()),
            257..=285 => {
                let index = (symbol - 257) as usize;
                let length = LENGTH_BASE[index] as usize
                    + reader.read_bits(LENGTH_EXTRA[index])? as usize;
                let distance_symbol = distances.decode(reader)? as usize;
                if distance_symbol >= 30 {
                    return Err("invalid deflate distance symbol".to_string());
                }
                let distance = DISTANCE_BASE[distance_symbol] as usize
                    + reader.read_bits(DISTANCE_EXTRA[distance_symbol])? as usize;
                if distance == 0 || distance > out.len() {
                    return Err("deflate distance is out of range".to_string());
                }
                if out.len().saturating_add(length) > max_output {
                    return Err("decompressed data exceeds the limit".to_string());
                }
                for _ in 0..length {
                    let byte = out[out.len() - distance];
                    out.push(byte);
                }
            }
            _ => return Err("invalid deflate length symbol".to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip(data: &[u8]) {
        let compressed = compress(data);
        let decompressed = decompress(&compressed, 1 << 20).unwrap();
        assert_eq!(decompressed, data);
    }

    #[test]
    fn stored_roundtrips() {
        roundtrip(b"");
        roundtrip(b"a");
        roundtrip(b"hello, photon");
        roundtrip(&vec![0xA5u8; 70_000]);
        let mut patterned = Vec::new();
        for i in 0..10_000u32 {
            patterned.extend_from_slice(&i.to_le_bytes());
        }
        roundtrip(&patterned);
    }

    #[test]
    fn decodes_fixed_huffman() {
        let compressed =
            hex("78dacb48cdc9c957c8402701680308b1");
        let text = decompress(&compressed, 1024).unwrap();
        assert_eq!(text, b"hello hello hello hello");
    }

    #[test]
    fn decodes_dynamic_huffman() {
        let compressed = hex(concat!(
            "78da2590c10d003108c3fe4cc12a0904d87fa24b759f4a2d05ec04c5bbdbe6613770",
            "eae000486c2fb2efb2a7fb844d9638b9d9525cbedfbd5b93c3732d770e0745c456",
            "65a3337b73624e196eaf77c74d64e7deec20335c0d7465145320df8416a346ac529",
            "674734768675d50762c1a5ba87b2c796dd69885aa2152aa0d950da2e32a9ec9d05d",
            "d1c7551e2656a81e2f7923cd98b624bcd0dc32a06686fadb1dc7d246438bd1f041",
            "8dfc7e3215025ca23dbf78d5c5dd541a9afd7294054d4e4edc9b98377a4bda4c8e",
            "9e316d98a909f9c57904dbd1ad451d06647727e38ad95e266935c7859762c9a1c2",
            "06f7569ecd764a3e03ae7f37276c04"
        ));
        let text = decompress(&compressed, 4096).unwrap();
        assert_eq!(text.len(), 475);
        assert_eq!(text.first(), Some(&10));
        assert_eq!(text.last(), Some(&10));
        let expected_prefix = b"\nBEBHHHG";
        assert_eq!(&text[..8], expected_prefix);
    }

    fn hex(text: &str) -> Vec<u8> {
        let mut bytes = Vec::new();
        let chars: Vec<char> = text.chars().collect();
        for pair in chars.chunks(2) {
            let high = pair[0].to_digit(16).unwrap() as u8;
            let low = pair.get(1).map(|c| c.to_digit(16).unwrap() as u8).unwrap_or(0);
            bytes.push(high << 4 | low);
        }
        bytes
    }

    #[test]
    fn rejects_malformed_streams() {
        assert!(decompress(&[], 1024).is_err());
        assert!(decompress(&[0x78, 0x01], 1024).is_err());
        assert!(decompress(&[0x00, 0x00, 0, 0, 0, 0], 1024).is_err());
        let mut compressed = compress(b"hello");
        let last = compressed.len() - 1;
        compressed[last] ^= 0xFF;
        assert!(decompress(&compressed, 1024).is_err());
        let compressed = compress(b"hello world");
        assert!(decompress(&compressed, 4).is_err());
        let mut bad = compress(b"hello");
        bad[2] = 0x07;
        assert!(decompress(&bad, 1024).is_err());
    }
}
