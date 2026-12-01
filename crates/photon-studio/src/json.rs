//! A small JSON parser and serializer used by the Studio API.
//!
//! The Studio ships no external crates, so this module implements the JSON
//! subset it needs: objects, arrays, strings, finite numbers, booleans and
//! null. Parsing is depth-limited and rejects trailing data, non-finite
//! numbers and invalid escapes.

use std::collections::BTreeMap;
use std::fmt;

/// Maximum nesting depth accepted by the parser.
pub const MAX_DEPTH: usize = 64;
/// Maximum input length accepted by the parser.
pub const MAX_INPUT: usize = 4 * 1024 * 1024;

/// A JSON value.
#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    /// `null`.
    Null,
    /// `true` or `false`.
    Bool(bool),
    /// A finite number.
    Number(f64),
    /// A string.
    String(String),
    /// An array.
    Array(Vec<Json>),
    /// An object with stable key order.
    Object(BTreeMap<String, Json>),
}

impl Json {
    /// An empty object.
    pub fn object() -> Self {
        Json::Object(BTreeMap::new())
    }

    /// Build an object from key/value pairs.
    pub fn obj(pairs: impl IntoIterator<Item = (impl Into<String>, Json)>) -> Self {
        Json::Object(
            pairs
                .into_iter()
                .map(|(key, value)| (key.into(), value))
                .collect(),
        )
    }

    /// Build an array.
    pub fn array(items: impl IntoIterator<Item = Json>) -> Self {
        Json::Array(items.into_iter().collect())
    }

    /// A string value.
    pub fn str(value: impl Into<String>) -> Self {
        Json::String(value.into())
    }

    /// Look up an object member.
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(map) => map.get(key),
            _ => None,
        }
    }

    /// Mutable object member.
    pub fn get_mut(&mut self, key: &str) -> Option<&mut Json> {
        match self {
            Json::Object(map) => map.get_mut(key),
            _ => None,
        }
    }

    /// Insert an object member, converting this value to an object if needed.
    pub fn insert(&mut self, key: impl Into<String>, value: Json) {
        if !matches!(self, Json::Object(_)) {
            *self = Json::Object(BTreeMap::new());
        }
        if let Json::Object(map) = self {
            map.insert(key.into(), value);
        }
    }

    /// A string, if this is one.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::String(value) => Some(value),
            _ => None,
        }
    }

    /// A finite number, if this is one.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Number(value) => Some(*value),
            _ => None,
        }
    }

    /// A bool, if this is one.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(value) => Some(*value),
            _ => None,
        }
    }

    /// An array, if this is one.
    pub fn as_array(&self) -> Option<&[Json]> {
        match self {
            Json::Array(items) => Some(items),
            _ => None,
        }
    }

    /// An object, if this is one.
    pub fn as_object(&self) -> Option<&BTreeMap<String, Json>> {
        match self {
            Json::Object(map) => Some(map),
            _ => None,
        }
    }

    /// Parse a JSON document.
    pub fn parse(text: &str) -> Result<Json, JsonError> {
        if text.len() > MAX_INPUT {
            return Err(JsonError::new("input is too large"));
        }
        let mut parser = Parser {
            bytes: text.as_bytes(),
            pos: 0,
            depth: 0,
        };
        parser.skip_whitespace();
        let value = parser.value()?;
        parser.skip_whitespace();
        if parser.pos != parser.bytes.len() {
            return Err(JsonError::new(format!(
                "trailing data at byte {}",
                parser.pos
            )));
        }
        Ok(value)
    }

    /// Serialize to compact JSON.
    pub fn stringify(&self) -> String {
        let mut out = String::new();
        write_json(self, &mut out);
        out
    }
}

impl fmt::Display for Json {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.stringify())
    }
}

/// A parse failure with a byte offset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsonError {
    /// Human-readable message.
    pub message: String,
    /// Byte offset in the input.
    pub offset: usize,
}

impl JsonError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            offset: 0,
        }
    }

    fn at(message: impl Into<String>, offset: usize) -> Self {
        Self {
            message: message.into(),
            offset,
        }
    }
}

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "JSON error at byte {}: {}", self.offset, self.message)
    }
}

impl std::error::Error for JsonError {}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl Parser<'_> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let value = self.peek()?;
        self.pos += 1;
        Some(value)
    }

    fn skip_whitespace(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    fn expect(&mut self, byte: u8) -> Result<(), JsonError> {
        match self.bump() {
            Some(found) if found == byte => Ok(()),
            _ => Err(JsonError::at(
                format!("expected `{}`", byte as char),
                self.pos.saturating_sub(1),
            )),
        }
    }

    fn value(&mut self) -> Result<Json, JsonError> {
        match self.peek() {
            Some(b'{') => self.object(),
            Some(b'[') => self.array(),
            Some(b'"') => Ok(Json::String(self.string()?)),
            Some(b't') => {
                self.literal(b"true")?;
                Ok(Json::Bool(true))
            }
            Some(b'f') => {
                self.literal(b"false")?;
                Ok(Json::Bool(false))
            }
            Some(b'n') => {
                self.literal(b"null")?;
                Ok(Json::Null)
            }
            Some(b'-' | b'0'..=b'9') => self.number(),
            Some(other) => Err(JsonError::at(
                format!("unexpected byte 0x{other:02x}"),
                self.pos,
            )),
            None => Err(JsonError::at("unexpected end of input", self.pos)),
        }
    }

    fn object(&mut self) -> Result<Json, JsonError> {
        self.enter()?;
        self.expect(b'{')?;
        let mut map = BTreeMap::new();
        self.skip_whitespace();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(Json::Object(map));
        }
        loop {
            self.skip_whitespace();
            let key = self.string()?;
            self.skip_whitespace();
            self.expect(b':')?;
            self.skip_whitespace();
            let value = self.value()?;
            map.insert(key, value);
            self.skip_whitespace();
            match self.bump() {
                Some(b',') => continue,
                Some(b'}') => break,
                _ => {
                    return Err(JsonError::at(
                        "expected `,` or `}` in object",
                        self.pos.saturating_sub(1),
                    ))
                }
            }
        }
        self.depth -= 1;
        Ok(Json::Object(map))
    }

    fn array(&mut self) -> Result<Json, JsonError> {
        self.enter()?;
        self.expect(b'[')?;
        let mut items = Vec::new();
        self.skip_whitespace();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(Json::Array(items));
        }
        loop {
            self.skip_whitespace();
            items.push(self.value()?);
            self.skip_whitespace();
            match self.bump() {
                Some(b',') => continue,
                Some(b']') => break,
                _ => {
                    return Err(JsonError::at(
                        "expected `,` or `]` in array",
                        self.pos.saturating_sub(1),
                    ))
                }
            }
        }
        self.depth -= 1;
        Ok(Json::Array(items))
    }

    fn enter(&mut self) -> Result<(), JsonError> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(JsonError::at("nesting is too deep", self.pos));
        }
        Ok(())
    }

    fn literal(&mut self, word: &[u8]) -> Result<(), JsonError> {
        if self.bytes[self.pos..].starts_with(word) {
            self.pos += word.len();
            Ok(())
        } else {
            Err(JsonError::at("invalid literal", self.pos))
        }
    }

    fn string(&mut self) -> Result<String, JsonError> {
        self.expect(b'"')?;
        let mut out = String::new();
        loop {
            match self.bump() {
                Some(b'"') => return Ok(out),
                Some(b'\\') => {
                    let escape = self
                        .bump()
                        .ok_or_else(|| JsonError::at("unterminated escape", self.pos))?;
                    match escape {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let first = self.hex4()?;
                            let code = if (0xD800..=0xDBFF).contains(&first) {
                                self.expect(b'\\')?;
                                self.expect(b'u')?;
                                let second = self.hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&second) {
                                    return Err(JsonError::at(
                                        "invalid low surrogate",
                                        self.pos.saturating_sub(4),
                                    ));
                                }
                                0x10000
                                    + ((first as u32 - 0xD800) << 10)
                                    + (second as u32 - 0xDC00)
                            } else {
                                first as u32
                            };
                            let character = char::from_u32(code).ok_or_else(|| {
                                JsonError::at("invalid unicode escape", self.pos.saturating_sub(4))
                            })?;
                            out.push(character);
                        }
                        other => {
                            return Err(JsonError::at(
                                format!("invalid escape `\\{}`", other as char),
                                self.pos.saturating_sub(1),
                            ))
                        }
                    }
                }
                Some(byte) if byte < 0x20 => {
                    return Err(JsonError::at(
                        "control character in string",
                        self.pos.saturating_sub(1),
                    ))
                }
                Some(byte) if byte < 0x80 => out.push(byte as char),
                Some(byte) => {
                    // Re-decode the UTF-8 sequence starting at this byte.
                    let start = self.pos - 1;
                    let width = utf8_width(byte);
                    if width == 0 || start + width > self.bytes.len() {
                        return Err(JsonError::at("invalid UTF-8 in string", start));
                    }
                    let text = std::str::from_utf8(&self.bytes[start..start + width])
                        .map_err(|_| JsonError::at("invalid UTF-8 in string", start))?;
                    out.push_str(text);
                    self.pos = start + width;
                }
                None => return Err(JsonError::at("unterminated string", self.pos)),
            }
        }
    }

    fn hex4(&mut self) -> Result<u16, JsonError> {
        let mut value = 0u16;
        for _ in 0..4 {
            let byte = self
                .bump()
                .ok_or_else(|| JsonError::at("truncated unicode escape", self.pos))?;
            let digit = match byte {
                b'0'..=b'9' => byte - b'0',
                b'a'..=b'f' => byte - b'a' + 10,
                b'A'..=b'F' => byte - b'A' + 10,
                _ => {
                    return Err(JsonError::at(
                        "invalid hex digit in unicode escape",
                        self.pos.saturating_sub(1),
                    ))
                }
            };
            value = (value << 4) | digit as u16;
        }
        Ok(value)
    }

    fn number(&mut self) -> Result<Json, JsonError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(JsonError::at("invalid number", start)),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(JsonError::at("invalid fraction", self.pos));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(JsonError::at("invalid exponent", self.pos));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let text = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| JsonError::at("invalid number bytes", start))?;
        let value: f64 = text
            .parse()
            .map_err(|_| JsonError::at("invalid number", start))?;
        if !value.is_finite() {
            return Err(JsonError::at("number is not finite", start));
        }
        Ok(Json::Number(value))
    }
}

fn utf8_width(first: u8) -> usize {
    match first {
        0x00..=0x7F => 1,
        0xC2..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF4 => 4,
        _ => 0,
    }
}

fn write_json(value: &Json, out: &mut String) {
    match value {
        Json::Null => out.push_str("null"),
        Json::Bool(true) => out.push_str("true"),
        Json::Bool(false) => out.push_str("false"),
        Json::Number(number) => {
            if number.fract() == 0.0 && number.abs() < 1e15 {
                out.push_str(&format!("{number:.0}"));
            } else {
                out.push_str(&format!("{number}"));
            }
        }
        Json::String(text) => {
            out.push('"');
            for character in text.chars() {
                match character {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    '\u{8}' => out.push_str("\\b"),
                    '\u{c}' => out.push_str("\\f"),
                    character if (character as u32) < 0x20 => {
                        out.push_str(&format!("\\u{:04x}", character as u32));
                    }
                    character => out.push(character),
                }
            }
            out.push('"');
        }
        Json::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index != 0 {
                    out.push(',');
                }
                write_json(item, out);
            }
            out.push(']');
        }
        Json::Object(map) => {
            out.push('{');
            for (index, (key, item)) in map.iter().enumerate() {
                if index != 0 {
                    out.push(',');
                }
                write_json(&Json::String(key.clone()), out);
                out.push(':');
                write_json(item, out);
            }
            out.push('}');
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_objects_and_arrays() {
        let value = Json::parse(r#"{"a":1,"b":[true,null,"x"],"c":{"d":-2.5e2}}"#).unwrap();
        assert_eq!(value.get("a").and_then(Json::as_f64), Some(1.0));
        assert_eq!(value.get("c").and_then(|c| c.get("d")).and_then(Json::as_f64), Some(-250.0));
        let array = value.get("b").and_then(Json::as_array).unwrap();
        assert_eq!(array.len(), 3);
        assert_eq!(array[1], Json::Null);
    }

    #[test]
    fn escapes_roundtrip() {
        let original = "quote\" slash\\ newline\n tab\t emoji \u{1f680}";
        let encoded = Json::String(original.to_string()).stringify();
        let decoded = Json::parse(&encoded).unwrap();
        assert_eq!(decoded.as_str(), Some(original));
        let escaped = Json::parse(r#""\u00e9\u0041\ud83d\ude80""#).unwrap();
        assert_eq!(escaped.as_str(), Some("éA🚀"));
    }

    #[test]
    fn rejects_bad_documents() {
        assert!(Json::parse("").is_err());
        assert!(Json::parse("{").is_err());
        assert!(Json::parse("[1,]").is_err());
        assert!(Json::parse("{} trailing").is_err());
        assert!(Json::parse("\"unterminated").is_err());
        assert!(Json::parse("1e999").is_err());
        let deep = format!("{}{}", "[".repeat(MAX_DEPTH + 2), "]".repeat(MAX_DEPTH + 2));
        assert!(Json::parse(&deep).is_err());
    }

    #[test]
    fn serializer_formats_numbers_and_controls() {
        let value = Json::obj([
            ("pi", Json::Number(3.25)),
            ("count", Json::Number(7.0)),
            ("text", Json::str("a\nb")),
        ]);
        assert_eq!(value.stringify(), r#"{"count":7,"pi":3.25,"text":"a\nb"}"#);
    }

    #[test]
    fn objects_keep_key_order() {
        let value = Json::parse(r#"{"z":1,"a":2}"#).unwrap();
        assert_eq!(value.stringify(), r#"{"a":2,"z":1}"#);
    }
}
