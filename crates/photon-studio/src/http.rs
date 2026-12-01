//! A deliberately small HTTP/1.1 server for the loopback Studio.
//!
//! There is no TLS, keep-alive, chunked transfer or compression: the Studio is
//! a local single-user tool. Requests are bounded in size, headers are parsed
//! case-insensitively and every response closes the connection.

use std::collections::BTreeMap;
use std::fmt;
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::time::Duration;

use crate::json::Json;

/// Maximum request head size.
pub const MAX_HEAD: usize = 64 * 1024;
/// Maximum request body size.
pub const MAX_BODY: usize = 2 * 1024 * 1024;

/// A parsed request.
#[derive(Clone, Debug)]
pub struct Request {
    /// Uppercase method.
    pub method: String,
    /// Path without the query string.
    pub path: String,
    /// Raw query string.
    pub query: String,
    /// Lowercase header names.
    pub headers: BTreeMap<String, String>,
    /// Request body.
    pub body: Vec<u8>,
}

impl Request {
    /// A body member decoded from JSON.
    pub fn json(&self) -> Result<Json, HttpError> {
        let text = std::str::from_utf8(&self.body)
            .map_err(|_| HttpError::BadRequest("body is not UTF-8".into()))?;
        Json::parse(text).map_err(|error| HttpError::BadRequest(error.to_string()))
    }

    /// A query parameter by name.
    pub fn query_param(&self, name: &str) -> Option<String> {
        self.query.split('&').find_map(|pair| {
            let (key, value) = pair.split_once('=')?;
            if percent_decode(key) == name {
                Some(percent_decode(value))
            } else {
                None
            }
        })
    }
}

/// A response.
#[derive(Clone, Debug)]
pub struct Response {
    /// Status code.
    pub status: u16,
    /// Content type.
    pub content_type: String,
    /// Body bytes.
    pub body: Vec<u8>,
}

impl Response {
    /// A JSON response.
    pub fn json(value: &Json) -> Self {
        Self {
            status: 200,
            content_type: "application/json; charset=utf-8".into(),
            body: value.stringify().into_bytes(),
        }
    }

    /// A JSON response with a status code.
    pub fn json_status(status: u16, value: &Json) -> Self {
        let mut response = Self::json(value);
        response.status = status;
        response
    }

    /// A UTF-8 text response.
    pub fn text(status: u16, content_type: &str, body: impl Into<Vec<u8>>) -> Self {
        Self {
            status,
            content_type: format!("{content_type}; charset=utf-8"),
            body: body.into(),
        }
    }

    /// A binary response.
    pub fn bytes(content_type: &str, body: Vec<u8>) -> Self {
        Self {
            status: 200,
            content_type: content_type.into(),
            body,
        }
    }

    /// A 404 response.
    pub fn not_found(path: &str) -> Self {
        Self::text(
            404,
            "text/plain",
            format!("not found: {path}\nTry the Studio at /\n"),
        )
    }

    /// An error response in the API's JSON envelope.
    pub fn error(status: u16, message: impl Into<String>) -> Self {
        Self::json_status(
            status,
            &Json::obj([
                ("ok", Json::Bool(false)),
                ("error", Json::String(message.into())),
            ]),
        )
    }
}

/// A request parsing or I/O failure.
#[derive(Debug)]
pub enum HttpError {
    /// The request could not be parsed.
    BadRequest(String),
    /// The request exceeded a size limit.
    TooLarge,
    /// Socket I/O failed.
    Io(io::Error),
}

impl fmt::Display for HttpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HttpError::BadRequest(message) => write!(f, "bad request: {message}"),
            HttpError::TooLarge => f.write_str("request is too large"),
            HttpError::Io(error) => write!(f, "socket error: {error}"),
        }
    }
}

impl std::error::Error for HttpError {}

impl From<io::Error> for HttpError {
    fn from(error: io::Error) -> Self {
        HttpError::Io(error)
    }
}

/// Read one request from a connection.
pub fn read_request(stream: &mut TcpStream) -> Result<Request, HttpError> {
    stream.set_read_timeout(Some(Duration::from_secs(15)))?;
    let mut buffer = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];
    let head_end = loop {
        if let Some(index) = find_head_end(&buffer) {
            break index;
        }
        if buffer.len() > MAX_HEAD {
            return Err(HttpError::TooLarge);
        }
        let read = stream.read(&mut chunk)?;
        if read == 0 {
            return Err(HttpError::BadRequest("connection closed during headers".into()));
        }
        buffer.extend_from_slice(&chunk[..read]);
    };
    let head = std::str::from_utf8(&buffer[..head_end])
        .map_err(|_| HttpError::BadRequest("headers are not UTF-8".into()))?;
    let parsed = parse_head(head)?;
    let content_length = parsed
        .headers
        .get("content-length")
        .map(|value| {
            value
                .trim()
                .parse::<usize>()
                .map_err(|_| HttpError::BadRequest("invalid Content-Length".into()))
        })
        .transpose()?
        .unwrap_or(0);
    if content_length > MAX_BODY {
        return Err(HttpError::TooLarge);
    }
    if parsed.headers.contains_key("transfer-encoding") {
        return Err(HttpError::BadRequest(
            "chunked transfer encoding is not supported".into(),
        ));
    }
    let body_start = head_end + 4;
    let mut body = buffer[body_start..].to_vec();
    if body.len() < content_length {
        body.reserve(content_length - body.len());
    }
    while body.len() < content_length {
        let read = stream.read(&mut chunk)?;
        if read == 0 {
            return Err(HttpError::BadRequest("connection closed during body".into()));
        }
        body.extend_from_slice(&chunk[..read]);
    }
    body.truncate(content_length);
    Ok(Request {
        method: parsed.method,
        path: parsed.path,
        query: parsed.query,
        headers: parsed.headers,
        body,
    })
}

/// Write a full response and flush.
pub fn write_response(stream: &mut TcpStream, response: &Response) -> io::Result<()> {
    stream.set_write_timeout(Some(Duration::from_secs(15)))?;
    let reason = reason_phrase(response.status);
    let header = format!(
        "HTTP/1.1 {} {}\r\n\
         Content-Type: {}\r\n\
         Content-Length: {}\r\n\
         Cache-Control: no-store\r\n\
         X-Content-Type-Options: nosniff\r\n\
         Referrer-Policy: no-referrer\r\n\
         Connection: close\r\n\r\n",
        response.status,
        reason,
        response.content_type,
        response.body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(&response.body)?;
    stream.flush()
}

struct Head {
    method: String,
    path: String,
    query: String,
    headers: BTreeMap<String, String>,
}

fn parse_head(head: &str) -> Result<Head, HttpError> {
    let mut lines = head.split("\r\n");
    let request_line = lines
        .next()
        .ok_or_else(|| HttpError::BadRequest("missing request line".into()))?;
    let mut parts = request_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| HttpError::BadRequest("missing method".into()))?
        .to_ascii_uppercase();
    let target = parts
        .next()
        .ok_or_else(|| HttpError::BadRequest("missing target".into()))?;
    let version = parts
        .next()
        .ok_or_else(|| HttpError::BadRequest("missing HTTP version".into()))?;
    if parts.next().is_some() {
        return Err(HttpError::BadRequest("malformed request line".into()));
    }
    if !matches!(method.as_str(), "GET" | "POST" | "HEAD") {
        return Err(HttpError::BadRequest(format!("unsupported method {method}")));
    }
    if !version.starts_with("HTTP/1.") {
        return Err(HttpError::BadRequest("unsupported HTTP version".into()));
    }
    if !target.starts_with('/') {
        return Err(HttpError::BadRequest("target must be an absolute path".into()));
    }
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let mut headers = BTreeMap::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let (name, value) = line
            .split_once(':')
            .ok_or_else(|| HttpError::BadRequest("malformed header".into()))?;
        if name.is_empty() || name.contains(' ') {
            return Err(HttpError::BadRequest("malformed header name".into()));
        }
        headers.insert(name.to_ascii_lowercase(), value.trim().to_string());
    }
    Ok(Head {
        method,
        path: path.to_string(),
        query: query.to_string(),
        headers,
    })
}

fn find_head_end(buffer: &[u8]) -> Option<usize> {
    buffer.windows(4).position(|window| window == b"\r\n\r\n")
}

fn reason_phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        201 => "Created",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        500 => "Internal Server Error",
        _ => "Status",
    }
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' && index + 2 < bytes.len() {
            let high = hex(bytes[index + 1]);
            let low = hex(bytes[index + 2]);
            if let (Some(high), Some(low)) = (high, low) {
                out.push(high << 4 | low);
                index += 3;
                continue;
            }
        }
        if bytes[index] == b'+' {
            out.push(b' ');
        } else {
            out.push(bytes[index]);
        }
        index += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::net::{TcpListener, TcpStream};

    #[test]
    fn parses_request_heads() {
        let head = "POST /api/render?x=1 HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: 2\r\nHost: localhost\r\n";
        let parsed = parse_head(head).unwrap();
        assert_eq!(parsed.method, "POST");
        assert_eq!(parsed.path, "/api/render");
        assert_eq!(parsed.query, "x=1");
        assert_eq!(parsed.headers.get("content-length").map(String::as_str), Some("2"));
        assert!(parse_head("GET / HTTP/1.1\r\nBad Header: x").is_err());
        assert!(parse_head("GET relative HTTP/1.1").is_err());
        assert!(parse_head("DELETE / HTTP/1.1").is_err());
    }

    #[test]
    fn decodes_query_values() {
        let head = "GET /api/status?name=photon%20run&plus=1+2 HTTP/1.1\r\n";
        let parsed = parse_head(head).unwrap();
        let request = Request {
            method: "GET".into(),
            path: parsed.path,
            query: parsed.query,
            headers: parsed.headers,
            body: Vec::new(),
        };
        assert_eq!(request.query_param("name").as_deref(), Some("photon run"));
        assert_eq!(request.query_param("plus").as_deref(), Some("1 2"));
        assert_eq!(request.query_param("missing"), None);
    }

    #[test]
    fn exchanges_a_request_over_tcp() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let request = read_request(&mut stream).unwrap();
            assert_eq!(request.method, "POST");
            assert_eq!(request.path, "/echo");
            assert_eq!(request.body, b"hello");
            let response = Response::text(200, "text/plain", "world");
            write_response(&mut stream, &response).unwrap();
        });
        let mut client = TcpStream::connect(address).unwrap();
        client
            .write_all(b"POST /echo HTTP/1.1\r\nHost: x\r\nContent-Length: 5\r\n\r\nhello")
            .unwrap();
        let mut reader = BufReader::new(client.try_clone().unwrap());
        let mut status = String::new();
        reader.read_line(&mut status).unwrap();
        assert!(status.starts_with("HTTP/1.1 200"), "{status}");
        let mut content_length = None;
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            if line == "\r\n" {
                break;
            }
            if let Some(value) = line.strip_prefix("Content-Length: ") {
                content_length = Some(value.trim().parse::<usize>().unwrap());
            }
        }
        let mut body = vec![0u8; content_length.unwrap()];
        reader.read_exact(&mut body).unwrap();
        assert_eq!(body, b"world");
        server.join().unwrap();
    }
}
