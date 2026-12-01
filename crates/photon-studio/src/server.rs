//! The loopback HTTP server that hosts the Studio.

use std::io;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use crate::api::StudioState;
use crate::assets;
use crate::http::{read_request, write_response, HttpError, Request, Response};

/// A running Studio server.
pub struct RunningStudio {
    address: SocketAddr,
    shutdown: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl RunningStudio {
    /// The bound loopback address.
    pub fn address(&self) -> SocketAddr {
        self.address
    }

    /// The browser URL.
    pub fn url(&self) -> String {
        format!("http://{}/", self.address)
    }

    /// Stop accepting connections and join the accept loop.
    pub fn stop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for RunningStudio {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Bind and serve the Studio on loopback. Use port `0` for an ephemeral port.
pub fn start(port: u16) -> io::Result<RunningStudio> {
    let listener = TcpListener::bind(("127.0.0.1", port))?;
    listener.set_nonblocking(true)?;
    let address = listener.local_addr()?;
    let shutdown = Arc::new(AtomicBool::new(false));
    let flag = shutdown.clone();
    let state = Arc::new(StudioState::new());
    let handle = std::thread::spawn(move || {
        if let Err(error) = serve(listener, state, flag) {
            eprintln!("photon-studio: server stopped: {error}");
        }
    });
    Ok(RunningStudio {
        address,
        shutdown,
        handle: Some(handle),
    })
}

/// Accept requests until `shutdown` is set.
pub fn serve(
    listener: TcpListener,
    state: Arc<StudioState>,
    shutdown: Arc<AtomicBool>,
) -> io::Result<()> {
    listener.set_nonblocking(true)?;
    while !shutdown.load(Ordering::SeqCst) {
        match listener.accept() {
            Ok((stream, _peer)) => {
                let state = state.clone();
                let port = listener.local_addr().map(|address| address.port()).unwrap_or(0);
                std::thread::spawn(move || handle_connection(stream, state, port));
            }
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(4));
            }
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

fn handle_connection(mut stream: TcpStream, state: Arc<StudioState>, port: u16) {
    // Sockets accepted from a nonblocking listener can inherit nonblocking
    // mode on some platforms; force blocking writes so large PNG responses are
    // never truncated after the kernel buffer fills.
    let _ = stream.set_nonblocking(false);
    let request = match read_request(&mut stream) {
        Ok(request) => request,
        Err(error) => {
            let response = Response::error(status_for(&error), error.to_string());
            let _ = write_response(&mut stream, &response);
            return;
        }
    };
    if !host_is_loopback(&request, port) {
        let response = Response::error(403, "Studio only accepts loopback Host headers");
        let _ = write_response(&mut stream, &response);
        return;
    }
    let mut response = catch_unwind(AssertUnwindSafe(|| route(&state, &request)))
        .unwrap_or_else(|_| Response::error(500, "internal Studio error"));
    if request.method == "HEAD" {
        response.body.clear();
    }
    let _ = write_response(&mut stream, &response);
}

fn route(state: &StudioState, request: &Request) -> Response {
    match (request.method.as_str(), request.path.as_str()) {
        ("GET", "/") | ("GET", "/index.html") => {
            Response::text(200, "text/html", assets::INDEX_HTML)
        }
        ("GET", "/app.js") => Response::text(
            200,
            "text/javascript",
            assets::APP_JS,
        ),
        ("GET", "/style.css") => Response::text(200, "text/css", assets::STYLE_CSS),
        ("GET", "/favicon.svg") => Response::text(200, "image/svg+xml", assets::FAVICON_SVG),
        ("GET", "/favicon.ico") => Response::bytes("image/svg+xml", assets::FAVICON_SVG.as_bytes().to_vec()),
        ("GET", "/api/health") => Response::json(&crate::json::Json::obj([
            ("ok", crate::json::Json::Bool(true)),
            ("service", crate::json::Json::str("photon-studio")),
        ])),
        ("GET", path) if path.starts_with("/api/") => state.handle(request),
        ("POST", path) if path.starts_with("/api/") => state.handle(request),
        ("HEAD", "/") | ("HEAD", "/index.html") => {
            Response::text(200, "text/html", assets::INDEX_HTML)
        }
        _ => Response::not_found(&request.path),
    }
}

fn host_is_loopback(request: &Request, port: u16) -> bool {
    let Some(host) = request.headers.get("host") else {
        // HTTP/1.0 and test clients may omit Host; the socket is loopback-only.
        return true;
    };
    let host = host.trim();
    let expected = format!("127.0.0.1:{port}");
    let localhost = format!("localhost:{port}");
    host == expected
        || host == localhost
        || host == format!("[::1]:{port}")
        || host == "127.0.0.1"
        || host == "localhost"
}

fn status_for(error: &HttpError) -> u16 {
    match error {
        HttpError::TooLarge => 413,
        HttpError::BadRequest(_) => 400,
        HttpError::Io(_) => 400,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};

    fn request(address: SocketAddr, raw: &str) -> String {
        let mut stream = TcpStream::connect(address).unwrap();
        stream.write_all(raw.as_bytes()).unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        response
    }

    #[test]
    fn serves_the_studio_and_api() {
        let studio = start(0).unwrap();
        let address = studio.address();
        let page = request(
            address,
            "GET / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(page.starts_with("HTTP/1.1 200"), "{page}");
        assert!(page.contains("PHOTON"));
        let status = request(
            address,
            "GET /api/status HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        );
        assert!(status.contains("\"ok\":true"));
        assert!(status.contains("photon-studio"));
    }

    #[test]
    fn rejects_non_loopback_hosts() {
        let studio = start(0).unwrap();
        let response = request(
            studio.address(),
            "GET /api/status HTTP/1.1\r\nHost: evil.example\r\nConnection: close\r\n\r\n",
        );
        assert!(response.starts_with("HTTP/1.1 403"), "{response}");
    }

    #[test]
    fn supports_head_without_a_body() {
        let studio = start(0).unwrap();
        let response = request(
            studio.address(),
            "HEAD / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(response.starts_with("HTTP/1.1 200"));
        assert!(!response.contains("<!doctype html"));
    }
}
