//! Photon Studio entry point.

use std::time::Duration;

fn main() {
    let mut port = std::env::var("PHOTON_STUDIO_PORT")
        .ok()
        .and_then(|value| value.parse::<u16>().ok())
        .unwrap_or(7417);
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--port" | "-p" => {
                if let Some(value) = args.get(index + 1).and_then(|value| value.parse::<u16>().ok()) {
                    port = value;
                    index += 1;
                } else {
                    eprintln!("photon-studio: --port needs a number");
                    std::process::exit(2);
                }
            }
            "--help" | "-h" => {
                println!("Photon Studio {}", env!("CARGO_PKG_VERSION"));
                println!("usage: photon-studio [--port PORT]");
                return;
            }
            other => {
                eprintln!("photon-studio: unknown argument `{other}`");
                std::process::exit(2);
            }
        }
        index += 1;
    }
    match photon_studio::start(port) {
        Ok(running) => {
            println!("Photon Studio {} on {}", env!("CARGO_PKG_VERSION"), running.url());
            println!("loopback only; press Ctrl+C to stop");
            loop {
                std::thread::sleep(Duration::from_secs(3600));
            }
        }
        Err(error) => {
            eprintln!("photon-studio: could not bind 127.0.0.1:{port}: {error}");
            std::process::exit(1);
        }
    }
}
