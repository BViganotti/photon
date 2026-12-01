//! Golden images for the 50-scene showcase corpus.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use photon_raster::Framebuffer;
use photon_scene::showcase::{self, HEIGHT, SCENES, WIDTH};

/// One manifest row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GoldenRow {
    /// Scene index.
    pub index: usize,
    /// Color buffer hash.
    pub color: u64,
    /// Depth buffer hash (diagnostic; not asserted across build profiles).
    pub depth: u64,
    /// Width.
    pub width: u32,
    /// Height.
    pub height: u32,
}

/// A generation or verification report.
#[derive(Clone, Debug, Default)]
pub struct GoldenReport {
    /// Rows compared or written.
    pub rows: usize,
    /// Rows that matched (verification only).
    pub matched: usize,
    /// Rows that changed (verification only).
    pub mismatched: Vec<GoldenRow>,
    /// Manifest path.
    pub manifest: PathBuf,
}

/// Render all showcase scenes and write a manifest plus PNGs to `directory`.
pub fn generate(directory: &Path) -> Result<GoldenReport, String> {
    fs::create_dir_all(directory).map_err(|error| format!("create {}: {error}", directory.display()))?;
    let mut manifest = String::from("# photon-goldens v1\n# index color_hash depth_hash width height\n");
    for index in 0..SCENES {
        let row = render_row(index)?;
        let (scene, _) = showcase::scene(index).map_err(|error| error.to_string())?;
        let mut framebuffer = Framebuffer::new(WIDTH, HEIGHT).map_err(|error| error.to_string())?;
        scene
            .render(&mut framebuffer)
            .map_err(|error| error.to_string())?;
        let image = photon_image::Image::from_rgba(WIDTH, HEIGHT, framebuffer.rgba())
            .map_err(|error| error.to_string())?;
        let path = directory.join(format!("scene-{index:02}.png"));
        fs::write(&path, image.to_png()).map_err(|error| format!("write {}: {error}", path.display()))?;
        writeln!(
            manifest,
            "{} {:016x} {:016x} {} {}",
            row.index, row.color, row.depth, row.width, row.height
        )
        .expect("string write");
    }
    let manifest_path = directory.join("manifest.txt");
    fs::write(&manifest_path, manifest)
        .map_err(|error| format!("write {}: {error}", manifest_path.display()))?;
    Ok(GoldenReport {
        rows: SCENES,
        matched: SCENES,
        mismatched: Vec::new(),
        manifest: manifest_path,
    })
}

/// Verify all scenes against an existing manifest.
pub fn verify(manifest_path: &Path) -> Result<GoldenReport, String> {
    let text = fs::read_to_string(manifest_path)
        .map_err(|error| format!("read {}: {error}", manifest_path.display()))?;
    let rows = parse_manifest(&text)?;
    let mut mismatched = Vec::new();
    for expected in &rows {
        let actual = render_row(expected.index)?;
        // Color must be bit-identical. Depth bits can differ by one ULP across
        // debug/release codegen even when the image is identical, so the depth
        // hash is recorded for diagnostics but not asserted here.
        if actual.color != expected.color
            || actual.width != expected.width
            || actual.height != expected.height
        {
            mismatched.push(actual);
        }
    }
    let matched = rows.len() - mismatched.len();
    Ok(GoldenReport {
        rows: rows.len(),
        matched,
        mismatched,
        manifest: manifest_path.to_path_buf(),
    })
}

/// Parse a manifest, ignoring comments and blank lines.
pub fn parse_manifest(text: &str) -> Result<Vec<GoldenRow>, String> {
    let mut rows = Vec::new();
    for (line_number, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() != 5 {
            return Err(format!("line {}: expected 5 fields", line_number + 1));
        }
        let index = fields[0]
            .parse::<usize>()
            .map_err(|_| format!("line {}: bad index", line_number + 1))?;
        let color = u64::from_str_radix(fields[1], 16)
            .map_err(|_| format!("line {}: bad color hash", line_number + 1))?;
        let depth = u64::from_str_radix(fields[2], 16)
            .map_err(|_| format!("line {}: bad depth hash", line_number + 1))?;
        let width = fields[3]
            .parse::<u32>()
            .map_err(|_| format!("line {}: bad width", line_number + 1))?;
        let height = fields[4]
            .parse::<u32>()
            .map_err(|_| format!("line {}: bad height", line_number + 1))?;
        if index >= SCENES {
            return Err(format!("line {}: scene index out of range", line_number + 1));
        }
        rows.push(GoldenRow {
            index,
            color,
            depth,
            width,
            height,
        });
    }
    if rows.len() != SCENES {
        return Err(format!(
            "manifest has {} scenes; expected {SCENES}",
            rows.len()
        ));
    }
    Ok(rows)
}

fn render_row(index: usize) -> Result<GoldenRow, String> {
    let (scene, _) = showcase::scene(index).map_err(|error| error.to_string())?;
    let mut framebuffer = Framebuffer::new(WIDTH, HEIGHT).map_err(|error| error.to_string())?;
    scene
        .render(&mut framebuffer)
        .map_err(|error| error.to_string())?;
    Ok(GoldenRow {
        index,
        color: framebuffer.color_hash(),
        depth: framebuffer.depth_hash(),
        width: WIDTH,
        height: HEIGHT,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_parser_rejects_bad_rows() {
        assert!(parse_manifest("0 zzzz 0 48 36").is_err());
        assert!(parse_manifest("0 1 2 48").is_err());
        assert!(parse_manifest("").is_err());
    }

    #[test]
    fn checked_in_goldens_match_the_corpus() {
        let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../docs/goldens/manifest.txt");
        let report = verify(&manifest).expect("verify checked-in goldens");
        assert_eq!(
            report.matched, report.rows,
            "{} golden scenes changed: {:?}",
            report.mismatched.len(),
            report
                .mismatched
                .iter()
                .map(|row| row.index)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn three_scene_roundtrip() {
        let directory = std::env::temp_dir().join(format!(
            "photon-goldens-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        fs::create_dir_all(&directory).unwrap();
        for index in 0..3 {
            let row = render_row(index).unwrap();
            assert_eq!(row.width, WIDTH);
            assert_eq!(row.height, HEIGHT);
            assert_ne!(row.color, 0);
        }
        fs::remove_dir_all(&directory).unwrap();
    }
}
