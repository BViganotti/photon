//! Embedded Studio assets. The browser surface has no external dependencies.

/// Main document.
pub const INDEX_HTML: &str = include_str!("../assets/index.html");
/// Stylesheet.
pub const STYLE_CSS: &str = include_str!("../assets/style.css");
/// Browser application.
pub const APP_JS: &str = include_str!("../assets/app.js");
/// Inline favicon.
pub const FAVICON_SVG: &str = include_str!("../assets/favicon.svg");
