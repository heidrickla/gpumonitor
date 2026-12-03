//! The read-only web page `serve` answers at `/`: static files built into the binary. The page's
//! script polls `/v1/snapshot`, `/v1/history` and `/v1/events` and draws them; it has no data
//! source of its own. The look is airgap-theme, vendored byte for byte in `web/airgap-theme`.

const HTML: &str = "text/html; charset=utf-8";
const CSS: &str = "text/css; charset=utf-8";
const JS: &str = "text/javascript; charset=utf-8";

/// Same-origin scripts, styles and requests only, so the page cannot load or send anything
/// elsewhere. Inline styles are allowed for the bar widths; inline scripts are not.
pub const CONTENT_SECURITY_POLICY: &str = "default-src 'none'; script-src 'self'; \
     style-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; \
     base-uri 'none'; form-action 'none'; frame-ancestors 'none'";

/// Every file the page is made of: path, content type, body.
pub const FILES: &[(&str, &str, &str)] = &[
    ("/", HTML, include_str!("../web/index.html")),
    (
        "/assets/airgap-theme/theme.css",
        CSS,
        include_str!("../web/airgap-theme/theme.css"),
    ),
    (
        "/assets/airgap-theme/theme.js",
        JS,
        include_str!("../web/airgap-theme/theme.js"),
    ),
    ("/assets/page.css", CSS, include_str!("../web/page.css")),
    ("/assets/render.js", JS, include_str!("../web/render.js")),
    ("/assets/app.js", JS, include_str!("../web/app.js")),
];

/// The file at `path`, as (content type, body).
pub fn file(path: &str) -> Option<(&'static str, &'static str)> {
    FILES
        .iter()
        .find(|(p, _, _)| *p == path)
        .map(|(_, content_type, body)| (*content_type, *body))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The quoted string literals in a script that start with `/`: the paths it names.
    fn paths_in(script: &str) -> Vec<&str> {
        let mut out = Vec::new();
        for quote in ['"', '\''] {
            for (i, piece) in script.split(quote).enumerate() {
                if i % 2 == 1 && piece.starts_with('/') && !piece.starts_with("//") {
                    out.push(piece);
                }
            }
        }
        out
    }

    #[test]
    fn page_links_only_files_it_carries() {
        let index = file("/").unwrap().1;
        for (path, _, _) in FILES.iter().skip(1) {
            assert!(index.contains(&format!("\"{path}\"")), "{path} not linked");
        }
        for attr in ["src=\"", "href=\""] {
            for link in index.split(attr).skip(1) {
                let target = link.split('"').next().unwrap();
                assert!(file(target).is_some(), "{target} is not served");
            }
        }
    }

    #[test]
    fn vendored_theme_is_the_pinned_version() {
        // `theme-sync check web/airgap-theme` proves the bytes; this catches a copy of another version.
        for path in [
            "/assets/airgap-theme/theme.css",
            "/assets/airgap-theme/theme.js",
        ] {
            assert!(file(path).unwrap().1.starts_with("/* airgap-theme 1.2.1"));
        }
    }

    #[test]
    fn page_scripts_read_only_the_existing_routes() {
        let scripts: Vec<&str> = FILES
            .iter()
            .filter(|(_, t, _)| *t == JS)
            .map(|(_, _, body)| *body)
            .collect();
        for body in &scripts {
            for api in [
                "XMLHttpRequest",
                "WebSocket",
                "EventSource",
                "sendBeacon",
                "import(",
                "http://",
                "https://",
            ] {
                assert!(!body.contains(api), "a page script uses {api}");
            }
        }
        let app = file("/assets/app.js").unwrap().1;
        assert_eq!(
            scripts
                .iter()
                .map(|s| s.matches("fetch(").count())
                .sum::<usize>(),
            1,
            "one fetch call site, in app.js"
        );
        assert!(app.contains("fetch(route.path"));
        let paths = paths_in(app);
        assert_eq!(
            paths,
            [
                "/v1/snapshot",
                "/v1/history?minutes=60",
                "/v1/events?hours=24"
            ]
        );
        for script in &scripts {
            for p in paths_in(script) {
                assert!(paths.contains(&p), "a page script names {p}");
            }
        }
    }

    #[test]
    fn policy_keeps_the_page_on_its_origin() {
        for rule in [
            "default-src 'none'",
            "script-src 'self';",
            "connect-src 'self';",
        ] {
            assert!(CONTENT_SECURITY_POLICY.contains(rule), "{rule}");
        }
    }
}
