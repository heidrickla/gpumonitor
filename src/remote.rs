//! The config file of remotes and the `--host` choice: `local`, a remote's name, or `all`.

use std::path::PathBuf;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::events::EventsView;
use crate::history::HistoryView;
use crate::model::{SampleSource, Snapshot};
use crate::probe;

/// Loopback endpoint for `gpumonitor serve` on its default port.
pub const LOCAL_SERVE_URL: &str = "http://127.0.0.1:8790";

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Config {
    #[serde(default)]
    pub remote: Vec<Remote>,
    /// What the desktop window opens with when no `--host` is given; `gpumonitor setup` writes it.
    #[serde(default)]
    pub gui: GuiConfig,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GuiConfig {
    /// Watch this machine as well as the remotes.
    #[serde(default = "yes")]
    pub local: bool,
}

impl Default for GuiConfig {
    fn default() -> Self {
        Self { local: true }
    }
}

fn yes() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Remote {
    pub name: String,
    pub url: String,
}

impl Remote {
    pub fn local() -> Self {
        Self {
            name: crate::procinfo::hostname(),
            url: LOCAL_SERVE_URL.into(),
        }
    }
}

/// `%APPDATA%\gpumonitor\config.toml` on Windows, `$XDG_CONFIG_HOME` or `~/.config` elsewhere.
pub fn config_path() -> Option<PathBuf> {
    if cfg!(windows) {
        return std::env::var_os("APPDATA")
            .map(|d| PathBuf::from(d).join("gpumonitor").join("config.toml"));
    }
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))?;
    Some(base.join("gpumonitor").join("config.toml"))
}

pub fn parse_config(text: &str) -> Result<Config, String> {
    toml::from_str(text).map_err(|e| e.to_string())
}

/// The config, or an empty one when the file does not exist.
pub fn load_config() -> Result<Config, String> {
    let Some(path) = config_path() else {
        return Ok(Config::default());
    };
    match std::fs::read_to_string(&path) {
        Ok(text) => parse_config(&text).map_err(|e| format!("{}: {e}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Config::default()),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

/// Writes the config the GUI changed. TOML keeps no comments, so a hand-written file loses them.
#[cfg(any(windows, feature = "gui"))]
pub fn save_config(cfg: &Config) -> Result<(), String> {
    let path = config_path().ok_or("no config directory (HOME or APPDATA is unset)")?;
    write_config(&path, cfg)
}

#[cfg(any(windows, feature = "gui"))]
fn write_config(path: &std::path::Path, cfg: &Config) -> Result<(), String> {
    let text = toml::to_string(cfg).map_err(|e| e.to_string())?;
    let at = |e: std::io::Error| format!("{}: {e}", path.display());
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(at)?;
    }
    // Written aside and renamed, so a reader never sees half a file.
    let tmp = path.with_extension("toml.tmp");
    std::fs::write(&tmp, text).map_err(at)?;
    std::fs::rename(&tmp, path).map_err(at)
}

/// Which hosts a `--host` value names.
#[derive(Debug, Clone, PartialEq)]
pub struct Selection {
    pub local: bool,
    pub remotes: Vec<Remote>,
}

pub fn select(host: &str, cfg: &Config) -> Result<Selection, String> {
    match host {
        "local" => Ok(Selection {
            local: true,
            remotes: Vec::new(),
        }),
        "all" => Ok(Selection {
            local: true,
            remotes: cfg.remote.clone(),
        }),
        name => cfg
            .remote
            .iter()
            .find(|r| r.name == name)
            .map(|r| Selection {
                local: false,
                remotes: vec![r.clone()],
            })
            .ok_or_else(|| {
                let names: Vec<&str> = cfg.remote.iter().map(|r| r.name.as_str()).collect();
                format!(
                    "no remote named {name:?} in {} (known: local, all{}{})",
                    config_path().map_or_else(|| "the config".into(), |p| p.display().to_string()),
                    if names.is_empty() { "" } else { ", " },
                    names.join(", ")
                )
            }),
    }
}

/// A remote's snapshot; one that does not answer comes back with `gpus: None` and the error.
pub fn fetch(r: &Remote) -> Snapshot {
    fetch_snapshot(r, Duration::from_secs(2)).unwrap_or_else(|e| failed_snapshot(r, e.to_string()))
}

/// Direct collection is a fallback only when the local endpoint gives no HTTP response.
pub fn fetch_local(r: &Remote, sample: impl FnOnce() -> Snapshot) -> Snapshot {
    fetch_snapshot(r, Duration::from_secs(1)).unwrap_or_else(|_| sample())
}

fn failed_snapshot(r: &Remote, error: String) -> Snapshot {
    Snapshot {
        host: r.name.clone(),
        source: SampleSource::Serve,
        taken: crate::collector::now_unix(),
        errors: vec![format!("{}: {error}", r.url)],
        ..Snapshot::default()
    }
}

fn fetch_snapshot(r: &Remote, timeout: Duration) -> Result<Snapshot, ureq::Error> {
    let resp = probe::remote_response(&r.url, "/v1/snapshot", timeout)?;
    let decoded = probe::remote_body(resp).and_then(|body| {
        serde_json::from_str::<Snapshot>(&body).map_err(|e| format!("bad snapshot JSON: {e}"))
    });
    Ok(match decoded {
        Ok(mut snap) if snap.gpus.is_some() => {
            snap.source = SampleSource::Serve;
            snap
        }
        Ok(snap) => failed_snapshot(r, snap.errors.join("; ")),
        Err(e) => failed_snapshot(r, e),
    })
}

/// A remote's history for the last `minutes`; one that does not answer comes back with
/// `gpus: None` and the error.
pub fn fetch_history(r: &Remote, minutes: u32) -> HistoryView {
    let err = |e: String| HistoryView {
        host: r.name.clone(),
        taken: crate::collector::now_unix(),
        gpus: None,
        errors: vec![format!("{}: {e}", r.url)],
        ..HistoryView::default()
    };
    match probe::remote_get(&r.url, &format!("/v1/history?minutes={minutes}")) {
        Ok(body) => match serde_json::from_str::<HistoryView>(&body) {
            Ok(v) if v.gpus.is_some() => v,
            Ok(v) => err(v.errors.join("; ")),
            Err(e) => err(format!("bad history JSON: {e}")),
        },
        Err(e) => err(format!(
            "{e} (history is kept by `gpumonitor serve`, in memory since its last start)"
        )),
    }
}

/// A remote's model events for the last `hours`; one that does not answer comes back with
/// `events: None` and the error.
pub fn fetch_events(r: &Remote, hours: u32) -> EventsView {
    let err = |e: String| EventsView {
        host: r.name.clone(),
        taken: crate::collector::now_unix(),
        events: None,
        errors: vec![format!("{}: {e}", r.url)],
        ..EventsView::default()
    };
    match probe::remote_get(&r.url, &format!("/v1/events?hours={hours}")) {
        Ok(body) => match serde_json::from_str::<EventsView>(&body) {
            Ok(v) if v.events.is_some() => v,
            Ok(v) => err(v.errors.join("; ")),
            Err(e) => err(format!("bad events JSON: {e}")),
        },
        Err(e) => err(format!(
            "{e} (events are kept by `gpumonitor serve`, in memory since its last start)"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;

    fn local_reply(status: u16, body: &str) -> Snapshot {
        let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
        let remote = Remote {
            name: "local".into(),
            url: format!("http://{}", server.server_addr()),
        };
        thread::scope(|s| {
            s.spawn(|| {
                if let Some(req) = server.recv_timeout(Duration::from_secs(1)).unwrap() {
                    assert_eq!(req.url(), "/v1/snapshot");
                    req.respond(tiny_http::Response::from_string(body).with_status_code(status))
                        .unwrap();
                }
            });
            fetch_local(&remote, || Snapshot {
                host: "direct".into(),
                ..Snapshot::default()
            })
        })
    }

    #[test]
    fn local_serve_supplies_snapshot() {
        let snap = local_reply(200, r#"{"host":"from-service","taken":42,"gpus":[]}"#);
        assert_eq!(snap.host, "from-service");
        assert_eq!(snap.taken, 42.0);
        assert_eq!(snap.source, SampleSource::Serve);
        assert_eq!(serde_json::to_value(snap).unwrap()["source"], "serve");
    }

    #[test]
    fn local_serve_starting_keeps_ownership() {
        let snap = local_reply(503, r#"{"error":"no sample yet"}"#);
        assert_eq!(snap.source, SampleSource::Serve);
        assert!(snap.gpus.is_none());
        assert!(snap.errors[0].contains("HTTP 503"));
    }

    #[test]
    fn silent_local_endpoint_falls_back() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let remote = Remote {
            name: "local".into(),
            url: format!("http://{}", listener.local_addr().unwrap()),
        };
        let snap = fetch_local(&remote, || Snapshot {
            taken: 42.0,
            ..Snapshot::default()
        });
        assert_eq!(snap.source, SampleSource::Direct);
        assert_eq!(snap.taken, 42.0);
    }

    #[test]
    fn config_and_selection() {
        let cfg =
            parse_config("[[remote]]\nname = \"gpu-host\"\nurl = \"http://192.0.2.10:8790\"\n")
                .unwrap();
        assert_eq!(cfg.remote.len(), 1);
        assert_eq!(select("local", &cfg).unwrap().remotes.len(), 0);
        let all = select("all", &cfg).unwrap();
        assert!(all.local);
        assert_eq!(all.remotes[0].name, "gpu-host");
        let one = select("gpu-host", &cfg).unwrap();
        assert!(!one.local);
        assert!(select("nope", &cfg).unwrap_err().contains("gpu-host"));
        assert!(parse_config("").unwrap().remote.is_empty());
        assert!(parse_config("").unwrap().gui.local);
        assert!(parse_config("[gui]\n").unwrap().gui.local);
        assert!(parse_config("[[remote]]\nname = 1").is_err());
    }

    #[cfg(any(windows, feature = "gui"))]
    #[test]
    fn written_config_reads_back() {
        let dir = std::env::temp_dir().join(format!("gpumonitor-config-{}", std::process::id()));
        let path = dir.join("nested").join("config.toml");
        let cfg = Config {
            remote: vec![Remote {
                name: "gpu-rack".into(),
                url: "http://192.0.2.10:8790".into(),
            }],
            gui: GuiConfig { local: false },
        };
        write_config(&path, &cfg).unwrap();
        let back = parse_config(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(back.remote, cfg.remote);
        assert!(!back.gui.local);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn unreachable_remote_is_not_empty() {
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let s = fetch(&Remote {
            name: "gone".into(),
            url: format!("http://127.0.0.1:{port}"),
        });
        assert_eq!(s.host, "gone");
        assert!(s.gpus.is_none());
        assert_eq!(s.errors.len(), 1);
        let h = fetch_history(
            &Remote {
                name: "gone".into(),
                url: format!("http://127.0.0.1:{port}"),
            },
            5,
        );
        assert!(h.gpus.is_none());
        assert!(h.errors[0].contains("gpumonitor serve"));
        let e = fetch_events(
            &Remote {
                name: "gone".into(),
                url: format!("http://127.0.0.1:{port}"),
            },
            24,
        );
        assert!(e.events.is_none());
        assert!(e.errors[0].contains("gpumonitor serve"));
    }
}
