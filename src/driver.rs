//! `GET /v1/driver`: the loaded NVIDIA kernel module and the held NVIDIA packages with their apt
//! versions, so a caller can tell a held driver from a newer candidate without a shell on the host.
//! Read-only: `apt-mark showhold`, `apt-cache policy` and `/proc/driver/nvidia/version`, no sudo and
//! no `apt update` (apt-daily keeps the lists fresh). Running the commands is `read_system`; reading
//! their text is `assemble`, which the tests feed with captured output.

use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::collector::now_unix;
use crate::history::datetime_utc;

const CACHE_FOR: Duration = Duration::from_secs(600);
const MODULE_FILE: &str = "/proc/driver/nvidia/version";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Held {
    pub package: String,
    pub installed: String,
    /// `(none)` when apt has no candidate.
    pub candidate: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DriverReport {
    pub host: String,
    pub read_at: String,
    /// Version of the loaded kernel module; `null` when it cannot be read.
    pub loaded: Option<String>,
    pub held: Vec<Held>,
}

/// The package names of `apt-mark showhold` that contain `nvidia`.
pub fn nvidia_holds(showhold: &str) -> Vec<String> {
    showhold
        .lines()
        .map(str::trim)
        .filter(|n| n.contains("nvidia"))
        .map(str::to_owned)
        .collect()
}

/// `(name, installed, candidate)` for each package block of `apt-cache policy` (run with `LC_ALL=C`).
fn parse_policy(text: &str) -> Vec<(String, Option<String>, Option<String>)> {
    let mut out: Vec<(String, Option<String>, Option<String>)> = Vec::new();
    for line in text.lines() {
        if !line.starts_with(' ')
            && let Some(name) = line.strip_suffix(':')
        {
            out.push((name.to_owned(), None, None));
        } else if let (Some(cur), Some((key, value))) =
            (out.last_mut(), line.trim().split_once(':'))
        {
            match key {
                "Installed" => cur.1 = Some(value.trim().to_owned()),
                "Candidate" => cur.2 = Some(value.trim().to_owned()),
                _ => {}
            }
        }
    }
    out
}

/// The version in line 1 of `/proc/driver/nvidia/version`
/// (`NVRM version: NVIDIA UNIX x86_64 Kernel Module  580.196.07  Wed ...`).
pub fn parse_module(text: &str) -> Option<String> {
    let rest = text.lines().next()?.split("Kernel Module").nth(1)?;
    rest.split_whitespace().next().map(str::to_owned)
}

/// The report from the text the three readings produced. A held package apt has no policy for is an
/// error: a short list would read as a package that is not held.
pub fn assemble(
    host: &str,
    read_at: &str,
    showhold: &str,
    policy: &str,
    module: Option<&str>,
) -> Result<DriverReport, String> {
    let policy = parse_policy(policy);
    let held = nvidia_holds(showhold)
        .into_iter()
        .map(
            |package| match policy.iter().find(|(n, _, _)| *n == package) {
                Some((_, Some(installed), Some(candidate))) => Ok(Held {
                    package,
                    installed: installed.clone(),
                    candidate: candidate.clone(),
                }),
                _ => Err(format!("no apt policy for held package {package}")),
            },
        )
        .collect::<Result<Vec<_>, String>>()?;
    Ok(DriverReport {
        host: host.to_owned(),
        read_at: read_at.to_owned(),
        loaded: module.and_then(parse_module),
        held,
    })
}

/// Stdout of a command, or why there is none. Killed after 15 s so a stuck apt cannot hold a worker.
fn run(program: &str, args: &[&str]) -> Result<String, String> {
    use std::process::{Command, Stdio};
    let child = Command::new(program)
        .args(args)
        .env("LC_ALL", "C")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("{program}: {e}"))?;
    let pid = child.id();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(child.wait_with_output());
    });
    let output = match rx.recv_timeout(Duration::from_secs(15)) {
        Ok(Ok(output)) => output,
        Ok(Err(e)) => return Err(format!("{program}: {e}")),
        Err(_) => {
            kill(pid);
            return Err(format!("{program}: no answer in 15 s"));
        }
    };
    if !output.status.success() {
        let err = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "{program} {}: {} {}",
            args.join(" "),
            output.status,
            err.lines().next().unwrap_or("")
        ));
    }
    String::from_utf8(output.stdout).map_err(|_| format!("{program}: output is not UTF-8"))
}

#[cfg(target_os = "linux")]
fn kill(pid: u32) {
    if let Ok(pid) = i32::try_from(pid) {
        // SAFETY: kill(2) takes plain integers and touches no memory of ours.
        unsafe { libc::kill(pid, libc::SIGKILL) };
    }
}

#[cfg(not(target_os = "linux"))]
fn kill(_pid: u32) {}

/// Runs the commands on this host.
pub fn read_system() -> Result<DriverReport, String> {
    let showhold = run("apt-mark", &["showhold"])?;
    let names = nvidia_holds(&showhold);
    let policy = if names.is_empty() {
        String::new()
    } else {
        let mut args = vec!["policy"];
        args.extend(names.iter().map(String::as_str));
        run("apt-cache", &args)?
    };
    let module = std::fs::read_to_string(MODULE_FILE).ok();
    let read_at = format!("{}Z", datetime_utc(now_unix()).replace(' ', "T"));
    assemble(
        &crate::procinfo::hostname(),
        &read_at,
        &showhold,
        &policy,
        module.as_deref(),
    )
}

type Load = Box<dyn Fn() -> Result<DriverReport, String> + Send + Sync>;

/// The serialised report, kept for ten minutes. Failures are not kept, so a transient one clears on
/// the next request. The lock is held while loading, so concurrent requests share one read.
pub struct DriverCache {
    load: Load,
    kept: Mutex<Option<(Instant, String)>>,
}

impl DriverCache {
    pub fn new(load: Load) -> Self {
        Self {
            load,
            kept: Mutex::new(None),
        }
    }

    pub fn system() -> Self {
        Self::new(Box::new(read_system))
    }

    /// The JSON body, or the reason there is none.
    pub fn json(&self, now: Instant) -> Result<String, String> {
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((at, body)) = kept.as_ref()
            && now.saturating_duration_since(*at) < CACHE_FOR
        {
            return Ok(body.clone());
        }
        let body = serde_json::to_string(&(self.load)()?).map_err(|e| e.to_string())?;
        *kept = Some((now, body.clone()));
        Ok(body)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    // Captured on Ubuntu 24.04 on 2026-12-05 with the commands `read_system` runs.
    const SHOWHOLD: &str = include_str!("driver_fixtures/showhold.txt");
    const POLICY: &str = include_str!("driver_fixtures/policy.txt");
    const VERSION: &str = include_str!("driver_fixtures/version.txt");

    fn held<'a>(r: &'a DriverReport, name: &str) -> &'a Held {
        r.held.iter().find(|h| h.package == name).unwrap()
    }

    #[test]
    fn captured_output() {
        let r = assemble(
            "gpu-demo",
            "2026-12-05T21:00:00Z",
            SHOWHOLD,
            POLICY,
            Some(VERSION),
        )
        .unwrap();
        assert_eq!(r.loaded.as_deref(), Some("580.196.07"));
        assert_eq!(r.held.len(), 25);
        let meta = held(&r, "nvidia-driver-580-server");
        assert_eq!(meta.installed, "580.196.07-0ubuntu0.24.04.1");
        assert_eq!(meta.candidate, meta.installed);
        // An epoch in the version stays whole; a newer candidate is reported as it is.
        let wayland = held(&r, "libnvidia-egl-wayland1");
        assert_eq!(wayland.installed, "1:1.1.21-1ubuntu1");
        assert_eq!(wayland.candidate, "1:1.1.24-1ubuntu1");
        let json: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&r).unwrap()).unwrap();
        assert_eq!(json["host"], "gpu-demo");
        assert_eq!(json["held"][0]["package"], "libnvidia-cfg1-580-server");
    }

    #[test]
    fn newer_candidate_and_none() {
        let showhold = "nvidia-driver-580-server\nlibnvidia-gl-580-server\nvim\n";
        let policy = "nvidia-driver-580-server:\n  Installed: 580.196.07-0ubuntu0.24.04.1\n  \
Candidate: 580.211.01-0ubuntu0.24.04.1\n  Version table:\n     580.211.01-0ubuntu0.24.04.1 500\n        \
500 http://x/ubuntu noble-updates/restricted amd64 Packages\n *** 580.196.07-0ubuntu0.24.04.1 100\n        \
100 /var/lib/dpkg/status\nlibnvidia-gl-580-server:\n  Installed: 580.196.07-0ubuntu0.24.04.1\n  \
Candidate: (none)\n  Version table:\n";
        let r = assemble("h", "t", showhold, policy, None).unwrap();
        assert_eq!(r.loaded, None);
        assert_eq!(r.held.len(), 2, "vim is not an nvidia package");
        assert_eq!(
            held(&r, "nvidia-driver-580-server").candidate,
            "580.211.01-0ubuntu0.24.04.1"
        );
        assert_eq!(held(&r, "libnvidia-gl-580-server").candidate, "(none)");
    }

    #[test]
    fn unreadable_input_is_an_error_or_null() {
        // A held package with no policy block must not shorten the list.
        let e = assemble("h", "t", "nvidia-driver-580-server\n", "", None).unwrap_err();
        assert!(e.contains("nvidia-driver-580-server"), "{e}");
        let e = assemble(
            "h",
            "t",
            "a-nvidia\n",
            "a-nvidia:\n  Version table:\n",
            None,
        );
        assert!(e.is_err());
        // Nothing held is a real answer.
        assert!(
            assemble("h", "t", "vim\n", "", None)
                .unwrap()
                .held
                .is_empty()
        );
        assert_eq!(parse_module("garbage\n"), None);
        assert_eq!(parse_module(""), None);
        let r = assemble("h", "t", "", "", Some("garbage")).unwrap();
        assert_eq!(r.loaded, None);
    }

    fn counting(fail: bool) -> (DriverCache, Arc<AtomicUsize>) {
        let calls = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&calls);
        let cache = DriverCache::new(Box::new(move || {
            seen.fetch_add(1, Ordering::SeqCst);
            if fail {
                Err("apt-mark: boom".into())
            } else {
                assemble("h", "t", "", "", None)
            }
        }));
        (cache, calls)
    }

    #[test]
    fn cache_holds_ten_minutes() {
        let (cache, calls) = counting(false);
        let t0 = Instant::now();
        let first = cache.json(t0).unwrap();
        assert_eq!(cache.json(t0 + Duration::from_secs(599)).unwrap(), first);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        cache.json(t0 + Duration::from_secs(600)).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn failure_is_not_cached() {
        let (cache, calls) = counting(true);
        let t0 = Instant::now();
        assert_eq!(cache.json(t0).unwrap_err(), "apt-mark: boom");
        assert!(cache.json(t0).is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn missing_command_is_an_error() {
        let e = run("gpumonitor-no-such-command", &[]).unwrap_err();
        assert!(e.contains("gpumonitor-no-such-command"), "{e}");
        #[cfg(unix)]
        {
            let e = run("false", &[]).unwrap_err();
            assert!(e.starts_with("false "), "{e}");
        }
    }
}
