//! Process kinds and the per-GPU verdict agents read before placing work on a GPU.

use std::collections::BTreeMap;

use crate::detect::AI_RUNTIMES;
use crate::model::{Activity, GIB, MIB, Process, gib};

const COMPOSITORS: &[&str] = &[
    "dwm.exe",
    "xorg",
    "xwayland",
    "gnome-shell",
    "kwin_wayland",
    "kwin_x11",
    "sway",
    "hyprland",
    "mutter",
    "weston",
    "wayfire",
    "labwc",
    "niri",
    "cosmic-comp",
    "picom",
    "compiz",
];
const DESKTOP: &[&str] = &[
    "explorer.exe",
    "shellexperiencehost.exe",
    "startmenuexperiencehost.exe",
    "searchhost.exe",
    "textinputhost.exe",
    "plasmashell",
];
const SYSTEM: &[&str] = &[
    "system",
    "csrss.exe",
    "winlogon.exe",
    "lsass.exe",
    "svchost.exe",
    "fontdrvhost.exe",
    "nvidia-persistenced",
];
const BROWSERS: &[&str] = &[
    "msedge.exe",
    "chrome.exe",
    "firefox.exe",
    "msedgewebview2.exe",
    "brave.exe",
    "opera.exe",
    "vivaldi.exe",
    "chrome",
    "chromium",
    "chromium-browser",
    "firefox",
    "firefox-bin",
    "brave",
    "msedge",
];
const LLM_NAMES: &[&str] = &[
    "llama-",
    "llama.",
    "ollama",
    "lm studio",
    "lmstudio",
    "koboldcpp",
    "llamafile",
];

/// What classification needs to know about a process.
pub struct ClassInput<'a> {
    pub name: &'a str,
    pub runtimes: &'a [String],
    /// GGUF kinds of its model files (LLM, embedding model, speech model, ...).
    pub model_kinds: &'a [String],
    pub has_models: bool,
    /// `Some(pooling)` when the process is vLLM.
    pub vllm: Option<bool>,
    pub engines: &'a BTreeMap<String, f64>,
}

pub fn classify(c: &ClassInput) -> &'static str {
    let n = c.name.to_lowercase();
    let has = |r: &str| c.runtimes.iter().any(|x| x == r);
    let engine = |e: &str| c.engines.get(e).copied().unwrap_or(0.0);
    if COMPOSITORS.contains(&n.as_str()) {
        return "compositor";
    }
    if SYSTEM.contains(&n.as_str()) {
        return "system";
    }
    for (file_kind, kind) in [
        ("LLM", "LLM"),
        ("embedding model", "embedding"),
        ("speech model", "speech"),
    ] {
        if c.model_kinds.iter().any(|k| k == file_kind) {
            return kind;
        }
    }
    match c.vllm {
        Some(true) => return "embedding",
        Some(false) => return "LLM",
        None => {}
    }
    if has("llama.cpp") || LLM_NAMES.iter().any(|p| n.starts_with(p)) {
        return "LLM";
    }
    if has("whisper.cpp") {
        return "speech";
    }
    let video = engine("decode") + engine("encode") > 1.0;
    let ai = c.has_models || c.runtimes.iter().any(|r| AI_RUNTIMES.contains(&r.as_str()));
    if ai && !video {
        return "AI";
    }
    if BROWSERS.contains(&n.as_str()) {
        return "browser";
    }
    if video || has("NVENC") || has("NVDEC") {
        return "video";
    }
    if has("CUDA") {
        return "compute";
    }
    if (has("D3D12") || has("Vulkan") || has("OpenGL")) && engine("3d") > 10.0 {
        return "3D";
    }
    "app"
}

/// The three states of a verdict string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    Free,
    Idle,
    Busy,
}

impl State {
    pub const ALL: [State; 3] = [State::Free, State::Idle, State::Busy];

    /// The state a verdict string (`free`, `idle: ...`, `busy: ...`) names; `None` for anything else.
    pub fn of(verdict: &str) -> Option<State> {
        if verdict == "free" {
            Some(State::Free)
        } else if verdict.starts_with("idle") {
            Some(State::Idle)
        } else if verdict.starts_with("busy") {
            Some(State::Busy)
        } else {
            None
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            State::Free => "free",
            State::Idle => "idle",
            State::Busy => "busy",
        }
    }
}

pub fn exempt(p: &Process) -> bool {
    p.kind == "compositor" || DESKTOP.contains(&p.name.to_lowercase().as_str())
}

const HOLD_LIMIT: u64 = 512 * MIB;
const PCT_LIMIT: f64 = 5.0;
const UNATTRIBUTED_LIMIT: u64 = GIB;

/// Whether a process is working now, which is a different question from whether it holds memory.
/// A process with runtime-server readings (and no probe error) is active when a request is running
/// or queued, a slot is busy, tokens are flowing or its GPU use is over the limit, and idle
/// otherwise; a loaded server that is waiting for requests is idle. Any other process is active
/// above the GPU limit, idle at or under it, and unknown when its GPU use was not measured.
pub fn activity_of(p: &Process) -> Activity {
    let over = p.gpu_pct.is_some_and(|g| g > PCT_LIMIT);
    let positive = |v: Option<f64>| v.is_some_and(|x| x > 0.0);
    let server = p
        .llm
        .as_ref()
        .and_then(|l| l.server.as_ref())
        .filter(|s| s.error.is_none())
        .filter(|s| {
            s.slots_busy.is_some()
                || s.requests_running.is_some()
                || s.requests_waiting.is_some()
                || s.gen_tokens_per_s.is_some()
                || s.prompt_tokens_per_s.is_some()
        });
    if let Some(s) = server {
        let working = positive(s.requests_running)
            || positive(s.requests_waiting)
            || s.slots_busy.is_some_and(|n| n > 0)
            || positive(s.gen_tokens_per_s)
            || positive(s.prompt_tokens_per_s);
        return if working || over {
            Activity::Active
        } else {
            Activity::Idle
        };
    }
    match p.gpu_pct {
        Some(g) if g > PCT_LIMIT => Activity::Active,
        Some(_) => Activity::Idle,
        None => Activity::Unknown,
    }
}

/// `free` when no process other than the compositor and the desktop holds more than 512 MiB or is
/// active, no memory is unaccounted for and the device is at or under 5 %. `busy: ` when a holder is
/// active or its activity is unknown (a process whose memory and activity are both unknown counts),
/// memory no listed process accounts for, or device activity with no active process. `idle: ` when
/// holders exist but every one is idle: a loaded model server waiting for requests. Occupancy is
/// what `fit` answers; this is the activity question agents ask before placing work.
pub fn verdict(processes: &[Process], util_gpu: Option<u32>, mem_used: Option<u64>) -> String {
    let mut holders: Vec<&Process> = processes
        .iter()
        .filter(|p| !exempt(p))
        .filter(|p| {
            p.activity == Activity::Active
                || match (p.vram_bytes, p.gpu_pct) {
                    (None, None) => true,
                    (v, _) => v.unwrap_or(0) > HOLD_LIMIT,
                }
        })
        .collect();
    holders.sort_by_key(|p| std::cmp::Reverse(p.vram_bytes.unwrap_or(0)));
    let working: Vec<&Process> = holders
        .iter()
        .copied()
        .filter(|p| p.activity != Activity::Idle)
        .collect();
    if !working.is_empty() {
        return format!("busy: {}", list(&working, ""));
    }
    let attributed: u64 = processes.iter().filter_map(|p| p.vram_bytes).sum();
    if let Some(used) = mem_used.filter(|&u| u > attributed + UNATTRIBUTED_LIMIT) {
        return format!(
            "busy: {} used that no listed process accounts for",
            gib(used - attributed)
        );
    }
    if let Some(u) = util_gpu.filter(|&u| f64::from(u) > PCT_LIMIT) {
        return format!("busy: GPU {u}% with no active process");
    }
    if !holders.is_empty() {
        return format!("idle: {}", list(&holders, " loaded"));
    }
    "free".to_string()
}

fn list(holders: &[&Process], suffix: &str) -> String {
    let mut parts: Vec<String> = holders
        .iter()
        .take(3)
        .map(|p| format!("{}{suffix}", describe(p)))
        .collect();
    if holders.len() > 3 {
        parts.push(format!("+{} more", holders.len() - 3));
    }
    parts.join("; ")
}

fn describe(p: &Process) -> String {
    let model = p
        .models
        .iter()
        .find(|m| !matches!(m.kind.as_deref(), Some("LoRA adapter" | "vision projector")))
        .map(|m| format!(", {}", m.name))
        .unwrap_or_default();
    let mem = match p.vram_bytes {
        Some(v) => gib(v),
        None => "VRAM unknown".to_string(),
    };
    let pct = p
        .gpu_pct
        .filter(|&g| g > PCT_LIMIT)
        .map(|g| format!(", {g:.0}% GPU"))
        .unwrap_or_default();
    format!("{} pid {} ({}{model}) {mem}{pct}", p.name, p.pid, p.kind)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Llm, Model, Server};

    fn input<'a>(
        name: &'a str,
        runtimes: &'a [String],
        kinds: &'a [String],
        engines: &'a BTreeMap<String, f64>,
    ) -> ClassInput<'a> {
        ClassInput {
            name,
            runtimes,
            model_kinds: kinds,
            has_models: !kinds.is_empty(),
            vllm: None,
            engines,
        }
    }

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn kinds() {
        let none = BTreeMap::new();
        let empty: Vec<String> = Vec::new();
        assert_eq!(
            classify(&input("dwm.exe", &empty, &empty, &none)),
            "compositor"
        );
        assert_eq!(
            classify(&input("Xorg", &empty, &empty, &none)),
            "compositor"
        );
        assert_eq!(
            classify(&input("csrss.exe", &empty, &empty, &none)),
            "system"
        );
        let rt = s(&["llama.cpp", "CUDA"]);
        assert_eq!(
            classify(&input("llama-server", &rt, &s(&["LLM"]), &none)),
            "LLM"
        );
        assert_eq!(
            classify(&input("llama-server", &rt, &s(&["embedding model"]), &none)),
            "embedding"
        );
        assert_eq!(classify(&input("llama-server", &rt, &empty, &none)), "LLM");
        assert_eq!(
            classify(&input("x", &s(&["whisper.cpp"]), &empty, &none)),
            "speech"
        );
        assert_eq!(
            classify(&input("python3", &s(&["PyTorch", "CUDA"]), &empty, &none)),
            "AI"
        );
        assert_eq!(
            classify(&input("chrome.exe", &s(&["D3D12"]), &empty, &none)),
            "browser"
        );
        assert_eq!(
            classify(&input("hashcat", &s(&["CUDA"]), &empty, &none)),
            "compute"
        );
        let mut video = BTreeMap::new();
        video.insert("decode".to_string(), 30.0);
        assert_eq!(classify(&input("mpv", &empty, &empty, &video)), "video");
        assert_eq!(
            classify(&input("x", &s(&["NVENC"]), &empty, &none)),
            "video"
        );
        let mut game = BTreeMap::new();
        game.insert("3d".to_string(), 80.0);
        assert_eq!(
            classify(&input("game.exe", &s(&["D3D12"]), &empty, &game)),
            "3D"
        );
        assert_eq!(
            classify(&input("game.exe", &s(&["D3D12"]), &empty, &none)),
            "app"
        );
        let mut v = input("VLLM::EngineCore", &empty, &empty, &none);
        v.vllm = Some(true);
        assert_eq!(classify(&v), "embedding");
        v.vllm = Some(false);
        assert_eq!(classify(&v), "LLM");
    }

    fn proc(name: &str, kind: &str, vram: Option<u64>, pct: Option<f64>) -> Process {
        let mut p = Process {
            pid: 1,
            name: name.into(),
            kind: kind.into(),
            vram_bytes: vram,
            gpu_pct: pct,
            ..Process::default()
        };
        p.activity = activity_of(&p);
        p
    }

    /// A loaded model server with the readings its probe returned.
    fn served(vram: Option<u64>, pct: Option<f64>, server: Server) -> Process {
        let mut p = proc("llama-server", "LLM", vram, pct);
        p.models.push(Model {
            name: "Bonsai".into(),
            kind: Some("LLM".into()),
            ..Model::default()
        });
        p.llm = Some(Llm {
            server: Some(server),
            ..Llm::default()
        });
        p.activity = activity_of(&p);
        p
    }

    fn quiet_server() -> Server {
        Server {
            kind: "llama-server".into(),
            port: 8080,
            slots_busy: Some(0),
            requests_running: Some(0.0),
            requests_waiting: Some(0.0),
            gen_tokens_per_s: Some(0.0),
            prompt_tokens_per_s: Some(0.0),
            ..Server::default()
        }
    }

    #[test]
    fn activity() {
        let quiet = served(Some(8 * GIB), Some(0.0), quiet_server());
        assert_eq!(quiet.activity, Activity::Idle);
        let mut s = quiet_server();
        s.requests_running = Some(1.0);
        assert_eq!(
            served(Some(8 * GIB), Some(0.0), s).activity,
            Activity::Active
        );
        let mut s = quiet_server();
        s.requests_waiting = Some(2.0);
        assert_eq!(
            served(Some(8 * GIB), Some(0.0), s).activity,
            Activity::Active
        );
        let mut s = quiet_server();
        s.slots_busy = Some(1);
        assert_eq!(
            served(Some(8 * GIB), Some(0.0), s).activity,
            Activity::Active
        );
        let mut s = quiet_server();
        s.gen_tokens_per_s = Some(30.5);
        assert_eq!(
            served(Some(8 * GIB), Some(0.0), s).activity,
            Activity::Active
        );
        let mut s = quiet_server();
        s.prompt_tokens_per_s = Some(400.0);
        assert_eq!(
            served(Some(8 * GIB), Some(0.0), s).activity,
            Activity::Active
        );
        // GPU use over the limit makes an otherwise quiet server active.
        assert_eq!(
            served(Some(8 * GIB), Some(40.0), quiet_server()).activity,
            Activity::Active
        );
        // A probe error is not a reading: the process is judged by its GPU use.
        let mut broken = quiet_server();
        broken.error = Some("timed out".into());
        assert_eq!(
            served(Some(8 * GIB), Some(0.0), broken.clone()).activity,
            Activity::Idle
        );
        assert_eq!(
            served(Some(8 * GIB), None, broken).activity,
            Activity::Unknown
        );
        // Other processes: over the limit, at or under it, and not measured.
        assert_eq!(
            proc("t", "compute", Some(GIB), Some(5.1)).activity,
            Activity::Active
        );
        assert_eq!(
            proc("t", "compute", Some(GIB), Some(5.0)).activity,
            Activity::Idle
        );
        assert_eq!(
            proc("t", "compute", Some(GIB), None).activity,
            Activity::Unknown
        );
    }

    #[test]
    fn verdicts() {
        assert_eq!(verdict(&[], Some(0), Some(0)), "free");
        let desk = vec![
            proc("dwm.exe", "compositor", Some(2 * GIB), Some(20.0)),
            proc("explorer.exe", "app", Some(600 * MIB), Some(1.0)),
            proc("small", "app", Some(100 * MIB), Some(1.0)),
        ];
        assert_eq!(verdict(&desk, Some(3), Some(3 * GIB)), "free");

        // A loaded server that is waiting for requests is idle, not busy.
        let llm = served(Some(8 * GIB), Some(0.0), quiet_server());
        let v = verdict(&[llm], Some(0), Some(8 * GIB));
        assert_eq!(v, "idle: llama-server pid 1 (LLM, Bonsai) 8.00 GiB loaded");

        let mut s = quiet_server();
        s.requests_running = Some(1.0);
        let working = served(Some(8 * GIB), Some(0.0), s);
        let v = verdict(&[working], Some(0), Some(8 * GIB));
        assert!(
            v.starts_with("busy: llama-server pid 1 (LLM, Bonsai) 8.00 GiB"),
            "{v}"
        );
        let mut s = quiet_server();
        s.gen_tokens_per_s = Some(12.0);
        let v = verdict(
            &[served(Some(8 * GIB), Some(0.0), s)],
            Some(0),
            Some(8 * GIB),
        );
        assert!(v.starts_with("busy: "), "{v}");

        let busy = proc("trainer", "compute", Some(100 * MIB), Some(90.0));
        assert!(verdict(&[busy], Some(90), Some(GIB)).contains("90% GPU"));

        // Memory held with no GPU reading at all: activity unknown, so busy.
        let unmeasured = proc("job", "compute", Some(2 * GIB), None);
        assert_eq!(unmeasured.activity, Activity::Unknown);
        let v = verdict(&[unmeasured], None, Some(2 * GIB));
        assert!(v.starts_with("busy: job pid 1"), "{v}");
        let unknown = proc("job", "compute", None, None);
        assert!(verdict(&[unknown], None, None).contains("VRAM unknown"));

        // An idle holder beside an active one: busy names the active one only.
        let mut s = quiet_server();
        s.requests_running = Some(1.0);
        let mut hot = served(Some(2 * GIB), Some(0.0), s);
        hot.pid = 2;
        let idle = served(Some(8 * GIB), Some(0.0), quiet_server());
        let v = verdict(&[idle.clone(), hot], Some(0), Some(10 * GIB));
        assert!(v.starts_with("busy: llama-server pid 2"), "{v}");
        assert!(!v.contains("pid 1"), "{v}");

        // Memory no process accounts for, and device activity with nothing active.
        let v = verdict(&[], Some(0), Some(3 * GIB));
        assert!(v.contains("no listed process"), "{v}");
        let v = verdict(std::slice::from_ref(&idle), Some(0), Some(12 * GIB));
        assert!(v.contains("no listed process"), "{v}");
        assert!(verdict(&[], Some(40), Some(0)).contains("GPU 40%"));
        let v = verdict(&[idle], Some(40), Some(8 * GIB));
        assert_eq!(v, "busy: GPU 40% with no active process");

        let many: Vec<Process> = (0..5)
            .map(|i| proc(&format!("p{i}"), "compute", Some(GIB + i), Some(50.0)))
            .collect();
        assert!(verdict(&many, None, None).ends_with("+2 more"));
        let idles: Vec<Process> = (0..5)
            .map(|i| proc(&format!("p{i}"), "compute", Some(GIB + i), Some(0.0)))
            .collect();
        let v = verdict(&idles, None, None);
        assert!(v.starts_with("idle: ") && v.ends_with("+2 more"), "{v}");
    }

    #[test]
    fn states_of_verdict_strings() {
        assert_eq!(State::of("free"), Some(State::Free));
        assert_eq!(
            State::of("idle: llama-server pid 1 loaded"),
            Some(State::Idle)
        );
        assert_eq!(
            State::of("busy: GPU 40% with no active process"),
            Some(State::Busy)
        );
        assert_eq!(State::of(""), None);
        assert_eq!(State::of("freeish"), None);
        assert_eq!(State::of("unknown"), None);
        let names: Vec<&str> = State::ALL.iter().map(|s| s.as_str()).collect();
        assert_eq!(names, ["free", "idle", "busy"]);
    }
}
