//! The snapshot as it is printed, served and read back from a remote. Unknown is `None` (JSON null);
//! a measured zero is 0. Measured device and process readings and the estimated LLM split live in
//! separate fields so an estimate is never added into a measured total.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

pub const MIB: u64 = 1 << 20;
pub const GIB: u64 = 1 << 30;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SampleSource {
    #[default]
    Direct,
    Serve,
}

impl std::fmt::Display for SampleSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Direct => "direct",
            Self::Serve => "serve",
        })
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Snapshot {
    pub host: String,
    #[serde(default)]
    pub source: SampleSource,
    /// Unix time in seconds.
    pub taken: f64,
    pub driver: Option<String>,
    pub cuda: Option<String>,
    /// `None` when a served snapshot could not be read; its error is in `errors`.
    pub gpus: Option<Vec<Gpu>>,
    #[serde(default)]
    pub errors: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Gpu {
    pub index: u32,
    pub name: Option<String>,
    pub pci_bus: Option<String>,
    pub driver_model: Option<String>,
    pub mem_total: Option<u64>,
    pub mem_used: Option<u64>,
    pub mem_reserved: Option<u64>,
    /// Windows only: shared (system RAM) GPU memory in use on this adapter.
    pub shared_used: Option<u64>,
    pub util_gpu: Option<u32>,
    pub util_mem: Option<u32>,
    pub util_enc: Option<u32>,
    pub util_dec: Option<u32>,
    pub temp: Option<u32>,
    pub power_w: Option<f64>,
    pub power_limit_w: Option<f64>,
    pub fan_pct: Option<u32>,
    pub pstate: Option<u32>,
    pub compute_cap: Option<String>,
    pub clocks: Clocks,
    pub pcie: Pcie,
    /// `None` when NVML could not say; an empty list when nothing throttles.
    pub throttle: Option<Vec<String>>,
    pub verdict: String,
    pub processes: Vec<Process>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Clocks {
    pub graphics_mhz: Option<u32>,
    pub sm_mhz: Option<u32>,
    pub sm_max_mhz: Option<u32>,
    pub mem_mhz: Option<u32>,
    pub video_mhz: Option<u32>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Pcie {
    #[serde(rename = "gen")]
    pub link_gen: Option<u32>,
    pub width: Option<u32>,
    pub rx_kbs: Option<u32>,
    pub tx_kbs: Option<u32>,
}

/// Whether a process is doing work now, apart from how much memory it holds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Activity {
    Active,
    Idle,
    /// Nothing measured says either way (also what an older remote's JSON reads back as).
    #[default]
    Unknown,
}

impl Activity {
    pub fn as_str(self) -> &'static str {
        match self {
            Activity::Active => "active",
            Activity::Idle => "idle",
            Activity::Unknown => "unknown",
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Process {
    pub pid: u32,
    pub name: String,
    pub kind: String,
    /// The account that owns the process: a Linux user name (the numeric uid when /etc/passwd has no
    /// entry) or `DOMAIN\user` on Windows. `None` when it could not be read.
    #[serde(default)]
    pub user: Option<String>,
    pub runtimes: Vec<String>,
    /// Unix time in seconds.
    pub started_at: Option<f64>,
    /// Measured: dedicated VRAM charged to this process on this GPU.
    pub vram_bytes: Option<u64>,
    /// Measured, Windows only: shared GPU memory in system RAM (spill).
    pub shared_bytes: Option<u64>,
    /// Measured, Windows only.
    pub committed_bytes: Option<u64>,
    /// Derived from measured counters: `max(committed - dedicated - shared, 0)`.
    pub paged_bytes: Option<u64>,
    /// Busiest engine, percent.
    pub gpu_pct: Option<f64>,
    /// Derived (`classify::activity_of`) after the runtime probes: `active`, `idle` or `unknown`.
    #[serde(default)]
    pub activity: Activity,
    pub engines: BTreeMap<String, f64>,
    pub cmdline_redacted: Vec<String>,
    pub ports: Vec<u16>,
    pub access_denied: bool,
    pub models: Vec<Model>,
    /// Estimates; never part of a measured total.
    pub llm: Option<Llm>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Model {
    pub path: Option<String>,
    pub name: String,
    /// What the file is: LLM, embedding model, speech model, vision projector, LoRA adapter, model.
    pub kind: Option<String>,
    pub arch: Option<String>,
    pub quant: Option<String>,
    pub params: Option<u64>,
    pub layers: Option<u32>,
    pub ctx_train: Option<u64>,
    pub size_bytes: Option<u64>,
    /// Evidence: mapped, cmdline, parent cmdline, api.
    pub sources: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Llm {
    pub n_ctx: Option<u64>,
    pub kv_bytes_per_token: Option<u64>,
    pub segments: Vec<Segment>,
    pub notes: Vec<String>,
    pub server: Option<Server>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Segment {
    pub label: String,
    pub bytes: u64,
    /// weights, kv, compute, runtime, or unknown (KV + compute + runtime together).
    pub kind: String,
    /// True only for sizes the runtime printed in its own load log.
    pub exact: bool,
}

/// What the runtime's own local HTTP endpoint said.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Server {
    /// llama-server or vllm.
    pub kind: String,
    pub port: u16,
    pub n_ctx: Option<u64>,
    pub slots_total: Option<u32>,
    pub slots_busy: Option<u32>,
    pub kv_cache_usage: Option<f64>,
    /// Requests being processed now (llama-server `requests_processing`, vLLM `num_requests_running`).
    pub requests_running: Option<f64>,
    /// Requests queued (llama-server `requests_deferred`, vLLM `num_requests_waiting`).
    #[serde(default)]
    pub requests_waiting: Option<f64>,
    /// Generated tokens per second between the last two `/metrics` readings (counter deltas).
    #[serde(default)]
    pub gen_tokens_per_s: Option<f64>,
    /// Prompt tokens per second between the last two `/metrics` readings (counter deltas).
    #[serde(default)]
    pub prompt_tokens_per_s: Option<f64>,
    /// Not a failure: for example that `/metrics` is switched off on this server.
    #[serde(default)]
    pub note: Option<String>,
    pub error: Option<String>,
}

impl Process {
    /// The name of the model this process serves: the first model that is not an adapter or a
    /// vision projector.
    pub fn model_name(&self) -> Option<&str> {
        self.models
            .iter()
            .find(|m| !matches!(m.kind.as_deref(), Some("LoRA adapter" | "vision projector")))
            .map(|m| m.name.as_str())
    }
}

pub fn gib(bytes: u64) -> String {
    format!("{:.2} GiB", bytes as f64 / GIB as f64)
}

pub fn size(bytes: u64) -> String {
    if bytes >= GIB {
        gib(bytes)
    } else {
        format!("{} MiB", bytes / MIB)
    }
}
