//! Joins device readings, per-process GPU usage, process identity, mapped model files, local server
//! probes and the LLM breakdown into one snapshot.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::classify::{ClassInput, activity_of, classify, verdict};
use crate::detect::{
    self, VllmCmd, basename, cmdline_models, is_model_file, library_name, model_display_name,
    skip_mapped, vllm_cmd, worth_magic_check,
};
use crate::gguf::{self, GgufInfo};
use crate::llm::{self, LlamaInputs, LoadedGguf, LogBuffers};
use crate::model::{Activity, Gpu, MIB, Model, Process, SampleSource, Server, Snapshot};
use crate::nvml::NvmlReader;
use crate::probe;
use crate::procinfo::{self, Identity, Listen};

const SCAN_MIN_GAP: Duration = Duration::from_secs(5);
const SCAN_BACKSTOP: Duration = Duration::from_secs(120);
const SCAN_DELTA: u64 = 64 * MIB;
const DEEP_TOP_N: usize = 25;
/// A server's `/metrics` is read at most this often. Two readings this far apart give the token
/// rates, so a one-shot command waits this long between its warm-up sample and its real one.
pub const METRICS_MIN_GAP: Duration = Duration::from_secs(2);
/// A `/metrics` that failed or is switched off is left alone this long before it is asked again.
const METRICS_RETRY_GAP: Duration = Duration::from_secs(15);

pub struct Options {
    /// Time allowed for memory-map scans per sample; `None` scans everything now (one-shot output).
    pub scan_budget: Option<Duration>,
    /// How long a `/props` and `/slots` answer is reused (and how long a failed or switched-off
    /// `/metrics` is left alone).
    pub probe_ttl: Duration,
    /// Whether local runtime servers are asked over HTTP at all.
    pub probe: bool,
}

impl Options {
    pub fn one_shot(probe: bool) -> Self {
        Options {
            scan_budget: None,
            probe_ttl: Duration::from_secs(1),
            probe,
        }
    }
    pub fn continuous(probe: bool) -> Self {
        Options {
            scan_budget: Some(Duration::from_millis(150)),
            // `/slots` feeds a server's activity. At 2 s, `active` ends about 5 s after the work (the
            // token rate covers the 2 s reading that held the end). A read costs about 0.5 ms; five reads
            // a second moved Bonsai's generation speed by 0.5 %, within noise.
            probe_ttl: Duration::from_secs(2),
            probe,
        }
    }
}

/// GPU usage of one process on one GPU, as measured.
#[derive(Debug, Clone, Default)]
struct Usage {
    pid: u32,
    vram: Option<u64>,
    shared: Option<u64>,
    committed: Option<u64>,
    engines: BTreeMap<String, f64>,
    gpu_pct: Option<f64>,
}

#[derive(Debug, Clone)]
struct ModelFile {
    path: String,
    size: u64,
    gguf: bool,
    sources: Vec<String>,
}

/// What is kept about a process between samples.
struct Cached {
    id: Identity,
    parent: Option<Identity>,
    scanned_at: Option<Instant>,
    scan_mem: u64,
    maps_denied: bool,
    runtimes: Vec<String>,
    files: Vec<ModelFile>,
    log: Option<LogBuffers>,
    probe: ProbeState,
}

/// (generation, prompt) tokens per second.
type TokenRates = (Option<f64>, Option<f64>);

/// What the probes of one process have returned: the `/props` and `/slots` answer, the latest
/// `/metrics` reading with its token rates, and the earlier counter readings the rates come from.
#[derive(Default)]
struct ProbeState {
    base: Option<(Instant, Server)>,
    metrics: Option<(Instant, probe::Metrics, TokenRates)>,
    rates: probe::Rates,
}

#[derive(Clone, Copy)]
enum Runtime {
    Llama,
    Vllm,
}

type GgufKey = (String, u64, Option<SystemTime>);
/// GPU index to the processes using it.
type UsageMap = HashMap<u32, Vec<Usage>>;

pub struct Collector {
    nvml: NvmlReader,
    opts: Options,
    host: String,
    cache: HashMap<u32, Cached>,
    ggufs: HashMap<GgufKey, Option<Arc<GgufInfo>>>,
    #[cfg(target_os = "linux")]
    util_ts: HashMap<u32, u64>,
    #[cfg(windows)]
    pdh: Result<crate::pdh::Pdh, String>,
    #[cfg(windows)]
    adapters: Vec<crate::dxgi::Adapter>,
}

pub fn now_unix() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

impl Collector {
    pub fn new(opts: Options) -> Self {
        Collector {
            nvml: NvmlReader::new(),
            opts,
            host: procinfo::hostname(),
            cache: HashMap::new(),
            ggufs: HashMap::new(),
            #[cfg(target_os = "linux")]
            util_ts: HashMap::new(),
            #[cfg(windows)]
            pdh: crate::pdh::Pdh::open(),
            #[cfg(windows)]
            adapters: crate::dxgi::adapters(),
        }
    }

    /// One throwaway sample, so the next one covers a real interval: GPU and PDH rate counters, and
    /// the servers' token counters.
    pub fn warm_up(&mut self) {
        let _ = self.sample();
    }

    /// Device readings only (no processes, no probes), for a command that needs free memory.
    pub fn devices_snapshot(&mut self) -> Snapshot {
        let mut errors = Vec::new();
        let gpus = self.nvml.devices(&mut errors);
        Snapshot {
            host: self.host.clone(),
            source: SampleSource::Direct,
            taken: now_unix(),
            driver: self.nvml.driver(),
            cuda: self.nvml.cuda(),
            gpus: Some(gpus),
            errors,
        }
    }

    pub fn sample(&mut self) -> Snapshot {
        let mut errors = Vec::new();
        let mut gpus = self.nvml.devices(&mut errors);
        let (usage, shared) = self.usage(&gpus, &mut errors);
        for g in &mut gpus {
            g.shared_used = shared.get(&g.index).copied();
        }

        let mut by_pid_mem: HashMap<u32, u64> = HashMap::new();
        let mut busy: Vec<u32> = Vec::new();
        for list in usage.values() {
            for u in list {
                *by_pid_mem.entry(u.pid).or_default() +=
                    u.vram.unwrap_or(0) + u.shared.unwrap_or(0);
                if u.gpu_pct.unwrap_or(0.0) >= 2.0 {
                    busy.push(u.pid);
                }
            }
        }
        let pids: Vec<u32> = by_pid_mem.keys().copied().collect();
        self.refresh_identities(&pids);

        // Deep scans go to the largest holders and anything busy, largest first.
        let mut order: Vec<(u32, u64)> = by_pid_mem.iter().map(|(&p, &m)| (p, m)).collect();
        order.sort_by_key(|&(p, m)| (std::cmp::Reverse(m), p));
        let deadline = self.opts.scan_budget.map(|b| Instant::now() + b);
        for (rank, &(pid, mem)) in order.iter().enumerate() {
            if rank >= DEEP_TOP_N && !busy.contains(&pid) {
                continue;
            }
            if deadline.is_some_and(|d| Instant::now() > d) {
                break;
            }
            if self.needs_scan(pid, mem) {
                self.scan(pid, mem);
            }
        }

        let mut probe_pids: Vec<u32> = pids.clone();
        probe_pids.extend(
            self.cache
                .values()
                .filter_map(|c| c.parent.as_ref().map(|p| p.pid)),
        );
        let ports = procinfo::listeners(&probe_pids);

        let multi_gpu: HashMap<u32, usize> =
            usage.values().flatten().fold(HashMap::new(), |mut m, u| {
                *m.entry(u.pid).or_default() += 1;
                m
            });
        for gpu in &mut gpus {
            let list = usage.get(&gpu.index).cloned().unwrap_or_default();
            let mut processes: Vec<Process> = list
                .iter()
                .map(|u| {
                    self.process_row(u, &ports, multi_gpu.get(&u.pid).copied().unwrap_or(1) > 1)
                })
                .collect();
            processes.sort_by_key(|p| (std::cmp::Reverse(p.vram_bytes.unwrap_or(0)), p.pid));
            for p in &mut processes {
                p.activity = activity_of(p);
            }
            gpu.verdict = verdict(&processes, gpu.util_gpu, gpu.mem_used);
            gpu.processes = processes;
        }
        self.cache.retain(|pid, _| by_pid_mem.contains_key(pid));

        Snapshot {
            host: self.host.clone(),
            source: SampleSource::Direct,
            taken: now_unix(),
            driver: self.nvml.driver(),
            cuda: self.nvml.cuda(),
            gpus: Some(gpus),
            errors,
        }
    }

    /// Per GPU index, the processes using it.
    #[cfg(target_os = "linux")]
    fn usage(&mut self, gpus: &[Gpu], _errors: &mut Vec<String>) -> (UsageMap, HashMap<u32, u64>) {
        let mut out = HashMap::new();
        for g in gpus {
            let ts = self.util_ts.entry(g.index).or_default();
            let Some(list) = self.nvml.processes(g.index, ts) else {
                continue;
            };
            let rows = list
                .into_iter()
                .map(|p| Usage {
                    pid: p.pid,
                    vram: p.vram,
                    gpu_pct: p
                        .util_known
                        .then(|| p.engines.values().copied().fold(0.0, f64::max)),
                    engines: if p.util_known {
                        p.engines
                    } else {
                        BTreeMap::new()
                    },
                    ..Usage::default()
                })
                .collect();
            out.insert(g.index, rows);
        }
        (out, HashMap::new())
    }

    #[cfg(windows)]
    fn usage(&mut self, gpus: &[Gpu], errors: &mut Vec<String>) -> (UsageMap, HashMap<u32, u64>) {
        use crate::pdh_names::parse_bus_id;

        let sample = match self.pdh.as_mut() {
            Ok(p) => match p.sample() {
                Ok(s) => s,
                Err(e) => {
                    errors.push(e);
                    return Default::default();
                }
            },
            Err(e) => {
                errors.push(e.clone());
                return Default::default();
            }
        };
        let known: Vec<u64> = self.adapters.iter().map(|a| a.luid).collect();
        if sample.procs.keys().any(|(l, _)| !known.contains(l)) {
            self.adapters = crate::dxgi::adapters();
        }
        // LUID to NVML index by PCI bus/device/function; an address two adapters share is not used.
        let mut luid_to_index: HashMap<u64, u32> = HashMap::new();
        for a in self.adapters.iter().filter(|a| a.vendor_id == 0x10DE) {
            let Some(addr) = a.address else { continue };
            let same = self
                .adapters
                .iter()
                .filter(|b| b.address == Some(addr))
                .count();
            let matches: Vec<&Gpu> = gpus
                .iter()
                .filter(|g| g.pci_bus.as_deref().and_then(parse_bus_id) == Some(addr))
                .collect();
            if same == 1 && matches.len() == 1 {
                luid_to_index.insert(a.luid, matches[0].index);
            }
        }
        let mut out: HashMap<u32, Vec<Usage>> = HashMap::new();
        for ((luid, pid), c) in sample.procs {
            let Some(&index) = luid_to_index.get(&luid) else {
                continue;
            };
            let gpu_pct =
                (!c.engines.is_empty()).then(|| c.engines.values().copied().fold(0.0, f64::max));
            let live = c.dedicated.unwrap_or(0.0) >= MIB as f64
                || gpu_pct.unwrap_or(0.0) >= 0.5
                || c.shared.unwrap_or(0.0) >= 16.0 * MIB as f64;
            if !live {
                continue;
            }
            let bytes = |v: Option<f64>| v.map(|x| x.max(0.0) as u64);
            out.entry(index).or_default().push(Usage {
                pid,
                vram: bytes(c.dedicated),
                shared: bytes(c.shared),
                committed: bytes(c.committed),
                engines: c.engines,
                gpu_pct,
            });
        }
        let shared = sample
            .adapter_shared
            .iter()
            .filter_map(|(luid, s)| luid_to_index.get(luid).map(|&i| (i, s.max(0.0) as u64)))
            .collect();
        (out, shared)
    }

    fn refresh_identities(&mut self, pids: &[u32]) {
        for &pid in pids {
            let reused = match self.cache.get(&pid) {
                Some(c) => {
                    c.id.started_at.is_some() && procinfo::start_time(pid) != c.id.started_at
                }
                None => true,
            };
            if !reused {
                continue;
            }
            let id = procinfo::identity(pid);
            let parent = id
                .ppid
                .filter(|_| {
                    detect::is_vllm(&id.name, &id.cmdline) && vllm_cmd(&id.cmdline).is_none()
                })
                .map(procinfo::identity);
            self.cache.insert(
                pid,
                Cached {
                    id,
                    parent,
                    scanned_at: None,
                    scan_mem: 0,
                    maps_denied: false,
                    runtimes: Vec::new(),
                    files: Vec::new(),
                    log: None,
                    probe: ProbeState::default(),
                },
            );
        }
    }

    fn needs_scan(&self, pid: u32, mem: u64) -> bool {
        let Some(c) = self.cache.get(&pid) else {
            return false;
        };
        if c.id.access_denied || pid == 0 {
            return false;
        }
        let Some(at) = c.scanned_at else {
            return true;
        };
        let age = at.elapsed();
        if age < SCAN_MIN_GAP {
            return false;
        }
        let delta = SCAN_DELTA.max(c.scan_mem / 10);
        age > SCAN_BACKSTOP || mem.abs_diff(c.scan_mem) > delta
    }

    /// Mapped files and the command line: runtimes, model files and the load log.
    fn scan(&mut self, pid: u32, mem: u64) {
        let Some(c) = self.cache.get(&pid) else {
            return;
        };
        let cmdline = c.id.cmdline.clone();
        let started_at = c.id.started_at;
        let mapped = procinfo::mapped_files(pid);
        let mut files: Vec<ModelFile> = Vec::new();
        let mut runtimes = Vec::new();
        let maps_denied = mapped.is_err();
        if let Ok(paths) = &mapped {
            runtimes = detect::runtimes(paths);
            for path in paths {
                if skip_mapped(path) || library_name(basename(path)).is_some() {
                    continue;
                }
                if let Some(f) = model_file(path, "mapped") {
                    add_file(&mut files, f);
                }
            }
        }
        for path in cmdline_models(&cmdline) {
            let full = resolve(pid, &path);
            if let Some(f) = model_file(&full, "cmdline") {
                add_file(&mut files, f);
            }
        }
        files.sort_by_key(|f| std::cmp::Reverse(f.size));
        let flags = llm::parse_flags(&cmdline);
        let log = flags
            .log_file
            .as_deref()
            .and_then(|p| llm::read_log_tail(p, started_at))
            .map(|t| llm::parse_load_log(&t))
            .filter(|b| !b.is_empty());
        if let Some(c) = self.cache.get_mut(&pid) {
            c.scanned_at = Some(Instant::now());
            c.scan_mem = mem;
            c.maps_denied = maps_denied;
            c.runtimes = runtimes;
            c.files = files;
            c.log = log;
        }
    }

    fn gguf(&mut self, path: &str) -> Option<Arc<GgufInfo>> {
        let meta = std::fs::metadata(path).ok()?;
        let key = (path.to_string(), meta.len(), meta.modified().ok());
        self.ggufs
            .entry(key)
            .or_insert_with(|| gguf::read_gguf(Path::new(path)).ok().map(Arc::new))
            .clone()
    }

    fn process_row(
        &mut self,
        u: &Usage,
        ports: &HashMap<u32, Vec<Listen>>,
        multi_gpu: bool,
    ) -> Process {
        let Some(c) = self.cache.get(&u.pid) else {
            return Process {
                pid: u.pid,
                name: format!("pid {}", u.pid),
                kind: "app".into(),
                access_denied: true,
                ..Process::default()
            };
        };
        let id = c.id.clone();
        let parent = c.parent.clone();
        let files = c.files.clone();
        let runtimes_found = c.runtimes.clone();
        let maps_denied = c.maps_denied;
        let log = c.log.clone();

        let vcmd: Option<(VllmCmd, bool)> =
            vllm_cmd(&id.cmdline).map(|v| (v, false)).or_else(|| {
                parent
                    .as_ref()
                    .and_then(|p| vllm_cmd(&p.cmdline))
                    .map(|v| (v, true))
            });
        let mut runtimes = runtimes_found;
        if (vcmd.is_some() || id.name.starts_with("VLLM::"))
            && !runtimes.iter().any(|r| r == "vLLM")
        {
            runtimes.insert(0, "vLLM".into());
        }

        // GGUF files read once per (path, size, mtime).
        let mut ggufs: Vec<(ModelFile, Option<Arc<GgufInfo>>)> = Vec::new();
        for f in &files {
            let info = if f.gguf { self.gguf(&f.path) } else { None };
            ggufs.push((f.clone(), info));
        }
        let mut models: Vec<Model> = Vec::new();
        if let Some((v, from_parent)) = &vcmd {
            models.push(vllm_model(v, *from_parent, &ggufs));
        }
        for (f, info) in &ggufs {
            if vcmd.as_ref().is_some_and(|(v, _)| under(&f.path, &v.model)) {
                continue;
            }
            models.push(file_model(f, info.as_deref()));
        }

        let model_kinds: Vec<String> = models.iter().filter_map(|m| m.kind.clone()).collect();
        let kind = classify(&ClassInput {
            name: &id.name,
            runtimes: &runtimes,
            model_kinds: &model_kinds,
            has_models: !models.is_empty(),
            vllm: vcmd.as_ref().map(|(v, _)| v.pooling),
            engines: &u.engines,
        });

        let llm = if let Some((v, from_parent)) = &vcmd {
            let serve_pid = if *from_parent {
                parent.as_ref().map(|p| p.pid)
            } else {
                Some(id.pid)
            };
            let serve_cmd = if *from_parent {
                parent.as_ref().map_or(&[][..], |p| p.cmdline.as_slice())
            } else {
                id.cmdline.as_slice()
            };
            let key = llm::api_key(serve_cmd);
            let server = serve_pid.and_then(|sp| {
                let host = loopback_port(ports.get(&sp), v.port)?;
                self.probe(u.pid, Runtime::Vllm, &host, v.port, key.as_deref())
            });
            let weights = models.first().and_then(|m| m.size_bytes);
            let kv = v.kv_cache_bytes.as_deref().and_then(llm::parse_vllm_bytes);
            let mut l = llm::vllm_breakdown(weights, kv, v.max_model_len, u.vram);
            l.server = server;
            Some(l)
        } else if is_llama(kind, &runtimes, &id.name, &ggufs) {
            let flags = llm::parse_flags(&id.cmdline);
            let port = flags.port.unwrap_or(8080);
            let server = loopback_port(ports.get(&id.pid), port).and_then(|host| {
                let key = llm::api_key(&id.cmdline);
                self.probe(u.pid, Runtime::Llama, &host, port, key.as_deref())
            });
            let loaded: Vec<LoadedGguf> = ggufs
                .iter()
                .filter_map(|(f, info)| {
                    info.as_deref().map(|i| LoadedGguf {
                        info: i,
                        label: model_name(f, Some(i)),
                    })
                })
                .collect();
            let mut l = llm::llama_breakdown(&LlamaInputs {
                ggufs: loaded,
                flags,
                measured: u.vram,
                props_ctx: server.as_ref().and_then(|s| s.n_ctx),
                log,
            });
            l.server = server;
            Some(l)
        } else {
            None
        };
        let llm = llm.map(|mut l| {
            if multi_gpu {
                l.notes.push(
                    "This process uses more than one GPU; the split uses this GPU's share only."
                        .into(),
                );
            }
            l
        });

        let paged = match (u.committed, u.vram, u.shared) {
            (Some(c), Some(d), Some(s)) => Some(c.saturating_sub(d + s)),
            _ => None,
        };
        Process {
            pid: u.pid,
            name: id.name.clone(),
            kind: kind.to_string(),
            user: id.user.clone(),
            runtimes,
            started_at: id.started_at,
            vram_bytes: u.vram,
            shared_bytes: u.shared,
            committed_bytes: u.committed,
            paged_bytes: paged,
            gpu_pct: u.gpu_pct,
            // Set once the probes have run, in `sample`.
            activity: Activity::Unknown,
            engines: u.engines.clone(),
            cmdline_redacted: llm::redact_cmdline(&id.cmdline),
            ports: ports
                .get(&u.pid)
                .map(|l| l.iter().map(|x| x.port).collect())
                .unwrap_or_default(),
            access_denied: id.access_denied || maps_denied,
            models,
            llm,
        }
    }

    /// What the runtime's own endpoint says about this process; `None` when probes are off.
    /// `/props` and `/slots` (llama-server) are reused for the probe TTL. `/metrics` is read at most
    /// every `METRICS_MIN_GAP`, and its token counters give rates against the previous reading
    /// (kept per process, so a restarted server starts again). A `/metrics` that failed or is
    /// switched off is not asked again for `METRICS_RETRY_GAP`.
    fn probe(
        &mut self,
        pid: u32,
        runtime: Runtime,
        host: &str,
        port: u16,
        key: Option<&str>,
    ) -> Option<Server> {
        if !self.opts.probe {
            return None;
        }
        let ttl = self.opts.probe_ttl;
        let st = &mut self.cache.get_mut(&pid)?.probe;
        let mut s = match &st.base {
            Some((at, s)) if at.elapsed() < ttl => s.clone(),
            _ => {
                let s = match runtime {
                    Runtime::Llama => probe::llama_server(host, port, key),
                    Runtime::Vllm => Server {
                        kind: "vllm".into(),
                        port,
                        ..Server::default()
                    },
                };
                st.base = Some((Instant::now(), s.clone()));
                s
            }
        };
        let fresh = st.metrics.as_ref().is_some_and(|(at, m, _)| {
            let quiet = if m.error.is_some() || m.note.is_some() {
                METRICS_RETRY_GAP
            } else {
                METRICS_MIN_GAP
            };
            at.elapsed() < quiet
        });
        if !fresh {
            let m = match runtime {
                Runtime::Llama => probe::llama_metrics(host, port, key),
                Runtime::Vllm => probe::vllm_metrics(host, port, key),
            };
            let at = Instant::now();
            let rates = st.rates.update(at, &m);
            st.metrics = Some((at, m, rates));
        }
        if let Some((_, m, (gen_rate, prompt_rate))) = &st.metrics {
            s.requests_running = m.running;
            s.requests_waiting = m.waiting;
            s.kv_cache_usage = m.kv_usage.or(s.kv_cache_usage);
            s.gen_tokens_per_s = *gen_rate;
            s.prompt_tokens_per_s = *prompt_rate;
            s.note = m.note.clone();
            s.error = s.error.take().or_else(|| m.error.clone());
        }
        Some(s)
    }
}

/// The loopback address that reaches `port` when the process listens on it.
fn loopback_port(listens: Option<&Vec<Listen>>, port: u16) -> Option<String> {
    listens?.iter().find(|l| l.port == port)?.loopback.clone()
}

fn is_llama(
    kind: &str,
    runtimes: &[String],
    name: &str,
    ggufs: &[(ModelFile, Option<Arc<GgufInfo>>)],
) -> bool {
    let llm_kind = matches!(kind, "LLM" | "embedding");
    let llama_runtime = runtimes.iter().any(|r| r == "llama.cpp" || r == "ggml");
    llm_kind
        && (llama_runtime || name.starts_with("llama-") || ggufs.iter().any(|(_, g)| g.is_some()))
}

fn resolve(pid: u32, path: &str) -> String {
    let p = Path::new(path);
    if p.is_absolute() {
        return path.to_string();
    }
    #[cfg(target_os = "linux")]
    if let Ok(cwd) = std::fs::read_link(format!("/proc/{pid}/cwd")) {
        return cwd.join(p).to_string_lossy().into_owned();
    }
    let _ = pid;
    path.to_string()
}

fn model_file(path: &str, source: &str) -> Option<ModelFile> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let size = meta.len();
    let gguf = worth_magic_check(path, size) && gguf::is_gguf(Path::new(path));
    is_model_file(path, size, gguf).then(|| ModelFile {
        path: path.to_string(),
        size,
        gguf,
        sources: vec![source.to_string()],
    })
}

fn same_file(a: &str, b: &str) -> bool {
    let canon = |p: &str| std::fs::canonicalize(p).unwrap_or_else(|_| PathBuf::from(p));
    a == b || canon(a) == canon(b)
}

fn add_file(files: &mut Vec<ModelFile>, f: ModelFile) {
    match files.iter_mut().find(|x| same_file(&x.path, &f.path)) {
        Some(x) => {
            for s in f.sources {
                if !x.sources.contains(&s) {
                    x.sources.push(s);
                }
            }
        }
        None => files.push(f),
    }
}

fn under(path: &str, dir: &str) -> bool {
    let d = dir.trim_end_matches(['/', '\\']);
    path.len() > d.len() && path.starts_with(d) && matches!(path.as_bytes()[d.len()], b'/' | b'\\')
}

fn model_name(f: &ModelFile, info: Option<&GgufInfo>) -> String {
    let quant = info.and_then(|i| gguf::quant_label(i, &f.path));
    detect::gguf_display_name(&f.path, info.and_then(GgufInfo::name), quant.as_deref())
}

fn file_model(f: &ModelFile, info: Option<&GgufInfo>) -> Model {
    Model {
        path: Some(f.path.clone()),
        name: model_name(f, info),
        kind: info.map(|i| i.kind().to_string()),
        arch: info.and_then(|i| i.arch().map(str::to_string)),
        quant: info.and_then(|i| gguf::quant_label(i, &f.path)),
        params: info.map(|i| i.n_params),
        layers: info.and_then(GgufInfo::n_layers),
        ctx_train: info.and_then(GgufInfo::ctx_train),
        size_bytes: Some(f.size),
        sources: f.sources.clone(),
    }
}

/// The model a vLLM command line serves. A local directory gives the size of its safetensors files.
fn vllm_model(
    v: &VllmCmd,
    from_parent: bool,
    mapped: &[(ModelFile, Option<Arc<GgufInfo>>)],
) -> Model {
    let dir = Path::new(&v.model);
    let mut size = None;
    let mut ctx_train = None;
    if dir.is_dir() {
        let total: u64 = std::fs::read_dir(dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().ends_with(".safetensors"))
            // Hugging Face snapshots hold symlinks into blobs/: follow them.
            .filter_map(|e| std::fs::metadata(e.path()).ok())
            .map(|m| m.len())
            .sum();
        size = (total > 0).then_some(total);
        ctx_train = std::fs::read_to_string(dir.join("config.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .and_then(|j| {
                j.get("max_position_embeddings")
                    .and_then(serde_json::Value::as_u64)
            });
    }
    let arch = dir
        .is_dir()
        .then(|| std::fs::read_to_string(dir.join("config.json")).ok())
        .flatten()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|j| {
            j.pointer("/architectures/0")
                .and_then(serde_json::Value::as_str)
                .map(str::to_string)
        });
    let mut sources = vec![
        if from_parent {
            "parent cmdline"
        } else {
            "cmdline"
        }
        .to_string(),
    ];
    if mapped.iter().any(|(f, _)| under(&f.path, &v.model)) {
        sources.push("mapped".into());
    }
    Model {
        path: dir.is_dir().then(|| v.model.clone()),
        name: model_display_name(&v.model),
        kind: Some(if v.pooling { "embedding model" } else { "LLM" }.into()),
        arch,
        quant: None,
        params: None,
        layers: None,
        ctx_train,
        size_bytes: size,
        sources,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_under_a_model_dir() {
        assert!(under("/hf/snap/model.safetensors", "/hf/snap"));
        assert!(under("/hf/snap/model.safetensors", "/hf/snap/"));
        assert!(!under("/hf/snapshot2/x", "/hf/snap"));
        assert!(!under("/hf/snap", "/hf/snap"));
    }

    #[test]
    fn loopback_port_needs_a_listener() {
        let l = vec![
            Listen {
                port: 8129,
                loopback: Some("127.0.0.1".into()),
            },
            Listen {
                port: 9000,
                loopback: None,
            },
        ];
        assert_eq!(loopback_port(Some(&l), 8129).as_deref(), Some("127.0.0.1"));
        assert_eq!(loopback_port(Some(&l), 9000), None);
        assert_eq!(loopback_port(Some(&l), 8080), None);
        assert_eq!(loopback_port(None, 8129), None);
    }
}
