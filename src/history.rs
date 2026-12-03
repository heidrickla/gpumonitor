//! The last hour of GPU activity, kept in memory by serve mode: one bucket per GPU per 10 s, 360
//! buckets at most. A restart starts it empty. `busy` is the live verdict (`classify::verdict`, already
//! in each sample's `verdict`) starting with `busy`: some process was active or its activity unknown,
//! memory was unaccounted for, or the device was working. A loaded model server that is waiting for
//! requests reads `idle`, so it does not make a bucket busy. A bucket is busy when any sample was.

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::classify::exempt;
use crate::events::{Event, EventLog};
use crate::model::{Process, Snapshot, gib};

/// Seconds covered by one bucket.
pub const BUCKET_S: f64 = 10.0;
/// The longest window a query may ask for.
pub const MAX_MINUTES: u32 = 60;
const MAX_BUCKETS: usize = (MAX_MINUTES as usize * 60) / BUCKET_S as usize;

/// Throttle reasons that do not say the GPU was held back from work it was given, so history
/// leaves them out: `gpu-idle` (nothing to run, the clocks are down), `app-clocks` (a fixed
/// applications clock was set, which is a setting) and the two reasons NVML reports for a display
/// clock setting and a multi-GPU boost sync, which also only describe configuration. NVML's own
/// names are mapped in `nvml.rs`; the snapshot carries only `app-clocks` among these today, and
/// the others stay listed so mapping them later does not put them into history.
const NOT_A_THROTTLE: &[&str] = &["gpu-idle", "app-clocks", "display-clocks", "sync-boost"];

/// The process holding the most VRAM during a bucket.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Top {
    pub pid: u32,
    pub name: String,
    /// The model it serves, when one is identified.
    pub model: Option<String>,
    pub vram_bytes: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Bucket {
    /// Start of the 10 s bucket, Unix seconds.
    pub t: f64,
    pub samples: u32,
    pub util_max: Option<u32>,
    pub util_mean: Option<f64>,
    pub mem_used_max: Option<u64>,
    /// Highest GPU temperature in the bucket, C.
    #[serde(default)]
    pub temp_max: Option<u32>,
    /// Highest power draw in the bucket, W.
    #[serde(default)]
    pub power_max_w: Option<f64>,
    /// The throttle reasons seen in the bucket (the union over its samples, without the ones in
    /// `NOT_A_THROTTLE`), each with the time of the last sample that carried it.
    #[serde(default)]
    pub throttle: BTreeMap<String, f64>,
    /// The biggest process by VRAM seen in the bucket.
    pub top: Option<Top>,
    /// Most processes at once that held the GPU and have no runtime server (`llm.server`): jobs, not
    /// resident model servers, whatever model files they map. Excludes the compositor, the desktop
    /// and system processes.
    pub non_resident: u32,
    /// Any sample's verdict started with `busy` (`idle` and `free` do not count).
    pub busy: bool,
    /// Time of the last busy sample in the bucket.
    pub last_busy_at: Option<f64>,
    #[serde(skip)]
    util_sum: u64,
    #[serde(skip)]
    util_n: u32,
}

/// A job rather than a resident model server: no runtime server (`llm.server`) behind it, and not
/// the compositor, the desktop or a system process. Model files do not decide it: a training job that
/// maps a `.safetensors` file is a job.
fn non_resident_compute(p: &Process) -> bool {
    p.llm.as_ref().is_none_or(|l| l.server.is_none()) && !exempt(p) && p.kind != "system"
}

impl Bucket {
    fn new(t: f64) -> Self {
        Bucket {
            t,
            ..Bucket::default()
        }
    }

    fn add(&mut self, taken: f64, g: &crate::model::Gpu) {
        self.samples += 1;
        if let Some(u) = g.util_gpu {
            self.util_max = Some(self.util_max.map_or(u, |m| m.max(u)));
            self.util_sum += u64::from(u);
            self.util_n += 1;
            self.util_mean = Some(self.util_sum as f64 / f64::from(self.util_n));
        }
        if let Some(m) = g.mem_used {
            self.mem_used_max = Some(self.mem_used_max.map_or(m, |x| x.max(m)));
        }
        if let Some(c) = g.temp {
            self.temp_max = Some(self.temp_max.map_or(c, |x| x.max(c)));
        }
        if let Some(w) = g.power_w.filter(|w| w.is_finite()) {
            self.power_max_w = Some(self.power_max_w.map_or(w, |x| x.max(w)));
        }
        for reason in g.throttle.iter().flatten() {
            if !NOT_A_THROTTLE.contains(&reason.as_str()) {
                self.throttle.insert(reason.clone(), taken);
            }
        }
        let biggest = g
            .processes
            .iter()
            .filter(|p| p.vram_bytes.is_some())
            .max_by_key(|p| (p.vram_bytes, std::cmp::Reverse(p.pid)));
        if let Some(p) = biggest {
            let bytes = p.vram_bytes.unwrap_or(0);
            if self.top.as_ref().is_none_or(|t| bytes > t.vram_bytes) {
                self.top = Some(Top {
                    pid: p.pid,
                    name: p.name.clone(),
                    model: p.model_name().map(str::to_string),
                    vram_bytes: bytes,
                });
            }
        }
        let jobs = g
            .processes
            .iter()
            .filter(|p| non_resident_compute(p))
            .count();
        self.non_resident = self
            .non_resident
            .max(u32::try_from(jobs).unwrap_or(u32::MAX));
        if g.verdict.starts_with("busy") {
            self.busy = true;
            self.last_busy_at = Some(taken);
        }
    }
}

#[derive(Debug)]
struct Series {
    name: Option<String>,
    mem_total: Option<u64>,
    buckets: VecDeque<Bucket>,
}

/// The ring buffers of one host's GPUs, and the log of model events.
#[derive(Debug)]
pub struct History {
    host: String,
    /// When recording began (Unix seconds); a window longer than this is only partly covered.
    started: f64,
    gpus: BTreeMap<u32, Series>,
    events: EventLog,
}

/// A throttle reason seen in a window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThrottleSeen {
    pub reason: String,
    /// Unix time of the last sample in the window that carried it.
    pub last_at: f64,
}

/// What a window held, per GPU.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Summary {
    /// Any bucket in the window was busy: a sample's verdict started with `busy`. A resident model
    /// server that stays idle does not make it true.
    pub busy_in_window: bool,
    pub peak_mem_used: Option<u64>,
    pub peak_util: Option<u32>,
    /// Unix time of the last busy sample in the window.
    pub last_busy_at: Option<f64>,
    /// Highest temperature, C.
    #[serde(default)]
    pub peak_temp: Option<u32>,
    /// Highest power draw, W.
    #[serde(default)]
    pub peak_power_w: Option<f64>,
    /// Every throttle reason seen in the window (not the ones in `NOT_A_THROTTLE`), by name.
    #[serde(default)]
    pub throttle: Vec<ThrottleSeen>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuHistory {
    pub index: u32,
    pub name: Option<String>,
    pub mem_total: Option<u64>,
    pub summary: Summary,
    pub buckets: Vec<Bucket>,
}

/// The answer to `GET /v1/history`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct HistoryView {
    pub host: String,
    pub taken: f64,
    /// When the service began recording; it restarts empty.
    pub since: f64,
    /// The window asked for, in minutes.
    pub minutes: u32,
    /// How much of that window the history covers, in seconds.
    pub covered_s: f64,
    pub bucket_s: f64,
    /// `None` only for a remote that did not answer; its error is in `errors`.
    pub gpus: Option<Vec<GpuHistory>>,
    /// The model events inside the window, oldest first.
    #[serde(default)]
    pub events: Vec<Event>,
    #[serde(default)]
    pub errors: Vec<String>,
}

pub fn summarize(buckets: &[Bucket]) -> Summary {
    let mut throttle: BTreeMap<&str, f64> = BTreeMap::new();
    for (reason, &at) in buckets.iter().flat_map(|b| &b.throttle) {
        let last = throttle.entry(reason).or_insert(at);
        *last = last.max(at);
    }
    Summary {
        busy_in_window: buckets.iter().any(|b| b.busy),
        peak_mem_used: buckets.iter().filter_map(|b| b.mem_used_max).max(),
        peak_util: buckets.iter().filter_map(|b| b.util_max).max(),
        last_busy_at: buckets
            .iter()
            .filter_map(|b| b.last_busy_at)
            .max_by(f64::total_cmp),
        peak_temp: buckets.iter().filter_map(|b| b.temp_max).max(),
        peak_power_w: buckets
            .iter()
            .filter_map(|b| b.power_max_w)
            .max_by(f64::total_cmp),
        throttle: throttle
            .into_iter()
            .map(|(reason, last_at)| ThrottleSeen {
                reason: reason.to_string(),
                last_at,
            })
            .collect(),
    }
}

impl History {
    pub fn new(host: String, started: f64) -> Self {
        History {
            host,
            started,
            gpus: BTreeMap::new(),
            events: EventLog::new(started),
        }
    }

    /// The model-event log, for `GET /v1/events`.
    pub fn events(&self) -> &EventLog {
        &self.events
    }

    pub fn host(&self) -> &str {
        &self.host
    }

    /// True once a sample has been recorded.
    pub fn has_data(&self) -> bool {
        !self.gpus.is_empty()
    }

    /// Folds one snapshot into the 10 s buckets of each of its GPUs.
    pub fn record(&mut self, snap: &Snapshot) {
        self.events.observe(snap);
        let t = (snap.taken / BUCKET_S).floor() * BUCKET_S;
        for g in snap.gpus.iter().flatten() {
            let series = self.gpus.entry(g.index).or_insert_with(|| Series {
                name: None,
                mem_total: None,
                buckets: VecDeque::new(),
            });
            series.name = g.name.clone().or(series.name.take());
            series.mem_total = g.mem_total.or(series.mem_total);
            // A clock that stepped back folds into the newest bucket rather than reordering.
            if series.buckets.back().is_none_or(|b| t > b.t) {
                series.buckets.push_back(Bucket::new(t));
                while series.buckets.len() > MAX_BUCKETS {
                    series.buckets.pop_front();
                }
            }
            if let Some(b) = series.buckets.back_mut() {
                b.add(snap.taken, g);
            }
        }
    }

    /// The last `minutes` (at most 60) as of `now`.
    pub fn view(&self, now: f64, minutes: u32) -> HistoryView {
        let minutes = minutes.clamp(1, MAX_MINUTES);
        let cutoff = now - f64::from(minutes) * 60.0;
        let gpus = self
            .gpus
            .iter()
            .map(|(&index, s)| {
                let buckets: Vec<Bucket> = s
                    .buckets
                    .iter()
                    .filter(|b| b.t + BUCKET_S > cutoff)
                    .cloned()
                    .collect();
                GpuHistory {
                    index,
                    name: s.name.clone(),
                    mem_total: s.mem_total,
                    summary: summarize(&buckets),
                    buckets,
                }
            })
            .collect();
        HistoryView {
            host: self.host.clone(),
            taken: now,
            since: self.started,
            minutes,
            covered_s: (now - self.started.max(cutoff)).max(0.0),
            bucket_s: BUCKET_S,
            gpus: Some(gpus),
            events: self.events.since(cutoff),
            errors: Vec::new(),
        }
    }
}

/// `HH:MM:SS` UTC of a Unix time.
pub fn clock_utc(t: f64) -> String {
    let s = t.max(0.0) as u64 % 86_400;
    format!("{:02}:{:02}:{:02}", s / 3600, s % 3600 / 60, s % 60)
}

/// `YYYY-MM-DD HH:MM:SS` UTC of a Unix time (the civil date from the day count, proleptic
/// Gregorian), for a window longer than a day.
pub fn datetime_utc(t: f64) -> String {
    let secs = t.max(0.0) as u64;
    let days = (secs / 86_400) as i64;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02} {}", clock_utc(t))
}

pub fn duration(s: f64) -> String {
    let s = s.max(0.0).round() as u64;
    match s {
        0..=119 => format!("{s} s"),
        120..=7199 => format!("{} min {} s", s / 60, s % 60),
        _ => format!("{} h {} min", s / 3600, s % 3600 / 60),
    }
}

/// The text `gpumonitor history` prints.
pub fn report(views: &[HistoryView]) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    for v in views {
        let Some(gpus) = &v.gpus else {
            let why = v.errors.first().map_or("no answer", String::as_str);
            let _ = writeln!(out, "{}: unreachable: {why}", v.host);
            continue;
        };
        let _ = write!(
            out,
            "{}: last {} min, history covers {}",
            v.host,
            v.minutes,
            duration(v.covered_s)
        );
        if v.covered_s + BUCKET_S < f64::from(v.minutes) * 60.0 {
            let _ = write!(
                out,
                " (recording since {} UTC; it starts empty when the service restarts)",
                clock_utc(v.since)
            );
        }
        out.push('\n');
        for g in gpus {
            let s = &g.summary;
            let mem = match (s.peak_mem_used, g.mem_total) {
                (Some(u), Some(t)) => format!("{}/{}", gib(u), gib(t)),
                (Some(u), None) => gib(u),
                _ => "n/a".into(),
            };
            let last = match s.last_busy_at {
                Some(t) => format!(
                    "last busy {} ago ({} UTC)",
                    duration(v.taken - t),
                    clock_utc(t)
                ),
                None => "not busy in the window".into(),
            };
            let _ = writeln!(
                out,
                "GPU {} {}: busy in window: {}, peak memory {mem}, peak util {}, {last}",
                g.index,
                g.name.as_deref().unwrap_or("?"),
                if s.busy_in_window { "yes" } else { "no" },
                s.peak_util
                    .map_or_else(|| "n/a".into(), |u| format!("{u}%")),
            );
            let _ = writeln!(out, "  {}", heat_line(s, v.taken));
        }
        let _ = write!(
            out,
            "{}",
            crate::events::list(&v.events, "model events in the window")
        );
        for e in &v.errors {
            let _ = writeln!(out, "  error: {e}");
        }
    }
    out
}

/// Peak temperature, peak power and the throttle reasons seen with when.
fn heat_line(s: &Summary, now: f64) -> String {
    let temp = s
        .peak_temp
        .map_or_else(|| "n/a".into(), |c| format!("{c} C"));
    let power = s
        .peak_power_w
        .map_or_else(|| "n/a".into(), |w| format!("{w:.0} W"));
    let throttle = if s.throttle.is_empty() {
        "none".to_string()
    } else {
        s.throttle
            .iter()
            .map(|t| {
                format!(
                    "{} (last {} ago, {} UTC)",
                    t.reason,
                    duration(now - t.last_at),
                    clock_utc(t.last_at)
                )
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    format!("peak temp {temp}, peak power {power}, throttle: {throttle}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::classify::{activity_of, verdict};
    use crate::model::{Gpu, Llm, MIB, Model, Server};

    fn proc(pid: u32, name: &str, kind: &str, vram_mib: u64, model: Option<&str>) -> Process {
        Process {
            pid,
            name: name.into(),
            kind: kind.into(),
            vram_bytes: Some(vram_mib * MIB),
            models: model
                .map(|m| {
                    vec![Model {
                        name: m.into(),
                        kind: Some("LLM".into()),
                        ..Model::default()
                    }]
                })
                .unwrap_or_default(),
            ..Process::default()
        }
    }

    /// A resident model server with a probed runtime server and the readings given.
    fn server(pid: u32, vram_mib: u64, running: f64, rate: f64) -> Process {
        let mut p = proc(pid, "llama-server", "LLM", vram_mib, Some("Bonsai"));
        p.gpu_pct = Some(0.0);
        p.llm = Some(Llm {
            server: Some(Server {
                kind: "llama-server".into(),
                port: 8080,
                slots_busy: Some(0),
                requests_running: Some(running),
                requests_waiting: Some(0.0),
                gen_tokens_per_s: Some(rate),
                prompt_tokens_per_s: Some(0.0),
                ..Server::default()
            }),
            ..Llm::default()
        });
        p.activity = activity_of(&p);
        p
    }

    /// A sample whose verdict is the real one for its processes.
    fn live(taken: f64, util: u32, mem_mib: u64, mut procs: Vec<Process>) -> Snapshot {
        for p in &mut procs {
            p.activity = activity_of(p);
        }
        let v = verdict(&procs, Some(util), Some(mem_mib * MIB));
        snap(taken, util, mem_mib, &v, procs)
    }

    fn snap(taken: f64, util: u32, mem_mib: u64, verdict: &str, procs: Vec<Process>) -> Snapshot {
        Snapshot {
            host: "h".into(),
            taken,
            gpus: Some(vec![Gpu {
                index: 0,
                name: Some("RTX".into()),
                mem_total: Some(16_384 * MIB),
                mem_used: Some(mem_mib * MIB),
                util_gpu: Some(util),
                verdict: verdict.into(),
                processes: procs,
                ..Gpu::default()
            }]),
            ..Snapshot::default()
        }
    }

    fn history() -> History {
        History::new("h".into(), 1000.0)
    }

    #[test]
    fn samples_fold_into_ten_second_buckets() {
        let mut h = history();
        let bonsai = server(7, 8000, 0.0, 0.0);
        let job = proc(9, "python", "compute", 3000, None);
        let compositor = proc(3, "Xorg", "compositor", 200, None);
        // 1000..1010 is one bucket: three samples; 1010 starts the next.
        h.record(&snap(1001.0, 10, 8000, "busy: x", vec![bonsai.clone()]));
        h.record(&snap(
            1004.0,
            50,
            11_300,
            "busy: y",
            vec![bonsai.clone(), job.clone(), compositor.clone()],
        ));
        h.record(&snap(1009.0, 30, 9000, "free", vec![bonsai.clone()]));
        h.record(&snap(1010.5, 0, 8000, "free", vec![bonsai]));
        let v = h.view(1011.0, 60);
        let b = &v.gpus.as_ref().unwrap()[0].buckets;
        assert_eq!(b.len(), 2);
        assert_eq!(b[0].t, 1000.0);
        assert_eq!(b[0].samples, 3);
        assert_eq!(b[0].util_max, Some(50));
        assert_eq!(b[0].util_mean, Some(30.0));
        assert_eq!(b[0].mem_used_max, Some(11_300 * MIB));
        let top = b[0].top.as_ref().unwrap();
        assert_eq!((top.pid, top.vram_bytes), (7, 8000 * MIB));
        assert_eq!(top.model.as_deref(), Some("Bonsai"));
        // Only the job counts: Bonsai has a runtime server, the compositor is exempt.
        assert_eq!(b[0].non_resident, 1);
        assert!(b[0].busy);
        assert_eq!(b[0].last_busy_at, Some(1004.0));
        assert_eq!(b[1].t, 1010.0);
        assert!(!b[1].busy);
        assert_eq!(b[1].last_busy_at, None);
        assert_eq!(b[1].non_resident, 0);
    }

    #[test]
    fn an_idle_loaded_server_is_not_busy() {
        let mut h = history();
        // Two minutes of a loaded server doing nothing, sampled every second.
        for t in 1000..1120 {
            h.record(&live(
                f64::from(t),
                0,
                8200,
                vec![server(7, 8000, 0.0, 0.0)],
            ));
        }
        let v = h.view(1120.0, 5);
        let g = &v.gpus.as_ref().unwrap()[0];
        assert!(!g.summary.busy_in_window);
        assert_eq!(g.summary.last_busy_at, None);
        assert!(g.buckets.iter().all(|b| !b.busy && b.non_resident == 0));
        // Memory is still reported: the server holds it.
        assert_eq!(g.summary.peak_mem_used, Some(8200 * MIB));
        // One sample with a request running makes its bucket busy and nothing else.
        h.record(&live(1120.5, 5, 8200, vec![server(7, 8000, 1.0, 0.0)]));
        h.record(&live(1130.5, 0, 8200, vec![server(7, 8000, 0.0, 0.0)]));
        let v = h.view(1131.0, 5);
        let g = &v.gpus.as_ref().unwrap()[0];
        assert!(g.summary.busy_in_window);
        assert_eq!(g.summary.last_busy_at, Some(1120.5));
        let busy: Vec<f64> = g.buckets.iter().filter(|b| b.busy).map(|b| b.t).collect();
        assert_eq!(busy, vec![1120.0]);
        // A token rate alone also counts.
        h.record(&live(1140.5, 0, 8200, vec![server(7, 8000, 0.0, 25.0)]));
        let v = h.view(1141.0, 1);
        assert!(v.gpus.as_ref().unwrap()[0].summary.busy_in_window);
    }

    #[test]
    fn a_training_job_that_maps_a_model_is_a_job() {
        let mut h = history();
        let mut trainer = proc(9, "python3", "AI", 9000, Some("base-model"));
        trainer.models[0].path = Some("/models/base/model.safetensors".into());
        trainer.gpu_pct = Some(90.0);
        let resident = server(7, 8000, 0.0, 0.0);
        h.record(&live(1001.0, 90, 17_500, vec![resident, trainer]));
        let v = h.view(1002.0, 1);
        let b = &v.gpus.as_ref().unwrap()[0].buckets[0];
        assert_eq!(b.non_resident, 1);
        assert!(b.busy);
    }

    #[test]
    fn the_biggest_process_wins_across_samples() {
        let mut h = history();
        h.record(&snap(
            1001.0,
            1,
            1,
            "free",
            vec![proc(1, "a", "app", 100, None)],
        ));
        h.record(&snap(
            1002.0,
            1,
            1,
            "free",
            vec![proc(2, "b", "app", 900, None)],
        ));
        h.record(&snap(
            1003.0,
            1,
            1,
            "free",
            vec![proc(3, "c", "app", 300, None)],
        ));
        let v = h.view(1004.0, 1);
        let top = v.gpus.unwrap()[0].buckets[0].top.clone().unwrap();
        assert_eq!(top.pid, 2);
    }

    #[test]
    fn window_verdict_and_peaks() {
        let mut h = history();
        // Busy at 1005, then quiet until 4000.
        h.record(&snap(1005.0, 90, 12_000, "busy: z", vec![]));
        for t in (1015..4000).step_by(10) {
            h.record(&snap(t as f64, 1, 500, "free", vec![]));
        }
        // The last 5 minutes before 4000 hold no busy bucket.
        let quiet = h.view(4000.0, 5);
        let g = &quiet.gpus.as_ref().unwrap()[0];
        assert!(!g.summary.busy_in_window);
        assert_eq!(g.summary.last_busy_at, None);
        assert_eq!(g.summary.peak_util, Some(1));
        assert_eq!(g.summary.peak_mem_used, Some(500 * MIB));
        assert_eq!(quiet.covered_s, 300.0);
        // The whole hour reaches back to the busy bucket.
        let hour = h.view(4000.0, 60);
        let g = &hour.gpus.as_ref().unwrap()[0];
        assert!(g.summary.busy_in_window);
        assert_eq!(g.summary.last_busy_at, Some(1005.0));
        assert_eq!(g.summary.peak_util, Some(90));
        assert_eq!(g.summary.peak_mem_used, Some(12_000 * MIB));
        // History started at 1000, so 3000 s of the 3600 s window are covered.
        assert_eq!(hour.covered_s, 3000.0);
        // A window of 0 or more than 60 minutes is clamped.
        assert_eq!(h.view(4000.0, 0).minutes, 1);
        assert_eq!(h.view(4000.0, 500).minutes, 60);
    }

    #[test]
    fn the_ring_keeps_an_hour() {
        let mut h = history();
        for i in 0..400u32 {
            h.record(&snap(f64::from(i) * 10.0 + 5.0, 1, 1, "free", vec![]));
        }
        assert_eq!(h.gpus[&0].buckets.len(), MAX_BUCKETS);
        assert_eq!(h.gpus[&0].buckets.front().unwrap().t, 40.0 * 10.0);
        // A step back in time folds into the newest bucket.
        h.record(&snap(100.0, 1, 1, "busy: x", vec![]));
        assert_eq!(h.gpus[&0].buckets.len(), MAX_BUCKETS);
        assert!(h.gpus[&0].buckets.back().unwrap().busy);
    }

    #[test]
    fn view_survives_json_and_prints() {
        let mut h = history();
        h.record(&snap(1005.0, 90, 12_000, "busy: z", vec![]));
        let v = h.view(1065.0, 5);
        let json = serde_json::to_string(&v).unwrap();
        let back: HistoryView = serde_json::from_str(&json).unwrap();
        assert_eq!(back.gpus.as_ref().unwrap()[0].summary.peak_util, Some(90));
        let text = report(&[back]);
        assert!(text.contains("busy in window: yes"), "{text}");
        assert!(text.contains("peak util 90%"), "{text}");
        assert!(text.contains("last busy 60 s ago (00:16:45 UTC)"), "{text}");
        assert!(text.contains("recording since"), "{text}");
        let down = HistoryView {
            host: "far".into(),
            errors: vec!["timed out".into()],
            ..HistoryView::default()
        };
        assert_eq!(report(&[down]), "far: unreachable: timed out\n");
    }

    #[test]
    fn clock_and_durations() {
        assert_eq!(clock_utc(86_400.0 + 3661.0), "01:01:01");
        assert_eq!(duration(59.4), "59 s");
        assert_eq!(duration(125.0), "2 min 5 s");
        assert_eq!(duration(7500.0), "2 h 5 min");
    }

    #[test]
    fn dates_come_from_the_day_count() {
        assert_eq!(datetime_utc(0.0), "1970-01-01 00:00:00");
        assert_eq!(datetime_utc(951_782_400.0), "2000-02-29 00:00:00");
        assert_eq!(
            datetime_utc(1_709_164_800.0 + 86_399.0),
            "2024-02-29 23:59:59"
        );
        assert_eq!(
            datetime_utc(1_709_164_800.0 + 86_400.0),
            "2024-03-01 00:00:00"
        );
        assert_eq!(datetime_utc(1_794_182_400.0), "2026-11-09 00:00:00");
        // 2100 is not a leap year.
        assert_eq!(datetime_utc(4_107_542_400.0), "2100-03-01 00:00:00");
    }

    /// A sample with a temperature, a power draw and the throttle reasons NVML named.
    fn heated(
        taken: f64,
        temp: Option<u32>,
        power: Option<f64>,
        throttle: Option<&[&str]>,
    ) -> Snapshot {
        let mut s = snap(taken, 10, 100, "free", vec![]);
        let g = &mut s.gpus.as_mut().unwrap()[0];
        g.temp = temp;
        g.power_w = power;
        g.throttle = throttle.map(|t| t.iter().map(|r| r.to_string()).collect());
        s
    }

    #[test]
    fn temperature_power_and_throttle_fold_into_buckets() {
        let mut h = history();
        h.record(&heated(1001.0, Some(60), Some(40.5), Some(&["app-clocks"])));
        h.record(&heated(
            1004.0,
            Some(71),
            Some(62.25),
            Some(&["sw-power-cap", "app-clocks"]),
        ));
        h.record(&heated(1007.0, Some(65), None, Some(&[])));
        h.record(&heated(
            1008.0,
            Some(64),
            Some(50.0),
            Some(&["sw-power-cap"]),
        ));
        // The next bucket has no temperature and no throttle reading at all.
        h.record(&heated(1012.0, None, Some(30.0), None));
        let v = h.view(1013.0, 1);
        let b = &v.gpus.as_ref().unwrap()[0].buckets;
        assert_eq!(b[0].temp_max, Some(71));
        assert_eq!(b[0].power_max_w, Some(62.25));
        // The union of reasons, each with its last sample; app-clocks is a setting, not a throttle.
        assert_eq!(
            b[0].throttle.iter().collect::<Vec<_>>(),
            vec![(&"sw-power-cap".to_string(), &1008.0)]
        );
        assert_eq!((b[1].temp_max, b[1].power_max_w), (None, Some(30.0)));
        assert!(b[1].throttle.is_empty());
    }

    #[test]
    fn reasons_that_only_mean_not_loaded_are_left_out() {
        let mut h = history();
        h.record(&heated(
            1001.0,
            Some(40),
            Some(10.0),
            Some(&["gpu-idle", "app-clocks", "display-clocks", "sync-boost"]),
        ));
        let v = h.view(1002.0, 1);
        let g = &v.gpus.as_ref().unwrap()[0];
        assert!(g.buckets[0].throttle.is_empty());
        assert!(g.summary.throttle.is_empty());
        // The ones that mean the GPU was held back stay.
        for reason in [
            "sw-power-cap",
            "hw-slowdown",
            "sw-thermal",
            "hw-thermal",
            "power-brake",
        ] {
            assert!(!NOT_A_THROTTLE.contains(&reason), "{reason}");
        }
    }

    #[test]
    fn the_summary_names_peaks_and_reasons_with_their_last_time() {
        let mut h = history();
        h.record(&heated(
            1001.0,
            Some(60),
            Some(40.5),
            Some(&["sw-power-cap"]),
        ));
        h.record(&heated(1011.0, Some(80), Some(55.0), Some(&["hw-thermal"])));
        h.record(&heated(
            1021.0,
            Some(70),
            Some(61.0),
            Some(&["sw-power-cap"]),
        ));
        let v = h.view(1062.0, 5);
        let s = &v.gpus.as_ref().unwrap()[0].summary;
        assert_eq!(s.peak_temp, Some(80));
        assert_eq!(s.peak_power_w, Some(61.0));
        let seen: Vec<(&str, f64)> = s
            .throttle
            .iter()
            .map(|t| (t.reason.as_str(), t.last_at))
            .collect();
        assert_eq!(seen, vec![("hw-thermal", 1011.0), ("sw-power-cap", 1021.0)]);
        let text = report(&[v]);
        assert!(
            text.contains("peak temp 80 C, peak power 61 W, throttle: hw-thermal (last 51 s ago, 00:16:51 UTC), sw-power-cap (last 41 s ago, 00:17:01 UTC)"),
            "{text}"
        );
        // Nothing measured prints n/a and no throttle.
        let mut h = history();
        h.record(&heated(1001.0, None, None, None));
        let text = report(&[h.view(1002.0, 1)]);
        assert!(
            text.contains("peak temp n/a, peak power n/a, throttle: none"),
            "{text}"
        );
    }

    #[test]
    fn an_older_servers_history_still_reads() {
        // No temperature, power, throttle or events fields, as served before they existed.
        let old = r#"{"host":"h","taken":1.0,"since":0.0,"minutes":5,"covered_s":1.0,"bucket_s":10.0,
            "gpus":[{"index":0,"name":null,"mem_total":null,
            "summary":{"busy_in_window":false,"peak_mem_used":null,"peak_util":null,"last_busy_at":null},
            "buckets":[{"t":0.0,"samples":1,"util_max":null,"util_mean":null,"mem_used_max":null,
            "top":null,"non_resident":0,"busy":false,"last_busy_at":null}]}],"errors":[]}"#;
        let v: HistoryView = serde_json::from_str(old).unwrap();
        let g = &v.gpus.as_ref().unwrap()[0];
        assert_eq!(g.summary.peak_temp, None);
        assert!(g.summary.throttle.is_empty() && g.buckets[0].throttle.is_empty());
        assert!(v.events.is_empty());
    }
}
