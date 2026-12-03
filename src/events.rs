//! Model events: a process that holds a model or a runtime server appears, disappears or changes its
//! model. Serve mode keeps the last 24 hours, at most 1000 events, in memory only: a restart starts
//! it empty, and the first sample after the start records no start events for what is already
//! running (the series start time says where the record begins).

use std::collections::{BTreeMap, VecDeque};
use std::fmt::Write;

use serde::{Deserialize, Serialize};

use crate::history::{datetime_utc, duration};
use crate::model::{Process, Snapshot, gib};

/// The longest window a query may ask for.
pub const MAX_HOURS: u32 = 24;
const KEEP_S: f64 = MAX_HOURS as f64 * 3600.0;
const MAX_EVENTS: usize = 1000;
/// A holder missing from this many samples in a row has stopped; one missing sample is a failed
/// NVML process read, which returns no processes at all, not a stop.
const MISSING_SAMPLES: u32 = 2;
/// Two start times further apart than this belong to different processes with the same pid.
const START_TOLERANCE_S: f64 = 1.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EventKind {
    #[serde(rename = "start")]
    Start,
    #[serde(rename = "stop")]
    Stop,
    #[serde(rename = "model-change")]
    ModelChange,
}

impl EventKind {
    /// The order events at the same instant read in.
    fn order(self) -> u8 {
        match self {
            EventKind::Stop => 0,
            EventKind::ModelChange => 1,
            EventKind::Start => 2,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            EventKind::Start => "start",
            EventKind::Stop => "stop",
            EventKind::ModelChange => "model-change",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Event {
    /// Unix seconds of the sample that saw it; a stop carries the first sample the process was
    /// missing from.
    pub t: f64,
    pub gpu: u32,
    pub pid: u32,
    pub name: String,
    pub user: Option<String>,
    /// The model it holds after the event (for a stop, the one it held).
    pub model: Option<String>,
    /// Its VRAM at the event. A start is seen as the process appears, while it is still loading; a
    /// stop carries the most it held while tracked.
    pub vram_bytes: Option<u64>,
    pub kind: EventKind,
    /// For a model change, the model it held before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_model: Option<String>,
}

/// What an event needs to remember about a process between samples.
#[derive(Debug, Clone, PartialEq)]
struct Holder {
    name: String,
    user: Option<String>,
    model: Option<String>,
    vram: Option<u64>,
    started_at: Option<f64>,
}

#[derive(Debug)]
struct Tracked {
    holder: Holder,
    /// The most VRAM it held while tracked: a stopping process gives its memory back before it
    /// leaves the list, so the last reading says little about what it held.
    peak_vram: Option<u64>,
    /// Time of the first of the consecutive samples the process was missing from.
    missing_since: Option<f64>,
    missing: u32,
}

impl Tracked {
    fn new(holder: Holder) -> Self {
        Tracked {
            peak_vram: holder.vram,
            holder,
            missing_since: None,
            missing: 0,
        }
    }

    /// The process is in the sample again as `now`.
    fn seen(&mut self, now: Holder) {
        self.missing = 0;
        self.missing_since = None;
        self.peak_vram = self.peak_vram.max(now.vram);
        self.holder = now;
    }

    fn stop(&self, t: f64, gpu: u32, pid: u32) -> Event {
        let mut e = self.holder.event(t, gpu, pid, EventKind::Stop);
        e.vram_bytes = self.peak_vram;
        e
    }
}

impl Holder {
    /// `None` for a process that holds neither a runtime server nor a model (an adapter or a vision
    /// projector alone is not a model).
    fn of(p: &Process) -> Option<Holder> {
        let serves = p.llm.as_ref().is_some_and(|l| l.server.is_some());
        let model = p.model_name().map(str::to_string);
        (serves || model.is_some()).then(|| Holder {
            name: p.name.clone(),
            user: p.user.clone(),
            model,
            vram: p.vram_bytes,
            started_at: p.started_at,
        })
    }

    fn same_process(&self, other: &Holder) -> bool {
        match (self.started_at, other.started_at) {
            (Some(a), Some(b)) => (a - b).abs() <= START_TOLERANCE_S,
            _ => true,
        }
    }

    fn event(&self, t: f64, gpu: u32, pid: u32, kind: EventKind) -> Event {
        Event {
            t,
            gpu,
            pid,
            name: self.name.clone(),
            user: self.user.clone(),
            model: self.model.clone(),
            vram_bytes: self.vram,
            kind,
            previous_model: None,
        }
    }
}

/// The 24 hours of model events of one host.
#[derive(Debug)]
pub struct EventLog {
    events: VecDeque<Event>,
    /// Holders per GPU as of the last sample. A GPU is here once its first sample is in; that
    /// sample is the baseline and records nothing.
    holders: BTreeMap<u32, BTreeMap<u32, Tracked>>,
    /// The log is complete from here: its start, or later when the cap dropped an event.
    complete_from: f64,
}

/// The answer to `GET /v1/events`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EventsView {
    pub host: String,
    pub taken: f64,
    /// When the record is complete from: the service's start, since it restarts empty.
    pub since: f64,
    /// The window asked for, in hours.
    pub hours: u32,
    /// How much of that window the record covers, in seconds.
    pub covered_s: f64,
    /// `None` only for a remote that did not answer; its error is in `errors`.
    pub events: Option<Vec<Event>>,
    #[serde(default)]
    pub errors: Vec<String>,
}

impl EventLog {
    pub fn new(started: f64) -> Self {
        EventLog {
            events: VecDeque::new(),
            holders: BTreeMap::new(),
            complete_from: started,
        }
    }

    fn push(&mut self, e: Event) {
        self.events.push_back(e);
        while self.events.len() > MAX_EVENTS {
            if let Some(dropped) = self.events.pop_front() {
                self.complete_from = self.complete_from.max(dropped.t);
            }
        }
    }

    /// Compares a sample's holders with the previous sample's, per GPU.
    pub fn observe(&mut self, snap: &Snapshot) {
        let t = snap.taken;
        for g in snap.gpus.iter().flatten() {
            let current: BTreeMap<u32, Holder> = g
                .processes
                .iter()
                .filter_map(|p| Holder::of(p).map(|h| (p.pid, h)))
                .collect();
            let Some(mut tracked) = self.holders.remove(&g.index) else {
                let baseline = current
                    .into_iter()
                    .map(|(pid, holder)| (pid, Tracked::new(holder)))
                    .collect();
                self.holders.insert(g.index, baseline);
                continue;
            };
            let present: Vec<u32> = current.keys().copied().collect();
            let mut found = Vec::new();
            for (pid, now) in current {
                match tracked.get_mut(&pid) {
                    Some(old) if old.holder.same_process(&now) => {
                        if old.holder.model != now.model {
                            let mut e = now.event(t, g.index, pid, EventKind::ModelChange);
                            e.previous_model = old.holder.model.clone();
                            found.push(e);
                        }
                        old.seen(now);
                    }
                    other => {
                        // A pid that came back as another process stopped and started.
                        if let Some(old) = other {
                            found.push(old.stop(t, g.index, pid));
                        }
                        found.push(now.event(t, g.index, pid, EventKind::Start));
                        tracked.insert(pid, Tracked::new(now));
                    }
                }
            }
            let gone: Vec<u32> = tracked
                .keys()
                .copied()
                .filter(|pid| !present.contains(pid))
                .collect();
            for pid in gone {
                let Some(old) = tracked.get_mut(&pid) else {
                    continue;
                };
                old.missing += 1;
                let since = *old.missing_since.get_or_insert(t);
                if old.missing >= MISSING_SAMPLES {
                    found.push(old.stop(since, g.index, pid));
                    tracked.remove(&pid);
                }
            }
            self.holders.insert(g.index, tracked);
            for e in found {
                self.push(e);
            }
        }
        let cutoff = t - KEEP_S;
        while self.events.front().is_some_and(|e| e.t < cutoff) {
            self.events.pop_front();
        }
    }

    /// The events at or after `cutoff`, oldest first.
    pub fn since(&self, cutoff: f64) -> Vec<Event> {
        let mut out: Vec<Event> = self
            .events
            .iter()
            .filter(|e| e.t >= cutoff)
            .cloned()
            .collect();
        // Oldest first; at the same instant a stop reads before the start that replaced it.
        out.sort_by(|a, b| {
            a.t.total_cmp(&b.t)
                .then(a.kind.order().cmp(&b.kind.order()))
        });
        out
    }

    /// The last `hours` (1 to 24) as of `now`.
    pub fn view(&self, host: &str, now: f64, hours: u32) -> EventsView {
        let hours = hours.clamp(1, MAX_HOURS);
        let cutoff = now - f64::from(hours) * 3600.0;
        EventsView {
            host: host.to_string(),
            taken: now,
            since: self.complete_from,
            hours,
            covered_s: (now - self.complete_from.max(cutoff)).max(0.0),
            events: Some(self.since(cutoff)),
            errors: Vec::new(),
        }
    }
}

fn line(e: &Event) -> String {
    let user = e
        .user
        .as_deref()
        .map_or_else(String::new, |u| format!(" ({u})"));
    let model = match (&e.kind, &e.previous_model, &e.model) {
        (EventKind::ModelChange, prev, now) => format!(
            "model {} -> {}",
            prev.as_deref().unwrap_or("none"),
            now.as_deref().unwrap_or("none")
        ),
        (_, _, Some(m)) => format!("model {m}"),
        (_, _, None) => "no model identified".to_string(),
    };
    let vram = e
        .vram_bytes
        .map_or_else(String::new, |v| format!(", {}", gib(v)));
    format!(
        "{} UTC GPU {} {} {} pid {}{user}, {model}{vram}",
        datetime_utc(e.t),
        e.gpu,
        e.kind.as_str(),
        e.name,
        e.pid
    )
}

/// The events under a heading, indented under a host: `none` when there are none.
pub fn list(events: &[Event], heading: &str) -> String {
    let mut out = String::new();
    if events.is_empty() {
        let _ = writeln!(out, "  {heading}: none");
        return out;
    }
    let _ = writeln!(out, "  {heading}:");
    for e in events {
        let _ = writeln!(out, "    {}", line(e));
    }
    out
}

/// The text `gpumonitor events` prints.
pub fn report(views: &[EventsView]) -> String {
    let mut out = String::new();
    for v in views {
        let Some(events) = &v.events else {
            let why = v.errors.first().map_or("no answer", String::as_str);
            let _ = writeln!(out, "{}: unreachable: {why}", v.host);
            continue;
        };
        let _ = write!(
            out,
            "{}: last {} h, the record covers {}",
            v.host,
            v.hours,
            duration(v.covered_s)
        );
        if v.covered_s + 1.0 < f64::from(v.hours) * 3600.0 {
            let _ = write!(
                out,
                " (recording since {} UTC; it starts empty when the service restarts)",
                datetime_utc(v.since)
            );
        }
        out.push('\n');
        out.push_str(&list(events, "model events"));
        for e in &v.errors {
            let _ = writeln!(out, "  error: {e}");
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Gpu, Llm, MIB, Model, Server};

    fn holder(pid: u32, name: &str, model: Option<&str>, mib: u64) -> Process {
        Process {
            pid,
            name: name.into(),
            kind: "LLM".into(),
            user: Some("svc-llm".into()),
            vram_bytes: Some(mib * MIB),
            started_at: Some(500.0 + f64::from(pid)),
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

    fn served(mut p: Process) -> Process {
        p.llm = Some(Llm {
            server: Some(Server::default()),
            ..Llm::default()
        });
        p
    }

    fn sample(taken: f64, gpu: u32, procs: Vec<Process>) -> Snapshot {
        Snapshot {
            host: "h".into(),
            taken,
            gpus: Some(vec![Gpu {
                index: gpu,
                processes: procs,
                ..Gpu::default()
            }]),
            ..Snapshot::default()
        }
    }

    fn kinds(log: &EventLog) -> Vec<(f64, EventKind, u32)> {
        log.since(0.0)
            .iter()
            .map(|e| (e.t, e.kind, e.pid))
            .collect()
    }

    #[test]
    fn nothing_is_recorded_at_the_series_start_or_on_a_steady_state() {
        let mut log = EventLog::new(1000.0);
        let bonsai = || holder(7, "llama-server", Some("Bonsai"), 8000);
        // Bonsai is already running when the service starts: the first sample is the baseline.
        log.observe(&sample(1001.0, 0, vec![bonsai()]));
        for t in 1002..1030 {
            log.observe(&sample(f64::from(t), 0, vec![bonsai()]));
        }
        assert!(log.since(0.0).is_empty());
        assert_eq!(log.view("h", 1031.0, 1).since, 1000.0);
        // Memory moving or a rename of nothing is not an event either.
        log.observe(&sample(
            1031.0,
            0,
            vec![holder(7, "llama-server", Some("Bonsai"), 8100)],
        ));
        assert!(log.since(0.0).is_empty());
    }

    #[test]
    fn a_process_that_holds_a_model_starts_and_stops() {
        let mut log = EventLog::new(1000.0);
        log.observe(&sample(1001.0, 0, vec![]));
        let bonsai = || holder(7, "llama-server", Some("Bonsai"), 8000);
        log.observe(&sample(1002.0, 0, vec![bonsai()]));
        log.observe(&sample(1003.0, 0, vec![bonsai()]));
        // Missing from one sample is a failed read, not a stop.
        log.observe(&sample(1004.0, 0, vec![]));
        log.observe(&sample(1005.0, 0, vec![bonsai()]));
        assert_eq!(kinds(&log), vec![(1002.0, EventKind::Start, 7)]);
        // Missing from two samples in a row is a stop, stamped with the first of them.
        log.observe(&sample(1006.0, 0, vec![]));
        log.observe(&sample(1007.0, 0, vec![]));
        log.observe(&sample(1008.0, 0, vec![]));
        assert_eq!(
            kinds(&log),
            vec![(1002.0, EventKind::Start, 7), (1006.0, EventKind::Stop, 7)]
        );
        let events = log.since(0.0);
        let start = &events[0];
        assert_eq!(start.gpu, 0);
        assert_eq!(start.name, "llama-server");
        assert_eq!(start.user.as_deref(), Some("svc-llm"));
        assert_eq!(start.model.as_deref(), Some("Bonsai"));
        assert_eq!(start.vram_bytes, Some(8000 * MIB));
        // The stop reports what the process held when it was last seen.
        assert_eq!(events[1].model.as_deref(), Some("Bonsai"));
        assert_eq!(events[1].vram_bytes, Some(8000 * MIB));
    }

    #[test]
    fn a_runtime_server_counts_without_a_model_and_a_plain_process_does_not() {
        let mut log = EventLog::new(1000.0);
        log.observe(&sample(1001.0, 0, vec![]));
        let vllm = served(holder(9, "VLLM::EngineCore", None, 5000));
        let compositor = Process {
            pid: 3,
            name: "Xorg".into(),
            kind: "compositor".into(),
            ..Process::default()
        };
        log.observe(&sample(1002.0, 0, vec![vllm, compositor]));
        let events = log.since(0.0);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].pid, 9);
        assert_eq!(events[0].model, None);
        // An adapter or a projector alone is not a model.
        let mut p = holder(11, "python", Some("lora"), 100);
        p.models[0].kind = Some("LoRA adapter".into());
        log.observe(&sample(1003.0, 0, vec![p]));
        assert_eq!(log.since(0.0).len(), 1);
    }

    #[test]
    fn a_changed_model_is_an_event_and_the_same_one_is_not() {
        let mut log = EventLog::new(1000.0);
        log.observe(&sample(
            1001.0,
            0,
            vec![holder(7, "llama-server", Some("A"), 8000)],
        ));
        log.observe(&sample(
            1002.0,
            0,
            vec![holder(7, "llama-server", Some("A"), 8000)],
        ));
        assert!(log.since(0.0).is_empty());
        log.observe(&sample(
            1003.0,
            0,
            vec![holder(7, "llama-server", Some("B"), 9000)],
        ));
        log.observe(&sample(
            1004.0,
            0,
            vec![holder(7, "llama-server", Some("B"), 9000)],
        ));
        let events = log.since(0.0);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].kind, EventKind::ModelChange);
        assert_eq!(events[0].model.as_deref(), Some("B"));
        assert_eq!(events[0].previous_model.as_deref(), Some("A"));
        assert_eq!(events[0].vram_bytes, Some(9000 * MIB));
        // A server that had no model identified and gets one is a change from none.
        let mut log = EventLog::new(1000.0);
        log.observe(&sample(1001.0, 0, vec![served(holder(9, "s", None, 1))]));
        log.observe(&sample(
            1002.0,
            0,
            vec![served(holder(9, "s", Some("M"), 1))],
        ));
        let e = &log.since(0.0)[0];
        assert_eq!(
            (e.kind, e.previous_model.as_deref(), e.model.as_deref()),
            (EventKind::ModelChange, None, Some("M"))
        );
    }

    #[test]
    fn a_reused_pid_is_a_stop_and_a_start() {
        let mut log = EventLog::new(1000.0);
        log.observe(&sample(
            1001.0,
            0,
            vec![holder(7, "llama-server", Some("A"), 8000)],
        ));
        let mut again = holder(7, "llama-server", Some("A"), 8000);
        again.started_at = Some(900.0);
        log.observe(&sample(1002.0, 0, vec![again]));
        assert_eq!(
            kinds(&log),
            vec![(1002.0, EventKind::Stop, 7), (1002.0, EventKind::Start, 7)]
        );
    }

    #[test]
    fn a_stop_reports_the_most_held_and_reads_before_the_start_that_replaced_it() {
        let mut log = EventLog::new(1000.0);
        let server = |pid, mib| holder(pid, "llama-server", Some("A"), mib);
        log.observe(&sample(1001.0, 0, vec![server(7, 8000)]));
        log.observe(&sample(1002.0, 0, vec![server(7, 9000)]));
        // The old server gives its memory back while it shuts down, then leaves the list as the
        // new one appears; it is confirmed gone a sample later.
        log.observe(&sample(1003.0, 0, vec![server(7, 100)]));
        log.observe(&sample(1004.0, 0, vec![server(8, 90)]));
        log.observe(&sample(1005.0, 0, vec![server(8, 8000)]));
        assert_eq!(
            kinds(&log),
            vec![(1004.0, EventKind::Stop, 7), (1004.0, EventKind::Start, 8)]
        );
        let events = log.since(0.0);
        assert_eq!(events[0].vram_bytes, Some(9000 * MIB));
        // A start is the process as it first appears, still loading.
        assert_eq!(events[1].vram_bytes, Some(90 * MIB));
    }

    #[test]
    fn gpus_are_tracked_on_their_own() {
        let mut log = EventLog::new(1000.0);
        let both = |t: f64, on0: Vec<Process>, on1: Vec<Process>| Snapshot {
            host: "h".into(),
            taken: t,
            gpus: Some(vec![
                Gpu {
                    index: 0,
                    processes: on0,
                    ..Gpu::default()
                },
                Gpu {
                    index: 1,
                    processes: on1,
                    ..Gpu::default()
                },
            ]),
            ..Snapshot::default()
        };
        log.observe(&both(1001.0, vec![], vec![]));
        log.observe(&both(1002.0, vec![holder(7, "a", Some("A"), 1)], vec![]));
        log.observe(&both(
            1003.0,
            vec![holder(7, "a", Some("A"), 1)],
            vec![holder(8, "b", Some("B"), 1)],
        ));
        let events = log.since(0.0);
        assert_eq!(
            events.iter().map(|e| (e.gpu, e.pid)).collect::<Vec<_>>(),
            vec![(0, 7), (1, 8)]
        );
        // A GPU that first shows up later is a baseline too, not a start.
        log.observe(&Snapshot {
            host: "h".into(),
            taken: 1004.0,
            gpus: Some(vec![Gpu {
                index: 2,
                processes: vec![holder(9, "c", Some("C"), 1)],
                ..Gpu::default()
            }]),
            ..Snapshot::default()
        });
        assert_eq!(log.since(0.0).len(), 2);
        // A sample that lacks a GPU leaves its record alone.
        log.observe(&Snapshot {
            host: "h".into(),
            taken: 1005.0,
            gpus: None,
            ..Snapshot::default()
        });
        log.observe(&both(
            1006.0,
            vec![holder(7, "a", Some("A"), 1)],
            vec![holder(8, "b", Some("B"), 1)],
        ));
        assert_eq!(log.since(0.0).len(), 2);
    }

    #[test]
    fn the_log_keeps_24_hours_and_1000_events() {
        let mut log = EventLog::new(0.0);
        log.observe(&sample(1.0, 0, vec![]));
        log.observe(&sample(2.0, 0, vec![holder(7, "a", Some("A"), 1)]));
        assert_eq!(log.since(0.0).len(), 1);
        // 25 hours later the first event has aged out.
        log.observe(&sample(
            2.0 + 25.0 * 3600.0,
            0,
            vec![holder(7, "a", Some("A"), 1)],
        ));
        assert!(log.since(0.0).is_empty());

        let mut log = EventLog::new(0.0);
        log.observe(&sample(1.0, 0, vec![]));
        for i in 0..1200u32 {
            let t = 10.0 + f64::from(i) * 2.0;
            log.observe(&sample(t, 0, vec![holder(100 + i, "a", Some("A"), 1)]));
            log.observe(&sample(t + 1.0, 0, vec![]));
        }
        let events = log.since(0.0);
        assert_eq!(events.len(), MAX_EVENTS);
        // The newest events are the ones kept, and the record says it is only complete from the
        // oldest dropped one.
        let view = log.view("h", 5000.0, 24);
        assert!(view.since > 10.0, "{}", view.since);
        assert_eq!(view.events.as_ref().unwrap().len(), MAX_EVENTS);
    }

    #[test]
    fn views_clamp_the_window_and_report_coverage() {
        let mut log = EventLog::new(10_000.0);
        log.observe(&sample(10_001.0, 0, vec![]));
        log.observe(&sample(
            10_002.0,
            0,
            vec![holder(7, "llama-server", Some("Bonsai"), 8000)],
        ));
        let now = 10_000.0 + 7200.0;
        let v = log.view("h", now, 1);
        assert_eq!(v.hours, 1);
        assert_eq!(v.covered_s, 3600.0);
        assert!(v.events.as_ref().unwrap().is_empty());
        let v = log.view("h", now, 99);
        assert_eq!(v.hours, 24);
        assert_eq!(v.covered_s, 7200.0);
        assert_eq!(v.since, 10_000.0);
        assert_eq!(v.events.as_ref().unwrap().len(), 1);
        assert_eq!(log.view("h", now, 0).hours, 1);
    }

    #[test]
    fn events_print_and_survive_json() {
        let mut log = EventLog::new(1_794_000_000.0);
        log.observe(&sample(1_794_000_001.0, 0, vec![]));
        log.observe(&sample(
            1_794_000_002.0,
            0,
            vec![holder(7, "llama-server", Some("Bonsai"), 8192)],
        ));
        log.observe(&sample(
            1_794_000_003.0,
            0,
            vec![holder(7, "llama-server", Some("Other"), 8192)],
        ));
        let view = log.view("gpu-host", 1_794_000_100.0, 24);
        let json = serde_json::to_string(&view).unwrap();
        let back: EventsView = serde_json::from_str(&json).unwrap();
        assert_eq!(back, view);
        // `previous_model` is left out when there is none.
        assert!(
            json.contains("\"kind\":\"start\"") && json.contains("\"kind\":\"model-change\""),
            "{json}"
        );
        assert_eq!(json.matches("previous_model").count(), 1, "{json}");
        let text = report(&[back]);
        assert!(text.contains("gpu-host: last 24 h"), "{text}");
        assert!(
            text.contains("recording since 2026-11-06 21:20:00 UTC"),
            "{text}"
        );
        assert!(text.contains("2026-11-06 21:20:02 UTC GPU 0 start llama-server pid 7 (svc-llm), model Bonsai, 8.00 GiB"), "{text}");
        assert!(
            text.contains("GPU 0 model-change llama-server pid 7 (svc-llm), model Bonsai -> Other"),
            "{text}"
        );
        let down = EventsView {
            host: "far".into(),
            errors: vec!["timed out".into()],
            ..EventsView::default()
        };
        assert_eq!(report(&[down]), "far: unreachable: timed out\n");
        let empty = EventsView {
            host: "h".into(),
            hours: 1,
            covered_s: 3600.0,
            events: Some(Vec::new()),
            ..EventsView::default()
        };
        assert!(report(&[empty]).contains("model events: none"));
    }
}
