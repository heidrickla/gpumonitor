//! Read-only HTTP: `GET /v1/snapshot` (the latest 1 s sample), `GET /v1/history?minutes=N` (the last
//! hour in 10 s buckets, in memory), `GET /v1/events?hours=N` (model events of the last 24 hours, in
//! memory), `GET /v1/driver` (the loaded NVIDIA module and the held NVIDIA packages, `driver`),
//! `GET /metrics` (the latest sample in the Prometheus text format), `GET /health`, and the
//! web page at `/` that draws the first three (`web`). No other routes, no writes, no credentials.

use std::sync::{Arc, Mutex, RwLock};
use std::thread;
use std::time::{Duration, Instant};

use tiny_http::{Header, Method, Response, Server};

use crate::collector::{Collector, Options, now_unix};
use crate::driver::DriverCache;
use crate::events::MAX_HOURS;
use crate::history::{History, MAX_MINUTES};
use crate::metrics;
use crate::model::{SampleSource, Snapshot};
use crate::web;

const STALE_AFTER: Duration = Duration::from_secs(10);
const WORKERS: usize = 4;
const JSON: &str = "application/json";
const TEXT: &str = "text/plain; charset=utf-8";

#[derive(Default)]
struct Latest {
    json: Option<Arc<String>>,
    snap: Option<Arc<Snapshot>>,
    taken: Option<Instant>,
}

/// What a request gets back.
#[derive(Debug, PartialEq)]
struct Reply {
    code: u16,
    content_type: &'static str,
    body: String,
}

fn json_reply(code: u16, body: String) -> Reply {
    Reply {
        code,
        content_type: JSON,
        body,
    }
}

fn json_error(code: u16, message: &str) -> Reply {
    json_reply(code, serde_json::json!({ "error": message }).to_string())
}

/// A window from a query string (`minutes=` or `hours=`): absent means the longest, more than the
/// longest is the longest, and anything that is not a whole number of at least 1 is refused.
fn window_param(query: &str, key: &str, max: u32) -> Result<u32, String> {
    let mut value = max;
    for pair in query.split('&') {
        if let Some(v) = pair
            .strip_prefix(key)
            .and_then(|rest| rest.strip_prefix('='))
        {
            value = match v.parse::<u64>() {
                Ok(n) if n >= 1 => u32::try_from(n.min(u64::from(max))).unwrap_or(max),
                _ => return Err(format!("{key} must be a whole number from 1 to {max}")),
            };
        }
    }
    Ok(value)
}

/// A history-backed answer, serialised, or 503 before the first sample.
fn from_history<T: serde::Serialize>(
    history: &Mutex<History>,
    view: impl FnOnce(&History) -> T,
) -> Reply {
    let guard = history.lock().unwrap_or_else(|e| e.into_inner());
    if !guard.has_data() {
        return json_error(503, "no sample yet");
    }
    match serde_json::to_string(&view(&guard)) {
        Ok(body) => json_reply(200, body),
        Err(e) => json_error(500, &e.to_string()),
    }
}

fn metrics_reply(latest: &RwLock<Latest>) -> Reply {
    let text = |code, body: &str| Reply {
        code,
        content_type: TEXT,
        body: format!("{body}\n"),
    };
    let guard = latest.read().unwrap_or_else(|e| e.into_inner());
    match (&guard.snap, guard.taken) {
        (Some(snap), Some(at)) if at.elapsed() < STALE_AFTER => Reply {
            code: 200,
            content_type: metrics::CONTENT_TYPE,
            body: metrics::render(snap),
        },
        (Some(_), _) => text(503, "the sample is stale"),
        _ => text(503, "no sample yet"),
    }
}

/// The response for a request.
fn route(
    method: &Method,
    url: &str,
    latest: &RwLock<Latest>,
    history: &Mutex<History>,
    driver: &DriverCache,
) -> Reply {
    if *method != Method::Get {
        return json_error(405, "only GET");
    }
    let (path, query) = url.split_once('?').unwrap_or((url, ""));
    match path {
        "/v1/snapshot" => {
            let guard = latest.read().unwrap_or_else(|e| e.into_inner());
            match &guard.json {
                Some(j) => json_reply(200, j.as_str().to_owned()),
                None => json_error(503, "no sample yet"),
            }
        }
        "/v1/history" => match window_param(query, "minutes", MAX_MINUTES) {
            Ok(minutes) => from_history(history, |h| h.view(now_unix(), minutes)),
            Err(e) => json_error(400, &e),
        },
        "/v1/events" => match window_param(query, "hours", MAX_HOURS) {
            Ok(hours) => from_history(history, |h| h.events().view(h.host(), now_unix(), hours)),
            Err(e) => json_error(400, &e),
        },
        "/v1/driver" => match driver.json(Instant::now()) {
            Ok(body) => json_reply(200, body),
            Err(e) => json_error(503, &e),
        },
        "/metrics" => metrics_reply(latest),
        "/health" => {
            let guard = latest.read().unwrap_or_else(|e| e.into_inner());
            let age = guard.taken.map(|t| t.elapsed().as_secs_f64());
            let ok = age.is_some_and(|a| a < STALE_AFTER.as_secs_f64());
            let body = serde_json::json!({ "ok": ok, "sample_age_s": age }).to_string();
            json_reply(if ok { 200 } else { 503 }, body)
        }
        _ => match web::file(path) {
            Some((content_type, body)) => Reply {
                code: 200,
                content_type,
                body: body.to_owned(),
            },
            None => json_error(404, "not found"),
        },
    }
}

/// The HTTP response for a reply. Every answer carries the page's content security policy, so the
/// page and anything a browser opens from this port stay on this origin.
fn response(reply: Reply) -> Response<std::io::Cursor<Vec<u8>>> {
    let mut resp = Response::from_string(reply.body).with_status_code(reply.code);
    for (name, value) in [
        ("Content-Type", reply.content_type),
        ("Content-Security-Policy", web::CONTENT_SECURITY_POLICY),
        ("X-Content-Type-Options", "nosniff"),
    ] {
        if let Ok(h) = Header::from_bytes(name, value) {
            resp = resp.with_header(h);
        }
    }
    resp
}

pub fn run(listen: &str, probe: bool) -> Result<(), String> {
    let server = Arc::new(Server::http(listen).map_err(|e| format!("listen {listen}: {e}"))?);
    let latest = Arc::new(RwLock::new(Latest::default()));
    let history = Arc::new(Mutex::new(History::new(
        crate::procinfo::hostname(),
        now_unix(),
    )));

    let driver = Arc::new(DriverCache::system());

    let sampler_latest = Arc::clone(&latest);
    let sampler_history = Arc::clone(&history);
    thread::Builder::new()
        .name("sampler".into())
        .spawn(move || {
            let mut collector = Collector::new(Options::continuous(probe));
            collector.warm_up();
            loop {
                let started = Instant::now();
                let mut snap = collector.sample();
                snap.source = SampleSource::Serve;
                sampler_history
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .record(&snap);
                match serde_json::to_string(&snap) {
                    Ok(json) => {
                        let mut l = sampler_latest.write().unwrap_or_else(|e| e.into_inner());
                        l.json = Some(Arc::new(json));
                        l.snap = Some(Arc::new(snap));
                        l.taken = Some(Instant::now());
                    }
                    Err(e) => eprintln!("gpumonitor: snapshot not serialised: {e}"),
                }
                thread::sleep(Duration::from_secs(1).saturating_sub(started.elapsed()));
            }
        })
        .map_err(|e| e.to_string())?;

    eprintln!(
        "gpumonitor: serving GET / (web page), /v1/snapshot, /v1/history, /v1/events, /v1/driver, /metrics and /health on {listen}"
    );
    let mut workers = Vec::new();
    for i in 0..WORKERS {
        let server = Arc::clone(&server);
        let latest = Arc::clone(&latest);
        let history = Arc::clone(&history);
        let driver = Arc::clone(&driver);
        workers.push(
            thread::Builder::new()
                .name(format!("http-{i}"))
                .spawn(move || {
                    for req in server.incoming_requests() {
                        let reply = route(req.method(), req.url(), &latest, &history, &driver);
                        let _ = req.respond(response(reply));
                    }
                })
                .map_err(|e| e.to_string())?,
        );
    }
    for w in workers {
        let _ = w.join();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Gpu, Llm, Process, Server as ModelServer};

    fn history_with_a_sample() -> Mutex<History> {
        let mut h = History::new("h".into(), now_unix() - 120.0);
        h.record(&Snapshot {
            host: "h".into(),
            taken: now_unix() - 30.0,
            gpus: Some(vec![Gpu {
                index: 0,
                util_gpu: Some(40),
                temp: Some(70),
                power_w: Some(55.0),
                throttle: Some(vec!["sw-power-cap".into()]),
                verdict: "busy: x".into(),
                ..Gpu::default()
            }]),
            ..Snapshot::default()
        });
        Mutex::new(h)
    }

    /// A driver cache whose reading fails: the routes that do not use it never reach it.
    fn no_driver() -> DriverCache {
        DriverCache::new(Box::new(|| Err("not read".into())))
    }

    fn get(url: &str, l: &RwLock<Latest>, h: &Mutex<History>) -> Reply {
        route(&Method::Get, url, l, h, &no_driver())
    }

    #[test]
    fn routes() {
        let l = RwLock::new(Latest::default());
        let h = Mutex::new(History::new("h".into(), 0.0));
        assert_eq!(get("/v1/snapshot", &l, &h).code, 503);
        assert_eq!(get("/health", &l, &h).code, 503);
        assert_eq!(get("/v1/history", &l, &h).code, 503);
        assert_eq!(get("/v1/events", &l, &h).code, 503);
        assert_eq!(get("/metrics", &l, &h).code, 503);
        {
            let mut w = l.write().unwrap();
            w.json = Some(Arc::new("{\"host\":\"h\"}".into()));
            w.taken = Some(Instant::now());
        }
        assert_eq!(
            get("/v1/snapshot", &l, &h),
            json_reply(200, "{\"host\":\"h\"}".into())
        );
        assert_eq!(get("/v1/snapshot?x=1", &l, &h).code, 200);
        let health = get("/health", &l, &h);
        assert_eq!(health.code, 200);
        assert!(health.body.contains("\"ok\":true"));
        for method in [Method::Post, Method::Put, Method::Delete, Method::Patch] {
            for url in [
                "/v1/snapshot",
                "/v1/history",
                "/v1/events",
                "/v1/driver",
                "/metrics",
                "/health",
                "/",
            ] {
                assert_eq!(
                    route(&method, url, &l, &h, &no_driver()).code,
                    405,
                    "{method:?} {url}"
                );
            }
        }
        for url in [
            "/index.html",
            "/assets/",
            "/assets/../v1/snapshot",
            "/v1/snapshot/../x",
            "/v1/history/x",
            "/v1/events/x",
            "/v1/driver/x",
            "/metrics/x",
            "/metric",
        ] {
            let r = get(url, &l, &h);
            assert_eq!((r.code, r.content_type), (404, JSON), "{url}");
            assert_eq!(r.body, "{\"error\":\"not found\"}");
        }
    }

    #[test]
    fn driver_route() {
        let l = RwLock::new(Latest::default());
        let h = Mutex::new(History::new("h".into(), 0.0));
        // Needs no sample, and a failed reading is a 503 with the reason, never an empty list.
        let r = get("/v1/driver", &l, &h);
        assert_eq!((r.code, r.content_type), (503, JSON));
        assert_eq!(r.body, "{\"error\":\"not read\"}");
        let ok = DriverCache::new(Box::new(|| {
            crate::driver::assemble(
                "gpu-demo",
                "2026-12-05T21:00:00Z",
                "nvidia-driver-580-server\n",
                "nvidia-driver-580-server:\n  Installed: 580.1-1\n  Candidate: 580.2-1\n",
                Some("NVRM version: NVIDIA UNIX x86_64 Kernel Module  580.1  Wed"),
            )
        }));
        let r = route(&Method::Get, "/v1/driver?x=1", &l, &h, &ok);
        assert_eq!((r.code, r.content_type), (200, JSON));
        assert_eq!(
            r.body,
            "{\"host\":\"gpu-demo\",\"read_at\":\"2026-12-05T21:00:00Z\",\"loaded\":\"580.1\",\"held\":[{\"package\":\"nvidia-driver-580-server\",\"installed\":\"580.1-1\",\"candidate\":\"580.2-1\"}]}"
        );
    }

    #[test]
    fn web_page_route() {
        // The page and its files answer before the first sample; the data routes do not.
        let l = RwLock::new(Latest::default());
        let h = Mutex::new(History::new("h".into(), 0.0));
        let page = get("/", &l, &h);
        assert_eq!(
            (page.code, page.content_type),
            (200, "text/html; charset=utf-8")
        );
        assert!(page.body.starts_with("<!doctype html>"));
        assert_eq!(get("/?x=1", &l, &h).code, 200);
        for (path, content_type, _) in web::FILES {
            let r = get(path, &l, &h);
            assert_eq!((r.code, r.content_type), (200, *content_type), "{path}");
        }
        let headers = response(page)
            .headers()
            .iter()
            .map(|h| (h.field.to_string(), h.value.to_string()))
            .collect::<Vec<_>>();
        assert!(headers.contains(&("Content-Type".into(), "text/html; charset=utf-8".into())));
        assert!(headers.contains(&(
            "Content-Security-Policy".into(),
            web::CONTENT_SECURITY_POLICY.into()
        )));
        assert!(headers.contains(&("X-Content-Type-Options".into(), "nosniff".into())));
    }

    #[test]
    fn history_route() {
        let l = RwLock::new(Latest::default());
        let h = history_with_a_sample();
        let r = get("/v1/history?minutes=5", &l, &h);
        assert_eq!((r.code, r.content_type), (200, JSON));
        let v: crate::history::HistoryView = serde_json::from_str(&r.body).unwrap();
        assert_eq!(v.minutes, 5);
        let g = &v.gpus.unwrap()[0];
        assert!(g.summary.busy_in_window);
        assert_eq!(g.summary.peak_util, Some(40));
        assert_eq!(g.summary.peak_temp, Some(70));
        assert_eq!(g.summary.peak_power_w, Some(55.0));
        assert_eq!(g.summary.throttle[0].reason, "sw-power-cap");
        // Default is the hour; more is clamped to it.
        let hour = |url: &str| {
            let r = get(url, &l, &h);
            assert_eq!(r.code, 200, "{url}");
            serde_json::from_str::<crate::history::HistoryView>(&r.body)
                .unwrap()
                .minutes
        };
        assert_eq!(hour("/v1/history"), 60);
        assert_eq!(hour("/v1/history?minutes=999"), 60);
        assert_eq!(hour("/v1/history?x=1&minutes=2"), 2);
        for bad in ["minutes=0", "minutes=-3", "minutes=abc", "minutes="] {
            assert_eq!(
                get(&format!("/v1/history?{bad}"), &l, &h).code,
                400,
                "{bad}"
            );
        }
    }

    /// A history that saw a model server start after its first sample.
    fn history_with_an_event() -> Mutex<History> {
        let mut h = History::new("h".into(), now_unix() - 7200.0);
        let sample = |taken: f64, procs: Vec<Process>| Snapshot {
            host: "h".into(),
            taken,
            gpus: Some(vec![Gpu {
                index: 0,
                verdict: "free".into(),
                processes: procs,
                ..Gpu::default()
            }]),
            ..Snapshot::default()
        };
        let server = Process {
            pid: 7,
            name: "llama-server".into(),
            kind: "LLM".into(),
            llm: Some(Llm {
                server: Some(ModelServer::default()),
                ..Llm::default()
            }),
            ..Process::default()
        };
        h.record(&sample(now_unix() - 3000.0, vec![]));
        h.record(&sample(now_unix() - 2000.0, vec![server]));
        Mutex::new(h)
    }

    #[test]
    fn events_route() {
        let l = RwLock::new(Latest::default());
        let h = history_with_an_event();
        let r = get("/v1/events?hours=1", &l, &h);
        assert_eq!((r.code, r.content_type), (200, JSON));
        let v: crate::events::EventsView = serde_json::from_str(&r.body).unwrap();
        assert_eq!((v.host.as_str(), v.hours), ("h", 1));
        let events = v.events.unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].pid, 7);
        assert_eq!(events[0].kind, crate::events::EventKind::Start);
        // The default window is 24 h and more than that is clamped to it.
        let hours = |url: &str| {
            let r = get(url, &l, &h);
            assert_eq!(r.code, 200, "{url}");
            serde_json::from_str::<crate::events::EventsView>(&r.body)
                .unwrap()
                .hours
        };
        assert_eq!(hours("/v1/events"), 24);
        assert_eq!(hours("/v1/events?hours=999"), 24);
        assert_eq!(hours("/v1/events?x=1&hours=2"), 2);
        for bad in ["hours=0", "hours=-1", "hours=abc", "hours=", "hours=1.5"] {
            let r = get(&format!("/v1/events?{bad}"), &l, &h);
            assert_eq!(r.code, 400, "{bad}");
            assert!(r.body.contains("hours must be a whole number from 1 to 24"));
        }
        // A key that merely starts with `hours` is not `hours`.
        assert_eq!(hours("/v1/events?hoursx=abc"), 24);
        // The history route carries the same events in its own window.
        let r = get("/v1/history?minutes=60", &l, &h);
        let v: crate::history::HistoryView = serde_json::from_str(&r.body).unwrap();
        assert_eq!(v.events.len(), 1);
        let r = get("/v1/history?minutes=5", &l, &h);
        let v: crate::history::HistoryView = serde_json::from_str(&r.body).unwrap();
        assert!(v.events.is_empty());
    }

    fn latest_with(snap: Snapshot, age: Duration) -> RwLock<Latest> {
        RwLock::new(Latest {
            json: None,
            snap: Some(Arc::new(snap)),
            taken: Instant::now().checked_sub(age),
        })
    }

    #[test]
    fn metrics_route() {
        let h = Mutex::new(History::new("h".into(), 0.0));
        let snap = Snapshot {
            host: "gpu-host".into(),
            gpus: Some(vec![Gpu {
                index: 0,
                name: Some("RTX".into()),
                util_gpu: Some(5),
                verdict: "free".into(),
                ..Gpu::default()
            }]),
            ..Snapshot::default()
        };
        let l = latest_with(snap.clone(), Duration::ZERO);
        let r = get("/metrics", &l, &h);
        assert_eq!(r.code, 200);
        assert_eq!(r.content_type, "text/plain; version=0.0.4; charset=utf-8");
        let line =
            "gpumonitor_gpu_utilization_percent{host=\"gpu-host\",gpu=\"0\",name=\"RTX\"} 5\n";
        assert!(r.body.contains(line), "{}", r.body);
        assert!(r.body.contains("# TYPE gpumonitor_gpu_state gauge\n"));
        assert_eq!(get("/metrics?x=1", &l, &h).code, 200);
        // A sample older than the stale limit is not served as current.
        let old = latest_with(snap, STALE_AFTER + Duration::from_secs(1));
        let r = get("/metrics", &old, &h);
        assert_eq!(r.code, 503);
        assert!(r.body.contains("stale"));
        assert_eq!(r.content_type, TEXT);
    }

    #[test]
    fn window_values() {
        assert_eq!(window_param("", "hours", 24), Ok(24));
        assert_eq!(window_param("hours=3", "hours", 24), Ok(3));
        assert_eq!(window_param("hours=24", "hours", 24), Ok(24));
        assert_eq!(window_param("hours=25", "hours", 24), Ok(24));
        assert_eq!(
            window_param("hours=18446744073709551615", "hours", 24),
            Ok(24)
        );
        assert!(window_param("hours=99999999999999999999", "hours", 24).is_err());
        assert!(window_param("hours=0", "hours", 24).is_err());
        assert_eq!(window_param("minutes=7&hours=3", "minutes", 60), Ok(7));
    }
}
