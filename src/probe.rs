//! Read-only GETs to a runtime's own local HTTP endpoint: llama-server's `/props`, `/slots` and
//! `/metrics`, vLLM's `/metrics`. Loopback only, 0.5 s timeout, no redirects, no proxy. An API key
//! from the process's own command line is sent only to that process's port and never printed.

use std::time::{Duration, Instant};

use serde_json::Value;

use crate::model::Server;

fn agent(timeout: Duration) -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(timeout))
        .max_redirects(0)
        .http_status_as_error(false)
        .proxy(None)
        .build()
        .into()
}

enum Got {
    Body(String),
    Status(u16),
    Failed(String),
}

fn get(url: &str, key: Option<&str>, accept: &str) -> Got {
    let agent = agent(Duration::from_millis(500));
    let mut req = agent.get(url).header("Accept", accept);
    if let Some(k) = key {
        req = req.header("Authorization", format!("Bearer {k}"));
    }
    match req.call() {
        Ok(mut resp) => {
            let status = resp.status().as_u16();
            if status != 200 {
                return Got::Status(status);
            }
            match resp
                .body_mut()
                .with_config()
                .limit(4 << 20)
                .read_to_string()
            {
                Ok(s) => Got::Body(s),
                Err(e) => Got::Failed(e.to_string()),
            }
        }
        Err(e) => Got::Failed(e.to_string()),
    }
}

fn status_error(path: &str, status: u16, key: Option<&str>) -> String {
    match (status, key) {
        (401, Some(_)) => format!("{path}: the API key from the command line was rejected"),
        (401, None) => format!(
            "{path}: needs an API key and none is on the command line (LLAMA_API_KEY and --api-key-file are not read)"
        ),
        _ => format!("{path}: HTTP {status}"),
    }
}

/// `n_ctx`, slot count and model path from llama-server's `/props`.
pub fn parse_props(body: &str) -> Option<(Option<u64>, Option<u32>, Option<String>)> {
    let v: Value = serde_json::from_str(body).ok()?;
    if v.get("default_generation_settings").is_none() && v.get("model_path").is_none() {
        return None;
    }
    let n_ctx = v
        .pointer("/default_generation_settings/n_ctx")
        .or_else(|| v.get("n_ctx"))
        .and_then(Value::as_u64);
    let slots = v
        .get("total_slots")
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok());
    let path = v
        .get("model_path")
        .and_then(Value::as_str)
        .map(str::to_string);
    Some((n_ctx, slots, path))
}

/// (total, busy) from llama-server's `/slots`.
pub fn parse_slots(body: &str) -> Option<(u32, u32)> {
    let v: Value = serde_json::from_str(body).ok()?;
    let slots = v.as_array()?;
    let busy = slots
        .iter()
        .filter(|s| s.get("is_processing").and_then(Value::as_bool) == Some(true))
        .count();
    Some((slots.len() as u32, busy as u32))
}

/// The sum over label sets of one Prometheus metric, `None` when absent.
pub fn metric(text: &str, name: &str) -> Option<f64> {
    let mut total = None;
    for line in text.lines() {
        let Some(rest) = line.strip_prefix(name) else {
            continue;
        };
        if !(rest.starts_with('{') || rest.starts_with(' ')) {
            continue;
        }
        let value = rest.rsplit(' ').next().and_then(|v| v.parse::<f64>().ok());
        if let Some(v) = value {
            total = Some(total.unwrap_or(0.0) + v);
        }
    }
    total
}

/// One reading of a runtime's `/metrics`: counters since the server started, and gauges now.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Metrics {
    /// Generated tokens, a counter.
    pub gen_total: Option<f64>,
    /// Prompt tokens processed, a counter.
    pub prompt_total: Option<f64>,
    pub running: Option<f64>,
    pub waiting: Option<f64>,
    pub kv_usage: Option<f64>,
    /// Not a failure: `/metrics` is switched off, or answered without the expected metrics.
    pub note: Option<String>,
    pub error: Option<String>,
}

/// llama-server's counters and gauges. The `*_tokens_seconds` gauges are not read: llama.cpp resets
/// them on every `/metrics` read, so rates come from the totals instead.
pub fn parse_llama_metrics(text: &str) -> Metrics {
    Metrics {
        gen_total: metric(text, "llamacpp:tokens_predicted_total"),
        prompt_total: metric(text, "llamacpp:prompt_tokens_total"),
        running: metric(text, "llamacpp:requests_processing"),
        waiting: metric(text, "llamacpp:requests_deferred"),
        ..Metrics::default()
    }
}

pub fn parse_vllm_metrics(text: &str) -> Metrics {
    Metrics {
        gen_total: metric(text, "vllm:generation_tokens_total"),
        prompt_total: metric(text, "vllm:prompt_tokens_total"),
        running: metric(text, "vllm:num_requests_running"),
        waiting: metric(text, "vllm:num_requests_waiting"),
        kv_usage: metric(text, "vllm:gpu_cache_usage_perc")
            .or_else(|| metric(text, "vllm:kv_cache_usage_perc")),
        ..Metrics::default()
    }
}

/// llama-server's `/metrics`. A 404 or 501 means the server was started without `--metrics`: that
/// is a note, not an error.
pub fn llama_metrics(host: &str, port: u16, key: Option<&str>) -> Metrics {
    match get(&format!("http://{host}:{port}/metrics"), key, "text/plain") {
        Got::Body(b) => {
            let mut m = parse_llama_metrics(&b);
            if m.gen_total.is_none() && m.prompt_total.is_none() {
                m.note = Some("/metrics has no llamacpp: token counters".into());
            }
            m
        }
        Got::Status(404 | 501) => Metrics {
            note: Some(
                "/metrics is off on this server (start llama-server with --metrics for throughput)"
                    .into(),
            ),
            ..Metrics::default()
        },
        Got::Status(st) => Metrics {
            error: Some(status_error("/metrics", st, key)),
            ..Metrics::default()
        },
        Got::Failed(e) => Metrics {
            error: Some(format!("/metrics: {e}")),
            ..Metrics::default()
        },
    }
}

pub fn vllm_metrics(host: &str, port: u16, key: Option<&str>) -> Metrics {
    match get(&format!("http://{host}:{port}/metrics"), key, "text/plain") {
        Got::Body(b) => parse_vllm_metrics(&b),
        Got::Status(st) => Metrics {
            error: Some(status_error("/metrics", st, key)),
            ..Metrics::default()
        },
        Got::Failed(e) => Metrics {
            error: Some(format!("/metrics: {e}")),
            ..Metrics::default()
        },
    }
}

/// Per-second rate of a counter between two readings `dt` seconds apart. A counter that went down
/// was reset: its new value counts from zero, as Prometheus's `rate()` does, so a rate is never
/// negative.
pub fn counter_rate(prev: f64, now: f64, dt: f64) -> Option<f64> {
    if !(dt.is_finite() && dt > 0.0 && prev.is_finite() && now.is_finite()) {
        return None;
    }
    let increase = if now >= prev { now - prev } else { now };
    Some(increase / dt)
}

/// The previous readings of a server's two token counters, kept per process (pid and start time).
#[derive(Debug, Default)]
pub struct Rates {
    generated: Option<(Instant, f64)>,
    prompt: Option<(Instant, f64)>,
}

fn step(slot: &mut Option<(Instant, f64)>, at: Instant, total: Option<f64>) -> Option<f64> {
    let total = total?;
    let rate = slot.and_then(|(t0, v0)| {
        counter_rate(v0, total, at.saturating_duration_since(t0).as_secs_f64())
    });
    *slot = Some((at, total));
    rate
}

impl Rates {
    /// (generation, prompt) tokens per second since the previous reading, `None` for a counter
    /// with no earlier reading.
    pub fn update(&mut self, at: Instant, m: &Metrics) -> (Option<f64>, Option<f64>) {
        (
            step(&mut self.generated, at, m.gen_total),
            step(&mut self.prompt, at, m.prompt_total),
        )
    }
}

pub fn llama_server(host: &str, port: u16, key: Option<&str>) -> Server {
    let base = format!("http://{host}:{port}");
    let mut s = Server {
        kind: "llama-server".into(),
        port,
        ..Server::default()
    };
    match get(&format!("{base}/props"), key, "application/json") {
        Got::Body(b) => match parse_props(&b) {
            Some((n_ctx, slots, _)) => {
                s.n_ctx = n_ctx;
                s.slots_total = slots;
            }
            None => s.error = Some("/props: not a llama-server answer".into()),
        },
        Got::Status(st) => {
            s.error = Some(status_error("/props", st, key));
            return s;
        }
        Got::Failed(e) => {
            s.error = Some(format!("/props: {e}"));
            return s;
        }
    }
    if let Got::Body(b) = get(&format!("{base}/slots"), key, "application/json") {
        if let Some((total, busy)) = parse_slots(&b) {
            s.slots_total = Some(total);
            s.slots_busy = Some(busy);
        }
    }
    s
}

/// A GET of `path` (with its query) on a remote gpumonitor, 2 s timeout.
pub fn remote_get(url: &str, path: &str) -> Result<String, String> {
    let resp = remote_response(url, path, Duration::from_secs(2)).map_err(|e| e.to_string())?;
    remote_body(resp)
}

pub fn remote_response(
    url: &str,
    path: &str,
    timeout: Duration,
) -> Result<ureq::http::Response<ureq::Body>, ureq::Error> {
    let url = format!("{}{path}", url.trim_end_matches('/'));
    agent(timeout).get(&url).call()
}

pub fn remote_body(mut resp: ureq::http::Response<ureq::Body>) -> Result<String, String> {
    let status = resp.status().as_u16();
    if status != 200 {
        return Err(format!("HTTP {status}"));
    }
    resp.body_mut()
        .with_config()
        .limit(32 << 20)
        .read_to_string()
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn props_and_slots() {
        let props = r#"{"default_generation_settings":{"n_ctx":16384},"total_slots":2,"model_path":"/m/a.gguf"}"#;
        assert_eq!(
            parse_props(props),
            Some((Some(16384), Some(2), Some("/m/a.gguf".into())))
        );
        assert_eq!(parse_props(r#"{"models":[]}"#), None);
        assert_eq!(parse_props("not json"), None);
        let slots = r#"[{"id":0,"is_processing":true},{"id":1,"is_processing":false}]"#;
        assert_eq!(parse_slots(slots), Some((2, 1)));
    }

    #[test]
    fn prometheus_metrics() {
        let text = "# HELP vllm:num_requests_running x\n\
vllm:num_requests_running{model_name=\"a\"} 2.0\n\
vllm:num_requests_running{model_name=\"b\"} 1.0\n\
vllm:num_requests_running_total 99\n\
vllm:kv_cache_usage_perc{model_name=\"a\"} 0.25\n";
        assert_eq!(metric(text, "vllm:num_requests_running"), Some(3.0));
        assert_eq!(metric(text, "vllm:kv_cache_usage_perc"), Some(0.25));
        assert_eq!(metric(text, "vllm:gpu_cache_usage_perc"), None);
    }

    const LLAMA_METRICS: &str = "\
# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed.
# TYPE llamacpp:prompt_tokens_total counter
llamacpp:prompt_tokens_total 7309
llamacpp:prompt_tokens_cached_total 100
llamacpp:tokens_predicted_total 3
# TYPE llamacpp:prompt_tokens_seconds gauge
llamacpp:prompt_tokens_seconds 368.23
llamacpp:predicted_tokens_seconds 0
llamacpp:requests_processing 1
llamacpp:requests_deferred 2
";

    #[test]
    fn llama_metrics_text() {
        let m = parse_llama_metrics(LLAMA_METRICS);
        assert_eq!(m.prompt_total, Some(7309.0));
        assert_eq!(m.gen_total, Some(3.0));
        assert_eq!(m.running, Some(1.0));
        assert_eq!(m.waiting, Some(2.0));
        assert_eq!(m.kv_usage, None);
        // The per-read gauges are never used, and a similar counter name does not match.
        assert_eq!(
            parse_llama_metrics("llamacpp:prompt_tokens_cached_total 5\n").prompt_total,
            None
        );
        assert_eq!(parse_llama_metrics("nothing"), Metrics::default());
    }

    #[test]
    fn vllm_metrics_text() {
        let text = "\
vllm:generation_tokens_total{engine=\"0\",model_name=\"m\"} 120.0
vllm:generation_tokens_created{engine=\"0\",model_name=\"m\"} 1.7e9
vllm:prompt_tokens_total{engine=\"0\",model_name=\"m\"} 4000.0
vllm:prompt_tokens_by_source_total{engine=\"0\",source=\"local_compute\"} 3000.0
vllm:num_requests_running{engine=\"0\",model_name=\"m\"} 1.0
vllm:num_requests_waiting{engine=\"0\",model_name=\"m\"} 4.0
vllm:kv_cache_usage_perc{engine=\"0\",model_name=\"m\"} 0.5
";
        let m = parse_vllm_metrics(text);
        assert_eq!(m.gen_total, Some(120.0));
        assert_eq!(m.prompt_total, Some(4000.0));
        assert_eq!((m.running, m.waiting), (Some(1.0), Some(4.0)));
        assert_eq!(m.kv_usage, Some(0.5));
    }

    #[test]
    fn counter_rates_and_resets() {
        assert_eq!(counter_rate(100.0, 160.0, 2.0), Some(30.0));
        assert_eq!(counter_rate(100.0, 100.0, 2.0), Some(0.0));
        // A reset counts the new value from zero; it is never negative.
        assert_eq!(counter_rate(1000.0, 50.0, 2.0), Some(25.0));
        assert_eq!(counter_rate(1.0, 2.0, 0.0), None);
        assert_eq!(counter_rate(1.0, 2.0, -1.0), None);
        assert_eq!(counter_rate(f64::NAN, 2.0, 1.0), None);

        let t0 = Instant::now();
        let at = |s: u64| t0 + Duration::from_secs(s);
        let read = |g: f64, p: f64| Metrics {
            gen_total: Some(g),
            prompt_total: Some(p),
            ..Metrics::default()
        };
        let mut r = Rates::default();
        assert_eq!(r.update(at(0), &read(100.0, 1000.0)), (None, None));
        assert_eq!(
            r.update(at(2), &read(160.0, 1000.0)),
            (Some(30.0), Some(0.0))
        );
        // A counter reset between readings.
        let (g, p) = r.update(at(4), &read(10.0, 500.0));
        assert_eq!((g, p), (Some(5.0), Some(250.0)));
        // A reading that lacks a counter keeps the earlier one for the next delta.
        assert_eq!(r.update(at(6), &Metrics::default()), (None, None));
        assert_eq!(r.update(at(8), &read(50.0, 500.0)), (Some(10.0), Some(0.0)));
    }

    /// A stand-in server that answers one GET /metrics with the given status and body.
    fn metrics_server(code: u16, body: &'static str) -> u16 {
        let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
        let port = server.server_addr().to_ip().unwrap().port();
        std::thread::spawn(move || {
            let req = server.recv().unwrap();
            assert_eq!(req.url(), "/metrics");
            req.respond(tiny_http::Response::from_string(body).with_status_code(code))
                .unwrap();
        });
        port
    }

    #[test]
    fn metrics_off_is_a_note_not_an_error() {
        for code in [404, 501] {
            let m = llama_metrics("127.0.0.1", metrics_server(code, "{}"), None);
            assert!(m.error.is_none(), "{code}");
            assert!(m.note.as_deref().unwrap().contains("--metrics"));
            assert_eq!(m.gen_total, None);
        }
        let m = llama_metrics("127.0.0.1", metrics_server(500, ""), None);
        assert!(m.error.is_some() && m.note.is_none());
        let m = llama_metrics("127.0.0.1", metrics_server(200, LLAMA_METRICS), None);
        assert_eq!(m.gen_total, Some(3.0));
        assert!(m.error.is_none() && m.note.is_none());
    }

    #[test]
    fn closed_port_reports_an_error() {
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let s = llama_server("127.0.0.1", port, None);
        assert!(s.error.is_some());
        assert_eq!(s.n_ctx, None);
    }

    /// A stand-in llama-server that wants `Bearer k1` and answers /props and /slots.
    fn fake_server() -> (u16, std::thread::JoinHandle<Vec<String>>) {
        let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
        let port = server.server_addr().to_ip().unwrap().port();
        let handle = std::thread::spawn(move || {
            let mut seen = Vec::new();
            for _ in 0..3 {
                let req = server.recv().unwrap();
                let auth = req
                    .headers()
                    .iter()
                    .find(|h| h.field.equiv("Authorization"))
                    .map(|h| h.value.to_string());
                seen.push(format!("{} {:?}", req.url(), auth));
                let body = match (req.url(), auth.as_deref()) {
                    (_, Some("Bearer k1")) if req.url() == "/props" => {
                        r#"{"default_generation_settings":{"n_ctx":4096},"total_slots":1}"#
                    }
                    (_, Some("Bearer k1")) => r#"[{"is_processing":true}]"#,
                    _ => "",
                };
                let code = if auth.as_deref() == Some("Bearer k1") {
                    200
                } else {
                    401
                };
                req.respond(tiny_http::Response::from_string(body).with_status_code(code))
                    .unwrap();
            }
            seen
        });
        (port, handle)
    }

    #[test]
    fn probes_with_and_without_the_key() {
        let (port, handle) = fake_server();
        let s = llama_server("127.0.0.1", port, Some("k1"));
        assert_eq!(s.n_ctx, Some(4096));
        assert_eq!((s.slots_total, s.slots_busy), (Some(1), Some(1)));
        let denied = llama_server("127.0.0.1", port, None);
        assert!(denied.error.unwrap().contains("needs an API key"));
        let seen = handle.join().unwrap();
        assert_eq!(seen[0], "/props Some(\"Bearer k1\")");
        assert_eq!(seen[2], "/props None");
    }
}
