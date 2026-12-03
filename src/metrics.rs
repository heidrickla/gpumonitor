//! `GET /metrics`: the latest sample in the Prometheus text exposition format (version 0.0.4). All
//! gauges. A value that is not known has no sample line, never 0, and a label whose value is not
//! known is left off. Labels carry names, ids and kinds only: no command lines and no paths, which
//! can hold secrets.

use std::fmt::Write;

use crate::classify::State;
use crate::model::{Gpu, Process, Snapshot};

pub const CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

/// A metric's name and help line; its samples are collected as the sample is walked.
struct Family {
    name: &'static str,
    help: &'static str,
    samples: Vec<String>,
}

const UTIL: usize = 0;
const MEM_USED: usize = 1;
const MEM_TOTAL: usize = 2;
const TEMP: usize = 3;
const POWER: usize = 4;
const POWER_LIMIT: usize = 5;
const STATE: usize = 6;
const PROC_MEM: usize = 7;
const PROC_PCT: usize = 8;
const GEN_RATE: usize = 9;
const PROMPT_RATE: usize = 10;
const RUNNING: usize = 11;
const WAITING: usize = 12;
const KV_USAGE: usize = 13;

fn families() -> Vec<Family> {
    let f = |name, help| Family {
        name,
        help,
        samples: Vec::new(),
    };
    vec![
        f(
            "gpumonitor_gpu_utilization_percent",
            "GPU utilization, percent of the last sample period the GPU was executing.",
        ),
        f(
            "gpumonitor_gpu_memory_used_bytes",
            "GPU memory in use, bytes.",
        ),
        f(
            "gpumonitor_gpu_memory_total_bytes",
            "GPU memory installed, bytes.",
        ),
        f(
            "gpumonitor_gpu_temperature_celsius",
            "GPU core temperature, degrees Celsius.",
        ),
        f("gpumonitor_gpu_power_watts", "GPU power draw, watts."),
        f(
            "gpumonitor_gpu_power_limit_watts",
            "GPU enforced power limit, watts.",
        ),
        f(
            "gpumonitor_gpu_state",
            "The GPU's verdict: 1 for the current state (free, idle or busy), 0 for the others.",
        ),
        f(
            "gpumonitor_process_memory_bytes",
            "Dedicated GPU memory held by a process, bytes.",
        ),
        f(
            "gpumonitor_process_gpu_percent",
            "Busiest GPU engine of a process, percent.",
        ),
        f(
            "gpumonitor_server_generated_tokens_per_second",
            "Tokens a model server generated per second between its last two metrics readings.",
        ),
        f(
            "gpumonitor_server_prompt_tokens_per_second",
            "Prompt tokens a model server processed per second between its last two metrics readings.",
        ),
        f(
            "gpumonitor_server_requests_running",
            "Requests a model server is processing now.",
        ),
        f(
            "gpumonitor_server_requests_waiting",
            "Requests queued in a model server.",
        ),
        f(
            "gpumonitor_server_kv_cache_usage_ratio",
            "Fraction of a model server's KV cache in use, from 0 to 1.",
        ),
    ]
}

/// A label value as the exposition format wants it inside double quotes.
pub fn escape_label(v: &str) -> String {
    let mut out = String::with_capacity(v.len());
    for c in v.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            c => out.push(c),
        }
    }
    out
}

/// A HELP text: backslash and newline are escaped.
fn escape_help(v: &str) -> String {
    v.replace('\\', "\\\\").replace('\n', "\\n")
}

/// `{a="x",b="y"}` without the labels whose value is not known.
fn label_set(pairs: &[(&str, Option<&str>)]) -> String {
    let body: Vec<String> = pairs
        .iter()
        .filter_map(|(k, v)| v.map(|v| format!("{k}=\"{}\"", escape_label(v))))
        .collect();
    format!("{{{}}}", body.join(","))
}

impl Family {
    fn add(&mut self, labels: &str, value: Option<String>) {
        if let Some(v) = value {
            self.samples.push(format!("{}{labels} {v}", self.name));
        }
    }
}

/// A float as a sample value; a value that is not finite is unknown.
fn float(v: Option<f64>) -> Option<String> {
    v.filter(|x| x.is_finite()).map(|x| x.to_string())
}

fn count(v: Option<u64>) -> Option<String> {
    v.map(|x| x.to_string())
}

fn gpu_samples(fam: &mut [Family], host: &str, g: &Gpu) {
    let index = g.index.to_string();
    let base = [
        ("host", Some(host)),
        ("gpu", Some(index.as_str())),
        ("name", g.name.as_deref()),
    ];
    let l = label_set(&base);
    fam[UTIL].add(&l, count(g.util_gpu.map(u64::from)));
    fam[MEM_USED].add(&l, count(g.mem_used));
    fam[MEM_TOTAL].add(&l, count(g.mem_total));
    fam[TEMP].add(&l, count(g.temp.map(u64::from)));
    fam[POWER].add(&l, float(g.power_w));
    fam[POWER_LIMIT].add(&l, float(g.power_limit_w));
    if let Some(current) = State::of(&g.verdict) {
        for s in State::ALL {
            let l = label_set(&[base[0], base[1], base[2], ("state", Some(s.as_str()))]);
            fam[STATE].add(&l, Some(u8::from(s == current).to_string()));
        }
    }
    for p in &g.processes {
        process_samples(fam, host, &index, p);
    }
}

fn process_samples(fam: &mut [Family], host: &str, gpu: &str, p: &Process) {
    let pid = p.pid.to_string();
    let model = p.model_name();
    let l = label_set(&[
        ("host", Some(host)),
        ("gpu", Some(gpu)),
        ("pid", Some(&pid)),
        ("name", Some(&p.name)),
        ("user", p.user.as_deref()),
        ("kind", Some(&p.kind)),
        ("model", model),
        ("activity", Some(p.activity.as_str())),
    ]);
    fam[PROC_MEM].add(&l, count(p.vram_bytes));
    fam[PROC_PCT].add(&l, float(p.gpu_pct));
    let Some(s) = p.llm.as_ref().and_then(|l| l.server.as_ref()) else {
        return;
    };
    let l = label_set(&[
        ("host", Some(host)),
        ("gpu", Some(gpu)),
        ("pid", Some(&pid)),
        ("model", model),
        ("server", Some(&s.kind)),
    ]);
    fam[GEN_RATE].add(&l, float(s.gen_tokens_per_s));
    fam[PROMPT_RATE].add(&l, float(s.prompt_tokens_per_s));
    fam[RUNNING].add(&l, float(s.requests_running));
    fam[WAITING].add(&l, float(s.requests_waiting));
    fam[KV_USAGE].add(&l, float(s.kv_cache_usage));
}

/// The exposition text for one sample: HELP and TYPE for every metric, then its samples.
pub fn render(snap: &Snapshot) -> String {
    let mut fam = families();
    for g in snap.gpus.iter().flatten() {
        gpu_samples(&mut fam, &snap.host, g);
    }
    let mut out = String::new();
    for f in &fam {
        let _ = writeln!(out, "# HELP {} {}", f.name, escape_help(f.help));
        let _ = writeln!(out, "# TYPE {} gauge", f.name);
        for s in &f.samples {
            let _ = writeln!(out, "{s}");
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Activity, Llm, Server};
    use std::collections::{BTreeMap, BTreeSet};

    /// One parsed sample: metric name, labels, value.
    type Parsed = (String, BTreeMap<String, String>, f64);

    fn is_name(s: &str, colon: bool) -> bool {
        let mut chars = s.chars();
        chars
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_' || (colon && c == ':'))
            && chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || (colon && c == ':'))
    }

    /// A strict reader of the text format as `render` writes it: every line is a HELP or TYPE
    /// comment or a sample, every sample's metric was declared first, label values use only the
    /// three escapes, and no series appears twice.
    pub fn parse_exposition(text: &str) -> Result<Vec<Parsed>, String> {
        let mut declared: BTreeSet<String> = BTreeSet::new();
        let mut typed: BTreeSet<String> = BTreeSet::new();
        let mut seen: BTreeSet<String> = BTreeSet::new();
        let mut out = Vec::new();
        if !text.is_empty() && !text.ends_with('\n') {
            return Err("text does not end in a newline".into());
        }
        for (n, line) in text.lines().enumerate() {
            let at = |m: &str| format!("line {}: {m}: {line}", n + 1);
            if let Some(rest) = line.strip_prefix("# HELP ") {
                let (name, _) = rest
                    .split_once(' ')
                    .ok_or_else(|| at("HELP without text"))?;
                if !is_name(name, true) {
                    return Err(at("bad metric name"));
                }
                declared.insert(name.to_string());
                continue;
            }
            if let Some(rest) = line.strip_prefix("# TYPE ") {
                let (name, kind) = rest
                    .split_once(' ')
                    .ok_or_else(|| at("TYPE without kind"))?;
                if !["gauge", "counter", "untyped", "histogram", "summary"].contains(&kind) {
                    return Err(at("bad type"));
                }
                if !declared.contains(name) {
                    return Err(at("TYPE before HELP"));
                }
                typed.insert(name.to_string());
                continue;
            }
            if line.starts_with('#') || line.is_empty() {
                return Err(at("unexpected comment or blank line"));
            }
            let name_end = line.find(['{', ' ']).ok_or_else(|| at("no value"))?;
            let name = &line[..name_end];
            if !is_name(name, true) {
                return Err(at("bad metric name"));
            }
            if !typed.contains(name) {
                return Err(at("sample before HELP and TYPE"));
            }
            let mut labels = BTreeMap::new();
            let mut rest = &line[name_end..];
            if let Some(body) = rest.strip_prefix('{') {
                let mut chars = body.char_indices().peekable();
                loop {
                    let Some(&(start, c)) = chars.peek() else {
                        return Err(at("unterminated labels"));
                    };
                    if c == '}' {
                        chars.next();
                        break;
                    }
                    let eq = body[start..]
                        .find('=')
                        .ok_or_else(|| at("label without ="))?;
                    let key = &body[start..start + eq];
                    if !is_name(key, false) {
                        return Err(at("bad label name"));
                    }
                    // Skip the key, the `=` and the opening quote.
                    for _ in 0..key.chars().count() + 1 {
                        chars.next();
                    }
                    if chars.next().map(|(_, c)| c) != Some('"') {
                        return Err(at("label value not quoted"));
                    }
                    let mut value = String::new();
                    loop {
                        match chars.next().map(|(_, c)| c) {
                            None => return Err(at("unterminated label value")),
                            Some('"') => break,
                            Some('\\') => match chars.next().map(|(_, c)| c) {
                                Some('\\') => value.push('\\'),
                                Some('"') => value.push('"'),
                                Some('n') => value.push('\n'),
                                _ => return Err(at("bad escape")),
                            },
                            Some('\n') => return Err(at("raw newline in label")),
                            Some(c) => value.push(c),
                        }
                    }
                    if labels.insert(key.to_string(), value).is_some() {
                        return Err(at("duplicate label"));
                    }
                    match chars.peek().map(|&(_, c)| c) {
                        Some(',') => {
                            chars.next();
                        }
                        Some('}') => {}
                        _ => return Err(at("bad label separator")),
                    }
                }
                let consumed = chars.peek().map_or(body.len(), |&(i, _)| i);
                rest = &body[consumed..];
            }
            let value = rest
                .strip_prefix(' ')
                .ok_or_else(|| at("no space before value"))?;
            let v: f64 = value.parse().map_err(|_| at("value is not a number"))?;
            if !v.is_finite() {
                return Err(at("value is not finite"));
            }
            let series = format!("{name}{labels:?}");
            if !seen.insert(series) {
                return Err(at("series repeated"));
            }
            out.push((name.to_string(), labels, v));
        }
        Ok(out)
    }

    fn server() -> Server {
        Server {
            kind: "llama-server".into(),
            port: 8080,
            kv_cache_usage: Some(0.25),
            requests_running: Some(1.0),
            requests_waiting: Some(0.0),
            gen_tokens_per_s: Some(31.5),
            prompt_tokens_per_s: Some(0.0),
            ..Server::default()
        }
    }

    fn bonsai() -> Process {
        Process {
            pid: 7,
            name: "llama-server".into(),
            kind: "LLM".into(),
            user: Some("svc-llm".into()),
            vram_bytes: Some(8 << 30),
            gpu_pct: Some(61.5),
            activity: Activity::Active,
            cmdline_redacted: vec![
                "llama-server".into(),
                "-m".into(),
                "/secret/path/model.gguf".into(),
            ],
            models: vec![crate::model::Model {
                name: "Ternary-Bonsai".into(),
                path: Some("/secret/path/model.gguf".into()),
                kind: Some("LLM".into()),
                ..crate::model::Model::default()
            }],
            llm: Some(Llm {
                server: Some(server()),
                ..Llm::default()
            }),
            ..Process::default()
        }
    }

    fn snap(gpus: Vec<Gpu>) -> Snapshot {
        Snapshot {
            host: "gpu-host".into(),
            gpus: Some(gpus),
            ..Snapshot::default()
        }
    }

    fn card() -> Gpu {
        Gpu {
            index: 0,
            name: Some("RTX 2000 Ada".into()),
            mem_total: Some(16 << 30),
            mem_used: Some(9 << 30),
            util_gpu: Some(42),
            temp: Some(61),
            power_w: Some(55.25),
            power_limit_w: Some(70.0),
            verdict: "idle: llama-server pid 7 loaded".into(),
            processes: vec![bonsai()],
            ..Gpu::default()
        }
    }

    fn find<'a>(all: &'a [Parsed], name: &str) -> Vec<&'a Parsed> {
        all.iter().filter(|(n, _, _)| n == name).collect()
    }

    #[test]
    fn every_line_parses_and_each_metric_has_help_and_type() {
        let text = render(&snap(vec![card()]));
        let all = parse_exposition(&text).unwrap();
        let names: BTreeSet<&str> = all.iter().map(|(n, _, _)| n.as_str()).collect();
        for fam in families() {
            assert!(
                text.contains(&format!("# HELP {} ", fam.name)),
                "{}",
                fam.name
            );
            assert!(
                text.contains(&format!("# TYPE {} gauge\n", fam.name)),
                "{}",
                fam.name
            );
            assert!(names.contains(fam.name), "no sample for {}", fam.name);
        }
    }

    #[test]
    fn gpu_gauges_carry_host_gpu_and_name() {
        let all = parse_exposition(&render(&snap(vec![card()]))).unwrap();
        let one = |name: &str| {
            let rows = find(&all, name);
            assert_eq!(rows.len(), 1, "{name}");
            rows[0]
        };
        let util = one("gpumonitor_gpu_utilization_percent");
        assert_eq!(util.2, 42.0);
        assert_eq!(util.1["host"], "gpu-host");
        assert_eq!(util.1["gpu"], "0");
        assert_eq!(util.1["name"], "RTX 2000 Ada");
        assert_eq!(
            one("gpumonitor_gpu_memory_used_bytes").2,
            (9u64 << 30) as f64
        );
        assert_eq!(
            one("gpumonitor_gpu_memory_total_bytes").2,
            (16u64 << 30) as f64
        );
        assert_eq!(one("gpumonitor_gpu_temperature_celsius").2, 61.0);
        assert_eq!(one("gpumonitor_gpu_power_watts").2, 55.25);
        assert_eq!(one("gpumonitor_gpu_power_limit_watts").2, 70.0);
    }

    #[test]
    fn the_state_gauge_is_one_for_the_current_state_and_zero_for_the_others() {
        for (verdict, current) in [
            ("free", "free"),
            ("idle: x loaded", "idle"),
            ("busy: y", "busy"),
        ] {
            let mut g = card();
            g.verdict = verdict.into();
            let all = parse_exposition(&render(&snap(vec![g]))).unwrap();
            let states = find(&all, "gpumonitor_gpu_state");
            assert_eq!(states.len(), 3, "{verdict}");
            for (_, labels, value) in states {
                let want = if labels["state"] == current { 1.0 } else { 0.0 };
                assert_eq!(*value, want, "{verdict} {}", labels["state"]);
            }
        }
        // A verdict that is none of the three leaves the state out rather than guessing.
        let mut g = card();
        g.verdict = String::new();
        let all = parse_exposition(&render(&snap(vec![g]))).unwrap();
        assert!(find(&all, "gpumonitor_gpu_state").is_empty());
    }

    #[test]
    fn process_and_server_samples_have_their_labels() {
        let all = parse_exposition(&render(&snap(vec![card()]))).unwrap();
        let mem = find(&all, "gpumonitor_process_memory_bytes");
        assert_eq!(mem.len(), 1);
        let labels = &mem[0].1;
        assert_eq!(mem[0].2, (8u64 << 30) as f64);
        for (k, v) in [
            ("host", "gpu-host"),
            ("gpu", "0"),
            ("pid", "7"),
            ("name", "llama-server"),
            ("user", "svc-llm"),
            ("kind", "LLM"),
            ("model", "Ternary-Bonsai"),
            ("activity", "active"),
        ] {
            assert_eq!(labels[k], v, "{k}");
        }
        assert_eq!(labels.len(), 8);
        assert_eq!(find(&all, "gpumonitor_process_gpu_percent")[0].2, 61.5);
        let gen_rate = find(&all, "gpumonitor_server_generated_tokens_per_second");
        assert_eq!(gen_rate[0].2, 31.5);
        let keys: Vec<&str> = gen_rate[0].1.keys().map(String::as_str).collect();
        assert_eq!(keys, ["gpu", "host", "model", "pid", "server"]);
        assert_eq!(gen_rate[0].1["server"], "llama-server");
        assert_eq!(
            find(&all, "gpumonitor_server_prompt_tokens_per_second")[0].2,
            0.0
        );
        assert_eq!(find(&all, "gpumonitor_server_requests_running")[0].2, 1.0);
        assert_eq!(find(&all, "gpumonitor_server_requests_waiting")[0].2, 0.0);
        assert_eq!(
            find(&all, "gpumonitor_server_kv_cache_usage_ratio")[0].2,
            0.25
        );
    }

    #[test]
    fn no_command_line_or_path_reaches_the_output() {
        let text = render(&snap(vec![card()]));
        assert!(!text.contains("/secret"), "{text}");
        assert!(!text.contains("model.gguf"), "{text}");
        assert!(!text.contains("-m"), "{text}");
    }

    #[test]
    fn unknown_values_are_left_out_never_zero() {
        let mut g = Gpu {
            index: 1,
            verdict: "free".into(),
            ..Gpu::default()
        };
        let all = parse_exposition(&render(&snap(vec![g.clone()]))).unwrap();
        let names: BTreeSet<&str> = all.iter().map(|(n, _, _)| n.as_str()).collect();
        // Only the state is known.
        assert_eq!(names, BTreeSet::from(["gpumonitor_gpu_state"]));
        // The name is unknown: the label is left off, not empty.
        let state = find(&all, "gpumonitor_gpu_state");
        assert!(!state[0].1.contains_key("name"));

        // A process with nothing measured: no memory or percent sample, and a server with only
        // some readings gives only those.
        g.processes = vec![Process {
            pid: 5,
            name: "job".into(),
            kind: "compute".into(),
            llm: Some(Llm {
                server: Some(Server {
                    kind: "vllm".into(),
                    requests_running: Some(2.0),
                    gen_tokens_per_s: Some(f64::NAN),
                    prompt_tokens_per_s: Some(f64::INFINITY),
                    ..Server::default()
                }),
                ..Llm::default()
            }),
            ..Process::default()
        }];
        let all = parse_exposition(&render(&snap(vec![g]))).unwrap();
        assert!(find(&all, "gpumonitor_process_memory_bytes").is_empty());
        assert!(find(&all, "gpumonitor_process_gpu_percent").is_empty());
        assert!(find(&all, "gpumonitor_server_generated_tokens_per_second").is_empty());
        assert!(find(&all, "gpumonitor_server_prompt_tokens_per_second").is_empty());
        assert!(find(&all, "gpumonitor_server_requests_waiting").is_empty());
        assert!(find(&all, "gpumonitor_server_kv_cache_usage_ratio").is_empty());
        let running = find(&all, "gpumonitor_server_requests_running");
        assert_eq!(running[0].2, 2.0);
        // No user and no model: both labels left off.
        assert!(!running[0].1.contains_key("model"));
        // A host that did not answer has the headers and no samples.
        let down = Snapshot {
            host: "far".into(),
            gpus: None,
            ..Snapshot::default()
        };
        let text = render(&down);
        assert!(parse_exposition(&text).unwrap().is_empty());
        assert!(text.contains("# TYPE gpumonitor_gpu_state gauge"));
    }

    #[test]
    fn label_values_are_escaped() {
        assert_eq!(escape_label(r#"a\b"c"#), r#"a\\b\"c"#);
        assert_eq!(escape_label("two\nlines"), "two\\nlines");
        assert_eq!(escape_label("plain é"), "plain é");
        let mut g = card();
        g.name = Some("Weird \"card\"\\name\nline".into());
        g.processes[0].name = "a\"b\\c\nd".into();
        g.processes[0].user = Some("DOM\\user".into());
        let text = render(&snap(vec![g]));
        // No raw newline inside a sample line, and the labels read back as written.
        let all = parse_exposition(&text).unwrap();
        let util = find(&all, "gpumonitor_gpu_utilization_percent");
        assert_eq!(util[0].1["name"], "Weird \"card\"\\name\nline");
        let mem = find(&all, "gpumonitor_process_memory_bytes");
        assert_eq!(mem[0].1["name"], "a\"b\\c\nd");
        assert_eq!(mem[0].1["user"], "DOM\\user");
        assert!(
            text.contains(r#"name="Weird \"card\"\\name\nline""#),
            "{text}"
        );
    }

    #[test]
    fn help_text_is_escaped_and_the_checker_rejects_bad_text() {
        assert_eq!(escape_help("a\\b\nc"), "a\\\\b\\nc");
        assert!(parse_exposition("m 1\n").is_err());
        assert!(
            parse_exposition("# HELP m h\n# TYPE m gauge\nm{a=\"x\"} 1\nm{a=\"x\"} 2\n").is_err()
        );
        assert!(parse_exposition("# HELP m h\n# TYPE m gauge\nm{a=\"x\\q\"} 1\n").is_err());
        assert!(parse_exposition("# HELP m h\n# TYPE m gauge\nm{a=x} 1\n").is_err());
        assert!(parse_exposition("# HELP m h\n# TYPE m gauge\nm NaN\n").is_err());
        assert!(parse_exposition("# HELP m h\n# TYPE m gauge\nm 1").is_err());
        assert!(parse_exposition("# HELP m h\n# TYPE m gauge\nm{a=\"x\"} 1\n").is_ok());
    }
}
