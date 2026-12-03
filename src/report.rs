//! Text output: `status` (terse, for agents) and `snapshot` (everything).

use std::fmt::Write;

use crate::model::{Gpu, Llm, Process, Server, Snapshot, gib, size};

fn opt<T: std::fmt::Display>(v: Option<T>, unit: &str) -> String {
    v.map_or_else(|| "n/a".to_string(), |x| format!("{x}{unit}"))
}

fn host_line(s: &Snapshot) -> String {
    let mut line = format!("{} ({})", s.host, s.source);
    if s.gpus.is_none() {
        let why = s.errors.first().map_or("no answer", String::as_str);
        return format!("{line}: unreachable: {why}");
    }
    if let Some(d) = &s.driver {
        let _ = write!(line, ": driver {d}");
    }
    if let Some(c) = &s.cuda {
        let _ = write!(line, ", CUDA {c}");
    }
    line
}

fn mem_line(g: &Gpu) -> String {
    match (g.mem_used, g.mem_total) {
        (Some(u), Some(t)) => format!(
            "{:.2}/{:.2} GiB",
            u as f64 / (1u64 << 30) as f64,
            t as f64 / (1u64 << 30) as f64
        ),
        _ => "memory n/a".into(),
    }
}

fn power(g: &Gpu) -> String {
    match (g.power_w, g.power_limit_w) {
        (Some(p), Some(l)) => format!("{p:.0}/{l:.0} W"),
        (Some(p), None) => format!("{p:.0} W"),
        _ => "power n/a".into(),
    }
}

fn model_label(p: &Process) -> Option<String> {
    let m = p
        .models
        .iter()
        .find(|m| !matches!(m.kind.as_deref(), Some("LoRA adapter" | "vision projector")))?;
    let mut s = m.name.clone();
    if let Some(q) = &m.quant {
        let _ = write!(s, " {q}");
    }
    let extras = p.models.iter().filter(|x| !std::ptr::eq(*x, m)).count();
    if extras > 0 {
        let _ = write!(s, " (+{extras} file{})", if extras == 1 { "" } else { "s" });
    }
    Some(s)
}

/// Segments summed by kind, in first-seen order.
fn split_line(l: &Llm) -> String {
    let mut sums: Vec<(&str, u64)> = Vec::new();
    for s in &l.segments {
        let label = match s.kind.as_str() {
            "weights" => "weights",
            "kv" => "KV",
            "compute" => "compute+runtime",
            "runtime" => "runtime",
            _ => "KV+compute+runtime",
        };
        match sums.iter_mut().find(|(k, _)| *k == label) {
            Some(e) => e.1 += s.bytes,
            None => sums.push((label, s.bytes)),
        }
    }
    let parts: Vec<String> = sums
        .iter()
        .map(|(label, bytes)| format!("{label} {}", size(*bytes)))
        .collect();
    let exact = l.segments.iter().any(|s| s.exact);
    let mut out = parts.join(" + ");
    if !out.is_empty() {
        out.push_str(if exact { " (load log)" } else { " (est.)" });
    }
    out
}

/// Token rates and queue of a runtime server, from its `/metrics`; its note when there are none.
fn throughput(sv: &Server) -> String {
    let mut parts = Vec::new();
    if let Some(r) = sv.gen_tokens_per_s {
        parts.push(format!("gen {r:.1} tok/s"));
    }
    if let Some(r) = sv.prompt_tokens_per_s {
        parts.push(format!("prompt {r:.1} tok/s"));
    }
    if let Some(n) = sv.requests_running {
        parts.push(format!("{n:.0} running"));
    }
    if let Some(n) = sv.requests_waiting {
        parts.push(format!("{n:.0} waiting"));
    }
    if parts.is_empty() {
        return sv.note.clone().unwrap_or_default();
    }
    parts.join(", ")
}

fn process_line(p: &Process) -> String {
    let mut s = format!("  {} {}", p.pid, p.name);
    if let Some(u) = &p.user {
        let _ = write!(s, " ({u})");
    }
    let _ = write!(
        s,
        " {} {}",
        p.kind,
        p.vram_bytes.map_or_else(|| "VRAM n/a".into(), gib)
    );
    if let Some(sh) = p.shared_bytes.filter(|&b| b > 0) {
        let _ = write!(s, " +{} spill", size(sh));
    }
    if let Some(g) = p.gpu_pct {
        let _ = write!(s, ", {g:.0}% GPU");
    }
    let _ = write!(s, ", {}", p.activity.as_str());
    if let Some(m) = model_label(p) {
        let _ = write!(s, ", {m}");
    }
    if let Some(l) = &p.llm {
        if let Some(c) = l.n_ctx {
            let _ = write!(s, ", n_ctx {c}");
        }
        let split = split_line(l);
        if !split.is_empty() {
            let _ = write!(s, ": {split}");
        }
        if let Some(t) = l.server.as_ref().map(throughput).filter(|t| !t.is_empty()) {
            let _ = write!(s, "; {t}");
        }
    }
    if p.access_denied {
        s.push_str(" [access denied]");
    }
    s
}

pub fn status(snaps: &[Snapshot]) -> String {
    let mut out = String::new();
    for s in snaps {
        let _ = writeln!(out, "{}", host_line(s));
        for g in s.gpus.iter().flatten() {
            let _ = writeln!(
                out,
                "GPU {} {}: {}, util {}, {}, {}",
                g.index,
                g.name.as_deref().unwrap_or("?"),
                mem_line(g),
                opt(g.util_gpu, "%"),
                opt(g.temp, " C"),
                power(g)
            );
            for p in &g.processes {
                let _ = writeln!(out, "{}", process_line(p));
            }
            let _ = writeln!(out, "  verdict: {}", g.verdict);
        }
        if s.gpus.is_some() {
            for e in &s.errors {
                let _ = writeln!(out, "  error: {e}");
            }
        }
    }
    out
}

pub fn snapshot(snaps: &[Snapshot]) -> String {
    let mut out = String::new();
    for s in snaps {
        let _ = writeln!(out, "{}", host_line(s));
        for g in s.gpus.iter().flatten() {
            let _ = writeln!(
                out,
                "\nGPU {} {} [{}]{}",
                g.index,
                g.name.as_deref().unwrap_or("?"),
                g.pci_bus.as_deref().unwrap_or("?"),
                g.driver_model
                    .as_deref()
                    .map(|d| format!(" {d}"))
                    .unwrap_or_default()
            );
            let _ = writeln!(
                out,
                "  memory {} (reserved {}), shared {}",
                mem_line(g),
                g.mem_reserved.map_or_else(|| "n/a".into(), size),
                g.shared_used.map_or_else(|| "n/a".into(), size)
            );
            let _ = writeln!(
                out,
                "  util gpu {} mem {} enc {} dec {}, {}, {}, fan {}, P{}",
                opt(g.util_gpu, "%"),
                opt(g.util_mem, "%"),
                opt(g.util_enc, "%"),
                opt(g.util_dec, "%"),
                opt(g.temp, " C"),
                power(g),
                opt(g.fan_pct, "%"),
                opt(g.pstate, "")
            );
            let _ = writeln!(
                out,
                "  clocks sm {}/{} mem {} MHz, PCIe gen {} x{} rx {} tx {} KB/s, throttle {}",
                opt(g.clocks.sm_mhz, ""),
                opt(g.clocks.sm_max_mhz, ""),
                opt(g.clocks.mem_mhz, ""),
                opt(g.pcie.link_gen, ""),
                opt(g.pcie.width, ""),
                opt(g.pcie.rx_kbs, ""),
                opt(g.pcie.tx_kbs, ""),
                g.throttle.as_ref().map_or_else(
                    || "n/a".into(),
                    |t| if t.is_empty() {
                        "none".into()
                    } else {
                        t.join(",")
                    }
                )
            );
            let _ = writeln!(out, "  verdict: {}", g.verdict);
            for p in &g.processes {
                let _ = writeln!(out, "{}", process_line(p));
                if !p.runtimes.is_empty() {
                    let _ = writeln!(out, "      runtimes: {}", p.runtimes.join(", "));
                }
                if !p.engines.is_empty() {
                    let e: Vec<String> = p
                        .engines
                        .iter()
                        .map(|(k, v)| format!("{k} {v:.0}%"))
                        .collect();
                    let _ = writeln!(out, "      engines: {}", e.join(", "));
                }
                if p.committed_bytes.is_some() {
                    let _ = writeln!(
                        out,
                        "      committed {}, paged {}",
                        p.committed_bytes.map_or_else(|| "n/a".into(), size),
                        p.paged_bytes.map_or_else(|| "n/a".into(), size)
                    );
                }
                if !p.ports.is_empty() {
                    let ports: Vec<String> = p.ports.iter().map(u16::to_string).collect();
                    let _ = writeln!(out, "      ports: {}", ports.join(", "));
                }
                if !p.cmdline_redacted.is_empty() {
                    let _ = writeln!(out, "      cmdline: {}", p.cmdline_redacted.join(" "));
                }
                for m in &p.models {
                    let mut line = format!("      model: {}", m.name);
                    for (k, v) in [
                        ("kind", m.kind.clone()),
                        ("arch", m.arch.clone()),
                        ("quant", m.quant.clone()),
                        ("layers", m.layers.map(|x| x.to_string())),
                        ("ctx_train", m.ctx_train.map(|x| x.to_string())),
                        ("size", m.size_bytes.map(size)),
                    ] {
                        if let Some(v) = v {
                            let _ = write!(line, ", {k} {v}");
                        }
                    }
                    let _ = write!(line, " [{}]", m.sources.join("+"));
                    if let Some(path) = &m.path {
                        let _ = write!(line, " {path}");
                    }
                    let _ = writeln!(out, "{line}");
                }
                if let Some(l) = &p.llm {
                    if let Some(k) = l.kv_bytes_per_token {
                        let _ = writeln!(out, "      KV per token: {k} bytes");
                    }
                    for seg in &l.segments {
                        let _ = writeln!(
                            out,
                            "      {}: {}{}",
                            seg.label,
                            size(seg.bytes),
                            if seg.exact { " (exact)" } else { " (estimate)" }
                        );
                    }
                    if let Some(sv) = &l.server {
                        let mut line = format!("      {} on port {}", sv.kind, sv.port);
                        for (k, v) in [
                            ("n_ctx", sv.n_ctx.map(|x| x.to_string())),
                            ("slots", sv.slots_total.map(|x| x.to_string())),
                            ("busy", sv.slots_busy.map(|x| x.to_string())),
                            (
                                "KV used",
                                sv.kv_cache_usage.map(|x| format!("{:.0}%", x * 100.0)),
                            ),
                            ("running", sv.requests_running.map(|x| format!("{x:.0}"))),
                            ("waiting", sv.requests_waiting.map(|x| format!("{x:.0}"))),
                            ("gen tok/s", sv.gen_tokens_per_s.map(|x| format!("{x:.1}"))),
                            (
                                "prompt tok/s",
                                sv.prompt_tokens_per_s.map(|x| format!("{x:.1}")),
                            ),
                            ("note", sv.note.clone()),
                            ("error", sv.error.clone()),
                        ] {
                            if let Some(v) = v {
                                let _ = write!(line, ", {k} {v}");
                            }
                        }
                        let _ = writeln!(out, "{line}");
                    }
                    for n in &l.notes {
                        let _ = writeln!(out, "      note: {n}");
                    }
                }
            }
        }
        if s.gpus.is_some() {
            for e in &s.errors {
                let _ = writeln!(out, "error: {e}");
            }
        }
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Activity, GIB, Model, Segment};

    #[test]
    fn status_lines() {
        let p = Process {
            pid: 7,
            name: "llama-server".into(),
            kind: "LLM".into(),
            vram_bytes: Some(8 * GIB),
            gpu_pct: Some(0.0),
            activity: Activity::Idle,
            models: vec![Model {
                name: "Bonsai".into(),
                quant: Some("Q4_K_M".into()),
                kind: Some("LLM".into()),
                ..Model::default()
            }],
            llm: Some(Llm {
                n_ctx: Some(32768),
                segments: vec![Segment {
                    label: "weights".into(),
                    bytes: 6 * GIB,
                    kind: "weights".into(),
                    exact: false,
                }],
                ..Llm::default()
            }),
            ..Process::default()
        };
        let snap = Snapshot {
            host: "h".into(),
            gpus: Some(vec![Gpu {
                name: Some("RTX".into()),
                verdict: "busy: x".into(),
                processes: vec![p],
                ..Gpu::default()
            }]),
            ..Snapshot::default()
        };
        let text = status(std::slice::from_ref(&snap));
        assert!(text.contains("7 llama-server LLM 8.00 GiB, 0% GPU, idle, Bonsai Q4_K_M, n_ctx 32768: weights 6.00 GiB (est.)"), "{text}");
        assert!(text.contains("verdict: busy: x"));

        // Owner and throughput appear when known.
        let mut with = snap.clone();
        {
            let p = &mut with.gpus.as_mut().unwrap()[0].processes[0];
            p.user = Some("svc-llm".into());
            p.llm.as_mut().unwrap().server = Some(Server {
                kind: "llama-server".into(),
                port: 8129,
                requests_running: Some(1.0),
                requests_waiting: Some(0.0),
                gen_tokens_per_s: Some(41.26),
                prompt_tokens_per_s: Some(0.0),
                ..Server::default()
            });
        }
        let text = status(&[with.clone()]);
        assert!(
            text.contains("7 llama-server (svc-llm) LLM 8.00 GiB"),
            "{text}"
        );
        assert!(
            text.contains("; gen 41.3 tok/s, prompt 0.0 tok/s, 1 running, 0 waiting"),
            "{text}"
        );
        // Metrics switched off is shown as a note.
        let sv = with.gpus.as_mut().unwrap()[0].processes[0]
            .llm
            .as_mut()
            .unwrap()
            .server
            .as_mut()
            .unwrap();
        *sv = Server {
            note: Some("/metrics is off on this server".into()),
            ..Server::default()
        };
        let text = status(&[with]);
        assert!(text.contains("; /metrics is off on this server"), "{text}");
        let down = Snapshot {
            host: "far".into(),
            source: crate::model::SampleSource::Serve,
            gpus: None,
            errors: vec!["timed out".into()],
            ..Snapshot::default()
        };
        assert_eq!(status(&[down]), "far (serve): unreachable: timed out\n");
    }
}
