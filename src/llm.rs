//! The estimated split of an LLM process's VRAM into weights, KV cache and compute, from the model
//! header and the launch flags, or exact from the runtime's own load log.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

use crate::gguf::GgufInfo;
use crate::model::{Llm, MIB, Segment, size};

/// Launch flags of llama.cpp's servers that change the VRAM split.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Flags {
    pub ctx: Option<u64>,
    /// Negative means all layers.
    pub ngl: Option<i64>,
    pub parallel: Option<u32>,
    pub ctk: Option<String>,
    pub ctv: Option<String>,
    pub port: Option<u16>,
    pub host: Option<String>,
    pub log_file: Option<String>,
}

/// Splits `--flag=value` into its parts; short flags never carry `=`.
fn split_arg(arg: &str) -> (&str, Option<&str>) {
    match arg.split_once('=') {
        Some((k, v)) if k.starts_with("--") => (k, Some(v)),
        _ => (arg, None),
    }
}

/// Every value given for one of `names`, in order.
pub fn flag_values<'a>(cmd: &'a [String], names: &[&str]) -> Vec<&'a str> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < cmd.len() {
        let (key, inline) = split_arg(&cmd[i]);
        if names.contains(&key) {
            match inline {
                Some(v) => out.push(v),
                None => {
                    if let Some(v) = cmd.get(i + 1) {
                        out.push(v.as_str());
                        i += 1;
                    }
                }
            }
        }
        i += 1;
    }
    out
}

fn last_flag<'a>(cmd: &'a [String], names: &[&str]) -> Option<&'a str> {
    flag_values(cmd, names).pop()
}

pub fn parse_flags(cmd: &[String]) -> Flags {
    let num = |names: &[&str]| last_flag(cmd, names).and_then(|v| v.parse::<u64>().ok());
    let ngl = last_flag(cmd, &["-ngl", "--n-gpu-layers", "--gpu-layers"]).and_then(|v| match v {
        "all" | "auto" => Some(-1),
        _ => v.parse::<i64>().ok(),
    });
    Flags {
        ctx: num(&["-c", "--ctx-size"]),
        ngl,
        parallel: num(&["-np", "--parallel"]).and_then(|n| u32::try_from(n).ok()),
        ctk: last_flag(cmd, &["-ctk", "--cache-type-k"]).map(str::to_lowercase),
        ctv: last_flag(cmd, &["-ctv", "--cache-type-v"]).map(str::to_lowercase),
        port: last_flag(cmd, &["--port"]).and_then(|v| v.parse().ok()),
        host: last_flag(cmd, &["--host"]).map(str::to_string),
        log_file: last_flag(cmd, &["--log-file"]).map(str::to_string),
    }
}

const SECRET_FLAGS: [&str; 2] = ["--api-key", "--api-key-file"];

/// The command line with API keys and key-file paths replaced by `***`.
pub fn redact_cmdline(cmd: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(cmd.len());
    let mut hide_next = false;
    for arg in cmd {
        if hide_next {
            out.push("***".to_string());
            hide_next = false;
            continue;
        }
        let (key, inline) = split_arg(arg);
        if SECRET_FLAGS.contains(&key) {
            if inline.is_some() {
                out.push(format!("{key}=***"));
            } else {
                out.push(key.to_string());
                hide_next = true;
            }
        } else {
            out.push(arg.clone());
        }
    }
    out
}

/// The first key given to `--api-key` (a comma list is allowed). `--api-key-file` is not read: its
/// path comes from another process, and opening it would read a file on that process's behalf.
pub fn api_key(cmd: &[String]) -> Option<String> {
    let list = last_flag(cmd, &["--api-key"])?;
    list.split(',')
        .map(str::trim)
        .find(|k| !k.is_empty())
        .map(str::to_string)
}

/// Bytes per element of a llama.cpp KV cache type.
pub fn kv_type_bytes(t: &str) -> Option<f64> {
    Some(match t {
        "f32" => 4.0,
        "f16" | "bf16" => 2.0,
        "q8_0" => 34.0 / 32.0,
        "q4_0" | "iq4_nl" => 18.0 / 32.0,
        "q4_1" => 20.0 / 32.0,
        "q5_0" => 22.0 / 32.0,
        "q5_1" => 24.0 / 32.0,
        _ => return None,
    })
}

/// Per-device buffer sizes from a llama.cpp load log: (device, kind, bytes), kind being weights,
/// kv or compute.
pub type LogBuffers = Vec<(String, &'static str, u64)>;

/// The last model load's `<device> <model|KV|compute> buffer size = N MiB` lines.
pub fn parse_load_log(text: &str) -> LogBuffers {
    let lines: Vec<&str> = text.lines().collect();
    let Some(last_model) = lines.iter().rposition(|l| l.contains("model buffer size")) else {
        return Vec::new();
    };
    let mut start = last_model;
    while start > 0 && lines[start - 1].contains("model buffer size") {
        start -= 1;
    }
    lines[start..]
        .iter()
        .filter_map(|l| parse_buffer_line(l))
        .collect()
}

fn parse_buffer_line(line: &str) -> Option<(String, &'static str, u64)> {
    let (head, tail) = line.split_once("buffer size")?;
    let words: Vec<&str> = head.split_whitespace().collect();
    let (kind_word, device) = match words.as_slice() {
        [.., dev, kind] => (*kind, dev.trim_end_matches(':')),
        _ => return None,
    };
    let kind = match kind_word {
        "model" => "weights",
        "KV" | "RS" => "kv",
        "compute" | "output" => "compute",
        _ => return None,
    };
    let value = tail.trim_start().strip_prefix('=')?.trim_start();
    let num: String = value
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    if !value[num.len()..].trim_start().starts_with("MiB") {
        return None;
    }
    let mib: f64 = num.parse().ok()?;
    Some((device.to_string(), kind, (mib * MIB as f64).round() as u64))
}

fn is_gpu_device(dev: &str) -> bool {
    let d = dev.to_uppercase();
    !(d.starts_with("CPU") || d.contains("HOST") || d.starts_with("MMAP"))
}

/// Reads the last 512 KiB of a log file written since the process started.
pub fn read_log_tail(path: &str, not_before: Option<f64>) -> Option<String> {
    let mut f = File::open(path).ok()?;
    let meta = f.metadata().ok()?;
    if let (Some(start), Ok(modified)) = (not_before, meta.modified()) {
        let secs = modified
            .duration_since(std::time::UNIX_EPOCH)
            .ok()?
            .as_secs_f64();
        if secs + 5.0 < start {
            return None;
        }
    }
    let len = meta.len();
    f.seek(SeekFrom::Start(len.saturating_sub(512 << 10)))
        .ok()?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf).ok()?;
    Some(String::from_utf8_lossy(&buf).into_owned())
}

/// One GGUF file a process has loaded, as the breakdown needs it.
pub struct LoadedGguf<'a> {
    pub info: &'a GgufInfo,
    pub label: String,
}

/// Inputs to the breakdown of one llama.cpp process.
pub struct LlamaInputs<'a> {
    pub ggufs: Vec<LoadedGguf<'a>>,
    pub flags: Flags,
    /// Measured VRAM of the process on this GPU.
    pub measured: Option<u64>,
    /// n_ctx reported by the server's /props.
    pub props_ctx: Option<u64>,
    pub log: Option<LogBuffers>,
}

const SIDE_KINDS: [&str; 2] = ["vision projector", "LoRA adapter"];

/// Weights, KV and compute for a llama.cpp process. Segments are estimates (`exact: false`) unless
/// the load log printed them.
pub fn llama_breakdown(inp: &LlamaInputs) -> Llm {
    let mut llm = Llm::default();
    let main = inp
        .ggufs
        .iter()
        .find(|g| g.info.kind() == "LLM" && g.info.n_layers().is_some());

    let ctk = inp.flags.ctk.clone().unwrap_or_else(|| "f16".into());
    let ctv = inp.flags.ctv.clone().unwrap_or_else(|| "f16".into());
    let kv_type = if ctk == ctv {
        ctk.clone()
    } else {
        format!("K {ctk}/V {ctv}")
    };
    if let Some(m) = main {
        match (kv_type_bytes(&ctk), kv_type_bytes(&ctv), m.info.kv_layout()) {
            (Some(kb), Some(vb), Some(layout)) => {
                llm.kv_bytes_per_token = Some(layout.bytes_per_token(kb, vb));
            }
            (None, _, _) | (_, None, _) => llm.notes.push(format!(
                "KV cache type {kv_type} is not known; KV not estimated."
            )),
            _ => {}
        }
    }

    llm.n_ctx = match inp.flags.ctx {
        Some(c) if c > 0 => {
            llm.notes.push(format!("n_ctx {c} from -c."));
            Some(c)
        }
        _ => match inp.props_ctx {
            Some(c) => {
                llm.notes.push(format!("n_ctx {c} from /props."));
                Some(c)
            }
            // `-c 0` means the model's own training context.
            None if inp.flags.ctx == Some(0) => main.and_then(|m| m.info.ctx_train()),
            None => None,
        },
    };

    if let Some(log) = inp.log.as_ref().filter(|l| !l.is_empty()) {
        log_segments(&mut llm, log, inp.measured);
    } else {
        estimate_segments(&mut llm, inp, main, &kv_type);
    }

    if let Some(m) = main {
        if m.info.has_recurrent_state() {
            llm.notes.push(
                "Hybrid model: its per-sequence recurrent state is not estimated and sits in compute + runtime."
                    .into(),
            );
        }
    }
    if inp.ggufs.is_empty() && inp.log.is_none() {
        llm.notes
            .push("No GGUF found mapped or on the command line; no split.".into());
    }
    llm
}

fn log_segments(llm: &mut Llm, log: &LogBuffers, measured: Option<u64>) {
    let mut acc = 0;
    for (kind, label) in [
        ("weights", "weights"),
        ("kv", "KV cache"),
        ("compute", "compute buffers"),
    ] {
        let gpu: Vec<&(String, &str, u64)> = log
            .iter()
            .filter(|(dev, k, _)| *k == kind && is_gpu_device(dev))
            .collect();
        let bytes: u64 = gpu.iter().map(|e| e.2).sum();
        if bytes > 0 {
            let mut devs: Vec<&str> = gpu.iter().map(|e| e.0.as_str()).collect();
            devs.sort_unstable();
            devs.dedup();
            llm.segments.push(Segment {
                label: format!("{label} ({})", devs.join(",")),
                bytes,
                kind: kind.into(),
                exact: true,
            });
            acc += bytes;
        }
    }
    if let Some(total) = measured.filter(|&t| t > acc) {
        llm.segments.push(Segment {
            label: "runtime and other".into(),
            bytes: total - acc,
            kind: "runtime".into(),
            exact: false,
        });
    }
    llm.notes
        .push("Weights, KV and compute are the runtime's own load-log numbers.".into());
}

fn estimate_segments(llm: &mut Llm, inp: &LlamaInputs, main: Option<&LoadedGguf>, kv_type: &str) {
    let mut weights = 0u64;
    for g in &inp.ggufs {
        let is_main = main.is_some_and(|m| std::ptr::eq(m.info, g.info));
        let bytes = if is_main {
            g.info.gpu_weight_bytes(inp.flags.ngl)
        } else if SIDE_KINDS.contains(&g.info.kind()) {
            g.info.tensor_bytes
        } else {
            g.info.gpu_weight_bytes(None)
        };
        if bytes == 0 {
            continue;
        }
        weights += bytes;
        llm.segments.push(Segment {
            label: format!("weights {}", g.label),
            bytes,
            kind: "weights".into(),
            exact: false,
        });
    }
    let kv = match (llm.kv_bytes_per_token, llm.n_ctx) {
        (Some(per), Some(ctx)) => Some(per * ctx),
        _ => None,
    };
    let swa = main.and_then(|m| m.info.sliding_window());
    let kv_label = |ctx: u64| {
        let bound = if swa.is_some() { ", upper bound" } else { "" };
        format!("KV cache ({ctx} ctx, {kv_type}{bound})")
    };
    let Some(total) = inp.measured else {
        if let (Some(kv), Some(ctx)) = (kv, llm.n_ctx) {
            llm.segments.push(Segment {
                label: kv_label(ctx),
                bytes: kv,
                kind: "kv".into(),
                exact: false,
            });
        }
        llm.notes.push(
            "The process's VRAM is not measured here; segments are estimates from the model file and flags."
                .into(),
        );
        return;
    };
    if weights > total {
        llm.notes.push(format!(
            "Weights need about {} but the process holds {}: partial offload, paging, or another GPU.",
            size(weights),
            size(total)
        ));
        return;
    }
    let rest = total - weights;
    match (kv, llm.n_ctx) {
        (Some(kv), Some(ctx)) if kv <= rest => {
            llm.segments.push(Segment {
                label: kv_label(ctx),
                bytes: kv,
                kind: "kv".into(),
                exact: false,
            });
            if let Some(w) = swa {
                llm.notes.push(format!(
                    "Sliding-window attention ({w} tokens): the real KV cache is smaller than this upper bound."
                ));
            }
            if rest > kv {
                llm.segments.push(Segment {
                    label: "compute + runtime".into(),
                    bytes: rest - kv,
                    kind: "compute".into(),
                    exact: false,
                });
            }
        }
        _ if rest > 0 => {
            if let Some(kv) = kv {
                llm.notes.push(format!(
                    "The KV estimate ({}) exceeds what is left after weights; shown as one segment.",
                    size(kv)
                ));
            }
            llm.segments.push(Segment {
                label: "KV + compute + runtime".into(),
                bytes: rest,
                kind: "unknown".into(),
                exact: false,
            });
        }
        _ => {}
    }
}

/// Parses vLLM's human-readable byte counts: `2G` is 2 GiB, `2g` is 2e9, plain digits are bytes.
pub fn parse_vllm_bytes(s: &str) -> Option<u64> {
    let s = s.trim();
    let split = s
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(s.len());
    let (num, unit) = s.split_at(split);
    let n: f64 = num.parse().ok()?;
    let mult: f64 = match unit {
        "" => 1.0,
        "k" => 1e3,
        "m" => 1e6,
        "g" => 1e9,
        "t" => 1e12,
        "K" => 1024.0,
        "M" => 1024.0 * 1024.0,
        "G" => 1024.0 * 1024.0 * 1024.0,
        "T" => 1024.0 * 1024.0 * 1024.0 * 1024.0,
        _ => return None,
    };
    Some((n * mult).round() as u64)
}

/// vLLM's split: weights from the safetensors files, KV from `--kv-cache-memory-bytes` when given.
pub fn vllm_breakdown(
    weights: Option<u64>,
    kv: Option<u64>,
    n_ctx: Option<u64>,
    measured: Option<u64>,
) -> Llm {
    let mut llm = Llm {
        n_ctx,
        ..Llm::default()
    };
    if let Some(w) = weights {
        llm.segments.push(Segment {
            label: "weights (safetensors size)".into(),
            bytes: w,
            kind: "weights".into(),
            exact: false,
        });
    }
    if let Some(k) = kv {
        llm.segments.push(Segment {
            label: "KV cache (--kv-cache-memory-bytes)".into(),
            bytes: k,
            kind: "kv".into(),
            exact: false,
        });
    }
    let used = weights.unwrap_or(0) + kv.unwrap_or(0);
    if let (Some(total), Some(_)) = (measured, weights) {
        if total >= used {
            let (label, kind) = if kv.is_some() {
                ("compute + runtime", "compute")
            } else {
                ("KV + compute + runtime", "unknown")
            };
            llm.segments.push(Segment {
                label: label.into(),
                bytes: total - used,
                kind: kind.into(),
                exact: false,
            });
        } else {
            llm.notes.push(format!(
                "Weights and KV estimates ({}) exceed the measured {}.",
                size(used),
                size(total)
            ));
        }
    }
    llm
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::testutil::{Builder, V};

    fn args(s: &str) -> Vec<String> {
        s.split_whitespace().map(str::to_string).collect()
    }

    #[test]
    fn flags_short_long_and_inline() {
        let f = parse_flags(&args(
            "llama-server -m a.gguf -c 32768 -ngl 99 -np 2 -ctk q8_0 --cache-type-v=q4_0 --port 8129 --host 127.0.0.1 --log-file /tmp/l.log",
        ));
        assert_eq!(f.ctx, Some(32768));
        assert_eq!(f.ngl, Some(99));
        assert_eq!(f.parallel, Some(2));
        assert_eq!(f.ctk.as_deref(), Some("q8_0"));
        assert_eq!(f.ctv.as_deref(), Some("q4_0"));
        assert_eq!(f.port, Some(8129));
        assert_eq!(f.host.as_deref(), Some("127.0.0.1"));
        assert_eq!(f.log_file.as_deref(), Some("/tmp/l.log"));
        assert_eq!(parse_flags(&args("x --n-gpu-layers all")).ngl, Some(-1));
        assert_eq!(parse_flags(&args("x --ctx-size=8192")).ctx, Some(8192));
        assert_eq!(parse_flags(&args("x -c")).ctx, None);
        assert_eq!(parse_flags(&args("x")), Flags::default());
    }

    #[test]
    fn flag_values_take_the_next_argument_and_the_last_wins() {
        let cmd = args("x -m a.gguf -c 10 -c 20 --model=b.gguf");
        assert_eq!(
            flag_values(&cmd, &["-m", "--model"]),
            vec!["a.gguf", "b.gguf"]
        );
        assert_eq!(parse_flags(&cmd).ctx, Some(20));
        // A value is consumed, never read again as a flag.
        assert_eq!(flag_values(&args("x -c -c 5"), &["-c"]), vec!["-c"]);
    }

    #[test]
    fn api_key_redaction_and_extraction() {
        let cmd = args("llama-server --api-key s3cret,other --port 1 --api-key-file /k");
        assert_eq!(
            redact_cmdline(&cmd),
            args("llama-server --api-key *** --port 1 --api-key-file ***")
        );
        assert_eq!(api_key(&cmd).as_deref(), Some("s3cret"));
        let inline = args("llama-server --api-key=s3cret");
        assert_eq!(redact_cmdline(&inline), args("llama-server --api-key=***"));
        assert_eq!(api_key(&inline).as_deref(), Some("s3cret"));
        assert_eq!(api_key(&args("llama-server --api-key-file /k")), None);
        let trailing = args("llama-server --api-key");
        assert_eq!(redact_cmdline(&trailing), args("llama-server --api-key"));
        let joined = redact_cmdline(&cmd).join(" ");
        assert!(!joined.contains("s3cret") && !joined.contains("/k"));
    }

    #[test]
    fn kv_type_sizes() {
        assert_eq!(kv_type_bytes("f16"), Some(2.0));
        assert_eq!(kv_type_bytes("q8_0"), Some(34.0 / 32.0));
        assert_eq!(kv_type_bytes("iq4_nl"), Some(18.0 / 32.0));
        assert_eq!(kv_type_bytes("q9"), None);
    }

    #[test]
    fn load_log_takes_the_last_load() {
        let log = "\
load_tensors: CUDA0 model buffer size = 100.00 MiB
llama_kv_cache: CUDA0 KV buffer size = 50.00 MiB
reload
load_tensors:   CPU_Mapped model buffer size =   10.00 MiB
load_tensors:        CUDA0 model buffer size =  4403.49 MiB
llama_kv_cache:      CUDA0 KV buffer size =  1152.00 MiB
llama_context:      CUDA0 compute buffer size =   300.00 MiB
llama_context:  CUDA_Host compute buffer size =    20.00 MiB
";
        let b = parse_load_log(log);
        assert_eq!(b.len(), 5);
        assert_eq!(b[0], ("CPU_Mapped".to_string(), "weights", 10 * MIB));
        assert_eq!(b[1].2, (4403.49 * MIB as f64).round() as u64);
        assert_eq!(b[2], ("CUDA0".to_string(), "kv", 1152 * MIB));
        assert!(parse_load_log("nothing here").is_empty());
    }

    fn model() -> GgufInfo {
        let mut b = Builder::new(3);
        b.kv = vec![
            ("general.architecture", V::Str("llama")),
            ("llama.block_count", V::U32(2)),
            ("llama.context_length", V::U32(4096)),
            ("llama.embedding_length", V::U32(64)),
            ("llama.attention.head_count", V::U32(8)),
            ("llama.attention.head_count_kv", V::U32(2)),
        ];
        b.tensors = vec![
            ("token_embd.weight", 1, 1000),
            ("blk.0.w", 1, 3000),
            ("blk.1.w", 1, 3000),
            ("output.weight", 1, 1000),
        ];
        let bytes = b.build();
        let len = bytes.len() as u64;
        crate::gguf::parse(std::io::Cursor::new(bytes), len).unwrap()
    }

    fn inputs<'a>(g: &'a GgufInfo, cmd: &str, measured: Option<u64>) -> LlamaInputs<'a> {
        LlamaInputs {
            ggufs: vec![LoadedGguf {
                info: g,
                label: "m".into(),
            }],
            flags: parse_flags(&args(cmd)),
            measured,
            props_ctx: None,
            log: None,
        }
    }

    #[test]
    fn breakdown_weights_kv_and_rest() {
        let g = model();
        // KV per token: 2 layers * 2 heads * 16 elements * 2 bytes = 128
        let llm = llama_breakdown(&inputs(&g, "x -c 10", Some(10_000)));
        assert_eq!(llm.kv_bytes_per_token, Some(128));
        assert_eq!(llm.n_ctx, Some(10));
        let kinds: Vec<(&str, u64)> = llm
            .segments
            .iter()
            .map(|s| (s.kind.as_str(), s.bytes))
            .collect();
        assert_eq!(
            kinds,
            vec![
                ("weights", 7000),
                ("kv", 1280),
                ("compute", 10_000 - 7000 - 1280)
            ]
        );
        assert!(llm.segments.iter().all(|s| !s.exact));
    }

    #[test]
    fn breakdown_folds_kv_when_it_does_not_fit() {
        let g = model();
        let llm = llama_breakdown(&inputs(&g, "x -c 100", Some(8000)));
        let kinds: Vec<&str> = llm.segments.iter().map(|s| s.kind.as_str()).collect();
        assert_eq!(kinds, vec!["weights", "unknown"]);
        assert_eq!(llm.segments[1].bytes, 1000);
    }

    #[test]
    fn breakdown_mixed_cache_types_and_partial_offload() {
        let g = model();
        let llm = llama_breakdown(&inputs(&g, "x -c 10 -ctk q8_0 -ctv f16 -ngl 1", Some(9000)));
        // per head: 8 * 34/32 + 8 * 2 = 24.5; 4 heads = 98
        assert_eq!(llm.kv_bytes_per_token, Some(98));
        assert_eq!(llm.segments[0].bytes, 3000);
        assert!(llm.segments[1].label.contains("K q8_0/V f16"));
    }

    #[test]
    fn breakdown_ctx_from_props_and_unknown_total() {
        let g = model();
        let mut inp = inputs(&g, "x", None);
        inp.props_ctx = Some(20);
        let llm = llama_breakdown(&inp);
        assert_eq!(llm.n_ctx, Some(20));
        let kinds: Vec<&str> = llm.segments.iter().map(|s| s.kind.as_str()).collect();
        assert_eq!(kinds, vec!["weights", "kv"]);
        let llm = llama_breakdown(&inputs(&g, "x -c 0", None));
        assert_eq!(llm.n_ctx, Some(4096));
    }

    #[test]
    fn breakdown_from_log_is_exact() {
        let g = model();
        let mut inp = inputs(&g, "x -c 10", Some(2000 * MIB));
        inp.log = Some(parse_load_log(
            "CUDA0 model buffer size = 1000.00 MiB\nCUDA0 KV buffer size = 500.00 MiB\nCUDA0 compute buffer size = 100.00 MiB\nCPU compute buffer size = 9.00 MiB",
        ));
        let llm = llama_breakdown(&inp);
        let got: Vec<(&str, bool)> = llm
            .segments
            .iter()
            .map(|s| (s.kind.as_str(), s.exact))
            .collect();
        assert_eq!(
            got,
            vec![
                ("weights", true),
                ("kv", true),
                ("compute", true),
                ("runtime", false)
            ]
        );
        assert_eq!(llm.segments[3].bytes, 400 * MIB);
    }

    #[test]
    fn vllm_bytes_and_split() {
        assert_eq!(parse_vllm_bytes("2G"), Some(2 << 30));
        assert_eq!(parse_vllm_bytes("2g"), Some(2_000_000_000));
        assert_eq!(parse_vllm_bytes("1.5K"), Some(1536));
        assert_eq!(parse_vllm_bytes("100"), Some(100));
        assert_eq!(parse_vllm_bytes("2X"), None);
        let llm = vllm_breakdown(Some(100), Some(50), Some(10), Some(200));
        let got: Vec<(&str, u64)> = llm
            .segments
            .iter()
            .map(|s| (s.kind.as_str(), s.bytes))
            .collect();
        assert_eq!(got, vec![("weights", 100), ("kv", 50), ("compute", 50)]);
        let llm = vllm_breakdown(Some(100), None, None, Some(200));
        assert_eq!(llm.segments[1].kind, "unknown");
    }
}
