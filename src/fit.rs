//! The fit check: would a GGUF model at a given context fit in each GPU's free memory, and what is
//! the largest context that does. An estimate from the file header with the same formulas as the
//! live breakdown (`gguf` and `llm`), plus a fixed allowance for compute buffers and the CUDA context.

use std::fmt::Write;

use serde::Serialize;

use crate::gguf::GgufInfo;
use crate::llm::kv_type_bytes;
use crate::model::{Gpu, MIB, Process, SampleSource, Snapshot, gib, size};

/// Allowance for what the header cannot give: llama.cpp's compute buffers (they grow with the
/// batch size, 512 tokens by default) and the CUDA context, which is a few hundred MiB per process.
/// A fixed amount, so the whole figure is an estimate; the live `status` of a running server shows
/// the real "compute + runtime" remainder for comparison.
pub const COMPUTE_ALLOWANCE_MIB: u64 = 1024;

/// The largest context is given in multiples of this many tokens.
pub const CTX_STEP: u64 = 256;

/// What the command line asked for.
#[derive(Debug, Clone, PartialEq)]
pub struct Request {
    pub ctx: u64,
    /// Layers on the GPU; `None` or negative means all.
    pub ngl: Option<i64>,
    pub ctk: String,
    pub ctv: String,
    /// Parallel slots; llama.cpp shares `ctx` between them.
    pub np: u32,
}

/// What a model costs on a GPU whatever the context: weights, KV per token and the allowance.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Cost {
    pub model: String,
    pub path: String,
    pub arch: Option<String>,
    pub ngl: Option<i64>,
    pub kv_type: String,
    pub weights_bytes: u64,
    pub kv_bytes_per_token: u64,
    pub compute_allowance_bytes: u64,
    /// The context the model was trained for.
    pub ctx_train: Option<u64>,
    /// Always true: no part of this is measured.
    pub estimated: bool,
    pub notes: Vec<String>,
}

/// The estimated GPU memory of one model, loaded as requested.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Estimate {
    pub ctx: u64,
    pub np: u32,
    pub ctx_per_slot: u64,
    pub kv_bytes: u64,
    pub total_bytes: u64,
    #[serde(flatten)]
    pub cost: Cost,
}

/// Weights, KV per token and notes for a model with the given offload and cache types.
pub fn cost(
    info: &GgufInfo,
    path: &str,
    ngl: Option<i64>,
    ctk: &str,
    ctv: &str,
) -> Result<Cost, String> {
    if info.kind() != "LLM" || info.n_layers().is_none() {
        return Err(format!(
            "{path} is a {} file, not an LLM with a block count; the fit check needs an LLM GGUF",
            info.kind()
        ));
    }
    let (ctk, ctv) = (ctk.to_lowercase(), ctv.to_lowercase());
    let (Some(kb), Some(vb)) = (kv_type_bytes(&ctk), kv_type_bytes(&ctv)) else {
        return Err(format!(
            "KV cache type {ctk}/{ctv} is not known (f32, f16, bf16, q8_0, q4_0, q4_1, q5_0, q5_1, iq4_nl)"
        ));
    };
    let layout = info
        .kv_layout()
        .ok_or("the GGUF header lacks the attention sizes the KV estimate needs")?;
    let kv_type = if ctk == ctv {
        ctk.clone()
    } else {
        format!("K {ctk}/V {ctv}")
    };

    let mut notes = vec![format!(
        "An estimate: weights from the tensor table, KV from the header layout, and a fixed {COMPUTE_ALLOWANCE_MIB} MiB for compute buffers and the CUDA context."
    )];
    if let Some(n) = ngl.filter(|&n| n >= 0) {
        let layers = u64::from(info.n_layers().unwrap_or(0));
        if (n as u64) < layers {
            notes.push(format!(
                "Only {n} of {layers} layers are offloaded; KV is counted for all layers, an upper bound."
            ));
        }
    }
    if let Some(w) = info.sliding_window() {
        notes.push(format!(
            "Sliding-window attention ({w} tokens): the real KV cache can be smaller than this upper bound."
        ));
    }
    if info.has_recurrent_state() {
        notes.push(
            "Hybrid model: its per-sequence recurrent state is not estimated; the allowance has to cover it."
                .into(),
        );
    }
    Ok(Cost {
        model: crate::detect::gguf_display_name(
            path,
            info.name(),
            crate::gguf::quant_label(info, path).as_deref(),
        ),
        path: path.to_string(),
        arch: info.arch().map(str::to_string),
        ngl,
        kv_type,
        weights_bytes: info.gpu_weight_bytes(ngl),
        kv_bytes_per_token: layout.bytes_per_token(kb, vb),
        compute_allowance_bytes: COMPUTE_ALLOWANCE_MIB * MIB,
        ctx_train: info.ctx_train().filter(|&t| t > 0),
        estimated: true,
        notes,
    })
}

pub fn estimate(info: &GgufInfo, path: &str, req: &Request) -> Result<Estimate, String> {
    if req.ctx == 0 {
        return Err("--ctx must be at least 1".into());
    }
    if req.np == 0 {
        return Err("--np must be at least 1".into());
    }
    let mut cost = cost(info, path, req.ngl, &req.ctk, &req.ctv)?;
    let kv = cost.kv_bytes_per_token.saturating_mul(req.ctx);
    if req.np > 1 {
        cost.notes.push(format!(
            "{} slots share {} tokens of context, {} each; KV is the same total.",
            req.np,
            req.ctx,
            req.ctx / u64::from(req.np)
        ));
    }
    Ok(Estimate {
        ctx: req.ctx,
        np: req.np,
        ctx_per_slot: req.ctx / u64::from(req.np),
        kv_bytes: kv,
        total_bytes: cost
            .weights_bytes
            .saturating_add(kv)
            .saturating_add(cost.compute_allowance_bytes),
        cost,
    })
}

/// One GPU's answer.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GpuFit {
    pub index: u32,
    pub name: Option<String>,
    pub mem_total: Option<u64>,
    pub mem_used: Option<u64>,
    /// `mem_total - mem_used`.
    pub mem_free: Option<u64>,
    /// `None` when the GPU's memory is not known.
    pub fits: Option<bool>,
    /// Free memory minus the estimate; negative when it does not fit.
    pub headroom_bytes: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct HostFit {
    pub host: String,
    pub source: SampleSource,
    /// Why there are no GPUs, for a host that did not answer.
    pub error: Option<String>,
    pub gpus: Vec<GpuFit>,
}

/// `mem_total - mem_used`, never below zero.
fn free_memory(g: &Gpu) -> Option<u64> {
    match (g.mem_total, g.mem_used) {
        (Some(t), Some(u)) => Some(t.saturating_sub(u)),
        _ => None,
    }
}

/// Why a host has no GPUs to judge.
fn unreachable_reason(snap: &Snapshot) -> String {
    snap.errors
        .first()
        .cloned()
        .unwrap_or_else(|| "no answer".into())
}

pub fn assess(est: &Estimate, snap: &Snapshot) -> HostFit {
    let Some(gpus) = &snap.gpus else {
        return HostFit {
            host: snap.host.clone(),
            source: snap.source,
            error: Some(unreachable_reason(snap)),
            gpus: Vec::new(),
        };
    };
    let rows = gpus
        .iter()
        .map(|g| {
            let free = free_memory(g);
            let headroom = free.map(|f| i128::from(f) - i128::from(est.total_bytes));
            GpuFit {
                index: g.index,
                name: g.name.clone(),
                mem_total: g.mem_total,
                mem_used: g.mem_used,
                mem_free: free,
                fits: headroom.map(|h| h >= 0),
                headroom_bytes: headroom
                    .map(|h| h.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64),
            }
        })
        .collect();
    HostFit {
        host: snap.host.clone(),
        source: snap.source,
        error: None,
        gpus: rows,
    }
}

/// Signed GiB or MiB for a headroom.
fn signed(bytes: i64) -> String {
    let sign = if bytes < 0 { "-" } else { "" };
    format!("{sign}{}", size(bytes.unsigned_abs()))
}

fn ngl_label(ngl: Option<i64>) -> String {
    match ngl {
        Some(n) if n >= 0 => n.to_string(),
        _ => "all".into(),
    }
}

pub fn report(est: &Estimate, hosts: &[HostFit]) -> String {
    let mut out = String::new();
    let slots = if est.np > 1 {
        format!(", {} slots of {} tokens", est.np, est.ctx_per_slot)
    } else {
        String::new()
    };
    let _ = writeln!(
        out,
        "{}: ctx {}{slots}, ngl {}, KV {}",
        est.cost.model,
        est.ctx,
        ngl_label(est.cost.ngl),
        est.cost.kv_type
    );
    let _ = writeln!(
        out,
        "needs about {} (estimate): weights {} + KV {} + compute and runtime allowance {}",
        gib(est.total_bytes),
        gib(est.cost.weights_bytes),
        gib(est.kv_bytes),
        gib(est.cost.compute_allowance_bytes)
    );
    for h in hosts {
        let _ = writeln!(out, "{} ({})", h.host, h.source);
        if let Some(e) = &h.error {
            let _ = writeln!(out, "  unreachable: {e}");
            continue;
        }
        for g in &h.gpus {
            let name = g.name.as_deref().unwrap_or("?");
            let (Some(free), Some(headroom), Some(fits)) = (g.mem_free, g.headroom_bytes, g.fits)
            else {
                let _ = writeln!(out, "  GPU {} {name}: memory not known", g.index);
                continue;
            };
            let total = g
                .mem_total
                .map_or_else(String::new, |t| format!(" of {}", gib(t)));
            let verdict = if fits {
                format!("fits, headroom {}", signed(headroom))
            } else {
                format!("does not fit, short by {}", signed(-headroom))
            };
            let _ = writeln!(
                out,
                "  GPU {} {name}: {verdict} (free {}{total}, needs {})",
                g.index,
                gib(free),
                gib(est.total_bytes)
            );
        }
    }
    for n in &est.cost.notes {
        let _ = writeln!(out, "note: {n}");
    }
    let _ = writeln!(
        out,
        "note: free memory is what is unused now; a model already loaded on that GPU counts as used. Each GPU is judged alone, not as a split across GPUs."
    );
    out
}

#[derive(Serialize)]
pub struct Output<'a> {
    pub estimate: &'a Estimate,
    pub hosts: &'a [HostFit],
}

/// What limits the context a GPU can hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Limit {
    /// The memory left after weights and the allowance.
    #[serde(rename = "memory")]
    Memory,
    /// The model's training context: more fits, but the model was not trained past it.
    #[serde(rename = "training context")]
    TrainingContext,
}

/// The largest context for a memory budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaxCtx {
    /// Tokens, a multiple of `CTX_STEP` unless the training context caps it.
    pub tokens: u64,
    /// What memory alone allows, in the same steps.
    pub memory_tokens: u64,
    pub limit: Limit,
}

/// `(available - weights - allowance) / KV per token`, rounded down to a multiple of `CTX_STEP` and
/// capped at the training context. Nothing fits below the weights and the allowance: 0 tokens.
pub fn max_ctx(available: u64, cost: &Cost) -> MaxCtx {
    let fixed = cost
        .weights_bytes
        .saturating_add(cost.compute_allowance_bytes);
    let spare = available.saturating_sub(fixed);
    let memory_tokens = spare / cost.kv_bytes_per_token.max(1) / CTX_STEP * CTX_STEP;
    match cost.ctx_train {
        Some(t) if memory_tokens > t => MaxCtx {
            tokens: t,
            memory_tokens,
            limit: Limit::TrainingContext,
        },
        _ => MaxCtx {
            tokens: memory_tokens,
            memory_tokens,
            limit: Limit::Memory,
        },
    }
}

/// A process that serves a model, whose memory `--replace` counts as free.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Replaced {
    pub pid: u32,
    pub name: String,
    pub vram_bytes: Option<u64>,
}

/// A model server: a process with a runtime server (`llm.server`) or one that holds a model file
/// of an LLM, embedding or speech model. A job that merely maps a weights file (a training run) is
/// not one: swapping out what is loaded does not mean stopping someone's job.
fn is_model_server(p: &Process) -> bool {
    p.llm.as_ref().is_some_and(|l| l.server.is_some())
        || matches!(p.kind.as_str(), "LLM" | "embedding" | "speech")
}

/// One GPU's largest context.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GpuCapacity {
    pub index: u32,
    pub name: Option<String>,
    pub mem_total: Option<u64>,
    pub mem_used: Option<u64>,
    /// `mem_total - mem_used`.
    pub mem_free: Option<u64>,
    /// With `--replace`: the model servers on this GPU counted as free (empty otherwise).
    pub replaced: Vec<Replaced>,
    /// Free memory plus what `--replace` counts as free.
    pub available_bytes: Option<u64>,
    /// `None` when the GPU's memory is not known; 0 when not even weights, the allowance and one
    /// step of context fit.
    pub max_ctx: Option<u64>,
    /// `max_ctx` divided between the `--np` slots.
    pub max_ctx_per_slot: Option<u64>,
    pub limited_by: Option<Limit>,
    /// What memory alone allows, given when the training context is lower.
    pub memory_max_ctx: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct HostCapacity {
    pub host: String,
    pub source: SampleSource,
    pub error: Option<String>,
    pub gpus: Vec<GpuCapacity>,
}

/// The largest context each GPU of a host can hold for `cost`, counting the memory of the model
/// servers on it as free when `replace` is set.
pub fn capacity(cost: &Cost, np: u32, snap: &Snapshot, replace: bool) -> HostCapacity {
    let Some(gpus) = &snap.gpus else {
        return HostCapacity {
            host: snap.host.clone(),
            source: snap.source,
            error: Some(unreachable_reason(snap)),
            gpus: Vec::new(),
        };
    };
    let rows = gpus
        .iter()
        .map(|g| {
            let free = free_memory(g);
            let replaced: Vec<Replaced> = if replace {
                g.processes
                    .iter()
                    .filter(|p| is_model_server(p))
                    .map(|p| Replaced {
                        pid: p.pid,
                        name: p.name.clone(),
                        vram_bytes: p.vram_bytes,
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let freed: u64 = replaced.iter().filter_map(|r| r.vram_bytes).sum();
            let available = free.map(|f| f.saturating_add(freed));
            let found = available.map(|a| max_ctx(a, cost));
            GpuCapacity {
                index: g.index,
                name: g.name.clone(),
                mem_total: g.mem_total,
                mem_used: g.mem_used,
                mem_free: free,
                replaced,
                available_bytes: available,
                max_ctx: found.map(|m| m.tokens),
                max_ctx_per_slot: found.map(|m| m.tokens / u64::from(np.max(1))),
                limited_by: found.map(|m| m.limit),
                memory_max_ctx: found
                    .filter(|m| m.limit == Limit::TrainingContext)
                    .map(|m| m.memory_tokens),
            }
        })
        .collect();
    HostCapacity {
        host: snap.host.clone(),
        source: snap.source,
        error: None,
        gpus: rows,
    }
}

/// The text `fit --max-ctx` prints.
pub fn capacity_report(cost: &Cost, np: u32, replace: bool, hosts: &[HostCapacity]) -> String {
    let mut out = String::new();
    let slots = if np > 1 {
        format!(", {np} slots")
    } else {
        String::new()
    };
    let fixed = cost
        .weights_bytes
        .saturating_add(cost.compute_allowance_bytes);
    let _ = writeln!(
        out,
        "{}: largest context per GPU, ngl {}, KV {}{slots}",
        cost.model,
        ngl_label(cost.ngl),
        cost.kv_type
    );
    let _ = writeln!(
        out,
        "needs about {} (estimate) before any context: weights {} + compute and runtime allowance {}; KV {} bytes per token",
        gib(fixed),
        gib(cost.weights_bytes),
        gib(cost.compute_allowance_bytes),
        cost.kv_bytes_per_token
    );
    for h in hosts {
        let _ = writeln!(out, "{} ({})", h.host, h.source);
        if let Some(e) = &h.error {
            let _ = writeln!(out, "  unreachable: {e}");
            continue;
        }
        for g in &h.gpus {
            let name = g.name.as_deref().unwrap_or("?");
            let (Some(free), Some(available), Some(max)) =
                (g.mem_free, g.available_bytes, g.max_ctx)
            else {
                let _ = writeln!(out, "  GPU {} {name}: memory not known", g.index);
                continue;
            };
            let mut avail = format!("available {}", gib(available));
            if replace {
                let freed: u64 = g.replaced.iter().filter_map(|r| r.vram_bytes).sum();
                let _ = write!(avail, " = free {} + {} replaced", gib(free), gib(freed));
                if !g.replaced.is_empty() {
                    let who: Vec<String> = g
                        .replaced
                        .iter()
                        .map(|r| format!("{} pid {}", r.name, r.pid))
                        .collect();
                    let _ = write!(avail, " ({})", who.join(", "));
                }
            }
            let per_slot = match g.max_ctx_per_slot {
                Some(s) if np > 1 => format!(", {s} per slot"),
                _ => String::new(),
            };
            let line = match (g.limited_by, g.memory_max_ctx) {
                _ if max == 0 => format!(
                    "no context fits: weights and allowance need {}, {avail}",
                    gib(fixed)
                ),
                (Some(Limit::TrainingContext), Some(mem)) => format!(
                    "max ctx {max}{per_slot}, capped at the model's training context (memory would allow {mem}); {avail}"
                ),
                _ => format!("max ctx {max}{per_slot}, limited by memory; {avail}"),
            };
            let _ = writeln!(out, "  GPU {} {name}: {line}", g.index);
        }
    }
    for n in &cost.notes {
        let _ = writeln!(out, "note: {n}");
    }
    if cost.notes.iter().any(|n| n.starts_with("Sliding-window")) {
        let _ = writeln!(
            out,
            "note: with sliding-window attention the KV estimate is an upper bound, so each maximum above is a lower bound: the real one can be larger."
        );
    }
    let tail = if replace {
        "--replace counts the memory of model servers (a process with a runtime server, or one holding an LLM, embedding or speech model) as free; other processes stay."
    } else {
        "A model already loaded on a GPU counts as used (see --replace)."
    };
    let _ = writeln!(
        out,
        "note: contexts are rounded down to a multiple of {CTX_STEP}; each GPU is judged alone, not as a split across GPUs. {tail}"
    );
    out
}

#[derive(Serialize)]
pub struct CapacityOutput<'a> {
    pub model: &'a Cost,
    pub np: u32,
    pub replace: bool,
    pub hosts: &'a [HostCapacity],
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::testutil::{Builder, V};
    use crate::model::{Llm, Server};

    /// 2 layers, 2 KV heads of 8 + 8 elements: 128 bytes of f16 KV per token. Weights: layers
    /// 3000 each, token embedding 1000, output 1000 (not counted unless ngl exceeds the layers).
    fn model() -> GgufInfo {
        model_with(Vec::new())
    }

    fn model_with(extra: Vec<(&'static str, V)>) -> GgufInfo {
        let mut b = Builder::new(3);
        b.kv = vec![
            ("general.architecture", V::Str("llama")),
            ("general.name", V::Str("Tiny")),
            ("llama.block_count", V::U32(2)),
            ("llama.context_length", V::U32(4096)),
            ("llama.embedding_length", V::U32(64)),
            ("llama.attention.head_count", V::U32(8)),
            ("llama.attention.head_count_kv", V::U32(2)),
        ];
        b.kv.extend(extra);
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

    fn req(ctx: u64) -> Request {
        Request {
            ctx,
            ngl: None,
            ctk: "f16".into(),
            ctv: "f16".into(),
            np: 1,
        }
    }

    #[test]
    fn fit_arithmetic_on_a_synthetic_gguf() {
        let g = model();
        let e = estimate(&g, "/m/tiny.gguf", &req(1_000_000)).unwrap();
        assert_eq!(e.cost.weights_bytes, 3000 + 3000 + 1000);
        assert_eq!(e.cost.kv_bytes_per_token, 128);
        assert_eq!(e.kv_bytes, 128_000_000);
        assert_eq!(e.cost.compute_allowance_bytes, COMPUTE_ALLOWANCE_MIB * MIB);
        assert_eq!(
            e.total_bytes,
            7000 + 128_000_000 + COMPUTE_ALLOWANCE_MIB * MIB
        );
        assert!(e.cost.estimated);
        assert_eq!(e.cost.ctx_train, Some(4096));

        // q8_0 K and q4_0 V: 2 layers * 2 heads * (8 * 34/32 + 8 * 18/32) = 4 * 13 = 52.
        let mixed = estimate(
            &g,
            "/m/tiny.gguf",
            &Request {
                ctk: "Q8_0".into(),
                ctv: "q4_0".into(),
                ..req(10)
            },
        )
        .unwrap();
        assert_eq!(mixed.cost.kv_bytes_per_token, 52);
        assert_eq!(mixed.cost.kv_type, "K q8_0/V q4_0");

        // Offloading one layer drops the other layer and the output from the weights.
        let partial = estimate(
            &g,
            "/m/tiny.gguf",
            &Request {
                ngl: Some(1),
                ..req(10)
            },
        )
        .unwrap();
        assert_eq!(partial.cost.weights_bytes, 3000);
        assert!(
            partial
                .cost
                .notes
                .iter()
                .any(|n| n.contains("1 of 2 layers"))
        );

        let slots = estimate(&g, "/m/tiny.gguf", &Request { np: 2, ..req(10) }).unwrap();
        assert_eq!(slots.ctx_per_slot, 5);
        assert_eq!(slots.kv_bytes, 1280);
    }

    #[test]
    fn the_estimate_json_keeps_its_flat_shape() {
        let e = estimate(&model(), "/m/tiny.gguf", &req(10)).unwrap();
        let v: serde_json::Value = serde_json::to_value(&e).unwrap();
        for key in [
            "model",
            "path",
            "arch",
            "ctx",
            "np",
            "ctx_per_slot",
            "ngl",
            "kv_type",
            "weights_bytes",
            "kv_bytes_per_token",
            "kv_bytes",
            "compute_allowance_bytes",
            "total_bytes",
            "estimated",
            "notes",
        ] {
            assert!(v.get(key).is_some(), "{key}");
        }
    }

    #[test]
    fn bad_requests_are_refused() {
        let g = model();
        assert!(estimate(&g, "x", &req(0)).is_err());
        assert!(estimate(&g, "x", &Request { np: 0, ..req(1) }).is_err());
        let bad = Request {
            ctk: "q9".into(),
            ..req(1)
        };
        assert!(estimate(&g, "x", &bad).unwrap_err().contains("q9"));
        assert!(estimate(&GgufInfo::default(), "x", &req(1)).is_err());
    }

    fn snap(gpus: Vec<(u32, u64, u64)>) -> Snapshot {
        Snapshot {
            host: "h".into(),
            gpus: Some(
                gpus.into_iter()
                    .map(|(index, total, used)| Gpu {
                        index,
                        name: Some(format!("gpu{index}")),
                        mem_total: Some(total * MIB),
                        mem_used: Some(used * MIB),
                        ..Gpu::default()
                    })
                    .collect(),
            ),
            ..Snapshot::default()
        }
    }

    #[test]
    fn per_gpu_verdicts_and_headroom() {
        let g = model();
        let e = estimate(&g, "/m/tiny.gguf", &req(1_000_000)).unwrap();
        let need = e.total_bytes;
        // Free memory of at least the estimate fits.
        let fits = assess(&e, &snap(vec![(0, 20_000, 20_000 - need.div_ceil(MIB))]));
        let row = &fits.gpus[0];
        assert_eq!(row.fits, Some(true));
        assert!(row.headroom_bytes.unwrap() >= 0);
        let tight = assess(&e, &snap(vec![(1, 1024, 100)]));
        assert_eq!(tight.gpus[0].fits, Some(false));
        assert_eq!(
            tight.gpus[0].headroom_bytes,
            Some((924 * MIB) as i64 - need as i64)
        );
        // Used above total (a reading race) is zero free, not a wrap-around.
        let over = assess(&e, &snap(vec![(2, 100, 200)]));
        assert_eq!(over.gpus[0].mem_free, Some(0));
        assert_eq!(over.gpus[0].fits, Some(false));

        let text = report(&e, &[fits, tight]);
        assert!(text.contains("GPU 0 gpu0: fits, headroom"), "{text}");
        assert!(
            text.contains("GPU 1 gpu1: does not fit, short by"),
            "{text}"
        );
        assert!(text.contains("(estimate)"), "{text}");
        assert!(text.contains("fixed 1024 MiB"), "{text}");
    }

    #[test]
    fn unknown_memory_and_unreachable_hosts() {
        let g = model();
        let e = estimate(&g, "/m/tiny.gguf", &req(10)).unwrap();
        let unknown = Snapshot {
            host: "h".into(),
            gpus: Some(vec![Gpu::default()]),
            ..Snapshot::default()
        };
        let row = assess(&e, &unknown);
        assert_eq!(row.gpus[0].fits, None);
        assert!(report(&e, &[row]).contains("memory not known"));
        let down = Snapshot {
            host: "far".into(),
            gpus: None,
            errors: vec!["timed out".into()],
            ..Snapshot::default()
        };
        let row = assess(&e, &down);
        assert_eq!(row.error.as_deref(), Some("timed out"));
        assert!(report(&e, &[row]).contains("unreachable: timed out"));
    }

    /// A model with 1000 bytes of weights, 100 bytes of KV per token, no allowance and a training
    /// context of 5000 tokens, to make the arithmetic readable.
    fn plain_cost() -> Cost {
        Cost {
            model: "m".into(),
            path: "/m.gguf".into(),
            arch: None,
            ngl: None,
            kv_type: "f16".into(),
            weights_bytes: 1000,
            kv_bytes_per_token: 100,
            compute_allowance_bytes: 0,
            ctx_train: Some(5000),
            estimated: true,
            notes: Vec::new(),
        }
    }

    #[test]
    fn the_largest_context_is_rounded_down_and_capped() {
        let c = plain_cost();
        // 26_650 bytes of spare memory hold 266 tokens: one step of 256.
        let m = max_ctx(1000 + 26_650, &c);
        assert_eq!(m.tokens, 256);
        assert_eq!(m.limit, Limit::Memory);
        assert_eq!(max_ctx(1000 + 51_200, &c).tokens, 512);
        assert_eq!(max_ctx(1000 + 51_199, &c).tokens, 256);
        // Nothing left after the weights, or not even one step: zero.
        assert_eq!(max_ctx(1000, &c).tokens, 0);
        assert_eq!(max_ctx(500, &c).tokens, 0);
        assert_eq!(max_ctx(1000 + 25_599, &c).tokens, 0);
        // Plenty of memory: the training context caps it, and the memory figure is kept.
        let big = max_ctx(10_000_000, &c);
        assert_eq!(big.tokens, 5000);
        assert_eq!(big.limit, Limit::TrainingContext);
        assert_eq!(big.memory_tokens, 99_840);
        // Memory for 5000 tokens rounds to 4864, under the training context: memory-limited.
        let at = max_ctx(1000 + 5000 * 100, &c);
        assert_eq!((at.tokens, at.limit), (4864, Limit::Memory));
        let no_train = Cost {
            ctx_train: None,
            ..plain_cost()
        };
        let m = max_ctx(10_000_000, &no_train);
        assert_eq!((m.tokens, m.limit), (99_840, Limit::Memory));
        // The allowance is taken off first.
        let with = Cost {
            compute_allowance_bytes: 25_600,
            ..plain_cost()
        };
        assert_eq!(max_ctx(1000 + 25_600 + 25_600, &with).tokens, 256);
        assert_eq!(max_ctx(1000 + 25_600 + 25_599, &with).tokens, 0);
    }

    fn server_process(pid: u32, vram_mib: u64) -> Process {
        Process {
            pid,
            name: "llama-server".into(),
            kind: "LLM".into(),
            vram_bytes: Some(vram_mib * MIB),
            llm: Some(Llm {
                server: Some(Server::default()),
                ..Llm::default()
            }),
            ..Process::default()
        }
    }

    fn job(pid: u32, vram_mib: u64) -> Process {
        Process {
            pid,
            name: "python3".into(),
            kind: "AI".into(),
            vram_bytes: Some(vram_mib * MIB),
            ..Process::default()
        }
    }

    /// 100 MiB of weights, 1 KiB of KV per token, no allowance: GPU 0 holds a model server (700
    /// MiB) and a job (150 MiB) with 100 MiB free; GPU 1 has 900 MiB free.
    fn swap_case() -> (Cost, Snapshot) {
        let cost = Cost {
            weights_bytes: 100 * MIB,
            kv_bytes_per_token: 1024,
            ctx_train: Some(1_000_000),
            ..plain_cost()
        };
        let mut s = snap(vec![(0, 1000, 900), (1, 1000, 100)]);
        s.gpus.as_mut().unwrap()[0].processes = vec![server_process(7, 700), job(8, 150)];
        (cost, s)
    }

    #[test]
    fn replace_counts_model_servers_as_free() {
        let (cost, s) = swap_case();

        // Without --replace GPU 0 has 100 MiB free: the weights fill it, so no context.
        let plain = capacity(&cost, 1, &s, false);
        assert_eq!(plain.gpus[0].max_ctx, Some(0));
        assert!(plain.gpus[0].replaced.is_empty());
        assert_eq!(plain.gpus[0].available_bytes, Some(100 * MIB));
        // 900 MiB free on GPU 1: (900 - 100) MiB / 1 KiB = 819_200 tokens.
        assert_eq!(plain.gpus[1].max_ctx, Some(819_200));
        assert_eq!(plain.gpus[1].limited_by, Some(Limit::Memory));

        // With --replace the server's 700 MiB count; the job's 150 MiB stay used.
        let swap = capacity(&cost, 1, &s, true);
        let g0 = &swap.gpus[0];
        assert_eq!(g0.replaced.len(), 1);
        assert_eq!(g0.replaced[0].pid, 7);
        assert_eq!(g0.available_bytes, Some(800 * MIB));
        assert_eq!(g0.max_ctx, Some(716_800));
        // Nothing to replace on GPU 1: the same as without.
        assert_eq!(swap.gpus[1].max_ctx, plain.gpus[1].max_ctx);
        assert!(g0.max_ctx > plain.gpus[0].max_ctx);
    }

    #[test]
    fn a_process_with_a_server_or_an_llm_file_is_a_model_server() {
        assert!(is_model_server(&server_process(1, 1)));
        for kind in ["embedding", "speech", "LLM"] {
            let mut p = job(2, 1);
            p.kind = kind.into();
            assert!(is_model_server(&p), "{kind}");
        }
        // A server probe makes any kind a model server; a training job and the desktop are not.
        let mut probed = job(4, 1);
        probed.llm = Some(Llm {
            server: Some(Server::default()),
            ..Llm::default()
        });
        assert!(is_model_server(&probed));
        assert!(!is_model_server(&job(5, 1)));
        let mut dwm = job(6, 1);
        dwm.kind = "compositor".into();
        assert!(!is_model_server(&dwm));
    }

    #[test]
    fn the_training_context_caps_and_slots_split_it() {
        let g = model();
        let cost = cost(&g, "/m/tiny.gguf", None, "f16", "f16").unwrap();
        assert_eq!(cost.ctx_train, Some(4096));
        // 20 000 MiB free: memory allows far more than 4096, so the cap applies and is named.
        let s = snap(vec![(0, 21_000, 1000)]);
        let cap = capacity(&cost, 4, &s, false);
        let g0 = &cap.gpus[0];
        assert_eq!(g0.max_ctx, Some(4096));
        assert_eq!(g0.max_ctx_per_slot, Some(1024));
        assert_eq!(g0.limited_by, Some(Limit::TrainingContext));
        assert!(g0.memory_max_ctx.unwrap() > 4096);
        let text = capacity_report(&cost, 4, false, &[cap]);
        assert!(
            text.contains("max ctx 4096, 1024 per slot, capped at the model's training context (memory would allow"),
            "{text}"
        );
        assert!(text.contains("4 slots"), "{text}");
    }

    #[test]
    fn the_capacity_report_names_what_it_counts() {
        let (cost, s) = swap_case();
        let swap = capacity(&cost, 1, &s, true);
        let text = capacity_report(&cost, 1, true, &[swap]);
        assert!(
            text.contains("GPU 0 gpu0: max ctx 716800, limited by memory; available 0.78 GiB = free 0.10 GiB + 0.68 GiB replaced (llama-server pid 7)"),
            "{text}"
        );
        assert!(
            text.contains("--replace counts the memory of model servers"),
            "{text}"
        );
        let plain = capacity(&cost, 1, &s, false);
        let text = capacity_report(&cost, 1, false, &[plain]);
        assert!(text.contains("GPU 0 gpu0: no context fits"), "{text}");
        assert!(text.contains("(see --replace)"), "{text}");
        assert!(text.contains("GPU 1 gpu1: max ctx 819200"), "{text}");
        // Unknown memory and an unreachable host.
        let unknown = Snapshot {
            host: "h".into(),
            gpus: Some(vec![Gpu::default()]),
            ..Snapshot::default()
        };
        let row = capacity(&cost, 1, &unknown, false);
        assert_eq!(row.gpus[0].max_ctx, None);
        assert!(capacity_report(&cost, 1, false, &[row]).contains("memory not known"));
        let down = Snapshot {
            host: "far".into(),
            errors: vec!["timed out".into()],
            ..Snapshot::default()
        };
        let row = capacity(&cost, 1, &down, true);
        assert!(capacity_report(&cost, 1, true, &[row]).contains("unreachable: timed out"));
    }

    #[test]
    fn a_sliding_window_model_is_labelled_an_upper_bound() {
        let g = model_with(vec![("llama.attention.sliding_window", V::U32(512))]);
        let cost = cost(&g, "/m/tiny.gguf", None, "f16", "f16").unwrap();
        let s = snap(vec![(0, 100, 0)]);
        let text = capacity_report(&cost, 1, false, &[capacity(&cost, 1, &s, false)]);
        assert!(text.contains("upper bound"), "{text}");
        assert!(text.contains("lower bound"), "{text}");
    }

    #[test]
    fn capacity_json_names_the_limit() {
        let c = plain_cost();
        let s = snap(vec![(0, 100, 0)]);
        let cap = capacity(&c, 2, &s, false);
        let out = CapacityOutput {
            model: &c,
            np: 2,
            replace: false,
            hosts: &[cap],
        };
        let v = serde_json::to_value(&out).unwrap();
        assert_eq!(v["hosts"][0]["gpus"][0]["limited_by"], "training context");
        assert_eq!(v["hosts"][0]["gpus"][0]["max_ctx_per_slot"], 2500);
        assert_eq!(v["model"]["ctx_train"], 5000);
    }
}
