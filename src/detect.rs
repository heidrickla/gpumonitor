//! Rules that read a process's loaded libraries, mapped files and command line: which GPU runtimes it
//! uses, which files are models, what the models are called, and whether it is vLLM.

use crate::llm::flag_values;

/// (runtime, library name patterns). Linux names have their version suffix removed first
/// (`libcudart.so.12` matches `libcudart.so`). Order is display priority.
const RUNTIMES: &[(&str, &[&str])] = &[
    (
        "llama.cpp",
        &["llama.dll", "libllama*.so", "libllama*.dll", "llama-*.dll"],
    ),
    ("whisper.cpp", &["whisper*.dll", "libwhisper*.so"]),
    ("ggml", &["ggml*.dll", "libggml*.so"]),
    (
        "PyTorch",
        &[
            "torch_cuda*.dll",
            "torch_cpu.dll",
            "libtorch_cuda*.so",
            "libtorch_cpu.so",
        ],
    ),
    ("TensorRT", &["nvinfer*.dll", "libnvinfer*.so"]),
    ("ONNX Runtime", &["onnxruntime*.dll", "libonnxruntime*.so"]),
    ("cuDNN", &["cudnn*.dll", "libcudnn*.so"]),
    (
        "CUDA",
        &[
            "nvcuda.dll",
            "nvcuda64.dll",
            "cudart64_*.dll",
            "cublas64_*.dll",
            "libcuda.so",
            "libcudart.so",
            "libcublas.so",
        ],
    ),
    ("Vulkan", &["vulkan-1.dll", "libvulkan.so"]),
    ("D3D12", &["d3d12core.dll", "d3d12.dll"]),
    (
        "OpenGL",
        &["opengl32.dll", "libgl.so", "libglx*.so", "libegl*.so"],
    ),
    ("NVENC", &["nvencodeapi64.dll", "libnvidia-encode.so"]),
    ("NVDEC", &["nvcuvid.dll", "nvcuvid64.dll", "libnvcuvid.so"]),
];

/// Runtimes that make a process AI even when no model file is found.
pub const AI_RUNTIMES: &[&str] = &[
    "llama.cpp",
    "whisper.cpp",
    "ggml",
    "PyTorch",
    "vLLM",
    "TensorRT",
    "ONNX Runtime",
    "cuDNN",
];

/// Matches `pat` with at most one `*` against `name`.
fn glob(pat: &str, name: &str) -> bool {
    match pat.split_once('*') {
        None => pat == name,
        Some((pre, post)) => {
            name.len() >= pre.len() + post.len() && name.starts_with(pre) && name.ends_with(post)
        }
    }
}

/// A file name lower-cased with any `.so` version suffix removed, or `None` when it is not a library.
pub fn library_name(base: &str) -> Option<String> {
    let lower = base.to_lowercase();
    if lower.ends_with(".dll") || lower.ends_with(".so") {
        return Some(lower);
    }
    let idx = lower.find(".so.")?;
    let suffix = &lower[idx + 4..];
    if suffix
        .chars()
        .all(|c| c.is_ascii_digit() || c == '.' || c.is_ascii_lowercase())
        && suffix.starts_with(|c: char| c.is_ascii_digit())
    {
        Some(lower[..idx + 3].to_string())
    } else {
        None
    }
}

/// Runtimes from the full paths of loaded libraries and mapped files.
pub fn runtimes(paths: &[String]) -> Vec<String> {
    let libs: Vec<String> = paths
        .iter()
        .filter_map(|p| library_name(basename(p)))
        .collect();
    let mut out: Vec<String> = Vec::new();
    for (tag, pats) in RUNTIMES {
        if libs.iter().any(|l| pats.iter().any(|p| glob(p, l))) {
            out.push((*tag).to_string());
        }
    }
    let vllm = paths.iter().any(|p| {
        let p = p.replace('\\', "/");
        p.contains("/site-packages/vllm/") || p.contains("/dist-packages/vllm/")
    });
    if vllm {
        out.insert(0, "vLLM".to_string());
    }
    out
}

pub fn basename(path: &str) -> &str {
    path.rsplit(['/', '\\']).next().unwrap_or(path)
}

fn extension(path: &str) -> String {
    let base = basename(path);
    match base.rfind('.') {
        Some(i) if i > 0 => base[i..].to_lowercase(),
        _ => String::new(),
    }
}

const MODEL_EXTS: &[&str] = &[".gguf", ".safetensors", ".onnx", ".engine", ".plan"];
const AMBIGUOUS_EXTS: &[&str] = &[".bin", ".pt", ".pth", ".ckpt"];
pub const MIN_AMBIGUOUS: u64 = 64 << 20;

/// Whether a file found mapped or on a command line counts as a model.
pub fn is_model_file(path: &str, size: u64, gguf_magic: bool) -> bool {
    if gguf_magic {
        return true;
    }
    let ext = extension(path);
    if MODEL_EXTS.contains(&ext.as_str()) {
        return true;
    }
    AMBIGUOUS_EXTS.contains(&ext.as_str()) && size >= MIN_AMBIGUOUS
}

/// Whether a mapped file is worth opening to look for the GGUF magic.
pub fn worth_magic_check(path: &str, size: u64) -> bool {
    let ext = extension(path);
    ext == ".gguf" || ext.is_empty() || size >= MIN_AMBIGUOUS
}

/// Paths of the mapped-file list that can never be models or libraries.
pub fn skip_mapped(path: &str) -> bool {
    const SPECIAL: &[&str] = &[
        "[",
        "/dev/",
        "/proc/",
        "/sys/",
        "/memfd:",
        "/SYSV",
        "anon_inode:",
    ];
    SPECIAL.iter().any(|p| path.starts_with(p)) || path.ends_with(" (deleted)")
}

/// Model paths named on a command line by llama.cpp's flags.
pub fn cmdline_models(cmd: &[String]) -> Vec<String> {
    flag_values(
        cmd,
        &[
            "-m",
            "--model",
            "--mmproj",
            "-md",
            "--model-draft",
            "--lora",
        ],
    )
    .into_iter()
    .map(str::to_string)
    .collect()
}

/// `org/repo` for a file under a Hugging Face cache (`models--org--repo/snapshots/...`).
pub fn hf_name(path: &str) -> Option<String> {
    let p = path.replace('\\', "/");
    let start = p.find("/models--")? + "/models--".len();
    let rest = &p[start..];
    let (repo_dir, after) = rest.split_once('/')?;
    if !after.starts_with("snapshots/") && after != "snapshots" {
        return None;
    }
    let (org, repo) = repo_dir.split_once("--")?;
    if org.is_empty() || repo.is_empty() {
        return None;
    }
    Some(format!("{org}/{repo}"))
}

/// What a vLLM command line serves and how.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VllmCmd {
    /// A path or a Hugging Face id.
    pub model: String,
    pub port: u16,
    pub max_model_len: Option<u64>,
    pub kv_cache_bytes: Option<String>,
    /// `--runner pooling`, `--task embed` or `--convert embed`.
    pub pooling: bool,
}

/// Whether a process is vLLM by name or command line.
pub fn is_vllm(name: &str, cmd: &[String]) -> bool {
    name.starts_with("VLLM::") || vllm_cmd(cmd).is_some()
}

/// Parses `vllm serve <model> ...` or a python `-m vllm.entrypoints...` line with `--model`.
pub fn vllm_cmd(cmd: &[String]) -> Option<VllmCmd> {
    let vllm_at = cmd.iter().position(|a| {
        let b = basename(a);
        b == "vllm" || a.starts_with("vllm.entrypoints")
    })?;
    let mut model = flag_values(cmd, &["--model"]).pop().map(str::to_string);
    if model.is_none() && cmd.get(vllm_at + 1).map(String::as_str) == Some("serve") {
        model = cmd
            .get(vllm_at + 2)
            .filter(|a| !a.starts_with('-'))
            .cloned();
    }
    let last = |names: &[&str]| flag_values(cmd, names).pop().map(str::to_string);
    let pooling = matches!(last(&["--runner"]).as_deref(), Some("pooling"))
        || matches!(
            last(&["--task"]).as_deref(),
            Some("embed" | "embedding" | "score" | "classify" | "reward")
        )
        || matches!(
            last(&["--convert"]).as_deref(),
            Some("embed" | "classify" | "reward")
        );
    Some(VllmCmd {
        model: model?,
        port: last(&["--port"])
            .and_then(|p| p.parse().ok())
            .unwrap_or(8000),
        max_model_len: last(&["--max-model-len"]).and_then(|v| v.parse().ok()),
        kv_cache_bytes: last(&["--kv-cache-memory-bytes"]),
        pooling,
    })
}

/// A display name for a model path: the Hugging Face repo, else the file or folder name.
pub fn model_display_name(path: &str) -> String {
    if let Some(n) = hf_name(path) {
        return n;
    }
    let base = basename(path.trim_end_matches(['/', '\\']));
    base.strip_suffix(".gguf").unwrap_or(base).to_string()
}

/// A GGUF file's display name: the Hugging Face repo, else the file name without its quantisation
/// suffix; a hash-named blob (Ollama) falls back to the header's `general.name`, which converters
/// often fill with placeholders.
pub fn gguf_display_name(path: &str, general_name: Option<&str>, quant: Option<&str>) -> String {
    if let Some(n) = hf_name(path) {
        return n;
    }
    let stem = model_display_name(path);
    let hex = stem.len() >= 32 && stem.chars().all(|c| c.is_ascii_hexdigit());
    if stem.starts_with("sha256") || hex {
        return general_name.map_or(stem, str::to_string);
    }
    if let Some(q) = quant {
        let lower = stem.to_lowercase();
        let q = q.to_lowercase();
        for sep in ['-', '.', '_'] {
            if lower.ends_with(&format!("{sep}{q}")) && stem.len() > q.len() + 1 {
                return stem[..stem.len() - q.len() - 1].to_string();
            }
        }
    }
    stem
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn library_names_drop_version_suffixes() {
        assert_eq!(
            library_name("libcudart.so.12.4.127").as_deref(),
            Some("libcudart.so")
        );
        assert_eq!(library_name("libcuda.so.1").as_deref(), Some("libcuda.so"));
        assert_eq!(
            library_name("CUDART64_12.DLL").as_deref(),
            Some("cudart64_12.dll")
        );
        assert_eq!(library_name("model.gguf"), None);
        assert_eq!(library_name("libfoo.so.backup"), None);
    }

    #[test]
    fn runtimes_from_maps() {
        let paths = s(&[
            "/opt/bin/libllama.so",
            "/opt/bin/libggml-cuda.so",
            "/usr/lib/x86_64-linux-gnu/libcuda.so.580.178.04",
            "/usr/lib/libcudart.so.12",
        ]);
        assert_eq!(runtimes(&paths), s(&["llama.cpp", "ggml", "CUDA"]));
        let py = s(&[
            "/venv/lib/python3.12/site-packages/torch/lib/libtorch_cuda.so",
            "/venv/lib/python3.12/site-packages/vllm/_C.abi3.so",
            "/venv/lib/python3.12/site-packages/nvidia/cudnn/lib/libcudnn.so.9",
        ]);
        assert_eq!(runtimes(&py), s(&["vLLM", "PyTorch", "cuDNN"]));
        let win = s(&[
            r"C:\Windows\System32\nvcuda64.dll",
            r"C:\app\ggml-cuda.dll",
            r"C:\Windows\System32\nvEncodeAPI64.dll",
            r"C:\Windows\System32\D3D12Core.dll",
        ]);
        assert_eq!(runtimes(&win), s(&["ggml", "CUDA", "D3D12", "NVENC"]));
    }

    #[test]
    fn model_file_rules() {
        assert!(is_model_file("/m/x.gguf", 10, false));
        assert!(is_model_file("/m/x.safetensors", 10, false));
        assert!(is_model_file("/m/x.ONNX", 10, false));
        assert!(is_model_file("/m/x.plan", 10, false));
        assert!(!is_model_file("/m/x.bin", MIN_AMBIGUOUS - 1, false));
        assert!(is_model_file("/m/x.bin", MIN_AMBIGUOUS, false));
        assert!(is_model_file("/m/x.pth", MIN_AMBIGUOUS, false));
        assert!(!is_model_file("/m/x.dat", 1 << 40, false));
        assert!(is_model_file("/m/blob", 10, true));
        assert!(worth_magic_check("/m/sha256-abc", 1));
        assert!(worth_magic_check("/m/x.dat", MIN_AMBIGUOUS));
        assert!(!worth_magic_check("/m/x.dat", 1));
        assert!(skip_mapped("[heap]"));
        assert!(skip_mapped("/dev/nvidia0"));
        assert!(skip_mapped("/m/x.gguf (deleted)"));
        assert!(!skip_mapped("/m/x.gguf"));
    }

    #[test]
    fn cmdline_model_flags() {
        let cmd = s(&[
            "llama-server",
            "-m",
            "/m/a.gguf",
            "--lora",
            "/m/l.gguf",
            "--mmproj=/m/p.gguf",
            "-md",
            "/m/d.gguf",
            "-c",
            "10",
        ]);
        assert_eq!(
            cmdline_models(&cmd),
            s(&["/m/a.gguf", "/m/l.gguf", "/m/p.gguf", "/m/d.gguf"])
        );
    }

    #[test]
    fn hugging_face_names() {
        assert_eq!(
            hf_name("/c/hub/models--Qwen--Qwen3-Embedding-0.6B/snapshots/97b0/model.safetensors")
                .as_deref(),
            Some("Qwen/Qwen3-Embedding-0.6B")
        );
        assert_eq!(
            hf_name(r"C:\hf\hub\models--org--a--b\snapshots\1\x.gguf").as_deref(),
            Some("org/a--b")
        );
        assert_eq!(hf_name("/c/hub/models--Qwen--X/blobs/abc"), None);
        assert_eq!(hf_name("/m/a.gguf"), None);
        assert_eq!(model_display_name("/m/Bonsai-Q4.gguf"), "Bonsai-Q4");
    }

    #[test]
    fn gguf_names() {
        assert_eq!(
            gguf_display_name(
                "/m/Ternary-Bonsai-2-27B-PTQ1_0.gguf",
                Some("Hf"),
                Some("PTQ1_0")
            ),
            "Ternary-Bonsai-2-27B"
        );
        assert_eq!(
            gguf_display_name("/m/qwen3-8b.q4_k_m.gguf", None, Some("Q4_K_M")),
            "qwen3-8b"
        );
        assert_eq!(
            gguf_display_name("/o/blobs/sha256-0123abcd", Some("Qwen3 8B"), None),
            "Qwen3 8B"
        );
        assert_eq!(
            gguf_display_name("/m/adapter.gguf", Some("x"), None),
            "adapter"
        );
        assert_eq!(
            gguf_display_name("/hf/models--a--b/snapshots/1/m.gguf", None, None),
            "a/b"
        );
    }

    #[test]
    fn vllm_command_lines() {
        let cmd = s(&[
            "/venv/bin/python",
            "/venv/bin/vllm",
            "serve",
            "/hf/hub/models--Qwen--Qwen3-Embedding-0.6B/snapshots/97b",
            "--runner",
            "pooling",
            "--port",
            "8090",
            "--max-model-len",
            "32768",
            "--kv-cache-memory-bytes",
            "2G",
        ]);
        let v = vllm_cmd(&cmd).expect("vllm");
        assert_eq!(v.port, 8090);
        assert_eq!(v.max_model_len, Some(32768));
        assert_eq!(v.kv_cache_bytes.as_deref(), Some("2G"));
        assert!(v.pooling);
        assert_eq!(model_display_name(&v.model), "Qwen/Qwen3-Embedding-0.6B");

        let module = s(&[
            "python3",
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            "meta-llama/Llama-3.1-8B",
        ]);
        let v = vllm_cmd(&module).expect("vllm");
        assert_eq!(v.model, "meta-llama/Llama-3.1-8B");
        assert_eq!(v.port, 8000);
        assert!(!v.pooling);
        assert!(is_vllm("VLLM::EngineCore", &s(&["VLLM::EngineCore"])));
        assert!(!is_vllm("python3", &s(&["python3", "train.py"])));
    }
}
