//! GGUF header and tensor-table reader (versions 1 to 3). Only the header is read, never the weights.
//! A tensor's size is the next tensor's offset minus its own, so new quantisation types need no table.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

const MAGIC: &[u8; 4] = b"GGUF";
const MAX_STRING: u64 = 64 << 20;
const MAX_COUNT: u64 = 1 << 24;
const MAX_ARRAY_KEPT: u64 = 4096;
const SEEK_THRESHOLD: u64 = 256 << 10;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Uint(u64),
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Array(Vec<Value>),
    /// A long array or an array of strings, skipped to keep memory small.
    Skipped,
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::Uint(v) => Some(v),
            Value::Int(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct GgufInfo {
    pub metadata: HashMap<String, Value>,
    pub n_params: u64,
    pub tensor_bytes: u64,
    pub layer_bytes: BTreeMap<u32, u64>,
    pub token_embd_bytes: u64,
    /// `output.*` tensors, plus a copy of the token embedding when the output is tied to it.
    pub output_bytes: u64,
    pub other_bytes: u64,
}

/// Per-layer KV heads and the K and V widths, with layers that keep no KV cache at 0 heads.
#[derive(Debug, Clone, PartialEq)]
pub struct KvLayout {
    pub heads_per_layer: Vec<u64>,
    pub k_len: u64,
    pub v_len: u64,
}

impl KvLayout {
    /// Bytes of KV cache per token for the given K and V element sizes.
    pub fn bytes_per_token(&self, k_bytes: f64, v_bytes: f64) -> u64 {
        let per_head = self.k_len as f64 * k_bytes + self.v_len as f64 * v_bytes;
        let heads: u64 = self.heads_per_layer.iter().sum();
        (heads as f64 * per_head).round() as u64
    }
}

impl GgufInfo {
    pub fn arch(&self) -> Option<&str> {
        match self.metadata.get("general.architecture") {
            Some(Value::Str(s)) => Some(s),
            _ => None,
        }
    }

    pub fn meta(&self, key: &str) -> Option<&Value> {
        self.metadata.get(&format!("{}.{key}", self.arch()?))
    }

    fn meta_u64(&self, key: &str) -> Option<u64> {
        self.meta(key).and_then(Value::as_u64)
    }

    fn general_str(&self, key: &str) -> Option<&str> {
        match self.metadata.get(key) {
            Some(Value::Str(s)) if !s.is_empty() => Some(s),
            _ => None,
        }
    }

    pub fn name(&self) -> Option<&str> {
        self.general_str("general.name")
    }

    pub fn n_layers(&self) -> Option<u32> {
        self.meta_u64("block_count")
            .and_then(|n| u32::try_from(n).ok())
    }

    pub fn ctx_train(&self) -> Option<u64> {
        self.meta_u64("context_length")
    }

    pub fn sliding_window(&self) -> Option<u64> {
        self.meta_u64("attention.sliding_window").filter(|&n| n > 0)
    }

    /// Hybrid models (Mamba, gated delta net) keep a per-sequence recurrent state besides the KV cache.
    pub fn has_recurrent_state(&self) -> bool {
        match self.arch() {
            Some(arch) => {
                let prefix = format!("{arch}.ssm.");
                self.metadata.keys().any(|k| k.starts_with(&prefix))
            }
            None => false,
        }
    }

    fn causal(&self) -> bool {
        !matches!(self.meta("attention.causal"), Some(Value::Bool(false)))
    }

    /// The file's kind from header keys only, most specific first.
    pub fn kind(&self) -> &'static str {
        let gtype = self.general_str("general.type");
        let arch = self.arch().unwrap_or("");
        if arch == "clip" || gtype == Some("mmproj") {
            return "vision projector";
        }
        if gtype == Some("adapter") {
            return "LoRA adapter";
        }
        if self.meta("pooling_type").is_some() {
            return "embedding model";
        }
        if arch.contains("whisper") || self.metadata.keys().any(|k| k.starts_with("stt.")) {
            return "speech model";
        }
        if self.n_layers().unwrap_or(0) > 0 && self.ctx_train().is_some() && self.causal() {
            return "LLM";
        }
        "model"
    }

    pub fn file_type(&self) -> Option<u64> {
        self.metadata
            .get("general.file_type")
            .and_then(Value::as_u64)
    }

    /// Bytes llama.cpp places on the GPU for `-ngl`: all layers plus the output when absent or
    /// negative, else the last `ngl` layers (the output too once `ngl` exceeds the layer count).
    /// The input embedding stays on the CPU.
    pub fn gpu_weight_bytes(&self, ngl: Option<i64>) -> u64 {
        if self.layer_bytes.is_empty() {
            return self.tensor_bytes;
        }
        let layers = u64::from(self.n_layers().unwrap_or(self.layer_bytes.len() as u32));
        let on_gpu = match ngl {
            Some(n) if n >= 0 => n as u64,
            _ => layers + 1,
        };
        let first = layers.saturating_sub(on_gpu);
        let mut total: u64 = self
            .layer_bytes
            .iter()
            .filter(|(i, _)| u64::from(**i) >= first)
            .map(|(_, b)| b)
            .sum();
        if on_gpu > layers {
            total += self.output_bytes;
        }
        total
    }

    /// KV heads per layer and K/V widths. `head_count_kv` may be a per-layer list; a hybrid model's
    /// `full_attention_interval` leaves KV only on every n-th layer.
    pub fn kv_layout(&self) -> Option<KvLayout> {
        let layers = self.n_layers()? as usize;
        if layers == 0 {
            return None;
        }
        let n_head = match self.meta("attention.head_count")? {
            Value::Array(list) => list.iter().filter_map(Value::as_u64).max()?,
            v => v.as_u64()?,
        };
        let mut heads = match self.meta("attention.head_count_kv") {
            Some(Value::Array(list)) => {
                let mut v: Vec<u64> = list.iter().map(|x| x.as_u64().unwrap_or(0)).collect();
                v.resize(layers, 0);
                v
            }
            Some(v) => vec![v.as_u64()?; layers],
            None => vec![n_head; layers],
        };
        if let Some(interval) = self.meta_u64("full_attention_interval").filter(|&n| n > 0) {
            for (i, h) in heads.iter_mut().enumerate() {
                if (i as u64 + 1) % interval != 0 {
                    *h = 0;
                }
            }
        }
        let head_dim = match (self.meta_u64("embedding_length"), n_head) {
            (Some(embd), n) if n > 0 => Some(embd / n),
            _ => None,
        };
        let k_len = self.meta_u64("attention.key_length").or(head_dim)?;
        let v_len = self.meta_u64("attention.value_length").or(head_dim)?;
        if k_len == 0 || v_len == 0 {
            return None;
        }
        Some(KvLayout {
            heads_per_layer: heads,
            k_len,
            v_len,
        })
    }
}

/// llama.cpp's `general.file_type` values.
pub fn file_type_name(ft: u64) -> Option<&'static str> {
    Some(match ft {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        36 => "TQ1_0",
        37 => "TQ2_0",
        38 => "MXFP4_MOE",
        _ => return None,
    })
}

/// The quantisation label: the header's file type, else the trailing `-Q..` token of the file name
/// (forks add types the table does not know), else `type<N>`.
pub fn quant_label(info: &GgufInfo, path: &str) -> Option<String> {
    if let Some(name) = info.file_type().and_then(file_type_name) {
        return Some(name.to_string());
    }
    let stem = Path::new(path).file_stem()?.to_string_lossy().into_owned();
    let token = stem.rsplit(['-', '.']).next().unwrap_or("");
    let looks_quant = token.len() >= 3
        && token.contains(['Q', 'F'])
        && token.chars().any(|c| c.is_ascii_digit())
        && token
            .chars()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_');
    if looks_quant {
        return Some(token.to_string());
    }
    info.file_type().map(|ft| format!("type{ft}"))
}

pub fn is_gguf(path: &Path) -> bool {
    let mut magic = [0u8; 4];
    File::open(path)
        .and_then(|mut f| f.read_exact(&mut magic))
        .map(|()| &magic == MAGIC)
        .unwrap_or(false)
}

pub fn read_gguf(path: &Path) -> io::Result<GgufInfo> {
    let file = File::open(path)?;
    let size = file.metadata()?.len();
    parse(BufReader::with_capacity(1 << 20, file), size)
}

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

struct Reader<R> {
    r: R,
    version: u32,
}

impl<R: Read + Seek> Reader<R> {
    fn bytes<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut b = [0u8; N];
        self.r.read_exact(&mut b)?;
        Ok(b)
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    /// Counts and string lengths are 32-bit in version 1 and 64-bit after.
    fn len(&mut self) -> io::Result<u64> {
        if self.version >= 2 {
            self.u64()
        } else {
            self.u32().map(u64::from)
        }
    }
    fn count(&mut self) -> io::Result<u64> {
        let n = self.len()?;
        if n > MAX_COUNT {
            return Err(bad(format!("count {n} is implausible")));
        }
        Ok(n)
    }
    fn string(&mut self) -> io::Result<String> {
        let n = self.len()?;
        if n > MAX_STRING {
            return Err(bad(format!("string of {n} bytes is implausible")));
        }
        let mut buf = vec![0u8; n as usize];
        self.r.read_exact(&mut buf)?;
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }
    /// Short skips (a vocabulary's strings) read through the buffer: a seek on a BufReader drops
    /// its buffer, and one refill per token turned a header read into gigabytes of reads.
    fn skip(&mut self, n: u64) -> io::Result<()> {
        if n <= SEEK_THRESHOLD {
            let copied = io::copy(&mut (&mut self.r).take(n), &mut io::sink())?;
            if copied != n {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
            return Ok(());
        }
        let n = i64::try_from(n).map_err(|_| bad("skip too large"))?;
        self.r.seek(SeekFrom::Current(n)).map(|_| ())
    }
    fn value(&mut self, vtype: u32, depth: u32) -> io::Result<Value> {
        Ok(match vtype {
            0 => Value::Uint(u64::from(self.bytes::<1>()?[0])),
            1 => Value::Int(i64::from(i8::from_le_bytes(self.bytes()?))),
            2 => Value::Uint(u64::from(u16::from_le_bytes(self.bytes()?))),
            3 => Value::Int(i64::from(i16::from_le_bytes(self.bytes()?))),
            4 => Value::Uint(u64::from(self.u32()?)),
            5 => Value::Int(i64::from(i32::from_le_bytes(self.bytes()?))),
            6 => Value::Float(f64::from(f32::from_le_bytes(self.bytes()?))),
            7 => Value::Bool(self.bytes::<1>()?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                if depth > 2 {
                    return Err(bad("nested arrays too deep"));
                }
                let etype = self.u32()?;
                let n = self.count()?;
                match scalar_size(etype) {
                    Some(size) if n > MAX_ARRAY_KEPT => {
                        self.skip(size * n)?;
                        Value::Skipped
                    }
                    Some(_) => {
                        let mut out = Vec::with_capacity(n as usize);
                        for _ in 0..n {
                            out.push(self.value(etype, depth + 1)?);
                        }
                        Value::Array(out)
                    }
                    None if etype == 8 => {
                        for _ in 0..n {
                            let len = self.len()?;
                            self.skip(len)?;
                        }
                        Value::Skipped
                    }
                    None => {
                        for _ in 0..n {
                            self.value(etype, depth + 1)?;
                        }
                        Value::Skipped
                    }
                }
            }
            10 => Value::Uint(self.u64()?),
            11 => Value::Int(i64::from_le_bytes(self.bytes()?)),
            12 => Value::Float(f64::from_le_bytes(self.bytes()?)),
            t => return Err(bad(format!("unknown value type {t}"))),
        })
    }
}

fn scalar_size(vtype: u32) -> Option<u64> {
    match vtype {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

/// Parses a GGUF stream whose total length is `file_size`.
pub fn parse<R: Read + Seek>(r: R, file_size: u64) -> io::Result<GgufInfo> {
    let mut rd = Reader { r, version: 0 };
    if &rd.bytes::<4>()? != MAGIC {
        return Err(bad("not a GGUF file"));
    }
    let version = rd.u32()?;
    if !(1..=3).contains(&version) {
        return Err(bad(format!("unsupported GGUF version {version}")));
    }
    rd.version = version;
    let n_tensors = rd.count()?;
    let n_kv = rd.count()?;
    let mut info = GgufInfo::default();
    for _ in 0..n_kv {
        let key = rd.string()?;
        let vtype = rd.u32()?;
        let value = rd.value(vtype, 0)?;
        info.metadata.insert(key, value);
    }
    let mut tensors: Vec<(u64, String, u64)> = Vec::with_capacity(n_tensors as usize);
    for _ in 0..n_tensors {
        let name = rd.string()?;
        let n_dims = rd.u32()?;
        if n_dims > 8 {
            return Err(bad(format!("tensor {name} has {n_dims} dimensions")));
        }
        let mut elems: u64 = 1;
        for _ in 0..n_dims {
            elems = elems.saturating_mul(rd.len()?);
        }
        let _ggml_type = rd.u32()?;
        let offset = rd.u64()?;
        tensors.push((offset, name, elems));
    }
    let align = info
        .metadata
        .get("general.alignment")
        .and_then(Value::as_u64)
        .filter(|&a| a > 0)
        .unwrap_or(32);
    let header_end = rd.r.stream_position()?;
    let data_start = header_end.div_ceil(align) * align;
    let data_len = file_size.saturating_sub(data_start);

    tensors.sort();
    let mut has_output_weight = false;
    for (i, (offset, name, elems)) in tensors.iter().enumerate() {
        let end = tensors.get(i + 1).map_or(data_len, |t| t.0);
        let nbytes = end.saturating_sub(*offset);
        info.n_params += elems;
        info.tensor_bytes += nbytes;
        if let Some(layer) = layer_index(name) {
            *info.layer_bytes.entry(layer).or_default() += nbytes;
        } else if name.starts_with("token_embd.") {
            info.token_embd_bytes += nbytes;
        } else if name.starts_with("output") {
            has_output_weight |= name == "output.weight";
            info.output_bytes += nbytes;
        } else {
            info.other_bytes += nbytes;
        }
    }
    if !has_output_weight && !info.layer_bytes.is_empty() {
        // Tied embeddings: llama.cpp puts a copy of the embedding on the GPU as the output.
        info.output_bytes += info.token_embd_bytes;
    }
    Ok(info)
}

fn layer_index(name: &str) -> Option<u32> {
    let rest = name.strip_prefix("blk.")?;
    let (num, _) = rest.split_once('.')?;
    num.parse().ok()
}

#[cfg(test)]
pub mod testutil {
    //! Writes synthetic GGUF files for tests.

    pub enum V {
        U32(u32),
        U64(u64),
        Bool(bool),
        Str(&'static str),
        U32s(Vec<u32>),
        Strs(Vec<&'static str>),
    }

    pub struct Builder {
        pub version: u32,
        pub kv: Vec<(&'static str, V)>,
        /// (name, element count, byte size)
        pub tensors: Vec<(&'static str, u64, u64)>,
    }

    fn put_len(out: &mut Vec<u8>, version: u32, n: u64) {
        if version >= 2 {
            out.extend_from_slice(&n.to_le_bytes());
        } else {
            out.extend_from_slice(&(n as u32).to_le_bytes());
        }
    }

    fn put_str(out: &mut Vec<u8>, version: u32, s: &str) {
        put_len(out, version, s.len() as u64);
        out.extend_from_slice(s.as_bytes());
    }

    impl Builder {
        pub fn new(version: u32) -> Self {
            Builder {
                version,
                kv: Vec::new(),
                tensors: Vec::new(),
            }
        }

        /// The file bytes, with tensors laid out in order after the aligned header.
        pub fn build(&self) -> Vec<u8> {
            let v = self.version;
            let mut out = Vec::new();
            out.extend_from_slice(b"GGUF");
            out.extend_from_slice(&v.to_le_bytes());
            put_len(&mut out, v, self.tensors.len() as u64);
            put_len(&mut out, v, self.kv.len() as u64);
            for (key, val) in &self.kv {
                put_str(&mut out, v, key);
                match val {
                    V::U32(x) => {
                        out.extend_from_slice(&4u32.to_le_bytes());
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                    V::U64(x) => {
                        out.extend_from_slice(&10u32.to_le_bytes());
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                    V::Bool(x) => {
                        out.extend_from_slice(&7u32.to_le_bytes());
                        out.push(u8::from(*x));
                    }
                    V::Str(s) => {
                        out.extend_from_slice(&8u32.to_le_bytes());
                        put_str(&mut out, v, s);
                    }
                    V::U32s(list) => {
                        out.extend_from_slice(&9u32.to_le_bytes());
                        out.extend_from_slice(&4u32.to_le_bytes());
                        put_len(&mut out, v, list.len() as u64);
                        for x in list {
                            out.extend_from_slice(&x.to_le_bytes());
                        }
                    }
                    V::Strs(list) => {
                        out.extend_from_slice(&9u32.to_le_bytes());
                        out.extend_from_slice(&8u32.to_le_bytes());
                        put_len(&mut out, v, list.len() as u64);
                        for s in list {
                            put_str(&mut out, v, s);
                        }
                    }
                }
            }
            let mut offset = 0u64;
            for (name, elems, bytes) in &self.tensors {
                put_str(&mut out, v, name);
                out.extend_from_slice(&1u32.to_le_bytes());
                put_len(&mut out, v, *elems);
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&offset.to_le_bytes());
                offset += bytes;
            }
            let start = (out.len() as u64).div_ceil(32) * 32;
            out.resize((start + offset) as usize, 0);
            out
        }
    }
}

#[cfg(test)]
mod tests {
    use super::testutil::{Builder, V};
    use super::*;
    use std::io::Cursor;

    fn llama_like(version: u32) -> Builder {
        let mut b = Builder::new(version);
        b.kv = vec![
            ("general.architecture", V::Str("llama")),
            ("general.name", V::Str("Tiny Llama")),
            ("general.file_type", V::U32(15)),
            ("tokenizer.ggml.tokens", V::Strs(vec!["a", "b", "c"])),
            ("llama.block_count", V::U32(2)),
            ("llama.context_length", V::U32(4096)),
            ("llama.embedding_length", V::U32(64)),
            ("llama.attention.head_count", V::U32(8)),
            ("llama.attention.head_count_kv", V::U32(2)),
        ];
        b.tensors = vec![
            ("token_embd.weight", 1000, 1000),
            ("blk.0.attn_q.weight", 100, 300),
            ("blk.0.ffn_up.weight", 100, 200),
            ("blk.1.attn_q.weight", 100, 300),
            ("blk.1.ffn_up.weight", 100, 200),
            ("output_norm.weight", 10, 40),
            ("output.weight", 1000, 2000),
        ];
        b
    }

    fn parse_bytes(bytes: Vec<u8>) -> GgufInfo {
        let len = bytes.len() as u64;
        parse(Cursor::new(bytes), len).expect("parses")
    }

    #[test]
    fn reads_metadata_and_tensor_sizes_from_offsets() {
        for version in [1, 2, 3] {
            let g = parse_bytes(llama_like(version).build());
            assert!(g.metadata.contains_key("general.name"), "version {version}");
            assert_eq!(g.arch(), Some("llama"));
            assert_eq!(g.name(), Some("Tiny Llama"));
            assert_eq!(g.n_layers(), Some(2));
            assert_eq!(g.ctx_train(), Some(4096));
            assert_eq!(g.layer_bytes.get(&0), Some(&500));
            assert_eq!(g.layer_bytes.get(&1), Some(&500));
            assert_eq!(g.token_embd_bytes, 1000);
            assert_eq!(g.output_bytes, 2040);
            assert_eq!(g.tensor_bytes, 4040);
            assert_eq!(g.n_params, 1000 + 400 + 10 + 1000);
            assert_eq!(g.kind(), "LLM");
            assert_eq!(
                g.metadata.get("tokenizer.ggml.tokens"),
                Some(&Value::Skipped)
            );
        }
    }

    #[test]
    fn tied_embeddings_count_the_embedding_as_output() {
        let mut b = llama_like(3);
        b.tensors.retain(|t| t.0 != "output.weight");
        let g = parse_bytes(b.build());
        assert_eq!(g.output_bytes, 40 + 1000);
    }

    #[test]
    fn rejects_bad_magic_and_truncation() {
        let len = 8;
        assert!(parse(Cursor::new(b"GGML\x03\0\0\0".to_vec()), len).is_err());
        let mut bytes = llama_like(3).build();
        bytes.truncate(40);
        assert!(parse(Cursor::new(bytes), 40).is_err());
    }

    #[test]
    fn weights_follow_ngl() {
        let g = parse_bytes(llama_like(3).build());
        assert_eq!(g.gpu_weight_bytes(None), 500 + 500 + 2040);
        assert_eq!(g.gpu_weight_bytes(Some(-1)), 500 + 500 + 2040);
        assert_eq!(g.gpu_weight_bytes(Some(99)), 500 + 500 + 2040);
        assert_eq!(g.gpu_weight_bytes(Some(3)), 500 + 500 + 2040);
        assert_eq!(g.gpu_weight_bytes(Some(2)), 1000);
        assert_eq!(g.gpu_weight_bytes(Some(1)), 500);
        assert_eq!(g.gpu_weight_bytes(Some(0)), 0);
    }

    #[test]
    fn kv_scalar_heads_with_head_dim_from_embedding() {
        let g = parse_bytes(llama_like(3).build());
        let kv = g.kv_layout().expect("layout");
        assert_eq!(kv.heads_per_layer, vec![2, 2]);
        assert_eq!((kv.k_len, kv.v_len), (8, 8));
        // 2 layers * 2 heads * (8 + 8) elements * 2 bytes
        assert_eq!(kv.bytes_per_token(2.0, 2.0), 128);
    }

    #[test]
    fn kv_per_layer_head_list_and_explicit_widths() {
        let mut b = llama_like(3);
        b.kv.retain(|(k, _)| *k != "llama.attention.head_count_kv");
        b.kv.push(("llama.attention.head_count_kv", V::U32s(vec![4, 0])));
        b.kv.push(("llama.attention.key_length", V::U32(128)));
        b.kv.push(("llama.attention.value_length", V::U32(64)));
        let g = parse_bytes(b.build());
        let kv = g.kv_layout().expect("layout");
        assert_eq!(kv.heads_per_layer, vec![4, 0]);
        // 4 heads * (128 * 2 + 64 * 2)
        assert_eq!(kv.bytes_per_token(2.0, 2.0), 4 * (128 * 2 + 64 * 2));
        // mixed -ctk q8_0 -ctv f16: K at 34/32 bytes, V at 2
        assert_eq!(
            kv.bytes_per_token(34.0 / 32.0, 2.0),
            (4.0_f64 * (128.0 * 34.0 / 32.0 + 64.0 * 2.0)).round() as u64
        );
    }

    #[test]
    fn kv_only_on_full_attention_layers_of_a_hybrid() {
        let mut b = Builder::new(3);
        b.kv = vec![
            ("general.architecture", V::Str("qwen35")),
            ("qwen35.block_count", V::U32(8)),
            ("qwen35.context_length", V::U32(262144)),
            ("qwen35.embedding_length", V::U32(1024)),
            ("qwen35.attention.head_count", V::U32(16)),
            ("qwen35.attention.head_count_kv", V::U32(4)),
            ("qwen35.attention.key_length", V::U32(256)),
            ("qwen35.attention.value_length", V::U32(256)),
            ("qwen35.full_attention_interval", V::U32(4)),
            ("qwen35.ssm.state_size", V::U32(128)),
        ];
        let g = parse_bytes(b.build());
        let kv = g.kv_layout().expect("layout");
        assert_eq!(kv.heads_per_layer, vec![0, 0, 0, 4, 0, 0, 0, 4]);
        assert_eq!(kv.bytes_per_token(2.0, 2.0), 2 * 4 * 512 * 2);
        assert!(g.has_recurrent_state());
    }

    #[test]
    fn kinds_from_header_keys() {
        let mut b = llama_like(3);
        b.kv.push(("llama.pooling_type", V::U32(1)));
        assert_eq!(parse_bytes(b.build()).kind(), "embedding model");

        let mut b = llama_like(3);
        b.kv.push(("general.type", V::Str("adapter")));
        assert_eq!(parse_bytes(b.build()).kind(), "LoRA adapter");

        let mut b = llama_like(3);
        b.kv.push(("llama.attention.causal", V::Bool(false)));
        assert_eq!(parse_bytes(b.build()).kind(), "model");

        let mut b = Builder::new(3);
        b.kv = vec![("general.architecture", V::Str("clip"))];
        assert_eq!(parse_bytes(b.build()).kind(), "vision projector");
    }

    #[test]
    fn sliding_window_and_u64_values() {
        let mut b = llama_like(3);
        b.kv.push(("llama.attention.sliding_window", V::U64(1024)));
        let g = parse_bytes(b.build());
        assert_eq!(g.sliding_window(), Some(1024));
    }

    #[test]
    fn quant_label_from_table_name_or_type() {
        let g = parse_bytes(llama_like(3).build());
        assert_eq!(quant_label(&g, "/m/x.gguf").as_deref(), Some("Q4_K_M"));
        let mut b = llama_like(3);
        b.kv.retain(|(k, _)| *k != "general.file_type");
        b.kv.push(("general.file_type", V::U32(41)));
        let g = parse_bytes(b.build());
        assert_eq!(
            quant_label(&g, "/m/Ternary-Bonsai-2-27B-PTQ1_0.gguf").as_deref(),
            Some("PTQ1_0")
        );
        assert_eq!(quant_label(&g, "/m/model.gguf").as_deref(), Some("type41"));
    }

    /// Counts the bytes pulled from the underlying reader.
    struct Counting<R> {
        inner: R,
        read: std::rc::Rc<std::cell::Cell<u64>>,
    }
    impl<R: Read> Read for Counting<R> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let n = self.inner.read(buf)?;
            self.read.set(self.read.get() + n as u64);
            Ok(n)
        }
    }
    impl<R: Seek> Seek for Counting<R> {
        fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
            self.inner.seek(pos)
        }
    }

    #[test]
    fn a_large_vocabulary_is_skipped_without_rereading() {
        let mut b = llama_like(3);
        let vocab: Vec<&'static str> = (0..5000).map(|_| "tok").collect();
        b.kv.push(("tokenizer.ggml.merges", V::Strs(vocab)));
        let bytes = b.build();
        let len = bytes.len() as u64;
        let read = std::rc::Rc::new(std::cell::Cell::new(0));
        let r = BufReader::with_capacity(
            1 << 20,
            Counting {
                inner: Cursor::new(bytes),
                read: read.clone(),
            },
        );
        let g = parse(r, len).unwrap();
        assert_eq!(g.n_layers(), Some(2));
        assert!(
            read.get() <= 2 * len.max(1 << 20),
            "read {} of {len}",
            read.get()
        );
    }

    #[test]
    fn magic_check_on_disk() {
        let dir = std::env::temp_dir().join(format!("gpumonitor-gguf-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let good = dir.join("good.gguf");
        let badf = dir.join("bad.gguf");
        std::fs::write(&good, llama_like(3).build()).unwrap();
        std::fs::write(&badf, b"nope").unwrap();
        assert!(is_gguf(&good));
        assert!(!is_gguf(&badf));
        let g = read_gguf(&good).unwrap();
        assert_eq!(g.n_layers(), Some(2));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
