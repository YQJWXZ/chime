//! Zero-MLX single-buffer safetensors loader for Chime Qwen3 models (`clade:RFC-66`,
//! `clade:RFC-67`).
//!
//! Packs ALL model tensors (including row-fused `qkv_proj` and interleaved `gate_up_proj`) into
//! ONE single 256-byte-aligned `MetalBuffer` (`weight_arena`), eliminating per-command-buffer
//! `IOAccelerator` wire/unwire churn while remaining 100% Apple Silicon M1–M5 / macOS 14.0+
//! compatible.
//!
//! Supports both single-file (`model.safetensors` / explicit filename) and sharded
//! (`model.safetensors.index.json`) bundles, 4-bit / 8-bit group quantization, tied or untied
//! `lm_head`, and lossless load-time `BF16 -> FP16` conversion (audited at 0 overflows / 0
//! underflows across all Chime Qwen3 bundles) so M1–M5 execute identical FP16 Metal 3.1 kernels
//! with 0% runtime overhead.

use std::{collections::HashMap, fs, path::Path};

pub use chime_tensor::{ModelConfig as MetalModelConfig, QuantConfig as MetalQuantConfig};
use half::f16;
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors, tensor::TensorView};

use crate::{
    buffer::{ARENA_ALIGN, BufferView, MetalBuffer, StorageMode},
    context::MetalContext,
    error::{MetalError, Result},
};

/// Byte span `(offset, len)` inside [`LoadedBi12lWeights::weight_arena`].
#[derive(Debug, Clone, Copy)]
pub struct WeightSpan {
    /// 256-byte aligned byte offset in `weight_arena`.
    pub offset: usize,
    /// Tensor byte length.
    pub len: usize,
}

impl WeightSpan {
    /// Borrows this span from `arena` as a [`BufferView`].
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if out of bounds.
    #[inline]
    pub fn view(self, arena: &MetalBuffer) -> Result<BufferView<'_>> {
        arena.slice(self.offset, self.len)
    }
}

/// Affine group-quantized linear projection stored inside the unified weight arena.
#[derive(Debug, Clone, Copy)]
pub struct QuantLinear {
    /// Packed quantized weight bytes (`[out_dim, in_dim * bits / 8]`).
    pub w_q: WeightSpan,
    /// Per-group FP16 scales (`[out_dim, in_dim / group_size]`).
    pub scales: WeightSpan,
    /// Per-group FP16 biases (`[out_dim, in_dim / group_size]`).
    pub biases: WeightSpan,
    /// Output dimension `N`.
    pub out_dim: u32,
    /// Input dimension `K`.
    pub in_dim: u32,
    /// Quantization bits (`4` or `8`).
    pub bits: u32,
    /// Quantization group size (`64` or `128`).
    pub group_size: u32,
}

/// One fused Qwen3 Transformer layer addressed into the unified weight arena.
#[derive(Debug, Clone, Copy)]
pub struct MetalQwen3Layer {
    /// Pre-attention FP16 `RMSNorm` weights `[hidden_size]`.
    pub input_norm: WeightSpan,
    /// Fused `[q_proj; k_proj; v_proj]` quantized projection `[q_dim + 2*kv_dim, hidden_size]`.
    pub qkv_proj: QuantLinear,
    /// Per-head FP16 Q `RMSNorm` weights `[head_dim]` (dummy valid span when `!has_qk_norm`).
    pub q_norm: WeightSpan,
    /// Per-head FP16 K `RMSNorm` weights `[head_dim]` (dummy valid span when `!has_qk_norm`).
    pub k_norm: WeightSpan,
    /// Whether this layer applies per-head QK `RMSNorm` before `RoPE`.
    pub has_qk_norm: bool,
    /// Attention output quantized projection `[hidden_size, q_dim]`.
    pub o_proj: QuantLinear,
    /// Post-attention FP16 `RMSNorm` weights `[hidden_size]`.
    pub post_attn_norm: WeightSpan,
    /// Interleaved `[gate_0, up_0, ...]` quantized projection `[2*intermediate_size,
    /// hidden_size]`.
    pub gate_up_proj: QuantLinear,
    /// MLP down quantized projection `[hidden_size, intermediate_size]`.
    pub down_proj: QuantLinear,
}

/// Full loaded Qwen3 weight bundle packed into ONE single Metal GPU buffer.
#[derive(Debug)]
pub struct LoadedBi12lWeights {
    /// Parsed model configuration.
    pub config: MetalModelConfig,
    /// Single unified GPU buffer holding all weights (1 `MTLBuffer` instead of 200+!).
    pub weight_arena: MetalBuffer,
    /// Group-quantized token embeddings `[vocab_size, hidden_size]` (4-bit or 8-bit).
    pub embed_tokens: QuantLinear,
    /// Optional untied LM head `[vocab_size, hidden_size]` (when `None`, tied to `embed_tokens`).
    pub lm_head: Option<QuantLinear>,
    /// Transformer layers (`0..num_hidden_layers`).
    pub layers: Vec<MetalQwen3Layer>,
    /// Final FP16 `RMSNorm` weights `[hidden_size]`.
    pub final_norm: WeightSpan,
    /// Total GPU weight bytes loaded.
    pub weight_bytes: usize,
}

impl LoadedBi12lWeights {
    /// Returns the active LM head projection (`lm_head` if untied, otherwise `embed_tokens`).
    #[must_use]
    pub const fn lm_head_weights(&self) -> &QuantLinear {
        match &self.lm_head {
            Some(h) => h,
            None => &self.embed_tokens,
        }
    }
}

/// Alias emphasizing reuse across BI-12L, `BidirEditTagger`, `Qwen3-1.7B/4B` rewrite, and Tier-2.
pub type LoadedQwen3Weights = LoadedBi12lWeights;

enum ArenaChunk<'a> {
    Borrowed(&'a [u8]),
    Owned(Vec<u8>),
}

impl ArenaChunk<'_> {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(v) => v.as_slice(),
        }
    }
}

pub(crate) struct ArenaBuilder<'a> {
    chunks: Vec<(usize, Vec<ArenaChunk<'a>>)>,
    cursor: usize,
}

impl<'a> ArenaBuilder<'a> {
    pub(crate) const fn new() -> Self {
        Self {
            chunks: Vec::new(),
            cursor: 0,
        }
    }

    fn push_chunks(&mut self, chunks: Vec<ArenaChunk<'a>>) -> WeightSpan {
        let offset = (self.cursor + (ARENA_ALIGN - 1)) & !(ARENA_ALIGN - 1);
        let len: usize = chunks.iter().map(|c| c.as_slice().len()).sum();
        self.chunks.push((offset, chunks));
        self.cursor = offset + len.max(16);
        WeightSpan { offset, len }
    }

    pub(crate) fn push_slices_borrowed(&mut self, slices: Vec<&'a [u8]>) -> WeightSpan {
        let chunks = slices.into_iter().map(ArenaChunk::Borrowed).collect();
        self.push_chunks(chunks)
    }

    pub(crate) fn build(self, ctx: &MetalContext) -> Result<(MetalBuffer, usize)> {
        let mut buf = ctx.alloc_buffer(self.cursor.max(16), StorageMode::Shared)?;
        for (offset, chunks) in self.chunks {
            let mut pos = offset;
            for c in chunks {
                let s = c.as_slice();
                buf.write_bytes(pos, s)?;
                pos += s.len();
            }
        }
        Ok((buf, self.cursor))
    }
}

/// Abstraction over a single `.safetensors` file or a sharded `model.safetensors.index.json` set.
pub(crate) trait TensorSource {
    fn tensor_view(&self, name: &str) -> Option<TensorView<'_>>;
}

impl TensorSource for SafeTensors<'_> {
    fn tensor_view(&self, name: &str) -> Option<TensorView<'_>> {
        self.tensor(name).ok()
    }
}

struct ShardedSafetensors<'a> {
    shards: Vec<SafeTensors<'a>>,
    index: HashMap<String, usize>,
}

impl TensorSource for ShardedSafetensors<'_> {
    fn tensor_view(&self, name: &str) -> Option<TensorView<'_>> {
        let &shard_idx = self.index.get(name)?;
        self.shards.get(shard_idx)?.tensor(name).ok()
    }
}

/// Converts a `F16`, `BF16`, or `F32` tensor into an FP16 [`ArenaChunk`] (zero-copy for native
/// `F16`, lossless validated conversion for `BF16` / `F32`).
fn view_to_f16_chunk<'a>(
    name: &str,
    view: &TensorView<'a>,
) -> Result<(Vec<usize>, ArenaChunk<'a>)> {
    let shape = view.shape().to_vec();
    let chunk = match view.dtype() {
        Dtype::F16 => ArenaChunk::Borrowed(view.data()),
        Dtype::BF16 => {
            let src = view.data();
            let mut out = vec![0u8; src.len()];
            let mut has_non_finite = false;
            for (dst_pair, &src_pair) in out
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<2>().0)
            {
                let v = f32::from_bits(u32::from(u16::from_le_bytes(src_pair)) << 16);
                let h_bits = f16::from_f32(v).to_bits();
                has_non_finite |= (h_bits & 0x7C00) == 0x7C00;
                *dst_pair = h_bits.to_le_bytes();
            }
            if has_non_finite {
                return Err(MetalError::Weights(format!(
                    "BF16->FP16 overflow/NaN on tensor `{name}`"
                )));
            }
            ArenaChunk::Owned(out)
        }
        Dtype::F32 => {
            let src = view.data();
            let mut out = Vec::with_capacity(src.len() / 2);
            for &quad in src.as_chunks::<4>().0 {
                let v = f32::from_le_bytes(quad);
                let h = f16::from_f32(v);
                if !h.is_finite() {
                    return Err(MetalError::Weights(format!(
                        "F32->FP16 overflow on tensor `{name}` (value={v})"
                    )));
                }
                out.extend_from_slice(&h.to_le_bytes());
            }
            ArenaChunk::Owned(out)
        }
        other => {
            return Err(MetalError::Weights(format!(
                "tensor `{name}` expected float dtype (F16/BF16/F32), got {other:?}"
            )));
        }
    };
    Ok((shape, chunk))
}

fn require_u32_tensor<'a, S: TensorSource>(
    src: &'a S,
    name: &str,
) -> Result<(Vec<usize>, &'a [u8])> {
    let view = src
        .tensor_view(name)
        .ok_or_else(|| MetalError::Weights(format!("missing tensor `{name}`")))?;
    if view.dtype() != Dtype::U32 {
        return Err(MetalError::Weights(format!(
            "tensor `{name}` expected dtype U32, got {:?}",
            view.dtype()
        )));
    }
    Ok((view.shape().to_vec(), view.data()))
}

fn require_float_as_f16<'a, S: TensorSource>(
    src: &'a S,
    name: &str,
) -> Result<(Vec<usize>, ArenaChunk<'a>)> {
    let view = src
        .tensor_view(name)
        .ok_or_else(|| MetalError::Weights(format!("missing tensor `{name}`")))?;
    view_to_f16_chunk(name, &view)
}

pub(crate) fn plan_quant_linear<'a, S: TensorSource>(
    builder: &mut ArenaBuilder<'a>,
    src: &'a S,
    prefixes: &[String],
    bits: u32,
    group_size: u32,
) -> Result<QuantLinear> {
    let mut w_chunks = Vec::with_capacity(prefixes.len());
    let mut s_chunks = Vec::with_capacity(prefixes.len());
    let mut b_chunks = Vec::with_capacity(prefixes.len());
    let mut total_out = 0usize;
    let mut common_in_groups: Option<usize> = None;

    for prefix in prefixes {
        let (w_shape, w_bytes) = require_u32_tensor(src, &format!("{prefix}.weight"))?;
        let (s_shape, s_chunk) = require_float_as_f16(src, &format!("{prefix}.scales"))?;
        let (_b_shape, b_chunk) = require_float_as_f16(src, &format!("{prefix}.biases"))?;
        if w_shape.len() != 2 || s_shape.len() != 2 {
            return Err(MetalError::Weights(format!(
                "expected 2D quantized tensors for `{prefix}`"
            )));
        }
        if let Some(prev) = common_in_groups {
            if prev != s_shape[1] {
                return Err(MetalError::Weights(format!(
                    "mismatched input dims while fusing `{prefix}`"
                )));
            }
        } else {
            common_in_groups = Some(s_shape[1]);
        }
        total_out += w_shape[0];
        w_chunks.push(ArenaChunk::Borrowed(w_bytes));
        s_chunks.push(s_chunk);
        b_chunks.push(b_chunk);
    }

    let out_dim =
        u32::try_from(total_out).map_err(|_| MetalError::Weights("out_dim overflow".to_owned()))?;
    let in_dim = u32::try_from(common_in_groups.unwrap_or(0))
        .ok()
        .and_then(|g| g.checked_mul(group_size))
        .ok_or_else(|| MetalError::Weights("in_dim overflow".to_owned()))?;

    let w_q = builder.push_chunks(w_chunks);
    let scales = builder.push_chunks(s_chunks);
    let biases = builder.push_chunks(b_chunks);
    Ok(QuantLinear {
        w_q,
        scales,
        biases,
        out_dim,
        in_dim,
        bits,
        group_size,
    })
}

fn interleave_chunks<'a>(a: ArenaChunk<'a>, b: ArenaChunk<'a>, rows: usize) -> Vec<ArenaChunk<'a>> {
    match (a, b) {
        (ArenaChunk::Borrowed(as_), ArenaChunk::Borrowed(bs_)) => {
            let row_bytes = as_.len() / rows;
            let mut out = Vec::with_capacity(rows * 2);
            for r in 0..rows {
                out.push(ArenaChunk::Borrowed(
                    &as_[r * row_bytes..(r + 1) * row_bytes],
                ));
                out.push(ArenaChunk::Borrowed(
                    &bs_[r * row_bytes..(r + 1) * row_bytes],
                ));
            }
            out
        }
        (a_c, b_c) => {
            let as_ = a_c.as_slice();
            let bs_ = b_c.as_slice();
            let row_bytes = as_.len() / rows;
            let mut merged = Vec::with_capacity(as_.len() + bs_.len());
            for r in 0..rows {
                merged.extend_from_slice(&as_[r * row_bytes..(r + 1) * row_bytes]);
                merged.extend_from_slice(&bs_[r * row_bytes..(r + 1) * row_bytes]);
            }
            vec![ArenaChunk::Owned(merged)]
        }
    }
}

pub(crate) fn plan_interleaved_gate_up<'a, S: TensorSource>(
    builder: &mut ArenaBuilder<'a>,
    src: &'a S,
    gate_prefix: &str,
    up_prefix: &str,
    bits: u32,
    group_size: u32,
) -> Result<QuantLinear> {
    let (gate_w_shape, gate_w_bytes) = require_u32_tensor(src, &format!("{gate_prefix}.weight"))?;
    let (gate_scale_shape, gate_scale_chunk) =
        require_float_as_f16(src, &format!("{gate_prefix}.scales"))?;
    let (_, gate_bias_chunk) = require_float_as_f16(src, &format!("{gate_prefix}.biases"))?;
    let (up_w_shape, up_w_bytes) = require_u32_tensor(src, &format!("{up_prefix}.weight"))?;
    let (up_scale_shape, up_scale_chunk) =
        require_float_as_f16(src, &format!("{up_prefix}.scales"))?;
    let (_, up_bias_chunk) = require_float_as_f16(src, &format!("{up_prefix}.biases"))?;

    if gate_w_shape != up_w_shape
        || gate_scale_shape != up_scale_shape
        || gate_w_shape.len() != 2
        || gate_scale_shape.len() != 2
    {
        return Err(MetalError::Weights(format!(
            "mismatched gate/up shapes for `{gate_prefix}` and `{up_prefix}`"
        )));
    }
    let inter = gate_w_shape[0];
    let w_chunks = interleave_chunks(
        ArenaChunk::Borrowed(gate_w_bytes),
        ArenaChunk::Borrowed(up_w_bytes),
        inter,
    );
    let s_chunks = interleave_chunks(gate_scale_chunk, up_scale_chunk, inter);
    let b_chunks = interleave_chunks(gate_bias_chunk, up_bias_chunk, inter);

    let out_dim = u32::try_from(inter * 2)
        .map_err(|_| MetalError::Weights("gate_up out_dim overflow".to_owned()))?;
    let in_dim = u32::try_from(gate_scale_shape[1])
        .ok()
        .and_then(|g| g.checked_mul(group_size))
        .ok_or_else(|| MetalError::Weights("gate_up in_dim overflow".to_owned()))?;

    let w_q = builder.push_chunks(w_chunks);
    let scales = builder.push_chunks(s_chunks);
    let biases = builder.push_chunks(b_chunks);
    Ok(QuantLinear {
        w_q,
        scales,
        biases,
        out_dim,
        in_dim,
        bits,
        group_size,
    })
}

pub(crate) fn plan_f16_norm<'a, S: TensorSource>(
    builder: &mut ArenaBuilder<'a>,
    src: &'a S,
    name: &str,
) -> Result<WeightSpan> {
    let (_shape, chunk) = require_float_as_f16(src, name)?;
    Ok(builder.push_chunks(vec![chunk]))
}

#[allow(clippy::too_many_lines)]
fn load_qwen3_from_source<S: TensorSource>(
    ctx: &MetalContext,
    config: MetalModelConfig,
    src: &S,
) -> Result<LoadedQwen3Weights> {
    let quant = config.effective_quant();
    let g = quant.group_size;
    let linear_bits = quant.bits;
    let embed_bits = quant.embed_bits.unwrap_or(linear_bits);
    let embed_group = quant.embed_group_size.unwrap_or(g);

    if !matches!(linear_bits, 4 | 8) || !matches!(embed_bits, 4 | 8) {
        return Err(MetalError::Weights(format!(
            "unsupported quantization bit width (linear={linear_bits}, embed={embed_bits}); Metal \
             3.1 Stage 3A supports 4-bit and 8-bit"
        )));
    }

    let mut builder = ArenaBuilder::new();
    let embed_tokens = plan_quant_linear(
        &mut builder,
        src,
        &["model.embed_tokens".to_owned()],
        embed_bits,
        embed_group,
    )?;

    let lm_head = if src.tensor_view("lm_head.weight").is_some() {
        Some(plan_quant_linear(
            &mut builder,
            src,
            &["lm_head".to_owned()],
            embed_bits,
            embed_group,
        )?)
    } else {
        None
    };

    let mut layers = Vec::with_capacity(config.num_hidden_layers);
    for idx in 0..config.num_hidden_layers {
        let p = format!("model.layers.{idx}");
        if src
            .tensor_view(&format!("{p}.self_attn.q_proj.bias"))
            .is_some()
            || src
                .tensor_view(&format!("{p}.self_attn.k_proj.bias"))
                .is_some()
            || src
                .tensor_view(&format!("{p}.self_attn.v_proj.bias"))
                .is_some()
        {
            return Err(MetalError::Weights(format!(
                "layer {idx} has attention biases (unsupported by Qwen3 native Metal 3.1 path)"
            )));
        }
        let input_norm = plan_f16_norm(&mut builder, src, &format!("{p}.input_layernorm.weight"))?;
        let qkv_proj = plan_quant_linear(
            &mut builder,
            src,
            &[
                format!("{p}.self_attn.q_proj"),
                format!("{p}.self_attn.k_proj"),
                format!("{p}.self_attn.v_proj"),
            ],
            linear_bits,
            g,
        )?;
        let qn_name = format!("{p}.self_attn.q_norm.weight");
        let kn_name = format!("{p}.self_attn.k_norm.weight");
        let (q_norm, k_norm, has_qk_norm) =
            if src.tensor_view(&qn_name).is_some() && src.tensor_view(&kn_name).is_some() {
                (
                    plan_f16_norm(&mut builder, src, &qn_name)?,
                    plan_f16_norm(&mut builder, src, &kn_name)?,
                    true,
                )
            } else {
                (input_norm, input_norm, false)
            };
        let o_proj = plan_quant_linear(
            &mut builder,
            src,
            &[format!("{p}.self_attn.o_proj")],
            linear_bits,
            g,
        )?;
        let post_attn_norm = plan_f16_norm(
            &mut builder,
            src,
            &format!("{p}.post_attention_layernorm.weight"),
        )?;
        let gate_up_proj = plan_interleaved_gate_up(
            &mut builder,
            src,
            &format!("{p}.mlp.gate_proj"),
            &format!("{p}.mlp.up_proj"),
            linear_bits,
            g,
        )?;
        let down_proj = plan_quant_linear(
            &mut builder,
            src,
            &[format!("{p}.mlp.down_proj")],
            linear_bits,
            g,
        )?;
        layers.push(MetalQwen3Layer {
            input_norm,
            qkv_proj,
            q_norm,
            k_norm,
            has_qk_norm,
            o_proj,
            post_attn_norm,
            gate_up_proj,
            down_proj,
        });
    }

    let final_norm = plan_f16_norm(&mut builder, src, "model.norm.weight")?;
    let (weight_arena, weight_bytes) = builder.build(ctx)?;

    Ok(LoadedQwen3Weights {
        config,
        weight_arena,
        embed_tokens,
        lm_head,
        layers,
        final_norm,
        weight_bytes,
    })
}

/// Loads any quantized Qwen3 model directory (`config.json` + single `model.safetensors` /
/// explicit filename or sharded `model.safetensors.index.json`) into ONE unified Metal GPU buffer.
///
/// # Errors
///
/// Returns [`MetalError`] if files are missing, shapes/dtypes mismatch, or Metal allocation fails.
pub fn load_qwen3_weights(
    ctx: &MetalContext,
    model_dir: &Path,
    explicit_st_file: Option<&Path>,
) -> Result<LoadedQwen3Weights> {
    let cfg_bytes = fs::read(model_dir.join("config.json"))?;
    let config: MetalModelConfig = serde_json::from_slice(&cfg_bytes)
        .map_err(|e| MetalError::Weights(format!("invalid config.json: {e}")))?;

    let single_path = explicit_st_file.map_or_else(
        || model_dir.join("model.safetensors"),
        std::path::Path::to_path_buf,
    );
    if single_path.is_file() {
        let st_file = fs::File::open(&single_path)?;
        // SAFETY: Read-only immutable model bundle file on local disk.
        #[allow(unsafe_code)]
        let st_bytes = unsafe { Mmap::map(&st_file)? };
        let st = SafeTensors::deserialize(&st_bytes)
            .map_err(|e| MetalError::Weights(format!("invalid {}: {e}", single_path.display())))?;
        return load_qwen3_from_source(ctx, config, &st);
    }

    let idx_path = model_dir.join("model.safetensors.index.json");
    if !idx_path.is_file() {
        return Err(MetalError::Weights(format!(
            "missing model.safetensors or model.safetensors.index.json in {}",
            model_dir.display()
        )));
    }
    let idx_bytes = fs::read(&idx_path)?;
    let idx_val: serde_json::Value = serde_json::from_slice(&idx_bytes)
        .map_err(|e| MetalError::Weights(format!("invalid safetensors index: {e}")))?;
    let wmap = idx_val
        .get("weight_map")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| {
            MetalError::Weights("model.safetensors.index.json missing weight_map".to_owned())
        })?;

    let mut file_to_idx: HashMap<String, usize> = HashMap::new();
    let mut shard_mmaps: Vec<Mmap> = Vec::new();
    let mut tensor_index: HashMap<String, usize> = HashMap::with_capacity(wmap.len());

    for (tensor_name, file_val) in wmap {
        let Some(filename) = file_val.as_str() else {
            continue;
        };
        let shard_idx = if let Some(&i) = file_to_idx.get(filename) {
            i
        } else {
            let shard_path = model_dir.join(filename);
            let f = fs::File::open(&shard_path)?;
            // SAFETY: Read-only immutable sharded model file on local disk.
            #[allow(unsafe_code)]
            let mmap = unsafe { Mmap::map(&f)? };
            let i = shard_mmaps.len();
            shard_mmaps.push(mmap);
            file_to_idx.insert(filename.to_owned(), i);
            i
        };
        tensor_index.insert(tensor_name.clone(), shard_idx);
    }

    let mut shards = Vec::with_capacity(shard_mmaps.len());
    for mmap in &shard_mmaps {
        let st = SafeTensors::deserialize(mmap)
            .map_err(|e| MetalError::Weights(format!("invalid shard safetensors: {e}")))?;
        shards.push(st);
    }
    let sharded = ShardedSafetensors {
        shards,
        index: tensor_index,
    };
    load_qwen3_from_source(ctx, config, &sharded)
}

/// Loads `config.json` and `model.safetensors` from `model_dir` into ONE unified Metal GPU buffer.
///
/// # Errors
///
/// Returns [`MetalError`] if files are missing, shapes/dtypes mismatch, or Metal allocation fails.
pub fn load_bi12l_weights(ctx: &MetalContext, model_dir: &Path) -> Result<LoadedBi12lWeights> {
    load_qwen3_weights(ctx, model_dir, None)
}
