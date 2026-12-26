//! Zero-MLX single-buffer safetensors loader for Chime Qwen3 models backed by
//! [`tensa_core::SafetensorsRepo`] and [`tensa_core::UnifiedArenaBuilder`] (`clade:RFC-66`,
//! `clade:RFC-67`, `clade:DES-509`).
//!
//! Packs ALL model tensors (including row-fused `qkv_proj` and interleaved `gate_up_proj`) into
//! ONE single 256-byte-aligned `MetalBuffer` (`weight_arena`) via direct `pread` with zero
//! `memmap2` virtual memory bloat and zero `unsafe` code.

use std::{collections::HashMap, fs, path::Path};

use half::{bf16, f16};
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;
use tensa_core::{ArenaWeightSpan, SafetensorsRepo, UnifiedArenaBuilder};

use crate::{
    buffer::{BufferView, MetalBuffer, StorageMode},
    context::MetalContext,
    error::{MetalError, Result},
};

/// Quantization section inside `config.json` (`quantization` or `quantization_config`).
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct MetalQuantConfig {
    /// Linear layer weight bit width (`4` or `8`).
    #[serde(default = "default_bits")]
    pub bits: u32,
    /// Affine quantization group size (`64` or `128`).
    #[serde(default = "default_group_size")]
    pub group_size: u32,
    /// Optional separate bit width for `embed_tokens` / `lm_head` (`4` or `8`).
    #[serde(default)]
    pub embed_bits: Option<u32>,
    /// Optional separate group size for `embed_tokens` / `lm_head`.
    #[serde(default)]
    pub embed_group_size: Option<u32>,
}

const fn default_bits() -> u32 {
    4
}
const fn default_group_size() -> u32 {
    64
}

impl Default for MetalQuantConfig {
    fn default() -> Self {
        Self {
            bits: 4,
            group_size: 64,
            embed_bits: Some(8),
            embed_group_size: None,
        }
    }
}

/// Model architecture hyperparameters parsed from `config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct MetalModelConfig {
    /// Vocabulary size (`36864` for BI-12L, `51648` for `edit_tagger`, `151936` for
    /// Qwen3-1.7B/4B).
    pub vocab_size: usize,
    /// Hidden dimension (`1024` / `2048` / `2560`).
    pub hidden_size: usize,
    /// `SwiGLU` intermediate dimension (`3072` / `6144` / `9728`).
    pub intermediate_size: usize,
    /// Number of Transformer layers (`6` / `12` / `28` / `36`).
    pub num_hidden_layers: usize,
    /// Number of query attention heads (`16` / `32`).
    pub num_attention_heads: usize,
    /// Number of key/value attention heads (`8`).
    pub num_key_value_heads: usize,
    /// Per-head dimension (`128` on Qwen3).
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    /// `RMSNorm` epsilon (`1e-6`).
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f32,
    /// `RoPE` base theta (`1_000_000.0`).
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// Self-Normalizing LM Head log partition constant (`Some(12.521881)` for BI-12L SNLM).
    #[serde(default)]
    pub snlm_log_z: Option<f32>,
    /// Optional `tie_word_embeddings` flag.
    #[serde(default)]
    pub tie_word_embeddings: Option<bool>,
    /// Native `mlx-lm` quantization metadata.
    #[serde(default)]
    pub quantization: Option<MetalQuantConfig>,
    /// Alternate `HuggingFace` / MLX quantization metadata field.
    #[serde(default)]
    pub quantization_config: Option<MetalQuantConfig>,
}

impl MetalModelConfig {
    /// Returns effective quantization config (`quantization`, then `quantization_config`, then
    /// BI-12L default).
    #[must_use]
    pub fn effective_quant(&self) -> MetalQuantConfig {
        self.quantization
            .or(self.quantization_config)
            .unwrap_or_default()
    }

    /// Returns effective per-head dimension (`head_dim` if non-zero, otherwise
    /// `hidden_size / num_attention_heads`).
    #[must_use]
    pub const fn effective_head_dim(&self) -> usize {
        if self.head_dim > 0 {
            self.head_dim
        } else if let Some(hd) = self.hidden_size.checked_div(self.num_attention_heads) {
            hd
        } else {
            128
        }
    }
}

const fn default_head_dim() -> usize {
    128
}
const fn default_eps() -> f32 {
    1e-6
}
const fn default_rope_theta() -> f32 {
    1_000_000.0
}

/// Byte span `(offset, len)` inside [`LoadedBi12lWeights::weight_arena`].
#[derive(Debug, Clone, Copy)]
pub struct WeightSpan {
    /// 256-byte aligned byte offset in `weight_arena`.
    pub offset: usize,
    /// Tensor byte length.
    pub len: usize,
}

impl From<ArenaWeightSpan> for WeightSpan {
    fn from(span: ArenaWeightSpan) -> Self {
        Self {
            offset: span.offset,
            len: span.len_bytes,
        }
    }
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
    /// Quantization bits (`3`, `4`, `6`, or `8`).
    pub bits: u32,
    /// Quantization group size (`32`, `64`, or `128`).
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

/// Thin facade over [`tensa_core::UnifiedArenaBuilder`] returning Chime [`WeightSpan`]s and
/// [`MetalBuffer`]s.
pub(crate) struct ArenaBuilder {
    inner: UnifiedArenaBuilder,
}

impl ArenaBuilder {
    pub(crate) const fn new() -> Self {
        Self {
            inner: UnifiedArenaBuilder::new(),
        }
    }

    pub(crate) fn push_owned_bytes(&mut self, bytes: Vec<u8>) -> Result<WeightSpan> {
        Ok(self.inner.push_owned_bytes(bytes)?.into())
    }

    pub(crate) fn push_raw_tensors(
        &mut self,
        repo: &SafetensorsRepo,
        names: &[&str],
    ) -> Result<WeightSpan> {
        Ok(self.inner.push_raw_tensors(repo, names)?.into())
    }

    pub(crate) fn push_tensors_as_f16(
        &mut self,
        repo: &SafetensorsRepo,
        names: &[&str],
    ) -> Result<WeightSpan> {
        Ok(self.inner.push_tensors_as_f16(repo, names)?.into())
    }

    pub(crate) fn build(
        self,
        ctx: &MetalContext,
        repo: Option<&SafetensorsRepo>,
    ) -> Result<(MetalBuffer, usize)> {
        let (buf, total) = self.inner.build(ctx.tensa_device(), repo)?;
        Ok((MetalBuffer::from_tensa(buf, StorageMode::Shared), total))
    }
}

/// Decodes raw bytes of an `F32`, `F16`, or `BF16` tensor into `Vec<f32>`.
fn decode_float_bytes_f32(name: &str, dtype: Dtype, data: &[u8]) -> Result<Vec<f32>> {
    match dtype {
        Dtype::F32 => Ok(data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect()),
        Dtype::F16 => Ok(data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f16::from_le_bytes(b).to_f32())
            .collect()),
        Dtype::BF16 => Ok(data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b).to_f32())
            .collect()),
        other => Err(MetalError::Weights(format!(
            "tensor `{name}` expected float dtype, got {other:?}"
        ))),
    }
}

/// Converts raw bytes of an `F16`, `BF16`, or `F32` tensor into validated FP16 bytes.
pub(crate) fn convert_bytes_to_f16(name: &str, dtype: Dtype, data: &[u8]) -> Result<Vec<u8>> {
    match dtype {
        Dtype::F16 => Ok(data.to_vec()),
        Dtype::BF16 => {
            let mut out = vec![0u8; data.len()];
            let mut has_non_finite = false;
            for (dst_pair, &src_pair) in out
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(data.as_chunks::<2>().0)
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
            Ok(out)
        }
        Dtype::F32 => {
            let mut out = Vec::with_capacity(data.len() / 2);
            for &quad in data.as_chunks::<4>().0 {
                let v = f32::from_le_bytes(quad);
                let h = f16::from_f32(v);
                if !h.is_finite() {
                    return Err(MetalError::Weights(format!(
                        "F32->FP16 overflow on tensor `{name}` (value={v})"
                    )));
                }
                out.extend_from_slice(&h.to_le_bytes());
            }
            Ok(out)
        }
        other => Err(MetalError::Weights(format!(
            "tensor `{name}` expected float dtype (F16/BF16/F32), got {other:?}"
        ))),
    }
}

/// Decodes a `F32`, `F16`, or `BF16` tensor from `st` into a host `Vec<f32>` along with its shape.
///
/// # Errors
///
/// Returns [`MetalError::Weights`] if the tensor is missing or uses a non-float dtype.
pub fn load_tensor_f32(st: &SafeTensors<'_>, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let view = st
        .tensor(name)
        .map_err(|_| MetalError::Weights(format!("missing tensor `{name}`")))?;
    let shape = view.shape().to_vec();
    let values = decode_float_bytes_f32(name, view.dtype(), view.data())?;
    Ok((shape, values))
}

fn require_u32_meta<'a>(repo: &'a SafetensorsRepo, name: &str) -> Result<&'a [usize]> {
    let meta = repo
        .meta(name)
        .ok_or_else(|| MetalError::Weights(format!("missing tensor `{name}`")))?;
    if meta.dtype != Dtype::U32 {
        return Err(MetalError::Weights(format!(
            "tensor `{name}` expected dtype U32, got {:?}",
            meta.dtype
        )));
    }
    Ok(&meta.shape)
}

fn require_float_meta<'a>(repo: &'a SafetensorsRepo, name: &str) -> Result<&'a [usize]> {
    let meta = repo
        .meta(name)
        .ok_or_else(|| MetalError::Weights(format!("missing tensor `{name}`")))?;
    if !matches!(meta.dtype, Dtype::F16 | Dtype::BF16 | Dtype::F32) {
        return Err(MetalError::Weights(format!(
            "tensor `{name}` expected float dtype (F16/BF16/F32), got {:?}",
            meta.dtype
        )));
    }
    Ok(&meta.shape)
}

pub(crate) fn plan_quant_linear(
    builder: &mut ArenaBuilder,
    repo: &SafetensorsRepo,
    prefixes: &[String],
    bits: u32,
    group_size: u32,
) -> Result<QuantLinear> {
    let mut w_names = Vec::with_capacity(prefixes.len());
    let mut s_names = Vec::with_capacity(prefixes.len());
    let mut b_names = Vec::with_capacity(prefixes.len());
    let mut total_out = 0usize;
    let mut common_in_groups: Option<usize> = None;

    for prefix in prefixes {
        let wn = format!("{prefix}.weight");
        let sn = format!("{prefix}.scales");
        let bn = format!("{prefix}.biases");
        let w_shape = require_u32_meta(repo, &wn)?;
        let s_shape = require_float_meta(repo, &sn)?;
        let _ = require_float_meta(repo, &bn)?;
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
        w_names.push(wn);
        s_names.push(sn);
        b_names.push(bn);
    }

    let out_dim =
        u32::try_from(total_out).map_err(|_| MetalError::Weights("out_dim overflow".to_owned()))?;
    let in_dim = u32::try_from(common_in_groups.unwrap_or(0))
        .ok()
        .and_then(|g| g.checked_mul(group_size))
        .ok_or_else(|| MetalError::Weights("in_dim overflow".to_owned()))?;

    let w_refs: Vec<&str> = w_names.iter().map(String::as_str).collect();
    let s_refs: Vec<&str> = s_names.iter().map(String::as_str).collect();
    let b_refs: Vec<&str> = b_names.iter().map(String::as_str).collect();

    let w_q = builder.push_raw_tensors(repo, &w_refs)?;
    let scales = builder.push_tensors_as_f16(repo, &s_refs)?;
    let biases = builder.push_tensors_as_f16(repo, &b_refs)?;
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

fn interleave_rows(a: &[u8], b: &[u8], rows: usize) -> Vec<u8> {
    let row_bytes = a.len() / rows;
    let mut merged = Vec::with_capacity(a.len() + b.len());
    for r in 0..rows {
        merged.extend_from_slice(&a[r * row_bytes..(r + 1) * row_bytes]);
        merged.extend_from_slice(&b[r * row_bytes..(r + 1) * row_bytes]);
    }
    merged
}

fn read_u32_vec(repo: &SafetensorsRepo, name: &str) -> Result<(Vec<usize>, Vec<u8>)> {
    let (meta, bytes) = repo
        .read_vec(name)
        .map_err(|_| MetalError::Weights(format!("missing tensor `{name}`")))?;
    if meta.dtype != Dtype::U32 {
        return Err(MetalError::Weights(format!(
            "tensor `{name}` expected dtype U32, got {:?}",
            meta.dtype
        )));
    }
    Ok((meta.shape.clone(), bytes))
}

fn read_f16_vec(repo: &SafetensorsRepo, name: &str) -> Result<(Vec<usize>, Vec<u8>)> {
    let (meta, raw) = repo
        .read_vec(name)
        .map_err(|_| MetalError::Weights(format!("missing tensor `{name}`")))?;
    let shape = meta.shape.clone();
    let bytes = convert_bytes_to_f16(name, meta.dtype, &raw)?;
    Ok((shape, bytes))
}

pub(crate) fn plan_interleaved_gate_up(
    builder: &mut ArenaBuilder,
    repo: &SafetensorsRepo,
    gate_prefix: &str,
    up_prefix: &str,
    bits: u32,
    group_size: u32,
) -> Result<QuantLinear> {
    let (gate_w_shape, gate_w_bytes) = read_u32_vec(repo, &format!("{gate_prefix}.weight"))?;
    let (gate_scale_shape, gate_scale_bytes) =
        read_f16_vec(repo, &format!("{gate_prefix}.scales"))?;
    let (_, gate_bias_bytes) = read_f16_vec(repo, &format!("{gate_prefix}.biases"))?;
    let (up_w_shape, up_w_bytes) = read_u32_vec(repo, &format!("{up_prefix}.weight"))?;
    let (up_scale_shape, up_scale_bytes) = read_f16_vec(repo, &format!("{up_prefix}.scales"))?;
    let (_, up_bias_bytes) = read_f16_vec(repo, &format!("{up_prefix}.biases"))?;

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
    let w_q = builder.push_owned_bytes(interleave_rows(&gate_w_bytes, &up_w_bytes, inter))?;
    let scales =
        builder.push_owned_bytes(interleave_rows(&gate_scale_bytes, &up_scale_bytes, inter))?;
    let biases =
        builder.push_owned_bytes(interleave_rows(&gate_bias_bytes, &up_bias_bytes, inter))?;

    let out_dim = u32::try_from(inter * 2)
        .map_err(|_| MetalError::Weights("gate_up out_dim overflow".to_owned()))?;
    let in_dim = u32::try_from(gate_scale_shape[1])
        .ok()
        .and_then(|g| g.checked_mul(group_size))
        .ok_or_else(|| MetalError::Weights("gate_up in_dim overflow".to_owned()))?;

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

pub(crate) fn plan_f16_norm(
    builder: &mut ArenaBuilder,
    repo: &SafetensorsRepo,
    name: &str,
) -> Result<WeightSpan> {
    let _ = require_float_meta(repo, name)?;
    builder.push_tensors_as_f16(repo, &[name])
}

fn plan_qwen3_layer(
    builder: &mut ArenaBuilder,
    repo: &SafetensorsRepo,
    idx: usize,
    linear_bits: u32,
    group_size: u32,
) -> Result<MetalQwen3Layer> {
    let p = format!("model.layers.{idx}");
    if repo.contains(&format!("{p}.self_attn.q_proj.bias"))
        || repo.contains(&format!("{p}.self_attn.k_proj.bias"))
        || repo.contains(&format!("{p}.self_attn.v_proj.bias"))
    {
        return Err(MetalError::Weights(format!(
            "layer {idx} has attention biases (unsupported by Qwen3 native Metal 3.1 path)"
        )));
    }
    let input_norm = plan_f16_norm(builder, repo, &format!("{p}.input_layernorm.weight"))?;
    let qkv_proj = plan_quant_linear(
        builder,
        repo,
        &[
            format!("{p}.self_attn.q_proj"),
            format!("{p}.self_attn.k_proj"),
            format!("{p}.self_attn.v_proj"),
        ],
        linear_bits,
        group_size,
    )?;
    let qn_name = format!("{p}.self_attn.q_norm.weight");
    let kn_name = format!("{p}.self_attn.k_norm.weight");
    let (q_norm, k_norm, has_qk_norm) = if repo.contains(&qn_name) && repo.contains(&kn_name) {
        (
            plan_f16_norm(builder, repo, &qn_name)?,
            plan_f16_norm(builder, repo, &kn_name)?,
            true,
        )
    } else {
        (input_norm, input_norm, false)
    };
    let o_proj = plan_quant_linear(
        builder,
        repo,
        &[format!("{p}.self_attn.o_proj")],
        linear_bits,
        group_size,
    )?;
    let post_attn_norm = plan_f16_norm(
        builder,
        repo,
        &format!("{p}.post_attention_layernorm.weight"),
    )?;
    let gate_up_proj = plan_interleaved_gate_up(
        builder,
        repo,
        &format!("{p}.mlp.gate_proj"),
        &format!("{p}.mlp.up_proj"),
        linear_bits,
        group_size,
    )?;
    let down_proj = plan_quant_linear(
        builder,
        repo,
        &[format!("{p}.mlp.down_proj")],
        linear_bits,
        group_size,
    )?;
    Ok(MetalQwen3Layer {
        input_norm,
        qkv_proj,
        q_norm,
        k_norm,
        has_qk_norm,
        o_proj,
        post_attn_norm,
        gate_up_proj,
        down_proj,
    })
}

fn load_qwen3_from_repo(
    ctx: &MetalContext,
    config: MetalModelConfig,
    repo: &SafetensorsRepo,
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
        repo,
        &["model.embed_tokens".to_owned()],
        embed_bits,
        embed_group,
    )?;

    let lm_head = if repo.contains("lm_head.weight") {
        Some(plan_quant_linear(
            &mut builder,
            repo,
            &["lm_head".to_owned()],
            embed_bits,
            embed_group,
        )?)
    } else {
        None
    };

    let mut layers = Vec::with_capacity(config.num_hidden_layers);
    for idx in 0..config.num_hidden_layers {
        layers.push(plan_qwen3_layer(&mut builder, repo, idx, linear_bits, g)?);
    }

    let final_norm = plan_f16_norm(&mut builder, repo, "model.norm.weight")?;
    let (weight_arena, weight_bytes) = builder.build(ctx, Some(repo))?;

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
/// explicit filename or sharded `model.safetensors.index.json`) into ONE unified Metal GPU buffer
/// via zero-`unsafe` direct `pread`.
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

    let repo = if let Some(explicit) = explicit_st_file {
        if explicit.is_file() {
            SafetensorsRepo::open_file(explicit)
                .map_err(|e| MetalError::Weights(format!("invalid {}: {e}", explicit.display())))?
        } else {
            SafetensorsRepo::open(model_dir).map_err(|e| {
                MetalError::Weights(format!(
                    "missing model.safetensors or model.safetensors.index.json in {}: {e}",
                    model_dir.display()
                ))
            })?
        }
    } else {
        SafetensorsRepo::open(model_dir).map_err(|e| {
            MetalError::Weights(format!(
                "missing model.safetensors or model.safetensors.index.json in {}: {e}",
                model_dir.display()
            ))
        })?
    };

    load_qwen3_from_repo(ctx, config, &repo)
}

/// Map from tensor name to `(shape, decoded_f32_values)`.
pub type F32TensorMap = HashMap<String, (Vec<usize>, Vec<f32>)>;

/// Loads a requested subset of float tensors (`F32`/`F16`/`BF16`) from a single `.safetensors`
/// file via direct `pread` and decodes each present tensor to `Vec<f32>`. Missing tensors are
/// silently omitted.
///
/// # Errors
///
/// Returns [`MetalError`] if the file cannot be opened/parsed or a requested tensor has a
/// non-float dtype.
pub fn load_optional_tensors_f32(path: &Path, names: &[&str]) -> Result<F32TensorMap> {
    let repo = SafetensorsRepo::open_file(path)
        .map_err(|e| MetalError::Weights(format!("invalid {}: {e}", path.display())))?;
    let mut out = HashMap::with_capacity(names.len());
    for &name in names {
        if repo.contains(name) {
            let (meta, raw) = repo.read_vec(name)?;
            let values = decode_float_bytes_f32(name, meta.dtype, &raw)?;
            out.insert(name.to_owned(), (meta.shape.clone(), values));
        }
    }
    Ok(out)
}

/// Loads `config.json` and `model.safetensors` from `model_dir` into ONE unified Metal GPU buffer.
///
/// # Errors
///
/// Returns [`MetalError`] if files are missing, shapes/dtypes mismatch, or Metal allocation fails.
pub fn load_bi12l_weights(ctx: &MetalContext, model_dir: &Path) -> Result<LoadedBi12lWeights> {
    load_qwen3_weights(ctx, model_dir, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::ARENA_ALIGN;

    #[test]
    fn arena_builder_aligns_spans_and_reads_back_exact_bytes() {
        if !MetalContext::is_available() {
            return;
        }
        let ctx = MetalContext::new().expect("MetalContext::new");
        let a = vec![0x11u8; 7];
        let mut b = vec![0x22u8; 10];
        b.extend_from_slice(&[0x33u8; 20]);
        let mut builder = ArenaBuilder::new();
        let span_a = builder.push_owned_bytes(a.clone()).expect("push a");
        let span_b = builder.push_owned_bytes(b.clone()).expect("push b");

        assert_eq!(span_a.offset, 0);
        assert_eq!(span_a.len, 7);
        assert_eq!(span_b.offset, ARENA_ALIGN);
        assert_eq!(span_b.len, 30);

        let (buf, total_bytes) = builder.build(&ctx, None).expect("ArenaBuilder::build");
        assert_eq!(total_bytes, ARENA_ALIGN + 30);

        let v_b = span_b.view(&buf).expect("span_b view");
        assert_eq!(v_b.offset(), ARENA_ALIGN);
        assert_eq!(v_b.len_bytes(), 30);

        let raw = buf.read_vec::<u8>(total_bytes).expect("read_vec");
        assert_eq!(&raw[0..7], &a[..]);
        assert_eq!(&raw[ARENA_ALIGN..ARENA_ALIGN + 30], &b[..]);

        let oob = WeightSpan {
            offset: total_bytes,
            len: 64,
        };
        assert!(oob.view(&buf).is_err());
    }

    #[test]
    fn model_config_effective_quant_and_head_dim_fallbacks() {
        let json = r#"{
            "vocab_size": 51648,
            "hidden_size": 1024,
            "num_hidden_layers": 12,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 0,
            "intermediate_size": 3072,
            "quantization": { "group_size": 64, "bits": 4, "embed_bits": 8 }
        }"#;
        let cfg: MetalModelConfig = serde_json::from_str(json).expect("parse MetalModelConfig");
        assert_eq!(cfg.effective_head_dim(), 64);
        let q = cfg.effective_quant();
        assert_eq!(q.group_size, 64);
        assert_eq!(q.bits, 4);
        assert_eq!(q.embed_bits, Some(8));
    }
}
