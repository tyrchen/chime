//! Zero-MLX native Apple Metal 3.1 `Qwen3-ASR` engine (`clade:RFC-67` Stage 3B).
//!
//! Runs the complete `Qwen3-ASR` stack (`AuT` 3-layer Conv2d + 24-layer Windowed Transformer
//! `AudioTower` + 28-layer Qwen3 Text Decoder + Dual-Path Audio/Decoder `LoRA` + Sparse GPU
//! `HotwordBiasTrie` + Fused GPU `argmax + logsumexp`) on portable AOT Metal 3.1 (`M1–M5`),
//! with two-level incremental audio caching:
//! - **L1 (1.0 s chunk CNN cache)**: caches completed 100-frame `conv2d1/2/3 + conv_out + pos_emb`
//!   chunks (`[13, d_model]`) so streaming previews never re-run the 3-layer CNN over completed
//!   seconds.
//! - **L2 (8.0 s window `AudioTower` cache)**: caches completed 800-frame (`104`-token) 24-layer
//!   Audio Transformer windows (`[104, output_dim]`), plus O(1) decoder KV prefix reuse over
//!   unchanged `[prefix_ids, window_feats]`.

use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
};

use half::{bf16, f16};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;

use crate::{
    buffer::{ARENA_ALIGN, BufferView, MetalBuffer, ScratchArena, StorageMode},
    context::{CommandBatch, ComputePipeline, MetalContext},
    error::{MetalError, Result},
    loader::{
        ArenaBuilder, MetalQwen3Layer, QuantLinear, WeightSpan, plan_f16_norm,
        plan_interleaved_gate_up, plan_quant_linear,
    },
    params::{
        ArgmaxParams, BiasActParams, CausalAttnParams, ConvReorderParams, DenseGemmParams,
        EmbedParams, Im2ColParams, LoraDownParams, LoraUpAddParams, NormParams, PosEmbChunkParams,
        QkRopeParams, QuantParams, SparseBiasEntry, SparseBiasParams, SwiGluParams,
        WindowedMhaParams,
    },
};

const PREFILL_CHUNK: usize = 384;
const CNN_CHUNK_BATCH: usize = 4;
const ARGMAX_BLOCKS: usize = 256;
const MAX_SPARSE_BIASES: usize = 4096;

/// Quantization section inside `voice_config.json`.
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct AsrQuantConfig {
    /// Affine quantization group size (typically `64`).
    pub group_size: u32,
    /// Bit width for `audio_tower` quantized linears (`4` or `8`).
    pub audio_bits: u32,
    /// Bit width for tied `embed_tokens` / `lm_head` (`4`, `6`, or `8`).
    pub embed_bits: u32,
    /// Bit width for Qwen3 decoder linears (`3`, `4`, or `8`).
    pub decoder_bits: u32,
}

/// `AuT` audio encoder section inside `voice_config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct AsrAudioConfig {
    /// Mel bins (`128`).
    pub num_mel_bins: usize,
    /// Encoder hidden dim (`896` or `1024`).
    pub d_model: usize,
    /// Conv2d hidden channels (`480`).
    pub downsample_hidden_size: usize,
    /// Multi-head attention heads (`14` or `16`).
    pub encoder_attention_heads: usize,
    /// FFN intermediate size (`3584` or `4096`).
    pub encoder_ffn_dim: usize,
    /// Number of encoder layers (`18` or `24`).
    pub encoder_layers: usize,
    /// Maximum positional embedding length (`1500`).
    pub max_source_positions: usize,
    /// Half-window (`50`, giving `chunk_size = 100` frames = 1.0 s).
    pub n_window: usize,
    /// Inference block-attention window (`800` frames = 8.0 s).
    pub n_window_infer: usize,
    /// Output projection dimension matching decoder hidden size (`1024` or `2048`).
    pub output_dim: usize,
}

/// Text decoder section inside `voice_config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct AsrTextConfig {
    /// Vocabulary size (`51648` or `151936`).
    pub vocab_size: usize,
    /// Hidden size (`1024` or `2048`).
    pub hidden_size: usize,
    /// `SwiGLU` intermediate size (`3072` or `6144`).
    pub intermediate_size: usize,
    /// Number of decoder layers (`28`).
    pub num_hidden_layers: usize,
    /// Number of query attention heads (`16`).
    pub num_attention_heads: usize,
    /// Number of KV heads (`8`).
    pub num_key_value_heads: usize,
    /// Per-head dimension (`128`).
    pub head_dim: usize,
    /// `RMSNorm` epsilon (`1e-6`).
    pub rms_norm_eps: f32,
    /// `RoPE` base theta (`1_000_000.0`).
    pub rope_theta: f32,
}

/// Top-level `voice_config.json` schema consumed by [`MetalQwen3Asr`].
#[derive(Debug, Clone, Deserialize)]
pub struct AsrVoiceConfig {
    /// Quantization configuration.
    pub quantization: AsrQuantConfig,
    /// Audio encoder hyperparameters.
    pub audio: AsrAudioConfig,
    /// Text decoder hyperparameters.
    pub text: AsrTextConfig,
}

#[derive(Debug, Clone, Deserialize, Default)]
struct LoraMetaJson {
    scale: Option<f32>,
    alpha: Option<f32>,
    rank: Option<usize>,
    quant_parity: Option<String>,
    vocab_size: Option<usize>,
}

#[derive(Debug, Clone, Copy)]
struct AsrLoraPair {
    a_mat: WeightSpan,
    b_mat: WeightSpan,
    rank: u32,
    in_dim: u32,
    out_dim: u32,
    scale: f32,
}

#[derive(Debug, Clone, Copy)]
struct DenseLinear {
    weight: WeightSpan,
    bias: WeightSpan,
    out_dim: u32,
    in_dim: u32,
}

#[derive(Debug)]
struct AudioLayerWeights {
    attn_ln_w: WeightSpan,
    attn_ln_b: WeightSpan,
    qkv_proj: QuantLinear,
    qkv_bias: WeightSpan,
    out_proj: QuantLinear,
    out_bias: WeightSpan,
    final_ln_w: WeightSpan,
    final_ln_b: WeightSpan,
    fc1: QuantLinear,
    fc1_bias: WeightSpan,
    fc2: QuantLinear,
    fc2_bias: WeightSpan,
    q_loras: Vec<AsrLoraPair>,
    k_loras: Vec<AsrLoraPair>,
    v_loras: Vec<AsrLoraPair>,
    out_loras: Vec<AsrLoraPair>,
}

#[derive(Debug, Default)]
struct DecoderLoraSlot {
    q: Vec<AsrLoraPair>,
    k: Vec<AsrLoraPair>,
    v: Vec<AsrLoraPair>,
    o: Vec<AsrLoraPair>,
    gate: Vec<AsrLoraPair>,
    up: Vec<AsrLoraPair>,
    down: Vec<AsrLoraPair>,
}

impl DecoderLoraSlot {
    fn has_gate_or_up(&self) -> bool {
        !self.gate.is_empty() || !self.up.is_empty()
    }
}

/// Two-level incremental audio feature cache (L1 1.0 s CNN chunks + L2 8.0 s `AudioTower` windows).
#[derive(Debug, Default)]
pub struct MetalAsrAudioCache {
    mel_max: f32,
    cnn_chunks: usize,
    cnn_feats: Vec<f16>,
    full_windows: usize,
    window_feats: Vec<f16>,
}

impl MetalAsrAudioCache {
    /// Creates an empty incremental audio cache.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            mel_max: 0.0,
            cnn_chunks: 0,
            cnn_feats: Vec::new(),
            full_windows: 0,
            window_feats: Vec::new(),
        }
    }

    /// Clears all cached L1 CNN chunks and L2 `AudioTower` windows.
    pub fn reset(&mut self) {
        self.mel_max = 0.0;
        self.cnn_chunks = 0;
        self.cnn_feats.clear();
        self.full_windows = 0;
        self.window_feats.clear();
    }
}

#[derive(Debug)]
struct AsrPipelines {
    embed_q4: Option<ComputePipeline>,
    embed_q6: Option<ComputePipeline>,
    embed_q8: Option<ComputePipeline>,
    rms_norm: ComputePipeline,
    layer_norm: ComputePipeline,
    im2col: ComputePipeline,
    gemm_f16: ComputePipeline,
    conv_reorder: ComputePipeline,
    add_pos_emb: ComputePipeline,
    add_bias_act: ComputePipeline,
    windowed_mha: ComputePipeline,
    qk_rope_scatter: ComputePipeline,
    causal_gqa_attn: ComputePipeline,
    copy_f16: ComputePipeline,
    swiglu_interleaved: ComputePipeline,
    lora_down: ComputePipeline,
    lora_up_add: ComputePipeline,
    apply_sparse_biases: ComputePipeline,
    argmax_s1: ComputePipeline,
    argmax_s2: ComputePipeline,
    argmax_lse_s1: ComputePipeline,
    argmax_lse_s2: ComputePipeline,
    qmv: HashMap<u32, ComputePipeline>,
    qmv_gate_up: HashMap<u32, ComputePipeline>,
    qmm_fixed: HashMap<(u32, usize), ComputePipeline>,
    qmm_gate_up: HashMap<(u32, usize), ComputePipeline>,
    qmm_tiled: HashMap<u32, ComputePipeline>,
}

impl AsrPipelines {
    fn load(ctx: &MetalContext, q: AsrQuantConfig) -> Result<Self> {
        let mut p = Self {
            embed_q4: None,
            embed_q6: None,
            embed_q8: None,
            rms_norm: ctx.pipeline("rms_norm_f16")?,
            layer_norm: ctx.pipeline("layer_norm_f16")?,
            im2col: ctx.pipeline("im2col_3x3_s2_p1_f16")?,
            gemm_f16: ctx.pipeline("gemm_f16_tiled")?,
            conv_reorder: ctx.pipeline("conv_reorder_f16")?,
            add_pos_emb: ctx.pipeline("add_pos_emb_chunks_f16")?,
            add_bias_act: ctx.pipeline("add_bias_act_f16")?,
            windowed_mha: ctx.pipeline("windowed_mha_f16")?,
            qk_rope_scatter: ctx.pipeline("qk_norm_rope_scatter_kv")?,
            causal_gqa_attn: ctx.pipeline("causal_gqa_attn_f16")?,
            copy_f16: ctx.pipeline("copy_f16")?,
            swiglu_interleaved: ctx.pipeline("swiglu_interleaved_f16")?,
            lora_down: ctx.pipeline("lora_down_f16")?,
            lora_up_add: ctx.pipeline("lora_up_add_f16")?,
            apply_sparse_biases: ctx.pipeline("apply_sparse_biases_f16")?,
            argmax_s1: ctx.pipeline("argmax_f16_stage1")?,
            argmax_s2: ctx.pipeline("argmax_f16_stage2")?,
            argmax_lse_s1: ctx.pipeline("argmax_lse_f16_stage1")?,
            argmax_lse_s2: ctx.pipeline("argmax_lse_f16_stage2")?,
            qmv: HashMap::new(),
            qmv_gate_up: HashMap::new(),
            qmm_fixed: HashMap::new(),
            qmm_gate_up: HashMap::new(),
            qmm_tiled: HashMap::new(),
        };
        match q.embed_bits {
            4 => p.embed_q4 = Some(ctx.pipeline("embed_lookup_q4")?),
            6 => p.embed_q6 = Some(ctx.pipeline("embed_lookup_q6")?),
            8 => p.embed_q8 = Some(ctx.pipeline("embed_lookup_q8")?),
            other => {
                return Err(MetalError::Weights(format!(
                    "unsupported ASR embed_bits={other} (expected 4, 6, or 8)"
                )));
            }
        }
        // Pre-compile all active quantization pipelines at load time (zero first-utterance JIT!)
        for bits in [q.audio_bits, q.embed_bits, q.decoder_bits] {
            if !matches!(bits, 3 | 4 | 6 | 8) {
                return Err(MetalError::Weights(format!(
                    "unsupported ASR quant bits={bits} (expected 3, 4, 6, or 8)"
                )));
            }
            if let std::collections::hash_map::Entry::Vacant(e) = p.qmv.entry(bits) {
                e.insert(ctx.pipeline(&format!("qmv_affine_{bits}b"))?);
            }
            if let std::collections::hash_map::Entry::Vacant(e) = p.qmm_tiled.entry(bits) {
                e.insert(ctx.pipeline(&format!("qmm_tiled_{bits}b"))?);
            }
            if matches!(bits, 3 | 4)
                && let std::collections::hash_map::Entry::Vacant(e) = p.qmv_gate_up.entry(bits)
            {
                e.insert(ctx.pipeline(&format!("qmv_gate_up_swiglu_{bits}b"))?);
            }
            for m in 2..=8 {
                if let std::collections::hash_map::Entry::Vacant(e) = p.qmm_fixed.entry((bits, m)) {
                    e.insert(ctx.pipeline(&format!("qmm_m{m}_{bits}b"))?);
                }
                if matches!(bits, 3 | 4)
                    && let std::collections::hash_map::Entry::Vacant(e) =
                        p.qmm_gate_up.entry((bits, m))
                {
                    e.insert(ctx.pipeline(&format!("qmm_gate_up_m{m}_{bits}b"))?);
                }
            }
        }
        Ok(p)
    }

    fn embed_pipe(&self, bits: u32) -> Result<&ComputePipeline> {
        match bits {
            4 => self.embed_q4.as_ref(),
            6 => self.embed_q6.as_ref(),
            8 => self.embed_q8.as_ref(),
            _ => None,
        }
        .ok_or_else(|| MetalError::Pipeline {
            name: format!("embed_lookup_q{bits}"),
            reason: "not loaded".to_owned(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_quant_matmul(
        &self,
        batch: &mut CommandBatch,
        x: BufferView<'_>,
        wa: &MetalBuffer,
        proj: &QuantLinear,
        y: BufferView<'_>,
        m: usize,
        add_residual: bool,
        fused_gate_up: bool,
    ) -> Result<()> {
        let m_u32 = u32::try_from(m).unwrap_or(1);
        let qp = QuantParams {
            m: m_u32,
            n: proj.out_dim,
            k: proj.in_dim,
            g: proj.group_size,
            add_residual: u32::from(add_residual),
        };
        let n_usize = proj.out_dim as usize;
        if m == 1 {
            let pipe = if fused_gate_up {
                self.qmv_gate_up.get(&proj.bits)
            } else {
                self.qmv.get(&proj.bits)
            }
            .ok_or_else(|| MetalError::Pipeline {
                name: format!("qmv_{}b", proj.bits),
                reason: "not loaded".to_owned(),
            })?;
            let sgs = n_usize.div_ceil(4);
            batch.set_pipeline(pipe)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, proj.w_q.view(wa)?)?;
            batch.set_buffer(2, proj.scales.view(wa)?)?;
            batch.set_buffer(3, proj.biases.view(wa)?)?;
            batch.set_buffer(4, y)?;
            batch.set_bytes(5, &qp)?;
            batch.dispatch_threads((32, sgs, 1), (32, 4.min(sgs.max(1)), 1))?;
            return Ok(());
        }

        if !fused_gate_up
            && m > 8
            && proj.in_dim.is_multiple_of(64)
            && let Some(tiled) = self.qmm_tiled.get(&proj.bits)
        {
            batch.set_pipeline(tiled)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, proj.w_q.view(wa)?)?;
            batch.set_buffer(2, proj.scales.view(wa)?)?;
            batch.set_buffer(3, proj.biases.view(wa)?)?;
            batch.set_buffer(4, y)?;
            batch.set_bytes(5, &qp)?;
            batch.dispatch_threadgroups((n_usize.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1))?;
            return Ok(());
        }

        let m_tile = m.min(8);
        let pipe = if fused_gate_up {
            self.qmm_gate_up.get(&(proj.bits, m_tile))
        } else {
            self.qmm_fixed.get(&(proj.bits, m_tile))
        }
        .ok_or_else(|| MetalError::Pipeline {
            name: format!("qmm_m{m_tile}_{}b", proj.bits),
            reason: "not loaded".to_owned(),
        })?;
        let sgs = n_usize.div_ceil(2);
        let m_tiles = m.div_ceil(m_tile);
        batch.set_pipeline(pipe)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, proj.w_q.view(wa)?)?;
        batch.set_buffer(2, proj.scales.view(wa)?)?;
        batch.set_buffer(3, proj.biases.view(wa)?)?;
        batch.set_buffer(4, y)?;
        batch.set_bytes(5, &qp)?;
        batch.dispatch_threads((32, sgs, m_tiles), (32, 4.min(sgs.max(1)), 1))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_lora_pair(
        &self,
        batch: &mut CommandBatch,
        x: BufferView<'_>,
        lora_arena: &MetalBuffer,
        pair: AsrLoraPair,
        low_buf: BufferView<'_>,
        y: BufferView<'_>,
        m: usize,
        out_row_stride: u32,
        col_offset: u32,
        col_stride: u32,
    ) -> Result<()> {
        let m_u32 = u32::try_from(m).unwrap_or(1);
        let dp = LoraDownParams {
            m: m_u32,
            r: pair.rank,
            k: pair.in_dim,
            scale: pair.scale,
        };
        batch.set_pipeline(&self.lora_down)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, pair.a_mat.view(lora_arena)?)?;
        batch.set_buffer(2, low_buf)?;
        batch.set_bytes(3, &dp)?;
        batch.dispatch_threadgroups((pair.rank as usize, m, 1), (32, 1, 1))?;

        let up = LoraUpAddParams {
            m: m_u32,
            n: pair.out_dim,
            r: pair.rank,
            out_row_stride,
            col_offset,
            col_stride,
        };
        batch.set_pipeline(&self.lora_up_add)?;
        batch.set_buffer(0, low_buf)?;
        batch.set_buffer(1, pair.b_mat.view(lora_arena)?)?;
        batch.set_buffer(2, y)?;
        batch.set_bytes(3, &up)?;
        let n_usize = pair.out_dim as usize;
        batch.dispatch_threads((n_usize, m, 1), (64.min(n_usize.max(1)), 1, 1))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_dense_gemm(
        &self,
        batch: &mut CommandBatch,
        x: BufferView<'_>,
        wa: &MetalBuffer,
        lin: DenseLinear,
        y: BufferView<'_>,
        m: usize,
        apply_gelu: bool,
        add_residual: bool,
    ) -> Result<()> {
        let gp = DenseGemmParams {
            m: u32::try_from(m).unwrap_or(1),
            n: lin.out_dim,
            k: lin.in_dim,
            has_bias: 1,
            apply_gelu: u32::from(apply_gelu),
            add_residual: u32::from(add_residual),
        };
        batch.set_pipeline(&self.gemm_f16)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, lin.weight.view(wa)?)?;
        batch.set_buffer(2, lin.bias.view(wa)?)?;
        batch.set_buffer(3, y)?;
        batch.set_bytes(4, &gp)?;
        batch.dispatch_threadgroups(
            ((lin.out_dim as usize).div_ceil(32), m.div_ceil(32), 1),
            (128, 1, 1),
        )?;
        Ok(())
    }
}

struct OwnedBytesBuilder {
    chunks: Vec<(usize, Vec<u8>)>,
    cursor: usize,
}

impl OwnedBytesBuilder {
    const fn new() -> Self {
        Self {
            chunks: Vec::new(),
            cursor: 0,
        }
    }

    fn push(&mut self, bytes: Vec<u8>) -> WeightSpan {
        let offset = (self.cursor + (ARENA_ALIGN - 1)) & !(ARENA_ALIGN - 1);
        let len = bytes.len();
        self.chunks.push((offset, bytes));
        self.cursor = offset + len.max(16);
        WeightSpan { offset, len }
    }

    fn build(self, ctx: &MetalContext) -> Result<MetalBuffer> {
        let mut buf = ctx.alloc_buffer(self.cursor.max(16), StorageMode::Shared)?;
        for (offset, bytes) in self.chunks {
            buf.write_bytes(offset, &bytes)?;
        }
        Ok(buf)
    }
}

fn parse_lora_key(key: &str) -> Option<(String, bool)> {
    let mut k = key;
    for strip in ["base_model.model.", "thinker."] {
        if let Some(rest) = k.strip_prefix(strip) {
            k = rest;
        }
    }
    for (suffix, is_b) in [
        (".lora_A.weight", false),
        (".lora_B.weight", true),
        (".lora_a.weight", false),
        (".lora_b.weight", true),
        (".lora_A", false),
        (".lora_B", true),
        (".lora_a", false),
        (".lora_b", true),
    ] {
        if let Some(prefix) = k.strip_suffix(suffix) {
            return Some((prefix.to_owned(), is_b));
        }
    }
    None
}

fn tensor_f16_bytes(st: &SafeTensors<'_>, name: &str) -> Result<(Vec<usize>, Vec<u8>)> {
    let view = st
        .tensor(name)
        .map_err(|_| MetalError::Weights(format!("missing tensor `{name}`")))?;
    let shape = view.shape().to_vec();
    let data = view.data();
    let bytes = match view.dtype() {
        Dtype::F16 => data.to_vec(),
        Dtype::BF16 => {
            let mut out = vec![0u8; data.len()];
            for (dst, &src) in out
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(data.as_chunks::<2>().0)
            {
                let v = bf16::from_le_bytes(src).to_f32();
                *dst = f16::from_f32(v).to_le_bytes();
            }
            out
        }
        Dtype::F32 => {
            let mut out = vec![0u8; data.len() / 2];
            for (dst, &src) in out
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(data.as_chunks::<4>().0)
            {
                let v = f32::from_le_bytes(src);
                *dst = f16::from_f32(v).to_le_bytes();
            }
            out
        }
        other => {
            return Err(MetalError::Weights(format!(
                "LoRA tensor `{name}` unsupported dtype {other:?}"
            )));
        }
    };
    Ok((shape, bytes))
}

type LoadedAsrLoras = (
    Option<MetalBuffer>,
    HashMap<String, Vec<AsrLoraPair>>,
    Vec<String>,
    usize,
);

struct AsrLoraAccumulator {
    builder: OwnedBytesBuilder,
    pairs: HashMap<String, Vec<AsrLoraPair>>,
    names: Vec<String>,
    max_rank: usize,
}

impl AsrLoraAccumulator {
    fn new() -> Self {
        Self {
            builder: OwnedBytesBuilder::new(),
            pairs: HashMap::new(),
            names: Vec::new(),
            max_rank: 0,
        }
    }

    fn ingest_adapter(
        &mut self,
        path: &Path,
        dir: &Path,
        base_quant_parity: &str,
        base_vocab_size: usize,
    ) -> Result<()> {
        let meta = read_lora_meta(path, dir);
        if let Some(ref qp) = meta.quant_parity
            && !qp.trim().is_empty()
            && !qp.trim().eq_ignore_ascii_case(base_quant_parity)
        {
            return Ok(());
        }
        if let Some(ev) = meta.vocab_size
            && ev != base_vocab_size
        {
            return Ok(());
        }

        let file = fs::File::open(path)?;
        // SAFETY: Read-only immutable LoRA `.safetensors` file on local disk.
        #[allow(unsafe_code)]
        let mmap = unsafe { Mmap::map(&file)? };
        let st = SafeTensors::deserialize(&mmap)
            .map_err(|e| MetalError::Weights(format!("invalid LoRA {}: {e}", path.display())))?;

        let mut pair_keys: HashMap<String, (Option<String>, Option<String>)> = HashMap::new();
        for name in st.names() {
            if let Some((prefix, is_b)) = parse_lora_key(name) {
                let entry = pair_keys.entry(prefix).or_insert((None, None));
                if is_b {
                    entry.1 = Some((*name).to_owned());
                } else {
                    entry.0 = Some((*name).to_owned());
                }
            }
        }
        let mut attached = false;
        let mut prefixes: Vec<String> = pair_keys.keys().cloned().collect();
        prefixes.sort();
        for prefix in prefixes {
            let Some((Some(ak), Some(bk))) = pair_keys.remove(&prefix) else {
                continue;
            };
            let (a_shape, a_bytes) = tensor_f16_bytes(&st, &ak)?;
            let (b_shape, b_bytes) = tensor_f16_bytes(&st, &bk)?;
            if a_shape.len() != 2 || b_shape.len() != 2 || a_shape[0] != b_shape[1] {
                continue;
            }
            let r_usize = a_shape[0];
            if r_usize == 0 {
                continue;
            }
            self.max_rank = self.max_rank.max(r_usize);
            #[allow(clippy::cast_precision_loss)]
            let scale = meta.scale.unwrap_or_else(|| match (meta.alpha, meta.rank) {
                (Some(alpha), Some(r)) if r > 0 => alpha / (r as f32),
                (Some(alpha), None) => alpha / (r_usize as f32),
                _ => 1.0,
            });
            let a_mat = self.builder.push(a_bytes);
            let b_mat = self.builder.push(b_bytes);
            self.pairs.entry(prefix).or_default().push(AsrLoraPair {
                a_mat,
                b_mat,
                rank: u32::try_from(r_usize).unwrap_or(1),
                in_dim: u32::try_from(a_shape[1]).unwrap_or(1),
                out_dim: u32::try_from(b_shape[0]).unwrap_or(1),
                scale,
            });
            attached = true;
        }
        if attached {
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("lora")
                .to_owned();
            self.names.push(stem);
        }
        Ok(())
    }
}

fn discover_asr_lora_files(dir: &Path) -> Vec<PathBuf> {
    let mut adapter_files = Vec::new();
    let single = dir.join("lora.safetensors");
    if single.is_file() {
        adapter_files.push(single);
    }
    let adapters_dir = dir.join("adapters");
    if adapters_dir.is_dir()
        && let Ok(entries) = fs::read_dir(&adapters_dir)
    {
        let mut found: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file() && p.extension().is_some_and(|ext| ext == "safetensors"))
            .collect();
        found.sort();
        adapter_files.extend(found);
    }
    adapter_files
}

fn read_lora_meta(path: &Path, dir: &Path) -> LoraMetaJson {
    let cfg_path = path.with_extension("json");
    let fallback_cfg = dir.join("lora_config.json");
    if cfg_path.is_file() {
        fs::read_to_string(&cfg_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    } else if fallback_cfg.is_file() {
        fs::read_to_string(&fallback_cfg)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    } else {
        LoraMetaJson::default()
    }
}

fn load_asr_loras(
    ctx: &MetalContext,
    dir: &Path,
    base_quant_parity: &str,
    base_vocab_size: usize,
) -> Result<LoadedAsrLoras> {
    let adapter_files = discover_asr_lora_files(dir);
    if adapter_files.is_empty() {
        return Ok((None, HashMap::new(), Vec::new(), 0));
    }
    let mut acc = AsrLoraAccumulator::new();
    for path in &adapter_files {
        acc.ingest_adapter(path, dir, base_quant_parity, base_vocab_size)?;
    }
    if acc.names.is_empty() {
        return Ok((None, HashMap::new(), Vec::new(), 0));
    }
    let arena = acc.builder.build(ctx)?;
    Ok((Some(arena), acc.pairs, acc.names, acc.max_rank))
}

fn plan_audio_layers<'a>(
    builder: &mut ArenaBuilder<'a>,
    st: &'a SafeTensors<'a>,
    cfg: &AsrVoiceConfig,
    lora_map: &mut HashMap<String, Vec<AsrLoraPair>>,
) -> Result<Vec<AudioLayerWeights>> {
    let q = cfg.quantization;
    let mut audio_layers = Vec::with_capacity(cfg.audio.encoder_layers);
    for i in 0..cfg.audio.encoder_layers {
        let p = format!("audio_tower.layers.{i}");
        let attn_ln_w = plan_f16_norm(builder, st, &format!("{p}.self_attn_layer_norm.weight"))?;
        let attn_ln_b = plan_f16_norm(builder, st, &format!("{p}.self_attn_layer_norm.bias"))?;
        let qp = format!("{p}.self_attn.q_proj");
        let kp = format!("{p}.self_attn.k_proj");
        let vp = format!("{p}.self_attn.v_proj");
        let op = format!("{p}.self_attn.out_proj");
        let qkv_proj = plan_quant_linear(
            builder,
            st,
            &[qp.clone(), kp.clone(), vp.clone()],
            q.audio_bits,
            q.group_size,
        )?;
        let qkv_bias = plan_concat_f16(
            builder,
            st,
            &[
                format!("{qp}.bias"),
                format!("{kp}.bias"),
                format!("{vp}.bias"),
            ],
        )?;
        let out_proj = plan_quant_linear(
            builder,
            st,
            std::slice::from_ref(&op),
            q.audio_bits,
            q.group_size,
        )?;
        let out_bias = plan_f16_norm(builder, st, &format!("{op}.bias"))?;
        let final_ln_w = plan_f16_norm(builder, st, &format!("{p}.final_layer_norm.weight"))?;
        let final_ln_b = plan_f16_norm(builder, st, &format!("{p}.final_layer_norm.bias"))?;
        let fc1 = plan_quant_linear(
            builder,
            st,
            &[format!("{p}.fc1")],
            q.audio_bits,
            q.group_size,
        )?;
        let fc1_bias = plan_f16_norm(builder, st, &format!("{p}.fc1.bias"))?;
        let fc2 = plan_quant_linear(
            builder,
            st,
            &[format!("{p}.fc2")],
            q.audio_bits,
            q.group_size,
        )?;
        let fc2_bias = plan_f16_norm(builder, st, &format!("{p}.fc2.bias"))?;
        audio_layers.push(AudioLayerWeights {
            attn_ln_w,
            attn_ln_b,
            qkv_proj,
            qkv_bias,
            out_proj,
            out_bias,
            final_ln_w,
            final_ln_b,
            fc1,
            fc1_bias,
            fc2,
            fc2_bias,
            q_loras: lora_map.remove(&qp).unwrap_or_default(),
            k_loras: lora_map.remove(&kp).unwrap_or_default(),
            v_loras: lora_map.remove(&vp).unwrap_or_default(),
            out_loras: lora_map.remove(&op).unwrap_or_default(),
        });
    }
    Ok(audio_layers)
}

fn plan_decoder_layers<'a>(
    builder: &mut ArenaBuilder<'a>,
    st: &'a SafeTensors<'a>,
    cfg: &AsrVoiceConfig,
    lora_map: &mut HashMap<String, Vec<AsrLoraPair>>,
) -> Result<(Vec<MetalQwen3Layer>, Vec<DecoderLoraSlot>)> {
    let q = cfg.quantization;
    let mut decoder_layers = Vec::with_capacity(cfg.text.num_hidden_layers);
    let mut decoder_loras = Vec::with_capacity(cfg.text.num_hidden_layers);
    for i in 0..cfg.text.num_hidden_layers {
        let p = format!("model.layers.{i}");
        let input_norm = plan_f16_norm(builder, st, &format!("{p}.input_layernorm.weight"))?;
        let qp = format!("{p}.self_attn.q_proj");
        let kp = format!("{p}.self_attn.k_proj");
        let vp = format!("{p}.self_attn.v_proj");
        let op = format!("{p}.self_attn.o_proj");
        let gp = format!("{p}.mlp.gate_proj");
        let up = format!("{p}.mlp.up_proj");
        let dp = format!("{p}.mlp.down_proj");
        let qkv_proj = plan_quant_linear(
            builder,
            st,
            &[qp.clone(), kp.clone(), vp.clone()],
            q.decoder_bits,
            q.group_size,
        )?;
        let q_norm = plan_f16_norm(builder, st, &format!("{p}.self_attn.q_norm.weight"))?;
        let k_norm = plan_f16_norm(builder, st, &format!("{p}.self_attn.k_norm.weight"))?;
        let o_proj = plan_quant_linear(
            builder,
            st,
            std::slice::from_ref(&op),
            q.decoder_bits,
            q.group_size,
        )?;
        let post_attn_norm =
            plan_f16_norm(builder, st, &format!("{p}.post_attention_layernorm.weight"))?;
        let gate_up_proj =
            plan_interleaved_gate_up(builder, st, &gp, &up, q.decoder_bits, q.group_size)?;
        let down_proj = plan_quant_linear(
            builder,
            st,
            std::slice::from_ref(&dp),
            q.decoder_bits,
            q.group_size,
        )?;
        decoder_layers.push(MetalQwen3Layer {
            input_norm,
            qkv_proj,
            q_norm,
            k_norm,
            has_qk_norm: true,
            o_proj,
            post_attn_norm,
            gate_up_proj,
            down_proj,
        });
        decoder_loras.push(DecoderLoraSlot {
            q: lora_map.remove(&qp).unwrap_or_default(),
            k: lora_map.remove(&kp).unwrap_or_default(),
            v: lora_map.remove(&vp).unwrap_or_default(),
            o: lora_map.remove(&op).unwrap_or_default(),
            gate: lora_map.remove(&gp).unwrap_or_default(),
            up: lora_map.remove(&up).unwrap_or_default(),
            down: lora_map.remove(&dp).unwrap_or_default(),
        });
    }
    Ok((decoder_layers, decoder_loras))
}

fn plan_dense_linear<'a>(
    builder: &mut ArenaBuilder<'a>,
    st: &'a SafeTensors<'a>,
    prefix: &str,
) -> Result<DenseLinear> {
    let w_name = format!("{prefix}.weight");
    let b_name = format!("{prefix}.bias");
    let w_view = st
        .tensor(&w_name)
        .map_err(|_| MetalError::Weights(format!("missing tensor `{w_name}`")))?;
    let w_shape = w_view.shape();
    let out_dim = u32::try_from(w_shape[0])
        .map_err(|_| MetalError::Weights(format!("out_dim overflow on `{w_name}`")))?;
    let in_dim_usize: usize = w_shape[1..].iter().product();
    let in_dim = u32::try_from(in_dim_usize)
        .map_err(|_| MetalError::Weights(format!("in_dim overflow on `{w_name}`")))?;
    let weight = plan_f16_norm(builder, st, &w_name)?;
    let bias = plan_f16_norm(builder, st, &b_name)?;
    Ok(DenseLinear {
        weight,
        bias,
        out_dim,
        in_dim,
    })
}

fn plan_concat_f16<'a>(
    builder: &mut ArenaBuilder<'a>,
    st: &'a SafeTensors<'a>,
    names: &[String],
) -> Result<WeightSpan> {
    let mut slices = Vec::with_capacity(names.len());
    for name in names {
        let view = st
            .tensor(name)
            .map_err(|_| MetalError::Weights(format!("missing tensor `{name}`")))?;
        if view.dtype() != Dtype::F16 {
            return Err(MetalError::Weights(format!(
                "expected F16 bias `{name}`, got {:?}",
                view.dtype()
            )));
        }
        slices.push(view.data());
    }
    Ok(builder.push_slices_borrowed(slices))
}

/// Computes `AuT` CNN output frame count matching `crates/voice/src/model.rs::feat_out_len`.
#[must_use]
pub const fn asr_feat_out_len(input_len: usize) -> usize {
    let leave = input_len % 100;
    let extra = if leave == 0 {
        0
    } else {
        let f1 = (leave - 1) / 2 + 1;
        let f2 = (f1 - 1) / 2 + 1;
        (f2 - 1) / 2 + 1
    };
    extra + (input_len / 100) * 13
}

fn build_sinusoidal_pos_emb_f16(length: usize, channels: usize) -> Vec<f16> {
    let half = channels / 2;
    #[allow(clippy::cast_precision_loss)]
    let log_inc = (10_000.0_f64).ln() / ((half - 1) as f64);
    let inv: Vec<f64> = (0..half)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            (-log_inc * (i as f64)).exp()
        })
        .collect();
    let mut out = vec![f16::ZERO; length * channels];
    for pos in 0..length {
        #[allow(clippy::cast_precision_loss)]
        let p = pos as f64;
        let row = pos * channels;
        for (i, &w) in inv.iter().enumerate() {
            let ang = p * w;
            #[allow(clippy::cast_possible_truncation)]
            {
                out[row + i] = f16::from_f32(ang.sin() as f32);
                out[row + half + i] = f16::from_f32(ang.cos() as f32);
            }
        }
    }
    out
}

/// Complete zero-MLX native Metal 3.1 `Qwen3-ASR` inference engine.
#[derive(Debug)]
pub struct MetalQwen3Asr {
    ctx: MetalContext,
    pipes: AsrPipelines,
    cfg: AsrVoiceConfig,
    weight_arena: MetalBuffer,
    lora_arena: Option<MetalBuffer>,
    active_lora_names: Vec<String>,
    max_lora_rank: usize,
    // AudioTower weights
    conv: [DenseLinear; 3],
    conv_out: QuantLinear,
    pos_emb_buf: MetalBuffer,
    audio_layers: Vec<AudioLayerWeights>,
    ln_post_w: WeightSpan,
    ln_post_b: WeightSpan,
    proj1: DenseLinear,
    proj2: DenseLinear,
    // Text Decoder weights
    embed_tokens: QuantLinear,
    decoder_layers: Vec<MetalQwen3Layer>,
    decoder_loras: Vec<DecoderLoraSlot>,
    final_norm: WeightSpan,
    // Working memory (lazy allocated, released on `trim_memory`)
    max_kv_slots: usize,
    kv_layer_bytes: usize,
    audio_scratch_bytes: usize,
    decoder_scratch_bytes: usize,
    audio_arena: Option<ScratchArena>,
    decoder_arena: Option<ScratchArena>,
    kv_pool: Option<MetalBuffer>,
    // Shared IO staging buffers
    mel_in_buf: MetalBuffer,
    cnn_out_buf: MetalBuffer,
    audio_io_buf: MetalBuffer,
    embed_in_buf: MetalBuffer,
    token_ids_buf: MetalBuffer,
    rope_offsets_buf: MetalBuffer,
    write_slots_buf: MetalBuffer,
    sparse_bias_buf: MetalBuffer,
    argmax_ids_buf: MetalBuffer,
    argmax_lps_buf: MetalBuffer,
    // Exact causal Decoder KV prefix cache (reuses `[prefix_ids, cached_audio_windows]` across
    // streaming ticks & final flush with 100% byte-for-byte bit-exactness)
    kv_prefix_ids: Vec<u32>,
    kv_cached_audio_feats: Vec<f16>,
}

impl MetalQwen3Asr {
    /// Loads a quantized `Qwen3-ASR` voice pack (`voice_config.json`, `model.safetensors`, and
    /// optional compatible `lora.safetensors` / `adapters/*.safetensors`) onto native Metal 3.1.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if files are missing, quantization is unsupported, or GPU init fails.
    pub fn load_from_dir(dir: &Path, max_kv_slots: usize) -> Result<Self> {
        let cfg_raw = fs::read_to_string(dir.join("voice_config.json"))?;
        let cfg: AsrVoiceConfig = serde_json::from_str(&cfg_raw)
            .map_err(|e| MetalError::Weights(format!("invalid voice_config.json: {e}")))?;

        let ctx = MetalContext::new()?;
        let pipes = AsrPipelines::load(&ctx, cfg.quantization)?;

        let q = cfg.quantization;
        let base_quant_parity = format!(
            "a{}e{}d{}-g{}",
            q.audio_bits, q.embed_bits, q.decoder_bits, q.group_size
        );
        let (lora_arena, mut lora_map, active_lora_names, max_lora_rank) =
            load_asr_loras(&ctx, dir, &base_quant_parity, cfg.text.vocab_size)?;

        let st_path = dir.join("model.safetensors");
        let st_file = fs::File::open(&st_path)?;
        // SAFETY: Read-only immutable ASR model file on local disk.
        #[allow(unsafe_code)]
        let st_mmap = unsafe { Mmap::map(&st_file)? };
        let st = SafeTensors::deserialize(&st_mmap)
            .map_err(|e| MetalError::Weights(format!("invalid {}: {e}", st_path.display())))?;

        let mut builder = ArenaBuilder::new();
        let conv = [
            plan_dense_linear(&mut builder, &st, "audio_tower.conv2d1")?,
            plan_dense_linear(&mut builder, &st, "audio_tower.conv2d2")?,
            plan_dense_linear(&mut builder, &st, "audio_tower.conv2d3")?,
        ];
        let conv_out = plan_quant_linear(
            &mut builder,
            &st,
            &["audio_tower.conv_out".to_owned()],
            q.audio_bits,
            q.group_size,
        )?;

        let audio_layers = plan_audio_layers(&mut builder, &st, &cfg, &mut lora_map)?;
        let ln_post_w = plan_f16_norm(&mut builder, &st, "audio_tower.ln_post.weight")?;
        let ln_post_b = plan_f16_norm(&mut builder, &st, "audio_tower.ln_post.bias")?;
        let proj1 = plan_dense_linear(&mut builder, &st, "audio_tower.proj1")?;
        let proj2 = plan_dense_linear(&mut builder, &st, "audio_tower.proj2")?;

        let embed_tokens = plan_quant_linear(
            &mut builder,
            &st,
            &["model.embed_tokens".to_owned()],
            q.embed_bits,
            q.group_size,
        )?;
        let (decoder_layers, decoder_loras) =
            plan_decoder_layers(&mut builder, &st, &cfg, &mut lora_map)?;
        let final_norm = plan_f16_norm(&mut builder, &st, "model.norm.weight")?;
        let (weight_arena, _) = builder.build(&ctx)?;

        let pos_emb_f16 =
            build_sinusoidal_pos_emb_f16(cfg.audio.max_source_positions, cfg.audio.d_model);
        let mut pos_emb_buf = ctx.alloc_buffer(pos_emb_f16.len() * 2, StorageMode::Shared)?;
        pos_emb_buf.write_slice(&pos_emb_f16)?;

        let max_slots = max_kv_slots.max(256);
        let kv_layer_bytes = max_slots * cfg.text.num_key_value_heads * cfg.text.head_dim * 2;
        let audio_scratch_bytes = 52 * 1024 * 1024;
        let decoder_scratch_bytes = compute_asr_decoder_scratch_bytes(&cfg, max_lora_rank);
        let io = AsrStagingBuffers::alloc(&ctx, &cfg)?;

        Ok(Self {
            ctx,
            pipes,
            cfg,
            weight_arena,
            lora_arena,
            active_lora_names,
            max_lora_rank,
            conv,
            conv_out,
            pos_emb_buf,
            audio_layers,
            ln_post_w,
            ln_post_b,
            proj1,
            proj2,
            embed_tokens,
            decoder_layers,
            decoder_loras,
            final_norm,
            max_kv_slots: max_slots,
            kv_layer_bytes,
            audio_scratch_bytes,
            decoder_scratch_bytes,
            audio_arena: None,
            decoder_arena: None,
            kv_pool: None,
            mel_in_buf: io.mel_in,
            cnn_out_buf: io.cnn_out,
            audio_io_buf: io.audio_io,
            embed_in_buf: io.embed_in,
            token_ids_buf: io.token_ids,
            rope_offsets_buf: io.rope_offsets,
            write_slots_buf: io.write_slots,
            sparse_bias_buf: io.sparse_bias,
            argmax_ids_buf: io.argmax_ids,
            argmax_lps_buf: io.argmax_lps,
            kv_prefix_ids: Vec::new(),
            kv_cached_audio_feats: Vec::new(),
        })
    }

    /// Returns names of attached external `LoRA` adapters.
    #[must_use]
    pub fn active_lora_names(&self) -> &[String] {
        &self.active_lora_names
    }

    /// Returns active GPU device name.
    #[must_use]
    pub fn device_name(&self) -> &str {
        self.ctx.device_name()
    }

    /// Releases Private KV pool & scratchpad arenas back to macOS unified memory while idle.
    pub fn trim_memory(&mut self) {
        self.audio_arena = None;
        self.decoder_arena = None;
        self.kv_pool = None;
        self.kv_prefix_ids.clear();
        self.kv_cached_audio_feats.clear();
    }

    fn ensure_audio_arena(&mut self) -> Result<()> {
        if self.audio_arena.is_none() {
            self.audio_arena = Some(self.ctx.alloc_arena(self.audio_scratch_bytes)?);
        }
        Ok(())
    }

    fn ensure_decoder_memory(&mut self) -> Result<()> {
        if self.decoder_arena.is_none() {
            self.decoder_arena = Some(self.ctx.alloc_arena(self.decoder_scratch_bytes)?);
        }
        if self.kv_pool.is_none() {
            let total = self.cfg.text.num_hidden_layers * 2 * self.kv_layer_bytes;
            self.kv_pool = Some(self.ctx.alloc_buffer(total, StorageMode::Private)?);
        }
        Ok(())
    }

    /// Encodes `[128, feat_len]` row-major `f32` log-mel into `[seq_len, output_dim]` FP16 audio
    /// features using L1 (1.0 s CNN chunk) + L2 (8.0 s `AudioTower` window) incremental caching.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if `feat_len == 0` or Metal execution fails.
    pub fn encode_audio_f32(
        &mut self,
        mel_128_by_t: &[f32],
        feat_len: usize,
        mel_max: f32,
        mut cache: Option<&mut MetalAsrAudioCache>,
    ) -> Result<(Vec<f16>, usize)> {
        if feat_len == 0 {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalQwen3Asr::encode_audio_f32",
                reason: "empty mel spectrogram".to_owned(),
            });
        }
        let layout = AudioWindowLayout::from_cfg(&self.cfg.audio, feat_len);

        // Validate L1/L2 caches against loudness drift & timeline shrink
        if let Some(c) = cache.as_deref_mut()
            && (c.full_windows > layout.full_windows
                || c.cnn_chunks > layout.full_chunks
                || ((c.cnn_chunks > 0 || c.full_windows > 0) && (mel_max - c.mel_max).abs() > 0.05))
        {
            c.reset();
        }

        let reused_windows = cache.as_deref().map_or(0, |c| c.full_windows);
        let tail_cnn_feats = self.compute_tail_cnn_feats(
            mel_128_by_t,
            feat_len,
            mel_max,
            layout,
            reused_windows,
            cache.as_deref_mut(),
        )?;

        // 2. Run 24-layer AudioTower Transformer ONLY on uncached windows `[reused_windows..)`
        let tail_seq_len = tail_cnn_feats.len() / layout.d_model;
        let tail_out = if tail_seq_len > 0 {
            self.run_audio_transformer_windows(&tail_cnn_feats, tail_seq_len, layout.win_cnn)?
        } else {
            Vec::new()
        };

        // Stitch L2 cached windows + newly encoded tail windows
        let mut full_out =
            Vec::with_capacity((reused_windows * layout.win_cnn + tail_seq_len) * layout.out_dim);
        if let Some(c) = cache.as_deref()
            && reused_windows > 0
        {
            full_out.extend_from_slice(&c.window_feats);
        }
        full_out.extend_from_slice(&tail_out);
        let total_seq = full_out.len() / layout.out_dim;

        // Update L2 window cache if new full 8.0 s windows completed
        if let Some(c) = cache
            && layout.full_windows > c.full_windows
        {
            let keep_elems = layout.full_windows * layout.win_cnn * layout.out_dim;
            if keep_elems <= full_out.len() {
                c.window_feats.clear();
                c.window_feats.extend_from_slice(&full_out[..keep_elems]);
                c.full_windows = layout.full_windows;
                c.mel_max = mel_max;
            }
        }

        Ok((full_out, total_seq))
    }

    fn compute_tail_cnn_feats(
        &mut self,
        mel_128_by_t: &[f32],
        feat_len: usize,
        mel_max: f32,
        layout: AudioWindowLayout,
        reused_windows: usize,
        cache: Option<&mut MetalAsrAudioCache>,
    ) -> Result<Vec<f16>> {
        let reused_cnn_chunks = cache.as_deref().map_or(0, |c| {
            c.cnn_chunks.max(reused_windows * layout.chunks_per_win)
        });
        let tail_start_chunk = reused_windows * layout.chunks_per_win;
        let mut tail_cnn_feats: Vec<f16> = Vec::new();
        if let Some(c) = cache.as_deref()
            && reused_cnn_chunks > tail_start_chunk
        {
            let keep_from = tail_start_chunk * layout.chunk_cnn * layout.d_model;
            let keep_to = reused_cnn_chunks * layout.chunk_cnn * layout.d_model;
            if keep_to <= c.cnn_feats.len() {
                tail_cnn_feats.extend_from_slice(&c.cnn_feats[keep_from..keep_to]);
            }
        }

        let compute_from_chunk = if tail_cnn_feats.is_empty() {
            tail_start_chunk
        } else {
            reused_cnn_chunks
        };
        let mut newly_computed_full_cnn: Vec<f16> = Vec::new();
        let mut newly_computed_full_count = 0usize;

        let max_chunk_len = if layout.num_chunks > 1 {
            layout.chunk_size
        } else {
            feat_len
        };
        let mut c_idx = compute_from_chunk;
        while c_idx < layout.num_chunks {
            let batch_end = (c_idx + CNN_CHUNK_BATCH).min(layout.num_chunks);
            let b = batch_end - c_idx;
            let last_clen = ((batch_end * layout.chunk_size).min(feat_len))
                - (batch_end - 1) * layout.chunk_size;
            let req = CnnChunkBatchRequest {
                mel_128_by_t,
                feat_len,
                start_chunk: c_idx,
                batch_chunks: b,
                chunk_size: layout.chunk_size,
                w_in: max_chunk_len,
                last_valid_t: asr_feat_out_len(last_clen),
            };
            let batch_feats = self.run_cnn_chunk_batch(req)?;
            tail_cnn_feats.extend_from_slice(&batch_feats);

            for local_i in 0..b {
                let global_c = c_idx + local_i;
                if global_c < layout.full_chunks {
                    let off = local_i * layout.chunk_cnn * layout.d_model;
                    let end = off + layout.chunk_cnn * layout.d_model;
                    if end <= batch_feats.len() {
                        newly_computed_full_cnn.extend_from_slice(&batch_feats[off..end]);
                        newly_computed_full_count += 1;
                    }
                }
            }
            c_idx = batch_end;
        }

        if let Some(c) = cache
            && newly_computed_full_count > 0
        {
            if compute_from_chunk == 0 {
                c.cnn_feats = newly_computed_full_cnn;
                c.cnn_chunks = newly_computed_full_count;
            } else if compute_from_chunk == c.cnn_chunks {
                c.cnn_feats.extend_from_slice(&newly_computed_full_cnn);
                c.cnn_chunks += newly_computed_full_count;
            }
            c.mel_max = mel_max;
        }
        Ok(tail_cnn_feats)
    }

    fn run_cnn_chunk_batch(&mut self, req: CnnChunkBatchRequest<'_>) -> Result<Vec<f16>> {
        self.ensure_audio_arena()?;
        let b = req.batch_chunks;
        let w_in = req.w_in;
        let n_mels = self.cfg.audio.num_mel_bins;
        let c_hid = self.cfg.audio.downsample_hidden_size;
        let d_model = self.cfg.audio.d_model;

        self.pack_mel_chunks(req, n_mels)?;
        let dims = CnnStageDims::new(n_mels, w_in);
        let total_valid = if b > 1 {
            (b - 1) * dims.w3 + req.last_valid_t
        } else {
            req.last_valid_t
        };

        let slots = self.alloc_cnn_scratch_slots(b, dims)?;
        let arena = self
            .audio_arena
            .as_ref()
            .ok_or_else(|| MetalError::Execution("audio scratch arena missing".to_owned()))?;
        let v_col1 = arena.view_slot(slots.col1)?;
        let v_c1 = arena.view_slot(slots.c1)?;
        let v_col2 = arena.view_slot(slots.col2)?;
        let v_c2 = arena.view_slot(slots.c2)?;
        let v_col3 = arena.view_slot(slots.col3)?;
        let v_c3 = arena.view_slot(slots.c3)?;
        let v_reord = arena.view_slot(slots.reord)?;
        let v_proj = arena.view_slot(slots.proj)?;

        let mut batch = self.ctx.begin_batch()?;

        // Conv2d1..3: [b, 128, w_in, 1] -> [b, 16, w3, 480]
        let stages = [
            (
                self.mel_in_buf.view(),
                v_col1,
                v_c1,
                self.conv[0],
                Conv2dStageSpec {
                    b,
                    h_in: n_mels,
                    w_in,
                    c_in: 1,
                    h_out: dims.h1,
                    w_out: dims.w1,
                },
            ),
            (
                v_c1,
                v_col2,
                v_c2,
                self.conv[1],
                Conv2dStageSpec {
                    b,
                    h_in: dims.h1,
                    w_in: dims.w1,
                    c_in: c_hid,
                    h_out: dims.h2,
                    w_out: dims.w2,
                },
            ),
            (
                v_c2,
                v_col3,
                v_c3,
                self.conv[2],
                Conv2dStageSpec {
                    b,
                    h_in: dims.h2,
                    w_in: dims.w2,
                    c_in: c_hid,
                    h_out: dims.h3,
                    w_out: dims.w3,
                },
            ),
        ];
        for (inp, col, out, linear, spec) in stages {
            self.encode_conv2d_stage(&mut batch, inp, col, out, linear, spec)?;
        }

        self.encode_cnn_proj_and_pos_emb(
            &mut batch,
            v_c3,
            v_reord,
            v_proj,
            b,
            dims,
            req.last_valid_t,
            total_valid,
        )?;

        batch.commit_and_wait()?;
        self.cnn_out_buf.read_vec(total_valid * d_model)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_cnn_proj_and_pos_emb(
        &self,
        batch: &mut CommandBatch,
        v_c3: BufferView<'_>,
        v_reord: BufferView<'_>,
        v_proj: BufferView<'_>,
        b: usize,
        dims: CnnStageDims,
        last_valid_t: usize,
        total_valid: usize,
    ) -> Result<()> {
        let c_hid = self.cfg.audio.downsample_hidden_size;
        let d_model = self.cfg.audio.d_model;
        let rp = ConvReorderParams {
            b: u32::try_from(b).unwrap_or(1),
            f: u32::try_from(dims.h3).unwrap_or(16),
            t: u32::try_from(dims.w3).unwrap_or(13),
            c: u32::try_from(c_hid).unwrap_or(480),
        };
        batch.set_pipeline(&self.pipes.conv_reorder)?;
        batch.set_buffer(0, v_c3)?;
        batch.set_buffer(1, v_reord)?;
        batch.set_bytes(2, &rp)?;
        batch.dispatch_threads((c_hid * dims.h3, b * dims.w3, 1), (64, 1, 1))?;

        self.pipes.encode_quant_matmul(
            batch,
            v_reord,
            &self.weight_arena,
            &self.conv_out,
            v_proj,
            b * dims.w3,
            false,
            false,
        )?;

        let pep = PosEmbChunkParams {
            b: u32::try_from(b).unwrap_or(1),
            t: u32::try_from(dims.w3).unwrap_or(13),
            d: u32::try_from(d_model).unwrap_or(1024),
            last_valid_t: u32::try_from(last_valid_t).unwrap_or(1),
        };
        batch.set_pipeline(&self.pipes.add_pos_emb)?;
        batch.set_buffer(0, v_proj)?;
        batch.set_buffer(1, self.pos_emb_buf.view())?;
        batch.set_buffer(2, self.cnn_out_buf.view())?;
        batch.set_bytes(3, &pep)?;
        batch.dispatch_threads((d_model, total_valid, 1), (64.min(d_model), 1, 1))
    }

    fn alloc_cnn_scratch_slots(&mut self, b: usize, d: CnnStageDims) -> Result<CnnScratchSlots> {
        let c_hid = self.cfg.audio.downsample_hidden_size;
        let d_model = self.cfg.audio.d_model;
        let arena = self
            .audio_arena
            .as_mut()
            .ok_or_else(|| MetalError::Execution("audio scratch arena missing".to_owned()))?;
        arena.reset();
        Ok(CnnScratchSlots {
            col1: arena.alloc_slot(b * d.h1 * d.w1 * 9 * 2)?,
            c1: arena.alloc_slot(b * d.h1 * d.w1 * c_hid * 2)?,
            col2: arena.alloc_slot(b * d.h2 * d.w2 * 9 * c_hid * 2)?,
            c2: arena.alloc_slot(b * d.h2 * d.w2 * c_hid * 2)?,
            col3: arena.alloc_slot(b * d.h3 * d.w3 * 9 * c_hid * 2)?,
            c3: arena.alloc_slot(b * d.h3 * d.w3 * c_hid * 2)?,
            reord: arena.alloc_slot(b * d.w3 * (c_hid * d.h3) * 2)?,
            proj: arena.alloc_slot(b * d.w3 * d_model * 2)?,
        })
    }

    fn pack_mel_chunks(&mut self, req: CnnChunkBatchRequest<'_>, n_mels: usize) -> Result<()> {
        let mut host_mel = vec![f16::ZERO; req.batch_chunks * n_mels * req.w_in];
        for bi in 0..req.batch_chunks {
            let t0 = (req.start_chunk + bi) * req.chunk_size;
            let t1 = (t0 + req.chunk_size).min(req.feat_len);
            let clen = t1 - t0;
            for f in 0..n_mels {
                let src_row =
                    &req.mel_128_by_t[f * req.feat_len + t0..f * req.feat_len + t0 + clen];
                let dst_off = (bi * n_mels + f) * req.w_in;
                for (t, &v) in src_row.iter().enumerate() {
                    host_mel[dst_off + t] = f16::from_f32(v);
                }
            }
        }
        self.mel_in_buf.write_slice(&host_mel)
    }

    fn encode_conv2d_stage(
        &self,
        batch: &mut CommandBatch,
        input: BufferView<'_>,
        col_buf: BufferView<'_>,
        output: BufferView<'_>,
        linear: DenseLinear,
        spec: Conv2dStageSpec,
    ) -> Result<()> {
        let params = Im2ColParams {
            b: u32::try_from(spec.b).unwrap_or(1),
            h_in: u32::try_from(spec.h_in).unwrap_or(1),
            w_in: u32::try_from(spec.w_in).unwrap_or(1),
            c_in: u32::try_from(spec.c_in).unwrap_or(1),
            h_out: u32::try_from(spec.h_out).unwrap_or(1),
            w_out: u32::try_from(spec.w_out).unwrap_or(1),
        };
        let rows = spec.b * spec.h_out * spec.w_out;
        let tg = if spec.c_in == 1 {
            (9, 8.min(rows), 1)
        } else {
            (64, 1, 1)
        };
        batch.set_pipeline(&self.pipes.im2col)?;
        batch.set_buffer(0, input)?;
        batch.set_buffer(1, col_buf)?;
        batch.set_bytes(2, &params)?;
        batch.dispatch_threads((9 * spec.c_in, rows, 1), tg)?;
        self.pipes.encode_dense_gemm(
            batch,
            col_buf,
            &self.weight_arena,
            linear,
            output,
            rows,
            true,
            false,
        )
    }

    fn run_audio_transformer_windows(
        &mut self,
        cnn_feats: &[f16],
        seq_len: usize,
        win_cnn: usize,
    ) -> Result<Vec<f16>> {
        self.ensure_audio_arena()?;
        let d_model = self.cfg.audio.d_model;
        let out_dim = self.cfg.audio.output_dim;
        // Process at most 4 windows (`4 * 104 = 416` frames = 32 s) per GPU pass to stay well
        // inside the 52 MiB audio scratchpad while keeping all weights read once.
        let max_batch_frames = win_cnn * 4;
        let mut all_out = Vec::with_capacity(seq_len * out_dim);
        let mut frame_off = 0usize;

        while frame_off < seq_len {
            let s = (seq_len - frame_off).min(max_batch_frames);
            let slice = &cnn_feats[frame_off * d_model..(frame_off + s) * d_model];
            let chunk_out = self.run_audio_transformer_batch(slice, s, win_cnn)?;
            all_out.extend_from_slice(&chunk_out);
            frame_off += s;
        }
        Ok(all_out)
    }

    fn run_audio_transformer_batch(
        &mut self,
        slice: &[f16],
        s: usize,
        win_cnn: usize,
    ) -> Result<Vec<f16>> {
        let d_model = self.cfg.audio.d_model;
        let out_dim = self.cfg.audio.output_dim;
        self.audio_io_buf.write_slice(slice)?;

        let slots = self.alloc_audio_window_slots(s)?;
        let arena = self
            .audio_arena
            .as_ref()
            .ok_or_else(|| MetalError::Execution("audio scratch arena missing".to_owned()))?;
        let views = AudioScratchViews {
            h: arena.view_slot(slots.h)?,
            norm: arena.view_slot(slots.norm)?,
            qkv: arena.view_slot(slots.qkv)?,
            attn: arena.view_slot(slots.attn)?,
            tmp: arena.view_slot(slots.tmp)?,
            ff1: arena.view_slot(slots.ff1)?,
            p1: arena.view_slot(slots.p1)?,
            lora: slots.lora.map(|sl| arena.view_slot(sl)).transpose()?,
        };
        let lp = AudioLayerParams::new(&self.cfg.audio, s, win_cnn);
        let wa = &self.weight_arena;
        let mut batch = self.ctx.begin_batch()?;

        // Copy initial CNN features from shared staging buffer into private `views.h`
        let copy_pipe = self.ctx.pipeline("copy_f16")?;
        let copy_n = u32::try_from(s * d_model).unwrap_or(1);
        batch.set_pipeline(&copy_pipe)?;
        batch.set_buffer(0, self.audio_io_buf.view())?;
        batch.set_buffer(1, views.h)?;
        batch.set_bytes(2, &copy_n)?;
        batch.dispatch_threads((s * d_model, 1, 1), (256.min(s * d_model), 1, 1))?;

        for layer in &self.audio_layers {
            self.encode_audio_layer(&mut batch, layer, lp, views)?;
        }

        // 6. ln_post -> proj1 (GELU) -> proj2 -> shared `audio_io_buf`
        batch.set_pipeline(&self.pipes.layer_norm)?;
        batch.set_buffer(0, views.h)?;
        batch.set_buffer(1, self.ln_post_w.view(wa)?)?;
        batch.set_buffer(2, self.ln_post_b.view(wa)?)?;
        batch.set_buffer(3, views.norm)?;
        batch.set_bytes(4, &lp.ln_p)?;
        batch.dispatch_threadgroups((s, 1, 1), (32, 1, 1))?;

        self.pipes.encode_dense_gemm(
            &mut batch, views.norm, wa, self.proj1, views.p1, s, true, false,
        )?;
        self.pipes.encode_dense_gemm(
            &mut batch,
            views.p1,
            wa,
            self.proj2,
            self.audio_io_buf.view(),
            s,
            false,
            false,
        )?;

        batch.commit_and_wait()?;
        self.audio_io_buf.read_vec(s * out_dim)
    }

    fn alloc_audio_window_slots(&mut self, s: usize) -> Result<AudioScratchSlots> {
        let d_model = self.cfg.audio.d_model;
        let ffn_dim = self.cfg.audio.encoder_ffn_dim;
        let arena = self
            .audio_arena
            .as_mut()
            .ok_or_else(|| MetalError::Execution("audio scratch arena missing".to_owned()))?;
        arena.reset();
        Ok(AudioScratchSlots {
            h: arena.alloc_slot(s * d_model * 2)?,
            norm: arena.alloc_slot(s * d_model * 2)?,
            qkv: arena.alloc_slot(s * d_model * 3 * 2)?,
            attn: arena.alloc_slot(s * d_model * 2)?,
            tmp: arena.alloc_slot(s * d_model * 2)?,
            ff1: arena.alloc_slot(s * ffn_dim * 2)?,
            p1: arena.alloc_slot(s * d_model * 2)?,
            lora: if self.max_lora_rank > 0 {
                Some(arena.alloc_slot(s * self.max_lora_rank * 4)?)
            } else {
                None
            },
        })
    }

    fn encode_audio_layer(
        &self,
        batch: &mut CommandBatch,
        layer: &AudioLayerWeights,
        lp: AudioLayerParams,
        v: AudioScratchViews<'_>,
    ) -> Result<()> {
        let wa = &self.weight_arena;
        let s = lp.s;

        // 1. Pre-attn LayerNorm
        batch.set_pipeline(&self.pipes.layer_norm)?;
        batch.set_buffer(0, v.h)?;
        batch.set_buffer(1, layer.attn_ln_w.view(wa)?)?;
        batch.set_buffer(2, layer.attn_ln_b.view(wa)?)?;
        batch.set_buffer(3, v.norm)?;
        batch.set_bytes(4, &lp.ln_p)?;
        batch.dispatch_threadgroups((s, 1, 1), (32, 1, 1))?;

        // 2. Fused QKV + bias + optional Audio LoRA
        self.pipes.encode_quant_matmul(
            batch,
            v.norm,
            wa,
            &layer.qkv_proj,
            v.qkv,
            s,
            false,
            false,
        )?;
        batch.set_pipeline(&self.pipes.add_bias_act)?;
        batch.set_buffer(0, v.qkv)?;
        batch.set_buffer(1, layer.qkv_bias.view(wa)?)?;
        batch.set_buffer(2, v.qkv)?;
        batch.set_bytes(3, &lp.bias_qkv_p)?;
        batch.dispatch_threads((lp.d_model * 3, s, 1), (64, 1, 1))?;

        if let (Some(la), Some(low)) = (self.lora_arena.as_ref(), v.lora) {
            for (pairs, col_offset) in [
                (&layer.q_loras, 0),
                (&layer.k_loras, lp.d_u32),
                (&layer.v_loras, lp.d_u32 * 2),
            ] {
                for &pair in pairs {
                    self.pipes.encode_lora_pair(
                        batch,
                        v.norm,
                        la,
                        pair,
                        low,
                        v.qkv,
                        s,
                        lp.d_u32 * 3,
                        col_offset,
                        1,
                    )?;
                }
            }
        }

        // 3. Block-diagonal Windowed MHA
        batch.set_pipeline(&self.pipes.windowed_mha)?;
        batch.set_buffer(0, v.qkv)?;
        batch.set_buffer(1, v.attn)?;
        batch.set_bytes(2, &lp.mha_p)?;
        batch.dispatch_threadgroups((lp.n_heads, s, 1), (32, 1, 1))?;

        // 4. out_proj + optional LoRA + bias + residual
        self.pipes.encode_quant_matmul(
            batch,
            v.attn,
            wa,
            &layer.out_proj,
            v.tmp,
            s,
            false,
            false,
        )?;
        if let (Some(la), Some(low)) = (self.lora_arena.as_ref(), v.lora) {
            for &pair in &layer.out_loras {
                self.pipes
                    .encode_lora_pair(batch, v.attn, la, pair, low, v.tmp, s, lp.d_u32, 0, 1)?;
            }
        }
        batch.set_pipeline(&self.pipes.add_bias_act)?;
        batch.set_buffer(0, v.h)?;
        batch.set_buffer(1, layer.out_bias.view(wa)?)?;
        batch.set_buffer(2, v.tmp)?;
        batch.set_bytes(3, &lp.bias_res_p)?;
        batch.dispatch_threads((lp.d_model, s, 1), (64.min(lp.d_model), 1, 1))?;

        // 5. FFN LayerNorm -> fc1 + bias + GELU -> fc2 + bias + residual
        batch.set_pipeline(&self.pipes.layer_norm)?;
        batch.set_buffer(0, v.h)?;
        batch.set_buffer(1, layer.final_ln_w.view(wa)?)?;
        batch.set_buffer(2, layer.final_ln_b.view(wa)?)?;
        batch.set_buffer(3, v.norm)?;
        batch.set_bytes(4, &lp.ln_p)?;
        batch.dispatch_threadgroups((s, 1, 1), (32, 1, 1))?;

        self.pipes
            .encode_quant_matmul(batch, v.norm, wa, &layer.fc1, v.ff1, s, false, false)?;
        batch.set_pipeline(&self.pipes.add_bias_act)?;
        batch.set_buffer(0, v.ff1)?;
        batch.set_buffer(1, layer.fc1_bias.view(wa)?)?;
        batch.set_buffer(2, v.ff1)?;
        batch.set_bytes(3, &lp.bias_gelu_p)?;
        batch.dispatch_threads((lp.ffn_dim, s, 1), (64, 1, 1))?;

        self.pipes
            .encode_quant_matmul(batch, v.ff1, wa, &layer.fc2, v.tmp, s, false, false)?;
        batch.set_pipeline(&self.pipes.add_bias_act)?;
        batch.set_buffer(0, v.h)?;
        batch.set_buffer(1, layer.fc2_bias.view(wa)?)?;
        batch.set_buffer(2, v.tmp)?;
        batch.set_bytes(3, &lp.bias_res_p)?;
        batch.dispatch_threads((lp.d_model, s, 1), (64.min(lp.d_model), 1, 1))
    }

    /// Prefills `[prefix_ids, audio_feats, suffix_ids, forced_prefix_ids]` into the 28-layer
    /// Qwen3 decoder using single-pass contiguous GPU embedding assembly (`PREFILL_CHUNK = 384`)
    /// plus exact causal KV prefix reuse over unchanged `[prefix_ids, cached_audio_windows]`,
    /// returning `(first_token_id, chosen_logprob, new_kv_offset)`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if total sequence length exceeds `max_kv_slots` or Metal fails.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_prompt_and_audio(
        &mut self,
        prefix_ids: &[u32],
        audio_feats: &[f16],
        audio_len: usize,
        suffix_ids: &[u32],
        forced_prefix_ids: &[u32],
        biases: &[(u32, f32)],
        collect_logprobs: bool,
    ) -> Result<(u32, f32, usize)> {
        let total = prefix_ids.len() + audio_len + suffix_ids.len() + forced_prefix_ids.len();
        if total == 0 || total > self.max_kv_slots {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalQwen3Asr::prefill_prompt_and_audio",
                reason: format!(
                    "total prefill len {total} invalid (max={})",
                    self.max_kv_slots
                ),
            });
        }
        let h = self.cfg.text.hidden_size;
        let (reuse_prefix, reuse_audio) =
            self.compute_kv_prefix_reuse(prefix_ids, audio_feats, audio_len, total);

        let rem_prefix = &prefix_ids[reuse_prefix..];
        let rem_audio_len = audio_len - reuse_audio;
        let rem_audio = &audio_feats[reuse_audio * h..audio_len * h];
        let mut tail_ids = Vec::with_capacity(suffix_ids.len() + forced_prefix_ids.len());
        tail_ids.extend_from_slice(suffix_ids);
        tail_ids.extend_from_slice(forced_prefix_ids);

        let start_pos = reuse_prefix + reuse_audio;
        let rem_total = rem_prefix.len() + rem_audio_len + tail_ids.len();

        let (id, lp) = if rem_total <= PREFILL_CHUNK {
            // Fast path (>99% of all dictations <= 28s): ONE single 28-layer CommandBatch!
            let entries: Vec<SparseBiasEntry> = biases
                .iter()
                .take(MAX_SPARSE_BIASES)
                .map(|&(col, bias)| SparseBiasEntry { row: 0, col, bias })
                .collect();
            let out_mode = DecoderOutput::Last {
                biases: &entries,
                with_lse: collect_logprobs,
            };
            let (ids, lps) = self.run_decoder_chunk(
                DecoderInput::Mixed {
                    prefix: rem_prefix,
                    audio: rem_audio,
                    audio_len: rem_audio_len,
                    tail: &tail_ids,
                },
                start_pos,
                out_mode,
            )?;
            (
                ids.first().copied().unwrap_or(0),
                lps.first().copied().unwrap_or(0.0),
            )
        } else {
            // Long >28s fallback: chunked prefill
            let mut pos = start_pos;
            let mut last = (0u32, 0.0f32);
            if !rem_prefix.is_empty() {
                let is_end = pos + rem_prefix.len() == total;
                last = self.run_decoder_tokens_chunked(
                    rem_prefix,
                    pos,
                    is_end,
                    biases,
                    collect_logprobs,
                )?;
                pos += rem_prefix.len();
            }
            if rem_audio_len > 0 {
                let is_end = pos + rem_audio_len == total;
                last = self.run_decoder_embeds_chunked(
                    rem_audio,
                    rem_audio_len,
                    pos,
                    is_end,
                    biases,
                    collect_logprobs,
                )?;
                pos += rem_audio_len;
            }
            if !tail_ids.is_empty() {
                last = self.run_decoder_tokens_chunked(
                    &tail_ids,
                    pos,
                    true,
                    biases,
                    collect_logprobs,
                )?;
            }
            last
        };

        // Record exact KV prefix written for next streaming tick / final flush / recovery.
        self.kv_prefix_ids.clear();
        self.kv_prefix_ids.extend_from_slice(prefix_ids);
        self.kv_cached_audio_feats.clear();
        self.kv_cached_audio_feats
            .extend_from_slice(&audio_feats[..audio_len * h]);

        Ok((id, lp, total))
    }

    fn compute_kv_prefix_reuse(
        &self,
        prefix_ids: &[u32],
        audio_feats: &[f16],
        audio_len: usize,
        total: usize,
    ) -> (usize, usize) {
        if self.kv_pool.is_none()
            || self.kv_prefix_ids.is_empty()
            || prefix_ids != self.kv_prefix_ids.as_slice()
        {
            return (0, 0);
        }
        let h = self.cfg.text.hidden_size;
        let mut reuse_prefix = prefix_ids.len();
        let cached_frames = self.kv_cached_audio_feats.len() / h;
        let max_audio_check = audio_len.min(cached_frames);
        // Step by 13 frames (1.0 s chunk) for fast exact match, then fine frames
        let mut matched = 0usize;
        while matched + 13 <= max_audio_check {
            let s = matched * h;
            let e = (matched + 13) * h;
            if audio_feats[s..e] == self.kv_cached_audio_feats[s..e] {
                matched += 13;
            } else {
                break;
            }
        }
        while matched < max_audio_check {
            let s = matched * h;
            let e = (matched + 1) * h;
            if audio_feats[s..e] == self.kv_cached_audio_feats[s..e] {
                matched += 1;
            } else {
                break;
            }
        }
        let mut reuse_audio = matched;
        // Always leave at least 1 row to emit logits for token 0.
        let max_reuse = total.saturating_sub(1);
        if reuse_prefix + reuse_audio > max_reuse {
            if reuse_prefix > max_reuse {
                reuse_prefix = max_reuse;
                reuse_audio = 0;
            } else {
                reuse_audio = max_reuse - reuse_prefix;
            }
        }
        (reuse_prefix, reuse_audio)
    }

    /// Prefills text-only prompt IDs (e.g. `deliver_text`) starting at KV position `0`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if `prompt_ids` is empty, overflows `max_kv_slots`, or Metal fails.
    pub fn prefill_text_only(&mut self, prompt_ids: &[u32]) -> Result<(u32, f32, usize)> {
        if prompt_ids.is_empty() || prompt_ids.len() > self.max_kv_slots {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalQwen3Asr::prefill_text_only",
                reason: format!("prompt len {} invalid", prompt_ids.len()),
            });
        }
        // Invalidate audio KV prefix cache because text-only prompt overwrites KV from pos 0.
        self.kv_prefix_ids.clear();
        self.kv_cached_audio_feats.clear();
        let (id, lp) = self.run_decoder_tokens_chunked(prompt_ids, 0, true, &[], false)?;
        Ok((id, lp, prompt_ids.len()))
    }

    /// Runs a single autoregressive decoder step at `pos` with optional sparse hotword biases,
    /// returning `(next_token_id, chosen_logprob)`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if `pos >= max_kv_slots` or Metal fails.
    pub fn decode_step_with_biases(
        &mut self,
        token_id: u32,
        pos: usize,
        biases: &[(u32, f32)],
        collect_logprobs: bool,
    ) -> Result<(u32, f32)> {
        if pos >= self.max_kv_slots {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalQwen3Asr::decode_step_with_biases",
                reason: format!("pos {pos} >= max_kv_slots {}", self.max_kv_slots),
            });
        }
        let entries: Vec<SparseBiasEntry> = biases
            .iter()
            .take(MAX_SPARSE_BIASES)
            .map(|&(col, bias)| SparseBiasEntry { row: 0, col, bias })
            .collect();
        let (ids, lps) = self.run_decoder_chunk(
            DecoderInput::Tokens(&[token_id]),
            pos,
            DecoderOutput::All {
                biases: &entries,
                with_lse: collect_logprobs,
            },
        )?;
        Ok((
            ids.first().copied().unwrap_or(0),
            lps.first().copied().unwrap_or(0.0),
        ))
    }

    /// Runs parallel speculative verification over `tokens` (`<= 16` tokens) starting at
    /// `start_pos`, applying per-position sparse hotword biases directly on GPU and returning
    /// `(predicted_ids, chosen_logprobs)` (`tokens.len() * 8` bytes GPU->CPU transfer!).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if sequence overflows `max_kv_slots` or Metal fails.
    pub fn verify_batch_with_biases(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        step_biases: Option<&[Vec<(u32, f32)>]>,
        collect_logprobs: bool,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        if tokens.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        if start_pos + tokens.len() > self.max_kv_slots {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalQwen3Asr::verify_batch_with_biases",
                reason: format!(
                    "verify end {} exceeds max_kv_slots {}",
                    start_pos + tokens.len(),
                    self.max_kv_slots
                ),
            });
        }
        let mut all_ids = Vec::with_capacity(tokens.len());
        let mut all_lps = Vec::with_capacity(tokens.len());
        let mut off = 0usize;
        while off < tokens.len() {
            let chunk_len = (tokens.len() - off).min(16);
            let mut entries = Vec::new();
            if let Some(sb) = step_biases {
                for local_r in 0..chunk_len {
                    if let Some(row_b) = sb.get(off + local_r) {
                        let r_u32 = u32::try_from(local_r).unwrap_or(0);
                        for &(col, bias) in row_b {
                            if entries.len() < MAX_SPARSE_BIASES {
                                entries.push(SparseBiasEntry {
                                    row: r_u32,
                                    col,
                                    bias,
                                });
                            }
                        }
                    }
                }
            }
            let (ids, lps) = self.run_decoder_chunk(
                DecoderInput::Tokens(&tokens[off..off + chunk_len]),
                start_pos + off,
                DecoderOutput::All {
                    biases: &entries,
                    with_lse: collect_logprobs,
                },
            )?;
            all_ids.extend_from_slice(&ids);
            all_lps.extend_from_slice(&lps);
            off += chunk_len;
        }
        Ok((all_ids, all_lps))
    }

    fn run_decoder_tokens_chunked(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        emit_last: bool,
        biases: &[(u32, f32)],
        collect_logprobs: bool,
    ) -> Result<(u32, f32)> {
        let mut off = 0usize;
        let mut last = (0u32, 0.0f32);
        while off < tokens.len() {
            let len = (tokens.len() - off).min(PREFILL_CHUNK);
            let is_final_chunk = emit_last && (off + len == tokens.len());
            let entries: Vec<SparseBiasEntry> = if is_final_chunk {
                biases
                    .iter()
                    .take(MAX_SPARSE_BIASES)
                    .map(|&(col, bias)| SparseBiasEntry { row: 0, col, bias })
                    .collect()
            } else {
                Vec::new()
            };
            let out_mode = if is_final_chunk {
                DecoderOutput::Last {
                    biases: &entries,
                    with_lse: collect_logprobs,
                }
            } else {
                DecoderOutput::KvOnly
            };
            let (ids, lps) = self.run_decoder_chunk(
                DecoderInput::Tokens(&tokens[off..off + len]),
                start_pos + off,
                out_mode,
            )?;
            if is_final_chunk {
                last = (
                    ids.first().copied().unwrap_or(0),
                    lps.first().copied().unwrap_or(0.0),
                );
            }
            off += len;
        }
        Ok(last)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_decoder_embeds_chunked(
        &mut self,
        embeds: &[f16],
        seq_len: usize,
        start_pos: usize,
        emit_last: bool,
        biases: &[(u32, f32)],
        collect_logprobs: bool,
    ) -> Result<(u32, f32)> {
        let h = self.cfg.text.hidden_size;
        let mut off = 0usize;
        let mut last = (0u32, 0.0f32);
        while off < seq_len {
            let len = (seq_len - off).min(PREFILL_CHUNK);
            let is_final_chunk = emit_last && (off + len == seq_len);
            let entries: Vec<SparseBiasEntry> = if is_final_chunk {
                biases
                    .iter()
                    .take(MAX_SPARSE_BIASES)
                    .map(|&(col, bias)| SparseBiasEntry { row: 0, col, bias })
                    .collect()
            } else {
                Vec::new()
            };
            let out_mode = if is_final_chunk {
                DecoderOutput::Last {
                    biases: &entries,
                    with_lse: collect_logprobs,
                }
            } else {
                DecoderOutput::KvOnly
            };
            let (ids, lps) = self.run_decoder_chunk(
                DecoderInput::Embeds(&embeds[off * h..(off + len) * h], len),
                start_pos + off,
                out_mode,
            )?;
            if is_final_chunk {
                last = (
                    ids.first().copied().unwrap_or(0),
                    lps.first().copied().unwrap_or(0.0),
                );
            }
            off += len;
        }
        Ok(last)
    }

    fn run_decoder_chunk(
        &mut self,
        input: DecoderInput<'_>,
        start_pos: usize,
        output_mode: DecoderOutput<'_>,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        self.ensure_decoder_memory()?;
        let m = input.len();
        self.stage_decoder_inputs(input, start_pos, output_mode)?;

        let (bias_entries, with_lse) = match output_mode {
            DecoderOutput::KvOnly => (&[][..], false),
            DecoderOutput::Last { biases, with_lse } | DecoderOutput::All { biases, with_lse } => {
                (biases, with_lse)
            }
        };
        let need_gu_raw = m > 8
            || self
                .decoder_loras
                .iter()
                .any(DecoderLoraSlot::has_gate_or_up)
            || !matches!(self.cfg.quantization.decoder_bits, 3 | 4);
        let logits_rows = match output_mode {
            DecoderOutput::KvOnly => 0,
            DecoderOutput::Last { .. } => 1,
            DecoderOutput::All { .. } => m,
        };

        let slots = self.alloc_decoder_scratch_slots(m, need_gu_raw, logits_rows, with_lse)?;
        let arena = self
            .decoder_arena
            .as_ref()
            .ok_or_else(|| MetalError::Execution("decoder scratch arena missing".to_owned()))?;
        let views = AsrDecoderScratchViews {
            hidden: arena.view_slot(slots.hidden)?,
            normed: arena.view_slot(slots.normed)?,
            qkv: arena.view_slot(slots.qkv)?,
            q_rot: arena.view_slot(slots.q_rot)?,
            attn: arena.view_slot(slots.attn)?,
            mlp: arena.view_slot(slots.mlp)?,
            gu_raw: slots.gu_raw.map(|s| arena.view_slot(s)).transpose()?,
            lora_low: slots.lora_low.map(|s| arena.view_slot(s)).transpose()?,
            logits: slots.logits.map(|s| arena.view_slot(s)).transpose()?,
            pvals: slots.pvals.map(|s| arena.view_slot(s)).transpose()?,
            pidxs: slots.pidxs.map(|s| arena.view_slot(s)).transpose()?,
            psums: slots.psums.map(|s| arena.view_slot(s)).transpose()?,
        };

        let mut batch = self.ctx.begin_batch()?;
        // 1. Assemble initial `[m, hidden]` FP16 hidden states directly on GPU
        self.encode_decoder_input(&mut batch, input, m, slots.hidden, views.hidden)?;

        // 2. All 28 causal Qwen3 decoder layers in ONE CommandBatch
        let lp = AsrDecoderLayerParams::new(&self.cfg.text, m, start_pos);
        for l_idx in 0..self.decoder_layers.len() {
            self.encode_decoder_layer(&mut batch, l_idx, lp, need_gu_raw, &views)?;
        }

        // 3. Optional final norm + tied LM head + sparse hotword bias + fused GPU argmax(+LSE)
        if logits_rows > 0 {
            self.encode_decoder_output(
                &mut batch,
                DecoderOutputPlan {
                    m,
                    logits_rows,
                    bias_entries,
                    with_lse,
                    hidden_slot: slots.hidden,
                },
                &views,
            )?;
        }

        batch.commit_and_wait()?;
        if logits_rows == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let ids: Vec<u32> = self.argmax_ids_buf.read_vec(logits_rows)?;
        let lps: Vec<f32> = if with_lse {
            self.argmax_lps_buf.read_vec(logits_rows)?
        } else {
            vec![0.0_f32; logits_rows]
        };
        Ok((ids, lps))
    }

    fn stage_decoder_inputs(
        &mut self,
        input: DecoderInput<'_>,
        start_pos: usize,
        output_mode: DecoderOutput<'_>,
    ) -> Result<()> {
        match input {
            DecoderInput::Tokens(t) => self.token_ids_buf.write_slice(t)?,
            DecoderInput::Embeds(e, _) => self.embed_in_buf.write_slice(e)?,
            DecoderInput::Mixed {
                prefix,
                audio,
                audio_len,
                tail,
            } => {
                if !prefix.is_empty() || !tail.is_empty() {
                    let mut all_toks = Vec::with_capacity(prefix.len() + tail.len());
                    all_toks.extend_from_slice(prefix);
                    all_toks.extend_from_slice(tail);
                    self.token_ids_buf.write_slice(&all_toks)?;
                }
                if audio_len > 0 {
                    self.embed_in_buf.write_slice(audio)?;
                }
            }
        }
        let m = input.len();
        let offsets: Vec<u32> = (0..m)
            .map(|i| u32::try_from(start_pos + i).unwrap_or(0))
            .collect();
        self.rope_offsets_buf.write_slice(&offsets)?;
        self.write_slots_buf.write_slice(&offsets)?;

        let bias_entries = match output_mode {
            DecoderOutput::KvOnly => &[][..],
            DecoderOutput::Last { biases, .. } | DecoderOutput::All { biases, .. } => biases,
        };
        if !bias_entries.is_empty() {
            self.sparse_bias_buf.write_slice(bias_entries)?;
        }
        Ok(())
    }

    fn alloc_decoder_scratch_slots(
        &mut self,
        m: usize,
        need_gu_raw: bool,
        logits_rows: usize,
        with_lse: bool,
    ) -> Result<AsrDecoderScratchSlots> {
        let tcfg = &self.cfg.text;
        let q_dim = tcfg.num_attention_heads * tcfg.head_dim;
        let kv_dim = tcfg.num_key_value_heads * tcfg.head_dim;
        let qkv_stride = q_dim + 2 * kv_dim;
        let arena = self
            .decoder_arena
            .as_mut()
            .ok_or_else(|| MetalError::Execution("decoder scratch arena missing".to_owned()))?;
        arena.reset();
        Ok(AsrDecoderScratchSlots {
            hidden: arena.alloc_slot(m * tcfg.hidden_size * 2)?,
            normed: arena.alloc_slot(m * tcfg.hidden_size * 2)?,
            qkv: arena.alloc_slot(m * qkv_stride * 2)?,
            q_rot: arena.alloc_slot(m * q_dim * 2)?,
            attn: arena.alloc_slot(m * q_dim * 2)?,
            mlp: arena.alloc_slot(m * tcfg.intermediate_size * 2)?,
            gu_raw: if need_gu_raw {
                Some(arena.alloc_slot(m * tcfg.intermediate_size * 4)?)
            } else {
                None
            },
            lora_low: if self.max_lora_rank > 0 {
                Some(arena.alloc_slot(m * self.max_lora_rank * 4)?)
            } else {
                None
            },
            logits: if logits_rows > 0 {
                Some(arena.alloc_slot(logits_rows * tcfg.vocab_size * 2)?)
            } else {
                None
            },
            pvals: if logits_rows > 0 {
                Some(arena.alloc_slot(logits_rows * ARGMAX_BLOCKS * 4)?)
            } else {
                None
            },
            pidxs: if logits_rows > 0 {
                Some(arena.alloc_slot(logits_rows * ARGMAX_BLOCKS * 4)?)
            } else {
                None
            },
            psums: if logits_rows > 0 && with_lse {
                Some(arena.alloc_slot(logits_rows * ARGMAX_BLOCKS * 4)?)
            } else {
                None
            },
        })
    }

    fn encode_decoder_input(
        &self,
        batch: &mut CommandBatch,
        input: DecoderInput<'_>,
        m: usize,
        hidden_slot: (usize, usize),
        v_hidden: BufferView<'_>,
    ) -> Result<()> {
        let tcfg = &self.cfg.text;
        let wa = &self.weight_arena;
        let h_u32 = u32::try_from(tcfg.hidden_size).unwrap_or(2048);
        let vocab_u32 = u32::try_from(tcfg.vocab_size).unwrap_or(151_936);
        match input {
            DecoderInput::Tokens(_) => self.encode_embed_rows(
                batch,
                self.token_ids_buf.view(),
                v_hidden,
                m,
                h_u32,
                vocab_u32,
            ),
            DecoderInput::Embeds(_, _) => {
                let elems = m * tcfg.hidden_size;
                let count = u32::try_from(elems).unwrap_or(1);
                batch.set_pipeline(&self.pipes.copy_f16)?;
                batch.set_buffer(0, self.embed_in_buf.view())?;
                batch.set_buffer(1, v_hidden)?;
                batch.set_bytes(2, &count)?;
                batch.dispatch_threads((elems, 1, 1), (256.min(elems), 1, 1))
            }
            DecoderInput::Mixed {
                prefix,
                audio_len,
                tail,
                ..
            } => {
                let arena = self.decoder_arena.as_ref().ok_or_else(|| {
                    MetalError::Execution("decoder scratch arena missing".to_owned())
                })?;
                let row_bytes = tcfg.hidden_size * 2;
                let mut row_off = 0usize;
                if !prefix.is_empty() {
                    let p_len = prefix.len();
                    let dst = arena
                        .view_slot((hidden_slot.0 + row_off * row_bytes, p_len * row_bytes))?;
                    self.encode_embed_rows(
                        batch,
                        self.token_ids_buf.slice(0, p_len * 4)?,
                        dst,
                        p_len,
                        h_u32,
                        vocab_u32,
                    )?;
                    row_off += p_len;
                }
                if audio_len > 0 {
                    let dst = arena
                        .view_slot((hidden_slot.0 + row_off * row_bytes, audio_len * row_bytes))?;
                    let elems = audio_len * tcfg.hidden_size;
                    let count = u32::try_from(elems).unwrap_or(1);
                    batch.set_pipeline(&self.pipes.copy_f16)?;
                    batch.set_buffer(0, self.embed_in_buf.view())?;
                    batch.set_buffer(1, dst)?;
                    batch.set_bytes(2, &count)?;
                    batch.dispatch_threads((elems, 1, 1), (256.min(elems), 1, 1))?;
                    row_off += audio_len;
                }
                if !tail.is_empty() {
                    let t_len = tail.len();
                    let dst = arena
                        .view_slot((hidden_slot.0 + row_off * row_bytes, t_len * row_bytes))?;
                    self.encode_embed_rows(
                        batch,
                        self.token_ids_buf.slice(prefix.len() * 4, t_len * 4)?,
                        dst,
                        t_len,
                        h_u32,
                        vocab_u32,
                    )?;
                }
                let _ = wa;
                Ok(())
            }
        }
    }

    fn encode_embed_rows(
        &self,
        batch: &mut CommandBatch,
        tok_view: BufferView<'_>,
        dst: BufferView<'_>,
        rows: usize,
        h_u32: u32,
        vocab_u32: u32,
    ) -> Result<()> {
        let emb_pipe = self.pipes.embed_pipe(self.embed_tokens.bits)?;
        let wa = &self.weight_arena;
        let emb_p = EmbedParams {
            m: u32::try_from(rows).unwrap_or(1),
            hidden: h_u32,
            g: self.embed_tokens.group_size,
            vocab_size: vocab_u32,
        };
        batch.set_pipeline(emb_pipe)?;
        batch.set_buffer(0, tok_view)?;
        batch.set_buffer(1, self.embed_tokens.w_q.view(wa)?)?;
        batch.set_buffer(2, self.embed_tokens.scales.view(wa)?)?;
        batch.set_buffer(3, self.embed_tokens.biases.view(wa)?)?;
        batch.set_buffer(4, dst)?;
        batch.set_bytes(5, &emb_p)?;
        batch.dispatch_threads(
            (self.cfg.text.hidden_size, rows, 1),
            (64.min(self.cfg.text.hidden_size), 1, 1),
        )
    }

    fn encode_decoder_layer(
        &self,
        batch: &mut CommandBatch,
        l_idx: usize,
        lp: AsrDecoderLayerParams,
        need_gu_raw: bool,
        v: &AsrDecoderScratchViews<'_>,
    ) -> Result<()> {
        let tcfg = &self.cfg.text;
        let layer = &self.decoder_layers[l_idx];
        let dl = &self.decoder_loras[l_idx];
        let wa = &self.weight_arena;
        let kv_pool = self
            .kv_pool
            .as_ref()
            .ok_or_else(|| MetalError::Execution("decoder kv pool missing".to_owned()))?;
        let k_view = kv_pool.slice(l_idx * 2 * self.kv_layer_bytes, self.kv_layer_bytes)?;
        let v_view = kv_pool.slice((l_idx * 2 + 1) * self.kv_layer_bytes, self.kv_layer_bytes)?;
        let m = lp.m;

        batch.set_pipeline(&self.pipes.rms_norm)?;
        batch.set_buffer(0, v.hidden)?;
        batch.set_buffer(1, layer.input_norm.view(wa)?)?;
        batch.set_buffer(2, v.normed)?;
        batch.set_bytes(3, &lp.norm_p)?;
        batch.dispatch_threadgroups((m, 1, 1), (32, 1, 1))?;

        self.pipes.encode_quant_matmul(
            batch,
            v.normed,
            wa,
            &layer.qkv_proj,
            v.qkv,
            m,
            false,
            false,
        )?;
        if let (Some(la), Some(low)) = (self.lora_arena.as_ref(), v.lora_low) {
            for (pairs, col_offset) in [
                (&dl.q, 0),
                (&dl.k, lp.q_dim_u32),
                (&dl.v, lp.q_dim_u32 + lp.kv_dim_u32),
            ] {
                for &pair in pairs {
                    self.pipes.encode_lora_pair(
                        batch,
                        v.normed,
                        la,
                        pair,
                        low,
                        v.qkv,
                        m,
                        lp.qkv_stride_u32,
                        col_offset,
                        1,
                    )?;
                }
            }
        }

        batch.set_pipeline(&self.pipes.qk_rope_scatter)?;
        batch.set_buffer(0, v.qkv)?;
        batch.set_buffer(1, layer.q_norm.view(wa)?)?;
        batch.set_buffer(2, layer.k_norm.view(wa)?)?;
        batch.set_buffer(3, self.rope_offsets_buf.view())?;
        batch.set_buffer(4, self.write_slots_buf.view())?;
        batch.set_buffer(5, v.q_rot)?;
        batch.set_buffer(6, k_view)?;
        batch.set_buffer(7, v_view)?;
        batch.set_bytes(8, &lp.qk_p)?;
        batch.dispatch_threadgroups(
            (tcfg.num_attention_heads + tcfg.num_key_value_heads, m, 1),
            (tcfg.head_dim / 2, 1, 1),
        )?;

        batch.set_pipeline(&self.pipes.causal_gqa_attn)?;
        batch.set_buffer(0, v.q_rot)?;
        batch.set_buffer(1, k_view)?;
        batch.set_buffer(2, v_view)?;
        batch.set_buffer(3, v.attn)?;
        batch.set_bytes(4, &lp.attn_p)?;
        batch.dispatch_threadgroups((tcfg.num_attention_heads, m, 1), (128, 1, 1))?;

        self.pipes.encode_quant_matmul(
            batch,
            v.attn,
            wa,
            &layer.o_proj,
            v.hidden,
            m,
            true,
            false,
        )?;
        if let (Some(la), Some(low)) = (self.lora_arena.as_ref(), v.lora_low) {
            for &pair in &dl.o {
                self.pipes
                    .encode_lora_pair(batch, v.attn, la, pair, low, v.hidden, m, lp.h_u32, 0, 1)?;
            }
        }

        batch.set_pipeline(&self.pipes.rms_norm)?;
        batch.set_buffer(0, v.hidden)?;
        batch.set_buffer(1, layer.post_attn_norm.view(wa)?)?;
        batch.set_buffer(2, v.normed)?;
        batch.set_bytes(3, &lp.norm_p)?;
        batch.dispatch_threadgroups((m, 1, 1), (32, 1, 1))?;

        self.encode_decoder_mlp(batch, l_idx, lp, need_gu_raw, v)
    }

    fn encode_decoder_mlp(
        &self,
        batch: &mut CommandBatch,
        l_idx: usize,
        lp: AsrDecoderLayerParams,
        need_gu_raw: bool,
        v: &AsrDecoderScratchViews<'_>,
    ) -> Result<()> {
        let tcfg = &self.cfg.text;
        let layer = &self.decoder_layers[l_idx];
        let dl = &self.decoder_loras[l_idx];
        let wa = &self.weight_arena;
        let m = lp.m;

        if need_gu_raw && let Some(raw_gu) = v.gu_raw {
            self.pipes.encode_quant_matmul(
                batch,
                v.normed,
                wa,
                &layer.gate_up_proj,
                raw_gu,
                m,
                false,
                false,
            )?;
            if let (Some(la), Some(low)) = (self.lora_arena.as_ref(), v.lora_low) {
                for (pairs, col_offset) in [(&dl.gate, 0), (&dl.up, 1)] {
                    for &pair in pairs {
                        self.pipes.encode_lora_pair(
                            batch,
                            v.normed,
                            la,
                            pair,
                            low,
                            raw_gu,
                            m,
                            lp.inter_u32 * 2,
                            col_offset,
                            2,
                        )?;
                    }
                }
            }
            let sp = SwiGluParams {
                m: lp.m_u32,
                inter: lp.inter_u32,
            };
            batch.set_pipeline(&self.pipes.swiglu_interleaved)?;
            batch.set_buffer(0, raw_gu)?;
            batch.set_buffer(1, v.mlp)?;
            batch.set_bytes(2, &sp)?;
            batch.dispatch_threads(
                (tcfg.intermediate_size, m, 1),
                (64.min(tcfg.intermediate_size), 1, 1),
            )?;
        } else {
            self.pipes.encode_quant_matmul(
                batch,
                v.normed,
                wa,
                &layer.gate_up_proj,
                v.mlp,
                m,
                false,
                true,
            )?;
        }

        self.pipes.encode_quant_matmul(
            batch,
            v.mlp,
            wa,
            &layer.down_proj,
            v.hidden,
            m,
            true,
            false,
        )?;
        if let (Some(la), Some(low)) = (self.lora_arena.as_ref(), v.lora_low) {
            for &pair in &dl.down {
                self.pipes
                    .encode_lora_pair(batch, v.mlp, la, pair, low, v.hidden, m, lp.h_u32, 0, 1)?;
            }
        }
        Ok(())
    }

    fn encode_decoder_output(
        &self,
        batch: &mut CommandBatch,
        plan: DecoderOutputPlan<'_>,
        v: &AsrDecoderScratchViews<'_>,
    ) -> Result<()> {
        let tcfg = &self.cfg.text;
        let wa = &self.weight_arena;
        let arena = self
            .decoder_arena
            .as_ref()
            .ok_or_else(|| MetalError::Execution("decoder scratch arena missing".to_owned()))?;
        let (Some(lg_v), Some(part_vals), Some(part_idxs)) = (v.logits, v.pvals, v.pidxs) else {
            return Err(MetalError::Execution("argmax scratch missing".to_owned()));
        };
        let lr_u32 = u32::try_from(plan.logits_rows).unwrap_or(1);
        let h_u32 = u32::try_from(tcfg.hidden_size).unwrap_or(2048);
        let vocab_u32 = u32::try_from(tcfg.vocab_size).unwrap_or(151_936);

        let norm_in = if plan.logits_rows == 1 && plan.m > 1 {
            let off = (plan.m - 1) * tcfg.hidden_size * 2;
            arena.view_slot((plan.hidden_slot.0 + off, tcfg.hidden_size * 2))?
        } else {
            v.hidden
        };
        let fn_p = NormParams {
            m: lr_u32,
            d: h_u32,
            eps: tcfg.rms_norm_eps,
        };
        batch.set_pipeline(&self.pipes.rms_norm)?;
        batch.set_buffer(0, norm_in)?;
        batch.set_buffer(1, self.final_norm.view(wa)?)?;
        batch.set_buffer(2, v.normed)?;
        batch.set_bytes(3, &fn_p)?;
        batch.dispatch_threadgroups((plan.logits_rows, 1, 1), (32, 1, 1))?;

        self.pipes.encode_quant_matmul(
            batch,
            v.normed,
            wa,
            &self.embed_tokens,
            lg_v,
            plan.logits_rows,
            false,
            false,
        )?;

        if !plan.bias_entries.is_empty() {
            let sp = SparseBiasParams {
                count: u32::try_from(plan.bias_entries.len()).unwrap_or(0),
                vocab_size: vocab_u32,
            };
            batch.set_pipeline(&self.pipes.apply_sparse_biases)?;
            batch.set_buffer(0, lg_v)?;
            batch.set_buffer(1, self.sparse_bias_buf.view())?;
            batch.set_bytes(2, &sp)?;
            batch.dispatch_threads(
                (plan.bias_entries.len(), 1, 1),
                (64.min(plan.bias_entries.len().max(1)), 1, 1),
            )?;
        }

        let ap = ArgmaxParams {
            m: lr_u32,
            n: vocab_u32,
            num_blocks: u32::try_from(ARGMAX_BLOCKS).unwrap_or(256),
        };
        if plan.with_lse {
            let Some(part_sums) = v.psums else {
                return Err(MetalError::Execution(
                    "argmax_lse partial_sums missing".to_owned(),
                ));
            };
            batch.set_pipeline(&self.pipes.argmax_lse_s1)?;
            batch.set_buffer(0, lg_v)?;
            batch.set_buffer(1, part_vals)?;
            batch.set_buffer(2, part_idxs)?;
            batch.set_buffer(3, part_sums)?;
            batch.set_bytes(4, &ap)?;
            batch.dispatch_threadgroups((ARGMAX_BLOCKS, plan.logits_rows, 1), (256, 1, 1))?;

            batch.set_pipeline(&self.pipes.argmax_lse_s2)?;
            batch.set_buffer(0, part_vals)?;
            batch.set_buffer(1, part_idxs)?;
            batch.set_buffer(2, part_sums)?;
            batch.set_buffer(3, self.argmax_ids_buf.view())?;
            batch.set_buffer(4, self.argmax_lps_buf.view())?;
            batch.set_bytes(5, &ap)?;
            batch.dispatch_threadgroups((1, plan.logits_rows, 1), (256, 1, 1))
        } else {
            batch.set_pipeline(&self.pipes.argmax_s1)?;
            batch.set_buffer(0, lg_v)?;
            batch.set_buffer(1, part_vals)?;
            batch.set_buffer(2, part_idxs)?;
            batch.set_bytes(3, &ap)?;
            batch.dispatch_threadgroups((ARGMAX_BLOCKS, plan.logits_rows, 1), (256, 1, 1))?;

            batch.set_pipeline(&self.pipes.argmax_s2)?;
            batch.set_buffer(0, part_vals)?;
            batch.set_buffer(1, part_idxs)?;
            batch.set_buffer(2, self.argmax_ids_buf.view())?;
            batch.set_bytes(3, &ap)?;
            batch.dispatch_threadgroups((1, plan.logits_rows, 1), (256, 1, 1))
        }
    }
}

fn compute_asr_decoder_scratch_bytes(cfg: &AsrVoiceConfig, max_lora_rank: usize) -> usize {
    let q_dim = cfg.text.num_attention_heads * cfg.text.head_dim;
    let kv_dim = cfg.text.num_key_value_heads * cfg.text.head_dim;
    let qkv_dim = q_dim + 2 * kv_dim;
    let dec_base = PREFILL_CHUNK
        * (cfg.text.hidden_size * 2 + qkv_dim + q_dim * 2 + cfg.text.intermediate_size * 3)
        * 2;
    let dec_logits = 16 * cfg.text.vocab_size * 2 + 16 * ARGMAX_BLOCKS * 12;
    let dec_lora = PREFILL_CHUNK * max_lora_rank.max(32) * 4 + 4096;
    (dec_base + dec_logits + dec_lora + 4 * 1024 * 1024).max(24 * 1024 * 1024)
}

struct AsrStagingBuffers {
    mel_in: MetalBuffer,
    cnn_out: MetalBuffer,
    audio_io: MetalBuffer,
    embed_in: MetalBuffer,
    token_ids: MetalBuffer,
    rope_offsets: MetalBuffer,
    write_slots: MetalBuffer,
    sparse_bias: MetalBuffer,
    argmax_ids: MetalBuffer,
    argmax_lps: MetalBuffer,
}

impl AsrStagingBuffers {
    fn alloc(ctx: &MetalContext, cfg: &AsrVoiceConfig) -> Result<Self> {
        let chunk_size = cfg.audio.n_window * 2;
        let max_audio_frames = cfg.audio.max_source_positions.max(512);
        Ok(Self {
            mel_in: ctx.alloc_buffer(
                CNN_CHUNK_BATCH * cfg.audio.num_mel_bins * chunk_size * 2,
                StorageMode::Shared,
            )?,
            cnn_out: ctx.alloc_buffer(
                CNN_CHUNK_BATCH * asr_feat_out_len(chunk_size) * cfg.audio.d_model * 2,
                StorageMode::Shared,
            )?,
            audio_io: ctx.alloc_buffer(
                max_audio_frames * cfg.audio.output_dim.max(cfg.audio.d_model) * 2,
                StorageMode::Shared,
            )?,
            embed_in: ctx.alloc_buffer(
                PREFILL_CHUNK * cfg.text.hidden_size * 2,
                StorageMode::Shared,
            )?,
            token_ids: ctx.alloc_buffer(PREFILL_CHUNK * 4, StorageMode::Shared)?,
            rope_offsets: ctx.alloc_buffer(PREFILL_CHUNK * 4, StorageMode::Shared)?,
            write_slots: ctx.alloc_buffer(PREFILL_CHUNK * 4, StorageMode::Shared)?,
            sparse_bias: ctx.alloc_buffer(
                MAX_SPARSE_BIASES * std::mem::size_of::<SparseBiasEntry>(),
                StorageMode::Shared,
            )?,
            argmax_ids: ctx.alloc_buffer(PREFILL_CHUNK * 4, StorageMode::Shared)?,
            argmax_lps: ctx.alloc_buffer(PREFILL_CHUNK * 4, StorageMode::Shared)?,
        })
    }
}

#[derive(Clone, Copy)]
struct CnnStageDims {
    h1: usize,
    w1: usize,
    h2: usize,
    w2: usize,
    h3: usize,
    w3: usize,
}

impl CnnStageDims {
    const fn new(n_mels: usize, w_in: usize) -> Self {
        let h1 = (n_mels - 1) / 2 + 1;
        let w1 = (w_in - 1) / 2 + 1;
        let h2 = (h1 - 1) / 2 + 1;
        let w2 = (w1 - 1) / 2 + 1;
        let h3 = (h2 - 1) / 2 + 1;
        let w3 = (w2 - 1) / 2 + 1;
        Self {
            h1,
            w1,
            h2,
            w2,
            h3,
            w3,
        }
    }
}

struct CnnScratchSlots {
    col1: (usize, usize),
    c1: (usize, usize),
    col2: (usize, usize),
    c2: (usize, usize),
    col3: (usize, usize),
    c3: (usize, usize),
    reord: (usize, usize),
    proj: (usize, usize),
}

struct AudioScratchSlots {
    h: (usize, usize),
    norm: (usize, usize),
    qkv: (usize, usize),
    attn: (usize, usize),
    tmp: (usize, usize),
    ff1: (usize, usize),
    p1: (usize, usize),
    lora: Option<(usize, usize)>,
}

#[derive(Clone, Copy)]
struct AudioWindowLayout {
    chunk_size: usize,
    chunks_per_win: usize,
    chunk_cnn: usize,
    win_cnn: usize,
    d_model: usize,
    out_dim: usize,
    num_chunks: usize,
    full_chunks: usize,
    full_windows: usize,
}

impl AudioWindowLayout {
    fn from_cfg(audio: &AsrAudioConfig, feat_len: usize) -> Self {
        let chunk_size = audio.n_window * 2;
        let win_mel = audio.n_window_infer;
        let chunks_per_win = (win_mel / chunk_size).max(1);
        let chunk_cnn = asr_feat_out_len(chunk_size);
        Self {
            chunk_size,
            chunks_per_win,
            chunk_cnn,
            win_cnn: chunk_cnn * chunks_per_win,
            d_model: audio.d_model,
            out_dim: audio.output_dim,
            num_chunks: feat_len.div_ceil(chunk_size),
            full_chunks: feat_len.saturating_sub(2) / chunk_size,
            full_windows: feat_len.saturating_sub(2) / win_mel,
        }
    }
}

#[derive(Clone, Copy)]
struct CnnChunkBatchRequest<'a> {
    mel_128_by_t: &'a [f32],
    feat_len: usize,
    start_chunk: usize,
    batch_chunks: usize,
    chunk_size: usize,
    w_in: usize,
    last_valid_t: usize,
}

#[derive(Clone, Copy)]
struct Conv2dStageSpec {
    b: usize,
    h_in: usize,
    w_in: usize,
    c_in: usize,
    h_out: usize,
    w_out: usize,
}

#[derive(Clone, Copy)]
struct AudioScratchViews<'a> {
    h: BufferView<'a>,
    norm: BufferView<'a>,
    qkv: BufferView<'a>,
    attn: BufferView<'a>,
    tmp: BufferView<'a>,
    ff1: BufferView<'a>,
    p1: BufferView<'a>,
    lora: Option<BufferView<'a>>,
}

#[derive(Clone, Copy)]
struct AudioLayerParams {
    s: usize,
    d_model: usize,
    ffn_dim: usize,
    n_heads: usize,
    d_u32: u32,
    ln_p: NormParams,
    mha_p: WindowedMhaParams,
    bias_qkv_p: BiasActParams,
    bias_res_p: BiasActParams,
    bias_gelu_p: BiasActParams,
}

impl AudioLayerParams {
    #[allow(clippy::cast_precision_loss)]
    fn new(audio: &AsrAudioConfig, s: usize, win_cnn: usize) -> Self {
        let d_model = audio.d_model;
        let ffn_dim = audio.encoder_ffn_dim;
        let n_heads = audio.encoder_attention_heads;
        let head_dim = d_model / n_heads;
        let s_u32 = u32::try_from(s).unwrap_or(1);
        let d_u32 = u32::try_from(d_model).unwrap_or(1024);
        let ffn_u32 = u32::try_from(ffn_dim).unwrap_or(4096);
        Self {
            s,
            d_model,
            ffn_dim,
            n_heads,
            d_u32,
            ln_p: NormParams {
                m: s_u32,
                d: d_u32,
                eps: 1e-5,
            },
            mha_p: WindowedMhaParams {
                seq_len: s_u32,
                n_heads: u32::try_from(n_heads).unwrap_or(16),
                head_dim: u32::try_from(head_dim).unwrap_or(64),
                win_size: u32::try_from(win_cnn).unwrap_or(104),
                scale: 1.0_f32 / (head_dim as f32).sqrt(),
            },
            bias_qkv_p: BiasActParams {
                m: s_u32,
                n: d_u32 * 3,
                mode: 0,
            },
            bias_res_p: BiasActParams {
                m: s_u32,
                n: d_u32,
                mode: 2,
            },
            bias_gelu_p: BiasActParams {
                m: s_u32,
                n: ffn_u32,
                mode: 1,
            },
        }
    }
}

struct AsrDecoderScratchSlots {
    hidden: (usize, usize),
    normed: (usize, usize),
    qkv: (usize, usize),
    q_rot: (usize, usize),
    attn: (usize, usize),
    mlp: (usize, usize),
    gu_raw: Option<(usize, usize)>,
    lora_low: Option<(usize, usize)>,
    logits: Option<(usize, usize)>,
    pvals: Option<(usize, usize)>,
    pidxs: Option<(usize, usize)>,
    psums: Option<(usize, usize)>,
}

#[derive(Clone, Copy)]
struct AsrDecoderScratchViews<'a> {
    hidden: BufferView<'a>,
    normed: BufferView<'a>,
    qkv: BufferView<'a>,
    q_rot: BufferView<'a>,
    attn: BufferView<'a>,
    mlp: BufferView<'a>,
    gu_raw: Option<BufferView<'a>>,
    lora_low: Option<BufferView<'a>>,
    logits: Option<BufferView<'a>>,
    pvals: Option<BufferView<'a>>,
    pidxs: Option<BufferView<'a>>,
    psums: Option<BufferView<'a>>,
}

#[derive(Clone, Copy)]
struct AsrDecoderLayerParams {
    m: usize,
    m_u32: u32,
    h_u32: u32,
    q_dim_u32: u32,
    kv_dim_u32: u32,
    qkv_stride_u32: u32,
    inter_u32: u32,
    norm_p: NormParams,
    qk_p: QkRopeParams,
    attn_p: CausalAttnParams,
}

impl AsrDecoderLayerParams {
    #[allow(clippy::cast_precision_loss)]
    fn new(tcfg: &AsrTextConfig, m: usize, start_pos: usize) -> Self {
        let q_dim = tcfg.num_attention_heads * tcfg.head_dim;
        let kv_dim = tcfg.num_key_value_heads * tcfg.head_dim;
        let qkv_stride = q_dim + 2 * kv_dim;
        let m_u32 = u32::try_from(m).unwrap_or(1);
        let h_u32 = u32::try_from(tcfg.hidden_size).unwrap_or(2048);
        let n_heads_u32 = u32::try_from(tcfg.num_attention_heads).unwrap_or(16);
        let n_kv_u32 = u32::try_from(tcfg.num_key_value_heads).unwrap_or(8);
        let head_dim_u32 = u32::try_from(tcfg.head_dim).unwrap_or(128);
        Self {
            m,
            m_u32,
            h_u32,
            q_dim_u32: u32::try_from(q_dim).unwrap_or(2048),
            kv_dim_u32: u32::try_from(kv_dim).unwrap_or(1024),
            qkv_stride_u32: u32::try_from(qkv_stride).unwrap_or(4096),
            inter_u32: u32::try_from(tcfg.intermediate_size).unwrap_or(6144),
            norm_p: NormParams {
                m: m_u32,
                d: h_u32,
                eps: tcfg.rms_norm_eps,
            },
            qk_p: QkRopeParams {
                m: m_u32,
                n_heads: n_heads_u32,
                n_kv: n_kv_u32,
                head_dim: head_dim_u32,
                eps: tcfg.rms_norm_eps,
                rope_theta: tcfg.rope_theta,
                has_qk_norm: 1,
            },
            attn_p: CausalAttnParams {
                m: m_u32,
                start_pos: u32::try_from(start_pos).unwrap_or(0),
                n_heads: n_heads_u32,
                n_kv: n_kv_u32,
                head_dim: head_dim_u32,
                scale: 1.0_f32 / (tcfg.head_dim as f32).sqrt(),
            },
        }
    }
}

#[derive(Clone, Copy)]
struct DecoderOutputPlan<'a> {
    m: usize,
    logits_rows: usize,
    bias_entries: &'a [SparseBiasEntry],
    with_lse: bool,
    hidden_slot: (usize, usize),
}

#[derive(Clone, Copy)]
enum DecoderInput<'a> {
    Tokens(&'a [u32]),
    Embeds(&'a [f16], usize),
    Mixed {
        prefix: &'a [u32],
        audio: &'a [f16],
        audio_len: usize,
        tail: &'a [u32],
    },
}

impl DecoderInput<'_> {
    const fn len(self) -> usize {
        match self {
            Self::Tokens(t) => t.len(),
            Self::Embeds(_, len) => len,
            Self::Mixed {
                prefix,
                audio_len,
                tail,
                ..
            } => prefix.len() + audio_len + tail.len(),
        }
    }
}

#[derive(Clone, Copy)]
enum DecoderOutput<'a> {
    KvOnly,
    Last {
        biases: &'a [SparseBiasEntry],
        with_lse: bool,
    },
    All {
        biases: &'a [SparseBiasEntry],
        with_lse: bool,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asr_feat_out_len_matches_aut_conv_stride_schedule() {
        assert_eq!(asr_feat_out_len(0), 0);
        assert_eq!(asr_feat_out_len(1), 1);
        assert_eq!(asr_feat_out_len(8), 1);
        assert_eq!(asr_feat_out_len(9), 2);
        assert_eq!(asr_feat_out_len(100), 13);
        assert_eq!(asr_feat_out_len(101), 14);
        assert_eq!(asr_feat_out_len(200), 26);
        assert_eq!(asr_feat_out_len(800), 104);
        assert_eq!(asr_feat_out_len(801), 105);
    }

    #[test]
    fn asr_audio_cache_reset_clears_all_levels() {
        let mut cache = MetalAsrAudioCache::new();
        cache.mel_max = 1.25;
        cache.cnn_chunks = 4;
        cache.cnn_feats.push(f16::ONE);
        cache.full_windows = 1;
        cache.window_feats.push(f16::ONE);

        cache.reset();
        assert!(cache.mel_max.abs() < f32::EPSILON);
        assert_eq!(cache.cnn_chunks, 0);
        assert!(cache.cnn_feats.is_empty());
        assert_eq!(cache.full_windows, 0);
        assert!(cache.window_feats.is_empty());
    }

    #[test]
    fn sinusoidal_pos_emb_dimensions_and_pos_zero_identity() {
        let emb = build_sinusoidal_pos_emb_f16(4, 16);
        assert_eq!(emb.len(), 64);
        assert!(emb.iter().all(|v| v.to_f32().is_finite()));
        // Position 0: sin(0) = 0 in first half, cos(0) = 1 in second half.
        for i in 0..8 {
            assert!(emb[i].to_f32().abs() < 1e-3);
            assert!((emb[8 + i].to_f32() - 1.0).abs() < 1e-3);
        }
    }
}
