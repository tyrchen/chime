//! Single source of truth for `#[repr(C)]` kernel parameter structs shared with
//! `shaders/chime_metal31.metal`.
//!
//! Every struct here mirrors the exact field order, 4-byte alignment, and byte size of its Metal
//! Shading Language counterpart. Compile-time `const` size/alignment assertions and unit
//! `offset_of!` tests prevent silent Rust-to-Metal ABI drift across `model`, `qwen3`, and `asr`.

use std::mem::{align_of, size_of};

/// Parameters for `embed_q4` / `embed_q6` / `embed_q8` token embedding lookups.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct EmbedParams {
    pub m: u32,
    pub hidden: u32,
    pub g: u32,
    pub vocab_size: u32,
}

/// Parameters for `rms_norm` / `layer_norm` kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct NormParams {
    pub m: u32,
    pub d: u32,
    pub eps: f32,
}

/// Parameters for quantized linear GEMM/GEMV (`q3`/`q4`/`q6`/`q8`) kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QuantParams {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub g: u32,
    pub add_residual: u32,
}

/// Parameters for fused Q/K `RMSNorm` + `RoPE` rotary position embedding kernel.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QkRopeParams {
    pub m: u32,
    pub n_heads: u32,
    pub n_kv: u32,
    pub head_dim: u32,
    pub eps: f32,
    pub rope_theta: f32,
    pub has_qk_norm: u32,
}

/// Parameters for two-stage GPU `argmax` / `logsumexp` reduction kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ArgmaxParams {
    pub m: u32,
    pub n: u32,
    pub num_blocks: u32,
}

/// Parameters for paged / bidirectional multi-head GQA attention kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct PagedAttnParams {
    pub m: u32,
    pub n_heads: u32,
    pub n_kv: u32,
    pub head_dim: u32,
    pub max_seq_stride: u32,
    pub scale: f32,
}

/// Parameters for contiguous causal GQA `FlashDecoding` attention kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct CausalAttnParams {
    pub m: u32,
    pub start_pos: u32,
    pub n_heads: u32,
    pub n_kv: u32,
    pub head_dim: u32,
    pub scale: f32,
}

/// Parameters for fused `SwiGLU` activation kernel.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct SwiGluParams {
    pub m: u32,
    pub inter: u32,
}

/// Parameters for low-rank `LoRA` down-projection (`h = scale * (x @ A^T)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct LoraDownParams {
    pub m: u32,
    pub r: u32,
    pub k: u32,
    pub scale: f32,
}

/// Parameters for low-rank `LoRA` up-projection residual add (`y += h @ B^T`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct LoraUpAddParams {
    pub m: u32,
    pub n: u32,
    pub r: u32,
    pub out_row_stride: u32,
    pub col_offset: u32,
    pub col_stride: u32,
}

/// Parameters for fused `SNLM` candidate-only vocabulary gather dot-product kernel.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct SnlmGatherParams {
    pub m: u32,
    pub k: u32,
    pub hidden: u32,
    pub g: u32,
    pub per_row_ids: u32,
    pub vocab_size: u32,
    pub log_z: f32,
}

/// Parameters for `im2col_3x3_s2_p1_f16` (`AuT` CNN stem).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Im2ColParams {
    pub b: u32,
    pub h_in: u32,
    pub w_in: u32,
    pub c_in: u32,
    pub h_out: u32,
    pub w_out: u32,
}

/// Parameters for `simdgroup_half8x8` dense FP16 GEMM kernel.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct DenseGemmParams {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub has_bias: u32,
    pub apply_gelu: u32,
    pub add_residual: u32,
}

/// Parameters for `conv_reorder_f16` (`[B, F, T, C]` -> `[B, T, C * F]`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ConvReorderParams {
    pub b: u32,
    pub f: u32,
    pub t: u32,
    pub c: u32,
}

/// Parameters for `add_pos_emb_chunks_f16` sinusoidal positional embedding compaction.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct PosEmbChunkParams {
    pub b: u32,
    pub t: u32,
    pub d: u32,
    pub last_valid_t: u32,
}

/// Parameters for `add_bias_act_f16` (bias add, GELU, residual-add modes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct BiasActParams {
    pub m: u32,
    pub n: u32,
    pub mode: u32,
}

/// Parameters for `windowed_mha_f16` (`AuT` block-diagonal bidirectional audio attention).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct WindowedMhaParams {
    pub seq_len: u32,
    pub n_heads: u32,
    pub head_dim: u32,
    pub win_size: u32,
    pub scale: f32,
}

/// Single sparse hotword bias entry consumed by `apply_sparse_biases_f16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct SparseBiasEntry {
    pub row: u32,
    pub col: u32,
    pub bias: f32,
}

/// Parameters for `apply_sparse_biases_f16`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct SparseBiasParams {
    pub count: u32,
    pub vocab_size: u32,
}

// Compile-time ABI layout lock matching `shaders/chime_metal31.metal` (all fields are 4-byte
// `uint` / `float` with zero internal padding).
const _: () = {
    assert!(size_of::<EmbedParams>() == 16 && align_of::<EmbedParams>() == 4);
    assert!(size_of::<NormParams>() == 12 && align_of::<NormParams>() == 4);
    assert!(size_of::<QuantParams>() == 20 && align_of::<QuantParams>() == 4);
    assert!(size_of::<QkRopeParams>() == 28 && align_of::<QkRopeParams>() == 4);
    assert!(size_of::<ArgmaxParams>() == 12 && align_of::<ArgmaxParams>() == 4);
    assert!(size_of::<PagedAttnParams>() == 24 && align_of::<PagedAttnParams>() == 4);
    assert!(size_of::<CausalAttnParams>() == 24 && align_of::<CausalAttnParams>() == 4);
    assert!(size_of::<SwiGluParams>() == 8 && align_of::<SwiGluParams>() == 4);
    assert!(size_of::<LoraDownParams>() == 16 && align_of::<LoraDownParams>() == 4);
    assert!(size_of::<LoraUpAddParams>() == 24 && align_of::<LoraUpAddParams>() == 4);
    assert!(size_of::<SnlmGatherParams>() == 28 && align_of::<SnlmGatherParams>() == 4);
    assert!(size_of::<Im2ColParams>() == 24 && align_of::<Im2ColParams>() == 4);
    assert!(size_of::<DenseGemmParams>() == 24 && align_of::<DenseGemmParams>() == 4);
    assert!(size_of::<ConvReorderParams>() == 16 && align_of::<ConvReorderParams>() == 4);
    assert!(size_of::<PosEmbChunkParams>() == 16 && align_of::<PosEmbChunkParams>() == 4);
    assert!(size_of::<BiasActParams>() == 12 && align_of::<BiasActParams>() == 4);
    assert!(size_of::<WindowedMhaParams>() == 20 && align_of::<WindowedMhaParams>() == 4);
    assert!(size_of::<SparseBiasEntry>() == 12 && align_of::<SparseBiasEntry>() == 4);
    assert!(size_of::<SparseBiasParams>() == 8 && align_of::<SparseBiasParams>() == 4);
};

#[cfg(test)]
mod tests {
    use std::mem::offset_of;

    use super::*;

    #[test]
    fn metal_param_field_offsets_match_shader_abi() {
        assert_eq!(offset_of!(EmbedParams, m), 0);
        assert_eq!(offset_of!(EmbedParams, vocab_size), 12);
        assert_eq!(offset_of!(NormParams, eps), 8);
        assert_eq!(offset_of!(QuantParams, add_residual), 16);
        assert_eq!(offset_of!(QkRopeParams, eps), 16);
        assert_eq!(offset_of!(QkRopeParams, rope_theta), 20);
        assert_eq!(offset_of!(QkRopeParams, has_qk_norm), 24);
        assert_eq!(offset_of!(PagedAttnParams, max_seq_stride), 16);
        assert_eq!(offset_of!(PagedAttnParams, scale), 20);
        assert_eq!(offset_of!(CausalAttnParams, start_pos), 4);
        assert_eq!(offset_of!(CausalAttnParams, scale), 20);
        assert_eq!(offset_of!(LoraDownParams, scale), 12);
        assert_eq!(offset_of!(LoraUpAddParams, col_stride), 20);
        assert_eq!(offset_of!(SnlmGatherParams, log_z), 24);
        assert_eq!(offset_of!(DenseGemmParams, add_residual), 20);
        assert_eq!(offset_of!(WindowedMhaParams, scale), 16);
        assert_eq!(offset_of!(SparseBiasEntry, bias), 8);
    }
}
