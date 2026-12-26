//! Shader ABI parameter structs for `chime-metal` (`clade:DES-509`).
//!
//! Generic FP16 inference and audio-frontend parameter structs are re-exported directly from
//! `tensa-ops`. Only Chime's product-specific `SnlmGatherParams` and `ConcatPairParams` (matching
//! `shaders/chime_custom.metal`) are defined locally.

use std::mem::{align_of, size_of};

pub(crate) use tensa_ops::{
    AudioInferBiasActParams as BiasActParams, AudioInferConvReorderParams as ConvReorderParams,
    AudioInferGemmParams as DenseGemmParams, AudioInferIm2ColParams as Im2ColParams,
    AudioInferNormParams as AudioNormParams, AudioInferPosEmbChunkParams as PosEmbChunkParams,
    AudioInferWindowedMhaParams as WindowedMhaParams, InferArgmaxParams as ArgmaxParams,
    InferCausalAttnParams as CausalAttnParams, InferEmbedParams as EmbedParams,
    InferLoraDownParams as LoraDownParams, InferLoraUpAddParams as LoraUpAddParams,
    InferNormParams as NormParams, InferPagedAttnParams as PagedAttnParams,
    InferQkRopeParams as QkRopeParams, InferQuantParams as QuantParams,
    InferSparseBiasEntry as SparseBiasEntry, InferSparseBiasParams as SparseBiasParams,
    InferSwiGluParams as SwiGluParams,
};

/// Parameters for `concat_pair_f16` (Chime EAGLE draft pair concatenation).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ConcatPairParams {
    pub m: u32,
    pub inter: u32,
}

/// Parameters for fused `SNLM` candidate-only vocabulary gather dot-product kernel
/// (`snlm_gather_q8`).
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

const _: () = {
    assert!(size_of::<ConcatPairParams>() == 8 && align_of::<ConcatPairParams>() == 4);
    assert!(size_of::<SnlmGatherParams>() == 28 && align_of::<SnlmGatherParams>() == 4);
};

#[cfg(test)]
mod tests {
    use std::mem::offset_of;

    use super::*;

    #[test]
    fn custom_metal_param_field_offsets_match_shader_abi() {
        assert_eq!(offset_of!(ConcatPairParams, m), 0);
        assert_eq!(offset_of!(ConcatPairParams, inter), 4);
        assert_eq!(offset_of!(SnlmGatherParams, m), 0);
        assert_eq!(offset_of!(SnlmGatherParams, vocab_size), 20);
        assert_eq!(offset_of!(SnlmGatherParams, log_z), 24);
    }
}
