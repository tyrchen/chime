//! Zero-MLX native Apple Metal inference runtime for Chime backed by `tensa`
//! (`clade:RFC-66`, `clade:DES-509`).
//!
//! All `objc2-metal` FFI, generic FP16 quantized/attention/`LoRA`/audio kernels, and standalone
//! `Qwen3` + `Qwen3-ASR` inference engines are delegated to `tensa-core`, `tensa-metal`,
//! feature-trimmed `tensa-ops`, `tensa-qwen3`, and `tensa-qwen3-asr`, so `chime-metal` owns only
//! Chime-specific BI-12L SNLM beam search, lightweight heads, BPE, on-device Micro-LoRA, and
//! enforces `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

pub mod asr;
pub mod bpe;
pub mod buffer;
pub mod context;
pub mod error;
pub mod heads;
pub mod loader;
pub mod lora;
pub mod lora_trainer;
pub mod model;
pub(crate) mod params;
pub mod qwen3;

pub use half::f16;

pub use crate::{
    asr::{
        AsrAudioConfig, AsrQuantConfig, AsrTextConfig, AsrVoiceConfig, MetalAsrAudioCache,
        MetalQwen3Asr, asr_feat_out_len,
    },
    bpe::{ByteLevelBpe, build_gpt2_byte_encoder},
    buffer::{ARENA_ALIGN, BufferView, MetalBuffer, ScratchArena, StorageMode},
    context::{CommandBatch, ComputePipeline, MetalContext},
    error::{MetalError, Result},
    heads::{MetalEagleHead, MetalLoraRouterHead, MetalSmartPunctHead},
    loader::{
        LoadedBi12lWeights, LoadedQwen3Weights, MetalModelConfig, MetalQuantConfig,
        MetalQwen3Layer, QuantLinear, load_optional_tensors_f32, load_qwen3_weights,
        load_tensor_f32,
    },
    lora::{MetalLoraAdapter, MetalLoraLayer, MetalLoraPair},
    lora_trainer::{
        HiddenSupervisionSample, MicroLoraTrainConfig, MicroLoraTrainStats,
        train_bi12l_micro_lora_from_hidden, train_bi12l_micro_lora_on_metal,
    },
    model::{MetalBeamKv, MetalBi12lModel},
    qwen3::{MetalBidirQwen3, MetalCausalQwen3},
};
