//! Multi-LoRA sidecar loader re-exported from [`tensa_qwen3`] (`clade:RFC-66`, `clade:DES-509`).

use std::path::Path;

use crate::{context::MetalContext, error::Result};

/// One low-rank `(A [rank, in_dim], B [out_dim, rank])` FP16 projection inside an adapter arena.
pub type MetalLoraPair = tensa_qwen3::LoraPair;

/// Optional per-projection `LoRA` pairs for one Transformer layer.
pub type MetalLoraLayer = tensa_qwen3::LoraLayer;

/// Hot-mounted low-rank adapter backed by one contiguous FP16 Metal GPU buffer.
pub type MetalLoraAdapter = tensa_qwen3::LoraAdapter<tensa_metal::MetalContext>;

/// Loads a `.safetensors` Multi-LoRA adapter into one contiguous FP16 Metal GPU buffer via direct
/// `pread`.
///
/// # Errors
///
/// Returns [`crate::MetalError`] if the file cannot be read/parsed, shapes mismatch, or layer depth
/// does not match `num_hidden_layers`.
pub fn load_lora_adapter(
    ctx: &MetalContext,
    id: &str,
    path: &Path,
    num_hidden_layers: usize,
) -> Result<MetalLoraAdapter> {
    Ok(tensa_qwen3::load_lora_adapter(
        ctx.tensa_device(),
        id,
        path,
        num_hidden_layers,
    )?)
}
