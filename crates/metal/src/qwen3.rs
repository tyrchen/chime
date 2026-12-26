//! Thin Chime wrappers over [`tensa_qwen3::BidirQwen3`] and [`tensa_qwen3::CausalQwen3`]
//! (`clade:RFC-67`, `clade:DES-509`).
//!
//! All generic Qwen3 bidirectional encoding, causal decoding, `LoRA` hot-mounting, linear KV
//! prefix caching, chunked prefill, and batch GPU `argmax` live in `tensa-qwen3`.

use std::path::Path;

use tensa_metal::MetalContext as TensaMetalContext;
pub use tensa_qwen3::Qwen3Config;
use tensa_qwen3::{BidirQwen3, CausalQwen3};

use crate::error::Result;

/// Native Metal unmasked bidirectional Qwen3 encoder backbone backed by
/// [`tensa_qwen3::BidirQwen3`].
#[derive(Debug)]
pub struct MetalBidirQwen3 {
    inner: BidirQwen3<TensaMetalContext>,
}

impl MetalBidirQwen3 {
    /// Loads a quantized bidirectional Qwen3 model from `model_dir` (and optional explicit
    /// `.safetensors` file) onto Apple Metal.
    ///
    /// # Errors
    ///
    /// Returns [`crate::MetalError`] if GPU initialization, weight loading, or buffer allocation
    /// fails.
    pub fn load(
        model_dir: &Path,
        explicit_st_file: Option<&Path>,
        max_seq_len: usize,
    ) -> Result<Self> {
        Ok(Self {
            inner: BidirQwen3::load_metal(model_dir, explicit_st_file, max_seq_len)?,
        })
    }

    /// Returns parsed model hyperparameters.
    #[must_use]
    pub const fn config(&self) -> &Qwen3Config {
        self.inner.config()
    }

    /// Returns GPU device name.
    #[must_use]
    pub fn device_name(&self) -> &str {
        self.inner.device_name()
    }

    /// Releases Private KV pool & scratchpad back to unified memory while idle.
    pub fn trim_memory(&mut self) {
        self.inner.trim_memory();
    }

    /// Runs one unmasked bidirectional forward pass + final `RMSNorm` over `token_ids` and returns
    /// row-major FP32 hidden states `[seq_len, hidden_size]`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::MetalError`] if `token_ids` exceeds `max_seq_len` or Metal execution fails.
    pub fn forward_hidden_f32(&mut self, token_ids: &[u32]) -> Result<Vec<f32>> {
        Ok(self.inner.forward_hidden_f32(token_ids)?)
    }
}

/// Native Metal causal Qwen3 decoder backed by [`tensa_qwen3::CausalQwen3`] with hot-mounted
/// `LoRA`, O(1) linear KV prefix caching, and batch GPU `argmax`.
#[derive(Debug)]
pub struct MetalCausalQwen3 {
    inner: CausalQwen3<TensaMetalContext>,
}

impl MetalCausalQwen3 {
    /// Loads a quantized causal Qwen3 model directory (`config.json` + `.safetensors`) onto Apple
    /// Metal.
    ///
    /// # Errors
    ///
    /// Returns [`crate::MetalError`] if GPU initialization, weight loading, or buffer allocation
    /// fails.
    pub fn load(model_dir: &Path, max_kv_slots: usize) -> Result<Self> {
        Ok(Self {
            inner: CausalQwen3::load_metal(model_dir, max_kv_slots)?,
        })
    }

    /// Mounts a single active `LoRA` adapter with explicit scaling factor `scale` (e.g.
    /// `alpha / rank`). Invalidates any cached KV prefix.
    ///
    /// # Errors
    ///
    /// Returns [`crate::MetalError`] if loading fails or adapter dimensions mismatch the model.
    pub fn mount_lora(&mut self, id: &str, path: &Path, scale: f32) -> Result<()> {
        Ok(self.inner.mount_lora(id, path, scale)?)
    }

    /// Detaches any mounted `LoRA` adapter and invalidates the cached KV prefix.
    pub fn unmount_lora(&mut self) {
        self.inner.unmount_lora();
    }

    /// Returns parsed model hyperparameters.
    #[must_use]
    pub const fn config(&self) -> &Qwen3Config {
        self.inner.config()
    }

    /// Returns GPU device name.
    #[must_use]
    pub fn device_name(&self) -> &str {
        self.inner.device_name()
    }

    /// Maximum supported KV sequence length.
    #[must_use]
    pub const fn max_kv_slots(&self) -> usize {
        self.inner.max_kv_slots()
    }

    /// Releases Private KV pool & scratchpad back to unified memory while idle.
    pub fn trim_memory(&mut self) {
        self.inner.trim_memory();
    }

    /// Computes longest reusable KV prefix length against `prompt_ids` (O(1) zero-copy).
    #[must_use]
    pub fn checkout_prefix_lcp(&self, prompt_ids: &[u32], min_reusable: usize) -> usize {
        self.inner.checkout_prefix_lcp(prompt_ids, min_reusable)
    }

    /// Records `prompt_ids[..keep_len]` as the active linear KV prefix (O(1) zero-copy).
    pub fn save_prefix(&mut self, prompt_ids: &[u32], max_keep: usize) {
        self.inner.save_prefix(prompt_ids, max_keep);
    }

    /// Ensures `prefix_ids` is cached in slots `0..prefix_ids.len()` and returns exact last-token
    /// FP32 logits.
    ///
    /// # Errors
    ///
    /// Returns [`crate::MetalError`] if `prefix_ids` is empty, overflows `max_kv_slots`, or GPU
    /// execution fails.
    pub fn ensure_prefix_with_logits(&mut self, prefix_ids: &[u32]) -> Result<&[f32]> {
        Ok(self.inner.ensure_prefix_with_logits(prefix_ids)?)
    }

    /// Runs chunked causal forward over `tokens` starting at linear KV position `start_pos` and
    /// returns FP32 logits (`[vocab_size]`) for the final token only.
    ///
    /// # Errors
    ///
    /// Returns [`crate::MetalError`] if `tokens` is empty, overflows `max_kv_slots`, or GPU fails.
    pub fn forward_last_logits(&mut self, tokens: &[u32], start_pos: usize) -> Result<Vec<f32>> {
        Ok(self.inner.forward_last_logits(tokens, start_pos)?)
    }

    /// Runs causal forward over `tokens` starting at `start_pos` and returns the GPU-computed
    /// greedy `argmax` next token ID for every position in `tokens`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::MetalError`] if sequence overflows `max_kv_slots` or GPU execution fails.
    pub fn forward_argmax_seq(&mut self, tokens: &[u32], start_pos: usize) -> Result<Vec<u32>> {
        Ok(self.inner.forward_argmax_seq(tokens, start_pos)?)
    }

    /// Scores a candidate suffix after a cached prefix with optional closure-token log-prob bonus.
    ///
    /// # Errors
    ///
    /// Returns [`crate::MetalError`] if prefix logits are missing, sequence overflows
    /// `max_kv_slots`, or GPU execution fails.
    pub fn score_candidate_after_prefix(
        &mut self,
        prefix_len: usize,
        suffix_ids: &[u32],
        closure_token_ids: &[u32],
        closure_weight: f32,
    ) -> Result<f32> {
        Ok(self.inner.score_candidate_after_prefix(
            prefix_len,
            suffix_ids,
            closure_token_ids,
            closure_weight,
        )?)
    }
}
