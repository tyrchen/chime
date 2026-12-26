//! Thin Chime wrapper over [`tensa_qwen3_asr::Qwen3Asr`] and [`tensa_qwen3_asr::AsrAudioCache`]
//! (`clade:RFC-67`, `clade:DES-509`).
//!
//! All generic `Qwen3-ASR` `AuT` Conv2d + Windowed `AudioTower` + Qwen3 Text Decoder + Dual-Path
//! `LoRA` + L1/L2 Audio & KV Prefix Cache + Sparse GPU Logit Biasing + `argmax+lse` logic lives in
//! `tensa-qwen3-asr`.

use std::path::Path;

use half::f16;
use tensa_metal::MetalContext as TensaMetalContext;
use tensa_qwen3_asr::Qwen3Asr;
pub use tensa_qwen3_asr::{
    AsrAudioConfig, AsrQuantConfig, AsrTextConfig, AsrVoiceConfig, asr_feat_out_len,
};

use crate::error::Result;

/// Two-level incremental audio encoder cache backed by [`tensa_qwen3_asr::AsrAudioCache`].
pub type MetalAsrAudioCache = tensa_qwen3_asr::AsrAudioCache;

/// Native Metal `Qwen3-ASR` engine backed by [`tensa_qwen3_asr::Qwen3Asr`].
#[derive(Debug)]
pub struct MetalQwen3Asr {
    inner: Qwen3Asr<TensaMetalContext>,
}

impl MetalQwen3Asr {
    /// Loads a quantized `Qwen3-ASR` voice pack (`voice_config.json`, `model.safetensors`, and
    /// optional compatible `lora.safetensors` / `adapters/*.safetensors`) onto Apple Metal.
    ///
    /// # Errors
    ///
    /// Returns [`crate::MetalError`] if files are missing, quantization is unsupported, or Metal
    /// initialization fails.
    pub fn load_from_dir(dir: &Path, max_kv_slots: usize) -> Result<Self> {
        Ok(Self {
            inner: Qwen3Asr::load_metal(dir, max_kv_slots)?,
        })
    }

    /// Returns names of attached external `LoRA` adapters.
    #[must_use]
    pub fn active_lora_names(&self) -> &[String] {
        self.inner.active_lora_names()
    }

    /// Returns active GPU device name.
    #[must_use]
    pub fn device_name(&self) -> &str {
        self.inner.device_name()
    }

    /// Releases Private KV pool & scratchpad arenas back to unified memory while idle and clears
    /// prefix cache.
    pub fn trim_memory(&mut self) {
        self.inner.trim_memory();
    }

    /// Encodes `[num_mel_bins, feat_len]` row-major `f32` log-mel into `[seq_len, output_dim]`
    /// FP16 audio features using L1 + L2 incremental caching.
    ///
    /// # Errors
    ///
    /// Returns [`crate::MetalError`] if `feat_len == 0`, `mel_128_by_t` is undersized, or GPU
    /// execution fails.
    pub fn encode_audio_f32(
        &mut self,
        mel_128_by_t: &[f32],
        feat_len: usize,
        mel_max: f32,
        cache: Option<&mut MetalAsrAudioCache>,
    ) -> Result<(Vec<f16>, usize)> {
        Ok(self
            .inner
            .encode_audio_f32(mel_128_by_t, feat_len, mel_max, cache)?)
    }

    /// Prefills `[prefix_ids, audio_feats, suffix_ids, forced_prefix_ids]` with exact causal KV
    /// prefix reuse, returning `(first_token_id, chosen_logprob, new_kv_offset)`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::MetalError`] if sequence length is invalid, `audio_feats` is undersized,
    /// or GPU execution fails.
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
        Ok(self.inner.prefill_prompt_and_audio(
            prefix_ids,
            audio_feats,
            audio_len,
            suffix_ids,
            forced_prefix_ids,
            biases,
            collect_logprobs,
        )?)
    }

    /// Prefills text-only prompt IDs starting at KV position `0`, returning
    /// `(first_token_id, chosen_logprob, new_kv_offset)`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::MetalError`] if `prompt_ids` is empty, overflows `max_kv_slots`, or GPU
    /// execution fails.
    pub fn prefill_text_only(&mut self, prompt_ids: &[u32]) -> Result<(u32, f32, usize)> {
        Ok(self.inner.prefill_text_only(prompt_ids)?)
    }

    /// Runs a single autoregressive decoder step at `pos` with optional sparse hotword biases,
    /// returning `(next_token_id, chosen_logprob)`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::MetalError`] if `pos >= max_kv_slots` or GPU execution fails.
    pub fn decode_step_with_biases(
        &mut self,
        token_id: u32,
        pos: usize,
        biases: &[(u32, f32)],
        collect_logprobs: bool,
    ) -> Result<(u32, f32)> {
        Ok(self
            .inner
            .decode_step_with_biases(token_id, pos, biases, collect_logprobs)?)
    }

    /// Runs parallel speculative verification over `tokens` (`<= 16` per chunk) starting at
    /// `start_pos`, returning `(predicted_ids, chosen_logprobs)`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::MetalError`] if sequence overflows `max_kv_slots` or GPU execution fails.
    pub fn verify_batch_with_biases(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        step_biases: Option<&[Vec<(u32, f32)>]>,
        collect_logprobs: bool,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        Ok(self
            .inner
            .verify_batch_with_biases(tokens, start_pos, step_biases, collect_logprobs)?)
    }
}
