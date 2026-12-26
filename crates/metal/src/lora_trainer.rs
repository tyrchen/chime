//! Pure-Rust + Native Metal 3.1 `BI-12L` top-4-layer `r=4` Micro-LoRA trainer
//! (`clade:RFC-121` §3.2 Step 2).
//!
//! Freezes 100% of the 4-bit quantized `BI-12L` backbone weights, extracts frozen sequence hidden
//! representations and tied token embeddings directly on Apple Silicon Metal GPU, and runs
//! L2-anchored analytical `AdamW` updates on compact FP32 low-rank `(lora_A, lora_B)` factors over
//! the top `N` layers (`self_attn.o_proj`, `< 100K` params, `~32–400 KB` FP16 `.safetensors`).
//!
//! Zero Python, zero external ML runtimes, instant atomic keystroke preemption.

use std::{
    collections::HashMap,
    fs,
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

use half::f16;
use safetensors::{Dtype, tensor::TensorView};

use crate::{
    error::{MetalError, Result},
    model::MetalBi12lModel,
};

/// Hyperparameters for on-device `BI-12L` top-layer Micro-LoRA training (`clade:RFC-121`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MicroLoraTrainConfig {
    /// Low-rank adapter dimension (`r = 4` by default).
    pub rank: usize,
    /// Number of top Transformer layers to adapt (e.g., top 4 of 12 layers -> layers `8..12`).
    pub top_layers: usize,
    /// Maximum `AdamW` optimization steps (`<= 50` to prevent overfitting small daily corpora).
    pub steps: usize,
    /// `AdamW` learning rate (`1e-4` default).
    pub lr: f32,
    /// L2 weight decay anchoring `A` & `B` toward zero (`0.05` default).
    pub weight_decay: f32,
    /// Maximum gradient L2 norm per step.
    pub max_grad_norm: f32,
    /// Number of sampled contrastive negatives per next-token step.
    pub negatives_per_token: usize,
}

impl Default for MicroLoraTrainConfig {
    fn default() -> Self {
        Self {
            rank: 4,
            top_layers: 4,
            steps: 32,
            lr: 1.5e-3,
            weight_decay: 0.05,
            max_grad_norm: 1.0,
            negatives_per_token: 8,
        }
    }
}

/// Telemetry returned after a local `BI-12L` Micro-LoRA training pass.
#[derive(Debug, Clone, PartialEq)]
pub struct MicroLoraTrainStats {
    /// Number of `AdamW` steps completed.
    pub steps_run: usize,
    /// Number of next-token supervision positions extracted.
    pub positions_used: usize,
    /// Average sampled cross-entropy loss prior to step 0 (exact frozen base model, `B == 0`).
    pub loss_before: f32,
    /// Average sampled cross-entropy loss after training.
    pub loss_after: f32,
    /// Total wall-clock duration in milliseconds.
    pub elapsed_ms: u64,
    /// Size of the exported FP16 `.safetensors` file in bytes (`0` if cancelled/skipped).
    pub bytes_written: usize,
    /// `true` if preempted early by foreground user activity.
    pub cancelled: bool,
}

/// One frozen-backbone next-token hidden-state training sample.
#[derive(Debug, Clone)]
pub struct HiddenSupervisionSample {
    /// Frozen final normalized hidden vector `h [hidden_size]`.
    pub hidden: Vec<f32>,
    /// Ground-truth next-token embedding `e_pos [hidden_size]`.
    pub pos_embed: Vec<f32>,
    /// Contrastive negative token embeddings `e_neg [K][hidden_size]`.
    pub neg_embeds: Vec<Vec<f32>>,
}

struct LayerLoraState {
    layer_idx: usize,
    rank: usize,
    dim: usize,
    /// `A [rank, dim]` (small deterministic Gaussian-like init).
    a: Vec<f32>,
    /// `B [dim, rank]` (exact zero init so step 0 delta is strictly zero).
    b: Vec<f32>,
    m_a: Vec<f32>,
    v_a: Vec<f32>,
    m_b: Vec<f32>,
    v_b: Vec<f32>,
}

impl LayerLoraState {
    #[allow(clippy::cast_precision_loss)]
    fn new(layer_idx: usize, rank: usize, dim: usize) -> Self {
        let n = rank * dim;
        let mut a = vec![0.0_f32; n];
        // Deterministic Kaiming-scaled pseudo-random init (no external RNG crate required).
        let scale = (1.0 / (dim as f32)).sqrt() * 0.5;
        let mut state: u64 =
            0x9E37_79B9_7F4A_7C15_u64 ^ ((layer_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        for val in &mut a {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((state >> 33) as f32) / (u32::MAX as f32) - 0.5;
            *val = u * 2.0 * scale;
        }
        Self {
            layer_idx,
            rank,
            dim,
            a,
            b: vec![0.0_f32; n],
            m_a: vec![0.0_f32; n],
            v_a: vec![0.0_f32; n],
            m_b: vec![0.0_f32; n],
            v_b: vec![0.0_f32; n],
        }
    }

    fn forward_add(&self, h: &[f32], delta_out: &mut [f32], tmp_z: &mut [f32]) {
        // z = A @ h  ([rank])
        for (r, z_r) in tmp_z.iter_mut().enumerate().take(self.rank) {
            let row = &self.a[r * self.dim..(r + 1) * self.dim];
            let mut acc = 0.0_f32;
            for (w, &x) in row.iter().zip(h.iter()) {
                acc += w * x;
            }
            *z_r = acc;
        }
        // delta_out += B @ z  ([dim])
        for (i, d_i) in delta_out.iter_mut().enumerate().take(self.dim) {
            let row = &self.b[i * self.rank..(i + 1) * self.rank];
            let mut acc = 0.0_f32;
            for (w, &z_r) in row.iter().zip(tmp_z.iter()) {
                acc += w * z_r;
            }
            *d_i += acc;
        }
    }

    fn accumulate_grad(
        &self,
        h: &[f32],
        g_h: &[f32],
        tmp_z: &[f32],
        grad_a: &mut [f32],
        grad_b: &mut [f32],
    ) {
        // dL/dB[i, r] += g_h[i] * z[r]
        for (i, &gi) in g_h.iter().enumerate().take(self.dim) {
            let gb_row = &mut grad_b[i * self.rank..(i + 1) * self.rank];
            for (r, &zr) in tmp_z.iter().enumerate().take(self.rank) {
                gb_row[r] += gi * zr;
            }
        }
        // g_z[r] = sum_i B[i, r] * g_h[i]
        let mut g_z = vec![0.0_f32; self.rank];
        for (i, &gi) in g_h.iter().enumerate().take(self.dim) {
            let b_row = &self.b[i * self.rank..(i + 1) * self.rank];
            for (r, gz) in g_z.iter_mut().enumerate().take(self.rank) {
                *gz += b_row[r] * gi;
            }
        }
        // dL/dA[r, j] += g_z[r] * h[j]
        for (r, &gz) in g_z.iter().enumerate().take(self.rank) {
            let ga_row = &mut grad_a[r * self.dim..(r + 1) * self.dim];
            for (j, &hj) in h.iter().enumerate().take(self.dim) {
                ga_row[j] += gz * hj;
            }
        }
    }

    fn adamw_step(
        &mut self,
        grad_a: &[f32],
        grad_b: &[f32],
        step_idx: usize,
        lr: f32,
        weight_decay: f32,
        inv_norm_scale: f32,
    ) {
        const BETA1: f32 = 0.9;
        const BETA2: f32 = 0.999;
        const EPS: f32 = 1e-8;
        let t = i32::try_from(step_idx + 1).unwrap_or(i32::MAX);
        let bc1 = 1.0 - BETA1.powi(t);
        let bc2 = 1.0 - BETA2.powi(t);

        for i in 0..self.a.len() {
            let g = grad_a[i] * inv_norm_scale;
            self.m_a[i] = BETA1 * self.m_a[i] + (1.0 - BETA1) * g;
            self.v_a[i] = BETA2 * self.v_a[i] + (1.0 - BETA2) * g * g;
            let m_hat = self.m_a[i] / bc1;
            let v_hat = self.v_a[i] / bc2;
            self.a[i] -= lr * (m_hat / (v_hat.sqrt() + EPS) + weight_decay * self.a[i]);
        }
        for i in 0..self.b.len() {
            let g = grad_b[i] * inv_norm_scale;
            self.m_b[i] = BETA1 * self.m_b[i] + (1.0 - BETA1) * g;
            self.v_b[i] = BETA2 * self.v_b[i] + (1.0 - BETA2) * g * g;
            let m_hat = self.m_b[i] / bc1;
            let v_hat = self.v_b[i] / bc2;
            self.b[i] -= lr * (m_hat / (v_hat.sqrt() + EPS) + weight_decay * self.b[i]);
        }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[allow(clippy::cast_precision_loss)]
fn eval_samples_loss(
    layers: &[LayerLoraState],
    samples: &[HiddenSupervisionSample],
    dim: usize,
) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let rank = layers.first().map_or(0, |l| l.rank);
    let mut delta = vec![0.0_f32; dim];
    let mut h_adj = vec![0.0_f32; dim];
    let mut tmp_z = vec![0.0_f32; rank];
    let mut total_loss = 0.0_f32;

    for s in samples {
        delta.fill(0.0);
        for l in layers {
            l.forward_add(&s.hidden, &mut delta, &mut tmp_z);
        }
        for i in 0..dim {
            h_adj[i] = s.hidden[i] + delta[i];
        }
        let pos_logit = dot(&h_adj, &s.pos_embed);
        let mut max_l = pos_logit;
        let mut neg_logits = Vec::with_capacity(s.neg_embeds.len());
        for neg in &s.neg_embeds {
            let l = dot(&h_adj, neg);
            if l > max_l {
                max_l = l;
            }
            neg_logits.push(l);
        }
        let mut denom = (pos_logit - max_l).exp();
        for &nl in &neg_logits {
            denom += (nl - max_l).exp();
        }
        total_loss += -(pos_logit - max_l - denom.ln());
    }
    total_loss / (samples.len() as f32)
}

struct LoraGradScratch {
    grad_a: Vec<Vec<f32>>,
    grad_b: Vec<Vec<f32>>,
    layer_z: Vec<Vec<f32>>,
    delta: Vec<f32>,
    h_adj: Vec<f32>,
    g_h: Vec<f32>,
}

impl LoraGradScratch {
    fn new(layers: &[LayerLoraState], hidden_size: usize) -> Self {
        Self {
            grad_a: layers.iter().map(|l| vec![0.0_f32; l.a.len()]).collect(),
            grad_b: layers.iter().map(|l| vec![0.0_f32; l.b.len()]).collect(),
            layer_z: layers.iter().map(|l| vec![0.0_f32; l.rank]).collect(),
            delta: vec![0.0_f32; hidden_size],
            h_adj: vec![0.0_f32; hidden_size],
            g_h: vec![0.0_f32; hidden_size],
        }
    }

    fn zero_grads(&mut self) {
        for ga in &mut self.grad_a {
            ga.fill(0.0);
        }
        for gb in &mut self.grad_b {
            gb.fill(0.0);
        }
    }

    fn accumulate_sample(
        &mut self,
        layers: &[LayerLoraState],
        sample: &HiddenSupervisionSample,
        hidden_size: usize,
        inv_n: f32,
    ) {
        self.delta.fill(0.0);
        for (li, layer) in layers.iter().enumerate() {
            layer.forward_add(&sample.hidden, &mut self.delta, &mut self.layer_z[li]);
        }
        for i in 0..hidden_size {
            self.h_adj[i] = sample.hidden[i] + self.delta[i];
        }
        let pos_logit = dot(&self.h_adj, &sample.pos_embed);
        let mut max_l = pos_logit;
        let mut neg_logits = Vec::with_capacity(sample.neg_embeds.len());
        for neg in &sample.neg_embeds {
            let l = dot(&self.h_adj, neg);
            if l > max_l {
                max_l = l;
            }
            neg_logits.push(l);
        }
        let pos_exp = (pos_logit - max_l).exp();
        let neg_exps: Vec<f32> = neg_logits.iter().map(|&nl| (nl - max_l).exp()).collect();
        let denom = pos_exp + neg_exps.iter().sum::<f32>();
        let p_pos = pos_exp / denom;

        // g_h = (p_pos - 1) * e_pos + sum_k p_k * e_neg_k
        let coef_pos = (p_pos - 1.0) * inv_n;
        for i in 0..hidden_size {
            self.g_h[i] = coef_pos * sample.pos_embed[i];
        }
        for (neg, &ne) in sample.neg_embeds.iter().zip(neg_exps.iter()) {
            let coef_neg = (ne / denom) * inv_n;
            for i in 0..hidden_size {
                self.g_h[i] += coef_neg * neg[i];
            }
        }

        for (li, layer) in layers.iter().enumerate() {
            layer.accumulate_grad(
                &sample.hidden,
                &self.g_h,
                &self.layer_z[li],
                &mut self.grad_a[li],
                &mut self.grad_b[li],
            );
        }
    }

    fn global_norm_scale(&self, max_grad_norm: f32) -> f32 {
        let mut grad_sq = 0.0_f32;
        for ga in &self.grad_a {
            grad_sq += ga.iter().map(|x| x * x).sum::<f32>();
        }
        for gb in &self.grad_b {
            grad_sq += gb.iter().map(|x| x * x).sum::<f32>();
        }
        let grad_norm = grad_sq.sqrt();
        if grad_norm > max_grad_norm && grad_norm > 0.0 {
            max_grad_norm / grad_norm
        } else {
            1.0
        }
    }
}

/// Trains a top-`N`-layer `self_attn.o_proj` Micro-LoRA adapter from frozen hidden states and
/// tied token embeddings, then serializes standard FP16 `.safetensors` weights to `out_path`.
///
/// # Errors
///
/// Returns [`MetalError`] if configuration is invalid, tensor serialization fails, or writing
/// `out_path` fails.
#[allow(clippy::cast_precision_loss)]
pub fn train_bi12l_micro_lora_from_hidden(
    num_hidden_layers: usize,
    hidden_size: usize,
    samples: &[HiddenSupervisionSample],
    out_path: &Path,
    cfg: &MicroLoraTrainConfig,
    cancel: Option<&AtomicBool>,
) -> Result<MicroLoraTrainStats> {
    let t0 = Instant::now();
    if cfg.rank == 0 || hidden_size == 0 || num_hidden_layers == 0 || samples.is_empty() {
        return Err(MetalError::InvalidArgs {
            kernel: "train_bi12l_micro_lora",
            reason: "empty samples or zero dimensions".to_owned(),
        });
    }
    if !cfg.lr.is_finite()
        || cfg.lr < 0.0
        || !cfg.weight_decay.is_finite()
        || cfg.weight_decay < 0.0
        || !cfg.max_grad_norm.is_finite()
        || cfg.max_grad_norm <= 0.0
    {
        return Err(MetalError::InvalidArgs {
            kernel: "train_bi12l_micro_lora",
            reason: "non-finite or invalid trainer hyperparameters".to_owned(),
        });
    }
    for (idx, s) in samples.iter().enumerate() {
        if s.hidden.len() != hidden_size
            || s.pos_embed.len() != hidden_size
            || s.neg_embeds.is_empty()
            || s.neg_embeds.iter().any(|n| n.len() != hidden_size)
        {
            return Err(MetalError::InvalidArgs {
                kernel: "train_bi12l_micro_lora",
                reason: format!("sample {idx} has mismatched embedding dimensions or no negatives"),
            });
        }
        let all_finite = s.hidden.iter().all(|v| v.is_finite())
            && s.pos_embed.iter().all(|v| v.is_finite())
            && s.neg_embeds.iter().all(|n| n.iter().all(|v| v.is_finite()));
        if !all_finite {
            return Err(MetalError::InvalidArgs {
                kernel: "train_bi12l_micro_lora",
                reason: format!("sample {idx} contains non-finite NaN/Inf values"),
            });
        }
    }
    let active_layers = cfg.top_layers.clamp(1, num_hidden_layers);
    let start_layer = num_hidden_layers - active_layers;
    let mut layers: Vec<LayerLoraState> = (start_layer..num_hidden_layers)
        .map(|idx| LayerLoraState::new(idx, cfg.rank, hidden_size))
        .collect();

    let loss_before = eval_samples_loss(&layers, samples, hidden_size);
    let mut scratch = LoraGradScratch::new(&layers, hidden_size);
    let mut steps_run = 0usize;
    let mut cancelled = false;
    let inv_n = 1.0_f32 / (samples.len() as f32);

    for step in 0..cfg.steps.min(50) {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            cancelled = true;
            break;
        }
        scratch.zero_grads();
        for s in samples {
            scratch.accumulate_sample(&layers, s, hidden_size, inv_n);
        }
        let norm_scale = scratch.global_norm_scale(cfg.max_grad_norm);
        for (li, layer) in layers.iter_mut().enumerate() {
            layer.adamw_step(
                &scratch.grad_a[li],
                &scratch.grad_b[li],
                step,
                cfg.lr,
                cfg.weight_decay,
                norm_scale,
            );
        }
        steps_run += 1;
    }

    if cancelled {
        return Ok(MicroLoraTrainStats {
            steps_run,
            positions_used: samples.len(),
            loss_before,
            loss_after: eval_samples_loss(&layers, samples, hidden_size),
            elapsed_ms: u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX),
            bytes_written: 0,
            cancelled: true,
        });
    }

    let loss_after = eval_samples_loss(&layers, samples, hidden_size);
    let bytes_written = write_lora_safetensors(&layers, out_path)?;
    Ok(MicroLoraTrainStats {
        steps_run,
        positions_used: samples.len(),
        loss_before,
        loss_after,
        elapsed_ms: u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX),
        bytes_written,
        cancelled: false,
    })
}

fn write_lora_safetensors(layers: &[LayerLoraState], out_path: &Path) -> Result<usize> {
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(layers.len() * 2);
    for layer in layers {
        let mut a_bytes = Vec::with_capacity(layer.a.len() * 2);
        for &v in &layer.a {
            a_bytes.extend_from_slice(&f16::from_f32(v).to_le_bytes());
        }
        let mut b_bytes = Vec::with_capacity(layer.b.len() * 2);
        for &v in &layer.b {
            b_bytes.extend_from_slice(&f16::from_f32(v).to_le_bytes());
        }
        owned.push((
            format!("model.layers.{}.self_attn.o_proj.lora_A", layer.layer_idx),
            vec![layer.rank, layer.dim],
            a_bytes,
        ));
        owned.push((
            format!("model.layers.{}.self_attn.o_proj.lora_B", layer.layer_idx),
            vec![layer.dim, layer.rank],
            b_bytes,
        ));
    }

    let mut views: HashMap<&str, TensorView<'_>> = HashMap::with_capacity(owned.len());
    for (name, shape, bytes) in &owned {
        let tv = TensorView::new(Dtype::F16, shape.clone(), bytes)
            .map_err(|e| MetalError::Weights(format!("safetensors view error for {name}: {e}")))?;
        views.insert(name.as_str(), tv);
    }
    let serialized = safetensors::serialize(&views, None)
        .map_err(|e| MetalError::Weights(format!("safetensors serialize error: {e}")))?;
    let tmp_path = out_path.with_extension("safetensors.tmp");
    fs::write(&tmp_path, &serialized)?;
    fs::rename(&tmp_path, out_path)?;
    Ok(serialized.len())
}

/// Runs end-to-end pure-Rust + Native Metal 3.1 `BI-12L` top-4-layer `r=4` Micro-LoRA training
/// over tokenized `(personal + 50% general replay)` sequences and writes `out_path` atomically.
///
/// # Errors
///
/// Returns [`MetalError`] if Metal hidden-state extraction, training, or serialization fails.
pub fn train_bi12l_micro_lora_on_metal(
    model: &mut MetalBi12lModel,
    sequences: &[Vec<u32>],
    out_path: &Path,
    cfg: &MicroLoraTrainConfig,
    cancel: Option<&AtomicBool>,
) -> Result<MicroLoraTrainStats> {
    let model_cfg = model.config().clone();
    let h_dim = model_cfg.hidden_size;
    let vocab_size = u32::try_from(model_cfg.vocab_size).unwrap_or(1);

    // Collect a pool of unique target tokens across the batch for hard in-batch negatives.
    let mut token_pool: Vec<u32> = Vec::new();
    for seq in sequences {
        for &tok in seq.iter().skip(1) {
            if tok < vocab_size && !token_pool.contains(&tok) {
                token_pool.push(tok);
                if token_pool.len() >= 256 {
                    break;
                }
            }
        }
        if token_pool.len() >= 256 {
            break;
        }
    }
    if token_pool.len() < 4 {
        for fallback in 10..26u32 {
            if fallback < vocab_size && !token_pool.contains(&fallback) {
                token_pool.push(fallback);
            }
        }
    }

    // Batch-fetch embeddings for the token pool in one GPU call.
    let pool_f16 = model.embed_tokens_f16(&token_pool)?;
    let mut embed_map: HashMap<u32, Vec<f32>> = HashMap::with_capacity(token_pool.len());
    for (idx, &tok) in token_pool.iter().enumerate() {
        let slice = &pool_f16[idx * h_dim..(idx + 1) * h_dim];
        embed_map.insert(tok, slice.iter().map(|v| v.to_f32()).collect());
    }

    let mut samples: Vec<HiddenSupervisionSample> = Vec::new();
    for seq in sequences.iter().take(48) {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Ok(MicroLoraTrainStats {
                steps_run: 0,
                positions_used: 0,
                loss_before: 0.0,
                loss_after: 0.0,
                elapsed_ms: 0,
                bytes_written: 0,
                cancelled: true,
            });
        }
        if seq.len() < 2 {
            continue;
        }
        let clipped: &[u32] = if seq.len() > 64 { &seq[..64] } else { seq };
        let hidden_f16 = model.forward_hidden_sequence(clipped)?;
        for pos in 0..(clipped.len() - 1) {
            let next_tok = clipped[pos + 1];
            let Some(pos_embed) = embed_map.get(&next_tok).cloned() else {
                continue;
            };
            let h_vec: Vec<f32> = hidden_f16[pos * h_dim..(pos + 1) * h_dim]
                .iter()
                .map(|v| v.to_f32())
                .collect();
            let mut neg_embeds = Vec::with_capacity(cfg.negatives_per_token);
            let pool_len = token_pool.len();
            for k in 0..cfg.negatives_per_token {
                let neg_tok = token_pool[(pos.wrapping_mul(7) + k.wrapping_mul(13) + 1) % pool_len];
                if neg_tok != next_tok
                    && let Some(emb) = embed_map.get(&neg_tok)
                {
                    neg_embeds.push(emb.clone());
                }
            }
            if !neg_embeds.is_empty() {
                samples.push(HiddenSupervisionSample {
                    hidden: h_vec,
                    pos_embed,
                    neg_embeds,
                });
            }
            if samples.len() >= 256 {
                break;
            }
        }
        if samples.len() >= 256 {
            break;
        }
    }

    train_bi12l_micro_lora_from_hidden(
        model_cfg.num_hidden_layers,
        h_dim,
        &samples,
        out_path,
        cfg,
        cancel,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{context::MetalContext, lora::load_lora_adapter};

    #[test]
    #[allow(clippy::expect_used)]
    fn micro_lora_trainer_reduces_loss_and_exports_mountable_sparse_safetensors() {
        let dim = 32usize;
        let mut samples = Vec::new();
        for i in 0..12usize {
            let mut h = vec![0.0_f32; dim];
            h[i % dim] = 1.0;
            h[(i + 5) % dim] = 0.5;
            let mut pos = vec![0.0_f32; dim];
            pos[(i + 1) % dim] = 1.2;
            let mut neg1 = vec![0.0_f32; dim];
            neg1[(i + 2) % dim] = 1.2;
            let mut neg2 = vec![0.0_f32; dim];
            neg2[(i + 3) % dim] = 1.2;
            samples.push(HiddenSupervisionSample {
                hidden: h,
                pos_embed: pos,
                neg_embeds: vec![neg1, neg2],
            });
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let out_path = dir.path().join("lora.safetensors");
        let cfg = MicroLoraTrainConfig {
            rank: 4,
            top_layers: 4,
            steps: 24,
            lr: 5e-3,
            weight_decay: 0.02,
            max_grad_norm: 1.0,
            negatives_per_token: 2,
        };
        let stats = train_bi12l_micro_lora_from_hidden(12, dim, &samples, &out_path, &cfg, None)
            .expect("train micro-lora");
        assert!(!stats.cancelled);
        assert_eq!(stats.steps_run, 24);
        assert!(
            stats.loss_after < stats.loss_before * 0.85,
            "expected meaningful loss reduction: before={} after={}",
            stats.loss_before,
            stats.loss_after
        );
        assert!(stats.bytes_written > 0 && out_path.is_file());

        // Verify the exported sparse top-4-layer `.safetensors` mounts cleanly onto Metal!
        let ctx = MetalContext::new().expect("metal ctx");
        let adapter = load_lora_adapter(&ctx, "personal-daily", &out_path, 12)
            .expect("sparse top-4-layer adapter must mount cleanly");
        assert_eq!(adapter.layers.len(), 12);
        assert!(adapter.layers[0].o.is_none());
        assert!(adapter.layers[7].o.is_none());
        assert!(adapter.layers[8].o.is_some());
        assert!(adapter.layers[11].o.is_some());

        // Verify instant atomic cancellation works cleanly.
        let cancel = AtomicBool::new(true);
        let cancel_path = dir.path().join("cancelled.safetensors");
        let c_stats = train_bi12l_micro_lora_from_hidden(
            12,
            dim,
            &samples,
            &cancel_path,
            &cfg,
            Some(&cancel),
        )
        .expect("cancel cleanly");
        assert!(c_stats.cancelled);
        assert_eq!(c_stats.steps_run, 0);
        assert!(!cancel_path.exists());
    }
}
