//! Optional Confidence-Gated Two-Tier Local Native Metal 3.1 Reranker supporting BOTH:
//! 1. **`BidirListwiseJudge`** (`v0.24` 8-layer `~88 MB` / `v0.26` 4-layer `~45 MB` bidirectional
//!    cross-encoder): compares all top-$K$ candidates jointly in ONE unmasked Metal forward pass
//!    and outputs zero-centered residual score deltas (`+1.12%` net Top-1 gain at `< 4 ms`), and
//! 2. **Causal Qwen3-Base Tier-2** (`1.7B`/`4B` 4-bit): scores top-$K$ candidates over a shared
//!    left-context KV prefix directly on native Metal 3.1.
//!
//! Both engines sit behind [`Tier2Engine`] inside [`Tier2Reranker`] and are auto-detected on
//! [`Tier2Reranker::load_dir`] while preserving Tier-1's grammatical `{的, 地, 得}` calibration.

use std::{collections::HashMap, fs, path::Path, sync::Mutex};

use chime_metal::{ByteLevelBpe, MetalBidirQwen3, MetalCausalQwen3, load_optional_tensors_f32};
use chime_phonetics::ShuangpinScheme;
use serde::{Deserialize, Serialize};

use crate::{CompactVocab, NeuralBeamCandidate, NeuralError, ScoringMode};

const fn default_min_candidate_chars() -> usize {
    4
}

/// Configuration for confidence-gated Two-Tier local reranking.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Tier2Config {
    /// Escalate to Tier-2 only when `cands[0].score - cands[1].score < margin_threshold`.
    pub margin_threshold: f32,
    /// Interpolation weight for causal Tier-2 LM log-probability (`0.45` => `0.55 * T1 + 0.45 *
    /// T2`).
    pub alpha: f32,
    /// Maximum number of top Tier-1 candidates to rescore in one batched GPU forward pass.
    pub top_k: usize,
    /// Right-boundary utterance-closure weight in `ClosedSentence` mode (causal Tier-2 only).
    pub closure_weight: f32,
    /// Preserve Tier-1's grammatical `{的, 地, 得}` decision when candidates differ only in those
    /// three structural particles.
    pub guard_de_di_de: bool,
    /// Minimum character count of the top Tier-1 candidate required to escalate to Tier-2
    /// (`clade:RES-299`: prevents out-of-distribution short-phrase / single-char queries from
    /// triggering sentence-level Tier-2 rerankers). Set to `0` to disable length gating.
    #[serde(default = "default_min_candidate_chars")]
    pub min_candidate_chars: usize,
}

impl Default for Tier2Config {
    fn default() -> Self {
        Self {
            margin_threshold: 2.2,
            alpha: 0.45,
            top_k: 5,
            closure_weight: 0.25,
            guard_de_di_de: true,
            min_candidate_chars: default_min_candidate_chars(),
        }
    }
}

impl Tier2Config {
    /// Returns `true` if `cands` satisfies all Tier-2 escalation gates (candidate count, minimum
    /// top-candidate length, confidence margin, and `{的, 地, 得}` grammatical guard).
    #[must_use]
    pub fn should_escalate_candidates(&self, cands: &[NeuralBeamCandidate]) -> bool {
        let k = cands.len().min(self.top_k);
        if k < 2 {
            return false;
        }
        if self.min_candidate_chars > 0 && cands[0].text.chars().count() < self.min_candidate_chars
        {
            return false;
        }
        let margin = cands[0].score - cands[1].score;
        if !margin.is_finite() || margin < 0.0 || margin >= self.margin_threshold {
            return false;
        }
        if self.guard_de_di_de
            && is_pure_de_di_de_pair(&cands[0].text, &cands[1].text)
            && (k < 3 || cands[0].score - cands[2].score >= self.margin_threshold)
        {
            return false;
        }
        true
    }
}

/// Pure-Rust `HuggingFace` GPT-2 / Qwen3 byte-level BPE tokenizer (`vocab.json` + `merges.txt`)
/// backed by shared zero-alloc integer-ID [`chime_metal::ByteLevelBpe`].
#[derive(Debug, Clone)]
pub struct HfBpeTokenizer {
    bpe: ByteLevelBpe,
    bos_token_id: u32,
}

impl HfBpeTokenizer {
    /// Loads `vocab.json` and `merges.txt` from a standard `HuggingFace` / `mlx-lm` model
    /// directory.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if `vocab.json` or `merges.txt` cannot be read or parsed.
    pub fn load_dir(model_dir: &Path) -> Result<Self, NeuralError> {
        let bpe = ByteLevelBpe::from_dir(model_dir)?;
        let bos_token_id = bpe
            .raw_token_id("<|endoftext|>")
            .or_else(|| bpe.raw_token_id("<|im_start|>"))
            .unwrap_or(151_643);
        Ok(Self { bpe, bos_token_id })
    }

    /// Encodes `text` using Qwen3 byte-level BPE pre-tokenization and integer-ID merge ranks.
    #[must_use]
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.bpe.encode_u32(text)
    }

    /// Looks up a single exact token string (UTF-8 converted via GPT-2 byte mapping).
    #[must_use]
    pub fn encode_single_piece(&self, piece: &str) -> Option<u32> {
        self.bpe.encode_single_piece(piece)
    }

    /// Returns the fallback BOS/EOS token ID.
    #[must_use]
    pub const fn bos_token_id(&self) -> u32 {
        self.bos_token_id
    }
}

/// Returns `true` when `a` and `b` have identical character length, differ in at least one
/// position, and EVERY differing character pair belongs exclusively to `{的, 地, 得}`.
#[must_use]
pub fn is_pure_de_di_de_pair(a: &str, b: &str) -> bool {
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    if ac.len() != bc.len() {
        return false;
    }
    let mut diffs = 0usize;
    for (&ca, &cb) in ac.iter().zip(bc.iter()) {
        if ca != cb {
            if matches!(ca, '的' | '地' | '得') && matches!(cb, '的' | '地' | '得') {
                diffs += 1;
            } else {
                return false;
            }
        }
    }
    diffs > 0
}

#[derive(Debug)]
struct CausalTier2 {
    metal: Box<MetalCausalQwen3>,
    tokenizer: HfBpeTokenizer,
    closure_token_ids: Vec<u32>,
}

/// Tokenizer backend for [`BidirListwiseJudge`]: either the 36K compact vocabulary
/// (`v0.24`/`v0.26`) or the full Qwen3 byte-level BPE vocabulary (`v0.28` 6-layer Full-BPE judge).
#[derive(Debug)]
enum JudgeTokenizer {
    Compact(CompactVocab),
    FullBpe(Box<HfBpeTokenizer>),
}

impl JudgeTokenizer {
    fn bos_id(&self) -> u32 {
        match self {
            Self::Compact(_) => 0,
            Self::FullBpe(bpe) => bpe.bos_token_id(),
        }
    }

    const fn ctx_tail_chars(&self) -> usize {
        match self {
            Self::Compact(_) => 24,
            Self::FullBpe(_) => 32,
        }
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        match self {
            Self::Compact(vocab) => vocab.encode(text, false),
            Self::FullBpe(bpe) => bpe.encode(text),
        }
    }
}

#[derive(Debug, Default, Deserialize)]
struct JudgeMetadataConfig {
    #[serde(default)]
    judge_format: Option<String>,
    #[serde(default)]
    judge_delta_scale: Option<f32>,
    #[serde(default)]
    candidate_marker_token_id: Option<u32>,
    #[serde(default)]
    max_seq_len: Option<usize>,
}

/// Prompt packing and residual blending contract for [`BidirListwiseJudge`].
#[derive(Debug, Clone, Copy, PartialEq)]
enum JudgeFormat {
    /// Legacy `PyTorch` `Judge v3`–`v6` (`|keys|1:cand1|2:cand2...`, unscaled additive delta).
    LegacyV6,
    /// Pure-`tensa` `BidirReranker` (`context <m> query <m> cand1 <m> cand2...`, scaled residual
    /// over `rel12`-clamped Tier-1 base scores).
    TensaV1 {
        marker_token_id: u32,
        max_seq_len: usize,
        delta_scale: f32,
    },
}

#[derive(Debug)]
enum JudgeScoreHead {
    Mlp {
        w0: Vec<f32>,
        b0: Vec<f32>,
        d_in: usize,
        d_mid: usize,
        w2: Vec<f32>,
        b2: f32,
    },
    Linear {
        w: Vec<f32>,
        b: f32,
    },
}

impl JudgeScoreHead {
    fn load(st_path: &Path) -> Result<Self, NeuralError> {
        let mut map = load_optional_tensors_f32(
            st_path,
            &[
                "score_head.0.weight",
                "score_head.0.bias",
                "score_head.2.weight",
                "score_head.2.bias",
                "score_head.weight",
                "score_head.bias",
            ],
        )
        .map_err(|e| NeuralError::Safetensors(format!("score_head load failed: {e}")))?;

        if let Some((s0, w0)) = map.remove("score_head.0.weight") {
            let (_, b0) = map
                .remove("score_head.0.bias")
                .ok_or_else(|| NeuralError::Safetensors("missing score_head.0.bias".into()))?;
            let (s2, w2) = map
                .remove("score_head.2.weight")
                .ok_or_else(|| NeuralError::Safetensors("missing score_head.2.weight".into()))?;
            let (_, b2_vec) = map
                .remove("score_head.2.bias")
                .ok_or_else(|| NeuralError::Safetensors("missing score_head.2.bias".into()))?;
            if s0.len() != 2 || s2.len() != 2 || s2[0] != 1 || s2[1] != s0[0] {
                return Err(NeuralError::Safetensors(format!(
                    "invalid score_head shapes: w0={s0:?}, w2={s2:?}"
                )));
            }
            return Ok(Self::Mlp {
                w0,
                b0,
                d_mid: s0[0],
                d_in: s0[1],
                w2,
                b2: b2_vec.first().copied().unwrap_or(0.0),
            });
        }

        if let Some((sw, w)) = map.remove("score_head.weight") {
            let valid_shape =
                (sw.len() == 2 && sw[0] == 1 && sw[1] > 0) || (sw.len() == 1 && sw[0] > 0);
            if !valid_shape {
                return Err(NeuralError::Safetensors(format!(
                    "invalid linear score_head.weight shape: {sw:?}"
                )));
            }
            let b = map
                .remove("score_head.bias")
                .and_then(|(_, v)| v.first().copied())
                .unwrap_or(0.0);
            return Ok(Self::Linear { w, b });
        }

        Err(NeuralError::Safetensors(
            "missing score_head.0.weight or score_head.weight".into(),
        ))
    }

    fn score_marker(&self, h_row: &[f32]) -> f32 {
        match self {
            Self::Mlp {
                w0,
                b0,
                d_in,
                d_mid,
                w2,
                b2,
            } => {
                let mut out = *b2;
                for m in 0..*d_mid {
                    let w0_row = &w0[m * *d_in..(m + 1) * *d_in];
                    let mut acc = b0[m];
                    for (&x, &w) in h_row.iter().zip(w0_row.iter()) {
                        acc = x.mul_add(w, acc);
                    }
                    let act = acc / (1.0_f32 + (-acc).exp());
                    out = act.mul_add(w2[m], out);
                }
                out
            }
            Self::Linear { w, b } => h_row
                .iter()
                .zip(w.iter())
                .fold(*b, |acc, (&x, &wt)| x.mul_add(wt, acc)),
        }
    }
}

/// Bidirectional Cross-Encoder Listwise Judge (`v0.24`–`v0.28` `PyTorch` MLP or pure-`tensa`
/// linear-head `BidirReranker`) running natively on AOT Metal 3.1.
#[derive(Debug)]
struct BidirListwiseJudge {
    backbone: Box<Mutex<MetalBidirQwen3>>,
    head: JudgeScoreHead,
    tokenizer: JudgeTokenizer,
    format: JudgeFormat,
    vocab_size: usize,
}

impl BidirListwiseJudge {
    fn load_tokenizer(model_dir: &Path) -> Result<JudgeTokenizer, NeuralError> {
        if model_dir.join("merges.txt").is_file() {
            Ok(JudgeTokenizer::FullBpe(Box::new(HfBpeTokenizer::load_dir(
                model_dir,
            )?)))
        } else {
            Ok(JudgeTokenizer::Compact(load_compact_vocab(
                &model_dir.join("vocab.json"),
            )?))
        }
    }

    fn resolve_format(model_dir: &Path, head: &JudgeScoreHead) -> JudgeFormat {
        let meta: JudgeMetadataConfig = fs::read(model_dir.join("config.json"))
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .unwrap_or_default();
        let is_tensa = matches!(meta.judge_format.as_deref(), Some("tensa_v1"))
            || matches!(head, JudgeScoreHead::Linear { .. });
        if is_tensa {
            let delta_scale = meta
                .judge_delta_scale
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(0.25);
            JudgeFormat::TensaV1 {
                marker_token_id: meta.candidate_marker_token_id.unwrap_or(151_643),
                max_seq_len: meta.max_seq_len.unwrap_or(192).clamp(16, 256),
                delta_scale,
            }
        } else {
            JudgeFormat::LegacyV6
        }
    }

    fn load_native_metal(model_dir: &Path, st_path: &Path) -> Result<Self, NeuralError> {
        let tokenizer = Self::load_tokenizer(model_dir)?;
        let backbone = MetalBidirQwen3::load(model_dir, Some(st_path), 256).map_err(|e| {
            NeuralError::Safetensors(format!("native metal judge load failed: {e}"))
        })?;
        let vocab_size = backbone.config().vocab_size;
        let head = JudgeScoreHead::load(st_path)?;
        let format = Self::resolve_format(model_dir, &head);
        let judge = Self {
            backbone: Box::new(Mutex::new(backbone)),
            head,
            tokenizer,
            format,
            vocab_size,
        };
        let (warm_ids, warm_markers) = judge.encode_group("今天", "tianqi", &["天气", "甜气"]);
        let _ = judge.eval_deltas_ids(&warm_ids, &warm_markers);
        Ok(judge)
    }

    fn encode_group(
        &self,
        left_context: &str,
        raw_input: &str,
        texts: &[&str],
    ) -> (Vec<u32>, Vec<usize>) {
        match self.format {
            JudgeFormat::LegacyV6 => {
                encode_bidir_judge_input(&self.tokenizer, left_context, raw_input, texts)
            }
            JudgeFormat::TensaV1 {
                marker_token_id,
                max_seq_len,
                ..
            } => encode_tensa_reranker_group(
                &self.tokenizer,
                self.vocab_size,
                max_seq_len,
                marker_token_id,
                left_context,
                raw_input,
                texts,
            ),
        }
    }

    fn score_deltas(
        &self,
        left_context: &str,
        raw_input: &str,
        cands: &[NeuralBeamCandidate],
    ) -> Result<Vec<f32>, NeuralError> {
        let texts: Vec<&str> = cands.iter().map(|c| c.text.as_str()).collect();
        let (ids, markers) = self.encode_group(left_context, raw_input, &texts);
        self.eval_deltas_ids(&ids, &markers)
    }

    fn combine_scores(
        &self,
        cands: &[NeuralBeamCandidate],
        deltas: &[f32],
    ) -> Vec<(usize, f32, f32)> {
        match self.format {
            JudgeFormat::LegacyV6 => cands
                .iter()
                .zip(deltas.iter())
                .enumerate()
                .map(|(idx, (cand, &delta))| (idx, cand.score + delta, cand.lm_log_prob))
                .collect(),
            JudgeFormat::TensaV1 { delta_scale, .. } => {
                let top0 = cands.first().map_or(0.0, |c| c.score);
                cands
                    .iter()
                    .zip(deltas.iter())
                    .enumerate()
                    .map(|(idx, (cand, &delta))| {
                        let rel = (cand.score - top0).clamp(-12.0, 0.0);
                        (
                            idx,
                            delta.mul_add(delta_scale, top0 + rel),
                            cand.lm_log_prob,
                        )
                    })
                    .collect()
            }
        }
    }

    fn eval_deltas_ids(&self, ids: &[u32], markers: &[usize]) -> Result<Vec<f32>, NeuralError> {
        if ids.is_empty() || markers.is_empty() {
            return Ok(vec![0.0; markers.len()]);
        }
        let mut guard = self
            .backbone
            .lock()
            .map_err(|_| NeuralError::Safetensors("metal judge mutex poisoned".into()))?;
        let d = guard.config().hidden_size;
        let h_all = guard
            .forward_hidden_f32(ids)
            .map_err(|e| NeuralError::Safetensors(format!("metal judge forward: {e}")))?;
        let raw_scores: Vec<f32> = markers
            .iter()
            .map(|&pos| {
                let p = pos.min(ids.len().saturating_sub(1));
                self.head.score_marker(&h_all[p * d..(p + 1) * d])
            })
            .collect();
        Ok(center_judge_deltas(&raw_scores))
    }
}

/// Centers raw judge logits across valid candidates (`delta[i] = raw[i] - mean(raw)`), matching
/// `train_bidir_judge_v3.py`.
fn center_judge_deltas(raw: &[f32]) -> Vec<f32> {
    if raw.is_empty() {
        return Vec::new();
    }
    #[allow(clippy::cast_precision_loss)]
    let mean = raw.iter().copied().sum::<f32>() / (raw.len() as f32);
    raw.iter()
        .map(|&v| {
            let d = v - mean;
            if d.is_finite() { d } else { 0.0 }
        })
        .collect()
}

/// Encodes `(left_context, raw_input, cands)` identically to
/// `tools/train_bidir_judge_v3.py::encode_real_beam_item` (`CompactVocab`: `bos=0`, `ctx[-24:]`)
/// and `tools/train_v28_keyboard_snlm_bpe_ghost.py::encode_bpe_group` (`FullBpe`: `bos=151643`,
/// `ctx[-32:]`), truncated to `250`.
fn encode_bidir_judge_input(
    tokenizer: &JudgeTokenizer,
    left_context: &str,
    raw_input: &str,
    cands: &[&str],
) -> (Vec<u32>, Vec<usize>) {
    let mut ids: Vec<u32> = Vec::with_capacity(96);
    ids.push(tokenizer.bos_id());

    let ctx_chars: Vec<char> = left_context.chars().collect();
    if !ctx_chars.is_empty() {
        let start = ctx_chars.len().saturating_sub(tokenizer.ctx_tail_chars());
        let tail: String = ctx_chars[start..].iter().collect();
        ids.extend(tokenizer.encode(&tail));
    }

    let keys_trunc: String = raw_input.chars().take(48).collect();
    ids.extend(tokenizer.encode(&format!("|{keys_trunc}")));

    let mut markers = Vec::with_capacity(cands.len());
    for (slot_i, cand) in cands.iter().enumerate() {
        markers.push(ids.len());
        ids.extend(tokenizer.encode(&format!("|{}:", slot_i + 1)));
        ids.extend(tokenizer.encode(cand));
    }

    if ids.len() > 250 {
        ids.truncate(250);
    }
    let last_pos = ids.len().saturating_sub(1);
    for pos in &mut markers {
        if *pos > last_pos {
            *pos = last_pos;
        }
    }
    (ids, markers)
}

/// Encodes `(left_context, raw_input, cands)` identically to
/// `tensa_lm_train::reranker::tokenize_reranker_group`:
/// `[context_ids, marker_id, query_ids, marker_id, cand_0..., marker_id, cand_1..., ...]`.
fn encode_tensa_reranker_group(
    tokenizer: &JudgeTokenizer,
    vocab_size: usize,
    max_seq_len: usize,
    marker_id: u32,
    left_context: &str,
    raw_input: &str,
    cands: &[&str],
) -> (Vec<u32>, Vec<usize>) {
    let k = cands.len();
    if k == 0 || max_seq_len == 0 {
        return (Vec::new(), Vec::new());
    }
    let vocab_u32 = u32::try_from(vocab_size.max(1)).unwrap_or(u32::MAX);
    let enc = |s: &str| -> Vec<u32> {
        if s.is_empty() {
            return Vec::new();
        }
        tokenizer
            .encode(s)
            .into_iter()
            .map(|id| id % vocab_u32)
            .collect()
    };

    let ctx = left_context.trim();
    let query = raw_input.trim();
    let mut prefix: Vec<u32> = Vec::with_capacity(64);
    if !ctx.is_empty() {
        prefix.extend(enc(ctx));
        prefix.push(marker_id);
    }
    if !query.is_empty() {
        prefix.extend(enc(query));
    }

    let cand_toks: Vec<Vec<u32>> = cands.iter().map(|c| enc(c)).collect();
    let reserve_for_cands = (k * 2).min(max_seq_len);
    let max_prefix = max_seq_len.saturating_sub(reserve_for_cands);
    prefix.truncate(max_prefix);

    let mut token_ids = prefix;
    let remaining_total = max_seq_len.saturating_sub(token_ids.len());
    let per_cand_budget = (remaining_total / k).max(1);
    let mut slot_positions = Vec::with_capacity(k);

    for (idx, c_ids) in cand_toks.iter().enumerate() {
        let remaining_cands = k - idx;
        let avail = max_seq_len.saturating_sub(token_ids.len());
        if avail < remaining_cands {
            slot_positions.push(token_ids.len().saturating_sub(1));
            continue;
        }
        slot_positions.push(token_ids.len());
        token_ids.push(marker_id);
        let max_body = per_cand_budget
            .saturating_sub(1)
            .min(avail.saturating_sub(remaining_cands));
        token_ids.extend_from_slice(&c_ids[..c_ids.len().min(max_body)]);
    }

    (token_ids, slot_positions)
}

fn load_compact_vocab(path: &Path) -> Result<CompactVocab, NeuralError> {
    let bytes = fs::read(path)?;
    if let Ok(list) = serde_json::from_slice::<Vec<String>>(&bytes) {
        return Ok(CompactVocab::from_tokens(&list));
    }
    let map: HashMap<String, usize> = serde_json::from_slice(&bytes)?;
    let max_id = map.values().copied().max().unwrap_or(0);
    let mut tokens = vec![String::new(); max_id + 1];
    for (tok, idx) in map {
        if let Some(slot) = tokens.get_mut(idx) {
            *slot = tok;
        }
    }
    Ok(CompactVocab::from_tokens(&tokens))
}

#[derive(Debug)]
enum Tier2Engine {
    CausalLm(Box<CausalTier2>),
    BidirJudge(Box<BidirListwiseJudge>),
}

/// Confidence-gated Tier-2 local MLX reranker supporting either a bidirectional cross-encoder
/// (`BidirListwiseJudge` 8L `~88 MB` / 4L `~45 MB`) or a causal Qwen3-Base model (`1.7B`/`4B`).
#[derive(Debug)]
pub struct Tier2Reranker {
    engine: Tier2Engine,
    config: Tier2Config,
    escalations: u64,
    total_queries: u64,
}

impl Tier2Reranker {
    /// Loads a Tier-2 model directory onto Apple Silicon Metal unified memory, auto-detecting
    /// `BidirListwiseJudge` (`score_head.0.weight` in `model.safetensors` /
    /// `judge_fp16.safetensors`) vs causal `Qwen3-Base` (`vocab.json` + `merges.txt`).
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if loading config, tokenizer, or safetensors weights fails.
    pub fn load_dir(model_dir: &Path, config: Tier2Config) -> Result<Self, NeuralError> {
        // Check for a single-file bidirectional listwise judge (`judge_fp16.safetensors` or
        // `model.safetensors` containing `score_head.0.weight`, supporting both 36K CompactVocab
        // and Full-BPE Qwen3 tokenizers) via zero-copy mmap header probe.
        let judge_candidates = [
            model_dir.join("judge_fp16.safetensors"),
            model_dir.join("model.safetensors"),
        ];
        if let Some(st_path) = judge_candidates.into_iter().find(|p| p.is_file()) {
            let is_judge =
                load_optional_tensors_f32(&st_path, &["score_head.0.weight", "score_head.weight"])
                    .is_ok_and(|m| {
                        m.contains_key("score_head.0.weight") || m.contains_key("score_head.weight")
                    });
            if is_judge {
                let judge = BidirListwiseJudge::load_native_metal(model_dir, &st_path)?;
                return Ok(Self {
                    engine: Tier2Engine::BidirJudge(Box::new(judge)),
                    config,
                    escalations: 0,
                    total_queries: 0,
                });
            }
        }

        let tokenizer = HfBpeTokenizer::load_dir(model_dir)?;
        let closure_token_ids: Vec<u32> = ["。", "，", "！", "？", "\n"]
            .into_iter()
            .filter_map(|p| tokenizer.encode_single_piece(p))
            .collect();

        let mut metal = MetalCausalQwen3::load(model_dir, 512).map_err(|e| {
            NeuralError::Safetensors(format!("native metal Tier-2 load failed: {e}"))
        })?;
        let warm_prefix = tokenizer.encode("。，");
        if !warm_prefix.is_empty() && metal.ensure_prefix_with_logits(&warm_prefix).is_ok() {
            let cand = tokenizer.encode("今天天气不错");
            let _ = metal.score_candidate_after_prefix(
                warm_prefix.len(),
                &cand,
                &closure_token_ids,
                config.closure_weight,
            );
        }
        Ok(Self {
            engine: Tier2Engine::CausalLm(Box::new(CausalTier2 {
                metal: Box::new(metal),
                tokenizer,
                closure_token_ids,
            })),
            config,
            escalations: 0,
            total_queries: 0,
        })
    }

    /// Returns `true` (Tier-2 always runs on the zero-MLX native Metal 3.1 backend).
    #[must_use]
    pub const fn is_native_metal(&self) -> bool {
        true
    }

    /// Releases transient GPU working memory while idle.
    pub fn trim_memory(&mut self) {
        match &mut self.engine {
            Tier2Engine::BidirJudge(j) => {
                if let Ok(mut guard) = j.backbone.lock() {
                    guard.trim_memory();
                }
            }
            Tier2Engine::CausalLm(c) => {
                c.metal.trim_memory();
            }
        }
    }

    /// Returns `true` if this instance runs a bidirectional listwise cross-encoder judge.
    #[must_use]
    pub const fn is_bidir_judge(&self) -> bool {
        matches!(self.engine, Tier2Engine::BidirJudge(_))
    }

    /// Returns the active [`Tier2Config`].
    #[must_use]
    pub const fn config(&self) -> Tier2Config {
        self.config
    }

    /// Updates [`Tier2Config`] in place without reloading model weights.
    pub const fn set_config(&mut self, config: Tier2Config) {
        self.config = config;
    }

    /// Returns `(escalations, total_queries)` observed by this instance.
    #[must_use]
    pub const fn stats(&self) -> (u64, u64) {
        (self.escalations, self.total_queries)
    }

    /// Returns `true` if Tier-2 should escalate for `cands` based on the configured length gate,
    /// confidence margin, and `{的, 地, 得}` grammatical guard (microsecond CPU check, zero GPU
    /// work).
    #[must_use]
    pub fn should_escalate(&self, cands: &[NeuralBeamCandidate]) -> bool {
        self.config.should_escalate_candidates(cands)
    }

    /// Conditionally reranks `cands` in place when Tier-1's Top-1/Top-2 margin falls below
    /// `config.margin_threshold`. Returns `true` if Tier-2 ran on this query.
    pub fn rerank_candidates(
        &mut self,
        left_context: &str,
        raw_input: &str,
        scheme: ShuangpinScheme,
        mode: ScoringMode,
        cands: &mut [NeuralBeamCandidate],
    ) -> bool {
        self.total_queries += 1;
        let k = cands.len().min(self.config.top_k);
        if !self.should_escalate(cands) {
            return false;
        }

        let rescored: Vec<(usize, f32, f32)> = match &mut self.engine {
            Tier2Engine::BidirJudge(judge) => {
                let Ok(deltas) = judge.score_deltas(left_context, raw_input, &cands[..k]) else {
                    return false;
                };
                judge.combine_scores(&cands[..k], &deltas)
            }
            Tier2Engine::CausalLm(causal) => {
                let Some(t2_lps) = score_causal_tier2(
                    causal,
                    self.config,
                    left_context,
                    raw_input,
                    scheme,
                    mode,
                    &cands[..k],
                ) else {
                    return false;
                };
                let alpha = self.config.alpha.clamp(0.0, 1.0);
                cands[..k]
                    .iter()
                    .zip(t2_lps.iter())
                    .enumerate()
                    .map(|(idx, (cand, &lp2))| {
                        if !lp2.is_finite() {
                            return (idx, cand.score, cand.lm_log_prob);
                        }
                        let extra = cand.score - (cand.lm_log_prob + cand.channel_cost);
                        let new_lm = (1.0 - alpha) * cand.lm_log_prob + alpha * lp2;
                        let new_score = new_lm + cand.channel_cost + extra;
                        (idx, new_score, new_lm)
                    })
                    .collect()
            }
        };

        self.escalations += 1;
        let orig_top1_text = cands[0].text.clone();
        let mut best_idx = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for &(idx, sc, _) in &rescored {
            if sc > best_score {
                best_score = sc;
                best_idx = idx;
            }
        }
        if self.config.guard_de_di_de
            && best_idx != 0
            && is_pure_de_di_de_pair(&orig_top1_text, &cands[best_idx].text)
        {
            return true;
        }

        for (idx, new_score, new_lm) in rescored {
            cands[idx].score = new_score;
            cands[idx].lm_log_prob = new_lm;
        }
        cands[..k].sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.text.cmp(&b.text))
        });
        true
    }
}

fn score_causal_tier2(
    causal: &mut CausalTier2,
    config: Tier2Config,
    left_context: &str,
    raw_input: &str,
    scheme: ShuangpinScheme,
    mode: ScoringMode,
    cands: &[NeuralBeamCandidate],
) -> Option<Vec<f32>> {
    let trimmed_ctx = left_context.trim();
    let prefix_str = if trimmed_ctx.is_empty() {
        "。，".to_string()
    } else {
        let chars: Vec<char> = trimmed_ctx.chars().collect();
        let start = chars.len().saturating_sub(48);
        let slice: String = chars[start..].iter().collect();
        if slice.starts_with('。') {
            slice
        } else {
            format!("。{slice}")
        }
    };

    let mut prefix_ids = causal.tokenizer.encode(&prefix_str);
    if prefix_ids.is_empty() {
        prefix_ids.push(causal.tokenizer.bos_token_id());
    }
    let is_open = mode != ScoringMode::ClosedSentence
        || (!trimmed_ctx.is_empty()
            && (raw_input.len() <= 12
                || (scheme == ShuangpinScheme::Full
                    && !raw_input.contains('\'')
                    && chime_phonetics::is_valid_syllable(&raw_input.to_ascii_lowercase()))));
    let eff_closure_weight = if is_open { 0.0 } else { config.closure_weight };

    let boundary_isolated = prefix_str.chars().last().is_some_and(|ch| {
        matches!(
            ch,
            '。' | '，' | '！' | '？' | '；' | '：' | '、' | '”' | '）' | '】' | '》'
        ) || ch.is_whitespace()
    });
    let mut cand_seqs: Vec<Vec<u32>> = Vec::with_capacity(cands.len());
    for cand in cands {
        let seq = if boundary_isolated {
            causal.tokenizer.encode(&cand.text)
        } else {
            let combined = format!("{prefix_str}{}", cand.text);
            let full_ids = causal.tokenizer.encode(&combined);
            if full_ids.len() > prefix_ids.len() && full_ids[..prefix_ids.len()] == prefix_ids[..] {
                full_ids[prefix_ids.len()..].to_vec()
            } else {
                causal.tokenizer.encode(&cand.text)
            }
        };
        cand_seqs.push(seq);
    }

    causal.metal.ensure_prefix_with_logits(&prefix_ids).ok()?;
    let mut lps = Vec::with_capacity(cand_seqs.len());
    for seq in &cand_seqs {
        let lp = causal
            .metal
            .score_candidate_after_prefix(
                prefix_ids.len(),
                seq,
                &causal.closure_token_ids,
                eff_closure_weight,
            )
            .ok()?;
        lps.push(lp);
    }
    Some(lps)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pure_de_di_de_pair_detects_structural_particles_only() {
        assert!(is_pure_de_di_de_pair("开心地笑了起来", "开心的笑了起来"));
        assert!(is_pure_de_di_de_pair(
            "他说得非常有道理",
            "他说的非常有道理"
        ));
        assert!(!is_pure_de_di_de_pair("开心地笑了起来", "开心地笑了起来"));
        assert!(!is_pure_de_di_de_pair("我的眼镜", "我的眼睛"));
        assert!(!is_pure_de_di_de_pair("急得团团转", "记得团团转"));
    }

    #[test]
    fn bidir_judge_encoding_and_delta_centering_match_training_contract() {
        let tokens: Vec<String> = [
            "<bos>", "<unk>", "|", "1", "2", ":", "t", "q", "今", "天", "气", "甜",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let vocab = JudgeTokenizer::Compact(CompactVocab::from_tokens(&tokens));
        let (ids, markers) = encode_bidir_judge_input(&vocab, "今天", "tq", &["天气", "甜气"]);
        assert_eq!(ids[0], 0);
        assert_eq!(markers.len(), 2);
        // Each marker points directly at the `|` token beginning `|{slot+1}:`.
        assert_eq!(ids[markers[0]], 2);
        assert_eq!(ids[markers[1]], 2);
        assert!(markers[1] > markers[0]);

        let deltas = center_judge_deltas(&[3.0, 1.0, 2.0]);
        assert!((deltas[0] - 1.0).abs() < 1e-6);
        assert!((deltas[1] - (-1.0)).abs() < 1e-6);
        assert!(deltas[2].abs() < 1e-6);
    }

    #[test]
    fn min_candidate_chars_gate_blocks_short_phrases_and_migrates_legacy_json() {
        let mk = |text: &str, score: f32| NeuralBeamCandidate {
            text: text.to_owned(),
            score,
            channel_cost: 0.0,
            lm_log_prob: score,
            is_exact: true,
            consumed_bytes: text.len(),
        };
        let cfg = Tier2Config::default();
        assert_eq!(cfg.min_candidate_chars, 4);

        // Single-char, 2-char, and 3-char narrow-margin candidates must NOT escalate by default.
        for (a, b) in [("期", "其"), ("量化", "亮化"), ("输入法", "疏入法")] {
            let cands = [mk(a, -2.0), mk(b, -2.1)];
            assert!(
                !cfg.should_escalate_candidates(&cands),
                "expected short candidate `{a}` to stay on Tier-1"
            );
        }

        // 4-char and longer sentence candidates MUST escalate when margin < threshold.
        let phrase4 = [mk("端侧量化", -2.0), mk("端侧亮化", -2.1)];
        assert!(cfg.should_escalate_candidates(&phrase4));

        // Explicit `min_candidate_chars: 0` disables length gating (ablation/test override).
        let ungated = Tier2Config {
            min_candidate_chars: 0,
            ..cfg
        };
        assert!(ungated.should_escalate_candidates(&[mk("量化", -2.0), mk("亮化", -2.1)]));

        // Legacy serialized configs without `min_candidate_chars` deserialize cleanly to default 4.
        let legacy_json = r#"{"margin_threshold":2.2,"alpha":0.45,"top_k":5,"closure_weight":0.25,"guard_de_di_de":true}"#;
        let parsed: Tier2Config = serde_json::from_str(legacy_json).expect("legacy Tier2Config");
        assert_eq!(parsed.min_candidate_chars, 4);
    }

    #[test]
    fn negative_margin_does_not_escalate_postprocessed_top1() {
        let mk = |text: &str, score: f32| NeuralBeamCandidate {
            text: text.to_owned(),
            score,
            channel_cost: 0.0,
            lm_log_prob: score,
            is_exact: true,
            consumed_bytes: text.len(),
        };
        let cfg = Tier2Config::default();
        // When Tier-1 post-processing promotes `他` over `她` without rewriting raw scores,
        // `cands[0].score < cands[1].score` yields a negative margin; Tier-2 must NOT escalate
        // and revert that promotion.
        let swapped = [
            mk("酷爱运动的他每天坚持晨跑", -35.31),
            mk("酷爱运动的她每天坚持晨跑", -34.69),
        ];
        assert!(!cfg.should_escalate_candidates(&swapped));

        // Zero margin (exact tie) MUST still escalate.
        let tied = [
            mk("酷爱运动的他每天坚持晨跑", -35.0),
            mk("酷爱运动的她每天坚持晨跑", -35.0),
        ];
        assert!(cfg.should_escalate_candidates(&tied));
    }

    #[test]
    fn tensa_reranker_group_encoding_and_linear_head_match_contract() {
        let tokens: Vec<String> = ["<bos>", "<unk>", "今", "天", "t", "q", "气", "甜"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let vocab = JudgeTokenizer::Compact(CompactVocab::from_tokens(&tokens));
        let marker = 99_u32;
        let (ids, slots) =
            encode_tensa_reranker_group(&vocab, 128, 32, marker, "今天", "tq", &["天气", "甜气"]);
        assert_eq!(slots.len(), 2);
        // Layout: [今, 天, marker, t, q, marker(slot0), 天, 气, marker(slot1), 甜, 气]
        assert_eq!(ids[2], marker);
        assert_eq!(ids[slots[0]], marker);
        assert_eq!(ids[slots[1]], marker);
        assert!(slots[1] > slots[0]);

        let head = JudgeScoreHead::Linear {
            w: vec![2.0, -1.0, 0.5],
            b: 0.25,
        };
        assert!((head.score_marker(&[1.0, 3.0, 4.0]) - 1.25).abs() < 1e-6);

        // Truncation keeps at least one marker token per candidate even under tight `max_seq_len`.
        let (tight_ids, tight_slots) = encode_tensa_reranker_group(
            &vocab,
            128,
            6,
            marker,
            "今天今天今天",
            "tqtqtq",
            &["天气", "甜气", "今天"],
        );
        assert!(tight_ids.len() <= 6);
        assert_eq!(tight_slots.len(), 3);
    }
}
