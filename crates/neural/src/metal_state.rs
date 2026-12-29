//! Native Apple Metal 3.1 resident engine state (base BI-12L model, Multi-LoRA router,
//! `SmartPunct` head, and EAGLE ghost-draft head).

use std::cell::RefCell;

use chime_metal::{MetalBi12lModel, MetalEagleHead, MetalLoraRouterHead, MetalSmartPunctHead};
use half::f16;

use crate::{
    LoraRouting, NeuralError, beam_decoder::MetalBeamBackend, routing::is_clean_ghost_piece,
};

#[derive(Debug)]
pub(crate) struct MetalEngineState {
    pub(crate) model: RefCell<MetalBi12lModel>,
    pub(crate) lora_meta: Vec<(String, f32, LoraRouting)>,
    pub(crate) smart_punct: Option<MetalSmartPunctHead>,
    pub(crate) lora_router: Option<MetalLoraRouterHead>,
    pub(crate) eagle_ghost: Option<MetalEagleHead>,
}

impl MetalEngineState {
    pub(crate) fn compute_lora_scales_with_probs(
        &self,
        app_bundle_id: &str,
        left_context: &str,
        candidate_texts: &[String],
        domain_probs: Option<[f32; 3]>,
    ) -> Vec<f32> {
        let mut raw: Vec<f32> = self
            .lora_meta
            .iter()
            .map(|(_, base_scale, routing)| {
                routing
                    .effective_scale_with_probs(
                        *base_scale,
                        app_bundle_id,
                        left_context,
                        candidate_texts,
                        domain_probs,
                    )
                    .clamp(0.0, 0.80)
            })
            .collect();
        let total: f32 = raw.iter().copied().sum();
        if total > 0.90 {
            let norm_factor = 0.90 / total;
            for s in &mut raw {
                *s *= norm_factor;
            }
        }
        raw
    }

    pub(crate) fn draft_eagle_phrase(
        &self,
        prompt_ids: &[u32],
        h_seq: &[f16],
        vocab_tokens: &[String],
    ) -> Option<String> {
        const MIN_FIRST_PROB: f32 = 0.12;
        const MIN_STEP_PROB: f32 = 0.20;
        const MIN_AVG_PROB: f32 = 0.18;
        const MAX_EXTRA_STEPS: usize = 3;
        const MAX_CHARS: usize = 10;

        let eagle = self.eagle_ghost.as_ref()?;
        let mut model = self.model.borrow_mut();
        let d = model.config().hidden_size;
        let seq_len = h_seq.len() / d.max(1);
        if seq_len < 2 || prompt_ids.len() < 2 {
            return None;
        }
        let h_last = &h_seq[(seq_len - 1) * d..seq_len * d];
        let (first_tid, p0) = model.lm_head_top1_from_hidden(h_last).ok()?;
        if p0 < MIN_FIRST_PROB {
            return None;
        }
        let first_piece = vocab_tokens.get(first_tid as usize)?;
        if !is_clean_ghost_piece(first_piece) {
            return None;
        }

        let mut drafted_ids = vec![first_tid];
        let mut out = first_piece.clone();
        let mut prob_sum = p0;

        let mut init_toks: Vec<u32> = Vec::with_capacity(prompt_ids.len());
        init_toks.extend_from_slice(&prompt_ids[1..]);
        init_toks.push(first_tid);
        let mut pending_h: Vec<f16> = h_seq.to_vec();
        let mut pending_toks: Vec<u32> = init_toks;
        let mut kv_offset = 0usize;

        for _ in 0..MAX_EXTRA_STEPS {
            if out.chars().count() >= MAX_CHARS {
                break;
            }
            let step_len = pending_toks.len();
            let Ok(h_new) = model.step_eagle_draft(eagle, &pending_h, &pending_toks, kv_offset)
            else {
                break;
            };
            kv_offset += step_len;
            let Ok((nxt_tid, p_step)) = model.lm_head_top1_from_hidden(&h_new) else {
                break;
            };
            if p_step < MIN_STEP_PROB || drafted_ids.contains(&nxt_tid) {
                break;
            }
            let Some(piece) = vocab_tokens.get(nxt_tid as usize) else {
                break;
            };
            if !is_clean_ghost_piece(piece) {
                break;
            }
            if out.chars().count() + piece.chars().count() > MAX_CHARS {
                break;
            }
            out.push_str(piece);
            drafted_ids.push(nxt_tid);
            prob_sum += p_step;
            pending_h = h_new;
            pending_toks = vec![nxt_tid];
        }

        let avg_prob = prob_sum / f32::from(u16::try_from(drafted_ids.len()).unwrap_or(1));
        if out.chars().count() >= 2 && avg_prob >= MIN_AVG_PROB {
            Some(out)
        } else {
            None
        }
    }
}

impl MetalEngineState {
    pub(crate) fn beam_backend(&self) -> MetalBeamBackend<'_> {
        MetalBeamBackend(&self.model)
    }

    pub(crate) fn lora_count(&self) -> usize {
        self.lora_meta.len()
    }

    pub(crate) fn ensure_prefix_cached_with_scales(
        &self,
        prefix_ids: &[u32],
        lora_scales: &[f32],
    ) -> Result<(), NeuralError> {
        Ok(self
            .model
            .borrow_mut()
            .ensure_prefix_cached_with_scales(prefix_ids, lora_scales)?)
    }

    pub(crate) fn score_candidates_with_closure(
        &self,
        cands: &[Vec<u32>],
        lora_scales: &[f32],
        closure_token_ids: &[u32],
        closure_weight: f32,
    ) -> Result<Vec<f32>, NeuralError> {
        Ok(self
            .model
            .borrow_mut()
            .score_candidates_with_closure_and_scales(
                cands,
                lora_scales,
                closure_token_ids,
                closure_weight,
            )?)
    }

    pub(crate) fn score_sequence_token_logprobs(
        &self,
        token_ids: &[u32],
        lora_scales: &[f32],
    ) -> Result<Vec<f32>, NeuralError> {
        Ok(self
            .model
            .borrow_mut()
            .score_sequence_token_logprobs_and_scales(token_ids, lora_scales)?)
    }
}
