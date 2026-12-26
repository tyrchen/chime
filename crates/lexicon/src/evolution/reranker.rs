//! L2-anchored linear pairwise keyboard reranker training and holdout evaluation
//! (`clade:RFC-121`).

use std::collections::HashMap;

use super::{
    mining::{contains_sensitive_or_noise_pattern, is_cjk_han},
    types::{PersonalRerankerWeights, RERANKER_FEATURE_DIM, RerankerTrainingPair},
};

/// Computes compact 8-dim surface features used by [`PersonalRerankerWeights`].
#[must_use]
#[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
pub fn compute_surface_features(
    surface: &str,
    is_exact: bool,
    is_fuzzy: bool,
    is_abbrev: bool,
    is_typo: bool,
    is_code_switch: bool,
    has_user_habit: bool,
    has_app_affinity: bool,
) -> [f32; RERANKER_FEATURE_DIM] {
    let has_cjk = surface.chars().any(is_cjk_han);
    let has_ascii = surface.bytes().any(|b| b.is_ascii_alphabetic());
    let is_mixed = has_cjk && has_ascii;
    [
        if is_exact { 1.0 } else { 0.0 },
        if is_fuzzy { 1.0 } else { 0.0 },
        if is_abbrev { 1.0 } else { 0.0 },
        if is_typo { 1.0 } else { 0.0 },
        if is_code_switch { 1.0 } else { 0.0 },
        if is_mixed { 1.0 } else { 0.0 },
        if has_user_habit { 1.0 } else { 0.0 },
        if has_app_affinity { 1.0 } else { 0.0 },
    ]
}

fn surface_only_features(surface: &str, has_app: bool) -> [f32; RERANKER_FEATURE_DIM] {
    let has_cjk = surface.chars().any(is_cjk_han);
    let has_ascii = surface.bytes().any(|b| b.is_ascii_alphabetic());
    let is_code_switch = !has_cjk && has_ascii;
    let is_mixed = has_cjk && has_ascii;
    [
        1.0,
        0.0,
        0.0,
        0.0,
        if is_code_switch { 1.0 } else { 0.0 },
        if is_mixed { 1.0 } else { 0.0 },
        1.0,
        if has_app { 1.0 } else { 0.0 },
    ]
}

/// Trains a compact L2-anchored Pairwise Margin Loss keyboard reranker head in pure Rust
/// (`< 50 ms` CPU, `< 50 KB` serialized JSON, `clade:RFC-121` §3.2 Step 1).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn train_personal_reranker(
    pairs: &[RerankerTrainingPair],
    now_secs: u64,
) -> PersonalRerankerWeights {
    let mut weights = PersonalRerankerWeights {
        version: 1,
        updated_secs: now_secs,
        train_pairs: pairs.len(),
        feature_weights: [0.0; RERANKER_FEATURE_DIM],
        app_surface_bias: HashMap::new(),
        reading_surface_bias: HashMap::new(),
    };
    if pairs.is_empty() {
        return weights;
    }

    let margin = 1.0_f32;
    let lr = 0.08_f32;
    let l2_decay = 0.05_f32;

    for _epoch in 0..12 {
        // L2 anchor toward zero so small samples never drift away from global decoder defaults.
        for w in &mut weights.feature_weights {
            *w *= 1.0 - lr * l2_decay;
        }
        for v in weights.app_surface_bias.values_mut() {
            *v *= 1.0 - lr * l2_decay;
        }
        for v in weights.reading_surface_bias.values_mut() {
            *v *= 1.0 - lr * l2_decay;
        }

        for pair in pairs {
            if pair.chosen_surface.trim().is_empty()
                || pair.weight.is_nan()
                || contains_sensitive_or_noise_pattern(&pair.chosen_surface)
            {
                continue;
            }
            let sample_w = pair.weight.clamp(0.5, 4.0);
            let f_pos = surface_only_features(&pair.chosen_surface, !pair.app_bundle_id.is_empty());
            let s_pos = weights.score_candidate_delta(
                &pair.reading,
                &pair.app_bundle_id,
                &pair.chosen_surface,
                f_pos,
            );

            if !pair.rejected_surface.trim().is_empty()
                && pair.rejected_surface != pair.chosen_surface
            {
                let f_neg =
                    surface_only_features(&pair.rejected_surface, !pair.app_bundle_id.is_empty());
                let s_neg = weights.score_candidate_delta(
                    &pair.reading,
                    &pair.app_bundle_id,
                    &pair.rejected_surface,
                    f_neg,
                );
                if (s_pos - s_neg) < margin {
                    let step = lr * sample_w.sqrt();
                    for i in 0..RERANKER_FEATURE_DIM {
                        weights.feature_weights[i] = (weights.feature_weights[i]
                            + step * 0.25 * (f_pos[i] - f_neg[i]))
                            .clamp(-0.6, 0.6);
                    }
                    if !pair.reading.is_empty() {
                        let rk_pos = format!(
                            "{}\t{}",
                            pair.reading.to_ascii_lowercase(),
                            pair.chosen_surface
                        );
                        let rk_neg = format!(
                            "{}\t{}",
                            pair.reading.to_ascii_lowercase(),
                            pair.rejected_surface
                        );
                        let e_pos = weights.reading_surface_bias.entry(rk_pos).or_insert(0.0);
                        *e_pos = (*e_pos + step).clamp(-1.2, 1.2);
                        let e_neg = weights.reading_surface_bias.entry(rk_neg).or_insert(0.0);
                        *e_neg = (*e_neg - step).clamp(-1.2, 1.2);
                    }
                    if !pair.app_bundle_id.is_empty() {
                        let ak_pos = format!("{}\t{}", pair.app_bundle_id, pair.chosen_surface);
                        let ak_neg = format!("{}\t{}", pair.app_bundle_id, pair.rejected_surface);
                        let e_pos = weights.app_surface_bias.entry(ak_pos).or_insert(0.0);
                        *e_pos = (*e_pos + step * 0.7).clamp(-1.2, 1.2);
                        let e_neg = weights.app_surface_bias.entry(ak_neg).or_insert(0.0);
                        *e_neg = (*e_neg - step * 0.7).clamp(-1.2, 1.2);
                    }
                }
            } else {
                // Positive-only reinforcement from verified `typing_samples` (bounded gently).
                let target = 0.35_f32;
                if s_pos < target {
                    let step = lr * 0.35 * sample_w.sqrt();
                    if !pair.app_bundle_id.is_empty() {
                        let ak = format!("{}\t{}", pair.app_bundle_id, pair.chosen_surface);
                        let e = weights.app_surface_bias.entry(ak).or_insert(0.0);
                        *e = (*e + step).clamp(-1.2, 1.2);
                    }
                    if !pair.reading.is_empty() {
                        let rk = format!(
                            "{}\t{}",
                            pair.reading.to_ascii_lowercase(),
                            pair.chosen_surface
                        );
                        let e = weights.reading_surface_bias.entry(rk).or_insert(0.0);
                        *e = (*e + step * 0.5).clamp(-1.2, 1.2);
                    }
                }
            }
        }
    }

    // Prune tiny near-zero entries and cap map sizes so serialized state stays well under 50 KB.
    prune_bias_map(&mut weights.app_surface_bias, 512);
    prune_bias_map(&mut weights.reading_surface_bias, 512);
    weights
}

fn prune_bias_map(map: &mut HashMap<String, f32>, max_entries: usize) {
    map.retain(|_, v| v.abs() >= 0.03);
    if map.len() > max_entries {
        let mut entries: Vec<(String, f32)> = map.drain().collect();
        entries.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
        for (k, v) in entries.into_iter().take(max_entries) {
            map.insert(k, v);
        }
    }
}

/// Evaluates pairwise margin accuracy of `weights` over a held-out list of `(chosen, rejected)`
/// pairs. Returns fraction of pairs where `score(chosen) > score(rejected)` (`0.0..=1.0`).
#[must_use]
pub fn evaluate_personal_reranker_pairs(
    weights: &PersonalRerankerWeights,
    pairs: &[RerankerTrainingPair],
) -> (usize, usize) {
    let mut total = 0usize;
    let mut wins = 0usize;
    for pair in pairs {
        if pair.rejected_surface.is_empty() || pair.rejected_surface == pair.chosen_surface {
            continue;
        }
        total += 1;
        let f_pos = surface_only_features(&pair.chosen_surface, !pair.app_bundle_id.is_empty());
        let f_neg = surface_only_features(&pair.rejected_surface, !pair.app_bundle_id.is_empty());
        let s_pos = weights.score_candidate_delta(
            &pair.reading,
            &pair.app_bundle_id,
            &pair.chosen_surface,
            f_pos,
        );
        let s_neg = weights.score_candidate_delta(
            &pair.reading,
            &pair.app_bundle_id,
            &pair.rejected_surface,
            f_neg,
        );
        if s_pos > s_neg + 1e-4 {
            wins += 1;
        }
    }
    (wins, total)
}
