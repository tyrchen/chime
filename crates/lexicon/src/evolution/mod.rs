//! End-to-end local personalization data structures, implicit edit mining,
//! personal acoustic confusion graph, and L2-anchored pairwise keyboard reranker
//! (`clade:RFC-121`).
//!
//! 100% offline, pure Rust, zero Python, zero cloud uploads.

mod mining;
mod reranker;
#[cfg(test)]
mod tests;
mod types;

pub use self::{
    mining::{
        acoustic_plausibility, ascii_levenshtein, contains_sensitive_or_noise_pattern,
        decompose_word_numeral_phrase, extract_in_field_manual_edits, extract_minimal_diff_span,
        is_cjk_han, is_safe_confusion_pair, is_template_confusion_slip, mine_implicit_edits,
        normalize_confusion_slip, parse_numeral_slot_token, synthesize_numeral_slot_template,
    },
    reranker::{
        compute_surface_features, evaluate_personal_reranker_pairs, train_personal_reranker,
    },
    types::{
        CROSS_MODAL_WINDOW_MS, DailyEvolutionReport, MinedImplicitEdit,
        NIGHTLY_EVOLUTION_INTERVAL_SECS, PERSONALIZATION_SCHEMA_VERSION, PersonalConfusionEntry,
        PersonalRerankerWeights, RERANKER_FEATURE_DIM, RerankerTrainingPair, TimelineEventRecord,
    },
};
