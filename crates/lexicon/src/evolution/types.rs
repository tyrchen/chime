//! Schema constants and serializable DTOs for `RFC-121` nightly personalization evolution.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

/// Schema/migration version for `RFC-121` personalization tables (`personal_confusion_map`,
/// `daily_evolution_reports`, `personal_reranker_state`).
///
/// - v2: tightened CJK/ASCII structural plausibility on mined edits.
/// - v3: purged noisy unanchored `cross_modal_voice_keyboard` pairs, added `user_manual_edit`
///   in-field diff capture and `<word> <n>` numeral-slot template generalization.
pub const PERSONALIZATION_SCHEMA_VERSION: u32 = 3;

/// Minimum interval (24 hours) between automatic nightly personalization runs.
pub const NIGHTLY_EVOLUTION_INTERVAL_SECS: u64 = 24 * 60 * 60;

/// Maximum time window (15 seconds) for unanchored short cross-modal `voice -> keyboard`
/// alignment (e.g. `"哭得。"` immediately followed by typing `"CUDA"`).
pub const CROSS_MODAL_WINDOW_MS: i64 = 15_000;

/// Number of linear candidate features scored by [`PersonalRerankerWeights`].
pub const RERANKER_FEATURE_DIM: usize = 8;

/// One verified personal acoustic or spelling confusion mapping (`slip -> canonical`).
///
/// Runtime application is strictly tiered (`clade:RFC-121` §3.1):
/// - `confirm_count == 1`: soft retrieval bias (`HotwordBiasTrie` + Pass-2 `[CTX]`).
/// - `confirm_count >= 2`: deterministic direct repair for OOV, multi-token, or CJK slips (never
///   blindly overwrites standalone common English words).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersonalConfusionEntry {
    /// Normalized lookup key (lowercased ASCII with collapsed spaces, or trimmed CJK).
    pub slip_norm: String,
    /// Original representative surface form of the ASR/input slip (`"F C"`, `"Get Up"`, `"哭得"`).
    pub slip_raw: String,
    /// Verified user-intended canonical surface (`"RFC"`, `"GitHub"`, `"CUDA"`).
    pub canonical: String,
    /// Comma-separated context tags (e.g. app bundle IDs or domain hints).
    #[serde(default)]
    pub context_tags: String,
    /// Number of independent user confirmations.
    pub confirm_count: u32,
    /// Confidence in `[0.0, 1.0]`.
    pub confidence: f32,
    /// Provenance (`"cross_modal_edit"`, `"voice_repair"`, `"keyboard_repair"`, `"manual"`, ...).
    #[serde(default)]
    pub source: String,
    /// Last observation UNIX timestamp (seconds).
    pub last_seen_secs: u64,
    /// User-controllable toggle (`false` disables without deleting history).
    #[serde(default = "default_true")]
    pub enabled: bool,
}

const fn default_true() -> bool {
    true
}

impl PersonalConfusionEntry {
    /// Returns `true` when this entry qualifies for deterministic post-Pass-2 direct repair
    /// rather than soft RAG/Hotword biasing only.
    ///
    /// Common standalone English OR Chinese dictionary words (`common_in_dict == true`, e.g.
    /// `"time"`, `"讲话"`, `"经营"`) are NEVER blindly overwritten directly; they receive
    /// top-priority Pass-1/Pass-2 contextual biasing instead.
    #[must_use]
    pub fn is_direct_repair_eligible(&self, common_in_dict: bool) -> bool {
        if !self.enabled || self.confirm_count < 2 {
            return false;
        }
        let is_multi_token_ascii = self.slip_norm.is_ascii() && self.slip_norm.contains(' ');
        !common_in_dict || is_multi_token_ascii
    }
}

/// Raw `input_timeline` row projected for offline implicit edit mining.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TimelineEventRecord {
    /// Row ID in `input_timeline`.
    pub id: i64,
    /// Event timestamp in UNIX milliseconds.
    pub created_ms: i64,
    /// Modality (`"voice"`, `"keyboard"`, `"voice_repair"`, `"keyboard_repair"`, ...).
    pub modality: String,
    /// Host application bundle ID.
    pub app_bundle_id: String,
    /// Committed text.
    pub text: String,
    /// Previous text before repair (populated on `*_repair`).
    pub diff_old: String,
    /// Repaired text (populated on `*_repair`).
    pub diff_new: String,
    /// Linked `voice_debug_log.id` (`0` if keyboard-only).
    pub voice_log_id: i64,
}

/// One mined implicit supervision triple extracted from local user history.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MinedImplicitEdit {
    /// Erroneous or rejected surface span.
    pub slip: String,
    /// Verified user-preferred canonical surface span.
    pub canonical: String,
    /// Host application bundle ID where the correction occurred.
    pub app_bundle_id: String,
    /// Brief left context preceding the correction (sanitized).
    pub left_context: String,
    /// Provenance category (`"cross_modal_voice_keyboard"`, `"voice_repair"`, `"keyboard_repair"`,
    /// `"negative_feedback"`).
    pub source: String,
    /// Event timestamp in UNIX seconds.
    pub timestamp_secs: u64,
    /// Plausibility score in `[0.0, 1.0]`.
    pub plausibility: f32,
    /// Recommended confirmation weight (`2` for explicit in-field `user_manual_edit`, `1` for
    /// heuristic cross-modal / repair signals).
    #[serde(default = "default_confirm_weight")]
    pub confirm_weight: u32,
}

const fn default_confirm_weight() -> u32 {
    1
}

/// Compact L2-anchored personal keyboard reranker (`< 50 KB`, CPU training `< 50 ms`,
/// `clade:RFC-121` §3.2 Step 1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersonalRerankerWeights {
    /// Format version (`1`).
    pub version: u32,
    /// Last training UNIX timestamp (seconds).
    pub updated_secs: u64,
    /// Number of pairwise supervision triples used during the last training pass.
    pub train_pairs: usize,
    /// Bounded L2-anchored linear feature deltas (`[exact, fuzzy, abbrev, typo, code_switch,
    /// mixed_cjk_en, has_user_habit, app_affinity_hit]`).
    pub feature_weights: [f32; RERANKER_FEATURE_DIM],
    /// Per-`(app_bundle_id, surface)` residual log-prob bias (`"bundle\tsurface" -> delta`).
    #[serde(default)]
    pub app_surface_bias: HashMap<String, f32>,
    /// Per-`(reading, surface)` residual log-prob bias (`"reading\tsurface" -> delta`).
    #[serde(default)]
    pub reading_surface_bias: HashMap<String, f32>,
}

impl Default for PersonalRerankerWeights {
    fn default() -> Self {
        Self {
            version: 1,
            updated_secs: 0,
            train_pairs: 0,
            feature_weights: [0.0; RERANKER_FEATURE_DIM],
            app_surface_bias: HashMap::new(),
            reading_surface_bias: HashMap::new(),
        }
    }
}

impl PersonalRerankerWeights {
    /// Returns `true` if no personal weights have been trained yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.train_pairs == 0
            && self.app_surface_bias.is_empty()
            && self.reading_surface_bias.is_empty()
            && self.feature_weights.iter().all(|w| w.abs() < 1e-6)
    }

    /// Computes the bounded additive log-probability score delta in `[-1.5, +1.5]` for a keyboard
    /// candidate.
    #[must_use]
    pub fn score_candidate_delta(
        &self,
        raw_keys: &str,
        app_bundle_id: &str,
        surface: &str,
        features: [f32; RERANKER_FEATURE_DIM],
    ) -> f32 {
        if self.is_empty() {
            return 0.0;
        }
        let mut delta = 0.0_f32;
        for (&w, &f) in self.feature_weights.iter().zip(features.iter()) {
            if w.is_finite() && f.is_finite() {
                delta += w * f;
            }
        }
        if !app_bundle_id.is_empty() {
            let app_key = format!("{app_bundle_id}\t{surface}");
            if let Some(&bias) = self.app_surface_bias.get(&app_key)
                && bias.is_finite()
            {
                delta += bias;
            }
        }
        let global_key = format!("*\t{surface}");
        if let Some(&bias) = self.app_surface_bias.get(&global_key)
            && bias.is_finite()
        {
            delta += bias * 0.5;
        }
        if !raw_keys.is_empty() {
            let reading_key = format!("{}\t{surface}", raw_keys.to_ascii_lowercase());
            if let Some(&bias) = self.reading_surface_bias.get(&reading_key)
                && bias.is_finite()
            {
                delta += bias;
            }
        }
        if delta.is_finite() {
            delta.clamp(-1.5, 1.5)
        } else {
            0.0
        }
    }
}

/// Pairwise supervision sample for [`train_personal_reranker`].
#[derive(Debug, Clone, PartialEq)]
pub struct RerankerTrainingPair {
    /// Raw keystroke reading (lowercased ASCII).
    pub reading: String,
    /// Host application bundle ID (may be empty).
    pub app_bundle_id: String,
    /// User-chosen surface string.
    pub chosen_surface: String,
    /// Rejected top-1 surface string (may be empty for pure positive frequency reinforcement).
    pub rejected_surface: String,
    /// Weight / repetition count.
    pub weight: f32,
}

/// Transparent daily evolution report stored in `daily_evolution_reports` and displayed in
/// Settings -> Personal Evolution (`clade:RFC-121` §5.3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct DailyEvolutionReport {
    /// Local calendar day label (`"YYYY-MM-DD"` or UTC day key).
    pub day_key: String,
    /// UNIX timestamp (seconds) when this evolution run completed.
    pub created_secs: u64,
    /// Total implicit edits mined from timeline & feedback logs.
    pub mined_edits: usize,
    /// Active consolidated entities after entity consolidation.
    pub new_entities: usize,
    /// Newly created entries in `personal_confusion_map`.
    pub confusion_added: usize,
    /// Existing confusion entries whose confirmation count increased.
    pub confusion_confirmed: usize,
    /// Whether the resident local `Qwen3-1.7B` batch review ran.
    pub llm_reviewed: bool,
    /// Multi-word proper nouns / phrases discovered by the nightly review agent.
    #[serde(default)]
    pub llm_discovered_phrases: Vec<String>,
    /// Failure attribution counts (`acoustic_proper_noun`, `homophone_selection`, `over_rewrite`,
    /// `keyboard_ranking`).
    #[serde(default)]
    pub failure_breakdown: HashMap<String, usize>,
    /// Whether the personal keyboard reranker head was trained.
    pub reranker_trained: bool,
    /// Number of pairwise samples used for the keyboard reranker.
    pub reranker_pairs: usize,
    /// Whether the `BI-12L` top-4-layer `r=4` Micro-LoRA was trained.
    pub lora_trained: bool,
    /// Number of `AdamW` steps executed for Micro-LoRA.
    pub lora_steps: usize,
    /// Average training loss before Micro-LoRA update.
    pub lora_loss_before: f32,
    /// Average training loss after Micro-LoRA update.
    pub lora_loss_after: f32,
    /// Whether the 60-case general canary zero-regression gate passed.
    pub canary_passed: bool,
    /// Canary score summary (e.g. `"60/60"`).
    pub canary_score: String,
    /// Measured personal holdout accuracy / margin gain (`>= 0.0` required).
    pub personal_gain: f32,
    /// Whether the challenger artifacts were atomically promoted to active state.
    pub promoted: bool,
    /// Optional rejection explanation if shadow dual-gate blocked promotion.
    #[serde(default)]
    pub rejection_reason: Option<String>,
    /// Human-readable bullet summary for the Settings UI and CLI.
    #[serde(default)]
    pub highlights: Vec<String>,
}
