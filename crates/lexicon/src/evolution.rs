//! End-to-end local personalization data structures, implicit edit mining,
//! personal acoustic confusion graph, and L2-anchored pairwise keyboard reranker
//! (`clade:RFC-121`).
//!
//! 100% offline, pure Rust, zero Python, zero cloud uploads.

use std::collections::{HashMap, HashSet};

use pinyin::ToPinyinMulti;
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
        for (w, f) in self.feature_weights.iter().zip(features.iter()) {
            delta += w * f;
        }
        if !app_bundle_id.is_empty() {
            let app_key = format!("{app_bundle_id}\t{surface}");
            if let Some(&bias) = self.app_surface_bias.get(&app_key) {
                delta += bias;
            }
        }
        let global_key = format!("*\t{surface}");
        if let Some(&bias) = self.app_surface_bias.get(&global_key) {
            delta += bias * 0.5;
        }
        if !raw_keys.is_empty() {
            let reading_key = format!("{}\t{surface}", raw_keys.to_ascii_lowercase());
            if let Some(&bias) = self.reading_surface_bias.get(&reading_key) {
                delta += bias;
            }
        }
        delta.clamp(-1.5, 1.5)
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

/// Parses a spoken English, Chinese, or Arabic numeral token into its canonical Arabic digit
/// string (`"one"` / `"一"` / `"1"` -> `"1"`, `"two"` / `"二"` / `"两"` / `"2"` -> `"2"`, …).
#[must_use]
pub fn parse_numeral_slot_token(tok: &str) -> Option<String> {
    let trimmed = tok.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.len() <= 3 && trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return Some(trimmed.to_string());
    }
    let lower = trimmed.to_ascii_lowercase();
    let mapped = match lower.as_str() {
        "zero" | "零" | "〇" => "0",
        "one" | "first" | "一" | "壹" => "1",
        "two" | "second" | "二" | "两" | "貳" | "贰" => "2",
        "three" | "third" | "三" | "叁" => "3",
        "four" | "fourth" | "四" => "4",
        "five" | "fifth" | "五" => "5",
        "six" | "sixth" | "六" => "6",
        "seven" | "seventh" | "七" => "7",
        "eight" | "eighth" | "八" => "8",
        "nine" | "ninth" | "九" => "9",
        "ten" | "tenth" | "十" => "10",
        "eleven" | "十一" => "11",
        "twelve" | "十二" => "12",
        _ => return None,
    };
    Some(mapped.to_string())
}

/// Decomposes a `<word><space?><numeral>` phrase (e.g. `"face one"`, `"Face Two"`, `"phase 1"`,
/// `"Face六"`, `"face一"`) into `(word_stem, canonical_digit)`.
#[must_use]
pub fn decompose_word_numeral_phrase(raw: &str) -> Option<(String, String)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let parts: Vec<&str> = trimmed.split_whitespace().collect();
    if parts.len() == 2 {
        let stem = parts[0];
        if (2..=20).contains(&stem.len())
            && stem.bytes().all(|b| b.is_ascii_alphabetic())
            && let Some(num) = parse_numeral_slot_token(parts[1])
        {
            return Some((stem.to_string(), num));
        }
        return None;
    }
    if parts.len() == 1 {
        // Handle attached ASCII+digit (`Face1`, `phase2`) or ASCII+CJK numeral (`Face六`,
        // `face一`).
        let alpha_end = trimmed
            .char_indices()
            .find(|(_, c)| !c.is_ascii_alphabetic())
            .map(|(i, _)| i)?;
        let stem = &trimmed[..alpha_end];
        let tail = &trimmed[alpha_end..];
        if (2..=20).contains(&stem.len())
            && !tail.is_empty()
            && let Some(num) = parse_numeral_slot_token(tail)
        {
            return Some((stem.to_string(), num));
        }
    }
    None
}

/// Returns `true` when `slip_norm` is a generalized numeral-slot confusion template
/// (e.g. `"face <n>"`).
#[must_use]
pub fn is_template_confusion_slip(slip_norm: &str) -> bool {
    slip_norm.ends_with(" <n>") && slip_norm.len() >= 6
}

/// When a verified confusion pair maps `<slip_stem> <num> -> <canon_stem> <num>` with matching
/// numeral value and phonetically plausible stems (e.g. `"face one" -> "phase 1"`,
/// `"Face Two" -> "Phase 2"`, `"Face六" -> "Phase 6"`), synthesizes the generalized slot template
/// `("face <n>", "phase <n>")` that automatically generalizes across all numerals while NEVER
/// matching non-numeric phrases like `"Hugging Face"` or `"Face ID"`.
#[must_use]
pub fn synthesize_numeral_slot_template(
    slip_raw: &str,
    canonical: &str,
) -> Option<(String, String)> {
    let (s_stem, s_num) = decompose_word_numeral_phrase(slip_raw)?;
    let (c_stem, c_num) = decompose_word_numeral_phrase(canonical)?;
    if s_num != c_num || s_stem.eq_ignore_ascii_case(&c_stem) {
        return None;
    }
    if acoustic_plausibility(&s_stem, &c_stem) < 0.55 {
        return None;
    }
    Some((
        format!("{} <n>", s_stem.to_ascii_lowercase()),
        format!("{c_stem} <n>"),
    ))
}

/// Extracts exact, anchored manual user edits `(old_span, new_span)` when the user modifies a
/// recently committed voice utterance `voice_text` directly inside an active text field
/// (`observed_field`, e.g. from `AXValue` or `IMKTextInput.attributedSubstring`).
///
/// Works identically for English typing (`face one -> phase 1`, `face two -> phase 2`), Chinese
/// typing (`受精体 -> 瘦金体`), cursor back-edits, and copy-paste replacements while maintaining
/// near-zero false positives via >= 4-char shared context anchoring.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn extract_in_field_manual_edits(
    voice_text: &str,
    observed_field: &str,
) -> Vec<(String, String)> {
    let v_trim = voice_text.trim();
    let s_trim = observed_field.trim();
    if v_trim.chars().count() < 4 || s_trim.chars().count() < 4 || s_trim.contains(v_trim) {
        return Vec::new();
    }

    let mut edits: Vec<(String, String)> = Vec::new();
    let mut seen: HashSet<(String, String)> = HashSet::new();

    // Split into clause-level chunks so multi-sentence edits anchor tightly.
    let clauses: Vec<&str> = v_trim
        .split(['。', '！', '？', '\n'])
        .map(str::trim)
        .filter(|c| c.chars().count() >= 4)
        .collect();
    let probe_clauses: Vec<&str> = if clauses.is_empty() {
        vec![v_trim]
    } else {
        clauses
    };

    for clause in probe_clauses {
        if s_trim.contains(clause) {
            continue;
        }
        let c_chars: Vec<char> = clause.chars().collect();
        let s_chars: Vec<char> = s_trim.chars().collect();
        if c_chars.len() < 6 || s_chars.len() < 4 {
            continue;
        }
        // Locate a shared 4-char anchor from the start or end of `clause` inside `s_trim`.
        let mut matched_window: Option<&[char]> = None;
        let left_anchor_len = 4.min(c_chars.len());
        let left_anchor = &c_chars[..left_anchor_len];
        if let Some(pos) = find_char_subslice(&s_chars, left_anchor) {
            let max_end = (pos + c_chars.len() + 24).min(s_chars.len());
            // Clamp at the next sentence terminator when scanning a multi-sentence buffer so
            // subsequent sentences (`。然后继续。`) never leak into the edited clause window.
            let clause_end = s_chars[pos + left_anchor_len..max_end]
                .iter()
                .position(|&ch| matches!(ch, '。' | '！' | '？' | '\n'))
                .map_or(max_end, |rel| pos + left_anchor_len + rel);
            // Tighten right end using a 3-char suffix anchor when available.
            let end_idx = if c_chars.len() >= 8 {
                let right_anchor = &c_chars[c_chars.len() - 3..];
                find_char_subslice(&s_chars[pos + left_anchor_len..clause_end], right_anchor)
                    .map_or(clause_end, |rel| pos + left_anchor_len + rel + 3)
            } else {
                clause_end
            };
            matched_window = Some(&s_chars[pos..end_idx]);
        } else if c_chars.len() >= 8 {
            let right_anchor = &c_chars[c_chars.len() - 4..];
            if let Some(rpos) = find_char_subslice(&s_chars, right_anchor) {
                let start_idx = rpos.saturating_sub(c_chars.len() + 16);
                matched_window = Some(&s_chars[start_idx..rpos + 4]);
            }
        }

        let Some(win_chars) = matched_window else {
            continue;
        };
        let win_str: String = win_chars.iter().collect();
        for (old_span, new_span) in extract_multi_span_diffs(clause, &win_str) {
            // Block mid-backspace transient prefix truncations (`fly -> fl`, `record -> rec`) so
            // 2-second AX polling never logs half-deleted words while the user is still typing.
            if old_span.is_ascii()
                && new_span.is_ascii()
                && new_span.len() < old_span.len()
                && new_span.len() <= 3
                && old_span
                    .to_ascii_lowercase()
                    .starts_with(&new_span.to_ascii_lowercase())
            {
                continue;
            }
            if !is_safe_confusion_pair(&old_span, &new_span) {
                continue;
            }
            let plausible = pair_passes_structural_plausibility(&old_span, &new_span)
                || synthesize_numeral_slot_template(&old_span, &new_span).is_some();
            if !plausible {
                continue;
            }
            let key = (normalize_confusion_slip(&old_span), new_span.clone());
            if seen.insert(key) {
                edits.push((old_span, new_span));
            }
        }
    }
    edits
}

fn find_char_subslice(haystack: &[char], needle: &[char]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Tokenizes a mixed CJK/English string into atomic tokens (each CJK char or ASCII word/number)
/// for multi-span minimal diffing (`"face one, face two"` vs `"phase 1, phase 2"`).
fn tokenize_for_diff(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur_ascii = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            cur_ascii.push(ch);
        } else {
            if !cur_ascii.is_empty() {
                out.push(std::mem::take(&mut cur_ascii));
            }
            if is_cjk_han(ch) {
                out.push(ch.to_string());
            }
        }
    }
    if !cur_ascii.is_empty() {
        out.push(cur_ascii);
    }
    out
}

fn join_diff_tokens(tokens: &[String]) -> String {
    let mut out = String::new();
    for tok in tokens {
        if !out.is_empty()
            && out
                .bytes()
                .last()
                .is_some_and(|b| b.is_ascii_alphanumeric())
            && tok
                .bytes()
                .next()
                .is_some_and(|b| b.is_ascii_alphanumeric())
        {
            out.push(' ');
        }
        out.push_str(tok);
    }
    out
}

/// Computes token-level LCS alignment between `old_text` and `new_text` and emits all concise
/// differing spans (`1..=3` tokens on each side, e.g. `("face one", "phase 1")` AND
/// `("face two", "phase 2")` from the same sentence).
fn extract_multi_span_diffs(old_text: &str, new_text: &str) -> Vec<(String, String)> {
    let old_toks = tokenize_for_diff(old_text);
    let new_toks = tokenize_for_diff(new_text);
    let old_len = old_toks.len();
    let new_len = new_toks.len();
    if old_len == 0 || new_len == 0 || old_len > 96 || new_len > 96 {
        return Vec::new();
    }

    // Standard DP LCS table.
    let mut dp = vec![vec![0u16; new_len + 1]; old_len + 1];
    for i in (0..old_len).rev() {
        for j in (0..new_len).rev() {
            dp[i][j] = if old_toks[i] == new_toks[j] {
                dp[i + 1][j + 1] + 1
            } else {
                dp[i + 1][j].max(dp[i][j + 1])
            };
        }
    }
    // Require substantial shared sentence overlap (>= 50% of shorter side) so we only diff
    // genuine in-place edits, never two unrelated sentences.
    let lcs_len = usize::from(dp[0][0]);
    if lcs_len < 3 || lcs_len * 2 < old_len.min(new_len) {
        return Vec::new();
    }

    let mut spans = Vec::new();
    let mut i = 0usize;
    let mut j = 0usize;
    while i < old_len && j < new_len {
        if old_toks[i] == new_toks[j] {
            i += 1;
            j += 1;
            continue;
        }
        let i0 = i;
        let j0 = j;
        if dp[i][j] == 0 {
            // Trailing edit at the very end of the sentence (`...出现 face one, face two` ->
            // `...出现 phase 1, phase 2`): consume both remaining tails together.
            i = old_len;
            j = new_len;
        } else {
            while i < old_len && j < new_len && old_toks[i] != new_toks[j] {
                if dp[i + 1][j] == dp[i][j] {
                    i += 1;
                } else if dp[i][j + 1] == dp[i][j] {
                    j += 1;
                } else {
                    i += 1;
                    j += 1;
                }
            }
        }
        let old_slice = &old_toks[i0..i];
        let new_slice = &new_toks[j0..j];
        if !old_slice.is_empty()
            && !new_slice.is_empty()
            && old_slice.len() <= 3
            && new_slice.len() <= 3
        {
            let old_s = join_diff_tokens(old_slice);
            let new_s = join_diff_tokens(new_slice);
            if old_s != new_s {
                spans.push((old_s, new_s));
            }
        }
        // Special case: user edited `"face one face two"` -> `"phase 1 phase 2"` (4 tokens
        // back-to-back).
        else if old_slice.len() == 4 && new_slice.len() == 4 {
            for chunk_idx in [0usize, 2usize] {
                let old_s = join_diff_tokens(&old_slice[chunk_idx..chunk_idx + 2]);
                let new_s = join_diff_tokens(&new_slice[chunk_idx..chunk_idx + 2]);
                if old_s != new_s {
                    spans.push((old_s, new_s));
                }
            }
        }
    }
    spans
}

/// Normalizes a slip token/phrase into its canonical confusion-map lookup key.
#[must_use]
pub fn normalize_confusion_slip(raw: &str) -> String {
    let trimmed = raw.trim().trim_matches(|c: char| {
        matches!(
            c,
            '"' | '\''
                | '“'
                | '”'
                | '‘'
                | '’'
                | '.'
                | ','
                | '!'
                | '?'
                | ';'
                | ':'
                | '，'
                | '。'
                | '！'
                | '？'
                | '；'
                | '：'
                | '、'
                | '('
                | ')'
                | '（'
                | '）'
                | '['
                | ']'
                | '【'
                | '】'
        )
    });
    let mut out = String::with_capacity(trimmed.len());
    let mut prev_space = false;
    for ch in trimmed.chars() {
        if ch.is_whitespace() {
            if !prev_space && !out.is_empty() {
                out.push(' ');
                prev_space = true;
            }
        } else {
            prev_space = false;
            if ch.is_ascii() {
                out.push(ch.to_ascii_lowercase());
            } else {
                out.push(ch);
            }
        }
    }
    out.trim_end().to_string()
}

/// Returns `true` if `ch` is a CJK Unified Ideograph.
#[must_use]
pub fn is_cjk_han(ch: char) -> bool {
    matches!(ch, '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}')
}

/// Returns `true` when `text` looks like a secret, credential, URL, file path, or long numeric
/// identifier that must NEVER enter local personalization or training.
#[must_use]
pub fn contains_sensitive_or_noise_pattern(text: &str) -> bool {
    let t = text.trim();
    if t.is_empty() {
        return true;
    }
    let lower = t.to_ascii_lowercase();
    for prefix in [
        "sk-",
        "ghp_",
        "gho_",
        "github_pat_",
        "akia",
        "xoxb-",
        "xoxp-",
        "bearer ",
        "http://",
        "https://",
        "ssh-rsa",
        "ssh-ed25519",
        "/users/",
        "/tmp/",
        "~/",
    ] {
        if lower.contains(prefix) {
            return true;
        }
    }
    if t.contains('@') && t.contains('.') && !t.contains(' ') {
        return true;
    }
    // Reject 6+ consecutive digits (OTP / phone / credit card / ID).
    let mut digit_run = 0usize;
    for ch in t.chars() {
        if ch.is_ascii_digit() {
            digit_run += 1;
            if digit_run >= 6 {
                return true;
            }
        } else {
            digit_run = 0;
        }
    }
    // Reject 7+ char hex hashes (`28e05dc`, `f068aaf`).
    t.len() >= 7
        && t.bytes().all(|b| b.is_ascii_hexdigit())
        && t.bytes().any(|b| b.is_ascii_digit())
        && t.bytes().any(|b| b.is_ascii_alphabetic())
}

/// Returns `true` if `(slip_raw, canonical)` is a safe, non-sensitive, non-trivial confusion pair.
#[must_use]
pub fn is_safe_confusion_pair(slip_raw: &str, canonical: &str) -> bool {
    const STOP_SLIPS: &[&str] = &[
        "的", "了", "是", "在", "我", "你", "他", "她", "它", "这", "那", "有", "没", "就", "都",
        "和", "与", "很", "会", "能", "啊", "呃", "嗯", "哦", "吧", "呢", "吗", "a", "i", "an",
        "the", "and", "or", "to", "of", "in", "on", "at", "is", "it", "be", "we", "he", "no", "ok",
        "yes", "for", "not", "but",
    ];
    let slip_norm = normalize_confusion_slip(slip_raw);
    let canon = canonical.trim();
    if slip_norm.is_empty() || canon.is_empty() {
        return false;
    }
    if slip_raw.trim() == canon {
        return false;
    }
    if contains_sensitive_or_noise_pattern(&slip_norm) || contains_sensitive_or_noise_pattern(canon)
    {
        return false;
    }
    let slip_chars = slip_norm.chars().count();
    let canon_chars = canon.chars().count();
    if !(2..=24).contains(&slip_chars) || !(2..=32).contains(&canon_chars) {
        return false;
    }
    if STOP_SLIPS.contains(&slip_norm.as_str()) {
        return false;
    }
    // Reject pure digits / punctuation.
    if !slip_norm
        .chars()
        .any(|c| c.is_ascii_alphabetic() || is_cjk_han(c))
        || !canon
            .chars()
            .any(|c| c.is_ascii_alphabetic() || is_cjk_han(c))
    {
        return false;
    }
    true
}

/// Computes ASCII Levenshtein edit distance on short normalized strings.
#[must_use]
pub fn ascii_levenshtein(a: &str, b: &str) -> usize {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.is_empty() {
        return bb.len();
    }
    if bb.is_empty() {
        return ab.len();
    }
    let mut prev: Vec<usize> = (0..=bb.len()).collect();
    let mut curr = vec![0usize; bb.len() + 1];
    for (i, &ca) in ab.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in bb.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[bb.len()]
}

fn cjk_to_plain_pinyin_concat(s: &str) -> String {
    let mut out = String::new();
    for ch in s.chars() {
        if is_cjk_han(ch) {
            if let Some(py) = ch
                .to_pinyin_multi()
                .and_then(|m| m.into_iter().next())
                .map(pinyin::Pinyin::plain)
            {
                out.push_str(py);
            }
        } else if ch.is_ascii_alphabetic() {
            out.push(ch.to_ascii_lowercase());
        }
    }
    out
}

fn phonetic_consonant_skeleton(ascii_lower: &str) -> String {
    let mut folded = String::with_capacity(ascii_lower.len());
    let bytes = ascii_lower.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if !b.is_ascii_alphabetic() {
            i += 1;
            continue;
        }
        // Fold digraphs & voicing pairs (`ph->f`, `ch/sh/zh/j/q->c`, `c/k/g/q->k`, `b/p->p`,
        // `d/t->t`, `v/f/w->f`, `l/r/n->l`, `s/z/x->s`).
        let mapped = if b == b'p' && bytes.get(i + 1) == Some(&b'h') {
            i += 1;
            b'f'
        } else if matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'y' | b'h') {
            i += 1;
            continue;
        } else {
            match b {
                b'b' | b'p' => b'p',
                b'd' | b't' => b't',
                b'c' | b'k' | b'g' | b'q' | b'j' => b'k',
                b'f' | b'v' | b'w' => b'f',
                b's' | b'z' | b'x' => b's',
                b'l' | b'r' | b'n' => b'l',
                other => other,
            }
        };
        if folded.as_bytes().last().copied() != Some(mapped) {
            folded.push(mapped as char);
        }
        i += 1;
    }
    folded
}

/// Estimates acoustic/phonetic plausibility in `[0.0, 1.0]` between a spoken ASR slip and a
/// candidate correction (supports EN->EN, CJK->CJK, CJK->EN transliterations like `哭得->CUDA`,
/// and spaced acronym slips like `F C->RFC` or `LAI->CLI`).
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn acoustic_plausibility(slip: &str, canonical: &str) -> f32 {
    let s_norm = normalize_confusion_slip(slip);
    let c_norm = normalize_confusion_slip(canonical);
    if s_norm.is_empty() || c_norm.is_empty() {
        return 0.0;
    }
    let s_compact: String = s_norm.chars().filter(|c| !c.is_whitespace()).collect();
    let c_compact: String = c_norm.chars().filter(|c| !c.is_whitespace()).collect();
    if s_compact == c_compact {
        return 0.98;
    }

    // 1. Convert both sides to Latin/Pinyin phonetic strings.
    let s_py = cjk_to_plain_pinyin_concat(&s_norm);
    let c_py = cjk_to_plain_pinyin_concat(&c_norm);
    if s_py.is_empty() || c_py.is_empty() {
        return 0.0;
    }
    if s_py == c_py {
        return 0.96;
    }

    // 2. Acronym letter overlap (`F C` vs `RFC`, `LAI` vs `CLI`, `V L L M` vs `vLLM`).
    let canon_is_acronym =
        canonical.len() <= 6 && canonical.bytes().filter(u8::is_ascii_uppercase).count() >= 2;
    if canon_is_acronym && s_compact.is_ascii() && c_compact.is_ascii() {
        let dist = ascii_levenshtein(&s_compact, &c_compact);
        let max_len = s_compact.len().max(c_compact.len()).max(1);
        if dist <= 2 {
            let ratio = 1.0 - (dist as f32 / max_len as f32);
            return (0.55 + 0.40 * ratio).clamp(0.0, 0.95);
        }
    }

    // 3. Consonant-skeleton similarity (catches `Get Up` vs `GitHub`, `Pitoc` vs `PyTorch`, `Qura`
    //    vs `CUDA`, `哭得` (`kude`) vs `CUDA` (`cuda`), `扑打` (`puda`) vs `Python`).
    let s_skel = phonetic_consonant_skeleton(&s_py);
    let c_skel = phonetic_consonant_skeleton(&c_py);
    let skel_score = if !s_skel.is_empty() && !c_skel.is_empty() {
        let dist = ascii_levenshtein(&s_skel, &c_skel);
        let max_l = s_skel.len().max(c_skel.len()).max(1);
        1.0 - (dist as f32 / max_l as f32)
    } else {
        0.0
    };

    // 4. Direct Pinyin/ASCII character similarity.
    let py_dist = ascii_levenshtein(&s_py, &c_py);
    let py_max = s_py.len().max(c_py.len()).max(1);
    let py_min = s_py.len().min(c_py.len()).max(1);
    let len_ratio = py_min as f32 / py_max as f32;
    let py_score = 1.0 - (py_dist as f32 / py_max as f32);

    // 5. Shared onset bonus (`p` in `Pitoc`/`PyTorch`, `k` in `哭得`/`CUDA`, `g` in `Get
    //    Up`/`GitHub`).
    let onset_bonus =
        if !s_skel.is_empty() && !c_skel.is_empty() && s_skel.as_bytes()[0] == c_skel.as_bytes()[0]
        {
            0.15
        } else {
            0.0
        };

    // 6. Rhyme / suffix bonus (`Time` vs `Chime` -> both end with `ime`).
    let rhyme_bonus = if s_py.len() >= 3
        && c_py.len() >= 3
        && s_py.as_bytes()[s_py.len() - 3..] == c_py.as_bytes()[c_py.len() - 3..]
    {
        0.25
    } else {
        0.0
    };

    let raw = (skel_score.max(py_score) + onset_bonus + rhyme_bonus).clamp(0.0, 0.95);
    // Dampen pairs with severe phonetic length mismatch (e.g., 6-char sentence vs single term).
    if len_ratio < 0.55 {
        raw * len_ratio
    } else {
        raw
    }
}

/// Extracts the minimal differing span `(old_span, new_span, left_ctx)` between two strings
/// (used on `voice_repair` / `keyboard_repair` pairs).
#[must_use]
pub fn extract_minimal_diff_span(
    old_text: &str,
    new_text: &str,
) -> Option<(String, String, String)> {
    let old_chars: Vec<char> = old_text.chars().collect();
    let new_chars: Vec<char> = new_text.chars().collect();
    if old_chars == new_chars || old_chars.is_empty() || new_chars.is_empty() {
        return None;
    }

    let mut prefix = 0usize;
    while prefix < old_chars.len()
        && prefix < new_chars.len()
        && old_chars[prefix] == new_chars[prefix]
    {
        prefix += 1;
    }

    let mut suffix = 0usize;
    while suffix + prefix < old_chars.len()
        && suffix + prefix < new_chars.len()
        && old_chars[old_chars.len() - 1 - suffix] == new_chars[new_chars.len() - 1 - suffix]
    {
        suffix += 1;
    }

    // Expand boundaries outward to whole ASCII tokens so we never slice `"GitHub"` into `"it"`.
    while prefix > 0
        && (old_chars[prefix - 1].is_ascii_alphanumeric()
            || new_chars[prefix - 1].is_ascii_alphanumeric())
    {
        prefix -= 1;
    }
    let mut old_end = old_chars.len().saturating_sub(suffix);
    let mut new_end = new_chars.len().saturating_sub(suffix);
    while old_end < old_chars.len() && old_chars[old_end].is_ascii_alphanumeric() {
        old_end += 1;
    }
    while new_end < new_chars.len() && new_chars[new_end].is_ascii_alphanumeric() {
        new_end += 1;
    }

    if prefix >= old_end || prefix >= new_end {
        return None;
    }
    let old_span: String = old_chars[prefix..old_end].iter().collect();
    let new_span: String = new_chars[prefix..new_end].iter().collect();
    let ctx_start = prefix.saturating_sub(16);
    let left_ctx: String = old_chars[ctx_start..prefix].iter().collect();
    Some((
        old_span.trim().to_string(),
        new_span.trim().to_string(),
        left_ctx,
    ))
}

fn split_candidate_spans(text: &str) -> Vec<String> {
    let mut spans = Vec::new();
    let mut cur_ascii = String::new();
    let mut cur_cjk = String::new();
    let mut ascii_words: Vec<String> = Vec::new();

    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            if !cur_cjk.is_empty() {
                spans.push(std::mem::take(&mut cur_cjk));
            }
            cur_ascii.push(ch);
        } else if is_cjk_han(ch) {
            if !cur_ascii.is_empty() {
                let tok = std::mem::take(&mut cur_ascii);
                ascii_words.push(tok.clone());
                spans.push(tok);
            }
            cur_cjk.push(ch);
        } else {
            if !cur_ascii.is_empty() {
                let tok = std::mem::take(&mut cur_ascii);
                ascii_words.push(tok.clone());
                spans.push(tok);
            }
            if !cur_cjk.is_empty() {
                spans.push(std::mem::take(&mut cur_cjk));
            }
            if ch != ' ' && ascii_words.len() >= 2 {
                for w in ascii_words.windows(2) {
                    spans.push(format!("{} {}", w[0], w[1]));
                }
                ascii_words.clear();
            }
        }
    }
    if !cur_ascii.is_empty() {
        let tok = std::mem::take(&mut cur_ascii);
        ascii_words.push(tok.clone());
        spans.push(tok);
    }
    if !cur_cjk.is_empty() {
        spans.push(cur_cjk);
    }
    if ascii_words.len() >= 2 {
        for w in ascii_words.windows(2) {
            spans.push(format!("{} {}", w[0], w[1]));
        }
    }
    // Only extract 2..=3 char CJK substrings from very short CJK utterances (<= 5 chars)
    // so long prose sentences never produce spurious random substring pairings.
    let cjk_chunks: Vec<String> = spans
        .iter()
        .filter(|s| s.chars().all(is_cjk_han))
        .cloned()
        .collect();
    for chunk in cjk_chunks {
        let chars: Vec<char> = chunk.chars().collect();
        if chars.len() > 2 && chars.len() <= 5 {
            for len in 2..=3 {
                for win in chars.windows(len) {
                    spans.push(win.iter().collect());
                }
            }
        }
    }
    spans
}

fn cjk_pair_is_strict_homophone(slip: &str, canonical: &str) -> bool {
    let s_chars = slip.chars().count();
    let c_chars = canonical.chars().count();
    if s_chars != c_chars || !(2..=4).contains(&s_chars) {
        return false;
    }
    let s_py = cjk_to_plain_pinyin_concat(slip);
    let c_py = cjk_to_plain_pinyin_concat(canonical);
    if s_py.is_empty() || c_py.is_empty() {
        return false;
    }
    if s_py.as_bytes()[0] != c_py.as_bytes()[0] {
        return false;
    }
    ascii_levenshtein(&s_py, &c_py) <= 2
}

#[allow(clippy::cast_precision_loss)]
fn pair_passes_structural_plausibility(slip: &str, canonical: &str) -> bool {
    let slip_cjk = slip.chars().all(is_cjk_han);
    let canon_cjk = canonical.chars().all(is_cjk_han);
    if slip_cjk && canon_cjk {
        return cjk_pair_is_strict_homophone(slip, canonical);
    }
    // CJK -> ASCII transliteration (`哭得 -> CUDA`, `扑打 -> Python`): keep slip concise (2..=4
    // chars).
    if slip_cjk && canonical.is_ascii() {
        let s_len = slip.chars().count();
        return (2..=4).contains(&s_len) && acoustic_plausibility(slip, canonical) >= 0.62;
    }
    // ASCII -> ASCII (`F C -> RFC`, `Get Up -> GitHub`, `Pitoc -> PyTorch`, `Time -> Chime`).
    if slip.is_ascii() && canonical.is_ascii() {
        if synthesize_numeral_slot_template(slip, canonical).is_some() {
            return true;
        }
        return acoustic_plausibility(slip, canonical) >= 0.58;
    }
    // Mixed/CJK numeral phrase (`Face六 -> Phase 6`): allow via numeral slot template.
    if synthesize_numeral_slot_template(slip, canonical).is_some() {
        return true;
    }
    // ASCII slip -> pure CJK word (`Claire -> 关于` false positives): require high direct pinyin
    // string similarity without consonant folding.
    if slip.is_ascii() && canon_cjk {
        let s_py = cjk_to_plain_pinyin_concat(slip);
        let c_py = cjk_to_plain_pinyin_concat(canonical);
        let max_l = s_py.len().max(c_py.len()).max(1);
        let sim = 1.0 - (ascii_levenshtein(&s_py, &c_py) as f32 / max_l as f32);
        return sim >= 0.65;
    }
    acoustic_plausibility(slip, canonical) >= 0.68
}

fn looks_like_proper_noun_or_entity(s: &str) -> bool {
    let t = s.trim();
    if t.len() < 2 || t.len() > 32 {
        return false;
    }
    if t.bytes().any(|b| b.is_ascii_uppercase())
        && t.bytes().all(|b| b.is_ascii_graphic() || b == b' ')
    {
        return true;
    }
    if t.chars().all(is_cjk_han) && (2..=5).contains(&t.chars().count()) {
        return true;
    }
    false
}

/// Mines implicit supervision triples from `input_timeline` events (`voice_repair`,
/// `keyboard_repair`, and 60s cross-modal `voice -> keyboard` corrections) plus confirmed
/// `negative_feedback` pairs (`clade:RFC-121` §2.1).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn mine_implicit_edits(
    events: &[TimelineEventRecord],
    negative_feedback: &[(String, String, String, u32)],
) -> Vec<MinedImplicitEdit> {
    let mut mined = Vec::new();
    let mut seen_dedup: HashSet<(String, String, i64)> = HashSet::new();

    // 1. Gold-standard explicit edits (`user_manual_edit`, `voice_repair`, `keyboard_repair`).
    for ev in events {
        if (ev.modality == "user_manual_edit"
            || ev.modality == "voice_repair"
            || ev.modality == "keyboard_repair")
            && !ev.diff_old.is_empty()
            && !ev.diff_new.is_empty()
        {
            let is_gold_manual = ev.modality == "user_manual_edit";
            let pairs: Vec<(String, String, String)> = if is_gold_manual {
                vec![(ev.diff_old.clone(), ev.diff_new.clone(), String::new())]
            } else {
                extract_minimal_diff_span(&ev.diff_old, &ev.diff_new)
                    .into_iter()
                    .collect()
            };
            for (old_span, new_span, left_ctx) in pairs {
                if !is_safe_confusion_pair(&old_span, &new_span)
                    || !pair_passes_structural_plausibility(&old_span, &new_span)
                {
                    continue;
                }
                let plausibility = acoustic_plausibility(&old_span, &new_span);
                let ts_secs = u64::try_from(ev.created_ms.max(0) / 1000).unwrap_or(0);
                let dedup_key = (
                    normalize_confusion_slip(&old_span),
                    new_span.clone(),
                    ev.created_ms / 60_000,
                );
                if seen_dedup.insert(dedup_key) {
                    let confirm_weight = if is_gold_manual { 2 } else { 1 };
                    mined.push(MinedImplicitEdit {
                        slip: old_span.clone(),
                        canonical: new_span.clone(),
                        app_bundle_id: ev.app_bundle_id.clone(),
                        left_context: left_ctx,
                        source: ev.modality.clone(),
                        timestamp_secs: ts_secs,
                        plausibility: plausibility.max(0.85),
                        confirm_weight,
                    });
                    if let Some((tpl_slip, tpl_canon)) =
                        synthesize_numeral_slot_template(&old_span, &new_span)
                    {
                        mined.push(MinedImplicitEdit {
                            slip: tpl_slip,
                            canonical: tpl_canon,
                            app_bundle_id: ev.app_bundle_id.clone(),
                            left_context: String::new(),
                            source: format!("{}_template", ev.modality),
                            timestamp_secs: ts_secs,
                            plausibility: 0.92,
                            confirm_weight: 2,
                        });
                    }
                }
            }
        }
    }

    // 2. Ultra-strict short cross-modal `voice -> keyboard` alignment (`<= 6` char voice slip
    //    immediately followed within 15 seconds by an ASCII/mixed proper noun like `哭得。 ->
    //    CUDA`). Long multi-clause voice utterances are NEVER heuristically paired against later
    //    sentences (eliminating `github -> 区别` / `clade -> 就出来` false pairs).
    for (idx, ev) in events.iter().enumerate() {
        if ev.modality != "voice" || ev.text.trim().is_empty() {
            continue;
        }
        let voice_clean = ev.text.trim();
        if voice_clean.chars().count() > 8 {
            continue;
        }
        let voice_spans = split_candidate_spans(voice_clean);
        if voice_spans.is_empty() {
            continue;
        }

        for next in events.iter().skip(idx + 1).take(3) {
            let dt = next.created_ms - ev.created_ms;
            if dt < 0 {
                continue;
            }
            if dt > CROSS_MODAL_WINDOW_MS {
                break;
            }
            if (next.modality != "keyboard" && next.modality != "keyboard_en")
                || next.app_bundle_id != ev.app_bundle_id
            {
                continue;
            }
            let kb_text = next.text.trim();
            // Strictly require ASCII/mixed entity canonical (never pair with ordinary CJK prose).
            if kb_text.is_empty()
                || kb_text.chars().count() > 24
                || kb_text.chars().all(is_cjk_han)
                || !looks_like_proper_noun_or_entity(kb_text)
            {
                continue;
            }
            let mut best_span: Option<(String, f32)> = None;
            for span in &voice_spans {
                if !is_safe_confusion_pair(span, kb_text)
                    || !pair_passes_structural_plausibility(span, kb_text)
                {
                    continue;
                }
                let p = acoustic_plausibility(span, kb_text);
                if p >= 0.65 && best_span.as_ref().is_none_or(|(_, cur)| p > *cur) {
                    best_span = Some((span.clone(), p));
                }
            }
            if let Some((slip, plausibility)) = best_span {
                let ts_secs = u64::try_from(next.created_ms.max(0) / 1000).unwrap_or(0);
                let dedup_key = (
                    normalize_confusion_slip(&slip),
                    kb_text.to_string(),
                    next.created_ms / 60_000,
                );
                if seen_dedup.insert(dedup_key) {
                    mined.push(MinedImplicitEdit {
                        slip,
                        canonical: kb_text.to_string(),
                        app_bundle_id: ev.app_bundle_id.clone(),
                        left_context: String::new(),
                        source: "cross_modal_voice_keyboard".to_string(),
                        timestamp_secs: ts_secs,
                        plausibility,
                        confirm_weight: 1,
                    });
                }
            }
        }
    }

    // 3. Repeated `negative_feedback` overrides (`count >= 2`) for entity-grade confusions.
    for (reading, rejected, preferred, count) in negative_feedback {
        if *count >= 2
            && is_safe_confusion_pair(rejected, preferred)
            && pair_passes_structural_plausibility(rejected, preferred)
        {
            let p = acoustic_plausibility(rejected, preferred);
            mined.push(MinedImplicitEdit {
                slip: rejected.clone(),
                canonical: preferred.clone(),
                app_bundle_id: String::new(),
                left_context: reading.clone(),
                source: "negative_feedback".to_string(),
                timestamp_secs: 0,
                plausibility: p,
                confirm_weight: 1,
            });
        }
    }

    mined
}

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acoustic_plausibility_captures_live_voice_confusions() {
        assert!(acoustic_plausibility("F C", "RFC") >= 0.65);
        assert!(acoustic_plausibility("Get Up", "GitHub") >= 0.65);
        assert!(acoustic_plausibility("哭得", "CUDA") >= 0.65);
        assert!(acoustic_plausibility("Qura", "CUDA") >= 0.65);
        assert!(acoustic_plausibility("LAI", "CLI") >= 0.65);
        assert!(acoustic_plausibility("Pitoc", "PyTorch") >= 0.55);
        assert!(acoustic_plausibility("Time", "Chime") >= 0.60);
        // Unrelated words must stay low.
        assert!(acoustic_plausibility("今天天气很好", "PostgreSQL") < 0.35);
    }

    #[test]
    fn mines_cross_modal_and_explicit_repair_triples_with_privacy_scrubbing() {
        let events = vec![
            TimelineEventRecord {
                id: 1,
                created_ms: 1_700_000_000_000,
                modality: "voice".to_string(),
                app_bundle_id: "com.mitchellh.ghostty".to_string(),
                text: "哭得。".to_string(),
                diff_old: String::new(),
                diff_new: String::new(),
                voice_log_id: 10,
            },
            TimelineEventRecord {
                id: 2,
                created_ms: 1_700_000_008_000,
                modality: "keyboard".to_string(),
                app_bundle_id: "com.mitchellh.ghostty".to_string(),
                text: "CUDA".to_string(),
                diff_old: String::new(),
                diff_new: String::new(),
                voice_log_id: 0,
            },
            TimelineEventRecord {
                id: 3,
                created_ms: 1_700_000_100_000,
                modality: "voice_repair".to_string(),
                app_bundle_id: "com.mitchellh.ghostty".to_string(),
                text: "然后就启动这个RFC".to_string(),
                diff_old: "然后就启动这个F C".to_string(),
                diff_new: "然后就启动这个RFC".to_string(),
                voice_log_id: 11,
            },
            TimelineEventRecord {
                id: 4,
                created_ms: 1_700_000_200_000,
                modality: "voice_repair".to_string(),
                app_bundle_id: "com.mitchellh.ghostty".to_string(),
                text: "token sk-1234567890abcdef".to_string(),
                diff_old: "token sk-oldsecret".to_string(),
                diff_new: "token sk-1234567890abcdef".to_string(),
                voice_log_id: 12,
            },
        ];

        let mined = mine_implicit_edits(&events, &[]);
        assert!(
            mined
                .iter()
                .any(|m| m.slip == "哭得" && m.canonical == "CUDA"),
            "mined={mined:?}"
        );
        assert!(
            mined
                .iter()
                .any(|m| m.slip == "F C" && m.canonical == "RFC"),
            "mined={mined:?}"
        );
        assert!(
            !mined.iter().any(|m| m.canonical.contains("sk-")),
            "secrets must be scrubbed: {mined:?}"
        );
    }

    #[test]
    fn personal_reranker_learns_pairwise_preferences_and_stays_bounded() {
        let pairs = vec![
            RerankerTrainingPair {
                reading: "zhuliu".to_string(),
                app_bundle_id: "com.mitchellh.ghostty".to_string(),
                chosen_surface: "驻留".to_string(),
                rejected_surface: "主流".to_string(),
                weight: 2.0,
            },
            RerankerTrainingPair {
                reading: "shangxian".to_string(),
                app_bundle_id: "com.mitchellh.ghostty".to_string(),
                chosen_surface: "上线".to_string(),
                rejected_surface: "上限".to_string(),
                weight: 1.5,
            },
        ];
        let weights = train_personal_reranker(&pairs, 1_700_000_000);
        let (wins, total) = evaluate_personal_reranker_pairs(&weights, &pairs);
        assert_eq!(wins, total);
        let delta = weights.score_candidate_delta(
            "zhuliu",
            "com.mitchellh.ghostty",
            "驻留",
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
        );
        assert!(delta > 0.1 && delta <= 1.5, "delta={delta}");
    }

    #[test]
    fn in_field_manual_edit_captures_face_to_phase_and_synthesizes_template() {
        let voice = "我的输入的记录里面，经常性的会出现 face one, face two。";
        let edited = "像这样的东西我第一次说了，我的输入的记录里面，经常性的会出现 phase 1, phase \
                      2。然后继续。";
        let diffs = extract_in_field_manual_edits(voice, edited);
        assert!(
            diffs
                .iter()
                .any(|(o, n)| o.eq_ignore_ascii_case("face one") && n == "phase 1"),
            "diffs={diffs:?}"
        );
        assert!(
            diffs
                .iter()
                .any(|(o, n)| o.eq_ignore_ascii_case("face two") && n == "phase 2"),
            "diffs={diffs:?}"
        );
        assert_eq!(
            synthesize_numeral_slot_template("face one", "phase 1"),
            Some(("face <n>".to_string(), "phase <n>".to_string()))
        );
        assert_eq!(
            synthesize_numeral_slot_template("Face六", "Phase 6"),
            Some(("face <n>".to_string(), "Phase <n>".to_string()))
        );
        assert_eq!(
            synthesize_numeral_slot_template("Hugging Face", "Hugging Face"),
            None
        );
    }
}
