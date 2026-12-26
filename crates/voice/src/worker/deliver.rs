//! Two-Pass Chime Deliver Mode, unified rewrite / `BidirEditTagger` Pass-2 execution,
//! background pre-polishing, LM rescue RPC, and anti-swallow / anti-truncation safety guards.

use std::{
    collections::{HashMap, HashSet},
    io,
    path::{Path, PathBuf},
    sync::{Condvar, Mutex, mpsc},
    time::{Duration, Instant},
};

use chime_lexicon::CompiledDict;

use super::utterance::ActiveUtterance;
use crate::{
    VoiceOutputStyle,
    edit_tagger::{BidirEditTagger, EditTagDecision},
    model::Qwen3AsrEngine,
    phonetic_rag::{PackDictRag, PersonalConfusionGraph, PhoneticMemoryIndex},
    postprocess::{
        clean_transcript_with_style, collapse_impossible_double_punctuation,
        normalize_script_punctuation_and_spacing, strip_cjk_inter_char_spaces,
        strip_residual_en_hesitations,
    },
    protocol::{VoiceLmRescueRpcResponse, WorkerMsg, write_json_frame},
    worker_guards::{
        APPEND_PREFIX, DeliverAction, REPLACE_PREFIX, REWRITE_PREFIX,
        build_deliver_system_prompt_with_rag, count_dedup_substantive_chars,
        has_appended_prev_leak, is_severe_append_truncation, is_valid_rewrite_action,
        parse_deliver_output, repair_doubled_char_hallucination, should_allow_noop,
    },
};

/// Parses a single-pass Wave 4 model transcript for the `[REPLACE]` in-place repair signal.
///
/// Safety invariant: when `allow_replace` is `false` (no `prev:` utterance was provided to the
/// model), any accidental `[REPLACE]` prefix is stripped and `replace_prev` is forced `false` so
/// the host can never delete unrelated text.
pub(super) fn parse_replace_output(raw: &str, allow_replace: bool) -> (bool, &str) {
    let trimmed = raw.trim_start();
    if let Some(rest) = trimmed.strip_prefix(REPLACE_PREFIX) {
        (allow_replace, rest.trim_start())
    } else {
        (false, raw)
    }
}

/// Returns `true` if `raw` is a partial prefix of `"[REPLACE]"` mid-stream (e.g. `"[REP"`), so
/// live preview suppresses flashing raw bracket tokens before the full marker arrives.
pub(super) fn is_partial_replace_prefix(raw: &str) -> bool {
    let trimmed = raw.trim_start();
    !trimmed.is_empty()
        && trimmed.len() < REPLACE_PREFIX.len()
        && REPLACE_PREFIX.starts_with(trimmed)
}

/// Delivery execution strategy selected once from engine capabilities and user style.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DeliveryPipeline {
    /// Same-model Two-Pass Self-Deliver (`mode: deliver`, Wave 5+ + `WrittenPolish`):
    /// Pass 1 pure acoustic draft + Pass 2 text-only global rewrite with Phonetic RAG.
    TwoPassDeliver,
    /// Single-pass Wave 3/4 `mode: written` acoustic rewriting (bypasses legacy rule cleanup).
    NativeWritten,
    /// Standard acoustic transcription followed by rule-based `postprocess.rs` cleanup.
    LegacyRule(VoiceOutputStyle),
}

impl DeliveryPipeline {
    pub(super) fn resolve(
        eng: &Qwen3AsrEngine,
        has_edit_tagger: bool,
        style: VoiceOutputStyle,
    ) -> Self {
        if (eng.supports_deliver_mode() || has_edit_tagger)
            && style == VoiceOutputStyle::WrittenPolish
        {
            Self::TwoPassDeliver
        } else if eng.supports_written_style() && style == VoiceOutputStyle::WrittenPolish {
            Self::NativeWritten
        } else {
            Self::LegacyRule(style)
        }
    }

    pub(super) const fn uses_native_written(self) -> bool {
        matches!(self, Self::TwoPassDeliver | Self::NativeWritten)
    }

    pub(super) const fn pass1_postprocess_style(self) -> VoiceOutputStyle {
        match self {
            Self::TwoPassDeliver | Self::NativeWritten => VoiceOutputStyle::Raw,
            Self::LegacyRule(style) => style,
        }
    }

    pub(super) fn pass1_prompt(self, utt: &ActiveUtterance) -> String {
        match self {
            // First-principles acoustic context conditioning (`#1257`): strip generic short
            // lowercase ASCII noise (`git`, `esc`, `ctrl`, `diff`, `log`, `opt`, ...) that
            // already lives natively in Qwen3-ASR's core vocab AND triggers prefix-collision
            // induction-head prompt copying (`GitHub` -> `git, rust, qwen4-rs, ...`). Keep up
            // to 6 high-signal OOV/proper/mixed-case/compound/CJK entities for Pass 1 while
            // Pass 2 (`Rewrite-LoRA` + Phonetic RAG) still receives the full unfiltered
            // `rag_terms`.
            Self::TwoPassDeliver | Self::LegacyRule(_) => sanitize_pass1_prompt(&utt.system_prompt),
            Self::NativeWritten => utt.effective_prompt(true),
        }
    }
}

/// Filters Pass 1 acoustic bias prompt to high-signal entities (`<= 6` terms), stripping short
/// all-lowercase ASCII tokens (`<= 4` chars, e.g. `git`, `esc`, `ctrl`, `diff`, `opt`, `log`)
/// that cause induction-head prefix hijacking (`#1257`) while preserving proper-cased, compound,
/// hyphenated, numeric, and CJK entities (`GitHub`, `RFC`, `Qwen4`, `qwen4-rs`, `会话`).
fn sanitize_pass1_prompt(raw: &str) -> String {
    let mut kept: Vec<&str> = Vec::with_capacity(6);
    for part in raw.split([',', '，', '\n']) {
        let term = part.trim();
        if term.is_empty() || term.starts_with("mode:") || term.starts_with("prev:") {
            continue;
        }
        let is_short_lower_ascii =
            term.len() <= 4 && term.bytes().all(|b| b.is_ascii_lowercase() || b == b' ');
        if is_short_lower_ascii {
            continue;
        }
        if !kept.iter().any(|k| k.eq_ignore_ascii_case(term)) {
            kept.push(term);
            if kept.len() >= 6 {
                break;
            }
        }
    }
    kept.join(", ")
}

pub(super) struct DeliverPass2Outcome {
    pub(super) text: String,
    pub(super) replace_prev: bool,
    pub(super) noop: bool,
    pub(super) rag_hits: Vec<String>,
    pub(super) pass2_raw: String,
    pub(super) pass2_ms: u64,
    pub(super) noop_guarded: bool,
    pub(super) guard_reason: &'static str,
    pub(super) post_guard_text: String,
}

fn retry_append_only_deliver(
    eng: &Qwen3AsrEngine,
    rag_hits: &[String],
    draft: &str,
    max_tokens: usize,
) -> String {
    let retry_sys = build_deliver_system_prompt_with_rag(rag_hits, "");
    let retry_raw = eng
        .deliver_text(&retry_sys, draft, max_tokens)
        .unwrap_or_else(|_| format!("{APPEND_PREFIX}{draft}"));
    match parse_deliver_output(&retry_raw, false) {
        DeliverAction::Append(b) | DeliverAction::Rewrite(b)
            if !is_severe_append_truncation(draft, b) && !b.trim().is_empty() =>
        {
            repair_doubled_char_hallucination(draft, b)
        }
        _ => clean_transcript_with_style(draft, VoiceOutputStyle::LightClean),
    }
}

/// Unified Pass 2 `mode: deliver` executor shared by BOTH rolling chunks and final flush.
///
/// Guarantees every non-NOOP branch passes through `clean_deliver_residual_artifacts` AND
/// `pack_rag.apply_exact_phonetic_repairs` in one canonical place.
/// Enforces Pass 2 schema & script-preservation invariants (#424):
/// - An ungrounded `[REWRITE]` / `[REPLACE]` when `allow_rewrite == false` (no `prev:`) is a
///   protocol violation.
/// - Stripping `>= 80%` of CJK characters from a predominantly Chinese draft (`>= 4` Han chars)
///   indicates an English-hallucination drift (`"I may be the one who has the L M."`).
fn pass2_protocol_or_script_violation(
    deliv_raw: &str,
    allow_rewrite: bool,
    draft: &str,
    body: &str,
) -> Option<&'static str> {
    if !allow_rewrite {
        let trimmed = deliv_raw.trim_start();
        if trimmed.starts_with(REWRITE_PREFIX) || trimmed.starts_with(REPLACE_PREFIX) {
            return Some("ungrounded_rewrite_without_prev");
        }
    }
    let draft_cjk = draft
        .chars()
        .filter(|&c| ('\u{4E00}'..='\u{9FFF}').contains(&c))
        .count();
    let body_cjk = body
        .chars()
        .filter(|&c| ('\u{4E00}'..='\u{9FFF}').contains(&c))
        .count();
    if draft_cjk >= 4 && body_cjk.saturating_mul(5) < draft_cjk {
        return Some("cjk_script_hallucination");
    }
    None
}

pub(super) fn discover_edit_tagger_dir(model_dir: &Path) -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::with_capacity(3);
    if let Ok(env_dir) = std::env::var("CHIME_VOICE_EDIT_TAGGER_DIR")
        && !env_dir.trim().is_empty()
    {
        candidates.push(PathBuf::from(env_dir));
    }
    candidates.push(model_dir.join("edit_tagger"));
    if let Some(parent) = model_dir.parent() {
        candidates.push(parent.join("edit_tagger"));
    }
    candidates.into_iter().find(|dir| {
        dir.join("config.json").is_file()
            && dir.join("merges.txt").is_file()
            && (dir.join("model.safetensors").is_file()
                || dir.join("edit_tagger_fp16.safetensors").is_file())
    })
}

/// Repairs unambiguous ASR doubled-letter English spelling slips (e.g. `"improove"` -> `"improve"`,
/// `"commmit"` -> `"commit"`, `"differrent"` -> `"different"`) backed by zero-copy `mmap`
/// `core.imedict`:
/// - Only considers pure lowercase ASCII alphabetic words of length `>= 5` (never touches acronyms,
///   CamelCase symbols, identifiers with `_`/`-`/digits, or `protected_terms`).
/// - Never touches any word already present in `en_dict` (`google`, `apple`, `commit`, `screen`,
///   `bellow`, `follow`, ...).
/// - Replaces ONLY when removing one duplicate of an adjacent doubled letter yields a UNIQUE
///   high-frequency English word (`log_prob >= -9.5`) in `en_dict`.
///
/// Repairs accidental doubled-letter English typos using `en_dict` while preserving valid words.
#[must_use]
pub fn repair_doubled_letter_english_typos(
    text: &str,
    en_dict: &CompiledDict,
    protected_terms: &[String],
) -> String {
    if !text.bytes().any(|b| b.is_ascii_lowercase()) {
        return text.to_string();
    }
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0usize;
    while i < n {
        if !bytes[i].is_ascii_alphabetic() {
            let ch = text[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        let start = i;
        while i < n && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'_' | b'-')) {
            i += 1;
        }
        let tok = &text[start..i];
        let is_pure_lower = tok.len() >= 5 && tok.bytes().all(|b| b.is_ascii_lowercase());
        if is_pure_lower
            && !protected_terms.iter().any(|t| t.eq_ignore_ascii_case(tok))
            && en_dict.lookup_english(tok).is_none()
        {
            let tb = tok.as_bytes();
            let mut matched: Option<String> = None;
            let mut ambiguous = false;
            let mut prev_dedup = String::new();
            for j in 0..tb.len().saturating_sub(1) {
                if tb[j] != tb[j + 1] {
                    continue;
                }
                let mut cand = String::with_capacity(tok.len() - 1);
                cand.push_str(&tok[..j]);
                cand.push_str(&tok[j + 1..]);
                if cand == prev_dedup {
                    continue;
                }
                prev_dedup.clone_from(&cand);
                if let Some(entry) = en_dict.lookup_english(&cand)
                    && entry.log_prob >= -9.5
                {
                    if matched.is_some() {
                        ambiguous = true;
                        break;
                    }
                    matched = Some(cand);
                }
            }
            if !ambiguous && let Some(fixed) = matched {
                out.push_str(&fixed);
                continue;
            }
        }
        out.push_str(tok);
    }
    out
}

/// Production deterministic Stage B (entity/confusion/technical ITN) + Stage C (script
/// punctuation & spacing) voice finalizer shared identically by the live worker and
/// `chime replay-gate` (`clade:PM-33`).
#[must_use]
pub fn finalize_voice_deterministic(
    phonetic_memory: &PhoneticMemoryIndex,
    pack_rag: &PackDictRag,
    personal_confusions: &PersonalConfusionGraph,
    en_dict: Option<&CompiledDict>,
    rag_hits: &[String],
    raw: &str,
) -> String {
    // Stage C pre-clean: strip accidental CJK inter-char spaces & residual English hesitations.
    let no_cjk_spaces = strip_cjk_inter_char_spaces(raw);
    let no_en_fillers = strip_residual_en_hesitations(&no_cjk_spaces);
    // Stage B deterministic entity, personal-confusion & technical ITN layer.
    let pack_fixed = pack_rag.apply_exact_phonetic_repairs(&no_en_fillers);
    let dropped_syl_fixed = phonetic_memory.apply_dropped_syllable_entity_repairs(&pack_fixed);
    let en_oov_fixed =
        phonetic_memory.apply_english_oov_entity_repairs(&dropped_syl_fixed, en_dict);
    let domain_oov_fixed = pack_rag.apply_domain_oov_repairs(&en_oov_fixed, en_dict);
    let confusion_fixed = personal_confusions.apply_direct_repairs(&domain_oov_fixed, en_dict);
    let spell_fixed = match en_dict {
        Some(dict) => repair_doubled_letter_english_typos(&confusion_fixed, dict, rag_hits),
        None => confusion_fixed,
    };
    let itn_fixed = crate::postprocess::normalize_bilingual_technical_itn(&spell_fixed);
    // Stage C final script punctuation & spacing normalization.
    let collapsed = collapse_impossible_double_punctuation(&itn_fixed);
    normalize_script_punctuation_and_spacing(&collapsed)
}

pub(super) fn finalize_pass2_text(utt: &ActiveUtterance, rag_hits: &[String], raw: &str) -> String {
    finalize_voice_deterministic(
        &utt.phonetic_memory,
        &utt.pack_rag,
        &utt.personal_confusions,
        utt.en_dict.as_deref(),
        rag_hits,
        raw,
    )
}

pub(super) fn discover_rewrite_model_dir() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(env_dir) = std::env::var("CHIME_REWRITE_MODEL_DIR")
        && !env_dir.trim().is_empty()
    {
        candidates.push(PathBuf::from(env_dir));
    }
    if let Ok(home) = std::env::var("HOME") {
        let base = PathBuf::from(home).join("Library/Application Support/Chime/rewrite-models");
        candidates.push(base.join("qwen3-1.7b-instruct-4bit-g64"));
        candidates.push(base.join("qwen3-1.7b-4bit"));
    }
    candidates
        .into_iter()
        .find(|d| d.join("config.json").is_file() && d.join("tokenizer.json").is_file())
}

/// Probes whether `model_dir` carries a unified voice-polish `LoRA` without loading weights.
#[must_use]
pub fn dir_supports_unified_polish(model_dir: &Path) -> bool {
    if !model_dir.join("rewrite_lora.safetensors").is_file() {
        return false;
    }
    let cfg_path = model_dir.join("rewrite_lora_config.json");
    let Ok(bytes) = std::fs::read(cfg_path) else {
        return false;
    };
    serde_json::from_slice::<serde_json::Value>(&bytes)
        .ok()
        .and_then(|v| v.get("supports_unified_polish")?.as_bool())
        .unwrap_or(false)
}

pub(super) fn has_unified_polish_backend() -> bool {
    const CACHE_TTL: Duration = Duration::from_secs(60);
    static CACHE: std::sync::OnceLock<Mutex<Option<(Instant, bool)>>> = std::sync::OnceLock::new();
    let lock = CACHE.get_or_init(|| Mutex::new(None));
    if let Ok(mut guard) = lock.lock() {
        if let Some((ts, cached)) = *guard
            && ts.elapsed() < CACHE_TTL
        {
            return cached;
        }
        let supported =
            discover_rewrite_model_dir().is_some_and(|d| dir_supports_unified_polish(&d));
        *guard = Some((Instant::now(), supported));
        return supported;
    }
    discover_rewrite_model_dir().is_some_and(|d| dir_supports_unified_polish(&d))
}

/// Runs Stage B Unified Speculative `Qwen3-1.7B` Voice Polish (`POLISH:` / `REPLACE:` / `CANCEL`)
/// strictly via the single resident `Chime --rewrite-worker` Unix socket (`clade:RFC-64` M4.1).
/// Never cold-loads a duplicate 1.7B model inside `--voice-worker`.
fn run_unified_polish_if_supported(
    draft: &str,
    ctx_terms: &[String],
    prev_commit: Option<&str>,
    history: Option<&str>,
) -> Option<chime_rewrite::VoiceRepairDecision> {
    let remote = chime_rewrite::try_remote_voice_unified_polish_with_history(
        draft,
        ctx_terms,
        prev_commit,
        history,
    )?;
    if !remote.supported {
        return None;
    }
    if remote.cancel {
        return Some(chime_rewrite::VoiceRepairDecision::Cancel);
    }
    match (remote.repaired, remote.replace_prev) {
        (Some(text), true) => Some(chime_rewrite::VoiceRepairDecision::ReplacePrev(text)),
        (Some(text), false) => Some(chime_rewrite::VoiceRepairDecision::Edit(text)),
        (None, _) => Some(chime_rewrite::VoiceRepairDecision::Keep),
    }
}

/// Content-alignment and bounded edit-distance guard for `ReplacePrev` (`clade:RFC-64` M3.3).
///
/// Ensures a previous-sentence rewrite passes `is_valid_rewrite_action` AND stays anchored to
/// `prev_commit` (bounded edit distance) so hallucinations cannot silently overwrite the previous
/// utterance.
pub(super) fn is_safe_replace_prev(prev_commit: &str, draft: &str, repaired_prev: &str) -> bool {
    if !is_valid_rewrite_action(prev_commit, draft, repaired_prev) {
        return false;
    }
    let prev_chars: Vec<char> = prev_commit
        .chars()
        .filter(|c| !c.is_whitespace() && !c.is_ascii_punctuation())
        .collect();
    let rep_chars: Vec<char> = repaired_prev
        .chars()
        .filter(|c| !c.is_whitespace() && !c.is_ascii_punctuation())
        .collect();
    if prev_chars.is_empty() || rep_chars.is_empty() {
        return false;
    }
    let dist = char_edit_distance(&prev_chars, &rep_chars);
    let denom = prev_chars.len().max(rep_chars.len());
    // Reject full hallucinations that change > 70% of `prev_commit` unless `draft` itself is a
    // substantial restatement (>= 60% of `repaired_prev` length).
    let draft_len = draft.chars().filter(|c| !c.is_whitespace()).count();
    let is_full_restatement = draft_len * 10 >= rep_chars.len() * 6;
    dist * 100 <= denom * 70 || is_full_restatement
}

fn char_edit_distance(a: &[char], b: &[char]) -> usize {
    let (m, n) = (a.len(), b.len());
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut cur = vec![0usize; n + 1];
    for i in 1..=m {
        cur[0] = i;
        for j in 1..=n {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[n]
}

/// Conservative confidence gate deciding whether Pass-1 output can safely skip 1.7B Pass-2
/// (`clade:RFC-64` M3.3 + `clade:RFC-99` P0).
///
/// Always errs on the side of invoking 1.7B when ANY self-repair cue, filler, RAG mismatch,
/// `BI-12L` surprisal anomaly, or short follow-up over `prev_commit` is present.
pub(super) fn should_skip_pass2_high_confidence(
    draft: &str,
    conf: Option<&crate::model::TranscriptConfidence>,
    rag_hits: &[String],
    prev_commit: Option<&str>,
    lm_anomalous: bool,
) -> bool {
    const SELF_REPAIR_OR_FILLER_CUES: &[&str] = &[
        "不对",
        "不是",
        "说错",
        "搞错",
        "写错",
        "改成",
        "换成",
        "改一下",
        "重说",
        "重来",
        "算了",
        "不用",
        "不要",
        "错了",
        "其实",
        "呃",
        "嗯",
        "那个",
        "就是说",
        "然后呢",
        "怎么说",
        "嗯哼",
    ];
    const EN_CUES: &[&str] = &[
        "sorry", "actually", "wait", "oops", "scratch", "instead", "rather", "i mean", " um ",
        " uh ",
    ];

    if lm_anomalous {
        return false;
    }
    let Some(c) = conf else {
        return false;
    };
    if c.token_count < 3 || c.mean_logprob < -0.15 || c.min_logprob < -0.75 {
        return false;
    }
    if !rag_hits.is_empty() {
        return false;
    }
    let trimmed = draft.trim();
    if trimmed.is_empty() || trimmed.chars().count() < 4 {
        return false;
    }
    // Conservative guard when `prev_commit` exists: short follow-ups might be cross-turn repairs.
    if prev_commit.is_some_and(|p| !p.trim().is_empty()) && trimmed.chars().count() < 20 {
        return false;
    }
    if SELF_REPAIR_OR_FILLER_CUES
        .iter()
        .any(|cue| trimmed.contains(cue))
    {
        return false;
    }
    // `clade:RFC-112`: never short-circuit Pass 2 when candidate spoken Chinese numerals are
    // present, so `Rewrite-LoRA` can semantically decide Arabic numerals vs. Hanzi prose.
    if chime_rewrite::contains_candidate_spoken_chinese_number(trimmed) {
        return false;
    }
    let lower = format!(" {} ", trimmed.to_ascii_lowercase());
    !EN_CUES.iter().any(|cue| lower.contains(cue))
}

/// Formatting-only normalization applied when Pass-2 explicitly chose `Keep` or high-confidence
/// skip so deterministic post-processing NEVER alters semantic content (`clade:RFC-64` M3.3).
pub(super) fn format_only_keep_text(text: &str) -> String {
    let formatted_nums = chime_rewrite::normalize_structured_numeric_itn(text.trim());
    normalize_script_punctuation_and_spacing(&formatted_nums)
}

/// Returns `true` when `Rewrite-LoRA`'s `EDIT` output is safe to commit:
/// - If `draft` contains an explicit spoken self-repair / correction cue (`不对`, `不是`, `说错`,
///   `搞错`, `改成`, `换成`, `重说`, `重来`, `no`, `wait`, `sorry`, `actually`, `I mean`, `oops`,
///   `scratch`, `rather`, `instead`, `算了`, `不用`, `不要`), the repair is always allowed.
/// - Without any spoken repair cue (normal declarative statements or either-or questions such as
///   flight-recorder #803 `"A吗？还是说B？"` or #808 `"EKS显然不太适合，我们想做到..."`), reject
///   `EDIT` if it silently deletes `>= 6` substantive characters or injects duplicated clauses.
pub(super) fn is_safe_semantic_repair_edit(draft: &str, repaired: &str) -> bool {
    const ZH_REPAIR_CUES: &[&str] = &[
        "不对",
        "不是",
        "说错",
        "搞错",
        "写错",
        "改成",
        "换成",
        "改一下",
        "重说",
        "重来",
        "算了",
        "不用",
        "不要",
        "错了",
        "其实",
        "应该",
    ];
    const EN_REPAIR_CUES: &[&str] = &[
        "no", "wait", "sorry", "actually", "mean", "scratch", "oops", "rather", "instead", "nope",
    ];
    let draft_no_q = draft.replace("是不是", "").replace("要不要", "");
    let has_zh_cue = ZH_REPAIR_CUES.iter().any(|c| draft_no_q.contains(c));
    let lower = draft.to_ascii_lowercase();
    let has_en_cue = lower
        .split(|c: char| !c.is_ascii_alphabetic())
        .any(|w| EN_REPAIR_CUES.contains(&w));
    if has_zh_cue || has_en_cue {
        return true;
    }
    let clean_draft = clean_transcript_with_style(draft, VoiceOutputStyle::LightClean);
    let draft_sub = count_dedup_substantive_chars(&clean_draft);
    let rep_sub = count_dedup_substantive_chars(repaired);
    // Allow legitimate character-count compression strictly for verified Chinese-to-Arabic numeric
    // conversions (`三千五百六十八` -> `3568`), never granting extra slack for unrelated deletions
    // (`clade:RFC-112`).
    let numeric_slack = chime_rewrite::verified_numeric_compression_slack(&clean_draft, repaired);
    // Without a repair cue, allow small cleanups/ITN/polish, but NEVER silently drop a whole
    // clause!
    rep_sub + 5 + numeric_slack >= draft_sub && rep_sub <= draft_sub + 4
}

fn build_semantic_repair_outcome(
    utt: &ActiveUtterance,
    rag_hits: &[String],
    repaired: String,
    replace_prev: bool,
    pass2_ms: u64,
    tag: &str,
    guard_reason: &'static str,
) -> DeliverPass2Outcome {
    // Strip any residual spoken hesitation fillers (`呃`/`嗯`) without disturbing repaired wording.
    let hygenic = clean_transcript_with_style(&repaired, VoiceOutputStyle::LightClean);
    let body = if hygenic.trim().is_empty() {
        repaired
    } else {
        hygenic
    };
    let final_text = finalize_pass2_text(utt, rag_hits, &body);
    DeliverPass2Outcome {
        text: final_text,
        replace_prev,
        noop: false,
        rag_hits: rag_hits.to_vec(),
        pass2_raw: format!("[{tag}]{body}"),
        pass2_ms,
        noop_guarded: false,
        guard_reason,
        post_guard_text: body,
    }
}

/// Splits `text` into `(completed_sentences, trailing_fragment)`, treating `。/？/！/?/!` and
/// non-decimal `.` as sentence boundaries (preserving closing quotes/brackets with the sentence).
/// Splits `text` into completed sentences plus any unfinished trailing fragment while protecting
/// decimals, version strings, URLs, and quoted punctuation.
#[must_use]
pub fn split_completed_sentences(text: &str) -> (Vec<String>, String) {
    let mut completed = Vec::new();
    let mut start = 0usize;
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let len = chars.len();
    let mut i = 0usize;
    while i < len {
        let (_, ch) = chars[i];
        let is_term = match ch {
            '。' | '？' | '！' | '?' | '!' => true,
            '.' => {
                let prev_digit = i > 0 && chars[i - 1].1.is_ascii_digit();
                let next_digit = i + 1 < len && chars[i + 1].1.is_ascii_digit();
                !(prev_digit && next_digit)
                    && (i + 1 == len
                        || chars[i + 1].1.is_whitespace()
                        || ('\u{4E00}'..='\u{9FFF}').contains(&chars[i + 1].1))
            }
            _ => false,
        };
        if is_term {
            let mut end_idx = i + 1;
            while end_idx < len
                && matches!(
                    chars[end_idx].1,
                    '"' | '\'' | '”' | '’' | '）' | ')' | '」' | '』'
                )
            {
                end_idx += 1;
            }
            let byte_end = if end_idx < len {
                chars[end_idx].0
            } else {
                text.len()
            };
            let sent = text[start..byte_end].trim();
            if !sent.is_empty() {
                completed.push(sent.to_string());
            }
            start = byte_end;
            i = end_idx;
            continue;
        }
        i += 1;
    }
    let tail = text[start..].trim().to_string();
    (completed, tail)
}

/// Joins two adjacent polished sentences with a single ASCII space only when both boundaries are
/// ASCII (preserving Chinese zero-space sentence flow).
/// Stitches an already-polished prefix and a newly polished tail without duplicate seams.
#[must_use]
pub fn stitch_polished_segments(prefix: &str, tail: &str) -> String {
    let p = prefix.trim_end();
    let t = tail.trim_start();
    if p.is_empty() {
        return t.to_string();
    }
    if t.is_empty() {
        return p.to_string();
    }
    let needs_space = p.chars().last().is_some_and(|c| c.is_ascii())
        && t.chars().next().is_some_and(|c| c.is_ascii_alphanumeric());
    if needs_space {
        format!("{p} {t}")
    } else {
        format!("{p}{t}")
    }
}

#[derive(Default)]
pub(super) struct PrepolishState {
    pub(super) cache: HashMap<String, String>,
    pub(super) inflight: HashSet<String>,
    /// Sentences whose background pre-polish failed or returned an unsafe edit; cached here so
    /// subsequent streaming previews never spin in a retry loop (GitHub #101).
    pub(super) failed: HashSet<String>,
}

const PREPOLISH_INFLIGHT_WAIT: Duration = Duration::from_millis(450);
const PREPOLISH_MULTI_TURN_MIN_CHARS: usize = 36;

/// Splits `draft` against completed leading sentences already pre-polished in the background.
///
/// - When `has_prev_commit` is true and `draft` is short (`< 36` chars), returns `(None, draft)` so
///   short cross-turn `REPLACE:` corrections still inspect `prev_commit`.
/// - Always leaves at least the final sentence/clause un-cached so end-of-utterance self-repairs
///   are evaluated fresh at `fn_up`.
/// - If the next eligible leading sentence is already in-flight on `--rewrite-worker`, waits up to
///   `inflight_wait` on the `Condvar` instead of re-queuing duplicate GPU work.
pub(super) fn resolve_prepolished_prefix(
    prepolish: &(Mutex<PrepolishState>, Condvar),
    draft: &str,
    has_prev_commit: bool,
    inflight_wait: Duration,
) -> (Option<String>, String) {
    if has_prev_commit && draft.chars().count() < PREPOLISH_MULTI_TURN_MIN_CHARS {
        return (None, draft.to_string());
    }
    let (completed, trailing) = split_completed_sentences(draft);
    let max_reusable = if trailing.is_empty() {
        completed.len().saturating_sub(1)
    } else {
        completed.len()
    };
    if max_reusable == 0 {
        return (None, draft.to_string());
    }
    let mut reused = 0usize;
    let mut prefix_out = String::new();
    let deadline = Instant::now() + inflight_wait;
    let (lock, cvar) = prepolish;
    if let Ok(mut guard) = lock.lock() {
        for sent in completed.iter().take(max_reusable) {
            while !guard.cache.contains_key(sent) && guard.inflight.contains(sent) {
                let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                    break;
                };
                if remaining.is_zero() {
                    break;
                }
                match cvar.wait_timeout(guard, remaining) {
                    Ok((g, wait_res)) => {
                        guard = g;
                        if wait_res.timed_out() {
                            break;
                        }
                    }
                    Err(_) => return (None, draft.to_string()),
                }
            }
            if let Some(polished_sent) = guard.cache.get(sent) {
                prefix_out = stitch_polished_segments(&prefix_out, polished_sent);
                reused += 1;
            } else {
                break;
            }
        }
    }
    if reused > 0 {
        let mut rem = String::new();
        for sent in completed.iter().skip(reused) {
            rem = stitch_polished_segments(&rem, sent);
        }
        if !trailing.is_empty() {
            rem = stitch_polished_segments(&rem, &trailing);
        }
        (Some(prefix_out), rem)
    } else {
        (None, draft.to_string())
    }
}

/// Collects verified Pass-2 `[CTX]` terms strictly from phonetically retrieved RAG hits and
/// intra-utterance entities (`clade:RFC-119`). Unfiltered `system_prompt` screen terms are already
/// indexed at top priority inside `PhoneticMemoryIndex` and must NOT be dumped unconditionally into
/// `[CTX]`, preventing unrelated terminal terms (`H100`, `ttys017`) from hijacking Pass-2 polish.
pub(super) fn collect_pass2_ctx(rag_hits: &[String], intra_entities: &[String]) -> Vec<String> {
    let mut ctx: Vec<String> = Vec::with_capacity(14);
    for term in rag_hits
        .iter()
        .map(String::as_str)
        .chain(intra_entities.iter().map(String::as_str))
    {
        let clean = term.trim();
        if !clean.is_empty() && !ctx.iter().any(|t| t.eq_ignore_ascii_case(clean)) {
            ctx.push(clean.to_string());
            if ctx.len() >= 14 {
                break;
            }
        }
    }
    ctx
}

/// Collects read-only protection terms for `BI-12L` host LM rescue (never triggers replacement,
/// only prevents `BI-12L` from rewriting already-valid personal/screen entities).
pub(super) fn collect_protect_terms(
    rag_hits: &[String],
    system_prompt: &str,
    intra_entities: &[String],
) -> Vec<String> {
    let mut ctx = collect_pass2_ctx(rag_hits, intra_entities);
    for term in system_prompt
        .trim_start_matches("terms:")
        .split([',', '，', ';', '\n'])
    {
        let clean = term.trim();
        if !clean.is_empty() && !ctx.iter().any(|t| t.eq_ignore_ascii_case(clean)) {
            ctx.push(clean.to_string());
            if ctx.len() >= 14 {
                break;
            }
        }
    }
    ctx
}

const PASS2_PREFLIGHT_MAX_INPUT_TOKENS: usize = 220;

/// Channel handle inside `--voice-worker` for synchronous `< 60 ms` `BI-12L` host LM rescue RPCs
/// (`clade:RFC-99` P0).
pub(super) struct LmRescueChannel<'a> {
    pub(super) rx: &'a mpsc::Receiver<(u64, u64, VoiceLmRescueRpcResponse)>,
    pub(super) next_req_id: &'a mut u64,
}

const LM_RESCUE_BUDGET_MS: u64 = 55;
const LM_RESCUE_WAIT_TIMEOUT: Duration = Duration::from_millis(85);
const LM_ANOMALY_SKIP_GATE_NLL: f32 = 5.5;

pub(super) fn request_host_lm_rescue<W: io::Write>(
    stdout: &mut W,
    lm_chan: &mut LmRescueChannel<'_>,
    utt: &ActiveUtterance,
    draft: &str,
    protect_terms: &[String],
) -> Option<VoiceLmRescueRpcResponse> {
    if utt.output_style == VoiceOutputStyle::Raw {
        return None;
    }
    if draft
        .chars()
        .filter(|&c| ('\u{4E00}'..='\u{9FFF}').contains(&c))
        .count()
        < 2
    {
        return None;
    }
    // Drain any stale replies from previous requests/sessions.
    while lm_chan.rx.try_recv().is_ok() {}

    *lm_chan.next_req_id = lm_chan.next_req_id.wrapping_add(1).max(1);
    let req_id = *lm_chan.next_req_id;
    let left_context = if !utt.committed_prefix.trim().is_empty() {
        utt.committed_prefix.clone()
    } else if !utt.prev_commit.trim().is_empty() {
        utt.prev_commit.clone()
    } else {
        utt.history_context.clone().unwrap_or_default()
    };

    if write_json_frame(
        stdout,
        &WorkerMsg::LmRescueRequest {
            session_id: utt.session_id,
            request_id: req_id,
            left_context,
            draft: draft.to_string(),
            protect_terms: protect_terms.to_vec(),
            time_budget_ms: LM_RESCUE_BUDGET_MS,
        },
    )
    .is_err()
    {
        return None;
    }

    let deadline = Instant::now() + LM_RESCUE_WAIT_TIMEOUT;
    while let Some(rem) = deadline.checked_duration_since(Instant::now()) {
        match lm_chan.rx.recv_timeout(rem) {
            Ok((sid, rid, mut resp)) => {
                if sid == utt.session_id && rid == req_id {
                    // Hard invariant: P0 must never delete or insert characters.
                    if resp.rescued_draft.is_empty()
                        || resp.rescued_draft.chars().count() != draft.chars().count()
                    {
                        resp.rescued_draft = draft.to_string();
                        resp.edits.clear();
                    }
                    return Some(resp);
                }
            }
            Err(_) => break,
        }
    }
    None
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn try_unified_polish_pass2(
    eng: &Qwen3AsrEngine,
    utt: &ActiveUtterance,
    draft: &str,
    rag_hits: &[String],
    allow_rewrite: bool,
    pass1_conf: Option<&crate::model::TranscriptConfidence>,
    lm_rescue: Option<&VoiceLmRescueRpcResponse>,
    lm_rescued_changed: bool,
) -> Option<DeliverPass2Outcome> {
    let t_tag = Instant::now();
    let prev_opt = (!utt.prev_commit.trim().is_empty()).then_some(utt.prev_commit.as_str());
    let gate_prev = allow_rewrite.then_some(prev_opt).flatten();
    let hist_opt = utt
        .history_context
        .as_deref()
        .filter(|h| !h.trim().is_empty());
    let intra_entities: &[String] = lm_rescue.map_or(&[], |r| r.intra_entities.as_slice());
    let unified_ctx = collect_pass2_ctx(rag_hits, intra_entities);
    let lm_anomalous = lm_rescue.is_some_and(|r| {
        !r.anomalous_spans.is_empty() || r.max_span_nll >= LM_ANOMALY_SKIP_GATE_NLL
    });

    // Confidence-gated fast path (`clade:RFC-64` M3.3 + `clade:RFC-99` P0): skip 1.7B Pass-2
    // ONLY when Pass-1 acoustic log-probabilities are uniformly high, `BI-12L` found no unresolved
    // surprisal anomalies, and no repair/filler/RAG cue is present.
    if should_skip_pass2_high_confidence(draft, pass1_conf, rag_hits, gate_prev, lm_anomalous) {
        let formatted = format_only_keep_text(draft);
        return Some(DeliverPass2Outcome {
            text: formatted.clone(),
            replace_prev: false,
            noop: false,
            rag_hits: unified_ctx,
            pass2_raw: "[HIGH_CONF_SKIP_PASS2]".to_string(),
            pass2_ms: 0,
            noop_guarded: false,
            guard_reason: "high_conf_skip_pass2",
            post_guard_text: formatted,
        });
    }

    // Never reuse stale unrescued per-sentence `prepolish` cache when `BI-12L` modified the draft
    // or flagged unresolved surprisal anomalies that need full-utterance intra-sentence context
    // (`clade:RFC-99` P0).
    let (cached_prefix, active_draft) = if lm_rescued_changed || lm_anomalous {
        (None, draft.to_string())
    } else {
        resolve_prepolished_prefix(
            &utt.prepolish,
            draft,
            gate_prev.is_some(),
            PREPOLISH_INFLIGHT_WAIT,
        )
    };
    let effective_prev = if cached_prefix.is_some() {
        None
    } else {
        gate_prev
    };

    // Preflight 240-token budget check (`clade:RFC-64` M3.3): avoid paying ~500 ms for a 1.7B
    // generation that is guaranteed to hit the 240-token output cap and truncate.
    if eng.tokenizer().encode_plain(&active_draft).len() >= PASS2_PREFLIGHT_MAX_INPUT_TOKENS {
        let clean_tail = format_only_keep_text(&active_draft);
        let full_clean = match cached_prefix {
            Some(ref pre) => stitch_polished_segments(pre, &clean_tail),
            None => clean_tail,
        };
        return Some(DeliverPass2Outcome {
            text: full_clean.clone(),
            replace_prev: false,
            noop: false,
            rag_hits: unified_ctx,
            pass2_raw: "[PREFLIGHT_TOKEN_BUDGET_SKIP]".to_string(),
            pass2_ms: 0,
            noop_guarded: false,
            guard_reason: "preflight_token_budget_skip",
            post_guard_text: full_clean,
        });
    }

    // Single 1.7B owner (`clade:RFC-64` M4.1): if `--rewrite-worker` is not resident, cleanly
    // skip polish instead of cold-loading a second 1.7B model inside `--voice-worker`.
    let uni_dec =
        run_unified_polish_if_supported(&active_draft, &unified_ctx, effective_prev, hist_opt)?;
    let total_ms = u64::try_from(t_tag.elapsed().as_millis()).unwrap_or(u64::MAX);
    match uni_dec {
        chime_rewrite::VoiceRepairDecision::ReplacePrev(repaired_prev)
            if effective_prev
                .is_some_and(|prev| is_safe_replace_prev(prev, &active_draft, &repaired_prev)) =>
        {
            Some(build_semantic_repair_outcome(
                utt,
                &unified_ctx,
                repaired_prev,
                true,
                total_ms,
                "UNIFIED_POLISH_REPLACE_PREV",
                "unified_speculative_polish_replace_prev",
            ))
        }
        chime_rewrite::VoiceRepairDecision::ReplacePrev(_) => {
            // Alignment/edit-distance guard rejected unsafe previous-sentence rewrite; preserve
            // current utterance as formatted append instead of corrupting `prev_commit`.
            let formatted = format_only_keep_text(&active_draft);
            Some(DeliverPass2Outcome {
                text: formatted.clone(),
                replace_prev: false,
                noop: false,
                rag_hits: unified_ctx,
                pass2_raw: "[UNIFIED_POLISH_REPLACE_PREV_GUARDED]".to_string(),
                pass2_ms: total_ms,
                noop_guarded: false,
                guard_reason: "replace_prev_alignment_guarded",
                post_guard_text: formatted,
            })
        }
        chime_rewrite::VoiceRepairDecision::Edit(polished_tail)
            if is_safe_semantic_repair_edit(&active_draft, &polished_tail) =>
        {
            let full_polished = match cached_prefix {
                Some(ref pre) => stitch_polished_segments(pre, &polished_tail),
                None => polished_tail,
            };
            let guard_reason = if cached_prefix.is_some() {
                "unified_speculative_polish_prepolished"
            } else {
                "unified_speculative_polish"
            };
            Some(build_semantic_repair_outcome(
                utt,
                &unified_ctx,
                full_polished,
                false,
                total_ms,
                "UNIFIED_SPECULATIVE_POLISH",
                guard_reason,
            ))
        }
        chime_rewrite::VoiceRepairDecision::Cancel
            if cached_prefix.is_none() && should_allow_noop(draft) =>
        {
            Some(DeliverPass2Outcome {
                text: String::new(),
                replace_prev: false,
                noop: true,
                rag_hits: unified_ctx,
                pass2_raw: "[UNIFIED_SPECULATIVE_POLISH][CANCEL]".to_string(),
                pass2_ms: total_ms,
                noop_guarded: false,
                guard_reason: "unified_speculative_polish_cancel",
                post_guard_text: String::new(),
            })
        }
        chime_rewrite::VoiceRepairDecision::Keep => {
            // Deterministic post-processing MUST NOT alter content when Pass-2 explicitly chose
            // `Keep`; apply formatting/spacing transforms only (`clade:RFC-64` M3.3).
            let clean_tail = format_only_keep_text(&active_draft);
            let full_clean = match cached_prefix {
                Some(ref pre) => stitch_polished_segments(pre, &clean_tail),
                None => clean_tail,
            };
            let guard_reason = if cached_prefix.is_some() {
                "unified_speculative_polish_prepolished_keep"
            } else {
                "unified_speculative_polish_keep"
            };
            Some(DeliverPass2Outcome {
                text: full_clean.clone(),
                replace_prev: false,
                noop: false,
                rag_hits: unified_ctx,
                pass2_raw: "[UNIFIED_SPECULATIVE_POLISH_KEEP]".to_string(),
                pass2_ms: total_ms,
                noop_guarded: false,
                guard_reason,
                post_guard_text: full_clean,
            })
        }
        chime_rewrite::VoiceRepairDecision::Edit(_)
        | chime_rewrite::VoiceRepairDecision::Cancel => None,
    }
}

/// Lightweight fallback Pass-2 path when the optional 6-layer `BidirEditTagger` is installed
/// without the primary `Qwen3-1.7B` Unified Polish backend.
fn try_edit_tagger_pass2(
    tagger: &BidirEditTagger,
    utt: &ActiveUtterance,
    draft: &str,
    rag_hits: &[String],
    allow_rewrite: bool,
) -> Option<DeliverPass2Outcome> {
    let t_tag = Instant::now();
    let prev_opt = (!utt.prev_commit.trim().is_empty()).then_some(utt.prev_commit.as_str());
    let decision = tagger
        .edit_draft_with_prev(draft, rag_hits, prev_opt, allow_rewrite)
        .ok()?;
    let pass2_ms = u64::try_from(t_tag.elapsed().as_millis()).unwrap_or(u64::MAX);
    match decision {
        EditTagDecision::Append(edited)
        | EditTagDecision::SemanticRepair {
            fast_fallback: edited,
            ..
        } => {
            let (body, noop_guarded, guard_reason) =
                if edited.trim().is_empty() && !should_allow_noop(draft) {
                    (
                        clean_transcript_with_style(draft, VoiceOutputStyle::LightClean),
                        true,
                        "edit_tagger_empty_guarded",
                    )
                } else {
                    (edited, false, "bidir_edit_tagger")
                };
            let final_text = finalize_pass2_text(utt, rag_hits, &body);
            Some(DeliverPass2Outcome {
                text: final_text,
                replace_prev: false,
                noop: false,
                rag_hits: rag_hits.to_vec(),
                pass2_raw: format!("[EDIT_TAG]{body}"),
                pass2_ms,
                noop_guarded,
                guard_reason,
                post_guard_text: body,
            })
        }
        EditTagDecision::AbortNoop if should_allow_noop(draft) => Some(DeliverPass2Outcome {
            text: String::new(),
            replace_prev: false,
            noop: true,
            rag_hits: rag_hits.to_vec(),
            pass2_raw: "[EDIT_TAG][NOOP]".to_string(),
            pass2_ms,
            noop_guarded: false,
            guard_reason: "bidir_edit_tagger_noop",
            post_guard_text: String::new(),
        }),
        EditTagDecision::AbortNoop => {
            let fallback = clean_transcript_with_style(draft, VoiceOutputStyle::LightClean);
            let final_text = finalize_pass2_text(utt, rag_hits, &fallback);
            Some(DeliverPass2Outcome {
                text: final_text,
                replace_prev: false,
                noop: false,
                rag_hits: rag_hits.to_vec(),
                pass2_raw: "[EDIT_TAG][NOOP]".to_string(),
                pass2_ms,
                noop_guarded: true,
                guard_reason: "edit_tagger_noop_guarded",
                post_guard_text: fallback,
            })
        }
        EditTagDecision::RewritePrev => None,
    }
}

pub(super) fn retrieve_pass2_rag_hits(utt: &ActiveUtterance, draft: &str) -> Vec<String> {
    // Tier-0: verified personal acoustic confusion hits (`clade:RFC-121` §3.1, `confirm >= 1`)
    // take top priority so Pass-2 Rewrite-LoRA receives exact canonical targets first.
    let mut rag_hits = utt.personal_confusions.retrieve_ctx_for_draft(draft, 6);
    // Prioritize verified personal memory next, then supplement with mounted `.imepack`
    // domain/technical & poetry phonetic hits (`clade:RFC-119`).
    for hit in utt.phonetic_memory.retrieve_for_draft(draft, 6) {
        if !rag_hits.iter().any(|t| t.eq_ignore_ascii_case(&hit)) && rag_hits.len() < 10 {
            rag_hits.push(hit);
        }
    }
    for hit in utt.pack_rag.retrieve_for_draft(draft, 6) {
        if !rag_hits.iter().any(|t| t.eq_ignore_ascii_case(&hit)) && rag_hits.len() < 10 {
            rag_hits.push(hit);
        }
    }
    rag_hits
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
pub(super) fn execute_deliver_pass2(
    eng: &Qwen3AsrEngine,
    edit_tagger: Option<&BidirEditTagger>,
    utt: &ActiveUtterance,
    draft: &str,
    allow_rewrite: bool,
    allow_semantic_gate: bool,
    max_tokens: usize,
    pass1_conf: Option<&crate::model::TranscriptConfidence>,
    lm_rescue: Option<&VoiceLmRescueRpcResponse>,
    lm_rescued_changed: bool,
) -> DeliverPass2Outcome {
    let rag_hits = retrieve_pass2_rag_hits(utt, draft);

    // Stage B primary neural authority: Unified Speculative `Qwen3-1.7B` Polish (`Rewrite-LoRA
    // v16`).
    if allow_semantic_gate
        && let Some(outcome) = try_unified_polish_pass2(
            eng,
            utt,
            draft,
            &rag_hits,
            allow_rewrite,
            pass1_conf,
            lm_rescue,
            lm_rescued_changed,
        )
    {
        return outcome;
    }

    if let Some(tagger) = edit_tagger
        && let Some(outcome) = try_edit_tagger_pass2(tagger, utt, draft, &rag_hits, allow_rewrite)
    {
        return outcome;
    }
    if !eng.supports_deliver_mode() {
        let cleaned = clean_transcript_with_style(draft, VoiceOutputStyle::LightClean);
        let final_text = finalize_pass2_text(utt, &rag_hits, &cleaned);
        return DeliverPass2Outcome {
            text: final_text,
            replace_prev: false,
            noop: false,
            rag_hits,
            pass2_raw: format!("[STOCK_FALLBACK]{cleaned}"),
            pass2_ms: 0,
            noop_guarded: false,
            guard_reason: "stock_acoustic_light_clean_fallback",
            post_guard_text: cleaned,
        };
    }
    let deliv_sys = build_deliver_system_prompt_with_rag(
        &rag_hits,
        if allow_rewrite { &utt.prev_commit } else { "" },
    );
    let t_p2 = Instant::now();
    let deliv_raw = eng
        .deliver_text(&deliv_sys, draft, max_tokens)
        .unwrap_or_else(|_| format!("{APPEND_PREFIX}{draft}"));
    let pass2_ms = u64::try_from(t_p2.elapsed().as_millis()).unwrap_or(u64::MAX);

    let mut noop_guarded = false;
    let mut guard_reason: &'static str = "none";
    let mut post_guard_text = String::new();
    let mut replace_prev = false;
    let mut noop = false;

    let raw_guarded: Option<String> = match parse_deliver_output(&deliv_raw, allow_rewrite) {
        DeliverAction::Append(body) => {
            if let Some(reason) =
                pass2_protocol_or_script_violation(&deliv_raw, allow_rewrite, draft, body)
            {
                noop_guarded = true;
                guard_reason = reason;
                let pg = clean_transcript_with_style(draft, VoiceOutputStyle::LightClean);
                post_guard_text.clone_from(&pg);
                Some(pg)
            } else if allow_rewrite && has_appended_prev_leak(&utt.prev_commit, draft, body) {
                noop_guarded = true;
                guard_reason = "append_prev_leak_retry";
                let fb = retry_append_only_deliver(eng, &rag_hits, draft, max_tokens);
                post_guard_text.clone_from(&fb);
                Some(fb)
            } else if is_severe_append_truncation(draft, body) {
                noop_guarded = true;
                guard_reason = "append_truncation";
                let pg = clean_transcript_with_style(draft, VoiceOutputStyle::LightClean);
                post_guard_text.clone_from(&pg);
                Some(pg)
            } else {
                let fixed = repair_doubled_char_hallucination(draft, body);
                if fixed != body {
                    guard_reason = "doubled_char_repair";
                }
                post_guard_text.clone_from(&fixed);
                Some(fixed)
            }
        }
        DeliverAction::Rewrite(body) => {
            if is_valid_rewrite_action(&utt.prev_commit, draft, body) {
                replace_prev = true;
                if body.trim().is_empty() {
                    None
                } else {
                    let fixed = repair_doubled_char_hallucination(draft, body);
                    if fixed != body {
                        guard_reason = "doubled_char_repair";
                    }
                    post_guard_text.clone_from(&fixed);
                    Some(fixed)
                }
            } else {
                noop_guarded = true;
                guard_reason = "false_rewrite_retry";
                let fb = retry_append_only_deliver(eng, &rag_hits, draft, max_tokens);
                post_guard_text.clone_from(&fb);
                Some(fb)
            }
        }
        DeliverAction::Noop if should_allow_noop(draft) => {
            noop = true;
            None
        }
        DeliverAction::Noop => {
            noop_guarded = true;
            guard_reason = "stray_noop";
            let pg = clean_transcript_with_style(draft, VoiceOutputStyle::LightClean);
            post_guard_text.clone_from(&pg);
            Some(pg)
        }
    };

    let text = raw_guarded.map_or_else(String::new, |guarded| {
        finalize_pass2_text(utt, &rag_hits, &guarded)
    });

    DeliverPass2Outcome {
        text,
        replace_prev,
        noop,
        rag_hits,
        pass2_raw: deliv_raw,
        pass2_ms,
        noop_guarded,
        guard_reason,
        post_guard_text,
    }
}
