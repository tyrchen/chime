//! Personal acoustic/spelling confusion graph (`RFC-121`), numeral-slot template repair, and
//! worker `confusions:` control-line parsing.

use chime_lexicon::{
    CompiledDict, PersonalConfusionEntry, acoustic_plausibility, is_template_confusion_slip,
    normalize_confusion_slip, parse_numeral_slot_token,
};
use chime_phonetics::{SyllableId, lookup_syllable};
use pinyin::ToPinyinMulti;

use super::phonetics::{cross_lingual_voicing_fold, english_phonetic_key, is_cjk_han};

/// Runtime lookup index for verified personal acoustic/spelling confusion mappings
/// (`slip -> canonical`, `clade:RFC-121` §3.1).
///
/// - `confirm_count == 1`: contributes `canonical` to Pass-1 `HotwordBiasTrie` and Pass-2 `[CTX]`
///   whenever `slip_norm` appears in the Pass-1 draft.
/// - `confirm_count >= 2`: deterministically repairs OOV, multi-token (`F C -> RFC`, `Get Up ->
///   GitHub`), or CJK (`哭得 -> CUDA`) slips after Pass-2 polish without ever blindly overwriting
///   common single English words (`Time`).
#[derive(Debug, Default, Clone)]
pub struct PersonalConfusionGraph {
    entries: Vec<PersonalConfusionEntry>,
}

impl PersonalConfusionGraph {
    /// Builds a confusion graph sorted by descending slip length so longer multi-token slips
    /// match before shorter substrings.
    #[must_use]
    pub fn from_entries(mut entries: Vec<PersonalConfusionEntry>) -> Self {
        entries.retain(|e| e.enabled && !e.slip_norm.is_empty() && !e.canonical.is_empty());
        entries.sort_by(|a, b| {
            b.slip_norm
                .len()
                .cmp(&a.slip_norm.len())
                .then_with(|| b.confirm_count.cmp(&a.confirm_count))
                .then_with(|| a.slip_norm.cmp(&b.slip_norm))
        });
        Self { entries }
    }

    /// Returns `true` when no active confusion entries are loaded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns unique verified `canonical` surfaces for Pass-1 `HotwordBiasTrie` seeding.
    #[must_use]
    pub fn hotword_seed_terms(&self) -> Vec<String> {
        let mut out = Vec::new();
        for e in &self.entries {
            if is_template_confusion_slip(&e.slip_norm) {
                if let Some(stem) = e.canonical.strip_suffix(" <n>") {
                    for seed in [format!("{stem} 1"), format!("{stem} 2"), stem.to_string()] {
                        if !out.iter().any(|t: &String| t.eq_ignore_ascii_case(&seed)) {
                            out.push(seed);
                        }
                    }
                }
                continue;
            }
            if !out
                .iter()
                .any(|t: &String| t.eq_ignore_ascii_case(&e.canonical))
            {
                out.push(e.canonical.clone());
            }
        }
        out
    }

    /// Retrieves verified `canonical` targets whose `slip_norm` occurs inside `draft`
    /// (`confirm_count >= 1`) so Pass-2 Rewrite-LoRA receives exact `[CTX]` biasing.
    #[must_use]
    pub fn retrieve_ctx_for_draft(&self, draft: &str, max_hits: usize) -> Vec<String> {
        if self.entries.is_empty() || draft.trim().is_empty() || max_hits == 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        for e in &self.entries {
            if is_template_confusion_slip(&e.slip_norm) {
                if let (Some(slip_stem), Some(canon_stem)) = (
                    e.slip_norm.strip_suffix(" <n>"),
                    e.canonical.strip_suffix(" <n>"),
                ) {
                    for hit in match_template_numeral_hits(draft, slip_stem, canon_stem) {
                        if !out.iter().any(|t: &String| t.eq_ignore_ascii_case(&hit)) {
                            out.push(hit);
                            if out.len() >= max_hits {
                                return out;
                            }
                        }
                    }
                }
                continue;
            }
            if contains_confusion_slip(draft, &e.slip_norm)
                && !out
                    .iter()
                    .any(|t: &String| t.eq_ignore_ascii_case(&e.canonical))
            {
                out.push(e.canonical.clone());
                if out.len() >= max_hits {
                    break;
                }
            }
        }
        out
    }

    /// Deterministically repairs high-confidence (`confirm_count >= 2`) personal slips after
    /// Pass-2 polish, respecting ASCII token boundaries and protecting common single English words
    /// present in `en_dict`.
    #[must_use]
    pub fn apply_direct_repairs(&self, text: &str, en_dict: Option<&CompiledDict>) -> String {
        if self.entries.is_empty() || text.trim().is_empty() {
            return text.to_string();
        }
        let mut cur = text.to_string();
        for e in &self.entries {
            if is_template_confusion_slip(&e.slip_norm) {
                if e.enabled
                    && e.confirm_count >= 2
                    && let (Some(slip_stem), Some(canon_stem)) = (
                        e.slip_norm.strip_suffix(" <n>"),
                        e.canonical.strip_suffix(" <n>"),
                    )
                {
                    cur = apply_template_numeral_repair(&cur, slip_stem, canon_stem);
                }
                continue;
            }
            let is_common_in_dict = if e.slip_norm.is_ascii() {
                !e.slip_norm.contains(' ')
                    && en_dict
                        .and_then(|d| d.lookup_english(&e.slip_norm))
                        .is_some_and(|w| w.log_prob >= -11.5)
            } else {
                en_dict.is_some_and(|d| {
                    let syls: Vec<SyllableId> = e
                        .slip_norm
                        .chars()
                        .filter_map(|c| {
                            c.to_pinyin_multi()
                                .and_then(|m| m.into_iter().next())
                                .and_then(|p| lookup_syllable(p.plain()))
                        })
                        .collect();
                    let mut hits = Vec::new();
                    if !syls.is_empty() && syls.len() == e.slip_norm.chars().count() {
                        d.lookup_exact_into(&syls, 16, &mut hits);
                    }
                    hits.iter()
                        .any(|w| w.surface == e.slip_norm && w.log_prob >= -10.0)
                })
            };
            if !e.is_direct_repair_eligible(is_common_in_dict) {
                continue;
            }
            cur = replace_confusion_slip_bounded(&cur, &e.slip_norm, &e.canonical);
        }
        cur
    }
}

/// Scans `text` for `<word> <numeral>` (space-separated `"face one"`, `"Face Two"`, `"face 1"`)
/// or attached `<word><cjk_numeral>` (`"Face六"`, `"face一"`) whose word stem phonetically matches
/// a session `<canon_stem> <digit>` phrase (e.g. `"phase 1"` in live context), replacing them
/// cleanly while NEVER touching `"Hugging Face"` or `"Face ID"`.
pub(super) fn apply_phonetic_numeral_phrase_scan(text: &str, stems: &[(String, String)]) -> String {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n + 8);
    let mut i = 0usize;
    let mut changed = false;

    while i < n {
        if !bytes[i].is_ascii_alphabetic() {
            let ch = text[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        let left_ok = i == 0 || !is_ascii_word_byte(bytes[i - 1]);
        let start = i;
        while i < n && bytes[i].is_ascii_alphabetic() {
            i += 1;
        }
        let word = &text[start..i];
        if left_ok
            && (3..=20).contains(&word.len())
            && let Some((num_digit, end_pos)) = parse_following_numeral_slot(text, i)
        {
            let lower = word.to_ascii_lowercase();
            let word_skel = cross_lingual_voicing_fold(&english_phonetic_key(&lower));
            if let Some((_, canon_stem)) = stems.iter().find(|(skel, cs)| {
                !cs.eq_ignore_ascii_case(word)
                    && *skel == word_skel
                    && acoustic_plausibility(&lower, cs) >= 0.65
            }) {
                out.push_str(canon_stem);
                out.push(' ');
                out.push_str(&num_digit);
                i = end_pos;
                changed = true;
                continue;
            }
        }
        out.push_str(word);
    }
    if changed { out } else { text.to_string() }
}

/// Parses a numeral slot immediately following an ASCII word at byte index `after_word`:
/// - space-separated English/Arabic/CJK numeral (`" one"`, `" Two"`, `" 1"`, `" 一"`, `" 六"`), OR
/// - directly attached CJK numeral (`"六"`, `"八"`, `"一"`, `"二"`) or ASCII digit (`"1"`, `"2"`).
///
/// Returns `(canonical_arabic_digit, byte_end_exclusive)`.
fn parse_following_numeral_slot(text: &str, after_word: usize) -> Option<(String, usize)> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    if after_word >= n {
        return None;
    }
    // Case 1: optional single space followed by ASCII word/digit or single CJK numeral.
    if bytes[after_word] == b' ' {
        let mut p = after_word + 1;
        while p < n && bytes[p] == b' ' {
            p += 1;
        }
        if p >= n {
            return None;
        }
        if bytes[p].is_ascii_alphanumeric() {
            let s = p;
            while p < n && bytes[p].is_ascii_alphanumeric() {
                p += 1;
            }
            let tok = &text[s..p];
            if let Some(d) = parse_numeral_slot_token(tok) {
                return Some((d, p));
            }
            return None;
        }
        if let Some(ch) = text[p..].chars().next() {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            if let Some(d) = parse_numeral_slot_token(s) {
                return Some((d, p + ch.len_utf8()));
            }
        }
        return None;
    }
    // Case 2: attached ASCII digit (`Face1`, `Face2`).
    if bytes[after_word].is_ascii_digit() {
        let mut p = after_word;
        while p < n && bytes[p].is_ascii_digit() {
            p += 1;
        }
        if p < n && bytes[p].is_ascii_alphabetic() {
            return None;
        }
        let tok = &text[after_word..p];
        if let Some(d) = parse_numeral_slot_token(tok) {
            return Some((d, p));
        }
        return None;
    }
    // Case 3: directly attached CJK numeral (`Face六`, `Face八`, `face一`).
    if let Some(ch) = text[after_word..].chars().next()
        && is_cjk_han(ch)
    {
        let mut buf = [0u8; 4];
        let s = ch.encode_utf8(&mut buf);
        if let Some(d) = parse_numeral_slot_token(s) {
            return Some((d, after_word + ch.len_utf8()));
        }
    }
    None
}

fn match_template_numeral_hits(text: &str, slip_stem: &str, canon_stem: &str) -> Vec<String> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut hits = Vec::new();
    let mut i = 0usize;
    while i < n {
        if !bytes[i].is_ascii_alphabetic() {
            let ch = text[i..].chars().next().unwrap_or(' ');
            i += ch.len_utf8();
            continue;
        }
        let left_ok = i == 0 || !is_ascii_word_byte(bytes[i - 1]);
        let start = i;
        while i < n && bytes[i].is_ascii_alphabetic() {
            i += 1;
        }
        let word = &text[start..i];
        if left_ok
            && word.eq_ignore_ascii_case(slip_stem)
            && let Some((num_digit, end_pos)) = parse_following_numeral_slot(text, i)
        {
            hits.push(format!("{canon_stem} {num_digit}"));
            i = end_pos;
        }
    }
    hits
}

fn apply_template_numeral_repair(text: &str, slip_stem: &str, canon_stem: &str) -> String {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n + 8);
    let mut i = 0usize;
    let mut changed = false;
    while i < n {
        if !bytes[i].is_ascii_alphabetic() {
            let ch = text[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        let left_ok = i == 0 || !is_ascii_word_byte(bytes[i - 1]);
        let start = i;
        while i < n && bytes[i].is_ascii_alphabetic() {
            i += 1;
        }
        let word = &text[start..i];
        if left_ok
            && word.eq_ignore_ascii_case(slip_stem)
            && let Some((num_digit, end_pos)) = parse_following_numeral_slot(text, i)
        {
            out.push_str(canon_stem);
            out.push(' ');
            out.push_str(&num_digit);
            i = end_pos;
            changed = true;
            continue;
        }
        out.push_str(word);
    }
    if changed { out } else { text.to_string() }
}

fn is_ascii_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn contains_confusion_slip(text: &str, slip_norm: &str) -> bool {
    if slip_norm.is_empty() {
        return false;
    }
    if slip_norm.is_ascii() {
        let lower = text.to_ascii_lowercase();
        let bytes = lower.as_bytes();
        let mut search_from = 0usize;
        while let Some(rel) = lower[search_from..].find(slip_norm) {
            let start = search_from + rel;
            let end = start + slip_norm.len();
            let left_ok = start == 0 || !is_ascii_word_byte(bytes[start - 1]);
            let right_ok = end == bytes.len() || !is_ascii_word_byte(bytes[end]);
            if left_ok && right_ok {
                return true;
            }
            search_from = start + 1;
        }
        false
    } else {
        text.contains(slip_norm)
    }
}

fn replace_confusion_slip_bounded(text: &str, slip_norm: &str, canonical: &str) -> String {
    if slip_norm.is_empty() {
        return text.to_string();
    }
    if !slip_norm.is_ascii() {
        return text.replace(slip_norm, canonical);
    }
    let lower = text.to_ascii_lowercase();
    let lower_bytes = lower.as_bytes();
    let orig_bytes = text.as_bytes();
    if lower_bytes.len() != orig_bytes.len() {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    let mut changed = false;
    while cursor < lower.len() {
        if let Some(rel) = lower[cursor..].find(slip_norm) {
            let start = cursor + rel;
            let end = start + slip_norm.len();
            let left_ok = start == 0 || !is_ascii_word_byte(lower_bytes[start - 1]);
            let right_ok = end == lower_bytes.len() || !is_ascii_word_byte(lower_bytes[end]);
            if left_ok && right_ok {
                out.push_str(&text[cursor..start]);
                out.push_str(canonical);
                cursor = end;
                changed = true;
            } else {
                let next_ch_len = text[start..].chars().next().map_or(1, char::len_utf8);
                out.push_str(&text[cursor..start + next_ch_len]);
                cursor = start + next_ch_len;
            }
        } else {
            out.push_str(&text[cursor..]);
            break;
        }
    }
    if changed { out } else { text.to_string() }
}

/// Parses a serialized `confusions: slip=>canonical=>count | ...` control line into
/// [`PersonalConfusionEntry`] items.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn parse_confusions_control_line(rest: &str) -> Vec<PersonalConfusionEntry> {
    let mut out = Vec::new();
    for item in rest.split('|') {
        let trimmed = item.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split("=>");
        let Some(slip_raw) = parts.next().map(str::trim).filter(|s| !s.is_empty()) else {
            continue;
        };
        let Some(canonical) = parts.next().map(str::trim).filter(|s| !s.is_empty()) else {
            continue;
        };
        let confirm_count = parts
            .next()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(1);
        let slip_norm = normalize_confusion_slip(slip_raw);
        if slip_norm.is_empty() {
            continue;
        }
        out.push(PersonalConfusionEntry {
            slip_norm,
            slip_raw: slip_raw.to_string(),
            canonical: canonical.to_string(),
            context_tags: String::new(),
            confirm_count,
            confidence: (0.55 + 0.15 * (confirm_count as f32)).min(0.99),
            source: "user_store".to_string(),
            last_seen_secs: 0,
            enabled: true,
        });
    }
    out
}
