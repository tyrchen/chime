//! Unified bilingual lifetime personal memory index (`PhoneticMemoryIndex`).

use std::collections::{HashMap, HashSet};

use chime_lexicon::{CompiledDict, decompose_word_numeral_phrase};
use pinyin::ToPinyinMulti;

use super::{
    confusions::apply_phonetic_numeral_phrase_scan,
    phonetics::{
        DraftBilingualContext, ascii_casing_score, ascii_edit_distance, build_bilingual_entry,
        char_fuzzy_syllables, cross_lingual_voicing_fold, english_phonetic_key, expand_keys,
        is_cjk_han, is_near_phonetic_match, is_one_dropped_syllable_match,
        is_two_char_medial_glide_match, normalize_en_for_translit,
        normalize_pinyin_syl_for_translit, shared_hanzi_count,
    },
};

/// A single CJK entry in the lifetime phonetic memory index.
#[derive(Debug, Clone)]
struct PhoneticEntry {
    surface: String,
    /// Primary fuzzy-normalized syllable sequence (one per CJK character).
    fuzzy_syls: Vec<String>,
    /// Rank priority (smaller index in the pre-ranked lifetime list = higher personal frequency).
    rank: usize,
}

/// A single ASCII / alphanumeric / mixed-script entry in the unified bilingual phonetic memory
/// index (e.g. `4-bit`, `Hydrogen`, `worktree`, `Qwen3`, `Fn`, `A100`).
#[derive(Debug, Clone)]
pub(super) struct BilingualEntry {
    pub(super) surface: String,
    pub(super) compact_lower: String,
    pub(super) alpha_raw: String,
    pub(super) alpha_skel: String,
    pub(super) digit_syls: Vec<&'static str>,
    pub(super) rank: usize,
}

/// In-memory unified bilingual phonetic index over a user's lifetime high-information personal
/// entities (both CJK Mandarin and ASCII / alphanumeric / mixed tech terms).
#[derive(Debug, Default, Clone)]
pub struct PhoneticMemoryIndex {
    /// Exact fuzzy-key (`"sou|jin|ti"`) -> indices into `entries`.
    exact: HashMap<String, Vec<usize>>,
    /// Entries grouped by character length (`2..=6`) for fast 1-syllable near-phonetic scans on
    /// 3..=5 char spans (`圣下门` -> `上下文`).
    by_len: HashMap<usize, Vec<usize>>,
    entries: Vec<PhoneticEntry>,
    /// Unified ASCII / alphanumeric / mixed-script personal entities matched via general
    /// cross-lingual digit-to-Mandarin + Metaphone-style consonant-skeleton alignment.
    bilingual_entries: Vec<BilingualEntry>,
}

impl PhoneticMemoryIndex {
    /// Returns all indexed CJK and bilingual personal entity surfaces (ordered by priority) for
    /// decoding-time hotword prefix trie construction (`clade:RFC-64` M3.2).
    #[must_use]
    pub fn all_terms(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(self.entries.len() + self.bilingual_entries.len());
        for e in &self.entries {
            out.push(e.surface.clone());
        }
        for b in &self.bilingual_entries {
            out.push(b.surface.clone());
        }
        out
    }

    /// Builds a unified bilingual phonetic index from pre-ranked lifetime personal entity surfaces
    /// (highest priority first), covering BOTH CJK 2..=6 char entities (with heteronym &
    /// near-phonetic support) AND ASCII/alphanumeric/mixed entities (`4-bit`, `Hydrogen`, `Fn`,
    /// `worktree`, `Qwen3`) through one general phonetic retrieval path.
    #[must_use]
    pub fn from_terms<'a, I>(terms: I) -> Self
    where
        I: IntoIterator<Item = &'a str>,
    {
        let mut idx = Self::default();
        let mut seen_cjk = HashSet::new();
        let mut seen_bilingual: HashMap<String, usize> = HashMap::new();
        for (rank, raw) in terms.into_iter().enumerate() {
            let surf = raw.trim();
            if surf.is_empty() {
                continue;
            }
            let chars: Vec<char> = surf.chars().collect();
            let len = chars.len();
            if (2..=6).contains(&len) && chars.iter().all(|&c| is_cjk_han(c)) {
                if !seen_cjk.insert(surf.to_string()) {
                    continue;
                }
                let per_char_opts: Vec<Vec<String>> =
                    chars.iter().map(|&c| char_fuzzy_syllables(c)).collect();
                if per_char_opts.iter().any(Vec::is_empty) {
                    continue;
                }
                let primary: Vec<String> = per_char_opts.iter().map(|v| v[0].clone()).collect();
                let entry_idx = idx.entries.len();
                idx.entries.push(PhoneticEntry {
                    surface: surf.to_string(),
                    fuzzy_syls: primary,
                    rank,
                });
                idx.by_len.entry(len).or_default().push(entry_idx);

                // Index primary + up to 4 heteronym combinations so multi-pronunciation words like
                // `重`/`长`/`行` match reliably.
                let mut keys = Vec::with_capacity(4);
                expand_keys(
                    &per_char_opts,
                    0,
                    &mut Vec::with_capacity(len),
                    &mut keys,
                    4,
                );
                for key in keys {
                    idx.exact.entry(key).or_default().push(entry_idx);
                }
            } else if surf.chars().any(|c| c.is_ascii_alphanumeric())
                && let Some(be) = build_bilingual_entry(surf, rank)
            {
                if let Some(&existing_idx) = seen_bilingual.get(&be.compact_lower) {
                    // Canonical casing preservation (`clade:RFC-119`): if a lowercase terminal/path
                    // token (`mailflow`, `chime`) entered before its canonical capitalized form
                    // (`Mailflow`, `Chime`, `PyTorch`), upgrade the indexed surface in place.
                    if ascii_casing_score(&be.surface)
                        > ascii_casing_score(&idx.bilingual_entries[existing_idx].surface)
                    {
                        idx.bilingual_entries[existing_idx].surface = be.surface;
                    }
                } else {
                    let bidx = idx.bilingual_entries.len();
                    seen_bilingual.insert(be.compact_lower.clone(), bidx);
                    idx.bilingual_entries.push(be);
                }
            }
        }
        idx
    }

    /// Returns `true` when the index has no indexed personal entities.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty() && self.bilingual_entries.is_empty()
    }

    /// Scans Pass 1 `draft` for both CJK spans (exact fuzzy pinyin + 1-syllable near-phonetic) and
    /// ASCII / alphanumeric / cross-lingual spans (compact lexical match, cross-lingual Mandarin
    /// digit + consonant-skeleton match such as `四比特 -> 4-bit`, and general English phonetic
    /// skeleton match such as `Hydrgen / Hedger -> Hydrogen`), returning up to `max_hits` entities
    /// ordered by match strength and personal rank.
    #[must_use]
    pub fn retrieve_for_draft(&self, draft: &str, max_hits: usize) -> Vec<String> {
        if self.is_empty() || max_hits == 0 || draft.trim().is_empty() {
            return Vec::new();
        }
        let chars: Vec<char> = draft.chars().collect();
        let n = chars.len();

        // Precompute fuzzy syllables once per character in `draft` (`O(n)`).
        let char_opts: Vec<Vec<String>> = chars
            .iter()
            .map(|&c| {
                if is_cjk_han(c) {
                    char_fuzzy_syllables(c)
                } else {
                    Vec::new()
                }
            })
            .collect();

        // Track `(tier, rank)` per matched CJK entry_idx:
        //   tier 0 = exact fuzzy-pinyin match (`受精体 -> 瘦金体`),
        //   tier 1 = strong near-phonetic match on 3..=5 chars (`圣下门 -> 上下文`).
        let mut best_match: HashMap<usize, (u8, usize)> = HashMap::new();

        if !self.entries.is_empty() && n >= 2 {
            for span_len in (2..=5).rev() {
                if n < span_len {
                    continue;
                }
                for start in 0..=(n - span_len) {
                    if (start..start + span_len).any(|i| char_opts[i].is_empty()) {
                        continue;
                    }
                    let span_str: String = chars[start..start + span_len].iter().collect();

                    // 1. Exact fuzzy-pinyin lookup (handles `in/ing`, `en/eng`, `an/ang`, `z/zh`,
                    //    `c/ch`, `s/sh`, `n/l`, `f/h`, and heteronyms in O(1)).
                    let mut span_keys = Vec::with_capacity(4);
                    expand_keys(
                        &char_opts[start..start + span_len],
                        0,
                        &mut Vec::with_capacity(span_len),
                        &mut span_keys,
                        4,
                    );
                    for key in &span_keys {
                        if let Some(indices) = self.exact.get(key) {
                            for &eidx in indices {
                                let entry = &self.entries[eidx];
                                if entry.surface == span_str {
                                    continue;
                                }
                                best_match
                                    .entry(eidx)
                                    .and_modify(|cur| {
                                        if (0, entry.rank) < *cur {
                                            *cur = (0, entry.rank);
                                        }
                                    })
                                    .or_insert((0, entry.rank));
                            }
                        }
                    }

                    // 2. Near-phonetic match (3..=5 char tier 1, 2-char medial-glide tier 2).
                    self.scan_near_phonetic_span(
                        &char_opts[start..start + span_len],
                        &span_str,
                        &mut best_match,
                    );
                }
            }
        }

        let mut hits: Vec<(u8, usize, String)> = best_match
            .into_iter()
            .map(|(eidx, (tier, rank))| (tier, rank, self.entries[eidx].surface.clone()))
            .collect();

        if !self.bilingual_entries.is_empty() {
            let draft_ctx = DraftBilingualContext::new(draft, &chars, &char_opts);
            for be in &self.bilingual_entries {
                if let Some(tier) = draft_ctx.match_tier(be) {
                    hits.push((tier, be.rank, be.surface.clone()));
                }
            }
        }

        hits.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut out = Vec::with_capacity(max_hits);
        for (_, _, surf) in hits {
            if !out.contains(&surf) {
                out.push(surf);
                if out.len() >= max_hits {
                    break;
                }
            }
        }
        out
    }

    fn scan_near_phonetic_span(
        &self,
        span_opts: &[Vec<String>],
        span_str: &str,
        best_match: &mut HashMap<usize, (u8, usize)>,
    ) {
        let span_len = span_opts.len();
        let span_primary: Vec<&str> = span_opts.iter().map(|v| v[0].as_str()).collect();
        if let Some(cands) = self.by_len.get(&span_len) {
            for &eidx in cands {
                if best_match.contains_key(&eidx) {
                    continue;
                }
                let entry = &self.entries[eidx];
                if entry.surface == span_str {
                    continue;
                }
                if span_len >= 3 {
                    if is_near_phonetic_match(&span_primary, &entry.fuzzy_syls) {
                        best_match.insert(eidx, (1, entry.rank));
                    }
                } else if span_len == 2
                    && is_two_char_medial_glide_match(&span_primary, &entry.fuzzy_syls)
                {
                    best_match.insert(eidx, (2, entry.rank));
                }
            }
        }
        // 1-dropped-syllable subsequence match for 5..=6 char personal entities (`span_len >= 4`):
        // catches unstressed syllable elision in fast Mandarin speech (`地性原理` [4] ->
        // `第一性原理` [5]) while requiring >= 2 exact matching Hanzi characters so ordinary 3-char
        // phrases (`种问题` in `这种问题`) can never falsely collide with 4-char entities
        // (`中文字体`, #762).
        if (4..=5).contains(&span_len)
            && let Some(longer_cands) = self.by_len.get(&(span_len + 1))
        {
            for &eidx in longer_cands {
                if best_match.contains_key(&eidx) {
                    continue;
                }
                let entry = &self.entries[eidx];
                if is_one_dropped_syllable_match(&span_primary, &entry.fuzzy_syls)
                    && shared_hanzi_count(span_str, &entry.surface) >= 2
                {
                    best_match.insert(eidx, (1, entry.rank));
                }
            }
        }
    }

    /// Deterministically repairs unambiguous 1-dropped-syllable personal entity slips on 5..=6 char
    /// CJK entities (e.g. `地性原理` -> `第一性原理`) when Pass 2 leaves them uncorrected.
    #[must_use]
    pub fn apply_dropped_syllable_entity_repairs(&self, text: &str) -> String {
        if self.entries.is_empty() || text.chars().count() < 4 {
            return text.to_string();
        }
        let chars: Vec<char> = text.chars().collect();
        let n = chars.len();
        let char_opts: Vec<Vec<String>> = chars
            .iter()
            .map(|&c| {
                if is_cjk_han(c) {
                    char_fuzzy_syllables(c)
                } else {
                    Vec::new()
                }
            })
            .collect();

        let mut out = String::with_capacity(text.len() + 8);
        let mut i = 0;
        let mut changed = false;
        while i < n {
            let mut matched: Option<(usize, &str)> = None;
            for span_len in (4..=5).rev() {
                if i + span_len > n {
                    continue;
                }
                if (i..i + span_len).any(|k| char_opts[k].is_empty()) {
                    continue;
                }
                let Some(longer_cands) = self.by_len.get(&(span_len + 1)) else {
                    continue;
                };
                let span_str: String = chars[i..i + span_len].iter().collect();
                let span_primary: Vec<&str> = char_opts[i..i + span_len]
                    .iter()
                    .map(|v| v[0].as_str())
                    .collect();
                let mut best: Option<(usize, &str)> = None;
                for &eidx in longer_cands {
                    let entry = &self.entries[eidx];
                    if is_one_dropped_syllable_match(&span_primary, &entry.fuzzy_syls)
                        && shared_hanzi_count(&span_str, &entry.surface) >= 2
                        && best.is_none_or(|(r, _)| entry.rank < r)
                    {
                        best = Some((entry.rank, entry.surface.as_str()));
                    }
                }
                if let Some((_, surf)) = best {
                    // Guard: skip if the longer entity is ALREADY present at this position.
                    let existing: String = chars[i..n.min(i + span_len + 1)].iter().collect();
                    if existing != surf {
                        matched = Some((span_len, surf));
                        break;
                    }
                }
            }
            if let Some((consume, replacement)) = matched {
                out.push_str(replacement);
                i += consume;
                changed = true;
            } else {
                out.push(chars[i]);
                i += 1;
            }
        }
        if changed { out } else { text.to_string() }
    }

    /// Deterministically repairs out-of-vocabulary (OOV) ASCII ASR slips — including multi-word
    /// ASR splits (`C NAPS`/`Z Maps` -> `Synapse`, `To B F M`/`To be FM` -> `ToBFM`) as well as
    /// single-token slips (`Ligan`/`Ligang` -> `ligand`, `Phlour` -> `Fluor`, `Cilera`/`Celia` ->
    /// `Cilia`, `Cinaps`/`cineapps` -> `Synapse`, `cappies` -> `Capsid`) — on the fast
    /// `EditTagger` path without ever touching real common English words present in `en_dict`.
    #[must_use]
    pub fn apply_english_oov_entity_repairs(
        &self,
        text: &str,
        en_dict: Option<&CompiledDict>,
    ) -> String {
        self.apply_english_oov_entity_repairs_inner(text, en_dict, true)
    }

    /// Strict OOV-only variant used by large domain `.imepack` dictionaries (`tech-developer`) so
    /// 3,000+ technical terms rescue clear ASR OOV slips (`PITOTCH -> PyTorch`, `gitup -> GitHub`)
    /// without ever touching any real English word present in `en_dict` (`clade:RFC-119`).
    #[must_use]
    pub fn apply_strict_english_oov_repairs(
        &self,
        text: &str,
        en_dict: Option<&CompiledDict>,
    ) -> String {
        self.apply_english_oov_entity_repairs_inner(text, en_dict, false)
    }

    fn apply_english_oov_entity_repairs_inner(
        &self,
        text: &str,
        en_dict: Option<&CompiledDict>,
        allow_cjk_embedded_rare: bool,
    ) -> String {
        if self.bilingual_entries.is_empty() {
            return text.to_string();
        }
        let cjk_translit_fixed = if allow_cjk_embedded_rare {
            self.apply_cjk_translit_entity_repairs(text)
        } else {
            text.to_string()
        };
        if !cjk_translit_fixed.bytes().any(|b| b.is_ascii_alphabetic()) {
            return cjk_translit_fixed;
        }
        let split_fixed = self.apply_split_ascii_entity_repairs(&cjk_translit_fixed);
        let phrase_fixed = if allow_cjk_embedded_rare {
            self.apply_session_numeral_phrase_repairs(&split_fixed)
        } else {
            split_fixed
        };
        let bytes = phrase_fixed.as_bytes();
        let n = bytes.len();
        let mut out = String::with_capacity(n + 8);
        let mut i = 0usize;
        let mut changed = phrase_fixed != text;

        while i < n {
            if !bytes[i].is_ascii_alphabetic() {
                let ch = phrase_fixed[i..].chars().next().unwrap_or(' ');
                out.push(ch);
                i += ch.len_utf8();
                continue;
            }
            let start = i;
            while i < n && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'_' | b'-')) {
                i += 1;
            }
            let tok = &phrase_fixed[start..i];
            if tok.len() >= 4 && tok.bytes().all(|b| b.is_ascii_alphabetic()) {
                let lower = tok.to_ascii_lowercase();
                let left_cjk = phrase_fixed[..start]
                    .trim_end()
                    .chars()
                    .next_back()
                    .is_some_and(is_cjk_han);
                let right_cjk = phrase_fixed[i..]
                    .trim_start()
                    .chars()
                    .next()
                    .is_some_and(is_cjk_han);
                let cjk_embedded = left_cjk || right_cjk;
                let en_lp = en_dict
                    .and_then(|dict| dict.lookup_english(&lower))
                    .map(|e| e.log_prob);
                // OOV words (`en_lp.is_none() || lp < -11.5`) qualify anywhere; rare non-common
                // English words (`lp < -8.5`, e.g. `Flare` / `Celia`) qualify ONLY when embedded
                // directly inside Chinese speech and matching an exact consonant skeleton
                // (`skel_dist == 0`, `char_dist <= 2`) of a personal entity (`Fluor`, `Cilia`).
                let is_oov = en_lp.is_none_or(|lp| lp < -11.5);
                let is_cjk_embedded_rare =
                    allow_cjk_embedded_rare && cjk_embedded && en_lp.is_some_and(|lp| lp < -8.5);
                if (is_oov || is_cjk_embedded_rare)
                    && let Some(replacement) = self.find_best_english_oov_entity_with_mode(
                        &lower,
                        !is_oov,
                        !allow_cjk_embedded_rare,
                    )
                    && replacement != tok
                    // Never downgrade an already capitalized entity (`Mailflow`, `Chime`,
                    // `PyTorch`) to a plain lowercase terminal/path variant (`mailflow`, `chime`)
                    // (`clade:RFC-119`, flight-recorder #2750 / #2532).
                    && !(replacement.eq_ignore_ascii_case(tok)
                        && ascii_casing_score(tok) > ascii_casing_score(replacement))
                {
                    out.push_str(replacement);
                    changed = true;
                    continue;
                }
            }
            out.push_str(tok);
        }
        if changed { out } else { text.to_string() }
    }

    /// Same-session `<word> <numeral>` phrase recall: when recent live context / memory contains
    /// a phrase like `"phase 1"` or `"phase 2"`, rescues phonetically equivalent slips in the very
    /// next utterance (`"face one"` -> `"phase 1"`, `"Face Two"` -> `"phase 2"`, `"Face六"` ->
    /// `"phase 6"`) while NEVER touching non-numeral phrases like `"Hugging Face"` or `"Face ID"`.
    fn apply_session_numeral_phrase_repairs(&self, text: &str) -> String {
        let mut stems: Vec<(String, String)> = Vec::new();
        for be in &self.bilingual_entries {
            if let Some((canon_stem, _num)) = decompose_word_numeral_phrase(&be.surface)
                && canon_stem.len() >= 4
                && !stems
                    .iter()
                    .any(|(_, s)| s.eq_ignore_ascii_case(&canon_stem))
            {
                let skel = cross_lingual_voicing_fold(&english_phonetic_key(
                    &canon_stem.to_ascii_lowercase(),
                ));
                if skel.len() >= 2 {
                    stems.push((skel, canon_stem));
                }
            }
        }
        if stems.is_empty() {
            return text.to_string();
        }
        apply_phonetic_numeral_phrase_scan(text, &stems)
    }

    /// Repairs multi-word space-split ASR renderings of single personal English entities:
    /// - Exact compact matches (`To B F M` -> `ToBFM`, `work tree` -> `worktree`),
    /// - Single-letter orphan splits (`C NAPS` / `C Naps` / `Z Maps` -> `Synapse`), excluding real
    ///   English pronouns/articles `a` and `I`,
    /// - Acronym-ending splits (`To be FM` -> `ToBFM`).
    fn apply_split_ascii_entity_repairs(&self, text: &str) -> String {
        let bytes = text.as_bytes();
        let n = bytes.len();
        let mut words: Vec<(usize, usize, &str)> = Vec::new();
        let mut i = 0usize;
        while i < n {
            if bytes[i].is_ascii_alphanumeric() {
                let s = i;
                while i < n && bytes[i].is_ascii_alphanumeric() {
                    i += 1;
                }
                words.push((s, i, &text[s..i]));
            } else {
                i += 1;
            }
        }
        if words.len() < 2 {
            return text.to_string();
        }
        let mut out = String::with_capacity(n);
        let mut last_byte = 0usize;
        let mut widx = 0usize;
        let mut changed = false;

        while widx < words.len() {
            let mut matched: Option<(usize, &str)> = None;
            for span_len in (2..=4).rev() {
                if widx + span_len > words.len() {
                    continue;
                }
                let contiguous_spaces = (0..span_len - 1)
                    .all(|k| &text[words[widx + k].1..words[widx + k + 1].0] == " ");
                if !contiguous_spaces {
                    continue;
                }
                let slice = &words[widx..widx + span_len];
                if !slice
                    .iter()
                    .all(|(_, _, w)| w.bytes().all(|b| b.is_ascii_alphanumeric()))
                {
                    continue;
                }
                let mut joined = String::new();
                for (_, _, w) in slice {
                    joined.push_str(&w.to_ascii_lowercase());
                }
                if joined.len() < 4 {
                    continue;
                }
                // 1. Exact compact match (`To B F M` -> `ToBFM`, `work tree` -> `worktree`).
                if let Some(be) = self
                    .bilingual_entries
                    .iter()
                    .find(|be| be.compact_lower == joined && be.compact_lower.len() >= 4)
                {
                    matched = Some((span_len, be.surface.as_str()));
                    break;
                }
                // 2. Single-letter orphan split (`C NAPS` / `C Naps` / `Z Maps` -> `Synapse`).
                let first_w = slice[0].2;
                let second_w = slice[1].2;
                if span_len == 2
                    && first_w.len() == 1
                    && !matches!(first_w.as_bytes()[0].to_ascii_lowercase(), b'a' | b'i')
                    && second_w.len() >= 3
                    && joined.bytes().all(|b| b.is_ascii_alphabetic())
                    && let Some(surf) = self.find_best_orphan_split_entity(&joined)
                {
                    matched = Some((span_len, surf));
                    break;
                }
                // 3. Acronym-ending split (`To be FM` -> `ToBFM`). Require the replacement to
                //    preserve the trailing acronym (`ToBFM` ends with `fm`) so legitimate `<entity>
                //    <ACRONYM>` pairs like `Rust AI` are NEVER truncated to `Rust` (flight-recorder
                //    #2885).
                let last_w = slice[span_len - 1].2;
                let ends_with_acronym =
                    last_w.len() >= 2 && last_w.bytes().all(|b| b.is_ascii_uppercase());
                if ends_with_acronym
                    && joined.bytes().all(|b| b.is_ascii_alphabetic())
                    && let Some(surf) = self.find_best_english_oov_entity(&joined, true)
                    && surf
                        .to_ascii_lowercase()
                        .ends_with(&last_w.to_ascii_lowercase())
                {
                    matched = Some((span_len, surf));
                    break;
                }
            }
            if let Some((consume, replacement)) = matched {
                let byte_start = words[widx].0;
                let byte_end = words[widx + consume - 1].1;
                out.push_str(&text[last_byte..byte_start]);
                out.push_str(replacement);
                last_byte = byte_end;
                widx += consume;
                changed = true;
            } else {
                widx += 1;
            }
        }
        if !changed {
            return text.to_string();
        }
        out.push_str(&text[last_byte..]);
        out
    }

    fn find_best_orphan_split_entity(&self, joined_lower: &str) -> Option<&str> {
        // Note: in `C NAPS` (`cnaps`), leading `c` before `n` is pronounced soft `'s'` because the
        // speaker said `sy-napse` and ASR emitted letter `"C"` (`see`) + `"NAPS"`. Treat leading
        // single-letter `"c"` as soft `'s'` when computing the split skeleton!
        let mut norm_for_skel = joined_lower.to_string();
        if norm_for_skel.starts_with('c') {
            norm_for_skel.replace_range(0..1, "s");
        }
        let tok_skel = cross_lingual_voicing_fold(&english_phonetic_key(&norm_for_skel));
        if tok_skel.len() < 3 {
            return None;
        }
        let tok_lead = tok_skel.as_bytes()[0];
        let mut best: Option<(usize, usize, usize, &str)> = None;
        for be in &self.bilingual_entries {
            if !be.digit_syls.is_empty()
                || be.alpha_raw.len() < 5
                || !be.surface.bytes().all(|b| b.is_ascii_alphabetic())
            {
                continue;
            }
            let target_skel = cross_lingual_voicing_fold(&be.alpha_skel);
            if target_skel.len() < 3 || target_skel.as_bytes()[0] != tok_lead {
                continue;
            }
            let skel_dist = ascii_edit_distance(&tok_skel, &target_skel);
            if skel_dist > 1 {
                continue;
            }
            let len_diff = joined_lower.len().abs_diff(be.alpha_raw.len());
            let char_dist = ascii_edit_distance(&norm_for_skel, &be.alpha_raw);
            let ok = if skel_dist == 0 {
                len_diff <= 2
            } else {
                target_skel.len() >= 4 && len_diff <= 2 && char_dist <= 4
            };
            if !ok {
                continue;
            }
            let key = (skel_dist, char_dist, be.rank, be.surface.as_str());
            if best.is_none_or(|cur| (key.0, key.1, key.2) < (cur.0, cur.1, cur.2)) {
                best = Some(key);
            }
        }
        best.map(|(_, _, _, s)| s)
    }

    /// Repairs Mandarin phonetic transliterations of personal ASCII entities (`西利亚` -> `Cilia`,
    /// `xi|li|ya` -> `silia` == `cilia`) across 3..=5 char CJK spans with zero stopword chars and
    /// exact or distance-1 transliteration parity (zero hardcoded word tables).
    fn apply_cjk_translit_entity_repairs(&self, text: &str) -> String {
        const STOP_CHARS: &[char] = &[
            '的', '了', '是', '在', '我', '你', '他', '她', '不', '要', '这', '那', '有', '没',
            '也', '都', '就', '说', '把', '被', '让', '给', '和', '与', '很', '会', '能', '可',
            '一', '个', '人', '现', '时', '候', '什', '么', '样',
        ];
        if !text.chars().any(is_cjk_han) {
            return text.to_string();
        }
        let targets: Vec<(String, &str)> = self
            .bilingual_entries
            .iter()
            .filter(|be| {
                be.digit_syls.is_empty()
                    && be.alpha_raw.len() >= 5
                    && be.surface.bytes().all(|b| b.is_ascii_alphabetic())
            })
            .map(|be| {
                (
                    normalize_en_for_translit(&be.alpha_raw),
                    be.surface.as_str(),
                )
            })
            .collect();
        if targets.is_empty() {
            return text.to_string();
        }
        let chars: Vec<char> = text.chars().collect();
        let n = chars.len();
        let char_py: Vec<Option<String>> = chars
            .iter()
            .map(|&c| {
                if is_cjk_han(c) && !STOP_CHARS.contains(&c) {
                    c.to_pinyin_multi()
                        .and_then(|m| m.into_iter().next())
                        .map(|py| py.plain().to_string())
                } else {
                    None
                }
            })
            .collect();

        let mut out = String::with_capacity(text.len());
        let mut i = 0usize;
        let mut changed = false;
        while i < n {
            let mut matched: Option<(usize, &str)> = None;
            for span_len in (3..=5).rev() {
                if i + span_len > n {
                    continue;
                }
                if (i..i + span_len).any(|k| char_py[k].is_none()) {
                    continue;
                }
                let mut norm_py = String::new();
                for syl in char_py.iter().skip(i).take(span_len).flatten() {
                    let piece = normalize_pinyin_syl_for_translit(syl);
                    for ch in piece.chars() {
                        if !norm_py.ends_with(ch) {
                            norm_py.push(ch);
                        }
                    }
                }
                if norm_py.len() < 4 {
                    continue;
                }
                for (en_norm, surf) in &targets {
                    if en_norm == &norm_py
                        || (en_norm.len() >= 6
                            && en_norm.as_bytes()[0] == norm_py.as_bytes()[0]
                            && ascii_edit_distance(en_norm, &norm_py) <= 1)
                    {
                        matched = Some((span_len, *surf));
                        break;
                    }
                }
                if matched.is_some() {
                    break;
                }
            }
            if let Some((consume, surf)) = matched {
                out.push_str(surf);
                i += consume;
                changed = true;
            } else {
                out.push(chars[i]);
                i += 1;
            }
        }
        if changed { out } else { text.to_string() }
    }

    fn find_best_english_oov_entity(
        &self,
        lower_oov: &str,
        strict_exact_skel: bool,
    ) -> Option<&str> {
        self.find_best_english_oov_entity_with_mode(lower_oov, strict_exact_skel, false)
    }

    fn find_best_english_oov_entity_with_mode(
        &self,
        lower_oov: &str,
        strict_exact_skel: bool,
        strict_pack_mode: bool,
    ) -> Option<&str> {
        // Invalid English onset `c` + consonant (`cnaps` from ASR rendering `sy-napse` as `C` +
        // `naps`) is pronounced soft `'s'`, not hard `'k'` (#808).
        let mut skel_input = lower_oov.to_string();
        if let Some(b1) = lower_oov.as_bytes().get(1).copied()
            && lower_oov.starts_with('c')
            && !matches!(
                b1,
                b'a' | b'e' | b'i' | b'o' | b'u' | b'y' | b'h' | b'k' | b'l' | b'r'
            )
        {
            skel_input.replace_range(0..1, "s");
        }
        let tok_skel = cross_lingual_voicing_fold(&english_phonetic_key(&skel_input));
        if tok_skel.len() < 2 {
            return None;
        }
        let tok_lead = tok_skel.as_bytes()[0];
        let mut best: Option<(usize, usize, usize, &str)> = None;

        for be in &self.bilingual_entries {
            if !be.digit_syls.is_empty()
                || be.alpha_raw.len() < 4
                || !be.surface.bytes().all(|b| b.is_ascii_alphabetic())
            {
                continue;
            }
            // Exact case-insensitive match to a personal OOV entity -> restore canonical casing.
            if be.alpha_raw == lower_oov {
                return Some(be.surface.as_str());
            }
            let target_skel = cross_lingual_voicing_fold(&be.alpha_skel);
            if target_skel.len() < 2 {
                continue;
            }
            if target_skel.as_bytes()[0] != tok_lead {
                continue;
            }
            let skel_dist = ascii_edit_distance(&tok_skel, &target_skel);
            if strict_exact_skel {
                if skel_dist != 0 {
                    continue;
                }
            } else if skel_dist > 1 {
                continue;
            }
            let char_dist = ascii_edit_distance(lower_oov, &be.alpha_raw);
            let min_len = lower_oov.len().min(be.alpha_raw.len());
            let max_char_dist = if strict_exact_skel {
                2
            } else if strict_pack_mode {
                // Large domain `.imepack` dictionaries (4,000+ entries) contain many 4-letter
                // niche tools (`Pdoc`). Guard short targets to `char_dist <= 1 && skel_dist == 0`
                // so `Hiku -> Haiku` and `VLMM -> vLLM` succeed while `Pitoc -> Pdoc` is blocked
                // (flight-recorder #2885).
                if min_len < 5 {
                    usize::from(skel_dist == 0)
                } else if skel_dist == 0 || min_len >= 6 {
                    2
                } else {
                    1
                }
            } else if skel_dist == 0 {
                if target_skel.len() >= 4 && lower_oov.len().abs_diff(be.alpha_raw.len()) <= 2 {
                    usize::MAX
                } else if min_len >= 5 {
                    3
                } else {
                    2
                }
            } else if min_len >= 5 {
                2
            } else {
                1
            };
            if char_dist > max_char_dist {
                continue;
            }
            let key = (skel_dist, char_dist, be.rank, be.surface.as_str());
            if best.is_none_or(|cur| (key.0, key.1, key.2) < (cur.0, cur.1, cur.2)) {
                best = Some(key);
            }
        }
        best.map(|(_, _, _, s)| s)
    }
}
