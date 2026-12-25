//! Cross-modal phonetic repair span detection and correction diff extraction between voice
//! commits and subsequent keyboard edits.

use std::collections::HashMap;

use super::polish::is_voice_punct;

/// Computes the minimal changed `(old_span, new_span)` between a prior utterance and its in-place
/// replacement so the corrected entity (`F1 -> Fn`, `机作 -> 基座`) can be fed back into memory.
pub(crate) fn extract_correction_diff(old_text: &str, new_text: &str) -> Option<(String, String)> {
    let old_chars: Vec<char> = old_text.trim().chars().collect();
    let new_chars: Vec<char> = new_text.trim().chars().collect();
    if old_chars.is_empty() || new_chars.is_empty() || old_chars == new_chars {
        return None;
    }
    let mut prefix = 0usize;
    let min_len = old_chars.len().min(new_chars.len());
    while prefix < min_len && old_chars[prefix] == new_chars[prefix] {
        prefix += 1;
    }
    let mut suffix = 0usize;
    while suffix < (min_len - prefix)
        && old_chars[old_chars.len() - 1 - suffix] == new_chars[new_chars.len() - 1 - suffix]
    {
        suffix += 1;
    }
    let mut old_start = prefix;
    let mut old_end = old_chars.len() - suffix;
    let mut new_start = prefix;
    let mut new_end = new_chars.len() - suffix;

    // Expand partial intra-token ASCII edits (`F1` -> `Fn`, `0.19.5` -> `0.19.6`) to the full
    // enclosing ASCII token boundary so the learned entity is the complete identifier.
    let is_tok = |c: char| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.');
    while new_start > 0
        && old_start > 0
        && is_tok(new_chars[new_start - 1])
        && (new_start < new_end && is_tok(new_chars[new_start])
            || old_start < old_end && is_tok(old_chars[old_start]))
    {
        new_start -= 1;
        old_start -= 1;
    }
    while new_end < new_chars.len()
        && old_end < old_chars.len()
        && is_tok(new_chars[new_end])
        && (new_end > new_start && is_tok(new_chars[new_end - 1])
            || old_end > old_start && is_tok(old_chars[old_end - 1]))
    {
        new_end += 1;
        old_end += 1;
    }

    let old_mid: String = old_chars[old_start..old_end]
        .iter()
        .collect::<String>()
        .trim_matches(|c: char| c.is_whitespace() || is_voice_punct(c))
        .to_string();
    let new_mid: String = new_chars[new_start..new_end]
        .iter()
        .collect::<String>()
        .trim_matches(|c: char| c.is_whitespace() || is_voice_punct(c))
        .to_string();
    let new_len = new_mid.chars().count();
    if !(2..=16).contains(&new_len) || new_mid == old_mid {
        return None;
    }
    Some((old_mid, new_mid))
}

pub(crate) fn derive_entity_reading(surface: &str) -> Option<String> {
    let trimmed = surface.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.is_ascii() {
        let key: String = trimmed
            .chars()
            .filter(char::is_ascii_alphanumeric)
            .map(|c| c.to_ascii_lowercase())
            .collect();
        return (!key.is_empty()).then_some(key);
    }
    let empty_overrides: HashMap<&str, &str> = HashMap::new();
    let py = chime_lexicon::annotate_chinese_word(trimmed, &empty_overrides)?;
    let joined: String = py.split_whitespace().collect();
    (!joined.is_empty()).then_some(joined)
}

fn ascii_consonant_skeleton(word: &str) -> String {
    let bytes: Vec<u8> = word
        .bytes()
        .filter(u8::is_ascii_alphabetic)
        .map(|b| b.to_ascii_lowercase())
        .collect();
    let mut out = String::with_capacity(bytes.len());
    let mut push = |c: char| {
        if !out.ends_with(c) {
            out.push(c);
        }
    };
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        let next = bytes.get(i + 1).copied().unwrap_or(0);
        if b == b'p' && next == b'h' {
            push('f');
            i += 2;
            continue;
        }
        if matches!(b, b's' | b'c' | b'z') && next == b'h' {
            push('x');
            i += 2;
            continue;
        }
        if b == b'c' && next == b'k' {
            push('k');
            i += 2;
            continue;
        }
        match b {
            b'a' | b'e' | b'i' | b'o' | b'u' | b'y' => {
                if i == 0 {
                    push(b as char);
                }
            }
            b'h' => {
                if i == 0 {
                    push('h');
                }
            }
            b'c' => push(if matches!(next, b'e' | b'i' | b'y') {
                's'
            } else {
                'k'
            }),
            b'p' | b'b' => push('b'),
            b't' | b'd' => push('t'),
            b'k' | b'g' | b'q' => push('k'),
            b'v' | b'f' => push('f'),
            b'z' | b's' => push('s'),
            other => push(other as char),
        }
        i += 1;
    }
    out
}

fn ascii_levenshtein(a: &str, b: &str) -> usize {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let mut prev: Vec<usize> = (0..=bb.len()).collect();
    let mut cur = vec![0usize; bb.len() + 1];
    for (i, &ac) in ab.iter().enumerate() {
        cur[0] = i + 1;
        for (j, &bc) in bb.iter().enumerate() {
            let cost = usize::from(ac != bc);
            cur[j + 1] = (prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[bb.len()]
}

fn find_ascii_phonetic_repair_span(voice_text: &str, typed_word: &str) -> Option<String> {
    let target_lower = typed_word.to_ascii_lowercase();
    let is_short_acronym =
        typed_word.len() == 3 && typed_word.bytes().all(|b| b.is_ascii_uppercase());
    let target_skel = ascii_consonant_skeleton(&target_lower);
    if !is_short_acronym && target_skel.len() < 2 {
        return None;
    }

    // Collect single ASCII alphabetic tokens PLUS adjacent 2-token pairs (e.g. `C NAPS` -> `CNAPS`
    // for `Synapse`, `Z Maps` -> `ZMaps`) so space-split ASR misrecognitions are captured cleanly.
    let raw_tokens: Vec<&str> = voice_text
        .split(|c: char| !c.is_ascii_alphabetic())
        .filter(|w| !w.is_empty())
        .collect();
    let mut candidates: Vec<(String, String)> = Vec::with_capacity(raw_tokens.len() * 2);
    for &tok in &raw_tokens {
        if tok.len() >= 2 {
            candidates.push((tok.to_string(), tok.to_ascii_lowercase()));
        }
    }
    for pair in raw_tokens.windows(2) {
        if pair[0].len() <= 3 && pair[1].len() >= 2 && pair[0].len() + pair[1].len() >= 4 {
            let display = format!("{} {}", pair[0], pair[1]);
            // Standalone English letter "C" before a consonant is pronounced /siː/ (`s`), not /k/.
            let p0 = if pair[0].eq_ignore_ascii_case("c") {
                "si"
            } else {
                pair[0]
            };
            let merged = format!("{p0}{}", pair[1]).to_ascii_lowercase();
            candidates.push((display, merged));
        }
    }

    for (display, tok_lower) in candidates {
        if tok_lower == target_lower {
            continue;
        }
        // 1. Short 3-letter uppercase acronyms (`IFC`/`FC` -> `RFC`, `ISDN` -> `ISBN`)
        if is_short_acronym {
            let is_upper_tok = display
                .bytes()
                .filter(u8::is_ascii_alphabetic)
                .all(|b| b.is_ascii_uppercase());
            if is_upper_tok
                && (2..=4).contains(&tok_lower.len())
                && ascii_levenshtein(&tok_lower, &target_lower) == 1
            {
                return Some(display);
            }
            continue;
        }
        if tok_lower.len() < 4 {
            continue;
        }
        // 2. Shared >= 5-char prefix on compound technical words (`TestFly` -> `TestFlight`)
        if target_lower.len() >= 7
            && tok_lower.len() >= 6
            && tok_lower.as_bytes()[..5] == target_lower.as_bytes()[..5]
            && ascii_levenshtein(&tok_lower, &target_lower) <= 4
        {
            return Some(display);
        }
        let tok_skel = ascii_consonant_skeleton(&tok_lower);
        if tok_skel.len() < 2 {
            continue;
        }
        let same_onset = tok_skel.as_bytes()[0] == target_skel.as_bytes()[0]
            || matches!(
                (tok_skel.as_bytes()[0], target_skel.as_bytes()[0]),
                (b'c' | b'z', b's') | (b's', b'c' | b'z')
            );
        if !same_onset {
            continue;
        }
        let skel_dist = ascii_levenshtein(&tok_skel, &target_skel);
        let char_dist = ascii_levenshtein(&tok_lower, &target_lower);
        let exact_long_skel = skel_dist == 0
            && target_skel.len() >= 3
            && tok_lower.len().abs_diff(target_lower.len()) <= 2
            && (target_skel.len() >= 4 || char_dist <= 4);
        if exact_long_skel
            || (skel_dist == 0 && char_dist <= 3)
            || (skel_dist <= 1 && char_dist <= 2)
        {
            return Some(display);
        }
    }
    None
}

/// Returns the misheard span inside `voice_text` when `typed_word` (either a 2..=6 char CJK word
/// or a 3..=24 char ASCII technical entity typed by keyboard / re-spoken shortly after a voice
/// commit) phonetically matches a different span inside `voice_text` (e.g. `受精体` -> `瘦金体`,
/// `cineapps`/`C NAPS` -> `Synapse`, `IFC`/`FC` -> `RFC`, `ISDN` -> `ISBN`, `TestFly` ->
/// `TestFlight`, `Phlour` -> `Fluor`, `Cilera` -> `Cilia`, `Ligan` -> `ligand`).
pub(crate) fn find_phonetic_repair_span(voice_text: &str, typed_word: &str) -> Option<String> {
    let trimmed = typed_word.trim();
    if trimmed.is_ascii()
        && (3..=24).contains(&trimmed.len())
        && trimmed.bytes().all(|b| b.is_ascii_alphabetic())
    {
        return find_ascii_phonetic_repair_span(voice_text, trimmed);
    }
    let typed_chars: Vec<char> = trimmed.chars().collect();
    let span_len = typed_chars.len();
    if !(2..=6).contains(&span_len)
        || !typed_chars
            .iter()
            .all(|c| ('\u{4E00}'..='\u{9FFF}').contains(c))
    {
        return None;
    }
    let empty_overrides: HashMap<&str, &str> = HashMap::new();
    let typed_py = chime_lexicon::annotate_chinese_word(typed_word, &empty_overrides)?;
    let typed_syls: Vec<&str> = typed_py.split_whitespace().collect();
    if typed_syls.len() != span_len {
        return None;
    }

    let v_chars: Vec<char> = voice_text.chars().collect();
    if v_chars.len() < span_len {
        return None;
    }
    for start in 0..=(v_chars.len() - span_len) {
        if !v_chars[start..start + span_len]
            .iter()
            .all(|c| ('\u{4E00}'..='\u{9FFF}').contains(c))
        {
            continue;
        }
        let span: String = v_chars[start..start + span_len].iter().collect();
        if span == typed_word {
            continue;
        }
        let Some(span_py) = chime_lexicon::annotate_chinese_word(&span, &empty_overrides) else {
            continue;
        };
        let span_syls: Vec<&str> = span_py.split_whitespace().collect();
        if span_syls.len() != span_len {
            continue;
        }
        // Match exact or Mandarin near-homophone syllables (`in<->ing`, `z<->zh`, `n<->l`, …).
        let matches = typed_syls
            .iter()
            .zip(span_syls.iter())
            .all(|(a, b)| syllables_phonetically_close(a, b));
        if matches {
            return Some(span);
        }
    }
    None
}

#[cfg(test)]
pub(crate) fn is_phonetic_repair_of_voice(voice_text: &str, typed_word: &str) -> bool {
    find_phonetic_repair_span(voice_text, typed_word).is_some()
}

fn syllables_phonetically_close(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    let norm = |s: &str| -> String {
        let s = s
            .strip_prefix("zh")
            .map(|r| format!("z{r}"))
            .or_else(|| s.strip_prefix("ch").map(|r| format!("c{r}")))
            .or_else(|| s.strip_prefix("sh").map(|r| format!("s{r}")))
            .or_else(|| s.strip_prefix('l').map(|r| format!("n{r}")))
            .or_else(|| s.strip_prefix('f').map(|r| format!("h{r}")))
            .unwrap_or_else(|| s.to_string());
        s.strip_suffix("ng").map_or(s.clone(), |r| format!("{r}n"))
    };
    norm(a) == norm(b)
}
