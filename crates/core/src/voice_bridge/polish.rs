//! Deterministic voice punctuation cleanup, custom filler stripping, and optional `BI-12L`
//! contextual filler pruning & homophone rescue.

#[cfg(feature = "neural-mlx")]
use std::{collections::HashMap, time::Duration};

#[cfg(feature = "neural-mlx")]
use chime_lexicon::{Lexicon, UserStore};
#[cfg(feature = "neural-mlx")]
use chime_neural::AsyncRerankHandle;

#[cfg(feature = "neural-mlx")]
use super::entities::is_high_information_entity;

pub(super) fn is_voice_punct(c: char) -> bool {
    matches!(
        c,
        '，' | ',' | '、' | '。' | '.' | '！' | '!' | '？' | '?' | '；' | ';' | '：' | ':'
    )
}

fn is_voice_quote_open(c: char) -> bool {
    matches!(c, '“' | '「' | '『')
}

fn is_voice_quote_close(c: char) -> bool {
    matches!(c, '”' | '」' | '』')
}

/// Computes a per-char mask marking positions inside quotation marks (`“...”`, `「...」`, `"..."`)
/// so quoted mentions of filler words (e.g. `我说的词儿是“那个”`) are never pruned.
fn voice_quoted_mask(chars: &[char]) -> Vec<bool> {
    let mut mask = vec![false; chars.len()];
    let mut cjk_depth = 0usize;
    let mut in_ascii_dq = false;
    for (idx, &ch) in chars.iter().enumerate() {
        if is_voice_quote_open(ch) {
            cjk_depth += 1;
            mask[idx] = true;
            continue;
        }
        if is_voice_quote_close(ch) {
            mask[idx] = true;
            cjk_depth = cjk_depth.saturating_sub(1);
            continue;
        }
        if ch == '"' {
            in_ascii_dq = !in_ascii_dq;
            mask[idx] = true;
            continue;
        }
        mask[idx] = cjk_depth > 0 || in_ascii_dq;
    }
    mask
}

fn tidy_voice_clause_punct(raw: &str) -> String {
    let mut out: Vec<char> = Vec::with_capacity(raw.len());
    for ch in raw.chars() {
        if matches!(ch, '，' | ',' | '、') {
            let prev = out.iter().rev().copied().find(|c| !c.is_whitespace());
            if prev.is_none_or(is_voice_punct) {
                continue;
            }
        }
        out.push(ch);
    }
    while out.last().is_some_and(|c| matches!(c, '，' | ',' | '、')) {
        out.pop();
    }
    out.into_iter().collect::<String>().trim().to_string()
}

/// Strips user-configured custom filler phrases (`voice.custom_fillers`, separated by
/// `,`/`，`/`、`/ `;`/`；`/newline) outside quotation marks, collapsing any dangling punctuation.
pub(crate) fn strip_custom_voice_fillers(input: &str, custom_fillers: &str) -> String {
    let mut fillers: Vec<&str> = custom_fillers
        .split([',', '，', '、', ';', '；', '\n'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if fillers.is_empty() {
        return input.to_string();
    }
    fillers.sort_by_key(|s| std::cmp::Reverse(s.chars().count()));
    fillers.dedup();

    let filler_chars: Vec<Vec<char>> = fillers.iter().map(|s| s.chars().collect()).collect();
    let chars: Vec<char> = input.chars().collect();
    let quoted = voice_quoted_mask(&chars);
    let mut out: Vec<char> = Vec::with_capacity(chars.len());
    let mut i = 0usize;

    while i < chars.len() {
        if !quoted[i] {
            let mut matched_len = 0usize;
            for pat in &filler_chars {
                let len = pat.len();
                if i + len <= chars.len()
                    && !quoted[i..i + len].iter().any(|&q| q)
                    && chars[i..i + len] == pat[..]
                {
                    // Guard ASCII fillers against splitting inside a longer English word.
                    let ascii_pat = pat.iter().all(char::is_ascii_alphanumeric);
                    if ascii_pat {
                        let before_ok = i == 0 || !chars[i - 1].is_ascii_alphanumeric();
                        let after_ok =
                            i + len >= chars.len() || !chars[i + len].is_ascii_alphanumeric();
                        if !before_ok || !after_ok {
                            continue;
                        }
                    }
                    matched_len = len;
                    break;
                }
            }
            if matched_len > 0 {
                // If preceded by a clause comma and followed directly by content (e.g.
                // `可以，那个发布了` -> `可以发布了`), drop the dangling pre-filler comma too.
                let next_is_punct = chars
                    .get(i + matched_len)
                    .is_some_and(|&c| is_voice_punct(c));
                if !next_is_punct && out.last().is_some_and(|&c| matches!(c, '，' | ',' | '、')) {
                    out.pop();
                }
                i += matched_len;
                while i < chars.len() && matches!(chars[i], '，' | ',' | '、') && next_is_punct {
                    i += 1;
                }
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }

    let cleaned = tidy_voice_clause_punct(&out.into_iter().collect::<String>());
    if cleaned
        .chars()
        .any(|c| !c.is_whitespace() && !is_voice_punct(c))
    {
        cleaned
    } else {
        input.to_string()
    }
}

/// Splits a transcript into sentence segments while preserving trailing terminators (`。？！\n`).
#[cfg(feature = "neural-mlx")]
pub(super) fn split_voice_sentences(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    for (idx, ch) in text.char_indices() {
        if matches!(ch, '。' | '！' | '？' | '\n') {
            let end = idx + ch.len_utf8();
            out.push(&text[start..end]);
            start = end;
        }
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
    out
}

/// Generates single-edit deletion proposals for ambiguous spoken fillers (`那个`, `这个`, `就是`,
/// `其实`, `然后`, `的话`) outside quotes so `BI-12L` can verify whether deleting them strictly
/// lowers sentence perplexity.
#[cfg(any(test, feature = "neural-mlx"))]
pub(crate) fn generate_filler_deletion_proposals(sentence: &str) -> Vec<String> {
    const AMBIGUOUS_FILLERS: &[&str] = &["那个", "这个", "就是", "其实", "然后", "的话"];
    const FALSE_START_FIRST: &[&str] = &[
        "如果", "假如", "要是", "因为", "但是", "不过", "或者", "还是", "就是", "其实", "然后",
    ];
    const FALSE_START_SECOND: &[&str] = &[
        "比如", "其实", "就是", "但是", "不过", "所以", "或者", "还是", "应该",
    ];
    const MAX_PROPOSALS: usize = 6;

    let chars: Vec<char> = sentence.chars().collect();
    if chars.len() < 6 {
        return Vec::new();
    }
    let quoted = voice_quoted_mask(&chars);
    let mut proposals: Vec<String> = Vec::new();

    // 1. Adjacent false-start introducers (`如果比如` / `或者还是` / `因为其实`): propose dropping
    //    the abandoned first introducer so `BI-12L` verifies perplexity gain.
    for &first in FALSE_START_FIRST {
        let f_pat: Vec<char> = first.chars().collect();
        let f_len = f_pat.len();
        if chars.len() <= f_len + 3 {
            continue;
        }
        for i in 0..=chars.len() - f_len {
            if proposals.len() >= MAX_PROPOSALS {
                return proposals;
            }
            if quoted[i..i + f_len].iter().any(|&q| q) || chars[i..i + f_len] != f_pat[..] {
                continue;
            }
            let mut next_pos = i + f_len;
            if next_pos < chars.len() && matches!(chars[next_pos], '，' | ',' | '、') {
                next_pos += 1;
            }
            let tail: String = chars[next_pos..(next_pos + 3).min(chars.len())]
                .iter()
                .collect();
            if !FALSE_START_SECOND.iter().any(|s| tail.starts_with(s)) {
                continue;
            }
            let mut cand_chars = Vec::with_capacity(chars.len());
            cand_chars.extend_from_slice(&chars[..i]);
            cand_chars.extend_from_slice(&chars[next_pos..]);
            let cand = tidy_voice_clause_punct(&cand_chars.into_iter().collect::<String>());
            if cand != sentence && cand.chars().count() >= 3 && !proposals.contains(&cand) {
                proposals.push(cand);
            }
        }
    }

    // 2. Ambiguous discourse fillers (`那个`, `这个`, `就是`, `其实`, `然后`, `的话`).
    for &filler in AMBIGUOUS_FILLERS {
        let pat: Vec<char> = filler.chars().collect();
        let len = pat.len();
        if chars.len() <= len + 2 {
            continue;
        }
        for i in 0..=chars.len() - len {
            if proposals.len() >= MAX_PROPOSALS {
                return proposals;
            }
            if quoted[i..i + len].iter().any(|&q| q) || chars[i..i + len] != pat[..] {
                continue;
            }
            let prev_is_comma = i > 0 && matches!(chars[i - 1], '，' | ',' | '、');
            let next_is_comma =
                i + len < chars.len() && matches!(chars[i + len], '，' | ',' | '、');

            let mut del_start = i;
            let mut del_end = i + len;
            if prev_is_comma && !next_is_comma {
                del_start -= 1;
            } else if next_is_comma {
                del_end += 1;
            }

            let mut cand_chars = Vec::with_capacity(chars.len());
            cand_chars.extend_from_slice(&chars[..del_start]);
            cand_chars.extend_from_slice(&chars[del_end..]);
            let cand = tidy_voice_clause_punct(&cand_chars.into_iter().collect::<String>());
            if cand != sentence && cand.chars().count() >= 3 && !proposals.contains(&cand) {
                proposals.push(cand);
            }
        }
    }
    proposals
}

/// Applies `BI-12L` perplexity-gated semantic filler pruning to one sentence (`<= 2` passes,
/// strictly accepting deletions only when per-character mean log-probability improves by at least
/// `0.14` nats/char).
/// Generates phonetic homophone/near-homophone replacement proposals for OOV 2..=4 CJK spans
/// using the loaded `Lexicon` (`core.imedict` + installed `.imepack` dictionaries), e.g.,
/// `受精体 (shou jing ti)` -> `瘦金体 (shou jin ti)` or `一体字` -> `异体字`.
#[cfg(feature = "neural-mlx")]
fn build_personal_fuzzy_map(
    lexicon: &Lexicon,
    user_store: &UserStore,
) -> HashMap<String, Vec<(String, f32)>> {
    let empty_overrides: HashMap<&str, &str> = HashMap::new();
    let mut personal_by_fuzzy: HashMap<String, Vec<(String, f32)>> = HashMap::new();
    for (surf, weight) in user_store.all_lifetime_personal_entities(600) {
        let char_len = surf.chars().count();
        if !(2..=5).contains(&char_len)
            || !surf.chars().all(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c))
            || !is_high_information_entity(lexicon, &surf)
        {
            continue;
        }
        if let Some(py_spaced) = chime_lexicon::annotate_chinese_word(&surf, &empty_overrides) {
            let fkey: String = py_spaced
                .split_whitespace()
                .map(fold_mandarin_fuzzy_syllable)
                .collect::<Vec<_>>()
                .join("|");
            if !fkey.is_empty() {
                personal_by_fuzzy
                    .entry(fkey)
                    .or_default()
                    .push((surf, weight));
            }
        }
    }
    personal_by_fuzzy
}

#[allow(clippy::too_many_lines)]
#[cfg(feature = "neural-mlx")]
fn generate_lexicon_homophone_proposals(
    lexicon: &Lexicon,
    user_store: &UserStore,
    sentence: &str,
) -> Vec<(String, f32)> {
    let chars: Vec<char> = sentence.chars().collect();
    let n = chars.len();
    if n < 2 {
        return Vec::new();
    }

    let asr_fuzzy = chime_phonetics::FuzzyConfig {
        z_zh: true,
        c_ch: true,
        s_sh: true,
        n_l: true,
        f_h: true,
        r_l: false,
        an_ang: true,
        en_eng: true,
        in_ing: true,
        ian_iang: true,
        uan_uang: true,
        ue_ve: true,
        fuzzy_penalty: 0.35,
    };
    let empty_overrides: HashMap<&str, &str> = HashMap::new();
    let mut proposals: Vec<(f32, f32, String)> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    let personal_by_fuzzy = build_personal_fuzzy_map(lexicon, user_store);

    for span_len in [4usize, 3, 2] {
        if n < span_len {
            continue;
        }
        for start in 0..=(n - span_len) {
            if !chars[start..start + span_len]
                .iter()
                .all(|c| ('\u{4E00}'..='\u{9FFF}').contains(c))
            {
                continue;
            }
            let span: String = chars[start..start + span_len].iter().collect();
            let Some(py_spaced) = chime_lexicon::annotate_chinese_word(&span, &empty_overrides)
            else {
                continue;
            };
            let span_fkey: String = py_spaced
                .split_whitespace()
                .map(fold_mandarin_fuzzy_syllable)
                .collect::<Vec<_>>()
                .join("|");

            // 1. Lifetime personal memory fuzzy-homophone proposals (`受精体 -> 瘦金体`).
            if let Some(matches) = personal_by_fuzzy.get(&span_fkey) {
                for (surf, weight) in matches {
                    if surf == &span || surf.chars().count() != span_len {
                        continue;
                    }
                    let mut cand = String::with_capacity(sentence.len());
                    for &c in &chars[..start] {
                        cand.push(c);
                    }
                    cand.push_str(surf);
                    for &c in &chars[start + span_len..] {
                        cand.push(c);
                    }
                    if seen.insert(cand.clone()) {
                        // Calibrated personal habit prior (capped at +1.8 nats so context still
                        // gates real biology usage like `受精卵`).
                        let prior = (0.45 * (1.0 + weight).ln()).clamp(0.3, 1.8);
                        #[allow(clippy::cast_precision_loss)]
                        let priority = 10.0 + prior + (span_len as f32) * 0.8;
                        proposals.push((priority, prior, cand));
                    }
                }
            }

            let syls: Vec<chime_phonetics::SyllableId> = py_spaced
                .split_whitespace()
                .filter_map(chime_phonetics::lookup_syllable)
                .collect();
            if syls.len() != span_len {
                continue;
            }

            // Skip spans that are already established words in the lexicon (for 2-char spans,
            // skip any exact match; for 3-4 char spans, skip if already a solid dictionary entry).
            let exact_entries = lexicon.lookup_exact(&syls);
            let known_exact = exact_entries
                .iter()
                .find(|e| e.surface == span)
                .is_some_and(|e| span_len == 2 || e.log_prob >= -5.5);
            if known_exact {
                continue;
            }

            // Build exact + single-syllable Mandarin acoustic confusion variants (`in<->ing`,
            // `z<->zh`, `n<->l`, etc.).
            let mut variant_syls: Vec<Vec<chime_phonetics::SyllableId>> = Vec::with_capacity(8);
            variant_syls.push(syls.clone());
            for pos in 0..span_len {
                let canon = chime_phonetics::canonical_syllable(syls[pos]);
                for (alt_id, _) in asr_fuzzy.expand(canon).into_iter().take(2) {
                    if alt_id != syls[pos] {
                        let mut alt = syls.clone();
                        alt[pos] = alt_id;
                        variant_syls.push(alt);
                    }
                }
            }

            for vs in variant_syls {
                for entry in lexicon.lookup_exact_with_limit(&vs, 4) {
                    if entry.surface == span
                        || entry.surface.chars().count() != span_len
                        || entry.log_prob < -6.5
                    {
                        continue;
                    }
                    let mut cand = String::with_capacity(sentence.len());
                    for &c in &chars[..start] {
                        cand.push(c);
                    }
                    cand.push_str(&entry.surface);
                    for &c in &chars[start + span_len..] {
                        cand.push(c);
                    }
                    if seen.insert(cand.clone()) {
                        // Prefer longer multi-char dictionary matches with strong unigram prior.
                        #[allow(clippy::cast_precision_loss)]
                        let priority = entry.log_prob + (span_len as f32) * 0.8;
                        proposals.push((priority, 0.0, cand));
                    }
                }
            }
        }
    }

    proposals.sort_by(|a, b| b.0.total_cmp(&a.0));
    proposals
        .into_iter()
        .take(12)
        .map(|(_, prior, s)| (s, prior))
        .collect()
}

#[cfg(feature = "neural-mlx")]
fn fold_mandarin_fuzzy_syllable(raw: &str) -> String {
    let mut s = raw.trim().to_ascii_lowercase();
    if let Some(rest) = s.strip_prefix("zh") {
        s = format!("z{rest}");
    } else if let Some(rest) = s.strip_prefix("ch") {
        s = format!("c{rest}");
    } else if let Some(rest) = s.strip_prefix("sh") {
        s = format!("s{rest}");
    } else if let Some(rest) = s.strip_prefix('n') {
        s = format!("l{rest}");
    } else if let Some(rest) = s.strip_prefix('f') {
        s = format!("h{rest}");
    }
    if let Some(stem) = s.strip_suffix("ng") {
        s = format!("{stem}n");
    }
    s
}

/// Applies batched `BI-12L` contextual log-prob passes (`< 5 ms`) to rescue OOV acoustic homophones
/// (`受精体 -> 瘦金体`, `一体字 -> 异体字`) using BOTH lifetime `user_store` personal memory and
/// loaded `.imepack` dictionaries.
#[cfg(feature = "neural-mlx")]
pub(super) fn rescue_lexicon_homophones_with_lm(
    worker: &AsyncRerankHandle,
    lexicon: &Lexicon,
    user_store: &UserStore,
    left_context: &str,
    sentence: &str,
) -> String {
    // Length-invariant total log-probability gain (`>= +2.6` nats ≈ 13.5x higher probability under
    // `BI-12L`, plus calibrated personal habit prior up to +1.8 nats for lifetime user entities).
    const MIN_TOTAL_LP_GAIN: f32 = 2.6;

    let mut current = sentence.to_string();
    for _pass in 0..6 {
        let proposals = generate_lexicon_homophone_proposals(lexicon, user_store, &current);
        if proposals.is_empty() {
            break;
        }
        let mut batch = Vec::with_capacity(1 + proposals.len());
        let mut priors = Vec::with_capacity(1 + proposals.len());
        batch.push(current.clone());
        priors.push(0.0_f32);
        for (cand, prior) in proposals {
            batch.push(cand);
            priors.push(prior);
        }

        let scores = worker.score_mean_char_logprob_sync(
            left_context,
            &batch,
            Some(Duration::from_millis(120)),
        );
        let Some(Some(base_lp)) = scores.first().copied() else {
            break;
        };
        #[allow(clippy::cast_precision_loss)]
        let char_len = current.chars().count().max(1) as f32;

        let mut best_idx = 0usize;
        let mut best_gain = 0.0_f32;
        for (idx, score) in scores.iter().enumerate().skip(1) {
            if let Some(lp) = *score {
                let total_gain = (lp - base_lp) * char_len + priors[idx];
                if total_gain >= MIN_TOTAL_LP_GAIN && total_gain > best_gain {
                    best_gain = total_gain;
                    best_idx = idx;
                }
            }
        }
        if best_idx == 0 {
            break;
        }
        current = batch.swap_remove(best_idx);
    }
    current
}

#[cfg(feature = "neural-mlx")]
pub(super) fn prune_sentence_fillers_with_lm(
    worker: &AsyncRerankHandle,
    left_context: &str,
    sentence: &str,
) -> String {
    const MIN_MEAN_LP_GAIN: f32 = 0.14;

    let mut current = sentence.to_string();
    for _pass in 0..2 {
        let proposals = generate_filler_deletion_proposals(&current);
        if proposals.is_empty() {
            break;
        }
        let mut batch = Vec::with_capacity(1 + proposals.len());
        batch.push(current.clone());
        batch.extend(proposals);

        let scores = worker.score_mean_char_logprob_sync(
            left_context,
            &batch,
            Some(Duration::from_millis(45)),
        );
        let Some(Some(base_lp)) = scores.first().copied() else {
            break;
        };

        let mut best_idx = 0usize;
        let mut best_lp = base_lp;
        for (idx, score) in scores.iter().enumerate().skip(1) {
            if let Some(lp) = *score
                && lp >= base_lp + MIN_MEAN_LP_GAIN
                && lp > best_lp
            {
                best_lp = lp;
                best_idx = idx;
            }
        }
        if best_idx == 0 {
            break;
        }
        current = batch.swap_remove(best_idx);
    }
    current
}
