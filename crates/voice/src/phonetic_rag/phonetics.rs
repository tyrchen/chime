//! Bilingual Mandarin/English phonetic normalization, fuzzy syllable signatures, numeral
//! canonicalization, and draft context indexing.

use pinyin::ToPinyinMulti;

use super::memory::BilingualEntry;

pub(super) fn shared_hanzi_count(a: &str, b: &str) -> usize {
    a.chars().filter(|&ch| b.contains(ch)).count()
}

/// Normalizes an English entity spelling into a simplified phonetic form for cross-lingual
/// Mandarin transliteration matching (`Cilia` -> `silia`, `Sy...` -> `si...`, `ph` -> `f`).
pub(super) fn normalize_en_for_translit(lower: &str) -> String {
    let mut s = lower.replace("ph", "f");
    if s.starts_with("ci") || s.starts_with("ce") || s.starts_with("cy") {
        s.replace_range(0..1, "s");
    }
    s.chars().map(|c| if c == 'y' { 'i' } else { c }).collect()
}

/// Normalizes a plain Mandarin Pinyin syllable for cross-lingual English transliteration
/// (`xi` -> `si`, `ya` -> `ia`, `yu` -> `iu`, `ye` -> `ie`, preserving exact `l` vs `n`).
pub(super) fn normalize_pinyin_syl_for_translit(plain_syl: &str) -> String {
    let mut s = plain_syl.to_string();
    if s.starts_with("xi") {
        s.replace_range(0..1, "s");
    } else if s.starts_with('y') && s.len() >= 2 {
        s.replace_range(0..1, "i");
    }
    s
}

/// Returns `true` when `short_syls` (length `k >= 3`) matches `long_syls` (length `k + 1`) as an
/// exact ordered subsequence with identical first AND last fuzzy syllables (e.g. `di|xing|yuan|li`
/// inside `di|yi|xing|yuan|li`).
pub(super) fn is_one_dropped_syllable_match(short_syls: &[&str], long_syls: &[String]) -> bool {
    let k = short_syls.len();
    if k < 3 || long_syls.len() != k + 1 {
        return false;
    }
    if short_syls[0] != long_syls[0] || short_syls[k - 1] != long_syls[k] {
        return false;
    }
    let mut si = 0;
    for ls in long_syls {
        if si < k && short_syls[si] == ls.as_str() {
            si += 1;
        }
    }
    si == k
}

pub(super) fn ascii_casing_score(surface: &str) -> u8 {
    let mut upper = 0usize;
    let mut lower = 0usize;
    let mut internal_upper = false;
    for (idx, b) in surface.bytes().enumerate() {
        if b.is_ascii_uppercase() {
            upper += 1;
            if idx > 0 {
                internal_upper = true;
            }
        } else if b.is_ascii_lowercase() {
            lower += 1;
        }
    }
    if upper == 0 {
        1
    } else if internal_upper || (upper >= 2 && lower == 0) {
        3
    } else {
        2
    }
}

pub(super) fn build_bilingual_entry(surface: &str, rank: usize) -> Option<BilingualEntry> {
    let lower = surface.to_ascii_lowercase();
    let compact_lower: String = lower
        .chars()
        .filter(|c| !c.is_whitespace() && !matches!(c, '-' | '_' | '.'))
        .collect();
    if compact_lower.len() < 2 {
        return None;
    }
    let alpha_raw: String = lower.chars().filter(char::is_ascii_alphabetic).collect();
    let alpha_skel = english_phonetic_key(&alpha_raw);
    let digit_syls: Vec<&'static str> = lower.chars().filter_map(digit_to_mandarin_fuzzy).collect();
    Some(BilingualEntry {
        surface: surface.to_string(),
        compact_lower,
        alpha_raw,
        alpha_skel,
        digit_syls,
        rank,
    })
}

/// Universal Mandarin fuzzy-syllable reading for ASCII digits `'0'..='9'`, allowing general
/// cross-lingual alignment between spoken Mandarin numerals (`四比特`, `八比特`, `三核心`) and
/// alphanumeric tech entities (`4-bit`, `8-bit`, `3-core`) with zero per-word rules.
const fn digit_to_mandarin_fuzzy(c: char) -> Option<&'static str> {
    match c {
        '0' => Some("lin"),
        '1' => Some("yi"),
        '2' => Some("er"),
        '3' => Some("san"),
        '4' => Some("si"),
        '5' => Some("wu"),
        '6' => Some("liu"),
        '7' => Some("qi"),
        '8' => Some("ba"),
        '9' => Some("jiu"),
        _ => None,
    }
}

/// General Metaphone-style consonant-skeleton reducer for ASCII English words:
/// collapses standard English phonetic digraphs (`ph -> f`, `ck/q -> k`, `sh/ch/zh -> x`,
/// `dg -> j`, soft `c/g -> s/j`), strips interior vowels & silent `h`, and deduplicates adjacent
/// consonants (e.g. `Hydrogen -> hdrjn`, `Hydrgen -> hdrjn`, `Hedger -> hdjr`, `bit -> bt`,
/// `worktree -> wrktr`).
pub(super) fn english_phonetic_key(word: &str) -> String {
    let bytes: Vec<u8> = word
        .bytes()
        .filter(u8::is_ascii_alphabetic)
        .map(|b| b.to_ascii_lowercase())
        .collect();
    if bytes.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(bytes.len());
    let mut push_dedup = |c: char| {
        if !out.ends_with(c) {
            out.push(c);
        }
    };
    let n = bytes.len();
    let mut i = 0usize;
    while i < n {
        let b = bytes[i];
        let next = bytes.get(i + 1).copied().unwrap_or(0);
        if b == b'p' && next == b'h' {
            push_dedup('f');
            i += 2;
            continue;
        }
        if matches!(b, b's' | b'c' | b'z') && next == b'h' {
            push_dedup('x');
            i += 2;
            continue;
        }
        if b == b'd' && next == b'g' {
            push_dedup('j');
            i += 2;
            continue;
        }
        if b == b'c' && next == b'k' {
            push_dedup('k');
            i += 2;
            continue;
        }
        match b {
            b'a' | b'e' | b'i' | b'o' | b'u' | b'y' => {
                if i == 0 {
                    push_dedup(b as char);
                }
            }
            b'h' => {
                if i == 0 {
                    push_dedup('h');
                }
            }
            b'c' => {
                if matches!(next, b'e' | b'i' | b'y') {
                    push_dedup('s');
                } else {
                    push_dedup('k');
                }
            }
            b'g' => {
                if matches!(next, b'e' | b'i' | b'y') {
                    push_dedup('j');
                } else {
                    push_dedup('g');
                }
            }
            b'q' => push_dedup('k'),
            b'v' => push_dedup('f'),
            b'z' => push_dedup('s'),
            _ => push_dedup(b as char),
        }
        i += 1;
    }
    out
}

/// Extracts the leading phonetic consonant of a fuzzy Mandarin Pinyin syllable for cross-lingual
/// English-loanword alignment (`bi -> b`, `te -> t`, `ka -> k`, `fu -> f`).
pub(super) fn cjk_syllable_consonant(fuzzy_syl: &str) -> Option<char> {
    let bytes = fuzzy_syl.as_bytes();
    let b = *bytes.first()?;
    if b == b'c' && bytes.get(1) == Some(&b'h')
        || b == b's' && bytes.get(1) == Some(&b'h')
        || b == b'z' && bytes.get(1) == Some(&b'h')
    {
        return Some('x');
    }
    match b {
        b'p' | b'b' => Some('b'),
        b't' | b'd' => Some('t'),
        b'k' | b'g' => Some('k'),
        b'q' | b'j' => Some('j'),
        b'z' | b'c' | b's' => Some('s'),
        b'a'..=b'z' => Some(b as char),
        _ => None,
    }
}

/// Normalizes voicing pairs (`p/b`, `t/d`, `k/g`) so cross-lingual Mandarin transliterations
/// (`比特` -> `bt`, `吉比特` -> `jbt`) align cleanly with English consonant skeletons.
pub(super) fn cross_lingual_voicing_fold(skel: &str) -> String {
    skel.chars()
        .map(|c| match c {
            'p' => 'b',
            'd' => 't',
            'g' => 'k',
            other => other,
        })
        .collect()
}

/// Optimal String Alignment (Damerau-Levenshtein) distance allowing adjacent consonant
/// transpositions (`rt <-> tr` in `postmortem <-> postmodern`) at unit cost.
pub(super) fn ascii_edit_distance(a: &str, b: &str) -> usize {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let m = ab.len();
    let n = bb.len();
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }
    let mut dp = vec![vec![0usize; n + 1]; m + 1];
    for (i, row) in dp.iter_mut().enumerate().take(m + 1) {
        row[0] = i;
    }
    for (j, cell) in dp[0].iter_mut().enumerate().take(n + 1) {
        *cell = j;
    }
    for i in 1..=m {
        for j in 1..=n {
            let cost = usize::from(ab[i - 1] != bb[j - 1]);
            let mut best = (dp[i - 1][j] + 1)
                .min(dp[i][j - 1] + 1)
                .min(dp[i - 1][j - 1] + cost);
            if i > 1 && j > 1 && ab[i - 1] == bb[j - 2] && ab[i - 2] == bb[j - 1] {
                best = best.min(dp[i - 2][j - 2] + 1);
            }
            dp[i][j] = best;
        }
    }
    dp[m][n]
}

pub(super) struct DraftBilingualContext {
    lower: String,
    compact: String,
    ascii_words: Vec<(String, String)>,
    /// Linearized sequence of `(fuzzy_mandarin_syl, folded_consonant, original_char)` across CJK
    /// chars & digits in `draft`, enabling general cross-lingual alignment (`四比特` <-> `4-bit`,
    /// `八比特` <-> `8-bit`) without any word-specific rules.
    spoken_syls: Vec<(String, Option<char>, Option<char>)>,
}

/// Converts a contiguous Mandarin numeral slice (`一百`, `八百`, `二十四`, `一零零`, `五`, `两百`)
/// into its Arabic decimal string (`100`, `800`, `24`, `100`, `5`, `200`).
pub(super) fn parse_mandarin_numeral_run(run: &[char]) -> Option<String> {
    if run.is_empty() {
        return None;
    }
    let digit_val = |c: char| -> Option<u64> {
        match c {
            '零' | '〇' => Some(0),
            '一' | '幺' => Some(1),
            '二' | '两' | '俩' => Some(2),
            '三' => Some(3),
            '四' => Some(4),
            '五' => Some(5),
            '六' => Some(6),
            '七' => Some(7),
            '八' => Some(8),
            '九' => Some(9),
            _ => None,
        }
    };
    let unit_val = |c: char| -> Option<u64> {
        match c {
            '十' => Some(10),
            '百' => Some(100),
            '千' => Some(1000),
            _ => None,
        }
    };

    let has_unit = run.iter().any(|&c| unit_val(c).is_some());
    if !has_unit {
        let mut out = String::with_capacity(run.len());
        for &c in run {
            let d = digit_val(c)?;
            out.push(char::from(b'0' + u8::try_from(d).ok()?));
        }
        return Some(out);
    }

    let mut total = 0u64;
    let mut current: Option<u64> = None;
    for &c in run {
        if let Some(d) = digit_val(c) {
            current = Some(d);
        } else {
            let u = unit_val(c)?;
            let mult = current.unwrap_or(1);
            total = total.saturating_add(mult.saturating_mul(u));
            current = None;
        }
    }
    if let Some(rem) = current {
        total = total.saturating_add(rem);
    }
    Some(total.to_string())
}

pub(super) fn is_mandarin_numeral_char(c: char) -> bool {
    matches!(
        c,
        '零' | '〇'
            | '一'
            | '幺'
            | '二'
            | '两'
            | '俩'
            | '三'
            | '四'
            | '五'
            | '六'
            | '七'
            | '八'
            | '九'
            | '十'
            | '百'
            | '千'
    )
}

/// Normalizes spoken Mandarin numerals immediately following ASCII letters (`a一百 -> a100`,
/// `h八百 -> h800`, `g五 -> g5`, `gpt四 -> gpt4`, `qwen三 -> qwen3`) so pure-acoustic Pass 1
/// drafts match alphanumeric entities in Pass 2 Phonetic RAG with zero bias-prompt coupling.
pub(super) fn normalize_alphanumeric_cn_numerals(lower: &str) -> String {
    let chars: Vec<char> = lower.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(lower.len());
    let mut i = 0usize;
    let mut prev_was_ascii_alpha = false;
    while i < n {
        let c = chars[i];
        if prev_was_ascii_alpha && is_mandarin_numeral_char(c) {
            let start = i;
            while i < n && is_mandarin_numeral_char(chars[i]) {
                i += 1;
            }
            if let Some(digits) = parse_mandarin_numeral_run(&chars[start..i]) {
                out.push_str(&digits);
            } else {
                for &ch in &chars[start..i] {
                    out.push(ch);
                }
            }
            prev_was_ascii_alpha = false;
            continue;
        }
        out.push(c);
        if c.is_ascii_alphabetic() {
            prev_was_ascii_alpha = true;
        } else if !c.is_whitespace() && c != '-' {
            prev_was_ascii_alpha = false;
        }
        i += 1;
    }
    out
}

impl DraftBilingualContext {
    pub(super) fn new(draft: &str, chars: &[char], char_opts: &[Vec<String>]) -> Self {
        let lower = normalize_alphanumeric_cn_numerals(&draft.to_ascii_lowercase());
        let compact: String = lower
            .chars()
            .filter(|c| !c.is_whitespace() && !matches!(c, '-' | '_' | '.'))
            .collect();
        let ascii_words: Vec<(String, String)> = lower
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(|w| {
                let alpha: String = w.chars().filter(char::is_ascii_alphabetic).collect();
                (w.to_string(), english_phonetic_key(&alpha))
            })
            .collect();

        let mut spoken_syls = Vec::with_capacity(chars.len());
        for (i, &c) in chars.iter().enumerate() {
            if let Some(syl) = char_opts[i].first() {
                spoken_syls.push((syl.clone(), cjk_syllable_consonant(syl), Some(c)));
            } else if let Some(dsyl) = digit_to_mandarin_fuzzy(c) {
                spoken_syls.push((dsyl.to_string(), cjk_syllable_consonant(dsyl), Some(c)));
            } else if !spoken_syls.last().is_some_and(|(s, _, _)| s.is_empty()) {
                // Insert a clause/token boundary marker so cross-lingual CJK windows never bridge
                // across punctuation, spaces, or interleaved ASCII tokens.
                spoken_syls.push((String::new(), None, None));
            }
        }
        Self {
            lower,
            compact,
            ascii_words,
            spoken_syls,
        }
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn match_tier(&self, entry: &BilingualEntry) -> Option<u8> {
        const TAIL_STOP_CHARS: &[char] = &[
            '的', '了', '是', '在', '我', '你', '他', '不', '要', '这', '那', '也', '都', '就',
        ];
        // 1. Exact/normalized lexical match (`work tree` -> `worktree`, `qwen 3` -> `Qwen3`,
        //    `gemini` -> `Gemini`, `4 bit` -> `4-bit`).
        if entry.compact_lower.len() >= 3 && self.compact.contains(&entry.compact_lower) {
            return Some(0);
        }
        if entry.compact_lower.len() == 2
            && self
                .ascii_words
                .iter()
                .any(|(w, _)| w == &entry.compact_lower)
        {
            return Some(0);
        }

        // 2. General cross-lingual digit + phonetic consonant alignment (`四比特 -> 4-bit`, `八比特
        //    -> 8-bit`, `三核 -> 3-core`), zero word-specific rules. Require the leading digit
        //    positions to be actual Mandarin/ASCII numerals and reject CJK function stopwords in
        //    the tail so ordinary prose (`识别的` -> `si|b|t`) never falsely triggers `4-bit`
        //    (#754).
        if !entry.digit_syls.is_empty() && entry.alpha_skel.len() >= 2 {
            if self.lower.contains(&entry.alpha_raw) {
                return Some(0);
            }
            let target_tail = cross_lingual_voicing_fold(&entry.alpha_skel);
            let dlen = entry.digit_syls.len();
            let tlen = target_tail.len();
            let total = dlen + tlen;
            if self.spoken_syls.len() >= total {
                for start in 0..=(self.spoken_syls.len() - total) {
                    if (0..total).any(|k| self.spoken_syls[start + k].0.is_empty()) {
                        continue;
                    }
                    let digits_match = (0..dlen).all(|k| {
                        let (ref syl, _, orig) = self.spoken_syls[start + k];
                        syl == entry.digit_syls[k]
                            && orig
                                .is_some_and(|c| c.is_ascii_digit() || is_mandarin_numeral_char(c))
                    });
                    if !digits_match {
                        continue;
                    }
                    if (0..tlen).any(|k| {
                        self.spoken_syls[start + dlen + k]
                            .2
                            .is_some_and(|c| TAIL_STOP_CHARS.contains(&c))
                    }) {
                        continue;
                    }
                    let tail_skel: String = (0..tlen)
                        .filter_map(|k| self.spoken_syls[start + dlen + k].1)
                        .collect();
                    if tail_skel == target_tail {
                        return Some(0);
                    }
                }
            }
            return None;
        }

        // 3. General English phonetic-skeleton fuzzy match with voicing fold (`p/b, t/d, k/g`) and
        //    Damerau-Levenshtein transposition (`Hydrogen` <-> `Hydrgen` / `Hyperion`, `postmortem`
        //    <-> `postmodern`, `Colab` <-> `Collab`, `GitHub` <-> `GetHub`), plus vowel-rich exact
        //    skeleton recall (`Lyria` <-> `Laria` / `Learia`) and clause-bounded cross-lingual CJK
        //    consonant-skeleton recall (`第八个` `tbk` <-> `debug` `tbk`, `克莱德` `klt` <->
        //    `Clade` `klt`).
        if entry.alpha_raw.len() >= 4 && entry.alpha_skel.len() >= 3 {
            let target_folded = cross_lingual_voicing_fold(&entry.alpha_skel);
            let lead = target_folded.as_bytes()[0];
            for (w, w_skel) in &self.ascii_words {
                if w.len() < 3 || w_skel.len() < 3 {
                    continue;
                }
                let w_folded = cross_lingual_voicing_fold(w_skel);
                if w_folded.as_bytes()[0] != lead {
                    continue;
                }
                let max_dist = if target_folded.len() >= 5 && w.len() >= 5 {
                    2
                } else {
                    usize::from(target_folded.len() >= 4)
                };
                if ascii_edit_distance(&w_folded, &target_folded) <= max_dist {
                    return Some(1);
                }
            }
            // Cross-lingual Mandarin homophone recall: require an exact contiguous 3+ consonant
            // match within a single CJK clause (no punctuation/ASCII bridging) so `第八个` (`tbk`)
            // recalls `debug` (`tbk`) and `克莱德` (`klt`) recalls `Clade` (`klt`) at tier 2.
            if self.matches_cjk_consonant_skeleton(&target_folded) {
                return Some(2);
            }
            return None;
        }

        // 3b. Vowel-rich English entities (`len >= 5`, `alpha_skel.len() == 2`, e.g. `Lyria` ->
        //     `lr`): match ASCII ASR mishearings (`Laria`, `Learia`) that share the exact same
        //     folded consonant skeleton and sit within edit distance `<= 2`.
        if entry.alpha_raw.len() >= 5 && entry.alpha_skel.len() == 2 {
            let target_folded = cross_lingual_voicing_fold(&entry.alpha_skel);
            for (w, w_skel) in &self.ascii_words {
                if w.len() < 4 || w_skel.len() != 2 {
                    continue;
                }
                if cross_lingual_voicing_fold(w_skel) == target_folded
                    && ascii_edit_distance(w, &entry.alpha_raw) <= 2
                {
                    return Some(1);
                }
            }
            return None;
        }

        // 4. Short 1-2 letter key/code token (`Fn`, `A100`, `L4`, `G4`, `M5`): when the entity
        //    carries digits (`A100`, `G5`, `M4`), require the matched draft token to also carry
        //    digits so bare English articles (`a`, `g`) never falsely trigger GPU/chip names;
        //    pure-alpha 2-letter keys (`Fn`) only match exact `fn` or a digit-bearing 2-char slip
        //    like `F1 -> Fn`, never ordinary English words (`at -> AI`, `let -> LE`, `protocol ->
        //    PR`).
        if !entry.alpha_raw.is_empty() && entry.alpha_raw.len() <= 2 {
            let lead = entry.alpha_raw.as_bytes()[0] as char;
            let has_digits = !entry.digit_syls.is_empty();
            let entry_digits: String = entry
                .compact_lower
                .chars()
                .filter(char::is_ascii_digit)
                .collect();
            for (w, _) in &self.ascii_words {
                let w_has_digit = w.bytes().any(|b| b.is_ascii_digit());
                if has_digits {
                    if !w_has_digit {
                        continue;
                    }
                    // Strict alpha-prefix & digit-structure parity (`clade:RFC-119`, #2536/#2746):
                    // `H100` (`alpha="h"`, `digits="100"`) matches `h100`/`h800`, NEVER unrelated
                    // words whose spoken trailing version number turns into `hiq5` (`alpha="hiq"`,
                    // `digits="5"`).
                    let w_alpha: String = w.chars().filter(char::is_ascii_alphabetic).collect();
                    let w_digits: String = w.chars().filter(char::is_ascii_digit).collect();
                    if w_alpha == entry.alpha_raw
                        && (w_digits == entry_digits
                            || (!w_digits.is_empty()
                                && w_digits.len() == entry_digits.len()
                                && ascii_edit_distance(&w_digits, &entry_digits) <= 1))
                    {
                        return Some(1);
                    }
                } else if w == &entry.compact_lower
                    || (w_has_digit && w.len() <= 3 && w.starts_with(lead))
                {
                    return Some(1);
                }
            }
        }
        None
    }

    fn matches_cjk_consonant_skeleton(&self, target_folded: &str) -> bool {
        const CJK_STOP_CHARS: &[char] = &[
            '把', '的', '了', '是', '在', '我', '你', '他', '不', '要', '这', '那', '可', '能',
            '会', '也', '都', '就', '说', '给', '和', '与', '很', '被', '让',
        ];
        let tlen = target_folded.len();
        if tlen < 3 || self.spoken_syls.len() < tlen {
            return false;
        }
        for start in 0..=(self.spoken_syls.len() - tlen) {
            let window = &self.spoken_syls[start..start + tlen];
            if window.iter().any(|(s, c, _)| s.is_empty() || c.is_none()) {
                continue;
            }
            // Reject ordinary Chinese grammar spans containing high-frequency function words
            // (flight-recorder #424: `可能把` `klb` must never falsely trigger `Colab` `klb`).
            if window
                .iter()
                .filter_map(|(_, _, ch)| *ch)
                .any(|ch| CJK_STOP_CHARS.contains(&ch))
            {
                continue;
            }
            let cjk_skel: String = window.iter().filter_map(|(_, c, _)| *c).collect();
            if cjk_skel == target_folded {
                return true;
            }
        }
        false
    }
}

/// Checks whether two same-length (3..=5) fuzzy syllable sequences are acoustically close enough
/// to represent an ASR mishearing of a personal term (e.g. `圣下门` `sen-xia-men` vs `上下文`
/// `san-xia-wen`, or `瘦金体` vs `首筋体`).
///
/// Requires:
/// - At least `len - 2` exact fuzzy-syllable matches (and `>= 1` exact match for 3-char terms, `>=
///   2` for 4-char, `>= 3` for 5-char),
/// - Every non-identical syllable pair must be acoustically confusable (edit distance `<= 1` on
///   fuzzy-normalized ASCII syllables, or shared final/initial with nasal/glide confusion such as
///   `en<->an`, `men<->wen`).
pub(super) fn is_near_phonetic_match(a: &[&str], b: &[String]) -> bool {
    if a.len() != b.len() || a.len() < 3 {
        return false;
    }
    let mut exact = 0usize;
    let mut close_diffs = 0usize;
    for (&sa, sb) in a.iter().zip(b.iter()) {
        if sa == sb.as_str() {
            exact += 1;
        } else if syllables_acoustically_close(sa, sb) {
            close_diffs += 1;
        } else {
            return false;
        }
    }
    // For 3-char terms: either 2 exact + 1 close, OR 1 exact + 2 very-close (e.g. `圣下门` vs
    // `上下文`: `xia` exact, `sen~san` edit-1, `men~wen` edit-1).
    let min_exact = a.len().saturating_sub(2).max(1);
    exact >= min_exact && close_diffs > 0 && exact + close_diffs == a.len()
}

/// First-principles Mandarin phonology matcher for 2-char personal entities (#142):
/// requires ONE exact fuzzy syllable and ONE syllable differing ONLY by a Mandarin medial glide
/// (`i` / `u`) while preserving BOTH the initial onset AND the final coda (e.g. `yuan` <-> `yan`
/// for `圆凯` -> `颜楷`, `xuan` <-> `xian`, `guan` <-> `gan`). Rejects coda drops (`ji` vs `jin`
/// for `手机` vs `瘦金`) and initial mismatches (`da` vs `yan` for `打开` vs `颜楷`).
pub(super) fn is_two_char_medial_glide_match(a: &[&str], b: &[String]) -> bool {
    if a.len() != 2 || b.len() != 2 {
        return false;
    }
    let (m0, m1) = (a[0] == b[0], a[1] == b[1]);
    if m0 && !m1 {
        syllables_medial_glide_close(a[1], &b[1])
    } else if !m0 && m1 {
        syllables_medial_glide_close(a[0], &b[0])
    } else {
        false
    }
}

fn syllables_medial_glide_close(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len() < 3 || bb.len() < 3 || ab == bb {
        return false;
    }
    // Same initial onset and same final coda (e.g. `y...n`, `g...n`, `x...n`).
    if ab[0] != bb[0] || ab[ab.len() - 1] != bb[bb.len() - 1] {
        return false;
    }
    let diff = ab.len().abs_diff(bb.len());
    if diff == 0 {
        // Single interior `'i' <-> 'u'` medial substitution (e.g. `xian` <-> `xuan`).
        let mut diffs = 0usize;
        for (&x, &y) in ab.iter().zip(bb.iter()) {
            if x != y {
                if !matches!((x, y), (b'i', b'u') | (b'u', b'i')) {
                    return false;
                }
                diffs += 1;
            }
        }
        return diffs == 1;
    }
    if diff == 1 {
        // Single interior `'i'` or `'u'` medial insertion/deletion (e.g. `yan` <-> `yuan`).
        let (short, long) = if ab.len() < bb.len() {
            (ab, bb)
        } else {
            (bb, ab)
        };
        let mut i = 0usize;
        let mut j = 0usize;
        let mut skipped: Option<u8> = None;
        while i < short.len() && j < long.len() {
            if short[i] == long[j] {
                i += 1;
                j += 1;
            } else if skipped.is_none() {
                skipped = Some(long[j]);
                j += 1;
            } else {
                return false;
            }
        }
        if skipped.is_none() && j + 1 == long.len() {
            skipped = Some(long[j]);
        }
        return matches!(skipped, Some(b'i' | b'u'));
    }
    false
}

pub(super) fn syllables_acoustically_close(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.is_empty() || bb.is_empty() || ab.len().abs_diff(bb.len()) > 1 {
        return false;
    }
    if ab[0] != bb[0] {
        let pair = if ab[0] < bb[0] {
            (ab[0] as char, bb[0] as char)
        } else {
            (bb[0] as char, ab[0] as char)
        };
        let valid_initial_confusion = matches!(
            pair,
            ('b', 'p')
                | ('c', 's' | 'z')
                | ('d', 't')
                | ('g', 'k')
                | ('j', 'q' | 'x')
                | ('l', 'r')
                | ('m', 'n' | 'w')
                | ('q', 'x')
                | ('r' | 'w', 'y')
                | ('s', 'z')
        );
        if !valid_initial_confusion {
            return false;
        }
    }
    // Single-character substitution / insertion / deletion (covers `sen<->san`, `men<->wen`,
    // `ji<->qi`, `di<->ti`, `gu<->ku`, `bu<->pu`, while rejecting bogus `xian<->tian` /
    // `den<->sen`).
    levenshtein_le_1(ab, bb)
}

fn levenshtein_le_1(a: &[u8], b: &[u8]) -> bool {
    if a == b {
        return true;
    }
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let diff = long.len() - short.len();
    if diff > 1 {
        return false;
    }
    if diff == 0 {
        let mut mismatches = 0usize;
        for (&x, &y) in short.iter().zip(long.iter()) {
            if x != y {
                mismatches += 1;
                if mismatches > 1 {
                    return false;
                }
            }
        }
        return mismatches <= 1;
    }
    // diff == 1: at most one insertion in `long`.
    let mut i = 0usize;
    let mut j = 0usize;
    let mut skipped = false;
    while i < short.len() && j < long.len() {
        if short[i] == long[j] {
            i += 1;
            j += 1;
        } else if !skipped {
            skipped = true;
            j += 1;
        } else {
            return false;
        }
    }
    true
}

pub(super) fn is_cjk_han(c: char) -> bool {
    ('\u{4E00}'..='\u{9FFF}').contains(&c)
}

pub(super) fn char_fuzzy_syllables(c: char) -> Vec<String> {
    let mut out = Vec::with_capacity(2);
    if let Some(multi) = c.to_pinyin_multi() {
        for py in multi {
            let norm = normalize_fuzzy_syllable(py.plain());
            if !norm.is_empty() && !out.contains(&norm) {
                out.push(norm);
                if out.len() >= 2 {
                    break;
                }
            }
        }
    }
    out
}

/// Folds Mandarin acoustic confusions (`zh->z`, `ch->c`, `sh->s`, `n->l`, `f->h`, `ang->an`,
/// `eng->en`, `ing->in`, `iang->ian`, `uang->uan`) into a canonical fuzzy key.
#[must_use]
pub fn normalize_fuzzy_syllable(raw: &str) -> String {
    let mut s = raw.trim().to_ascii_lowercase();
    if s.is_empty() {
        return s;
    }
    // Initial folding.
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
    // Final folding (`-ng -> -n`).
    if let Some(stem) = s.strip_suffix("ng") {
        s = format!("{stem}n");
    }
    s
}

pub(super) fn expand_keys(
    opts: &[Vec<String>],
    pos: usize,
    cur: &mut Vec<String>,
    out: &mut Vec<String>,
    limit: usize,
) {
    if out.len() >= limit {
        return;
    }
    if pos == opts.len() {
        out.push(cur.join("|"));
        return;
    }
    for choice in &opts[pos] {
        cur.push(choice.clone());
        expand_keys(opts, pos + 1, cur, out, limit);
        cur.pop();
        if out.len() >= limit {
            break;
        }
    }
}
