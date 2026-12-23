//! Shuangpin (Double Pinyin) 2-key-per-syllable schemes: Full, Xiaohe, Ziranma, Microsoft.

use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

use crate::{
    FuzzyConfig,
    syllables::{SyllableId, lookup_syllable},
};

/// Supported Pinyin keyboard schemes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ShuangpinScheme {
    /// Standard full Pinyin (`shuang` = 6 keys).
    #[default]
    Full,
    /// Xiaohe Shuangpin (小鹤双拼: `ul` -> `shuang`).
    Xiaohe,
    /// Ziranma Shuangpin (自然码: `ud` -> `shuang`).
    Ziranma,
    /// Microsoft Shuangpin (微软双拼: `ud` -> `shuang`).
    Microsoft,
}

/// Expands a 2-letter ASCII key pair under the given Shuangpin scheme into valid [`SyllableId`]s.
#[must_use]
pub fn expand_shuangpin_pair(scheme: ShuangpinScheme, c1: u8, c2: u8) -> SmallVec<[SyllableId; 2]> {
    let mut out = SmallVec::new();
    if scheme == ShuangpinScheme::Full
        || !c1.is_ascii_lowercase()
        || !(c2.is_ascii_lowercase() || (scheme == ShuangpinScheme::Microsoft && c2 == b';'))
    {
        return out;
    }

    // Zero-initial two-key vowel rules shared across Xiaohe & Ziranma (e.g. `aa`->`a`,
    // `ah`->`ang`).
    if let Some(zero_syl) = zero_initial_pair(scheme, c1, c2)
        && let Some(id) = lookup_syllable(zero_syl)
    {
        out.push(id);
        return out;
    }

    let initial = map_initial(scheme, c1);
    if initial.is_empty() {
        return out;
    }

    for fin in map_finals(scheme, c2) {
        let composed = compose_initial_final(initial, fin);
        if let Some(id) = lookup_syllable(&composed)
            && !out.contains(&id)
        {
            out.push(id);
        }
    }
    out
}

/// Expands a 2-letter ASCII key pair under the given Shuangpin scheme into valid [`SyllableId`]s
/// together with fuzzy penalties `(id, penalty, is_fuzzy)`.
///
/// Unlike post-hoc syllable expansion, this expands enabled fuzzy initials (`z/zh`, `c/ch`, `s/sh`,
/// `n/l`, `f/h`, `r/l`) and finals (`an/ang`, `en/eng`, `in/ing`, `ian/iang`, `uan/uang`, `ue/ve`)
/// **before** syllable lookup so Shuangpin fuzzy pairs whose raw pre-fuzzy combination is not a
/// valid Mandarin syllable (e.g. Xiaohe `f+l` -> `fuang` -> `huang`, `s+l` -> `suang` -> `shuang`,
/// `d+b` -> `din` -> `ding`, `l+f` -> `len` -> `leng`, `r+d` -> `rai` -> `lai`) work seamlessly
/// across all Shuangpin schemes (GitHub #115).
#[must_use]
pub fn expand_shuangpin_pair_with_fuzzy(
    scheme: ShuangpinScheme,
    c1: u8,
    c2: u8,
    fuzzy: &FuzzyConfig,
) -> SmallVec<[(SyllableId, f32, bool); 6]> {
    let mut out: SmallVec<[(SyllableId, f32, bool); 6]> = SmallVec::new();
    if scheme == ShuangpinScheme::Full
        || !c1.is_ascii_lowercase()
        || !(c2.is_ascii_lowercase() || (scheme == ShuangpinScheme::Microsoft && c2 == b';'))
    {
        return out;
    }

    let mut push_unique = |id: SyllableId, pen: f32, is_fuzzy: bool| {
        if let Some(existing) = out.iter_mut().find(|(eid, _, _)| *eid == id) {
            if pen < existing.1 || (!is_fuzzy && existing.2) {
                *existing = (id, pen, is_fuzzy);
            }
        } else {
            out.push((id, pen, is_fuzzy));
        }
    };

    // Zero-initial two-key vowel rules shared across Xiaohe & Ziranma (e.g. `aa`->`a`, `an`->`an`).
    if let Some(zero_syl) = zero_initial_pair(scheme, c1, c2)
        && let Some(id) = lookup_syllable(zero_syl)
    {
        push_unique(id, 0.0, false);
        for (fid, pen) in fuzzy.expand(zero_syl) {
            push_unique(fid, pen, true);
        }
        return out;
    }

    let raw_initial = map_initial(scheme, c1);
    if raw_initial.is_empty() {
        return out;
    }

    let initial_variants = fuzzy.expand_initial(raw_initial);
    for fin in map_finals(scheme, c2) {
        for (fin_var, fin_edits) in fuzzy.expand_final(fin) {
            for &(init_var, init_edits) in &initial_variants {
                let composed = compose_initial_final(init_var, fin_var);
                if let Some(id) = lookup_syllable(&composed) {
                    let total_edits = init_edits + fin_edits;
                    #[allow(clippy::cast_precision_loss)]
                    let pen = (total_edits as f32) * fuzzy.fuzzy_penalty;
                    push_unique(id, pen, total_edits > 0);
                }
            }
        }
    }
    out
}

/// Positions where a one-key syllable participates in a parse with the fewest omitted finals.
/// Keep *all* tied segmentations for language-model scoring. A valid sequence of complete
/// pairs therefore never sprouts abbreviation candidates. Apostrophes are hard boundaries.
#[must_use]
pub fn shuangpin_initial_mask(scheme: ShuangpinScheme, keys: &[u8]) -> Vec<bool> {
    shuangpin_initial_mask_with_fuzzy(scheme, keys, &FuzzyConfig::default())
}

/// Fuzzy-aware variant of [`shuangpin_initial_mask`]: recognizes 2-key Shuangpin pairs that become
/// valid Mandarin syllables via enabled fuzzy rules (`f+l -> huang`, `d+b -> ding`, `s+l ->
/// shuang`) as complete pairs instead of splitting them into two single-key abbreviations (GitHub
/// #115).
#[must_use]
pub fn shuangpin_initial_mask_with_fuzzy(
    scheme: ShuangpinScheme,
    keys: &[u8],
    fuzzy: &FuzzyConfig,
) -> Vec<bool> {
    let n = keys.len();
    let mut singles = vec![false; n];
    if scheme == ShuangpinScheme::Full || n == 0 {
        return singles;
    }
    let pairs: Vec<bool> = keys
        .windows(2)
        .map(|p| !expand_shuangpin_pair_with_fuzzy(scheme, p[0], p[1], fuzzy).is_empty())
        .collect();
    let initial = |i: usize| {
        !map_initial(scheme, keys[i]).is_empty()
            || (i + 1 == n && !expand_shuangpin_initial(scheme, keys[i]).is_empty())
    };
    // Minimum number of missing finals required to finish each suffix.
    let mut cost = vec![usize::MAX; n + 1];
    cost[n] = 0;
    for i in (0..n).rev() {
        if keys[i] == b'\'' {
            cost[i] = cost[i + 1];
            continue;
        }
        if initial(i) {
            cost[i] = cost[i + 1].saturating_add(1);
        }
        if pairs.get(i) == Some(&true) {
            cost[i] = cost[i].min(cost[i + 2]);
        }
    }
    if cost[0] == usize::MAX {
        // The lattice may start on the English track. Preserve trailing-initial completion.
        singles[n - 1] = initial(n - 1);
        return singles;
    }
    let mut reachable = vec![false; n + 1];
    reachable[0] = true;
    for i in 0..n {
        if !reachable[i] {
            continue;
        }
        if keys[i] == b'\'' {
            reachable[i + 1] = true;
            continue;
        }
        if pairs.get(i) == Some(&true) && cost[i] == cost[i + 2] {
            reachable[i + 2] = true;
        }
        if initial(i) && cost[i] == cost[i + 1].saturating_add(1) {
            singles[i] = true;
            reachable[i + 1] = true;
        }
    }
    singles
}

/// Prefer a still-unfinished trailing pair to reinterpreting an earlier complete pair.
#[must_use]
pub const fn initial_log_cost(end: usize, input_len: usize) -> f32 {
    if end == input_len { -1.35 } else { -2.7 }
}

/// Possible syllables when the second key of a pair is omitted. Use the
/// layout itself so retroflex initials, zero initials and Microsoft's `;` agree with exact input.
#[must_use]
pub fn expand_shuangpin_initial(scheme: ShuangpinScheme, first: u8) -> SmallVec<[SyllableId; 32]> {
    let mut ids = SmallVec::new();
    for &second in b"abcdefghijklmnopqrstuvwxyz;" {
        for id in expand_shuangpin_pair(scheme, first, second) {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
    }
    ids
}

fn zero_initial_pair(scheme: ShuangpinScheme, c1: u8, c2: u8) -> Option<&'static str> {
    match scheme {
        ShuangpinScheme::Xiaohe | ShuangpinScheme::Ziranma => match (c1, c2) {
            (b'a', b'a') => Some("a"),
            (b'a', b'i') => Some("ai"),
            (b'a', b'n') => Some("an"),
            (b'a', b'h') => Some("ang"),
            (b'a', b'o') => Some("ao"),
            (b'e', b'e') => Some("e"),
            (b'e', b'i') => Some("ei"),
            (b'e', b'n') => Some("en"),
            (b'e', b'g') => Some("eng"),
            (b'e', b'r') => Some("er"),
            (b'o', b'o') => Some("o"),
            (b'o', b'u') => Some("ou"),
            _ => None,
        },
        ShuangpinScheme::Microsoft => match (c1, c2) {
            (b'o', b'a') => Some("a"),
            (b'o', b'l') => Some("ai"),
            (b'o', b'j') => Some("an"),
            (b'o', b'h') => Some("ang"),
            (b'o', b'k') => Some("ao"),
            (b'o', b'e') => Some("e"),
            (b'o', b'z') => Some("ei"),
            (b'o', b'f') => Some("en"),
            (b'o', b'g') => Some("eng"),
            (b'o', b'r') => Some("er"),
            (b'o', b'o') => Some("o"),
            (b'o', b'b') => Some("ou"),
            _ => None,
        },
        ShuangpinScheme::Full => None,
    }
}

fn map_initial(scheme: ShuangpinScheme, key: u8) -> &'static str {
    match (scheme, key) {
        (_, b'u') => "sh",
        (_, b'i') => "ch",
        (_, b'v') => "zh",
        (_, b'b') => "b",
        (_, b'p') => "p",
        (_, b'm') => "m",
        (_, b'f') => "f",
        (_, b'd') => "d",
        (_, b't') => "t",
        (_, b'n') => "n",
        (_, b'l') => "l",
        (_, b'g') => "g",
        (_, b'k') => "k",
        (_, b'h') => "h",
        (_, b'j') => "j",
        (_, b'q') => "q",
        (_, b'x') => "x",
        (_, b'r') => "r",
        (_, b'z') => "z",
        (_, b'c') => "c",
        (_, b's') => "s",
        (_, b'y') => "y",
        (_, b'w') => "w",
        _ => "",
    }
}

fn map_finals(scheme: ShuangpinScheme, key: u8) -> &'static [&'static str] {
    match scheme {
        ShuangpinScheme::Xiaohe => match key {
            b'a' => &["a"],
            b'o' => &["o", "uo"],
            b'e' => &["e"],
            b'i' => &["i"],
            b'u' => &["u"],
            b'v' => &["v", "ui"],
            b'b' => &["in"],
            b'c' => &["ao"],
            b'd' => &["ai"],
            b'f' => &["en"],
            b'g' => &["eng"],
            b'h' => &["ang"],
            b'j' => &["an"],
            b'k' => &["ing", "uai"],
            b'l' => &["iang", "uang"],
            b'm' => &["ian"],
            b'n' => &["iao"],
            b'p' => &["ie"],
            b'q' => &["iu"],
            b'r' => &["uan"],
            b's' => &["ong", "iong"],
            b't' => &["ue", "ve"],
            b'w' => &["ei"],
            b'x' => &["ia", "ua"],
            b'y' => &["un"],
            b'z' => &["ou"],
            _ => &[],
        },
        ShuangpinScheme::Ziranma => match key {
            b'a' => &["a"],
            b'o' => &["o", "uo"],
            b'e' => &["e"],
            b'i' => &["i"],
            b'u' => &["u"],
            b'v' => &["v", "ui"],
            b'b' => &["ou"],
            b'c' => &["iao"],
            b'd' => &["uang", "iang"],
            b'f' => &["en"],
            b'g' => &["eng"],
            b'h' => &["ang"],
            b'j' => &["an"],
            b'k' => &["ao"],
            b'l' => &["ai"],
            b'm' => &["ian"],
            b'n' => &["in"],
            b'p' => &["un"],
            b'q' => &["iu"],
            b'r' => &["uan"],
            b's' => &["ong", "iong"],
            b't' => &["ue", "ve"],
            b'w' => &["ia", "ua"],
            b'x' => &["ie"],
            b'y' => &["ing", "uai"],
            b'z' => &["ei"],
            _ => &[],
        },
        ShuangpinScheme::Microsoft => match key {
            b'a' => &["a"],
            b'o' => &["o", "uo"],
            b'e' => &["e"],
            b'i' => &["i"],
            b'u' => &["u"],
            b'v' => &["ui", "ue"],
            b'y' => &["v", "uai"],
            b'b' => &["ou"],
            b'c' => &["iao"],
            b'd' => &["uang", "iang"],
            b'f' => &["en"],
            b'g' => &["eng"],
            b'h' => &["ang"],
            b'j' => &["an"],
            b'k' => &["ao"],
            b'l' => &["ai"],
            b'm' => &["ian"],
            b'n' => &["in"],
            b'p' => &["un"],
            b'q' => &["iu"],
            b'r' => &["uan"],
            b's' => &["ong", "iong"],
            b't' => &["ve"],
            b'w' => &["ia", "ua"],
            b'x' => &["ie"],
            b';' => &["ing"],
            b'z' => &["ei"],
            _ => &[],
        },
        ShuangpinScheme::Full => &[],
    }
}

fn compose_initial_final(initial: &str, fin: &str) -> String {
    // Handle `j`/`q`/`x`/`y` + `v`/`ve` orthography (`ju`, `jue`, `yu`, `yue`) and `l`/`n` + `ue`
    // -> `lve`/`nve` (`略`, `虐`).
    if matches!(initial, "j" | "q" | "x" | "y") {
        match fin {
            "v" => return format!("{initial}u"),
            "ve" => return format!("{initial}ue"),
            _ => {}
        }
    } else if matches!(initial, "l" | "n") && fin == "ue" {
        return format!("{initial}ve");
    }
    let mut s = String::with_capacity(initial.len() + fin.len());
    s.push_str(initial);
    s.push_str(fin);
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::syllables::canonical_syllable;

    #[test]
    fn test_should_decode_xiaohe_shuangpin_pairs() {
        // 小鹤双拼: ul -> shuang, vs -> zhong, go -> guo, ju -> ju / jv->ju
        let ul = expand_shuangpin_pair(ShuangpinScheme::Xiaohe, b'u', b'l');
        assert_eq!(ul.len(), 1);
        assert_eq!(canonical_syllable(ul[0]), "shuang");

        let vs = expand_shuangpin_pair(ShuangpinScheme::Xiaohe, b'v', b's');
        assert_eq!(canonical_syllable(vs[0]), "zhong");

        let xt = expand_shuangpin_pair(ShuangpinScheme::Xiaohe, b'x', b't');
        assert_eq!(canonical_syllable(xt[0]), "xue");
    }

    #[test]
    fn issue115_shuangpin_fuzzy_expands_invalid_pre_fuzzy_pairs_and_guards_disabled() {
        let classic = FuzzyConfig::classic();
        let off = FuzzyConfig::default();

        // 1. Exact repros (Xiaohe): raw pair is NOT a valid Mandarin syllable without fuzzy!
        let fl: Vec<&str> =
            expand_shuangpin_pair_with_fuzzy(ShuangpinScheme::Xiaohe, b'f', b'l', &classic)
                .into_iter()
                .map(|(id, _, _)| canonical_syllable(id))
                .collect();
        assert!(
            fl.contains(&"huang"),
            "f+l with f_h should expand to huang: {fl:?}"
        );
        assert!(
            expand_shuangpin_pair_with_fuzzy(ShuangpinScheme::Xiaohe, b'f', b'l', &off).is_empty()
        );

        let sl: Vec<&str> =
            expand_shuangpin_pair_with_fuzzy(ShuangpinScheme::Xiaohe, b's', b'l', &classic)
                .into_iter()
                .map(|(id, _, _)| canonical_syllable(id))
                .collect();
        assert!(
            sl.contains(&"shuang"),
            "s+l with s_sh should expand to shuang: {sl:?}"
        );

        let db: Vec<&str> =
            expand_shuangpin_pair_with_fuzzy(ShuangpinScheme::Xiaohe, b'd', b'b', &classic)
                .into_iter()
                .map(|(id, _, _)| canonical_syllable(id))
                .collect();
        assert!(
            db.contains(&"ding"),
            "d+b with in_ing should expand to ding: {db:?}"
        );

        let lf: Vec<&str> =
            expand_shuangpin_pair_with_fuzzy(ShuangpinScheme::Xiaohe, b'l', b'f', &classic)
                .into_iter()
                .map(|(id, _, _)| canonical_syllable(id))
                .collect();
        assert!(
            lf.contains(&"leng"),
            "l+f with en_eng should expand to leng: {lf:?}"
        );

        // 2. Sibling schemes: Ziranma `f+d -> huang`, `d+n -> ding`; `r_l` `r+d -> lai`.
        let zd: Vec<&str> =
            expand_shuangpin_pair_with_fuzzy(ShuangpinScheme::Ziranma, b'f', b'd', &classic)
                .into_iter()
                .map(|(id, _, _)| canonical_syllable(id))
                .collect();
        assert!(
            zd.contains(&"huang"),
            "Ziranma f+d should expand to huang: {zd:?}"
        );

        let mut rl = FuzzyConfig::default();
        rl.r_l = true;
        let rd: Vec<&str> =
            expand_shuangpin_pair_with_fuzzy(ShuangpinScheme::Xiaohe, b'r', b'd', &rl)
                .into_iter()
                .map(|(id, _, _)| canonical_syllable(id))
                .collect();
        assert!(
            rd.contains(&"lai"),
            "Xiaohe r+d with r_l should expand to lai: {rd:?}"
        );

        // 3. Initial mask treats valid fuzzy pair `db` as a complete pair (NOT 2 abbreviations!).
        let mask_on = shuangpin_initial_mask_with_fuzzy(ShuangpinScheme::Xiaohe, b"db", &classic);
        assert_eq!(mask_on, vec![false, false]);
        let mask_off = shuangpin_initial_mask_with_fuzzy(ShuangpinScheme::Xiaohe, b"db", &off);
        assert_eq!(mask_off, vec![true, true]);
    }
}
