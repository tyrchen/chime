//! 26-key next-valid-Pinyin bitmask prediction for adaptive touchscreen hit-target expansion
//! (`DES-370 §1.1`).

use chime_phonetics::{ShuangpinScheme, expand_shuangpin_initial, expand_shuangpin_pair};

#[inline]
const fn ascii_letter_bit(byte: u8) -> u32 {
    if byte.is_ascii_lowercase() {
        1_u32 << (byte - b'a')
    } else {
        0
    }
}

/// Computes the 26-bit mask of lowercase ASCII letters that can start a canonical Full Pinyin
/// syllable (all letters except `'i'`, `'u'`, and `'v'`).
fn full_pinyin_start_mask() -> u32 {
    let mut mask = 0_u32;
    for b in b'a'..=b'z' {
        let buf = [b];
        if let Ok(s) = std::str::from_utf8(&buf)
            && (chime_phonetics::is_valid_syllable(s)
                || chime_phonetics::is_proper_syllable_prefix(s))
        {
            mask |= ascii_letter_bit(b);
        }
    }
    mask
}

/// Computes the 26-bit mask of lowercase ASCII letters `c` such that `prefix + c` is either a
/// valid Mandarin Pinyin syllable (including `lue`/`nue`) or a proper prefix of one.
fn full_pinyin_continuation_mask(prefix: &str) -> u32 {
    if prefix.is_empty() || prefix.len() > 5 {
        return 0;
    }
    let mut buf = [0_u8; 6];
    let len = prefix.len();
    buf[..len].copy_from_slice(prefix.as_bytes());
    let mut mask = 0_u32;
    for b in b'a'..=b'z' {
        buf[len] = b;
        if let Ok(cand) = std::str::from_utf8(&buf[..=len])
            && (chime_phonetics::is_valid_syllable(cand)
                || matches!(cand, "lue" | "nue")
                || chime_phonetics::is_proper_syllable_prefix(cand))
        {
            mask |= ascii_letter_bit(b);
        }
    }
    mask
}

/// Computes a 26-bit lowercase ASCII mask (`bit 0 = 'a' .. bit 25 = 'z'`) of letters that can
/// validly continue the trailing partial syllable in `raw_buffer` under `scheme` (or start a new
/// syllable when `raw_buffer` ends at a complete syllable boundary).
///
/// Returns `0` when `raw_buffer` is empty or represents non-Pinyin / uppercase / code-switch
/// input so callers apply zero Pinyin bias in neutral or English contexts.
#[must_use]
pub fn valid_next_pinyin_keys(raw_buffer: &str, scheme: ShuangpinScheme) -> u32 {
    if raw_buffer.is_empty() || raw_buffer.bytes().any(|b| b.is_ascii_uppercase()) {
        return 0;
    }
    let allow_semicolon = scheme == ShuangpinScheme::Microsoft;
    if !raw_buffer
        .bytes()
        .all(|b| b.is_ascii_lowercase() || b == b'\'' || (allow_semicolon && b == b';'))
    {
        return 0;
    }

    let tail = raw_buffer.rsplit('\'').next().unwrap_or("");
    if scheme != ShuangpinScheme::Full {
        let mut mask = 0_u32;
        if tail.len() & 1 == 1 {
            let first = tail.as_bytes()[tail.len() - 1];
            for second in b'a'..=b'z' {
                if !expand_shuangpin_pair(scheme, first, second).is_empty() {
                    mask |= ascii_letter_bit(second);
                }
            }
        } else {
            for first in b'a'..=b'z' {
                if !expand_shuangpin_initial(scheme, first).is_empty() {
                    mask |= ascii_letter_bit(first);
                }
            }
        }
        return mask;
    }

    let start_mask = full_pinyin_start_mask();
    if tail.is_empty() {
        return start_mask;
    }

    let bytes = tail.as_bytes();
    let len = bytes.len();
    let mut reach = vec![0_u8; len + 1];
    reach[0] = 1;
    for i in 0..len {
        let state = reach[i];
        if state == 0 {
            continue;
        }
        let max_l = (len - i).min(6);
        for l in 1..=max_l {
            let sub = &tail[i..i + l];
            if !(chime_phonetics::is_valid_syllable(sub) || matches!(sub, "lue" | "nue")) {
                continue;
            }
            if l == 1 && matches!(bytes[i], b'a' | b'e' | b'o') && (state & 1) == 0 {
                continue;
            }
            let ends_vowel = matches!(bytes[i + l - 1], b'a' | b'e' | b'i' | b'o' | b'u' | b'v');
            reach[i + l] |= if ends_vowel { 2 } else { 1 };
        }
    }

    let mut mask = 0_u32;
    for s in len.saturating_sub(5)..len {
        if reach[s] == 0 {
            continue;
        }
        if matches!(bytes[s], b'a' | b'e' | b'o') && (reach[s] & 1) == 0 {
            continue;
        }
        mask |= full_pinyin_continuation_mask(&tail[s..len]);
    }
    if reach[len] != 0 {
        mask |= start_mask;
    }
    if mask != 0 {
        return mask;
    }

    for s in len.saturating_sub(5)..len {
        let cont = full_pinyin_continuation_mask(&tail[s..len]);
        if cont != 0 {
            return cont;
        }
    }
    for s in len.saturating_sub(6)..len {
        let sub = &tail[s..len];
        if chime_phonetics::is_valid_syllable(sub) || matches!(sub, "lue" | "nue") {
            return start_mask;
        }
    }
    0
}

/// Returns `true` when a long lowercase Full-Pinyin string (`n >= 9`) consists of a canonically
/// segmentable prefix followed by an unfinished `1..=5`-byte Mandarin syllable prefix (such as
/// `...gongyuanz`, `...jintia`, `...zhon`), keeping incremental caching hot and preventing
/// quadratic typo/English-spellcheck explosions mid-sentence.
pub(crate) fn is_mid_syllable_canonical_long(lower: &str) -> bool {
    let n = lower.len();
    if n < 9 || !lower.bytes().all(|b| b.is_ascii_lowercase()) {
        return false;
    }
    let max_tail = (n - 4).min(5);
    for tail_len in 1..=max_tail {
        let split = n - tail_len;
        if chime_phonetics::is_proper_syllable_prefix(&lower[split..])
            && chime_phonetics::can_segment_exact(&lower[..split])
        {
            return true;
        }
    }
    false
}
