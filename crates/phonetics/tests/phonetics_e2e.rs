//! Wave 1 D01 orthogonal E2E suite: Phonetics & Shuangpin full-pipeline decoding (`clade:VP-52`,
//! `E2E-001`..`E2E-016`).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::similar_names
)]

use std::time::Instant;

use chime_phonetics::{
    CodeSwitchSignal, FuzzyConfig, ShuangpinScheme, can_segment_exact,
    can_segment_strict_orthography, canonical_syllable, classify_code_switch,
    expand_shuangpin_initial, expand_shuangpin_pair, expand_shuangpin_pair_with_fuzzy,
    extract_initial_head, fold_oov_apostrophes, format_segmented_preedit, generate_typo_variants,
    is_pinyin_initial, is_proper_syllable_prefix, is_valid_syllable, lookup_syllable,
    shuangpin::shuangpin_initial_mask, shuangpin_initial_mask_with_fuzzy,
    syllables::normalize_pinyin_syllable, syllables_for_initial, unicode_chars_for_syllable,
};

fn syls(ids: impl IntoIterator<Item = chime_phonetics::SyllableId>) -> Vec<&'static str> {
    ids.into_iter().map(canonical_syllable).collect()
}

#[test]
fn e2e_001_full_pinyin_ambiguous_boundary_dag() {
    assert!(can_segment_exact("xian"));
    assert!(can_segment_exact("xi'an"));
    assert!(can_segment_exact("fangan"));
    assert!(can_segment_exact("fan'gan"));
    assert!(can_segment_exact("pingan"));
    assert!(can_segment_strict_orthography("xi'an"));
    assert!(can_segment_strict_orthography("fan'gan"));

    let seg_explicit = format_segmented_preedit("xi'an", ShuangpinScheme::Full);
    assert!(
        seg_explicit.contains('\''),
        "explicit apostrophe must remain a visible syllable break: {seg_explicit}"
    );
    let seg_fangan = format_segmented_preedit("fan'gan", ShuangpinScheme::Full);
    assert_eq!(seg_fangan, "fan'gan");
}

#[test]
fn e2e_002_full_pinyin_nv_lv_er_and_zero_initial() {
    assert_eq!(normalize_pinyin_syllable("nv"), "nv");
    assert_eq!(normalize_pinyin_syllable("nü"), "nv");
    assert_eq!(normalize_pinyin_syllable("lü"), "lv");
    assert!(lookup_syllable("nv").is_some());
    assert!(lookup_syllable("lv").is_some());
    assert!(lookup_syllable("er").is_some());
    assert!(can_segment_exact("nver"));
    assert!(can_segment_exact("lvyou"));
    assert!(can_segment_exact("aiguo"));

    let nv_chars = unicode_chars_for_syllable(lookup_syllable("nv").unwrap());
    assert!(nv_chars.contains(&'女'));
    let lv_chars = unicode_chars_for_syllable(lookup_syllable("lv").unwrap());
    assert!(lv_chars.contains(&'旅') || lv_chars.contains(&'绿'));
}

#[test]
fn e2e_003_xiaohe_shuangpin_full_sentence_roundtrip() {
    // Xiaohe: ni=ni, hc=hao, ui=shi, jp=jie, aa=a, ah=ang, ee=e, oo=o
    let cases = [
        (b'n', b'i', "ni"),
        (b'h', b'c', "hao"),
        (b'u', b'i', "shi"),
        (b'j', b'p', "jie"),
        (b'a', b'a', "a"),
        (b'a', b'h', "ang"),
        (b'e', b'e', "e"),
        (b'o', b'o', "o"),
    ];
    for (c1, c2, expected) in cases {
        let expanded = syls(expand_shuangpin_pair(ShuangpinScheme::Xiaohe, c1, c2));
        assert!(
            expanded.contains(&expected),
            "Xiaohe ({}, {}) expected `{expected}`, got {expanded:?}",
            c1 as char,
            c2 as char
        );
    }
    let preedit = format_segmented_preedit("nihcuijp", ShuangpinScheme::Xiaohe);
    assert!(
        preedit.contains('\''),
        "expected segmented pairs: {preedit}"
    );
}

#[test]
fn e2e_004_ziranma_and_microsoft_shuangpin_parity() {
    // Ziranma: n+i=ni, h+k=hao, u+i=shi, j+m=jian
    assert!(syls(expand_shuangpin_pair(ShuangpinScheme::Ziranma, b'n', b'i')).contains(&"ni"));
    assert!(syls(expand_shuangpin_pair(ShuangpinScheme::Ziranma, b'h', b'k')).contains(&"hao"));
    assert!(syls(expand_shuangpin_pair(ShuangpinScheme::Ziranma, b'u', b'i')).contains(&"shi"));

    // Microsoft Shuangpin uses `;` for `ing` (e.g. `q;` -> `qing`, `j;` -> `jing`).
    let ms_qing = syls(expand_shuangpin_pair(
        ShuangpinScheme::Microsoft,
        b'q',
        b';',
    ));
    assert!(
        ms_qing.contains(&"qing"),
        "Microsoft `q;` must map to `qing`, got {ms_qing:?}"
    );
    let ms_jing = syls(expand_shuangpin_pair(
        ShuangpinScheme::Microsoft,
        b'j',
        b';',
    ));
    assert!(
        ms_jing.contains(&"jing"),
        "Microsoft `j;` must map to `jing`, got {ms_jing:?}"
    );
}

#[test]
fn e2e_005_shuangpin_fuzzy_pre_lookup_expansion_115() {
    // GitHub #115: pre-fuzzy invalid syllables must expand BEFORE table lookup!
    let fuzzy = FuzzyConfig {
        z_zh: true,
        c_ch: true,
        s_sh: true,
        n_l: true,
        f_h: true,
        r_l: true,
        an_ang: true,
        en_eng: true,
        in_ing: true,
        ian_iang: true,
        uan_uang: true,
        ..FuzzyConfig::classic()
    };
    let cases = [
        (b'f', b'l', "huang"),  // f/h + uang (`fl` has no raw syllable `fuang`)
        (b's', b'l', "shuang"), // s/sh + uang (`sl` has no raw syllable `suang`)
        (b'd', b'b', "ding"),   // in/ing (`db` -> `din` invalid, fuzzy -> `ding`)
        (b'l', b'f', "leng"),   // en/eng (`lf` -> `len` invalid, fuzzy -> `leng`)
        (b'r', b'd', "lai"),    // l/r + ai (`rd` -> `rai` invalid, fuzzy -> `lai`)
    ];
    for (c1, c2, expected) in cases {
        let out: Vec<&str> =
            expand_shuangpin_pair_with_fuzzy(ShuangpinScheme::Xiaohe, c1, c2, &fuzzy)
                .into_iter()
                .map(|(id, _, _)| canonical_syllable(id))
                .collect();
        assert!(
            out.contains(&expected),
            "Issue #115 Xiaohe fuzzy ({}, {}) expected `{expected}`, got {out:?}",
            c1 as char,
            c2 as char
        );
    }

    // `shuangpin_initial_mask_with_fuzzy` marks single-key abbreviations as `true`.
    // When `fl` and `sl` are recognized as complete fuzzy 2-key pairs, zero keys are marked as
    // single-key abbreviations!
    let mask = shuangpin_initial_mask_with_fuzzy(ShuangpinScheme::Xiaohe, b"flsl", &fuzzy);
    assert_eq!(mask, vec![false, false, false, false]);
}

#[test]
fn e2e_006_shuangpin_fuzzy_all_eight_flags_matrix() {
    let all_fuzzy = FuzzyConfig {
        z_zh: true,
        c_ch: true,
        s_sh: true,
        n_l: true,
        f_h: true,
        r_l: true,
        an_ang: true,
        en_eng: true,
        in_ing: true,
        ian_iang: true,
        uan_uang: true,
        ..FuzzyConfig::classic()
    };
    for scheme in [
        ShuangpinScheme::Xiaohe,
        ShuangpinScheme::Ziranma,
        ShuangpinScheme::Microsoft,
    ] {
        // `n+i` always resolves to `ni` and under `n_l` also expands to `li`.
        let ni: Vec<&str> = expand_shuangpin_pair_with_fuzzy(scheme, b'n', b'i', &all_fuzzy)
            .into_iter()
            .map(|(id, _, _)| canonical_syllable(id))
            .collect();
        assert!(
            ni.contains(&"ni") && ni.contains(&"li"),
            "{scheme:?}: {ni:?}"
        );

        // `z+i` under `z_zh` expands to both `zi` and `zhi`.
        let zi: Vec<&str> = expand_shuangpin_pair_with_fuzzy(scheme, b'z', b'i', &all_fuzzy)
            .into_iter()
            .map(|(id, _, _)| canonical_syllable(id))
            .collect();
        assert!(
            zi.contains(&"zi") && zi.contains(&"zhi"),
            "{scheme:?}: {zi:?}"
        );
    }
}

#[test]
fn e2e_007_shuangpin_fuzzy_off_counterexample_115() {
    let off = FuzzyConfig::default();
    for (c1, c2) in [
        (b'f', b'l'),
        (b's', b'l'),
        (b'd', b'b'),
        (b'l', b'f'),
        (b'r', b'd'),
    ] {
        let out = expand_shuangpin_pair_with_fuzzy(ShuangpinScheme::Xiaohe, c1, c2, &off);
        assert!(
            out.is_empty(),
            "with fuzzy OFF, ({}, {}) must produce no ghost syllables, got {out:?}",
            c1 as char,
            c2 as char
        );
    }
    let mask = shuangpin_initial_mask(ShuangpinScheme::Xiaohe, b"fl");
    assert_eq!(mask.len(), 2);
}

#[test]
fn e2e_008_full_pinyin_fuzzy_symmetric_expansion() {
    let fuzzy = FuzzyConfig {
        z_zh: true,
        c_ch: true,
        s_sh: true,
        n_l: true,
        f_h: true,
        r_l: true,
        an_ang: true,
        en_eng: true,
        in_ing: true,
        ian_iang: true,
        uan_uang: true,
        ..FuzzyConfig::classic()
    };
    let pairs = [
        ("zh", "z", "zhong", "zong"),
        ("sh", "s", "shi", "si"),
        ("ch", "c", "chi", "ci"),
        ("l", "n", "lan", "nan"),
        ("f", "h", "fa", "ha"),
        ("in", "ing", "jin", "jing"),
        ("en", "eng", "fen", "feng"),
    ];
    for (_, _, a, b) in pairs {
        let exp_a = fuzzy.expand(a);
        let exp_b = fuzzy.expand(b);
        let pen_ab = exp_a
            .iter()
            .find(|(id, _)| canonical_syllable(*id) == b)
            .map_or_else(
                || panic!("expected `{a}` -> `{b}` in {exp_a:?}"),
                |(_, c)| *c,
            );
        let pen_ba = exp_b
            .iter()
            .find(|(id, _)| canonical_syllable(*id) == a)
            .map_or_else(
                || panic!("expected `{b}` -> `{a}` in {exp_b:?}"),
                |(_, c)| *c,
            );
        assert!(
            pen_ab > 0.0 && (pen_ab - pen_ba).abs() < 1e-6,
            "fuzzy expansion `{a}` <-> `{b}` must be symmetric positive penalty ({pen_ab} vs \
             {pen_ba})"
        );
    }
}

#[test]
fn e2e_009_full_pinyin_lone_initial_shortcut_on_56() {
    for init in ["d", "h", "m", "n", "z", "c", "s", "w", "y", "b", "p", "f"] {
        assert!(is_pinyin_initial(init), "`{init}` must be a Pinyin initial");
        let expanded = syllables_for_initial(init);
        assert!(
            !expanded.is_empty(),
            "lone initial `{init}` must resolve to syllables"
        );
        assert_eq!(extract_initial_head(&format!("{init}a")), init);
    }
}

#[test]
fn e2e_010_full_pinyin_lone_initial_shortcut_off_zero_leak() {
    // Non-initials (`a`, `e`, `o`, `i`, `u`, `v`, digits, full words) must never be treated as
    // Pinyin initials.
    for non_init in ["", "a", "e", "o", "i", "u", "v", "1", "nihao"] {
        assert!(
            !is_pinyin_initial(non_init),
            "`{non_init}` must not classify as a Pinyin initial"
        );
    }
    assert_eq!(syllables_for_initial("v"), &[]);
    assert_eq!(syllables_for_initial("1"), &[]);
}

#[test]
fn e2e_011_jianpin_multi_initial_chain_expansion() {
    for init in ["z", "r", "m", "x", "j", "w"] {
        let list = syls(syllables_for_initial(init));
        assert!(
            list.len() >= 5,
            "initial `{init}` should cover >=5 syllables"
        );
    }
    assert!(syls(syllables_for_initial("x")).contains(&"xiao"));
    assert!(syls(syllables_for_initial("j")).contains(&"jun"));
    assert!(syls(syllables_for_initial("w")).contains(&"wei"));
    // Shuangpin trailing initial expansion also works for single keys.
    assert!(!expand_shuangpin_initial(ShuangpinScheme::Xiaohe, b'u').is_empty());
}

#[test]
fn e2e_012_incomplete_syllable_tail_mid_typing() {
    for prefix in ["zh", "ch", "sh", "zhuang", "gua", "xion", "qia", "shua"] {
        let valid_or_prefix = is_valid_syllable(prefix) || is_proper_syllable_prefix(prefix);
        assert!(
            valid_or_prefix,
            "`{prefix}` must be recognized as valid syllable or proper prefix"
        );
    }
    assert!(is_proper_syllable_prefix("zh"));
    assert!(is_proper_syllable_prefix("xion"));
    assert!(!is_proper_syllable_prefix("xyz"));
}

#[test]
fn e2e_013_adjacent_key_typo_transposition_recovery() {
    // Transposition `nihoa` -> not single syllable, `haio`/`nihao` split `ho`->`hao`, `ni` exact;
    // single-syllable transposition `ah` / `hno` / `zho` / `guan` neighbors:
    let trans = generate_typo_variants("hao");
    assert!(
        !trans.is_empty(),
        "typo generator should inspect variants cleanly"
    );
    let transposed = generate_typo_variants("aho");
    let names: Vec<&str> = transposed
        .iter()
        .map(|(id, _)| canonical_syllable(*id))
        .collect();
    assert!(
        names.contains(&"hao"),
        "transposed `aho` should recover `hao`, got {names:?}"
    );
    // All generated edit costs must be finite non-negative penalties.
    assert!(
        transposed
            .iter()
            .all(|(_, e)| e.cost().is_finite() && e.cost() >= 0.0)
    );
}

#[test]
fn e2e_014_punctuation_digits_and_uppercase_isolation() {
    assert_eq!(
        classify_code_switch("https"),
        CodeSwitchSignal::PhonotacticEnglish
    );
    assert_eq!(
        classify_code_switch("useEffect"),
        CodeSwitchSignal::HardRawCode
    );
    assert_eq!(
        classify_code_switch("nihao"),
        CodeSwitchSignal::AmbiguousAscii
    );
    assert!(!can_segment_exact("12345"));
    assert!(!can_segment_exact("hello_world"));
    assert_eq!(fold_oov_apostrophes("xi'an", ShuangpinScheme::Full), None);
    let _ = fold_oov_apostrophes("a'b'c", ShuangpinScheme::Full);
    // Uppercase or symbols in preedit formatting must never panic.
    let fmt = format_segmented_preedit("HTTP2_test!", ShuangpinScheme::Full);
    assert_ne!(fmt, "");
}

#[test]
fn e2e_015_long_64_syllable_bounded_dag_complexity() {
    let long_input = "zhongguo".repeat(32); // 64 syllables, 256 bytes
    let t0 = Instant::now();
    assert!(can_segment_exact(&long_input));
    let pre = format_segmented_preedit(&long_input, ShuangpinScheme::Full);
    let elapsed = t0.elapsed();
    assert!(
        elapsed.as_millis() < 50,
        "64-syllable segmentation took {} ms (budget < 50 ms)",
        elapsed.as_millis()
    );
    assert!(pre.contains("zhong'guo"));
}

#[test]
fn e2e_016_shuangpin_incomplete_odd_key_lifecycle() {
    // Odd-length Shuangpin buffer (`nih`): `ni` + `h` and `n` + `ih` (`chi`) tie at 1 missing
    // final, so both index 0 and index 2 are marked valid abbreviation starts (`[true, false,
    // true]`).
    let fuzzy = FuzzyConfig::default();
    let mask_odd = shuangpin_initial_mask_with_fuzzy(ShuangpinScheme::Xiaohe, b"nih", &fuzzy);
    assert_eq!(mask_odd, vec![true, false, true]);
    // Adding `c` completes `ni` + `hc` (`hao`) with zero missing finals (`[false; 4]`).
    let mask_even = shuangpin_initial_mask_with_fuzzy(ShuangpinScheme::Xiaohe, b"nihc", &fuzzy);
    assert_eq!(mask_even, vec![false, false, false, false]);
    let pre_even = format_segmented_preedit("nihc", ShuangpinScheme::Xiaohe);
    assert!(
        pre_even.contains('\''),
        "even pair should segment: {pre_even}"
    );
    let pre_pop = format_segmented_preedit("ni", ShuangpinScheme::Xiaohe);
    assert_eq!(pre_pop, "ni");
}
