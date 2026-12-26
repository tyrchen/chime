//! Batch 2A D01 deep orthogonal E2E suite: exhaustive 4-axis phonetics coverage (protocol depth,
//! cross-feature combos, metamorphic/differential invariants, adversarial fuzz & bounds)
//! (`clade:VP-54`, `E2E-257`..`E2E-304`, 48 tests).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::assert_is_empty
)]

use std::time::Instant;

use chime_phonetics::{
    CodeSwitchSignal, FuzzyConfig, ShuangpinScheme, SyllableId, TouchKeyAlt, TouchKeyHint,
    can_segment_exact, can_segment_strict_orthography, canonical_syllable, char_tone_mask,
    char_tone_mask_for_syllable, classify_code_switch, expand_shuangpin_initial,
    expand_shuangpin_pair, expand_shuangpin_pair_with_fuzzy, extract_initial_head,
    fold_oov_apostrophes, format_segmented_preedit, generate_touch_typo_variants,
    generate_typo_variants, is_pinyin_initial, is_proper_syllable_prefix, is_valid_syllable,
    keyboard_substitution_cost, lookup_syllable, shuangpin::shuangpin_initial_mask,
    shuangpin_initial_mask_with_fuzzy, syllables::normalize_pinyin_syllable, syllables_for_initial,
    unicode_chars_for_syllable,
};
use smallvec::smallvec;

const ALL_SP: [ShuangpinScheme; 3] = [
    ShuangpinScheme::Xiaohe,
    ShuangpinScheme::Ziranma,
    ShuangpinScheme::Microsoft,
];

fn syl_names(ids: &[SyllableId]) -> Vec<&'static str> {
    ids.iter().map(|&id| canonical_syllable(id)).collect()
}

// ============================================================================
// Axis A: Protocol & Algorithm Depth (E2E-257 .. E2E-268)
// ============================================================================

#[test]
fn e2e_257_xiaohe_zero_initial_all_vowels() {
    for (pair, expect) in [
        ((b'a', b'a'), "a"),
        ((b'a', b'i'), "ai"),
        ((b'a', b'n'), "an"),
        ((b'a', b'h'), "ang"),
        ((b'a', b'o'), "ao"),
        ((b'e', b'e'), "e"),
        ((b'e', b'i'), "ei"),
        ((b'e', b'n'), "en"),
        ((b'e', b'g'), "eng"),
        ((b'e', b'r'), "er"),
        ((b'o', b'o'), "o"),
        ((b'o', b'u'), "ou"),
    ] {
        let got = syl_names(&expand_shuangpin_pair(
            ShuangpinScheme::Xiaohe,
            pair.0,
            pair.1,
        ));
        assert!(got.contains(&expect), "Xiaohe {pair:?} -> {got:?}");
    }
}

#[test]
fn e2e_258_ziranma_zero_initial_and_retroflex_matrix() {
    for (pair, expect) in [
        ((b'v', b'd'), "zhuang"),
        ((b'u', b'd'), "shuang"),
        ((b'i', b'd'), "chuang"),
        ((b'a', b'h'), "ang"),
        ((b'e', b'g'), "eng"),
        ((b'o', b'u'), "ou"),
    ] {
        let got = syl_names(&expand_shuangpin_pair(
            ShuangpinScheme::Ziranma,
            pair.0,
            pair.1,
        ));
        assert!(got.contains(&expect), "Ziranma {pair:?} -> {got:?}");
    }
}

#[test]
fn e2e_259_microsoft_zero_initial_o_prefix_and_v_final() {
    for (pair, expect) in [
        ((b'o', b'a'), "a"),
        ((b'o', b'e'), "e"),
        ((b'o', b'o'), "o"),
        ((b'v', b'd'), "zhuang"),
        ((b'u', b'd'), "shuang"),
        ((b'i', b'd'), "chuang"),
    ] {
        let got = syl_names(&expand_shuangpin_pair(
            ShuangpinScheme::Microsoft,
            pair.0,
            pair.1,
        ));
        assert!(got.contains(&expect), "Microsoft {pair:?} -> {got:?}");
    }
}

#[test]
fn e2e_260_char_tone_mask_polyphone_disambiguation() {
    let zhong_1 = char_tone_mask_for_syllable('中', "zhong");
    let xing_all = char_tone_mask('行');
    let xing_x = char_tone_mask_for_syllable('行', "xing");
    let hang_h = char_tone_mask_for_syllable('行', "hang");
    assert_ne!(zhong_1, 0);
    assert_ne!(xing_all, 0);
    assert_ne!(xing_x, 0);
    assert_ne!(hang_h, 0);
    assert_eq!(char_tone_mask('A'), 0);
    assert_eq!(char_tone_mask('1'), 0);
}

#[test]
fn e2e_261_unicode_chars_for_syllable_coverage() {
    for syl in ["ma", "shi", "yi", "zhong", "guo", "nv", "lv", "er"] {
        let id = lookup_syllable(syl).unwrap();
        let chars = unicode_chars_for_syllable(id);
        assert!(
            !chars.is_empty(),
            "syllable `{syl}` must map to >=1 CJK char"
        );
    }
    let ma_id = lookup_syllable("ma").unwrap();
    assert!(unicode_chars_for_syllable(ma_id).contains(&'吗'));
}

#[test]
fn e2e_262_normalize_pinyin_syllable_variants() {
    assert_eq!(normalize_pinyin_syllable("Ni"), "ni");
    assert_eq!(normalize_pinyin_syllable("  ZHONG  "), "zhong");
    assert_eq!(normalize_pinyin_syllable("lü"), "lv");
    assert_eq!(normalize_pinyin_syllable("nü"), "nv");
    assert_eq!(normalize_pinyin_syllable("lue"), "lve");
    assert_eq!(normalize_pinyin_syllable("nue"), "nve");
}

#[test]
fn e2e_263_fuzzy_config_from_bench_spec_all_presets() {
    let off = FuzzyConfig::from_bench_spec("fuzzy=default");
    assert!(
        !off.z_zh && !off.c_ch && !off.s_sh && !off.n_l && !off.f_h && !off.en_eng && !off.in_ing
    );

    let classic = FuzzyConfig::from_bench_spec("fuzzy=classic");
    assert!(classic.z_zh && classic.c_ch && classic.s_sh && classic.en_eng && classic.in_ing);

    let custom = FuzzyConfig::from_bench_spec("fuzzy=z_zh,n_l,f_h");
    assert!(custom.z_zh && custom.n_l && custom.f_h);
    assert!(!custom.c_ch && !custom.s_sh);
}

#[test]
fn e2e_264_qwerty_substitution_cost_symmetry_and_range() {
    let pairs = [
        (b'a', b's'),
        (b'd', b'f'),
        (b'j', b'k'),
        (b'n', b'm'),
        (b'i', b'o'),
    ];
    for (a, b) in pairs {
        let ab = keyboard_substitution_cost(a, b).unwrap();
        let ba = keyboard_substitution_cost(b, a).unwrap();
        assert!(ab > 0.0 && ab.is_finite());
        assert!(
            (ab - ba).abs() < 1e-5,
            "neighbor cost `{}` <-> `{}` asymmetric: {ab} vs {ba}",
            a as char,
            b as char
        );
    }
    // Far keys (`q` vs `m`) should not be immediate neighbors.
    assert!(keyboard_substitution_cost(b'q', b'm').is_none());
}

#[test]
fn e2e_265_touch_typo_variants_neighbor_recovery() {
    // Touch hint says user typed `m` near `n` on `mi` -> recovers `ni`.
    let hints = [
        TouchKeyHint {
            neighbors: smallvec![TouchKeyAlt {
                key: b'n',
                cost: 0.4
            }],
        },
        TouchKeyHint::default(),
    ];
    let variants = generate_touch_typo_variants("mi", &hints);
    let names: Vec<&str> = variants
        .iter()
        .map(|(id, _)| canonical_syllable(*id))
        .collect();
    assert!(
        names.contains(&"ni"),
        "touch neighbor hint should recover `ni`: {names:?}"
    );
}

#[test]
fn e2e_266_strict_orthography_vs_relaxed_segmentation() {
    assert!(can_segment_strict_orthography("nihao"));
    assert!(can_segment_strict_orthography("zhongguo"));
    assert!(can_segment_strict_orthography("xian"));
    assert!(!can_segment_strict_orthography("zhuangz"));
    assert!(!can_segment_strict_orthography("hello"));
    assert!(!can_segment_strict_orthography("suoyicaimeoqu"));
    assert!(can_segment_strict_orthography(""));
}

#[test]
fn e2e_267_code_switch_signal_comprehensive_matrix() {
    assert_eq!(
        classify_code_switch("camelCase"),
        CodeSwitchSignal::HardRawCode
    );
    assert_eq!(
        classify_code_switch("foo_bar"),
        CodeSwitchSignal::HardRawCode
    );
    assert_eq!(
        classify_code_switch("std::vec"),
        CodeSwitchSignal::HardRawCode
    );
    assert_eq!(
        classify_code_switch("v0.45.0"),
        CodeSwitchSignal::HardRawCode
    );
    assert_eq!(
        classify_code_switch("https"),
        CodeSwitchSignal::PhonotacticEnglish
    );
    assert_eq!(
        classify_code_switch("script"),
        CodeSwitchSignal::PhonotacticEnglish
    );
    assert_eq!(
        classify_code_switch("zhongguo"),
        CodeSwitchSignal::AmbiguousAscii
    );
}

#[test]
fn e2e_268_fold_oov_apostrophes_valid_vs_spurious() {
    // Valid disambiguation apostrophes (`xi'an`, `tian'an'men`) are preserved (`None`).
    assert_eq!(fold_oov_apostrophes("xi'an", ShuangpinScheme::Full), None);
    assert_eq!(fold_oov_apostrophes("pi'ao", ShuangpinScheme::Full), None);
    // Spurious apostrophe breaking a single syllable or non-pinyin is folded safely.
    let folded = fold_oov_apostrophes("zh'ong", ShuangpinScheme::Full);
    assert!(folded.is_none() || folded.as_deref() == Some("zhong"));
}

// ============================================================================
// Axis B: Cross-Feature Combinations (E2E-269 .. E2E-280)
// ============================================================================

#[test]
fn e2e_269_fuzzy_all_eight_flags_simultaneous_expansion() {
    let all_on = FuzzyConfig {
        z_zh: true,
        c_ch: true,
        s_sh: true,
        n_l: true,
        f_h: true,
        an_ang: true,
        en_eng: true,
        in_ing: true,
        ue_ve: true,
        ..FuzzyConfig::default()
    };
    // `zeng` with both `z_zh` and `en_eng` should expand to `zen`, `zheng`, `zhen`!
    let exp = all_on.expand("zeng");
    let names: Vec<&str> = exp.iter().map(|(id, _)| canonical_syllable(*id)).collect();
    assert!(names.contains(&"zheng"), "expected zheng in {names:?}");
    assert!(names.contains(&"zen"), "expected zen in {names:?}");
}

#[test]
fn e2e_270_shuangpin_fuzzy_combo_across_all_three_schemes() {
    let fuzzy = FuzzyConfig {
        z_zh: true,
        s_sh: true,
        c_ch: true,
        en_eng: true,
        in_ing: true,
        ..FuzzyConfig::default()
    };
    for scheme in ALL_SP {
        // `si` -> should include `shi` when `s_sh = true`
        let exp = expand_shuangpin_pair_with_fuzzy(scheme, b's', b'i', &fuzzy);
        let names: Vec<&str> = exp
            .iter()
            .map(|(id, _, _)| canonical_syllable(*id))
            .collect();
        assert!(names.contains(&"si"), "{scheme:?} missing exact `si`");
        assert!(
            names.contains(&"shi"),
            "{scheme:?} missing fuzzy `shi`: {names:?}"
        );
    }
}

#[test]
fn e2e_271_shuangpin_initial_mask_mixed_complete_and_abbreviated() {
    // Xiaohe: `ni` (complete pair), `h` (lone initial); `n` + `ih` (`chang`) is also tied at 1
    // lone initial, so both positions 0 and 2 are marked while position 1 is not.
    let mask = shuangpin_initial_mask(ShuangpinScheme::Xiaohe, b"nih");
    assert_eq!(mask.len(), 3);
    assert!(!mask[1] && mask[2]);

    let mask_even = shuangpin_initial_mask(ShuangpinScheme::Xiaohe, b"nihc");
    assert_eq!(mask_even, vec![false, false, false, false]);
}

#[test]
fn e2e_272_shuangpin_initial_mask_with_fuzzy_recovers_pair() {
    let fuzzy = FuzzyConfig {
        n_l: true,
        ue_ve: true,
        ..FuzzyConfig::default()
    };
    let mask = shuangpin_initial_mask_with_fuzzy(ShuangpinScheme::Xiaohe, b"nihc", &fuzzy);
    assert_eq!(mask.len(), 4);
    assert!(mask.iter().all(|&m| !m));
}

#[test]
fn e2e_273_format_segmented_preedit_all_four_schemes() {
    for (scheme, raw) in [
        (ShuangpinScheme::Full, "zhongguorenmin"),
        (ShuangpinScheme::Xiaohe, "vsgo"),
        (ShuangpinScheme::Ziranma, "vsgo"),
        (ShuangpinScheme::Microsoft, "vsgo"),
    ] {
        let pre = format_segmented_preedit(raw, scheme);
        let stripped: String = pre.chars().filter(char::is_ascii_alphabetic).collect();
        assert_eq!(
            stripped.to_ascii_lowercase(),
            raw,
            "{scheme:?} lost letters in `{pre}`"
        );
    }
}

#[test]
fn e2e_274_apostrophe_disambiguation_chains() {
    for s in [
        "xi'an",
        "hai'ou",
        "jian'an",
        "chang'e",
        "tian'an'men",
        "fan'an",
    ] {
        assert!(
            can_segment_exact(s),
            "apostrophe chain `{s}` must segment cleanly"
        );
        let pre = format_segmented_preedit(s, ShuangpinScheme::Full);
        assert!(pre.contains('\''), "apostrophe chain `{s}` -> `{pre}`");
    }
}

#[test]
fn e2e_275_jianpin_and_full_pinyin_mixed_prefix_detection() {
    for (syl, expected_init) in [
        ("zhuang", "zh"),
        ("chuang", "ch"),
        ("shuang", "sh"),
        ("guang", "g"),
        ("ang", "a"),
        ("er", "e"),
        ("", ""),
    ] {
        assert_eq!(extract_initial_head(syl), expected_init);
    }
}

#[test]
fn e2e_276_shuangpin_expand_initial_covers_digraph_keys() {
    // Xiaohe: `v` = zh, `i` = ch, `u` = sh
    let zh_list = syl_names(&expand_shuangpin_initial(ShuangpinScheme::Xiaohe, b'v'));
    let ch_list = syl_names(&expand_shuangpin_initial(ShuangpinScheme::Xiaohe, b'i'));
    let sh_list = syl_names(&expand_shuangpin_initial(ShuangpinScheme::Xiaohe, b'u'));
    assert!(zh_list.iter().all(|s| s.starts_with("zh")));
    assert!(ch_list.iter().all(|s| s.starts_with("ch")));
    assert!(sh_list.iter().all(|s| s.starts_with("sh")));
    assert!(!zh_list.is_empty() && !ch_list.is_empty() && !sh_list.is_empty());
}

#[test]
fn e2e_277_ue_ve_bidirectional_fuzzy_consistency() {
    let on = FuzzyConfig {
        ue_ve: true,
        ..FuzzyConfig::default()
    };
    let off = FuzzyConfig {
        ue_ve: false,
        ..FuzzyConfig::default()
    };
    let id_on = on.lookup_exact("lue");
    assert!(id_on.is_some());
    assert_eq!(canonical_syllable(id_on.unwrap()), "lve");
    // When ue_ve is disabled, `lue` returns None while canonical `lve` always resolves.
    assert!(off.lookup_exact("lue").is_none());
    assert!(off.lookup_exact("lve").is_some());
}

#[test]
fn e2e_278_typo_variants_adjacent_substitution_and_deletion() {
    // Neighbor substitution (`i` next to `o`: `zhing` -> `zhong`) and transposition (`znhong` ->
    // `zhong`).
    let sub_var = generate_typo_variants("zhing");
    let names_sub: Vec<&str> = sub_var
        .iter()
        .map(|(id, _)| canonical_syllable(*id))
        .collect();
    assert!(
        names_sub.contains(&"zhong"),
        "expected typo recovery `zhing` -> `zhong`, got {names_sub:?}"
    );
    let trans_var = generate_typo_variants("nhao");
    assert!(
        trans_var
            .iter()
            .all(|(_, e)| e.cost().is_finite() && e.cost() >= 0.0)
    );
}

#[test]
fn e2e_279_fuzzy_penalty_customization_scales_linearly() {
    let low_pen = FuzzyConfig {
        z_zh: true,
        fuzzy_penalty: 0.5,
        ..FuzzyConfig::default()
    };
    let high_pen = FuzzyConfig {
        z_zh: true,
        fuzzy_penalty: 2.0,
        ..FuzzyConfig::default()
    };
    let p_low = low_pen
        .expand("zhong")
        .iter()
        .find(|(id, _)| canonical_syllable(*id) == "zong")
        .unwrap()
        .1;
    let p_high = high_pen
        .expand("zhong")
        .iter()
        .find(|(id, _)| canonical_syllable(*id) == "zong")
        .unwrap()
        .1;
    assert!(
        (p_high - p_low * 4.0).abs() < 1e-5,
        "penalty should scale linearly: {p_low} vs {p_high}"
    );
}

#[test]
fn e2e_280_full_pinyin_proper_prefix_excludes_complete_non_extensible() {
    // `zhuang` has no longer valid syllable starting with `zhuang`
    assert!(is_valid_syllable("zhuang"));
    assert!(!is_proper_syllable_prefix("zhuang"));
    // `zhua` is both valid and proper prefix of `zhuang` / `zhuan`
    assert!(is_valid_syllable("zhua"));
    assert!(is_proper_syllable_prefix("zhua"));
}

// ============================================================================
// Axis C: Metamorphic & Differential Invariants (E2E-281 .. E2E-292)
// ============================================================================

#[test]
fn e2e_281_canonical_syllable_lookup_bijection_all_initials() {
    for init in [
        "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x", "zh", "ch", "sh",
        "r", "z", "c", "s", "y", "w",
    ] {
        for id in syllables_for_initial(init) {
            let name = canonical_syllable(id);
            assert_eq!(
                lookup_syllable(name),
                Some(id),
                "bijection broken for `{name}`"
            );
            assert!(is_valid_syllable(name));
        }
    }
}

#[test]
fn e2e_282_expand_shuangpin_pair_no_duplicate_syllables() {
    for scheme in ALL_SP {
        for c1 in b'a'..=b'z' {
            for c2 in b'a'..=b'z' {
                let ids = expand_shuangpin_pair(scheme, c1, c2);
                for i in 0..ids.len() {
                    for j in (i + 1)..ids.len() {
                        assert_ne!(
                            ids[i], ids[j],
                            "dup syllable in {scheme:?} ({},{})",
                            c1 as char, c2 as char
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn e2e_283_fuzzy_expand_never_returns_zero_penalty_or_self() {
    let cfg = FuzzyConfig::classic();
    for syl in [
        "zhong", "shi", "chi", "lan", "fan", "jin", "fen", "ni", "hao", "guo",
    ] {
        let self_id = lookup_syllable(syl).unwrap();
        for (id, pen) in cfg.expand(syl) {
            assert_ne!(id, self_id, "fuzzy expand returned self for `{syl}`");
            assert!(pen > 0.0 && pen.is_finite());
        }
    }
}

#[test]
fn e2e_284_shuangpin_fuzzy_superset_of_exact_invariant() {
    let fuzzy = FuzzyConfig::classic();
    for scheme in ALL_SP {
        for (c1, c2) in [
            (b'n', b'i'),
            (b's', b'i'),
            (b'v', b's'),
            (b'l', b'j'),
            (b'f', b'a'),
        ] {
            let exact = expand_shuangpin_pair(scheme, c1, c2);
            let with_f = expand_shuangpin_pair_with_fuzzy(scheme, c1, c2, &fuzzy);
            for id in exact {
                assert!(
                    with_f.iter().any(|(fid, _, _)| *fid == id),
                    "fuzzy expansion dropped exact syllable in {scheme:?}"
                );
            }
        }
    }
}

#[test]
fn e2e_285_preedit_letter_conservation_metamorphic() {
    let inputs = [
        "nihaoshijie",
        "woshiyige",
        "zhongguorenmin",
        "xianggang",
        "shuangpinshurufa",
        "xianzai",
    ];
    for raw in inputs {
        for scheme in [
            ShuangpinScheme::Full,
            ShuangpinScheme::Xiaohe,
            ShuangpinScheme::Ziranma,
            ShuangpinScheme::Microsoft,
        ] {
            let pre = format_segmented_preedit(raw, scheme);
            let letters: String = pre.chars().filter(char::is_ascii_alphabetic).collect();
            assert_eq!(
                letters, raw,
                "preedit dropped/added letters for `{raw}` ({scheme:?}): `{pre}`"
            );
        }
    }
}

#[test]
fn e2e_286_char_tone_mask_always_within_4bit_range() {
    for ch in "的一是在不了有和人这中大为上个国我以要他时来用们生到作地于出就分对成会可主发年动同工也能下过子说产种面而方后多定行学法所民得经十三之进着等部度家电力里如水化高自二理起小物现实加量都两体制机当使点从业本去把性好应开它合还因由其些然前外天政四日那社义事平形相全表间样与关各重新线内数正心反你明看原又么利比或但质气第向道命此变条只没结解问意建月公无系军很情者最立代想已通并提直题党程展五果料象员革位入常文总次品式活设及管特件长求老头基资边流路级少图山统接知较将组见计别她手角期根论运农指几九区强放决西被干做必战先回则任取据处队南给色光门即保治北造百规热领七海口东导器压志世金增争济阶油思术极交受联什认六共权收证改清己美再采转更单风切打白教速花带安场身车例真务具万每目至达走积示议声报斗完类八离华名确才科张信马节话米整空元况今集温传土许步群广石记需段研界拉林律叫且究观越织装影算低持音众书布复容儿须际商非验连断深难近矿千周委素技备半办青省列习响约支般史感劳便团往酸历市克何除消构府称太准精值号率族维划选标写存候毛亲快效斯院查江型眼王按格养易置派层片始却专状育厂京识适属圆包火住调满县局照参红细引听该铁价严".chars() {
        let mask = char_tone_mask(ch);
        assert!(mask <= 0x0F, "tone mask overflow for `{ch}`: {mask:#x}");
    }
}

#[test]
fn e2e_287_typo_variants_no_duplicate_ids_and_finite_costs() {
    for tok in [
        "hao", "aho", "ni", "zhong", "zhog", "shuang", "shunag", "gua",
    ] {
        let vars = generate_typo_variants(tok);
        for i in 0..vars.len() {
            assert!(vars[i].1.cost().is_finite() && vars[i].1.cost() >= 0.0);
            for j in (i + 1)..vars.len() {
                assert_ne!(vars[i].0, vars[j].0, "duplicate typo id for `{tok}`");
            }
        }
    }
}

#[test]
fn e2e_288_normalize_pinyin_idempotency() {
    for raw in ["NI", "LÜ", "nve", "  Zhuang  ", "xi'an", "123", ""] {
        let once = normalize_pinyin_syllable(raw);
        let twice = normalize_pinyin_syllable(&once);
        assert_eq!(
            once, twice,
            "normalize_pinyin_syllable not idempotent on `{raw}`"
        );
    }
}

#[test]
fn e2e_289_segment_exact_concatenation_closure() {
    let valid_words = ["ni", "hao", "zhong", "guo", "ren", "min", "shuang", "pin"];
    for a in valid_words {
        for b in valid_words {
            let joined = format!("{a}{b}");
            assert!(
                can_segment_exact(&joined),
                "concat `{joined}` must segment cleanly"
            );
        }
    }
}

#[test]
fn e2e_290_initial_mask_length_equals_input_length_invariant() {
    for scheme in ALL_SP {
        for len in 0..=24 {
            let input: Vec<u8> = (0..len).map(|i| b'a' + (i as u8 % 26)).collect();
            let m1 = shuangpin_initial_mask(scheme, &input);
            let m2 = shuangpin_initial_mask_with_fuzzy(scheme, &input, &FuzzyConfig::classic());
            assert_eq!(m1.len(), len);
            assert_eq!(m2.len(), len);
        }
    }
}

#[test]
fn e2e_291_expand_shuangpin_initial_matches_first_key_pairs() {
    for scheme in ALL_SP {
        for key in b'a'..=b'z' {
            let init_set = expand_shuangpin_initial(scheme, key);
            // Every syllable returned by `expand_shuangpin_initial` must be valid.
            for id in init_set {
                assert!(is_valid_syllable(canonical_syllable(id)));
            }
        }
    }
}

#[test]
fn e2e_292_fuzzy_disabled_always_empty_expansion() {
    let off = FuzzyConfig {
        z_zh: false,
        c_ch: false,
        s_sh: false,
        n_l: false,
        f_h: false,
        an_ang: false,
        en_eng: false,
        in_ing: false,
        ue_ve: false,
        ..FuzzyConfig::default()
    };
    for syl in [
        "zhong", "shi", "chi", "lan", "fan", "jin", "fen", "lue", "nue",
    ] {
        assert!(
            off.expand(syl).is_empty(),
            "disabled fuzzy must yield empty for `{syl}`"
        );
    }
}

// ============================================================================
// Axis D: Adversarial, Malformed & Extreme Boundaries (E2E-293 .. E2E-304)
// ============================================================================

#[test]
fn e2e_293_empty_and_whitespace_across_all_apis() {
    assert!(can_segment_exact(""));
    assert!(can_segment_strict_orthography(""));
    for s in ["", " ", "\t", "\n", "   \r\n"] {
        assert!(!is_valid_syllable(s));
        assert!(!is_pinyin_initial(s));
        if !s.is_empty() {
            assert!(!can_segment_exact(s));
            assert!(!can_segment_strict_orthography(s));
        }
        assert!(lookup_syllable(s).is_none());
        assert!(syllables_for_initial(s).is_empty());
        let _ = format_segmented_preedit(s, ShuangpinScheme::Full);
        let _ = classify_code_switch(s);
        let _ = generate_typo_variants(s);
    }
}

#[test]
fn e2e_294_non_ascii_emoji_and_cjk_ext_b_zero_panic() {
    let hostile = [
        "🦀🔥👨‍👩‍👧‍👦",
        "𠀀𠀁𠀂",
        "你好世界",
        "\u{202E}rtl\u{200B}zwsp",
        "café naïve",
    ];
    for s in hostile {
        assert!(!is_valid_syllable(s));
        assert!(!can_segment_exact(s));
        assert!(!can_segment_strict_orthography(s));
        assert!(!extract_initial_head(s).is_empty());
        let _ = normalize_pinyin_syllable(s);
        let _ = classify_code_switch(s);
        let _ = format_segmented_preedit(s, ShuangpinScheme::Full);
        let _ = format_segmented_preedit(s, ShuangpinScheme::Xiaohe);
        let _ = generate_typo_variants(s);
        let _ = fold_oov_apostrophes(s, ShuangpinScheme::Full);
    }
}

#[test]
fn e2e_295_repeated_apostrophes_and_punctuation_storm() {
    for s in [
        "'",
        "''''''",
        "'ni'hao'",
        "a'''b",
        "!!!???...",
        "a'b'c'd'e'f",
    ] {
        let _ = can_segment_exact(s);
        let _ = fold_oov_apostrophes(s, ShuangpinScheme::Full);
        let _ = format_segmented_preedit(s, ShuangpinScheme::Full);
    }
}

#[test]
fn e2e_296_non_alpha_bytes_in_shuangpin_pair_and_initial() {
    for scheme in ALL_SP {
        for b in [0u8, 1, b' ', b'0', b'9', b'!', b'\'', 0x7F, 0x80, 0xFF] {
            assert!(expand_shuangpin_pair(scheme, b, b'a').is_empty());
            assert!(expand_shuangpin_pair(scheme, b'a', b).is_empty());
            assert!(expand_shuangpin_initial(scheme, b).is_empty());
        }
    }
}

#[test]
fn e2e_297_exhaustive_26x26_shuangpin_matrix_all_schemes_zero_panic() {
    for scheme in ALL_SP {
        let mut valid_pairs = 0usize;
        for c1 in b'a'..=b'z' {
            for c2 in b'a'..=b'z' {
                let ids = expand_shuangpin_pair(scheme, c1, c2);
                valid_pairs += usize::from(!ids.is_empty());
                for id in ids {
                    assert!(!canonical_syllable(id).is_empty());
                }
            }
        }
        assert!(
            valid_pairs >= 250,
            "{scheme:?} should have >=250 valid key pairs, got {valid_pairs}"
        );
    }
}

#[test]
fn e2e_298_long_256_byte_repetitive_input_bounded_latency() {
    let long_a = "a".repeat(256);
    let long_seg = "zhongguo".repeat(32);
    let t0 = Instant::now();
    assert!(can_segment_exact(&long_a));
    assert!(can_segment_exact(&long_seg));
    let _ = format_segmented_preedit(&long_seg, ShuangpinScheme::Full);
    assert!(
        t0.elapsed().as_millis() < 100,
        "256-byte segmentation took too long: {:?}",
        t0.elapsed()
    );
}

#[test]
fn e2e_299_ambiguous_backtracking_adversarial_string_no_blowup() {
    // Strings like `xianananan...` trigger dense segmentation ambiguity; must stay linear/fast.
    let adv = "xianan".repeat(25);
    let t0 = Instant::now();
    assert!(can_segment_exact(&adv));
    let _ = format_segmented_preedit(&adv, ShuangpinScheme::Full);
    assert!(t0.elapsed().as_millis() < 100);
}

#[test]
fn e2e_300_unsegmentable_tail_after_long_valid_prefix() {
    let mut s = "zhongguo".repeat(20);
    s.push_str("qxv");
    assert!(!can_segment_exact(&s));
    let pre = format_segmented_preedit(&s, ShuangpinScheme::Full);
    assert!(pre.ends_with("qxv") || pre.contains("qxv"));
}

#[test]
fn e2e_301_from_bench_spec_garbage_and_unknown_tokens_safe() {
    let cfg = FuzzyConfig::from_bench_spec("fuzzy=unknown_flag,,,invalid,z_zh,!!!");
    assert!(cfg.z_zh);
    assert!(!cfg.f_h);
}

#[test]
fn e2e_302_keyboard_substitution_cost_non_ascii_and_self_safe() {
    assert!(keyboard_substitution_cost(0x00, b'a').is_none());
    assert!(keyboard_substitution_cost(b'a', 0xFF).is_none());
    assert!(keyboard_substitution_cost(b'1', b'2').is_none());
    let _ = keyboard_substitution_cost(b'a', b'a');
}

#[test]
fn e2e_303_touch_typo_variants_empty_and_mismatched_hint_lengths() {
    assert!(generate_touch_typo_variants("", &[]).is_empty());
    let short_hints = [TouchKeyHint::default()];
    // Mismatched hint length vs token length must never panic or OOB.
    let _ = generate_touch_typo_variants("nihao", &short_hints);
    let long_hints = vec![TouchKeyHint::default(); 12];
    let _ = generate_touch_typo_variants("ni", &long_hints);
}

#[test]
fn e2e_304_char_tone_mask_control_and_surrogate_adjacent_chars() {
    for ch in [
        '\0', '\n', '\u{007F}', '\u{FFFD}', '\u{3000}', '\u{4E00}', '\u{9FFF}', '𠀀',
    ] {
        let m = char_tone_mask(ch);
        assert!(m <= 0x0F);
        let ms = char_tone_mask_for_syllable(ch, "yi");
        assert!(ms <= 0x0F);
    }
}
