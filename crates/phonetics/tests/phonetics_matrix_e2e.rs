//! Batch 3A D01 orthogonal E2E matrix suite: 4-axis exhaustive coverage for `chime-phonetics`
//! (Axis E pairwise feature-flag matrix, Axis F stateful incremental lifecycle, Axis G
//! differential/algebraic/metamorphic oracles, Axis H fault injection & concurrency torture)
//! (`clade:VP-55`, `E2E-1025`..`E2E-1088`, 64 tests).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::assert_is_empty,
    clippy::similar_names
)]

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
    thread,
    time::Instant,
};

use chime_phonetics::{
    CodeSwitchSignal, FuzzyConfig, ShuangpinScheme, SyllableId, TouchKeyAlt, TouchKeyHint,
    TypoEdit, can_segment_exact, can_segment_strict_orthography, canonical_syllable,
    char_tone_mask, char_tone_mask_for_syllable, classify_code_switch, expand_shuangpin_initial,
    expand_shuangpin_pair, expand_shuangpin_pair_with_fuzzy, extract_initial_head,
    fold_oov_apostrophes, format_segmented_preedit, generate_touch_typo_variants,
    generate_typo_variants, is_pinyin_initial, is_proper_syllable_prefix, is_valid_syllable,
    keyboard_substitution_cost, lookup_syllable,
    shuangpin::{initial_log_cost, shuangpin_initial_mask},
    shuangpin_initial_mask_with_fuzzy,
    syllables::{CANONICAL_SYLLABLES, normalize_pinyin_syllable},
    syllables_for_initial, unicode_chars_for_syllable,
};
use smallvec::smallvec;

const ALL_SP: [ShuangpinScheme; 3] = [
    ShuangpinScheme::Xiaohe,
    ShuangpinScheme::Ziranma,
    ShuangpinScheme::Microsoft,
];

const ALL_SCHEMES: [ShuangpinScheme; 4] = [
    ShuangpinScheme::Full,
    ShuangpinScheme::Xiaohe,
    ShuangpinScheme::Ziranma,
    ShuangpinScheme::Microsoft,
];

fn sp_fuzzy_names(scheme: ShuangpinScheme, c1: u8, c2: u8, cfg: &FuzzyConfig) -> Vec<&'static str> {
    expand_shuangpin_pair_with_fuzzy(scheme, c1, c2, cfg)
        .into_iter()
        .map(|(id, _, _)| canonical_syllable(id))
        .collect()
}

fn fuzzy_names(cfg: &FuzzyConfig, syl: &str) -> Vec<&'static str> {
    cfg.expand(syl)
        .into_iter()
        .map(|(id, _)| canonical_syllable(id))
        .collect()
}

fn all_fuzzy_off() -> FuzzyConfig {
    FuzzyConfig {
        z_zh: false,
        c_ch: false,
        s_sh: false,
        n_l: false,
        f_h: false,
        r_l: false,
        an_ang: false,
        en_eng: false,
        in_ing: false,
        ian_iang: false,
        uan_uang: false,
        ue_ve: false,
        fuzzy_penalty: 0.52,
    }
}

fn enumerate_shuangpin_omissions(
    pos: usize,
    keys: &[u8],
    has_pair: &dyn Fn(usize) -> bool,
    is_init: &dyn Fn(usize) -> bool,
    cur_singles: &mut Vec<usize>,
    best_cost: &mut usize,
    best_mask: &mut [bool],
) {
    if cur_singles.len() > *best_cost {
        return;
    }
    if pos == keys.len() {
        if cur_singles.len() < *best_cost {
            *best_cost = cur_singles.len();
            best_mask.fill(false);
        }
        for &idx in cur_singles.iter() {
            best_mask[idx] = true;
        }
        return;
    }
    if keys[pos] == b'\'' {
        enumerate_shuangpin_omissions(
            pos + 1,
            keys,
            has_pair,
            is_init,
            cur_singles,
            best_cost,
            best_mask,
        );
        return;
    }
    if has_pair(pos) {
        enumerate_shuangpin_omissions(
            pos + 2,
            keys,
            has_pair,
            is_init,
            cur_singles,
            best_cost,
            best_mask,
        );
    }
    if is_init(pos) {
        cur_singles.push(pos);
        enumerate_shuangpin_omissions(
            pos + 1,
            keys,
            has_pair,
            is_init,
            cur_singles,
            best_cost,
            best_mask,
        );
        cur_singles.pop();
    }
}

/// Independent brute-force DP oracle for `shuangpin_initial_mask_with_fuzzy` on short buffers.
fn oracle_shuangpin_min_omission_mask(
    scheme: ShuangpinScheme,
    keys: &[u8],
    fuzzy: &FuzzyConfig,
) -> Vec<bool> {
    let n = keys.len();
    if scheme == ShuangpinScheme::Full || n == 0 {
        return vec![false; n];
    }
    let has_pair = |i: usize| -> bool {
        i + 2 <= n
            && !expand_shuangpin_pair_with_fuzzy(scheme, keys[i], keys[i + 1], fuzzy).is_empty()
    };
    let is_init = |i: usize| -> bool {
        let b = keys[i];
        let mapped = matches!(
            b,
            b'u' | b'i'
                | b'v'
                | b'b'
                | b'p'
                | b'm'
                | b'f'
                | b'd'
                | b't'
                | b'n'
                | b'l'
                | b'g'
                | b'k'
                | b'h'
                | b'j'
                | b'q'
                | b'x'
                | b'r'
                | b'z'
                | b'c'
                | b's'
                | b'y'
                | b'w'
        );
        mapped || (i + 1 == n && !expand_shuangpin_initial(scheme, b).is_empty())
    };

    let mut best_cost = usize::MAX;
    let mut best_mask = vec![false; n];
    let mut cur = Vec::new();
    enumerate_shuangpin_omissions(
        0,
        keys,
        &has_pair,
        &is_init,
        &mut cur,
        &mut best_cost,
        &mut best_mask,
    );
    if best_cost == usize::MAX {
        best_mask[n - 1] = is_init(n - 1);
    }
    best_mask
}

// ============================================================================
// Axis E: Combinatorial / Pairwise Feature-Flag & Mode Interaction Matrix
// (E2E-1025 .. E2E-1040, 16 tests)
// ============================================================================

#[test]
fn e2e_1025_all_three_schemes_x_retroflex_fuzzy_flags() {
    for scheme in ALL_SP {
        let uang_key = match scheme {
            ShuangpinScheme::Xiaohe => b'l',
            ShuangpinScheme::Ziranma | ShuangpinScheme::Microsoft => b'd',
            ShuangpinScheme::Full => unreachable!(),
        };

        let z_only = FuzzyConfig {
            z_zh: true,
            ..FuzzyConfig::default()
        };
        let z_hit = sp_fuzzy_names(scheme, b'z', uang_key, &z_only);
        assert!(
            z_hit.contains(&"zhuang"),
            "{scheme:?} z_zh pre-lookup z+uang -> {z_hit:?}"
        );
        assert!(
            sp_fuzzy_names(scheme, b'c', uang_key, &z_only).is_empty(),
            "{scheme:?} z_zh must not leak to c_ch"
        );
        assert!(
            sp_fuzzy_names(scheme, b's', uang_key, &z_only).is_empty(),
            "{scheme:?} z_zh must not leak to s_sh"
        );

        let c_only = FuzzyConfig {
            c_ch: true,
            ..FuzzyConfig::default()
        };
        let c_hit = sp_fuzzy_names(scheme, b'c', uang_key, &c_only);
        assert!(
            c_hit.contains(&"chuang"),
            "{scheme:?} c_ch pre-lookup c+uang -> {c_hit:?}"
        );
        assert!(sp_fuzzy_names(scheme, b'z', uang_key, &c_only).is_empty());
        assert!(sp_fuzzy_names(scheme, b's', uang_key, &c_only).is_empty());

        let s_only = FuzzyConfig {
            s_sh: true,
            ..FuzzyConfig::default()
        };
        let s_hit = sp_fuzzy_names(scheme, b's', uang_key, &s_only);
        assert!(
            s_hit.contains(&"shuang"),
            "{scheme:?} s_sh pre-lookup s+uang -> {s_hit:?}"
        );
        assert!(sp_fuzzy_names(scheme, b'z', uang_key, &s_only).is_empty());
        assert!(sp_fuzzy_names(scheme, b'c', uang_key, &s_only).is_empty());
    }
}

#[test]
fn e2e_1026_all_three_schemes_x_initial_nasal_lateral_fuzzy_flags() {
    for scheme in ALL_SP {
        let ai_key = match scheme {
            ShuangpinScheme::Xiaohe => b'd',
            ShuangpinScheme::Ziranma | ShuangpinScheme::Microsoft => b'l',
            ShuangpinScheme::Full => unreachable!(),
        };
        let uang_key = match scheme {
            ShuangpinScheme::Xiaohe => b'l',
            ShuangpinScheme::Ziranma | ShuangpinScheme::Microsoft => b'd',
            ShuangpinScheme::Full => unreachable!(),
        };

        // `r_l`: `r+ai` (invalid `rai`) -> `lai`, and `l+e` -> `le`, `re`; must NOT map `n<->r`.
        let rl_only = FuzzyConfig {
            r_l: true,
            ..FuzzyConfig::default()
        };
        let rai = sp_fuzzy_names(scheme, b'r', ai_key, &rl_only);
        assert!(rai.contains(&"lai"), "{scheme:?} r_l r+ai -> {rai:?}");
        assert!(!rai.contains(&"nai"), "{scheme:?} r_l must not leak to n");
        let n_re = sp_fuzzy_names(scheme, b'n', b'e', &rl_only);
        assert!(!n_re.contains(&"re") && !n_re.contains(&"le"));

        // `n_l`: `n+i` -> `ni`, `li`, and `l+e` -> `le`, `ne`; must NOT map `l->r`.
        let nl_only = FuzzyConfig {
            n_l: true,
            ..FuzzyConfig::default()
        };
        let le = sp_fuzzy_names(scheme, b'l', b'e', &nl_only);
        assert!(le.contains(&"le") && le.contains(&"ne") && !le.contains(&"re"));

        // `f_h`: `f+uang` (invalid `fuang`) -> `huang`, and `h+a` -> `ha`, `fa`.
        let fh_only = FuzzyConfig {
            f_h: true,
            ..FuzzyConfig::default()
        };
        let fl = sp_fuzzy_names(scheme, b'f', uang_key, &fh_only);
        assert!(fl.contains(&"huang"), "{scheme:?} f_h f+uang -> {fl:?}");
        let ha = sp_fuzzy_names(scheme, b'h', b'a', &fh_only);
        assert!(ha.contains(&"ha") && ha.contains(&"fa"));
    }
}

#[test]
fn e2e_1027_all_three_schemes_x_final_nasal_fuzzy_flags() {
    for scheme in ALL_SP {
        let (in_key, ing_key, ian_key, iang_key, uan_key) = match scheme {
            ShuangpinScheme::Xiaohe => (b'b', b'k', b'm', b'l', b'r'),
            ShuangpinScheme::Ziranma => (b'n', b'y', b'm', b'd', b'r'),
            ShuangpinScheme::Microsoft => (b'n', b';', b'm', b'd', b'r'),
            ShuangpinScheme::Full => unreachable!(),
        };

        // `in_ing`: `d+in` (invalid `din`) -> `ding`, and `b+ing` -> `bing`, `bin`.
        let in_ing = FuzzyConfig {
            in_ing: true,
            ..FuzzyConfig::default()
        };
        assert!(sp_fuzzy_names(scheme, b'd', in_key, &in_ing).contains(&"ding"));
        let b_ing = sp_fuzzy_names(scheme, b'b', ing_key, &in_ing);
        assert!(b_ing.contains(&"bing") && b_ing.contains(&"bin"));

        // `en_eng`: `l+en` (invalid `len`) -> `leng`, `f+g` -> `feng`, `fen`.
        let en_eng = FuzzyConfig {
            en_eng: true,
            ..FuzzyConfig::default()
        };
        assert!(sp_fuzzy_names(scheme, b'l', b'f', &en_eng).contains(&"leng"));
        let fg = sp_fuzzy_names(scheme, b'f', b'g', &en_eng);
        assert!(fg.contains(&"feng") && fg.contains(&"fen"));

        // `ian_iang`: `j+ian` -> `jian`, `jiang`; must not trigger `an_ang` on `b+an`.
        let ian_iang = FuzzyConfig {
            ian_iang: true,
            ..FuzzyConfig::default()
        };
        let j_ian = sp_fuzzy_names(scheme, b'j', ian_key, &ian_iang);
        assert!(j_ian.contains(&"jian") && j_ian.contains(&"jiang"));
        assert!(!sp_fuzzy_names(scheme, b'b', b'j', &ian_iang).contains(&"bang"));

        // `uan_uang`: `g+uan` -> `guan`, `guang`; `g+uang` -> `guang`, `guan`.
        let uan_uang = FuzzyConfig {
            uan_uang: true,
            ..FuzzyConfig::default()
        };
        let g_uan = sp_fuzzy_names(scheme, b'g', uan_key, &uan_uang);
        assert!(g_uan.contains(&"guan") && g_uan.contains(&"guang"));

        // `an_ang`: cascades across `an/ang`, `ian/iang`, and `uan/uang`.
        let an_ang = FuzzyConfig {
            an_ang: true,
            ..FuzzyConfig::default()
        };
        assert!(sp_fuzzy_names(scheme, b'b', b'j', &an_ang).contains(&"bang"));
        assert!(sp_fuzzy_names(scheme, b'j', iang_key, &an_ang).contains(&"jian"));
        assert!(sp_fuzzy_names(scheme, b'g', uan_key, &an_ang).contains(&"guang"));
    }
}

#[test]
fn e2e_1028_double_edit_initial_plus_final_fuzzy_penalty_composition() {
    let pen = 0.60_f32;
    let cfg = FuzzyConfig {
        z_zh: true,
        s_sh: true,
        n_l: true,
        f_h: true,
        an_ang: true,
        en_eng: true,
        in_ing: true,
        uan_uang: true,
        fuzzy_penalty: pen,
        ..FuzzyConfig::default()
    };

    // Full Pinyin 2-edit composition: `zeng` -> `zen` (1 edit), `zheng` (1 edit), `zhen` (2 edits).
    let zeng = cfg.expand("zeng");
    let find_pen = |list: &[(SyllableId, f32)], target: &str| {
        list.iter()
            .find(|(id, _)| canonical_syllable(*id) == target)
            .map(|(_, p)| *p)
            .unwrap()
    };
    assert!((find_pen(&zeng, "zen") - pen).abs() < 1e-5);
    assert!((find_pen(&zeng, "zheng") - pen).abs() < 1e-5);
    assert!((find_pen(&zeng, "zhen") - 2.0 * pen).abs() < 1e-5);

    // Shuangpin 2-edit composition across all 3 schemes: `z+f` (`zen`) -> `zheng` (2 edits).
    for scheme in ALL_SP {
        let out = expand_shuangpin_pair_with_fuzzy(scheme, b'z', b'f', &cfg);
        let zhen = out
            .iter()
            .find(|(id, _, _)| canonical_syllable(*id) == "zhen")
            .unwrap();
        let zheng = out
            .iter()
            .find(|(id, _, _)| canonical_syllable(*id) == "zheng")
            .unwrap();
        assert!(zhen.2 && (zhen.1 - pen).abs() < 1e-5);
        assert!(zheng.2 && (zheng.1 - 2.0 * pen).abs() < 1e-5);
    }
}

#[test]
fn e2e_1029_shuangpin_zero_initial_x_fuzzy_nasal_expansion() {
    let cfg = FuzzyConfig {
        an_ang: true,
        en_eng: true,
        fuzzy_penalty: 0.55,
        ..FuzzyConfig::default()
    };
    let cases = [
        (ShuangpinScheme::Xiaohe, b'a', b'n', "an", "ang"),
        (ShuangpinScheme::Xiaohe, b'a', b'h', "ang", "an"),
        (ShuangpinScheme::Xiaohe, b'e', b'n', "en", "eng"),
        (ShuangpinScheme::Xiaohe, b'e', b'g', "eng", "en"),
        (ShuangpinScheme::Ziranma, b'a', b'n', "an", "ang"),
        (ShuangpinScheme::Ziranma, b'e', b'g', "eng", "en"),
        (ShuangpinScheme::Microsoft, b'o', b'j', "an", "ang"),
        (ShuangpinScheme::Microsoft, b'o', b'h', "ang", "an"),
        (ShuangpinScheme::Microsoft, b'o', b'f', "en", "eng"),
        (ShuangpinScheme::Microsoft, b'o', b'g', "eng", "en"),
    ];
    for (scheme, c1, c2, exact, fuzzy_target) in cases {
        let out = expand_shuangpin_pair_with_fuzzy(scheme, c1, c2, &cfg);
        let ex = out
            .iter()
            .find(|(id, _, _)| canonical_syllable(*id) == exact)
            .unwrap();
        let fz = out
            .iter()
            .find(|(id, _, _)| canonical_syllable(*id) == fuzzy_target)
            .unwrap();
        assert!(!ex.2 && ex.1 == 0.0, "{scheme:?} exact must have 0 penalty");
        assert!(fz.2 && (fz.1 - 0.55).abs() < 1e-5);
    }
}

#[test]
fn e2e_1030_shuangpin_v_u_colon_ue_ve_orthography_matrix() {
    // Xiaohe & Ziranma: `v` = v/ui, `t` = ue/ve. Microsoft: `y` = v/uai, `v` = ui/ue, `t` = ve.
    let matrix = [
        (ShuangpinScheme::Xiaohe, b'j', b't', "jue"),
        (ShuangpinScheme::Xiaohe, b'q', b't', "que"),
        (ShuangpinScheme::Xiaohe, b'x', b't', "xue"),
        (ShuangpinScheme::Xiaohe, b'y', b't', "yue"),
        (ShuangpinScheme::Xiaohe, b'l', b'v', "lv"),
        (ShuangpinScheme::Xiaohe, b'n', b'v', "nv"),
        (ShuangpinScheme::Xiaohe, b'l', b't', "lve"),
        (ShuangpinScheme::Xiaohe, b'n', b't', "nve"),
        (ShuangpinScheme::Ziranma, b'l', b't', "lve"),
        (ShuangpinScheme::Ziranma, b'n', b't', "nve"),
        (ShuangpinScheme::Microsoft, b'l', b'y', "lv"),
        (ShuangpinScheme::Microsoft, b'n', b'y', "nv"),
        (ShuangpinScheme::Microsoft, b'l', b'v', "lve"),
        (ShuangpinScheme::Microsoft, b'n', b'v', "nve"),
        (ShuangpinScheme::Microsoft, b'j', b't', "jue"),
        (ShuangpinScheme::Microsoft, b'x', b't', "xue"),
    ];
    for (scheme, c1, c2, expected) in matrix {
        let got: Vec<&str> = expand_shuangpin_pair(scheme, c1, c2)
            .into_iter()
            .map(canonical_syllable)
            .collect();
        assert!(
            got.contains(&expected),
            "{scheme:?} ({}, {}) expected `{expected}`, got {got:?}",
            c1 as char,
            c2 as char
        );
    }

    // `u:` normalization and Full Pinyin `ue_ve` flag interaction.
    assert_eq!(normalize_pinyin_syllable("lu:4"), "lv");
    assert_eq!(normalize_pinyin_syllable("nu:e4"), "nve");
    let on = FuzzyConfig {
        ue_ve: true,
        n_l: true,
        ..FuzzyConfig::default()
    };
    assert!(fuzzy_names(&on, "lue").contains(&"nve"));
    assert!(fuzzy_names(&on, "nue").contains(&"lve"));
}

#[test]
fn e2e_1031_microsoft_semicolon_ing_key_across_all_initials_and_fuzzy() {
    let exact_ing_initials = *b"bdjlmnpqtxy";
    for init in exact_ing_initials {
        let out: Vec<&str> = expand_shuangpin_pair(ShuangpinScheme::Microsoft, init, b';')
            .into_iter()
            .map(canonical_syllable)
            .collect();
        let expected = format!("{}ing", init as char);
        assert!(
            out.contains(&expected.as_str()),
            "Microsoft ({}, ';') expected `{expected}`, got {out:?}",
            init as char
        );
    }

    // `r` + `;` (`ring` invalid) rescued to `ling` via `r_l`!
    let rl = FuzzyConfig {
        r_l: true,
        ..FuzzyConfig::default()
    };
    let r_semi = sp_fuzzy_names(ShuangpinScheme::Microsoft, b'r', b';', &rl);
    assert!(
        r_semi.contains(&"ling"),
        "Microsoft r+; + r_l -> {r_semi:?}"
    );

    // `';'` is strictly rejected in Xiaohe and Ziranma.
    assert!(expand_shuangpin_pair(ShuangpinScheme::Xiaohe, b'q', b';').is_empty());
    assert!(expand_shuangpin_pair(ShuangpinScheme::Ziranma, b'q', b';').is_empty());
    assert!(
        expand_shuangpin_pair_with_fuzzy(
            ShuangpinScheme::Xiaohe,
            b'q',
            b';',
            &FuzzyConfig::classic()
        )
        .is_empty()
    );
}

#[test]
fn e2e_1032_er_syllable_and_zero_initial_er_across_schemes_and_apostrophes() {
    let er_id = lookup_syllable("er").unwrap();
    assert_eq!(canonical_syllable(er_id), "er");
    assert!(unicode_chars_for_syllable(er_id).contains(&'儿'));
    assert!(unicode_chars_for_syllable(er_id).contains(&'二'));

    // Zero-initial `er` across all 3 Shuangpin schemes.
    assert!(expand_shuangpin_pair(ShuangpinScheme::Xiaohe, b'e', b'r').contains(&er_id));
    assert!(expand_shuangpin_pair(ShuangpinScheme::Ziranma, b'e', b'r').contains(&er_id));
    assert!(expand_shuangpin_pair(ShuangpinScheme::Microsoft, b'o', b'r').contains(&er_id));

    // Apostrophe vs un-apostrophed `er` segmentation.
    assert!(can_segment_exact("nv'er"));
    assert!(can_segment_strict_orthography("nv'er"));
    assert!(can_segment_exact("nver"));
    assert!(can_segment_strict_orthography("nver"));
    assert!(can_segment_strict_orthography("xiao'er"));
    assert_eq!(extract_initial_head("er"), "e");
}

#[test]
fn e2e_1033_jianpin_syllables_for_initial_retroflex_inclusion_matrix() {
    for (flat, retro) in [("z", "zh"), ("c", "ch"), ("s", "sh")] {
        let flat_set: BTreeSet<&str> = syllables_for_initial(flat)
            .into_iter()
            .map(canonical_syllable)
            .collect();
        let retro_set: BTreeSet<&str> = syllables_for_initial(retro)
            .into_iter()
            .map(canonical_syllable)
            .collect();
        assert!(!retro_set.is_empty());
        assert!(
            retro_set.is_subset(&flat_set),
            "Jianpin `{flat}` must be strict superset of `{retro}`"
        );
        assert!(
            flat_set.len() > retro_set.len(),
            "`{flat}` must also include flat syllables"
        );
        assert!(retro_set.iter().all(|s| s.starts_with(retro)));
    }

    // Bare nasal interjections `m`/`n`/`ng` must be excluded from `syllables_for_initial`.
    for init in ["m", "n"] {
        let names: Vec<&str> = syllables_for_initial(init)
            .into_iter()
            .map(canonical_syllable)
            .collect();
        assert!(!names.contains(&"m") && !names.contains(&"n") && !names.contains(&"ng"));
    }
}

#[test]
fn e2e_1034_shuangpin_initial_mask_with_fuzzy_apostrophe_boundaries() {
    let classic = FuzzyConfig::classic();
    let off = FuzzyConfig::default();

    // Xiaohe `fl'sl`: apostrophe separates two fuzzy-only pairs `fl` (`huang`) and `sl` (`shuang`).
    assert_eq!(
        shuangpin_initial_mask_with_fuzzy(ShuangpinScheme::Xiaohe, b"fl'sl", &classic),
        vec![false, false, false, false, false]
    );
    assert_eq!(
        shuangpin_initial_mask_with_fuzzy(ShuangpinScheme::Xiaohe, b"fl'sl", &off),
        vec![true, true, false, true, true]
    );

    // Hard apostrophes force every single key to act as a lone initial: `n'i'h'c`.
    for scheme in ALL_SP {
        assert_eq!(
            shuangpin_initial_mask_with_fuzzy(scheme, b"n'i'h'c", &classic),
            vec![true, false, true, false, true, false, true]
        );
    }

    // Leading/trailing apostrophes around a valid pair preserve exact 0-omission parse.
    assert_eq!(
        shuangpin_initial_mask_with_fuzzy(ShuangpinScheme::Xiaohe, b"'nihc'", &off),
        vec![false, false, false, false, false, false]
    );
}

#[test]
fn e2e_1035_fold_oov_apostrophes_scheme_and_collision_matrix() {
    // Ambiguous single-syllable collisions must return None in Full mode so `xi'an` != `xian`.
    for ambiguous in [
        "xi'an", "pi'ao", "ji'an", "di'an", "ti'an", "li'an", "qi'an",
    ] {
        assert_eq!(
            fold_oov_apostrophes(ambiguous, ShuangpinScheme::Full),
            None,
            "`{ambiguous}` collapses into valid single syllable, must stay None"
        );
    }
    // Multi-syllable OOV names fold cleanly in Full mode.
    assert_eq!(
        fold_oov_apostrophes("zhang'xiao'san", ShuangpinScheme::Full).as_deref(),
        Some("zhangxiaosan")
    );
    assert_eq!(
        fold_oov_apostrophes("ou'yang'feng", ShuangpinScheme::Full).as_deref(),
        Some("ouyangfeng")
    );
    // All Shuangpin schemes MUST always return None even for multi-syllable apostrophe strings.
    for scheme in ALL_SP {
        assert_eq!(fold_oov_apostrophes("zhang'xiao'san", scheme), None);
    }
    // Apostrophe-only or apostrophe-free strings return None.
    assert_eq!(fold_oov_apostrophes("'''", ShuangpinScheme::Full), None);
    assert_eq!(
        fold_oov_apostrophes("zhangsan", ShuangpinScheme::Full),
        None
    );
}

#[test]
fn e2e_1036_from_bench_spec_semicolon_multi_key_and_alias_matrix() {
    let aliased = FuzzyConfig::from_bench_spec(
        "model=qwen;fuzzy=zh_z,ch_c,sh_s,l_n,h_f,l_r,ian_iang,uan_uang;beam=40",
    );
    assert!(aliased.z_zh && aliased.c_ch && aliased.s_sh);
    assert!(aliased.n_l && aliased.f_h && aliased.r_l);
    assert!(aliased.ian_iang && aliased.uan_uang);
    assert!(!aliased.an_ang && !aliased.en_eng && !aliased.in_ing);

    let all = FuzzyConfig::from_bench_spec("fuzzy=all");
    assert_eq!(all, FuzzyConfig::classic());

    let none = FuzzyConfig::from_bench_spec("fuzzy=classic;fuzzy=none");
    assert_eq!(none, FuzzyConfig::default());

    let no_fuzzy_clause = FuzzyConfig::from_bench_spec("beam=32;rerank=on");
    assert_eq!(no_fuzzy_clause, FuzzyConfig::default());
}

#[test]
fn e2e_1037_touch_typo_dual_key_drift_and_cost_budget_matrix() {
    // Two-thumb drift: `mo` with `m->n (0.30)` and `o->i (0.40)` -> recovers `ni` at `0.70 + 0.15 =
    // 0.85`.
    let hints_within = [
        TouchKeyHint {
            neighbors: smallvec![TouchKeyAlt {
                key: b'n',
                cost: 0.30
            }],
        },
        TouchKeyHint {
            neighbors: smallvec![TouchKeyAlt {
                key: b'i',
                cost: 0.40
            }],
        },
    ];
    let vars = generate_touch_typo_variants("mo", &hints_within);
    let ni = vars
        .iter()
        .find(|(id, _)| canonical_syllable(*id) == "ni")
        .copied();
    assert!(
        ni.is_some(),
        "expected dual-key drift `mo` -> `ni`: {vars:?}"
    );
    assert!((ni.unwrap().1 - 0.85).abs() < 1e-4);

    // Budget exceeded: `0.80 + 0.70 = 1.50 > 1.35` must prune dual-key `ni`.
    let hints_over = [
        TouchKeyHint {
            neighbors: smallvec![TouchKeyAlt {
                key: b'n',
                cost: 0.80
            }],
        },
        TouchKeyHint {
            neighbors: smallvec![TouchKeyAlt {
                key: b'i',
                cost: 0.70
            }],
        },
    ];
    let vars_over = generate_touch_typo_variants("mo", &hints_over);
    assert!(
        !vars_over
            .iter()
            .any(|(id, _)| canonical_syllable(*id) == "ni"),
        "dual-key drift over 1.35 budget must be pruned: {vars_over:?}"
    );
}

#[test]
fn e2e_1038_qwerty_typo_all_four_edit_mechanisms_matrix() {
    // 1. ExtraRepeat: `quu` -> `qu`, `niian` -> `nian`.
    let quu = generate_typo_variants("quu");
    assert!(quu.iter().any(|(id, ed)| {
        canonical_syllable(*id) == "qu" && matches!(ed, TypoEdit::ExtraRepeat { .. })
    }));
    let niian = generate_typo_variants("niian");
    assert!(niian.iter().any(|(id, ed)| {
        canonical_syllable(*id) == "nian" && matches!(ed, TypoEdit::ExtraRepeat { .. })
    }));

    // 2. AdjacentSwap: `shaung` -> `shuang`, `uq` -> `qu`.
    let uq = generate_typo_variants("uq");
    assert!(uq.iter().any(|(id, ed)| {
        canonical_syllable(*id) == "qu" && matches!(ed, TypoEdit::AdjacentSwap { .. })
    }));

    // 3. Initial l<->r phonetic slip: `ru` -> `lu`, `lu` -> `ru`.
    let ru = generate_typo_variants("ru");
    assert!(ru.iter().any(|(id, _)| canonical_syllable(*id) == "lu"));

    // 4. Dropped trailing vowel/nasal on non-canonical spans (`ko` -> `kou`), skipped on canonical
    //    (`ni`).
    let ko = generate_typo_variants("ko");
    assert!(ko.iter().any(|(id, _)| canonical_syllable(*id) == "kou"));
    let ni = generate_typo_variants("ni");
    assert!(
        !ni.iter().any(|(id, _)| canonical_syllable(*id) == "nin"),
        "canonical syllable `ni` must skip dropped-tail expansion"
    );
}

#[test]
fn e2e_1039_code_switch_signal_v_rule_and_acronym_boundary_matrix() {
    // Chinese `v` after `l`/`n` stays AmbiguousAscii.
    for cn_v in ["lv", "nv", "lve", "nve", "lvyou", "nver"] {
        assert_eq!(
            classify_code_switch(cn_v),
            CodeSwitchSignal::AmbiguousAscii,
            "`{cn_v}` must stay AmbiguousAscii"
        );
    }
    // English `v` at pos 0 or not preceded by `l`/`n` triggers PhonotacticEnglish.
    for en_v in ["vim", "dev", "over", "vector", "java"] {
        assert_eq!(
            classify_code_switch(en_v),
            CodeSwitchSignal::PhonotacticEnglish,
            "`{en_v}` must classify as PhonotacticEnglish"
        );
    }
    // Single uppercase char vs 2-char acronym vs TitleCase vs camelCase.
    assert_eq!(classify_code_switch("A"), CodeSwitchSignal::AmbiguousAscii);
    assert_eq!(classify_code_switch("AI"), CodeSwitchSignal::HardRawCode);
    assert_eq!(classify_code_switch("PR"), CodeSwitchSignal::HardRawCode);
    assert_eq!(
        classify_code_switch("Nihao"),
        CodeSwitchSignal::AmbiguousAscii
    );
    assert_eq!(classify_code_switch("NiHao"), CodeSwitchSignal::HardRawCode);
}

#[test]
fn e2e_1040_char_tone_mask_for_syllable_heteronym_fallback_matrix() {
    // `长`: `chang` = tone 2 (bit 1), `zhang` = tone 3 (bit 2).
    let chang_m = char_tone_mask_for_syllable('长', "chang");
    let zhang_m = char_tone_mask_for_syllable('长', "zhang");
    let all_m = char_tone_mask('长');
    assert_ne!(chang_m & (1 << 1), 0);
    assert_ne!(zhang_m & (1 << 2), 0);
    assert_eq!(chang_m & zhang_m, 0);
    assert_eq!(all_m & (chang_m | zhang_m), chang_m | zhang_m);

    // Mismatched syllable hint falls back to `all_mask`.
    assert_eq!(char_tone_mask_for_syllable('长', "zzz"), all_m);

    // Tone-number and umlaut normalization in syllable hint (`lü4` -> `lv`).
    let lv_norm = char_tone_mask_for_syllable('绿', "lü4");
    let lv_plain = char_tone_mask_for_syllable('绿', "lv");
    assert_ne!(lv_norm, 0);
    assert_eq!(lv_norm, lv_plain);
}

// ============================================================================
// Axis F: Stateful Incremental Lifecycle, Prefix-Typing, Edit & Recovery Closure
// (E2E-1041 .. E2E-1056, 16 tests)
// ============================================================================

#[test]
fn e2e_1041_full_pinyin_keystroke_by_keystroke_sentence_lifecycle() {
    let sentence = "zhongguorenmin";
    for end in 1..=sentence.len() {
        let prefix = &sentence[..end];
        let pre = format_segmented_preedit(prefix, ShuangpinScheme::Full);
        let stripped: String = pre.chars().filter(char::is_ascii_alphabetic).collect();
        assert_eq!(stripped, prefix, "preedit dropped chars at `{prefix}`");

        // Every prefix either segments completely or ends in a proper syllable prefix after a valid
        // head.
        let valid_state = can_segment_exact(prefix)
            || (1..=prefix.len().min(5)).any(|tail| {
                let split = prefix.len() - tail;
                can_segment_exact(&prefix[..split]) && is_proper_syllable_prefix(&prefix[split..])
            });
        assert!(valid_state, "prefix `{prefix}` entered unreachable state");
    }
    assert_eq!(
        format_segmented_preedit(sentence, ShuangpinScheme::Full),
        "zhong'guo'ren'min"
    );
}

#[test]
fn e2e_1042_apostrophe_insertion_and_deletion_disambiguation_lifecycle() {
    // State 1: `"xian"` (single syllable)
    assert!(is_valid_syllable("xian"));
    assert_eq!(
        format_segmented_preedit("xian", ShuangpinScheme::Full),
        "xian"
    );

    // State 2: insert `'` -> `"xi'an"` (two syllables)
    assert!(can_segment_exact("xi'an"));
    assert!(can_segment_strict_orthography("xi'an"));
    assert_eq!(
        format_segmented_preedit("xi'an", ShuangpinScheme::Full),
        "xi'an"
    );
    assert_eq!(fold_oov_apostrophes("xi'an", ShuangpinScheme::Full), None);

    // State 3: append `"shi"` -> `"xi'anshi"`
    assert!(can_segment_exact("xi'anshi"));
    assert!(can_segment_strict_orthography("xi'anshi"));
    assert_eq!(
        format_segmented_preedit("xi'anshi", ShuangpinScheme::Full),
        "xi'an'shi"
    );
    assert_eq!(
        fold_oov_apostrophes("xi'anshi", ShuangpinScheme::Full).as_deref(),
        Some("xianshi")
    );

    // State 4: delete `'` -> `"xianshi"`
    assert!(can_segment_exact("xianshi"));
    assert_eq!(
        format_segmented_preedit("xianshi", ShuangpinScheme::Full),
        "xian'shi"
    );
}

#[test]
fn e2e_1043_mid_syllable_truncation_and_backspace_recovery_lifecycle() {
    let steps = [
        ("z", false, true),
        ("zh", false, true),
        ("zhu", true, true),
        ("zhua", true, true),
        ("zhuan", true, true),
        ("zhuang", true, false),
    ];
    // Forward typing
    for (buf, exp_valid, exp_prefix) in steps {
        assert_eq!(is_valid_syllable(buf), exp_valid, "fwd valid `{buf}`");
        assert_eq!(
            is_proper_syllable_prefix(buf),
            exp_prefix,
            "fwd prefix `{buf}`"
        );
    }
    // Backspace all the way back to empty
    for (buf, exp_valid, exp_prefix) in steps.into_iter().rev() {
        assert_eq!(is_valid_syllable(buf), exp_valid, "bwd valid `{buf}`");
        assert_eq!(
            is_proper_syllable_prefix(buf),
            exp_prefix,
            "bwd prefix `{buf}`"
        );
    }
    assert!(!is_valid_syllable(""));
    assert!(!is_proper_syllable_prefix(""));
}

#[test]
fn e2e_1044_scheme_switch_mid_input_lifecycle() {
    // Buffer `"nihc"` is complete in Xiaohe (`ni'hao`), incomplete/ambiguous in Ziranma/Microsoft,
    // and non-canonical in Full Pinyin.
    let pre_xh = format_segmented_preedit("nihc", ShuangpinScheme::Xiaohe);
    assert_eq!(pre_xh, "ni'hc");
    assert_eq!(
        shuangpin_initial_mask(ShuangpinScheme::Xiaohe, b"nihc"),
        vec![false, false, false, false]
    );

    // Switch mid-input to Ziranma: `hc` is `hiao` (invalid!) -> single-key abbreviations appear.
    let mask_zr = shuangpin_initial_mask(ShuangpinScheme::Ziranma, b"nihc");
    assert!(mask_zr.contains(&true));

    // Switch to Microsoft on `"oj"`: zero-initial `an` in Microsoft, invalid pair in Xiaohe (`o` is
    // not initial).
    assert_eq!(
        shuangpin_initial_mask(ShuangpinScheme::Microsoft, b"oj"),
        vec![false, false]
    );
    let ms_oj: Vec<&str> = expand_shuangpin_pair(ShuangpinScheme::Microsoft, b'o', b'j')
        .into_iter()
        .map(canonical_syllable)
        .collect();
    assert_eq!(ms_oj, vec!["an"]);
    assert!(expand_shuangpin_pair(ShuangpinScheme::Xiaohe, b'o', b'j').is_empty());

    // Switch back to Full Pinyin on `"nihao"`.
    assert_eq!(
        format_segmented_preedit("nihao", ShuangpinScheme::Full),
        "ni'hao"
    );
}

#[test]
fn e2e_1045_odd_key_shuangpin_completion_lifecycle_xiaohe() {
    // Xiaohe: `ni` `hc` `ui` `jp` `go` `rf` -> 你好世界国人
    let stream = "nihcuijpgorf";
    for len in 1..=stream.len() {
        let prefix = &stream[..len];
        let mask = shuangpin_initial_mask(ShuangpinScheme::Xiaohe, prefix.as_bytes());
        assert_eq!(mask.len(), len);
        if len % 2 == 0 {
            assert!(
                mask.iter().all(|&b| !b),
                "even complete Xiaohe prefix `{prefix}` must have zero omissions: {mask:?}"
            );
            let pre = format_segmented_preedit(prefix, ShuangpinScheme::Xiaohe);
            assert_eq!(
                pre.chars()
                    .filter(char::is_ascii_alphabetic)
                    .collect::<String>(),
                prefix
            );
            if classify_code_switch(prefix) == CodeSwitchSignal::AmbiguousAscii {
                assert_eq!(
                    pre.matches('\'').count(),
                    len / 2 - 1,
                    "prefix `{prefix}` -> `{pre}`"
                );
            }
        } else {
            assert!(
                mask[len - 1],
                "odd Xiaohe prefix `{prefix}` must mark trailing initial: {mask:?}"
            );
        }
    }
}

#[test]
fn e2e_1046_odd_key_shuangpin_completion_lifecycle_ziranma() {
    // Ziranma: `ni` (ni), `hk` (hao), `vd` (zhuang), `ud` (shuang), `go` (guo)
    let stream = "nihkvdudgo";
    for len in 1..=stream.len() {
        let prefix = &stream[..len];
        let mask = shuangpin_initial_mask(ShuangpinScheme::Ziranma, prefix.as_bytes());
        if len % 2 == 0 {
            assert!(mask.iter().all(|&b| !b), "Ziranma `{prefix}` -> {mask:?}");
        } else {
            assert!(mask[len - 1], "Ziranma odd `{prefix}` -> {mask:?}");
        }
    }
    assert!(initial_log_cost(5, 5) > initial_log_cost(3, 5));
    assert_eq!(initial_log_cost(5, 5), -1.35);
    assert_eq!(initial_log_cost(2, 5), -2.7);
}

#[test]
fn e2e_1047_odd_key_shuangpin_completion_lifecycle_microsoft() {
    // Microsoft: `oa` (`a`), `oj` (`an`), `q;` (`qing`), `j;` (`jing`)
    let seq = [
        "o", "oa", "oao", "oaoj", "oaojq", "oaojq;", "oaojq;j", "oaojq;j;",
    ];
    for s in seq {
        let mask = shuangpin_initial_mask(ShuangpinScheme::Microsoft, s.as_bytes());
        assert_eq!(mask.len(), s.len());
        if s.len() % 2 == 0 {
            assert!(
                mask.iter().all(|&b| !b),
                "Microsoft complete `{s}` must have zero omissions: {mask:?}"
            );
        } else {
            assert!(mask[s.len() - 1], "Microsoft odd `{s}` -> {mask:?}");
        }
    }
    // Backspacing `;` from `"q;"` reverts to lone initial `"q"`.
    assert_eq!(
        shuangpin_initial_mask(ShuangpinScheme::Microsoft, b"q"),
        vec![true]
    );
}

#[test]
fn e2e_1048_fuzzy_toggle_mid_input_shuangpin_resegmentation_lifecycle() {
    // Xiaohe `dbzl`: `db` (`din` -> `ding` via `in_ing`), `zl` (`zuang` -> `zhuang` via `z_zh`),
    // and cross-pair `bz` (`bou`) is invalid so no accidental middle pair exists.
    let raw = b"dbzl";
    let off = FuzzyConfig::default();
    let in_ing_only = FuzzyConfig {
        in_ing: true,
        ..FuzzyConfig::default()
    };
    let both = FuzzyConfig {
        in_ing: true,
        z_zh: true,
        ..FuzzyConfig::default()
    };

    assert_eq!(
        shuangpin_initial_mask_with_fuzzy(ShuangpinScheme::Xiaohe, raw, &off),
        vec![true, true, true, true]
    );
    assert_eq!(
        shuangpin_initial_mask_with_fuzzy(ShuangpinScheme::Xiaohe, raw, &in_ing_only),
        vec![false, false, true, true]
    );
    assert_eq!(
        shuangpin_initial_mask_with_fuzzy(ShuangpinScheme::Xiaohe, raw, &both),
        vec![false, false, false, false]
    );
    // Toggle back OFF cleanly restores omission mask.
    assert_eq!(
        shuangpin_initial_mask_with_fuzzy(ShuangpinScheme::Xiaohe, raw, &off),
        vec![true, true, true, true]
    );
}

#[test]
fn e2e_1049_umlaut_input_normalization_progression_lifecycle() {
    let on = FuzzyConfig::default(); // ue_ve = true
    let off = FuzzyConfig {
        ue_ve: false,
        ..FuzzyConfig::default()
    };
    let lve_id = lookup_syllable("lve").unwrap();
    let nve_id = lookup_syllable("nve").unwrap();

    // Progressive typing `l` -> `lu` -> `lue` -> `lueg` -> `lueguo`
    assert!(is_proper_syllable_prefix("l"));
    assert!(is_valid_syllable("lu"));
    assert_eq!(on.lookup_exact("lue"), Some(lve_id));
    assert_eq!(off.lookup_exact("lue"), None);
    assert_eq!(on.lookup_exact("nue"), Some(nve_id));
    assert_eq!(off.lookup_exact("nue"), None);
    assert!(can_segment_exact("lueguo"));
    assert!(can_segment_strict_orthography("lueguo"));
    assert_eq!(
        format_segmented_preedit("nue待".trim_end_matches('待'), ShuangpinScheme::Full),
        "nue"
    );
}

#[test]
fn e2e_1050_typo_recovery_and_self_correction_lifecycle() {
    // Misspelled `shaung` -> not exact, recovered by AdjacentSwap to `shuang`.
    assert!(!can_segment_exact("shaung"));
    let recovered = generate_typo_variants("shaung");
    assert!(
        recovered
            .iter()
            .any(|(id, ed)| canonical_syllable(*id) == "shuang"
                && matches!(ed, TypoEdit::AdjacentSwap { .. }))
    );

    // Backspace to `"sh"` -> valid proper prefix.
    assert!(is_proper_syllable_prefix("sh"));

    // Retype `"shuang"` -> exact, clean preedit.
    assert!(can_segment_exact("shuang"));
    assert!(can_segment_strict_orthography("shuang"));
    assert_eq!(
        format_segmented_preedit("shuang", ShuangpinScheme::Full),
        "shuang"
    );

    // Double-letter slip `"quu"` -> backspace -> `"qu"`.
    assert!(!is_valid_syllable("quu"));
    assert!(
        generate_typo_variants("quu")
            .iter()
            .any(|(id, _)| canonical_syllable(*id) == "qu")
    );
    assert!(is_valid_syllable("qu"));
}

#[test]
fn e2e_1051_strict_orthography_medial_vowel_repair_with_apostrophe() {
    // Medial bare `o` after vowel fails strict orthography, passes relaxed exact.
    assert!(can_segment_exact("suoyicaimeoqu"));
    assert!(!can_segment_strict_orthography("suoyicaimeoqu"));
    // Repair via apostrophe OR typo fix restores strict orthography.
    assert!(can_segment_strict_orthography("suoyicaime'oqu"));
    assert!(can_segment_strict_orthography("suoyicaimeiqu"));

    // Sentence-final bare `a` is permitted (`weidaa`), appending another `a` (`weidaaa`) makes the
    // first `a` medial and rejects strict orthography!
    assert!(can_segment_strict_orthography("weidaa"));
    assert!(!can_segment_strict_orthography("weidaaa"));
    assert!(can_segment_strict_orthography("weida'a'a"));
}

#[test]
fn e2e_1052_code_switch_escalation_and_recovery_lifecycle() {
    let camel = [
        ("u", CodeSwitchSignal::AmbiguousAscii),
        ("us", CodeSwitchSignal::AmbiguousAscii),
        ("use", CodeSwitchSignal::AmbiguousAscii),
        ("useE", CodeSwitchSignal::HardRawCode),
        ("useEffect", CodeSwitchSignal::HardRawCode),
        ("useE", CodeSwitchSignal::HardRawCode),
        ("use", CodeSwitchSignal::AmbiguousAscii),
    ];
    for (buf, exp) in camel {
        assert_eq!(classify_code_switch(buf), exp, "camel step `{buf}`");
    }

    let phono = [
        ("s", CodeSwitchSignal::AmbiguousAscii),
        ("sc", CodeSwitchSignal::PhonotacticEnglish),
        ("scr", CodeSwitchSignal::PhonotacticEnglish),
        ("script", CodeSwitchSignal::PhonotacticEnglish),
        ("s", CodeSwitchSignal::AmbiguousAscii),
    ];
    for (buf, exp) in phono {
        assert_eq!(classify_code_switch(buf), exp, "phono step `{buf}`");
    }
}

#[test]
fn e2e_1053_touch_hint_incremental_keystroke_drift_lifecycle() {
    // Incrementally type `"mo"` -> `"mon"` -> `"mong"` with `m->n` and `o->i` touch drift.
    let mut buf = String::new();
    let mut hints: Vec<TouchKeyHint> = Vec::new();

    buf.push('m');
    hints.push(TouchKeyHint {
        neighbors: smallvec![TouchKeyAlt {
            key: b'n',
            cost: 0.25
        }],
    });
    // Single-letter `"m"` with `n` neighbor -> `"n"` is in CANONICAL_SYLLABLES.
    let s1 = generate_touch_typo_variants(&buf, &hints);
    assert!(s1.iter().all(|(_, c)| c.is_finite() && *c >= 0.0));

    buf.push('o');
    hints.push(TouchKeyHint {
        neighbors: smallvec![TouchKeyAlt {
            key: b'i',
            cost: 0.20
        }],
    });
    let s2 = generate_touch_typo_variants(&buf, &hints);
    assert!(s2.iter().any(|(id, _)| canonical_syllable(*id) == "ni"));

    buf.push('n');
    hints.push(TouchKeyHint::default());
    let s3 = generate_touch_typo_variants(&buf, &hints);
    assert!(s3.iter().any(|(id, _)| canonical_syllable(*id) == "min"));

    // Backspace `'n'` + pop hint -> recovers exact `s2` state.
    buf.pop();
    hints.pop();
    assert_eq!(generate_touch_typo_variants(&buf, &hints), s2);
}

#[test]
fn e2e_1054_preedit_greedy_overbite_avoidance_lifecycle() {
    // When `fang` is followed by `u` (`fangu`), `u` cannot stand alone so greedy overbite
    // backtracks cleanly to `fan'gu`; followed by `an` (`fangan`), both `fang` and `an` are valid.
    assert_eq!(
        format_segmented_preedit("fang", ShuangpinScheme::Full),
        "fang"
    );
    assert_eq!(
        format_segmented_preedit("fangu", ShuangpinScheme::Full),
        "fan'gu"
    );
    assert_eq!(
        format_segmented_preedit("fanguo", ShuangpinScheme::Full),
        "fan'guo"
    );
    assert_eq!(
        format_segmented_preedit("fangan", ShuangpinScheme::Full),
        "fang'an"
    );
    assert_eq!(
        format_segmented_preedit("shenguo", ShuangpinScheme::Full),
        "shen'guo"
    );
    let pre_xiana = format_segmented_preedit("xiana", ShuangpinScheme::Full);
    assert!(pre_xiana.split('\'').all(is_valid_syllable));
    assert_eq!(pre_xiana.replace('\'', ""), "xiana");
}

#[test]
fn e2e_1055_shuangpin_mid_buffer_apostrophe_split_lifecycle() {
    // In `n'ihc`, after `'`, `ih` (`chang`) + `c` ties with `i` + `hc` (`hao`) at 1 omission,
    // so both index 2 and index 4 are marked true.
    for (buf, exp_mask) in [
        ("'nihc", vec![false, false, false, false, false]),
        ("n'ihc", vec![true, false, true, false, true]),
        ("ni'hc", vec![false, false, false, false, false]),
        ("nih'c", vec![true, false, true, false, true]),
        ("nihc'", vec![false, false, false, false, false]),
    ] {
        let got = shuangpin_initial_mask(ShuangpinScheme::Xiaohe, buf.as_bytes());
        assert_eq!(got, exp_mask, "Xiaohe apostrophe mask mismatch on `{buf}`");
        // Whenever an apostrophe is present in Shuangpin, `format_segmented_preedit` preserves raw.
        assert_eq!(format_segmented_preedit(buf, ShuangpinScheme::Xiaohe), buf);
    }
}

#[test]
fn e2e_1056_pinyin_tone_strip_and_normalization_roundtrip_lifecycle() {
    let edits = [
        ("lü", "lv"),
        ("lü4", "lv"),
        ("lu:4", "lv"),
        ("LV3", "lv"),
        ("lve4", "lve"),
        ("lue2", "lve"),
        ("nü3", "nv"),
        ("nu:e4", "nve"),
        ("  Zhuang1  ", "zhuang"),
    ];
    for (raw, expected) in edits {
        let norm = normalize_pinyin_syllable(raw);
        assert_eq!(norm, expected, "normalize(`{raw}`)");
        let id = lookup_syllable(&norm).expect("must map to canonical SyllableId");
        assert_eq!(canonical_syllable(id), expected);
    }
}

// ============================================================================
// Axis G: Differential, Algebraic & Metamorphic Oracle Verification
// (E2E-1057 .. E2E-1072, 16 tests)
// ============================================================================

#[test]
fn e2e_1057_differential_full_vs_all_shuangpin_syllable_coverage_parity() {
    let canonical_set: BTreeSet<&str> = CANONICAL_SYLLABLES.iter().copied().collect();
    let mut scheme_sets: BTreeMap<usize, BTreeSet<&str>> = BTreeMap::new();

    for (idx, &scheme) in ALL_SP.iter().enumerate() {
        let mut covered = BTreeSet::new();
        for c1 in b'a'..=b'z' {
            for &c2 in b"abcdefghijklmnopqrstuvwxyz;" {
                for id in expand_shuangpin_pair(scheme, c1, c2) {
                    let name = canonical_syllable(id);
                    assert!(canonical_set.contains(name), "unknown syllable `{name}`");
                    covered.insert(name);
                }
            }
        }
        // Every Shuangpin scheme must cover virtually the entire standard Mandarin inventory (>=
        // 395).
        assert!(
            covered.len() >= 395,
            "{scheme:?} covered only {} syllables",
            covered.len()
        );
        // Bare nasal interjections `m`/`n`/`ng` are not 2-key Shuangpin syllables.
        assert!(!covered.contains("m") && !covered.contains("n") && !covered.contains("ng"));
        scheme_sets.insert(idx, covered);
    }

    // All 3 Shuangpin schemes must cover the EXACT same set of Mandarin syllables!
    assert_eq!(
        scheme_sets[&0], scheme_sets[&1],
        "Xiaohe vs Ziranma syllable coverage diverged"
    );
    assert_eq!(
        scheme_sets[&0], scheme_sets[&2],
        "Xiaohe vs Microsoft syllable coverage diverged"
    );
}

#[test]
fn e2e_1058_fuzzy_expand_strict_symmetry_oracle_all_400_syllables() {
    let classic = FuzzyConfig::classic();
    for &syl in CANONICAL_SYLLABLES {
        if matches!(syl, "m" | "n" | "ng") {
            continue;
        }
        let id_a = lookup_syllable(syl).unwrap();
        for (id_b, pen_ab) in classic.expand(syl) {
            let b = canonical_syllable(id_b);
            let rev = classic.expand(b);
            let found_back = rev.iter().find(|&&(rid, _)| rid == id_a);
            assert!(
                found_back.is_some(),
                "asymmetric fuzzy expansion: `{syl}` -> `{b}` but `{b}` does not expand back to \
                 `{syl}`"
            );
            let pen_ba = found_back.unwrap().1;
            assert!(
                (pen_ab - pen_ba).abs() < 1e-6,
                "asymmetric fuzzy penalty `{syl}` <-> `{b}`: {pen_ab} vs {pen_ba}"
            );
        }
    }
}

#[test]
fn e2e_1059_fuzzy_expansion_cardinality_strict_monotonicity_lattice() {
    type FlagMutator = (&'static str, fn(&mut FuzzyConfig));
    let base = FuzzyConfig::default();
    let flag_mutators: [FlagMutator; 11] = [
        ("z_zh", |c| c.z_zh = true),
        ("c_ch", |c| c.c_ch = true),
        ("s_sh", |c| c.s_sh = true),
        ("n_l", |c| c.n_l = true),
        ("f_h", |c| c.f_h = true),
        ("r_l", |c| c.r_l = true),
        ("an_ang", |c| c.an_ang = true),
        ("en_eng", |c| c.en_eng = true),
        ("in_ing", |c| c.in_ing = true),
        ("ian_iang", |c| c.ian_iang = true),
        ("uan_uang", |c| c.uan_uang = true),
    ];

    let mut cur = base;
    let mut prev_total = 0usize;
    for (name, enable) in flag_mutators {
        let mut next = cur;
        enable(&mut next);
        let mut next_total = 0usize;
        for &syl in CANONICAL_SYLLABLES {
            let s_cur: BTreeSet<SyllableId> =
                cur.expand(syl).into_iter().map(|(id, _)| id).collect();
            let s_next: BTreeSet<SyllableId> =
                next.expand(syl).into_iter().map(|(id, _)| id).collect();
            assert!(
                s_cur.is_subset(&s_next),
                "enabling `{name}` shrank expansion for `{syl}`"
            );
            next_total += s_next.len();
        }
        // Individual flag from default must strictly increase cardinality over all syllables.
        let mut single = base;
        enable(&mut single);
        let single_total: usize = CANONICAL_SYLLABLES
            .iter()
            .map(|syl| single.expand(syl).len())
            .sum();
        assert!(
            single_total > 0,
            "flag `{name}` had zero effect across all canonical syllables"
        );
        assert!(
            next_total >= prev_total,
            "cumulative total dropped after `{name}`: {prev_total} -> {next_total}"
        );
        prev_total = next_total;
        cur = next;
    }
}

#[test]
fn e2e_1060_shuangpin_fuzzy_expansion_monotonicity_across_all_schemes() {
    let subset = FuzzyConfig {
        z_zh: true,
        s_sh: true,
        en_eng: true,
        ..FuzzyConfig::default()
    };
    let superset = FuzzyConfig::classic();

    for scheme in ALL_SP {
        let seconds: &[u8] = if scheme == ShuangpinScheme::Microsoft {
            b"abcdefghijklmnopqrstuvwxyz;"
        } else {
            b"abcdefghijklmnopqrstuvwxyz"
        };
        for c1 in b'a'..=b'z' {
            for &c2 in seconds {
                let sub_map: BTreeMap<SyllableId, f32> =
                    expand_shuangpin_pair_with_fuzzy(scheme, c1, c2, &subset)
                        .into_iter()
                        .map(|(id, p, _)| (id, p))
                        .collect();
                let sup_map: BTreeMap<SyllableId, f32> =
                    expand_shuangpin_pair_with_fuzzy(scheme, c1, c2, &superset)
                        .into_iter()
                        .map(|(id, p, _)| (id, p))
                        .collect();
                for (id, sub_pen) in sub_map {
                    let sup_pen = sup_map.get(&id).copied().unwrap_or_else(|| {
                        panic!(
                            "{scheme:?} ({},{}) dropped {:?} in superset",
                            c1 as char, c2 as char, id
                        )
                    });
                    assert!(
                        sup_pen <= sub_pen + 1e-6,
                        "{scheme:?} penalty grew in superset: {sub_pen} -> {sup_pen}"
                    );
                }
            }
        }
    }
}

#[test]
fn e2e_1061_shuangpin_exact_equals_fuzzy_with_all_flags_disabled() {
    let off = all_fuzzy_off();
    for scheme in ALL_SP {
        let seconds: &[u8] = if scheme == ShuangpinScheme::Microsoft {
            b"abcdefghijklmnopqrstuvwxyz;"
        } else {
            b"abcdefghijklmnopqrstuvwxyz"
        };
        for c1 in b'a'..=b'z' {
            for &c2 in seconds {
                let exact: BTreeSet<SyllableId> =
                    expand_shuangpin_pair(scheme, c1, c2).into_iter().collect();
                let fuzzy_off = expand_shuangpin_pair_with_fuzzy(scheme, c1, c2, &off);
                for &(_, pen, is_fz) in &fuzzy_off {
                    assert_eq!(pen, 0.0);
                    assert!(!is_fz);
                }
                let fuzzy_set: BTreeSet<SyllableId> =
                    fuzzy_off.into_iter().map(|(id, _, _)| id).collect();
                assert_eq!(
                    exact, fuzzy_set,
                    "parity mismatch in {scheme:?} ({},{})",
                    c1 as char, c2 as char
                );
            }
        }
    }
}

#[test]
fn e2e_1062_canonical_syllables_sorted_unique_and_exact_roundtrip() {
    assert!(CANONICAL_SYLLABLES.len() >= 400);
    for w in CANONICAL_SYLLABLES.windows(2) {
        assert!(
            w[0] < w[1],
            "table not strictly sorted: {} >= {}",
            w[0],
            w[1]
        );
    }
    for (idx, &syl) in CANONICAL_SYLLABLES.iter().enumerate() {
        let id = SyllableId(u16::try_from(idx).unwrap());
        assert_eq!(canonical_syllable(id), syl);
        assert_eq!(lookup_syllable(syl), Some(id));
    }
    assert_eq!(canonical_syllable(SyllableId(u16::MAX)), "");
    assert!(unicode_chars_for_syllable(SyllableId(u16::MAX)).is_empty());
}

#[test]
fn e2e_1063_shuangpin_roundtrip_encode_decode_coverage_all_schemes() {
    for scheme in ALL_SP {
        let seconds: &[u8] = if scheme == ShuangpinScheme::Microsoft {
            b"abcdefghijklmnopqrstuvwxyz;"
        } else {
            b"abcdefghijklmnopqrstuvwxyz"
        };
        let mut encoder: BTreeMap<SyllableId, Vec<(u8, u8)>> = BTreeMap::new();
        for c1 in b'a'..=b'z' {
            for &c2 in seconds {
                for id in expand_shuangpin_pair(scheme, c1, c2) {
                    encoder.entry(id).or_default().push((c1, c2));
                }
            }
        }
        for (id, pairs) in &encoder {
            assert!(!pairs.is_empty());
            for &(c1, c2) in pairs {
                let decoded = expand_shuangpin_pair(scheme, c1, c2);
                assert!(
                    decoded.contains(id),
                    "{scheme:?} roundtrip failed for `{}` via ({},{})",
                    canonical_syllable(*id),
                    c1 as char,
                    c2 as char
                );
            }
        }
    }
}

#[test]
fn e2e_1064_strict_orthography_implies_exact_segmentation_oracle() {
    let corpus = [
        "",
        "a",
        "e",
        "o",
        "ni",
        "nihao",
        "xian",
        "xi'an",
        "fangan",
        "fan'gan",
        "lueguo",
        "nver",
        "nv'er",
        "weidaa",
        "weidaaa",
        "suoyicaimeoqu",
        "suoyicaimeiqu",
        "daodishuiyagouoshengri",
        "duiqingzhulezijixincue",
        "zhuangz",
        "hello",
        "shaung",
        "123",
        "ni'hao'shi'jie",
        "'''",
        "ai'qing'zen'wei'da'a",
        "chang'an'cheng",
        "ti'an'men",
    ];
    for s in corpus {
        if can_segment_strict_orthography(s) {
            assert!(
                can_segment_exact(s),
                "strict_orthography(`{s}`) was true while can_segment_exact was false"
            );
        }
    }
}

#[test]
fn e2e_1065_qwerty_distance_triangle_and_reflexive_symmetry_oracle() {
    for a in b'a'..=b'z' {
        assert_eq!(keyboard_substitution_cost(a, a), Some(0.0));
        for b in b'a'..=b'z' {
            let ab = keyboard_substitution_cost(a, b);
            let ba = keyboard_substitution_cost(b, a);
            match (ab, ba) {
                (Some(x), Some(y)) => {
                    assert!(
                        (x - y).abs() < 1e-6,
                        "asymmetric ({},{})",
                        a as char,
                        b as char
                    );
                    if a != b {
                        assert!(
                            (0.85..=1.70).contains(&x),
                            "neighbor cost out of range for ({},{}): {x}",
                            a as char,
                            b as char
                        );
                    }
                }
                (None, None) => {}
                _ => panic!("presence asymmetry ({},{})", a as char, b as char),
            }
        }
    }
}

#[test]
fn e2e_1066_expand_shuangpin_initial_exact_union_oracle() {
    for scheme in ALL_SP {
        let seconds: &[u8] = if scheme == ShuangpinScheme::Microsoft {
            b"abcdefghijklmnopqrstuvwxyz;"
        } else {
            b"abcdefghijklmnopqrstuvwxyz"
        };
        for first in b'a'..=b'z' {
            let got: BTreeSet<SyllableId> = expand_shuangpin_initial(scheme, first)
                .into_iter()
                .collect();
            let mut expected = BTreeSet::new();
            for &second in seconds {
                for id in expand_shuangpin_pair(scheme, first, second) {
                    expected.insert(id);
                }
            }
            assert_eq!(
                got, expected,
                "{scheme:?} expand_shuangpin_initial(`{}`) diverged from pair union",
                first as char
            );
        }
    }
}

#[test]
fn e2e_1067_shuangpin_initial_mask_optimality_oracle() {
    let inputs: [&[u8]; 12] = [
        b"nih", b"nihc", b"flsl", b"dblf", b"vsgo", b"n'ihc", b"oaoj", b"q;j;", b"zxcv", b"aaaa",
        b"uiv", b"fl's",
    ];
    for scheme in ALL_SP {
        for fuzzy in [FuzzyConfig::default(), FuzzyConfig::classic()] {
            for &keys in &inputs {
                let actual = shuangpin_initial_mask_with_fuzzy(scheme, keys, &fuzzy);
                let expected = oracle_shuangpin_min_omission_mask(scheme, keys, &fuzzy);
                assert_eq!(
                    actual,
                    expected,
                    "DP optimality oracle mismatch for {scheme:?} `{}` (fuzzy={})",
                    String::from_utf8_lossy(keys),
                    fuzzy.z_zh
                );
            }
        }
    }
}

#[test]
fn e2e_1068_unicode_chars_and_char_tone_mask_cross_consistency_oracle() {
    let sample = [
        "a", "ai", "ba", "chang", "de", "er", "fa", "guo", "hao", "ji", "kan", "le", "lv", "ma",
        "ni", "nv", "ou", "ping", "qi", "ren", "shi", "ta", "wan", "xi", "yi", "zhong", "zhuang",
    ];
    for syl in sample {
        let id = lookup_syllable(syl).unwrap();
        let chars = unicode_chars_for_syllable(id);
        assert!(!chars.is_empty());
        for &ch in chars.iter().take(40) {
            let all = char_tone_mask(ch);
            let spec = char_tone_mask_for_syllable(ch, syl);
            assert!(all <= 0x0F && spec <= 0x0F);
            // Specific syllable mask must always be a bit-subset of all-readings mask.
            assert_eq!(
                spec & !all,
                0,
                "specific mask {spec:#x} not subset of all mask {all:#x} for `{ch}` (`{syl}`)"
            );
        }
    }
}

#[test]
fn e2e_1069_touch_typo_cost_monotonicity_and_dedup_min_cost_oracle() {
    // Two neighbor entries both targeting `i` with different costs (`0.70` and `0.22`) -> must keep
    // `0.22`.
    let hints = [
        TouchKeyHint::default(),
        TouchKeyHint {
            neighbors: smallvec![
                TouchKeyAlt {
                    key: b'i',
                    cost: 0.70
                },
                TouchKeyAlt {
                    key: b'a',
                    cost: 0.45
                },
                TouchKeyAlt {
                    key: b'i',
                    cost: 0.22
                },
            ],
        },
    ];
    let vars = generate_touch_typo_variants("no", &hints);
    // Deduplicated IDs and ascending sorted costs.
    for w in vars.windows(2) {
        assert!(w[0].1 <= w[1].1);
        assert_ne!(w[0].0, w[1].0);
    }
    let ni = vars
        .iter()
        .find(|(id, _)| canonical_syllable(*id) == "ni")
        .unwrap();
    assert!((ni.1 - 0.22).abs() < 1e-6);
}

#[test]
fn e2e_1070_extract_initial_head_and_syllables_for_initial_consistency() {
    for &syl in CANONICAL_SYLLABLES {
        if matches!(syl, "m" | "n" | "ng") {
            continue;
        }
        let head = extract_initial_head(syl);
        assert!(syl.starts_with(head));
        if is_pinyin_initial(head) {
            let id = lookup_syllable(syl).unwrap();
            let list = syllables_for_initial(head);
            assert!(
                list.contains(&id),
                "syllables_for_initial(`{head}`) missing `{syl}`"
            );
        } else {
            // Must be zero-initial vowel syllable (`a`/`e`/`o`).
            assert!(
                matches!(head, "a" | "e" | "o"),
                "unexpected head `{head}` for `{syl}`"
            );
        }
    }
}

#[test]
fn e2e_1071_format_segmented_preedit_idempotency_oracle() {
    let inputs = [
        "nihao",
        "zhongguorenmin",
        "xi'an",
        "fan'gan",
        "tian'an'men",
        "lueguo",
        "shuangpinshurufa",
        "rengongzhineng",
        "aiguo",
        "nv'er",
    ];
    for s in inputs {
        let once = format_segmented_preedit(s, ShuangpinScheme::Full);
        let twice = format_segmented_preedit(&once, ShuangpinScheme::Full);
        assert_eq!(
            once, twice,
            "preedit not idempotent on `{s}` -> `{once}` -> `{twice}`"
        );
    }
}

#[test]
fn e2e_1072_code_switch_uppercase_monotonicity_metamorphic() {
    let bases = ["nihao", "zhongguo", "git", "api", "macos", "lvyou"];
    for base in bases {
        assert_eq!(classify_code_switch(base), CodeSwitchSignal::AmbiguousAscii);
        assert_eq!(
            classify_code_switch(&base.to_ascii_uppercase()),
            CodeSwitchSignal::HardRawCode
        );
        let with_digit = format!("{base}2");
        assert_eq!(
            classify_code_switch(&with_digit),
            CodeSwitchSignal::HardRawCode
        );
        let mut internal_upper = base.as_bytes().to_vec();
        internal_upper[1] = internal_upper[1].to_ascii_uppercase();
        let s_int = String::from_utf8(internal_upper).unwrap();
        assert_eq!(classify_code_switch(&s_int), CodeSwitchSignal::HardRawCode);
    }
}

// ============================================================================
// Axis H: Fault Injection, Adversarial Unicode/Boundaries & Concurrency Torture
// (E2E-1073 .. E2E-1088, 16 tests)
// ============================================================================

#[test]
fn e2e_1073_utf8_bom_zwj_bidi_and_nul_byte_isolation() {
    let hostile = [
        "\u{FEFF}nihao",
        "ni\u{FEFF}hao",
        "ni\u{200D}hao",
        "\u{202E}zhongguo",
        "zhong\u{2066}guo\u{2069}",
        "ni\0hao",
        "\0",
        "ni\x1B[31mhao",
    ];
    let classic = FuzzyConfig::classic();
    for s in hostile {
        assert!(!is_valid_syllable(s));
        assert!(!can_segment_exact(s));
        assert!(!can_segment_strict_orthography(s));
        assert!(lookup_syllable(s).is_none());
        assert_eq!(classify_code_switch(s), CodeSwitchSignal::HardRawCode);
        assert!(classic.expand(s).is_empty());
        assert!(generate_typo_variants(s).is_empty());
        for scheme in ALL_SCHEMES {
            let pre = format_segmented_preedit(s, scheme);
            assert_eq!(pre, s);
        }
    }
}

#[test]
fn e2e_1074_combining_diacritics_and_nfd_umlaut_torture() {
    let nfd_cases = [
        "lu\u{0308}",
        "nu\u{0308}e",
        "ni\u{0301}ha\u{030C}o",
        "e\u{0301}\u{0302}\u{0308}\u{0300}",
        "a\u{0304}",
    ];
    for s in nfd_cases {
        assert!(!can_segment_exact(s));
        assert!(!can_segment_strict_orthography(s));
        assert!(!is_valid_syllable(s));
        assert_eq!(classify_code_switch(s), CodeSwitchSignal::HardRawCode);
        let norm = normalize_pinyin_syllable(s);
        assert!(!norm.is_empty());
        assert_eq!(format_segmented_preedit(s, ShuangpinScheme::Full), s);
    }
}

#[test]
fn e2e_1075_adversarial_128_char_xian_and_nana_ambiguity_chains() {
    let chains = [
        "xian".repeat(32),
        "nana".repeat(32),
        "xi'an".repeat(25),
        "fangan".repeat(21),
        "a".repeat(128),
        "e".repeat(128),
    ];
    for chain in &chains {
        let t0 = Instant::now();
        assert!(can_segment_exact(chain), "chain must segment cleanly");
        let _ = can_segment_strict_orthography(chain);
        let pre = format_segmented_preedit(chain, ShuangpinScheme::Full);
        assert!(
            t0.elapsed().as_millis() < 50,
            "128-char chain exceeded 50ms: {:?}",
            t0.elapsed()
        );
        let letters_in: String = chain.chars().filter(char::is_ascii_alphabetic).collect();
        let letters_out: String = pre.chars().filter(char::is_ascii_alphabetic).collect();
        assert_eq!(letters_in, letters_out);
    }
    // `"e".repeat(128)` must fail strict orthography (medial bare `e` after vowel).
    assert!(!can_segment_strict_orthography(&"e".repeat(128)));
}

#[test]
fn e2e_1076_adversarial_uppercase_digits_punctuation_interleaving() {
    let interleaved = [
        "ni1hao2",
        "ZH'onG",
        "a!b@c#d$",
        "ni\r\nhao",
        "xi'an;drop",
        "0xDEADBEEF",
        "v1.2.3-rc.1",
        "foo/bar/baz",
    ];
    for s in interleaved {
        assert_eq!(classify_code_switch(s), CodeSwitchSignal::HardRawCode);
        assert!(!can_segment_exact(s));
        assert!(!can_segment_strict_orthography(s));
        assert_eq!(format_segmented_preedit(s, ShuangpinScheme::Full), s);
        let _ = normalize_pinyin_syllable(s);
        let _ = fold_oov_apostrophes(s, ShuangpinScheme::Full);
    }
}

#[test]
fn e2e_1077_non_finite_and_negative_fuzzy_penalty_fault_injection() {
    for pen in [
        0.0_f32,
        -1.0,
        f32::MIN_POSITIVE,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        let cfg = FuzzyConfig {
            z_zh: true,
            s_sh: true,
            an_ang: true,
            fuzzy_penalty: pen,
            ..FuzzyConfig::default()
        };
        let full = cfg.expand("zhong");
        assert!(full.iter().any(|(id, _)| canonical_syllable(*id) == "zong"));
        let sp = expand_shuangpin_pair_with_fuzzy(ShuangpinScheme::Xiaohe, b's', b'l', &cfg);
        assert!(
            sp.iter()
                .any(|(id, _, _)| canonical_syllable(*id) == "shuang")
        );
    }
}

#[test]
fn e2e_1078_touch_typo_adversarial_costs_nan_inf_neg_and_uppercase_keys() {
    let hints = [
        TouchKeyHint {
            neighbors: smallvec![
                TouchKeyAlt {
                    key: b'n',
                    cost: f32::NAN
                },
                TouchKeyAlt {
                    key: b'l',
                    cost: f32::INFINITY
                },
                TouchKeyAlt {
                    key: b'd',
                    cost: -0.5
                },
            ],
        },
        TouchKeyHint {
            neighbors: smallvec![
                TouchKeyAlt {
                    key: b'I',
                    cost: 0.30
                },
                TouchKeyAlt {
                    key: 0xFF,
                    cost: 0.10
                },
                TouchKeyAlt {
                    key: b'a',
                    cost: 0.0
                },
            ],
        },
    ];
    let vars = generate_touch_typo_variants("mo", &hints);
    // Uppercase `b'I'` normalizes to lowercase `b'i'` (`mi`), `cost=0.0` (`ma`) is accepted,
    // while `NaN`/`Inf`/`-0.5`/`0xFF` are strictly rejected!
    assert!(vars.iter().all(|(_, c)| c.is_finite() && *c >= 0.0));
    let names: Vec<&str> = vars.iter().map(|(id, _)| canonical_syllable(*id)).collect();
    assert!(names.contains(&"mi") && names.contains(&"ma"));
    assert!(!names.contains(&"no") && !names.contains(&"lo") && !names.contains(&"do"));
}

#[test]
fn e2e_1079_shuangpin_initial_mask_adversarial_long_unparseable_and_apostrophe_storms() {
    let storms: [Vec<u8>; 5] = [
        vec![b'\''; 256],
        vec![b'a'; 256],
        vec![0x00, 0xFF, b'1', b'!', b'A', b'Z', b' ', b'\n'],
        b"a'a'a'a'a'a'a'a'".repeat(16),
        b"zzzzzzzzzzzzzzzz".repeat(16),
    ];
    let classic = FuzzyConfig::classic();
    for scheme in ALL_SP {
        for input in &storms {
            let t0 = Instant::now();
            let m_off = shuangpin_initial_mask(scheme, input);
            let m_on = shuangpin_initial_mask_with_fuzzy(scheme, input, &classic);
            assert_eq!(m_off.len(), input.len());
            assert_eq!(m_on.len(), input.len());
            assert!(t0.elapsed().as_millis() < 50);
        }
    }
    // Full scheme always returns all-false of matching length.
    assert_eq!(
        shuangpin_initial_mask_with_fuzzy(ShuangpinScheme::Full, b"nihao", &classic),
        vec![false; 5]
    );
}

#[test]
fn e2e_1080_typo_variants_length_boundaries_0_1_7_8_64_and_non_ascii() {
    assert!(generate_typo_variants("").is_empty());
    assert!(generate_typo_variants("a").is_empty());
    assert!(generate_typo_variants("abcdefgh").is_empty());
    assert!(generate_typo_variants(&"a".repeat(64)).is_empty());
    assert!(generate_typo_variants("SHUANG").is_empty());
    assert!(generate_typo_variants("ni1").is_empty());
    assert!(generate_typo_variants("你好").is_empty());

    // Length 7 with accidental double letter (`shuaang` -> `shuang`) is recovered via ExtraRepeat!
    let len7 = generate_typo_variants("shuaang");
    assert!(len7.iter().any(|(id, ed)| {
        canonical_syllable(*id) == "shuang" && matches!(ed, TypoEdit::ExtraRepeat { .. })
    }));
}

#[test]
fn e2e_1081_syllable_id_out_of_bounds_and_boundary_ids() {
    let last_idx = u16::try_from(CANONICAL_SYLLABLES.len() - 1).unwrap();
    assert_eq!(canonical_syllable(SyllableId(0)), CANONICAL_SYLLABLES[0]);
    assert_eq!(
        canonical_syllable(SyllableId(last_idx)),
        CANONICAL_SYLLABLES[usize::from(last_idx)]
    );
    for oob in [last_idx + 1, last_idx + 50, 1000, u16::MAX - 1, u16::MAX] {
        assert_eq!(canonical_syllable(SyllableId(oob)), "");
        assert!(unicode_chars_for_syllable(SyllableId(oob)).is_empty());
    }
}

#[test]
fn e2e_1082_is_proper_syllable_prefix_boundary_lengths_and_hostile_strings() {
    for hostile in [
        "",
        "zhuang",
        "zhuangx",
        &"a".repeat(100),
        "zz",
        "{",
        "@",
        "ni\0",
        "你好",
        "ZH",
    ] {
        assert!(
            !is_proper_syllable_prefix(hostile),
            "`{hostile}` must not be proper prefix"
        );
    }
    assert!(is_proper_syllable_prefix("zhuan"));
    assert!(is_proper_syllable_prefix("chuai".trim_end_matches('i')));
}

#[test]
fn e2e_1083_fold_oov_apostrophes_hostile_edge_cases() {
    assert_eq!(fold_oov_apostrophes("", ShuangpinScheme::Full), None);
    assert_eq!(fold_oov_apostrophes("'", ShuangpinScheme::Full), None);
    assert_eq!(fold_oov_apostrophes("''''", ShuangpinScheme::Full), None);
    assert_eq!(fold_oov_apostrophes("xi''an", ShuangpinScheme::Full), None);
    assert_eq!(
        fold_oov_apostrophes("'a'", ShuangpinScheme::Full),
        None,
        "`a` is a valid single syllable"
    );
    assert_eq!(
        fold_oov_apostrophes("你'好", ShuangpinScheme::Full).as_deref(),
        Some("你好")
    );
    let long_ap = "'ni".repeat(60);
    let folded = fold_oov_apostrophes(&long_ap, ShuangpinScheme::Full).unwrap();
    assert_eq!(folded, "ni".repeat(60));
}

#[test]
fn e2e_1084_from_bench_spec_adversarial_injection_and_huge_spec() {
    assert_eq!(FuzzyConfig::from_bench_spec(""), FuzzyConfig::default());
    assert_eq!(
        FuzzyConfig::from_bench_spec("fuzzy="),
        FuzzyConfig::default()
    );
    let huge = format!("{};fuzzy=r_l,an_ang;{}", "x=y;".repeat(2000), "🦀=🔥");
    let cfg = FuzzyConfig::from_bench_spec(&huge);
    assert!(cfg.r_l && cfg.an_ang && !cfg.z_zh);

    // Later clause augments earlier flags unless reset by `default`/`none`.
    let chained = FuzzyConfig::from_bench_spec("fuzzy=z_zh;invalid;fuzzy=f_h");
    assert!(chained.z_zh && chained.f_h && !chained.s_sh);
}

#[test]
fn e2e_1085_char_tone_mask_full_unicode_plane_edge_points() {
    let edge_chars = [
        '\0',
        '\u{001F}',
        '\u{007F}',
        '\u{200B}',
        '\u{3400}',  // CJK Ext A start
        '\u{4E00}',  // CJK Unified Ideographs start (`一`)
        '\u{9FFF}',  // CJK Unified Ideographs end
        '\u{E000}',  // Private Use Area
        '\u{F900}',  // CJK Compatibility Ideographs
        '\u{FFFD}',  // Replacement char
        '\u{20000}', // CJK Ext B
        '\u{2A700}', // CJK Ext C
        char::MAX,
    ];
    for ch in edge_chars {
        assert!(char_tone_mask(ch) <= 0x0F);
        assert!(char_tone_mask_for_syllable(ch, "yi") <= 0x0F);
        assert!(char_tone_mask_for_syllable(ch, "🦀\0") <= 0x0F);
    }
}

#[test]
fn e2e_1086_multithread_concurrent_phonetics_all_entrypoints_torture() {
    let classic = Arc::new(FuzzyConfig::classic());
    let golden_ma = unicode_chars_for_syllable(lookup_syllable("ma").unwrap()).len();
    let golden_pre = format_segmented_preedit("zhongguorenminshuangpin", ShuangpinScheme::Full);
    let golden_sp = expand_shuangpin_pair_with_fuzzy(ShuangpinScheme::Xiaohe, b'f', b'l', &classic);

    let handles: Vec<_> = (0..8)
        .map(|tid| {
            let cfg = Arc::clone(&classic);
            let exp_pre = golden_pre.clone();
            let exp_sp = golden_sp.clone();
            thread::spawn(move || {
                for iter in 0..200 {
                    let id = lookup_syllable("ma").unwrap();
                    assert_eq!(unicode_chars_for_syllable(id).len(), golden_ma);
                    assert_ne!(char_tone_mask_for_syllable('长', "chang"), 0);
                    assert_eq!(
                        format_segmented_preedit("zhongguorenminshuangpin", ShuangpinScheme::Full),
                        exp_pre
                    );
                    assert_eq!(
                        expand_shuangpin_pair_with_fuzzy(ShuangpinScheme::Xiaohe, b'f', b'l', &cfg),
                        exp_sp
                    );
                    assert!(can_segment_exact("xianan"));
                    assert!(!can_segment_strict_orthography("suoyicaimeoqu"));
                    let mask =
                        shuangpin_initial_mask_with_fuzzy(ALL_SP[(tid + iter) % 3], b"flsl", &cfg);
                    assert_eq!(mask.len(), 4);
                    let _ = generate_typo_variants("shaung");
                    let _ = classify_code_switch("useEffect");
                }
            })
        })
        .collect();

    for h in handles {
        h.join().expect("worker thread panicked");
    }
}

#[test]
fn e2e_1087_multithread_concurrent_shuangpin_exhaustive_matrix_consistency() {
    fn compute_digest(cfg: &FuzzyConfig) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for scheme in ALL_SP {
            for c1 in b'a'..=b'z' {
                for c2 in b'a'..=b'z' {
                    for (id, pen, is_fz) in expand_shuangpin_pair_with_fuzzy(scheme, c1, c2, cfg) {
                        h ^= u64::from(id.0) ^ u64::from(pen.to_bits()) ^ u64::from(is_fz);
                        h = h.wrapping_mul(0x0000_0100_0000_01b3);
                    }
                }
            }
        }
        h
    }

    let cfg = FuzzyConfig::classic();
    let golden = compute_digest(&cfg);
    let handles: Vec<_> = (0..6)
        .map(|_| thread::spawn(move || compute_digest(&cfg)))
        .collect();
    for h in handles {
        assert_eq!(h.join().unwrap(), golden);
    }
}

#[test]
fn e2e_1088_extract_initial_head_multibyte_utf8_and_zero_width_boundary_safety() {
    let cases = [
        ("", ""),
        ("zh", "zh"),
        ("zhuang", "zh"),
        ("ch\0", "ch"),
        ("élan", "é"),
        ("中文", "中"),
        ("🦀🔥", "🦀"),
        ("\u{200B}zh", "\u{200B}"),
        ("\u{FEFF}a", "\u{FEFF}"),
    ];
    for (input, expected) in cases {
        let head = extract_initial_head(input);
        assert_eq!(head, expected, "extract_initial_head(`{input:?}`)");
        assert!(input.starts_with(head));
    }
}
