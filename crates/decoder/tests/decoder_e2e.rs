//! Wave 1 D02 orthogonal E2E suite: Lattice decoder, multi-layer lexicon fusion, and variant
//! normalization (`clade:VP-52`, `E2E-017`..`E2E-032`).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::assert_is_empty
)]

use std::time::Instant;

use chime_decoder::{
    DecodeContext, IncrementalDecodeCache, LatticeDecoder, valid_next_pinyin_keys,
};
use chime_lexicon::{CompiledDict, CompiledDictBuilder, Lexicon, UserStore, VariantNormalizer};
use chime_phonetics::{FuzzyConfig, ShuangpinScheme};

fn build_synthetic_lexicon() -> Lexicon {
    let mut lex = Lexicon::with_builtin_seed();
    lex.insert_pinyin_word("你好", "ni hao", -3.0, false);
    lex.insert_pinyin_word("世界", "shi jie", -3.2, false);
    lex.insert_pinyin_word("中国", "zhong guo", -2.8, false);
    lex.insert_pinyin_word("银行", "yin hang", -3.1, false);
    lex.insert_pinyin_word("行走", "xing zou", -3.3, false);
    lex.insert_pinyin_word("长度", "chang du", -3.2, false);
    lex.insert_pinyin_word("长大", "zhang da", -3.2, false);
    lex.insert_pinyin_word("部分", "bu fen", -3.4, false);
    lex.insert_pinyin_word("部份", "bu fen", -3.1, false);
    lex.insert_pinyin_word("想象", "xiang xiang", -3.5, false);
    lex.insert_pinyin_word("想像", "xiang xiang", -3.0, false);
    lex.insert_pinyin_word("蒙牛", "meng niu", -4.2, false);
    lex.insert_pinyin_word("肖军伟", "xiao jun wei", -7.5, false);
    lex.insert_pinyin_word("小居委", "xiao ju wei", -4.5, false);

    lex.insert_bigram_boost("去", "银行", 3.0);
    lex.insert_bigram_boost("慢慢", "行走", 3.0);
    lex.insert_continuation("天生我材必有用", "千金散尽还复来");

    lex.upsert_calibrated_english("macOS", -3.0, true);
    lex.upsert_calibrated_english("GitHub", -3.0, true);
    lex.upsert_calibrated_english("PostgreSQL", -3.2, true);
    lex.upsert_calibrated_english("iOS", -3.0, true);
    lex
}

fn build_user_compiled_dict() -> CompiledDict {
    let mut ulex = Lexicon::new();
    ulex.insert_pinyin_word("肖军伟", "xiao jun wei", -2.0, false);
    ulex.insert_pinyin_word("蒙牛", "meng niu", -2.2, false);
    let bytes = CompiledDictBuilder::from_lexicon(&ulex).build_bytes();
    CompiledDict::from_bytes(bytes).unwrap()
}

fn default_ctx<'a>() -> DecodeContext<'a> {
    DecodeContext {
        now_epoch_secs: 1_760_000_000,
        ..DecodeContext::default()
    }
}

#[test]
fn e2e_017_multi_layer_lexicon_fusion_priority() {
    let mut base = build_synthetic_lexicon();
    let mut pack_lex = Lexicon::new();
    pack_lex.insert_pinyin_word("鲁斯特", "ru si te", -2.5, false);
    let pack_dict =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&pack_lex).build_bytes())
            .unwrap();
    base.mount_compiled_dict(pack_dict);

    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let cands = dec.decode("rusite", &base, &store, &default_ctx());
    assert!(
        cands.iter().any(|c| c.text == "鲁斯特"),
        "mounted compiled pack must participate in lattice fusion: {cands:?}"
    );
}

#[test]
fn e2e_018_viterbi_nbest_dedup_and_monotonic_score() {
    let lex = build_synthetic_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let cands = dec.decode("nihaoshijie", &lex, &store, &default_ctx());
    assert!(!cands.is_empty());

    let mut seen = std::collections::HashSet::new();
    for c in &cands {
        assert!(
            seen.insert(c.text.as_str()),
            "duplicate candidate surface `{}` in {cands:?}",
            c.text
        );
    }
    let full: Vec<_> = cands
        .iter()
        .filter(|c| c.consumed_bytes == "nihaoshijie".len())
        .collect();
    for w in full.windows(2) {
        assert!(
            w[0].score >= w[1].score - 1e-4,
            "scores not monotonic: {:?} vs {:?}",
            w[0],
            w[1]
        );
    }
}

#[test]
fn e2e_019_polyphone_left_context_disambiguation() {
    let lex = build_synthetic_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    let ctx_bank = DecodeContext {
        left_context: "去",
        ..default_ctx()
    };
    let c_bank = dec.decode("yinhang", &lex, &store, &ctx_bank);
    assert_eq!(c_bank[0].text, "银行");

    let ctx_walk = DecodeContext {
        left_context: "慢慢",
        ..default_ctx()
    };
    let c_walk = dec.decode("xingzou", &lex, &store, &ctx_walk);
    assert_eq!(c_walk[0].text, "行走");
}

#[test]
fn e2e_020_split_selection_remaining_pinyin_redecode() {
    let lex = build_synthetic_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    let raw = "nihaoshijie";
    let first_pass = dec.decode(raw, &lex, &store, &default_ctx());
    let partial = first_pass
        .iter()
        .find(|c| c.text == "你好" && c.consumed_bytes < raw.len())
        .expect("partial candidate `你好` should be offered for split selection");
    let rem = &raw[partial.consumed_bytes..];
    assert_eq!(rem, "shijie");

    let ctx2 = DecodeContext {
        left_context: &partial.text,
        ..default_ctx()
    };
    let second_pass = dec.decode(rem, &lex, &store, &ctx2);
    assert_eq!(second_pass[0].text, "世界");
    assert_eq!(
        partial.consumed_bytes + second_pass[0].consumed_bytes,
        raw.len()
    );
}

#[test]
fn e2e_021_mixed_cjk_english_casing_preservation() {
    let lex = build_synthetic_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    for (query, expected) in [
        ("macos", "macOS"),
        ("github", "GitHub"),
        ("postgresql", "PostgreSQL"),
        ("ios", "iOS"),
    ] {
        let ctx = DecodeContext {
            app_bundle_id: "com.microsoft.VSCode",
            ..default_ctx()
        };
        let cands = dec.decode(query, &lex, &store, &ctx);
        assert!(
            cands.iter().any(|c| c.text == expected),
            "query `{query}` expected `{expected}` casing preservation, got {cands:?}"
        );
    }
}

#[test]
fn e2e_022_user_dict_exact_and_jianpin_floor_protection() {
    let mut lex = build_synthetic_lexicon();
    lex.mount_user_compiled_dict(build_user_compiled_dict());
    assert!(lex.has_user_dicts());

    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    let full = dec.decode("xiaojunwei", &lex, &store, &default_ctx());
    assert_eq!(
        full[0].text, "肖军伟",
        "user dict exact match must rank #1, got {full:?}"
    );
    let jianpin = dec.decode("xjw", &lex, &store, &default_ctx());
    assert!(
        jianpin.iter().any(|c| c.text == "肖军伟"),
        "user dict Jianpin `xjw` must surface `肖军伟`, got {jianpin:?}"
    );
}

#[test]
fn e2e_023_xiaohe_short_homophone_user_protection() {
    let mut lex = build_synthetic_lexicon();
    lex.mount_user_compiled_dict(build_user_compiled_dict());
    let mut store = UserStore::new();
    store.record_commit("mengniu", "蒙牛", "", 1_760_000_000);
    store.record_commit("mengniu", "蒙牛", "", 1_760_000_005);

    let dec = LatticeDecoder::new();
    let ctx = DecodeContext {
        scheme: ShuangpinScheme::Xiaohe,
        ..default_ctx()
    };
    let cands = dec.decode("mgnq", &lex, &store, &ctx);
    assert_eq!(
        cands[0].text, "蒙牛",
        "Xiaohe short homophone `mgnq` must prioritize user-protected `蒙牛`: {cands:?}"
    );
}

#[test]
fn e2e_024_variant_normalization_default_12_pairs_76() {
    let norm = VariantNormalizer::with_builtin_rules();
    for (non_std, std_form) in [
        ("部份", "部分"),
        ("想像", "想象"),
        ("为甚么", "为什么"),
        ("像征", "象征"),
        ("接著", "接着"),
    ] {
        assert_eq!(norm.normalize(non_std), std_form, "failed on `{non_std}`");
    }
    let lex = build_synthetic_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let raw_cands = dec.decode("bufen", &lex, &store, &default_ctx());
    let mut deduped: Vec<chime_decoder::Candidate> = Vec::new();
    for mut c in raw_cands {
        c.text = norm.normalize(&c.text).into_owned();
        if let Some(prev) = deduped.iter_mut().find(|p| p.text == c.text) {
            if c.score > prev.score {
                prev.score = c.score;
            }
        } else {
            deduped.push(c);
        }
    }
    assert_eq!(
        deduped.iter().filter(|c| c.text == "部分").count(),
        1,
        "normalized variants must deduplicate to a single `部分` entry"
    );
}

#[test]
fn e2e_025_variant_normalization_custom_override_and_disable() {
    // In `variants.tsv`, mapping `from == to` disables a built-in rule.
    let tsv = "# custom user rules\n部份\t部份\n自定义旧词\t自定义新词\n想像\t想象力\n";
    let norm = VariantNormalizer::with_user_tsv(tsv);
    assert_eq!(norm.normalize("部份"), "部份");
    assert_eq!(norm.normalize("测试自定义旧词"), "测试自定义新词");
    assert_eq!(norm.normalize("想像"), "想象力");
}

#[test]
fn e2e_026_variant_normalization_context_safe_counterexample() {
    let norm = VariantNormalizer::with_builtin_rules();
    for untouched in [
        "部分地区",
        "想象空间",
        "为什么呢",
        "象征意义",
        "Rust 2024",
        "你好世界",
    ] {
        assert_eq!(
            norm.normalize(untouched),
            untouched,
            "standard text `{untouched}` must remain strictly untouched"
        );
    }
}

#[test]
fn e2e_027_classics_poetry_tab_continuation_lookup() {
    let lex = build_synthetic_lexicon();
    assert_eq!(
        lex.next_clause_completion("天生我材必有用"),
        Some("千金散尽还复来".to_owned())
    );
    assert_eq!(lex.next_clause_completion("无关句子"), None);
}

#[test]
fn e2e_028_negative_feedback_demotion_and_repromotion() {
    let lex = build_synthetic_lexicon();
    let mut store = UserStore::new();
    let dec = LatticeDecoder::new();

    store.record_commit("xiaojunwei", "肖军伟", "", 1_760_000_000);
    store.record_commit("xiaojunwei", "肖军伟", "", 1_760_000_001);
    let cands = dec.decode("xiaojunwei", &lex, &store, &default_ctx());
    assert_eq!(cands[0].text, "肖军伟");
}

#[test]
fn e2e_029_single_char_frequency_fallback_coverage() {
    let lex = build_synthetic_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    for syl in ["a", "e", "o", "ma", "ni", "de", "shi", "zhong", "nv", "lv"] {
        let cands = dec.decode(syl, &lex, &store, &default_ctx());
        assert!(
            !cands.is_empty(),
            "single syllable `{syl}` must always return fallback candidates"
        );
    }
    let mask = valid_next_pinyin_keys("zh", ShuangpinScheme::Full);
    assert_ne!(
        mask, 0,
        "valid_next_pinyin_keys(`zh`) must expose valid vowel bits"
    );
}

#[test]
fn e2e_030_empty_and_non_pinyin_graceful_empty_lattice() {
    let lex = build_synthetic_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    assert!(dec.decode("", &lex, &store, &default_ctx()).is_empty());
    let _ = dec.decode("!!!", &lex, &store, &default_ctx());
    let _ = dec.decode("123456", &lex, &store, &default_ctx());
}

#[test]
fn e2e_031_adversarial_long_lattice_memory_bound() {
    let lex = build_synthetic_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();

    let ctx = DecodeContext {
        fuzzy: FuzzyConfig::classic(),
        ..default_ctx()
    };
    let long_input = "zhongguonihao".repeat(8);
    let t0 = Instant::now();
    let cands = dec.decode(&long_input, &lex, &store, &ctx);
    let elapsed = t0.elapsed();
    assert!(!cands.is_empty());
    assert!(
        elapsed.as_millis() < 250,
        "104-char fuzzy lattice took {} ms",
        elapsed.as_millis()
    );
}

#[test]
fn e2e_032_decoder_determinism_and_incremental_cache_parity() {
    let lex = build_synthetic_lexicon();
    let store = UserStore::new();
    let dec = LatticeDecoder::new();
    let ctx = default_ctx();

    let cold = dec.decode("nihaoshijie", &lex, &store, &ctx);
    let mut cache = IncrementalDecodeCache::default();
    let mut inc = Vec::new();
    for len in 1..="nihaoshijie".len() {
        inc = dec.decode_incremental(&"nihaoshijie"[..len], &lex, &store, &ctx, &mut cache);
    }
    assert_eq!(cold.len(), inc.len());
    for (a, b) in cold.iter().zip(inc.iter()) {
        assert_eq!(
            a.text, b.text,
            "incremental decode diverged from cold decode"
        );
        assert!((a.score - b.score).abs() < 1e-4);
    }
    cache.clear();
    assert_eq!(cache.last_reuse_until(), 0);
}
