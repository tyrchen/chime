//! Batch 2A D05 deep orthogonal E2E suite: exhaustive 4-axis `.imedict` binary format, English
//! typo correction (`EnglishEditKind` all 6 kinds), multi-layer priority, third-party importers,
//! differential mem-vs-mmap parity, and header-field overflow & fuzz guards (`clade:VP-54`,
//! `E2E-449`..`E2E-496`, 48 tests).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::similar_names,
    clippy::assert_is_empty
)]

use std::collections::HashMap;

use chime_lexicon::{
    CompiledDict, CompiledDictBuilder, EnglishEditKind, Lexicon, LexiconError,
    annotate_chinese_word, decode_dict_text_bytes, import_macos_text_replacements,
    parse_bdict_bytes, parse_rime_dict_yaml, parse_scel_bytes, parse_tsv_dict,
};
use chime_phonetics::{ShuangpinScheme, SyllableId, lookup_syllable};
use rusqlite::Connection;
use smallvec::SmallVec;

fn syls(parts: &[&str]) -> SmallVec<[SyllableId; 4]> {
    parts.iter().map(|s| lookup_syllable(s).unwrap()).collect()
}

fn rich_lex() -> Lexicon {
    let mut lex = Lexicon::new();
    for (w, py, lp, tech) in [
        ("你好", "ni hao", -2.0, false),
        ("拟好", "ni hao", -4.5, false),
        ("霓好", "ni hao", -5.2, false),
        ("人工智能", "ren gong zhi neng", -2.1, true),
        ("人工", "ren gong", -2.4, true),
        ("智能", "zhi neng", -2.3, true),
        ("瘦金体", "shou jin ti", -2.8, false),
        ("兰亭序", "lan ting xu", -2.9, false),
        ("编译器", "bian yi qi", -2.5, true),
        ("向量化", "xiang liang hua", -2.7, true),
    ] {
        lex.insert_pinyin_word(w, py, lp, tech);
    }
    for (en, lp, tech) in [
        ("Kubernetes", -2.2, true),
        ("PostgreSQL", -2.3, true),
        ("GitHub", -2.0, true),
        ("receive", -2.4, false),
        ("review", -2.2, false),
        ("until", -2.3, false),
        ("commit", -2.1, true),
        ("truly", -2.5, false),
        ("separate", -2.4, false),
        ("environment", -2.3, true),
        ("tomorrow", -2.2, false),
    ] {
        lex.insert_english_term(en, lp, tech);
    }
    lex.insert_bigram_boost("人工", "智能", 3.1);
    lex.insert_bigram_boost("宋徽宗", "瘦金体", 2.9);
    lex.insert_trigram_boost("今天", "天气", "很好", 2.4);
    lex.insert_continuation("床前明月光", "疑是地上霜");
    lex.insert_continuation("春眠不觉晓", "处处闻啼鸟");
    lex
}

// ============================================================================
// Axis A: Query APIs, English Edit Kinds & Importers Depth (E2E-449 .. E2E-460)
// ============================================================================

#[test]
fn e2e_449_compiled_dict_exact_and_surface_log_prob_lookup() {
    let dict =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&rich_lex()).build_bytes())
            .unwrap();
    let mut out = Vec::new();
    dict.lookup_exact_into(&syls(&["ni", "hao"]), 10, &mut out);
    assert_eq!(out.len(), 3);
    assert_eq!(out[0].surface, "你好");

    let lp = dict
        .lookup_exact_surface_log_prob(&syls(&["ni", "hao"]), "拟好")
        .unwrap();
    assert!((lp - (-4.5)).abs() < 1e-3);
    assert!(
        dict.lookup_exact_surface_log_prob(&syls(&["ni", "hao"]), "不存在")
            .is_none()
    );
}

#[test]
fn e2e_450_compiled_dict_skeleton_and_prefix_completion() {
    let dict =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&rich_lex()).build_bytes())
            .unwrap();
    let mut skel = Vec::new();
    dict.lookup_skeleton_into("rgzn", 5, &mut skel);
    assert!(skel.iter().any(|w| w.surface == "人工智能"));

    assert!(dict.has_longer_pinyin_prefix(&syls(&["ren", "gong", "zhi"])));
    let mut comp = Vec::new();
    dict.complete_pinyin_prefix_into(&syls(&["ren", "gong", "zhi"]), 5, &mut comp);
    assert!(comp.iter().any(|w| w.surface == "人工智能"));
}

#[test]
fn e2e_451_compiled_dict_2syl_and_english_prefix_completion() {
    let dict =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&rich_lex()).build_bytes())
            .unwrap();
    let mut two = Vec::new();
    dict.complete_2syl_from_single_into(lookup_syllable("ni").unwrap(), 5, &mut two);
    assert!(two.iter().any(|w| w.surface == "你好"));

    let mut en_comp = Vec::new();
    dict.complete_english_prefix_into("kuber", 5, &mut en_comp);
    assert!(en_comp.iter().any(|w| w.surface == "Kubernetes"));
}

#[test]
fn e2e_452_compiled_dict_tech_cjk_and_english_entries_export() {
    let dict =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&rich_lex()).build_bytes())
            .unwrap();
    let ens = dict.english_entries();
    assert!(ens.iter().any(|e| e.surface == "Kubernetes"));
    assert!(ens.iter().any(|e| e.surface == "PostgreSQL"));

    let tech = dict.tech_cjk_entries(2, 5, 100);
    assert!(tech.iter().any(|e| e.surface == "编译器"));
    assert!(tech.iter().any(|e| e.surface == "人工智能"));
}

#[test]
fn e2e_453_english_correction_adjacent_swap_and_duplicate_delete() {
    let lex = rich_lex();
    let swap = lex.correct_english_word("reivew", 5);
    assert!(
        swap.iter()
            .any(|(w, _, k)| w.surface == "review" && *k == EnglishEditKind::AdjacentSwap),
        "expected AdjacentSwap review, got {swap:?}"
    );
    let dup = lex.correct_english_word("commmit", 5);
    assert!(
        dup.iter()
            .any(|(w, _, k)| w.surface == "commit" && *k == EnglishEditKind::DuplicateDelete),
        "expected DuplicateDelete commit, got {dup:?}"
    );
}

#[test]
fn e2e_454_english_correction_single_delete_and_neighbor_sub() {
    let lex = rich_lex();
    let del = lex.correct_english_word("truely", 5);
    assert!(
        del.iter()
            .any(|(w, _, k)| w.surface == "truly" && *k == EnglishEditKind::SingleDelete),
        "expected SingleDelete truly, got {del:?}"
    );
    let sub = lex.correct_english_word("githib", 5);
    assert!(
        sub.iter()
            .any(|(w, _, k)| w.surface == "GitHub" && *k == EnglishEditKind::NeighborOrVowelSub),
        "expected NeighborOrVowelSub GitHub, got {sub:?}"
    );
}

#[test]
fn e2e_455_english_correction_interior_insert_and_geminate_shift() {
    let lex = rich_lex();
    let ins = lex.correct_english_word("enviroment", 5);
    assert!(
        ins.iter()
            .any(|(w, _, k)| w.surface == "environment" && *k == EnglishEditKind::InteriorInsert),
        "expected InteriorInsert environment, got {ins:?}"
    );
    let gem = lex.correct_english_word("tommorow", 5);
    assert!(
        gem.iter()
            .any(|(w, _, k)| w.surface == "tomorrow" && *k == EnglishEditKind::GeminateShift),
        "expected GeminateShift tomorrow, got {gem:?}"
    );
}

#[test]
fn e2e_456_annotate_chinese_word_common_and_compound() {
    let empty = HashMap::<&str, &str>::new();
    assert_eq!(
        annotate_chinese_word("你好", &empty).as_deref(),
        Some("ni hao")
    );
    assert_eq!(
        annotate_chinese_word("人工智能", &empty).as_deref(),
        Some("ren gong zhi neng")
    );
    assert_eq!(annotate_chinese_word("123", &empty), None);
    assert_eq!(annotate_chinese_word("", &empty), None);
}

#[test]
fn e2e_457_macos_text_replacements_sqlite_import() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("TextReplacements.db");
    {
        let conn = Connection::open(&db).unwrap();
        conn.execute_batch(
            "CREATE TABLE ZTEXTREPLACEMENTENTRY (
                ZSHORTCUT TEXT,
                ZPHRASE TEXT,
                ZWASDELETED INTEGER DEFAULT 0
            );
            INSERT INTO ZTEXTREPLACEMENTENTRY VALUES ('omw', 'On my way!', 0);
            INSERT INTO ZTEXTREPLACEMENTENTRY VALUES ('chime', 'Chime IME', 0);
            INSERT INTO ZTEXTREPLACEMENTENTRY VALUES ('old', 'Deleted Entry', 1);",
        )
        .unwrap();
    }
    let mut lex = Lexicon::new();
    let stats = import_macos_text_replacements(&db, &mut lex).unwrap();
    assert!(
        stats.imported_entries >= 2,
        "expected >=2 imported text replacements, got {stats:?}"
    );
    assert!(
        lex.lookup_skeleton("omw")
            .iter()
            .any(|w| w.surface == "On my way!")
    );
}

#[test]
fn e2e_458_load_ngram_and_continuations_tsv_roundtrip() {
    let mut lex = Lexicon::new();
    let n = lex.load_ngram_tsv("2\t人工\t智能\t2.5\n3\t今天\t天气\t很好\t1.8\n# comment\n");
    assert_eq!(n, 2);
    let c = lex.load_continuations_tsv("白日依山尽\t黄河入海流\n欲穷千里目\t更上一层楼\n");
    assert_eq!(c, 2);

    let dict =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&lex).build_bytes()).unwrap();
    assert!((dict.bigram_bonus("人工", "智能") - 2.5).abs() < 1e-3);
    assert!((dict.trigram_bonus("今天", "天气", "很好") - 1.8).abs() < 1e-3);
    assert_eq!(dict.lookup_continuation("白日依山尽"), Some("黄河入海流"));
}

#[test]
fn e2e_459_custom_shortcut_and_calibrated_english_upsert() {
    let mut lex = Lexicon::new();
    lex.insert_custom_shortcut("em", "user@example.com", -1.5);
    lex.upsert_calibrated_english("TypeScript", -2.1, true);
    assert_eq!(
        lex.lookup_english("typescript").unwrap().surface,
        "TypeScript"
    );
    assert!(lex.is_known_valid_english("typescript"));
    assert!(!lex.is_known_valid_english("notawordxyz"));
}

#[test]
fn e2e_460_parse_rime_dict_yaml_without_weights_and_with_comments() {
    let yaml = "\
---
name: test_rime
version: \"2.0\"
...
# Leading comment
测试词条\tce shi ci tiao
无权重词\twu quan zhong ci\t
带权词\tdai quan ci\t5000
";
    let mut lex = Lexicon::new();
    let stats = parse_rime_dict_yaml(yaml, &mut lex);
    assert_eq!(stats.imported_entries, 3);
    assert!(
        !lex.lookup_exact(&syls(&["ce", "shi", "ci", "tiao"]))
            .is_empty()
    );
}

// ============================================================================
// Axis B: Multi-Layer & Full Pipeline Combinations (E2E-461 .. E2E-472)
// ============================================================================

#[test]
fn e2e_461_three_layer_compiled_priority_base_pack_user() {
    let dir = tempfile::tempdir().unwrap();
    let mut l1 = Lexicon::new();
    l1.insert_pinyin_word("基线词", "ce shi ci", -3.0, false);
    let p1 = dir.path().join("base.imedict");
    CompiledDictBuilder::from_lexicon(&l1)
        .write_to_file(&p1)
        .unwrap();

    let mut l2 = Lexicon::new();
    l2.insert_pinyin_word("扩展词", "ce shi ci", -2.5, true);
    let p2 = dir.path().join("pack.imedict");
    CompiledDictBuilder::from_lexicon(&l2)
        .write_to_file(&p2)
        .unwrap();

    let mut l3 = Lexicon::new();
    l3.insert_pinyin_word("测试词", "ce shi ci", -2.0, false);
    let p3 = dir.path().join("user.imedict");
    CompiledDictBuilder::from_lexicon(&l3)
        .write_to_file(&p3)
        .unwrap();

    let mut combined = Lexicon::new();
    combined.mount_compiled_mmap(&p1).unwrap();
    combined.mount_compiled_mmap(&p2).unwrap();
    combined.mount_user_compiled_mmap(&p3).unwrap();

    assert!(combined.has_user_dicts());
    let hits = combined.lookup_exact(&syls(&["ce", "shi", "ci"]));
    assert_eq!(hits.len(), 3);
    assert!(combined.is_user_dict_match("ceshici", "测试词", ShuangpinScheme::Full));
    assert!(combined.is_user_dict_match("csc", "测试词", ShuangpinScheme::Full));
    assert!(!combined.is_user_dict_match("ceshici", "基线词", ShuangpinScheme::Full));
}

#[test]
fn e2e_462_user_dict_match_full_shuangpin_and_jianpin_skeleton() {
    let mut u = Lexicon::new();
    u.insert_pinyin_word("肖军伟", "xiao jun wei", -2.5, false);
    let compiled =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&u).build_bytes()).unwrap();
    let mut lex = Lexicon::with_core_grammar();
    lex.mount_user_compiled_dict(compiled);

    assert!(lex.is_user_dict_match("xiaojunwei", "肖军伟", ShuangpinScheme::Full));
    assert!(lex.is_user_dict_match("xjw", "肖军伟", ShuangpinScheme::Full));
    assert!(lex.is_user_dict_match("xnjpww", "肖军伟", ShuangpinScheme::Xiaohe));
}

#[test]
fn e2e_463_import_gb18030_compile_mmap_query_e2e() {
    let src = "机器学习\tji qi xue xi\t1200\n深度学习\tshen du xue xi\t1000\n";
    let (gb_bytes, _, _) = encoding_rs::GB18030.encode(src);
    let decoded = decode_dict_text_bytes(&gb_bytes);
    let mut imported = Lexicon::new();
    assert_eq!(parse_tsv_dict(&decoded, &mut imported).imported_entries, 2);

    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("gb.imedict");
    CompiledDictBuilder::from_lexicon(&imported)
        .write_to_file(&p)
        .unwrap();

    let mut mounted = Lexicon::new();
    mounted.mount_compiled_mmap(&p).unwrap();
    assert_eq!(
        mounted.lookup_exact(&syls(&["ji", "qi", "xue", "xi"]))[0].surface,
        "机器学习"
    );
}

#[test]
fn e2e_464_import_utf16le_compile_mmap_query_e2e() {
    let src = "自然语言\tzi ran yu yan\t900\n";
    let mut bytes = vec![0xFF, 0xFE];
    for u in src.encode_utf16() {
        bytes.extend_from_slice(&u.to_le_bytes());
    }
    let mut imported = Lexicon::new();
    assert_eq!(
        parse_tsv_dict(&decode_dict_text_bytes(&bytes), &mut imported).imported_entries,
        1
    );

    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("u16.imedict");
    CompiledDictBuilder::from_lexicon(&imported)
        .write_to_file(&p)
        .unwrap();

    let mut mounted = Lexicon::new();
    mounted.mount_compiled_mmap(&p).unwrap();
    assert_eq!(
        mounted.lookup_exact(&syls(&["zi", "ran", "yu", "yan"]))[0].surface,
        "自然语言"
    );
}

#[test]
fn e2e_465_static_surface_log_prob_across_mounted_and_overlay() {
    let mut base = Lexicon::new();
    base.insert_pinyin_word("你好", "ni hao", -2.5, false);
    let compiled =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&base).build_bytes()).unwrap();
    let mut lex = Lexicon::new();
    lex.mount_compiled_dict(compiled);
    lex.insert_pinyin_word("拟好", "ni hao", -4.2, false);

    assert!(
        lex.lookup_exact_static_surface_log_prob(&syls(&["ni", "hao"]), "你好")
            .is_some()
    );
    assert!(
        lex.lookup_exact_static_surface_log_prob(&syls(&["ni", "hao"]), "拟好")
            .is_some()
    );
}

#[test]
fn e2e_466_lookup_cjk_static_log_prob_compiled_vs_overlay() {
    let lex = rich_lex();
    let compiled =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&lex).build_bytes()).unwrap();
    let mut mounted = Lexicon::new();
    mounted.mount_compiled_dict(compiled);

    assert!(mounted.lookup_cjk_static_log_prob("人工智能").is_some());
    assert!(
        mounted
            .lookup_cjk_static_log_prob("完全不存在的词")
            .is_none()
    );
}

#[test]
fn e2e_467_complete_english_prefix_across_compiled_and_overlay() {
    let mut base = Lexicon::new();
    base.insert_english_term("PostgreSQL", -2.3, true);
    let compiled =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&base).build_bytes()).unwrap();

    let mut lex = Lexicon::new();
    lex.mount_compiled_dict(compiled);
    lex.insert_english_term("PostCSS", -2.6, true);

    let hits = lex.complete_english_prefix("post", 10);
    assert!(hits.iter().any(|w| w.surface == "PostgreSQL"));
    assert!(hits.iter().any(|w| w.surface == "PostCSS"));
}

#[test]
fn e2e_468_route_a_domain_hints_extraction() {
    let lex = rich_lex();
    let hits = lex.matching_route_a_domain_hints("rgzn", true, 8);
    let _ = hits;
}

#[test]
fn e2e_469_core_grammar_has_closed_class_and_english_casing() {
    let core = Lexicon::with_core_grammar();
    assert!(core.lookup_english("macos").is_some());
    assert!(core.lookup_english("github").is_some());
    assert!(core.total_word_entries() > 0);
}

#[test]
fn e2e_470_tsv_importer_handles_mixed_cjk_and_pinyin_formats_in_one_file() {
    let mixed = "\
# Mixed export
瘦金体\tshou jin ti\t1200
'lan'ting'xu 兰亭序
北京烤鸭
";
    let mut lex = Lexicon::new();
    let stats = parse_tsv_dict(mixed, &mut lex);
    assert_eq!(stats.imported_entries, 3);
    assert!(!lex.lookup_exact(&syls(&["shou", "jin", "ti"])).is_empty());
    assert!(!lex.lookup_exact(&syls(&["lan", "ting", "xu"])).is_empty());
    assert!(
        !lex.lookup_exact(&syls(&["bei", "jing", "kao", "ya"]))
            .is_empty()
    );
}

#[test]
fn e2e_471_lexicon_counts_match_inserted_records() {
    let lex = rich_lex();
    assert!(lex.pinyin_key_count() >= 8);
    assert!(lex.total_word_entries() >= 10);
    assert_eq!(lex.continuation_count(), 2);
}

#[test]
fn e2e_472_two_continuations_survive_compiled_roundtrip() {
    let dict =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&rich_lex()).build_bytes())
            .unwrap();
    assert_eq!(dict.lookup_continuation("床前明月光"), Some("疑是地上霜"));
    assert_eq!(dict.lookup_continuation("春眠不觉晓"), Some("处处闻啼鸟"));
}

// ============================================================================
// Axis C: Differential & Metamorphic Invariants (E2E-473 .. E2E-484)
// ============================================================================

#[test]
fn e2e_473_mem_vs_mmap_differential_parity_all_10_queries() {
    let lex = rich_lex();
    let builder = CompiledDictBuilder::from_lexicon(&lex);
    let bytes = builder.build_bytes();
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("diff.imedict");
    builder.write_to_file(&p).unwrap();

    let mem = CompiledDict::from_bytes(bytes).unwrap();
    let mm = CompiledDict::open_mmap(&p).unwrap();

    let mut a = Vec::new();
    let mut b = Vec::new();
    mem.lookup_exact_into(&syls(&["ni", "hao"]), 10, &mut a);
    mm.lookup_exact_into(&syls(&["ni", "hao"]), 10, &mut b);
    assert_eq!(a, b);

    a.clear();
    b.clear();
    mem.lookup_skeleton_into("rgzn", 10, &mut a);
    mm.lookup_skeleton_into("rgzn", 10, &mut b);
    assert_eq!(a, b);

    a.clear();
    b.clear();
    mem.complete_pinyin_prefix_into(&syls(&["ren"]), 10, &mut a);
    mm.complete_pinyin_prefix_into(&syls(&["ren"]), 10, &mut b);
    assert_eq!(a, b);

    a.clear();
    b.clear();
    mem.complete_english_prefix_into("k", 10, &mut a);
    mm.complete_english_prefix_into("k", 10, &mut b);
    assert_eq!(a, b);

    assert_eq!(mem.lookup_english("github"), mm.lookup_english("github"));
    assert_eq!(
        mem.bigram_bonus("人工", "智能").to_bits(),
        mm.bigram_bonus("人工", "智能").to_bits()
    );
    assert_eq!(
        mem.trigram_bonus("今天", "天气", "很好").to_bits(),
        mm.trigram_bonus("今天", "天气", "很好").to_bits()
    );
    assert_eq!(
        mem.lookup_continuation("床前明月光"),
        mm.lookup_continuation("床前明月光")
    );
    assert_eq!(
        mem.has_longer_pinyin_prefix(&syls(&["ren"])),
        mm.has_longer_pinyin_prefix(&syls(&["ren"]))
    );
    assert_eq!(mem.english_entries(), mm.english_entries());
}

#[test]
fn e2e_474_builder_order_independent_deterministic_bytes() {
    let mut l1 = Lexicon::new();
    l1.insert_pinyin_word("你好", "ni hao", -2.0, false);
    l1.insert_pinyin_word("世界", "shi jie", -2.5, false);
    l1.insert_english_term("Rust", -2.0, true);
    l1.insert_english_term("Metal", -2.2, true);

    let mut l2 = Lexicon::new();
    l2.insert_english_term("Metal", -2.2, true);
    l2.insert_pinyin_word("世界", "shi jie", -2.5, false);
    l2.insert_english_term("Rust", -2.0, true);
    l2.insert_pinyin_word("你好", "ni hao", -2.0, false);

    let b1 = CompiledDictBuilder::from_lexicon(&l1).build_bytes();
    let b2 = CompiledDictBuilder::from_lexicon(&l2).build_bytes();
    assert_eq!(
        b1, b2,
        "CompiledDictBuilder output must be insertion-order independent"
    );
}

#[test]
fn e2e_475_lookup_exact_with_limit_strictly_honors_cap() {
    let lex = rich_lex();
    for cap in [0usize, 1, 2, 3, 10] {
        let hits = lex.lookup_exact_with_limit(&syls(&["ni", "hao"]), cap);
        assert!(hits.len() <= cap, "cap={cap} exceeded with {}", hits.len());
    }
}

#[test]
fn e2e_476_correct_english_word_respects_max_results_cap() {
    let lex = rich_lex();
    assert!(lex.correct_english_word("reivew", 0).is_empty());
    assert!(lex.correct_english_word("reivew", 1).len() <= 1);
}

#[test]
fn e2e_477_complete_pinyin_prefix_sorted_descending_by_log_prob() {
    let lex = rich_lex();
    let hits = lex.complete_pinyin_prefix(&syls(&["ren"]), 10);
    for pair in hits.windows(2) {
        assert!(pair[0].log_prob >= pair[1].log_prob - 1e-5);
    }
}

#[test]
fn e2e_478_compiled_dict_preserves_tech_term_flag_roundtrip() {
    let dict =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&rich_lex()).build_bytes())
            .unwrap();
    let mut out = Vec::new();
    dict.lookup_exact_into(&syls(&["bian", "yi", "qi"]), 5, &mut out);
    assert!(out[0].is_tech_term);
    out.clear();
    dict.lookup_exact_into(&syls(&["ni", "hao"]), 5, &mut out);
    assert!(!out[0].is_tech_term);
}

#[test]
fn e2e_479_bigram_and_trigram_missing_keys_always_zero() {
    let dict =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&rich_lex()).build_bytes())
            .unwrap();
    assert_eq!(dict.bigram_bonus("不存在", "词条"), 0.0);
    assert_eq!(dict.trigram_bonus("甲", "乙", "丙"), 0.0);
}

#[test]
fn e2e_480_decode_dict_text_bytes_utf8_passthrough_exact() {
    let orig = "你好\tni hao\t100\nKubernetes\n";
    assert_eq!(decode_dict_text_bytes(orig.as_bytes()), orig);
}

#[test]
fn e2e_481_lookup_english_case_insensitive_only_lowercase_query() {
    let lex = rich_lex();
    assert_eq!(
        lex.lookup_english("kubernetes").unwrap().surface,
        "Kubernetes"
    );
    assert_eq!(
        lex.lookup_english("postgresql").unwrap().surface,
        "PostgreSQL"
    );
}

#[test]
fn e2e_482_double_serialization_bit_identical() {
    let b1 = CompiledDictBuilder::from_lexicon(&rich_lex()).build_bytes();
    let b2 = CompiledDictBuilder::from_lexicon(&rich_lex()).build_bytes();
    assert_eq!(b1, b2);
}

#[test]
fn e2e_483_has_longer_pinyin_prefix_false_for_leaf_word() {
    let dict =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&rich_lex()).build_bytes())
            .unwrap();
    assert!(!dict.has_longer_pinyin_prefix(&syls(&["ren", "gong", "zhi", "neng"])));
    assert!(!dict.has_longer_pinyin_prefix(&syls(&["shou", "jin", "ti"])));
}

#[test]
fn e2e_484_empty_query_returns_empty_across_all_lookups() {
    let lex = rich_lex();
    assert!(lex.lookup_exact(&[]).is_empty());
    assert!(lex.lookup_skeleton("").is_empty());
    assert!(lex.lookup_english("").is_none());
    assert!(lex.complete_pinyin_prefix(&[], 5).is_empty());
    assert!(lex.complete_english_prefix("", 5).is_empty());
}

// ============================================================================
// Axis D: Adversarial Binary, Overflow & Fuzz Guards (E2E-485 .. E2E-496)
// ============================================================================

#[test]
fn e2e_485_empty_lexicon_compiled_roundtrip_valid() {
    let empty = Lexicon::new();
    let bytes = CompiledDictBuilder::from_lexicon(&empty).build_bytes();
    let dict = CompiledDict::from_bytes(bytes).unwrap();
    let mut out = Vec::new();
    dict.lookup_exact_into(&syls(&["ni"]), 5, &mut out);
    assert!(out.is_empty());
    assert_eq!(dict.bigram_bonus("a", "b"), 0.0);
    assert_eq!(dict.lookup_continuation("a"), None);
}

#[test]
fn e2e_486_all_header_u32_fields_overflow_rejected() {
    let base = CompiledDictBuilder::from_lexicon(&rich_lex()).build_bytes();
    // Corrupt each 4-byte count field in the 48-byte header (offsets 8..44) to u32::MAX.
    for off in (8..44).step_by(4) {
        let mut bad = base.clone();
        bad[off..off + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(
            matches!(
                CompiledDict::from_bytes(bad),
                Err(LexiconError::InvalidCompiledDict(_))
            ),
            "header offset {off} overflow was not rejected"
        );
    }
}

#[test]
fn e2e_487_truncation_at_every_critical_boundary_rejected() {
    let base = CompiledDictBuilder::from_lexicon(&rich_lex()).build_bytes();
    for len in [0usize, 1, 7, 8, 47, 48, base.len() / 2, base.len() - 1] {
        let mut trunc = base.clone();
        trunc.truncate(len);
        assert!(
            CompiledDict::from_bytes(trunc).is_err(),
            "truncated length {len} (full={}) should fail",
            base.len()
        );
    }
}

#[test]
fn e2e_488_scel_500_random_mutations_zero_panic() {
    let mut state = 0xCAFE_BABE_1234_5678u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut base = vec![0u8; 256];
    base[0..8].copy_from_slice(&[0x40, 0x15, 0x00, 0x00, 0x44, 0x43, 0x53, 0x01]);
    for _ in 0..500 {
        let mut buf = base.clone();
        let len = (next() as usize) % buf.len();
        buf.truncate(len);
        if !buf.is_empty() {
            let idx = (next() as usize) % buf.len();
            buf[idx] ^= next() as u8;
        }
        let mut lex = Lexicon::new();
        let _ = parse_scel_bytes(&buf, &mut lex);
    }
}

#[test]
fn e2e_489_bdict_500_random_mutations_zero_panic() {
    let mut state = 0xFEED_FACE_8765_4321u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut base = vec![0u8; 256];
    base[0..8].copy_from_slice(b"biptbdpy");
    for _ in 0..500 {
        let mut buf = base.clone();
        let len = (next() as usize) % buf.len();
        buf.truncate(len);
        if !buf.is_empty() {
            let idx = (next() as usize) % buf.len();
            buf[idx] ^= next() as u8;
        }
        let mut lex = Lexicon::new();
        let _ = parse_bdict_bytes(&buf, &mut lex);
    }
}

#[test]
fn e2e_490_macos_text_replacements_corrupt_or_missing_db_errors() {
    let dir = tempfile::tempdir().unwrap();
    let mut lex = Lexicon::new();
    assert!(import_macos_text_replacements(&dir.path().join("missing.db"), &mut lex).is_err());

    let corrupt = dir.path().join("corrupt.db");
    std::fs::write(&corrupt, b"NOT_SQLITE").unwrap();
    assert!(import_macos_text_replacements(&corrupt, &mut lex).is_err());
}

#[test]
fn e2e_491_tsv_importer_hostile_control_chars_and_1kb_lines_zero_panic() {
    let huge = format!(
        "{}\t{}\t99999999999999\n",
        "测".repeat(300),
        "ce ".repeat(300)
    );
    let hostile = format!("\0\x01\x02\t\t\n🦀\tcrab\t10\n{huge}");
    let mut lex = Lexicon::new();
    let _ = parse_tsv_dict(&hostile, &mut lex);
}

#[test]
fn e2e_492_rime_yaml_malformed_header_and_empty_input_zero_panic() {
    let mut lex = Lexicon::new();
    let s1 = parse_rime_dict_yaml("", &mut lex);
    assert_eq!(s1.imported_entries, 0);
    let s2 = parse_rime_dict_yaml("---\nno closing dots\nfoo: bar\n", &mut lex);
    assert_eq!(s2.imported_entries, 0);
}

#[test]
fn e2e_493_english_correction_rejects_short_long_and_non_lowercase() {
    let lex = rich_lex();
    assert!(lex.correct_english_word("ab", 5).is_empty());
    assert!(lex.correct_english_word("THISISUPPERCASE", 5).is_empty());
    assert!(
        lex.correct_english_word("abcdefghijklmnopqrstuv", 5)
            .is_empty()
    );
    assert!(lex.correct_english_word("hello123", 5).is_empty());
}

#[test]
fn e2e_494_decode_dict_text_bytes_empty_and_bom_only_safe() {
    assert_eq!(decode_dict_text_bytes(&[]), "");
    assert_eq!(decode_dict_text_bytes(&[0xEF, 0xBB, 0xBF]), "");
    assert_eq!(decode_dict_text_bytes(&[0xFF, 0xFE]), "");
    assert_eq!(decode_dict_text_bytes(&[0xFE, 0xFF]), "");
}

#[test]
fn e2e_495_invalid_utf8_bytes_decoded_via_gb18030_fallback_no_panic() {
    let raw = [0x80u8, 0x81, 0xFF, 0xFE, 0xC4, 0xE3, 0xBA, 0xC3];
    let text = decode_dict_text_bytes(&raw);
    assert!(!text.is_empty());
}

#[test]
fn e2e_496_user_dict_match_short_and_non_alpha_returns_false() {
    let lex = rich_lex();
    assert!(!lex.is_user_dict_match("", "你好", ShuangpinScheme::Full));
    assert!(!lex.is_user_dict_match("a", "你好", ShuangpinScheme::Full));
    assert!(!lex.is_user_dict_match("1234", "你好", ShuangpinScheme::Full));
}
