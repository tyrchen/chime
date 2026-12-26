//! Batch 3B D05 matrix orthogonal E2E suite: combinatorial encoding/format/variant/layer matrix,
//! full `.imedict` reload/hot-swap/CHIMED01 lifecycle, differential mem-vs-mmap & algebraic
//! oracles, and binary/OOB/hostile-input/8-thread concurrency torture (`clade:VP-55`,
//! `E2E-1281`..`E2E-1344`, 64 tests).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::assert_is_empty
)]

use std::{borrow::Cow, collections::HashMap, sync::Arc, thread};

use chime_lexicon::{
    CompiledDict, CompiledDictBuilder, DEFAULT_VARIANT_RULES, EnglishEditKind, Lexicon,
    LexiconError, StaticLexiconLookup, VariantNormalizer, annotate_chinese_word,
    build_comprehensive_lexicon, decode_dict_text_bytes, import_macos_text_replacements,
    parse_bdict_bytes, parse_rime_dict_yaml, parse_scel_bytes, parse_tsv_dict,
};
use chime_phonetics::{ShuangpinScheme, SyllableId, lookup_syllable};
use rusqlite::Connection;
use smallvec::SmallVec;

fn syls(parts: &[&str]) -> SmallVec<[SyllableId; 4]> {
    parts
        .iter()
        .map(|s| lookup_syllable(s).unwrap_or_else(|| panic!("unknown syllable `{s}`")))
        .collect()
}

fn encode_utf16le(text: &str, with_bom: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len() * 2 + 2);
    if with_bom {
        out.extend_from_slice(&[0xFF, 0xFE]);
    }
    for u in text.encode_utf16() {
        out.extend_from_slice(&u.to_le_bytes());
    }
    out
}

fn encode_utf16be(text: &str, with_bom: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len() * 2 + 2);
    if with_bom {
        out.extend_from_slice(&[0xFE, 0xFF]);
    }
    for u in text.encode_utf16() {
        out.extend_from_slice(&u.to_be_bytes());
    }
    out
}

type ScelGroup<'a> = (&'a [&'a str], &'a [(&'a str, u16)]);

/// Builds a synthetic valid Sogou `.scel` binary with configurable header marker (`0x44` standard
/// or `0x45` alternate) and arbitrary `(syllables, [(word, freq)])` groups.
fn build_synthetic_scel(header_marker: u8, groups: &[ScelGroup<'_>]) -> Vec<u8> {
    let word_start = if header_marker == 0x45 {
        0x26C4
    } else {
        0x2628
    };
    let mut buf = vec![0u8; word_start];
    buf[0..4].copy_from_slice(b"\x40\x15\x00\x00");
    buf[4] = header_marker;
    buf[5..8].copy_from_slice(&[0x43, 0x53, 0x01]);
    buf[0x1540..0x1544].copy_from_slice(&[0x9D, 0x01, 0x00, 0x00]);

    let mut py_index: HashMap<&str, u16> = HashMap::new();
    let mut cur = 0x1544;
    for (syl_list, _) in groups {
        for &s in *syl_list {
            if py_index.contains_key(s) {
                continue;
            }
            let idx = u16::try_from(py_index.len()).unwrap();
            py_index.insert(s, idx);
            let utf16: Vec<u8> = s.encode_utf16().flat_map(u16::to_le_bytes).collect();
            buf[cur..cur + 2].copy_from_slice(&idx.to_le_bytes());
            buf[cur + 2..cur + 4]
                .copy_from_slice(&u16::try_from(utf16.len()).unwrap().to_le_bytes());
            cur += 4;
            buf[cur..cur + utf16.len()].copy_from_slice(&utf16);
            cur += utf16.len();
        }
    }

    for (syl_list, words) in groups {
        buf.extend_from_slice(&u16::try_from(words.len()).unwrap().to_le_bytes());
        buf.extend_from_slice(&u16::try_from(syl_list.len() * 2).unwrap().to_le_bytes());
        for &s in *syl_list {
            buf.extend_from_slice(&py_index[s].to_le_bytes());
        }
        for &(word, freq) in *words {
            let word_utf16: Vec<u8> = word.encode_utf16().flat_map(u16::to_le_bytes).collect();
            buf.extend_from_slice(&u16::try_from(word_utf16.len()).unwrap().to_le_bytes());
            buf.extend_from_slice(&word_utf16);
            buf.extend_from_slice(&10u16.to_le_bytes());
            buf.extend_from_slice(&freq.to_le_bytes());
            buf.extend_from_slice(&[0u8; 8]);
        }
    }
    buf
}

/// Builds a synthetic valid Baidu `.bdict` binary from `(initial_idx, final_idx)` syllable pairs.
fn build_synthetic_bdict(entries: &[(&[(u8, u8)], &str)]) -> Vec<u8> {
    let mut buf = vec![0u8; 0x350];
    buf[0..8].copy_from_slice(b"biptbdpy");
    for &(pairs, word) in entries {
        buf.extend_from_slice(&u16::try_from(pairs.len()).unwrap().to_le_bytes());
        for &(sm, ym) in pairs {
            buf.push(sm);
            buf.push(ym);
        }
        for u in word.encode_utf16() {
            buf.extend_from_slice(&u.to_le_bytes());
        }
    }
    let end_off = u32::try_from(buf.len()).unwrap();
    buf[0x70..0x74].copy_from_slice(&end_off.to_le_bytes());
    buf
}

/// Builds a rich multi-feature test lexicon used across differential and concurrency tests.
fn matrix_lexicon() -> Lexicon {
    let mut lex = Lexicon::new();
    for (w, py, lp, tech) in [
        ("你好", "ni hao", -2.0, false),
        ("拟好", "ni hao", -4.4, false),
        ("中国", "zhong guo", -1.9, false),
        ("中国人", "zhong guo ren", -2.3, false),
        (
            "中华人民共和国",
            "zhong hua ren min gong he guo",
            -2.6,
            false,
        ),
        ("人工智能", "ren gong zhi neng", -2.1, true),
        ("人工", "ren gong", -2.5, true),
        ("智能", "zhi neng", -2.4, true),
        ("根据", "gen ju", -2.2, false),
        ("根本", "gen ben", -2.8, false),
        ("向量化", "xiang liang hua", -2.7, true),
        ("量化推理", "liang hua tui li", -2.6, true),
        ("分布式系统", "fen bu shi xi tong", -2.9, true),
        ("瘦金体", "shou jin ti", -3.0, false),
        ("银行", "yin hang", -2.3, false),
        ("重庆", "chong qing", -2.4, false),
        ("会计", "kuai ji", -2.5, false),
        ("长大", "zhang da", -2.6, false),
        (
            "天生我材必有用",
            "tian sheng wo cai bi you yong",
            -2.7,
            false,
        ),
        ("床前明月光", "chuang qian ming yue guang", -2.5, false),
    ] {
        lex.insert_pinyin_word(w, py, lp, tech);
    }
    for (en, lp, tech) in [
        ("Kubernetes", -2.1, true),
        ("Kubelet", -2.9, true),
        ("PostgreSQL", -2.2, true),
        ("PostCSS", -3.1, true),
        ("GitHub", -1.9, true),
        ("macOS", -2.0, true),
        ("TypeScript", -2.3, true),
        ("receive", -2.4, false),
        ("review", -2.2, false),
        ("commit", -2.1, true),
        ("truly", -2.5, false),
        ("environment", -2.3, true),
        ("tomorrow", -2.2, false),
        ("separate", -2.4, false),
    ] {
        lex.insert_english_term(en, lp, tech);
    }
    lex.insert_bigram_boost("人工", "智能", 2.85);
    lex.insert_bigram_boost("量化", "推理", 2.40);
    lex.insert_bigram_boost("用", "Rust", 2.60);
    lex.insert_bigram_boost("Rust", "编译器", 2.75);
    lex.insert_trigram_boost("今天", "天气", "很好", 2.30);
    lex.insert_trigram_boost("端侧", "量化", "推理", 2.55);
    lex.insert_continuation("床前明月光", "，疑是地上霜");
    lex.insert_continuation("天生我材必有用", "，千金散尽还复来");
    lex
}

// ============================================================================
// Axis E: Combinatorial / Pairwise Feature-Flag & Format Matrix (E2E-1281..E2E-1296)
// ============================================================================

#[test]
fn e2e_1281_seven_encodings_tsv_pairwise_matrix() {
    let body = "量子计算\tliang zi ji suan\t1200\n深度学习\tshen du xue xi\t900\n";
    let mut utf8_bom = vec![0xEF, 0xBB, 0xBF];
    utf8_bom.extend_from_slice(body.as_bytes());
    let utf16le_bom = encode_utf16le(body, true);
    let utf16le_nobom = encode_utf16le("hello\t1\n深度学习\tshen du xue xi\t900\n", false);
    let utf16be_bom = encode_utf16be(body, true);
    let (gb18030, _, _) = encoding_rs::GB18030.encode(body);
    let (gbk, _, _) = encoding_rs::GBK.encode(body);

    for (label, raw) in [
        ("utf8", body.as_bytes()),
        ("utf8_bom", utf8_bom.as_slice()),
        ("utf16le_bom", utf16le_bom.as_slice()),
        ("utf16be_bom", utf16be_bom.as_slice()),
        ("gb18030", gb18030.as_ref()),
        ("gbk", gbk.as_ref()),
    ] {
        let decoded = decode_dict_text_bytes(raw);
        let mut lex = Lexicon::new();
        let stats = parse_tsv_dict(&decoded, &mut lex);
        assert_eq!(stats.imported_entries, 2, "encoding {label} failed");
        assert_eq!(
            lex.lookup_exact(&syls(&["liang", "zi", "ji", "suan"]))[0].surface,
            "量子计算",
            "encoding {label} lookup mismatch"
        );
        assert_eq!(
            lex.lookup_exact(&syls(&["shen", "du", "xue", "xi"]))[0].surface,
            "深度学习",
            "encoding {label} second entry mismatch"
        );
    }

    // BOM-less UTF-16LE heuristic detection on ASCII-heavy stream.
    let decoded_nobom = decode_dict_text_bytes(&utf16le_nobom);
    let mut lex_nobom = Lexicon::new();
    let st = parse_tsv_dict(&decoded_nobom, &mut lex_nobom);
    assert!(st.imported_entries >= 1);
    assert!(
        lex_nobom
            .lookup_exact(&syls(&["shen", "du", "xue", "xi"]))
            .iter()
            .any(|e| e.surface == "深度学习")
    );
}

#[test]
fn e2e_1282_sogou_baidu_and_toned_pinyin_across_encodings() {
    let text =
        "'ni'hao 你好\n'shou'jin'ti\t瘦金体\nlan2 ting2 xu4\t兰亭序\ncheng2 xu4 yuan2\t程序员\n";
    let mut utf8_bom = vec![0xEF, 0xBB, 0xBF];
    utf8_bom.extend_from_slice(text.as_bytes());
    let utf16 = encode_utf16le(text, true);
    let (gb, _, _) = encoding_rs::GB18030.encode(text);

    for raw in [utf8_bom.as_slice(), utf16.as_slice(), gb.as_ref()] {
        let mut lex = Lexicon::new();
        let stats = parse_tsv_dict(&decode_dict_text_bytes(raw), &mut lex);
        assert_eq!(stats.imported_entries, 4, "stats={stats:?}");
        assert_eq!(lex.lookup_exact(&syls(&["ni", "hao"]))[0].surface, "你好");
        assert_eq!(
            lex.lookup_exact(&syls(&["shou", "jin", "ti"]))[0].surface,
            "瘦金体"
        );
        assert_eq!(
            lex.lookup_exact(&syls(&["lan", "ting", "xu"]))[0].surface,
            "兰亭序"
        );
        assert_eq!(
            lex.lookup_exact(&syls(&["cheng", "xu", "yuan"]))[0].surface,
            "程序员"
        );
    }
}

#[test]
fn e2e_1283_space_separated_percent_weight_and_column_order_matrix() {
    let text = "\
编译器 bian yi qi
'xiang'liang'hua 向量化
分布式\tfen bu shi\t85%
向量库\txiang liang ku\t2400
";
    let mut lex = Lexicon::new();
    let stats = parse_tsv_dict(text, &mut lex);
    assert_eq!(stats.imported_entries, 4, "stats={stats:?}");
    assert_eq!(
        lex.lookup_exact(&syls(&["bian", "yi", "qi"]))[0].surface,
        "编译器"
    );
    assert_eq!(
        lex.lookup_exact(&syls(&["xiang", "liang", "hua"]))[0].surface,
        "向量化"
    );
    assert_eq!(
        lex.lookup_exact(&syls(&["fen", "bu", "shi"]))[0].surface,
        "分布式"
    );
    let v_lp = lex.lookup_exact(&syls(&["xiang", "liang", "ku"]))[0].log_prob;
    let f_lp = lex.lookup_exact(&syls(&["fen", "bu", "shi"]))[0].log_prob;
    assert!(
        v_lp > f_lp,
        "higher weight 2400 ({v_lp}) must beat 85% ({f_lp})"
    );
}

#[test]
fn e2e_1284_rime_dict_yaml_uppercase_bom_and_calibrated_en_rows() {
    let dir = tempfile::tempdir().unwrap();
    let upper_path = dir.path().join("CUSTOM.DICT.YAML");
    let yaml = "\u{FEFF}---\nname: upper_ext_pack\nversion: \"2026.12\"\nsort: by_weight\n...\n# \
                Mixed Rime rows\n云原生\tyun yuan \
                sheng\t1500\n容器编排\t600\nEN\tKubernetes\t-2.10\t1\nEN\tPostgreSQL\t-2.30\t1\n";
    std::fs::write(&upper_path, yaml).unwrap();
    assert_eq!(
        upper_path.extension().and_then(|s| s.to_str()),
        Some("YAML")
    );

    let raw = std::fs::read(&upper_path).unwrap();
    let mut lex = Lexicon::new();
    let stats = parse_rime_dict_yaml(&decode_dict_text_bytes(&raw), &mut lex);
    assert_eq!(stats.imported_entries, 4, "stats={stats:?}");
    assert_eq!(
        lex.lookup_exact(&syls(&["yun", "yuan", "sheng"]))[0].surface,
        "云原生"
    );
    assert_eq!(
        lex.lookup_exact(&syls(&["rong", "qi", "bian", "pai"]))[0].surface,
        "容器编排"
    );
    let k8s = lex.lookup_english("kubernetes").unwrap();
    assert_eq!(k8s.surface, "Kubernetes");
    assert!(k8s.is_tech_term);
    assert!((k8s.log_prob - (-2.10)).abs() < 1e-4);
}

#[test]
fn e2e_1285_bare_cjk_wordlist_and_polyphone_override_annotation() {
    let bare = "北京烤鸭\n西湖龙井\t500\n杭州西湖\t95%\n";
    let mut lex = Lexicon::new();
    let stats = parse_tsv_dict(bare, &mut lex);
    assert_eq!(stats.imported_entries, 3);
    assert_eq!(stats.skipped_rows, 0);
    assert!(
        lex.lookup_exact(&syls(&["bei", "jing", "kao", "ya"]))
            .iter()
            .any(|e| e.surface == "北京烤鸭")
    );
    assert!(
        lex.lookup_exact(&syls(&["xi", "hu", "long", "jing"]))
            .iter()
            .any(|e| e.surface == "西湖龙井")
    );

    let mut overrides = HashMap::new();
    overrides.insert("重庆", "chong qing");
    overrides.insert("银行", "yin hang");
    assert_eq!(
        annotate_chinese_word("重庆", &overrides).as_deref(),
        Some("chong qing")
    );
    assert_eq!(
        annotate_chinese_word("银行", &overrides).as_deref(),
        Some("yin hang")
    );
}

#[test]
fn e2e_1286_synthetic_scel_standard_0x44_multi_group_homophone_ranking() {
    let scel = build_synthetic_scel(
        0x44,
        &[
            (&["ni", "hao"], &[("拟好", 20), ("你好", 8000)]),
            (&["shou", "jin", "ti"], &[("瘦金体", 1500)]),
        ],
    );
    let mut lex = Lexicon::new();
    let stats = parse_scel_bytes(&scel, &mut lex).unwrap();
    assert_eq!(stats.imported_entries, 3);
    let hits = lex.lookup_exact(&syls(&["ni", "hao"]));
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].surface, "你好");
    assert_eq!(hits[1].surface, "拟好");
    assert!(hits[0].log_prob > hits[1].log_prob);
    assert_eq!(
        lex.lookup_exact(&syls(&["shou", "jin", "ti"]))[0].surface,
        "瘦金体"
    );
}

#[test]
fn e2e_1287_synthetic_scel_alternate_0x45_header_offset() {
    let scel = build_synthetic_scel(
        0x45,
        &[(&["liang", "zi", "li", "xue"], &[("量子力学", 2000)])],
    );
    let mut lex = Lexicon::new();
    let stats = parse_scel_bytes(&scel, &mut lex).unwrap();
    assert_eq!(stats.imported_entries, 1);
    assert_eq!(
        lex.lookup_exact(&syls(&["liang", "zi", "li", "xue"]))[0].surface,
        "量子力学"
    );
}

#[test]
fn e2e_1288_synthetic_bdict_multi_entry_retroflex_and_zero_initial() {
    // INITIALS: 11="n", 5="h", 19="zh", 4="g", 12="", 18="sh", 7="j", 17="t"
    // FINALS:   29="i", 13="ao", 8="ong", 26="uo", 12="an", 21="ou", 19="in"
    let bdict = build_synthetic_bdict(&[
        (&[(11, 29), (5, 13)], "你好"),             // ni hao
        (&[(19, 8), (4, 26)], "中国"),              // zhong guo
        (&[(12, 12), (12, 16)], "安尔"),            // an er (zero initial)
        (&[(18, 21), (7, 19), (17, 29)], "瘦金体"), // shou jin ti
    ]);
    let mut lex = Lexicon::new();
    let stats = parse_bdict_bytes(&bdict, &mut lex).unwrap();
    assert_eq!(stats.imported_entries, 4, "stats={stats:?}");
    assert_eq!(lex.lookup_exact(&syls(&["ni", "hao"]))[0].surface, "你好");
    assert_eq!(
        lex.lookup_exact(&syls(&["zhong", "guo"]))[0].surface,
        "中国"
    );
    assert_eq!(lex.lookup_exact(&syls(&["an", "er"]))[0].surface, "安尔");
    assert_eq!(
        lex.lookup_exact(&syls(&["shou", "jin", "ti"]))[0].surface,
        "瘦金体"
    );
}

#[test]
fn e2e_1289_variant_normalizer_all_12_builtin_pairs_exhaustive() {
    let norm = VariantNormalizer::with_builtin_rules();
    assert_eq!(norm.rule_count(), 12);
    assert!(!norm.is_empty());
    assert_eq!(DEFAULT_VARIANT_RULES.len(), 12);

    for &(non_std, std_form) in DEFAULT_VARIANT_RULES {
        let res = norm.normalize(non_std);
        assert_eq!(res.as_ref(), std_form, "builtin pair `{non_std}` failed");
        assert!(matches!(res, Cow::Owned(_)));
    }

    let combined = "为甚么这部份人的想像里甚么都能像征接著查机率帐户其它座标帐号布署";
    let expected = "为什么这部分人的想象里什么都能象征接着查几率账户其他坐标账号部署";
    assert_eq!(norm.normalize(combined).as_ref(), expected);
}

#[test]
fn e2e_1290_variant_normalizer_user_tsv_add_override_disable_and_space_syntax() {
    let tsv = "\
# User overrides
其它\t其它
帐户\t账号
软体\t软件
云端 雲端
";
    let norm = VariantNormalizer::with_user_tsv(tsv);
    // Builtin 12 - 1 disabled (`其它`) + 2 added (`软体`, `云端`) = 13 rules.
    assert_eq!(norm.rule_count(), 13);
    assert_eq!(norm.normalize("其它地方").as_ref(), "其它地方");
    assert_eq!(norm.normalize("我的帐户").as_ref(), "我的账号");
    assert_eq!(norm.normalize("安装软体到云端").as_ref(), "安装软件到雲端");
    assert_eq!(norm.normalize("一部份想像").as_ref(), "一部分想象");
}

#[test]
fn e2e_1291_variant_normalizer_load_with_user_file_all_encodings_and_missing() {
    assert_eq!(
        VariantNormalizer::load_with_user_file(None).rule_count(),
        12
    );

    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("nonexistent_variants.tsv");
    assert_eq!(
        VariantNormalizer::load_with_user_file(Some(&missing)).rule_count(),
        12
    );

    let tsv = "连结\t连接\n其它\t其它\n";
    let mut utf8_bom = vec![0xEF, 0xBB, 0xBF];
    utf8_bom.extend_from_slice(tsv.as_bytes());
    let utf16le = encode_utf16le(tsv, true);
    let utf16be = encode_utf16be(tsv, true);
    let (gb18030, _, _) = encoding_rs::GB18030.encode(tsv);

    for (name, bytes) in [
        ("utf8_bom.tsv", utf8_bom.as_slice()),
        ("utf16le.tsv", utf16le.as_slice()),
        ("utf16be.tsv", utf16be.as_slice()),
        ("gb18030.tsv", gb18030.as_ref()),
    ] {
        let p = dir.path().join(name);
        std::fs::write(&p, bytes).unwrap();
        let norm = VariantNormalizer::load_with_user_file(Some(&p));
        assert_eq!(
            norm.normalize("点击连结查看其它").as_ref(),
            "点击连接查看其它"
        );
    }
}

#[test]
fn e2e_1292_variant_normalizer_longest_match_precedence_matrix() {
    let tsv = "\
甚么时候\t什么时候呀
甚么\t啥
";
    let norm = VariantNormalizer::with_user_tsv(tsv);
    // 4-char rule (`甚么时候`) wins over 2-char (`甚么`), and 3-char builtin (`为甚么`) wins over
    // 2-char (`甚么`).
    assert_eq!(
        norm.normalize("为甚么甚么时候来甚么人").as_ref(),
        "为什么什么时候呀来啥人"
    );
}

#[test]
fn e2e_1293_multilayer_imedict_stack_precedence_and_tech_flag_union() {
    let dir = tempfile::tempdir().unwrap();
    let mut base = Lexicon::new();
    base.insert_pinyin_word("词条甲", "ci tiao jia", -4.5, false);
    base.insert_pinyin_word("基线词", "ci tiao jia", -3.0, false);
    let p_base = dir.path().join("base.imedict");
    CompiledDictBuilder::from_lexicon(&base)
        .write_to_file(&p_base)
        .unwrap();

    let mut pack = Lexicon::new();
    pack.insert_pinyin_word("词条甲", "ci tiao jia", -2.8, true);
    let p_pack = dir.path().join("pack.imedict");
    CompiledDictBuilder::from_lexicon(&pack)
        .write_to_file(&p_pack)
        .unwrap();

    let mut user = Lexicon::new();
    user.insert_pinyin_word("用户词", "ci tiao jia", -2.2, false);
    let p_user = dir.path().join("dicts_user.imedict");
    CompiledDictBuilder::from_lexicon(&user)
        .write_to_file(&p_user)
        .unwrap();

    let mut stacked = Lexicon::new();
    stacked.mount_compiled_mmap(&p_base).unwrap();
    stacked.mount_compiled_mmap(&p_pack).unwrap();
    stacked.mount_user_compiled_mmap(&p_user).unwrap();
    stacked.insert_pinyin_word("叠加词", "ci tiao jia", -1.9, true);

    let hits = stacked.lookup_exact(&syls(&["ci", "tiao", "jia"]));
    assert_eq!(hits.len(), 4);
    assert_eq!(hits[0].surface, "叠加词");
    assert_eq!(hits[1].surface, "用户词");
    assert_eq!(hits[2].surface, "词条甲");
    assert!(
        hits[2].is_tech_term,
        "is_tech_term must union across layers"
    );
    assert!((hits[2].log_prob - (-2.8)).abs() < 1e-4);
    assert_eq!(hits[3].surface, "基线词");
}

#[test]
fn e2e_1294_is_user_dict_match_across_shuangpin_schemes_and_jianpin() {
    let mut user = Lexicon::new();
    user.insert_pinyin_word("张聚夫", "zhang ju fu", -2.4, false);
    user.insert_pinyin_word("肖军伟", "xiao jun wei", -2.5, false);
    let compiled =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&user).build_bytes()).unwrap();

    let mut lex = Lexicon::new();
    lex.mount_user_compiled_dict(compiled);

    assert!(lex.is_user_dict_match("zhangjufu", "张聚夫", ShuangpinScheme::Full));
    assert!(lex.is_user_dict_match("zjf", "张聚夫", ShuangpinScheme::Full));
    assert!(lex.is_user_dict_match("vhjufu", "张聚夫", ShuangpinScheme::Xiaohe));
    assert!(lex.is_user_dict_match("vhjufu", "张聚夫", ShuangpinScheme::Ziranma));
    assert!(lex.is_user_dict_match("vhjufu", "张聚夫", ShuangpinScheme::Microsoft));
    assert!(lex.is_user_dict_match("xnjpww", "肖军伟", ShuangpinScheme::Xiaohe));
    assert!(!lex.is_user_dict_match("z", "张聚夫", ShuangpinScheme::Full));
    assert!(!lex.is_user_dict_match("zhangjufu", "陌生词", ShuangpinScheme::Full));
}

#[test]
fn e2e_1295_calibrated_english_upsert_preserves_curated_casing_and_tech_flag() {
    let mut lex = Lexicon::new();
    lex.insert_english_term("GitHub", -3.2, true);
    lex.upsert_calibrated_english("github", -2.1, false);
    let gh = lex.lookup_english("github").unwrap();
    assert_eq!(gh.surface, "GitHub");
    assert!(gh.is_tech_term);
    assert!((gh.log_prob - (-2.1)).abs() < 1e-4);

    // Non-curated lowercase entry can be upgraded to curated proper casing.
    lex.insert_english_term("pytorch", -4.0, false);
    lex.upsert_calibrated_english("PyTorch", -2.5, true);
    let pt = lex.lookup_english("pytorch").unwrap();
    assert_eq!(pt.surface, "PyTorch");
    assert!(pt.is_tech_term);
}

#[test]
fn e2e_1296_build_comprehensive_lexicon_jieba_and_english_wordlist_matrix() {
    let dir = tempfile::tempdir().unwrap();
    let en_path = dir.path().join("words.txt");
    std::fs::write(
        &en_path,
        "algorithm\ncompiler\nabc\nUPPER\ntoolongwordexceeding14\n",
    )
    .unwrap();

    let jieba = "量子计算 5000 n\n低频罕见词 2 n\n机器学习 8000 n\n";
    let lex = build_comprehensive_lexicon(jieba, Some(&en_path), 100);

    assert!(
        lex.lookup_exact(&syls(&["liang", "zi", "ji", "suan"]))
            .iter()
            .any(|e| e.surface == "量子计算")
    );
    assert!(
        lex.lookup_exact(&syls(&["di", "pin", "han", "jian", "ci"]))
            .is_empty(),
        "words below min_word_freq must be filtered"
    );
    assert!(lex.lookup_english("algorithm").is_some());
    assert!(lex.lookup_english("compiler").is_some());
    assert!(lex.lookup_english("abc").is_none());
    assert!(lex.lookup_english("upper").is_none());
}

// ============================================================================
// Axis F: Full Lifecycle Persistence, Migration, Rollback & Reload Closure (E2E-1297..E2E-1312)
// ============================================================================

#[test]
fn e2e_1297_imedict_build_mmap_counts_and_query_closure() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("full.imedict");
    let lex = matrix_lexicon();
    CompiledDictBuilder::from_lexicon(&lex)
        .write_to_file(&path)
        .unwrap();

    let dict = CompiledDict::open_mmap(&path).unwrap();
    assert_eq!(dict.pinyin_group_count(), lex.pinyin_key_count());
    assert!(dict.word_record_count() >= 20);
    assert_eq!(dict.english_count(), 14);
    assert_eq!(dict.ngram_count(), 6);
    assert_eq!(dict.continuation_count(), 2);
}

#[test]
fn e2e_1298_stacked_user_layer_replace_and_reload_closure() {
    let dir = tempfile::tempdir().unwrap();
    let base_path = dir.path().join("base.imedict");
    let user_path = dir.path().join("user.imedict");

    CompiledDictBuilder::from_lexicon(&matrix_lexicon())
        .write_to_file(&base_path)
        .unwrap();

    let mut u1 = Lexicon::new();
    u1.insert_pinyin_word("旧项目名", "jiu xiang mu ming", -2.2, true);
    CompiledDictBuilder::from_lexicon(&u1)
        .write_to_file(&user_path)
        .unwrap();

    let mut lex1 = Lexicon::new();
    lex1.mount_compiled_mmap(&base_path).unwrap();
    lex1.mount_user_compiled_mmap(&user_path).unwrap();
    assert_eq!(
        lex1.lookup_exact(&syls(&["jiu", "xiang", "mu", "ming"]))[0].surface,
        "旧项目名"
    );
    drop(lex1);

    // Replace user layer on disk with v2 removing old term and adding new term.
    let mut u2 = Lexicon::new();
    u2.insert_pinyin_word("新项目名", "xin xiang mu ming", -2.0, true);
    CompiledDictBuilder::from_lexicon(&u2)
        .write_to_file(&user_path)
        .unwrap();

    let mut lex2 = Lexicon::new();
    lex2.mount_compiled_mmap(&base_path).unwrap();
    lex2.mount_user_compiled_mmap(&user_path).unwrap();
    assert!(
        lex2.lookup_exact(&syls(&["jiu", "xiang", "mu", "ming"]))
            .is_empty()
    );
    assert_eq!(
        lex2.lookup_exact(&syls(&["xin", "xiang", "mu", "ming"]))[0].surface,
        "新项目名"
    );
    assert_eq!(lex2.lookup_exact(&syls(&["ni", "hao"]))[0].surface, "你好");
}

#[test]
fn e2e_1299_hotswap_domain_pack_updates_words_english_ngrams_and_continuations() {
    let dir = tempfile::tempdir().unwrap();
    let pack_path = dir.path().join("domain.imedict");

    let mut v1 = Lexicon::new();
    v1.insert_pinyin_word("旧术语", "jiu shu yu", -3.0, true);
    v1.insert_english_term("AlphaTool", -2.8, true);
    v1.insert_bigram_boost("旧", "术语", 1.5);
    v1.insert_continuation("白日依山尽", "黄河入海流");
    CompiledDictBuilder::from_lexicon(&v1)
        .write_to_file(&pack_path)
        .unwrap();

    let mut l1 = Lexicon::new();
    l1.mount_compiled_mmap(&pack_path).unwrap();
    assert!((l1.bigram_bonus("旧", "术语") - 1.5).abs() < 1e-4);
    assert_eq!(
        l1.next_clause_completion("白日依山尽").as_deref(),
        Some("黄河入海流")
    );
    drop(l1);

    // Hot-swap to v2.
    let mut v2 = Lexicon::new();
    v2.insert_pinyin_word("新术语", "xin shu yu", -2.1, true);
    v2.insert_english_term("BetaTool", -2.0, true);
    v2.insert_bigram_boost("新", "术语", 2.9);
    v2.insert_trigram_boost("端", "侧", "推理", 2.4);
    v2.insert_continuation("欲穷千里目", "更上一层楼");
    CompiledDictBuilder::from_lexicon(&v2)
        .write_to_file(&pack_path)
        .unwrap();

    let mut l2 = Lexicon::new();
    l2.mount_compiled_mmap(&pack_path).unwrap();
    assert!(l2.lookup_exact(&syls(&["jiu", "shu", "yu"])).is_empty());
    assert_eq!(
        l2.lookup_exact(&syls(&["xin", "shu", "yu"]))[0].surface,
        "新术语"
    );
    assert!(l2.lookup_english("alphatool").is_none());
    assert_eq!(l2.lookup_english("betatool").unwrap().surface, "BetaTool");
    assert_eq!(l2.bigram_bonus("旧", "术语"), 0.0);
    assert!((l2.bigram_bonus("新", "术语") - 2.9).abs() < 1e-4);
    assert!((l2.trigram_bonus("端", "侧", "推理") - 2.4).abs() < 1e-4);
    assert_eq!(l2.next_clause_completion("白日依山尽"), None);
    assert_eq!(
        l2.next_clause_completion("欲穷千里目").as_deref(),
        Some("更上一层楼")
    );
}

#[test]
fn e2e_1300_legacy_chimed01_binary_compatibility_reload() {
    // Build a CHIMED02 image with 0 trigrams and 0 continuations, then patch magic to CHIMED01.
    let mut lex = Lexicon::new();
    lex.insert_pinyin_word("你好", "ni hao", -2.0, false);
    lex.insert_english_term("Rust", -2.1, true);
    lex.insert_bigram_boost("人工", "智能", 2.6);

    let mut v1_bytes = CompiledDictBuilder::from_lexicon(&lex).build_bytes();
    v1_bytes[0..8].copy_from_slice(b"CHIMED01");

    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("legacy_v1.imedict");
    std::fs::write(&p, &v1_bytes).unwrap();

    let d_mem = CompiledDict::from_bytes(v1_bytes).unwrap();
    let d_mmap = CompiledDict::open_mmap(&p).unwrap();

    for d in [&d_mem, &d_mmap] {
        let mut out = Vec::new();
        d.lookup_exact_into(&syls(&["ni", "hao"]), 5, &mut out);
        assert_eq!(out[0].surface, "你好");
        assert_eq!(d.lookup_english("rust").unwrap().surface, "Rust");
        assert!((d.bigram_bonus("人工", "智能") - 2.6).abs() < 1e-4);
        assert_eq!(d.trigram_bonus("a", "b", "c"), 0.0);
        assert_eq!(d.continuation_count(), 0);
    }
}

#[test]
fn e2e_1301_four_importer_sources_compile_mmap_reload_closure() {
    let mut combined = Lexicon::new();
    let scel = build_synthetic_scel(0x44, &[(&["xing", "he"], &[("星河", 1200)])]);
    assert_eq!(
        parse_scel_bytes(&scel, &mut combined)
            .unwrap()
            .imported_entries,
        1
    );

    let bdict = build_synthetic_bdict(&[(&[(18, 21), (7, 19), (17, 29)], "瘦金体")]);
    assert_eq!(
        parse_bdict_bytes(&bdict, &mut combined)
            .unwrap()
            .imported_entries,
        1
    );

    let yaml = "---\nname: r\n...\n墨韵\tmo yun\t800\n";
    assert_eq!(
        parse_rime_dict_yaml(yaml, &mut combined).imported_entries,
        1
    );

    let tsv = "青花瓷\tqing hua ci\t900\nEN\tChimeIME\t-2.1\t1\n";
    assert_eq!(parse_tsv_dict(tsv, &mut combined).imported_entries, 2);

    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("merged_4src.imedict");
    CompiledDictBuilder::from_lexicon(&combined)
        .write_to_file(&p)
        .unwrap();

    let mut mounted = Lexicon::new();
    mounted.mount_compiled_mmap(&p).unwrap();
    assert_eq!(
        mounted.lookup_exact(&syls(&["xing", "he"]))[0].surface,
        "星河"
    );
    assert_eq!(
        mounted.lookup_exact(&syls(&["shou", "jin", "ti"]))[0].surface,
        "瘦金体"
    );
    assert_eq!(
        mounted.lookup_exact(&syls(&["mo", "yun"]))[0].surface,
        "墨韵"
    );
    assert_eq!(
        mounted.lookup_exact(&syls(&["qing", "hua", "ci"]))[0].surface,
        "青花瓷"
    );
    assert_eq!(
        mounted.lookup_english("chimeime").unwrap().surface,
        "ChimeIME"
    );
}

#[test]
fn e2e_1302_english_prefix_and_all_six_typo_kinds_after_mmap_reload() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("en.imedict");
    CompiledDictBuilder::from_lexicon(&matrix_lexicon())
        .write_to_file(&p)
        .unwrap();

    let mut mounted = Lexicon::new();
    mounted.mount_compiled_mmap(&p).unwrap();

    let comps = mounted.complete_english_prefix("kube", 5);
    assert!(comps.iter().any(|w| w.surface == "Kubernetes"));
    assert!(comps.iter().any(|w| w.surface == "Kubelet"));

    for (typo, expected, kind) in [
        ("reivew", "review", EnglishEditKind::AdjacentSwap),
        ("commmit", "commit", EnglishEditKind::DuplicateDelete),
        ("truely", "truly", EnglishEditKind::SingleDelete),
        ("githib", "GitHub", EnglishEditKind::NeighborOrVowelSub),
        ("enviroment", "environment", EnglishEditKind::InteriorInsert),
        ("tommorow", "tomorrow", EnglishEditKind::GeminateShift),
    ] {
        let hits = mounted.correct_english_word(typo, 5);
        assert!(
            hits.iter()
                .any(|(w, _, k)| w.surface == expected && *k == kind),
            "after mmap reload, typo `{typo}` expected ({expected}, {kind:?}), got {hits:?}"
        );
    }
}

#[test]
fn e2e_1303_ngram_tsv_stacked_layer_precedence_after_reload() {
    let dir = tempfile::tempdir().unwrap();
    let mut base = Lexicon::new();
    assert_eq!(
        base.load_ngram_tsv("2\t人工\t智能\t1.5\n3\t今天\t天气\t很好\t1.2\n"),
        2
    );
    let p_base = dir.path().join("ng_base.imedict");
    CompiledDictBuilder::from_lexicon(&base)
        .write_to_file(&p_base)
        .unwrap();

    let mut top = Lexicon::new();
    assert_eq!(top.load_ngram_tsv("2\t人工\t智能\t3.4\n"), 1);
    let p_top = dir.path().join("ng_top.imedict");
    CompiledDictBuilder::from_lexicon(&top)
        .write_to_file(&p_top)
        .unwrap();

    let mut stacked = Lexicon::new();
    stacked.mount_compiled_mmap(&p_base).unwrap();
    stacked.mount_compiled_mmap(&p_top).unwrap();

    // Top layer (mounted later -> inserted at index 0) wins for shared bigram; base provides
    // fallback.
    assert!((stacked.bigram_bonus("人工", "智能") - 3.4).abs() < 1e-4);
    assert!((stacked.trigram_bonus("今天", "天气", "很好") - 1.2).abs() < 1e-4);
}

#[test]
fn e2e_1304_continuations_punctuation_stripping_and_5char_floor_after_reload() {
    let dir = tempfile::tempdir().unwrap();
    let mut lex = Lexicon::new();
    assert_eq!(
        lex.load_continuations_tsv(
            "床前明月光\t，疑是地上霜\n我正唱\t，不该触发\n落霞与孤鹜齐飞\t，秋水共长天一色\n"
        ),
        3
    );
    let p = dir.path().join("cont.imedict");
    CompiledDictBuilder::from_lexicon(&lex)
        .write_to_file(&p)
        .unwrap();

    let mut mounted = Lexicon::new();
    mounted.mount_compiled_mmap(&p).unwrap();

    // Without trailing punctuation -> keeps leading comma.
    assert_eq!(
        mounted
            .next_clause_completion("静夜思：床前明月光")
            .as_deref(),
        Some("，疑是地上霜")
    );
    // With trailing punctuation -> strips redundant leading comma.
    assert_eq!(
        mounted.next_clause_completion("床前明月光，").as_deref(),
        Some("疑是地上霜")
    );
    assert_eq!(
        mounted
            .next_clause_completion("落霞与孤鹜齐飞！")
            .as_deref(),
        Some("秋水共长天一色")
    );
    // 3-char trigger stays suppressed by 5-char floor in `next_clause_completion`.
    assert_eq!(mounted.next_clause_completion("我正唱"), None);
}

#[test]
fn e2e_1305_prefix_and_2syl_completion_across_stacked_layers_after_reload() {
    let dir = tempfile::tempdir().unwrap();
    let p_base = dir.path().join("pref_base.imedict");
    CompiledDictBuilder::from_lexicon(&matrix_lexicon())
        .write_to_file(&p_base)
        .unwrap();

    let mut user = Lexicon::new();
    user.insert_pinyin_word("根据地", "gen ju di", -2.3, false);
    user.insert_pinyin_word("人工智能体", "ren gong zhi neng ti", -2.0, true);
    let p_user = dir.path().join("pref_user.imedict");
    CompiledDictBuilder::from_lexicon(&user)
        .write_to_file(&p_user)
        .unwrap();

    let mut stacked = Lexicon::new();
    stacked.mount_compiled_mmap(&p_base).unwrap();
    stacked.mount_user_compiled_mmap(&p_user).unwrap();

    assert!(stacked.has_longer_pinyin_prefix(&syls(&["ren", "gong", "zhi"])));
    let comps = stacked.complete_pinyin_prefix(&syls(&["ren", "gong", "zhi"]), 10);
    assert!(comps.iter().any(|w| w.surface == "人工智能"));
    assert!(comps.iter().any(|w| w.surface == "人工智能体"));

    let two = stacked.complete_2syl_from_single(lookup_syllable("gen").unwrap(), 5);
    assert!(two.iter().any(|w| w.surface == "根据"));
    assert!(two.iter().any(|w| w.surface == "根本"));
}

#[test]
fn e2e_1306_variant_normalizer_file_create_modify_delete_reload_closure() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("variants.tsv");

    // Step 1: v1 adds custom rule and disables `其它`.
    std::fs::write(&path, "其它\t其它\n软体\t软件\n").unwrap();
    let n1 = VariantNormalizer::load_with_user_file(Some(&path));
    assert_eq!(n1.normalize("其它软体想像").as_ref(), "其它软件想象");

    // Step 2: v2 re-enables `其它` (by removing disable line) and overrides `帐户`.
    std::fs::write(&path, "帐户\t银行账户\n").unwrap();
    let n2 = VariantNormalizer::load_with_user_file(Some(&path));
    assert_eq!(n2.normalize("其它帐户软体").as_ref(), "其他银行账户软体");

    // Step 3: delete file -> falls back cleanly to exact 12 builtins.
    std::fs::remove_file(&path).unwrap();
    let n3 = VariantNormalizer::load_with_user_file(Some(&path));
    assert_eq!(n3.rule_count(), 12);
    assert_eq!(n3.normalize("其它帐户").as_ref(), "其他账户");
}

#[test]
fn e2e_1307_static_lexicon_lookup_trait_excludes_user_dict_layer() {
    fn check_static<L: StaticLexiconLookup>(l: &L) {
        assert!(!l.lookup_exact(&syls(&["zhang", "ju", "fu"])).is_empty());
        assert!(
            l.lookup_exact_static_surface_log_prob(&syls(&["zhang", "ju", "fu"]), "张聚夫")
                .is_none(),
            "user-imported layer must be excluded from static surface log_prob"
        );
        assert!(l.lookup_cjk_static_log_prob("张聚夫").is_none());
        assert!(l.lookup_cjk_static_log_prob("你好").is_some());
        assert!(l.is_user_dict_match("zjf", "张聚夫", ShuangpinScheme::Full));
        assert!((l.bigram_bonus("你", "好") - 1.8).abs() < 1e-4);
    }

    let dir = tempfile::tempdir().unwrap();
    let mut base = Lexicon::new();
    base.insert_pinyin_word("你好", "ni hao", -2.1, false);
    base.insert_bigram_boost("你", "好", 1.8);
    let p_base = dir.path().join("static_base.imedict");
    CompiledDictBuilder::from_lexicon(&base)
        .write_to_file(&p_base)
        .unwrap();

    let mut user = Lexicon::new();
    user.insert_pinyin_word("张聚夫", "zhang ju fu", -2.0, false);
    let p_user = dir.path().join("static_user.imedict");
    CompiledDictBuilder::from_lexicon(&user)
        .write_to_file(&p_user)
        .unwrap();

    let mut lex = Lexicon::new();
    lex.mount_compiled_mmap(&p_base).unwrap();
    lex.mount_user_compiled_mmap(&p_user).unwrap();
    check_static(&lex);
}

#[test]
fn e2e_1308_macos_text_replacements_import_compile_mmap_reload_closure() {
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
            INSERT INTO ZTEXTREPLACEMENTENTRY VALUES ('dz', '北京市海淀区', 0);
            INSERT INTO ZTEXTREPLACEMENTENTRY VALUES ('x', 'TooShort', 0);
            INSERT INTO ZTEXTREPLACEMENTENTRY VALUES ('del', 'DeletedPhrase', 1);
            INSERT INTO ZTEXTREPLACEMENTENTRY VALUES ('123', 'NumericKey', 0);",
        )
        .unwrap();
    }

    let mut lex = Lexicon::new();
    let stats = import_macos_text_replacements(&db, &mut lex).unwrap();
    assert_eq!(stats.imported_entries, 2);
    assert_eq!(stats.skipped_rows, 2);

    let p = dir.path().join("repl.imedict");
    CompiledDictBuilder::from_lexicon(&lex)
        .write_to_file(&p)
        .unwrap();
    let mut reloaded = Lexicon::new();
    reloaded.mount_compiled_mmap(&p).unwrap();

    assert!(
        reloaded
            .lookup_skeleton("omw")
            .iter()
            .any(|e| e.surface == "On my way!")
    );
    assert!(
        reloaded
            .lookup_skeleton("dz")
            .iter()
            .any(|e| e.surface == "北京市海淀区")
    );
    assert!(reloaded.lookup_skeleton("del").is_empty());
}

#[test]
fn e2e_1309_tech_cjk_and_english_entries_export_bounds_after_reload() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("export.imedict");
    CompiledDictBuilder::from_lexicon(&matrix_lexicon())
        .write_to_file(&p)
        .unwrap();
    let dict = CompiledDict::open_mmap(&p).unwrap();

    let en = dict.english_entries();
    assert_eq!(en.len(), 14);
    for pair in en.windows(2) {
        assert!(pair[0].log_prob >= pair[1].log_prob - 1e-5);
    }

    let tech_3_4 = dict.tech_cjk_entries(3, 4, 100);
    assert!(
        tech_3_4
            .iter()
            .all(|e| (3..=4).contains(&e.surface.chars().count()))
    );
    assert!(tech_3_4.iter().any(|e| e.surface == "人工智能"));
    assert!(tech_3_4.iter().any(|e| e.surface == "向量化"));
    assert!(!tech_3_4.iter().any(|e| e.surface == "人工"));

    assert_eq!(dict.tech_cjk_entries(2, 6, 2).len(), 2);
    assert!(dict.tech_cjk_entries(2, 6, 0).is_empty());
}

#[test]
fn e2e_1310_route_a_domain_hints_dev_vs_nondev_and_apostrophe_normalization() {
    let mut lex = Lexicon::with_core_grammar();
    lex.insert_english_term("SwiftUI", -2.0, true);
    lex.insert_english_term("Swift", -2.1, true);

    let hints_en = lex.matching_route_a_domain_hints("yong'swiftui'xie", true, 4);
    assert!(
        hints_en.iter().any(|(_, s, _)| s == "SwiftUI"),
        "expected SwiftUI hint in {hints_en:?}"
    );
    // Longest-match dedup suppresses shorter prefix `Swift` when `SwiftUI` matched.
    assert!(
        !hints_en.iter().any(|(_, s, _)| s == "Swift"),
        "shorter prefix Swift should be deduped when SwiftUI matches: {hints_en:?}"
    );

    // Respect max_hits = 0 and short input < 4 chars.
    assert!(
        lex.matching_route_a_domain_hints("swiftui", true, 0)
            .is_empty()
    );
    assert!(lex.matching_route_a_domain_hints("abc", true, 4).is_empty());
}

#[test]
fn e2e_1311_multilayer_english_curated_casing_survives_higher_lowercase_layer() {
    let dir = tempfile::tempdir().unwrap();
    let mut lower_layer = Lexicon::new();
    lower_layer.insert_english_term("github", -1.5, false);
    let p_low = dir.path().join("lower.imedict");
    CompiledDictBuilder::from_lexicon(&lower_layer)
        .write_to_file(&p_low)
        .unwrap();

    let mut lex = Lexicon::new();
    lex.insert_english_term("GitHub", -2.8, true);
    lex.mount_compiled_mmap(&p_low).unwrap();

    let res = lex.lookup_english("github").unwrap();
    assert_eq!(
        res.surface, "GitHub",
        "curated proper casing must not be overwritten by plain lowercase layer"
    );
    assert!((res.log_prob - (-1.5)).abs() < 1e-2);
}

#[test]
fn e2e_1312_polyphone_cjk_static_log_prob_across_heteronyms_after_reload() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("poly.imedict");
    CompiledDictBuilder::from_lexicon(&matrix_lexicon())
        .write_to_file(&p)
        .unwrap();

    let mut mounted = Lexicon::new();
    mounted.mount_compiled_mmap(&p).unwrap();

    for poly in ["银行", "重庆", "会计", "长大"] {
        assert!(
            mounted.lookup_cjk_static_log_prob(poly).is_some(),
            "polyphone word `{poly}` must be found via heteronym enumeration"
        );
    }
    assert!(mounted.lookup_cjk_static_log_prob("张聚夫").is_none());
    assert!(
        mounted
            .lookup_cjk_static_log_prob("超长七字不可能词")
            .is_none()
    );
}

// ============================================================================
// Axis G: Differential, Algebraic & Metamorphic Oracle Verification (E2E-1313..E2E-1328)
// ============================================================================

#[test]
fn e2e_1313_differential_in_memory_vs_bytes_vs_mmap_exact_lookups() {
    let lex = matrix_lexicon();
    let bytes = CompiledDictBuilder::from_lexicon(&lex).build_bytes();
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("diff_exact.imedict");
    std::fs::write(&p, &bytes).unwrap();

    let mut lex_bytes = Lexicon::new();
    lex_bytes.mount_compiled_dict(CompiledDict::from_bytes(bytes).unwrap());
    let mut lex_mmap = Lexicon::new();
    lex_mmap.mount_compiled_mmap(&p).unwrap();

    for q in [
        &["ni", "hao"][..],
        &["zhong", "guo"][..],
        &["zhong", "guo", "ren"][..],
        &["ren", "gong", "zhi", "neng"][..],
        &["xiang", "liang", "hua"][..],
        &["liang", "hua", "tui", "li"][..],
        &["fen", "bu", "shi", "xi", "tong"][..],
        &["shou", "jin", "ti"][..],
        &["tian", "sheng", "wo", "cai", "bi", "you", "yong"][..],
        &["bu", "cun", "zai"][..],
    ] {
        let key = syls(q);
        let a = lex.lookup_exact(&key);
        let b = lex_bytes.lookup_exact(&key);
        let c = lex_mmap.lookup_exact(&key);
        assert_eq!(a, b, "mem vs bytes mismatch on {q:?}");
        assert_eq!(b, c, "bytes vs mmap mismatch on {q:?}");
    }
}

#[test]
fn e2e_1314_differential_in_memory_vs_mmap_skeleton_jianpin() {
    let lex = matrix_lexicon();
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("diff_skel.imedict");
    CompiledDictBuilder::from_lexicon(&lex)
        .write_to_file(&p)
        .unwrap();

    let mut lex_mmap = Lexicon::new();
    lex_mmap.mount_compiled_mmap(&p).unwrap();

    for skel in [
        "nh", "zg", "zhg", "zgr", "rgzn", "xlh", "sjt", "shjt", "zzz",
    ] {
        assert_eq!(
            lex.lookup_skeleton(skel),
            lex_mmap.lookup_skeleton(skel),
            "skeleton `{skel}` diverged between in-memory and mmap"
        );
    }
}

#[test]
fn e2e_1315_differential_in_memory_vs_mmap_english_lookup_and_completions() {
    let lex = matrix_lexicon();
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("diff_en.imedict");
    CompiledDictBuilder::from_lexicon(&lex)
        .write_to_file(&p)
        .unwrap();

    let mut lex_mmap = Lexicon::new();
    lex_mmap.mount_compiled_mmap(&p).unwrap();

    for key in [
        "kubernetes",
        "postgresql",
        "github",
        "macos",
        "typescript",
        "missingword",
    ] {
        let a = lex.lookup_english(key);
        let b = lex_mmap.lookup_english(key);
        assert_eq!(
            a.as_ref().map(|w| &w.surface),
            b.as_ref().map(|w| &w.surface)
        );
        assert_eq!(
            a.as_ref().map(|w| w.is_tech_term),
            b.as_ref().map(|w| w.is_tech_term)
        );
        assert_eq!(
            lex.is_known_valid_english(key),
            lex_mmap.is_known_valid_english(key)
        );
    }

    for pref in ["kube", "post", "type", "zzzz"] {
        let a: Vec<String> = lex
            .complete_english_prefix(pref, 10)
            .into_iter()
            .map(|w| w.surface)
            .collect();
        let b: Vec<String> = lex_mmap
            .complete_english_prefix(pref, 10)
            .into_iter()
            .map(|w| w.surface)
            .collect();
        assert_eq!(a, b, "english prefix `{pref}` diverged");
    }
}

#[test]
fn e2e_1316_differential_in_memory_vs_mmap_cjk_and_bilingual_ngrams() {
    let lex = matrix_lexicon();
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("diff_ng.imedict");
    CompiledDictBuilder::from_lexicon(&lex)
        .write_to_file(&p)
        .unwrap();

    let mut lex_mmap = Lexicon::new();
    lex_mmap.mount_compiled_mmap(&p).unwrap();

    for (a, b) in [
        ("人工", "智能"),
        ("量化", "推理"),
        ("用", "Rust"),
        ("Rust", "编译器"),
        ("无", "记录"),
    ] {
        let mem_v = lex.bigram_bonus(a, b);
        let mm_v = lex_mmap.bigram_bonus(a, b);
        assert!(
            (mem_v - mm_v).abs() < 1e-5,
            "bigram ({a}, {b}) parity failed: mem={mem_v}, mmap={mm_v}"
        );
    }

    for (w1, w2, w3) in [
        ("今天", "天气", "很好"),
        ("端侧", "量化", "推理"),
        ("甲", "乙", "丙"),
    ] {
        let mem_v = lex.trigram_bonus(w1, w2, w3);
        let mm_v = lex_mmap.trigram_bonus(w1, w2, w3);
        assert!(
            (mem_v - mm_v).abs() < 1e-5,
            "trigram ({w1}, {w2}, {w3}) parity failed: mem={mem_v}, mmap={mm_v}"
        );
    }
}

#[test]
fn e2e_1317_differential_in_memory_vs_mmap_continuations() {
    let lex = matrix_lexicon();
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("diff_cont.imedict");
    CompiledDictBuilder::from_lexicon(&lex)
        .write_to_file(&p)
        .unwrap();

    let mut lex_mmap = Lexicon::new();
    lex_mmap.mount_compiled_mmap(&p).unwrap();

    for ctx in [
        "床前明月光",
        "床前明月光，",
        "李白写过天生我材必有用",
        "天生我材必有用！",
        "无匹配句子",
        "",
    ] {
        assert_eq!(
            lex.next_clause_completion(ctx),
            lex_mmap.next_clause_completion(ctx),
            "continuation mismatch on `{ctx}`"
        );
    }
}

#[test]
fn e2e_1318_differential_in_memory_vs_mmap_prefix_and_2syl_completions() {
    let lex = matrix_lexicon();
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("diff_pref.imedict");
    CompiledDictBuilder::from_lexicon(&lex)
        .write_to_file(&p)
        .unwrap();

    let mut lex_mmap = Lexicon::new();
    lex_mmap.mount_compiled_mmap(&p).unwrap();

    for pref in [
        &["ren", "gong", "zhi"][..],
        &["tian", "sheng", "wo"][..],
        &["zhong", "hua", "ren"][..],
        &["shou", "jin", "ti"][..],
    ] {
        let q = syls(pref);
        assert_eq!(
            lex.has_longer_pinyin_prefix(&q),
            lex_mmap.has_longer_pinyin_prefix(&q),
            "has_longer_pinyin_prefix mismatch on {pref:?}"
        );
        assert_eq!(
            lex.complete_pinyin_prefix(&q, 10),
            lex_mmap.complete_pinyin_prefix(&q, 10),
            "complete_pinyin_prefix mismatch on {pref:?}"
        );
    }

    for first in ["gen", "ni", "zhong"] {
        let sid = lookup_syllable(first).unwrap();
        assert_eq!(
            lex.complete_2syl_from_single(sid, 10),
            lex_mmap.complete_2syl_from_single(sid, 10),
            "complete_2syl_from_single mismatch on `{first}`"
        );
    }
}

#[test]
fn e2e_1319_byte_exact_deterministic_rebuild_under_permutations() {
    let words = [
        ("你好", "ni hao", -2.0, false),
        ("中国", "zhong guo", -2.1, false),
        ("人工智能", "ren gong zhi neng", -2.3, true),
        ("瘦金体", "shou jin ti", -2.8, false),
    ];
    let ens = [
        ("Rust", -2.0, true),
        ("Metal", -2.2, true),
        ("Swift", -2.3, true),
    ];
    let bigrams = [("人工", "智能", 2.5), ("端侧", "量化", 2.1)];
    let trigrams = [("今天", "天气", "很好", 2.0), ("端侧", "量化", "推理", 2.4)];
    let conts = [("床前明月光", "疑是地上霜"), ("春眠不觉晓", "处处闻啼鸟")];

    let mut l_fwd = Lexicon::new();
    for &(w, py, lp, t) in &words {
        l_fwd.insert_pinyin_word(w, py, lp, t);
    }
    for &(e, lp, t) in &ens {
        l_fwd.insert_english_term(e, lp, t);
    }
    for &(a, b, s) in &bigrams {
        l_fwd.insert_bigram_boost(a, b, s);
    }
    for &(a, b, c, s) in &trigrams {
        l_fwd.insert_trigram_boost(a, b, c, s);
    }
    for &(a, b) in &conts {
        l_fwd.insert_continuation(a, b);
    }

    let mut l_rev = Lexicon::new();
    for &(a, b) in conts.iter().rev() {
        l_rev.insert_continuation(a, b);
    }
    for &(a, b, c, s) in trigrams.iter().rev() {
        l_rev.insert_trigram_boost(a, b, c, s);
    }
    for &(a, b, s) in bigrams.iter().rev() {
        l_rev.insert_bigram_boost(a, b, s);
    }
    for &(e, lp, t) in ens.iter().rev() {
        l_rev.insert_english_term(e, lp, t);
    }
    for &(w, py, lp, t) in words.iter().rev() {
        l_rev.insert_pinyin_word(w, py, lp, t);
    }

    assert_eq!(
        CompiledDictBuilder::from_lexicon(&l_fwd).build_bytes(),
        CompiledDictBuilder::from_lexicon(&l_rev).build_bytes()
    );
}

#[test]
fn e2e_1320_compiled_dict_header_metadata_matches_builder_exact() {
    let lex = matrix_lexicon();
    let bytes = CompiledDictBuilder::from_lexicon(&lex).build_bytes();
    assert_eq!(&bytes[0..8], b"CHIMED02");
    assert!(bytes.len() > 48);

    let dict = CompiledDict::from_bytes(bytes.clone()).unwrap();
    assert_eq!(dict.pinyin_group_count(), lex.pinyin_key_count());
    assert_eq!(dict.continuation_count(), lex.continuation_count());
    // Rebuilding from identical lexicon produces identical byte length and SHA-like byte equality.
    assert_eq!(CompiledDictBuilder::from_lexicon(&lex).build_bytes(), bytes);
}

#[test]
fn e2e_1321_variant_normalizer_strict_idempotency_oracle() {
    let norm = VariantNormalizer::with_user_tsv("软体\t软件\n连结\t连接\n");
    for sample in [
        "为甚么这部份人的想像里甚么都能像征",
        "接著查其它帐户座标帐号布署机率",
        "点击连结下载软体，难以想像",
        "正常大陆规范汉字句子，登录系统，Rust Metal 3.1 🦀",
        "",
    ] {
        let once = norm.normalize(sample);
        let twice = norm.normalize(&once);
        assert_eq!(once, twice, "idempotency failed on `{sample}`");
        assert!(
            matches!(twice, Cow::Borrowed(_)),
            "second pass must be zero-alloc Borrowed for `{sample}`"
        );
    }
}

#[test]
fn e2e_1322_variant_normalizer_non_mutation_of_clean_and_context_dependent_text() {
    let norm = VariantNormalizer::with_builtin_rules();
    for clean in [
        "登录系统与登陆诺曼底都应保持原样",
        "一部分人为什么想象象征接着几率账户其他坐标账号部署",
        "Kubernetes PostgreSQL GitHub macOS 2026",
        "1234567890 !@#$%^&*()",
        "",
    ] {
        let res = norm.normalize(clean);
        assert!(
            matches!(res, Cow::Borrowed(_)),
            "clean text `{clean}` must not allocate"
        );
        assert_eq!(res.as_ref(), clean);
    }
}

#[test]
fn e2e_1323_deduplication_max_log_prob_and_strict_descending_order_oracle() {
    let mut lex = Lexicon::new();
    lex.insert_pinyin_word("甲词", "ce shi", -5.0, false);
    lex.insert_pinyin_word("甲词", "ce shi", -2.5, true);
    lex.insert_pinyin_word("甲词", "ce shi", -4.0, false);
    lex.insert_pinyin_word("乙词", "ce shi", -3.2, false);
    lex.insert_pinyin_word("丙词", "ce shi", -1.8, false);

    let hits = lex.lookup_exact(&syls(&["ce", "shi"]));
    assert_eq!(hits.len(), 3);
    assert_eq!(hits[0].surface, "丙词");
    assert_eq!(hits[1].surface, "甲词");
    assert!((hits[1].log_prob - (-2.5)).abs() < 1e-5);
    assert!(hits[1].is_tech_term);
    assert_eq!(hits[2].surface, "乙词");
    for w in hits.windows(2) {
        assert!(w[0].log_prob >= w[1].log_prob);
    }
}

#[test]
fn e2e_1324_compiled_dict_bucket_cap_invariants() {
    let mut lex = Lexicon::new();
    for i in 0..18u32 {
        let lp = -2.0 - (i as f32) * 0.1;
        lex.insert_pinyin_word(format!("单{i}"), "ni", lp, false);
        lex.insert_pinyin_word(format!("双词{i}"), "ni hao", lp, false);
    }
    let dict =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&lex).build_bytes()).unwrap();

    let mut single = Vec::new();
    dict.lookup_exact_into(&syls(&["ni"]), 36, &mut single);
    assert_eq!(
        single.len(),
        18,
        "single-syllable bucket must not cap at 10"
    );

    let mut multi = Vec::new();
    dict.lookup_exact_into(&syls(&["ni", "hao"]), 36, &mut multi);
    assert_eq!(multi.len(), 10, "multi-syllable compiled bucket caps at 10");

    let mut skel = Vec::new();
    dict.lookup_skeleton_into("nh", 20, &mut skel);
    assert_eq!(skel.len(), 5, "compiled skeleton bucket caps at 5");
}

#[test]
fn e2e_1325_decode_dict_text_bytes_encoding_metamorphic_equivalence() {
    let canonical = "瘦金体\tshou jin ti\t1200\n兰亭序\tlan ting xu\t900\nRust\n";
    let mut utf8_bom = vec![0xEF, 0xBB, 0xBF];
    utf8_bom.extend_from_slice(canonical.as_bytes());
    let utf16le = encode_utf16le(canonical, true);
    let utf16be = encode_utf16be(canonical, true);
    let (gb18030, _, _) = encoding_rs::GB18030.encode(canonical);

    for enc in [
        canonical.as_bytes(),
        utf8_bom.as_slice(),
        utf16le.as_slice(),
        utf16be.as_slice(),
        gb18030.as_ref(),
    ] {
        assert_eq!(decode_dict_text_bytes(enc), canonical);
    }
}

#[test]
fn e2e_1326_tsv_weight_to_log_prob_monotonic_and_bounded_oracle() {
    let weights = [1, 10, 100, 1_000, 10_000, 10_000_000];
    let mut prev_lp = f32::NEG_INFINITY;
    for (idx, w) in weights.iter().enumerate() {
        let mut lex = Lexicon::new();
        let line = format!("测词{idx}\tce ci\t{w}\n");
        assert_eq!(parse_tsv_dict(&line, &mut lex).imported_entries, 1);
        let lp = lex.lookup_exact(&syls(&["ce", "ci"]))[0].log_prob;
        assert!(
            (-6.5..=-2.5).contains(&lp),
            "lp={lp} out of bounds for w={w}"
        );
        assert!(lp >= prev_lp - 1e-6, "non-monotonic lp: {prev_lp} -> {lp}");
        prev_lp = lp;
    }
}

#[test]
fn e2e_1327_english_correction_never_returns_self_and_always_applies_penalty() {
    let lex = matrix_lexicon();
    for valid in ["review", "commit", "truly", "separate", "tomorrow"] {
        let hits = lex.correct_english_word(valid, 10);
        assert!(
            hits.iter()
                .all(|(w, _, _)| !w.surface.eq_ignore_ascii_case(valid)),
            "exact word `{valid}` must never suggest itself: {hits:?}"
        );
        for (entry, ranked_score, _) in hits {
            assert!(
                ranked_score < entry.log_prob,
                "edit penalty must strictly reduce score: {ranked_score} vs {}",
                entry.log_prob
            );
        }
    }
}

#[test]
fn e2e_1328_annotate_chinese_word_override_dominance_and_purity_oracle() {
    let mut ov = HashMap::new();
    ov.insert("你好", "custom override");
    assert_eq!(
        annotate_chinese_word("你好", &ov).as_deref(),
        Some("custom override")
    );
    let empty = HashMap::<&str, &str>::new();
    assert_eq!(
        annotate_chinese_word("你好", &empty).as_deref(),
        Some("ni hao")
    );
    assert_eq!(annotate_chinese_word("Rust", &empty), None);
    assert_eq!(annotate_chinese_word("你好Rust", &empty), None);
    assert_eq!(annotate_chinese_word("", &empty), None);
}

// ============================================================================
// Axis H: Fault Injection, Binary Corruption, Hostile Inputs & Concurrency (E2E-1329..E2E-1344)
// ============================================================================

#[test]
fn e2e_1329_imedict_bad_magic_and_bad_version_rejection() {
    let valid = CompiledDictBuilder::from_lexicon(&matrix_lexicon()).build_bytes();
    for magic in [
        b"CHIMED00",
        b"CHIMED03",
        b"CHIMED99",
        b"\x00\x00\x00\x00\x00\x00\x00\x00",
        b"20DEMIHC",
    ] {
        let mut bad = valid.clone();
        bad[0..8].copy_from_slice(magic);
        assert!(
            matches!(
                CompiledDict::from_bytes(bad),
                Err(LexiconError::InvalidCompiledDict(_))
            ),
            "magic {magic:?} must be rejected"
        );
    }
}

#[test]
fn e2e_1330_imedict_oob_internal_record_offsets_all_rejected() {
    let valid = CompiledDictBuilder::from_lexicon(&matrix_lexicon()).build_bytes();
    let rd = |off: usize| u32::from_le_bytes(valid[off..off + 4].try_into().unwrap()) as usize;
    let pg = rd(8);
    let sg = rd(12);
    let ec = rd(16);
    let wc = rd(20);
    let bc = rd(24);
    let tc = rd(36);

    let pinyin_off = 48usize;
    let skel_off = pinyin_off + pg * 16;
    let eng_off = skel_off + sg * 16;
    let word_off = eng_off + ec * 16;
    let cont_off = word_off + wc * 12 + bc * 16 + tc * 16;

    for (label, patch_off) in [
        ("pinyin.syl_idx", pinyin_off),
        ("pinyin.rec_start", pinyin_off + 8),
        ("skeleton.key_off", skel_off),
        ("skeleton.rec_start", skel_off + 8),
        ("english.low_off", eng_off),
        ("english.surf_off", eng_off + 8),
        ("word.str_off", word_off),
        ("continuation.str_off", cont_off + 8),
    ] {
        let mut bad = valid.clone();
        bad[patch_off..patch_off + 4].copy_from_slice(&0x0FFF_FFFFu32.to_le_bytes());
        assert!(
            matches!(
                CompiledDict::from_bytes(bad),
                Err(LexiconError::InvalidCompiledDict(_))
            ),
            "OOB internal offset `{label}` at byte {patch_off} must return InvalidCompiledDict"
        );
    }
}

#[test]
fn e2e_1331_imedict_corrupt_utf8_in_string_arena_mem_and_mmap_rejected() {
    let valid = CompiledDictBuilder::from_lexicon(&matrix_lexicon()).build_bytes();
    let rd = |off: usize| u32::from_le_bytes(valid[off..off + 4].try_into().unwrap()) as usize;
    let str_len = rd(32);
    let str_off = valid.len() - str_len;
    let dir = tempfile::tempdir().unwrap();

    for (idx, pos) in [str_off, str_off + str_len / 2, valid.len() - 1]
        .into_iter()
        .enumerate()
    {
        let mut bad = valid.clone();
        bad[pos] = 0xFF;
        assert!(matches!(
            CompiledDict::from_bytes(bad.clone()),
            Err(LexiconError::InvalidCompiledDict(_))
        ));
        let p = dir.path().join(format!("bad_utf8_{idx}.imedict"));
        std::fs::write(&p, &bad).unwrap();
        assert!(matches!(
            CompiledDict::open_mmap(&p),
            Err(LexiconError::InvalidCompiledDict(_))
        ));
    }
}

#[test]
fn e2e_1332_imedict_exhaustive_every_prefix_truncation_rejected() {
    let mut small = Lexicon::new();
    small.insert_pinyin_word("你好", "ni hao", -2.0, false);
    small.insert_english_term("Rust", -2.0, true);
    small.insert_bigram_boost("你", "好", 1.5);
    small.insert_continuation("床前明月光", "疑是地上霜");
    let valid = CompiledDictBuilder::from_lexicon(&small).build_bytes();

    for len in 0..valid.len() {
        let mut trunc = valid[..len].to_vec();
        // Keep a valid test of every prefix length `0..valid.len()`.
        assert!(
            CompiledDict::from_bytes(std::mem::take(&mut trunc)).is_err(),
            "prefix length {len}/{} unexpectedly accepted",
            valid.len()
        );
    }
}

#[test]
fn e2e_1333_imedict_header_all_384_single_bit_flips_zero_panic() {
    let valid = CompiledDictBuilder::from_lexicon(&matrix_lexicon()).build_bytes();
    for byte_idx in 0..48 {
        for bit in 0..8u8 {
            let mut flipped = valid.clone();
            flipped[byte_idx] ^= 1u8 << bit;
            if let Ok(dict) = CompiledDict::from_bytes(flipped) {
                let mut out = Vec::new();
                dict.lookup_exact_into(&syls(&["ni", "hao"]), 5, &mut out);
                let _ = dict.lookup_english("github");
                let _ = dict.bigram_bonus("人工", "智能");
                let _ = dict.trigram_bonus("今天", "天气", "很好");
                let _ = dict.lookup_continuation("床前明月光");
            }
        }
    }
}

#[test]
fn e2e_1334_scel_fault_injection_bad_magic_truncated_and_oob_lengths() {
    let mut lex = Lexicon::new();
    assert!(matches!(
        parse_scel_bytes(&[], &mut lex),
        Err(LexiconError::InvalidScel(_))
    ));
    assert!(matches!(
        parse_scel_bytes(&vec![0u8; 0x2627], &mut lex),
        Err(LexiconError::InvalidScel(_))
    ));
    let mut bad_magic = vec![0u8; 0x2700];
    bad_magic[0..4].copy_from_slice(b"XXXX");
    assert!(matches!(
        parse_scel_bytes(&bad_magic, &mut lex),
        Err(LexiconError::InvalidScel(_))
    ));

    // OOB internal word length & ext length inside valid header must never panic.
    let mut oob = build_synthetic_scel(0x44, &[(&["ni", "hao"], &[("你好", 100)])]);
    oob[0x2628 + 8..0x2628 + 10].copy_from_slice(&u16::MAX.to_le_bytes());
    let st = parse_scel_bytes(&oob, &mut lex).unwrap();
    assert_eq!(st.imported_entries, 0);

    // 0x45 alt header shorter than 0x26C4 must not panic.
    let mut alt_short = vec![0u8; 0x2630];
    alt_short[0..4].copy_from_slice(b"\x40\x15\x00\x00");
    alt_short[4] = 0x45;
    let _ = parse_scel_bytes(&alt_short, &mut lex);
}

#[test]
fn e2e_1335_bdict_fault_injection_bad_magic_oob_end_and_bad_indices() {
    let mut lex = Lexicon::new();
    assert!(matches!(
        parse_bdict_bytes(&[], &mut lex),
        Err(LexiconError::InvalidBdict(_))
    ));
    assert!(matches!(
        parse_bdict_bytes(&vec![0u8; 0x34F], &mut lex),
        Err(LexiconError::InvalidBdict(_))
    ));
    let mut bad_magic = vec![0u8; 0x400];
    bad_magic[0..4].copy_from_slice(b"nope");
    assert!(matches!(
        parse_bdict_bytes(&bad_magic, &mut lex),
        Err(LexiconError::InvalidBdict(_))
    ));

    // OOB end_offset (`u32::MAX`) + invalid initial/final indices `255` -> skipped safely.
    let mut bad_idx = build_synthetic_bdict(&[(&[(255, 255), (200, 200)], "错词")]);
    bad_idx[0x70..0x74].copy_from_slice(&u32::MAX.to_le_bytes());
    let st = parse_bdict_bytes(&bad_idx, &mut lex).unwrap();
    assert_eq!(st.imported_entries, 0);
    assert!(st.skipped_rows >= 1);

    // Huge syl_len = 500 (> 32) breaks cleanly with zero panic.
    let mut huge_syl = vec![0u8; 0x380];
    huge_syl[0..4].copy_from_slice(b"bipt");
    huge_syl[0x70..0x74].copy_from_slice(&0x380u32.to_le_bytes());
    huge_syl[0x350..0x352].copy_from_slice(&500u16.to_le_bytes());
    assert_eq!(
        parse_bdict_bytes(&huge_syl, &mut lex)
            .unwrap()
            .imported_entries,
        0
    );
}

#[test]
fn e2e_1336_hostile_bom_bidi_nul_and_10kb_lines_in_text_importers() {
    let huge_line = format!("{}\t{}\t100\n", "测".repeat(3500), "ce ".repeat(3500));
    let payload = format!(
        "\u{FEFF}\u{202E}bidi\t\0bad\r\n\u{200D}\t\t\n{huge_line}\u{FEFF}有效词\tyou xiao \
         ci\t800\r\n"
    );
    let mut lex = Lexicon::new();
    let stats = parse_tsv_dict(&payload, &mut lex);
    assert!(stats.imported_entries >= 1);
    assert_eq!(
        lex.lookup_exact(&syls(&["you", "xiao", "ci"]))[0].surface,
        "有效词"
    );

    let rime_payload = format!("---\nname: hostile\n...\n{payload}");
    let mut lex2 = Lexicon::new();
    let stats2 = parse_rime_dict_yaml(&rime_payload, &mut lex2);
    assert!(stats2.imported_entries >= 1);
    assert_eq!(
        lex2.lookup_exact(&syls(&["you", "xiao", "ci"]))[0].surface,
        "有效词"
    );
}

#[test]
fn e2e_1337_hostile_variants_tsv_cyclic_bidi_nul_and_10kb_lines() {
    let huge = format!("{}\t{}\n", "甲".repeat(3500), "乙".repeat(3500));
    let tsv = format!(
        "\u{FEFF}# hostile\n\u{202E}bad\n\0\t\0\n\t\t\n甲甲\t乙乙\n乙乙\t甲甲\n{huge}连结\t连接\n"
    );
    let norm = VariantNormalizer::with_user_tsv(&tsv);
    // Single-pass guarantees cyclic rules terminate immediately without infinite loops.
    assert_eq!(norm.normalize("甲甲和乙乙连结").as_ref(), "乙乙和甲甲连接");

    let dir = tempfile::tempdir().unwrap();
    let bin_path = dir.path().join("binary_junk.tsv");
    std::fs::write(&bin_path, [0xFF, 0xFE, 0x00, 0xD8, 0xFF, 0xFF]).unwrap();
    let norm_bin = VariantNormalizer::load_with_user_file(Some(&bin_path));
    assert_eq!(norm_bin.normalize("难以想像").as_ref(), "难以想象");
}

#[test]
fn e2e_1338_decode_dict_text_bytes_hostile_byte_streams_zero_panic() {
    let cases: Vec<Vec<u8>> = vec![
        vec![],
        vec![0xFF],
        vec![0xEF, 0xBB],
        vec![0xFF, 0xFE, 0x41],
        vec![0xFE, 0xFF, 0x00],
        vec![0xFF, 0xFE, 0x00, 0xD8, 0x41, 0x00], // lone high surrogate
        vec![0x00; 128],
        vec![0xFF; 128],
    ];
    for c in cases {
        let s = decode_dict_text_bytes(&c);
        let _ = s.len();
    }
}

#[test]
fn e2e_1339_ngram_and_continuation_tsv_hostile_inputs() {
    let mut lex = Lexicon::new();
    let huge = "词".repeat(3500);
    let ng = [
        "# c".to_string(),
        "2\ta\tb\tnot_a_float".to_string(),
        "99\ta\tb\t1.0".to_string(),
        "2\t\t\t1.0".to_string(),
        format!("2\t{huge}\t后\t1.5"),
        "2\t正常\t有效\t2.2".to_string(),
    ]
    .join("\n");
    let n = lex.load_ngram_tsv(&ng);
    assert!(n >= 2);
    assert!((lex.bigram_bonus("正常", "有效") - 2.2).abs() < 1e-4);

    let cont = format!("\t\n只左列\n\t只右列\n{huge}\t{huge}\n床前明月光\t疑是地上霜\n");
    let c = lex.load_continuations_tsv(&cont);
    assert!(c >= 1);
    assert_eq!(
        lex.next_clause_completion("床前明月光").as_deref(),
        Some("疑是地上霜")
    );
}

#[test]
fn e2e_1340_macos_text_replacements_fault_matrix() {
    let dir = tempfile::tempdir().unwrap();
    let mut lex = Lexicon::new();

    // Empty SQLite file with no ZTEXTREPLACEMENTENTRY table -> Sqlite error.
    let empty_schema = dir.path().join("no_table.db");
    {
        let conn = Connection::open(&empty_schema).unwrap();
        conn.execute_batch("CREATE TABLE unrelated (id INTEGER);")
            .unwrap();
    }
    assert!(matches!(
        import_macos_text_replacements(&empty_schema, &mut lex),
        Err(LexiconError::Sqlite(_))
    ));

    // Table with NULL rows skipped cleanly by WHERE clause.
    let null_rows = dir.path().join("nulls.db");
    {
        let conn = Connection::open(&null_rows).unwrap();
        conn.execute_batch(
            "CREATE TABLE ZTEXTREPLACEMENTENTRY (
                ZSHORTCUT TEXT, ZPHRASE TEXT, ZWASDELETED INTEGER
            );
            INSERT INTO ZTEXTREPLACEMENTENTRY VALUES (NULL, 'ignored', 0);
            INSERT INTO ZTEXTREPLACEMENTENTRY VALUES ('ok', NULL, 0);",
        )
        .unwrap();
    }
    let st = import_macos_text_replacements(&null_rows, &mut lex).unwrap();
    assert_eq!(st.imported_entries, 0);
}

#[test]
fn e2e_1341_compiled_dict_open_mmap_directory_zero_byte_and_missing() {
    let dir = tempfile::tempdir().unwrap();
    assert!(CompiledDict::open_mmap(dir.path()).is_err());

    let zero = dir.path().join("zero.imedict");
    std::fs::write(&zero, b"").unwrap();
    assert!(CompiledDict::open_mmap(&zero).is_err());

    let missing = dir.path().join("does_not_exist.imedict");
    assert!(CompiledDict::open_mmap(&missing).is_err());
}

#[test]
fn e2e_1342_eight_thread_concurrent_mmap_compiled_dict_stress() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("concurrent.imedict");
    CompiledDictBuilder::from_lexicon(&matrix_lexicon())
        .write_to_file(&p)
        .unwrap();

    let dict = Arc::new(CompiledDict::open_mmap(&p).unwrap());
    let mut handles = Vec::new();
    for tid in 0..8usize {
        let d = Arc::clone(&dict);
        handles.push(thread::spawn(move || {
            let mut buf = Vec::new();
            let q_nihao = syls(&["ni", "hao"]);
            let q_rgzn = syls(&["ren", "gong", "zhi"]);
            for iter in 0..400usize {
                buf.clear();
                d.lookup_exact_into(&q_nihao, 5, &mut buf);
                assert_eq!(buf[0].surface, "你好");

                buf.clear();
                d.lookup_skeleton_into("rgzn", 5, &mut buf);
                assert!(buf.iter().any(|w| w.surface == "人工智能"));

                buf.clear();
                d.complete_pinyin_prefix_into(&q_rgzn, 5, &mut buf);
                assert!(buf.iter().any(|w| w.surface == "人工智能"));

                assert_eq!(
                    d.lookup_english("kubernetes").unwrap().surface,
                    "Kubernetes"
                );
                assert!((d.bigram_bonus("人工", "智能") - 2.85).abs() < 1e-4);
                assert!((d.trigram_bonus("今天", "天气", "很好") - 2.30).abs() < 1e-4);
                assert_eq!(d.lookup_continuation("床前明月光"), Some("，疑是地上霜"));

                if (iter + tid) % 50 == 0 {
                    assert!(!d.tech_cjk_entries(2, 5, 16).is_empty());
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_1343_eight_thread_concurrent_stacked_lexicon_reader_stress() {
    let dir = tempfile::tempdir().unwrap();
    let p_base = dir.path().join("stack_base.imedict");
    CompiledDictBuilder::from_lexicon(&matrix_lexicon())
        .write_to_file(&p_base)
        .unwrap();

    let mut user = Lexicon::new();
    user.insert_pinyin_word("张聚夫", "zhang ju fu", -2.2, false);
    let p_user = dir.path().join("stack_user.imedict");
    CompiledDictBuilder::from_lexicon(&user)
        .write_to_file(&p_user)
        .unwrap();

    let mut stacked = Lexicon::new();
    stacked.mount_compiled_mmap(&p_base).unwrap();
    stacked.mount_user_compiled_mmap(&p_user).unwrap();
    stacked.insert_pinyin_word("叠加词", "die jia ci", -2.0, true);

    let shared = Arc::new(stacked);
    let mut handles = Vec::new();
    for _ in 0..8 {
        let l = Arc::clone(&shared);
        handles.push(thread::spawn(move || {
            let q_dj = syls(&["die", "jia", "ci"]);
            let q_rg = syls(&["ren", "gong", "zhi"]);
            for _ in 0..300 {
                assert_eq!(l.lookup_exact(&q_dj)[0].surface, "叠加词");
                assert!(l.is_user_dict_match("zjf", "张聚夫", ShuangpinScheme::Full));
                assert!(!l.complete_pinyin_prefix(&q_rg, 5).is_empty());
                assert!(
                    l.correct_english_word("reivew", 3)
                        .iter()
                        .any(|(w, _, _)| w.surface == "review")
                );
                assert_eq!(
                    l.next_clause_completion("床前明月光，").as_deref(),
                    Some("疑是地上霜")
                );
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_1344_eight_thread_concurrent_variant_normalizer_stress() {
    let norm = Arc::new(VariantNormalizer::with_user_tsv("软体\t软件\n其它\t其它\n"));
    let mut handles = Vec::new();
    for tid in 0..8usize {
        let n = Arc::clone(&norm);
        handles.push(thread::spawn(move || {
            for i in 0..500usize {
                if (i + tid) % 3 == 0 {
                    assert_eq!(
                        n.normalize("为甚么这部份软体难以想像").as_ref(),
                        "为什么这部分软件难以想象"
                    );
                } else if (i + tid) % 3 == 1 {
                    let clean = n.normalize("登录系统与其它正常句子");
                    assert!(matches!(clean, Cow::Borrowed(_)));
                } else {
                    assert_eq!(
                        n.normalize("接著看帐户座标布署").as_ref(),
                        "接着看账户坐标部署"
                    );
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}
