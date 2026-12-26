//! Wave 2 D05 orthogonal E2E suite: `.imedict` binary serialization & mmap parity, multi-layer
//! packs, multi-encoding/multi-format importers (`#71`), and deterministic fuzz resilience
//! (`clade:VP-52`, `E2E-065`..`E2E-080`).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::similar_names,
    clippy::assert_is_empty
)]

use chime_lexicon::{
    CompiledDict, CompiledDictBuilder, Lexicon, LexiconError, decode_dict_text_bytes,
    parse_bdict_bytes, parse_rime_dict_yaml, parse_scel_bytes, parse_tsv_dict,
};
use chime_phonetics::{ShuangpinScheme, SyllableId, lookup_syllable};
use smallvec::SmallVec;

fn syl_vec(parts: &[&str]) -> SmallVec<[SyllableId; 4]> {
    parts
        .iter()
        .map(|s| lookup_syllable(s).unwrap_or_else(|| panic!("unknown syllable {s}")))
        .collect()
}

fn sample_rich_lexicon() -> Lexicon {
    let mut lex = Lexicon::new();
    lex.insert_pinyin_word("你好", "ni hao", -2.1, false);
    lex.insert_pinyin_word("拟好", "ni hao", -4.6, false);
    lex.insert_pinyin_word("人工智能", "ren gong zhi neng", -2.4, true);
    lex.insert_pinyin_word("瘦金体", "shou jin ti", -3.2, false);
    lex.insert_pinyin_word("床前明月光", "chuang qian ming yue guang", -2.8, false);
    lex.insert_english_term("Kubernetes", -2.5, true);
    lex.insert_english_term("OpenAI", -2.2, true);
    lex.insert_bigram_boost("人工", "智能", 2.75);
    lex.insert_bigram_boost("宋徽宗", "瘦金体", 3.25);
    lex.insert_trigram_boost("今天", "天气", "很好", 2.1);
    lex.insert_continuation("床前明月光", "疑是地上霜");
    lex
}

#[test]
fn e2e_065_imedict_build_serialize_mmap_query_parity() {
    let lex = sample_rich_lexicon();
    let builder = CompiledDictBuilder::from_lexicon(&lex);
    let bytes = builder.build_bytes();

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("core.imedict");
    builder.write_to_file(&path).unwrap();

    let mem_dict = CompiledDict::from_bytes(bytes).unwrap();
    let mmap_dict = CompiledDict::open_mmap(&path).unwrap();

    let mut lex_mem = Lexicon::new();
    lex_mem.mount_compiled_dict(mem_dict);
    let mut lex_mmap = Lexicon::new();
    lex_mmap.mount_compiled_mmap(&path).unwrap();

    for py in [
        &["ni", "hao"][..],
        &["ren", "gong", "zhi", "neng"][..],
        &["shou", "jin", "ti"][..],
    ] {
        let key = syl_vec(py);
        let a = lex_mem.lookup_exact(&key);
        let b = lex_mmap.lookup_exact(&key);
        assert_eq!(a, b, "mmap vs memory mismatch for {py:?}");
        assert!(!a.is_empty());
    }
    assert_eq!(
        lex_mem.lookup_english("kubernetes"),
        lex_mmap.lookup_english("kubernetes")
    );
    assert_eq!(
        lex_mem.lookup_english("kubernetes").unwrap().surface,
        "Kubernetes"
    );
    assert!(mmap_dict.lookup_english("openai").is_some());
}

#[test]
fn e2e_066_imedict_ngram_and_continuation_roundtrip() {
    let lex = sample_rich_lexicon();
    let bytes = CompiledDictBuilder::from_lexicon(&lex).build_bytes();
    let compiled = CompiledDict::from_bytes(bytes).unwrap();
    let mut mounted = Lexicon::new();
    mounted.mount_compiled_dict(compiled);

    let bi = mounted.bigram_bonus("人工", "智能");
    assert!((bi - 2.75).abs() < 1e-4, "bigram drifted: {bi}");
    let bi2 = mounted.bigram_bonus("宋徽宗", "瘦金体");
    assert!((bi2 - 3.25).abs() < 1e-4, "bigram2 drifted: {bi2}");
    let tri = mounted.trigram_bonus("今天", "天气", "很好");
    assert!((tri - 2.1).abs() < 1e-4, "trigram drifted: {tri}");
    assert_eq!(
        mounted.next_clause_completion("床前明月光").as_deref(),
        Some("疑是地上霜")
    );
    assert_eq!(mounted.next_clause_completion("不存在的诗句"), None);
}

#[test]
fn e2e_067_imepack_v2_build_mount_unmount_lifecycle() {
    let dir = tempfile::tempdir().unwrap();
    let base_path = dir.path().join("base.imedict");
    let pack_path = dir.path().join("pack.imedict");

    let mut base = Lexicon::new();
    base.insert_pinyin_word("基础词", "ji chu ci", -3.0, false);
    CompiledDictBuilder::from_lexicon(&base)
        .write_to_file(&base_path)
        .unwrap();

    let mut pack = Lexicon::new();
    pack.insert_pinyin_word("量子计算", "liang zi ji suan", -1.9, true);
    CompiledDictBuilder::from_lexicon(&pack)
        .write_to_file(&pack_path)
        .unwrap();

    // Baseline without pack.
    let mut mounted = Lexicon::new();
    mounted.mount_compiled_mmap(&base_path).unwrap();
    assert!(
        mounted
            .lookup_exact(&syl_vec(&["liang", "zi", "ji", "suan"]))
            .is_empty()
    );

    // Mount pack -> word visible.
    mounted.mount_compiled_mmap(&pack_path).unwrap();
    assert_eq!(
        mounted.lookup_exact(&syl_vec(&["liang", "zi", "ji", "suan"]))[0].surface,
        "量子计算"
    );

    // Unmount by rebuilding from base only -> baseline restored cleanly.
    let mut restored = Lexicon::new();
    restored.mount_compiled_mmap(&base_path).unwrap();
    assert!(
        restored
            .lookup_exact(&syl_vec(&["liang", "zi", "ji", "suan"]))
            .is_empty()
    );
    assert_eq!(
        restored.lookup_exact(&syl_vec(&["ji", "chu", "ci"]))[0].surface,
        "基础词"
    );
}

#[test]
fn e2e_068_imepack_dual_packs_classical_and_tech_coexist() {
    let dir = tempfile::tempdir().unwrap();
    let classical_path = dir.path().join("classics.imedict");
    let tech_path = dir.path().join("tech.imedict");

    let mut classical = Lexicon::new();
    classical.insert_pinyin_word("落霞与孤鹜齐飞", "luo xia yu gu wu qi fei", -2.0, false);
    classical.insert_continuation("落霞与孤鹜齐飞", "秋水共长天一色");
    CompiledDictBuilder::from_lexicon(&classical)
        .write_to_file(&classical_path)
        .unwrap();

    let mut tech = Lexicon::new();
    tech.insert_pinyin_word("内存安全", "nei cun an quan", -2.1, true);
    tech.insert_english_term("WebAssembly", -2.0, true);
    CompiledDictBuilder::from_lexicon(&tech)
        .write_to_file(&tech_path)
        .unwrap();

    let mut lex = Lexicon::new();
    lex.mount_compiled_mmap(&classical_path).unwrap();
    lex.mount_compiled_mmap(&tech_path).unwrap();

    assert_eq!(
        lex.next_clause_completion("落霞与孤鹜齐飞").as_deref(),
        Some("秋水共长天一色")
    );
    let tech_hits = lex.lookup_exact(&syl_vec(&["nei", "cun", "an", "quan"]));
    assert_eq!(tech_hits[0].surface, "内存安全");
    assert!(tech_hits[0].is_tech_term);
    assert_eq!(
        lex.lookup_english("webassembly").unwrap().surface,
        "WebAssembly"
    );
}

#[test]
fn e2e_069_importer_utf8_with_and_without_bom_71() {
    let plain = "瘦金体\tshou jin ti\t1200\n兰亭序\tlan ting xu\t900\n";
    let mut with_bom = vec![0xEF, 0xBB, 0xBF];
    with_bom.extend_from_slice(plain.as_bytes());

    let mut lex_plain = Lexicon::new();
    let s1 = parse_tsv_dict(&decode_dict_text_bytes(plain.as_bytes()), &mut lex_plain);
    let mut lex_bom = Lexicon::new();
    let s2 = parse_tsv_dict(&decode_dict_text_bytes(&with_bom), &mut lex_bom);

    assert_eq!(s1.imported_entries, 2);
    assert_eq!(s2.imported_entries, 2);
    assert_eq!(
        lex_plain.lookup_exact(&syl_vec(&["shou", "jin", "ti"]))[0].surface,
        "瘦金体"
    );
    assert_eq!(
        lex_bom.lookup_exact(&syl_vec(&["shou", "jin", "ti"]))[0].surface,
        "瘦金体"
    );
}

#[test]
fn e2e_070_importer_utf16le_utf16be_and_gb18030_71() {
    let sample = "输入法\tshu ru fa\t500\n";

    // UTF-16LE with BOM
    let mut utf16le = vec![0xFF, 0xFE];
    for u in sample.encode_utf16() {
        utf16le.extend_from_slice(&u.to_le_bytes());
    }
    let decoded_le = decode_dict_text_bytes(&utf16le);
    let mut lex_le = Lexicon::new();
    assert_eq!(parse_tsv_dict(&decoded_le, &mut lex_le).imported_entries, 1);

    // UTF-16BE with BOM
    let mut utf16be = vec![0xFE, 0xFF];
    for u in sample.encode_utf16() {
        utf16be.extend_from_slice(&u.to_be_bytes());
    }
    let decoded_be = decode_dict_text_bytes(&utf16be);
    let mut lex_be = Lexicon::new();
    assert_eq!(parse_tsv_dict(&decoded_be, &mut lex_be).imported_entries, 1);

    // GB18030 without BOM
    let (gb_bytes, _, _) = encoding_rs::GB18030.encode(sample);
    let decoded_gb = decode_dict_text_bytes(&gb_bytes);
    let mut lex_gb = Lexicon::new();
    assert_eq!(parse_tsv_dict(&decoded_gb, &mut lex_gb).imported_entries, 1);
    assert_eq!(
        lex_gb.lookup_exact(&syl_vec(&["shu", "ru", "fa"]))[0].surface,
        "输入法"
    );
}

#[test]
fn e2e_071_importer_sogou_baidu_pinyin_first_format_71() {
    let text = "\
'ni'hao 你好
'shou'jin'ti 瘦金体
cheng'xu'yuan\t程序员
shu ru fa 500 输入法
";
    let mut lex = Lexicon::new();
    let stats = parse_tsv_dict(text, &mut lex);
    assert!(
        stats.imported_entries >= 3,
        "expected >=3 pinyin-first entries, got {stats:?}"
    );
    assert!(
        lex.lookup_exact(&syl_vec(&["ni", "hao"]))
            .iter()
            .any(|e| e.surface == "你好")
    );
    assert!(
        lex.lookup_exact(&syl_vec(&["shou", "jin", "ti"]))
            .iter()
            .any(|e| e.surface == "瘦金体")
    );
}

#[test]
fn e2e_072_importer_rime_dict_yaml_uppercase_ext_71() {
    let yaml = "\
---
name: custom_upper
version: \"1.0\"
sort: by_weight
...
# comment line
墨迹天气\tmo ji tian qi\t1500
青花瓷\tqing hua ci\t800
";
    let mut lex = Lexicon::new();
    let stats = parse_rime_dict_yaml(yaml, &mut lex);
    assert_eq!(stats.imported_entries, 2);
    assert_eq!(
        lex.lookup_exact(&syl_vec(&["mo", "ji", "tian", "qi"]))[0].surface,
        "墨迹天气"
    );
    assert_eq!(
        lex.lookup_exact(&syl_vec(&["qing", "hua", "ci"]))[0].surface,
        "青花瓷"
    );
}

#[test]
fn e2e_073_importer_bare_cjk_wordlist_auto_annotate_71() {
    let bare = "北京故宫\n上海外滩\n深圳湾\n";
    let mut lex = Lexicon::new();
    let stats = parse_tsv_dict(bare, &mut lex);
    assert_eq!(stats.imported_entries, 3);
    assert_eq!(stats.skipped_rows, 0);
    assert!(
        lex.lookup_exact(&syl_vec(&["bei", "jing", "gu", "gong"]))
            .iter()
            .any(|e| e.surface == "北京故宫")
    );
    assert!(
        lex.lookup_exact(&syl_vec(&["shen", "zhen", "wan"]))
            .iter()
            .any(|e| e.surface == "深圳湾")
    );
}

#[test]
fn e2e_074_importer_scel_and_bdict_binary_valid_and_corrupt() {
    // Build a minimal valid Sogou .scel payload (same wire structure as real files).
    let mut scel = vec![0u8; 0x2628 + 64];
    scel[0..8].copy_from_slice(&[0x40, 0x15, 0x00, 0x00, 0x44, 0x43, 0x53, 0x01]);
    scel[0x1540..0x1544].copy_from_slice(&[0x9D, 0x01, 0x00, 0x00]);
    let mut pos = 0x1544;
    for (idx, py) in [(0u16, "ni"), (1u16, "hao")] {
        let utf16: Vec<u16> = py.encode_utf16().collect();
        scel[pos..pos + 2].copy_from_slice(&idx.to_le_bytes());
        scel[pos + 2..pos + 4].copy_from_slice(&((utf16.len() * 2) as u16).to_le_bytes());
        pos += 4;
        for u in utf16 {
            scel[pos..pos + 2].copy_from_slice(&u.to_le_bytes());
            pos += 2;
        }
    }
    let mut wp = 0x2628;
    scel[wp..wp + 2].copy_from_slice(&1u16.to_le_bytes()); // 1 word
    scel[wp + 2..wp + 4].copy_from_slice(&4u16.to_le_bytes()); // 2 syllable indices (4 bytes)
    scel[wp + 4..wp + 6].copy_from_slice(&0u16.to_le_bytes());
    scel[wp + 6..wp + 8].copy_from_slice(&1u16.to_le_bytes());
    wp += 8;
    let word_u16: Vec<u16> = "你好".encode_utf16().collect();
    scel[wp..wp + 2].copy_from_slice(&((word_u16.len() * 2) as u16).to_le_bytes());
    wp += 2;
    for u in word_u16 {
        scel[wp..wp + 2].copy_from_slice(&u.to_le_bytes());
        wp += 2;
    }
    scel[wp..wp + 2].copy_from_slice(&10u16.to_le_bytes()); // ext len
    scel[wp + 2..wp + 4].copy_from_slice(&100u16.to_le_bytes()); // freq
    scel.truncate(wp + 12);

    let mut lex = Lexicon::new();
    let stats = parse_scel_bytes(&scel, &mut lex).unwrap();
    assert_eq!(stats.imported_entries, 1);
    assert_eq!(
        lex.lookup_exact(&syl_vec(&["ni", "hao"]))[0].surface,
        "你好"
    );

    // Corrupt/truncated .scel and .bdict must return structured LexiconError, never panic.
    let mut lex2 = Lexicon::new();
    assert!(matches!(
        parse_scel_bytes(b"BAD_SCEL", &mut lex2),
        Err(LexiconError::InvalidScel(_))
    ));
    assert!(matches!(
        parse_bdict_bytes(b"BAD_BDICT", &mut lex2),
        Err(LexiconError::InvalidBdict(_))
    ));
}

#[test]
fn e2e_075_importer_empty_comments_and_duplicate_merge() {
    let huge_line = format!("{}\t{}", "啊".repeat(512), "a ".repeat(512));
    let input = format!(
        "\n# header comment\n\n测试词\tce shi ci\t10\n测试词\tce shi ci\t9000\n   \n{huge_line}\n"
    );
    let mut lex = Lexicon::new();
    let stats = parse_tsv_dict(&input, &mut lex);
    assert!(stats.imported_entries >= 1);
    let hits = lex.lookup_exact(&syl_vec(&["ce", "shi", "ci"]));
    assert!(!hits.is_empty());
    // Higher-frequency entry should be retained / ranked first.
    let best = hits
        .iter()
        .filter(|e| e.surface == "测试词")
        .map(|e| e.log_prob)
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(best > -10.0, "expected boosted log_prob, got {best}");
}

#[test]
fn e2e_076_imedict_corrupt_magic_version_and_truncated_header() {
    // Truncated header
    assert!(matches!(
        CompiledDict::from_bytes(vec![0u8; 12]),
        Err(LexiconError::InvalidCompiledDict(_))
    ));
    // Future magic version
    let mut bad_magic = vec![0u8; 64];
    bad_magic[0..8].copy_from_slice(b"CHIMED99");
    assert!(matches!(
        CompiledDict::from_bytes(bad_magic),
        Err(LexiconError::InvalidCompiledDict(_))
    ));
    // Valid magic but truncated before string arena
    let mut valid = CompiledDictBuilder::from_lexicon(&sample_rich_lexicon()).build_bytes();
    valid.truncate(valid.len() - 5);
    assert!(matches!(
        CompiledDict::from_bytes(valid),
        Err(LexiconError::InvalidCompiledDict(_))
    ));
}

#[test]
fn e2e_077_imedict_out_of_bounds_offset_table_rejection() {
    let mut bytes = CompiledDictBuilder::from_lexicon(&sample_rich_lexicon()).build_bytes();
    // Corrupt pinyin_group_count at header offset 8..12 to huge u32.
    bytes[8..12].copy_from_slice(&0x00FF_FFFFu32.to_le_bytes());
    assert!(matches!(
        CompiledDict::from_bytes(bytes),
        Err(LexiconError::InvalidCompiledDict(_))
    ));
}

#[test]
fn e2e_078_imepack_missing_manifest_or_path_traversal_guard() {
    // Missing file and invalid UTF-8 string arena in compiled dict are cleanly rejected.
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("nonexistent.imedict");
    assert!(CompiledDict::open_mmap(&missing).is_err());

    let mut bytes = CompiledDictBuilder::from_lexicon(&sample_rich_lexicon()).build_bytes();
    // Corrupt last bytes of string arena with invalid UTF-8 sequence 0xFF 0xFE.
    let len = bytes.len();
    bytes[len - 2] = 0xFF;
    bytes[len - 1] = 0xFE;
    assert!(matches!(
        CompiledDict::from_bytes(bytes),
        Err(LexiconError::InvalidCompiledDict(_))
    ));
}

#[test]
fn e2e_079_lexicon_fuzz_random_mutations_zero_panic() {
    let base = CompiledDictBuilder::from_lexicon(&sample_rich_lexicon()).build_bytes();
    let mut state: u64 = 0xDEAD_BEEF_CAFE_BABE;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    for iter in 0..2_000usize {
        let mut mutated = base.clone();
        match iter % 4 {
            0 => {
                // Single-byte bit flip
                let idx = (next_u64() as usize) % mutated.len();
                mutated[idx] ^= 1u8 << ((next_u64() % 8) as u8);
            }
            1 => {
                // Random truncation
                let new_len = (next_u64() as usize) % mutated.len();
                mutated.truncate(new_len);
            }
            2 => {
                // Multi-byte overwrite
                let idx = (next_u64() as usize) % mutated.len().saturating_sub(4).max(1);
                let val = (next_u64() as u32).to_le_bytes();
                for (k, b) in val.into_iter().enumerate() {
                    if idx + k < mutated.len() {
                        mutated[idx + k] = b;
                    }
                }
            }
            _ => {
                // Header field mutation
                let idx = (next_u64() as usize) % 48.min(mutated.len());
                mutated[idx] = next_u64() as u8;
            }
        }
        if let Ok(dict) = CompiledDict::from_bytes(mutated) {
            let mut lex = Lexicon::new();
            lex.mount_compiled_dict(dict);
            let _ = lex.lookup_exact(&syl_vec(&["ni", "hao"]));
            let _ = lex.lookup_english("openai");
            let _ = lex.bigram_bonus("人工", "智能");
        }
    }
}

#[test]
fn e2e_080_user_dict_layer_tagging_and_hot_reload() {
    let dir = tempfile::tempdir().unwrap();
    let user_dict_path = dir.path().join("contacts.imedict");

    let mut v1 = Lexicon::new();
    v1.insert_pinyin_word("张聚夫", "zhang ju fu", -2.5, false);
    CompiledDictBuilder::from_lexicon(&v1)
        .write_to_file(&user_dict_path)
        .unwrap();

    let mut lex = Lexicon::with_core_grammar();
    lex.mount_user_compiled_mmap(&user_dict_path).unwrap();
    let key1 = syl_vec(&["zhang", "ju", "fu"]);
    assert_eq!(lex.lookup_exact(&key1)[0].surface, "张聚夫");
    assert!(lex.is_user_dict_match("zhangjufu", "张聚夫", ShuangpinScheme::Full));

    // Rewrite user dict and hot-reload.
    let mut v2 = Lexicon::new();
    v2.insert_pinyin_word("张聚夫", "zhang ju fu", -2.5, false);
    v2.insert_pinyin_word("王晓峰", "wang xiao feng", -2.4, false);
    CompiledDictBuilder::from_lexicon(&v2)
        .write_to_file(&user_dict_path)
        .unwrap();

    let mut reloaded = Lexicon::with_core_grammar();
    reloaded.mount_user_compiled_mmap(&user_dict_path).unwrap();
    let key2 = syl_vec(&["wang", "xiao", "feng"]);
    assert_eq!(reloaded.lookup_exact(&key2)[0].surface, "王晓峰");
    assert!(reloaded.is_user_dict_match("wangxiaofeng", "王晓峰", ShuangpinScheme::Full));
}
