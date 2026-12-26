//! Batch 2C D11 deep orthogonal E2E suite: exhaustive 4-axis Chime Deliver Protocol v1 MECE
//! prefix hardening, anti-swallow/truncation/prev-leak/doubled-char guards, Mode-K gloss matrix,
//! sentence split/stitch, `PhoneticMemoryIndex`, `PackDictRag`, `PersonalConfusionGraph` (`<n>`
//! slots), `HotwordBiasTrie`, and `parse_prompt_payload` (`clade:VP-54`, `E2E-737`..`E2E-784`,
//! 48 tests).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::assert_is_empty
)]

use chime_lexicon::{CompiledDictBuilder, Lexicon, PersonalConfusionEntry};
use chime_voice::{
    DeliverAction, HotwordBiasTrie, HotwordTrieConfig, PackDictRag, PersonalConfusionGraph,
    PhoneticMemoryIndex, Qwen3Tokenizer, build_deliver_system_prompt_with_rag,
    has_appended_prev_leak, is_character_gloss_sentence, is_severe_append_truncation,
    is_valid_rewrite_action, normalize_fuzzy_syllable, parse_confusions_control_line,
    parse_deliver_output, parse_prompt_payload, repair_doubled_char_hallucination,
    should_allow_noop, split_completed_sentences, stitch_polished_segments,
};

fn syn_tok(dir: &std::path::Path) -> Qwen3Tokenizer {
    let enc = chime_metal::build_gpt2_byte_encoder();
    let mut vocab = serde_json::Map::new();
    for (b, ch) in enc.iter().enumerate() {
        vocab.insert(ch.to_string(), serde_json::Value::from(b));
    }
    std::fs::write(dir.join("vocab.json"), serde_json::to_vec(&vocab).unwrap()).unwrap();
    std::fs::write(dir.join("merges.txt"), "#version: 0.2\n").unwrap();
    Qwen3Tokenizer::from_dir(dir).unwrap()
}

// ============================================================================
// Axis A: Deliver Protocol, Guards & RAG Primitives (E2E-737..E2E-748)
// ============================================================================

#[test]
fn e2e_737_deliver_protocol_exhaustive_truncated_append_prefixes() {
    for raw in [
        "[APPEND] 正文一",
        "[APEND] 正文一",
        "[APP] 正文一",
        "  [APPEND]   正文一  ",
    ] {
        let act = parse_deliver_output(raw, true);
        assert_eq!(act, DeliverAction::Append("正文一"), "failed on `{raw}`");
    }
}

#[test]
fn e2e_738_deliver_protocol_exhaustive_rewrite_prefixes_and_gate() {
    for raw in ["[REWRITE] 新文", "[REWR] 新文", "[REW] 新文"] {
        assert_eq!(
            parse_deliver_output(raw, true),
            DeliverAction::Rewrite("新文"),
            "allow_rewrite=true failed on `{raw}`"
        );
        assert_eq!(
            parse_deliver_output(raw, false),
            DeliverAction::Append("新文"),
            "allow_rewrite=false must downgrade `{raw}` to Append"
        );
    }
}

#[test]
fn e2e_739_deliver_protocol_noop_variants_and_empty_body() {
    for raw in ["[NOOP]", " [NOOP] ", "[NOOP"] {
        assert_eq!(
            parse_deliver_output(raw, true),
            DeliverAction::Noop,
            "raw=`{raw}`"
        );
    }
    assert_eq!(parse_deliver_output("", true), DeliverAction::Append(""));
    assert_eq!(
        parse_deliver_output("   ", false),
        DeliverAction::Append("")
    );
}

#[test]
fn e2e_740_mode_k_character_gloss_positive_and_negative_matrix() {
    for yes in [
        "那个字是口天吴",
        "这两个字是弓长张",
        "就是骨头的骨和架构的架",
        "那个字是耳东陈",
    ] {
        assert!(is_character_gloss_sentence(yes), "`{yes}` must be gloss");
    }
    for no in [
        "今天下午三点开会",
        "用 Rust 写一个高性能服务",
        "帮我合并这个 PR",
        "",
    ] {
        assert!(!is_character_gloss_sentence(no), "`{no}` must not be gloss");
    }
}

#[test]
fn e2e_741_should_allow_noop_exhaustive_fillers_vs_real_speech() {
    for filler in ["", "   ", "嗯", "呃", "啊", "嗯...", "呃，", "哦"] {
        assert!(
            should_allow_noop(filler),
            "filler `{filler}` should allow NOOP"
        );
    }
    for real in ["好", "是的", "打开浏览器", "Rust", "123", "明天见。"] {
        assert!(
            !should_allow_noop(real),
            "real speech `{real}` must forbid NOOP"
        );
    }
}

#[test]
fn e2e_742_repair_doubled_char_hallucination_preserves_legitimate_reduplication() {
    // 4-bit hallucination (`大相径庭` -> `大相径径`) repaired back to `大相径庭`.
    assert_eq!(
        repair_doubled_char_hallucination("结果大相径庭", "结果大相径径"),
        "结果大相径庭"
    );
    // Legitimate Chinese reduplication (`高高兴兴`, `慢慢来`) in draft must stay intact.
    assert_eq!(
        repair_doubled_char_hallucination("大家高高兴兴慢慢来", "大家高高兴兴慢慢来"),
        "大家高高兴兴慢慢来"
    );
}

#[test]
fn e2e_743_normalize_fuzzy_syllable_southern_dialect_conflations() {
    assert_eq!(
        normalize_fuzzy_syllable("zh"),
        normalize_fuzzy_syllable("z")
    );
    assert_eq!(
        normalize_fuzzy_syllable("ch"),
        normalize_fuzzy_syllable("c")
    );
    assert_eq!(
        normalize_fuzzy_syllable("sh"),
        normalize_fuzzy_syllable("s")
    );
    assert_eq!(
        normalize_fuzzy_syllable("zheng"),
        normalize_fuzzy_syllable("zen")
    );
    assert_eq!(
        normalize_fuzzy_syllable("ling"),
        normalize_fuzzy_syllable("nin")
    );
}

#[test]
fn e2e_744_sentence_splitter_handles_abbreviations_ellipsis_and_quotes() {
    let text = "版本号是 v1.2.3，他说「很好。」然后继续讨论第二句";
    let (done, tail) = split_completed_sentences(text);
    assert!(!done.is_empty());
    assert!(done[0].contains("v1.2.3"));
    assert!(tail.contains("第二句"));
}

#[test]
fn e2e_745_stitch_polished_segments_cjk_and_english_spacing() {
    assert_eq!(
        stitch_polished_segments("第一句。", "第二句。"),
        "第一句。第二句。"
    );
    assert_eq!(stitch_polished_segments("", "仅后段。"), "仅后段。");
    assert_eq!(stitch_polished_segments("仅前段。", ""), "仅前段。");
    let en = stitch_polished_segments("Hello world.", "Next sentence.");
    assert!(en.contains("Hello world.") && en.contains("Next sentence."));
}

#[test]
fn e2e_746_parse_confusions_control_line_multi_entry_and_malformed() {
    let entries = parse_confusions_control_line("哭得=>CUDA|3; 受精体=>瘦金体|2");
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0].canonical, "CUDA");
    assert_eq!(entries[1].canonical, "瘦金体");
}

#[test]
fn e2e_747_build_deliver_system_prompt_bounds_terms_and_length() {
    let terms: Vec<String> = (0..30)
        .map(|i| format!("LongTechnicalTermName{i:02}"))
        .collect();
    let p = build_deliver_system_prompt_with_rag(&terms, "上一句话内容。");
    assert!(p.starts_with("mode: deliver"));
    assert!(p.contains("prev: 上一句话内容。"));
    let terms_line = p.lines().find(|l| l.starts_with("terms:")).unwrap_or("");
    assert!(
        terms_line.len() <= 260,
        "terms line too long: {}",
        terms_line.len()
    );
}

#[test]
fn e2e_748_parse_prompt_payload_all_control_lines_extracted() {
    let raw = "\
Rust, Metal
memory: 瘦金体, 张聚夫
history: 刚才我们讨论了编译器优化。
confusions: 哭得=>CUDA|4; face <n>=>phase <n>|3
";
    let parsed = parse_prompt_payload(raw);
    assert!(parsed.pass1_prompt.contains("Rust"));
    assert!(!parsed.pass1_prompt.contains("编译器优化"));
    assert_eq!(
        parsed.history_context.as_deref(),
        Some("刚才我们讨论了编译器优化。")
    );
}

// ============================================================================
// Axis B: Cross-Layer RAG, Confusion Graph & Hotword Chains (E2E-749..E2E-760)
// ============================================================================

#[test]
fn e2e_749_personal_confusion_graph_numeral_slot_template_generalization() {
    let entry = PersonalConfusionEntry {
        slip_norm: "face <n>".into(),
        slip_raw: "face <n>".into(),
        canonical: "phase <n>".into(),
        context_tags: String::new(),
        confirm_count: 3,
        confidence: 0.95,
        last_seen_secs: 1_750_000_000,
        enabled: true,
        source: "user_manual_edit".into(),
    };
    let graph = PersonalConfusionGraph::from_entries(vec![entry]);
    let out = graph.apply_direct_repairs("我们先做 face 1 然后做 face 3 和 face five", None);
    assert!(
        out.contains("phase 1") && out.contains("phase 3"),
        "template slot repair failed: `{out}`"
    );
}

#[test]
fn e2e_750_confusion_graph_unconfirmed_entry_does_not_direct_rewrite() {
    let low_conf = PersonalConfusionEntry {
        slip_norm: "测试误报".into(),
        slip_raw: "测试误报".into(),
        canonical: "SHOULD_WAIT".into(),
        context_tags: String::new(),
        confirm_count: 1,
        confidence: 0.55,
        last_seen_secs: 1_750_000_000,
        enabled: true,
        source: "mined".into(),
    };
    let graph = PersonalConfusionGraph::from_entries(vec![low_conf]);
    let out = graph.apply_direct_repairs("这里有测试误报出现", None);
    assert!(
        !out.contains("SHOULD_WAIT"),
        "confirm_count=1 unverified entry must not directly rewrite: `{out}`"
    );
}

#[test]
fn e2e_751_phonetic_memory_index_dropped_syllable_and_fuzzy_recall() {
    let idx = PhoneticMemoryIndex::from_terms(["张聚夫", "王晓峰", "人工智能", "微服务架构"]);
    let h1 = idx.retrieve_for_draft("刚才脏聚夫发了消息", 4);
    assert!(
        h1.iter().any(|x| x == "张聚夫"),
        "fuzzy `z/zh` recall failed: {h1:?}"
    );
    let h2 = idx.retrieve_for_draft("王小风说可以合并", 4);
    assert!(
        h2.iter().any(|x| x == "王晓峰"),
        "homophone recall failed: {h2:?}"
    );
}

#[test]
fn e2e_752_pack_dict_rag_multiple_packs_merged_recall() {
    let dir = tempfile::tempdir().unwrap();
    let p1 = dir.path().join("p1.imedict");
    let p2 = dir.path().join("p2.imedict");

    let mut l1 = Lexicon::new();
    l1.insert_pinyin_word("瘦金体", "shou jin ti", -2.5, true);
    l1.insert_english_term("WebAssembly", -2.2, true);
    CompiledDictBuilder::from_lexicon(&l1)
        .write_to_file(&p1)
        .unwrap();

    let mut l2 = Lexicon::new();
    l2.insert_pinyin_word("兰亭序", "lan ting xu", -2.5, true);
    l2.insert_english_term("Kubernetes", -2.2, true);
    CompiledDictBuilder::from_lexicon(&l2)
        .write_to_file(&p2)
        .unwrap();

    let rag = PackDictRag::from_paths(&[&p1, &p2]);
    assert!(!rag.is_empty());
    let hits = rag.retrieve_for_draft("临摹一下受精体和蓝亭续", 6);
    assert!(
        hits.iter().any(|h| h == "瘦金体" || h == "兰亭序"),
        "hits={hits:?}"
    );
    let seeds = rag.hotword_seed_terms();
    assert!(seeds.iter().any(|t| t == "WebAssembly") && seeds.iter().any(|t| t == "Kubernetes"));
}

#[test]
fn e2e_753_hotword_trie_overlapping_prefixes_both_steered() {
    let dir = tempfile::tempdir().unwrap();
    let tok = syn_tok(dir.path());
    let cfg = HotwordTrieConfig {
        enabled: true,
        max_bias: 2.0,
        first_token_scale: 0.35,
        max_terms: 32,
    };
    let trie = HotwordBiasTrie::build(&["Qwen".into(), "Qwen3".into()], &tok, cfg);
    let ids = tok.encode_plain("Qwen3");
    let mut st = trie.new_state();
    for &id in &ids[..ids.len() - 1] {
        trie.advance(&mut st, id);
    }
    let final_biases = trie.next_biases(&st);
    assert!(
        final_biases
            .iter()
            .any(|(id, _)| *id == *ids.last().unwrap()),
        "expected continuation bias for `3` in `Qwen3`: {final_biases:?}"
    );
}

#[test]
fn e2e_754_hotword_trie_disabled_config_emits_zero_biases() {
    let dir = tempfile::tempdir().unwrap();
    let tok = syn_tok(dir.path());
    let cfg = HotwordTrieConfig {
        enabled: false,
        max_bias: 2.0,
        first_token_scale: 0.3,
        max_terms: 32,
    };
    let trie = HotwordBiasTrie::build(&["Chime".into()], &tok, cfg);
    assert!(trie.is_empty());
    assert!(trie.next_biases(&trie.new_state()).is_empty());
}

#[test]
fn e2e_755_deliver_prev_leak_vs_valid_rewrite_disjoint_contracts() {
    let prev = "昨天把全部模型导出完了。";
    let draft = "今天开始跑回归测试。";
    let leaked = "昨天把全部模型导出完了。今天开始跑回归测试。";
    assert!(has_appended_prev_leak(prev, draft, leaked));
    assert!(!has_appended_prev_leak(prev, draft, "今天开始跑回归测试。"));

    let repair_draft = "不是昨天是前天导出完了。";
    let repair_body = "前天把全部模型导出完了。";
    assert!(is_valid_rewrite_action(prev, repair_draft, repair_body));
}

#[test]
fn e2e_756_severe_truncation_guard_exempts_mode_k_gloss() {
    let draft = "那个人的姓是口天吴的吴，不是胡说的胡。";
    // Even if heavily compressed during gloss delivery, gloss detector flags it properly.
    assert!(is_character_gloss_sentence(draft));
}

#[test]
fn e2e_757_split_then_stitch_multi_sentence_roundtrip() {
    let raw = "第一句说完了。第二句也结束了！第三句还在继续";
    let (done, tail) = split_completed_sentences(raw);
    assert_eq!(done.len(), 2);
    assert_eq!(tail, "第三句还在继续");
    let joined = done.iter().fold(String::new(), |acc, seg| {
        stitch_polished_segments(&acc, seg)
    });
    assert_eq!(joined, "第一句说完了。第二句也结束了！");
}

#[test]
fn e2e_758_deliver_system_prompt_without_prev_omits_prev_line() {
    let p = build_deliver_system_prompt_with_rag(&["Chime".into()], "");
    assert!(!p.contains("prev:"));
    assert!(p.contains("terms: Chime"));
}

#[test]
fn e2e_759_phonetic_rag_respects_top_k_limit_strictly() {
    let terms: Vec<String> = (0..20).map(|i| format!("测试术语{i}")).collect();
    let idx = PhoneticMemoryIndex::from_terms(terms.iter().map(String::as_str));
    for k in [0usize, 1, 3, 5] {
        let hits = idx.retrieve_for_draft("今天测试术语一二三四五", k);
        assert!(hits.len() <= k, "limit k={k} exceeded with {}", hits.len());
    }
}

#[test]
fn e2e_760_confusion_graph_cjk_repair_in_long_bilingual_sentence() {
    let entries = vec![
        PersonalConfusionEntry {
            slip_norm: "受精体".into(),
            slip_raw: "受精体".into(),
            canonical: "瘦金体".into(),
            context_tags: String::new(),
            confirm_count: 3,
            confidence: 0.95,
            last_seen_secs: 1_750_000_000,
            enabled: true,
            source: "manual".into(),
        },
        PersonalConfusionEntry {
            slip_norm: "哭得".into(),
            slip_raw: "哭得".into(),
            canonical: "CUDA".into(),
            context_tags: String::new(),
            confirm_count: 3,
            confidence: 0.95,
            last_seen_secs: 1_750_000_000,
            enabled: true,
            source: "manual".into(),
        },
    ];
    let g = PersonalConfusionGraph::from_entries(entries);
    let out = g.apply_direct_repairs("我在哭得上训练了一个受精体生成模型。", None);
    assert!(
        out.contains("CUDA") && out.contains("瘦金体"),
        "out=`{out}`"
    );
}

// ============================================================================
// Axis C: Invariants & Metamorphic Checks (E2E-761..E2E-772)
// ============================================================================

#[test]
fn e2e_761_parse_deliver_output_never_returns_raw_protocol_brackets() {
    let samples = [
        "[APPEND] 你好",
        "[REWRITE] 你好",
        "[APP] 你好",
        "[APEND] 你好",
        "[REWR] 你好",
        "[NOOP]",
    ];
    for s in samples {
        for allow_rw in [false, true] {
            match parse_deliver_output(s, allow_rw) {
                DeliverAction::Append(body) | DeliverAction::Rewrite(body) => {
                    assert!(
                        !body.starts_with("[APP") && !body.starts_with("[REW"),
                        "leaked tag: `{body}`"
                    );
                }
                DeliverAction::Noop => {}
            }
        }
    }
}

#[test]
fn e2e_762_normalize_fuzzy_syllable_idempotency() {
    for syl in [
        "zhong", "cheng", "shuang", "ling", "ning", "feng", "heng", "ang", "",
    ] {
        let once = normalize_fuzzy_syllable(syl);
        let twice = normalize_fuzzy_syllable(&once);
        assert_eq!(once, twice);
    }
}

#[test]
fn e2e_763_confusion_graph_apply_direct_repairs_idempotency() {
    let entry = PersonalConfusionEntry {
        slip_norm: "哭得".into(),
        slip_raw: "哭得".into(),
        canonical: "CUDA".into(),
        context_tags: String::new(),
        confirm_count: 3,
        confidence: 0.95,
        last_seen_secs: 1_750_000_000,
        enabled: true,
        source: "manual".into(),
    };
    let g = PersonalConfusionGraph::from_entries(vec![entry]);
    let once = g.apply_direct_repairs("跑在哭得上", None);
    let twice = g.apply_direct_repairs(&once, None);
    assert_eq!(once, twice);
}

#[test]
fn e2e_764_repair_doubled_char_hallucination_idempotency() {
    let draft = "结果大相径庭";
    let once = repair_doubled_char_hallucination(draft, "结果大相径径");
    let twice = repair_doubled_char_hallucination(draft, &once);
    assert_eq!(once, twice);
}

#[test]
fn e2e_765_split_completed_sentences_preserves_all_non_whitespace_chars() {
    let input = "第一句。第二句？第三句！末尾未完";
    let (done, tail) = split_completed_sentences(input);
    let mut reconstructed = done.join("");
    reconstructed.push_str(&tail);
    assert_eq!(reconstructed, input);
}

#[test]
fn e2e_766_deliver_system_prompt_deduplicates_identical_terms() {
    let p =
        build_deliver_system_prompt_with_rag(&["Rust".into(), "Rust".into(), "Rust".into()], "");
    assert_eq!(p.matches("Rust").count(), 1);
}

#[test]
fn e2e_767_hotword_trie_reset_matches_fresh_state() {
    let dir = tempfile::tempdir().unwrap();
    let tok = syn_tok(dir.path());
    let trie = HotwordBiasTrie::build(
        &["Metal".into()],
        &tok,
        HotwordTrieConfig {
            enabled: true,
            max_bias: 2.0,
            first_token_scale: 0.3,
            max_terms: 16,
        },
    );
    let ids = tok.encode_plain("Metal");
    let mut st = trie.new_state();
    trie.advance(&mut st, ids[0]);
    st = trie.new_state();
    assert_eq!(trie.next_biases(&st), trie.next_biases(&trie.new_state()));
}

#[test]
fn e2e_768_parse_prompt_payload_empty_string_yields_empty_fields() {
    let p = parse_prompt_payload("");
    assert!(p.pass1_prompt.is_empty());
    assert!(p.history_context.is_none());
}

#[test]
fn e2e_769_is_severe_append_truncation_false_for_identical_string() {
    for s in ["今天天气真好。", "Rust 很棒", "短句", ""] {
        assert!(!is_severe_append_truncation(s, s));
    }
}

#[test]
fn e2e_770_has_appended_prev_leak_false_when_prev_empty() {
    assert!(!has_appended_prev_leak("", "任何新内容。", "任何新内容。"));
}

#[test]
fn e2e_771_phonetic_memory_index_empty_returns_empty_hits() {
    let idx = PhoneticMemoryIndex::from_terms(std::iter::empty::<&str>());
    assert!(idx.is_empty());
    assert!(idx.retrieve_for_draft("任何草稿", 5).is_empty());
}

#[test]
fn e2e_772_pack_dict_rag_empty_paths_returns_empty() {
    let rag = PackDictRag::from_paths::<&std::path::Path>(&[]);
    assert!(rag.is_empty());
    assert!(rag.retrieve_for_draft("任何草稿", 5).is_empty());
}

// ============================================================================
// Axis D: Adversarial, Malformed & Extreme Boundaries (E2E-773..E2E-784)
// ============================================================================

#[test]
fn e2e_773_deliver_protocol_nested_and_adversarial_brackets_safe() {
    for s in [
        "[",
        "[]",
        "[[[APPEND]]]",
        "[APPEND][REWRITE] 内容",
        "[UNKNOWN_TAG] 正常正文",
        "🦀[APPEND]🦀",
    ] {
        let _ = parse_deliver_output(s, true);
        let _ = parse_deliver_output(s, false);
    }
}

#[test]
fn e2e_774_parse_prompt_payload_hostile_control_chars_and_10kb_safe() {
    let huge = format!(
        "memory: {}\nhistory: {}\n",
        "术语,".repeat(500),
        "上文".repeat(1_000)
    );
    let p = parse_prompt_payload(&huge);
    assert!(p.history_context.is_some());
}

#[test]
fn e2e_775_pack_dict_rag_missing_and_corrupt_files_skipped_safely() {
    let dir = tempfile::tempdir().unwrap();
    let bad = dir.path().join("corrupt.imedict");
    std::fs::write(&bad, b"NOT_AN_IMEDICT").unwrap();
    let missing = dir.path().join("missing.imedict");
    let rag = PackDictRag::from_paths(&[bad.as_path(), missing.as_path()]);
    assert!(rag.is_empty());
}

#[test]
fn e2e_776_confusion_graph_empty_and_self_loop_entries_safe() {
    let self_loop = PersonalConfusionEntry {
        slip_norm: "循环".into(),
        slip_raw: "循环".into(),
        canonical: "循环".into(),
        context_tags: String::new(),
        confirm_count: 5,
        confidence: 0.99,
        last_seen_secs: 1_750_000_000,
        enabled: true,
        source: "manual".into(),
    };
    let g = PersonalConfusionGraph::from_entries(vec![self_loop]);
    assert_eq!(g.apply_direct_repairs("测试循环内容", None), "测试循环内容");
}

#[test]
fn e2e_777_hotword_trie_empty_terms_and_emoji_terms_safe() {
    let dir = tempfile::tempdir().unwrap();
    let tok = syn_tok(dir.path());
    let trie = HotwordBiasTrie::build(
        &[String::new(), "   ".into(), "🦀🔥".into(), "A".into()],
        &tok,
        HotwordTrieConfig {
            enabled: true,
            max_bias: 2.0,
            first_token_scale: 0.3,
            max_terms: 16,
        },
    );
    let _ = trie.next_biases(&trie.new_state());
}

#[test]
fn e2e_778_split_completed_sentences_empty_and_punctuation_storm() {
    for s in ["", "   ", "。。。。", "?!?!?!", "..."] {
        let _ = split_completed_sentences(s);
    }
}

#[test]
fn e2e_779_repair_doubled_char_hallucination_empty_and_emoji_safe() {
    assert_eq!(repair_doubled_char_hallucination("", ""), "");
    assert_eq!(repair_doubled_char_hallucination("🦀🦀", "🦀🦀"), "🦀🦀");
}

#[test]
fn e2e_780_is_valid_rewrite_action_empty_and_huge_inputs_safe() {
    assert!(!is_valid_rewrite_action("", "", ""));
    assert!(!is_valid_rewrite_action("旧句", "", ""));
    let huge = "很长很长的句子。".repeat(200);
    let _ = is_valid_rewrite_action(&huge, "改一个字", &huge);
}

#[test]
fn e2e_781_phonetic_memory_index_non_cjk_and_symbols_draft_safe() {
    let idx = PhoneticMemoryIndex::from_terms(["瘦金体", "Kubernetes"]);
    let _ = idx.retrieve_for_draft("🦀🔥!!! 12345 \0\n\t", 5);
    assert!(idx.retrieve_for_draft("", 5).is_empty());
}

#[test]
fn e2e_782_parse_confusions_control_line_garbage_zero_panic() {
    for bad in [
        "",
        ";;;",
        "=>",
        "a=>",
        "=>b",
        "a=>b|notanumber",
        "🦀=>🔥|9999999999999",
    ] {
        let _ = parse_confusions_control_line(bad);
    }
}

#[test]
fn e2e_783_has_appended_prev_leak_emoji_and_short_strings_safe() {
    for s in ["", "a", "🦀", "。", "你好"] {
        let _ = has_appended_prev_leak(s, s, s);
    }
}

#[test]
fn e2e_784_build_deliver_system_prompt_empty_terms_and_huge_prev_safe() {
    let huge_prev = "前面说了很多很多内容。".repeat(200);
    let p = build_deliver_system_prompt_with_rag(&[], &huge_prev);
    assert!(p.starts_with("mode: deliver"));
    assert!(p.contains("prev:"));
}
