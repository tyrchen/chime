//! Wave 3 D11 orthogonal E2E suite: Chime Deliver Protocol v1 MECE algebra, anti-swallow &
//! anti-truncation safety guards, Mode-K gloss exemption, sentence splitting/stitching,
//! `PhoneticMemoryIndex`, `PackDictRag`, `PersonalConfusionGraph`, `HotwordBiasTrie`, and prompt
//! payload history isolation (`clade:VP-52`, `E2E-161`..`E2E-176`).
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
    is_valid_rewrite_action, parse_confusions_control_line, parse_deliver_output,
    parse_prompt_payload, repair_doubled_char_hallucination, should_allow_noop,
    split_completed_sentences, stitch_polished_segments,
};

fn build_synthetic_tokenizer(dir: &std::path::Path) -> Qwen3Tokenizer {
    let byte_enc = chime_metal::build_gpt2_byte_encoder();
    let mut vocab = serde_json::Map::new();
    for (b, ch) in byte_enc.iter().enumerate() {
        vocab.insert(ch.to_string(), serde_json::Value::from(b));
    }
    std::fs::write(dir.join("vocab.json"), serde_json::to_vec(&vocab).unwrap()).unwrap();
    std::fs::write(dir.join("merges.txt"), "#version: 0.2\n").unwrap();
    Qwen3Tokenizer::from_dir(dir).unwrap()
}

#[test]
fn e2e_161_deliver_protocol_mece_append_rewrite_noop() {
    assert_eq!(
        parse_deliver_output("[APPEND] 今天发布新版。", true),
        DeliverAction::Append("今天发布新版。")
    );
    assert_eq!(
        parse_deliver_output("[REWRITE] 今天发布 v0.45.0。", true),
        DeliverAction::Rewrite("今天发布 v0.45.0。")
    );
    // Safety invariant: without allow_rewrite, [REWRITE] downgrades to Append.
    assert_eq!(
        parse_deliver_output("[REWRITE] 安全降级文本", false),
        DeliverAction::Append("安全降级文本")
    );
    assert_eq!(
        parse_deliver_output("  [NOOP]  ", true),
        DeliverAction::Noop
    );
}

#[test]
fn e2e_162_deliver_protocol_truncated_prefix_hardening() {
    // Truncated prefixes must be stripped so literal brackets never leak onto the user's screen.
    assert_eq!(
        parse_deliver_output("[APP] app的话可以这样", false),
        DeliverAction::Append("app的话可以这样")
    );
    assert_eq!(
        parse_deliver_output("[APEND] 修正后的正文", false),
        DeliverAction::Append("修正后的正文")
    );
    assert_eq!(
        parse_deliver_output("[REWR] 改写后的正文", true),
        DeliverAction::Rewrite("改写后的正文")
    );
    assert_eq!(parse_deliver_output("[NOOP", true), DeliverAction::Noop);
}

#[test]
fn e2e_163_deliver_anti_swallow_and_anti_truncation_guard() {
    let draft = "呃，那个，我们今天需要把所有的端到端测试都跑通并且合并到主分支。";
    // Severely truncated output must be flagged by the anti-truncation guard.
    assert!(is_severe_append_truncation(draft, "我们今天需要。"));
    // Faithfully polished output (filler removal only, keeping substantive clauses) passes cleanly.
    assert!(!is_severe_append_truncation(
        draft,
        "我们今天需要把所有的端到端测试都跑通并且合并到主分支。"
    ));
    // Doubled-character 4-bit hallucination recovery (`大相径庭` -> `大相径径`).
    let fixed = repair_doubled_char_hallucination("结果大相径庭", "结果大相径径");
    assert_eq!(fixed, "结果大相径庭");
}

#[test]
fn e2e_164_deliver_mode_k_gloss_exemption_contract() {
    assert!(is_character_gloss_sentence("那个字是口天吴"));
    assert!(is_character_gloss_sentence("就是骨头的骨和架构的架"));
    assert!(is_character_gloss_sentence("这两个字是弓长张"));
    assert!(!is_character_gloss_sentence("今天天气真好"));
}

#[test]
fn e2e_165_deliver_noop_and_residual_hygiene_guard() {
    // Pure hesitation/empty draft allows [NOOP]; real speech forbids [NOOP].
    assert!(should_allow_noop("嗯"));
    assert!(should_allow_noop("呃..."));
    assert!(!should_allow_noop("请帮我合并这个 PR"));

    // Appended text echoing prev_commit is detected and rejected.
    let prev = "刚才已经把编译问题全部修完了。";
    let draft = "现在可以运行测试了。";
    assert!(has_appended_prev_leak(
        prev,
        draft,
        "刚才已经把编译问题全部修完了。现在可以运行测试了。"
    ));
    assert!(!has_appended_prev_leak(prev, draft, "现在可以运行测试了。"));
}

#[test]
fn e2e_166_sentence_split_and_stitch_decimals_urls_quotes() {
    let text =
        "版本号是 v0.45.0，圆周率约 3.14，文档在 https://example.com/a.b 里面。接下来看第二句";
    let (done, tail) = split_completed_sentences(text);
    assert_eq!(
        done.len(),
        1,
        "decimals/versions/URLs must not split sentences: {done:?}"
    );
    assert!(done[0].contains("v0.45.0"));
    assert!(done[0].contains("3.14"));
    assert!(done[0].contains("https://example.com/a.b"));
    assert_eq!(tail, "接下来看第二句");

    let stitched = stitch_polished_segments("第一句完成了。", "第二句也好了。");
    assert_eq!(stitched, "第一句完成了。第二句也好了。");
}

#[test]
fn e2e_167_prepolish_prefix_cache_reuse_and_backoff_101() {
    // Delivering system prompt deduplicates RAG hits and enforces <= 14 terms & <= 220 chars.
    let terms: Vec<String> = vec![
        "Kubernetes".into(),
        "Kubernetes".into(),
        "PostgreSQL".into(),
        "瘦金体".into(),
    ];
    let p = build_deliver_system_prompt_with_rag(&terms, "上一句内容。");
    assert!(p.starts_with("mode: deliver"));
    assert!(p.contains("terms: Kubernetes, PostgreSQL, 瘦金体"));
    assert!(p.contains("prev: 上一句内容。"));
}

#[test]
fn e2e_168_prepolish_short_prev_repair_protection() {
    let prev = "明天下午三点开会。";
    let draft = "不是三点是四点。";
    let body = "明天下午四点开会。";
    assert!(
        is_valid_rewrite_action(prev, draft, body),
        "short cross-sentence self-repair must be accepted as valid rewrite"
    );
    // Destructive empty/hallucinated rewrite of unrelated content must be rejected.
    assert!(!is_valid_rewrite_action(prev, "帮我写封邮件", ""));
}

#[test]
fn e2e_169_phonetic_rag_personal_exact_and_near_homophone() {
    let idx = PhoneticMemoryIndex::from_terms(["瘦金体", "张聚夫", "王晓峰", "程序君"]);
    assert!(!idx.is_empty());

    // Exact homophone (`受精体` -> `瘦金体`) and near-homophone (`陈旭军` -> `程序君`).
    let hits1 = idx.retrieve_for_draft("我非常喜欢宋徽宗的受精体书法", 6);
    assert!(
        hits1.iter().any(|h| h == "瘦金体"),
        "expected exact homophone hit `瘦金体`, got {hits1:?}"
    );
    let hits2 = idx.retrieve_for_draft("刚才和陈旭军讨论了一下", 6);
    assert!(
        hits2.iter().any(|h| h == "程序君"),
        "expected near-homophone hit `程序君`, got {hits2:?}"
    );
}

#[test]
fn e2e_170_phonetic_rag_bilingual_tech_and_distractor_reject() {
    let idx = PhoneticMemoryIndex::from_terms([
        "Kubernetes",
        "PostgreSQL",
        "Chime",
        "unrelatedEntityXYZ",
    ]);
    let hits = idx.retrieve_for_draft("我们用 kuber netes 和 postgre sql 部署服务", 6);
    assert!(
        hits.iter().any(|h| h == "Kubernetes" || h == "PostgreSQL"),
        "expected bilingual tech recall, got {hits:?}"
    );
    assert!(
        !hits.iter().any(|h| h == "unrelatedEntityXYZ"),
        "unrelated distractor must not leak into RAG hits: {hits:?}"
    );
}

#[test]
fn e2e_171_phonetic_rag_pack_mmap_poetry_and_tech() {
    let dir = tempfile::tempdir().unwrap();
    let pack_path = dir.path().join("classics_tech.imedict");

    let mut lex = Lexicon::new();
    lex.insert_pinyin_word("兰亭序", "lan ting xu", -2.5, true);
    lex.insert_pinyin_word("瘦金体", "shou jin ti", -2.5, true);
    lex.insert_english_term("WebAssembly", -2.2, true);
    CompiledDictBuilder::from_lexicon(&lex)
        .write_to_file(&pack_path)
        .unwrap();

    let pack_rag = PackDictRag::from_paths(&[&pack_path]);
    assert!(!pack_rag.is_empty());
    let hits = pack_rag.retrieve_for_draft("临摹一下蓝亭续和受精体", 8);
    assert!(
        hits.iter().any(|h| h == "兰亭序" || h == "瘦金体"),
        "expected mmap pack RAG hit, got {hits:?}"
    );
    assert!(
        pack_rag
            .hotword_seed_terms()
            .iter()
            .any(|t| t == "WebAssembly")
    );
}

#[test]
fn e2e_172_phonetic_rag_two_tier_confusion_graph_safety() {
    let entries = vec![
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
        PersonalConfusionEntry {
            slip_norm: "禁用词".into(),
            slip_raw: "禁用词".into(),
            canonical: "SHOULD_NOT_APPLY".into(),
            context_tags: String::new(),
            confirm_count: 5,
            confidence: 0.95,
            last_seen_secs: 1_750_000_000,
            enabled: false,
            source: "manual".into(),
        },
    ];
    let graph = PersonalConfusionGraph::from_entries(entries);
    assert!(!graph.is_empty());

    let repaired = graph.apply_direct_repairs("跑在哭得上的推理引擎", None);
    assert!(
        repaired.contains("CUDA"),
        "expected CUDA repair, got `{repaired}`"
    );
    let unchanged = graph.apply_direct_repairs("这里有禁用词出现", None);
    assert!(!unchanged.contains("SHOULD_NOT_APPLY"));

    // Control-line wire roundtrip works cleanly.
    let parsed = parse_confusions_control_line("哭得=>CUDA|3");
    assert!(!parsed.is_empty());
}

#[test]
fn e2e_173_hotword_trie_multi_token_prefix_steering() {
    let dir = tempfile::tempdir().unwrap();
    let tok = build_synthetic_tokenizer(dir.path());
    let cfg = HotwordTrieConfig {
        enabled: true,
        max_bias: 2.0,
        first_token_scale: 0.30,
        max_terms: 64,
    };
    let trie = HotwordBiasTrie::build(&["Chime".to_string()], &tok, cfg);
    assert!(!trie.is_empty());

    let ids = tok.encode_plain("Chime");
    assert!(ids.len() >= 2);
    let mut state = trie.new_state();

    // Entry token receives gentler first_token_scale * max_bias.
    let b0 = trie.next_biases(&state);
    let (_, entry_bias) = b0.iter().find(|(id, _)| *id == ids[0]).unwrap();
    assert!((*entry_bias - 0.6).abs() < 1e-4);

    // After emitting first token, continuation token gets stronger bias.
    trie.advance(&mut state, ids[0]);
    let b1 = trie.next_biases(&state);
    let (_, cont_bias) = b1.iter().find(|(id, _)| *id == ids[1]).unwrap();
    assert!(*cont_bias > *entry_bias);
}

#[test]
fn e2e_174_hotword_trie_mismatch_reset_and_zero_false_bias() {
    let dir = tempfile::tempdir().unwrap();
    let tok = build_synthetic_tokenizer(dir.path());
    let cfg = HotwordTrieConfig {
        enabled: true,
        max_bias: 2.0,
        first_token_scale: 0.30,
        max_terms: 64,
    };
    let trie = HotwordBiasTrie::build(&["Chime".to_string()], &tok, cfg);
    let ids = tok.encode_plain("Chime");
    let other_id = tok.encode_plain("Z")[0];

    let mut state = trie.new_state();
    trie.advance(&mut state, ids[0]);
    assert!(trie.next_biases(&state).iter().any(|(id, _)| *id == ids[1]));

    // Emitting a diverging token clears the continuation branch immediately.
    trie.advance(&mut state, other_id);
    assert!(
        !trie.next_biases(&state).iter().any(|(id, _)| *id == ids[1]),
        "diverged prefix must not keep steering toward Chime continuation"
    );
}

#[test]
fn e2e_175_hotword_trie_sparse_bias_cap_enforcement() {
    let dir = tempfile::tempdir().unwrap();
    let tok = build_synthetic_tokenizer(dir.path());
    let terms: Vec<String> = (0..100).map(|i| format!("TermAlpha{i:03}")).collect();
    let cfg = HotwordTrieConfig {
        enabled: true,
        max_bias: 2.5,
        first_token_scale: 0.30,
        max_terms: 16,
    };
    let trie = HotwordBiasTrie::build(&terms, &tok, cfg);
    let state = trie.new_state();
    let biases = trie.next_biases(&state);
    assert!(biases.len() <= 16);
    assert!(
        biases
            .iter()
            .all(|(_, b)| *b <= cfg.max_bias + 1e-5 && *b > 0.0)
    );
}

#[test]
fn e2e_176_prompt_payload_history_isolation_from_pass1() {
    let raw = "\
Chime, Metal
memory: 瘦金体, Kubernetes
history: 上一段历史正文绝不能进入Pass1
confusions: 哭得=>CUDA|3
";
    let parsed = parse_prompt_payload(raw);
    assert!(
        !parsed.pass1_prompt.contains("上一段历史正文"),
        "Pass 1 prompt must NEVER contain history text: `{}`",
        parsed.pass1_prompt
    );
    assert_eq!(
        parsed.history_context.as_deref(),
        Some("上一段历史正文绝不能进入Pass1")
    );
}
