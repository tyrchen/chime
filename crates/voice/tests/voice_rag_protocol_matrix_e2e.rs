//! Batch 3C Part 2 D11 orthogonal matrix E2E suite: combinatorial feature-flag & mode interaction
//! matrix, full multi-utterance lifecycle closure, differential/algebraic/metamorphic oracles, and
//! adversarial/concurrency torture across `phonetic_rag`, `hotword_trie`, `worker_guards`, and
//! `worker/{deliver,prompt_cache,preview,utterance}` (`clade:VP-55`, `E2E-1665`..`E2E-1728`,
//! 64 tests).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::assert_is_empty,
    clippy::too_many_lines
)]

use std::{path::Path, sync::Arc, time::Duration};

use chime_lexicon::{CompiledDict, CompiledDictBuilder, Lexicon, PersonalConfusionEntry};
use chime_voice::{
    DeliverAction, HotwordBiasTrie, HotwordTrieConfig, PackDictRag, PersonalConfusionGraph,
    PhoneticMemoryIndex, Qwen3Tokenizer, SAMPLE_RATE, build_deliver_system_prompt_with_rag,
    ends_with_terminal_sentence_punct, has_appended_prev_leak, is_character_gloss_sentence,
    is_severe_append_truncation, is_valid_rewrite_action, normalize_fuzzy_syllable,
    parse_confusions_control_line, parse_deliver_output, parse_prompt_payload,
    preview_gpu_cooldown, repair_doubled_char_hallucination, should_allow_noop,
    should_trigger_streaming_preview, split_completed_sentences, stitch_polished_segments,
    trailing_silence_samples_from_tail,
};

fn syn_tok(dir: &Path) -> Qwen3Tokenizer {
    let enc = chime_metal::build_gpt2_byte_encoder();
    let mut vocab = serde_json::Map::new();
    for (b, ch) in enc.iter().enumerate() {
        vocab.insert(ch.to_string(), serde_json::Value::from(b));
    }
    std::fs::write(dir.join("vocab.json"), serde_json::to_vec(&vocab).unwrap()).unwrap();
    std::fs::write(dir.join("merges.txt"), "#version: 0.2\n").unwrap();
    Qwen3Tokenizer::from_dir(dir).unwrap()
}

fn syn_en_dict() -> CompiledDict {
    let mut lex = Lexicon::new();
    for (w, lp) in [
        ("time", -4.5),
        ("face", -5.2),
        ("flare", -9.5),
        ("celia", -9.8),
        ("hello", -4.0),
        ("rust", -5.0),
        ("github", -5.5),
        ("pytorch", -6.0),
        ("haiku", -7.5),
        ("improve", -5.0),
        ("commit", -5.2),
        ("work", -4.2),
        ("tree", -5.1),
        ("cat", -5.5),
    ] {
        lex.insert_english_term(w, lp, false);
    }
    CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&lex).build_bytes()).unwrap()
}

fn make_confusion(
    slip: &str,
    canonical: &str,
    confirm_count: u32,
    enabled: bool,
) -> PersonalConfusionEntry {
    PersonalConfusionEntry {
        slip_norm: slip.to_ascii_lowercase(),
        slip_raw: slip.to_string(),
        canonical: canonical.to_string(),
        context_tags: String::new(),
        confirm_count,
        confidence: (0.55 + 0.15 * (confirm_count as f32)).min(0.99),
        last_seen_secs: 1_750_000_000,
        enabled,
        source: "user_manual_edit".to_string(),
    }
}

fn fnv1a_hotword_fingerprint(terms: &[String]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    h ^= terms.len() as u64;
    h = h.wrapping_mul(0x0100_0000_01b3);
    for term in terms {
        for &b in term.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h ^= 0x1f;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

// ============================================================================
// Axis E: Combinatorial / Pairwise Feature-Flag & Mode Interaction Matrix
// (E2E-1665..E2E-1680)
// ============================================================================

#[test]
fn e2e_1665_phonetic_memory_southern_dialect_pairwise_all_conflations() {
    let idx =
        PhoneticMemoryIndex::from_terms(["黄山", "兰花", "城墙", "深圳", "张聚夫", "第一性原理"]);
    // f/h + ang/an: 房山 -> 黄山
    let fh_hits = idx.retrieve_for_draft("周末准备去房山爬山", 4);
    assert!(
        fh_hits.iter().any(|x| x == "黄山"),
        "f/h recall: {fh_hits:?}"
    );

    // n/l: 南花 -> 兰花
    let nl_hits = idx.retrieve_for_draft("阳台养了一盆南花", 4);
    assert!(
        nl_hits.iter().any(|x| x == "兰花"),
        "n/l recall: {nl_hits:?}"
    );

    // ch/c + eng/en: 曾强 -> 城墙
    let wall_hits = idx.retrieve_for_draft("古城保留了古老的曾强", 4);
    assert!(
        wall_hits.iter().any(|x| x == "城墙"),
        "ch/c recall: {wall_hits:?}"
    );

    // sh/s + zh/z: 森诊 -> 深圳
    let city_hits = idx.retrieve_for_draft("下周去森诊出差两天", 4);
    assert!(
        city_hits.iter().any(|x| x == "深圳"),
        "sh/s recall: {city_hits:?}"
    );
}

#[test]
fn e2e_1666_phonetic_memory_bilingual_cross_lingual_digit_and_cjk_skeleton() {
    let idx =
        PhoneticMemoryIndex::from_terms(["4-bit", "8-bit", "A100", "Qwen3", "Clade", "Colab"]);

    let h_4bit = idx.retrieve_for_draft("我们用四比特量化训练", 6);
    assert!(h_4bit.iter().any(|x| x == "4-bit"), "4-bit: {h_4bit:?}");

    let h_8bit = idx.retrieve_for_draft("切换成八比特精度验证", 6);
    assert!(h_8bit.iter().any(|x| x == "8-bit"), "8-bit: {h_8bit:?}");

    let h_num = idx.retrieve_for_draft("在a一百上跑qwen三推理", 6);
    assert!(
        h_num.iter().any(|x| x == "A100") && h_num.iter().any(|x| x == "Qwen3"),
        "alnum cn numeral recall failed: {h_num:?}"
    );

    let h_cjk_skel = idx.retrieve_for_draft("把文档写进克莱德仓库", 6);
    assert!(
        h_cjk_skel.iter().any(|x| x == "Clade"),
        "cjk consonant skeleton recall failed: {h_cjk_skel:?}"
    );

    // Negative stopword guards (#754, #424): ordinary prose must not trigger 4-bit or Colab.
    let h_neg1 = idx.retrieve_for_draft("这是需要识别的内容", 6);
    assert!(
        !h_neg1.iter().any(|x| x == "4-bit"),
        "false 4-bit trigger on `识别的`: {h_neg1:?}"
    );
    let h_neg2 = idx.retrieve_for_draft("这个问题可能把结果搞乱", 6);
    assert!(
        !h_neg2.iter().any(|x| x == "Colab"),
        "false Colab trigger on `可能把`: {h_neg2:?}"
    );
}

#[test]
fn e2e_1667_phonetic_memory_casing_upgrade_and_english_oov_vs_strict_mode() {
    // Lowercase token arrives first, canonical capitalized form arrives second -> upgrades in
    // place.
    let idx = PhoneticMemoryIndex::from_terms(["mailflow", "Mailflow", "Cilia", "Fluor"]);
    let all = idx.all_terms();
    assert!(
        all.iter().any(|t| t == "Mailflow") && !all.iter().any(|t| t == "mailflow"),
        "canonical casing must upgrade in place: {all:?}"
    );

    let dict = syn_en_dict();
    // CJK-embedded rare word (`Celia` lp=-9.8) is repaired in standard mode but untouched in strict
    // mode.
    let draft = "我们正在优化Celia模块";
    let std_repaired = idx.apply_english_oov_entity_repairs(draft, Some(&dict));
    let strict_repaired = idx.apply_strict_english_oov_repairs(draft, Some(&dict));
    assert!(
        std_repaired.contains("Cilia"),
        "standard mode should repair CJK-embedded rare word: `{std_repaired}`"
    );
    assert_eq!(
        strict_repaired, draft,
        "strict pack mode must not touch words present in en_dict: `{strict_repaired}`"
    );
    // Already-capitalized canonical surface must never be downgraded to lowercase.
    assert_eq!(
        idx.apply_english_oov_entity_repairs("使用 Mailflow 处理邮件", Some(&dict)),
        "使用 Mailflow 处理邮件"
    );
}

#[test]
fn e2e_1668_phonetic_memory_split_ascii_orphan_and_acronym_repairs() {
    let idx = PhoneticMemoryIndex::from_terms(["ToBFM", "worktree", "Synapse", "Rust"]);
    let dict = syn_en_dict();

    let r1 = idx.apply_english_oov_entity_repairs("测试 To B F M 和 work tree", Some(&dict));
    assert!(
        r1.contains("ToBFM") && r1.contains("worktree"),
        "exact compact split repair failed: `{r1}`"
    );

    let r2 = idx.apply_english_oov_entity_repairs("连接 C NAPS 管道", Some(&dict));
    assert!(r2.contains("Synapse"), "orphan split repair failed: `{r2}`");

    let r3 = idx.apply_english_oov_entity_repairs("接入 To be FM 服务", Some(&dict));
    assert!(
        r3.contains("ToBFM"),
        "acronym-ending split repair failed: `{r3}`"
    );

    // Guard #2885: legitimate `<entity> <ACRONYM>` (`Rust AI`) must never be truncated to `Rust`.
    let r4 = idx.apply_english_oov_entity_repairs("学习 Rust AI 编程", Some(&dict));
    assert!(r4.contains("Rust AI"), "Rust AI must remain intact: `{r4}`");
}

#[test]
fn e2e_1669_phonetic_memory_dropped_syllable_5_and_6_char_vs_4_char_guard() {
    let idx = PhoneticMemoryIndex::from_terms(["第一性原理", "中文字体"]);
    let repaired = idx.apply_dropped_syllable_entity_repairs("要坚持地性原理来思考问题。");
    assert_eq!(repaired, "要坚持第一性原理来思考问题。");

    // Already-present 5-char entity must not be double-expanded.
    assert_eq!(
        idx.apply_dropped_syllable_entity_repairs("第一性原理很重要。"),
        "第一性原理很重要。"
    );

    // 3-char ordinary phrase (`种问题` in `这种问题`) must never falsely collide with 4-char
    // `中文字体`.
    assert_eq!(
        idx.apply_dropped_syllable_entity_repairs("解决这种问题很容易。"),
        "解决这种问题很容易。"
    );
}

#[test]
fn e2e_1670_phonetic_memory_cjk_translit_and_session_numeral_phrase_pair() {
    let idx = PhoneticMemoryIndex::from_terms(["Cilia", "phase 1"]);
    let dict = syn_en_dict();

    // CJK phonetic transliteration (`西利亚` -> `Cilia`).
    let t1 = idx.apply_english_oov_entity_repairs("正在编译西利亚插件。", Some(&dict));
    assert!(t1.contains("Cilia"), "CJK transliteration failed: `{t1}`");

    // Session numeral phrase generalization (`face one` / `Face六` -> `phase 1` / `phase 6`)
    // while leaving `Hugging Face` and `Face ID` untouched.
    let t2 = idx.apply_english_oov_entity_repairs(
        "先跑 face one 再跑 Face六，顺便看 Hugging Face 和 Face ID。",
        Some(&dict),
    );
    assert!(
        t2.contains("phase 1") && t2.contains("phase 6"),
        "session numeral phrase repair failed: `{t2}`"
    );
    assert!(
        t2.contains("Hugging Face") && t2.contains("Face ID"),
        "non-numeral Face phrases must stay intact: `{t2}`"
    );
}

#[test]
fn e2e_1671_pack_dict_rag_poetry_continuation_and_strong_joiner_upgrade() {
    let dir = tempfile::tempdir().unwrap();
    let pack_path = dir.path().join("poetry_couplet.imedict");

    let mut lex = Lexicon::new();
    lex.insert_pinyin_word(
        "问君能有几多愁",
        "wen jun neng you ji duo chou",
        -3.2,
        false,
    );
    lex.insert_pinyin_word(
        "恰似一江春水向东流",
        "qia si yi jiang chun shui xiang dong liu",
        -3.2,
        false,
    );
    lex.insert_continuation("问君能有几多愁", "？恰似一江春水向东流");
    CompiledDictBuilder::from_lexicon(&lex)
        .write_to_file(&pack_path)
        .unwrap();

    let rag = PackDictRag::from_paths(&[&pack_path]);
    let draft = "问均能有几多愁，恰似一江春水向东留。";
    let hits = rag.retrieve_for_draft(draft, 6);
    assert!(
        hits.iter().any(|h| h == "问君能有几多愁")
            && hits.iter().any(|h| h == "恰似一江春水向东流"),
        "poetry continuation hits missing: {hits:?}"
    );

    let repaired = rag.apply_exact_phonetic_repairs(draft);
    assert_eq!(
        repaired, "问君能有几多愁？恰似一江春水向东流。",
        "expected verse repair + strong `?` joiner upgrade"
    );
}

#[test]
fn e2e_1672_pack_dict_rag_domain_oov_repairs_with_and_without_en_dict() {
    let dir = tempfile::tempdir().unwrap();
    let pack_path = dir.path().join("tech_domain.imedict");

    let mut lex = Lexicon::new();
    lex.insert_english_term("PyTorch", -2.5, true);
    lex.insert_english_term("GitHub", -2.5, true);
    lex.insert_english_term("Haiku", -2.8, true);
    CompiledDictBuilder::from_lexicon(&lex)
        .write_to_file(&pack_path)
        .unwrap();

    let rag = PackDictRag::from_paths(&[&pack_path]);
    let dict = syn_en_dict();

    let with_dict = rag.apply_domain_oov_repairs("在 gitup 上看 PITOTCH 和 Hiku 模型", Some(&dict));
    assert!(
        with_dict.contains("GitHub")
            && with_dict.contains("PyTorch")
            && with_dict.contains("Haiku"),
        "domain OOV repair with dict failed: `{with_dict}`"
    );

    let without_dict = rag.apply_domain_oov_repairs("推送到 gitup 仓库", None);
    assert!(
        without_dict.contains("GitHub"),
        "domain OOV repair without dict failed: `{without_dict}`"
    );

    // Valid common English word (`time`, `work`) in dict must never be altered.
    assert_eq!(
        rag.apply_domain_oov_repairs("good time to work", Some(&dict)),
        "good time to work"
    );
}

#[test]
fn e2e_1673_confusion_graph_two_tier_ctx_vs_direct_and_dict_protection() {
    let dict = syn_en_dict();
    let entries = vec![
        // Tier 1 (confirm_count=1): CTX & hotword seed only, NO direct rewrite.
        make_confusion("tensa slip", "Tensa", 1, true),
        // Tier 2 single common English word (`time` lp=-4.5 in en_dict): protected from blind
        // direct rewrite!
        make_confusion("time", "Chime", 5, true),
        // Tier 2 multi-token English slip (`get up` -> `GitHub`): eligible for direct rewrite!
        make_confusion("get up", "GitHub", 3, true),
    ];
    let graph = PersonalConfusionGraph::from_entries(entries);

    let seeds = graph.hotword_seed_terms();
    assert!(seeds.iter().any(|s| s == "Tensa"));
    assert!(seeds.iter().any(|s| s == "GitHub"));

    let ctx = graph.retrieve_ctx_for_draft("use tensa slip and get up now", 6);
    assert!(ctx.iter().any(|c| c == "Tensa") && ctx.iter().any(|c| c == "GitHub"));

    let repaired = graph.apply_direct_repairs("Check time on get up with tensa slip.", Some(&dict));
    assert!(
        repaired.contains("GitHub"),
        "multi-token slip should repair: `{repaired}`"
    );
    assert!(
        repaired.contains("time"),
        "common single English word in en_dict must stay protected: `{repaired}`"
    );
    assert!(
        repaired.contains("tensa slip"),
        "confirm_count=1 entry must not direct-repair: `{repaired}`"
    );
}

#[test]
fn e2e_1674_confusion_graph_template_slot_ctx_seeds_and_attached_numerals() {
    let graph = PersonalConfusionGraph::from_entries(vec![make_confusion(
        "face <n>",
        "phase <n>",
        3,
        true,
    )]);

    let seeds = graph.hotword_seed_terms();
    assert!(
        seeds.iter().any(|s| s == "phase 1")
            && seeds.iter().any(|s| s == "phase 2")
            && seeds.iter().any(|s| s == "phase"),
        "template hotword seeds missing: {seeds:?}"
    );

    let draft = "检查 Face六、face 2 和 face1，保留 Face ID。";
    let ctx = graph.retrieve_ctx_for_draft(draft, 6);
    assert!(
        ctx.iter().any(|c| c == "phase 6")
            && ctx.iter().any(|c| c == "phase 2")
            && ctx.iter().any(|c| c == "phase 1"),
        "template ctx hits missing: {ctx:?}"
    );

    let repaired = graph.apply_direct_repairs(draft, None);
    assert!(repaired.contains("phase 6"));
    assert!(repaired.contains("phase 2"));
    assert!(repaired.contains("phase 1"));
    assert!(repaired.contains("Face ID"));
}

#[test]
fn e2e_1675_hotword_trie_pairwise_config_matrix_scale_bias_and_caps() {
    let dir = tempfile::tempdir().unwrap();
    let tok = syn_tok(dir.path());
    let terms = vec![
        "AI".to_string(),     // 2-char ASCII -> skipped by design
        "Chime".to_string(),  // ASCII -> inserts exact + leading-space variants
        "瘦金体".to_string(), // CJK -> exact variant
        "Qwen3".to_string(),  // mixed alphanumeric
        "Metal".to_string(),  // ASCII
    ];

    // Zero max_bias produces an empty trie even when enabled=true.
    let zero_bias = HotwordBiasTrie::build(
        &terms,
        &tok,
        HotwordTrieConfig {
            enabled: true,
            max_bias: 0.0,
            first_token_scale: 0.3,
            max_terms: 32,
        },
    );
    assert!(zero_bias.is_empty());

    // max_terms=2 only inspects the first 2 raw terms ("AI" skipped, "Chime" inserted).
    let capped = HotwordBiasTrie::build(
        &terms,
        &tok,
        HotwordTrieConfig {
            enabled: true,
            max_bias: 1.5,
            first_token_scale: 0.25,
            max_terms: 2,
        },
    );
    assert_eq!(capped.term_count(), 1);

    // first_token_scale=0.0 emits zero root biases, yet continuation biases fire after token 0.
    let zero_root = HotwordBiasTrie::build(
        &["Chime".to_string()],
        &tok,
        HotwordTrieConfig {
            enabled: true,
            max_bias: 2.0,
            first_token_scale: 0.0,
            max_terms: 16,
        },
    );
    let mut st = zero_root.new_state();
    assert!(zero_root.next_biases(&st).is_empty());
    let ids = tok.encode_plain("Chime");
    zero_root.advance(&mut st, ids[0]);
    assert!(
        zero_root
            .next_biases(&st)
            .iter()
            .any(|(id, b)| *id == ids[1] && *b > 1.0 && *b <= 2.0)
    );
}

#[test]
fn e2e_1676_hotword_trie_overlapping_cjk_and_ascii_multi_step_escalation() {
    let dir = tempfile::tempdir().unwrap();
    let tok = syn_tok(dir.path());
    let cfg = HotwordTrieConfig {
        enabled: true,
        max_bias: 2.0,
        first_token_scale: 0.30,
        max_terms: 32,
    };
    let trie = HotwordBiasTrie::build(
        &[
            "Qwen".into(),
            "Qwen3".into(),
            "Qwen3ASR".into(),
            "人工智能".into(),
            "人工智能体".into(),
        ],
        &tok,
        cfg,
    );
    assert_eq!(trie.term_count(), 5);

    let ids = tok.encode_plain("Qwen3ASR");
    let mut st = trie.new_state();
    let mut prev_b = 0.0_f32;
    for window in ids.windows(2) {
        let cur_b = trie
            .next_biases(&st)
            .into_iter()
            .find(|(id, _)| *id == window[0])
            .map(|(_, b)| b)
            .unwrap();
        assert!(
            cur_b >= prev_b - 1e-5,
            "bias dropped from {prev_b} to {cur_b}"
        );
        assert!(cur_b <= cfg.max_bias + 1e-5);
        prev_b = cur_b;
        trie.advance(&mut st, window[0]);
    }
    assert!(
        prev_b >= 1.99,
        "deep continuation should saturate at max_bias"
    );
}

#[test]
fn e2e_1677_deliver_protocol_replace_compat_and_all_malformed_prefix_matrix() {
    let rewrite_like = [
        "[REWRITE] 目标文本",
        "[REPLACE] 目标文本",
        "[REW] 目标文本",
        "[REWR] 目标文本",
        "[REPL] 目标文本",
        "[REWRITE 目标文本",
    ];
    for raw in rewrite_like {
        assert_eq!(
            parse_deliver_output(raw, true),
            DeliverAction::Rewrite("目标文本"),
            "allow_rewrite=true on `{raw}`"
        );
        assert_eq!(
            parse_deliver_output(raw, false),
            DeliverAction::Append("目标文本"),
            "allow_rewrite=false on `{raw}`"
        );
    }
    for raw in [
        "[APPEND] 目标文本",
        "[APP] 目标文本",
        "[APEND] 目标文本",
        "[APPEND 目标文本",
    ] {
        assert_eq!(
            parse_deliver_output(raw, true),
            DeliverAction::Append("目标文本"),
            "append prefix `{raw}`"
        );
    }
    for raw in ["[NOOP]", "[NOOP] extra trailing", "[NOOP"] {
        assert_eq!(parse_deliver_output(raw, false), DeliverAction::Noop);
        assert_eq!(parse_deliver_output(raw, true), DeliverAction::Noop);
    }
}

#[test]
fn e2e_1678_deliver_guards_anti_truncation_vs_restart_vs_stutter_vs_gloss() {
    // 1. Whole-sentence deletion without contradiction cue -> severe truncation.
    let two_sent = "你觉得这个架构方向如何？请结合性能指标详细分析一下。";
    assert!(is_severe_append_truncation(
        two_sent,
        "请结合性能指标详细分析一下。"
    ));

    // 2. Explicit restart cue (`重新说，`) exempts dropping the aborted opening.
    let restart = "我们明天去上海开会，重新说，后天直接在杭州线上同步。";
    assert!(!is_severe_append_truncation(
        restart,
        "后天直接在杭州线上同步。"
    ));

    // 3. Stutter deduplication (`postmodern，postmodern，postmodern` -> single mention) exempts.
    let stutter = "我们需要写一个 postmodern，postmodern，postmodern，postmodern 总结文档。";
    assert!(!is_severe_append_truncation(
        stutter,
        "我们需要写一个 postmodern 总结文档。"
    ));

    // 4. Mode-K character gloss sentence elision exempts.
    let gloss = "这个工具叫骨架。那两个字是骨头的骨和架构的架。";
    assert!(!is_severe_append_truncation(gloss, "这个工具叫骨架。"));

    // 5. Self-correction tail swallow (#29) -> severe truncation.
    let self_corr = "这个模型可能会吞数字，呃，不对，我不知道它会不会吞掉重要文字。";
    assert!(is_severe_append_truncation(
        self_corr,
        "这个模型可能会吞数字。"
    ));

    // 6. Premature-EOS trailing clause swallow (#52) -> severe truncation.
    let premature = "我们需要优化调度策略让显卡能够稳定执行推理任务并且持续输出高质量的最终结果。";
    assert!(is_severe_append_truncation(
        premature,
        "我们需要优化调度策略让显卡能够稳定执行推理任务。"
    ));
}

#[test]
fn e2e_1679_deliver_guards_rewrite_validity_and_prev_leak_interaction() {
    let prev = "明天上午九点在三号会议室开架构评审会。";
    // Verbatim prev swallowing real draft -> invalid rewrite (#9).
    assert!(!is_valid_rewrite_action(prev, "顺便通知一下测试同学", prev));
    // Empty delete WITH delete cue -> valid; WITHOUT delete cue -> invalid.
    assert!(is_valid_rewrite_action(prev, "刚才那句不要了，删掉", ""));
    assert!(!is_valid_rewrite_action(prev, "接下来讨论性能指标", ""));
    // Valid targeted entity edit -> valid.
    assert!(is_valid_rewrite_action(
        prev,
        "不对，改成十点开会",
        "明天上午十点在三号会议室开架构评审会。"
    ));
    // Same body mis-tagged as [APPEND] leaks `prev` via both invariants!
    assert!(has_appended_prev_leak(
        prev,
        "十点",
        "明天上午十点在三号会议室开架构评审会。"
    ));
}

#[test]
fn e2e_1680_parse_prompt_payload_all_control_lines_and_screen_terms_merge() {
    let raw = "\
Chime, Metal, Qwen3
memory: 瘦金体, 张聚夫
debug_dir: /tmp/chime_debug_voice
pack_dicts: /tmp/a.imedict | /tmp/b.imedict
en_dict: /tmp/core.imedict
history: 第一行历史\\n第二行历史
confusions: 哭得=>CUDA=>3 | face <n>=>phase <n>=>4
";
    let parsed = parse_prompt_payload(raw);
    assert_eq!(parsed.pass1_prompt, "Chime, Metal, Qwen3");
    assert!(!parsed.pass1_prompt.contains("瘦金体"));
    assert!(!parsed.pass1_prompt.contains("第一行历史"));
    assert!(!parsed.pass1_prompt.contains("CUDA"));
    assert_eq!(
        parsed.history_context.as_deref(),
        Some("第一行历史\n第二行历史")
    );
}

// ============================================================================
// Axis F: Full Lifecycle State, Multi-Utterance Session & Recovery Closure
// (E2E-1681..E2E-1696)
// ============================================================================

#[test]
fn e2e_1681_five_turn_dictation_lifecycle_append_rewrite_noop_stitch() {
    let mem = PhoneticMemoryIndex::from_terms(["瘦金体", "Kubernetes", "Chime"]);
    let mut committed = Vec::<String>::new();

    // Turn 1: [APPEND] with RAG prompt construction.
    let draft1 = "今天在受精体项目里测试部署流程。";
    let rag1 = mem.retrieve_for_draft(draft1, 6);
    assert!(rag1.iter().any(|t| t == "瘦金体"));
    let sys1 = build_deliver_system_prompt_with_rag(&rag1, "");
    assert!(sys1.contains("terms: 瘦金体") && !sys1.contains("prev:"));
    let act1 = parse_deliver_output("[APPEND] 今天在瘦金体项目里测试部署流程。", false);
    if let DeliverAction::Append(body) = act1 {
        assert!(!is_severe_append_truncation(draft1, body));
        committed.push(body.to_string());
    } else {
        panic!("expected Append on turn 1");
    }

    // Turn 2: [REWRITE] replacing Turn 1 in-place.
    let prev2 = committed.last().unwrap().clone();
    let draft2 = "不对，是明天测试部署流程。";
    let sys2 = build_deliver_system_prompt_with_rag(&[], &prev2);
    assert!(sys2.contains(&format!("prev: {prev2}")));
    let act2 = parse_deliver_output("[REWRITE] 明天在瘦金体项目里测试部署流程。", true);
    if let DeliverAction::Rewrite(body) = act2 {
        assert!(is_valid_rewrite_action(&prev2, draft2, body));
        *committed.last_mut().unwrap() = body.to_string();
    } else {
        panic!("expected Rewrite on turn 2");
    }

    // Turn 3: [NOOP] pure hesitation filler suppressed cleanly.
    let draft3 = "呃，嗯...";
    assert_eq!(parse_deliver_output("[NOOP]", true), DeliverAction::Noop);
    assert!(should_allow_noop(draft3));
    assert_eq!(committed.len(), 1);

    // Turn 4: [APPEND] checked for zero prev leak.
    let prev4 = committed.last().unwrap().clone();
    let draft4 = "同时验证集群弹性扩缩容能力。";
    let act4 = parse_deliver_output("[APPEND] 同时验证集群弹性扩缩容能力。", true);
    if let DeliverAction::Append(body) = act4 {
        assert!(!has_appended_prev_leak(&prev4, draft4, body));
        committed.push(body.to_string());
    } else {
        panic!("expected Append on turn 4");
    }

    // Turn 5: Multi-sentence split & stitch closure.
    let (done, tail) = split_completed_sentences("全部测试通过了。准备合并主分支！");
    assert_eq!(done.len(), 2);
    assert!(tail.is_empty());
    let turn5 = stitch_polished_segments(&done[0], &done[1]);
    committed.push(turn5);

    let full_doc = committed
        .iter()
        .fold(String::new(), |acc, s| stitch_polished_segments(&acc, s));
    assert_eq!(
        full_doc,
        "明天在瘦金体项目里测试部署流程。同时验证集群弹性扩缩容能力。全部测试通过了。\
         准备合并主分支！"
    );
}

#[test]
fn e2e_1682_confusion_learning_escalation_confirm_1_to_confirm_3_lifecycle() {
    // Stage 1: newly mined confusion (confirm_count=1) -> CTX only, never direct repair.
    let g1 = PersonalConfusionGraph::from_entries(vec![make_confusion("哭得", "CUDA", 1, true)]);
    assert_eq!(g1.retrieve_ctx_for_draft("在哭得上训练", 4), vec!["CUDA"]);
    assert_eq!(
        g1.apply_direct_repairs("在哭得上训练", None),
        "在哭得上训练"
    );

    // Stage 2: user confirms twice more (confirm_count=3) -> direct repair activates.
    let g2 = PersonalConfusionGraph::from_entries(vec![make_confusion("哭得", "CUDA", 3, true)]);
    assert_eq!(
        g2.apply_direct_repairs("在哭得上训练", None),
        "在CUDA上训练"
    );

    // Stage 3: user disables entry -> both CTX and direct repair cleanly revoked.
    let g3 = PersonalConfusionGraph::from_entries(vec![make_confusion("哭得", "CUDA", 3, false)]);
    assert!(g3.is_empty());
    assert!(g3.retrieve_ctx_for_draft("在哭得上训练", 4).is_empty());
    assert_eq!(
        g3.apply_direct_repairs("在哭得上训练", None),
        "在哭得上训练"
    );
}

#[test]
fn e2e_1683_prompt_payload_to_rag_to_deliver_system_prompt_pipeline() {
    let raw_prompt = "\
Chime, Metal
memory: 瘦金体, 张聚夫, 第一性原理
history: 刚才我们讨论了模型量化。
confusions: 哭得=>CUDA=>3 | 受精体=>瘦金体=>2
";
    let parsed = parse_prompt_payload(raw_prompt);
    assert_eq!(
        parsed.history_context.as_deref(),
        Some("刚才我们讨论了模型量化。")
    );

    let mem = PhoneticMemoryIndex::from_terms(["Chime", "Metal", "瘦金体", "张聚夫", "第一性原理"]);
    let conf_entries = parse_confusions_control_line("哭得=>CUDA=>3 | 受精体=>瘦金体=>2");
    assert_eq!(conf_entries.len(), 2);
    assert_eq!(conf_entries[0].confirm_count, 3);
    assert_eq!(conf_entries[1].confirm_count, 2);
    let conf = PersonalConfusionGraph::from_entries(conf_entries);

    let draft = "脏聚夫在哭得上用受精体测试。";
    let mut rag_hits = mem.retrieve_for_draft(draft, 8);
    for c in conf.retrieve_ctx_for_draft(draft, 4) {
        if !rag_hits.contains(&c) {
            rag_hits.push(c);
        }
    }
    let sys = build_deliver_system_prompt_with_rag(&rag_hits, "前一句提交文本。");
    assert!(sys.contains("张聚夫") && sys.contains("瘦金体") && sys.contains("CUDA"));
    assert!(sys.contains("prev: 前一句提交文本。"));
}

#[test]
fn e2e_1684_hotword_trie_multi_utterance_advance_match_diverge_reenter() {
    let dir = tempfile::tempdir().unwrap();
    let tok = syn_tok(dir.path());
    let trie = HotwordBiasTrie::build(
        &["Chime".into(), "Metal".into()],
        &tok,
        HotwordTrieConfig {
            enabled: true,
            max_bias: 2.0,
            first_token_scale: 0.30,
            max_terms: 16,
        },
    );
    let chime_ids = tok.encode_plain("Chime");
    let metal_ids = tok.encode_plain("Metal");
    let noise = tok.encode_plain("x")[0];

    let mut st = trie.new_state();
    // 1. Start matching `Chime`.
    trie.advance(&mut st, chime_ids[0]);
    assert!(
        trie.next_biases(&st)
            .iter()
            .any(|(id, b)| *id == chime_ids[1] && *b > 1.0)
    );
    // 2. Diverge on unrelated token -> continuation clears, root stays active.
    trie.advance(&mut st, noise);
    assert!(
        !trie
            .next_biases(&st)
            .iter()
            .any(|(id, _)| *id == chime_ids[1])
    );
    assert!(
        trie.next_biases(&st)
            .iter()
            .any(|(id, _)| *id == metal_ids[0])
    );
    // 3. Re-enter and complete `Metal` all the way to its final token.
    for &id in &metal_ids[..metal_ids.len() - 1] {
        trie.advance(&mut st, id);
    }
    assert!(
        trie.next_biases(&st)
            .iter()
            .any(|(id, b)| *id == *metal_ids.last().unwrap() && *b > 1.5)
    );
    // 4. After final token, trie returns cleanly to root and can immediately match `Chime` again.
    trie.advance(&mut st, *metal_ids.last().unwrap());
    assert!(
        trie.next_biases(&st)
            .iter()
            .any(|(id, _)| *id == chime_ids[0])
    );
}

#[test]
fn e2e_1685_prev_leak_retry_recovery_with_empty_prev_preserves_rag_hits() {
    let prev = "昨天晚上已经把语音测试脚本全部提交到主干分支了。";
    let draft = "今天开始验证并发压力场景。";
    let leaked_output =
        "[APPEND] 昨天晚上已经把语音测试脚本全部提交到主干分支了。今天开始验证并发压力场景。";
    let rag_hits = vec!["Chime".to_string(), "Metal".to_string()];

    let DeliverAction::Append(body1) = parse_deliver_output(leaked_output, true) else {
        panic!("expected Append");
    };
    assert!(has_appended_prev_leak(prev, draft, body1));

    // Retry with empty prev while keeping all RAG hits.
    let retry_sys = build_deliver_system_prompt_with_rag(&rag_hits, "");
    assert!(retry_sys.contains("terms: Chime, Metal"));
    assert!(!retry_sys.contains("prev:"));

    let clean_retry = "[APPEND] 今天开始验证并发压力场景。";
    let DeliverAction::Append(body2) = parse_deliver_output(clean_retry, false) else {
        panic!("expected Append on retry");
    };
    assert!(!has_appended_prev_leak(prev, draft, body2));
    assert!(!is_severe_append_truncation(draft, body2));
}

#[test]
fn e2e_1686_noop_guard_recovery_when_pass2_swallows_real_utterance() {
    // Pass 2 erroneously predicts [NOOP] on a real short utterance ("大样。" / "No.") -> blocked!
    for real in ["大样。", "No.", "还是先不做了。", "那这些可以都删掉了。"] {
        assert_eq!(parse_deliver_output("[NOOP]", true), DeliverAction::Noop);
        assert!(
            !should_allow_noop(real),
            "anti-swallow guard must reject [NOOP] on `{real}`"
        );
    }
    // Pure Chinese / English hesitation fillers -> allowed!
    for filler in ["嗯，呃...", "那个，额", "um, uh...", "hmm!"] {
        assert!(
            should_allow_noop(filler),
            "filler `{filler}` should allow [NOOP]"
        );
    }
}

#[test]
fn e2e_1687_rewrite_downgrade_and_validation_rejection_fallback_lifecycle() {
    // Case A: allow_rewrite=false downgrades [REWRITE] to Append.
    assert_eq!(
        parse_deliver_output("[REWRITE] 今天完成了接口联调。", false),
        DeliverAction::Append("今天完成了接口联调。")
    );
    // Case B: allow_rewrite=true, but hallucinated body fails is_valid_rewrite_action.
    let prev = "我们决定周三上线新版本。";
    let draft = "顺便写一下发布说明。";
    let hallucinated = "苹果香蕉西瓜菠萝草莓芒果。";
    let raw_rew = format!("[REWRITE] {hallucinated}");
    let DeliverAction::Rewrite(body) = parse_deliver_output(&raw_rew, true) else {
        panic!("expected Rewrite");
    };
    assert!(!is_valid_rewrite_action(prev, draft, body));
}

#[test]
fn e2e_1688_pack_dict_rag_reload_lifecycle_after_pack_update() {
    let dir = tempfile::tempdir().unwrap();
    let pack_path = dir.path().join("dynamic.imedict");

    let mut lex1 = Lexicon::new();
    lex1.insert_english_term("TensorRT", -2.5, true);
    CompiledDictBuilder::from_lexicon(&lex1)
        .write_to_file(&pack_path)
        .unwrap();
    let rag1 = PackDictRag::from_paths(&[&pack_path]);
    assert!(rag1.hotword_seed_terms().iter().any(|t| t == "TensorRT"));
    assert!(!rag1.hotword_seed_terms().iter().any(|t| t == "DeepSeek"));

    // Overwrite pack with v2 terms and reload.
    let mut lex2 = Lexicon::new();
    lex2.insert_english_term("DeepSeek", -2.3, true);
    lex2.insert_pinyin_word("百花齐放", "bai hua qi fang", -2.5, false);
    CompiledDictBuilder::from_lexicon(&lex2)
        .write_to_file(&pack_path)
        .unwrap();
    let rag2 = PackDictRag::from_paths(&[&pack_path]);
    assert!(rag2.hotword_seed_terms().iter().any(|t| t == "DeepSeek"));
    assert!(!rag2.hotword_seed_terms().iter().any(|t| t == "TensorRT"));
    assert!(
        rag2.retrieve_for_draft("学术界白话起访的景象", 4)
            .iter()
            .any(|h| h == "百花齐放")
    );
}

#[test]
fn e2e_1689_multi_sentence_rolling_split_prepolish_and_stitch_closure() {
    let snapshots = [
        "今天先整理一下测试计划",
        "今天先整理一下测试计划。然后运行第一批",
        "今天先整理一下测试计划。然后运行第一批回归测试！最后生成报告",
        "今天先整理一下测试计划。然后运行第一批回归测试！最后生成报告。",
    ];
    let mut frozen_count = 0usize;
    for snap in snapshots {
        let (done, _) = split_completed_sentences(snap);
        assert!(done.len() >= frozen_count);
        frozen_count = done.len();
    }
    let (final_done, final_tail) = split_completed_sentences(snapshots[3]);
    assert_eq!(final_done.len(), 3);
    assert!(final_tail.is_empty());
    let stitched = final_done
        .iter()
        .fold(String::new(), |acc, s| stitch_polished_segments(&acc, s));
    assert_eq!(stitched, snapshots[3]);
}

#[test]
fn e2e_1690_mode_k_gloss_two_sentence_elision_and_commit_lifecycle() {
    let target_sent = "请把收件人改成吴敏。";
    let gloss_sent = "那个字是口天吴的吴，敏捷的敏。";
    assert!(!is_character_gloss_sentence(target_sent));
    assert!(is_character_gloss_sentence(gloss_sent));

    let full_draft = format!("{target_sent}{gloss_sent}");
    let DeliverAction::Append(body) = parse_deliver_output("[APPEND] 请把收件人改成吴敏。", false)
    else {
        panic!("expected Append");
    };
    assert!(
        !is_severe_append_truncation(&full_draft, body),
        "Mode-K gloss elision must be exempt from severe truncation"
    );
}

#[test]
fn e2e_1691_doubled_char_hallucination_repair_after_deliver_parse() {
    let draft = "这两个方案大相径庭，而且结果不可思议，大家慢慢来。";
    let pass2_raw = "[APPEND] 这两个方案大相径径，而且结果不可思思，大家慢慢来。";
    let DeliverAction::Append(body) = parse_deliver_output(pass2_raw, false) else {
        panic!("expected Append");
    };
    let fixed = repair_doubled_char_hallucination(draft, body);
    assert_eq!(fixed, "这两个方案大相径庭，而且结果不可思议，大家慢慢来。");
}

#[test]
fn e2e_1692_cross_turn_numeral_template_generalization_lifecycle() {
    let entries = parse_confusions_control_line("face <n>=>phase <n>=>3");
    let graph = PersonalConfusionGraph::from_entries(entries);

    let turns = [
        ("先进入 face 2 阶段。", "phase 2"),
        ("再检查 Face three 的输出。", "phase 3"),
        ("最后验收 Face四 的指标。", "phase 4"),
        ("回顾 face10 的文档。", "phase 10"),
    ];
    for (input, expected) in turns {
        let ctx = graph.retrieve_ctx_for_draft(input, 4);
        assert!(
            ctx.iter().any(|c| c == expected),
            "ctx for `{input}`: {ctx:?}"
        );
        let repaired = graph.apply_direct_repairs(input, None);
        assert!(
            repaired.contains(expected),
            "repair for `{input}`: `{repaired}`"
        );
    }
    // Non-numeral phrase stays untouched.
    assert_eq!(
        graph.apply_direct_repairs("wear a face mask today", None),
        "wear a face mask today"
    );
}

#[test]
fn e2e_1693_bilingual_memory_priority_ranking_across_mixed_cjk_and_ascii() {
    // Rank order: `瘦金体` (rank 0) precedes `首金梯` (rank 1) with identical fuzzy key.
    let idx = PhoneticMemoryIndex::from_terms(["瘦金体", "首金梯", "上下文", "颜楷"]);
    let hits = idx.retrieve_for_draft("研究一下受精体和圣下门还有圆凯", 10);
    let pos_shou = hits.iter().position(|h| h == "瘦金体").unwrap();
    let pos_shouti = hits.iter().position(|h| h == "首金梯").unwrap();
    let pos_ctx = hits.iter().position(|h| h == "上下文").unwrap();
    let pos_yankai = hits.iter().position(|h| h == "颜楷").unwrap();
    // Tier 0 (exact fuzzy, rank 0 < rank 1) < Tier 1 (near-phonetic) < Tier 2 (medial glide).
    assert!(pos_shou < pos_shouti, "rank tie-break failed: {hits:?}");
    assert!(pos_shouti < pos_ctx, "tier 0 < tier 1 failed: {hits:?}");
    assert!(pos_ctx < pos_yankai, "tier 1 < tier 2 failed: {hits:?}");
}

#[test]
fn e2e_1694_confusions_control_line_roundtrip_to_graph_and_hotword_trie() {
    let dir = tempfile::tempdir().unwrap();
    let tok = syn_tok(dir.path());
    let line = "哭得=>CUDA=>3 | get up=>GitHub=>2 | face <n>=>phase <n>=>3";
    let entries = parse_confusions_control_line(line);
    assert_eq!(entries.len(), 3);
    let graph = PersonalConfusionGraph::from_entries(entries);
    let seeds = graph.hotword_seed_terms();
    assert!(seeds.iter().any(|s| s == "CUDA"));
    assert!(seeds.iter().any(|s| s == "GitHub"));
    assert!(seeds.iter().any(|s| s == "phase 1"));

    let trie = HotwordBiasTrie::build(
        &seeds,
        &tok,
        HotwordTrieConfig {
            enabled: true,
            max_bias: 2.0,
            first_token_scale: 0.30,
            max_terms: 32,
        },
    );
    assert!(trie.term_count() >= 3);
    let github_ids = tok.encode_plain("GitHub");
    let mut st = trie.new_state();
    trie.advance(&mut st, github_ids[0]);
    assert!(
        trie.next_biases(&st)
            .iter()
            .any(|(id, b)| *id == github_ids[1] && *b > 1.0)
    );
}

#[test]
fn e2e_1695_two_stage_rag_union_personal_memory_plus_pack_plus_confusions() {
    let dir = tempfile::tempdir().unwrap();
    let pack_path = dir.path().join("union.imedict");
    let mut lex = Lexicon::new();
    lex.insert_pinyin_word("百折不挠", "bai zhe bu nao", -2.5, false);
    lex.insert_english_term("WebGPU", -2.5, true);
    CompiledDictBuilder::from_lexicon(&lex)
        .write_to_file(&pack_path)
        .unwrap();

    let mem = PhoneticMemoryIndex::from_terms(["张聚夫", "瘦金体"]);
    let pack = PackDictRag::from_paths(&[&pack_path]);
    let conf = PersonalConfusionGraph::from_entries(vec![make_confusion("哭得", "CUDA", 2, true)]);

    let draft = "脏聚夫以白哲不闹的精神在哭得和 web gpu 上开发";
    let mut union = mem.retrieve_for_draft(draft, 6);
    for h in pack
        .retrieve_for_draft(draft, 6)
        .into_iter()
        .chain(conf.retrieve_ctx_for_draft(draft, 6))
    {
        if !union.contains(&h) {
            union.push(h);
        }
    }
    let prompt = build_deliver_system_prompt_with_rag(&union, "");
    assert!(prompt.contains("张聚夫"));
    assert!(prompt.contains("百折不挠"));
    assert!(prompt.contains("WebGPU"));
    assert!(prompt.contains("CUDA"));
}

#[test]
fn e2e_1696_preview_scheduling_lifecycle_first_active_settle_park_wake() {
    // 1. No speech energy -> never triggers.
    assert_eq!(
        should_trigger_streaming_preview(SAMPLE_RATE, SAMPLE_RATE, 0, 0, None, false),
        (false, None)
    );
    // 2. First speech preview fires (not yet settled).
    let (run1, settled1) = should_trigger_streaming_preview(SAMPLE_RATE, 0, 0, 0, None, true);
    assert!(run1 && settled1.is_none());
    // 3. Active speech continues -> fires again.
    let (run2, settled2) =
        should_trigger_streaming_preview(SAMPLE_RATE * 2, 0, SAMPLE_RATE, SAMPLE_RATE, None, true);
    assert!(run2 && settled2.is_none());
    // 4. User pauses >= 250ms -> fires ONE settling preview and returns settled_end.
    let silence_400ms = (SAMPLE_RATE * 40) / 100;
    let total_2400ms = SAMPLE_RATE * 2 + silence_400ms;
    let (run3, settled3) = should_trigger_streaming_preview(
        total_2400ms,
        silence_400ms,
        SAMPLE_RATE * 2,
        SAMPLE_RATE * 2,
        None,
        true,
    );
    assert!(run3);
    let settled_end = settled3.expect("must mark settled speech boundary");
    assert_eq!(settled_end, SAMPLE_RATE * 2);
    // 5. Continued silence -> parked at 0% GPU.
    let (run4, _) = should_trigger_streaming_preview(
        total_2400ms + SAMPLE_RATE,
        silence_400ms + SAMPLE_RATE,
        total_2400ms,
        settled_end,
        Some(settled_end),
        true,
    );
    assert!(!run4, "must stay parked during continued silence");
    // 6. New speech arrives past wake threshold -> wakes back up!
    let (run5, settled5) = should_trigger_streaming_preview(
        SAMPLE_RATE * 4,
        0,
        total_2400ms,
        settled_end,
        Some(settled_end),
        true,
    );
    assert!(run5 && settled5.is_none());
    // Cooldown scales smoothly between short (< 8s) and long (>= 8s) utterances.
    assert_eq!(
        preview_gpu_cooldown(SAMPLE_RATE * 3, Duration::from_millis(200)),
        Duration::from_millis(35)
    );
    assert_eq!(
        preview_gpu_cooldown(SAMPLE_RATE * 10, Duration::from_millis(200)),
        Duration::from_millis(200)
    );
    assert!(ends_with_terminal_sentence_punct("句末标点。"));
}

// ============================================================================
// Axis G: Differential, Algebraic & Metamorphic Oracle Verification
// (E2E-1697..E2E-1712)
// ============================================================================

#[test]
fn e2e_1697_fnv1a_cached_hotword_trie_vs_cold_built_exact_parity() {
    let dir = tempfile::tempdir().unwrap();
    let tok = syn_tok(dir.path());
    let cfg = HotwordTrieConfig {
        enabled: true,
        max_bias: 2.0,
        first_token_scale: 0.30,
        max_terms: 64,
    };
    let terms_a: Vec<String> = vec![
        "Chime".into(),
        "Kubernetes".into(),
        "瘦金体".into(),
        "PostgreSQL".into(),
        "Qwen3".into(),
    ];
    let terms_b: Vec<String> = vec![
        "Qwen3".into(),
        "Chime".into(),
        "Kubernetes".into(),
        "瘦金体".into(),
        "PostgreSQL".into(),
    ];

    // FNV-1a fingerprint sensitivity: identical sets share hash, reordered/modified sets differ.
    assert_eq!(
        fnv1a_hotword_fingerprint(&terms_a),
        fnv1a_hotword_fingerprint(&terms_a.clone())
    );
    assert_ne!(
        fnv1a_hotword_fingerprint(&terms_a),
        fnv1a_hotword_fingerprint(&terms_b)
    );

    // Cached trie vs freshly cold-built trie must emit bit-for-bit identical biases at every step.
    let cached = Arc::new(HotwordBiasTrie::build(&terms_a, &tok, cfg));
    let cold = HotwordBiasTrie::build(&terms_a, &tok, cfg);
    let trace = tok.encode_plain("Chime Kubernetes 瘦金体 Qwen3 unknown");
    let mut st_cached = cached.new_state();
    let mut st_cold = cold.new_state();
    assert_eq!(cached.next_biases(&st_cached), cold.next_biases(&st_cold));
    for &id in &trace {
        cached.advance(&mut st_cached, id);
        cold.advance(&mut st_cold, id);
        assert_eq!(cached.next_biases(&st_cached), cold.next_biases(&st_cold));
    }
}

#[test]
fn e2e_1698_normalize_fuzzy_syllable_strict_idempotency_and_equivalence_classes() {
    let pairs = [
        ("zhang", "zan"),
        ("cheng", "cen"),
        ("shuang", "suan"),
        ("ning", "lin"),
        ("feng", "hen"),
        ("fang", "han"),
        ("liang", "nian"),
        ("ZHONG", " zon "),
    ];
    for (a, b) in pairs {
        let na = normalize_fuzzy_syllable(a);
        let nb = normalize_fuzzy_syllable(b);
        assert_eq!(na, nb, "equivalence failed for `{a}` vs `{b}`");
        assert_eq!(normalize_fuzzy_syllable(&na), na, "not idempotent: `{na}`");
    }
}

#[test]
fn e2e_1699_confusion_graph_apply_direct_repairs_strict_idempotency_oracle() {
    let dict = syn_en_dict();
    let graph = PersonalConfusionGraph::from_entries(vec![
        make_confusion("哭得", "CUDA", 3, true),
        make_confusion("get up", "GitHub", 3, true),
        make_confusion("face <n>", "phase <n>", 3, true),
    ]);
    for s in [
        "在哭得上用 get up 推进 face 1 和 face 2。",
        "已经干净的 CUDA GitHub phase 3 句子。",
        "",
    ] {
        let once = graph.apply_direct_repairs(s, Some(&dict));
        let twice = graph.apply_direct_repairs(&once, Some(&dict));
        assert_eq!(once, twice, "not idempotent on `{s}`");
    }
}

#[test]
fn e2e_1700_repair_doubled_char_hallucination_idempotency_and_length_conservation() {
    let cases = [
        ("结果大相径庭", "结果大相径径"),
        ("不可思议的变化", "不可思思的变化"),
        ("大家高高兴兴", "大家高高兴兴"),
        ("简短", "简短"),
    ];
    for (draft, body) in cases {
        let once = repair_doubled_char_hallucination(draft, body);
        let twice = repair_doubled_char_hallucination(draft, &once);
        assert_eq!(once, twice, "not idempotent for `{body}`");
        assert_eq!(
            once.chars().count(),
            body.chars().count(),
            "character count must be conserved"
        );
    }
}

#[test]
fn e2e_1701_split_completed_sentences_non_whitespace_conservation_oracle() {
    let inputs = [
        "第一句。第二句！第三句？",
        "版本号 v1.2.3 发布于今天。请检查 https://example.com/a.b 链接。",
        "他说「你好！」然后继续写代码",
        "Hello world. Next sentence! Trailing fragment",
        "只有一句话没有句号",
        "  前导空格。  中间空格！  尾部片段  ",
    ];
    for input in inputs {
        let (done, tail) = split_completed_sentences(input);
        let mut combined = done.join("");
        combined.push_str(&tail);
        let orig_nws: String = input.chars().filter(|c| !c.is_whitespace()).collect();
        let rec_nws: String = combined.chars().filter(|c| !c.is_whitespace()).collect();
        assert_eq!(rec_nws, orig_nws, "lost/altered chars on `{input}`");
    }
}

#[test]
fn e2e_1702_stitch_polished_segments_associativity_and_identity_element() {
    // Identity element "".
    for seg in ["第一句。", "Hello world.", "中英Mix。"] {
        assert_eq!(stitch_polished_segments("", seg), seg);
        assert_eq!(stitch_polished_segments(seg, ""), seg);
    }
    // Associativity across CJK and English triples.
    for (a, b, c) in [
        ("第一句。", "第二句。", "第三句。"),
        ("Alpha.", "Beta.", "Gamma."),
        ("中文结束。", "English starts.", "继续中文。"),
    ] {
        let lhs = stitch_polished_segments(&stitch_polished_segments(a, b), c);
        let rhs = stitch_polished_segments(a, &stitch_polished_segments(b, c));
        assert_eq!(lhs, rhs, "stitch not associative on ({a}, {b}, {c})");
    }
}

#[test]
fn e2e_1703_parse_deliver_output_never_leaks_protocol_brackets_metamorphic() {
    let prefixes = [
        "[APPEND]",
        "[APP]",
        "[APEND]",
        "[APPEND ",
        "[REWRITE]",
        "[REPLACE]",
        "[REW]",
        "[REWR]",
        "[REPL]",
        "[REWRITE ",
        "[NOOP]",
    ];
    let forbidden = [
        "[APPEND", "[APP]", "[APEND]", "[REWRITE", "[REPLACE", "[REW]", "[REWR]", "[REPL]", "[NOOP",
    ];
    for p in prefixes {
        for raw in [
            format!("{p}正文内容"),
            format!("  {p}   正文内容  "),
            format!("\t{p}\n正文内容"),
        ] {
            for allow_rw in [false, true] {
                match parse_deliver_output(&raw, allow_rw) {
                    DeliverAction::Append(body) | DeliverAction::Rewrite(body) => {
                        for f in forbidden {
                            assert!(
                                !body.starts_with(f),
                                "leaked `{f}` in `{body}` from `{raw}`"
                            );
                        }
                    }
                    DeliverAction::Noop => {}
                }
            }
        }
    }
    for trunc_noop in ["[NOOP", "  [NOOP  ", "\t[NOOP\n"] {
        assert_eq!(parse_deliver_output(trunc_noop, false), DeliverAction::Noop);
        assert_eq!(parse_deliver_output(trunc_noop, true), DeliverAction::Noop);
    }
}

#[test]
fn e2e_1704_build_deliver_system_prompt_strict_term_and_char_caps() {
    for count in [0usize, 1, 14, 15, 30] {
        let terms: Vec<String> = (0..count).map(|i| format!("T{i:02}")).collect();
        let prompt = build_deliver_system_prompt_with_rag(&terms, "上一句");
        let lines: Vec<&str> = prompt.lines().collect();
        assert_eq!(lines[0], "mode: deliver");
        if let Some(tline) = lines.iter().find(|l| l.starts_with("terms: ")) {
            let body = tline.strip_prefix("terms: ").unwrap();
            let item_cnt = body.split(", ").count();
            assert!(item_cnt <= 14, "exceeded 14 terms cap: {item_cnt}");
            assert!(body.chars().count() <= 220, "exceeded 220 char cap");
        }
    }
}

#[test]
fn e2e_1705_phonetic_memory_retrieve_top_k_monotonicity_and_cap() {
    let idx = PhoneticMemoryIndex::from_terms([
        "瘦金体",
        "首金梯",
        "张聚夫",
        "王晓峰",
        "程序君",
        "上下文",
        "Kubernetes",
        "PostgreSQL",
    ]);
    let draft = "受精体 脏聚夫 王小风 陈旭军 圣下门 kuber netes postgre sql";
    let full = idx.retrieve_for_draft(draft, 16);
    assert!(full.len() >= 4, "expected >= 4 hits, got {full:?}");
    for k in [0usize, 1, 2, 3, 5, 8] {
        let sub = idx.retrieve_for_draft(draft, k);
        assert!(sub.len() <= k);
        assert_eq!(
            sub,
            full[..sub.len()],
            "top_k prefix stability broken at k={k}"
        );
    }
}

#[test]
fn e2e_1706_pack_dict_rag_apply_exact_phonetic_repairs_idempotency() {
    let dir = tempfile::tempdir().unwrap();
    let pack_path = dir.path().join("idemp.imedict");
    let mut lex = Lexicon::new();
    lex.insert_pinyin_word(
        "我失骄杨君失柳",
        "wo shi jiao yang jun shi liu",
        -3.0,
        false,
    );
    lex.insert_pinyin_word(
        "杨柳轻飏直上重霄九",
        "yang liu qing yang zhi shang chong xiao jiu",
        -3.0,
        false,
    );
    lex.insert_continuation("我失骄杨君失柳", "，杨柳轻飏直上重霄九");
    CompiledDictBuilder::from_lexicon(&lex)
        .write_to_file(&pack_path)
        .unwrap();

    let rag = PackDictRag::from_paths(&[&pack_path]);
    let raw = "我是焦杨，军是柳，杨柳青杨直上重霄。";
    let once = rag.apply_exact_phonetic_repairs(raw);
    let twice = rag.apply_exact_phonetic_repairs(&once);
    assert!(once.contains("我失骄杨君失柳"), "once=`{once}`");
    assert_eq!(
        once, twice,
        "apply_exact_phonetic_repairs must be idempotent"
    );
}

#[test]
fn e2e_1707_phonetic_memory_oov_and_dropped_syllable_repairs_idempotency() {
    let idx =
        PhoneticMemoryIndex::from_terms(["第一性原理", "ToBFM", "Synapse", "Cilia", "phase 1"]);
    let dict = syn_en_dict();
    let sample = "地性原理在 To B F M 和 C NAPS 与西利亚的 face one 上运行。";

    let d1 = idx.apply_dropped_syllable_entity_repairs(sample);
    let d2 = idx.apply_dropped_syllable_entity_repairs(&d1);
    assert_eq!(d1, d2);

    let o1 = idx.apply_english_oov_entity_repairs(&d1, Some(&dict));
    let o2 = idx.apply_english_oov_entity_repairs(&o1, Some(&dict));
    assert_eq!(o1, o2);

    let s1 = idx.apply_strict_english_oov_repairs(&d1, Some(&dict));
    let s2 = idx.apply_strict_english_oov_repairs(&s1, Some(&dict));
    assert_eq!(s1, s2);
}

#[test]
fn e2e_1708_hotword_trie_bias_bounds_and_sorted_dedup_invariant() {
    let dir = tempfile::tempdir().unwrap();
    let tok = syn_tok(dir.path());
    let cfg = HotwordTrieConfig {
        enabled: true,
        max_bias: 1.8,
        first_token_scale: 0.35,
        max_terms: 64,
    };
    let trie = HotwordBiasTrie::build(
        &[
            "Chime".into(),
            "ChimeVoice".into(),
            "ChimeCore".into(),
            "Metal".into(),
            "Metadata".into(),
        ],
        &tok,
        cfg,
    );
    let mut st = trie.new_state();
    for id in tok.encode_plain("ChimeVoice Metadata Chime") {
        let biases = trie.next_biases(&st);
        for w in biases.windows(2) {
            assert!(w[0].0 < w[1].0, "biases must be strictly sorted & deduped");
        }
        for (_, b) in &biases {
            assert!(*b > 0.0 && *b <= cfg.max_bias + 1e-6);
        }
        trie.advance(&mut st, id);
    }
}

#[test]
fn e2e_1709_hotword_trie_entry_vs_continuation_monotonicity_oracle() {
    let dir = tempfile::tempdir().unwrap();
    let tok = syn_tok(dir.path());
    let cfg = HotwordTrieConfig {
        enabled: true,
        max_bias: 2.2,
        first_token_scale: 0.25,
        max_terms: 16,
    };
    let trie = HotwordBiasTrie::build(&["KubernetesEngine".into()], &tok, cfg);
    let ids = tok.encode_plain("KubernetesEngine");
    let mut st = trie.new_state();
    let entry_bias = trie
        .next_biases(&st)
        .into_iter()
        .find(|(id, _)| *id == ids[0])
        .unwrap()
        .1;
    assert!((entry_bias - 0.55).abs() < 1e-4);

    trie.advance(&mut st, ids[0]);
    let depth1_bias = trie
        .next_biases(&st)
        .into_iter()
        .find(|(id, _)| *id == ids[1])
        .unwrap()
        .1;
    assert!(depth1_bias > entry_bias);
    assert!(depth1_bias <= cfg.max_bias + 1e-5);
}

#[test]
fn e2e_1710_should_allow_noop_monotonic_with_substantive_content() {
    let base_fillers = ["", "嗯", "呃...", "um, uh"];
    for f in base_fillers {
        assert!(should_allow_noop(f));
        assert!(should_allow_noop(&format!("{f} ，。")));
        assert!(!should_allow_noop(&format!("{f} 好")));
        assert!(!should_allow_noop(&format!("{f} ok")));
        assert!(!should_allow_noop(&format!("{f} 1")));
    }
}

#[test]
fn e2e_1711_has_appended_prev_leak_false_when_body_equals_draft() {
    let pairs = [
        (
            "昨天已经把语音识别管道优化完毕并且合并了。",
            "今天继续把语音识别管道的测试补齐。",
        ),
        ("明天上午九点开会讨论架构。", "明天上午九点记得带电脑。"),
        (
            "Rust and Metal run fast on Mac.",
            "Rust and Metal pass all tests.",
        ),
    ];
    for (prev, draft) in pairs {
        assert!(
            !has_appended_prev_leak(prev, draft, draft),
            "faithful append body==draft must never be flagged as prev leak"
        );
    }
}

#[test]
fn e2e_1712_trailing_silence_chunk_invariance_and_low_gain_scaling_oracle() {
    // 1.0 s active 440 Hz tone followed by 0.6 s silence.
    let mut pcm = Vec::with_capacity(SAMPLE_RATE * 2);
    for i in 0..SAMPLE_RATE {
        let t = (i as f32) / (SAMPLE_RATE as f32);
        pcm.push(0.2 * (2.0 * std::f32::consts::PI * 440.0 * t).sin());
    }
    pcm.extend(std::iter::repeat_n(0.0_f32, (SAMPLE_RATE * 60) / 100));

    let full_sil = trailing_silence_samples_from_tail(&pcm);
    assert_eq!(full_sil, (SAMPLE_RATE * 60) / 100);

    // Reassemble from small 320-sample chunks -> bit-identical result.
    let mut chunked = Vec::new();
    for c in pcm.chunks(320) {
        chunked.extend_from_slice(c);
    }
    assert_eq!(trailing_silence_samples_from_tail(&chunked), full_sil);

    // Low-gain (-32 dB, ~0.008 speech RMS with tiny noise floor) adaptive silence detection.
    let mut low_gain = Vec::with_capacity(pcm.len());
    for i in 0..SAMPLE_RATE {
        let t = (i as f32) / (SAMPLE_RATE as f32);
        low_gain.push(0.0015 * (2.0 * std::f32::consts::PI * 440.0 * t).sin());
    }
    low_gain.extend(std::iter::repeat_n(0.000_02_f32, (SAMPLE_RATE * 60) / 100));
    let low_sil = trailing_silence_samples_from_tail(&low_gain);
    assert_eq!(low_sil, (SAMPLE_RATE * 60) / 100);
}

// ============================================================================
// Axis H: Fault Injection, Protocol Attacks, Malformed Payloads & Concurrency Torture
// (E2E-1713..E2E-1728)
// ============================================================================

#[test]
fn e2e_1713_adversarial_prompt_injection_brackets_inside_user_speech() {
    // Mid-sentence protocol tags inside user speech must NEVER trigger Noop or Rewrite.
    let s1 = "[APPEND] 刚才文档里写了 [NOOP] 和 [REWRITE] 两个标签。";
    assert_eq!(
        parse_deliver_output(s1, true),
        DeliverAction::Append("刚才文档里写了 [NOOP] 和 [REWRITE] 两个标签。")
    );
    let s2 = "用户说 [REWRITE] 并不是协议指令。";
    assert_eq!(
        parse_deliver_output(s2, true),
        DeliverAction::Append("用户说 [REWRITE] 并不是协议指令。")
    );
    let s3 = "测试 [NOOP] 在句子中间。";
    assert_eq!(
        parse_deliver_output(s3, true),
        DeliverAction::Append("测试 [NOOP] 在句子中间。")
    );
}

#[test]
fn e2e_1714_adversarial_unclosed_nested_and_unicode_bracket_attacks() {
    let hostile = [
        "[REWRITE",
        "[APPEND",
        "[[APPEND]] 内容",
        "[\0NOOP]",
        "[APPEND] \u{202E}反转文字",
        "[REWRITE]\r\n[NOOP]",
        "[REPLACE] \x00payload",
    ];
    for h in hostile {
        let a_false = parse_deliver_output(h, false);
        assert!(
            !matches!(a_false, DeliverAction::Rewrite(_)),
            "allow_rewrite=false must NEVER return Rewrite on `{h:?}`"
        );
        let _ = parse_deliver_output(h, true);
    }
}

#[test]
fn e2e_1715_severe_truncation_attack_vs_legitimate_mode_k_gloss_boundary() {
    let attack_draft = "今天下午三点需要同步性能基准数据并且确认最终发布清单。";
    let attack_body = "今天下午三点需要。";
    assert!(
        is_severe_append_truncation(attack_draft, attack_body),
        "severe truncation attack must be caught"
    );

    let gloss_draft = "她的姓是张。这两个字是弓长张的张和敏捷的敏。";
    assert!(is_character_gloss_sentence(
        "这两个字是弓长张的张和敏捷的敏。"
    ));
    assert!(
        !is_severe_append_truncation(gloss_draft, "她的姓是张。"),
        "legitimate Mode-K gloss elision must not be blocked"
    );
}

#[test]
fn e2e_1716_adversarial_prev_leak_both_invariants_caught() {
    // Invariant 1: long contiguous verbatim prev echo (`weight >= 16`, `< 45%` grounded in draft).
    let prev1 = "我们刚刚把整个分布式编译缓存重构完了并且性能提升了三倍。";
    let draft1 = "现在准备写文档。";
    let leak1 = "我们刚刚把整个分布式编译缓存重构完了，现在准备写文档。";
    assert!(has_appended_prev_leak(prev1, draft1, leak1));

    // Invariant 2: short-utterance prev expansion (`body` grew >= 4 CJK chars drawn >= 60% from
    // prev).
    let prev2 = "明天上午九点开会";
    let draft2 = "十点";
    let leak2 = "明天上午十点开会";
    assert!(has_appended_prev_leak(prev2, draft2, leak2));
}

#[test]
fn e2e_1717_pack_dict_rag_corrupt_truncated_empty_and_dir_paths() {
    let dir = tempfile::tempdir().unwrap();
    let subdir = dir.path().join("a_directory");
    std::fs::create_dir(&subdir).unwrap();
    let empty_file = dir.path().join("empty.imedict");
    std::fs::write(&empty_file, b"").unwrap();
    let truncated = dir.path().join("trunc.imedict");
    std::fs::write(&truncated, b"IMED\x02\x00\x00\x00").unwrap();
    let garbage = dir.path().join("garbage.imedict");
    std::fs::write(&garbage, vec![0xDE_u8; 512]).unwrap();

    let valid = dir.path().join("valid.imedict");
    let mut lex = Lexicon::new();
    lex.insert_english_term("Vulkan", -2.5, true);
    CompiledDictBuilder::from_lexicon(&lex)
        .write_to_file(&valid)
        .unwrap();

    let rag = PackDictRag::from_paths(&[
        subdir.as_path(),
        empty_file.as_path(),
        truncated.as_path(),
        garbage.as_path(),
        valid.as_path(),
    ]);
    assert!(!rag.is_empty());
    assert!(rag.hotword_seed_terms().iter().any(|t| t == "Vulkan"));
}

#[test]
fn e2e_1718_parse_prompt_payload_10kb_control_bidi_nul_hostile_lines() {
    use std::fmt::Write as _;
    let mut payload = String::with_capacity(12_000);
    payload.push_str("Chime, \u{202E}Metal\x00, Rust\n");
    let _ = writeln!(payload, "memory: {}", "术语\u{200B},".repeat(400));
    let _ = writeln!(
        payload,
        "history: {}\\n{}",
        "历史".repeat(500),
        "结尾".repeat(500)
    );
    payload.push_str("confusions: 哭得=>CUDA=>3 | || => | bad\n");

    let parsed = parse_prompt_payload(&payload);
    assert!(parsed.pass1_prompt.contains("Chime"));
    assert!(!parsed.pass1_prompt.contains("历史"));
    assert!(parsed.history_context.as_deref().unwrap().contains('\n'));
}

#[test]
fn e2e_1719_confusion_graph_self_loop_overlapping_and_disabled_torture() {
    let entries = vec![
        make_confusion("循环", "循环", 5, true),
        make_confusion("alpha", "beta", 3, true),
        make_confusion("beta", "alpha", 3, true),
        make_confusion("cat", "DOG", 4, true),
        make_confusion("", "EMPTY", 4, true),
        make_confusion("off", "SHOULD_NOT", 4, false),
    ];
    let graph = PersonalConfusionGraph::from_entries(entries);
    // Must terminate in single pass (zero infinite loop) and respect ASCII word boundaries
    // (`concatenate` untouched).
    let out = graph.apply_direct_repairs("测试循环 concatenate cat off alpha", None);
    assert!(
        out.contains("concatenate"),
        "ASCII word boundary violated: `{out}`"
    );
    assert!(
        out.contains("DOG"),
        "exact standalone `cat` should repair: `{out}`"
    );
    assert!(!out.contains("SHOULD_NOT"));
}

#[test]
fn e2e_1720_hotword_trie_extreme_terms_1000_entries_long_and_control_chars() {
    let dir = tempfile::tempdir().unwrap();
    let tok = syn_tok(dir.path());
    let mut terms = Vec::with_capacity(1000);
    terms.push("A".repeat(40)); // > 16 tokens -> skipped
    terms.push("x".into()); // <= 2 ASCII -> skipped
    terms.push("你".into()); // 1 CJK -> skipped
    terms.push("🦀\0\u{202E}".into());
    for i in 0..996 {
        terms.push(format!("HotTerm{i:04}"));
    }
    let cfg = HotwordTrieConfig {
        enabled: true,
        max_bias: 2.0,
        first_token_scale: 0.30,
        max_terms: 32,
    };
    let trie = HotwordBiasTrie::build(&terms, &tok, cfg);
    assert!(trie.term_count() <= 32);
    let biases = trie.next_biases(&trie.new_state());
    assert!(
        biases
            .iter()
            .all(|(_, b)| *b > 0.0 && *b <= cfg.max_bias + 1e-5)
    );
}

#[test]
fn e2e_1721_parse_confusions_control_line_hostile_delimiters_and_overflow() {
    let hostile = "||| => | a=> | =>b | 哭得=>CUDA=>99999999999999999999 | x=>y=>-5 | \
                   valid=>Canonical=>4 | a=>b=>c=>d";
    let entries = parse_confusions_control_line(hostile);
    // Overflow count falls back safely to default 1; valid=>Canonical=>4 parses cleanly.
    let cuda = entries.iter().find(|e| e.canonical == "CUDA").unwrap();
    assert_eq!(cuda.confirm_count, 1);
    let valid = entries.iter().find(|e| e.canonical == "Canonical").unwrap();
    assert_eq!(valid.confirm_count, 4);
}

#[test]
fn e2e_1722_is_valid_rewrite_action_destructive_truncation_and_hallucination_attacks() {
    // 1. Destructive truncation by stray 1-char draft without repair cue (#252).
    assert!(!is_valid_rewrite_action(
        "今天下午把回退逻辑和回归测试都补全了。",
        "看",
        "今天下午把回退"
    ));
    // 2. Short ungrounded hallucination (#185).
    assert!(!is_valid_rewrite_action("大样。", "小样。", "这样。"));
    // 3. Long ungrounded hallucination (<55% grounded #64).
    assert!(!is_valid_rewrite_action(
        "检查语音模型量化结果。",
        "改一下表述",
        "春天花开万物复苏阳光明媚。"
    ));
    // 4. Verbatim prev swallowing substantive draft (#9).
    assert!(!is_valid_rewrite_action(
        "第一句已提交。",
        "继续补充第二句内容。",
        "第一句已提交。"
    ));
}

#[test]
fn e2e_1723_phonetic_memory_10kb_draft_with_symbols_bidi_and_nul() {
    let idx = PhoneticMemoryIndex::from_terms(["瘦金体", "张聚夫", "Kubernetes"]);
    let mut draft = String::with_capacity(11_000);
    draft.push_str(&"🦀🔥\u{202E}\x00!!! ".repeat(400));
    draft.push_str(&"a".repeat(500));
    draft.push_str(" 刚才脏聚夫讨论了受精体和 kuber netes ");
    draft.push_str(&"12345---".repeat(400));

    let hits = idx.retrieve_for_draft(&draft, 6);
    assert!(hits.iter().any(|h| h == "张聚夫"));
    assert!(hits.iter().any(|h| h == "瘦金体"));
    assert!(hits.iter().any(|h| h == "Kubernetes"));
}

#[test]
fn e2e_1724_split_and_stitch_hostile_quotes_decimals_and_10kb_punct_storm() {
    let storm = format!(
        "v1.2.3.4.5 IP 192.168.1.1 「「「测试。」」」{} 结尾",
        "？！。...".repeat(600)
    );
    let (done, tail) = split_completed_sentences(&storm);
    assert!(!done.is_empty());
    assert_eq!(tail, "结尾");
    let orig_nws: String = storm.chars().filter(|c| !c.is_whitespace()).collect();
    let rec_nws: String = format!("{}{}", done.join(""), tail)
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    assert_eq!(rec_nws, orig_nws);
}

#[test]
fn e2e_1725_deliver_system_prompt_overflow_220_char_boundary_and_control_chars() {
    // Exact 220-char boundary: 10 terms of 20 chars + 9 separators (", ", 18 chars) = 218 <= 220 ->
    // included.
    let fit_terms: Vec<String> = (0..10).map(|i| format!("Term{i:016}")).collect();
    let p_fit = build_deliver_system_prompt_with_rag(&fit_terms, "");
    assert!(p_fit.contains("terms: "), "218-char terms line should fit");

    // Overflow > 220 chars: 12 terms of 20 chars -> 262 chars > 220 -> omitted cleanly.
    let overflow_terms: Vec<String> = (0..12).map(|i| format!("Term{i:016}")).collect();
    let p_over = build_deliver_system_prompt_with_rag(&overflow_terms, "上一句");
    assert!(
        !p_over.contains("terms: "),
        ">220-char terms line must be omitted"
    );
    assert!(p_over.contains("prev: 上一句"));
}

#[test]
fn e2e_1726_concurrent_6_thread_phonetic_memory_and_pack_rag_stress() {
    let dir = tempfile::tempdir().unwrap();
    let pack_path = dir.path().join("concurrent.imedict");
    let mut lex = Lexicon::new();
    lex.insert_pinyin_word(
        "我失骄杨君失柳",
        "wo shi jiao yang jun shi liu",
        -3.0,
        false,
    );
    lex.insert_english_term("PyTorch", -2.5, true);
    CompiledDictBuilder::from_lexicon(&lex)
        .write_to_file(&pack_path)
        .unwrap();

    let mem = Arc::new(PhoneticMemoryIndex::from_terms([
        "瘦金体",
        "张聚夫",
        "第一性原理",
    ]));
    let pack = Arc::new(PackDictRag::from_paths(&[&pack_path]));
    let conf = Arc::new(PersonalConfusionGraph::from_entries(vec![make_confusion(
        "哭得", "CUDA", 3, true,
    )]));

    let handles: Vec<_> = (0..6)
        .map(|_| {
            let mem = Arc::clone(&mem);
            let pack = Arc::clone(&pack);
            let conf = Arc::clone(&conf);
            std::thread::spawn(move || {
                for _ in 0..40 {
                    let h = mem.retrieve_for_draft("脏聚夫喜欢受精体", 4);
                    assert!(h.iter().any(|x| x == "张聚夫") && h.iter().any(|x| x == "瘦金体"));
                    assert_eq!(
                        mem.apply_dropped_syllable_entity_repairs("坚持地性原理"),
                        "坚持第一性原理"
                    );
                    assert!(
                        pack.apply_exact_phonetic_repairs("我是焦杨军是柳。")
                            .contains("我失骄杨君失柳")
                    );
                    assert_eq!(conf.apply_direct_repairs("用哭得训练", None), "用CUDA训练");
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_1727_concurrent_6_thread_hotword_trie_independent_cursors_stress() {
    let dir = tempfile::tempdir().unwrap();
    let tok = Arc::new(syn_tok(dir.path()));
    let trie = Arc::new(HotwordBiasTrie::build(
        &[
            "Chime".into(),
            "Metal".into(),
            "Qwen3".into(),
            "RustLang".into(),
        ],
        &tok,
        HotwordTrieConfig {
            enabled: true,
            max_bias: 2.0,
            first_token_scale: 0.30,
            max_terms: 32,
        },
    ));
    let words = ["Chime", "Metal", "Qwen3", "RustLang", "Chime", "Metal"];

    let handles: Vec<_> = (0..6)
        .map(|tid| {
            let tok = Arc::clone(&tok);
            let trie = Arc::clone(&trie);
            let target = words[tid];
            std::thread::spawn(move || {
                let ids = tok.encode_plain(target);
                for _ in 0..50 {
                    let mut st = trie.new_state();
                    for pair in ids.windows(2) {
                        trie.advance(&mut st, pair[0]);
                        let biases = trie.next_biases(&st);
                        assert!(
                            biases.iter().any(|(id, b)| *id == pair[1] && *b > 1.0),
                            "thread {tid} lost continuation bias on `{target}`"
                        );
                    }
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_1728_concurrent_6_thread_worker_guards_and_prompt_parser_stress() {
    let handles: Vec<_> = (0..6)
        .map(|tid| {
            std::thread::spawn(move || {
                for iter in 0..50 {
                    let raw = format!("[APPEND] 线程{tid}第{iter}次输出。");
                    assert!(matches!(
                        parse_deliver_output(&raw, true),
                        DeliverAction::Append(_)
                    ));
                    assert!(is_character_gloss_sentence("那个字是口天吴"));
                    assert!(!should_allow_noop("正常语音内容"));
                    assert_eq!(
                        repair_doubled_char_hallucination("大相径庭", "大相径径"),
                        "大相径庭"
                    );
                    let parsed = parse_prompt_payload("Chime\nhistory: 隔离上文\n");
                    assert_eq!(parsed.pass1_prompt, "Chime");
                    assert_eq!(parsed.history_context.as_deref(), Some("隔离上文"));
                    let (done, tail) = split_completed_sentences("第一句。第二句");
                    assert_eq!(done.len(), 1);
                    assert_eq!(tail, "第二句");
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}
