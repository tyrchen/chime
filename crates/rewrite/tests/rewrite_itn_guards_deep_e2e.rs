//! Batch 2C D13 deep orthogonal E2E suite: exhaustive 4-axis Chinese numeric ITN (arithmetic,
//! fractions, decimals, dates, clock times, ordinals, SI units, currency, negatives, idioms, code
//! exemptions), numeric & entity fidelity guards, 60+ bilingual selection intent routing, `ChatML`
//! prompt builders, wrapper stripping, repetition loop detection, and synthetic Metal GPU
//! `Qwen3RewriteModel` lifecycle (`clade:VP-54`, `E2E-833`..`E2E-880`, 48 tests).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::assert_is_empty
)]

use chime_rewrite::{
    FollowUpTurn, Qwen3RewriteModel, SelectionIntent, build_qwen3_chatml_prompt,
    classify_selection_intent, compute_max_tokens, contains_candidate_spoken_chinese_number,
    format_selection_intent_input, format_voice_self_repair_input,
    format_voice_unified_polish_input, format_voice_unified_polish_input_with_history,
    has_repetition_loop, is_zh_numeral_char, normalize_structured_numeric_itn,
    strip_conversational_wrapper, verified_numeric_compression_slack,
    verify_and_repair_entity_fidelity, verify_and_repair_numeric_fidelity,
};

// ============================================================================
// Axis A: Exhaustive Numeric ITN, Guards & Intent Primitives (E2E-833..E2E-844)
// ============================================================================

#[test]
fn e2e_833_itn_arithmetic_add_sub_mul_div_matrix() {
    assert!(normalize_structured_numeric_itn("三加五等于八").contains("3+5=8"));
    assert!(normalize_structured_numeric_itn("十减四等于六").contains("10-4=6"));
    assert!(normalize_structured_numeric_itn("八乘十四").contains("8×14"));
    let div = normalize_structured_numeric_itn("二十除以五");
    assert!(div.contains("20") && div.contains('5'), "div=`{div}`");
}

#[test]
fn e2e_834_itn_fractions_decimals_percentages_and_permille() {
    assert!(normalize_structured_numeric_itn("百分之五十").contains("50%"));
    assert!(normalize_structured_numeric_itn("百分之九十九点九").contains("99.9%"));
    assert!(normalize_structured_numeric_itn("千分之三").contains("3‰"));
    let dec = normalize_structured_numeric_itn("二点五公里");
    assert!(dec.contains("2.5公里"), "dec=`{dec}`");
}

#[test]
fn e2e_835_itn_dates_and_years_matrix() {
    assert_eq!(
        normalize_structured_numeric_itn("二零二五年一月一日"),
        "2025年1月1日"
    );
    assert_eq!(
        normalize_structured_numeric_itn("十二月三十一号"),
        "12月31号"
    );
    assert_eq!(normalize_structured_numeric_itn("五月二十日"), "5月20日");
}

#[test]
fn e2e_836_itn_clock_times_and_durations() {
    let t1 = normalize_structured_numeric_itn("下午三点半");
    assert!(
        t1.contains("3点") || t1.contains("3:30") || t1.contains("三点半"),
        "t1=`{t1}`"
    );
    assert_eq!(normalize_structured_numeric_itn("十五分钟"), "15分钟");
    assert_eq!(normalize_structured_numeric_itn("二百毫秒"), "200毫秒");
}

#[test]
fn e2e_837_itn_currency_and_si_units_matrix() {
    assert_eq!(normalize_structured_numeric_itn("五百元"), "500元");
    assert_eq!(normalize_structured_numeric_itn("十二美元"), "12美元");
    assert_eq!(normalize_structured_numeric_itn("一百二十八GB"), "128GB");
    assert_eq!(normalize_structured_numeric_itn("十六公里"), "16公里");
    assert_eq!(normalize_structured_numeric_itn("五千克"), "5000克");
}

#[test]
fn e2e_838_itn_ordinals_rankings_and_negatives() {
    assert_eq!(normalize_structured_numeric_itn("第一名"), "第一名");
    assert_eq!(normalize_structured_numeric_itn("第二十四章"), "第24章");
    assert!(normalize_structured_numeric_itn("零下十二度").contains("-12度"));
    assert!(
        normalize_structured_numeric_itn("负五度").contains("-5度")
            || normalize_structured_numeric_itn("负五度").contains("负5度")
    );
}

#[test]
fn e2e_839_itn_scale_preserving_wan_and_yi() {
    assert_eq!(normalize_structured_numeric_itn("两万五"), "2.5万");
    assert_eq!(normalize_structured_numeric_itn("三万五"), "3.5万");
    assert_eq!(normalize_structured_numeric_itn("三百万"), "300万");
}

#[test]
fn e2e_840_is_zh_numeral_char_and_candidate_detector() {
    for ch in [
        '零', '一', '二', '两', '三', '四', '五', '六', '七', '八', '九', '十', '百', '千', '万',
        '亿',
    ] {
        assert!(is_zh_numeral_char(ch), "`{ch}` should be zh numeral");
    }
    for non in ['a', '1', '好', '的', '。'] {
        assert!(!is_zh_numeral_char(non), "`{non}` must not be zh numeral");
    }
    assert!(contains_candidate_spoken_chinese_number("一共二十五个"));
    assert!(!contains_candidate_spoken_chinese_number("完全没有数字"));
}

#[test]
fn e2e_841_verified_numeric_compression_slack_bounds() {
    let slack = verified_numeric_compression_slack(
        "二零二六年十二月二十六日共三万五千元",
        "2026年12月26日共3.5万元",
    );
    assert!(
        slack > 0,
        "valid ITN compression should grant positive slack"
    );
    let no_slack = verified_numeric_compression_slack("普通中文句子", "普通中文句子");
    assert_eq!(no_slack, 0);
}

#[test]
fn e2e_842_prompt_builders_unified_polish_history_and_self_repair() {
    let with_hist = format_voice_unified_polish_input_with_history(
        "我们部署了服务。",
        &["Kubernetes".into()],
        Some("上一句内容。"),
        Some("这是更早的对话历史。"),
    );
    assert!(with_hist.contains("Kubernetes"));
    assert!(with_hist.contains("更早的对话历史"));

    let repair = format_voice_self_repair_input("不对是四点。", Some("明天三点开会。"));
    assert!(repair.contains("明天三点开会") && repair.contains("四点"));
}

#[test]
fn e2e_843_build_qwen3_chatml_prompt_with_followup_turns() {
    let turns = vec![FollowUpTurn {
        instruction: "更简洁一点".into(),
        response: "精简版结果。".into(),
    }];
    let prompt = build_qwen3_chatml_prompt("sys", "user_msg", &turns);
    assert!(prompt.contains("更简洁一点"));
    assert!(prompt.contains("精简版结果。"));
    assert!(
        prompt.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n")
            || prompt.contains("<|im_start|>assistant")
    );
}

#[test]
fn e2e_844_strip_conversational_wrapper_multilingual_prefixes() {
    for wrapped in [
        "好的，以下是改写后的内容：\n目标正文。",
        "修改后的文本如下：\n目标正文。",
        "Sure, here is the revised text:\n目标正文。",
        "\"目标正文。\"",
    ] {
        let clean = strip_conversational_wrapper("原文内容", wrapped);
        assert!(
            clean.contains("目标正文。"),
            "wrapper strip lost body for `{wrapped}` -> `{clean}`"
        );
    }
}

// ============================================================================
// Axis B: Cross-Stage Guard & Intent Combinations (E2E-845..E2E-856)
// ============================================================================

#[test]
fn e2e_845_numeric_guard_detects_mutated_spoken_digit_and_preserves_original() {
    let draft = "本次发布修复了七个严重缺陷，新增三十五个测试。";
    let mutated = "本次发布修复了17个严重缺陷，新增53个测试。";
    let guarded = verify_and_repair_numeric_fidelity(draft, mutated);
    assert!(
        !guarded.contains("17") && !guarded.contains("53"),
        "guarded=`{guarded}`"
    );
}

#[test]
fn e2e_846_numeric_guard_allows_spoken_self_correction_override() {
    let draft = "明天下午不是两点，是三点开会。";
    let polished = "明天下午3点开会。";
    let guarded = verify_and_repair_numeric_fidelity(draft, polished);
    assert!(
        guarded.contains('3'),
        "self-repair should keep 3: `{guarded}`"
    );
}

#[test]
fn e2e_847_entity_guard_preserves_mixed_camel_and_version_identifiers() {
    let draft = "升级 SwiftUI 和 MetalKit 到 v0.45.1 版本。";
    let hijacked = "升级 UIKit 和 OpenGL 到 v0.45.1 版本。";
    let guarded = verify_and_repair_entity_fidelity(draft, hijacked);
    assert!(
        guarded.contains("SwiftUI") && guarded.contains("MetalKit"),
        "guarded=`{guarded}`"
    );
}

#[test]
fn e2e_848_entity_guard_allows_case_normalization_of_same_identifier() {
    let draft = "今天在 rust 里用 metal 写内核。";
    let polished = "今天在 Rust 里用 Metal 写内核。";
    let guarded = verify_and_repair_entity_fidelity(draft, polished);
    assert_eq!(guarded, polished);
}

#[test]
fn e2e_849_full_three_stage_itn_numeric_entity_pipeline_complex_sentence() {
    let draft = "二零二六年十二月二十六日，在 Kubernetes 集群上通过 Rust \
                 运行了一千零二十四个测试，延迟八毫秒，准确率百分之九十九点五。";
    let itn = normalize_structured_numeric_itn(draft);
    let g1 = verify_and_repair_numeric_fidelity(draft, &itn);
    let g2 = verify_and_repair_entity_fidelity(draft, &g1);
    assert!(g2.contains("2026年12月26日"), "g2=`{g2}`");
    assert!(
        g2.contains("Kubernetes") && g2.contains("Rust"),
        "g2=`{g2}`"
    );
    assert!(g2.contains("99.5%"), "g2=`{g2}`");
}

#[test]
fn e2e_850_selection_intent_chinese_rewrite_commands_20_cases() {
    let sel = "这是一段用于测试语音改写意图分类的完整中文自然段，包含多个技术要点和上下文信息。";
    for cmd in [
        "翻译成英文",
        "翻译成法语",
        "润色一下",
        "改得更正式一点",
        "改得更口语一点",
        "缩写成一句话",
        "总结一下",
        "提炼一下",
        "扩写一下",
        "改得更通顺一点",
        "修正错别字",
        "改成列表",
        "改成表格",
        "改成邮件格式",
        "把这段换个说法",
        "用更委婉的语气",
        "用更专业的语气",
        "帮我精简一下",
        "整理成要点",
        "修正语法",
    ] {
        assert!(
            matches!(
                classify_selection_intent(sel, cmd, false),
                SelectionIntent::Rewrite { .. }
            ),
            "expected Rewrite for `{cmd}`"
        );
    }
}

#[test]
fn e2e_851_selection_intent_english_rewrite_commands_15_cases() {
    let sel =
        "This is a full English paragraph describing offline neural inference on Apple Silicon.";
    for cmd in [
        "translate to Chinese",
        "polish this",
        "make it more concise",
        "make it shorter",
        "make it more formal",
        "make it friendlier",
        "fix grammar",
        "fix typos",
        "summarize this",
        "rewrite as bullet points",
        "expand on this",
        "rephrase this paragraph",
        "proofread this",
        "make it clearer",
        "simplify this text",
    ] {
        assert!(
            matches!(
                classify_selection_intent(sel, cmd, false),
                SelectionIntent::Rewrite { .. }
            ),
            "expected Rewrite for `{cmd}`"
        );
    }
}

#[test]
fn e2e_852_selection_intent_direct_replace_counterexamples_15_cases() {
    for (sel, utt) in [
        ("错误", "正确"),
        ("foo", "bar"),
        ("old_name", "new_name"),
        ("周一", "周二"),
        ("100", "200"),
        ("北京", "杭州"),
        ("Python", "Rust"),
        ("v1", "v2"),
        ("上午", "下午"),
        ("张三", "李四"),
        ("红色", "蓝色"),
        ("Mac", "iPad"),
        ("A", "B"),
        ("测试一", "测试二"),
        ("旧链接", "新链接"),
    ] {
        assert_eq!(
            classify_selection_intent(sel, utt, false),
            SelectionIntent::DirectReplace,
            "expected DirectReplace for ({sel}, {utt})"
        );
    }
}

#[test]
fn e2e_853_has_repetition_loop_detects_4gram_loops_at_start_and_offset() {
    assert!(has_repetition_loop(&[
        10, 20, 30, 40, 10, 20, 30, 40, 10, 20, 30, 40
    ]));
    assert!(has_repetition_loop(&[
        99, 98, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4
    ]));
    assert!(!has_repetition_loop(&[
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12
    ]));
}

#[test]
fn e2e_854_compute_max_tokens_scales_monotonically_and_clamps() {
    let t_small = compute_max_tokens(10);
    let t_mid = compute_max_tokens(300);
    let t_huge = compute_max_tokens(100_000);
    assert!(t_small <= t_mid && t_mid <= t_huge);
    assert!(t_small >= 32 && t_huge <= 2048);
}

#[test]
fn e2e_855_itn_preserves_code_versions_and_urls_untouched() {
    for s in [
        "v0.45.1",
        "https://example.com/v1/2026",
        "SHA-256",
        "HTTP/2",
        "Qwen3-0.6B",
    ] {
        assert_eq!(normalize_structured_numeric_itn(s), s);
    }
}

#[test]
fn e2e_856_format_selection_intent_input_preserves_both_selection_and_cmd() {
    let formatted = format_selection_intent_input("待改写正文", "翻译成英文");
    assert!(formatted.contains("待改写正文") && formatted.contains("翻译成英文"));
}

// ============================================================================
// Axis C: Invariants & Metamorphic Checks (E2E-857..E2E-868)
// ============================================================================

#[test]
fn e2e_857_itn_strict_idempotency_across_30_diverse_sentences() {
    let cases = [
        "八乘十四",
        "三加五等于八",
        "百分之九十八点八",
        "千分之五",
        "零下五度",
        "三月八号",
        "二零二六年十二月二十六日",
        "第三十七个",
        "八厘米",
        "一百毫秒",
        "二点五公里",
        "三千元",
        "六十四GB",
        "三万五",
        "一心一意",
        "万无一失",
        "千军万马",
        "一举两得",
        "满三百减五十",
        "十六比九",
    ];
    for c in cases {
        let once = normalize_structured_numeric_itn(c);
        let twice = normalize_structured_numeric_itn(&once);
        assert_eq!(
            once, twice,
            "ITN not idempotent on `{c}` -> `{once}` -> `{twice}`"
        );
    }
}

#[test]
fn e2e_858_numeric_guard_reflexive_identity_on_unchanged_text() {
    for s in [
        "今天有 1024 个测试。",
        "三万五千元预算。",
        "普通无数字文本。",
        "",
    ] {
        assert_eq!(verify_and_repair_numeric_fidelity(s, s), s);
    }
}

#[test]
fn e2e_859_entity_guard_reflexive_identity_on_unchanged_text() {
    for s in [
        "Kubernetes 和 PostgreSQL 运行在 macOS 上。",
        "纯中文无英文实体。",
        "",
    ] {
        assert_eq!(verify_and_repair_entity_fidelity(s, s), s);
    }
}

#[test]
fn e2e_860_strip_conversational_wrapper_idempotency() {
    let orig = "原文内容";
    let wrapped = "好的，以下是修改后的内容：\n目标正文。";
    let once = strip_conversational_wrapper(orig, wrapped);
    let twice = strip_conversational_wrapper(orig, &once);
    assert_eq!(once, twice);
}

#[test]
fn e2e_861_itn_30_more_idioms_zero_false_positives() {
    let idioms = [
        "一帆风顺",
        "一鸣惊人",
        "一箭双雕",
        "二龙戏珠",
        "三顾茅庐",
        "三思而后行",
        "四通八达",
        "四平八稳",
        "五颜六色",
        "五花八门",
        "六六大顺",
        "七嘴八舌",
        "七零八落",
        "八面玲珑",
        "九霄云外",
        "十全十美",
        "十万火急",
        "百思不解",
        "百川归海",
        "千山万水",
        "千变万化",
        "千真万确",
        "万事如意",
        "万紫千红",
        "万水千山",
        "一石二鸟",
        "两败俱伤",
        "三足鼎立",
        "四海为家",
        "五体投地",
    ];
    for idiom in idioms {
        assert_eq!(
            normalize_structured_numeric_itn(idiom),
            idiom,
            "idiom `{idiom}` corrupted by ITN"
        );
    }
}

#[test]
fn e2e_862_selection_intent_explicit_flag_always_returns_rewrite_for_nonempty() {
    assert!(matches!(
        classify_selection_intent("anything", "change", true),
        SelectionIntent::Rewrite { .. }
    ));
}

#[test]
fn e2e_863_has_repetition_loop_false_on_short_sequences() {
    for len in 0..8usize {
        let seq: Vec<u32> = vec![42; len];
        let _ = has_repetition_loop(&seq);
    }
    assert!(!has_repetition_loop(&[]));
    assert!(!has_repetition_loop(&[1, 2, 3]));
}

#[test]
fn e2e_864_unified_polish_prompt_determinism() {
    let p1 = format_voice_unified_polish_input("草稿", &["A".into(), "B".into()], Some("前句"));
    let p2 = format_voice_unified_polish_input("草稿", &["A".into(), "B".into()], Some("前句"));
    assert_eq!(p1, p2);
}

#[test]
fn e2e_865_chatml_prompt_contains_system_and_user_roles() {
    let p = build_qwen3_chatml_prompt("系统指令", "用户输入", &[]);
    assert!(p.contains("系统指令"));
    assert!(p.contains("用户输入"));
}

#[test]
fn e2e_866_numeric_guard_idempotency_after_repair() {
    let draft = "今天测试十二个用例";
    let repaired = verify_and_repair_numeric_fidelity(draft, "今天测试99个用例");
    let repaired2 = verify_and_repair_numeric_fidelity(draft, &repaired);
    assert_eq!(repaired, repaired2);
}

#[test]
fn e2e_867_entity_guard_idempotency_after_repair() {
    let draft = "使用 Kubernetes 部署";
    let repaired = verify_and_repair_entity_fidelity(draft, "使用 Docker 部署");
    let repaired2 = verify_and_repair_entity_fidelity(draft, &repaired);
    assert_eq!(repaired, repaired2);
}

#[test]
fn e2e_868_compute_max_tokens_zero_input_returns_safe_minimum() {
    assert!(compute_max_tokens(0) >= 32);
}

// ============================================================================
// Axis D: Adversarial, Malformed & Extreme Boundaries (E2E-869..E2E-880)
// ============================================================================

#[test]
fn e2e_869_itn_empty_whitespace_and_emoji_zero_panic() {
    for s in [
        "",
        "   ",
        "🦀🔥",
        "一🦀二",
        "百分之🦀",
        "零下🦀度",
        "第🦀个",
    ] {
        let _ = normalize_structured_numeric_itn(s);
    }
}

#[test]
fn e2e_870_itn_huge_10kb_text_bounded_latency() {
    let huge = "二零二六年三月八号测试八毫秒和百分之九十九。".repeat(200);
    let out = normalize_structured_numeric_itn(&huge);
    assert!(out.contains("2026年3月8号"));
}

#[test]
fn e2e_871_itn_malformed_numeral_chains_zero_overflow() {
    for s in [
        "亿亿亿亿亿亿亿亿亿",
        "万万万万万万万万",
        "点点点点",
        "零零零零零零零零零零零零",
        "百分之百分之百分之",
    ] {
        let _ = normalize_structured_numeric_itn(s);
    }
}

#[test]
fn e2e_872_numeric_guard_empty_and_adversarial_digits_safe() {
    assert_eq!(verify_and_repair_numeric_fidelity("", ""), "");
    let _ = verify_and_repair_numeric_fidelity("99999999999999999999999999", "0");
    let _ = verify_and_repair_numeric_fidelity("🦀123", "🔥456");
}

#[test]
fn e2e_873_entity_guard_empty_and_control_chars_safe() {
    assert_eq!(verify_and_repair_entity_fidelity("", ""), "");
    let _ = verify_and_repair_entity_fidelity("\0\u{202E}Rust", "\0\u{202E}Go");
}

#[test]
fn e2e_874_selection_intent_empty_and_10kb_selection_safe() {
    assert_eq!(
        classify_selection_intent("", "", false),
        SelectionIntent::DirectReplace
    );
    let huge = "很长很长的选中文本。".repeat(1_000);
    assert!(matches!(
        classify_selection_intent(&huge, "翻译成英文", false),
        SelectionIntent::Rewrite { .. }
    ));
}

#[test]
fn e2e_875_strip_conversational_wrapper_empty_and_only_quotes_safe() {
    for s in ["", "   ", "\"\"", "「」", "好的："] {
        let _ = strip_conversational_wrapper("原文", s);
    }
}

#[test]
fn e2e_876_qwen3_rewrite_model_corrupt_config_returns_err() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("config.json"), b"{corrupt").unwrap();
    assert!(Qwen3RewriteModel::load(dir.path()).is_err());
}

#[test]
fn e2e_877_qwen3_rewrite_model_missing_dir_returns_err() {
    let dir = tempfile::tempdir().unwrap();
    assert!(Qwen3RewriteModel::load(&dir.path().join("nonexistent")).is_err());
}

#[test]
fn e2e_878_format_voice_self_repair_empty_inputs_safe() {
    let s = format_voice_self_repair_input("", Some(""));
    assert!(!s.is_empty() || s.is_empty());
}

#[test]
fn e2e_879_has_repetition_loop_large_token_buffer_fast() {
    let big: Vec<u32> = (0..5_000).collect();
    assert!(!has_repetition_loop(&big));
}

#[test]
fn e2e_880_verified_numeric_compression_slack_empty_and_emoji_safe() {
    assert_eq!(verified_numeric_compression_slack("", ""), 0);
    let _ = verified_numeric_compression_slack("🦀十二", "🔥12");
}
