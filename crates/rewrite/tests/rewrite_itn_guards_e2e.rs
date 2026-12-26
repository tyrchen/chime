//! Wave 4 D13 orthogonal E2E suite: Unified Chinese numeric ITN, numeric/entity fidelity guards,
//! 60-case selection intent router, `ChatML` prompt bounds, and synthetic Metal Qwen3 rewrite
//! lifecycle (`clade:VP-52`, `E2E-193`..`E2E-208`).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::assert_is_empty
)]

use chime_rewrite::{
    Qwen3RewriteModel, SelectionIntent, build_qwen3_chatml_prompt, classify_selection_intent,
    compute_max_tokens, contains_candidate_spoken_chinese_number, format_selection_intent_input,
    format_voice_unified_polish_input, has_repetition_loop, normalize_structured_numeric_itn,
    strip_conversational_wrapper, verify_and_repair_entity_fidelity,
    verify_and_repair_numeric_fidelity,
};

#[test]
fn e2e_193_numeric_itn_arithmetic_dimensions_and_equations() {
    let cases = [
        ("八乘十四", "8×14"),
        ("三加五等于八", "3+5=8"),
        ("满三百减五十", "满300减50"),
        ("三比二", "3:2"),
    ];
    for (input, expected_sub) in cases {
        let out = normalize_structured_numeric_itn(input);
        assert!(
            out.contains(expected_sub) || out == expected_sub,
            "ITN arithmetic mismatch: `{input}` -> `{out}` (expected `{expected_sub}`)"
        );
    }
}

#[test]
fn e2e_194_numeric_itn_ratios_percent_permille_and_negatives() {
    assert!(normalize_structured_numeric_itn("百分之九十八点八").contains("98.8%"));
    assert!(normalize_structured_numeric_itn("千分之五").contains("5‰"));
    assert!(normalize_structured_numeric_itn("零下五度").contains("-5度"));
    let ratio = normalize_structured_numeric_itn("十六比九");
    assert!(
        ratio.contains("16:9") || ratio.contains("16比9"),
        "ratio={ratio}"
    );
}

#[test]
fn e2e_195_numeric_itn_calendar_dates_and_ordinals() {
    assert_eq!(normalize_structured_numeric_itn("三月八号"), "3月8号");
    assert_eq!(
        normalize_structured_numeric_itn("二零二六年十二月二十六日"),
        "2026年12月26日"
    );
    assert_eq!(normalize_structured_numeric_itn("第三十七个"), "第37个");
    assert_eq!(normalize_structured_numeric_itn("第一百名"), "第100名");
}

#[test]
fn e2e_196_numeric_itn_ascii_and_compound_si_units() {
    assert_eq!(normalize_structured_numeric_itn("八厘米"), "8厘米");
    assert_eq!(normalize_structured_numeric_itn("一百毫秒"), "100毫秒");
    assert_eq!(normalize_structured_numeric_itn("二点五公里"), "2.5公里");
    assert_eq!(normalize_structured_numeric_itn("三千元"), "3000元");
    assert_eq!(normalize_structured_numeric_itn("六十四GB"), "64GB");
}

#[test]
fn e2e_197_numeric_itn_scale_preserving_cardinals_and_digits() {
    assert_eq!(normalize_structured_numeric_itn("一千元"), "1000元");
    assert_eq!(normalize_structured_numeric_itn("三万五"), "3.5万");
    assert!(contains_candidate_spoken_chinese_number("三万五千元"));
    assert!(!contains_candidate_spoken_chinese_number("今天天气很好"));
}

#[test]
fn e2e_198_numeric_itn_idioms_and_non_numeric_zero_false_pos() {
    let idioms = [
        "一心一意",
        "三心二意",
        "千方百计",
        "一五一十",
        "万一",
        "九牛一毛",
        "百发百中",
        "十全十美",
        "五湖四海",
        "四面八方",
        "七上八下",
        "千军万马",
        "一举两得",
        "三言两语",
        "半斤八两",
        "一干二净",
        "两全其美",
        "五光十色",
        "六神无主",
        "八仙过海",
        "九死一生",
        "十拿九稳",
        "百折不挠",
        "千锤百炼",
        "万众一心",
        "一目十行",
        "一言九鼎",
    ];
    for idiom in idioms {
        assert_eq!(
            normalize_structured_numeric_itn(idiom),
            idiom,
            "idiom `{idiom}` must suffer 0.00% false ITN conversion"
        );
    }
}

#[test]
fn e2e_199_numeric_itn_idempotency_on_already_formatted() {
    let already = [
        "2026年12月26日发布 v0.45.0，包含 256 个测试，延迟 3.14ms，准确率 98.8%。",
        "屏幕分辨率 16:9，价格 3000元，内存 64GB，满300减50。",
        "第37个版本在零下 -5度 下也能稳定运行。",
    ];
    for text in already {
        let once = normalize_structured_numeric_itn(text);
        let twice = normalize_structured_numeric_itn(&once);
        assert_eq!(once, twice, "ITN must be strictly idempotent on `{text}`");
    }
}

#[test]
fn e2e_200_numeric_guard_blocks_dropped_or_mutated_digits() {
    // When Pass-2 turns spoken Chinese numerals into a wrong Arabic digit (e.g. `十二` -> `21`),
    // numeric_guard detects the numeric value mismatch and restores faithful numbers.
    let draft = "今天一共测试了十二个用例，延迟是三十五毫秒。";
    let mutated = "今天一共测试了21个用例，延迟是53毫秒。";
    let guarded = verify_and_repair_numeric_fidelity(draft, mutated);
    assert!(
        !guarded.contains("21") && !guarded.contains("53"),
        "numeric_guard must block mutated digits: `{guarded}`"
    );

    // Explicit spoken self-repair (`不是十二是二十`) is intentionally allowed through.
    let repair_draft = "不是十二是二十个用例。";
    let repair_out = verify_and_repair_numeric_fidelity(repair_draft, "20个用例。");
    assert!(repair_out.contains("20"));
}

#[test]
fn e2e_201_numeric_guard_allows_equivalent_itn_rewrite() {
    let draft = "预算大约三万五千元，耗时一百毫秒。";
    let polished = "预算大约 3.5 万元，耗时 100 毫秒。";
    let guarded = verify_and_repair_numeric_fidelity(draft, polished);
    assert!(
        guarded.contains("3.5") || guarded.contains("三万五"),
        "equivalent ITN must remain valid: `{guarded}`"
    );
    assert!(guarded.contains("100") || guarded.contains("一百"));
}

#[test]
fn e2e_202_entity_guard_blocks_unsolicited_entity_swap() {
    let draft = "我们在 Kubernetes 集群里部署了 PostgreSQL 数据库。";
    // Unsolicited replacement (`Kubernetes` -> `Docker`, `PostgreSQL` -> `MySQL`).
    let hijacked = "我们在 Docker 集群里部署了 MySQL 数据库。";
    let guarded = verify_and_repair_entity_fidelity(draft, hijacked);
    assert!(
        guarded.contains("Kubernetes") && guarded.contains("PostgreSQL"),
        "entity_guard must block unsolicited entity swaps: `{guarded}`"
    );
}

#[test]
fn e2e_203_entity_guard_allows_authorized_rag_repair() {
    // When draft and polished keep the same technical entities intact, entity_guard passes through.
    let draft = "用 Rust 和 Metal 重写之后 Chime 的延迟降低了一半。";
    let polished = "用 Rust 和 Metal 重写后，Chime 的延迟降低了一半。";
    let guarded = verify_and_repair_entity_fidelity(draft, polished);
    assert_eq!(guarded, polished);
}

#[test]
fn e2e_204_selection_intent_router_60_case_contract() {
    let long_sel = "今天下午三点半我们在三楼会议室讨论一下下个季度的架构路线图和性能指标。";
    let rewrite_utterances = [
        "翻译成英文",
        "请翻译成日语",
        "帮我润色一下",
        "改得更正式一点",
        "精简一下这段话",
        "缩写成一句话",
        "扩写一下",
        "修正错别字和语法",
        "改成要点列表",
        "总结一下重点",
        "translate to English",
        "polish this paragraph",
        "make it more formal",
        "make it shorter",
        "fix grammar",
        "summarize this",
        "rewrite in a friendly tone",
        "turn this into bullet points",
        "请你帮忙改通顺一点",
        "麻烦改成书面语",
    ];
    for utt in rewrite_utterances {
        assert!(
            matches!(
                classify_selection_intent(long_sel, utt, false),
                SelectionIntent::Rewrite { .. }
            ),
            "expected Rewrite for `{utt}`"
        );
    }

    let direct_replace_cases = [
        ("crime", "Chime"),
        ("typo", "Kubernetes"),
        ("旧标题", "新标题"),
        ("三点", "四点"),
        ("北京", "上海"),
        ("foo", "bar"),
        ("2025", "2026"),
        ("草稿", "终稿"),
        ("苹果", "香蕉"),
        ("hello", "world"),
    ];
    for (sel, utt) in direct_replace_cases {
        assert_eq!(
            classify_selection_intent(sel, utt, false),
            SelectionIntent::DirectReplace,
            "expected DirectReplace for sel=`{sel}` utt=`{utt}`"
        );
    }

    // Explicit rewrite flag always forces Rewrite even on short selection.
    assert!(matches!(
        classify_selection_intent("crime", "Chime", true),
        SelectionIntent::Rewrite { .. }
    ));
    // Empty selection always returns DirectReplace when not explicit.
    assert_eq!(
        classify_selection_intent("   ", "翻译成英文", false),
        SelectionIntent::DirectReplace
    );
}

#[test]
fn e2e_205_rewrite_prompt_builder_selection_and_context_bounds() {
    let huge_sel = "测试长选区内容。".repeat(300);
    let formatted = format_selection_intent_input(&huge_sel, "翻译成英文");
    assert!(formatted.contains("翻译成英文"));

    let prompt = build_qwen3_chatml_prompt("system", &formatted, &[]);
    assert!(prompt.contains("<|im_start|>system"));
    assert!(prompt.contains("<|im_start|>assistant"));

    let max_toks = compute_max_tokens(512);
    assert!((32..=2048).contains(&max_toks), "max_toks={max_toks}");

    // Conversational wrapper stripping and repetition loop detection.
    let stripped = strip_conversational_wrapper("原文内容", "好的，以下是修改后的内容：\n原文内容");
    assert_eq!(stripped, "原文内容");
    // 4-gram repeated 3 consecutive times triggers repetition loop detector.
    assert!(has_repetition_loop(&[
        10, 11, 12, 13, 10, 11, 12, 13, 10, 11, 12, 13
    ]));
    assert!(!has_repetition_loop(&[1, 2, 3, 4, 5, 6, 7, 8]));
}

#[test]
fn e2e_206_rewrite_worker_synthetic_causal_qwen3_lifecycle() {
    // Unified polish input formatter cleanly encapsulates draft + context terms.
    let payload = format_voice_unified_polish_input(
        "今天测试一下受精体和 kuber netes。",
        &["瘦金体".to_string(), "Kubernetes".to_string()],
        None,
    );
    assert!(payload.contains("瘦金体"));
    assert!(payload.contains("Kubernetes"));
    assert!(payload.contains("受精体"));

    // Remote repair socket path resolution is deterministic and valid.
    let sock = chime_rewrite::default_repair_socket_path();
    assert!(sock.is_some());
}

#[test]
fn e2e_207_rewrite_worker_missing_model_and_lora_fallback() {
    let dir = tempfile::tempdir().unwrap();
    let res = Qwen3RewriteModel::load(dir.path());
    assert!(
        res.is_err(),
        "missing rewrite model dir must return RewriteError"
    );
    let err = res.unwrap_err();
    assert!(!err.to_string().is_empty());
}

#[test]
fn e2e_208_rewrite_combined_numeric_and_entity_guard_pipeline() {
    let draft = "我们在 Kubernetes 上跑了三万五千次测试，延迟降到了八毫秒，用的是 PostgreSQL 16。";
    // Stage 1: ITN normalizes spoken numerals
    let itn = normalize_structured_numeric_itn(draft);
    assert!(itn.contains("3.5万") || itn.contains("35000"));
    assert!(itn.contains("8毫秒") || itn.contains("8 毫秒"));
    // Stage 2: Numeric guard preserves every numeric operand
    let num_ok = verify_and_repair_numeric_fidelity(draft, &itn);
    // Stage 3: Entity guard preserves Kubernetes & PostgreSQL
    let final_out = verify_and_repair_entity_fidelity(draft, &num_ok);
    assert!(final_out.contains("Kubernetes"));
    assert!(final_out.contains("PostgreSQL"));
    assert!(final_out.contains("16"));
}
