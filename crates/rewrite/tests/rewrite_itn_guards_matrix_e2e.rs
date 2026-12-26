//! Batch 3D Part 1 — D13 Rewrite ITN/Guards/Intent/Worker Combinatorial Matrix E2E Suite
//! (`clade:VP-55`, `E2E-1793`..`E2E-1856`, 64 orthogonal tests across 4 axes:
//! - Axis E (`e2e_1793`..`e2e_1808`): Combinatorial / Pairwise Feature-Flag & Mode Interaction
//!   Matrix
//! - Axis F (`e2e_1809`..`e2e_1824`): Full Multi-Stage Lifecycle, Persistence & Recovery Closure
//! - Axis G (`e2e_1825`..`e2e_1840`): Differential, Algebraic & Metamorphic Oracle Verification
//! - Axis H (`e2e_1841`..`e2e_1856`): Fault Injection, Hostile Inputs & Concurrency Torture).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::assert_is_empty
)]

use std::{
    io::{BufRead, BufReader, Write},
    os::unix::net::{UnixListener, UnixStream},
    thread,
    time::{Duration, Instant},
};

use chime_rewrite::{
    DEFAULT_IDLE_EXIT_SECS, EosTokenIds, FollowUpTurn, InboundRewriteCommand, OutboundRewriteEvent,
    Qwen3Config, Qwen3RewriteModel, REWRITE_SYSTEM_PROMPT, RewriteError, RewriteQuantConfig,
    SELECTION_INTENT_INSTRUCTION, SamplingConfig, SelectionIntent, VOICE_SELF_REPAIR_INSTRUCTION,
    VOICE_UNIFIED_POLISH_INSTRUCTION, VOICE_UNIFIED_POLISH_V13_INSTRUCTION,
    VOICE_UNIFIED_POLISH_V15_INSTRUCTION, VOICE_UNIFIED_POLISH_V16_INSTRUCTION,
    VoiceRepairRpcRequest, VoiceRepairRpcResponse, build_qwen3_chatml_prompt,
    classify_selection_intent, compute_max_tokens, contains_candidate_spoken_chinese_number,
    default_repair_socket_path, format_selection_intent_input, format_voice_self_repair_input,
    format_voice_unified_polish_input, format_voice_unified_polish_input_with_history,
    has_repetition_loop, is_zh_numeral_char, normalize_structured_numeric_itn,
    strip_conversational_wrapper, verified_numeric_compression_slack,
    verify_and_repair_entity_fidelity, verify_and_repair_numeric_fidelity,
};

// ============================================================================
// Axis E: Combinatorial / Pairwise Feature-Flag & Mode Interaction Matrix
// (E2E-1793..E2E-1808)
// ============================================================================

#[test]
fn e2e_1793_itn_chained_arithmetic_mixed_scripts_and_negative_rhs() {
    let cases = [
        ("三乘四乘五", "3×4×5"),
        ("分辨率一千九百二十乘一千零八十", "分辨率1920×1080"),
        ("三点五乘两点二", "3.5×2.2"),
        ("8乘十四", "8×14"),
        ("八乘14", "8×14"),
        ("三减五等于负二", "3-5=-2"),
        ("一百除以四等于二十五", "100÷4=25"),
        ("八乘十四等于一百一十二", "8×14=112"),
        ("七加上九等于十六", "7+9=16"),
        ("二十减去六等于十四", "20-6=14"),
    ];
    for (input, expected) in cases {
        assert_eq!(
            normalize_structured_numeric_itn(input),
            expected,
            "failed on `{input}`"
        );
    }
    // Classifier guard after +/- for small single-char Zh numerals (`加一个`, `减两天`) must not
    // become arithmetic notation.
    assert_eq!(normalize_structured_numeric_itn("三加一个"), "三加一个");
    assert_eq!(normalize_structured_numeric_itn("五减两天"), "五减两天");
}

#[test]
fn e2e_1794_itn_ratios_chained_vs_comparative_guards() {
    let positive = [
        ("十六比九的屏幕", "16:9的屏幕"),
        ("四比三画幅", "4:3画幅"),
        ("一比一百的模型", "1:100的模型"),
        ("一比一复刻", "1:1复刻"),
        ("二比三比五配比", "2:3:5配比"),
        ("比分是二比零", "比分是2:0"),
    ];
    for (input, expected) in positive {
        assert_eq!(normalize_structured_numeric_itn(input), expected);
    }
    // Comparative prose (`五比三大`, `三比两个多`, `十比五高`, etc.) must stay untouched.
    for comparative in [
        "五比三大",
        "三比两个多",
        "十比五高",
        "八比四快",
        "五比三岁",
        "九比七重",
        "六比二早",
    ] {
        assert_eq!(
            normalize_structured_numeric_itn(comparative),
            comparative,
            "comparative `{comparative}` must not become ratio"
        );
    }
}

#[test]
fn e2e_1795_itn_percentages_permille_and_signed_tolerance_matrix() {
    let positive = [
        ("准确率百分之九十八点八", "准确率98.8%"),
        ("增长百分之零点五", "增长0.5%"),
        ("千分之五的误差", "5‰的误差"),
        ("千分之三点二", "3.2‰"),
        ("误差正负零点五", "误差±0.5"),
        ("零下十二点五摄氏度", "-12.5摄氏度"),
        ("停车场在负二层", "停车场在-2层"),
        ("结果是负三点五", "结果是-3.5"),
        ("负十度", "-10度"),
    ];
    for (input, expected) in positive {
        assert_eq!(normalize_structured_numeric_itn(input), expected);
    }
    // Prose containing `负` / `正负` must not be corrupted into `-` / `±`.
    for prose in [
        "正负两极分化",
        "胜负一念之间",
        "不负一心",
        "肩负一任",
        "正负两面看待",
    ] {
        assert_eq!(normalize_structured_numeric_itn(prose), prose);
    }
}

#[test]
fn e2e_1796_itn_dotted_versions_decimals_vs_clock_times_matrix() {
    let positive = [
        ("零点一九点一版本", "0.19.1版本"),
        ("v一点二", "v1.2"),
        ("V二点零点三", "V2.0.3"),
        ("Qwen3 ASR零点六B模型", "Qwen3 ASR0.6B模型"),
        ("速度提升了两点五倍", "速度提升了2.5倍"),
        ("只需零点三秒", "只需0.3秒"),
        ("占用约一点八GB", "占用约1.8GB"),
        ("圆周率三点一四一五九", "圆周率3.14159"),
    ];
    for (input, expected) in positive {
        assert_eq!(normalize_structured_numeric_itn(input), expected);
    }
    // Clock times and casual `一点` prose must be preserved in Hanzi.
    for clock in [
        "今天下午三点半",
        "明天早上八点十五出发",
        "现在两点钟",
        "零点十五分到了",
        "他有一点累",
    ] {
        assert_eq!(normalize_structured_numeric_itn(clock), clock);
    }
}

#[test]
fn e2e_1797_itn_dates_lunar_exclusion_and_ordinal_matrix() {
    assert_eq!(normalize_structured_numeric_itn("三月八号"), "3月8号");
    assert_eq!(normalize_structured_numeric_itn("十月一日"), "10月1日");
    assert_eq!(
        normalize_structured_numeric_itn("十二月二十五日"),
        "12月25日"
    );
    assert_eq!(normalize_structured_numeric_itn("第三十七个"), "第37个");
    assert_eq!(normalize_structured_numeric_itn("第十二章"), "第12章");

    // Lunar dates without `日`/`号`, casual single-char numerals, and bare magnitudes stay Hanzi.
    for preserved in [
        "八月十五中秋节",
        "正月十五元宵节",
        "腊月二十三小年",
        "腊月三十除夕",
        "下午三点",
        "二号会议室",
        "第八个",
        "一个人",
        "百年老店",
        "千万别忘了",
        "万人空巷",
    ] {
        assert_eq!(normalize_structured_numeric_itn(preserved), preserved);
    }
}

#[test]
fn e2e_1798_itn_ascii_tech_units_si_units_and_letter_prefixes() {
    assert_eq!(
        normalize_structured_numeric_itn(
            "M5 Pro六十四GB释放实力，三bit五十一K四bit完整一百五十一K词表。"
        ),
        "M5 Pro 64GB释放实力，3-bit 51K 4-bit完整151K词表。"
    );
    assert_eq!(
        normalize_structured_numeric_itn(
            "长八厘米宽三毫米，厚十微米，工艺二十纳米，频率五十千赫兹，重六公斤，延迟三毫秒。"
        ),
        "长8厘米宽3毫米，厚10微米，工艺20纳米，频率50千赫兹，重6公斤，延迟3毫秒。"
    );
    assert_eq!(
        normalize_structured_numeric_itn("P零、P一都可以做，M五 Pro和H一百以及G四也行。"),
        "P0、P1都可以做，M5 Pro和H100以及G4也行。"
    );
    // Blocked everyday collocations after uppercase ASCII letters must never convert.
    assert_eq!(
        normalize_structured_numeric_itn("A一下B一个不动，AI一般，UI一个，GPU一直跑。"),
        "A一下B一个不动，AI一般，UI一个，GPU一直跑。"
    );
}

#[test]
fn e2e_1799_itn_brands_discounts_approximations_and_fixed_holidays() {
    assert_eq!(
        normalize_structured_numeric_itn("满三百减五十"),
        "满300减50"
    );
    assert_eq!(normalize_structured_numeric_itn("满减三百"), "满减300");
    // OnePlus phone brand must NOT turn into `1+13`.
    assert_eq!(
        normalize_structured_numeric_itn("一加十三手机"),
        "一加13手机"
    );
    assert_eq!(normalize_structured_numeric_itn("一加12手机"), "一加12手机");

    // E1 approximations & E4 closed multi-digit idiom/holiday lexicon stay untouched.
    for preserved in [
        "两三百人",
        "一二十个",
        "几十万",
        "二十几个方案",
        "百八十块",
        "两三公里",
        "三五厘米",
        "两三乘四",
        "三十六计",
        "七十二变",
        "三百六十行",
        "十八般武艺",
        "二十四节气",
        "十二生肖",
        "十一假期",
        "十一黄金周",
        "双十一",
        "八九不离十",
        "十有八九",
        "三六九等",
    ] {
        assert_eq!(
            normalize_structured_numeric_itn(preserved),
            preserved,
            "excluded phrase `{preserved}` was altered"
        );
    }
}

#[test]
fn e2e_1800_itn_scale_preserving_wan_yi_and_digit_strings() {
    let cases = [
        ("两万", "2万"),
        ("三万五", "3.5万"),
        ("两百零五万", "205万"),
        ("一万零三十五块", "10035块"),
        ("一千元", "1000元"),
        ("两千元", "2000元"),
        ("四零二房间", "402房间"),
        ("接口报了四零四错误", "接口报了404错误"),
        ("端口八零八零", "端口8080"),
        ("从二零二六年开始", "从2026年开始"),
        ("手机号一三八零零一三八零零零", "手机号13800138000"),
        ("热线幺零零八六", "热线10086"),
    ];
    for (input, expected) in cases {
        assert_eq!(normalize_structured_numeric_itn(input), expected);
    }
}

#[test]
fn e2e_1801_exclusion_gate_single_char_units_ranges_and_prose_exclusions() {
    let must_trigger = [
        "五米长",
        "三秒后",
        "八度电",
        "六克盐",
        "五分钟",
        "两小时",
        "五块钱",
        "十美元",
        "三欧元",
        "五港币",
        "三到五天",
        "二至四次",
        "四K屏",
        "八厘米",
        "千分之五",
        "负五度",
        "正负三",
    ];
    for s in must_trigger {
        assert!(
            contains_candidate_spoken_chinese_number(s),
            "expected gate=true for `{s}`"
        );
    }
    let must_skip = [
        "秒杀活动",
        "克服困难",
        "克隆仓库",
        "一度认为可行",
        "十分重要",
        "信心十足",
        "千万别忘了",
        "万一出错了",
        "从第一性原理出发",
        "两三个人",
        "成千上万",
        "千山万水",
        "乘风破浪",
        "千乘之国",
    ];
    for s in must_skip {
        assert!(
            !contains_candidate_spoken_chinese_number(s),
            "expected gate=false for `{s}`"
        );
    }
}

#[test]
fn e2e_1802_numeric_guard_carry_drop_phone_ascending_yi_and_mixed_script() {
    // Carry errors repaired deterministically.
    assert_eq!(
        verify_and_repair_numeric_fidelity("一共花了一万零三十五块。", "一共花了1035块。"),
        "一共花了10035块。"
    );
    assert_eq!(
        verify_and_repair_numeric_fidelity("今年营收达到两百零五万。", "今年营收达到250万。"),
        "今年营收达到205万。"
    );
    // Dropped digits in phone/room code restored.
    assert_eq!(
        verify_and_repair_numeric_fidelity(
            "手机号是一三八零零一三八零零零。",
            "手机号是1380013800。"
        ),
        "手机号是13800138000。"
    );
    assert_eq!(
        verify_and_repair_numeric_fidelity("在四零二会议室。", "在42会议室。"),
        "在402会议室。"
    );
    // Ascending `万` before `亿` parses hierarchically (`1_200_000_000_000`).
    assert_eq!(
        verify_and_repair_numeric_fidelity("预算为一万二千亿元。", "预算为1200000000000元。"),
        "预算为1200000000000元。"
    );
    // Mixed-script boundary (`一百零5元 -> 105元`) must never corrupt to `1005元`.
    assert_eq!(
        verify_and_repair_numeric_fidelity("金额是一百零5元。", "金额是105元。"),
        "金额是105元。"
    );
    // Operand conservation law on hallucinated math/ratio spans.
    assert_eq!(
        verify_and_repair_numeric_fidelity("八乘十四三加五等于八。", "8×14+3=8"),
        "8×14，3+5=8。"
    );
    assert_eq!(
        verify_and_repair_numeric_fidelity("八乘十四等于一百一十二。", "8×14=110。"),
        "8×14=112。"
    );
    assert_eq!(
        verify_and_repair_numeric_fidelity("屏幕是十六比九。", "屏幕是16:8。"),
        "屏幕是16:9。"
    );
}

#[test]
fn e2e_1803_entity_guard_all_four_rules_and_phonetic_repairs() {
    // Rule 1: spaced single-letter acronym truncation.
    assert_eq!(
        verify_and_repair_entity_fidelity(
            "从I P A里面把音标提取出来。",
            "从IP里面把音标提取出来。"
        ),
        "从IPA里面把音标提取出来。"
    );
    assert_eq!(
        verify_and_repair_entity_fidelity("调用A P I接口。", "调用AP接口。"),
        "调用API接口。"
    );
    // Rule 2: anti-over-translation of lowercase English words.
    assert_eq!(
        verify_and_repair_entity_fidelity(
            "在A100上run了四零二号任务。",
            "在A100上运行了402号任务。"
        ),
        "在A100上run了402号任务。"
    );
    assert_eq!(
        verify_and_repair_entity_fidelity("先check一下配置。", "先检查一下配置。"),
        "先check一下配置。"
    );
    // Rule 3: anti-casing-downgrade.
    assert_eq!(
        verify_and_repair_entity_fidelity(
            "帮我看一下Mailflow和PyTorch的状态。",
            "帮我看一下mailflow和pytorch的状态。"
        ),
        "帮我看一下Mailflow和PyTorch的状态。"
    );
    // Rule 4a/b/c/d: distractor hijacks blocked.
    for (draft, hijacked, expected) in [
        (
            "后端LLM还是使用Hiku五点五。",
            "后端LLM还是使用H100五点五。",
            "后端LLM还是使用Hiku五点五。",
        ),
        (
            "这是评估的第二十四个social应用。",
            "这是评估的第24个SaaS应用。",
            "这是评估的第24个social应用。",
        ),
        (
            "试了一下AS Music的生成效果。",
            "试了一下ASMR的生成效果。",
            "试了一下AS Music的生成效果。",
        ),
        (
            "先把Rapel拉到本地跑测试。",
            "先把Cargo拉到本地跑测试。",
            "先把Rapel拉到本地跑测试。",
        ),
        (
            "把核心库发布到Crete上面。",
            "把核心库发布到Cargo上面。",
            "把核心库发布到Crete上面。",
        ),
        (
            "依赖JMLI的识别能力。",
            "依赖YAML的识别能力。",
            "依赖JMLI的识别能力。",
        ),
    ] {
        assert_eq!(verify_and_repair_entity_fidelity(draft, hijacked), expected);
    }
    // Legitimate phonetic repairs and close 3-letter uppercase acronyms are permitted.
    for (draft, repaired) in [
        ("基于PITOTCH来训练。", "基于PyTorch来训练。"),
        ("直接用Hiku就够了。", "直接用Haiku就够了。"),
        ("听了一下AS Music的伴奏。", "听了一下AceMusic的伴奏。"),
        ("检查gitup pages状态。", "检查GitHub pages状态。"),
        ("替换网站的fifth icon。", "替换网站的favicon。"),
        ("参考这份IFC规范。", "参考这份RFC规范。"),
        ("这台机器是H一百的显卡。", "这台机器是H100的显卡。"),
    ] {
        assert_eq!(verify_and_repair_entity_fidelity(draft, repaired), repaired);
    }
}

#[test]
fn e2e_1804_intent_all_five_zh_imperative_buckets_and_polite_prefixes() {
    let sel = "这是一段用于验证五个中文改写指令桶的测试文本。";
    // Bucket 1 (`把` + pronoun + verb), Bucket 2 (direct verb / exact standalone), Bucket 3
    // (helper `帮我/给我/帮忙`), Bucket 4 (`用` + style/lang/format), Bucket 5 (standalone/fix),
    // all tested with stacked polite prefixes.
    let commands = [
        // Bucket 1
        "请你把这段话优化一下",
        "麻烦你把选中内容压缩成一句话",
        "能不能把原文拆分一下",
        "可以把上面合并起来",
        "直接把它校对一遍",
        // Bucket 2
        "能否译成英文",
        "先转成繁体中文",
        "写得更地道",
        "说得更委婉",
        "翻译",
        "校对",
        "纠错",
        // Bucket 3
        "请你帮我把这段整理一下",
        "给我优化一下措辞",
        "麻烦帮忙纠错",
        // Bucket 4
        "用英语重新表达",
        "用日语说",
        "用Markdown格式化",
        "用JSON输出",
        "用分点列出",
        "用更学术的风格",
        // Bucket 5
        "精简成三句话",
        "提炼为要点",
        "优化一下",
        "校对一下",
        "修一下标点",
        "修改排版",
        "改正错字",
        "纠正语病",
    ];
    for cmd in commands {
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
fn e2e_1805_intent_en_imperative_matrix_and_false_positive_counterexamples() {
    let sel = "Draft text describing offline Apple Silicon voice rewriting.";
    let positives = [
        "please translate to French",
        "can you please summarize",
        "could you please condense this",
        "would you paraphrase this",
        "help me proofread",
        "summarise",
        "make these clearer",
        "make the text shorter",
        "make this sentence punchier",
        "make this paragraph formal",
        "fix the punctuation",
        "fix formatting",
        "fix all mistakes",
        "fix this",
        "fix it",
        "convert these to bullet points",
        "convert into YAML",
        "turn these into a table",
        "format this",
        "format as JSON",
        "format to markdown",
    ];
    for cmd in positives {
        assert!(
            matches!(
                classify_selection_intent(sel, cmd, false),
                SelectionIntent::Rewrite { .. }
            ),
            "expected Rewrite for `{cmd}`"
        );
    }
    let counterexamples = [
        "把门关上",
        "把咖啡放桌子上",
        "帮我拿一下快递",
        "用手机拍的照片",
        "用心做好每一件事",
        "修理厂在前面",
        "请大家明天准时参会",
        "Please bring your laptop tomorrow",
        "Can you send the invoice by Friday",
        "translated",
        "polished wood",
        "shortened url",
        "expanded view",
        "prefix",
        "maker",
        "return",
        "summer",
    ];
    for utt in counterexamples {
        assert_eq!(
            classify_selection_intent(sel, utt, false),
            SelectionIntent::DirectReplace,
            "expected DirectReplace counterexample for `{utt}`"
        );
    }
}

#[test]
fn e2e_1806_prompt_constants_and_unified_polish_v16_contract() {
    assert!(REWRITE_SYSTEM_PROMPT.contains("Output ONLY the rewritten text"));
    assert!(VOICE_SELF_REPAIR_INSTRUCTION.contains("KEEP"));
    assert!(VOICE_SELF_REPAIR_INSTRUCTION.contains("EDIT:"));
    assert!(VOICE_SELF_REPAIR_INSTRUCTION.contains("REPLACE:"));
    assert!(VOICE_SELF_REPAIR_INSTRUCTION.contains("CANCEL"));

    assert!(SELECTION_INTENT_INSTRUCTION.contains("COMMAND"));
    assert!(SELECTION_INTENT_INSTRUCTION.contains("INSERT"));

    assert!(VOICE_UNIFIED_POLISH_INSTRUCTION.contains("POLISH:"));
    assert!(VOICE_UNIFIED_POLISH_V13_INSTRUCTION.contains("[HISTORY]"));
    assert!(VOICE_UNIFIED_POLISH_V15_INSTRUCTION.contains("homophone"));
    assert!(VOICE_UNIFIED_POLISH_V16_INSTRUCTION.contains("第三十七个->第37个"));
    assert!(VOICE_UNIFIED_POLISH_V16_INSTRUCTION.contains("第一性原理"));
    assert!(VOICE_UNIFIED_POLISH_V16_INSTRUCTION.contains("两三个"));

    // Verify ctx_terms caps at 10 non-empty entries and trims whitespace.
    let terms: Vec<String> = (0..15)
        .map(|i| {
            if i % 4 == 0 {
                "   ".to_string()
            } else {
                format!(" Term{i} ")
            }
        })
        .collect();
    let payload = format_voice_unified_polish_input_with_history(
        "  原始草稿  ",
        &terms,
        Some(" 上一句。 "),
        Some(" 历史上下文。 "),
    );
    let ctx_line = payload
        .lines()
        .find(|l| l.starts_with("[CTX] "))
        .expect("missing [CTX] line");
    let listed: Vec<&str> = ctx_line.trim_start_matches("[CTX] ").split(", ").collect();
    assert_eq!(listed.len(), 10, "ctx_terms must cap at 10: `{ctx_line}`");
    assert!(payload.ends_with("[RAW] 原始草稿"));
}

#[test]
fn e2e_1807_wrapper_stripping_think_blocks_double_preambles_and_quotes() {
    // `<think>` block + two-layer Zh/En preamble + unrequested outer quotes.
    let raw = "<think>\ninternal thought\n</think>\n好的，以下是改写后的内容：\nSure, here is the \
               revised version:\n「最终结果。」";
    assert_eq!(strip_conversational_wrapper("原始文本", raw), "最终结果。");

    // All 5 quote pairs stripped when original was not quoted.
    for wrapped in [
        "\"Hello!\"",
        "'Hello!'",
        "“你好！”",
        "「你好！」",
        "『你好！』",
    ] {
        let out = strip_conversational_wrapper("plain", wrapped);
        assert!(
            out == "Hello!" || out == "你好！",
            "failed quote strip for `{wrapped}` -> `{out}`"
        );
    }

    // Preserves quotes when original already had them or when inner text contains multiple quotes.
    assert_eq!(
        strip_conversational_wrapper("\"orig\"", "\"rewritten\""),
        "\"rewritten\""
    );
    assert_eq!(
        strip_conversational_wrapper("a and b", "\"a\" and \"b\""),
        "\"a\" and \"b\""
    );

    // Preserves legitimate colons that are not conversational wrappers.
    let zh_colon = "时间：下午三点\n地点：二号会议室";
    assert_eq!(
        strip_conversational_wrapper("下午三点二号会议室", zh_colon),
        zh_colon
    );
    let en_colon = "Note: update `Cargo.toml` before tagging.";
    assert_eq!(
        strip_conversational_wrapper("update Cargo.toml", en_colon),
        en_colon
    );
}

#[test]
fn e2e_1808_worker_ndjson_protocol_all_variants_and_rpc_serde_matrix() {
    assert_eq!(DEFAULT_IDLE_EXIT_SECS, 150);

    let cmds = vec![
        InboundRewriteCommand::Load {
            model_dir: "/opt/models/qwen3".into(),
        },
        InboundRewriteCommand::Rewrite {
            request_id: 101,
            selected_text: "原始正文".into(),
            instruction: "润色一下".into(),
            follow_up_history: vec![FollowUpTurn {
                instruction: "更简洁".into(),
                response: "精简正文".into(),
            }],
        },
        InboundRewriteCommand::Cancel { request_id: 101 },
        InboundRewriteCommand::SetIdleTimeout {
            idle_timeout_secs: 0,
        },
        InboundRewriteCommand::Shutdown,
    ];
    for cmd in cmds {
        let s = serde_json::to_string(&cmd).unwrap();
        assert!(!s.contains('\n'), "NDJSON line must be single-line");
        let parsed: InboundRewriteCommand = serde_json::from_str(&s).unwrap();
        assert_eq!(parsed, cmd);
    }

    let events = vec![
        OutboundRewriteEvent::Ready {
            model_dir: "/opt/models/qwen3".into(),
        },
        OutboundRewriteEvent::Delta {
            request_id: 101,
            text: "精简".into(),
            tokens_generated: 2,
        },
        OutboundRewriteEvent::Done {
            request_id: 101,
            final_text: "精简正文".into(),
            tokens_generated: 4,
            ttft_ms: 12,
            total_ms: 38,
        },
        OutboundRewriteEvent::Cancelled { request_id: 101 },
        OutboundRewriteEvent::Error {
            request_id: 0,
            message: "model not loaded".into(),
        },
    ];
    for ev in events {
        let s = serde_json::to_string(&ev).unwrap();
        let parsed: OutboundRewriteEvent = serde_json::from_str(&s).unwrap();
        assert_eq!(parsed, ev);
    }

    // Minimal RPC request with defaults vs full RPC request.
    let min_req: VoiceRepairRpcRequest = serde_json::from_str(r#"{"draft":"你好"}"#).unwrap();
    assert!(!min_req.unified_polish);
    assert!(!min_req.is_prepolish);
    assert!(min_req.rag_hits.is_empty());

    let full_req = VoiceRepairRpcRequest {
        draft: "测试".into(),
        prev_commit: Some("前句".into()),
        selected_text: Some("选区".into()),
        rag_hits: vec!["Chime".into()],
        unified_polish: true,
        history: Some("历史".into()),
        is_prepolish: true,
        nightly_review_prompt: Some("review".into()),
    };
    let req_roundtrip: VoiceRepairRpcRequest =
        serde_json::from_str(&serde_json::to_string(&full_req).unwrap()).unwrap();
    assert_eq!(req_roundtrip, full_req);

    let resp = VoiceRepairRpcResponse {
        supported: true,
        repaired: Some("测试结果".into()),
        replace_prev: true,
        cancel: false,
        is_command: Some(true),
        ttft_ms: 15,
        total_ms: 28,
    };
    let resp_roundtrip: VoiceRepairRpcResponse =
        serde_json::from_str(&serde_json::to_string(&resp).unwrap()).unwrap();
    assert_eq!(resp_roundtrip, resp);

    // RewriteError formatting coverage.
    for err in [
        RewriteError::InvalidPack("missing".into()),
        RewriteError::Parse("bad json".into()),
        RewriteError::Mlx("kernel".into()),
        RewriteError::Protocol("eof".into()),
        RewriteError::Cancelled,
    ] {
        assert!(!err.to_string().is_empty());
    }
}

// ============================================================================
// Axis F: Full Multi-Stage Lifecycle, Persistence & Recovery Closure
// (E2E-1809..E2E-1824)
// ============================================================================

#[test]
fn e2e_1809_five_stage_pipeline_keep_path_clean_bilingual_sentence() {
    let raw = "我们在 macOS 上使用 Rust 2024 和 Metal 3.1 完成了 Chime 的重构。";
    let s1_itn = normalize_structured_numeric_itn(raw);
    let s2_pass2_keep = s1_itn.clone();
    let s3_unwrapped = strip_conversational_wrapper(raw, &s2_pass2_keep);
    let s4_num_guard = verify_and_repair_numeric_fidelity(raw, &s3_unwrapped);
    let s5_ent_guard = verify_and_repair_entity_fidelity(raw, &s4_num_guard);
    assert_eq!(s5_ent_guard, raw);
}

#[test]
fn e2e_1810_five_stage_pipeline_polish_path_repairs_hallucinated_number_and_entity() {
    let raw = "呃，后端还是用Hiku模型，一共花了一万零三十五块。";
    let _itn = normalize_structured_numeric_itn(raw);
    // Simulate a buggy Pass-2 model emitting wrapper + numeric carry error (`1035`) + entity
    // hijack (`H100`) while legitimately stripping filler `呃，`.
    let buggy_pass2 =
        "<think>ok</think>\n好的，以下是润色后的内容：\n后端还是用H100模型，一共花了1035块。";
    let unwrapped = strip_conversational_wrapper(raw, buggy_pass2);
    let num_repaired = verify_and_repair_numeric_fidelity(raw, &unwrapped);
    let final_out = verify_and_repair_entity_fidelity(raw, &num_repaired);
    assert_eq!(final_out, "后端还是用Hiku模型，一共花了10035块。");
}

#[test]
fn e2e_1811_five_stage_pipeline_replace_path_self_correction_overrides_guards() {
    let raw = "明天会议不是三点，改成四点，用Rust不是Go。";
    let pass2_repaired = "明天会议4点，用Rust。";
    let unwrapped = strip_conversational_wrapper(raw, pass2_repaired);
    let num_checked = verify_and_repair_numeric_fidelity(raw, &unwrapped);
    let ent_checked = verify_and_repair_entity_fidelity(raw, &num_checked);
    assert_eq!(ent_checked, "明天会议4点，用Rust。");
}

#[test]
fn e2e_1812_five_stage_pipeline_english_self_repair_cue_overrides_entity_guard() {
    // Explicit English self-repair cues let entity_guard step aside.
    for cue in ["actually", "sorry", "wait", "instead", "rather", "oops"] {
        let draft = format!("Use Docker, {cue} switch to Kubernetes.");
        let polished = "Use Kubernetes.";
        assert_eq!(
            verify_and_repair_entity_fidelity(&draft, polished),
            polished
        );
    }
    // Rhetorical Chinese questions `是不是` / `要不要` must NOT disable numeric or entity guards!
    let draft_q = "这个是不是用Hiku跑了一万零三十五次？";
    let bad_q = "这个是不是用H100跑了1035次？";
    let g1 = verify_and_repair_numeric_fidelity(draft_q, bad_q);
    let g2 = verify_and_repair_entity_fidelity(draft_q, &g1);
    assert!(g2.contains("Hiku") && g2.contains("10035"), "g2=`{g2}`");
}

#[test]
fn e2e_1813_multi_turn_chatml_refinement_lifecycle_four_turns() {
    let history = vec![
        FollowUpTurn {
            instruction: "翻译成英文".into(),
            response: "The offline voice engine runs on Apple Silicon.".into(),
        },
        FollowUpTurn {
            instruction: "更简洁一点".into(),
            response: "Offline voice engine for Apple Silicon.".into(),
        },
        FollowUpTurn {
            instruction: "改成项目符号".into(),
            response: "- Offline voice engine\n- Runs on Apple Silicon".into(),
        },
    ];
    let prompt =
        build_qwen3_chatml_prompt("离线语音引擎运行在苹果芯片上。", "加上英文标题", &history);

    assert!(prompt.starts_with("<|im_start|>system\n"));
    assert!(prompt.contains("Instruction: 翻译成英文\n\nText:\n离线语音引擎运行在苹果芯片上。"));
    // Subsequent follow-up user turns must NOT re-embed `Text:`.
    assert_eq!(prompt.matches("Text:\n").count(), 1);
    assert!(prompt.contains("<|im_start|>user\n更简洁一点<|im_end|>\n"));
    assert!(prompt.contains("<|im_start|>user\n改成项目符号<|im_end|>\n"));
    assert!(prompt.contains("<|im_start|>user\n加上英文标题<|im_end|>\n"));
    // 3 historical assistant turns + 1 trailing open assistant turn = 4 `<think>` scaffolds.
    assert_eq!(
        prompt
            .matches("<|im_start|>assistant\n<think>\n\n</think>\n")
            .count(),
        4
    );
    assert!(prompt.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n"));
}

#[test]
fn e2e_1814_chatml_empty_instruction_fallback_and_followup_turn_serde() {
    let prompt = build_qwen3_chatml_prompt("待清洗正文", "   ", &[]);
    assert!(prompt.contains("Rewrite the following text cleanly:\n\n待清洗正文"));

    let turns = vec![
        FollowUpTurn {
            instruction: "润色".into(),
            response: "第一版".into(),
        },
        FollowUpTurn {
            instruction: "缩写".into(),
            response: "第二版".into(),
        },
    ];
    let json = serde_json::to_string(&turns).unwrap();
    let decoded: Vec<FollowUpTurn> = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, turns);
}

#[test]
fn e2e_1815_selection_intent_clamping_lifecycle_at_360_char_boundary() {
    let exact_360: String = "汉".repeat(360);
    let formatted_360 = format_selection_intent_input(&exact_360, "总结");
    assert!(!formatted_360.contains(" ... "));
    assert!(formatted_360.contains(&exact_360));

    let over_360: String = format!(
        "{}{}{}",
        "甲".repeat(250),
        "🦀".repeat(50),
        "乙".repeat(120)
    );
    assert!(over_360.chars().count() > 360);
    let clamped = format_selection_intent_input(&over_360, "  翻译成英文  ");
    assert!(clamped.contains(" ... "));
    assert!(clamped.starts_with(&format!("[SELECTED] {}", "甲".repeat(240))));
    assert!(clamped.contains(&format!(" ... {}\n[SPOKEN] 翻译成英文", "乙".repeat(100))));
}

#[test]
fn e2e_1816_voice_unified_polish_kv_prefix_history_ordering_lifecycle() {
    let ctx = vec!["Metal".to_string(), "Chime".to_string()];
    let turn1 = format_voice_unified_polish_input_with_history(
        "第一句草稿",
        &ctx,
        None,
        Some("会话句一。"),
    );
    let turn2 = format_voice_unified_polish_input_with_history(
        "第二句草稿",
        &ctx,
        Some("第一句。"),
        Some("会话句一。\n会话句二。"),
    );
    let turn3 = format_voice_unified_polish_input_with_history(
        "第三句草稿",
        &ctx,
        Some("第二句。"),
        Some("会话句一。\n会话句二。\n会话句三。"),
    );

    // Append-only KV prefix invariant: `[HISTORY]` appears first and shares prefix across turns.
    assert!(turn1.starts_with("[HISTORY]\n会话句一。"));
    assert!(turn2.starts_with("[HISTORY]\n会话句一。\n会话句二。"));
    assert!(turn3.starts_with("[HISTORY]\n会话句一。\n会话句二。\n会话句三。"));

    let pos_hist = turn2.find("[HISTORY]").unwrap();
    let pos_ctx = turn2.find("[CTX]").unwrap();
    let pos_prev = turn2.find("[PREV]").unwrap();
    let pos_raw = turn2.find("[RAW]").unwrap();
    assert!(pos_hist < pos_ctx && pos_ctx < pos_prev && pos_prev < pos_raw);
}

#[test]
fn e2e_1817_voice_self_repair_with_and_without_prev_commit_lifecycle() {
    let turn1 = format_voice_self_repair_input("  打开设置界面  ", None);
    assert_eq!(turn1, "打开设置界面");

    let turn1_blank_prev = format_voice_self_repair_input("打开设置界面", Some("   \n\t  "));
    assert_eq!(turn1_blank_prev, "打开设置界面");

    let turn2 = format_voice_self_repair_input("  不对改成四点  ", Some("  明天三点开会。 "));
    assert_eq!(turn2, "[PREV] 明天三点开会。\n[CURR] 不对改成四点");
}

#[test]
fn e2e_1818_verified_numeric_compression_slack_pipeline_audit() {
    assert_eq!(
        verified_numeric_compression_slack("一共三千五百六十八条记录。", "一共3568条记录。"),
        3
    );
    // Dropping prose while keeping spoken numerals untouched grants strictly 0 slack!
    assert_eq!(
        verified_numeric_compression_slack(
            "验证码是七三九四八二，请保留后面所有的日志信息。",
            "验证码是七三九四八二。"
        ),
        0
    );
    // Multi-span verified numeric conversions accumulate exact compression slack:
    // `十二`(2)->`12`(2): 0, `二十五`(3)->`25`(2): 1, `三千五百六十八`(7)->`3568`(4): 3 => 4.
    let s_multi = verified_numeric_compression_slack(
        "二零二六年十二月二十五日一共三千五百六十八条。",
        "2026年12月25日一共3568条。",
    );
    assert_eq!(s_multi, 4, "expected exact slack 4, got {s_multi}");
}

#[test]
fn e2e_1819_itn_to_gate_lifecycle_post_itn_no_residual_spoken_numbers() {
    let sentences = [
        "八乘十四等于一百一十二。",
        "准确率达到百分之九十八点八。",
        "千分之五的误差。",
        "零下十二点五摄氏度。",
        "长八厘米宽三毫米，延迟三毫秒。",
        "房间号是四零二，端口八零八零。",
        "这是第三十七个问题，总共有二十五个方案。",
        "三月八号正式发布，预算大概三万五。",
    ];
    for s in sentences {
        assert!(
            contains_candidate_spoken_chinese_number(s),
            "pre-ITN gate should be true for `{s}`"
        );
        let after = normalize_structured_numeric_itn(s);
        assert!(
            !contains_candidate_spoken_chinese_number(&after),
            "post-ITN `{after}` still triggered gate!"
        );
    }
}

#[test]
fn e2e_1820_entity_guard_multi_error_single_utterance_closure() {
    let draft = "请用I P A工具check一下Mailflow在Rapel里的构建日志。";
    let corrupted = "请用IP工具检查一下mailflow在Cargo里的构建日志。";
    let repaired = verify_and_repair_entity_fidelity(draft, corrupted);
    assert!(
        repaired.contains("IPA"),
        "acronym not restored: `{repaired}`"
    );
    assert!(
        repaired.contains("check"),
        "over-translation not reverted: `{repaired}`"
    );
    assert!(
        repaired.contains("Mailflow"),
        "casing downgrade not reverted: `{repaired}`"
    );
    assert!(
        repaired.contains("Rapel"),
        "distractor hijack not reverted: `{repaired}`"
    );
}

#[test]
fn e2e_1821_numeric_guard_multi_span_partial_hallucination_repair() {
    let draft = "这是第三十七个工单，预算一万零三十五块，在四零二室评审。";
    // Span 1 (`37`) is exact; Span 2 (`1035`) lost a zero; Span 3 (`42`) dropped middle zero.
    let partial_bad = "这是第37个工单，预算1035块，在42室评审！";
    let repaired = verify_and_repair_numeric_fidelity(draft, partial_bad);
    assert_eq!(repaired, "这是第37个工单，预算10035块，在402室评审！");
}

#[test]
fn e2e_1822_worker_ndjson_script_parse_lifecycle_sequence() {
    let script = [
        r#"{"type":"load","model_dir":"/models/qwen3-1.7b"}"#,
        r#"{"type":"set_idle_timeout","idle_timeout_secs":180}"#,
        r#"{"type":"rewrite","request_id":1,"selected_text":"hello","instruction":"翻译成中文"}"#,
        r#"{"type":"cancel","request_id":1}"#,
        r#"{"type":"rewrite","request_id":2,"selected_text":"hello","instruction":"更正式","follow_up_history":[{"instruction":"翻译成中文","response":"你好"}]}"#,
        r#"{"type":"shutdown"}"#,
    ];
    let parsed_cmds: Vec<InboundRewriteCommand> = script
        .iter()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(parsed_cmds.len(), 6);
    assert!(matches!(parsed_cmds[0], InboundRewriteCommand::Load { .. }));
    assert!(matches!(
        parsed_cmds[1],
        InboundRewriteCommand::SetIdleTimeout {
            idle_timeout_secs: 180
        }
    ));
    assert!(matches!(
        parsed_cmds[3],
        InboundRewriteCommand::Cancel { request_id: 1 }
    ));
    assert!(matches!(parsed_cmds[5], InboundRewriteCommand::Shutdown));

    let event_stream = [
        r#"{"type":"ready","model_dir":"/models/qwen3-1.7b"}"#,
        r#"{"type":"delta","request_id":1,"text":"你","tokens_generated":1}"#,
        r#"{"type":"cancelled","request_id":1}"#,
        r#"{"type":"delta","request_id":2,"text":"您好","tokens_generated":1}"#,
        r#"{"type":"done","request_id":2,"final_text":"您好","tokens_generated":1,"ttft_ms":14,"total_ms":22}"#,
    ];
    let parsed_events: Vec<OutboundRewriteEvent> = event_stream
        .iter()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(parsed_events.len(), 5);
    assert!(matches!(
        parsed_events[4],
        OutboundRewriteEvent::Done {
            request_id: 2,
            tokens_generated: 1,
            ..
        }
    ));
}

#[test]
fn e2e_1823_worker_unix_socket_ndjson_rpc_peer_lifecycle() {
    let default_sock = default_repair_socket_path().expect("HOME must be set on macOS");
    assert!(default_sock.ends_with("Library/Application Support/Chime/rewrite-worker.sock"));

    // Spin up a local temp Unix socket peer speaking the exact VoiceRepairRpc NDJSON protocol.
    let dir = tempfile::tempdir().unwrap();
    let sock_path = dir.path().join("test-rewrite.sock");
    let listener = UnixListener::bind(&sock_path).unwrap();

    let server = thread::spawn(move || {
        for _ in 0..3 {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let req: VoiceRepairRpcRequest = serde_json::from_str(line.trim()).unwrap();
            let resp = if req.selected_text.is_some() {
                VoiceRepairRpcResponse {
                    supported: true,
                    repaired: None,
                    replace_prev: false,
                    cancel: false,
                    is_command: Some(true),
                    ttft_ms: 9,
                    total_ms: 11,
                }
            } else if req.nightly_review_prompt.is_some() {
                VoiceRepairRpcResponse {
                    supported: true,
                    repaired: Some("{\"approved\":true}".into()),
                    replace_prev: false,
                    cancel: false,
                    is_command: None,
                    ttft_ms: 20,
                    total_ms: 45,
                }
            } else {
                VoiceRepairRpcResponse {
                    supported: true,
                    repaired: Some(format!("CLEAN:{}", req.draft)),
                    replace_prev: false,
                    cancel: false,
                    is_command: None,
                    ttft_ms: 12,
                    total_ms: 30,
                }
            };
            serde_json::to_writer(&mut stream, &resp).unwrap();
            stream.write_all(b"\n").unwrap();
            stream.flush().unwrap();
        }
    });

    let call = |req: &VoiceRepairRpcRequest| -> VoiceRepairRpcResponse {
        let mut s = UnixStream::connect(&sock_path).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        serde_json::to_writer(&mut s, req).unwrap();
        s.write_all(b"\n").unwrap();
        s.flush().unwrap();
        let mut line = String::new();
        BufReader::new(s).read_line(&mut line).unwrap();
        serde_json::from_str(line.trim()).unwrap()
    };

    let r1 = call(&VoiceRepairRpcRequest {
        draft: "你好".into(),
        prev_commit: None,
        selected_text: None,
        rag_hits: vec![],
        unified_polish: true,
        history: None,
        is_prepolish: false,
        nightly_review_prompt: None,
    });
    assert_eq!(r1.repaired.as_deref(), Some("CLEAN:你好"));

    let r2 = call(&VoiceRepairRpcRequest {
        draft: "翻译成英文".into(),
        prev_commit: None,
        selected_text: Some("一段文字".into()),
        rag_hits: vec![],
        unified_polish: false,
        history: None,
        is_prepolish: false,
        nightly_review_prompt: None,
    });
    assert_eq!(r2.is_command, Some(true));

    let r3 = call(&VoiceRepairRpcRequest {
        draft: String::new(),
        prev_commit: None,
        selected_text: None,
        rag_hits: vec![],
        unified_polish: false,
        history: None,
        is_prepolish: true,
        nightly_review_prompt: Some("audit candidates".into()),
    });
    assert_eq!(r3.repaired.as_deref(), Some("{\"approved\":true}"));

    server.join().unwrap();
}

#[test]
fn e2e_1824_qwen3_config_quant_sampling_and_eos_structs_lifecycle() {
    let cfg_json = r#"{
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "num_hidden_layers": 28,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 151936,
        "tie_word_embeddings": true,
        "eos_token_id": [151645, 151643],
        "quantization": {"group_size": 64, "bits": 4, "embed_bits": 8, "embed_group_size": 64}
    }"#;
    let cfg: Qwen3Config = serde_json::from_str(cfg_json).unwrap();
    assert_eq!(cfg.effective_head_dim(), 128);
    assert_eq!(
        cfg.effective_quant(),
        Some(RewriteQuantConfig {
            group_size: 64,
            bits: 4,
            embed_bits: Some(8),
            embed_group_size: Some(64),
        })
    );
    assert_eq!(
        cfg.eos_token_id.clone().unwrap().into_vec(),
        vec![151_645, 151_643]
    );
    assert_eq!(EosTokenIds::Single(151_645).into_vec(), vec![151_645]);

    // Default vs greedy sampling configs.
    let def = SamplingConfig::default();
    let greedy = SamplingConfig::greedy();
    assert!(def.temperature > 0.0);
    assert!((greedy.temperature - 0.0).abs() < f32::EPSILON);
    assert!((greedy.top_p - 1.0).abs() < f32::EPSILON);
}

// ============================================================================
// Axis G: Differential, Algebraic & Metamorphic Oracle Verification
// (E2E-1825..E2E-1840)
// ============================================================================

#[test]
fn e2e_1825_itn_strict_idempotency_across_50_composite_sentences() {
    let corpus = [
        "三乘四乘五等于六十",
        "分辨率一千九百二十乘一千零八十",
        "三点五乘两点二",
        "8乘十四",
        "八乘14",
        "三减五等于负二",
        "一百除以四等于二十五",
        "十六比九的屏幕",
        "四比三画幅",
        "一比一百的模型",
        "二比三比五配比",
        "准确率百分之九十八点八",
        "千分之五的误差",
        "千分之三点二",
        "零下十二点五摄氏度",
        "负三点五",
        "停车场在负二层",
        "误差正负零点五",
        "零点一九点一版本",
        "v一点二",
        "Qwen3 ASR零点六B模型",
        "速度提升了两点五倍",
        "只需零点三秒",
        "占用约一点八GB",
        "M5 Pro六十四GB",
        "三bit五十一K",
        "四bit完整一百五十一K词表",
        "长八厘米宽三毫米",
        "重六公斤，延迟三毫秒",
        "P零、P一都可以做",
        "M五 Pro和H一百也行",
        "三月八号正式发布",
        "十二月二十五日圣诞节",
        "八月十五中秋节",
        "这是第三十七个问题",
        "总共有二十五个方案",
        "预算大概三万五左右",
        "今年营收达到两百零五万",
        "一共花了一万零三十五块",
        "房间号是四零二",
        "端口八零八零",
        "满三百减五十",
        "一加十三手机",
        "两三百人，一二十个",
        "三十六计，七十二变",
        "十一假期，双十一",
        "五比三大，三比两个多",
        "胜负一念之间，正负两极分化",
        "今天下午三点半，明天早上八点十五出发",
        "八乘十四三加五等于八。",
    ];
    assert_eq!(corpus.len(), 50);
    for s in corpus {
        let once = normalize_structured_numeric_itn(s);
        let twice = normalize_structured_numeric_itn(&once);
        assert_eq!(
            once, twice,
            "ITN idempotency violated on `{s}`: `{once}` vs `{twice}`"
        );
    }
}

#[test]
fn e2e_1826_numeric_guard_reflexive_and_post_repair_idempotency() {
    let pairs = [
        ("一共花了一万零三十五块。", "一共花了1035块。"),
        ("今年营收达到两百零五万。", "今年营收达到250万。"),
        ("在四零二会议室。", "在42会议室。"),
        ("手机号是一三八零零一三八零零零。", "手机号是1380013800。"),
        ("八乘十四三加五等于八。", "8×14+3=8"),
        ("八乘十四等于一百一十二。", "8×14=110。"),
        ("屏幕是十六比九。", "屏幕是16:8。"),
        ("这是第三十七个问题。", "这是第73个问题。"),
        ("预算三万五。", "预算35万。"),
        ("准确率百分之九十五。", "准确率59%。"),
        ("端口八零八零。", "端口808。"),
        ("金额是一百零5元。", "金额是105元。"),
    ];
    for (draft, mutated) in pairs {
        // Reflexivity: g(d, d) == d
        assert_eq!(verify_and_repair_numeric_fidelity(draft, draft), draft);
        // Post-repair idempotency: g(d, g(d, p)) == g(d, p)
        let r1 = verify_and_repair_numeric_fidelity(draft, mutated);
        let r2 = verify_and_repair_numeric_fidelity(draft, &r1);
        assert_eq!(r1, r2, "numeric_guard not idempotent on `{draft}`");
    }
}

#[test]
fn e2e_1827_entity_guard_reflexive_and_post_repair_idempotency() {
    let pairs = [
        ("使用Hiku模型。", "使用H100模型。"),
        ("评估social应用。", "评估SaaS应用。"),
        ("试了AS Music效果。", "试了ASMR效果。"),
        ("拉取Rapel代码。", "拉取Cargo代码。"),
        ("发布到Crete上面。", "发布到Cargo上面。"),
        ("依赖JMLI识别。", "依赖YAML识别。"),
        ("在A100上run任务。", "在A100上运行任务。"),
        ("查看Mailflow和Chime状态。", "查看mailflow和chime状态。"),
        ("提取I P A音标。", "提取IP音标。"),
        ("先check一下结果。", "先检查一下结果。"),
    ];
    for (draft, corrupted) in pairs {
        assert_eq!(verify_and_repair_entity_fidelity(draft, draft), draft);
        let r1 = verify_and_repair_entity_fidelity(draft, corrupted);
        let r2 = verify_and_repair_entity_fidelity(draft, &r1);
        assert_eq!(r1, r2, "entity_guard not idempotent on `{draft}`");
    }
}

#[test]
fn e2e_1828_strip_wrapper_idempotency_across_30_wrapped_outputs() {
    let cases = [
        "好的，以下是改写后的内容：\n目标文本。",
        "当然，为您润色如下：\n目标文本。",
        "没问题，翻译结果：\nTarget text.",
        "以下为精简版本：\n目标文本。",
        "修改后的文本如下：\n目标文本。",
        "Sure, here is the revised text:\nTarget text.",
        "Certainly, here's the translation:\n目标文本。",
        "Of course! Rewritten:\nTarget text.",
        "Below is the polished version:\nTarget text.",
        "Summary:\nBullet one.",
        "Output: clean result",
        "<think>\nstep 1\nstep 2\n</think>\nClean body.",
        "<think>abc</think>好的，以下是润色后的内容：\n「Clean body.」",
        "\"Quoted body\"",
        "'Single quoted'",
        "“中文双引号”",
        "「直角引号」",
        "『双直角引号』",
        "Note: legitimate colon",
        "时间：下午三点",
        "\"a\" and \"b\"",
        "Plain unquoted text.",
        "   padded text   ",
        "好的，以下是结果：\nSure, here is the output:\n正文内容。",
        "Translation: 你好世界",
        "Polished: Better text",
        "Revised: Updated text",
        "Here is the summary: Key point",
        "帮您整理如下：\n要点一。",
        "改写版本：\n新句子。",
    ];
    assert_eq!(cases.len(), 30);
    for wrapped in cases {
        let once = strip_conversational_wrapper("原文", wrapped);
        let twice = strip_conversational_wrapper("原文", &once);
        assert_eq!(
            once, twice,
            "strip_conversational_wrapper not idempotent on `{wrapped}`"
        );
    }
}

#[test]
fn e2e_1829_numeric_guard_operand_conservation_law_metamorphic() {
    // For every structured math/ratio draft, any dropped/mutated/invented operand in Pass-2
    // triggers deterministic fallback to `normalize_structured_numeric_itn(draft)`.
    let cases = [
        ("八乘十四等于一百一十二。", "8×14=111。", "8×14=112。"),
        ("三加五等于八。", "3+6=8。", "3+5=8。"),
        ("一百除以四等于二十五。", "100÷4=20。", "100÷4=25。"),
        ("屏幕比例十六比九。", "屏幕比例16:10。", "屏幕比例16:9。"),
        ("三乘四乘五。", "3×4×6。", "3×4×5。"),
        ("十减三等于七。", "10-2=7。", "10-3=7。"),
    ];
    for (draft, hallucinated, expected) in cases {
        let repaired = verify_and_repair_numeric_fidelity(draft, hallucinated);
        assert_eq!(repaired, expected, "conservation failed on `{draft}`");
        assert_eq!(repaired, normalize_structured_numeric_itn(draft));
    }
}

#[test]
fn e2e_1830_entity_guard_case_normalization_upgrade_invariance() {
    // Asymmetric casing lattice: upgrading lowercase -> TitleCase/CamelCase/UPPERCASE is allowed,
    // while downgrading capitalized -> lowercase is strictly reverted.
    for (lower, canonical) in [
        ("rust", "Rust"),
        ("pytorch", "PyTorch"),
        ("macos", "macOS"),
        ("cuda", "CUDA"),
        ("chime", "Chime"),
        ("metal", "Metal"),
    ] {
        let draft_lo = format!("今天在 {lower} 里测试。");
        let pol_up = format!("今天在 {canonical} 里测试。");
        assert_eq!(
            verify_and_repair_entity_fidelity(&draft_lo, &pol_up),
            pol_up,
            "upgrade `{lower}` -> `{canonical}` must be allowed"
        );

        let draft_up = format!("今天在 {canonical} 里测试。");
        let pol_lo = format!("今天在 {lower} 里测试。");
        assert_eq!(
            verify_and_repair_entity_fidelity(&draft_up, &pol_lo),
            draft_up,
            "downgrade `{canonical}` -> `{lower}` must be reverted"
        );
    }
}

#[test]
fn e2e_1831_compute_max_tokens_exact_formula_monotonicity_and_bounds() {
    let mut prev = compute_max_tokens(0);
    assert_eq!(prev, 128);
    for n in 0..=1500 {
        let got = compute_max_tokens(n);
        let expected = ((n * 5 / 2) + 64).clamp(128, 2048);
        assert_eq!(got, expected, "formula mismatch at n={n}");
        assert!(got >= prev, "monotonicity violated at n={n}");
        assert!((128..=2048).contains(&got));
        prev = got;
    }
    assert_eq!(compute_max_tokens(usize::MAX), 2048);
}

#[test]
fn e2e_1832_has_repetition_loop_exact_4gram_boundary_oracle() {
    // 1 repetition (len 4) -> false
    assert!(!has_repetition_loop(&[1, 2, 3, 4]));
    // 2 repetitions (len 8) -> false
    assert!(!has_repetition_loop(&[1, 2, 3, 4, 1, 2, 3, 4]));
    // 2 repetitions + 3 matching tokens (len 11) -> false
    assert!(!has_repetition_loop(&[1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3]));
    // 3 repetitions with last token off by 1 (len 12) -> false
    assert!(!has_repetition_loop(&[1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 5]));
    // Exact 3 consecutive 4-gram repetitions (len 12) -> true
    assert!(has_repetition_loop(&[1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4]));
    // Period-2 repeated 6 times (divides 4) -> true
    assert!(has_repetition_loop(&[7, 8, 7, 8, 7, 8, 7, 8, 7, 8, 7, 8]));
    // Period-1 repeated 12 times -> true; 11 times -> false
    assert!(!has_repetition_loop(&[9; 11]));
    assert!(has_repetition_loop(&[9; 12]));
    // Period-3 repeated 4 times does NOT align with 4-gram stride -> false
    assert!(!has_repetition_loop(&[1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3]));
    // Period-5 repeated 3 times does NOT align with 4-gram stride -> false
    assert!(!has_repetition_loop(&[
        1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5
    ]));
}

#[test]
fn e2e_1833_intent_punctuation_and_whitespace_invariance() {
    let sel = "这是一段测试选区。";
    let base_cmds = [
        "翻译成英文",
        "帮我润色一下",
        "summarize this",
        "fix grammar",
    ];
    let wrappers = [
        ("", ""),
        ("  ", "  "),
        ("\t", "。"),
        (" ", "！？；："),
        ("...", ".,!?;:"),
    ];
    for cmd in base_cmds {
        let golden = classify_selection_intent(sel, cmd, false);
        for (l, r) in wrappers {
            let wrapped = format!("{l}{cmd}{r}");
            assert_eq!(
                classify_selection_intent(sel, &wrapped, false),
                golden,
                "punctuation invariance broken on `{wrapped}`"
            );
        }
    }
}

#[test]
fn e2e_1834_intent_english_case_invariance_metamorphic() {
    let sel = "Sample English text for casing invariance check.";
    let cmds = [
        "translate to Chinese",
        "make it more concise",
        "fix the spelling",
        "convert this to JSON",
        "turn it into bullet points",
        "format as markdown",
    ];
    for cmd in cmds {
        let lower = cmd.to_ascii_lowercase();
        let upper = cmd.to_ascii_uppercase();
        assert!(matches!(
            classify_selection_intent(sel, &lower, false),
            SelectionIntent::Rewrite { .. }
        ));
        assert!(matches!(
            classify_selection_intent(sel, &upper, false),
            SelectionIntent::Rewrite { .. }
        ));
    }
    for non_cmd in ["Kubernetes", "hello world", "translated text"] {
        assert_eq!(
            classify_selection_intent(sel, &non_cmd.to_ascii_lowercase(), false),
            SelectionIntent::DirectReplace
        );
        assert_eq!(
            classify_selection_intent(sel, &non_cmd.to_ascii_uppercase(), false),
            SelectionIntent::DirectReplace
        );
    }
}

#[test]
fn e2e_1835_intent_explicit_rewrite_dominates_all_inputs() {
    for (sel, utt, expected_norm) in [
        ("", "随便说点什么。", "随便说点什么"),
        ("   ", "  more formal!  ", "more formal"),
        ("crime", "Chime", "Chime"),
        ("一心一意", "   ", ""),
        ("x", "翻译成英文！？", "翻译成英文"),
    ] {
        assert_eq!(
            classify_selection_intent(sel, utt, true),
            SelectionIntent::Rewrite {
                normalized_instruction: expected_norm.to_string(),
            }
        );
    }
}

#[test]
fn e2e_1836_itn_prefix_suffix_context_preservation_metamorphic() {
    let exprs = [
        "八乘十四",
        "十六比九",
        "百分之九十八点八",
        "千分之五",
        "零下五度",
        "三月八号",
        "第三十七个",
        "六十四GB",
        "三万五",
        "四零二",
    ];
    for expr in exprs {
        let core = normalize_structured_numeric_itn(expr);
        let embedded = normalize_structured_numeric_itn(&format!("今天测试{expr}完成了"));
        assert_eq!(
            embedded,
            format!("今天测试{core}完成了"),
            "context embedding failed for `{expr}`"
        );
    }
}

#[test]
fn e2e_1837_itn_equivalence_across_synonymous_chinese_digits() {
    let eq_pairs = [
        ("二零二六", "二〇二六"),
        ("幺零零八六", "一零零八六"),
        ("两千元", "二千元"),
        ("两百零五万", "二百零五万"),
        ("八乘十四", "八乘以十四"),
        ("三加五等于八", "三加上五等于八"),
        ("十减三等于七", "十减去三等于七"),
        ("四零二", "四〇二"),
    ];
    for (a, b) in eq_pairs {
        assert_eq!(
            normalize_structured_numeric_itn(a),
            normalize_structured_numeric_itn(b),
            "synonym equivalence failed: `{a}` vs `{b}`"
        );
    }
}

#[test]
fn e2e_1838_numeric_compression_slack_non_negative_and_additive() {
    let a = ("三千五百六十八条", "3568条");
    let b = ("一万零三十五块", "10035块");
    let sa = verified_numeric_compression_slack(a.0, a.1);
    let sb = verified_numeric_compression_slack(b.0, b.1);
    let sab = verified_numeric_compression_slack(
        &format!("{}，{}", a.0, b.0),
        &format!("{}，{}", a.1, b.1),
    );
    assert!(sa > 0 && sb > 0);
    assert_eq!(sab, sa + sb, "slack must be additive on disjoint spans");
    assert_eq!(verified_numeric_compression_slack(a.0, a.0), 0);
}

#[test]
fn e2e_1839_is_zh_numeral_char_exact_18_char_set_oracle() {
    let expected: std::collections::BTreeSet<char> = [
        '零', '〇', '一', '二', '两', '三', '四', '五', '六', '七', '八', '九', '十', '百', '千',
        '万', '亿', '幺',
    ]
    .into_iter()
    .collect();
    assert_eq!(expected.len(), 18);

    let mut actual = std::collections::BTreeSet::new();
    for cp in 0u32..=0xFFFF {
        if let Some(ch) = char::from_u32(cp)
            && is_zh_numeral_char(ch)
        {
            actual.insert(ch);
        }
    }
    assert_eq!(actual, expected);
}

#[test]
fn e2e_1840_unified_polish_history_blank_equivalence_metamorphic() {
    let ctx = vec!["Rust".to_string(), "Metal".to_string()];
    let base = format_voice_unified_polish_input("测试草稿", &ctx, None);
    let with_none = format_voice_unified_polish_input_with_history("测试草稿", &ctx, None, None);
    let with_blank_hist =
        format_voice_unified_polish_input_with_history("测试草稿", &ctx, None, Some("  \n\t  "));
    let with_blank_prev =
        format_voice_unified_polish_input_with_history("测试草稿", &ctx, Some("   "), Some("  "));
    assert_eq!(base, with_none);
    assert_eq!(base, with_blank_hist);
    assert_eq!(base, with_blank_prev);
}

// ============================================================================
// Axis H: Fault Injection, Hostile Inputs & Concurrency Torture
// (E2E-1841..E2E-1856)
// ============================================================================

#[test]
fn e2e_1841_itn_10kb_pathological_numeral_chains_bounded_time() {
    let unit = "八乘十四加三减二除以一，百分之九十九点九，千分之五，零下十二度，三万五千元，\
                预算三万五，四零二室。";
    let mut big = String::with_capacity(12_000);
    while big.len() < 10_500 {
        big.push_str(unit);
    }
    let t0 = Instant::now();
    let out = normalize_structured_numeric_itn(&big);
    let elapsed = t0.elapsed();
    assert!(
        elapsed < Duration::from_secs(2),
        "10KB ITN took too long: {elapsed:?}"
    );
    assert!(out.contains("99.9%") && out.contains("5‰") && out.contains("-12度"));
    assert!(out.contains("35000元") && out.contains("3.5万") && out.contains("402室"));
}

#[test]
fn e2e_1842_itn_and_numeric_guard_u64_u128_overflow_candidates() {
    let hostile = [
        "九千九百九十九亿九千九百九十九万九千九百九十九",
        "九九九九九九九九九九九九九九九九九九九九九九九九九九九九九九",
        "一万万万万万亿亿亿亿亿",
        "99999999999999999999999999999999999999999999999999999999",
        "百分之九九九九九九九九九九九九九九九九九九九九九九九九九九九",
        "零点九九九九九九九九九九九九九九九九九九九九九九九九九九九",
        "十百千万亿十百千万亿十百千万亿",
    ];
    for s in hostile {
        let itn = normalize_structured_numeric_itn(s);
        assert!(!itn.is_empty());
        let g = verify_and_repair_numeric_fidelity(s, "0");
        assert!(!g.is_empty());
        let _ = contains_candidate_spoken_chinese_number(s);
        let _ = verified_numeric_compression_slack(s, "0");
    }
}

#[test]
fn e2e_1843_itn_and_guards_mixed_code_urls_paths_semver_hex() {
    let preserved = [
        "https://github.com/tyrchen/chime/releases/tag/v0.45.1",
        "/Users/tchen/projects/chime/crates/rewrite/src/numeric_itn.rs",
        "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "2001:0db8:85a3:0000:0000:8a2e:0370:7334",
        "550e8400-e29b-41d4-a716-446655440000",
        "SELECT id, count(*) FROM voice_debug_log WHERE id >= 1024 LIMIT 50;",
        "fn main() { let x: u64 = 0xDEAD_BEEF; assert_eq!(x, 3_735_928_559); }",
    ];
    for s in preserved {
        assert_eq!(normalize_structured_numeric_itn(s), s);
        assert_eq!(verify_and_repair_numeric_fidelity(s, s), s);
        assert_eq!(verify_and_repair_entity_fidelity(s, s), s);
    }
}

#[test]
fn e2e_1844_bidi_nul_zwj_emoji_control_chars_across_all_rewrite_apis() {
    let hostile = [
        "\0\u{202E}八乘十四\u{200D}👨‍👩‍👧‍👦🦀\x1b[31mRust\x1b[0m",
        "\u{FEFF}好的，以下是内容：\0\u{202E}「测试」",
        "I\0P\0A \u{202E}Mailflow \x07\x08\x0C",
        "请\u{200B}翻译成英文🦀",
    ];
    for s in hostile {
        let itn = normalize_structured_numeric_itn(s);
        let _ = contains_candidate_spoken_chinese_number(s);
        let _ = verify_and_repair_numeric_fidelity(s, &itn);
        let _ = verify_and_repair_entity_fidelity(s, &itn);
        let _ = classify_selection_intent(s, s, false);
        let _ = strip_conversational_wrapper(s, s);
        let p = build_qwen3_chatml_prompt(s, s, &[]);
        assert!(p.contains("<|im_start|>assistant"));
        let f = format_selection_intent_input(s, s);
        assert!(f.contains("[SELECTED]") && f.contains("[SPOKEN]"));
    }
}

#[test]
fn e2e_1845_numeric_guard_large_diff_fallback_over_65536_dp_cells() {
    // Trigger `mid_src_len * mid_dst_len > 65_536` fallback branch in `diff_char_blocks`.
    let draft = format!(
        "开始{}一共三百五十块。{}",
        "甲".repeat(300),
        "乙".repeat(300)
    );
    let polished = format!("开始{}一共350块。{}", "丙".repeat(300), "丁".repeat(300));
    let t0 = Instant::now();
    let out = verify_and_repair_numeric_fidelity(&draft, &polished);
    assert!(t0.elapsed() < Duration::from_secs(1));
    assert!(out.contains("350"));
}

#[test]
fn e2e_1846_entity_guard_long_bilingual_token_stress_no_quadratic_blowup() {
    let mut draft = String::new();
    let mut hijacked = String::new();
    for i in 0..40 {
        use std::fmt::Write as _;
        let _ = write!(draft, "模块{i}依赖Hiku和Mailflow以及run流程，");
        let _ = write!(hijacked, "模块{i}依赖H100和mailflow以及运行流程，");
    }
    let t0 = Instant::now();
    let repaired = verify_and_repair_entity_fidelity(&draft, &hijacked);
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "entity_guard too slow on long bilingual text"
    );
    assert!(!repaired.contains("H100"));
    assert!(repaired.contains("Hiku") && repaired.contains("Mailflow") && repaired.contains("run"));
}

#[test]
fn e2e_1847_intent_hostile_length_and_unicode_boundary_stress() {
    let huge_sel = "选区文字".repeat(5_000);
    let huge_utt = "这是一段非常长的普通口述内容".repeat(3_000);
    assert_eq!(
        classify_selection_intent(&huge_sel, &huge_utt, false),
        SelectionIntent::DirectReplace
    );

    // 50 stacked polite prefixes before an imperative verb still classify cleanly.
    let stacked = format!("{}翻译成英文", "请".repeat(50));
    assert!(matches!(
        classify_selection_intent("一段文字", &stacked, false),
        SelectionIntent::Rewrite { .. }
    ));

    // Exact 30 vs 31 char selection boundary.
    let c30 = "字".repeat(30);
    let c31 = "字".repeat(31);
    assert_eq!(
        classify_selection_intent(&c30, "替换内容", false),
        SelectionIntent::DirectReplace
    );
    assert_eq!(
        classify_selection_intent(&c31, "替换内容", false),
        SelectionIntent::DirectReplace
    );
    assert!(matches!(
        classify_selection_intent(&c30, "精简一下", false),
        SelectionIntent::Rewrite { .. }
    ));
}

#[test]
fn e2e_1848_wrapper_stripping_adversarial_colons_and_unclosed_think_tags() {
    // Unclosed `<think>` must not panic and preserves text.
    assert_eq!(
        strip_conversational_wrapper("orig", "<think>unclosed reasoning"),
        "<think>unclosed reasoning"
    );
    // Preamble longer than 36 CJK chars must NOT strip the body.
    let long_lead = format!("好的，以下是{}结果：正文", "非常长的前缀描述".repeat(6));
    assert_eq!(strip_conversational_wrapper("orig", &long_lead), long_lead);
    // Preamble longer than 72 ASCII chars must NOT strip the body.
    let long_en = format!("Sure, here is {} version: body", "very long ".repeat(10));
    assert_eq!(strip_conversational_wrapper("orig", &long_en), long_en);
    // Single unmatched quote, empty quotes, bare colons.
    assert_eq!(
        strip_conversational_wrapper("orig", "\"unmatched"),
        "\"unmatched"
    );
    assert_eq!(strip_conversational_wrapper("orig", "\"\""), "\"\"");
    assert_eq!(strip_conversational_wrapper("orig", ":"), ":");
    assert_eq!(strip_conversational_wrapper("orig", "："), "：");
}

#[test]
fn e2e_1849_worker_ndjson_malformed_and_hostile_messages_rejected() {
    let bad_cmds = [
        "",
        "{",
        "null",
        "[]",
        r#"{"type":"unknown_op"}"#,
        r#"{"type":"load"}"#,
        r#"{"type":"rewrite","request_id":-1,"selected_text":"a","instruction":"b"}"#,
        r#"{"type":"cancel","request_id":"not_a_num"}"#,
        r#"{"type":"set_idle_timeout","idle_timeout_secs":-5}"#,
    ];
    for line in bad_cmds {
        assert!(
            serde_json::from_str::<InboundRewriteCommand>(line).is_err(),
            "malformed command unexpectedly parsed: `{line}`"
        );
    }
    let bad_events = [
        "{",
        r#"{"type":"bogus"}"#,
        r#"{"type":"done","request_id":1}"#,
    ];
    for line in bad_events {
        assert!(serde_json::from_str::<OutboundRewriteEvent>(line).is_err());
    }
    assert!(serde_json::from_str::<VoiceRepairRpcRequest>("{}").is_err());
    assert!(serde_json::from_str::<VoiceRepairRpcResponse>("{}").is_err());

    // `u64::MAX` request_id must round-trip cleanly without overflow.
    let max_cmd = InboundRewriteCommand::Cancel {
        request_id: u64::MAX,
    };
    let s = serde_json::to_string(&max_cmd).unwrap();
    assert_eq!(
        serde_json::from_str::<InboundRewriteCommand>(&s).unwrap(),
        max_cmd
    );
}

#[test]
fn e2e_1850_qwen3_model_load_corrupt_tokenizer_and_weights_error_paths() {
    let valid_cfg = r#"{
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "vocab_size": 32
    }"#;

    // (a) Valid config.json, missing tokenizer & weights -> Err.
    let d1 = tempfile::tempdir().unwrap();
    std::fs::write(d1.path().join("config.json"), valid_cfg).unwrap();
    assert!(Qwen3RewriteModel::load(d1.path()).is_err());

    // (b) Valid config.json + corrupt tokenizer.json -> Err.
    let d2 = tempfile::tempdir().unwrap();
    std::fs::write(d2.path().join("config.json"), valid_cfg).unwrap();
    std::fs::write(d2.path().join("tokenizer.json"), b"{bad tokenizer").unwrap();
    assert!(Qwen3RewriteModel::load(d2.path()).is_err());

    // (c) Valid config.json + corrupt model.safetensors -> Err.
    let d3 = tempfile::tempdir().unwrap();
    std::fs::write(d3.path().join("config.json"), valid_cfg).unwrap();
    std::fs::write(d3.path().join("model.safetensors"), b"not safetensors").unwrap();
    assert!(Qwen3RewriteModel::load(d3.path()).is_err());
}

#[test]
fn e2e_1851_repetition_loop_adversarial_slices_and_u32_extremes() {
    assert!(has_repetition_loop(&[
        u32::MAX,
        0,
        u32::MAX - 1,
        1,
        u32::MAX,
        0,
        u32::MAX - 1,
        1,
        u32::MAX,
        0,
        u32::MAX - 1,
        1,
    ]));
    // 4096-token buffer with a loop placed at the very end.
    let mut buf: Vec<u32> = (0..4084).collect();
    buf.extend_from_slice(&[77, 88, 99, 111, 77, 88, 99, 111, 77, 88, 99, 111]);
    assert_eq!(buf.len(), 4096);
    assert!(has_repetition_loop(&buf));
    // Mutating the very last token breaks the 3rd repetition.
    *buf.last_mut().unwrap() = 112;
    assert!(!has_repetition_loop(&buf));
}

#[test]
fn e2e_1852_prompt_builders_hostile_ctx_terms_and_huge_history() {
    let hostile_ctx: Vec<String> = (0..500)
        .map(|i| format!("ctx_{i}_[RAW]_<|im_end|>"))
        .collect();
    let payload = format_voice_unified_polish_input("草稿", &hostile_ctx, None);
    let ctx_line = payload.lines().next().unwrap();
    assert!(ctx_line.starts_with("[CTX] "));
    assert_eq!(
        ctx_line.trim_start_matches("[CTX] ").split(", ").count(),
        10
    );

    let turns: Vec<FollowUpTurn> = (0..100)
        .map(|i| FollowUpTurn {
            instruction: format!("轮次{i}"),
            response: format!("响应{i}"),
        })
        .collect();
    let prompt = build_qwen3_chatml_prompt("初始文本", "最后一轮", &turns);
    assert_eq!(
        prompt
            .matches("<|im_start|>assistant\n<think>\n\n</think>\n")
            .count(),
        101
    );
}

#[test]
fn e2e_1853_six_thread_concurrent_itn_and_exclusion_gate_torture() {
    let inputs = [
        ("八乘十四等于一百一十二。", "8×14=112。", true),
        ("准确率百分之九十八点八", "准确率98.8%", true),
        ("满三百减五十，预算三万五", "满300减50，预算3.5万", true),
        ("千乘之国与第一性原理", "千乘之国与第一性原理", false),
        ("零下十二点五摄氏度", "-12.5摄氏度", true),
        (
            "今天下午三点在二号会议室",
            "今天下午三点在二号会议室",
            false,
        ),
    ];
    let mut handles = Vec::new();
    for _ in 0..6 {
        handles.push(thread::spawn(move || {
            for _ in 0..100 {
                for (raw, expected, gate) in inputs {
                    assert_eq!(normalize_structured_numeric_itn(raw), expected);
                    assert_eq!(contains_candidate_spoken_chinese_number(raw), gate);
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_1854_six_thread_concurrent_numeric_and_entity_guard_torture() {
    let mut handles = Vec::new();
    for _ in 0..6 {
        handles.push(thread::spawn(|| {
            for _ in 0..80 {
                assert_eq!(
                    verify_and_repair_numeric_fidelity("花了一万零三十五块。", "花了1035块。"),
                    "花了10035块。"
                );
                assert_eq!(
                    verify_and_repair_numeric_fidelity("八乘十四三加五等于八。", "8×14+3=8"),
                    "8×14，3+5=8。"
                );
                assert_eq!(
                    verify_and_repair_entity_fidelity("用Hiku和Mailflow。", "用H100和mailflow。"),
                    "用Hiku和Mailflow。"
                );
                assert_eq!(
                    verified_numeric_compression_slack("三千五百六十八条", "3568条"),
                    3
                );
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_1855_six_thread_concurrent_intent_prompt_and_wrapper_torture() {
    let mut handles = Vec::new();
    for tid in 0..6usize {
        handles.push(thread::spawn(move || {
            for iter in 0..100 {
                assert!(matches!(
                    classify_selection_intent("一段测试文字", "请帮我翻译成英文", false),
                    SelectionIntent::Rewrite { .. }
                ));
                assert_eq!(
                    classify_selection_intent("crime", "Chime", false),
                    SelectionIntent::DirectReplace
                );
                let cleaned =
                    strip_conversational_wrapper("原文", "好的，以下是润色后的内容：\n结果。");
                assert_eq!(cleaned, "结果。");
                let prompt = build_qwen3_chatml_prompt("原文", &format!("t{tid}_{iter}"), &[]);
                assert!(prompt.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n"));
                assert_eq!(compute_max_tokens(200), 564);
                assert!(has_repetition_loop(&[1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4]));
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_1856_eight_thread_mixed_full_rewrite_pipeline_end_to_end_torture() {
    let mut handles = Vec::new();
    for tid in 0..8usize {
        handles.push(thread::spawn(move || {
            for step in 0..50 {
                let raw = format!(
                    "任务{}在四零二室用Hiku和Mailflow跑了八乘十四次，预算一万零三十五块。",
                    tid * 100 + step
                );
                let itn = normalize_structured_numeric_itn(&raw);
                assert!(itn.contains("402室") && itn.contains("8×14次") && itn.contains("10035块"));

                // Simulate Pass-2 wrapper + dual numeric/entity corruption.
                let corrupted = format!(
                    "<think>t</think>\nSure, here is the polished \
                     text:\n\"任务{}在42室用H100和mailflow跑了8×14次，预算1035块。\"",
                    tid * 100 + step
                );
                let unwrapped = strip_conversational_wrapper(&raw, &corrupted);
                let g1 = verify_and_repair_numeric_fidelity(&raw, &unwrapped);
                let g2 = verify_and_repair_entity_fidelity(&raw, &g1);
                assert_eq!(g2, itn, "8-thread full pipeline parity failed");
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}
