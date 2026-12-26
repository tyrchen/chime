//! Batch 3C Part 2 D12 orthogonal matrix E2E suite: combinatorial feature-flag & mode interaction
//! matrix, full `VoiceCoordinator` live-worker IPC & `Qwen3Tokenizer` / `EditTagger` lifecycle
//! closure, differential/algebraic/metamorphic oracles, and fault-injection/concurrency torture
//! (`clade:VP-55`, `E2E-1729`..`E2E-1792`, 64 tests).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::assert_is_empty,
    clippy::too_many_lines
)]

use std::{
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use chime_lexicon::{CompiledDict, CompiledDictBuilder, Lexicon, PersonalConfusionEntry};
use chime_voice::{
    HostMsg, PackDictRag, PersonalConfusionGraph, PhoneticMemoryIndex, Qwen3Tokenizer, SAMPLE_RATE,
    StartSessionRequest, VoiceCoordinator, VoiceDebugTrace, VoiceLmRescueRpcRequest,
    VoiceLmRescueRpcResponse, VoiceOutputStyle, VoiceSnapshot, VoiceState, WorkerMsg,
    clean_transcript, clean_transcript_with_style, dir_supports_unified_polish,
    ends_with_terminal_sentence_punct, finalize_voice_deterministic, parse_asr_output,
    polish_voice_transcript, preview_gpu_cooldown, reconstruct_from_tags,
    repair_doubled_letter_english_typos, split_edit_atoms,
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
        ("rust", -4.5),
        ("swift", -5.0),
        ("improve", -5.0),
        ("commit", -5.2),
        ("different", -4.8),
        ("book", -4.5),
        ("hello", -4.0),
        ("apple", -5.0),
        ("class", -4.8),
        ("tool", -4.9),
        ("follow", -5.1),
        ("screen", -5.2),
        ("google", -4.6),
    ] {
        lex.insert_english_term(w, lp, false);
    }
    CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&lex).build_bytes()).unwrap()
}

fn populate_dummy_pack(dir: &Path) {
    for name in [
        "model.safetensors",
        "voice_config.json",
        "vocab.json",
        "merges.txt",
    ] {
        std::fs::write(dir.join(name), b"{}").unwrap();
    }
}

fn write_mock_worker(dir: &Path, name: &str, python_body: &str) -> PathBuf {
    let script = dir.join(name);
    let full = format!("#!/usr/bin/env python3\n{python_body}\n");
    std::fs::write(&script, full).unwrap();
    let mut perms = std::fs::metadata(&script).unwrap().permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&script, perms).unwrap();
    script
}

fn wait_until<F: Fn() -> bool>(timeout: Duration, pred: F) -> bool {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if pred() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    pred()
}

// ============================================================================
// Axis E: Combinatorial / Pairwise Feature-Flag & Mode Interaction Matrix
// (E2E-1729..E2E-1744)
// ============================================================================

#[test]
fn e2e_1729_polish_voice_transcript_3x2_style_pangu_matrix() {
    let input = "呃，使用Rust测试，。Hello,world.Next";
    // Raw ignores pangu_spacing and filler cleanup verbatim.
    for pangu in [false, true] {
        assert_eq!(
            polish_voice_transcript(input, VoiceOutputStyle::Raw, pangu),
            input
        );
    }
    for style in [
        VoiceOutputStyle::LightClean,
        VoiceOutputStyle::WrittenPolish,
    ] {
        let no_pangu = polish_voice_transcript(input, style, false);
        assert!(!no_pangu.starts_with('呃'), "style={style:?}: `{no_pangu}`");
        assert!(!no_pangu.contains("，。"), "style={style:?}: `{no_pangu}`");
        assert!(no_pangu.contains("Hello,world"), "no_pangu=`{no_pangu}`");

        let with_pangu = polish_voice_transcript(input, style, true);
        assert!(
            with_pangu.contains("Hello, world. Next"),
            "pangu spacing failed for {style:?}: `{with_pangu}`"
        );
    }
}

#[test]
fn e2e_1730_clean_transcript_zh_discourse_na_vs_demonstratives_and_quotes() {
    // Discourse filler `那` stripped at clause start before discourse triggers or comma.
    assert_eq!(
        clean_transcript("那你看一下这个方案。"),
        "你看一下这个方案。"
    );
    assert_eq!(clean_transcript("那，我们现在开始。"), "我们现在开始。");
    assert_eq!(clean_transcript("那接下来运行测试。"), "接下来运行测试。");

    // Demonstratives (`那个`, `那么`, `那里`, `那就`) and quoted `「那你」` must stay intact!
    assert_eq!(clean_transcript("那个方案很好。"), "那个方案很好。");
    assert_eq!(clean_transcript("那里天气不错。"), "那里天气不错。");
    assert_eq!(clean_transcript("那就这样定了。"), "那就这样定了。");
    assert_eq!(
        clean_transcript("他说「那你先走吧。」"),
        "他说「那你先走吧。」"
    );
}

#[test]
fn e2e_1731_clean_transcript_en_fillers_capitalization_and_word_boundaries() {
    // Sentence-start English filler capitalizes next lowercase word.
    assert_eq!(
        clean_transcript("um, we should ship this today."),
        "We should ship this today."
    );
    // Mid-sentence filler collapses extra space cleanly.
    assert_eq!(
        clean_transcript("This is, uh, very fast."),
        "This is, very fast."
    );
    // Hyphenated / apostrophe / alnum words and standalone `er` without punct must not be stripped.
    assert_eq!(clean_transcript("uh-huh that works."), "uh-huh that works.");
    assert_eq!(clean_transcript("check ah2 sensor."), "check ah2 sensor.");
    assert_eq!(clean_transcript("visit er ward."), "visit er ward.");
    assert_eq!(clean_transcript("er, wait a second."), "Wait a second.");
}

#[test]
fn e2e_1732_clean_transcript_zh_hesitations_medical_and_modal_particles() {
    // Mid-clause unconditional `呃` and `嗯` removed.
    assert_eq!(clean_transcript("不要让呃GPU空转。"), "不要让GPU空转。");
    assert_eq!(
        clean_transcript("如果使用嗯H100推理。"),
        "如果使用H100推理。"
    );

    // Medical word `呃逆`, quoted `“嗯”`, verbal `嗯了一声`, standalone `嗯。`, modal `啊`, `额头`.
    assert_eq!(clean_transcript("他经常呃逆。"), "他经常呃逆。");
    assert_eq!(clean_transcript("他轻轻“嗯”了一声。"), "他轻轻“嗯”了一声。");
    assert_eq!(clean_transcript("嗯。"), "嗯。");
    assert_eq!(clean_transcript("今天真开心啊！"), "今天真开心啊！");
    assert_eq!(
        clean_transcript("额头有点热，金额很大。"),
        "额头有点热，金额很大。"
    );
}

#[test]
fn e2e_1733_polish_pangu_pure_english_fullwidth_to_halfwidth_vs_bilingual() {
    // Pure English with accidental Chinese punctuation -> converts to ASCII + spacing.
    let en = polish_voice_transcript(
        "Hello，world。Really？Yes！",
        VoiceOutputStyle::LightClean,
        true,
    );
    assert_eq!(en, "Hello, world. Really? Yes!");

    // Bilingual with >= 3 ASCII words inside an English clause converts internal `，` to `, `.
    let bi = polish_voice_transcript(
        "运行 fast build，clean test 结束。",
        VoiceOutputStyle::LightClean,
        true,
    );
    assert!(bi.contains("fast build, clean test"), "bi=`{bi}`");
    assert!(bi.ends_with('。'), "CJK sentence period preserved: `{bi}`");
}

#[test]
fn e2e_1734_repair_doubled_letter_english_typos_pairwise_casing_symbols_protected() {
    let dict = syn_en_dict();
    // Lowercase OOV doubled-letter typos fixed.
    assert_eq!(
        repair_doubled_letter_english_typos("improove commmit differrent", &dict, &[]),
        "improve commit different"
    );
    // Protected term skips repair.
    assert_eq!(
        repair_doubled_letter_english_typos("improove", &dict, &["improove".to_string()]),
        "improove"
    );
    // Capitalized / uppercase / <5 chars / identifier with underscore untouched.
    assert_eq!(
        repair_doubled_letter_english_typos("Improove COMMMIT aadd my_improove", &dict, &[]),
        "Improove COMMMIT aadd my_improove"
    );
}

#[test]
fn e2e_1735_split_edit_atoms_identifiers_paths_emails_versions_and_cjk() {
    let atoms = split_edit_atoms("检查 agents.md、v0.24.1、foo_bar、a/b/c、C++、dev@chime.ai.");
    assert_eq!(
        atoms,
        vec![
            "检",
            "查",
            "agents.md",
            "、",
            "v0.24.1",
            "、",
            "foo_bar",
            "、",
            "a/b/c",
            "、",
            "C++",
            "、",
            "dev@chime.ai",
            "."
        ]
    );
}

#[test]
fn e2e_1736_reconstruct_from_tags_all_7_punct_classes_and_precedence_lattice() {
    let expected = [
        (0, "测试"),
        (1, "测试，"),
        (2, "测试。"),
        (3, "测试？"),
        (4, "测试！"),
        (5, "测试、"),
        (6, "测试；"),
    ];
    for (p_id, exp) in expected {
        let atoms = split_edit_atoms("测试");
        let out = reconstruct_from_tags(&atoms, &[0, 0], &[0, p_id], &[-1, -1], &[]);
        assert_eq!(out, exp, "punct id {p_id}");
    }
    // Precedence lattice: `，` followed by `。` collapses to `。`; `？` followed by `。` keeps
    // `？`; leading comma after deleted `呃` is dropped.
    let atoms = split_edit_atoms("呃，今天，。对吗？。");
    let mut acts = vec![0; atoms.len()];
    acts[0] = 1; // DEL `呃`
    let pncs = vec![0; atoms.len()];
    let ptrs = vec![-1; atoms.len()];
    let out = reconstruct_from_tags(&atoms, &acts, &pncs, &ptrs, &[]);
    assert_eq!(out, "今天。对吗？");
}

#[test]
fn e2e_1737_reconstruct_from_tags_sub_b_sub_i_grounding_positive_and_negative() {
    // 1. Positive: spoken numeral `a一百` -> `A100`.
    let a1 = split_edit_atoms("用a一百训练");
    // [用, a, 一, 百, 训, 练]
    let out1 = reconstruct_from_tags(
        &a1,
        &[0, 2, 3, 3, 0, 0],
        &[0; 6],
        &[-1, 0, -1, -1, -1, -1],
        &["A100".to_string()],
    );
    assert_eq!(out1, "用A100训练");

    // 2. Negative digit-drop guard: `idea三八` must NOT be overwritten by digit-less `Please`.
    let a2 = split_edit_atoms("看idea三八");
    let out2 = reconstruct_from_tags(
        &a2,
        &[0, 2, 3, 3],
        &[0; 4],
        &[-1, 0, -1, -1],
        &["Please".to_string()],
    );
    assert_eq!(out2, "看idea三八");

    // 3. Negative cross-script guard: pure-CJK `是要` must NOT overwrite pure-ASCII `rewrite`.
    let a3 = split_edit_atoms("run rewrite");
    let out3 = reconstruct_from_tags(&a3, &[0, 2], &[0, 0], &[-1, 0], &["是要".to_string()]);
    assert_eq!(out3, "run rewrite");

    // 4. Self-identity invariant: single-atom `ML` matching an entity stays `ML` even if ptr points
    //    to `Colab`.
    let a4 = split_edit_atoms("run ML");
    let out4 = reconstruct_from_tags(
        &a4,
        &[0, 2],
        &[0, 0],
        &[-1, 0],
        &["Colab".to_string(), "ML".to_string()],
    );
    assert_eq!(out4, "run ML");
}

#[test]
fn e2e_1738_reconstruct_from_tags_comma_wrapped_filler_short_vs_long_clause() {
    // Short clauses (< 8 atoms on either side): drop BOTH flanking commas around deleted `呃`.
    let short = split_edit_atoms("那数字，呃，已经很好了。");
    let mut acts_s = vec![0; short.len()];
    acts_s[3] = 1; // ，
    acts_s[4] = 1; // 呃
    acts_s[5] = 1; // ，
    let out_s = reconstruct_from_tags(
        &short,
        &acts_s,
        &vec![0; short.len()],
        &vec![-1; short.len()],
        &[],
    );
    assert_eq!(out_s, "那数字已经很好了。");

    // Long independent clauses (>= 8 atoms on BOTH sides): retain ONE connecting comma `，`.
    let long = split_edit_atoms(
        "今天下午我们完成了全部端侧语音测试，呃，明天上午继续推进上线验收与发布准备。",
    );
    let comma_idx = long.iter().position(|a| a == "，").unwrap();
    let mut acts_l = vec![0; long.len()];
    acts_l[comma_idx] = 1; // ，
    acts_l[comma_idx + 1] = 1; // 呃
    acts_l[comma_idx + 2] = 1; // ，
    let out_l = reconstruct_from_tags(
        &long,
        &acts_l,
        &vec![0; long.len()],
        &vec![-1; long.len()],
        &[],
    );
    assert_eq!(
        out_l,
        "今天下午我们完成了全部端侧语音测试，明天上午继续推进上线验收与发布准备。"
    );
}

#[test]
fn e2e_1739_protocol_host_msg_all_6_variants_json_schema_and_defaults() {
    let variants = [
        (
            HostMsg::Init {
                session_id: 7,
                model_dir: "/models/v1".into(),
                system_prompt: "Chime".into(),
                live_preview: true,
                max_record_secs: 120,
                output_style: VoiceOutputStyle::WrittenPolish,
                prev_commit: "上一句。".into(),
            },
            "\"type\":\"init\"",
        ),
        (HostMsg::Flush, "\"type\":\"flush\""),
        (HostMsg::Cancel, "\"type\":\"cancel\""),
        (
            HostMsg::SetIdleTimeout {
                idle_timeout_secs: 90,
            },
            "\"type\":\"set_idle_timeout\"",
        ),
        (
            HostMsg::LmRescueResponse {
                session_id: 7,
                request_id: 2,
                rescued_draft: "修正文本".into(),
                max_span_nll: 2.5,
                anomalous_spans: vec!["异常".into()],
                intra_entities: vec!["端侧".into()],
                edits: vec!["原->新".into()],
                elapsed_ms: 14,
            },
            "\"type\":\"lm_rescue_response\"",
        ),
        (HostMsg::Shutdown, "\"type\":\"shutdown\""),
    ];
    for (msg, expected_tag) in variants {
        let json = serde_json::to_string(&msg).unwrap();
        assert!(
            json.contains(expected_tag),
            "missing `{expected_tag}` in `{json}`"
        );
        let _: HostMsg = serde_json::from_str(&json).unwrap();
    }

    // Minimal Init JSON with omitted default fields deserializes cleanly.
    let minimal = r#"{"type":"init","model_dir":"/m","system_prompt":"","live_preview":false,"max_record_secs":60}"#;
    let parsed: HostMsg = serde_json::from_str(minimal).unwrap();
    match parsed {
        HostMsg::Init {
            session_id,
            output_style,
            prev_commit,
            ..
        } => {
            assert_eq!(session_id, 0);
            assert_eq!(output_style, VoiceOutputStyle::LightClean);
            assert!(prev_commit.is_empty());
        }
        other => panic!("unexpected variant: {other:?}"),
    }
}

#[test]
fn e2e_1740_protocol_worker_msg_all_7_variants_and_session_id_accessor() {
    let msgs = [
        (
            WorkerMsg::Loading { session_id: 11 },
            11,
            "\"type\":\"loading\"",
        ),
        (
            WorkerMsg::Ready {
                session_id: 12,
                native_written: true,
            },
            12,
            "\"type\":\"ready\"",
        ),
        (
            WorkerMsg::Partial {
                session_id: 13,
                text: "预览".into(),
                replace_prev: true,
            },
            13,
            "\"type\":\"partial\"",
        ),
        (
            WorkerMsg::CommitSegment {
                session_id: 14,
                text: "段落。".into(),
            },
            14,
            "\"type\":\"commit_segment\"",
        ),
        (
            WorkerMsg::Final {
                session_id: 15,
                text: "最终。".into(),
                replace_prev: false,
                noop: false,
                debug: Some(VoiceDebugTrace {
                    pass1_draft: "草稿".into(),
                    ..VoiceDebugTrace::default()
                }),
            },
            15,
            "\"type\":\"final\"",
        ),
        (
            WorkerMsg::LmRescueRequest {
                session_id: 16,
                request_id: 3,
                left_context: "上文".into(),
                draft: "草稿".into(),
                protect_terms: vec!["Chime".into()],
                time_budget_ms: 40,
            },
            16,
            "\"type\":\"lm_rescue_request\"",
        ),
        (
            WorkerMsg::Error {
                session_id: 17,
                message: "故障".into(),
            },
            17,
            "\"type\":\"error\"",
        ),
    ];
    for (msg, expected_sid, tag) in msgs {
        assert_eq!(msg.session_id(), expected_sid);
        let json = serde_json::to_string(&msg).unwrap();
        assert!(json.contains(tag), "missing {tag} in `{json}`");
        let back: WorkerMsg = serde_json::from_str(&json).unwrap();
        assert_eq!(back.session_id(), expected_sid);
    }

    // Omitted session_id defaults to 0.
    let err_default: WorkerMsg =
        serde_json::from_str(r#"{"type":"error","message":"io"}"#).unwrap();
    assert_eq!(err_default.session_id(), 0);
}

#[test]
fn e2e_1741_protocol_lm_rescue_rpc_request_and_response_defaults_and_full() {
    let req_min: VoiceLmRescueRpcRequest = serde_json::from_str(r#"{"draft":"测试"}"#).unwrap();
    assert_eq!(req_min.draft, "测试");
    assert!(req_min.left_context.is_empty());
    assert!(req_min.protect_terms.is_empty());
    assert_eq!(req_min.time_budget_ms, 0);

    let resp_full = VoiceLmRescueRpcResponse {
        rescued_draft: "已修正文本".into(),
        max_span_nll: 3.25,
        anomalous_spans: vec!["span1".into()],
        intra_entities: vec!["实体".into()],
        edits: vec!["误->正".into()],
        elapsed_ms: 19,
    };
    let json = serde_json::to_string(&resp_full).unwrap();
    let back: VoiceLmRescueRpcResponse = serde_json::from_str(&json).unwrap();
    assert_eq!(back, resp_full);
}

#[test]
fn e2e_1742_voice_output_style_all_aliases_and_serde_matrix() {
    assert_eq!(
        VoiceOutputStyle::from_config_str("raw"),
        VoiceOutputStyle::Raw
    );
    assert_eq!(
        VoiceOutputStyle::from_config_str("  RAW "),
        VoiceOutputStyle::Raw
    );
    assert_eq!(
        VoiceOutputStyle::from_config_str("written_polish"),
        VoiceOutputStyle::WrittenPolish
    );
    assert_eq!(
        VoiceOutputStyle::from_config_str("written"),
        VoiceOutputStyle::WrittenPolish
    );
    assert_eq!(
        VoiceOutputStyle::from_config_str("POLISH"),
        VoiceOutputStyle::WrittenPolish
    );
    assert_eq!(
        VoiceOutputStyle::from_config_str("light_clean"),
        VoiceOutputStyle::LightClean
    );
    assert_eq!(
        VoiceOutputStyle::from_config_str(""),
        VoiceOutputStyle::LightClean
    );
    assert_eq!(
        VoiceOutputStyle::from_config_str("bogus"),
        VoiceOutputStyle::LightClean
    );

    for (style, expected_json) in [
        (VoiceOutputStyle::Raw, "\"raw\""),
        (VoiceOutputStyle::LightClean, "\"light_clean\""),
        (VoiceOutputStyle::WrittenPolish, "\"written_polish\""),
    ] {
        let j = serde_json::to_string(&style).unwrap();
        assert_eq!(j, expected_json);
        let back: VoiceOutputStyle = serde_json::from_str(&j).unwrap();
        assert_eq!(back, style);
    }
}

#[test]
fn e2e_1743_dir_supports_unified_polish_config_boolean_matrix() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("missing");
    assert!(!dir_supports_unified_polish(&missing));

    // Only safetensors, no config JSON -> false.
    let d1 = dir.path().join("no_cfg");
    std::fs::create_dir(&d1).unwrap();
    std::fs::write(d1.join("rewrite_lora.safetensors"), b"weights").unwrap();
    assert!(!dir_supports_unified_polish(&d1));

    // Config JSON with supports_unified_polish: false -> false.
    let d2 = dir.path().join("false_cfg");
    std::fs::create_dir(&d2).unwrap();
    std::fs::write(d2.join("rewrite_lora.safetensors"), b"weights").unwrap();
    std::fs::write(
        d2.join("rewrite_lora_config.json"),
        r#"{"supports_unified_polish":false}"#,
    )
    .unwrap();
    assert!(!dir_supports_unified_polish(&d2));

    // Config JSON missing field -> false.
    let d3 = dir.path().join("empty_cfg");
    std::fs::create_dir(&d3).unwrap();
    std::fs::write(d3.join("rewrite_lora.safetensors"), b"weights").unwrap();
    std::fs::write(d3.join("rewrite_lora_config.json"), r#"{"rank":16}"#).unwrap();
    assert!(!dir_supports_unified_polish(&d3));

    // Both safetensors AND supports_unified_polish: true -> true!
    let d4 = dir.path().join("true_cfg");
    std::fs::create_dir(&d4).unwrap();
    std::fs::write(d4.join("rewrite_lora.safetensors"), b"weights").unwrap();
    std::fs::write(
        d4.join("rewrite_lora_config.json"),
        r#"{"supports_unified_polish":true}"#,
    )
    .unwrap();
    assert!(dir_supports_unified_polish(&d4));
}

#[test]
fn e2e_1744_voice_coordinator_mode_combinations_preview_timeout_rescuer() {
    let dir = tempfile::tempdir().unwrap();
    let coord = VoiceCoordinator::new();
    for timeout in [0_u64, 30, 180] {
        coord.set_idle_timeout_secs(timeout);
    }
    coord.set_lm_rescuer(Some(Arc::new(|req| {
        Some(VoiceLmRescueRpcResponse {
            rescued_draft: req.draft.clone(),
            ..VoiceLmRescueRpcResponse::default()
        })
    })));
    for style in [
        VoiceOutputStyle::Raw,
        VoiceOutputStyle::LightClean,
        VoiceOutputStyle::WrittenPolish,
    ] {
        for live_preview in [false, true] {
            let res = coord.start_session(StartSessionRequest {
                executable_path: dir.path().join("missing_bin"),
                model_dir: dir.path().join("missing_model"),
                system_prompt: "Chime".into(),
                prev_commit: String::new(),
                live_preview,
                max_record_secs: 60,
                output_style: style,
            });
            assert!(res.is_err());
            assert_eq!(coord.snapshot().state, VoiceState::Idle);
        }
    }
    coord.set_lm_rescuer(None);
    coord.shutdown_worker();
}

// ============================================================================
// Axis F: Full Lifecycle State, Multi-Utterance Session & Recovery Closure
// (E2E-1745..E2E-1760)
// ============================================================================

#[test]
fn e2e_1745_coordinator_missing_each_required_pack_file_recovers_to_idle() {
    let required = [
        "model.safetensors",
        "voice_config.json",
        "vocab.json",
        "merges.txt",
    ];
    let coord = VoiceCoordinator::new();
    let dir = tempfile::tempdir().unwrap();
    let exe = dir.path().join("dummy_exe");
    std::fs::write(&exe, b"#!/bin/sh\n").unwrap();

    for omitted in required {
        let pack = dir.path().join(format!("omit_{omitted}"));
        std::fs::create_dir(&pack).unwrap();
        for f in required {
            if f != omitted {
                std::fs::write(pack.join(f), b"{}").unwrap();
            }
        }
        let err = coord
            .start_session(StartSessionRequest {
                executable_path: exe.clone(),
                model_dir: pack,
                system_prompt: String::new(),
                prev_commit: String::new(),
                live_preview: true,
                max_record_secs: 60,
                output_style: VoiceOutputStyle::LightClean,
            })
            .unwrap_err();
        assert!(err.to_string().contains(omitted), "err=`{err}`");
        let snap = coord.snapshot();
        assert_eq!(snap.state, VoiceState::Idle);
        assert!(!snap.busy);
    }

    // All pack files present, but executable missing -> Err and Idle.
    let full_pack = dir.path().join("full_pack");
    std::fs::create_dir(&full_pack).unwrap();
    populate_dummy_pack(&full_pack);
    let err = coord
        .start_session(StartSessionRequest {
            executable_path: dir.path().join("no_such_bin"),
            model_dir: full_pack,
            system_prompt: String::new(),
            prev_commit: String::new(),
            live_preview: false,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::LightClean,
        })
        .unwrap_err();
    assert!(err.to_string().contains("no_such_bin"), "err=`{err}`");
    assert_eq!(coord.snapshot().state, VoiceState::Idle);
}

#[test]
fn e2e_1746_coordinator_live_mock_worker_happy_path_ready_partial_commit_final() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(
        dir.path(),
        "mock_happy.py",
        r#"
import json, struct, sys

def send(obj):
    data = json.dumps(obj).encode("utf-8")
    sys.stdout.buffer.write(struct.pack("<BI", 1, len(data)) + data)
    sys.stdout.buffer.flush()

sid = 0
sent_partial = False
while True:
    hdr = sys.stdin.buffer.read(5)
    if len(hdr) < 5:
        break
    tag, length = struct.unpack("<BI", hdr)
    payload = sys.stdin.buffer.read(length)
    if tag == 1:
        msg = json.loads(payload.decode("utf-8"))
        t = msg.get("type")
        if t == "init":
            sid = msg.get("session_id", 0)
            sent_partial = False
            send({"type": "loading", "session_id": sid})
            send({"type": "ready", "session_id": sid, "native_written": True})
        elif t == "flush":
            send({"type": "commit_segment", "session_id": sid, "text": "第一段提交。"})
            send({
                "type": "final",
                "session_id": sid,
                "text": "最终尾句。",
                "replace_prev": False,
                "noop": False,
                "debug": {"model_version": "mock-v1", "pass1_draft": "草稿", "audio_ms": 200}
            })
        elif t == "shutdown":
            break
    elif tag == 2 and not sent_partial:
        sent_partial = True
        send({"type": "partial", "session_id": sid, "text": "实时预览中", "replace_prev": False})
"#,
    );

    let coord = VoiceCoordinator::new();
    coord
        .start_session(StartSessionRequest {
            executable_path: worker,
            model_dir: dir.path().to_path_buf(),
            system_prompt: "Chime".into(),
            prev_commit: String::new(),
            live_preview: true,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::WrittenPolish,
        })
        .unwrap();

    assert!(wait_until(Duration::from_secs(3), || {
        let s = coord.snapshot();
        s.state == VoiceState::Recording && !s.loading_model && s.native_written && !s.busy
    }));

    coord.push_pcm(&vec![0.15_f32; 3200]); // 200ms audio
    assert!(wait_until(Duration::from_secs(3), || {
        let s = coord.snapshot();
        s.text == "实时预览中" && s.elapsed_ms == 200 && s.level > 0.0
    }));

    coord.stop();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Done
    }));

    let snap = coord.take_snapshot();
    assert_eq!(snap.state, VoiceState::Done);
    assert_eq!(snap.commit_chunks, vec!["第一段提交。"]);
    assert_eq!(snap.text, "最终尾句。");
    assert_eq!(snap.debug.as_ref().unwrap().model_version, "mock-v1");
    assert!(coord.take_snapshot().commit_chunks.is_empty());

    coord.end();
    assert_eq!(coord.snapshot().state, VoiceState::Idle);
    coord.shutdown_worker();
}

#[test]
fn e2e_1747_coordinator_live_mock_worker_cancel_discards_and_recovers() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(
        dir.path(),
        "mock_cancel.py",
        r#"
import json, struct, sys

def send(obj):
    data = json.dumps(obj).encode("utf-8")
    sys.stdout.buffer.write(struct.pack("<BI", 1, len(data)) + data)
    sys.stdout.buffer.flush()

sid = 0
while True:
    hdr = sys.stdin.buffer.read(5)
    if len(hdr) < 5:
        break
    tag, length = struct.unpack("<BI", hdr)
    payload = sys.stdin.buffer.read(length)
    if tag == 1:
        msg = json.loads(payload.decode("utf-8"))
        t = msg.get("type")
        if t == "init":
            sid = msg.get("session_id", 0)
            send({"type": "ready", "session_id": sid, "native_written": False})
            send({"type": "partial", "session_id": sid, "text": "未提交文本", "replace_prev": False})
        elif t == "flush":
            send({"type": "final", "session_id": sid, "text": "二次成功。", "replace_prev": False, "noop": False})
        elif t == "shutdown":
            break
"#,
    );

    let coord = VoiceCoordinator::new();
    let req = StartSessionRequest {
        executable_path: worker,
        model_dir: dir.path().to_path_buf(),
        system_prompt: String::new(),
        prev_commit: String::new(),
        live_preview: true,
        max_record_secs: 60,
        output_style: VoiceOutputStyle::LightClean,
    };

    coord.start_session(req.clone()).unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().text == "未提交文本"
    }));
    coord.cancel();
    let cancelled = coord.snapshot();
    assert_eq!(cancelled.state, VoiceState::Cancelled);
    assert!(cancelled.text.is_empty());
    assert!(!cancelled.busy);
    assert!((cancelled.level - 0.0).abs() < 1e-6);

    coord.end();
    assert_eq!(coord.snapshot().state, VoiceState::Idle);

    // Reuse warm worker for a second session and complete cleanly.
    coord.start_session(req).unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
    }));
    coord.stop();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Done && coord.snapshot().text == "二次成功。"
    }));
    coord.shutdown_worker();
}

#[test]
fn e2e_1748_coordinator_live_mock_worker_lm_rescue_rpc_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(
        dir.path(),
        "mock_lm_rpc.py",
        r#"
import json, struct, sys

def send(obj):
    data = json.dumps(obj).encode("utf-8")
    sys.stdout.buffer.write(struct.pack("<BI", 1, len(data)) + data)
    sys.stdout.buffer.flush()

sid = 0
while True:
    hdr = sys.stdin.buffer.read(5)
    if len(hdr) < 5:
        break
    tag, length = struct.unpack("<BI", hdr)
    payload = sys.stdin.buffer.read(length)
    if tag == 1:
        msg = json.loads(payload.decode("utf-8"))
        t = msg.get("type")
        if t == "init":
            sid = msg.get("session_id", 0)
            send({"type": "ready", "session_id": sid, "native_written": True})
        elif t == "flush":
            send({
                "type": "lm_rescue_request",
                "session_id": sid,
                "request_id": 42,
                "left_context": "上文",
                "draft": "原草稿",
                "protect_terms": ["Chime"],
                "time_budget_ms": 50
            })
        elif t == "lm_rescue_response":
            send({
                "type": "final",
                "session_id": sid,
                "text": msg.get("rescued_draft", ""),
                "replace_prev": False,
                "noop": False
            })
        elif t == "shutdown":
            break
"#,
    );

    let hits = Arc::new(AtomicUsize::new(0));
    let hits_cb = Arc::clone(&hits);
    let coord = VoiceCoordinator::new();
    coord.set_lm_rescuer(Some(Arc::new(move |req| {
        hits_cb.fetch_add(1, Ordering::SeqCst);
        assert_eq!(req.left_context, "上文");
        assert_eq!(req.draft, "原草稿");
        assert_eq!(req.protect_terms, vec!["Chime"]);
        Some(VoiceLmRescueRpcResponse {
            rescued_draft: "宿主机BI12L修正后。".into(),
            max_span_nll: 1.2,
            anomalous_spans: vec![],
            intra_entities: vec!["宿主机".into()],
            edits: vec!["原草稿->宿主机BI12L修正后。".into()],
            elapsed_ms: 8,
        })
    })));

    coord
        .start_session(StartSessionRequest {
            executable_path: worker,
            model_dir: dir.path().to_path_buf(),
            system_prompt: String::new(),
            prev_commit: String::new(),
            live_preview: false,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::WrittenPolish,
        })
        .unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
    }));
    coord.stop();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Done
    }));
    assert_eq!(hits.load(Ordering::SeqCst), 1);
    assert_eq!(coord.snapshot().text, "宿主机BI12L修正后。");
    coord.shutdown_worker();
}

#[test]
fn e2e_1749_coordinator_live_mock_worker_stale_session_id_ignored() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(
        dir.path(),
        "mock_stale.py",
        r#"
import json, struct, sys

def send(obj):
    data = json.dumps(obj).encode("utf-8")
    sys.stdout.buffer.write(struct.pack("<BI", 1, len(data)) + data)
    sys.stdout.buffer.flush()

sid = 0
while True:
    hdr = sys.stdin.buffer.read(5)
    if len(hdr) < 5:
        break
    tag, length = struct.unpack("<BI", hdr)
    payload = sys.stdin.buffer.read(length)
    if tag == 1:
        msg = json.loads(payload.decode("utf-8"))
        t = msg.get("type")
        if t == "init":
            sid = msg.get("session_id", 0)
            send({"type": "ready", "session_id": sid, "native_written": False})
            # Inject a stale final belonging to session_id + 999 -> must be ignored!
            send({"type": "final", "session_id": sid + 999, "text": "STALE_LEAK", "replace_prev": False, "noop": False})
            send({"type": "partial", "session_id": sid, "text": "当前会话有效", "replace_prev": False})
        elif t == "flush":
            send({"type": "final", "session_id": sid, "text": "正确提交。", "replace_prev": False, "noop": False})
        elif t == "shutdown":
            break
"#,
    );

    let coord = VoiceCoordinator::new();
    coord
        .start_session(StartSessionRequest {
            executable_path: worker,
            model_dir: dir.path().to_path_buf(),
            system_prompt: String::new(),
            prev_commit: String::new(),
            live_preview: true,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::LightClean,
        })
        .unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().text == "当前会话有效"
    }));
    // Stale final must NOT have flipped state to Done or leaked STALE_LEAK.
    assert_eq!(coord.snapshot().state, VoiceState::Recording);
    assert_ne!(coord.snapshot().text, "STALE_LEAK");

    coord.stop();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Done && coord.snapshot().text == "正确提交。"
    }));
    coord.shutdown_worker();
}

#[test]
fn e2e_1750_coordinator_live_mock_worker_replace_prev_and_noop_flags() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(
        dir.path(),
        "mock_flags.py",
        r#"
import json, struct, sys

def send(obj):
    data = json.dumps(obj).encode("utf-8")
    sys.stdout.buffer.write(struct.pack("<BI", 1, len(data)) + data)
    sys.stdout.buffer.flush()

sid = 0
turn = 0
while True:
    hdr = sys.stdin.buffer.read(5)
    if len(hdr) < 5:
        break
    tag, length = struct.unpack("<BI", hdr)
    payload = sys.stdin.buffer.read(length)
    if tag == 1:
        msg = json.loads(payload.decode("utf-8"))
        t = msg.get("type")
        if t == "init":
            sid = msg.get("session_id", 0)
            turn += 1
            send({"type": "ready", "session_id": sid, "native_written": True})
        elif t == "flush":
            if turn == 1:
                send({"type": "final", "session_id": sid, "text": "改写后的前句。", "replace_prev": True, "noop": False})
            else:
                send({"type": "final", "session_id": sid, "text": "", "replace_prev": False, "noop": True})
        elif t == "shutdown":
            break
"#,
    );

    let coord = VoiceCoordinator::new();
    let req = StartSessionRequest {
        executable_path: worker,
        model_dir: dir.path().to_path_buf(),
        system_prompt: String::new(),
        prev_commit: "原前句。".into(),
        live_preview: false,
        max_record_secs: 60,
        output_style: VoiceOutputStyle::WrittenPolish,
    };

    // Turn 1: replace_prev=true.
    coord.start_session(req.clone()).unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
    }));
    coord.stop();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Done
    }));
    let s1 = coord.snapshot();
    assert!(s1.replace_prev && !s1.noop && s1.text == "改写后的前句。");
    coord.end();

    // Turn 2: noop=true, replace_prev cleared.
    coord.start_session(req).unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
    }));
    coord.stop();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Done
    }));
    let s2 = coord.snapshot();
    assert!(s2.noop && !s2.replace_prev && s2.text.is_empty());
    coord.shutdown_worker();
}

#[test]
fn e2e_1751_coordinator_live_mock_worker_error_and_unexpected_exit_recovery() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let flag_file = dir.path().join("phase.txt");
    let worker = write_mock_worker(
        dir.path(),
        "mock_fault.py",
        &format!(
            r#"
import json, os, struct, sys

FLAG = {flag:?}

def send(obj):
    data = json.dumps(obj).encode("utf-8")
    sys.stdout.buffer.write(struct.pack("<BI", 1, len(data)) + data)
    sys.stdout.buffer.flush()

phase = open(FLAG).read().strip() if os.path.exists(FLAG) else "err"
sid = 0
while True:
    hdr = sys.stdin.buffer.read(5)
    if len(hdr) < 5:
        break
    tag, length = struct.unpack("<BI", hdr)
    payload = sys.stdin.buffer.read(length)
    if tag == 1:
        msg = json.loads(payload.decode("utf-8"))
        t = msg.get("type")
        if t == "init":
            sid = msg.get("session_id", 0)
            if phase == "err":
                send({{"type": "error", "session_id": sid, "message": "synthetic metal fault"}})
            elif phase == "crash":
                sys.exit(1)
            else:
                send({{"type": "ready", "session_id": sid, "native_written": False}})
        elif t == "flush":
            send({{"type": "final", "session_id": sid, "text": "恢复正常。", "replace_prev": False, "noop": False}})
        elif t == "shutdown":
            break
"#,
            flag = flag_file.to_string_lossy()
        ),
    );

    let coord = VoiceCoordinator::new();
    let req = StartSessionRequest {
        executable_path: worker,
        model_dir: dir.path().to_path_buf(),
        system_prompt: String::new(),
        prev_commit: String::new(),
        live_preview: false,
        max_record_secs: 60,
        output_style: VoiceOutputStyle::LightClean,
    };

    // Phase 1: worker emits structured Error.
    std::fs::write(&flag_file, "err").unwrap();
    coord.start_session(req.clone()).unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Done
    }));
    assert_eq!(
        coord.snapshot().error.as_deref(),
        Some("synthetic metal fault")
    );
    coord.shutdown_worker();
    coord.end();

    // Phase 2: worker crashes abruptly -> host detects EOF and recovers cleanly.
    std::fs::write(&flag_file, "crash").unwrap();
    coord.start_session(req.clone()).unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Done && coord.snapshot().error.is_some()
    }));
    coord.end();

    // Phase 3: fresh respawn succeeds.
    std::fs::write(&flag_file, "ok").unwrap();
    coord.start_session(req).unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
    }));
    coord.stop();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Done && coord.snapshot().text == "恢复正常。"
    }));
    coord.shutdown_worker();
}

#[test]
fn e2e_1752_coordinator_max_record_secs_limit_reached_auto_flushes() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(
        dir.path(),
        "mock_limit.py",
        r#"
import json, struct, sys

def send(obj):
    data = json.dumps(obj).encode("utf-8")
    sys.stdout.buffer.write(struct.pack("<BI", 1, len(data)) + data)
    sys.stdout.buffer.flush()

sid = 0
while True:
    hdr = sys.stdin.buffer.read(5)
    if len(hdr) < 5:
        break
    tag, length = struct.unpack("<BI", hdr)
    payload = sys.stdin.buffer.read(length)
    if tag == 1:
        msg = json.loads(payload.decode("utf-8"))
        t = msg.get("type")
        if t == "init":
            sid = msg.get("session_id", 0)
            send({"type": "ready", "session_id": sid, "native_written": False})
        elif t == "flush":
            send({"type": "final", "session_id": sid, "text": "达到上限自动提交。", "replace_prev": False, "noop": False})
        elif t == "shutdown":
            break
"#,
    );

    let coord = VoiceCoordinator::new();
    coord
        .start_session(StartSessionRequest {
            executable_path: worker,
            model_dir: dir.path().to_path_buf(),
            system_prompt: String::new(),
            prev_commit: String::new(),
            live_preview: false,
            max_record_secs: 1, // clamped to minimum 10s = 160,000 samples
            output_style: VoiceOutputStyle::LightClean,
        })
        .unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
    }));

    // Push 10.5 seconds of PCM -> hits 10s limit and auto-flushes!
    coord.push_pcm(&vec![0.05_f32; SAMPLE_RATE * 10 + 8000]);
    let after_push = coord.snapshot();
    assert!(after_push.limit_reached);
    assert_eq!(after_push.elapsed_ms, 10_000);
    assert!(matches!(
        after_push.state,
        VoiceState::Finishing | VoiceState::Done
    ));

    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Done && coord.snapshot().text == "达到上限自动提交。"
    }));
    coord.shutdown_worker();
}

#[test]
fn e2e_1753_coordinator_shutdown_worker_and_reuse_across_cycles() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(
        dir.path(),
        "mock_reuse.py",
        r#"
import json, os, struct, sys

def send(obj):
    data = json.dumps(obj).encode("utf-8")
    sys.stdout.buffer.write(struct.pack("<BI", 1, len(data)) + data)
    sys.stdout.buffer.flush()

sid = 0
pid_str = str(os.getpid())
while True:
    hdr = sys.stdin.buffer.read(5)
    if len(hdr) < 5:
        break
    tag, length = struct.unpack("<BI", hdr)
    payload = sys.stdin.buffer.read(length)
    if tag == 1:
        msg = json.loads(payload.decode("utf-8"))
        t = msg.get("type")
        if t == "init":
            sid = msg.get("session_id", 0)
            send({"type": "ready", "session_id": sid, "native_written": False})
        elif t == "flush":
            send({"type": "final", "session_id": sid, "text": pid_str, "replace_prev": False, "noop": False})
        elif t == "shutdown":
            break
"#,
    );

    let coord = VoiceCoordinator::new();
    let req = StartSessionRequest {
        executable_path: worker,
        model_dir: dir.path().to_path_buf(),
        system_prompt: String::new(),
        prev_commit: String::new(),
        live_preview: false,
        max_record_secs: 60,
        output_style: VoiceOutputStyle::LightClean,
    };

    coord.start_session(req.clone()).unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
    }));
    coord.stop();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Done
    }));
    let pid1 = coord.snapshot().text;
    assert!(!pid1.is_empty());

    // Explicit shutdown terminates worker; next session must spawn a fresh PID.
    coord.shutdown_worker();
    coord.end();

    coord.start_session(req).unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Recording && !coord.snapshot().loading_model
    }));
    coord.stop();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().state == VoiceState::Done
    }));
    let pid2 = coord.snapshot().text;
    assert!(!pid2.is_empty());
    assert_ne!(
        pid1, pid2,
        "shutdown_worker must tear down old worker and respawn"
    );
    coord.shutdown_worker();
}

#[test]
fn e2e_1754_coordinator_take_snapshot_drains_commit_chunks_exactly_once() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(
        dir.path(),
        "mock_chunks.py",
        r#"
import json, struct, sys

def send(obj):
    data = json.dumps(obj).encode("utf-8")
    sys.stdout.buffer.write(struct.pack("<BI", 1, len(data)) + data)
    sys.stdout.buffer.flush()

sid = 0
while True:
    hdr = sys.stdin.buffer.read(5)
    if len(hdr) < 5:
        break
    tag, length = struct.unpack("<BI", hdr)
    payload = sys.stdin.buffer.read(length)
    if tag == 1:
        msg = json.loads(payload.decode("utf-8"))
        t = msg.get("type")
        if t == "init":
            sid = msg.get("session_id", 0)
            send({"type": "ready", "session_id": sid, "native_written": False})
            send({"type": "commit_segment", "session_id": sid, "text": "段一。"})
            send({"type": "commit_segment", "session_id": sid, "text": "段二。"})
        elif t == "shutdown":
            break
"#,
    );

    let coord = VoiceCoordinator::new();
    coord
        .start_session(StartSessionRequest {
            executable_path: worker,
            model_dir: dir.path().to_path_buf(),
            system_prompt: String::new(),
            prev_commit: String::new(),
            live_preview: true,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::LightClean,
        })
        .unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        coord.snapshot().commit_chunks.len() == 2
    }));

    // Peek via snapshot() does NOT drain.
    assert_eq!(coord.snapshot().commit_chunks, vec!["段一。", "段二。"]);
    // First take_snapshot() drains both chunks atomically.
    assert_eq!(
        coord.take_snapshot().commit_chunks,
        vec!["段一。", "段二。"]
    );
    // Second take_snapshot() sees empty chunks.
    assert!(coord.take_snapshot().commit_chunks.is_empty());
    coord.shutdown_worker();
}

#[test]
fn e2e_1755_qwen3_tokenizer_asr_prompt_and_chat_prompt_special_token_lifecycle() {
    let dir = tempfile::tempdir().unwrap();
    let enc = chime_metal::build_gpt2_byte_encoder();
    let mut vocab = serde_json::Map::new();
    for (b, ch) in enc.iter().enumerate() {
        vocab.insert(ch.to_string(), serde_json::Value::from(b));
    }
    std::fs::write(
        dir.path().join("vocab.json"),
        serde_json::to_vec(&vocab).unwrap(),
    )
    .unwrap();
    std::fs::write(dir.path().join("merges.txt"), "#version: 0.2\n").unwrap();
    // Remap special tokens in tokenizer_config.json (pruned vocabulary simulation).
    let tok_cfg = serde_json::json!({
        "added_tokens_decoder": {
            "500": {"content": "<|im_start|>"},
            "501": {"content": "<|im_end|>"},
            "502": {"content": "<|audio_start|>"},
            "503": {"content": "<|audio_end|>"},
            "504": {"content": "<asr_text>"}
        }
    });
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        serde_json::to_vec(&tok_cfg).unwrap(),
    )
    .unwrap();

    let tok = Qwen3Tokenizer::from_dir(dir.path()).unwrap();
    assert_eq!(tok.special_id("<|im_start|>"), Some(500));
    assert_eq!(tok.special_id("<|audio_end|>"), Some(503));
    assert_eq!(tok.special_id("<asr_text>"), Some(504));

    let (pre, post) = tok.build_asr_prompt_parts("Chime, Metal");
    assert_eq!(pre[0], 500);
    assert_eq!(*pre.last().unwrap(), 502);
    assert_eq!(post[0], 503);
    assert_eq!(post[1], 501);

    let chat = tok.build_chat_prompt_ids("mode: deliver", "测试草稿");
    assert_eq!(chat.iter().filter(|&&id| id == 500).count(), 3);
    assert_eq!(chat.iter().filter(|&&id| id == 501).count(), 2);
    let decoded = tok.decode_raw(&chat);
    assert!(decoded.contains("mode: deliver") && decoded.contains("测试草稿"));

    // `<asr_text>` is preserved by decode_raw while other special tokens are stripped.
    let mut seq = tok.encode_plain("language Chinese");
    seq.push(504);
    seq.extend(tok.encode_plain("你好"));
    seq.push(501);
    assert_eq!(tok.decode_raw(&seq), "language Chinese<asr_text>你好");
}

#[test]
fn e2e_1756_qwen3_tokenizer_encode_decode_roundtrip_multiline_code_and_cjk() {
    let dir = tempfile::tempdir().unwrap();
    let tok = syn_tok(dir.path());
    let samples = [
        "fn main() {\n    println!(\"你好 Chime 0.45\");\n}",
        "{\"type\":\"final\",\"text\":\"完成！\"}",
        "中英混排 123.45 + 🦀🚀",
    ];
    for s in samples {
        let ids = tok.encode_plain(s);
        assert_eq!(tok.decode_raw(&ids), s);
    }
}

#[test]
fn e2e_1757_edit_tagger_full_pipeline_split_tag_reconstruct_and_polish() {
    let atoms = split_edit_atoms("呃，在a一百上跑post mortem分析");
    // [呃, ，, 在, a, 一, 百, 上, 跑, post, mortem, 分, 析]
    let mut acts = vec![0; atoms.len()];
    acts[0] = 1; // DEL 呃
    acts[1] = 1; // DEL ，
    acts[3] = 2; // SUB_B a
    acts[4] = 3; // SUB_I 一
    acts[5] = 3; // SUB_I 百
    acts[8] = 2; // SUB_B post
    acts[9] = 3; // SUB_I mortem
    let mut pncs = vec![0; atoms.len()];
    *pncs.last_mut().unwrap() = 2; // trailing `。`
    let mut ptrs = vec![-1; atoms.len()];
    ptrs[3] = 0; // A100
    ptrs[8] = 1; // postmortem
    let ents = vec!["A100".to_string(), "postmortem".to_string()];

    let rec = reconstruct_from_tags(&atoms, &acts, &pncs, &ptrs, &ents);
    assert_eq!(rec, "在A100上跑postmortem分析。");

    let final_out = finalize_voice_deterministic(
        &PhoneticMemoryIndex::default(),
        &PackDictRag::default(),
        &PersonalConfusionGraph::default(),
        None,
        &[],
        &rec,
    );
    assert_eq!(final_out, "在A100上跑postmortem分析。");
}

#[test]
fn e2e_1758_finalize_voice_deterministic_full_stage_b_and_c_chain() {
    let dir = tempfile::tempdir().unwrap();
    let pack_path = dir.path().join("stage_b.imedict");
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

    let mem = PhoneticMemoryIndex::from_terms(["第一性原理"]);
    let pack = PackDictRag::from_paths(&[&pack_path]);
    let conf = PersonalConfusionGraph::from_entries(vec![PersonalConfusionEntry {
        slip_norm: "哭得".into(),
        slip_raw: "哭得".into(),
        canonical: "CUDA".into(),
        context_tags: String::new(),
        confirm_count: 3,
        confidence: 0.95,
        last_seen_secs: 1_750_000_000,
        enabled: true,
        source: "manual".into(),
    }]);
    let dict = syn_en_dict();

    let raw = "今 天 um, 坚持地性原理，在哭得上用 PITOTCH improove 并且背诵我是焦杨军是柳，。";
    let out = finalize_voice_deterministic(&mem, &pack, &conf, Some(&dict), &[], raw);
    assert!(
        out.contains("今天"),
        "CJK inter-char space not stripped: `{out}`"
    );
    assert!(
        !out.contains("um"),
        "residual EN filler not stripped: `{out}`"
    );
    assert!(
        out.contains("第一性原理"),
        "dropped syllable not repaired: `{out}`"
    );
    assert!(out.contains("CUDA"), "confusion not repaired: `{out}`");
    assert!(out.contains("PyTorch"), "domain OOV not repaired: `{out}`");
    assert!(
        out.contains("improve"),
        "doubled typo not repaired: `{out}`"
    );
    assert!(
        out.contains("我失骄杨君失柳"),
        "pack verse not repaired: `{out}`"
    );
    assert!(!out.contains("，。"), "double punct not collapsed: `{out}`");
}

#[test]
fn e2e_1759_voice_debug_trace_provenance_lifecycle_and_stage_trace_json() {
    let stage = serde_json::json!({
        "post_guard": "测试文本。",
        "guard_reason": "ok",
        "scaffold_changed": false,
        "worker_final": "测试文本。"
    });
    let msg = WorkerMsg::Final {
        session_id: 9,
        text: "测试文本。".into(),
        replace_prev: false,
        noop: false,
        debug: Some(VoiceDebugTrace {
            pass1_draft: "呃测试文本".into(),
            rag_terms: vec!["Chime".into(), "Metal".into()],
            pass2_raw: "[APPEND] 测试文本。".into(),
            noop_guarded: false,
            pass1_ms: 65,
            pass2_ms: 28,
            audio_ms: 1450,
            wav_path: Some("/tmp/debug_001.wav".into()),
            model_version: "wave11-a8e8d4@abc123".into(),
            stage_trace: stage.to_string(),
        }),
    };
    let wire = serde_json::to_string(&msg).unwrap();
    let decoded: WorkerMsg = serde_json::from_str(&wire).unwrap();
    match decoded {
        WorkerMsg::Final {
            debug: Some(trace), ..
        } => {
            assert_eq!(trace.model_version, "wave11-a8e8d4@abc123");
            assert_eq!(trace.rag_terms, vec!["Chime", "Metal"]);
            let inner: serde_json::Value = serde_json::from_str(&trace.stage_trace).unwrap();
            assert_eq!(inner["guard_reason"], "ok");
        }
        other => panic!("unexpected: {other:?}"),
    }
}

#[test]
fn e2e_1760_voice_coordinator_idle_push_stop_cancel_end_reentrant_closure() {
    let coord = VoiceCoordinator::new();
    coord.push_pcm(&[0.2_f32; 640]);
    coord.stop();
    coord.cancel();
    coord.end();
    coord.set_idle_timeout_secs(0);
    coord.set_idle_timeout_secs(60);
    coord.set_lm_rescuer(None);
    coord.shutdown_worker();
    let snap = coord.take_snapshot();
    assert_eq!(snap, VoiceSnapshot::default());
}

// ============================================================================
// Axis G: Differential, Algebraic & Metamorphic Oracle Verification
// (E2E-1761..E2E-1776)
// ============================================================================

#[test]
fn e2e_1761_polish_voice_transcript_strict_idempotency_both_pangu_modes() {
    let inputs = [
        "呃，今天用Rust和Metal测试，。",
        "Hello，world。Really？Yes！",
        "那你看一下 fast build，clean test 结束。",
        "um, we should ship v0.45.0 today.",
        "他经常呃逆，额头很烫。",
        "   ",
    ];
    for style in [
        VoiceOutputStyle::Raw,
        VoiceOutputStyle::LightClean,
        VoiceOutputStyle::WrittenPolish,
    ] {
        for pangu in [false, true] {
            for s in inputs {
                let once = polish_voice_transcript(s, style, pangu);
                let twice = polish_voice_transcript(&once, style, pangu);
                assert_eq!(
                    once, twice,
                    "not idempotent for style={style:?} pangu={pangu} on `{s}`"
                );
            }
        }
    }
}

#[test]
fn e2e_1762_finalize_voice_deterministic_strict_idempotency_with_all_indices() {
    let dir = tempfile::tempdir().unwrap();
    let pack_path = dir.path().join("fin_idemp.imedict");
    let mut lex = Lexicon::new();
    lex.insert_english_term("PyTorch", -2.5, true);
    CompiledDictBuilder::from_lexicon(&lex)
        .write_to_file(&pack_path)
        .unwrap();

    let mem = PhoneticMemoryIndex::from_terms(["第一性原理", "ToBFM"]);
    let pack = PackDictRag::from_paths(&[&pack_path]);
    let conf = PersonalConfusionGraph::from_entries(vec![PersonalConfusionEntry {
        slip_norm: "哭得".into(),
        slip_raw: "哭得".into(),
        canonical: "CUDA".into(),
        context_tags: String::new(),
        confirm_count: 3,
        confidence: 0.95,
        last_seen_secs: 1_750_000_000,
        enabled: true,
        source: "manual".into(),
    }]);
    let dict = syn_en_dict();

    for s in [
        "坚持地性原理在哭得和 PITOTCH 上 improove 效果，。",
        "To B F M um, Hello，world。",
        "纯净文本没有任何问题。",
        "",
    ] {
        let once = finalize_voice_deterministic(&mem, &pack, &conf, Some(&dict), &[], s);
        let twice = finalize_voice_deterministic(&mem, &pack, &conf, Some(&dict), &[], &once);
        assert_eq!(
            once, twice,
            "finalize_voice_deterministic not idempotent on `{s}`"
        );
    }
}

#[test]
fn e2e_1763_parse_asr_output_idempotency_and_language_none_absorbing_element() {
    // language None (case-insensitive) always absorbs even non-empty trailing text to "".
    for none_raw in [
        "language None<asr_text>",
        "language None<asr_text>幻觉回声",
        "language NONE<asr_text>noise",
    ] {
        assert_eq!(parse_asr_output(none_raw), (None, String::new()));
    }
    for s in [
        "language Chinese<asr_text>你好世界。",
        "language English<asr_text>Ship it.",
        "<asr_text>无语言头",
        "直接文本",
    ] {
        let (_, once) = parse_asr_output(s);
        let (_, twice) = parse_asr_output(&once);
        assert_eq!(once, twice);
    }
}

#[test]
fn e2e_1764_repair_doubled_letter_english_typos_idempotency_and_monotone_len() {
    let dict = syn_en_dict();
    for s in [
        "improove commmit differrent",
        "book hello apple class tool follow screen google",
        "Improove v0.45 my_improove",
        "混合 improove 中文 123",
    ] {
        let once = repair_doubled_letter_english_typos(s, &dict, &[]);
        let twice = repair_doubled_letter_english_typos(&once, &dict, &[]);
        assert_eq!(once, twice);
        assert!(once.len() <= s.len());
    }
}

#[test]
fn e2e_1765_clean_transcript_monotonic_non_expansion_and_raw_identity() {
    for s in [
        "呃，那个，我们开始。",
        "um, uh, hello world.",
        "那你看看，嗯，可以吗？",
        "   前后空白   ",
        "纯中文无需改动。",
    ] {
        assert_eq!(
            clean_transcript_with_style(s, VoiceOutputStyle::Raw),
            s.trim()
        );
        assert!(clean_transcript(s).len() <= s.len());
    }
}

#[test]
fn e2e_1766_reconstruct_from_tags_all_keep_identity_on_cjk_and_spaced_ascii() {
    for src in ["我们今天完成全部回归测试。", "Hello Rust 2026"] {
        let atoms = split_edit_atoms(src);
        let out = reconstruct_from_tags(
            &atoms,
            &vec![0; atoms.len()],
            &vec![0; atoms.len()],
            &vec![-1; atoms.len()],
            &[],
        );
        assert_eq!(out, src);
    }
}

#[test]
fn e2e_1767_reconstruct_from_tags_all_delete_empty_oracle_across_scripts() {
    for src in ["呃那个就是说", "Hello Rust 123!", "🦀🔥测试。", "，。？！"] {
        let atoms = split_edit_atoms(src);
        let out = reconstruct_from_tags(
            &atoms,
            &vec![1; atoms.len()],
            &vec![2; atoms.len()],
            &vec![0; atoms.len()],
            &["Entity".to_string()],
        );
        assert_eq!(out, "", "all-DEL must yield empty string on `{src}`");
    }
}

#[test]
fn e2e_1768_reconstruct_from_tags_no_adjacent_duplicate_punct_invariant() {
    let puncts = ["，", "。", "？", "！", "、", "；"];
    for p1 in puncts {
        for p2 in puncts {
            let input = format!("前{p1}{p2}后");
            let atoms = split_edit_atoms(&input);
            let out = reconstruct_from_tags(
                &atoms,
                &vec![0; atoms.len()],
                &vec![0; atoms.len()],
                &vec![-1; atoms.len()],
                &[],
            );
            // Output must have exact length 3 chars: `前` + single winning punct + `后`.
            assert_eq!(
                out.chars().count(),
                3,
                "adjacent punct `{p1}{p2}` failed to collapse: `{out}`"
            );
        }
    }
}

#[test]
fn e2e_1769_protocol_host_msg_lossless_serde_roundtrip_every_variant() {
    let init_json = serde_json::to_value(HostMsg::Init {
        session_id: 99,
        model_dir: "/a/b".into(),
        system_prompt: "prompt".into(),
        live_preview: true,
        max_record_secs: 300,
        output_style: VoiceOutputStyle::WrittenPolish,
        prev_commit: "prev".into(),
    })
    .unwrap();
    let init_back: HostMsg = serde_json::from_value(init_json.clone()).unwrap();
    assert_eq!(serde_json::to_value(init_back).unwrap(), init_json);

    for msg in [
        HostMsg::Flush,
        HostMsg::Cancel,
        HostMsg::SetIdleTimeout {
            idle_timeout_secs: 45,
        },
        HostMsg::LmRescueResponse {
            session_id: 5,
            request_id: 6,
            rescued_draft: "r".into(),
            max_span_nll: 1.5,
            anomalous_spans: vec!["a".into()],
            intra_entities: vec!["e".into()],
            edits: vec!["x->y".into()],
            elapsed_ms: 12,
        },
        HostMsg::Shutdown,
    ] {
        let v1 = serde_json::to_value(&msg).unwrap();
        let back: HostMsg = serde_json::from_value(v1.clone()).unwrap();
        assert_eq!(serde_json::to_value(back).unwrap(), v1);
    }
}

#[test]
fn e2e_1770_protocol_worker_msg_lossless_serde_roundtrip_every_variant() {
    let all = [
        WorkerMsg::Loading { session_id: 1 },
        WorkerMsg::Ready {
            session_id: 2,
            native_written: true,
        },
        WorkerMsg::Partial {
            session_id: 3,
            text: "p".into(),
            replace_prev: true,
        },
        WorkerMsg::CommitSegment {
            session_id: 4,
            text: "c".into(),
        },
        WorkerMsg::Final {
            session_id: 5,
            text: "f".into(),
            replace_prev: true,
            noop: false,
            debug: Some(VoiceDebugTrace {
                pass1_draft: "d".into(),
                rag_terms: vec!["t".into()],
                pass2_raw: "[APPEND] f".into(),
                noop_guarded: true,
                pass1_ms: 10,
                pass2_ms: 20,
                audio_ms: 300,
                wav_path: Some("/w.wav".into()),
                model_version: "v1".into(),
                stage_trace: "{}".into(),
            }),
        },
        WorkerMsg::LmRescueRequest {
            session_id: 6,
            request_id: 7,
            left_context: "l".into(),
            draft: "d".into(),
            protect_terms: vec!["k".into()],
            time_budget_ms: 30,
        },
        WorkerMsg::Error {
            session_id: 8,
            message: "m".into(),
        },
    ];
    for msg in all {
        let v1 = serde_json::to_value(&msg).unwrap();
        let back: WorkerMsg = serde_json::from_value(v1.clone()).unwrap();
        assert_eq!(serde_json::to_value(back).unwrap(), v1);
    }
}

#[test]
fn e2e_1771_qwen3_tokenizer_asr_prompt_suffix_invariant_across_system_prompts() {
    let dir = tempfile::tempdir().unwrap();
    let tok = syn_tok(dir.path());
    let (pre_empty, suf_empty) = tok.build_asr_prompt_parts("");
    let (pre_short, suf_short) = tok.build_asr_prompt_parts("Rust");
    let (pre_padded, suf_padded) = tok.build_asr_prompt_parts("  Rust  ");
    let (pre_long, suf_long) = tok.build_asr_prompt_parts("Rust, Metal, Kubernetes, Chime");

    assert_eq!(suf_empty, suf_short);
    assert_eq!(suf_short, suf_padded);
    assert_eq!(suf_padded, suf_long);
    assert_eq!(pre_short, pre_padded);
    assert!(pre_empty.len() < pre_short.len());
    assert!(pre_short.len() < pre_long.len());
}

#[test]
fn e2e_1772_qwen3_tokenizer_chat_prompt_structure_oracle() {
    let dir = tempfile::tempdir().unwrap();
    let tok = syn_tok(dir.path());
    let ids = tok.build_chat_prompt_ids("mode: deliver", "你好世界");
    assert_eq!(ids.iter().filter(|&&id| id == 151_644).count(), 3);
    assert_eq!(ids.iter().filter(|&&id| id == 151_645).count(), 2);
    assert_eq!(
        tok.decode_raw(&ids),
        "system\nmode: deliver\nuser\n你好世界\nassistant\n"
    );
}

#[test]
fn e2e_1773_split_edit_atoms_whitespace_invariance_oracle() {
    let a = split_edit_atoms("使用 Rust 1.85 测试。");
    let b = split_edit_atoms("  使用\t\tRust\n\n  1.85   测试。  ");
    assert_eq!(a, b);
}

#[test]
fn e2e_1774_voice_snapshot_default_serializes_clean_json_schema() {
    let v = serde_json::to_value(VoiceSnapshot::default()).unwrap();
    assert_eq!(v["state"], "idle");
    assert_eq!(v["busy"], false);
    assert_eq!(v["loading_model"], false);
    assert_eq!(v["limit_reached"], false);
    assert_eq!(v["replace_prev"], false);
    assert_eq!(v["noop"], false);
    assert_eq!(v["commit_chunks"].as_array().unwrap().len(), 0);
}

#[test]
fn e2e_1775_preview_gpu_cooldown_piecewise_bounds_oracle() {
    for ms in [0_u64, 10, 50, 300, 2000] {
        assert_eq!(
            preview_gpu_cooldown(SAMPLE_RATE * 7, Duration::from_millis(ms)),
            Duration::from_millis(35)
        );
    }
    assert_eq!(
        preview_gpu_cooldown(SAMPLE_RATE * 8, Duration::from_millis(10)),
        Duration::from_millis(60)
    );
    assert_eq!(
        preview_gpu_cooldown(SAMPLE_RATE * 8, Duration::from_millis(250)),
        Duration::from_millis(250)
    );
    assert_eq!(
        preview_gpu_cooldown(SAMPLE_RATE * 20, Duration::from_millis(5000)),
        Duration::from_millis(480)
    );
}

#[test]
fn e2e_1776_ends_with_terminal_sentence_punct_differential_oracle() {
    for yes in [
        "完了。",
        "对吗？",
        "太棒了！",
        "Done.",
        "Really?",
        "Yes!",
        "「好了。」",
        "(ok!)",
    ] {
        assert!(
            ends_with_terminal_sentence_punct(yes),
            "expected true on `{yes}`"
        );
    }
    for no in ["v0.32", "3.14", "逗号，", "未完成", "", "   ", "123."] {
        assert!(
            !ends_with_terminal_sentence_punct(no),
            "expected false on `{no}`"
        );
    }
}

// ============================================================================
// Axis H: Fault Injection, Protocol Attacks, Malformed Payloads & Concurrency Torture
// (E2E-1777..E2E-1792)
// ============================================================================

#[test]
fn e2e_1777_protocol_malformed_truncated_and_unknown_tag_json_rejected() {
    let bad_payloads = [
        "",
        "{",
        "null",
        "[]",
        r#"{"type":"unknown_cmd"}"#,
        r#"{"type":"init"}"#,
        r#"{"type":"set_idle_timeout","idle_timeout_secs":"not_a_number"}"#,
        r#"{"type":"final","text":12345}"#,
    ];
    for p in bad_payloads {
        assert!(
            serde_json::from_str::<HostMsg>(p).is_err(),
            "HostMsg accepted `{p}`"
        );
        assert!(
            serde_json::from_str::<WorkerMsg>(p).is_err(),
            "WorkerMsg accepted `{p}`"
        );
    }
}

#[test]
fn e2e_1778_protocol_huge_1mb_transcript_frame_serde_roundtrip() {
    let huge = "离线语音长文本稳定性验证。".repeat(25_000);
    assert!(huge.len() > 900_000);
    let msg = WorkerMsg::Final {
        session_id: 77,
        text: huge.clone(),
        replace_prev: false,
        noop: false,
        debug: None,
    };
    let wire = serde_json::to_string(&msg).unwrap();
    let back: WorkerMsg = serde_json::from_str(&wire).unwrap();
    match back {
        WorkerMsg::Final {
            session_id, text, ..
        } => {
            assert_eq!(session_id, 77);
            assert_eq!(text.len(), huge.len());
        }
        other => panic!("unexpected: {other:?}"),
    }
}

#[test]
fn e2e_1779_qwen3_tokenizer_oob_negative_and_min_max_token_ids() {
    let dir = tempfile::tempdir().unwrap();
    let tok = syn_tok(dir.path());
    let mut ids = vec![i32::MIN, -999, -1, 151_643, 151_644, 151_704];
    ids.extend(tok.encode_plain("OK"));
    ids.extend([999_999, i32::MAX]);
    let decoded = tok.decode_raw(&ids);
    assert_eq!(decoded, "<asr_text>OK");
}

#[test]
fn e2e_1780_qwen3_tokenizer_corrupt_vocab_and_missing_merges_err() {
    let dir = tempfile::tempdir().unwrap();
    // Corrupt vocab.json -> Err.
    let d_bad = dir.path().join("bad_vocab");
    std::fs::create_dir(&d_bad).unwrap();
    std::fs::write(d_bad.join("vocab.json"), b"{corrupt").unwrap();
    std::fs::write(d_bad.join("merges.txt"), "#version: 0.2\n").unwrap();
    assert!(Qwen3Tokenizer::from_dir(&d_bad).is_err());

    // Missing merges.txt -> Err.
    let d_nomerge = dir.path().join("no_merges");
    std::fs::create_dir(&d_nomerge).unwrap();
    std::fs::write(d_nomerge.join("vocab.json"), b"{}").unwrap();
    assert!(Qwen3Tokenizer::from_dir(&d_nomerge).is_err());

    // Corrupt optional tokenizer_config.json still loads cleanly using default special IDs.
    let d_bad_cfg = dir.path().join("bad_tok_cfg");
    std::fs::create_dir(&d_bad_cfg).unwrap();
    let enc = chime_metal::build_gpt2_byte_encoder();
    let mut vocab = serde_json::Map::new();
    for (b, ch) in enc.iter().enumerate() {
        vocab.insert(ch.to_string(), serde_json::Value::from(b));
    }
    std::fs::write(
        d_bad_cfg.join("vocab.json"),
        serde_json::to_vec(&vocab).unwrap(),
    )
    .unwrap();
    std::fs::write(d_bad_cfg.join("merges.txt"), "#version: 0.2\n").unwrap();
    std::fs::write(d_bad_cfg.join("tokenizer_config.json"), b"NOT JSON").unwrap();
    let tok = Qwen3Tokenizer::from_dir(&d_bad_cfg).unwrap();
    assert_eq!(tok.special_id("<|im_start|>"), Some(151_644));
}

#[test]
fn e2e_1781_reconstruct_from_tags_mismatched_lengths_and_extreme_indices() {
    let atoms = split_edit_atoms("今天测试边界条件");
    let out = reconstruct_from_tags(
        &atoms,
        &[i32::MIN, 0, 2, 3, i32::MAX],
        &[i32::MIN, i32::MAX, -1, 999],
        &[i32::MIN, i32::MAX, -100],
        &[],
    );
    assert!(!out.is_empty());
    assert!(out.len() <= 128);
}

#[test]
fn e2e_1782_reconstruct_from_tags_orphan_sub_i_and_ungrounded_attacks() {
    let atoms = split_edit_atoms("保留原有文字");
    // Orphan ACT_SUB_I (3) without preceding active SUB_B must keep original atoms instead of
    // dropping!
    let out_orphan = reconstruct_from_tags(&atoms, &[3, 3, 0, 0, 0, 0], &[0; 6], &[-1; 6], &[]);
    assert_eq!(out_orphan, "保留原有文字");

    // OOB entity pointer (999) on SUB_B + SUB_I falls back cleanly to original atoms.
    let out_oob = reconstruct_from_tags(
        &atoms,
        &[2, 3, 0, 0, 0, 0],
        &[0; 6],
        &[999, -1, -1, -1, -1, -1],
        &["唯一实体".to_string()],
    );
    assert_eq!(out_oob, "保留原有文字");
}

#[test]
fn e2e_1783_coordinator_160k_pcm_bursts_while_idle_and_cancelling() {
    let coord = VoiceCoordinator::new();
    let mut hostile_pcm = vec![0.0_f32; 160_000];
    hostile_pcm[0] = f32::NAN;
    hostile_pcm[1] = f32::INFINITY;
    hostile_pcm[2] = f32::NEG_INFINITY;
    hostile_pcm[3] = 1e10;
    coord.push_pcm(&hostile_pcm);
    coord.cancel();
    coord.push_pcm(&hostile_pcm);
    assert_eq!(coord.snapshot().state, VoiceState::Idle);
}

#[test]
fn e2e_1784_coordinator_8_thread_concurrent_lifecycle_torture() {
    let coord = Arc::new(VoiceCoordinator::new());
    let handles: Vec<_> = (0_u64..8)
        .map(|tid| {
            let c = Arc::clone(&coord);
            std::thread::spawn(move || {
                for iter in 0_u64..50 {
                    c.push_pcm(&[0.02_f32; 160]);
                    let _ = c.snapshot();
                    let _ = c.take_snapshot();
                    if (tid + iter).is_multiple_of(3) {
                        c.stop();
                    }
                    if (tid + iter).is_multiple_of(5) {
                        c.cancel();
                        c.end();
                    }
                    if iter.is_multiple_of(10) {
                        c.set_idle_timeout_secs(tid * 15);
                    }
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    coord.shutdown_worker();
    coord.end();
    assert_eq!(coord.snapshot().state, VoiceState::Idle);
}

#[test]
fn e2e_1785_polish_and_clean_hostile_emoji_bidi_zwsp_nul_10kb_torture() {
    let hostile = "呃，\u{202E}测试\u{200B}👨‍👩‍👧‍👦🦀\x00，。um, ".repeat(300);
    for style in [
        VoiceOutputStyle::Raw,
        VoiceOutputStyle::LightClean,
        VoiceOutputStyle::WrittenPolish,
    ] {
        for pangu in [false, true] {
            let out = polish_voice_transcript(&hostile, style, pangu);
            assert!(out.contains("测试"));
            if style != VoiceOutputStyle::Raw {
                assert!(!out.contains("，。"));
            }
        }
    }
}

#[test]
fn e2e_1786_split_edit_atoms_10kb_hostile_unicode_and_control_chars() {
    let mut hostile = String::with_capacity(11_000);
    hostile.push_str(&"a\u{0301}\u{202E}\u{200D}\x00🦀".repeat(500));
    hostile.push_str(&"long_ascii_identifier_".repeat(100));
    hostile.push_str(&"？！。，".repeat(300));
    let atoms = split_edit_atoms(&hostile);
    assert!(!atoms.is_empty());
}

#[test]
fn e2e_1787_parse_asr_output_adversarial_nested_tags_and_huge_header() {
    let huge_lang = format!("language {}<asr_text>核心正文", "X".repeat(10_000));
    let (lang, body) = parse_asr_output(&huge_lang);
    assert_eq!(lang.as_ref().unwrap().len(), 10_000);
    assert_eq!(body, "核心正文");

    let nested = "language Chinese<asr_text>第一<asr_text>第二";
    let (l2, b2) = parse_asr_output(nested);
    assert_eq!(l2.as_deref(), Some("Chinese"));
    assert_eq!(b2, "第一<asr_text>第二");

    let huge_none = format!("language None<asr_text>{}", "垃圾".repeat(3000));
    assert_eq!(parse_asr_output(&huge_none), (None, String::new()));
}

#[test]
fn e2e_1788_repair_doubled_letter_typos_hostile_ascii_runs_and_empty_dict() {
    let empty_dict =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&Lexicon::new()).build_bytes())
            .unwrap();
    let long_a = "a".repeat(2000);
    let sample = format!("{long_a} zzzzzz imprrrrroove 112233 \x00🦀");
    assert_eq!(
        repair_doubled_letter_english_typos(&sample, &empty_dict, &[]),
        sample
    );
}

#[test]
fn e2e_1789_dir_supports_unified_polish_corrupt_json_and_oversized_invalid() {
    let dir = tempfile::tempdir().unwrap();

    // Directory named rewrite_lora.safetensors -> is_file() false -> returns false.
    let d1 = dir.path().join("dir_as_file");
    std::fs::create_dir_all(d1.join("rewrite_lora.safetensors")).unwrap();
    std::fs::write(
        d1.join("rewrite_lora_config.json"),
        r#"{"supports_unified_polish":true}"#,
    )
    .unwrap();
    assert!(!dir_supports_unified_polish(&d1));

    // Corrupt JSON -> false.
    let d2 = dir.path().join("corrupt_json");
    std::fs::create_dir(&d2).unwrap();
    std::fs::write(d2.join("rewrite_lora.safetensors"), b"x").unwrap();
    std::fs::write(d2.join("rewrite_lora_config.json"), b"{bad json").unwrap();
    assert!(!dir_supports_unified_polish(&d2));

    // String "true" instead of boolean true -> false.
    let d3 = dir.path().join("string_bool");
    std::fs::create_dir(&d3).unwrap();
    std::fs::write(d3.join("rewrite_lora.safetensors"), b"x").unwrap();
    std::fs::write(
        d3.join("rewrite_lora_config.json"),
        r#"{"supports_unified_polish":"true"}"#,
    )
    .unwrap();
    assert!(!dir_supports_unified_polish(&d3));
}

#[test]
fn e2e_1790_coordinator_live_mock_worker_corrupt_wire_frame_recovery() {
    let dir = tempfile::tempdir().unwrap();
    populate_dummy_pack(dir.path());
    let worker = write_mock_worker(
        dir.path(),
        "mock_corrupt_wire.py",
        r#"
import sys
# Emit illegal frame tag 0xFF + bogus length so host read_worker_msg fails cleanly.
sys.stdout.buffer.write(b"\xff\x04\x00\x00\x00junk")
sys.stdout.buffer.flush()
"#,
    );

    let coord = VoiceCoordinator::new();
    coord
        .start_session(StartSessionRequest {
            executable_path: worker,
            model_dir: dir.path().to_path_buf(),
            system_prompt: String::new(),
            prev_commit: String::new(),
            live_preview: false,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::LightClean,
        })
        .unwrap();
    assert!(wait_until(Duration::from_secs(3), || {
        let s = coord.snapshot();
        s.state == VoiceState::Done && s.error.is_some() && !s.busy
    }));
    coord.end();
    assert_eq!(coord.snapshot().state, VoiceState::Idle);
    coord.shutdown_worker();
}

#[test]
fn e2e_1791_finalize_voice_deterministic_10kb_hostile_bilingual_stress() {
    let mem = PhoneticMemoryIndex::from_terms(["第一性原理"]);
    let pack = PackDictRag::default();
    let conf = PersonalConfusionGraph::default();
    let dict = syn_en_dict();
    let hostile = "今 天 um, 坚持地性原理 🦀\x00，。improove ".repeat(250);
    let out = finalize_voice_deterministic(&mem, &pack, &conf, Some(&dict), &[], &hostile);
    assert!(out.contains("今天"));
    assert!(out.contains("第一性原理"));
    assert!(out.contains("improve"));
    assert!(!out.contains("，。"));
}

#[test]
fn e2e_1792_concurrent_8_thread_tokenizer_edit_tagger_and_polish_stress() {
    let dir = tempfile::tempdir().unwrap();
    let tok = Arc::new(syn_tok(dir.path()));
    let dict = Arc::new(syn_en_dict());

    let handles: Vec<_> = (0..8)
        .map(|tid| {
            let tok = Arc::clone(&tok);
            let dict = Arc::clone(&dict);
            std::thread::spawn(move || {
                for iter in 0..40 {
                    let s = format!("呃，线程{tid}第{iter}次 improove Rust，。");
                    let ids = tok.encode_plain(&s);
                    assert_eq!(tok.decode_raw(&ids), s);

                    let atoms = split_edit_atoms(&s);
                    let rec = reconstruct_from_tags(
                        &atoms,
                        &vec![0; atoms.len()],
                        &vec![0; atoms.len()],
                        &vec![-1; atoms.len()],
                        &[],
                    );
                    assert!(!rec.is_empty());

                    let pol = polish_voice_transcript(&s, VoiceOutputStyle::LightClean, true);
                    assert!(!pol.starts_with('呃') && !pol.contains("，。"));

                    let (_, parsed) = parse_asr_output(&format!("language Chinese<asr_text>{pol}"));
                    assert_eq!(parsed, pol);

                    let fin = finalize_voice_deterministic(
                        &PhoneticMemoryIndex::default(),
                        &PackDictRag::default(),
                        &PersonalConfusionGraph::default(),
                        Some(&dict),
                        &[],
                        &pol,
                    );
                    assert!(fin.contains("improve"));
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}
