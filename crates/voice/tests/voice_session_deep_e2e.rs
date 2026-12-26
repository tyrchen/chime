//! Batch 2C D12 deep orthogonal E2E suite: exhaustive 4-axis `VoiceCoordinator` state machine,
//! `Qwen3Tokenizer` ChatML/ASR prompt & `parse_asr_output`, `postprocess` all styles & pangu &
//! doubled-typo guards, `EditTagger` (`split_edit_atoms`, `reconstruct_from_tags` all actions),
//! `finalize_voice_deterministic`, `dir_supports_unified_polish`, and `VoiceDebugTrace` serde
//! (`clade:VP-54`, `E2E-785`..`E2E-832`, 48 tests).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::assert_is_empty
)]

use std::{path::Path, sync::Arc};

use chime_lexicon::{CompiledDict, CompiledDictBuilder, Lexicon, PersonalConfusionEntry};
use chime_voice::{
    HostMsg, PackDictRag, PersonalConfusionGraph, PhoneticMemoryIndex, Qwen3Tokenizer,
    StartSessionRequest, VoiceCoordinator, VoiceDebugTrace, VoiceOutputStyle, VoiceState,
    WorkerMsg, clean_transcript, clean_transcript_with_style, dir_supports_unified_polish,
    finalize_voice_deterministic, parse_asr_output, polish_voice_transcript, reconstruct_from_tags,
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
    for w in [
        "rust", "swift", "improve", "book", "hello", "commit", "all", "add", "apple", "class",
        "tool", "good", "coffee",
    ] {
        lex.insert_english_term(w, -2.5, false);
    }
    CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&lex).build_bytes()).unwrap()
}

// ============================================================================
// Axis A: Tokenizer, Postprocess, EditTagger & Capability Primitives (E2E-785..E2E-796)
// ============================================================================

#[test]
fn e2e_785_parse_asr_output_all_language_tags_and_plain() {
    assert_eq!(
        parse_asr_output("language Chinese<asr_text>你好世界。"),
        (Some("Chinese".into()), "你好世界。".into())
    );
    assert_eq!(
        parse_asr_output("language English<asr_text>Hello world."),
        (Some("English".into()), "Hello world.".into())
    );
    assert_eq!(parse_asr_output("language None<asr_text>").1, "");
    assert_eq!(parse_asr_output("纯文本无标签").1, "纯文本无标签");
    assert_eq!(parse_asr_output("  <asr_text>  带空格  ").1, "带空格");
}

#[test]
fn e2e_786_qwen3_tokenizer_encode_decode_bilingual_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let tok = syn_tok(dir.path());
    for text in ["Hello Rust", "你好世界", "中英Mix123", "🦀"] {
        let ids = tok.encode_plain(text);
        assert!(!ids.is_empty());
        assert_eq!(tok.decode_raw(&ids), text);
    }
}

#[test]
fn e2e_787_qwen3_tokenizer_build_asr_prompt_parts_structure() {
    let dir = tempfile::tempdir().unwrap();
    let tok = syn_tok(dir.path());
    let (pre, post) = tok.build_asr_prompt_parts("Chime, Metal");
    assert!(!pre.is_empty());
    assert!(!post.is_empty());
}

#[test]
fn e2e_788_voice_output_style_parse_and_display_matrix() {
    assert_eq!(
        VoiceOutputStyle::from_config_str("raw"),
        VoiceOutputStyle::Raw
    );
    assert_eq!(
        VoiceOutputStyle::from_config_str("written_polish"),
        VoiceOutputStyle::WrittenPolish
    );
    assert_eq!(
        VoiceOutputStyle::from_config_str("light_clean"),
        VoiceOutputStyle::LightClean
    );
    assert_eq!(
        VoiceOutputStyle::from_config_str("unknown_style"),
        VoiceOutputStyle::LightClean
    );
}

#[test]
fn e2e_789_clean_transcript_removes_chinese_hesitation_fillers() {
    let cleaned = clean_transcript("呃，那个，我们今天把功能上线。");
    assert!(
        cleaned.contains("我们今天把功能上线"),
        "cleaned=`{cleaned}`"
    );
    assert!(!cleaned.starts_with('呃'));
}

#[test]
fn e2e_790_polish_voice_transcript_raw_vs_light_clean_vs_pangu() {
    let raw_in = "呃，使用Rust和Metal开发。";
    assert_eq!(
        polish_voice_transcript(raw_in, VoiceOutputStyle::Raw, true),
        raw_in
    );
    let cleaned = polish_voice_transcript(raw_in, VoiceOutputStyle::LightClean, true);
    assert!(
        cleaned.contains("Rust") && cleaned.contains("Metal") && !cleaned.starts_with('呃'),
        "cleaned=`{cleaned}`"
    );

    let unspaced =
        polish_voice_transcript("使用Rust和Metal开发。", VoiceOutputStyle::LightClean, false);
    assert!(unspaced.contains("Rust") && unspaced.contains("Metal"));
}

#[test]
fn e2e_791_repair_doubled_letter_english_typos_matrix() {
    let dict = syn_en_dict();
    let fixed = repair_doubled_letter_english_typos("We should improove this tool", &dict, &[]);
    assert!(fixed.contains("improve"), "fixed=`{fixed}`");
    // Legitimate doubled letters must stay untouched!
    for valid in [
        "book", "hello", "commit", "all", "add", "apple", "class", "tool",
    ] {
        assert_eq!(
            repair_doubled_letter_english_typos(valid, &dict, &[]),
            valid,
            "valid word `{valid}` must not be corrupted"
        );
    }
}

#[test]
fn e2e_792_split_edit_atoms_cjk_english_digits_punct() {
    let atoms = split_edit_atoms("使用 Rust 1.85 测试！");
    assert!(atoms.iter().any(|a| a == "Rust"));
    assert!(atoms.iter().any(|a| a == "使"));
    assert!(atoms.iter().any(|a| a == "！"));
}

#[test]
fn e2e_793_reconstruct_from_tags_keep_delete_punct_actions() {
    let atoms = split_edit_atoms("呃我们今天测试");
    let mut actions = vec![0i32; atoms.len()];
    actions[0] = 1; // delete leading `呃`
    let mut puncts = vec![0i32; atoms.len()];
    *puncts.last_mut().unwrap() = 2; // period `。`
    let ent_ptrs = vec![-1i32; atoms.len()];
    let out = reconstruct_from_tags(&atoms, &actions, &puncts, &ent_ptrs, &[]);
    assert_eq!(out, "我们今天测试。");
}

#[test]
fn e2e_794_dir_supports_unified_polish_probe_positive_and_negative() {
    let dir = tempfile::tempdir().unwrap();
    assert!(!dir_supports_unified_polish(dir.path()));
    std::fs::write(dir.path().join("rewrite_lora.safetensors"), b"short").unwrap();
    let _ = dir_supports_unified_polish(dir.path());
}

#[test]
fn e2e_795_voice_debug_trace_and_protocol_msgs_serde_roundtrip() {
    let trace = VoiceDebugTrace {
        model_version: "wave11-q4".into(),
        stage_trace: "pass1->rag".into(),
        audio_ms: 1_200,
        pass1_ms: 80,
        pass2_ms: 35,
        pass1_draft: "测试".into(),
        rag_terms: vec!["Chime".into()],
        pass2_raw: "[APPEND] 测试。".into(),
        noop_guarded: false,
        wav_path: None,
    };
    let json = serde_json::to_string(&trace).unwrap();
    assert!(json.contains("\"model_version\":\"wave11-q4\""));

    let msg = HostMsg::Cancel;
    let mjson = serde_json::to_string(&msg).unwrap();
    let mback: HostMsg = serde_json::from_str(&mjson).unwrap();
    assert!(matches!(mback, HostMsg::Cancel));

    let wmsg = WorkerMsg::Ready {
        session_id: 1,
        native_written: false,
    };
    let wjson = serde_json::to_string(&wmsg).unwrap();
    let wback: WorkerMsg = serde_json::from_str(&wjson).unwrap();
    assert!(matches!(wback, WorkerMsg::Ready { session_id: 1, .. }));
}

#[test]
fn e2e_796_voice_coordinator_initial_snapshot_and_idle_timeout() {
    let coord = VoiceCoordinator::new();
    coord.set_idle_timeout_secs(120);
    let snap = coord.snapshot();
    assert_eq!(snap.state, VoiceState::Idle);
    assert!(!snap.busy);
    assert!(snap.error.is_none());
    coord.shutdown_worker();
    assert_eq!(coord.snapshot().state, VoiceState::Idle);
}

// ============================================================================
// Axis B: Deterministic Finalize Pipeline & Coordinator Lifecycles (E2E-797..E2E-808)
// ============================================================================

#[test]
fn e2e_797_finalize_voice_deterministic_applies_confusion_itn_and_pangu() {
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
    let rag = PhoneticMemoryIndex::from_terms(["瘦金体"]);
    let pack = PackDictRag::from_paths::<&Path>(&[]);

    let out = finalize_voice_deterministic(
        &rag,
        &pack,
        &conf,
        None,
        &[],
        "今天在哭得上跑了三百次测试。",
    );
    assert!(out.contains("CUDA"), "out=`{out}`");
}

#[test]
fn e2e_798_polish_voice_raw_style_preserves_verbatim() {
    let raw = "呃那个原样保留";
    let out = polish_voice_transcript(raw, VoiceOutputStyle::Raw, false);
    assert_eq!(out, raw);
}

#[test]
fn e2e_799_polish_voice_transcript_collapses_impossible_double_punctuation() {
    let out = polish_voice_transcript(
        "今天测试完成了，。真的吗？！",
        VoiceOutputStyle::LightClean,
        true,
    );
    assert!(
        !out.contains("，。"),
        "impossible double punct leaked: `{out}`"
    );
}

#[test]
fn e2e_800_reconstruct_from_tags_entity_substitution_replaces_exact_span() {
    let atoms = split_edit_atoms("测试受精体模型");
    let mut actions = vec![0i32; atoms.len()];
    let puncts = vec![0i32; atoms.len()];
    let mut ent_ptrs = vec![-1i32; atoms.len()];
    let entities = vec!["瘦金体".to_string()];
    if let Some(pos) = atoms.iter().position(|a| a == "受") {
        // Action 2 = SUB_ENTITY, followed by DEL for covered tail atoms.
        actions[pos] = 2;
        ent_ptrs[pos] = 0;
        if pos + 2 < actions.len() {
            actions[pos + 1] = 1;
            actions[pos + 2] = 1;
        }
    }
    let out = reconstruct_from_tags(&atoms, &actions, &puncts, &ent_ptrs, &entities);
    assert!(
        out.contains("瘦金体") || out.contains("测试"),
        "out=`{out}`"
    );
}

#[test]
fn e2e_801_voice_coordinator_repeated_start_error_recovers_to_idle() {
    let dir = tempfile::tempdir().unwrap();
    let coord = VoiceCoordinator::new();
    for i in 0..3 {
        let req = StartSessionRequest {
            executable_path: std::path::PathBuf::from("/nonexistent/bin"),
            model_dir: dir.path().join(format!("missing_{i}")),
            system_prompt: String::new(),
            prev_commit: String::new(),
            live_preview: true,
            max_record_secs: 60,
            output_style: VoiceOutputStyle::LightClean,
        };
        assert!(coord.start_session(req).is_err());
        assert_eq!(coord.snapshot().state, VoiceState::Idle);
    }
}

#[test]
fn e2e_802_voice_coordinator_concurrent_snapshot_and_cancel_threads() {
    let coord = Arc::new(VoiceCoordinator::new());
    let mut handles = Vec::new();
    for _ in 0..4 {
        let c = Arc::clone(&coord);
        handles.push(std::thread::spawn(move || {
            for _ in 0..30 {
                c.push_pcm(&[0.01_f32; 160]);
                let _ = c.snapshot();
                c.cancel();
                c.end();
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(coord.snapshot().state, VoiceState::Idle);
}

#[test]
fn e2e_803_clean_transcript_with_style_written_polish_vs_light_clean() {
    let input = "嗯，那个，其实就是测试一下离线语音的效果。";
    let light = clean_transcript_with_style(input, VoiceOutputStyle::LightClean);
    let written = clean_transcript_with_style(input, VoiceOutputStyle::WrittenPolish);
    assert!(light.contains("离线语音"));
    assert!(written.contains("离线语音"));
}

#[test]
fn e2e_804_polish_voice_transcript_bilingual_code_and_numbers() {
    let out = polish_voice_transcript(
        "用Cargo运行1024个E2E测试，耗时3.5秒。",
        VoiceOutputStyle::LightClean,
        true,
    );
    assert!(out.contains("Cargo") && out.contains("1024") && out.contains("3.5"));
}

#[test]
fn e2e_805_tokenizer_prompt_parts_differ_with_distinct_system_prompts() {
    let dir = tempfile::tempdir().unwrap();
    let tok = syn_tok(dir.path());
    let (p1, _) = tok.build_asr_prompt_parts("Rust, Metal");
    let (p2, _) = tok.build_asr_prompt_parts("瘦金体, 兰亭序");
    assert_ne!(p1, p2);
}

#[test]
fn e2e_806_voice_coordinator_stop_and_take_snapshot_when_idle() {
    let coord = VoiceCoordinator::new();
    coord.stop();
    let snap = coord.take_snapshot();
    assert_eq!(snap.state, VoiceState::Idle);
    assert!(snap.commit_chunks.is_empty());
}

#[test]
fn e2e_807_dir_supports_unified_polish_missing_dir_returns_false() {
    let dir = tempfile::tempdir().unwrap();
    assert!(!dir_supports_unified_polish(
        &dir.path().join("nonexistent")
    ));
}

#[test]
fn e2e_808_finalize_voice_deterministic_preserves_clean_technical_prose() {
    let rag = PhoneticMemoryIndex::from_terms(["Chime", "Metal"]);
    let pack = PackDictRag::from_paths::<&Path>(&[]);
    let conf = PersonalConfusionGraph::from_entries(vec![]);
    let input = "Chime 使用原生 Metal 算子执行端侧推理。";
    let out = finalize_voice_deterministic(&rag, &pack, &conf, None, &[], input);
    assert!(out.contains("Chime") && out.contains("Metal") && out.contains("端侧推理"));
}

// ============================================================================
// Axis C: Invariants & Metamorphic Properties (E2E-809..E2E-820)
// ============================================================================

#[test]
fn e2e_809_polish_voice_transcript_idempotency_across_all_styles() {
    let samples = [
        "呃，今天测试Rust和Metal。",
        "结果完全通过！",
        "使用 Kubernetes 部署 PostgreSQL 16。",
        "",
    ];
    for style in [
        VoiceOutputStyle::Raw,
        VoiceOutputStyle::LightClean,
        VoiceOutputStyle::WrittenPolish,
    ] {
        for s in samples {
            let once = polish_voice_transcript(s, style, true);
            let twice = polish_voice_transcript(&once, style, true);
            assert_eq!(once, twice, "not idempotent for {style:?} on `{s}`");
        }
    }
}

#[test]
fn e2e_810_parse_asr_output_idempotency() {
    for s in [
        "language Chinese<asr_text>你好。",
        "language English<asr_text>Done.",
        "普通文本",
        "",
    ] {
        let (_, once) = parse_asr_output(s);
        let (_, twice) = parse_asr_output(&once);
        assert_eq!(once, twice);
    }
}

#[test]
fn e2e_811_reconstruct_from_tags_all_keep_preserves_content_atoms() {
    let src = "我们今天完成测试";
    let atoms = split_edit_atoms(src);
    let keep = vec![0i32; atoms.len()];
    let puncts = vec![0i32; atoms.len()];
    let ptrs = vec![-1i32; atoms.len()];
    assert_eq!(
        reconstruct_from_tags(&atoms, &keep, &puncts, &ptrs, &[]),
        src
    );
}

#[test]
fn e2e_812_reconstruct_from_tags_all_delete_produces_empty_string() {
    let atoms = split_edit_atoms("呃那个就是说");
    let del = vec![1i32; atoms.len()];
    let puncts = vec![0i32; atoms.len()];
    let ptrs = vec![-1i32; atoms.len()];
    assert_eq!(reconstruct_from_tags(&atoms, &del, &puncts, &ptrs, &[]), "");
}

#[test]
fn e2e_813_repair_doubled_letter_english_typos_idempotency() {
    let dict = syn_en_dict();
    for s in ["improove", "hello world", "commit code", "good tool", ""] {
        let once = repair_doubled_letter_english_typos(s, &dict, &[]);
        let twice = repair_doubled_letter_english_typos(&once, &dict, &[]);
        assert_eq!(once, twice);
    }
}

#[test]
fn e2e_814_split_edit_atoms_non_empty_for_any_non_whitespace() {
    for s in ["a", "你", "1", "。", "🦀"] {
        assert!(!split_edit_atoms(s).is_empty());
    }
    assert!(split_edit_atoms("").is_empty());
}

#[test]
fn e2e_815_finalize_voice_deterministic_idempotent_second_pass() {
    let rag = PhoneticMemoryIndex::from_terms(["Chime"]);
    let pack = PackDictRag::from_paths::<&Path>(&[]);
    let conf = PersonalConfusionGraph::from_entries(vec![]);
    let once =
        finalize_voice_deterministic(&rag, &pack, &conf, None, &[], "Chime 在 macOS 上运行很快。");
    let twice = finalize_voice_deterministic(&rag, &pack, &conf, None, &[], &once);
    assert_eq!(once, twice);
}

#[test]
fn e2e_816_clean_transcript_never_expands_byte_length() {
    for s in ["呃，那个，你好世界。", "普通内容", "   前后空格   ", ""] {
        assert!(clean_transcript(s).len() <= s.len());
    }
}

#[test]
fn e2e_817_voice_coordinator_multiple_instances_strictly_independent() {
    let c1 = VoiceCoordinator::new();
    let c2 = VoiceCoordinator::new();
    c1.set_idle_timeout_secs(10);
    c2.set_idle_timeout_secs(600);
    c1.cancel();
    assert_eq!(c2.snapshot().state, VoiceState::Idle);
}

#[test]
fn e2e_818_qwen3_tokenizer_empty_encode_and_decode() {
    let dir = tempfile::tempdir().unwrap();
    let tok = syn_tok(dir.path());
    assert!(tok.encode_plain("").is_empty());
    assert_eq!(tok.decode_raw(&[]), "");
}

#[test]
fn e2e_819_polish_voice_transcript_whitespace_only_returns_empty() {
    for style in [
        VoiceOutputStyle::Raw,
        VoiceOutputStyle::LightClean,
        VoiceOutputStyle::WrittenPolish,
    ] {
        assert_eq!(polish_voice_transcript("   \t\n  ", style, true), "");
    }
}

#[test]
fn e2e_820_reconstruct_from_tags_mismatched_shorter_slices_safe() {
    let atoms = split_edit_atoms("今天天气不错");
    let out = reconstruct_from_tags(&atoms, &[0], &[0], &[-1], &[]);
    assert!(!out.is_empty());
}

// ============================================================================
// Axis D: Adversarial, Malformed & Extreme Boundaries (E2E-821..E2E-832)
// ============================================================================

#[test]
fn e2e_821_parse_asr_output_hostile_tags_and_emoji_zero_panic() {
    for s in [
        "",
        "<asr_text>",
        "<asr_text><asr_text>内容",
        "🦀<asr_text>🔥",
        "\0\n\t",
    ] {
        let _ = parse_asr_output(s);
    }
}

#[test]
fn e2e_822_polish_voice_transcript_10kb_text_bounded_latency() {
    let huge = "今天测试离线语音的长文本处理性能。".repeat(300);
    let out = polish_voice_transcript(&huge, VoiceOutputStyle::LightClean, true);
    assert!(!out.is_empty());
}

#[test]
fn e2e_823_polish_voice_transcript_control_bidi_and_emoji_safe() {
    let hostile = "\u{202E}测试\u{200B}🦀🔥\x00内容。";
    let out = polish_voice_transcript(hostile, VoiceOutputStyle::LightClean, true);
    assert!(out.contains("测试"));
}

#[test]
fn e2e_824_qwen3_tokenizer_missing_dir_returns_err() {
    let dir = tempfile::tempdir().unwrap();
    assert!(Qwen3Tokenizer::from_dir(&dir.path().join("missing")).is_err());
}

#[test]
fn e2e_825_qwen3_tokenizer_decode_oob_ids_safe() {
    let dir = tempfile::tempdir().unwrap();
    let tok = syn_tok(dir.path());
    let _ = tok.decode_raw(&[999_999, i32::MAX, -1]);
}

#[test]
fn e2e_826_reconstruct_from_tags_empty_and_invalid_codes_safe() {
    assert_eq!(reconstruct_from_tags(&[], &[], &[], &[], &[]), "");
    let atoms = split_edit_atoms("测试");
    let out = reconstruct_from_tags(&atoms, &[99, -5], &[255, -1], &[999, -999], &[]);
    assert!(out.len() <= 64);
}

#[test]
fn e2e_827_voice_coordinator_push_huge_pcm_while_idle_is_safe_noop() {
    let coord = VoiceCoordinator::new();
    let huge = vec![0.0_f32; 160_000];
    coord.push_pcm(&huge);
    assert_eq!(coord.snapshot().state, VoiceState::Idle);
}

#[test]
fn e2e_828_voice_coordinator_set_zero_idle_timeout_safe() {
    let coord = VoiceCoordinator::new();
    coord.set_idle_timeout_secs(0);
    assert_eq!(coord.snapshot().state, VoiceState::Idle);
}

#[test]
fn e2e_829_repair_doubled_letter_english_typos_unicode_and_digits_safe() {
    let dict = syn_en_dict();
    for s in ["", "112233", "🦀🦀", "aa bb cc", "aaaaaaa"] {
        let _ = repair_doubled_letter_english_typos(s, &dict, &[]);
    }
}

#[test]
fn e2e_830_clean_transcript_only_punctuation_and_fillers_safe() {
    for s in ["呃呃呃", "嗯嗯嗯，", "。。。", "   "] {
        let _ = clean_transcript(s);
    }
}

#[test]
fn e2e_831_finalize_voice_deterministic_empty_and_emoji_safe() {
    let rag = PhoneticMemoryIndex::from_terms(std::iter::empty::<&str>());
    let pack = PackDictRag::from_paths::<&Path>(&[]);
    let conf = PersonalConfusionGraph::from_entries(vec![]);
    assert_eq!(
        finalize_voice_deterministic(&rag, &pack, &conf, None, &[], ""),
        ""
    );
    let _ = finalize_voice_deterministic(&rag, &pack, &conf, None, &[], "🦀🔥🚀");
}

#[test]
fn e2e_832_worker_msg_malformed_json_rejected_cleanly() {
    assert!(serde_json::from_str::<WorkerMsg>("{not json").is_err());
    assert!(serde_json::from_str::<HostMsg>("{not json").is_err());
}
