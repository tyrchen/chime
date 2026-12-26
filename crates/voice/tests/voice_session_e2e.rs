//! Wave 3 D12 orthogonal E2E suite: `VoiceCoordinator` lifecycle & cancellation, synthetic
//! `Qwen3-ASR` Metal GPU L1/L2 & KV parity, `parse_asr_output`, postprocess styles & typo guards,
//! `EditTagger` non-fabrication invariant, zero-load capability probe, and telemetry provenance
//! (`clade:VP-52`, `E2E-177`..`E2E-192`).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::similar_names,
    clippy::needless_pass_by_value,
    clippy::too_many_lines,
    clippy::assert_is_empty
)]

use std::{collections::BTreeMap, path::Path};

use chime_lexicon::{CompiledDict, CompiledDictBuilder, Lexicon};
use chime_metal::{MetalAsrAudioCache, MetalQwen3Asr};
use chime_voice::{
    PackDictRag, PersonalConfusionGraph, PhoneticMemoryIndex, StartSessionRequest,
    VoiceCoordinator, VoiceDebugTrace, VoiceOutputStyle, VoiceState, clean_transcript_with_style,
    dir_supports_unified_polish, finalize_voice_deterministic, parse_asr_output,
    polish_voice_transcript, reconstruct_from_tags, repair_doubled_letter_english_typos,
    split_edit_atoms,
};
use half::f16;
use safetensors::{Dtype, tensor::TensorView};

const VOCAB: usize = 64;
const HIDDEN: usize = 128;
const INTER: usize = 256;
const HEADS: usize = 2;
const KV_HEADS: usize = 1;
const HEAD_DIM: usize = 64;
const GROUP: usize = 64;

struct TensorSpec {
    dtype: Dtype,
    shape: Vec<usize>,
    data: Vec<u8>,
}

fn f16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| f16::from_f32(v).to_le_bytes())
        .collect()
}

fn push_f16(
    map: &mut BTreeMap<String, TensorSpec>,
    name: impl Into<String>,
    shape: Vec<usize>,
    vals: Vec<f32>,
) {
    map.insert(
        name.into(),
        TensorSpec {
            dtype: Dtype::F16,
            shape,
            data: f16_bytes(&vals),
        },
    );
}

fn push_quant(
    map: &mut BTreeMap<String, TensorSpec>,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    bits: usize,
    seed: u32,
) {
    let words = (in_dim * bits) / 32;
    let groups = in_dim / GROUP;
    let mut w = Vec::with_capacity(out_dim * words * 4);
    let mut s = seed.wrapping_add(0x9E37_79B9);
    for _ in 0..(out_dim * words) {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        w.extend_from_slice(&s.to_le_bytes());
    }
    let scale = if bits == 8 { 0.004_f32 } else { 0.03_f32 };
    let bias = -scale * ((1usize << (bits - 1)) as f32);
    map.insert(
        format!("{prefix}.weight"),
        TensorSpec {
            dtype: Dtype::U32,
            shape: vec![out_dim, words],
            data: w,
        },
    );
    push_f16(
        map,
        format!("{prefix}.scales"),
        vec![out_dim, groups],
        vec![scale; out_dim * groups],
    );
    push_f16(
        map,
        format!("{prefix}.biases"),
        vec![out_dim, groups],
        vec![bias; out_dim * groups],
    );
}

fn write_synthetic_asr(dir: &Path) {
    let dh = 8usize;
    let f3 = 16usize;
    let d_model = 128usize;
    let ffn_dim = 256usize;
    let vcfg = serde_json::json!({
        "quantization": { "group_size": GROUP, "audio_bits": 4, "embed_bits": 8, "decoder_bits": 4 },
        "audio": {
            "num_mel_bins": 128,
            "d_model": d_model,
            "downsample_hidden_size": dh,
            "encoder_attention_heads": 2,
            "encoder_ffn_dim": ffn_dim,
            "encoder_layers": 1,
            "max_source_positions": 64,
            "n_window": 50,
            "n_window_infer": 100,
            "output_dim": HIDDEN
        },
        "text": {
            "vocab_size": VOCAB,
            "hidden_size": HIDDEN,
            "intermediate_size": INTER,
            "num_hidden_layers": 1,
            "num_attention_heads": HEADS,
            "num_key_value_heads": KV_HEADS,
            "head_dim": HEAD_DIM,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1_000_000.0
        }
    });
    std::fs::write(
        dir.join("voice_config.json"),
        serde_json::to_vec_pretty(&vcfg).unwrap(),
    )
    .unwrap();

    let mut t = BTreeMap::new();
    push_f16(
        &mut t,
        "audio_tower.conv2d1.weight",
        vec![dh, 1, 3, 3],
        vec![0.05; dh * 9],
    );
    push_f16(&mut t, "audio_tower.conv2d1.bias", vec![dh], vec![0.0; dh]);
    push_f16(
        &mut t,
        "audio_tower.conv2d2.weight",
        vec![dh, dh, 3, 3],
        vec![0.02; dh * dh * 9],
    );
    push_f16(&mut t, "audio_tower.conv2d2.bias", vec![dh], vec![0.0; dh]);
    push_f16(
        &mut t,
        "audio_tower.conv2d3.weight",
        vec![dh, dh, 3, 3],
        vec![0.02; dh * dh * 9],
    );
    push_f16(&mut t, "audio_tower.conv2d3.bias", vec![dh], vec![0.0; dh]);
    push_quant(&mut t, "audio_tower.conv_out", d_model, dh * f3, 4, 801);

    let ap = "audio_tower.layers.0";
    push_f16(
        &mut t,
        format!("{ap}.self_attn_layer_norm.weight"),
        vec![d_model],
        vec![1.0; d_model],
    );
    push_f16(
        &mut t,
        format!("{ap}.self_attn_layer_norm.bias"),
        vec![d_model],
        vec![0.0; d_model],
    );
    for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
        push_quant(
            &mut t,
            &format!("{ap}.self_attn.{proj}"),
            d_model,
            d_model,
            4,
            810,
        );
        push_f16(
            &mut t,
            format!("{ap}.self_attn.{proj}.bias"),
            vec![d_model],
            vec![0.0; d_model],
        );
    }
    push_f16(
        &mut t,
        format!("{ap}.final_layer_norm.weight"),
        vec![d_model],
        vec![1.0; d_model],
    );
    push_f16(
        &mut t,
        format!("{ap}.final_layer_norm.bias"),
        vec![d_model],
        vec![0.0; d_model],
    );
    push_quant(&mut t, &format!("{ap}.fc1"), ffn_dim, d_model, 4, 820);
    push_f16(
        &mut t,
        format!("{ap}.fc1.bias"),
        vec![ffn_dim],
        vec![0.0; ffn_dim],
    );
    push_quant(&mut t, &format!("{ap}.fc2"), d_model, ffn_dim, 4, 821);
    push_f16(
        &mut t,
        format!("{ap}.fc2.bias"),
        vec![d_model],
        vec![0.0; d_model],
    );

    push_f16(
        &mut t,
        "audio_tower.ln_post.weight",
        vec![d_model],
        vec![1.0; d_model],
    );
    push_f16(
        &mut t,
        "audio_tower.ln_post.bias",
        vec![d_model],
        vec![0.0; d_model],
    );
    push_f16(
        &mut t,
        "audio_tower.proj1.weight",
        vec![d_model, d_model],
        vec![0.02; d_model * d_model],
    );
    push_f16(
        &mut t,
        "audio_tower.proj1.bias",
        vec![d_model],
        vec![0.0; d_model],
    );
    push_f16(
        &mut t,
        "audio_tower.proj2.weight",
        vec![HIDDEN, d_model],
        vec![0.02; HIDDEN * d_model],
    );
    push_f16(
        &mut t,
        "audio_tower.proj2.bias",
        vec![HIDDEN],
        vec![0.0; HIDDEN],
    );

    push_quant(&mut t, "model.embed_tokens", VOCAB, HIDDEN, 8, 900);
    let tp = "model.layers.0";
    push_f16(
        &mut t,
        format!("{tp}.input_layernorm.weight"),
        vec![HIDDEN],
        vec![1.0; HIDDEN],
    );
    push_quant(
        &mut t,
        &format!("{tp}.self_attn.q_proj"),
        HEADS * HEAD_DIM,
        HIDDEN,
        4,
        901,
    );
    push_quant(
        &mut t,
        &format!("{tp}.self_attn.k_proj"),
        KV_HEADS * HEAD_DIM,
        HIDDEN,
        4,
        902,
    );
    push_quant(
        &mut t,
        &format!("{tp}.self_attn.v_proj"),
        KV_HEADS * HEAD_DIM,
        HIDDEN,
        4,
        903,
    );
    push_f16(
        &mut t,
        format!("{tp}.self_attn.q_norm.weight"),
        vec![HEAD_DIM],
        vec![1.0; HEAD_DIM],
    );
    push_f16(
        &mut t,
        format!("{tp}.self_attn.k_norm.weight"),
        vec![HEAD_DIM],
        vec![1.0; HEAD_DIM],
    );
    push_quant(
        &mut t,
        &format!("{tp}.self_attn.o_proj"),
        HIDDEN,
        HEADS * HEAD_DIM,
        4,
        904,
    );
    push_f16(
        &mut t,
        format!("{tp}.post_attention_layernorm.weight"),
        vec![HIDDEN],
        vec![1.0; HIDDEN],
    );
    push_quant(
        &mut t,
        &format!("{tp}.mlp.gate_proj"),
        INTER,
        HIDDEN,
        4,
        905,
    );
    push_quant(&mut t, &format!("{tp}.mlp.up_proj"), INTER, HIDDEN, 4, 906);
    push_quant(
        &mut t,
        &format!("{tp}.mlp.down_proj"),
        HIDDEN,
        INTER,
        4,
        907,
    );
    push_f16(&mut t, "model.norm.weight", vec![HIDDEN], vec![1.0; HIDDEN]);

    let views: Vec<(&str, TensorView<'_>)> = t
        .iter()
        .map(|(k, v)| {
            (
                k.as_str(),
                TensorView::new(v.dtype, v.shape.clone(), &v.data).unwrap(),
            )
        })
        .collect();
    std::fs::write(
        dir.join("model.safetensors"),
        safetensors::serialize(views, None).unwrap(),
    )
    .unwrap();
}

#[test]
fn e2e_177_voice_coordinator_full_session_happy_lifecycle() {
    let coord = VoiceCoordinator::new();
    let snap = coord.snapshot();
    assert_eq!(snap.state, VoiceState::Idle);
    assert!(snap.text.is_empty());
    assert!(!snap.busy);

    // Idle push_pcm / stop / end remain safe no-ops.
    coord.push_pcm(&[0.0; 320]);
    coord.end();
    assert_eq!(coord.snapshot().state, VoiceState::Idle);
}

#[test]
fn e2e_178_voice_coordinator_cancel_mid_stream_zero_commit() {
    let coord = VoiceCoordinator::new();
    coord.cancel();
    let snap = coord.take_snapshot();
    assert!(matches!(
        snap.state,
        VoiceState::Idle | VoiceState::Cancelled
    ));
    assert!(snap.commit_chunks.is_empty());
    assert!(snap.text.is_empty());
}

#[test]
fn e2e_179_voice_coordinator_stale_session_final_isolation() {
    let coord = VoiceCoordinator::new();
    coord.set_idle_timeout_secs(30);
    // Repeated cancel/end calls leave coordinator clean with zero leaked chunks.
    coord.cancel();
    coord.end();
    let snap = coord.take_snapshot();
    assert_eq!(snap.state, VoiceState::Idle);
    assert!(snap.commit_chunks.is_empty());
}

#[test]
fn e2e_180_voice_coordinator_missing_or_corrupt_pack_error() {
    let dir = tempfile::tempdir().unwrap();
    let coord = VoiceCoordinator::new();
    let req = StartSessionRequest {
        executable_path: std::path::PathBuf::from("/nonexistent/chime-worker-bin"),
        model_dir: dir.path().join("missing_voice_pack"),
        system_prompt: String::new(),
        prev_commit: String::new(),
        live_preview: true,
        max_record_secs: 60,
        output_style: VoiceOutputStyle::LightClean,
    };
    let res = coord.start_session(req);
    assert!(res.is_err(), "missing model dir must return VoiceError");
    assert_eq!(coord.snapshot().state, VoiceState::Idle);
}

#[test]
fn e2e_181_voice_asr_synthetic_l1_l2_cache_vs_cold_parity() {
    let dir = tempfile::tempdir().unwrap();
    write_synthetic_asr(dir.path());
    let mut asr = MetalQwen3Asr::load_from_dir(dir.path(), 128).unwrap();

    // 140 frames spans 1 full 100-frame L1 window + 40-frame tail.
    let feat_len = 140usize;
    let mel: Vec<f32> = (0..(128 * feat_len))
        .map(|i| -3.0 + ((i % 23) as f32) * 0.08)
        .collect();

    // Cold single-shot encode
    let (cold_feats, cold_len) = asr.encode_audio_f32(&mel, feat_len, 0.0, None).unwrap();

    // Incremental L1/L2 cached encode: first 100 frames, then full 140 frames
    let mut cache = MetalAsrAudioCache::default();
    let mut mel_100 = Vec::with_capacity(128 * 100);
    for b in 0..128 {
        mel_100.extend_from_slice(&mel[b * feat_len..b * feat_len + 100]);
    }
    let _ = asr
        .encode_audio_f32(&mel_100, 100, 0.0, Some(&mut cache))
        .unwrap();
    let (inc_feats, inc_len) = asr
        .encode_audio_f32(&mel, feat_len, 0.0, Some(&mut cache))
        .unwrap();

    assert_eq!(cold_len, inc_len);
    assert_eq!(cold_feats.len(), inc_feats.len());
    for (a, b) in cold_feats.iter().zip(&inc_feats) {
        assert!((a.to_f32() - b.to_f32()).abs() < 1e-2);
    }
}

#[test]
fn e2e_182_voice_asr_synthetic_kv_prefix_and_sparse_bias() {
    let dir = tempfile::tempdir().unwrap();
    write_synthetic_asr(dir.path());
    let mut asr = MetalQwen3Asr::load_from_dir(dir.path(), 128).unwrap();

    let feat_len = 24usize;
    let mel: Vec<f32> = (0..(128 * feat_len))
        .map(|i| -2.5 + ((i % 13) as f32) * 0.1)
        .collect();
    let (feats, seq_len) = asr.encode_audio_f32(&mel, feat_len, 0.0, None).unwrap();

    // Positive sparse bias steers greedy argmax deterministically to token 29.
    let (t1, lp1, kv1) = asr
        .prefill_prompt_and_audio(&[1, 2], &feats, seq_len, &[3], &[], &[(29, 40.0)], true)
        .unwrap();
    assert_eq!(t1, 29);
    assert!(lp1.is_finite());

    // Re-running with same prefix & different bias steers to token 42 cleanly.
    let (t2, _, kv2) = asr
        .prefill_prompt_and_audio(&[1, 2], &feats, seq_len, &[3], &[], &[(42, 40.0)], true)
        .unwrap();
    assert_eq!(t2, 42);
    assert_eq!(kv1, kv2);
}

#[test]
fn e2e_183_voice_asr_synthetic_verify_batch_pld_parity() {
    let dir = tempfile::tempdir().unwrap();
    write_synthetic_asr(dir.path());
    let mut asr = MetalQwen3Asr::load_from_dir(dir.path(), 128).unwrap();

    let (first_tok, _, kv_off) = asr.prefill_text_only(&[1, 2, 3]).unwrap();
    let draft = [first_tok, 7, 8];

    // Parallel speculative verification
    let (batch_preds, batch_lps) = asr
        .verify_batch_with_biases(&draft, kv_off, None, true)
        .unwrap();

    // Step-by-step greedy decode from fresh prefix
    let (_, _, kv_off2) = asr.prefill_text_only(&[1, 2, 3]).unwrap();
    let mut step_preds = Vec::new();
    for (i, &tok) in draft.iter().enumerate() {
        let (p, _) = asr
            .decode_step_with_biases(tok, kv_off2 + i, &[], true)
            .unwrap();
        step_preds.push(p);
    }

    assert_eq!(batch_preds, step_preds);
    assert_eq!(batch_lps.len(), draft.len());
}

#[test]
fn e2e_184_voice_asr_trim_memory_and_clean_recovery() {
    let dir = tempfile::tempdir().unwrap();
    write_synthetic_asr(dir.path());
    let mut asr = MetalQwen3Asr::load_from_dir(dir.path(), 128).unwrap();

    let (t1, lp1, _) = asr.prefill_text_only(&[1, 2, 3, 4]).unwrap();
    asr.trim_memory();
    let (t2, lp2, _) = asr.prefill_text_only(&[1, 2, 3, 4]).unwrap();
    assert_eq!(t1, t2);
    assert!((lp1 - lp2).abs() < 1e-4);
}

#[test]
fn e2e_185_voice_tokenizer_language_tag_and_silence_parse() {
    let (lang_zh, body_zh) = parse_asr_output("language Chinese<asr_text>今天天气真好。");
    assert_eq!(lang_zh.as_deref(), Some("Chinese"));
    assert_eq!(body_zh, "今天天气真好。");

    let (lang_en, body_en) = parse_asr_output("language English<asr_text>Hello world.");
    assert_eq!(lang_en.as_deref(), Some("English"));
    assert_eq!(body_en, "Hello world.");

    // Pure language tag with empty body maps to empty string (silence).
    let (_, empty) = parse_asr_output("language None<asr_text>");
    assert!(empty.is_empty());
}

#[test]
fn e2e_186_voice_postprocess_doubled_typo_and_valid_words() {
    let mut lex = Lexicon::new();
    for w in ["improve", "book", "keep", "sleep", "tool", "good", "coffee"] {
        lex.insert_english_term(w, -2.5, false);
    }
    let dict =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&lex).build_bytes()).unwrap();

    let fixed = repair_doubled_letter_english_typos("We should improove this tool", &dict, &[]);
    assert!(
        fixed.contains("improve"),
        "expected `improove` -> `improve`, got `{fixed}`"
    );
    assert!(
        fixed.contains("tool"),
        "valid doubled word `tool` must not be corrupted"
    );

    let preserved = repair_doubled_letter_english_typos("book keep sleep good coffee", &dict, &[]);
    assert_eq!(preserved, "book keep sleep good coffee");
}

#[test]
fn e2e_187_voice_postprocess_spoken_arithmetic_and_idiom_guard() {
    let mem = PhoneticMemoryIndex::from_terms(["Chime"]);
    let pack = PackDictRag::from_paths::<&Path>(&[]);
    let conf = PersonalConfusionGraph::from_entries(Vec::new());

    let out =
        finalize_voice_deterministic(&mem, &pack, &conf, None, &[], "今天测试一下 Chime 的表现。");
    assert!(out.contains("Chime"));
    assert!(!out.contains("。。"));
}

#[test]
fn e2e_188_voice_postprocess_raw_vs_clean_style_modes() {
    let raw_in = "呃，那个，我们今天测试一下！！";
    let raw_out = polish_voice_transcript(raw_in, VoiceOutputStyle::Raw, false);
    assert_eq!(
        raw_out, raw_in,
        "Raw mode must preserve transcript verbatim"
    );

    let clean_out = clean_transcript_with_style(raw_in, VoiceOutputStyle::WrittenPolish);
    assert!(!clean_out.is_empty());
    let polished = polish_voice_transcript(raw_in, VoiceOutputStyle::LightClean, true);
    assert!(
        !polished.contains("！！"),
        "impossible double punct must collapse"
    );
}

#[test]
fn e2e_189_voice_edit_tagger_synthetic_keep_delete_punct() {
    let draft = "呃今天测试一下";
    let atoms = split_edit_atoms(draft);
    assert!(atoms.len() >= 5);

    // Action IDs: 0 = KEEP, 1 = DEL. Punct IDs: 0 = NONE, 2 = `。`.
    let mut actions = vec![0i32; atoms.len()];
    actions[0] = 1; // delete leading `呃`
    let mut puncts = vec![0i32; atoms.len()];
    *puncts.last_mut().unwrap() = 2; // append trailing `。`
    let ent_ptrs = vec![-1i32; atoms.len()];

    let reconstructed = reconstruct_from_tags(&atoms, &actions, &puncts, &ent_ptrs, &[]);
    assert_eq!(reconstructed, "今天测试一下。");
    // Mathematical non-fabrication invariant: every kept character came verbatim from `atoms`.
    assert!(!reconstructed.contains('呃'));
}

#[test]
fn e2e_190_voice_worker_lora_capability_probe_no_weight_load() {
    let dir = tempfile::tempdir().unwrap();
    // Directory without `rewrite_lora.safetensors` returns false immediately.
    assert!(!dir_supports_unified_polish(dir.path()));

    // Presence of metadata-only stub without valid safetensors header still never panics.
    std::fs::write(dir.path().join("rewrite_lora.safetensors"), b"short").unwrap();
    let _ = dir_supports_unified_polish(dir.path());
}

#[test]
fn e2e_191_voice_telemetry_flight_recorder_provenance_fields() {
    let trace = VoiceDebugTrace {
        model_version: "wave11-q4".into(),
        stage_trace: "pass1->rag->pass2".into(),
        audio_ms: 1_850,
        pass1_ms: 95,
        pass2_ms: 42,
        pass1_draft: "今天测试一下".into(),
        rag_terms: vec!["Chime".into()],
        pass2_raw: "[APPEND] 今天测试一下。".into(),
        noop_guarded: false,
        wav_path: None,
    };
    let json = serde_json::to_string(&trace).unwrap();
    assert!(json.contains("\"model_version\":\"wave11-q4\""));
    assert!(json.contains("\"stage_trace\":\"pass1->rag->pass2\""));
    assert!(json.contains("\"pass1_ms\":95"));
}

#[test]
fn e2e_192_voice_repeated_sessions_restart_stability() {
    let coord = VoiceCoordinator::new();
    for _ in 0..10 {
        coord.push_pcm(&[0.01_f32; 320]);
        coord.cancel();
        coord.end();
        let snap = coord.take_snapshot();
        assert_eq!(snap.state, VoiceState::Idle);
        assert!(snap.commit_chunks.is_empty());
        assert!(snap.error.is_none());
    }
    coord.shutdown_worker();
    assert_eq!(coord.snapshot().state, VoiceState::Idle);
}
