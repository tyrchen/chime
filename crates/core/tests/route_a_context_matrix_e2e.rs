//! Batch 3A D04 orthogonal E2E matrix suite: 4-axis Route-A external reranking, `ContextBus`,
//! `EntityScope`, `RollingContext`, `KeyStrokeBuffer`, and `VoiceBridge` coverage
//! (Axis E: combinatorial feature-flag & mode interaction matrix; Axis F: 8-dimensional full
//! cross-modal lifecycle closure & persistence; Axis G: differential, algebraic & metamorphic
//! oracle verification; Axis H: fault injection, hostile inputs & concurrency torture)
//! (`clade:VP-55`, `E2E-1217`..`E2E-1280`, 64 tests).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::field_reassign_with_default,
    clippy::assert_is_empty
)]

use std::{collections::HashSet, sync::Arc};

use chime_core::{
    ChimeConfig, ChimeEngine, EngineResponse, EntityScope, GenerationId, KeyEvent, KeyStrokeBuffer,
    RollingContext, TuningConfig,
    datetime::{is_ephemeral_date_time_expansion, parse_tzif_offset_secs},
    evolution::NightlyEvolutionOptions,
    sanitize_corpus_text,
};
use chime_decoder::{Candidate, MatchKind, NeuralReranker};
use chime_lexicon::{CompiledDict, CompiledDictBuilder, Lexicon, UserStore};
use chime_phonetics::{ShuangpinScheme, TouchKeyHint};

const NOW: u64 = 1_765_000_000;
const APP_A: &str = "com.mitchellh.ghostty";
const APP_B: &str = "com.tencent.xinWeChat";
const APP_C: &str = "com.apple.Notes";
const APP_D: &str = "com.microsoft.VSCode";

#[derive(Debug)]
struct MapReranker {
    scores: Vec<(&'static str, f32)>,
    default_score: f32,
}

impl MapReranker {
    fn boxed_arc(scores: Vec<(&'static str, f32)>, default_score: f32) -> Arc<dyn NeuralReranker> {
        Arc::new(Self {
            scores,
            default_score,
        })
    }
}

impl NeuralReranker for MapReranker {
    fn score_batch(
        &self,
        _left_context: &str,
        _app_bundle_id: &str,
        candidates: &[Candidate],
    ) -> Vec<f32> {
        candidates
            .iter()
            .map(|c| {
                self.scores
                    .iter()
                    .find(|(t, _)| *t == c.text.as_str())
                    .map_or(self.default_score, |(_, s)| *s)
            })
            .collect()
    }
}

#[derive(Debug)]
struct HostileReranker(Vec<f32>);

impl NeuralReranker for HostileReranker {
    fn score_batch(
        &self,
        _left_context: &str,
        _app_bundle_id: &str,
        _candidates: &[Candidate],
    ) -> Vec<f32> {
        self.0.clone()
    }
}

fn seed_vocab(lex: &mut Lexicon) {
    for (w, py, lp) in [
        ("你好", "ni hao", -2.0),
        ("拟好", "ni hao", -3.8),
        ("世界", "shi jie", -2.1),
        ("日期", "ri qi", -2.2),
        ("日企", "ri qi", -4.2),
        ("时间", "shi jian", -2.2),
        ("星期", "xing qi", -2.2),
        ("开心", "kai xin", -2.1),
        ("瘦金体", "shou jin ti", -6.2),
        ("受精体", "shou jing ti", -6.5),
        ("银行", "yin hang", -2.1),
        ("行长", "hang zhang", -2.6),
        ("跑的快", "pao de kuai", -2.0),
        ("跑得快", "pao de kuai", -2.8),
        ("的", "de", -1.5),
        ("地", "de", -2.5),
        ("得", "de", -2.6),
        ("肖军伟", "xiao jun wei", -7.0),
        ("小居委", "xiao ju wei", -2.8),
        ("部份", "bu fen", -2.0),
        ("部分", "bu fen", -2.2),
        ("想像", "xiang xiang", -2.0),
        ("想象", "xiang xiang", -2.2),
    ] {
        lex.insert_pinyin_word(w, py, lp, false);
    }
    lex.insert_bigram_boost("银行", "行长", 3.5);
    lex.upsert_calibrated_english("please", -2.0, false);
    lex.upsert_calibrated_english("improve", -2.5, false);
}

fn synthetic_engine_with_cfg(cfg: ChimeConfig) -> ChimeEngine {
    let mut lex = Lexicon::with_builtin_seed();
    seed_vocab(&mut lex);

    let mut ulex = Lexicon::new();
    ulex.insert_pinyin_word("肖军伟", "xiao jun wei", -1.5, false);
    let udict =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&ulex).build_bytes()).unwrap();
    lex.mount_user_compiled_dict(udict);

    ChimeEngine::with_custom_assets(cfg, lex, UserStore::new(), None, TuningConfig::default())
}

fn synthetic_engine() -> ChimeEngine {
    synthetic_engine_with_cfg(ChimeConfig::default())
}

const fn char_key(ch: u8) -> KeyEvent {
    KeyEvent {
        ascii_char: ch,
        key_code: 0,
        shift: false,
        has_command_or_ctrl: false,
        secure_input: false,
    }
}

const fn shift_char_key(ch: u8) -> KeyEvent {
    KeyEvent {
        ascii_char: ch,
        key_code: 0,
        shift: true,
        has_command_or_ctrl: false,
        secure_input: false,
    }
}

const fn special_key(key_code: u16, ascii_char: u8) -> KeyEvent {
    KeyEvent {
        ascii_char,
        key_code,
        shift: false,
        has_command_or_ctrl: false,
        secure_input: false,
    }
}

fn type_ascii(eng: &mut ChimeEngine, sid: u64, raw: &str) -> EngineResponse {
    let mut last = EngineResponse::default();
    for b in raw.bytes() {
        let ev = if b.is_ascii_uppercase() {
            shift_char_key(b)
        } else {
            char_key(b)
        };
        last = eng.process_key(sid, ev, NOW);
    }
    last
}

fn pass1_line(prompt: &str) -> &str {
    prompt
        .lines()
        .find(|l| {
            !l.starts_with("memory:")
                && !l.starts_with("history:")
                && !l.starts_with("debug_dir:")
                && !l.starts_with("pack_dicts:")
                && !l.starts_with("en_dict:")
                && !l.starts_with("confusions:")
        })
        .unwrap_or("")
}

// ============================================================================
// Axis E: Combinatorial / Pairwise Feature-Flag & Mode Interaction Matrix
// (`E2E-1217` .. `E2E-1232`, 16 tests)
// ============================================================================

#[test]
fn e2e_1217_external_reranker_wysiwyg_lock_matrix_mode_grid_cursor_gen() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_C);
    let reranker = MapReranker::boxed_arc(vec![("拟好", 10.0), ("你好", -10.0)], 0.0);

    // 1. Fresh matching generation with cursor at 0 succeeds!
    let r = type_ascii(&mut eng, sid, "nihao");
    let rescored = eng.rescore_session_with_external_reranker(sid, r.generation_id, &reranker, NOW);
    assert!(rescored.is_some());

    // 2. Cursor moved (`selected_global_idx > 0`) -> WYSIWYG lock returns None.
    let moved = eng.process_key(sid, special_key(0x7C, 0), NOW);
    assert_eq!(moved.highlighted_index, 1);
    assert!(
        eng.rescore_session_with_external_reranker(sid, moved.generation_id, &reranker, NOW)
            .is_none()
    );

    // 3. Grid expanded -> WYSIWYG lock returns None.
    let _ = eng.process_key(sid, special_key(0x7B, 0), NOW);
    let expanded = eng.toggle_grid_expanded(sid);
    assert!(expanded.grid_expanded);
    assert!(
        eng.rescore_session_with_external_reranker(sid, expanded.generation_id, &reranker, NOW)
            .is_none()
    );

    // 4. Inline English mode -> returns None.
    let _ = eng.toggle_inline_english(sid);
    assert!(
        eng.rescore_session_with_external_reranker(sid, expanded.generation_id, &reranker, NOW)
            .is_none()
    );
}

#[test]
fn e2e_1218_external_reranker_de_particle_polish_hysteresis_and_preserve_top2() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_C);

    // 1. Margin >= +0.12 (`跑得快` beats `跑的快` by +0.50): promotes `跑得快` to Top-1 AND
    //    preserves original `跑的快` immediately at Top-2!
    let r1 = type_ascii(&mut eng, sid, "paodekuai");
    assert_eq!(r1.candidates[0].text, "跑的快");
    let strong = MapReranker::boxed_arc(
        vec![("跑得快", 0.50), ("跑的快", 0.0), ("跑地快", -1.0)],
        -2.0,
    );
    let p1 = eng
        .rescore_session_with_external_reranker(sid, r1.generation_id, &strong, NOW)
        .expect("matching generation rescore must succeed");
    assert_eq!(p1.candidates[0].text, "跑得快");
    assert_eq!(
        p1.candidates[1].text, "跑的快",
        "de-particle polish must retain original Top-1 at Top-2"
    );

    // 2. Margin < +0.12 (+0.05): strict hysteresis prevents false flip!
    let _ = eng.process_key(sid, special_key(0x35, 0x1B), NOW);
    let r2 = type_ascii(&mut eng, sid, "paodekuai");
    let weak = MapReranker::boxed_arc(
        vec![("跑得快", 0.05), ("跑的快", 0.0), ("跑地快", -1.0)],
        -2.0,
    );
    let p2 = eng
        .rescore_session_with_external_reranker(sid, r2.generation_id, &weak, NOW)
        .expect("rescore must succeed");
    assert_eq!(
        p2.candidates[0].text, "跑的快",
        "sub-threshold margin must not flip de-particle"
    );
}

#[test]
fn e2e_1219_external_reranker_preserves_datetime_emoji_and_live_entity_anchors() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_C);
    let reranker = MapReranker::boxed_arc(vec![], 0.0);

    // 1. DateTime anchor survives external rescore (`riqi` -> slot #1 `日期`, slots #2+ dates).
    let r_dt = type_ascii(&mut eng, sid, "riqi");
    let res_dt = eng
        .rescore_session_with_external_reranker(sid, r_dt.generation_id, &reranker, NOW)
        .unwrap();
    assert_eq!(res_dt.candidates[0].text, "日期");
    assert!(
        res_dt
            .candidates
            .iter()
            .skip(1)
            .any(|c| is_ephemeral_date_time_expansion("riqi", &c.text))
    );
    let _ = eng.process_key(sid, special_key(0x35, 0x1B), NOW);

    // 2. Emoji anchor survives external rescore (`kaixin`).
    let r_em = type_ascii(&mut eng, sid, "kaixin");
    let res_em = eng
        .rescore_session_with_external_reranker(sid, r_em.generation_id, &reranker, NOW)
        .unwrap();
    assert_eq!(res_em.candidates[0].text, "开心");
    assert!(res_em.candidates.iter().any(|c| c.kind == MatchKind::Emoji));
    let _ = eng.process_key(sid, special_key(0x35, 0x1B), NOW);

    // 3. Live screen entity exact match survives external rescore!
    eng.ingest_live_context_text_for_app("BidirEditTagger", APP_C);
    let r_ent = type_ascii(&mut eng, sid, "bidiredittagger");
    let res_ent = eng
        .rescore_session_with_external_reranker(sid, r_ent.generation_id, &reranker, NOW)
        .unwrap();
    assert_eq!(res_ent.candidates[0].text, "BidirEditTagger");
}

#[test]
fn e2e_1220_entity_scope_app_vs_global_pass1_isolation_vs_memory_line() {
    let mut eng = synthetic_engine();
    let sid_a = eng.create_session(APP_A);
    let sid_b = eng.create_session(APP_B);

    // Passive app-scoped capture in APP_A.
    eng.ingest_live_context_text_for_app("GhosttyShader", APP_A);
    let p_a = eng.voice_bias_prompt(sid_a, NOW);
    let p_b = eng.voice_bias_prompt(sid_b, NOW);

    assert!(pass1_line(&p_a).contains("GhosttyShader"));
    assert!(
        !pass1_line(&p_b).contains("GhosttyShader"),
        "Pass-1 Line 1 in APP_B must not leak APP_A passive entity: {p_b}"
    );
    assert!(
        p_b.lines()
            .any(|l| l.starts_with("memory:") && l.contains("GhosttyShader")),
        "Pass-2 `memory:` line remains unified across apps: {p_b}"
    );
}

#[test]
fn e2e_1221_voice_bias_prompt_flags_debug_dir_history_and_confusions() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = ChimeEngine::with_data_dir(dir.path(), None).unwrap();
    let mut cfg = eng.config().clone();
    cfg.voice.context_biasing = true;
    cfg.voice.debug_mode = true;
    eng.update_config(cfg).unwrap();

    let sid = eng.create_session(APP_A);
    eng.ingest_live_context_text_for_app("ChronosEngine", APP_A);
    eng.record_voice_commit(sid, "刚才在测试 ChronosEngine 的吞吐。", NOW);
    assert!(eng.upsert_personal_confusion("Chronus", "ChronosEngine", 2, NOW));

    let prompt = eng.voice_bias_prompt(sid, NOW);
    assert!(pass1_line(&prompt).contains("ChronosEngine"));
    assert!(prompt.lines().any(|l| l.starts_with("memory:")));
    assert!(prompt.lines().any(|l| l.starts_with("debug_dir:")));
    assert!(
        prompt
            .lines()
            .any(|l| l.starts_with("history:") && l.contains("ChronosEngine"))
    );
    assert!(
        prompt
            .lines()
            .any(|l| l.starts_with("confusions:") && l.contains("Chronus=>ChronosEngine=>2"))
    );

    // Disabling `voice.context_biasing` makes prompt strictly empty!
    let mut cfg_off = eng.config().clone();
    cfg_off.voice.context_biasing = false;
    eng.update_config(cfg_off).unwrap();
    assert!(eng.voice_bias_prompt(sid, NOW).is_empty());
}

#[test]
fn e2e_1222_polish_voice_transcript_styles_custom_fillers_quotes_and_variants() {
    // 1. `output_style = "raw"` bypasses both custom fillers and variant normalization.
    let mut cfg_raw = ChimeConfig::default();
    cfg_raw.voice.output_style = "raw".to_string();
    cfg_raw.voice.custom_fillers = "那个, 就是说".to_string();
    cfg_raw.normalize_variants = true;
    let mut eng_raw = synthetic_engine_with_cfg(cfg_raw);
    let s_raw = eng_raw.create_session(APP_C);
    assert_eq!(
        eng_raw.polish_voice_transcript(s_raw, "  那个，一部份人难以想像。  "),
        "那个，一部份人难以想像。"
    );

    // 2. `light_clean` strips custom fillers outside quotes, preserves quoted mentions, and
    //    normalizes variants (`一部份` -> `一部分`, `想像` -> `想象`)!
    let mut cfg_clean = ChimeConfig::default();
    cfg_clean.voice.output_style = "light_clean".to_string();
    cfg_clean.voice.custom_fillers = "那个；就是说\nuh".to_string();
    cfg_clean.normalize_variants = true;
    let mut eng_clean = synthetic_engine_with_cfg(cfg_clean);
    let s_clean = eng_clean.create_session(APP_C);
    let out = eng_clean.polish_voice_transcript(
        s_clean,
        "那个，一部份人说“那个”和「就是说」难以想像，uh push。",
    );
    assert!(out.contains("一部分人"), "variants should normalize: {out}");
    assert!(out.contains("想象"), "variants should normalize: {out}");
    assert!(
        out.contains("“那个”"),
        "double-quoted filler must survive: {out}"
    );
    assert!(
        out.contains("「就是说」"),
        "corner-quoted filler must survive: {out}"
    );
    assert!(
        !out.starts_with("那个"),
        "leading unquoted filler must be stripped: {out}"
    );
    assert!(
        out.contains("push"),
        "ASCII word-boundary guard must keep `push` intact: {out}"
    );

    // 3. `normalize_variants = false` keeps `一部份` untouched while still stripping custom
    //    fillers.
    let mut cfg_nv = ChimeConfig::default();
    cfg_nv.voice.output_style = "written_polish".to_string();
    cfg_nv.voice.custom_fillers = "那个".to_string();
    cfg_nv.normalize_variants = false;
    let mut eng_nv = synthetic_engine_with_cfg(cfg_nv);
    let s_nv = eng_nv.create_session(APP_C);
    let out_nv = eng_nv.polish_voice_transcript(s_nv, "那个，一部份人同意。");
    assert_eq!(out_nv, "一部份人同意。");
}

#[test]
fn e2e_1223_entity_extraction_accepts_tech_oov_and_filters_noise_chrome_typos() {
    let mut eng = synthetic_engine();
    let snippet = "\
        BidirEditTagger MLX CUDA beam_decoder.rs Phase 1 RFC 121 陈晓岚 ttys017 e2cfe1790 Untitled \
                   Finder Safari Please improove localhost ";
    eng.ingest_live_context_text_for_app(snippet, APP_A);
    let ents = eng.active_live_entities();

    for expected in [
        "BidirEditTagger",
        "MLX",
        "CUDA",
        "beam_decoder",
        "Phase 1",
        "RFC 121",
        "陈晓岚",
    ] {
        assert!(
            ents.iter().any(|e| e == expected),
            "high-info entity `{expected}` missing from {ents:?}"
        );
    }
    for noise in [
        "ttys017",
        "e2cfe1790",
        "Untitled",
        "Finder",
        "Safari",
        "Please",
        "improove",
        "localhost",
    ] {
        assert!(
            !ents.iter().any(|e| e.eq_ignore_ascii_case(noise)),
            "noise token `{noise}` leaked into live entities: {ents:?}"
        );
    }
}

#[test]
fn e2e_1224_voice_correction_ascii_token_expansion_and_numeral_template() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_A);

    // 1. Intra-token ASCII expansion: `F1` -> `Fn` learns full token `Fn`.
    let diff1 = eng.record_voice_correction(sid, "按住 F1 说话", "按住 Fn 说话", NOW);
    assert_eq!(diff1.as_deref(), Some("Fn"));

    // 2. Numeral-slot phrase correction (`face one` -> `phase 1`) synthesizes `<word> <n>`
    //    template!
    let diff2 =
        eng.record_voice_correction(sid, "enter face one now", "enter phase 1 now", NOW + 2);
    assert_eq!(diff2.as_deref(), Some("phase 1"));
    assert!(
        eng.personal_confusions()
            .iter()
            .any(|c| c.canonical.contains("phase") && c.confirm_count >= 2),
        "confusion map should store `face one -> phase 1` + numeral template: {:?}",
        eng.personal_confusions()
    );
}

#[test]
fn e2e_1225_in_field_manual_edit_observer_detects_post_voice_edit_within_90s() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_A);
    let now_secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();

    eng.record_voice_commit(sid, "we start face one and face two today", now_secs);
    // Live AX snapshot reflects user manually fixing `face one` -> `phase 1`.
    let _ = eng.ingest_live_context_text_for_app("we start phase 1 and phase 2 today", APP_A);

    let confs = eng.personal_confusions();
    assert!(
        confs.iter().any(|c| c.canonical.contains("phase")),
        "in-field manual edit observer must capture `face one -> phase 1`: {confs:?}"
    );
    assert!(
        eng.active_live_entities()
            .iter()
            .any(|e| e.contains("phase")),
        "repaired phrase must be promoted into live entities"
    );
}

#[test]
fn e2e_1226_cross_modal_inline_english_keyboard_repair_after_voice_commit() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_A);
    let _ = eng.toggle_inline_english(sid);

    // Voice mishears `Synapse` as `cineapps`, `RFC` as `IFC`, `TestFlight` as `TestFly`.
    eng.record_voice_commit(sid, "we deployed cineapps and IFC via TestFly", NOW);

    for word in ["Synapse", "RFC", "TestFlight"] {
        let _ = type_ascii(&mut eng, sid, word);
        let _ = eng.process_key(sid, special_key(0x31, b' '), NOW + 10);
    }

    let confs = eng.personal_confusions();
    for canon in ["Synapse", "RFC", "TestFlight"] {
        assert!(
            confs.iter().any(|c| c.canonical == canon),
            "inline-English repair `{canon}` should be recorded in personal_confusions: {confs:?}"
        );
    }
}

#[test]
fn e2e_1227_cross_modal_cjk_keyboard_repair_after_voice_commit() {
    let mut eng = synthetic_engine();
    let sid_a = eng.create_session(APP_A);
    let sid_b = eng.create_session(APP_B);

    // Voice mishears `瘦金体` as `受精体`; user types `shoujinti` -> `瘦金体` within 60s.
    eng.record_voice_commit(sid_a, "宋徽宗的受精体非常有名", NOW);
    let _ = type_ascii(&mut eng, sid_a, "shoujinti");
    let commit = eng.process_key(sid_a, special_key(0x31, b' '), NOW + 15);
    assert_eq!(commit.committed_text, "瘦金体");

    // Promoted globally via `promote_live_entity`, so even APP_B Pass-1 sees `瘦金体`!
    let p_b = eng.voice_bias_prompt(sid_b, NOW + 20);
    assert!(
        pass1_line(&p_b).contains("瘦金体"),
        "CJK keyboard repair of voice must promote globally: {p_b}"
    );
}

#[test]
fn e2e_1228_voice_debug_event_json_detects_voice_after_delete_repair() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_A);

    eng.record_voice_commit(sid, "我们讨论了受精体", NOW);
    let payload = serde_json::json!({
        "stop_reason": "release",
        "audio_ms": 950,
        "pass1_ms": 42,
        "pass2_ms": 58,
        "pass1_draft": "瘦金体",
        "final_text": "瘦金体",
        "model_version": "wave10-q4"
    })
    .to_string();
    eng.record_voice_debug_event_json(sid, &payload, (NOW + 10) * 1000);

    assert!(
        eng.personal_confusions()
            .iter()
            .any(|c| c.slip_raw == "受精体" && c.canonical == "瘦金体"),
        "voice-after-delete repair must record `受精体 -> 瘦金体`: {:?}",
        eng.personal_confusions()
    );
}

#[test]
fn e2e_1229_sync_surrounding_with_right_composing_guard_and_live_ingest() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_C);

    // Idle sync populates both left/right AND ingests high-info entities from surrounding text!
    eng.sync_surrounding_context_with_right(sid, "在讨论 QuantumRouter", "和 MetalEngine");
    let ents = eng.active_live_entities();
    assert!(ents.iter().any(|e| e == "QuantumRouter"));
    assert!(ents.iter().any(|e| e == "MetalEngine"));

    // Mid-composing sync must NOT clobber active composing preedit OR left_context
    // (`QuantumRouter`), so committing `你好` preserves Pangu leading space after `QuantumRouter`!
    let r = type_ascii(&mut eng, sid, "nihao");
    assert_eq!(r.candidates[0].text, "你好");
    eng.sync_surrounding_context_with_right(sid, "", "");
    let c = eng.process_key(sid, special_key(0x31, b' '), NOW);
    assert_eq!(c.committed_text, " 你好");
}

#[test]
fn e2e_1230_tuning_config_mutation_and_fusion_score_algebra() {
    let mut eng = synthetic_engine();
    let mut tuning = TuningConfig::default();
    tuning.entity.live_session_boost = 4.25;
    tuning.timing.commit_flush_timeout_ms = 95;
    tuning.fusion.enabled = true;
    eng.set_tuning_config(tuning);
    let read_back = eng.tuning_config();
    assert!((read_back.entity.live_session_boost - 4.25).abs() < 1e-6);
    assert_eq!(read_back.timing.commit_flush_timeout_ms, 95);

    // Higher user habit boost must strictly increase fusion score for exact matches.
    let s_low = read_back
        .fusion
        .score(-5.0, 0.0, -1.0, false, 0.0, 0.0, true);
    let s_high = read_back
        .fusion
        .score(-5.0, 0.0, -1.0, false, 3.0, 1.0, true);
    assert!(s_high > s_low);
}

#[test]
fn e2e_1231_voice_bias_prompt_canonical_ascii_casing_and_suppression() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_A);

    // Canonical casing preference: `PyTorch` beats `pytorch`.
    eng.ingest_live_context_text_for_app("pytorch PyTorch", APP_A);
    let p1 = eng.voice_bias_prompt(sid, NOW);
    assert!(p1.contains("PyTorch"), "prompt={p1}");

    // Suppressed slip (`小居委` corrected to `肖军伟` + consolidated) is excluded from prompt!
    eng.ingest_live_context_text_for_app("小居委", APP_A);
    let _ = eng.record_voice_correction(sid, "小居委", "肖军伟", NOW + 1);
    let _ = eng.consolidate_personal_entities(NOW + 2, true);
    let p2 = eng.voice_bias_prompt(sid, NOW + 3);
    assert!(p2.contains("肖军伟"));
    assert!(
        !pass1_line(&p2).contains("小居委"),
        "suppressed slip `小居委` must not appear in Pass-1 prompt: {p2}"
    );
    assert!(
        !p2.lines()
            .any(|l| l.starts_with("memory:") && l.contains("小居委")),
        "suppressed slip `小居委` must not appear in memory line: {p2}"
    );
}

#[test]
fn e2e_1232_shuangpin_datetime_reanchor_after_external_rescore_zero_habit_pollution() {
    for (scheme, keys, top1) in [
        (ShuangpinScheme::Full, "riqi", "日期"),
        (ShuangpinScheme::Xiaohe, "uijm", "时间"),
        (ShuangpinScheme::Ziranma, "xyqi", "星期"),
    ] {
        let mut cfg = ChimeConfig::default();
        cfg.scheme = scheme;
        let mut eng = synthetic_engine_with_cfg(cfg);
        let sid = eng.create_session(APP_C);
        let reranker = MapReranker::boxed_arc(vec![], 0.0);

        let r = type_ascii(&mut eng, sid, keys);
        let res = eng
            .rescore_session_with_external_reranker(sid, r.generation_id, &reranker, NOW)
            .unwrap();
        assert_eq!(res.candidates[0].text, top1);

        // Pick ephemeral date/time slot #2 -> must NOT increase habit_count!
        let before = eng.user_store().habit_count();
        let c = eng.select_candidate_global(sid, 1, NOW);
        assert!(is_ephemeral_date_time_expansion(keys, &c.committed_text));
        assert_eq!(
            eng.user_store().habit_count(),
            before,
            "{scheme:?} `{keys}` ephemeral pick must never pollute user_habits"
        );
    }
}

// ============================================================================
// Axis F: 8-Dimensional Full Lifecycle Closure & Multi-Turn Persistence
// (`E2E-1233` .. `E2E-1248`, 16 tests)
// ============================================================================

#[test]
fn e2e_1233_voice_commit_to_correction_to_prompt_and_sqlite_restart_closure() {
    let dir = tempfile::tempdir().unwrap();
    {
        let mut eng = ChimeEngine::with_data_dir(dir.path(), None).unwrap();
        let sid = eng.create_session(APP_A);
        eng.record_voice_commit(sid, "我们需要排查一下受精体字库", NOW);
        let repaired = eng.record_voice_correction(
            sid,
            "我们需要排查一下受精体字库",
            "我们需要排查一下瘦金体字库",
            NOW + 3,
        );
        // Minimal character-level diff strips shared prefix and shared suffix `体字库` -> `受精` ->
        // `瘦金`.
        assert_eq!(repaired.as_deref(), Some("瘦金"));
        let p = eng.voice_bias_prompt(sid, NOW + 5);
        assert!(p.contains("瘦金"));
        assert!(p.contains("受精=>瘦金=>2"));
    }

    // Reopen engine: confusion map & persisted voice prompt survive cleanly!
    let mut eng2 = ChimeEngine::with_data_dir(dir.path(), None).unwrap();
    let sid2 = eng2.create_session(APP_A);
    assert!(
        eng2.personal_confusions()
            .iter()
            .any(|c| c.slip_raw == "受精" && c.canonical == "瘦金")
    );
    assert!(
        eng2.voice_bias_prompt(sid2, NOW + 10)
            .contains("受精=>瘦金=>2")
    );
}

#[test]
fn e2e_1234_in_field_edit_observer_deduplicates_repeated_snapshots_and_persists() {
    let dir = tempfile::tempdir().unwrap();
    let now_secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    {
        let mut eng = ChimeEngine::with_data_dir(dir.path(), None).unwrap();
        let sid = eng.create_session(APP_A);
        eng.record_voice_commit(sid, "we run face one test today", now_secs);
        // Feed identical corrected snapshot 5 times -> deduplicated cleanly!
        for _ in 0..5 {
            let _ = eng.ingest_live_context_text_for_app("we run phase 1 test today", APP_A);
        }
        let matching: Vec<_> = eng
            .personal_confusions()
            .iter()
            .filter(|c| c.canonical == "phase 1")
            .collect();
        assert_eq!(matching.len(), 1, "repeated AX snapshots must deduplicate");
    }

    let eng2 = ChimeEngine::with_data_dir(dir.path(), None).unwrap();
    assert!(
        eng2.personal_confusions()
            .iter()
            .any(|c| c.canonical == "phase 1")
    );
}

#[test]
fn e2e_1235_personal_confusion_full_crud_enable_disable_delete_lifecycle() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = ChimeEngine::with_data_dir(dir.path(), None).unwrap();
    let sid = eng.create_session(APP_A);

    assert!(eng.upsert_personal_confusion("Kuber", "Kubernetes", 2, NOW));
    assert!(
        eng.voice_bias_prompt(sid, NOW)
            .contains("Kuber=>Kubernetes=>2")
    );

    // Disable -> stays in table but vanishes from active prompt!
    assert!(eng.set_personal_confusion_enabled("Kuber", false));
    assert!(
        !eng.voice_bias_prompt(sid, NOW)
            .contains("Kuber=>Kubernetes")
    );

    // Re-enable -> immediately returns to prompt!
    assert!(eng.set_personal_confusion_enabled("Kuber", true));
    assert!(
        eng.voice_bias_prompt(sid, NOW)
            .contains("Kuber=>Kubernetes=>2")
    );

    // Delete -> gone from both RAM and persisted DB!
    assert!(eng.delete_personal_confusion("Kuber"));
    assert!(
        eng.personal_confusions()
            .iter()
            .all(|c| c.canonical != "Kubernetes")
    );
    drop(eng);

    let eng2 = ChimeEngine::with_data_dir(dir.path(), None).unwrap();
    assert!(
        eng2.personal_confusions()
            .iter()
            .all(|c| c.canonical != "Kubernetes")
    );
}

#[test]
fn e2e_1236_nightly_evolution_dry_run_promote_rollback_reset_and_relearn() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = ChimeEngine::with_data_dir(dir.path(), None).unwrap();
    seed_vocab(eng.lexicon_mut());
    let sid = eng.create_session(APP_A);

    // Seed verified voice correction & keyboard commits.
    eng.record_voice_commit(sid, "受精体测试", NOW);
    let _ = eng.record_voice_correction(sid, "受精体测试", "瘦金体测试", NOW + 2);

    // 1. Dry-run produces report without mutating persisted evolution history.
    let dry_opts = NightlyEvolutionOptions {
        force: true,
        dry_run: true,
        enable_lora: false,
        enable_resident_llm_review: false,
        now_secs: NOW + 100,
    };
    let dry_rep = eng.run_nightly_evolution(&dry_opts);
    assert!(!dry_rep.day_key.is_empty());
    assert!(eng.recent_evolution_reports(5).is_empty());

    // 2. Real nightly run records evolution report.
    let real_opts = NightlyEvolutionOptions {
        force: true,
        dry_run: false,
        enable_lora: false,
        enable_resident_llm_review: false,
        now_secs: NOW + 200,
    };
    let real_rep = eng.run_nightly_evolution(&real_opts);
    assert!(!real_rep.day_key.is_empty());
    assert!(!eng.recent_evolution_reports(5).is_empty());

    // 3. Rollback and full reset clear personalization cleanly, then re-learn works!
    let _ = eng.rollback_personalization();
    eng.reset_personalization();
    assert!(eng.personal_confusions().is_empty());
    assert!(eng.recent_evolution_reports(5).is_empty());

    assert!(eng.upsert_personal_confusion("K8sSlip", "Kubernetes", 2, NOW + 300));
    assert_eq!(eng.personal_confusions().len(), 1);
}

#[test]
fn e2e_1237_entity_consolidation_lifecycle_surfaces_in_memory_prompt() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = ChimeEngine::with_data_dir(dir.path(), None).unwrap();
    seed_vocab(eng.lexicon_mut());
    let sid_a = eng.create_session(APP_A);
    let sid_b = eng.create_session(APP_B);

    // Commit `瘦金体` multiple times across two apps to qualify for daily consolidation.
    for step in 0..3u64 {
        let _ = type_ascii(&mut eng, sid_a, "shoujinti");
        let _ = eng.process_key(sid_a, special_key(0x31, b' '), NOW + step);
        let _ = type_ascii(&mut eng, sid_b, "shoujinti");
        let _ = eng.process_key(sid_b, special_key(0x31, b' '), NOW + 10 + step);
    }

    let report = eng.consolidate_personal_entities(NOW + 100, true);
    assert!(report.ran);
    assert!(report.active_entities >= 1);
    eng.clear_live_context();

    let prompt = eng.voice_bias_prompt(sid_a, NOW + 120);
    assert!(
        prompt.contains("瘦金体"),
        "consolidated entity must appear in voice_bias_prompt memory line: {prompt}"
    );
}

#[test]
fn e2e_1238_app_scoped_entity_upgraded_to_global_stays_global_after_passive_touch() {
    let mut eng = synthetic_engine();
    let sid_a = eng.create_session(APP_A);
    let sid_b = eng.create_session(APP_B);
    let sid_c = eng.create_session(APP_C);

    // Step 1: passive capture in APP_A -> invisible in APP_B & APP_C Line-1.
    eng.ingest_live_context_text_for_app("TensorKernel", APP_A);
    assert!(pass1_line(&eng.voice_bias_prompt(sid_a, NOW)).contains("TensorKernel"));
    assert!(!pass1_line(&eng.voice_bias_prompt(sid_b, NOW)).contains("TensorKernel"));

    // Step 2: explicit voice correction upgrades `TensorKernel` to Global!
    let _ = eng.record_voice_correction(sid_a, "TensorCornel", "TensorKernel", NOW + 1);
    assert!(pass1_line(&eng.voice_bias_prompt(sid_b, NOW + 2)).contains("TensorKernel"));
    assert!(pass1_line(&eng.voice_bias_prompt(sid_c, NOW + 2)).contains("TensorKernel"));

    // Step 3: later passive touch in APP_A must NEVER downgrade Global back to App(APP_A)!
    eng.ingest_live_context_text_for_app("TensorKernel", APP_A);
    assert!(
        pass1_line(&eng.voice_bias_prompt(sid_c, NOW + 3)).contains("TensorKernel"),
        "Global entity must never be downgraded by passive app-scoped touch"
    );
}

#[test]
fn e2e_1239_discourse_history_vs_verified_rolling_context_asymmetry() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_A);

    // Unverified voice commit populates `history:` ONLY, NOT Pass-1 Line-1 rolling fallback!
    eng.record_voice_commit(sid, "UnverifiedHallucinationAlpha", NOW);
    let p1 = eng.voice_bias_prompt(sid, NOW);
    assert!(
        !pass1_line(&p1).contains("UnverifiedHallucinationAlpha"),
        "unverified voice commit must NEVER enter Pass-1 Line-1: {p1}"
    );
    assert!(
        eng.active_discourse_history(APP_A)
            .is_some_and(|h| h.contains("UnverifiedHallucinationAlpha"))
    );

    // Verified voice correction DOES enter rolling context & Pass-1 Line-1!
    let _ = eng.record_voice_correction(
        sid,
        "UnverifiedHallucinationAlpha",
        "VerifiedQuantumEngine",
        NOW + 5,
    );
    let p2 = eng.voice_bias_prompt(sid, NOW + 6);
    assert!(pass1_line(&p2).contains("VerifiedQuantumEngine"));
}

#[test]
fn e2e_1240_live_entity_stage1_exact_injection_and_clear_closure() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_A);

    eng.ingest_live_context_text_for_app("BidirEditTagger", APP_A);
    let r1 = type_ascii(&mut eng, sid, "bidiredittagger");
    assert_eq!(r1.candidates[0].text, "BidirEditTagger");
    let c = eng.process_key(sid, special_key(0x31, b' '), NOW);
    assert_eq!(c.committed_text, "BidirEditTagger");

    // Clear live context removes transient Frame-0 injection for untouched entities.
    eng.ingest_live_context_text_for_app("EphemeralWidget", APP_A);
    eng.clear_live_context();
    assert!(eng.active_live_entities().is_empty());
}

#[test]
fn e2e_1241_live_entity_stage1_prefix_completion_commits_exclusively_via_tab() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_A);

    eng.ingest_live_context_text_for_app("ZyrxRuntime", APP_A);
    // `zyrx` is non-segmentable Pinyin of length >= 4 and a unique prefix of `zyrxruntime`.
    let r = type_ascii(&mut eng, sid, "zyrx");
    // Sacred Bar Exactness Invariant: `ZyrxRuntime` (MatchKind::Completion) is extracted out of
    // numbered candidates into `tab_completion`!
    assert!(
        r.candidates.iter().all(|c| c.text != "ZyrxRuntime"),
        "Completion must never leak into numbered bar: {:?}",
        r.candidates
    );
    // Pressing Tab commits `ZyrxRuntime`!
    let tab = eng.process_key(sid, special_key(0x30, b'\t'), NOW);
    assert!(tab.handled);
    assert_eq!(tab.committed_text, "ZyrxRuntime");
}

#[test]
fn e2e_1242_external_reranker_rescore_commit_learns_habit_for_next_turn() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_C);
    let reranker = MapReranker::boxed_arc(vec![("拟好", 15.0), ("你好", -5.0)], -10.0);

    // Rescore lifts `拟好` to #1; committing it twice teaches `user_store` even without reranker!
    for step in 0..2u64 {
        let r = type_ascii(&mut eng, sid, "nihao");
        let res = eng
            .rescore_session_with_external_reranker(sid, r.generation_id, &reranker, NOW + step)
            .unwrap();
        assert_eq!(res.candidates[0].text, "拟好");
        let c = eng.process_key(sid, special_key(0x31, b' '), NOW + step);
        assert_eq!(c.committed_text, "拟好");
    }

    // Next turn WITHOUT external reranker: Stage-1 already ranks `拟好` at #1!
    let r_plain = type_ascii(&mut eng, sid, "nihao");
    assert_eq!(r_plain.candidates[0].text, "拟好");
}

#[test]
fn e2e_1243_inline_english_spoken_numeral_phrase_repairs_voice_slip() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_A);
    let _ = eng.toggle_inline_english(sid);

    eng.record_voice_commit(sid, "please check face 1 before merge", NOW);
    // Type `phase 1 ` in inline English mode within 60s -> captures `<word> <num>` & repairs!
    for b in b"phase 1" {
        let _ = eng.process_key(sid, char_key(*b), NOW + 5);
    }
    let _ = eng.process_key(sid, special_key(0x31, b' '), NOW + 5);

    assert!(
        eng.personal_confusions()
            .iter()
            .any(|c| c.canonical.contains("phase")),
        "inline-English `<word> <num>` phrase should learn post-voice repair: {:?}",
        eng.personal_confusions()
    );
}

#[test]
fn e2e_1244_alternating_voice_and_keyboard_turns_close_context_cleanly() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_C);

    eng.record_voice_commit(sid, "今天去了银行", NOW);
    // Voice commit populated left context ending in `银行` -> bigram boosts `行长`!
    let r1 = type_ascii(&mut eng, sid, "hangzhang");
    assert_eq!(r1.candidates[0].text, "行长");
    let c1 = eng.process_key(sid, special_key(0x31, b' '), NOW + 1);
    assert_eq!(c1.committed_text, "行长");

    // Idle cursor move resets rolling context, then fresh voice commit starts clean turn.
    let _ = eng.process_key(sid, special_key(0x7B, 0), NOW + 2);
    eng.record_voice_commit(sid, "第二句语音", NOW + 3);
    let hist = eng.active_discourse_history(APP_C).unwrap();
    assert!(hist.contains("今天去了银行"));
    assert!(hist.contains("行长"));
    assert!(hist.contains("第二句语音"));
}

#[test]
fn e2e_1245_voice_commit_on_nonexistent_and_destroyed_session_safe() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_A);
    eng.destroy_session(sid);

    eng.record_voice_commit(sid, "幽灵会话文本", NOW);
    eng.record_voice_commit(999_999, "不存在的会话", NOW);
    assert!(eng.active_discourse_history(APP_A).is_none());
}

#[test]
fn e2e_1246_voice_debug_event_persists_voice_repair_across_restart() {
    let dir = tempfile::tempdir().unwrap();
    {
        let mut eng = ChimeEngine::with_data_dir(dir.path(), None).unwrap();
        let sid = eng.create_session(APP_A);
        eng.record_voice_commit(sid, "请检查受精体字体", NOW);
        let payload = serde_json::json!({
            "stop_reason": "release",
            "audio_ms": 600,
            "final_text": "瘦金体",
            "model_version": "wave10"
        })
        .to_string();
        eng.record_voice_debug_event_json(sid, &payload, (NOW + 5) * 1000);
    }

    let eng2 = ChimeEngine::with_data_dir(dir.path(), None).unwrap();
    assert!(
        eng2.personal_confusions()
            .iter()
            .any(|c| c.slip_raw == "受精体" && c.canonical == "瘦金体")
    );
}

#[test]
fn e2e_1247_sync_surrounding_empty_clears_inline_english_tracking() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_C);
    let _ = eng.toggle_inline_english(sid);

    // Start typing `te`, then host client moves cursor to start of empty field!
    for b in b"te" {
        let _ = eng.process_key(sid, char_key(*b), NOW);
    }
    eng.sync_surrounding_context(sid, "");
    // Typing `h ` now only sees `"h"`, NOT `"teh"`, so auto-correct must NOT fire!
    let _ = eng.process_key(sid, char_key(b'h'), NOW);
    let sp = eng.process_key(sid, special_key(0x31, b' '), NOW);
    assert!(
        !sp.handled,
        "clearing surrounding left must reset inline English word_buffer"
    );
}

#[test]
fn e2e_1248_with_data_dir_persists_voice_config_and_custom_fillers_across_restart() {
    let dir = tempfile::tempdir().unwrap();
    {
        let mut eng = ChimeEngine::with_data_dir(dir.path(), None).unwrap();
        let mut cfg = eng.config().clone();
        cfg.voice.enabled = true;
        cfg.voice.output_style = "written_polish".to_string();
        cfg.voice.custom_fillers = "那个, 然后呢".to_string();
        cfg.voice.trigger_mode = "hybrid".to_string();
        eng.update_config(cfg).unwrap();
    }

    let mut eng2 = ChimeEngine::with_data_dir(dir.path(), None).unwrap();
    assert!(eng2.config().voice.enabled);
    assert_eq!(eng2.config().voice.output_style, "written_polish");
    assert_eq!(eng2.config().voice.custom_fillers, "那个, 然后呢");
    assert_eq!(eng2.config().voice.trigger_mode, "hybrid");

    let sid = eng2.create_session(APP_C);
    assert_eq!(
        eng2.polish_voice_transcript(sid, "那个，然后呢，发布成功。"),
        "发布成功。"
    );
}

// ============================================================================
// Axis G: Differential, Algebraic & Metamorphic Oracle Verification
// (`E2E-1249` .. `E2E-1264`, 16 tests)
// ============================================================================

#[test]
fn e2e_1249_external_rescore_preserves_user_dict_and_negative_feedback_winner() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_C);

    // 1. User-dict `肖军伟` survives even when external reranker gives neutral/negative score.
    let r1 = type_ascii(&mut eng, sid, "xiaojunwei");
    assert_eq!(r1.candidates[0].text, "肖军伟");
    let hostile = MapReranker::boxed_arc(vec![("肖军伟", -3.0), ("小居委", 0.0)], -1.0);
    let res1 = eng
        .rescore_session_with_external_reranker(sid, r1.generation_id, &hostile, NOW)
        .unwrap();
    assert!(res1.candidates.iter().any(|c| c.text == "肖军伟"));
    let _ = eng.process_key(sid, special_key(0x35, 0x1B), NOW);

    // 2. Negative-feedback preferred candidate `拟好` remains present and boosted!
    for step in 0..3u64 {
        let r = type_ascii(&mut eng, sid, "nihao");
        let idx = r.candidates.iter().position(|c| c.text == "拟好").unwrap();
        let _ = eng.select_candidate_global(sid, idx, NOW + step);
    }
    let r2 = type_ascii(&mut eng, sid, "nihao");
    assert_eq!(r2.candidates[0].text, "拟好");
    let neutral = MapReranker::boxed_arc(vec![], 0.0);
    let res2 = eng
        .rescore_session_with_external_reranker(sid, r2.generation_id, &neutral, NOW + 5)
        .unwrap();
    assert_eq!(res2.candidates[0].text, "拟好");
}

#[test]
fn e2e_1250_datetime_reanchor_never_pollutes_user_habits_or_demotes_primary() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_C);
    let before = eng.user_store().habit_count();

    for (raw, primary) in [("riqi", "日期"), ("shijian", "时间"), ("xingqi", "星期")] {
        for step in 0..3u64 {
            let r = type_ascii(&mut eng, sid, raw);
            assert_eq!(r.candidates[0].text, primary);
            let c = eng.select_candidate_global(sid, 1, NOW + step);
            assert!(is_ephemeral_date_time_expansion(raw, &c.committed_text));
        }
        // Primary Chinese word MUST remain at slot #1!
        let check = type_ascii(&mut eng, sid, raw);
        assert_eq!(check.candidates[0].text, primary);
        let _ = eng.process_key(sid, special_key(0x35, 0x1B), NOW);
    }
    assert_eq!(eng.user_store().habit_count(), before);
}

#[test]
fn e2e_1251_entity_scope_algebraic_visibility_oracle() {
    let apps = ["", APP_A, APP_B, APP_C, APP_D];
    for &owner in &apps {
        let scope = EntityScope::from_bundle_id(owner);
        assert_eq!(scope.is_global(), owner.is_empty());
        for &viewer in &apps {
            let expected = owner.is_empty() || (!viewer.is_empty() && owner == viewer);
            assert_eq!(
                scope.visible_in_app(viewer),
                expected,
                "owner={owner:?} viewer={viewer:?}"
            );
        }
    }
}

#[test]
fn e2e_1252_voice_polish_idempotency_across_styles_fillers_and_variants() {
    let samples = [
        "那个，一部份人难以想像，然后呢，其实很好。",
        "我说的词儿是“那个”和「就是说」，不要删掉。",
        "  uh，测试 Rust 和 push 代码。  ",
        "   ",
        "正常的一句话。",
    ];
    for style in ["raw", "light_clean", "written_polish"] {
        let mut cfg = ChimeConfig::default();
        cfg.voice.output_style = style.to_string();
        cfg.voice.custom_fillers = "那个, 然后呢, 就是说, uh".to_string();
        cfg.normalize_variants = true;
        let mut eng = synthetic_engine_with_cfg(cfg);
        let sid = eng.create_session(APP_C);
        for s in samples {
            let once = eng.polish_voice_transcript(sid, s);
            let twice = eng.polish_voice_transcript(sid, &once);
            assert_eq!(
                twice, once,
                "polish must be idempotent for style={style} sample={s:?}"
            );
        }
    }
}

#[test]
fn e2e_1253_rolling_context_utf8_boundary_and_128_32_window_conservation() {
    let mut rc = RollingContext::default();
    let chunks = [
        "你好世界",
        "🦀👨‍👩‍👧‍👦",
        "e\u{0301}a\u{0308}",
        "ABC123",
        "「中文标点」",
    ];
    for step in 0..80 {
        let chunk = chunks[step % chunks.len()];
        rc.record_emitted(chunk);
        assert!(rc.left().chars().count() <= 128);
        assert_eq!(rc.last_char(), rc.left().chars().last());
        assert!(rc.left().ends_with(chunk));
    }

    let long_left = "甲乙丙丁🦀".repeat(60); // 300 chars
    let long_right = "戊己庚辛🚀".repeat(20); // 100 chars
    assert!(!rc.sync_surrounding(&long_left, &long_right));
    assert_eq!(rc.left().chars().count(), 128);
    assert_eq!(rc.right().chars().count(), 32);
    assert_eq!(rc.last_char(), rc.left().chars().last());
    assert!(long_left.ends_with(rc.left()));
    assert!(long_right.starts_with(rc.right()));
}

#[test]
fn e2e_1254_rolling_context_sync_surrounding_idempotency() {
    let mut rc = RollingContext::default();
    let l = "前置文本🦀".repeat(40);
    let r = "后置文本🚀".repeat(15);
    let _ = rc.sync_surrounding(&l, &r);
    let snap = rc.clone();
    let _ = rc.sync_surrounding(&l, &r);
    assert_eq!(rc, snap);
}

#[test]
fn e2e_1255_keystroke_buffer_randomized_algebraic_lockstep_oracle() {
    let mut buf = KeyStrokeBuffer::new();
    let mut seed: u64 = 0xCAFE_BABE_1234_5678;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for _ in 0..300 {
        match next() % 6 {
            0 | 1 => {
                let b = if next() % 5 == 0 {
                    b'\''
                } else {
                    b'a' + (next() % 26) as u8
                };
                buf.push(b, TouchKeyHint::default());
            }
            2 => {
                let _ = buf.pop();
            }
            3 => {
                buf.drain_prefix((next() % 5) as usize);
            }
            4 => {
                buf.strip_leading_apostrophes();
            }
            _ => {
                buf.replace_without_hints("nihao");
            }
        }
        assert_eq!(buf.len(), buf.hints().len());
        assert_eq!(buf.is_empty(), buf.as_str().is_empty());
    }
    let taken = buf.take_raw();
    assert!(buf.is_empty() && buf.hints().is_empty());
    assert!(taken.is_ascii());
}

#[test]
fn e2e_1256_generation_id_wrapping_and_session_id_strict_uniqueness() {
    let mut g = GenerationId(u64::MAX - 1);
    assert_eq!(g.bump(), GenerationId(u64::MAX));
    assert_eq!(g.bump(), GenerationId(0));
    assert_eq!(g.bump(), GenerationId(1));

    let mut eng = synthetic_engine();
    let mut ids = HashSet::new();
    for i in 0..50 {
        let sid = eng.create_session(format!("com.id.app{i}"));
        assert!(ids.insert(sid), "duplicate session_id {sid}");
    }
}

#[test]
fn e2e_1257_live_context_permutation_and_dedup_invariance() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_A);
    let terms = ["QuantumRouter", "MetalEngine", "ChronosCore"];
    for _ in 0..5 {
        for t in terms {
            eng.ingest_live_context_text_for_app(t, APP_A);
        }
    }
    let ents = eng.active_live_entities();
    assert_eq!(ents.len(), 3);
    let set: HashSet<&str> = ents.iter().map(String::as_str).collect();
    assert_eq!(set.len(), 3);
    assert_eq!(
        eng.voice_bias_prompt(sid, NOW),
        eng.voice_bias_prompt(sid, NOW)
    );
}

#[test]
fn e2e_1258_sanitize_corpus_text_idempotency_and_zero_secret_leak() {
    let corpus = "\
正常输入第一行
sk-proj-secret1234567890
ghp_abcdefghijklmnopqrstuvwxyz123456
AKIAIOSFODNN7EXAMPLE
-----BEGIN RSA PRIVATE KEY-----
eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9
xoxb-123456-789012-secret
联系我 alice@example.com 或 13912345678
正常输入第二行
";
    let (once, rep1) = sanitize_corpus_text(corpus);
    assert!(rep1.redacted_items >= 8);
    let joined = once.join("\n");
    for forbidden in [
        "sk-proj",
        "ghp_",
        "AKIA",
        "PRIVATE KEY",
        "eyJhbGci",
        "xoxb-",
        "alice@example.com",
        "13912345678",
    ] {
        assert!(!joined.contains(forbidden), "secret leaked: {forbidden}");
    }
    let (twice, _) = sanitize_corpus_text(&joined);
    assert_eq!(twice, once, "sanitize_corpus_text must be idempotent");
}

#[test]
fn e2e_1259_discourse_history_disjoint_across_apps_and_compaction_bounded() {
    let mut eng = synthetic_engine();
    let s_a = eng.create_session(APP_A);
    let s_b = eng.create_session(APP_B);

    // Push > 1,200 chars of multi-line UTF-8 into APP_A and distinct turns into APP_B.
    for i in 0..45u64 {
        eng.record_voice_commit(s_a, &format!("甲应用第{i:02}轮语音测试内容。🦀"), NOW + i);
    }
    eng.record_voice_commit(s_b, "乙应用独立内容。", NOW);

    let hist_a = eng.active_discourse_history(APP_A).unwrap();
    let hist_b = eng.active_discourse_history(APP_B).unwrap();
    assert!(hist_a.chars().count() <= 1200);
    assert!(!hist_a.contains("乙应用"));
    assert!(!hist_b.contains("甲应用"));
    assert!(hist_a.contains("甲应用第44轮"));
}

#[test]
fn e2e_1260_wysiwyg_lock_leaves_session_snapshot_bit_identical() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_C);
    let reranker = MapReranker::boxed_arc(vec![("拟好", 99.0)], -99.0);

    let _ = type_ascii(&mut eng, sid, "nihao");
    let moved = eng.process_key(sid, special_key(0x7C, 0), NOW);
    let slice_before = eng.candidates_slice(sid, 0, moved.total_candidates);
    assert!(
        eng.rescore_session_with_external_reranker(sid, moved.generation_id, &reranker, NOW)
            .is_none()
    );
    let slice_after = eng.candidates_slice(sid, 0, moved.total_candidates);
    assert_eq!(slice_before, slice_after);
}

#[test]
fn e2e_1261_raw_polish_mode_is_exact_trim_identity() {
    let mut cfg = ChimeConfig::default();
    cfg.voice.output_style = "raw".to_string();
    cfg.voice.custom_fillers = "那个, 就是, 测试".to_string();
    cfg.normalize_variants = true;
    let mut eng = synthetic_engine_with_cfg(cfg);
    let sid = eng.create_session(APP_C);

    for raw in [
        "  那个，测试一部份内容。  ",
        "\t为甚么难以想像\n",
        "",
        "   ",
    ] {
        assert_eq!(eng.polish_voice_transcript(sid, raw), raw.trim());
    }
}

#[test]
fn e2e_1262_voice_commit_purity_never_mutates_habits_or_confusions() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_A);
    let habits0 = eng.user_store().habit_count();
    let confs0 = eng.personal_confusions().len();

    for i in 0..10u64 {
        eng.record_voice_commit(sid, &format!("未验证识别输出{i} IFC NAPS"), NOW + i);
    }
    assert_eq!(eng.user_store().habit_count(), habits0);
    assert_eq!(eng.personal_confusions().len(), confs0);
    assert!(!pass1_line(&eng.voice_bias_prompt(sid, NOW + 20)).contains("NAPS"));
}

#[test]
fn e2e_1263_differential_polish_native_written_vs_non_native_without_mlx_worker() {
    let mut cfg = ChimeConfig::default();
    cfg.voice.output_style = "written_polish".to_string();
    cfg.voice.custom_fillers = "那个, 就是说".to_string();
    cfg.normalize_variants = true;
    let mut eng = synthetic_engine_with_cfg(cfg);
    let sid = eng.create_session(APP_C);

    for text in [
        "那个，一部份人难以想像。",
        "就是说，为甚么这样？",
        "“那个”不能被删除。",
    ] {
        let a = eng.polish_voice_transcript_ex(sid, text, true);
        let b = eng.polish_voice_transcript_ex(sid, text, false);
        assert_eq!(a, b);
    }
}

#[test]
fn e2e_1264_entity_scope_app_a_invisible_in_app_b_until_promoted() {
    let mut eng = synthetic_engine();
    let sid_a = eng.create_session(APP_A);
    let sid_b = eng.create_session(APP_B);

    eng.ingest_live_context_text_for_app("ScopedOnlySymbol", APP_A);
    assert!(pass1_line(&eng.voice_bias_prompt(sid_a, NOW)).contains("ScopedOnlySymbol"));
    assert!(!pass1_line(&eng.voice_bias_prompt(sid_b, NOW)).contains("ScopedOnlySymbol"));

    // Promote globally via correction -> immediately visible in APP_B Line-1!
    let _ = eng.record_voice_correction(sid_a, "ScopedOnlySimbol", "ScopedOnlySymbol", NOW + 1);
    assert!(pass1_line(&eng.voice_bias_prompt(sid_b, NOW + 2)).contains("ScopedOnlySymbol"));
}

// ============================================================================
// Axis H: Fault Injection, Hostile Inputs & Concurrency / Churn Torture
// (`E2E-1265` .. `E2E-1280`, 16 tests)
// ============================================================================

#[test]
fn e2e_1265_stale_zero_and_u64_max_generation_id_rejected_cleanly() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_C);
    let r = type_ascii(&mut eng, sid, "nihao");
    let reranker = MapReranker::boxed_arc(vec![("拟好", 10.0)], 0.0);

    for bad_gen in [
        0u64,
        r.generation_id.saturating_sub(1),
        r.generation_id.saturating_add(1),
        u64::MAX,
    ] {
        assert!(
            eng.rescore_session_with_external_reranker(sid, bad_gen, &reranker, NOW)
                .is_none(),
            "generation {bad_gen} (current={}) must be rejected",
            r.generation_id
        );
    }
    assert!(
        eng.rescore_session_with_external_reranker(999_999, r.generation_id, &reranker, NOW)
            .is_none()
    );
}

#[test]
fn e2e_1266_hostile_nan_inf_empty_and_short_external_reranker_scores() {
    let hostile_sets = [
        vec![f32::NAN, f32::NAN, f32::NAN],
        vec![f32::INFINITY, f32::NEG_INFINITY, f32::NAN],
        vec![f32::MAX, f32::MIN],
        vec![],
        vec![0.0],
    ];
    for scores in hostile_sets {
        let mut eng = synthetic_engine();
        let sid = eng.create_session(APP_C);
        let r = type_ascii(&mut eng, sid, "paodekuai");
        let reranker: Arc<dyn NeuralReranker> = Arc::new(HostileReranker(scores));
        let _ = eng.rescore_session_with_external_reranker(sid, r.generation_id, &reranker, NOW);
        let commit = eng.process_key(sid, special_key(0x31, b' '), NOW);
        assert!(
            !commit.committed_text.is_empty(),
            "session must commit cleanly after hostile reranker scores"
        );
    }
}

#[test]
fn e2e_1267_10kb_rolling_context_and_discourse_compaction_torture() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_C);
    let huge = "中文长上下文🦀BiDi\u{202E}ABC\n".repeat(500); // > 12 KB
    assert!(huge.len() > 10_000);

    eng.sync_surrounding_context_with_right(sid, &huge, &huge);
    eng.record_voice_commit(sid, &huge, NOW);

    let hist = eng.active_discourse_history(APP_C).unwrap();
    assert!(hist.chars().count() <= 1200);
    let r = type_ascii(&mut eng, sid, "nihao");
    assert_eq!(r.candidates[0].text, "你好");
}

#[test]
fn e2e_1268_rapid_50_app_switching_and_250_entity_eviction_bounds() {
    let mut eng = synthetic_engine();
    let mut sids = Vec::new();
    for app_i in 0..50u8 {
        let bundle = format!("com.switch.app{app_i:02}");
        let sid = eng.create_session(&bundle);
        sids.push((bundle.clone(), sid));
        for ent_j in 0..5u8 {
            let c1 = char::from(b'A' + (app_i % 26));
            let c2 = char::from(b'A' + ((app_i / 26) * 5 + ent_j) % 26);
            eng.ingest_live_context_text_for_app(&format!("SwitchEnt{c1}{c2}X"), &bundle);
        }
    }
    let active = eng.active_live_entities();
    assert!(active.len() <= 64, "cap violated: {}", active.len());
    // Check prompt stays bounded on surviving newest session.
    let (_, newest_sid) = sids.last().unwrap();
    let prompt = eng.voice_bias_prompt(*newest_sid, NOW);
    assert!(prompt.len() < 8_192);
}

#[test]
fn e2e_1269_hostile_empty_emoji_control_bidi_voice_bridge_inputs() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_C);
    let hostile_inputs = [
        "",
        "   \n\t\r  ",
        "\0\u{0001}\u{001F}\u{202E}\u{200B}\u{FEFF}",
        "🦀🚀🎉👨‍👩‍👧‍👦",
        "《「“未闭合引号",
    ];
    for s in hostile_inputs {
        eng.record_voice_commit(sid, s, NOW);
        let _ = eng.record_voice_correction(sid, s, "你好世界", NOW);
        let _ = eng.record_voice_correction(sid, "你好世界", s, NOW);
        let _ = eng.polish_voice_transcript(sid, s);
    }
    let r = type_ascii(&mut eng, sid, "nihao");
    assert_eq!(r.candidates[0].text, "你好");
}

#[test]
fn e2e_1270_hostile_custom_fillers_delimiters_overlap_and_all_filler_guard() {
    let mut cfg = ChimeConfig::default();
    cfg.voice.output_style = "light_clean".to_string();
    // Overlapping fillers, empty delimiter runs, regex metachars.
    cfg.voice.custom_fillers = ",,,;;;\n\n那个, 那个就是, .*+?[]( )\\".to_string();
    let mut eng = synthetic_engine_with_cfg(cfg);
    let sid = eng.create_session(APP_C);

    // If stripping fillers would erase ALL content, original input is preserved!
    assert_eq!(eng.polish_voice_transcript(sid, "那个"), "那个");
    // Longest-first overlap strips `那个就是` cleanly without leaving stray `就是`.
    assert_eq!(
        eng.polish_voice_transcript(sid, "那个就是，测试通过。"),
        "测试通过。"
    );
    // Unclosed quote does not panic.
    let unclosed = eng.polish_voice_transcript(sid, "“那个，测试");
    assert!(unclosed.contains("测试"));
}

#[test]
fn e2e_1271_hostile_voice_debug_event_json_payloads() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_A);
    let bad_payloads = [
        "",
        "{",
        "null",
        "[]",
        r#"{"audio_ms": "not_a_number"}"#,
        r#"{"final_text": "\u0000\u202E"}"#,
    ];
    for p in bad_payloads {
        eng.record_voice_debug_event_json(sid, p, 0);
        eng.record_voice_debug_event_json(sid, p, u64::MAX);
    }
    let r = type_ascii(&mut eng, sid, "nihao");
    assert_eq!(r.candidates[0].text, "你好");
}

#[test]
fn e2e_1272_hostile_personal_confusion_delimiters_escaped_in_prompt() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_A);

    // Empty / invalid keys rejected or safely handled.
    assert!(!eng.upsert_personal_confusion("", "Canon", 2, NOW));
    assert!(!eng.upsert_personal_confusion("Slip", "", 2, NOW));
    assert!(!eng.set_personal_confusion_enabled("missing_key", true));
    assert!(!eng.delete_personal_confusion("missing_key"));

    // Prompt serialization escapes `|`, `=>`, and newlines in `confusions:` line!
    let _ = eng.upsert_personal_confusion("bad|slip=>\n", "good|canon=>\r", 2, NOW);
    let prompt = eng.voice_bias_prompt(sid, NOW);
    if let Some(conf_line) = prompt.lines().find(|l| l.starts_with("confusions:")) {
        assert!(!conf_line.contains('\r'));
        // Each record has at most two `=>` separators (`slip=>canon=>count`).
        for part in conf_line.trim_start_matches("confusions:").split(" | ") {
            assert_eq!(
                part.matches("=>").count(),
                2,
                "corrupt confusion entry: {part}"
            );
        }
    }
}

#[test]
fn e2e_1273_secret_and_pii_torture_zero_leak_across_all_context_channels() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_A);
    let secrets = [
        "sk-proj-1234567890abcdef123456",
        "ghp_1234567890abcdefghijklmnopqrstuv",
        "AKIAIOSFODNN7EXAMPLE",
        "-----BEGIN PRIVATE KEY----- MIIEvgIBADAN",
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9",
        "password=SuperSecretPassword99",
        "contact bob@corp.example.com today",
        "call 13800138000 immediately",
        "commit deadbeef1234567890abcdef",
    ];
    for sec in secrets {
        assert_eq!(eng.ingest_live_context_text_for_app(sec, APP_A), 0);
        eng.sync_surrounding_context_with_right(sid, sec, sec);
        eng.record_voice_commit(sid, sec, NOW);
    }
    assert!(eng.active_live_entities().is_empty());
    assert!(eng.active_discourse_history(APP_A).is_none());
    let prompt = eng.voice_bias_prompt(sid, NOW);
    for needle in [
        "sk-proj",
        "ghp_",
        "AKIA",
        "PRIVATE KEY",
        "SuperSecret",
        "bob@corp",
        "13800138000",
    ] {
        assert!(
            !prompt.contains(needle),
            "secret `{needle}` leaked into prompt: {prompt}"
        );
    }
}

#[test]
fn e2e_1274_corrupt_data_dir_fallback_keeps_voice_and_context_operational() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("user_store.db"), b"NOT_A_SQLITE_DB").unwrap();
    std::fs::write(dir.path().join("config.toml"), "[[[broken").unwrap();
    std::fs::write(dir.path().join("variants.tsv"), "\t\t\nbadline\n").unwrap();

    let mut eng = ChimeEngine::with_data_dir(dir.path(), None).unwrap();
    let sid = eng.create_session(APP_A);
    eng.ingest_live_context_text_for_app("ResilientService", APP_A);
    eng.record_voice_commit(sid, "语音容错测试。", NOW);
    assert!(eng.voice_bias_prompt(sid, NOW).contains("ResilientService"));
    assert!(eng.active_discourse_history(APP_A).is_some());
}

#[test]
fn e2e_1275_record_voice_correction_boundary_diffs_and_extreme_timestamps() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_A);

    // Identical text, empty strings, 1-char diff, oversized 500-char diff -> None safely.
    assert!(
        eng.record_voice_correction(sid, "你好", "你好", NOW)
            .is_none()
    );
    assert!(eng.record_voice_correction(sid, "", "你好", NOW).is_none());
    assert!(eng.record_voice_correction(sid, "你好", "", NOW).is_none());
    assert!(eng.record_voice_correction(sid, "a", "b", 0).is_none());
    let huge = "测试".repeat(300);
    assert!(
        eng.record_voice_correction(sid, "旧文本", &huge, u64::MAX)
            .is_none()
    );
    assert!(
        eng.record_voice_correction(999_999, "受精体", "瘦金体", NOW)
            .is_some()
    );
}

#[test]
fn e2e_1276_memory_warning_clears_entity_bus_and_discourse_then_recovers() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_A);
    eng.ingest_live_context_text_for_app("BeforeWarnEntity", APP_A);
    eng.record_voice_commit(sid, "预警之前的语音记录", NOW);
    assert!(!eng.active_live_entities().is_empty());
    assert!(eng.active_discourse_history(APP_A).is_some());

    eng.handle_memory_warning();
    assert!(eng.active_live_entities().is_empty());
    assert!(eng.active_discourse_history(APP_A).is_none());

    // Immediate recovery after memory warning!
    eng.ingest_live_context_text_for_app("AfterWarnEntity", APP_A);
    eng.record_voice_commit(sid, "预警之后的新记录", NOW + 10);
    assert!(
        eng.active_live_entities()
            .iter()
            .any(|e| e == "AfterWarnEntity")
    );
    assert!(
        eng.active_discourse_history(APP_A)
            .is_some_and(|h| h.contains("预警之后的新记录"))
    );
}

#[test]
fn e2e_1277_100_cycle_session_ingest_prompt_clear_destroy_churn() {
    let mut eng = synthetic_engine();
    for cycle in 0..100u64 {
        let app = format!("com.cycle.app{}", cycle % 7);
        let sid = eng.create_session(&app);
        eng.ingest_live_context_text_for_app(&format!("CycleTerm{cycle:03}X"), &app);
        let p = eng.voice_bias_prompt(sid, NOW + cycle);
        assert!(p.contains(&format!("CycleTerm{cycle:03}X")));
        if cycle % 10 == 0 {
            eng.clear_live_context();
        }
        eng.destroy_session(sid);
    }
    assert!(eng.active_live_entities().len() <= 64);
}

#[test]
fn e2e_1278_parse_tzif_offset_secs_hostile_binary_buffers() {
    assert_eq!(parse_tzif_offset_secs(&[], 0), None);
    assert_eq!(parse_tzif_offset_secs(b"TZif", 0), None);
    assert_eq!(parse_tzif_offset_secs(&[0u8; 100], 0), None);

    // V1 header only (no second TZif magic) -> None.
    let mut v1_only = vec![0u8; 64];
    v1_only[..4].copy_from_slice(b"TZif");
    assert_eq!(parse_tzif_offset_secs(&v1_only, 0), None);

    // V2 header with typecnt = 0 -> None.
    let mut zero_types = vec![0u8; 128];
    zero_types[..4].copy_from_slice(b"TZif");
    zero_types[44..48].copy_from_slice(b"TZif");
    assert_eq!(parse_tzif_offset_secs(&zero_types, 0), None);

    // V2 header with huge timecnt = u32::MAX (overflow / truncation attempt) -> None.
    let mut overflow = zero_types;
    overflow[44 + 32..44 + 36].copy_from_slice(&u32::MAX.to_be_bytes());
    overflow[44 + 36..44 + 40].copy_from_slice(&1u32.to_be_bytes());
    assert_eq!(parse_tzif_offset_secs(&overflow, 0), None);
}

#[test]
fn e2e_1279_keystroke_buffer_hostile_drain_empty_pop_and_1000_apostrophes() {
    let mut buf = KeyStrokeBuffer::new();
    assert_eq!(buf.pop(), None);
    buf.drain_prefix(usize::MAX);
    assert!(buf.is_empty());

    for _ in 0..1000 {
        buf.push(b'\'', TouchKeyHint::default());
    }
    buf.strip_leading_apostrophes();
    assert!(buf.is_empty() && buf.hints().is_empty());

    buf.replace_without_hints("");
    assert!(buf.is_empty() && buf.hints().is_empty());
    buf.shrink_to_fit();
}

#[test]
fn e2e_1280_multithread_concurrent_external_rescore_and_voice_bridge_stress() {
    let shared_reranker = MapReranker::boxed_arc(vec![("跑得快", 0.60), ("跑的快", 0.0)], -1.0);
    let handles: Vec<_> = (0..6)
        .map(|tid| {
            let rr = Arc::clone(&shared_reranker);
            std::thread::spawn(move || {
                let mut eng = synthetic_engine();
                let app = format!("com.thread.app{tid}");
                let sid = eng.create_session(&app);
                for step in 0..8u64 {
                    eng.ingest_live_context_text_for_app(
                        &format!("ThreadMod{tid}Step{step}"),
                        &app,
                    );
                    let r = type_ascii(&mut eng, sid, "paodekuai");
                    let res = eng
                        .rescore_session_with_external_reranker(
                            sid,
                            r.generation_id,
                            &rr,
                            NOW + step,
                        )
                        .unwrap();
                    assert_eq!(res.candidates[0].text, "跑得快");
                    let _ = eng.process_key(sid, special_key(0x31, b' '), NOW + step);
                    eng.record_voice_commit(sid, "线程并发语音记录。", NOW + step);
                    let _ = eng.polish_voice_transcript(sid, "一部份测试。");
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}
