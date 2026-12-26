//! Wave 1 D04 orthogonal E2E suite: Route A async reranking, `ContextBus`, `EntityScope` cross-app
//! isolation, `RollingContext`, and `VoiceBridge` (`clade:VP-52`, `clade:DES-506`,
//! `E2E-049`..`E2E-064`).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::assert_is_empty
)]

use std::sync::Arc;

use chime_core::{
    ChimeConfig, ChimeEngine, EntityScope, GenerationId, KeyEvent, KeyStrokeBuffer, RollingContext,
    TuningConfig,
};
use chime_decoder::{Candidate, NeuralReranker};
use chime_lexicon::{CompiledDict, CompiledDictBuilder, Lexicon, UserStore};
use chime_phonetics::TouchKeyHint;

const NOW: u64 = 1_760_000_000;

#[derive(Debug)]
struct MockExternalReranker {
    penalize_surface: Option<&'static str>,
}

impl NeuralReranker for MockExternalReranker {
    fn score_batch(
        &self,
        _left_context: &str,
        _app_bundle_id: &str,
        candidates: &[Candidate],
    ) -> Vec<f32> {
        candidates
            .iter()
            .map(|c| {
                if self.penalize_surface == Some(c.text.as_str()) {
                    -5.0
                } else {
                    -1.0
                }
            })
            .collect()
    }
}

fn synthetic_engine_with_user_dict() -> (ChimeEngine, u64) {
    let mut lex = Lexicon::with_builtin_seed();
    lex.insert_pinyin_word("你好", "ni hao", -2.5, false);
    lex.insert_pinyin_word("世界", "shi jie", -2.5, false);
    lex.insert_pinyin_word("日期", "ri qi", -2.5, false);
    lex.insert_pinyin_word("肖军伟", "xiao jun wei", -7.0, false);
    lex.insert_pinyin_word("小居委", "xiao ju wei", -3.0, false);

    let mut ulex = Lexicon::new();
    ulex.insert_pinyin_word("肖军伟", "xiao jun wei", -1.8, false);
    let udict =
        CompiledDict::from_bytes(CompiledDictBuilder::from_lexicon(&ulex).build_bytes()).unwrap();
    lex.mount_user_compiled_dict(udict);

    let store = UserStore::new();
    let mut eng = ChimeEngine::with_custom_assets(
        ChimeConfig::default(),
        lex,
        store,
        None,
        TuningConfig::default(),
    );
    let sid = eng.create_session("com.apple.Notes");
    (eng, sid)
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

fn type_ascii(eng: &mut ChimeEngine, sid: u64, text: &str) -> chime_core::EngineResponse {
    let mut last = chime_core::EngineResponse::default();
    for b in text.bytes() {
        last = eng.process_key(sid, char_key(b), NOW);
    }
    last
}

#[test]
fn e2e_049_route_a_epoch_fencing_drops_stale_response() {
    let (mut eng, sid) = synthetic_engine_with_user_dict();
    let r1 = type_ascii(&mut eng, sid, "ni");
    let gen1 = r1.generation_id;
    let r2 = type_ascii(&mut eng, sid, "hao");
    assert!(
        r2.generation_id > gen1,
        "generation_id must strictly advance on every keystroke ({gen1} -> {})",
        r2.generation_id
    );

    // Passing stale generation `gen1` to external rescore must be rejected (`None`)!
    let reranker: Arc<dyn NeuralReranker> = Arc::new(MockExternalReranker {
        penalize_surface: None,
    });
    assert!(
        eng.rescore_session_with_external_reranker(sid, gen1, &reranker, NOW)
            .is_none(),
        "stale generation_id must be fenced out cleanly"
    );
    assert!(!eng.has_pending_async_work(sid));
    assert!(!eng.is_route_a_pending(sid));
    assert!(eng.poll_async_rerank(sid).is_none());

    let mut g = GenerationId(10);
    assert_eq!(g.bump(), GenerationId(11));
    assert_eq!(g, GenerationId(11));
}

#[test]
fn e2e_050_route_a_cancel_and_commit_invalidate_inflight() {
    let (mut eng, sid) = synthetic_engine_with_user_dict();
    let r = type_ascii(&mut eng, sid, "nihao");
    let gen_before = r.generation_id;

    let esc = eng.process_key(
        sid,
        KeyEvent {
            ascii_char: 0x1b,
            key_code: 0x35,
            shift: false,
            has_command_or_ctrl: false,
            secure_input: false,
        },
        NOW,
    );
    assert!(esc.preedit_text.is_empty());
    assert!(!eng.has_pending_async_work(sid));
    let reranker: Arc<dyn NeuralReranker> = Arc::new(MockExternalReranker {
        penalize_surface: None,
    });
    assert!(
        eng.rescore_session_with_external_reranker(sid, gen_before, &reranker, NOW)
            .is_none(),
        "cancelled session generation must reject late rerank"
    );
    let r_next = type_ascii(&mut eng, sid, "ni");
    assert!(r_next.generation_id > gen_before);
}

#[test]
fn e2e_051_route_a_merge_preserves_user_dict_and_habits() {
    let (mut eng, sid) = synthetic_engine_with_user_dict();
    let r = type_ascii(&mut eng, sid, "xiaojunwei");
    assert_eq!(r.candidates[0].text, "肖军伟");

    let reranker: Arc<dyn NeuralReranker> = Arc::new(MockExternalReranker {
        penalize_surface: Some("肖军伟"),
    });
    if let Some(resp) =
        eng.rescore_session_with_external_reranker(sid, r.generation_id, &reranker, NOW)
    {
        assert!(
            resp.candidates.iter().any(|c| c.text == "肖军伟"),
            "user dict candidate must survive external rescore: {:?}",
            resp.candidates
        );
    }
}

#[test]
fn e2e_052_route_a_merge_preserves_date_and_emoji_anchors() {
    let (mut eng, sid) = synthetic_engine_with_user_dict();
    let r = type_ascii(&mut eng, sid, "riqi");
    assert_eq!(r.candidates[0].text, "日期");
    assert!(
        r.candidates.len() >= 2,
        "date expansions should be anchored"
    );

    let reranker: Arc<dyn NeuralReranker> = Arc::new(MockExternalReranker {
        penalize_surface: None,
    });
    if let Some(resp) =
        eng.rescore_session_with_external_reranker(sid, r.generation_id, &reranker, NOW)
    {
        assert_eq!(resp.candidates[0].text, "日期");
        let unique: std::collections::HashSet<&str> =
            resp.candidates.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(
            unique.len(),
            resp.candidates.len(),
            "no duplicate date anchors"
        );
    }
}

#[test]
fn e2e_053_route_a_merge_respects_split_selection_prefix() {
    let (mut eng, sid) = synthetic_engine_with_user_dict();
    let r = type_ascii(&mut eng, sid, "nihaoshijie");
    if let Some(idx) = r
        .candidates
        .iter()
        .position(|c| c.text == "你好" && c.consumed_bytes < "nihaoshijie".len())
    {
        let mid = eng.select_candidate(sid, idx, NOW);
        assert!(mid.preedit_text.contains("你好"));
        let reranker: Arc<dyn NeuralReranker> = Arc::new(MockExternalReranker {
            penalize_surface: None,
        });
        if let Some(resp) =
            eng.rescore_session_with_external_reranker(sid, mid.generation_id, &reranker, NOW)
        {
            assert!(
                resp.preedit_text.contains("你好"),
                "rescore must not clobber locked split-selection prefix: {}",
                resp.preedit_text
            );
        }
    }
}

#[test]
fn e2e_054_route_a_adaptive_beam_width_policy() {
    let (mut eng, _sid) = synthetic_engine_with_user_dict();
    let mut tuning = TuningConfig::default();
    tuning.beam.max_early_beam = 10;
    eng.set_tuning_config(tuning);
    assert_eq!(eng.tuning_config().beam.max_early_beam, 10);
    let counters = eng.runtime_counters();
    eng.reset_runtime_counters();
    assert_eq!(counters.tier2_dropped_stale, 0);
}

#[test]
fn e2e_055_context_bus_entity_scope_app_isolation() {
    let scope_notes = EntityScope::from_bundle_id("com.apple.Notes");
    let scope_term = EntityScope::from_bundle_id("com.apple.Terminal");
    let scope_global = EntityScope::from_bundle_id("");

    assert!(scope_notes.visible_in_app("com.apple.Notes"));
    assert!(!scope_notes.visible_in_app("com.apple.Terminal"));
    assert!(scope_term.visible_in_app("com.apple.Terminal"));
    assert!(scope_global.visible_in_app("com.apple.Notes"));
    assert!(scope_global.visible_in_app("com.apple.Terminal"));

    let (mut eng, sid_notes) = synthetic_engine_with_user_dict();
    let sid_term = eng.create_session("com.apple.Terminal");
    let ingested = eng.ingest_live_context_text_for_app(
        "请把 Kubernetes 部署到 OpenTelemetry",
        "com.apple.Notes",
    );
    assert!(ingested > 0);

    let prompt_notes = eng.voice_bias_prompt(sid_notes, NOW);
    let prompt_term = eng.voice_bias_prompt(sid_term, NOW);
    // Line 1 (unconditional Pass-1 acoustic context) must strictly isolate per-app live entities
    // so Notes entities never leak into Terminal's pre-speech Pass-1 prompt (#131/#132).
    let pass1_notes = prompt_notes
        .lines()
        .find(|l| !l.starts_with("memory:"))
        .unwrap_or("");
    let pass1_term = prompt_term
        .lines()
        .find(|l| !l.starts_with("memory:"))
        .unwrap_or("");
    assert!(
        pass1_notes.contains("Kubernetes"),
        "Notes Pass-1 prompt should include Notes-scoped live entity: {prompt_notes}"
    );
    assert!(
        !pass1_term.contains("Kubernetes"),
        "Terminal Pass-1 prompt must NOT leak Notes-scoped live entity: {prompt_term}"
    );
}

#[test]
fn e2e_056_context_bus_cross_app_global_promotion() {
    let (mut eng, sid_notes) = synthetic_engine_with_user_dict();
    let sid_term = eng.create_session("com.apple.Terminal");
    let sid_safari = eng.create_session("com.apple.Safari");

    let n = eng.ingest_live_context_text("PostgreSQL 与 ClickHouse");
    assert!(n > 0);
    for sid in [sid_notes, sid_term, sid_safari] {
        let prompt = eng.voice_bias_prompt(sid, NOW);
        assert!(
            prompt.contains("PostgreSQL"),
            "global live entity must be visible in session {sid}: {prompt}"
        );
    }
}

#[test]
fn e2e_057_context_bus_lru_eviction_and_trim_closure() {
    let (mut eng, _sid) = synthetic_engine_with_user_dict();
    for i in 0..80 {
        let _ = eng.ingest_live_context_text(&format!("EntityTerm{i:03}X"));
    }
    let active = eng.active_live_entities();
    assert!(
        active.len() <= 64,
        "live entity bus must respect 64-item cap: {}",
        active.len()
    );

    eng.clear_live_context();
    assert!(eng.active_live_entities().is_empty());

    let _ = eng.ingest_live_context_text("PostClearTerm");
    assert!(!eng.active_live_entities().is_empty());
    eng.handle_memory_warning();
    assert!(
        eng.active_live_entities().is_empty(),
        "memory warning must trim transient entity bus"
    );
}

#[test]
fn e2e_058_rolling_context_stub_client_preservation_124() {
    let mut rc = RollingContext::default();
    rc.record_emitted("今天天气真好");
    assert_eq!(rc.left(), "今天天气真好");
    rc.pop_chars(2);
    assert_eq!(rc.left(), "今天天气");
    rc.record_emitted("不错");
    assert_eq!(rc.left(), "今天天气不错");
}

#[test]
fn e2e_059_rolling_context_real_client_sync_and_cursor_jump() {
    let mut rc = RollingContext::default();
    rc.record_emitted("旧上下文");
    let cleared_non_empty = rc.sync_surrounding("新的左侧文本", "右侧文本");
    assert!(!cleared_non_empty);
    assert_eq!(rc.left(), "新的左侧文本");
    assert_eq!(rc.right(), "右侧文本");
    let cleared_empty = rc.sync_surrounding("", "");
    assert!(cleared_empty);
    assert!(rc.left().is_empty());
    assert!(rc.right().is_empty());
}

#[test]
fn e2e_060_rolling_context_password_field_zero_capture() {
    let (mut eng, sid) = synthetic_engine_with_user_dict();
    let sec_key = KeyEvent {
        ascii_char: b's',
        key_code: 0x01,
        shift: false,
        has_command_or_ctrl: false,
        secure_input: true,
    };
    let resp = eng.process_key(sid, sec_key, NOW);
    assert!(
        !resp.handled,
        "secure_input keys must bypass IME completely"
    );
    assert!(resp.preedit_text.is_empty());
}

#[test]
fn e2e_061_voice_bridge_commit_updates_keyboard_context() {
    let (mut eng, sid) = synthetic_engine_with_user_dict();
    eng.record_voice_commit(sid, "我们今天讨论一下 Chime 架构。", NOW + 10);
    let history = eng.active_discourse_history("com.apple.Notes");
    assert!(
        history.is_some_and(|h| h.contains("Chime 架构")),
        "voice commit must populate per-app discourse history: {history:?}"
    );
    assert!(eng.active_discourse_history("com.apple.Terminal").is_none());
}

#[test]
fn e2e_062_voice_bridge_entity_repair_and_rollback() {
    let (mut eng, sid) = synthetic_engine_with_user_dict();
    eng.record_voice_commit(sid, "请问一下小居委在哪里", NOW + 20);
    eng.record_voice_correction(sid, "小居委", "肖军伟", NOW + 25);

    let prompt = eng.voice_bias_prompt(sid, NOW + 30);
    let has_target = prompt.contains("肖军伟")
        || eng
            .personal_confusions()
            .iter()
            .any(|e| e.canonical == "肖军伟");
    assert!(
        has_target,
        "voice correction should reinforce target `肖军伟` (prompt={prompt:?})"
    );
}

#[test]
fn e2e_063_voice_bridge_polish_feedback_isolation() {
    let (mut eng, sid) = synthetic_engine_with_user_dict();
    let out = eng.polish_voice_transcript(sid, "这是一段正常的中文测试。");
    assert_eq!(out, "这是一段正常的中文测试。");
    assert!(eng.active_discourse_history("com.apple.Notes").is_none());
}

#[test]
fn e2e_064_keystroke_buffer_lockstep_and_nonblocking_burst() {
    let mut buf = KeyStrokeBuffer::default();
    for b in b"'nihao" {
        buf.push(*b, TouchKeyHint::default());
    }
    assert_eq!(buf.len(), 6);
    assert_eq!(buf.hints().len(), 6);
    buf.strip_leading_apostrophes();
    assert_eq!(buf.as_str(), "nihao");
    assert_eq!(buf.hints().len(), 5);
    buf.drain_prefix(2);
    assert_eq!(buf.as_str(), "hao");
    assert_eq!(buf.hints().len(), 3);
    assert_eq!(buf.pop(), Some('o'));
    assert_eq!(buf.hints().len(), 2);
    buf.replace_without_hints("shijie");
    assert_eq!(buf.as_str(), "shijie");
    assert_eq!(buf.hints().len(), 6);
    assert_eq!(buf.take_raw(), "shijie");
    assert!(buf.is_empty());
    assert!(buf.hints().is_empty());
}
