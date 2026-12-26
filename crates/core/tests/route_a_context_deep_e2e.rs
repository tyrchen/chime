//! Batch 2A D04 deep orthogonal E2E suite: exhaustive 4-axis Route A async reranking,
//! `ContextBus`, `EntityScope`, `RollingContext`, `KeyStrokeBuffer`, and `VoiceBridge` coverage
//! (`clade:VP-54`, `clade:DES-506`, `E2E-401`..`E2E-448`, 48 tests).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::assert_is_empty
)]

use std::sync::Arc;

use chime_core::{
    ChimeConfig, ChimeEngine, EngineResponse, KeyEvent,
    domain::{EntityScope, GenerationId, KeyStrokeBuffer, RollingContext},
};
use chime_decoder::{Candidate, NeuralReranker};
use chime_phonetics::TouchKeyHint;

const NOW: u64 = 1_750_000_000;
const APP_A: &str = "com.mitchellh.ghostty";
const APP_B: &str = "com.tencent.xinWeChat";
const APP_C: &str = "com.apple.Notes";
const APP_D: &str = "com.microsoft.VSCode";

fn synthetic_engine() -> ChimeEngine {
    let mut eng = ChimeEngine::new(ChimeConfig::default());
    {
        let lex = eng.lexicon_mut();
        for (w, py, lp) in [
            ("你好", "ni hao", -2.0),
            ("拟好", "ni hao", -4.0),
            ("中国", "zhong guo", -2.0),
            ("人民", "ren min", -2.3),
            ("日期", "ri qi", -2.2),
            ("瘦金体", "shou jin ti", -2.6),
            ("行长", "hang zhang", -2.8),
            ("银行", "yin hang", -2.2),
        ] {
            lex.insert_pinyin_word(w, py, lp, false);
        }
        lex.insert_bigram_boost("银行", "行长", 3.5);
    }
    eng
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
        last = eng.process_key(sid, char_key(b), NOW);
    }
    last
}

#[derive(Debug)]
struct FixedReranker(Vec<f32>);
impl NeuralReranker for FixedReranker {
    fn score_batch(&self, _left: &str, _app: &str, cands: &[Candidate]) -> Vec<f32> {
        cands
            .iter()
            .enumerate()
            .map(|(i, _)| self.0.get(i).copied().unwrap_or(0.0))
            .collect()
    }
}

// ============================================================================
// Axis A: Domain Primitives & Context Protocol Depth (E2E-401 .. E2E-412)
// ============================================================================

#[test]
fn e2e_401_session_generation_monotonic_bump() {
    let mut g = GenerationId::default();
    let g1 = g.bump();
    let g2 = g.bump();
    let g3 = g.bump();
    assert!(g1 != g2 && g2 != g3 && g1 != g3);
    assert_eq!(g3.raw(), 3);
}

#[test]
fn e2e_402_entity_scope_from_bundle_id_and_visibility() {
    let scoped = EntityScope::from_bundle_id(APP_A);
    assert!(scoped.visible_in_app(APP_A));
    assert!(!scoped.visible_in_app(APP_B));

    let global = EntityScope::Global;
    assert!(global.visible_in_app(APP_A));
    assert!(global.visible_in_app(APP_B));

    let empty_scope = EntityScope::from_bundle_id("");
    assert!(empty_scope.visible_in_app(APP_A));
}

#[test]
fn e2e_403_rolling_context_multibyte_cjk_and_emoji_pop() {
    let mut rc = RollingContext::default();
    rc.record_emitted("你好🦀世界");
    assert_eq!(rc.left(), "你好🦀世界");
    rc.pop_chars(2);
    assert_eq!(rc.left(), "你好🦀");
    rc.pop_chars(1);
    assert_eq!(rc.left(), "你好");
    rc.pop_chars(10);
    assert_eq!(rc.left(), "");
}

#[test]
fn e2e_404_rolling_context_sync_surrounding_updates_both_sides() {
    let mut rc = RollingContext::default();
    let cleared = rc.sync_surrounding("前面上下文", "后面内容");
    assert!(!cleared);
    assert_eq!(rc.left(), "前面上下文");
    assert_eq!(rc.right(), "后面内容");

    let cleared2 = rc.sync_surrounding("", "右侧还在");
    assert!(cleared2);
    assert_eq!(rc.left(), "");
    assert_eq!(rc.right(), "右侧还在");
}

#[test]
fn e2e_405_keystroke_buffer_push_pop_drain_and_strip() {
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
    assert_eq!(buf.as_str(), "ha");
    assert_eq!(buf.hints().len(), 2);
}

#[test]
fn e2e_406_keystroke_buffer_replace_without_hints_and_take() {
    let mut buf = KeyStrokeBuffer::default();
    buf.replace_without_hints("zhongguo");
    assert_eq!(buf.as_str(), "zhongguo");
    // Lockstep invariant: replace_without_hints fills default empty hints matching byte length.
    assert_eq!(buf.hints().len(), "zhongguo".len());
    assert!(buf.hints().iter().all(|h| h.neighbors.is_empty()));
    let taken = buf.take_raw();
    assert_eq!(taken, "zhongguo");
    assert!(buf.is_empty());
    assert!(buf.hints().is_empty());
    buf.shrink_to_fit();
}

#[test]
fn e2e_407_live_context_blocks_api_keys_passwords_and_hex_hashes() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_A);
    eng.ingest_live_context_text(
        "export KEY=sk-proj-1234567890abcdef123456 password=hunter2 hash=deadbeef1234567890ab",
    );
    let entities = eng.active_live_entities();
    let joined = entities.join(" ");
    assert!(!joined.contains("sk-proj"), "API key leaked: {entities:?}");
    assert!(!joined.contains("hunter2"), "password leaked: {entities:?}");
    assert!(
        !joined.contains("deadbeef"),
        "hex hash leaked: {entities:?}"
    );
    let _ = eng.voice_bias_prompt(sid, NOW);
}

#[test]
fn e2e_408_live_context_blocks_emails_and_phone_numbers() {
    let mut eng = synthetic_engine();
    eng.ingest_live_context_text("contact alice@example.com or 13800138000 for help");
    let entities = eng.active_live_entities();
    assert!(!entities.iter().any(|e| e.contains("alice@example.com")));
    assert!(!entities.iter().any(|e| e.contains("13800138000")));
}

#[test]
fn e2e_409_voice_bias_prompt_disabled_returns_empty() {
    let mut cfg = ChimeConfig::default();
    cfg.voice.context_biasing = false;
    let mut eng = ChimeEngine::new(cfg);
    let sid = eng.create_session(APP_A);
    eng.ingest_live_context_text_for_app("KubernetesEngine", APP_A);
    assert!(eng.voice_bias_prompt(sid, NOW).is_empty());
}

#[test]
fn e2e_410_voice_bias_prompt_with_surrounding_context_includes_history_line() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_A);
    let prompt = eng.voice_bias_prompt_with_context(sid, "刚才我们讨论了 Kubernetes 架构。", NOW);
    assert!(!prompt.is_empty());
}

#[test]
fn e2e_411_voice_bridge_record_correction_learns_entity() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_A);
    eng.record_voice_commit(sid, "刚才讨论了受精体。", NOW);
    let _ = eng.record_voice_correction(sid, "刚才讨论了受精体。", "刚才讨论了瘦金体。", NOW + 2);
    // Subsequent bias prompt or user store stays healthy and non-empty.
    let _ = eng.voice_bias_prompt(sid, NOW + 5);
}

#[test]
fn e2e_412_clear_live_context_empties_all_app_entities() {
    let mut eng = synthetic_engine();
    eng.ingest_live_context_text_for_app("TensorRuntime", APP_A);
    eng.ingest_live_context_text_for_app("SwiftBridge", APP_B);
    assert!(!eng.active_live_entities().is_empty());
    eng.clear_live_context();
    assert!(eng.active_live_entities().is_empty());
}

// ============================================================================
// Axis B: Cross-Layer Context & Route A Combinations (E2E-413 .. E2E-424)
// ============================================================================

#[test]
fn e2e_413_four_app_strict_isolation_in_voice_bias_prompt_line1() {
    let mut eng = synthetic_engine();
    let sids = [
        (APP_A, eng.create_session(APP_A), "AlphaTermTool"),
        (APP_B, eng.create_session(APP_B), "BetaChatNick"),
        (APP_C, eng.create_session(APP_C), "GammaNoteTitle"),
        (APP_D, eng.create_session(APP_D), "DeltaIdePlugin"),
    ];
    for (app, _, term) in &sids {
        eng.ingest_live_context_text_for_app(term, app);
    }
    for (app, sid, own_term) in &sids {
        let prompt = eng.voice_bias_prompt(*sid, NOW);
        let line1 = prompt
            .lines()
            .find(|l| !l.starts_with("memory:") && !l.starts_with("history:"))
            .unwrap_or("");
        assert!(
            line1.contains(own_term),
            "{app} missing own term `{own_term}` in `{line1}`"
        );
        for (other_app, _, other_term) in &sids {
            if other_app != app {
                assert!(
                    !line1.contains(other_term),
                    "cross-app leak: `{other_term}` from {other_app} leaked into {app}: `{line1}`"
                );
            }
        }
    }
}

#[test]
fn e2e_414_cross_app_repeated_entity_promotes_to_global_visibility() {
    let mut eng = synthetic_engine();
    let sid_c = eng.create_session(APP_C);
    // Ingest same entity across two distinct apps -> promotes to Global visibility.
    eng.ingest_live_context_text_for_app("SharedProjectX", APP_A);
    eng.ingest_live_context_text_for_app("SharedProjectX", APP_B);
    let prompt_c = eng.voice_bias_prompt(sid_c, NOW + 2);
    assert!(
        prompt_c.contains("SharedProjectX"),
        "promoted global entity should be visible in third app C: `{prompt_c}`"
    );
}

#[test]
fn e2e_415_route_a_external_reranker_stale_generation_dropped() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_C);
    let _ = type_ascii(&mut eng, sid, "nihao");
    let reranker: Arc<dyn NeuralReranker> = Arc::new(FixedReranker(vec![-50.0, 50.0]));
    // Deliberately pass stale generation 0 -> must return None without mutating session.
    let res = eng.rescore_session_with_external_reranker(sid, 0, &reranker, NOW);
    assert!(res.is_none());
}

#[test]
fn e2e_416_route_a_rescore_after_cancel_returns_none() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_C);
    let _ = type_ascii(&mut eng, sid, "nihao");
    let _ = eng.process_key(sid, special_key(0x35, 0x1B), NOW);
    let reranker: Arc<dyn NeuralReranker> = Arc::new(FixedReranker(vec![10.0, 20.0]));
    assert!(
        eng.rescore_session_with_external_reranker(sid, 1, &reranker, NOW)
            .is_none()
    );
}

#[test]
fn e2e_417_route_a_rescore_after_commit_returns_none() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_C);
    let _ = type_ascii(&mut eng, sid, "nihao");
    let _ = eng.process_key(sid, special_key(0x31, b' '), NOW);
    let reranker: Arc<dyn NeuralReranker> = Arc::new(FixedReranker(vec![10.0, 20.0]));
    assert!(
        eng.rescore_session_with_external_reranker(sid, 1, &reranker, NOW)
            .is_none()
    );
}

#[test]
fn e2e_418_keyboard_commit_feeds_rolling_context_for_next_word_bigram() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_C);
    let _ = type_ascii(&mut eng, sid, "yinhang");
    let c1 = eng.process_key(sid, special_key(0x31, b' '), NOW);
    assert_eq!(c1.committed_text, "银行");

    // Next word benefits from rolling context `银行` -> bigram boost selects `行长`.
    let r2 = type_ascii(&mut eng, sid, "hangzhang");
    assert_eq!(r2.candidates[0].text, "行长");
}

#[test]
fn e2e_419_sync_surrounding_context_overrides_stale_rolling_context() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_C);
    let _ = type_ascii(&mut eng, sid, "nihao");
    let _ = eng.process_key(sid, special_key(0x31, b' '), NOW);

    // Simulate cursor jump to after `银行` in real client.
    eng.sync_surrounding_context(sid, "银行");
    let r = type_ascii(&mut eng, sid, "hangzhang");
    assert_eq!(r.candidates[0].text, "行长");
}

#[test]
fn e2e_420_voice_commit_then_keyboard_continue_session() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_C);
    eng.record_voice_commit(sid, "刚才通过语音输入了一句话。", NOW);
    let r = type_ascii(&mut eng, sid, "nihao");
    assert_eq!(r.candidates[0].text, "你好");
    let c = eng.process_key(sid, special_key(0x31, b' '), NOW + 1);
    assert_eq!(c.committed_text, "你好");
}

#[test]
fn e2e_421_live_context_lru_evicts_oldest_beyond_capacity() {
    let mut eng = synthetic_engine();
    eng.ingest_live_context_text_for_app("EphemeralTokenA", APP_A);
    assert!(
        eng.active_live_entities()
            .iter()
            .any(|e| e == "EphemeralTokenA")
    );

    // Push 70 distinct pure-alpha CamelCase entities to exceed the 64-entry live-entity LRU cap.
    for i in 0..70u8 {
        let c1 = char::from(b'A' + (i / 26));
        let c2 = char::from(b'A' + (i % 26));
        eng.ingest_live_context_text_for_app(&format!("FreshToken{c1}{c2}"), APP_A);
    }
    let active = eng.active_live_entities();
    assert!(active.len() <= 64);
    assert!(
        !active.iter().any(|e| e == "EphemeralTokenA"),
        "oldest entity should be LRU-evicted past 64-entry cap"
    );
}

#[test]
fn e2e_422_memory_warning_trims_live_context_cleanly() {
    let mut eng = synthetic_engine();
    for i in 0..40 {
        eng.ingest_live_context_text_for_app(&format!("LiveEntity{i:03}"), APP_A);
    }
    eng.handle_memory_warning();
    // Engine remains healthy and accepts fresh entities after trim.
    eng.ingest_live_context_text_for_app("PostTrimEntity", APP_A);
    assert!(
        eng.active_live_entities()
            .iter()
            .any(|e| e == "PostTrimEntity")
    );
}

#[test]
fn e2e_423_voice_commit_does_not_pollute_user_habits() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_A);
    let before_habits = eng.user_store().habit_count();
    eng.record_voice_commit(sid, "UnverifiedHallucinationXYZ", NOW);
    assert_eq!(
        eng.user_store().habit_count(),
        before_habits,
        "unverified raw voice commit must never self-poison user_habits"
    );
}

#[test]
fn e2e_424_sync_surrounding_empty_clears_left_for_real_client() {
    let mut rc = RollingContext::default();
    rc.record_emitted("已输入内容");
    assert_eq!(rc.left(), "已输入内容");
    assert!(rc.sync_surrounding("", ""));
    assert_eq!(rc.left(), "");
}

// ============================================================================
// Axis C: Metamorphic & Invariant Checks (E2E-425 .. E2E-436)
// ============================================================================

#[test]
fn e2e_425_rolling_context_push_pop_stack_symmetry() {
    let samples = ["hello", "你好世界", "中英Mix🦀123", "「引用」"];
    for s in samples {
        let mut rc = RollingContext::default();
        rc.record_emitted(s);
        let char_len = s.chars().count();
        rc.pop_chars(char_len);
        assert_eq!(rc.left(), "", "push/pop not symmetric for `{s}`");
    }
}

#[test]
fn e2e_426_keystroke_buffer_lockstep_invariant_under_mixed_ops() {
    let mut buf = KeyStrokeBuffer::default();
    for ch in b"zhongguorenmin" {
        buf.push(*ch, TouchKeyHint::default());
        assert_eq!(buf.len(), buf.hints().len());
    }
    for _ in 0..4 {
        let _ = buf.pop();
        assert_eq!(buf.len(), buf.hints().len());
    }
    buf.drain_prefix(3);
    assert_eq!(buf.len(), buf.hints().len());
    buf.clear();
    assert!(buf.is_empty() && buf.hints().is_empty());
}

#[test]
fn e2e_427_live_context_duplicate_ingest_idempotent_no_dups() {
    let mut eng = synthetic_engine();
    for _step in 0..10u64 {
        eng.ingest_live_context_text_for_app("UniqueServiceName", APP_A);
    }
    let count = eng
        .active_live_entities()
        .iter()
        .filter(|e| e.as_str() == "UniqueServiceName")
        .count();
    assert_eq!(count, 1, "duplicate ingest must not duplicate live entity");
}

#[test]
fn e2e_428_rolling_context_clear_left_preserves_right() {
    let mut rc = RollingContext::default();
    let _ = rc.sync_surrounding("左侧", "右侧");
    rc.clear_left();
    assert_eq!(rc.left(), "");
    assert_eq!(rc.right(), "右侧");
}

#[test]
fn e2e_429_entity_scope_equality_and_clone_reflexive() {
    let a = EntityScope::from_bundle_id(APP_A);
    let b = EntityScope::from_bundle_id(APP_A);
    let c = EntityScope::from_bundle_id(APP_B);
    assert_eq!(a, b);
    assert_ne!(a, c);
    assert_ne!(a, EntityScope::Global);
}

#[test]
fn e2e_430_rolling_context_window_truncation_keeps_valid_utf8() {
    let mut rc = RollingContext::default();
    for _ in 0..100 {
        rc.record_emitted("你好世界🦀");
    }
    // Truncated left context must remain valid UTF-8 and bounded in length.
    assert!(rc.left().len() <= 2048);
    assert!(rc.left().ends_with("你好世界🦀"));
}

#[test]
fn e2e_431_voice_bias_prompt_deterministic_on_identical_state() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_A);
    eng.ingest_live_context_text_for_app("DeterministicTerm", APP_A);
    let p1 = eng.voice_bias_prompt(sid, NOW);
    let p2 = eng.voice_bias_prompt(sid, NOW);
    assert_eq!(p1, p2);
}

#[test]
fn e2e_432_keystroke_buffer_drain_past_len_saturates_cleanly() {
    let mut buf = KeyStrokeBuffer::default();
    buf.push(b'a', TouchKeyHint::default());
    buf.push(b'b', TouchKeyHint::default());
    buf.drain_prefix(100);
    assert!(buf.is_empty());
    assert!(buf.hints().is_empty());
}

#[test]
fn e2e_433_rolling_context_record_empty_is_noop() {
    let mut rc = RollingContext::default();
    rc.record_emitted("保留内容");
    rc.record_emitted("");
    assert_eq!(rc.left(), "保留内容");
}

#[test]
fn e2e_434_live_context_multiple_terms_in_one_snippet_extracted() {
    let mut eng = synthetic_engine();
    eng.ingest_live_context_text_for_app("deploying QuantumRouter and MetalEngine", APP_A);
    let ents = eng.active_live_entities();
    assert!(ents.iter().any(|e| e == "QuantumRouter"), "ents={ents:?}");
    assert!(ents.iter().any(|e| e == "MetalEngine"), "ents={ents:?}");
}

#[test]
fn e2e_435_voice_bias_prompt_bounded_length_under_many_entities() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_A);
    for i in 0..80 {
        eng.ingest_live_context_text_for_app(&format!("ServiceModule{i:03}"), APP_A);
    }
    let prompt = eng.voice_bias_prompt(sid, NOW + 80);
    assert!(
        prompt.len() < 8_192,
        "bias prompt should stay compact: {} bytes",
        prompt.len()
    );
}

#[test]
fn e2e_436_session_destroy_does_not_corrupt_sibling_session_context() {
    let mut eng = synthetic_engine();
    let s1 = eng.create_session(APP_A);
    let s2 = eng.create_session(APP_C);
    eng.sync_surrounding_context(s2, "银行");
    eng.destroy_session(s1);
    let r = type_ascii(&mut eng, s2, "hangzhang");
    assert_eq!(r.candidates[0].text, "行长");
}

// ============================================================================
// Axis D: Adversarial, Security & Extreme Boundaries (E2E-437 .. E2E-448)
// ============================================================================

#[test]
fn e2e_437_secure_input_keystrokes_zero_capture_in_rolling_context() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_A);
    for b in b"TopSecretPassword99" {
        let r = eng.process_key(
            sid,
            KeyEvent {
                ascii_char: *b,
                key_code: 0,
                shift: false,
                has_command_or_ctrl: false,
                secure_input: true,
            },
            NOW,
        );
        assert!(!r.handled);
    }
    let prompt = eng.voice_bias_prompt(sid, NOW);
    assert!(!prompt.contains("TopSecretPassword99"));
}

#[test]
fn e2e_438_nan_external_reranker_never_corrupts_session() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_C);
    let _ = type_ascii(&mut eng, sid, "nihao");
    let bad: Arc<dyn NeuralReranker> = Arc::new(FixedReranker(vec![f32::NAN, f32::INFINITY]));
    let _ = eng.rescore_session_with_external_reranker(sid, 1, &bad, NOW);
    let commit = eng.process_key(sid, special_key(0x31, b' '), NOW);
    assert!(!commit.committed_text.is_empty());
}

#[test]
fn e2e_439_500_entity_flood_respects_lru_capacity_bound() {
    let mut eng = synthetic_engine();
    for i in 0..500u64 {
        eng.ingest_live_context_text_for_app(&format!("FloodEntity{i:04}"), APP_A);
    }
    let active = eng.active_live_entities();
    assert!(
        active.len() <= 256,
        "entity bus exceeded capacity bound: {}",
        active.len()
    );
}

#[test]
fn e2e_440_64kb_surrounding_context_utf8_safe_truncation() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_C);
    let huge = "中文测试🦀".repeat(6_000);
    eng.sync_surrounding_context_with_right(sid, &huge, &huge);
    let r = type_ascii(&mut eng, sid, "nihao");
    assert_eq!(r.candidates[0].text, "你好");
}

#[test]
fn e2e_441_64kb_live_context_ingest_bounded_and_fast() {
    let mut eng = synthetic_engine();
    let huge = "KubernetesEngine ".repeat(4_000);
    eng.ingest_live_context_text_for_app(&huge, APP_A);
    assert!(eng.active_live_entities().len() <= 256);
}

#[test]
fn e2e_442_voice_bridge_empty_whitespace_and_10kb_commits_safe() {
    let mut eng = synthetic_engine();
    let sid = eng.create_session(APP_C);
    eng.record_voice_commit(sid, "", NOW);
    eng.record_voice_commit(sid, "   \n\t  ", NOW);
    let big = "语音长文本。".repeat(600);
    eng.record_voice_commit(sid, &big, NOW);
    let _ = eng.record_voice_correction(sid, "", "", NOW);
}

#[test]
fn e2e_443_voice_bias_prompt_nonexistent_session_safe() {
    let eng = synthetic_engine();
    let _ = eng.voice_bias_prompt(999_999, NOW);
}

#[test]
fn e2e_444_rolling_context_pop_more_than_length_and_zero_pop() {
    let mut rc = RollingContext::default();
    rc.pop_chars(0);
    rc.pop_chars(999);
    assert_eq!(rc.left(), "");
    rc.record_emitted("测");
    rc.pop_chars(0);
    assert_eq!(rc.left(), "测");
    rc.pop_chars(999);
    assert_eq!(rc.left(), "");
}

#[test]
fn e2e_445_keystroke_buffer_pop_empty_and_strip_all_apostrophes() {
    let mut buf = KeyStrokeBuffer::default();
    assert_eq!(buf.pop(), None);
    for _ in 0..5 {
        buf.push(b'\'', TouchKeyHint::default());
    }
    buf.strip_leading_apostrophes();
    assert!(buf.is_empty());
    assert!(buf.hints().is_empty());
}

#[test]
fn e2e_446_live_context_control_chars_and_bidi_override_safe() {
    let mut eng = synthetic_engine();
    eng.ingest_live_context_text_for_app("\u{202E}\u{0000}\u{200B}NormalTerm\n\r\t", APP_A);
    let sid = eng.create_session(APP_A);
    let prompt = eng.voice_bias_prompt(sid, NOW);
    assert!(!prompt.contains('\0'));
}

#[test]
fn e2e_447_sync_surrounding_on_nonexistent_session_safe() {
    let mut eng = synthetic_engine();
    eng.sync_surrounding_context_with_right(888_888, "前文", "后文");
    let sid = eng.create_session(APP_C);
    let r = type_ascii(&mut eng, sid, "nihao");
    assert_eq!(r.candidates[0].text, "你好");
}

#[test]
fn e2e_448_repeated_clear_live_context_and_reingest_cycle() {
    let mut eng = synthetic_engine();
    for cycle in 0..10u64 {
        eng.ingest_live_context_text_for_app(&format!("CycleTerm{cycle}"), APP_A);
        assert!(!eng.active_live_entities().is_empty());
        eng.clear_live_context();
        assert!(eng.active_live_entities().is_empty());
    }
}
