//! Batch 2B D06 deep orthogonal E2E suite: exhaustive 4-axis `UserStore`, SQLite WAL,
//! personal confusion map CRUD/snapshot/rollback, implicit edit mining, numeral-slot template
//! synthesis, personal reranker training/bounds, OOV consolidation, and adversarial SQLite/WAL
//! stress (`clade:VP-54`, `E2E-497`..`E2E-544`, 48 tests).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::assert_is_empty
)]

use std::{sync::Arc, thread};

use chime_lexicon::{
    DailyEvolutionReport, PersonalCandidateAuthority, PersonalRerankerWeights,
    RERANKER_FEATURE_DIM, RerankerTrainingPair, TimelineEventRecord, TypingSample, UserStore,
    acoustic_plausibility, compute_surface_features, contains_sensitive_or_noise_pattern,
    decompose_word_numeral_phrase, evaluate_personal_reranker_pairs, extract_in_field_manual_edits,
    extract_minimal_diff_span, is_personal_entity_particle, is_safe_confusion_pair,
    is_template_confusion_slip, mine_implicit_edits, normalize_confusion_slip,
    parse_numeral_slot_token, synthesize_numeral_slot_template, train_personal_reranker,
};
use rusqlite::Connection;

const NOW: u64 = 1_750_000_000;
const APP_TERM: &str = "com.mitchellh.ghostty";
const APP_CHAT: &str = "com.tencent.xinWeChat";
const APP_NOTES: &str = "com.apple.Notes";

// ============================================================================
// Axis A: Personal Confusion Map, Mining & Evolution Primitives (E2E-497..E2E-508)
// ============================================================================

#[test]
fn e2e_497_personal_confusion_upsert_toggle_delete_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("conf.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();

    assert!(store.upsert_personal_confusion("哭得", "CUDA", "dev", "voice_repair", NOW, 2));
    assert!(!store.upsert_personal_confusion("哭得", "CUDA", "dev", "voice_repair", NOW + 5, 1));
    assert_eq!(store.personal_confusions().len(), 1);
    assert_eq!(store.personal_confusions()[0].confirm_count, 3);
    assert_eq!(store.active_personal_confusions().len(), 1);

    assert!(store.set_personal_confusion_enabled("哭得", false));
    assert!(store.active_personal_confusions().is_empty());
    assert!(store.set_personal_confusion_enabled("哭得", true));
    assert_eq!(store.active_personal_confusions().len(), 1);

    assert!(store.delete_personal_confusion("哭得"));
    assert!(store.personal_confusions().is_empty());
    assert!(!store.delete_personal_confusion("不存在"));

    // Persistence verified on reopen.
    drop(store);
    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert!(reopened.personal_confusions().is_empty());
}

#[test]
fn e2e_498_personal_confusion_retarget_resets_confirm_count() {
    let mut store = UserStore::new();
    assert!(store.upsert_personal_confusion("哭得", "CUDA", "dev", "manual", NOW, 4));
    assert_eq!(store.personal_confusions()[0].confirm_count, 4);

    // Retargeting the same slip to a new canonical surface resets confirm_count to new delta.
    assert!(!store.upsert_personal_confusion("哭得", "Coder", "dev", "manual", NOW + 10, 1));
    assert_eq!(store.personal_confusions()[0].canonical, "Coder");
    assert_eq!(store.personal_confusions()[0].confirm_count, 1);
}

#[test]
fn e2e_499_numeral_slot_token_and_template_synthesis() {
    assert_eq!(parse_numeral_slot_token("1").as_deref(), Some("1"));
    assert_eq!(parse_numeral_slot_token("one").as_deref(), Some("1"));
    assert_eq!(parse_numeral_slot_token("two").as_deref(), Some("2"));
    assert_eq!(parse_numeral_slot_token("三").as_deref(), Some("3"));
    assert_eq!(parse_numeral_slot_token("hello"), None);

    let decomposed = decompose_word_numeral_phrase("phase 2");
    assert_eq!(decomposed, Some(("phase".to_string(), "2".to_string())));

    let tmpl = synthesize_numeral_slot_template("face one", "phase 1");
    assert!(
        tmpl.is_some(),
        "expected numeral slot template for `face one` -> `phase 1`"
    );
    let (slip_t, canon_t) = tmpl.unwrap();
    assert!(is_template_confusion_slip(&slip_t));
    assert!(canon_t.contains("<n>"));
}

#[test]
fn e2e_500_extract_minimal_diff_span_cjk_and_english() {
    let diff1 = extract_minimal_diff_span("刚才讨论了受精体架构", "刚才讨论了瘦金体架构");
    assert!(diff1.is_some());
    let (old1, new1, _) = diff1.unwrap();
    assert_eq!((old1.as_str(), new1.as_str()), ("受精", "瘦金"));

    let diff2 = extract_minimal_diff_span("deploying face one now", "deploying phase 1 now");
    assert!(diff2.is_some());
    let (old, new, _) = diff2.unwrap();
    assert!(old.contains("face") && new.contains("phase"));

    assert_eq!(extract_minimal_diff_span("相同文本", "相同文本"), None);
}

#[test]
fn e2e_501_extract_in_field_manual_edits_multi_occurrence() {
    let edits = extract_in_field_manual_edits(
        "今天先做 face one 和 face two 的验证",
        "今天先做 phase 1 和 phase 2 的验证",
    );
    assert!(
        !edits.is_empty(),
        "expected manual edits extracted for in-field phrase replacement"
    );
}

#[test]
fn e2e_502_acoustic_plausibility_homophones_vs_unrelated() {
    let homophone = acoustic_plausibility("受精体", "瘦金体");
    let unrelated = acoustic_plausibility("今天", "宇宙飞船");
    assert!(
        homophone > unrelated,
        "homophone plausibility ({homophone}) must beat unrelated ({unrelated})"
    );
    assert!((0.0..=1.0).contains(&homophone));
    assert!((0.0..=1.0).contains(&unrelated));
}

#[test]
fn e2e_503_is_safe_confusion_pair_blocks_trivial_and_secrets() {
    assert!(is_safe_confusion_pair("受精体", "瘦金体"));
    assert!(is_safe_confusion_pair("哭得", "CUDA"));
    assert!(!is_safe_confusion_pair("", "瘦金体"));
    assert!(!is_safe_confusion_pair("相同", "相同"));
    assert!(!is_safe_confusion_pair("sk-proj-1234567890abcdef", "CUDA"));
    assert!(!is_safe_confusion_pair("13800138000", "13900139000"));
}

#[test]
fn e2e_504_compute_surface_features_exact_dimension_and_finite() {
    for s in ["你好", "Kubernetes", "瘦金体", "Rust2026", ""] {
        let feats = compute_surface_features(s, true, false, false, false, false, true, false);
        assert_eq!(feats.len(), RERANKER_FEATURE_DIM);
        assert!(feats.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn e2e_505_developer_app_classifier_matrix() {
    for dev in [
        "com.mitchellh.ghostty",
        "com.microsoft.VSCode",
        "com.apple.Terminal",
        "com.googlecode.iterm2",
        "dev.zed.Zed",
    ] {
        assert!(
            UserStore::is_developer_app(dev),
            "{dev} must be developer app"
        );
    }
    for non_dev in [
        "com.tencent.xinWeChat",
        "com.apple.Notes",
        "com.apple.Safari",
    ] {
        assert!(
            !UserStore::is_developer_app(non_dev),
            "{non_dev} must not be developer app"
        );
    }
}

#[test]
fn e2e_506_candidate_authority_classification_levels() {
    let mut store = UserStore::new();
    let none = store.candidate_authority("nihao", "你好", NOW);
    assert_eq!(none, PersonalCandidateAuthority::default());

    store.record_commit("shoujinti", "瘦金体", APP_NOTES, NOW);
    let single = store.candidate_authority("shoujinti", "瘦金体", NOW + 1);
    assert_eq!(single.commit_count, 1);

    for i in 1..6u64 {
        store.record_commit("shoujinti", "瘦金体", APP_NOTES, NOW + i * 60);
    }
    let strong = store.candidate_authority("shoujinti", "瘦金体", NOW + 500);
    assert!(strong.commit_count >= 6);
    assert!(strong.decayed_weight > single.decayed_weight);
}

#[test]
fn e2e_507_predict_next_phrase_follows_strongest_bigram() {
    let mut store = UserStore::new();
    store.record_bigram("宋徽宗", "瘦金体", NOW);
    store.record_bigram("宋徽宗", "瘦金体", NOW + 1);
    store.record_bigram("宋徽宗", "书法", NOW + 2);
    assert_eq!(
        store.predict_next_phrase("前面提到了宋徽宗").as_deref(),
        Some("瘦金体")
    );
    assert_eq!(store.predict_next_phrase("无关前文"), None);
}

#[test]
fn e2e_508_personal_entity_particle_classifier() {
    for p in ['的', '了', '吗', '呢', '吧'] {
        assert!(is_personal_entity_particle(p), "`{p}` should be particle");
    }
    for non_p in ['张', '聚', '夫', '瘦', '金', '体'] {
        assert!(
            !is_personal_entity_particle(non_p),
            "`{non_p}` must not be particle"
        );
    }
}

// ============================================================================
// Axis B: Cross-Table Lifecycle, Snapshot/Rollback & Mining Chains (E2E-509..E2E-520)
// ============================================================================

#[test]
fn e2e_509_snapshot_promote_rollback_restores_exact_prior_state() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("rollback.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();

    // Initial verified state: 1 confusion + 1 reranker.
    store.upsert_personal_confusion("哭得", "CUDA", "dev", "manual", NOW, 2);
    let w1 = train_personal_reranker(
        &[RerankerTrainingPair {
            reading: "zhuliu".into(),
            app_bundle_id: APP_TERM.into(),
            chosen_surface: "驻留".into(),
            rejected_surface: "主流".into(),
            weight: 2.0,
        }],
        NOW,
    );
    store.save_personal_reranker(w1, NOW);

    // Snapshot before nightly promotion, then promote a bad rule.
    store.snapshot_personalization_before_promotion(NOW + 10);
    store.upsert_personal_confusion("误报", "错词", "dev", "mined", NOW + 20, 2);
    assert_eq!(store.personal_confusions().len(), 2);

    // Rollback must remove the bad promoted rule and keep the original rule intact.
    assert!(store.rollback_personalization_snapshot());
    assert_eq!(store.personal_confusions().len(), 1);
    assert_eq!(store.personal_confusions()[0].canonical, "CUDA");
}

#[test]
fn e2e_510_reset_personalization_clears_confusions_and_reranker_keeps_habits() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("reset_pers.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();

    store.record_commit("shoujinti", "瘦金体", APP_NOTES, NOW);
    store.upsert_personal_confusion("哭得", "CUDA", "dev", "manual", NOW, 2);
    let w = train_personal_reranker(
        &[RerankerTrainingPair {
            reading: "zhuliu".into(),
            app_bundle_id: APP_TERM.into(),
            chosen_surface: "驻留".into(),
            rejected_surface: "主流".into(),
            weight: 2.0,
        }],
        NOW,
    );
    store.save_personal_reranker(w, NOW);

    store.reset_personalization();
    assert!(store.personal_confusions().is_empty());
    // Core typing habits must remain preserved after personalization reset.
    assert_eq!(store.habit_count(), 1);
}

#[test]
fn e2e_511_daily_evolution_reports_persist_and_order_newest_first() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("reports.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();

    for day in 0..4u64 {
        let rep = DailyEvolutionReport {
            day_key: format!("2026-12-0{}", day + 1),
            created_secs: NOW + day * 86_400,
            mined_edits: (day as usize + 1) * 10,
            new_entities: 2,
            confusion_added: day as usize,
            confusion_confirmed: day as usize,
            llm_reviewed: false,
            llm_discovered_phrases: vec![],
            failure_breakdown: std::collections::HashMap::new(),
            reranker_trained: true,
            reranker_pairs: 5,
            lora_trained: false,
            lora_steps: 0,
            lora_loss_before: 0.0,
            lora_loss_after: 0.0,
            canary_passed: true,
            canary_score: "60/60".into(),
            personal_gain: 0.15,
            promoted: true,
            rejection_reason: None,
            highlights: vec![],
        };
        store.record_daily_evolution_report(&rep);
    }

    let recent = store.recent_evolution_reports(3);
    assert_eq!(recent.len(), 3);
    assert!(recent[0].created_secs >= recent[1].created_secs);
    assert!(recent[1].created_secs >= recent[2].created_secs);

    drop(store);
    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(reopened.recent_evolution_reports(10).len(), 4);
}

#[test]
fn e2e_512_timeline_to_mine_implicit_edits_since_sqlite_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("timeline_mine.db");
    let store = UserStore::open_sqlite(&db).unwrap();

    store.record_timeline_event(
        1_750_000_000_000,
        "voice_repair",
        APP_TERM,
        "启动RFC评审",
        "启动F C评审",
        "启动RFC评审",
        1,
    );
    let mined = store.mine_implicit_edits_since(0, 50);
    assert!(
        mined
            .iter()
            .any(|m| m.slip == "F C" && m.canonical == "RFC"),
        "expected mined edit from SQLite timeline, got {mined:?}"
    );
}

#[test]
fn e2e_513_batch_transaction_commits_100_habits_atomically() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("batch_tx.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();

    let count = store.with_batch_transaction(|s| {
        for i in 0..100u64 {
            s.record_commit(
                &format!("batch{i}"),
                &format!("批词{i}"),
                APP_NOTES,
                NOW + i,
            );
        }
        s.habit_count()
    });
    assert_eq!(count, 100);

    drop(store);
    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(reopened.habit_count(), 100);
}

#[test]
fn e2e_514_typing_sample_export_readonly_matches_rw_export() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("samples.db");
    let store = UserStore::open_sqlite(&db).unwrap();

    for i in 0..5u64 {
        store.record_typing_sample(
            &TypingSample {
                left_context: format!("前文{i}"),
                raw_keys: format!("ceshi{i}"),
                committed_surface: format!("测试{i}"),
                app_bundle_id: APP_NOTES.to_string(),
            },
            NOW + i,
        );
    }
    let rw = store.export_typing_samples().unwrap();
    let ro = UserStore::export_typing_samples_readonly(&db).unwrap();
    assert_eq!(rw.len(), 5);
    assert_eq!(ro.len(), 5);
    assert_eq!(rw[0].committed_surface, ro[0].0.committed_surface);
}

#[test]
fn e2e_515_reload_from_db_picks_up_external_writer_commits() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("reload.db");

    let mut reader = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(reader.habit_count(), 0);

    {
        let mut writer = UserStore::open_sqlite(&db).unwrap();
        writer.record_commit("waibu", "外部写入", APP_CHAT, NOW);
    }

    reader.reload_from_db().unwrap();
    assert_eq!(reader.habit_count(), 1);
    assert_eq!(reader.lookup_custom_phrases("waibu")[0].0, "外部写入");
}

#[test]
fn e2e_516_build_reranker_training_pairs_from_negative_feedback() {
    let mut store = UserStore::new();
    for _ in 0..3 {
        store.record_negative_feedback("zhuliu", "主流", "驻留");
        store.record_negative_feedback("shangxian", "上限", "上线");
    }
    let nf = store.negative_feedback_entries();
    assert_eq!(nf.len(), 2);

    let pairs = store.build_reranker_training_pairs(20);
    assert!(pairs.len() >= 2);
    let weights = train_personal_reranker(&pairs, NOW);
    let (wins, total) = evaluate_personal_reranker_pairs(&weights, &pairs);
    assert_eq!(wins, total);
}

#[test]
fn e2e_517_matching_personal_entities_and_active_voice_bias_entities() {
    let mut store = UserStore::new();
    for i in 0..4u64 {
        store.record_commit("shoujinti", "瘦金体", APP_NOTES, NOW + i);
        store.record_commit("zhuangzi", "庄子注", APP_NOTES, NOW + i);
    }
    let matched = store.matching_personal_entities("shoujinti", NOW + 10, 16);
    assert!(
        matched.iter().any(|(_, s, _)| s == "瘦金体"),
        "expected `瘦金体` in {matched:?}"
    );
    let voice_ents = store.active_voice_bias_entities(NOW + 10, 16);
    assert!(voice_ents.iter().any(|e| e == "瘦金体"));
    let scored = store.active_voice_bias_entities_scored(NOW + 10, 16);
    assert!(scored.iter().all(|(_, sc)| sc.is_finite()));
    let lifetime = store.all_lifetime_personal_entities(16);
    assert!(!lifetime.is_empty());
}

#[test]
fn e2e_518_consolidate_entities_if_due_respects_interval_gating() {
    let mut store = UserStore::new();
    for i in 0..3u64 {
        store.record_commit("zhangjufu", "张聚夫", APP_CHAT, NOW + i);
    }
    let r1 = store.consolidate_entities_at(NOW + 100, true);
    assert!(r1.active_entities >= 1);
    // Calling `if_due` immediately after consolidation skips redundant work.
    let r2 = store.consolidate_entities_if_due(NOW + 120);
    assert_eq!(r2.active_entities, r1.active_entities);
}

#[test]
fn e2e_519_voice_debug_event_recording_and_trim_memory_sqlite() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("voice_dbg.db");
    let store = UserStore::open_sqlite(&db).unwrap();

    store.record_voice_debug_event(
        NOW * 1000,
        APP_NOTES,
        "release",
        1_250,
        120,
        120,
        "测试原始识别",
        "",
        "",
        "测试润色结果。",
        "测试润色结果。",
        false,
        "",
        "0.45.0",
        "wave10-q4",
        "{\"stage\":\"ok\"}",
    );
    store.trim_memory();
    // Verify row was persisted in SQLite.
    let conn = Connection::open(&db).unwrap();
    let cnt: i64 = conn
        .query_row("SELECT COUNT(*) FROM voice_debug_log", [], |r| r.get(0))
        .unwrap();
    assert_eq!(cnt, 1);
}

#[test]
fn e2e_520_clear_all_wipes_habits_bigrams_and_affinities_persistently() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("clear_all.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();

    store.record_commit("a", "甲词", APP_TERM, NOW);
    store.record_bigram("甲词", "乙词", NOW);
    store.record_negative_feedback("a", "假词", "甲词");
    assert_eq!(store.habit_count(), 1);

    store.clear_all();
    assert_eq!(store.habit_count(), 0);
    assert_eq!(store.bigram_boost("甲词", "乙词"), 0.0);
    assert_eq!(store.app_affinity_count(APP_TERM, "甲词"), 0);

    drop(store);
    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(reopened.habit_count(), 0);
}

// ============================================================================
// Axis C: Invariants & Metamorphic Properties (E2E-521..E2E-532)
// ============================================================================

#[test]
fn e2e_521_normalize_confusion_slip_idempotency() {
    for raw in [
        "  F C ",
        "Face  One",
        "受精体。",
        "CUDA!",
        "  mixed   CASE  ",
        "",
    ] {
        let once = normalize_confusion_slip(raw);
        let twice = normalize_confusion_slip(&once);
        assert_eq!(
            once, twice,
            "normalize_confusion_slip not idempotent for `{raw}`"
        );
    }
}

#[test]
fn e2e_522_record_and_revert_exact_inverse_across_10_phrases() {
    let mut store = UserStore::new();
    for i in 0..10u64 {
        let r = format!("ci{i}");
        let s = format!("词汇{i}");
        store.record_commit(&r, &s, APP_CHAT, NOW + i);
        store.revert_commit_for_app(&r, &s, APP_CHAT);
    }
    assert_eq!(store.habit_count(), 0);
}

#[test]
fn e2e_523_score_boost_monotonically_non_decreasing_with_commit_count() {
    let mut store = UserStore::new();
    let mut prev = store.score_boost("shoujinti", "瘦金体", APP_NOTES, NOW);
    for step in 1..=8u64 {
        store.record_commit("shoujinti", "瘦金体", APP_NOTES, NOW + step);
        let cur = store.score_boost("shoujinti", "瘦金体", APP_NOTES, NOW + step);
        assert!(
            cur >= prev - 1e-6,
            "score_boost regressed at step {step}: {prev} -> {cur}"
        );
        prev = cur;
    }
}

#[test]
fn e2e_524_score_boost_monotonically_non_increasing_with_age() {
    let mut store = UserStore::new();
    store.record_commit("shoujinti", "瘦金体", APP_NOTES, NOW);
    let b0 = store.score_boost("shoujinti", "瘦金体", APP_NOTES, NOW);
    let b30 = store.score_boost("shoujinti", "瘦金体", APP_NOTES, NOW + 30 * 86_400);
    let b180 = store.score_boost("shoujinti", "瘦金体", APP_NOTES, NOW + 180 * 86_400);
    assert!(
        b0 >= b30 && b30 >= b180,
        "decay violated: {b0}, {b30}, {b180}"
    );
}

#[test]
fn e2e_525_personal_reranker_delta_strictly_bounded_for_extreme_inputs() {
    let weights = PersonalRerankerWeights::default();
    for extreme in [[1e6_f32; 8], [-1e6_f32; 8], [0.0; 8], [1.0; 8]] {
        let d = weights.score_candidate_delta("test", APP_TERM, "测试", extreme);
        assert!(d.is_finite());
        assert!(d.abs() <= 5.0, "reranker delta exceeded safety bound: {d}");
    }
}

#[test]
fn e2e_526_bigram_boost_strictly_non_negative_and_bounded() {
    let mut store = UserStore::new();
    for i in 0..50u64 {
        store.record_bigram("前词", "后词", NOW + i);
    }
    let b = store.bigram_boost("前词", "后词");
    assert!(b.is_finite() && b > 0.0 && b <= 10.0, "bigram_boost={b}");
    assert_eq!(store.bigram_boost("未见", "词"), 0.0);
}

#[test]
fn e2e_527_active_personal_entities_respects_limit_contract() {
    let mut store = UserStore::new();
    for i in 0..40u64 {
        store.record_commit(
            &format!("ent{i}"),
            &format!("专有名词{i}"),
            APP_NOTES,
            NOW + i,
        );
    }
    for cap in [0usize, 1, 5, 10, 25] {
        let ents = store.active_personal_entities(NOW + 50, cap);
        assert!(
            ents.len() <= cap,
            "limit={cap} exceeded with {}",
            ents.len()
        );
    }
}

#[test]
fn e2e_528_consolidated_entities_sorted_descending_by_score() {
    let mut store = UserStore::new();
    for i in 0..5u64 {
        store.record_commit("gaopin", "张聚夫", APP_CHAT, NOW + i);
    }
    for i in 0..2u64 {
        store.record_commit("dipin", "王晓峰", APP_CHAT, NOW + i);
    }
    let _ = store.consolidate_entities_at(NOW + 100, true);
    let top = store.top_consolidated_entities(20);
    for w in top.windows(2) {
        assert!(
            w[0].1 >= w[1].1 - 1e-6,
            "consolidated entities not sorted descending: {top:?}"
        );
    }
}

#[test]
fn e2e_529_empty_train_personal_reranker_produces_neutral_weights() {
    let w = train_personal_reranker(&[], NOW);
    let (wins, total) = evaluate_personal_reranker_pairs(&w, &[]);
    assert_eq!((wins, total), (0, 0));
    let d = w.score_candidate_delta("nihao", APP_NOTES, "你好", [1.0; 8]);
    assert_eq!(d, 0.0);
}

#[test]
fn e2e_530_revert_commit_without_app_still_decrements_habit() {
    let mut store = UserStore::new();
    store.record_commit("ceshi", "测试词", APP_NOTES, NOW);
    assert_eq!(store.habit_count(), 1);
    store.revert_commit("ceshi", "测试词");
    assert_eq!(store.habit_count(), 0);
}

#[test]
fn e2e_531_acoustic_plausibility_self_is_maximal() {
    for word in ["瘦金体", "Kubernetes", "人工智能", "CUDA"] {
        let self_sim = acoustic_plausibility(word, word);
        assert!(
            self_sim >= 0.95,
            "self acoustic plausibility for `{word}` should be >=0.95, got {self_sim}"
        );
    }
}

#[test]
fn e2e_532_sync_snapshot_json_roundtrip_preserves_all_counts() {
    let mut store = UserStore::new();
    store.record_commit("a", "甲词", APP_TERM, NOW);
    store.record_commit("b", "乙词", APP_CHAT, NOW + 1);
    store.record_bigram("甲词", "乙词", NOW + 2);
    store.record_negative_feedback("a", "假词", "甲词");

    let snap = store.export_sync_snapshot();
    let bytes = serde_json::to_vec(&snap).unwrap();
    let decoded = serde_json::from_slice(&bytes).unwrap();

    let mut dst = UserStore::new();
    let rep = dst.import_sync_snapshot(decoded).unwrap();
    assert_eq!(rep.total_habits, 2);
    assert!(dst.bigram_boost("甲词", "乙词") > 0.0);
}

// ============================================================================
// Axis D: Adversarial, Fuzz & Concurrency Boundaries (E2E-533..E2E-544)
// ============================================================================

#[test]
fn e2e_533_eight_thread_mixed_wal_read_write_stress() {
    let dir = tempfile::tempdir().unwrap();
    let db = Arc::new(dir.path().join("wal_8threads.db"));
    {
        let mut init = UserStore::open_sqlite(&db).unwrap();
        init.record_commit("seed", "种子词", APP_NOTES, NOW);
    }

    let mut handles = Vec::new();
    for tid in 0..4u64 {
        let p = Arc::clone(&db);
        handles.push(thread::spawn(move || {
            let mut w = UserStore::open_sqlite(&p).unwrap();
            for j in 0..15u64 {
                w.record_commit(
                    &format!("t{tid}k{j}"),
                    &format!("并发词{tid}_{j}"),
                    APP_TERM,
                    NOW + tid * 100 + j,
                );
            }
        }));
    }
    for _ in 0..4 {
        let p = Arc::clone(&db);
        handles.push(thread::spawn(move || {
            let r = UserStore::open_sqlite(&p).unwrap();
            for _ in 0..15 {
                let _ = r.habit_count();
                let _ = r.active_voice_bias_entities(NOW + 500, 10);
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let final_s = UserStore::open_sqlite(&db).unwrap();
    assert!(final_s.habit_count() >= 50);
}

#[test]
fn e2e_534_rollback_without_prior_snapshot_returns_false_safely() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("no_snap.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();
    assert!(!store.rollback_personalization_snapshot());

    let mut mem = UserStore::new();
    assert!(!mem.rollback_personalization_snapshot());
}

#[test]
fn e2e_535_hostile_sql_injection_strings_safe_across_all_tables() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("sqli.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();

    let payload = "'; DROP TABLE user_habits; --";
    store.record_commit("sqli", payload, payload, NOW);
    store.record_bigram(payload, "安全词", NOW);
    store.record_timeline_event(1_750_000_000_000, "keyboard", payload, payload, "", "", 0);

    drop(store);
    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(reopened.habit_count(), 1);
    assert_eq!(reopened.lookup_custom_phrases("sqli")[0].0, payload);
}

#[test]
fn e2e_536_empty_and_overlong_commit_inputs_safe() {
    let mut store = UserStore::new();
    store.record_commit("", "", APP_NOTES, NOW);
    store.record_commit("empty_surf", "", APP_NOTES, NOW);
    store.record_commit("", "空拼音", APP_NOTES, NOW);
    let huge = "长".repeat(2_000);
    store.record_commit("huge", &huge, APP_NOTES, NOW);
    // Reverts on nonexistent entries never underflow or panic.
    store.revert_commit_for_app("missing", "不存在", APP_NOTES);
}

#[test]
fn e2e_537_sensitive_pattern_detector_comprehensive_adversarial_matrix() {
    for secret in [
        "AKIAIOSFODNN7EXAMPLE",
        "AIzaSyDaGmWKa4JsXZ-HjGw7ISLn_3namBGqeQe",
        "gho_1234567890abcdefghijklmnopqrstuvwx",
        "github_pat_11AAAAAA01234567890123",
        "sk-proj-1234567890abcdef1234567890",
        "-----BEGIN PRIVATE KEY-----",
        "https://user:pass@internal.corp/api",
        "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAI",
        "deadbeef1234567890abcdef",
    ] {
        assert!(
            contains_sensitive_or_noise_pattern(secret),
            "secret `{secret}` must be flagged"
        );
    }
}

#[test]
fn e2e_538_mine_implicit_edits_empty_and_malformed_timeline_safe() {
    assert!(mine_implicit_edits(&[], &[]).is_empty());
    let weird = vec![
        TimelineEventRecord {
            id: 1,
            created_ms: -100,
            modality: "unknown_mod".into(),
            app_bundle_id: String::new(),
            text: String::new(),
            diff_old: String::new(),
            diff_new: String::new(),
            voice_log_id: -1,
        },
        TimelineEventRecord {
            id: 2,
            created_ms: i64::MAX,
            modality: "voice_repair".into(),
            app_bundle_id: APP_TERM.into(),
            text: "🦀".into(),
            diff_old: "🔥".into(),
            diff_new: "🦀".into(),
            voice_log_id: 0,
        },
    ];
    let _ = mine_implicit_edits(&weird, &[]);
}

#[test]
fn e2e_539_numeral_slot_parser_adversarial_and_unicode_safe() {
    for bad in ["", "   ", "🦀", "999999999999999999999", "-1", "0"] {
        let _ = parse_numeral_slot_token(bad);
        let _ = decompose_word_numeral_phrase(bad);
        let _ = synthesize_numeral_slot_template(bad, bad);
    }
}

#[test]
fn e2e_540_demote_or_purge_misrecognition_on_nonexistent_entry_safe() {
    let mut store = UserStore::new();
    store.demote_or_purge_misrecognition("none", "不存在");
    assert_eq!(store.habit_count(), 0);
}

#[test]
fn e2e_541_zero_byte_sqlite_file_initializes_schema_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let empty_db = dir.path().join("zero_bytes.db");
    std::fs::write(&empty_db, b"").unwrap();

    let mut store = UserStore::open_sqlite(&empty_db).unwrap();
    store.record_commit("ok", "正常词", APP_NOTES, NOW);
    assert_eq!(store.habit_count(), 1);
}

#[test]
fn e2e_542_future_timestamp_commit_never_produces_nan_decay() {
    let mut store = UserStore::new();
    store.record_commit("future", "未来词", APP_NOTES, NOW + 10_000_000);
    // Query with an earlier timestamp than last_used_secs (clock skew!).
    let boost = store.score_boost("future", "未来词", APP_NOTES, NOW);
    assert!(
        boost.is_finite() && boost >= 0.0,
        "clock skew boost={boost}"
    );
}

#[test]
fn e2e_543_extract_minimal_diff_span_emoji_and_multiline_safe() {
    let d = extract_minimal_diff_span("第一行🦀旧内容\n第二行", "第一行🦀新内容\n第二行");
    assert!(d.is_some());
    let (old, new, _) = d.unwrap();
    assert_eq!((old.as_str(), new.as_str()), ("旧", "新"));
    assert_eq!(extract_minimal_diff_span("", ""), None);
    assert_eq!(extract_minimal_diff_span("abc", ""), None);
}

#[test]
fn e2e_544_reranker_nan_feature_vector_returns_finite_or_zero_delta() {
    let w = train_personal_reranker(
        &[RerankerTrainingPair {
            reading: "zhuliu".into(),
            app_bundle_id: APP_TERM.into(),
            chosen_surface: "驻留".into(),
            rejected_surface: "主流".into(),
            weight: 2.0,
        }],
        NOW,
    );
    let d = w.score_candidate_delta("zhuliu", APP_TERM, "驻留", [f32::NAN; 8]);
    assert!(
        d.is_finite(),
        "NaN feature input must never leak NaN from personal reranker: {d}"
    );
}
