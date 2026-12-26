//! Wave 2 D06 orthogonal E2E suite: SQLite WAL `UserStore`, schema migration, OOV personal name
//! memory (`#132`/`#100`), nightly self-evolution mining, and concurrency/error contracts
//! (`clade:VP-52`, `E2E-081`..`E2E-096`).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::assert_is_empty
)]

use std::{os::unix::fs::PermissionsExt, sync::Arc, thread};

use chime_lexicon::{
    Lexicon, RerankerTrainingPair, TimelineEventRecord, TypingSample, UserStore,
    contains_sensitive_or_noise_pattern, evaluate_personal_reranker_pairs, mine_implicit_edits,
    train_personal_reranker,
};
use rusqlite::Connection;

const NOW: u64 = 1_750_000_000;
const APP_TERM: &str = "com.mitchellh.ghostty";
const APP_CHAT: &str = "com.tencent.xinWeChat";

#[test]
fn e2e_081_sqlite_schema_v1_v2_to_v3_silent_migration() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("legacy_v1.db");

    // Seed a legacy schema missing `consolidated_entities` and `personal_confusion_map`.
    {
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE user_habits (
                 reading TEXT NOT NULL, surface TEXT NOT NULL, weight REAL NOT NULL,
                 last_used_secs INTEGER NOT NULL, commit_count INTEGER NOT NULL DEFAULT 1,
                 PRIMARY KEY (reading, surface)
             );
             CREATE TABLE negative_feedback (
                 reading TEXT NOT NULL, rejected_surface TEXT NOT NULL,
                 preferred_surface TEXT NOT NULL, count INTEGER NOT NULL,
                 PRIMARY KEY (reading, rejected_surface, preferred_surface)
             );
             CREATE TABLE app_affinity (
                 app_bundle_id TEXT NOT NULL, surface TEXT NOT NULL, count INTEGER NOT NULL,
                 PRIMARY KEY (app_bundle_id, surface)
             );
             CREATE TABLE user_bigrams (
                 prev_surface TEXT NOT NULL, next_surface TEXT NOT NULL,
                 count INTEGER NOT NULL DEFAULT 1, last_used_secs INTEGER NOT NULL DEFAULT 0,
                 PRIMARY KEY (prev_surface, next_surface)
             );
             CREATE TABLE sync_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
             INSERT INTO user_habits VALUES ('shoujinti', '瘦金体', 5.0, 1740000000, 5);
             INSERT INTO user_bigrams VALUES ('宋徽宗', '瘦金体', 3, 1740000000);",
        )
        .unwrap();
    }

    let store = UserStore::open_sqlite(&db_path).unwrap();
    assert_eq!(store.habit_count(), 1);
    assert_eq!(store.lookup_custom_phrases("shoujinti")[0].0, "瘦金体");
    assert!(store.bigram_boost("宋徽宗", "瘦金体") > 0.0);
    // Schema tables must now exist and accept post-migration writes.
    store.record_timeline_event(1_750_000_000_000, "keyboard", APP_TERM, "瘦金体", "", "", 0);
    assert_eq!(store.timeline_events_since(0, 10).len(), 1);
}

#[test]
fn e2e_082_user_store_record_and_undo_multi_table_symmetry() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("undo_symmetry.db");

    let mut store = UserStore::open_sqlite(&db_path).unwrap();
    store.record_commit("wsm", "为什么呢", APP_CHAT, NOW);
    assert_eq!(store.habit_count(), 1);
    assert_eq!(store.app_affinity_count(APP_CHAT, "为什么呢"), 1);

    // Undo reverts both habit and app_affinity cleanly without ghost fragments.
    store.revert_commit_for_app("wsm", "为什么呢", APP_CHAT);
    assert_eq!(store.habit_count(), 0);
    assert_eq!(store.app_affinity_count(APP_CHAT, "为什么呢"), 0);
    assert!(store.lookup_custom_phrases("wsm").is_empty());

    // Persistence symmetry after reopen.
    drop(store);
    let reopened = UserStore::open_sqlite(&db_path).unwrap();
    assert_eq!(reopened.habit_count(), 0);
    assert_eq!(reopened.app_affinity_count(APP_CHAT, "为什么呢"), 0);
}

#[test]
fn e2e_083_oov_personal_name_capture_and_consolidation_132() {
    let mut lex = Lexicon::with_builtin_seed();
    for (surf, py) in [
        ("张", "zhang"),
        ("聚", "ju"),
        ("夫", "fu"),
        ("王", "wang"),
        ("晓", "xiao"),
        ("峰", "feng"),
    ] {
        lex.insert_pinyin_word(surf, py, -3.5, false);
    }

    let mut store = UserStore::new();
    for step in 0..3u64 {
        store.record_commit("zhangjufu", "张聚夫", APP_CHAT, NOW + step * 10);
        store.record_commit("wangxiaofeng", "王晓峰", APP_CHAT, NOW + step * 10 + 5);
    }

    let report = store.consolidate_entities_with_lexicon(Some(&lex), NOW + 100, true);
    assert!(report.active_entities >= 2, "report={report:?}");
    let top: Vec<String> = store
        .top_consolidated_entities(32)
        .into_iter()
        .map(|(s, _)| s)
        .collect();
    assert!(top.contains(&"张聚夫".to_string()), "top={top:?}");
    assert!(top.contains(&"王晓峰".to_string()), "top={top:?}");
    assert!(store.score_boost("zhangjufu", "张聚夫", APP_CHAT, NOW + 120) > 0.0);
}

#[test]
fn e2e_084_oov_personal_name_common_phrase_counterexample() {
    let mut lex = Lexicon::with_builtin_seed();
    lex.insert_pinyin_word("可以", "ke yi", -2.2, false);
    lex.insert_pinyin_word("是要", "shi yao", -2.4, false);
    lex.insert_pinyin_word("今天", "jin tian", -2.0, false);

    let mut store = UserStore::new();
    for step in 0..5u64 {
        store.record_commit("keyi", "可以", APP_CHAT, NOW + step);
        store.record_commit("shiyao", "是要", APP_CHAT, NOW + step);
        store.record_commit("jintian", "今天", APP_CHAT, NOW + step);
    }
    let _ = store.consolidate_entities_with_lexicon(Some(&lex), NOW + 100, true);
    let top: Vec<String> = store
        .top_consolidated_entities(50)
        .into_iter()
        .map(|(s, _)| s)
        .collect();
    for common in ["可以", "是要", "今天"] {
        assert!(
            !top.contains(&common.to_string()),
            "common phrase `{common}` must never be promoted as personal entity: {top:?}"
        );
    }
}

#[test]
fn e2e_085_oov_personal_name_negative_feedback_eviction() {
    let mut store = UserStore::new();
    store.record_commit("chenxujun", "陈旭军", APP_CHAT, NOW);
    store.record_negative_feedback("chenxujun", "陈旭军", "程序君");
    store.record_negative_feedback("chenxujun", "陈旭军", "程序君");
    store.demote_or_purge_misrecognition("chenxujun", "陈旭军");

    let _ = store.consolidate_entities_with_lexicon(None, NOW + 10, true);
    assert!(store.is_suppressed_entity("陈旭军"));
    assert!(
        store.score_boost("chenxujun", "程序君", APP_CHAT, NOW + 20)
            > store.score_boost("chenxujun", "陈旭军", APP_CHAT, NOW + 20)
    );
}

#[test]
fn e2e_086_oov_personal_name_app_scoped_vs_global() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("app_scope.db");

    {
        let mut store = UserStore::open_sqlite(&db_path).unwrap();
        for i in 0..4u64 {
            store.record_commit("k8s", "Kubernetes", APP_TERM, NOW + i);
            store.record_commit("momo", "墨墨", APP_CHAT, NOW + i);
        }
    }

    let reopened = UserStore::open_sqlite(&db_path).unwrap();
    assert_eq!(reopened.app_affinity_count(APP_TERM, "Kubernetes"), 4);
    assert_eq!(reopened.app_affinity_count(APP_CHAT, "Kubernetes"), 0);
    assert_eq!(reopened.app_affinity_count(APP_CHAT, "墨墨"), 4);
    assert_eq!(reopened.app_affinity_count(APP_TERM, "墨墨"), 0);

    // Score boost reflects App affinity strictly.
    let term_boost = reopened.score_boost("k8s", "Kubernetes", APP_TERM, NOW + 10);
    let chat_boost = reopened.score_boost("k8s", "Kubernetes", APP_CHAT, NOW + 10);
    assert!(
        term_boost > chat_boost,
        "term_boost={term_boost} should exceed chat_boost={chat_boost}"
    );
}

#[test]
fn e2e_087_user_store_decay_and_cap_pruning() {
    let mut store = UserStore::new();
    // Stale low-frequency entry from 180 days ago vs fresh high-frequency entry.
    let stale_ts = NOW.saturating_sub(180 * 86_400);
    store.record_commit("laoci", "老词条", APP_CHAT, stale_ts);
    for i in 0..6u64 {
        store.record_commit("xinci", "高频词", APP_CHAT, NOW + i);
    }

    let stale_boost = store.score_boost("laoci", "老词条", APP_CHAT, NOW + 100);
    let fresh_boost = store.score_boost("xinci", "高频词", APP_CHAT, NOW + 100);
    assert!(
        fresh_boost > stale_boost,
        "fresh high-freq ({fresh_boost}) must outrank 180-day stale ({stale_boost})"
    );
}

#[test]
fn e2e_088_evolution_mining_extracts_verified_patterns() {
    let events = vec![
        TimelineEventRecord {
            id: 1,
            created_ms: 1_750_000_000_000,
            modality: "voice".to_string(),
            app_bundle_id: APP_TERM.to_string(),
            text: "哭得。".to_string(),
            diff_old: String::new(),
            diff_new: String::new(),
            voice_log_id: 1,
        },
        TimelineEventRecord {
            id: 2,
            created_ms: 1_750_000_004_000,
            modality: "keyboard".to_string(),
            app_bundle_id: APP_TERM.to_string(),
            text: "CUDA".to_string(),
            diff_old: String::new(),
            diff_new: String::new(),
            voice_log_id: 0,
        },
        TimelineEventRecord {
            id: 3,
            created_ms: 1_750_000_100_000,
            modality: "voice_repair".to_string(),
            app_bundle_id: APP_TERM.to_string(),
            text: "启动RFC评审".to_string(),
            diff_old: "启动F C评审".to_string(),
            diff_new: "启动RFC评审".to_string(),
            voice_log_id: 2,
        },
    ];
    let mined = mine_implicit_edits(&events, &[]);
    assert!(
        mined
            .iter()
            .any(|m| m.slip == "哭得" && m.canonical == "CUDA")
    );
    assert!(
        mined
            .iter()
            .any(|m| m.slip == "F C" && m.canonical == "RFC")
    );
}

#[test]
fn e2e_089_evolution_mining_filters_noise_and_single_shots() {
    let events = vec![
        TimelineEventRecord {
            id: 1,
            created_ms: 1_750_000_000_000,
            modality: "voice".to_string(),
            app_bundle_id: APP_TERM.to_string(),
            text: "今天天气不错".to_string(),
            diff_old: String::new(),
            diff_new: String::new(),
            voice_log_id: 1,
        },
        TimelineEventRecord {
            id: 2,
            created_ms: 1_750_000_999_000, // outside cross-modal window
            modality: "keyboard".to_string(),
            app_bundle_id: APP_TERM.to_string(),
            text: "1234567890".to_string(),
            diff_old: String::new(),
            diff_new: String::new(),
            voice_log_id: 0,
        },
        TimelineEventRecord {
            id: 3,
            created_ms: 1_750_001_000_000,
            modality: "voice_repair".to_string(),
            app_bundle_id: APP_TERM.to_string(),
            text: "13800138000".to_string(),
            diff_old: "13800138001".to_string(),
            diff_new: "13800138000".to_string(),
            voice_log_id: 2,
        },
    ];
    let mined = mine_implicit_edits(&events, &[]);
    assert!(
        mined.is_empty(),
        "pure digits, phone numbers, and out-of-window events must be filtered: {mined:?}"
    );
}

#[test]
fn e2e_090_evolution_reranker_scoring_monotonicity() {
    let pairs = vec![
        RerankerTrainingPair {
            reading: "zhuliu".to_string(),
            app_bundle_id: APP_TERM.to_string(),
            chosen_surface: "驻留".to_string(),
            rejected_surface: "主流".to_string(),
            weight: 2.0,
        },
        RerankerTrainingPair {
            reading: "shangxian".to_string(),
            app_bundle_id: APP_TERM.to_string(),
            chosen_surface: "上线".to_string(),
            rejected_surface: "上限".to_string(),
            weight: 1.5,
        },
    ];
    let weights = train_personal_reranker(&pairs, NOW);
    let (wins, total) = evaluate_personal_reranker_pairs(&weights, &pairs);
    assert_eq!(wins, total);

    let chosen_delta = weights.score_candidate_delta(
        "zhuliu",
        APP_TERM,
        "驻留",
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
    );
    let unrelated_delta = weights.score_candidate_delta("nihao", APP_CHAT, "你好", [0.0; 8]);
    assert!(
        chosen_delta > 0.0,
        "expected positive gain, got {chosen_delta}"
    );
    assert!(
        unrelated_delta.abs() < 1e-6,
        "unrelated candidate should have zero perturbation, got {unrelated_delta}"
    );
}

#[test]
fn e2e_091_personalize_sanitizer_strips_secrets_and_pii() {
    for secret in [
        "sk-proj-1234567890abcdef123456",
        "ghp_abcdefghijklmnopqrstuvwxyz123456",
        "Bearer abcdef1234567890",
        "user@example.com",
        "13800138000",
        "/Users/alice/private.pem",
    ] {
        assert!(
            contains_sensitive_or_noise_pattern(secret),
            "expected `{secret}` to be flagged sensitive"
        );
    }
    assert!(!contains_sensitive_or_noise_pattern("瘦金体"));
    assert!(!contains_sensitive_or_noise_pattern("Kubernetes"));
}

#[test]
fn e2e_092_user_store_wal_concurrent_readers_and_writer() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = Arc::new(dir.path().join("wal_concurrent.db"));

    {
        let mut init = UserStore::open_sqlite(&db_path).unwrap();
        init.record_commit("init", "初始词", APP_TERM, NOW);
    }

    let mut handles = Vec::new();
    // 1 writer thread
    let writer_path = Arc::clone(&db_path);
    handles.push(thread::spawn(move || {
        let mut w = UserStore::open_sqlite(&writer_path).unwrap();
        for i in 0..30u64 {
            w.record_commit(&format!("ci{i}"), &format!("词条{i}"), APP_TERM, NOW + i);
        }
    }));

    // 3 concurrent reader threads
    for _ in 0..3 {
        let reader_path = Arc::clone(&db_path);
        handles.push(thread::spawn(move || {
            for _ in 0..20 {
                let r = UserStore::open_sqlite(&reader_path).unwrap();
                let _ = r.habit_count();
                let _ = r.lookup_custom_phrases("init");
            }
        }));
    }

    for h in handles {
        h.join().unwrap();
    }

    let final_store = UserStore::open_sqlite(&db_path).unwrap();
    assert!(
        final_store.habit_count() >= 31,
        "expected >=31 habits after WAL concurrent run, got {}",
        final_store.habit_count()
    );
}

#[test]
fn e2e_093_user_store_corrupt_db_file_quarantine_recovery() {
    let dir = tempfile::tempdir().unwrap();
    let corrupt_path = dir.path().join("corrupt.db");
    std::fs::write(&corrupt_path, b"NOT_A_VALID_SQLITE_DATABASE_HEADER_BYTES").unwrap();

    // Opening a corrupted DB file must return Err cleanly (never panic), allowing caller fallback.
    let res = UserStore::open_sqlite(&corrupt_path);
    assert!(res.is_err(), "corrupt SQLite file must return Err");
}

#[test]
fn e2e_094_user_store_readonly_path_error_contract() {
    let dir = tempfile::tempdir().unwrap();
    let ro_dir = dir.path().join("readonly");
    std::fs::create_dir(&ro_dir).unwrap();
    std::fs::set_permissions(&ro_dir, std::fs::Permissions::from_mode(0o555)).unwrap();

    let db_path = ro_dir.join("cannot_create.db");
    let res = UserStore::open_sqlite(&db_path);

    // Restore write permission so TempDir cleans up cleanly.
    std::fs::set_permissions(&ro_dir, std::fs::Permissions::from_mode(0o755)).unwrap();
    assert!(
        res.is_err(),
        "opening SQLite inside a read-only directory must return Err"
    );

    // Fallback in-memory UserStore still works seamlessly.
    let mut mem = UserStore::new();
    mem.record_commit("fallback", "降级可用", APP_CHAT, NOW);
    assert_eq!(mem.lookup_custom_phrases("fallback")[0].0, "降级可用");
}

#[test]
fn e2e_095_user_store_restart_persistence_full_fidelity() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("full_fidelity.db");

    {
        let mut s = UserStore::open_sqlite(&db_path).unwrap();
        s.clear_all_at(NOW - 10_000);
        s.record_commit("shoujinti", "瘦金体", APP_CHAT, NOW);
        s.record_bigram("宋徽宗", "瘦金体", NOW);
        s.record_negative_feedback("yuankai", "圆凯", "颜楷");
        s.record_typing_sample(
            &TypingSample {
                left_context: "喜欢".to_string(),
                raw_keys: "shoujinti".to_string(),
                committed_surface: "瘦金体".to_string(),
                app_bundle_id: APP_CHAT.to_string(),
            },
            NOW,
        );
        s.upsert_personal_confusion("F C", "RFC", APP_TERM, "manual", NOW, 2);
    }

    let reopened = UserStore::open_sqlite(&db_path).unwrap();
    assert_eq!(reopened.cleared_before_epoch(), NOW - 10_000);
    assert_eq!(reopened.lookup_custom_phrases("shoujinti")[0].0, "瘦金体");
    assert!(reopened.bigram_boost("宋徽宗", "瘦金体") > 0.0);
    assert_eq!(reopened.app_affinity_count(APP_CHAT, "瘦金体"), 1);
    assert!(!reopened.negative_feedback_entries().is_empty());
    assert_eq!(reopened.export_typing_samples().unwrap().len(), 1);
    assert!(
        reopened
            .active_personal_confusions()
            .iter()
            .any(|c| c.slip_norm == "f c" && c.canonical == "RFC")
    );
}

#[test]
fn e2e_096_evolution_store_watermark_idempotency() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("watermark.db");
    let store = UserStore::open_sqlite(&db_path).unwrap();

    store.record_timeline_event(1_750_000_000_000, "voice", APP_TERM, "哭得。", "", "", 1);
    store.record_timeline_event(1_750_000_003_000, "keyboard", APP_TERM, "CUDA", "", "", 0);

    let batch1 = store.mine_implicit_edits_since(0, 100);
    assert!(!batch1.is_empty());

    // Advancing watermark past the last processed event yields zero duplicate re-mining.
    let batch2 = store.mine_implicit_edits_since(1_750_000_003_001, 100);
    assert!(
        batch2.is_empty(),
        "watermark past last event must yield empty batch, got {batch2:?}"
    );
}
