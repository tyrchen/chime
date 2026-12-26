//! Batch 3B D06 matrix orthogonal E2E suite: combinatorial `UserStore` / `PersonalConfusionGraph`
//! / `consolidated_entities` v3 / `evolution::{mining,reranker}` matrix, full SQLite persistence
//! & `.chimesync` multi-device lifecycle, algebraic merge/decay/symmetry oracles, and corruption,
//! secret-fuzzing & 6-thread WAL contention torture (`clade:VP-55`, `E2E-1345`..`E2E-1408`, 64
//! tests).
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

use std::{collections::HashMap, os::unix::fs::PermissionsExt, sync::Arc, thread};

use chime_lexicon::{
    CROSS_MODAL_WINDOW_MS, DailyEvolutionReport, ENTITY_CONSOLIDATION_VERSION, HabitMemoryPort,
    Lexicon, PERSONALIZATION_SCHEMA_VERSION, PersonalConfusionEntry, PersonalRerankerWeights,
    RERANKER_FEATURE_DIM, RerankerTrainingPair, TimelineEventRecord, TypingSample, UserStore,
    UserSyncAppAffinity, UserSyncBigram, UserSyncHabit, UserSyncNegativeFeedback, UserSyncSnapshot,
    acoustic_plausibility, compute_surface_features, contains_sensitive_or_noise_pattern,
    decompose_word_numeral_phrase, evaluate_personal_reranker_pairs, extract_in_field_manual_edits,
    extract_minimal_diff_span, is_safe_confusion_pair, is_template_confusion_slip,
    mine_implicit_edits, normalize_confusion_slip, parse_numeral_slot_token,
    synthesize_numeral_slot_template, train_personal_reranker,
};
use rusqlite::Connection;

const NOW: u64 = 1_760_000_000;
const APP_TERM: &str = "com.mitchellh.ghostty";
const APP_CHAT: &str = "com.tencent.xinWeChat";
const APP_NOTES: &str = "com.apple.Notes";
const APP_BROWSER: &str = "com.google.Chrome";

fn normalized_sync_tuple(
    s: &UserSyncSnapshot,
) -> (
    u32,
    u64,
    Vec<UserSyncHabit>,
    Vec<UserSyncBigram>,
    Vec<UserSyncAppAffinity>,
    Vec<UserSyncNegativeFeedback>,
) {
    (
        s.version,
        s.cleared_before_epoch,
        s.habits.clone(),
        s.user_bigrams.clone(),
        s.app_affinity.clone(),
        s.negative_feedback.clone(),
    )
}

fn make_report(
    day_key: &str,
    ts: u64,
    canary_passed: bool,
    promoted: bool,
) -> DailyEvolutionReport {
    DailyEvolutionReport {
        day_key: day_key.to_string(),
        created_secs: ts,
        mined_edits: 6,
        new_entities: 3,
        confusion_added: 2,
        confusion_confirmed: 1,
        llm_reviewed: false,
        llm_discovered_phrases: vec!["瘦金体".to_string()],
        failure_breakdown: HashMap::from([("homophone_selection".to_string(), 2)]),
        reranker_trained: true,
        reranker_pairs: 8,
        lora_trained: false,
        lora_steps: 0,
        lora_loss_before: 0.0,
        lora_loss_after: 0.0,
        canary_passed,
        canary_score: if canary_passed {
            "60/60".to_string()
        } else {
            "54/60".to_string()
        },
        personal_gain: if canary_passed { 0.18 } else { -0.05 },
        promoted,
        rejection_reason: if promoted {
            None
        } else {
            Some("canary regression".to_string())
        },
        highlights: vec!["ok".to_string()],
    }
}

// ============================================================================
// Axis E: Combinatorial / Pairwise Feature-Flag & Component Matrix (E2E-1345..E2E-1360)
// ============================================================================

#[test]
fn e2e_1345_unigram_app_affinity_and_scene_dampened_negative_feedback_matrix() {
    let mut store = UserStore::new();
    // User frequently commits `问题` in Ghostty (4x >= 3), never `文体` in Ghostty.
    for i in 0..4u64 {
        store.record_commit("wenti", "问题", APP_TERM, NOW + i);
    }
    // In Chrome, user corrected `问题` -> `文体` four times.
    for _ in 0..4 {
        store.record_negative_feedback("wenti", "问题", "文体");
    }

    // In Ghostty (`rej_app = 4 >= 3 && 4 >= 3 * 0`), L2 scene memory dampens cross-app penalty to
    // 0.25x.
    let term_wenti = store.score_boost("wenti", "问题", APP_TERM, NOW + 20);
    let term_wenti_alt = store.score_boost("wenti", "文体", APP_TERM, NOW + 20);
    assert!(
        term_wenti > term_wenti_alt,
        "Ghostty strong affinity for `问题` ({term_wenti}) must resist cross-app negative \
         feedback ({term_wenti_alt})"
    );

    // In Chrome (0 affinity for `问题`), full negative feedback promotes `文体` strongly.
    let browser_wenti = store.score_boost("wenti", "问题", APP_BROWSER, NOW + 20);
    let browser_wenti_alt = store.score_boost("wenti", "文体", APP_BROWSER, NOW + 20);
    assert!(
        browser_wenti_alt > browser_wenti,
        "Chrome without affinity must prefer `文体` ({browser_wenti_alt}) over `问题` \
         ({browser_wenti})"
    );
    assert!(browser_wenti_alt > term_wenti_alt);
}

#[test]
fn e2e_1346_single_char_vs_multi_char_negative_feedback_guard() {
    let mut store = UserStore::new();
    // Single-character homophones must never be stored or penalized.
    store.record_negative_feedback("de", "的", "地");
    store.record_negative_feedback("xie", "写", "些");
    assert!(store.negative_feedback_entries().is_empty());
    assert_eq!(store.score_boost("de", "的", APP_NOTES, NOW), 0.0);
    assert_eq!(store.score_boost("de", "地", APP_NOTES, NOW), 0.0);

    // Multi-character pairs apply cleanly to both score_boost and candidate_authority.
    store.record_negative_feedback("zhuliu", "主流", "驻留");
    store.record_negative_feedback("zhuliu", "主流", "驻留");
    assert_eq!(store.negative_feedback_entries().len(), 1);
    let auth_pref = store.candidate_authority("zhuliu", "驻留", NOW);
    let auth_rej = store.candidate_authority("zhuliu", "主流", NOW);
    assert_eq!(auth_pref.neg_pref_count, 2);
    assert_eq!(auth_rej.neg_rej_count, 2);
}

#[test]
fn e2e_1347_bigram_and_predict_next_phrase_threshold_and_punctuation_matrix() {
    let mut store = UserStore::new();
    // Single observation (`count == 1`) boosts bigram score but does NOT trigger ghost prediction.
    store.record_bigram("宋徽宗", "瘦金体", NOW);
    assert!(store.bigram_boost("宋徽宗", "瘦金体") > 0.0);
    assert_eq!(store.predict_next_phrase("喜欢宋徽宗"), None);

    // Single-char next surface (`count >= 2`) must not trigger ghost prediction.
    store.record_bigram("喜欢", "吃", NOW);
    store.record_bigram("喜欢", "吃", NOW + 1);
    assert_eq!(store.predict_next_phrase("我很喜欢"), None);

    // Second observation (`count == 2`) with >=2-char next triggers even with trailing punctuation.
    store.record_bigram("宋徽宗", "瘦金体", NOW + 2);
    assert_eq!(
        store.predict_next_phrase("谈到宋徽宗，").as_deref(),
        Some("瘦金体")
    );
    assert_eq!(
        store.predict_next_phrase("宋徽宗。").as_deref(),
        Some("瘦金体")
    );
}

#[test]
fn e2e_1348_custom_phrases_cedar_trie_multi_surface_ranking_and_removal() {
    let mut store = UserStore::new();
    store.record_commit("shishi", "事实", APP_NOTES, NOW);
    for i in 0..4u64 {
        store.record_commit("shishi", "试试", APP_NOTES, NOW + i + 1);
    }
    let phrases = store.lookup_custom_phrases("shishi");
    assert_eq!(phrases.len(), 2);
    assert_eq!(phrases[0].0, "试试");
    assert_eq!(phrases[1].0, "事实");
    assert!(phrases[0].1 > phrases[1].1);

    // Reverting single commit removes `事实` while keeping `试试`.
    store.revert_commit_for_app("shishi", "事实", APP_NOTES);
    let after = store.lookup_custom_phrases("shishi");
    assert_eq!(after.len(), 1);
    assert_eq!(after[0].0, "试试");
}

#[test]
fn e2e_1349_personal_confusion_direct_repair_eligibility_full_truth_table() {
    let make = |slip_norm: &str, confirm_count: u32, enabled: bool| PersonalConfusionEntry {
        slip_norm: slip_norm.to_string(),
        slip_raw: slip_norm.to_string(),
        canonical: "Target".to_string(),
        context_tags: String::new(),
        confirm_count,
        confidence: 0.85,
        source: "manual".to_string(),
        last_seen_secs: NOW,
        enabled,
    };

    // Disabled -> always false.
    assert!(!make("f c", 5, false).is_direct_repair_eligible(false));
    assert!(!make("f c", 5, false).is_direct_repair_eligible(true));

    // confirm_count == 1 -> soft bias only (never direct repair).
    assert!(!make("哭得", 1, true).is_direct_repair_eligible(false));
    assert!(!make("f c", 1, true).is_direct_repair_eligible(false));

    // confirm_count >= 2:
    // - OOV / rare (`common_in_dict == false`) -> eligible for both CJK and ASCII.
    assert!(make("哭得", 2, true).is_direct_repair_eligible(false));
    assert!(make("pitoc", 2, true).is_direct_repair_eligible(false));
    // - Common standalone word (`common_in_dict == true`) -> NOT eligible unless multi-token ASCII.
    assert!(!make("time", 4, true).is_direct_repair_eligible(true));
    assert!(!make("讲话", 4, true).is_direct_repair_eligible(true));
    assert!(make("get up", 2, true).is_direct_repair_eligible(true));
    assert!(make("f c", 2, true).is_direct_repair_eligible(true));
}

#[test]
fn e2e_1350_numeral_slot_token_parser_exhaustive_matrix() {
    for (raw, expected) in [
        ("0", "0"),
        ("1", "1"),
        ("42", "42"),
        ("999", "999"),
        ("zero", "0"),
        ("one", "1"),
        ("first", "1"),
        ("TWO", "2"),
        ("second", "2"),
        ("third", "3"),
        ("four", "4"),
        ("fifth", "5"),
        ("six", "6"),
        ("seven", "7"),
        ("eight", "8"),
        ("ninth", "9"),
        ("ten", "10"),
        ("eleven", "11"),
        ("twelve", "12"),
        ("零", "0"),
        ("一", "1"),
        ("壹", "1"),
        ("二", "2"),
        ("两", "2"),
        ("贰", "2"),
        ("三", "3"),
        ("叁", "3"),
        ("十", "10"),
        ("十一", "11"),
        ("十二", "12"),
    ] {
        assert_eq!(
            parse_numeral_slot_token(raw).as_deref(),
            Some(expected),
            "token `{raw}` expected `{expected}`"
        );
    }
    for bad in ["", "1000", "thirteen", "百", "phase", "-5"] {
        assert_eq!(
            parse_numeral_slot_token(bad),
            None,
            "`{bad}` should be None"
        );
    }
}

#[test]
fn e2e_1351_numeral_slot_decomposition_and_template_synthesis_matrix() {
    assert_eq!(
        decompose_word_numeral_phrase("Face2"),
        Some(("Face".to_string(), "2".to_string()))
    );
    assert_eq!(
        decompose_word_numeral_phrase("Face六"),
        Some(("Face".to_string(), "6".to_string()))
    );
    assert_eq!(
        decompose_word_numeral_phrase("phase ten"),
        Some(("phase".to_string(), "10".to_string()))
    );
    assert_eq!(decompose_word_numeral_phrase("Hugging Face"), None);

    // Valid templates across spaced, attached, and CJK numeral variants.
    for (slip, canon) in [
        ("face one", "phase 1"),
        ("Face Two", "Phase 2"),
        ("Face六", "Phase 6"),
        ("face3", "phase3"),
    ] {
        let (ts, tc) = synthesize_numeral_slot_template(slip, canon)
            .unwrap_or_else(|| panic!("expected template for `{slip}` -> `{canon}`"));
        assert!(is_template_confusion_slip(&ts));
        assert_eq!(ts, "face <n>");
        assert!(tc.ends_with(" <n>"));
    }

    // Counter-examples: mismatched numerals, identical stems, non-numeric phrases, unrelated stems.
    assert_eq!(
        synthesize_numeral_slot_template("face one", "phase 2"),
        None
    );
    assert_eq!(
        synthesize_numeral_slot_template("phase one", "phase 1"),
        None
    );
    assert_eq!(
        synthesize_numeral_slot_template("Hugging Face", "Hugging Phase"),
        None
    );
    assert_eq!(synthesize_numeral_slot_template("cat 1", "moon 1"), None);
}

#[test]
fn e2e_1352_consolidated_entities_v3_common_char_oov_names_vs_non_names() {
    let mut lex = Lexicon::with_builtin_seed();
    for (ch, py) in [
        ("张", "zhang"),
        ("聚", "ju"),
        ("夫", "fu"),
        ("一", "yi"),
        ("鸣", "ming"),
        ("王", "wang"),
        ("晓", "xiao"),
        ("峰", "feng"),
    ] {
        lex.insert_pinyin_word(ch, py, -3.2, false);
    }
    lex.insert_pinyin_word("可以", "ke yi", -2.0, false);
    lex.insert_pinyin_word("今天", "jin tian", -2.1, false);
    lex.insert_pinyin_word("但是", "dan shi", -2.2, false);

    let mut store = UserStore::new();
    // 3-char OOV personal names with common chars: repeated habits (>=3) OR explicit negative
    // feedback.
    for i in 0..3u64 {
        store.record_commit("zhangjufu", "张聚夫", APP_CHAT, NOW + i);
        store.record_commit("zhangyiming", "张一鸣", APP_CHAT, NOW + i);
    }
    store.record_negative_feedback("wangxiaofeng", "王小凤", "王晓峰");
    // Common everyday words & particle-containing phrases must NOT be promoted.
    for i in 0..5u64 {
        store.record_commit("keyi", "可以", APP_CHAT, NOW + i);
        store.record_commit("jintian", "今天", APP_CHAT, NOW + i);
        store.record_commit("danshi", "但是", APP_CHAT, NOW + i);
        store.record_commit("wodeshu", "我的书", APP_CHAT, NOW + i);
        store.record_commit("qulea", "去了啊", APP_CHAT, NOW + i);
    }

    let rep = store.consolidate_entities_with_lexicon(Some(&lex), NOW + 100, true);
    assert!(rep.ran);
    let active: Vec<String> = store
        .consolidated_entities()
        .iter()
        .map(|e| e.canonical.clone())
        .collect();
    for name in ["张聚夫", "张一鸣", "王晓峰"] {
        assert!(
            active.contains(&name.to_string()),
            "OOV name `{name}` missing from {active:?}"
        );
    }
    for non_name in ["可以", "今天", "但是", "我的书", "去了啊"] {
        assert!(
            !active.contains(&non_name.to_string()),
            "non-name `{non_name}` leaked into {active:?}"
        );
    }
}

#[test]
fn e2e_1353_consolidated_entities_blocks_raw_voice_hallucination_corroborates_keyboard_casing() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("anti_poison.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();

    // Unverified raw voice ASR hallucinations MUST NEVER enter consolidated_entities.
    for i in 0..5u64 {
        store.record_timeline_event(
            (NOW + i) * 1000,
            "voice",
            APP_TERM,
            "Rapel HallucinationToken",
            "",
            "",
            i.cast_signed() + 1,
        );
    }
    // Single unverified ASCII habit `Rapel` (<=2 commits, no repair/multi-app/keyboard) also
    // blocked.
    store.record_commit("rapel", "Rapel", APP_TERM, NOW);

    // Verified keyboard timeline + habit with mixed casing: `PyTorch` beats `pytorch`.
    store.record_commit("pytorch", "pytorch", APP_TERM, NOW + 1);
    store.record_timeline_event((NOW + 2) * 1000, "keyboard", APP_TERM, "PyTorch", "", "", 0);
    store.record_timeline_event(
        (NOW + 3) * 1000,
        "voice_repair",
        APP_TERM,
        "使用瘦金体",
        "受精体",
        "瘦金体",
        10,
    );

    let rep = store.consolidate_entities_at(NOW + 100, true);
    assert!(rep.ran);
    let names: Vec<&str> = store
        .consolidated_entities()
        .iter()
        .map(|e| e.canonical.as_str())
        .collect();
    assert!(
        !names.contains(&"Rapel"),
        "ASR hallucination `Rapel` leaked: {names:?}"
    );
    assert!(
        names.contains(&"PyTorch"),
        "canonical `PyTorch` missing: {names:?}"
    );
    assert!(
        names.contains(&"瘦金体"),
        "repaired `瘦金体` missing: {names:?}"
    );
    assert!(store.is_suppressed_entity("受精体"));
}

#[test]
fn e2e_1354_consolidated_entities_source_mask_and_suppression_tiebreak() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("mask.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();

    // Multi-app + habit + negative feedback preference for `ChimeIME`.
    store.record_commit("chimeime", "ChimeIME", APP_TERM, NOW);
    store.record_commit("chimeime", "ChimeIME", APP_NOTES, NOW + 1);
    store.record_negative_feedback("chimeime", "BadIme", "ChimeIME");
    store.record_negative_feedback("chimeime", "BadIme", "ChimeIME");

    // Equal preference vs rejection (`preferred_count == rejected_count`) keeps entity
    // unsuppressed.
    store.record_commit("kaimo", "楷模", APP_NOTES, NOW + 2);
    store.record_commit("kaimo", "楷模", APP_CHAT, NOW + 3);
    store.record_negative_feedback("kaimo", "楷模", "开模");
    store.record_negative_feedback("kaimo", "凯模", "楷模");

    let _ = store.consolidate_entities_at(NOW + 50, true);
    let chime = store
        .consolidated_entities()
        .iter()
        .find(|e| e.canonical == "ChimeIME")
        .expect("ChimeIME should be consolidated");
    // bit0=habit(1), bit2=neg_fb(4), bit3=multi_app(8)
    assert_eq!(chime.source_mask & (1 | 4 | 8), 1 | 4 | 8);
    assert!(store.is_suppressed_entity("BadIme"));
    assert!(!store.is_suppressed_entity("楷模"));
}

#[test]
fn e2e_1355_mine_implicit_edits_modality_window_and_cross_app_matrix() {
    let base_ms: i64 = 1_760_000_000_000;
    let events = vec![
        // 1. Gold `user_manual_edit` -> confirm_weight == 2 + numeral-slot template.
        TimelineEventRecord {
            id: 1,
            created_ms: base_ms,
            modality: "user_manual_edit".into(),
            app_bundle_id: APP_TERM.into(),
            text: String::new(),
            diff_old: "face one".into(),
            diff_new: "phase 1".into(),
            voice_log_id: 1,
        },
        // 2. Short voice -> keyboard within CROSS_MODAL_WINDOW_MS (same app) -> mined!
        TimelineEventRecord {
            id: 2,
            created_ms: base_ms + 100_000,
            modality: "voice".into(),
            app_bundle_id: APP_TERM.into(),
            text: "哭得。".into(),
            diff_old: String::new(),
            diff_new: String::new(),
            voice_log_id: 2,
        },
        TimelineEventRecord {
            id: 3,
            created_ms: base_ms + 100_000 + CROSS_MODAL_WINDOW_MS - 1_000,
            modality: "keyboard".into(),
            app_bundle_id: APP_TERM.into(),
            text: "CUDA".into(),
            diff_old: String::new(),
            diff_new: String::new(),
            voice_log_id: 0,
        },
        // 3. Cross-app within window -> MUST NOT mine.
        TimelineEventRecord {
            id: 4,
            created_ms: base_ms + 200_000,
            modality: "voice".into(),
            app_bundle_id: APP_TERM.into(),
            text: "Get Up".into(),
            diff_old: String::new(),
            diff_new: String::new(),
            voice_log_id: 3,
        },
        TimelineEventRecord {
            id: 5,
            created_ms: base_ms + 202_000,
            modality: "keyboard".into(),
            app_bundle_id: APP_CHAT.into(),
            text: "GitHub".into(),
            diff_old: String::new(),
            diff_new: String::new(),
            voice_log_id: 0,
        },
        // 4. Long voice utterance (> 8 chars) -> MUST NOT heuristically pair.
        TimelineEventRecord {
            id: 6,
            created_ms: base_ms + 300_000,
            modality: "voice".into(),
            app_bundle_id: APP_TERM.into(),
            text: "今天我们在会议上讨论了Pitoc架构演进方案".into(),
            diff_old: String::new(),
            diff_new: String::new(),
            voice_log_id: 4,
        },
        TimelineEventRecord {
            id: 7,
            created_ms: base_ms + 302_000,
            modality: "keyboard".into(),
            app_bundle_id: APP_TERM.into(),
            text: "PyTorch".into(),
            diff_old: String::new(),
            diff_new: String::new(),
            voice_log_id: 0,
        },
    ];

    let mined = mine_implicit_edits(&events, &[]);
    assert!(
        mined
            .iter()
            .any(|m| m.slip == "face one" && m.canonical == "phase 1" && m.confirm_weight == 2)
    );
    assert!(
        mined
            .iter()
            .any(|m| m.slip == "face <n>" && m.canonical == "phase <n>" && m.confirm_weight == 2)
    );
    assert!(
        mined
            .iter()
            .any(|m| m.slip == "哭得" && m.canonical == "CUDA" && m.confirm_weight == 1)
    );
    assert!(
        !mined.iter().any(|m| m.canonical == "GitHub"),
        "cross-app event must not be paired: {mined:?}"
    );
    assert!(
        !mined.iter().any(|m| m.canonical == "PyTorch"),
        "long voice utterance must not be heuristically paired: {mined:?}"
    );
}

#[test]
fn e2e_1356_mine_implicit_edits_negative_feedback_threshold_and_plausibility() {
    let negs = vec![
        (
            "shoujinti".to_string(),
            "受精体".to_string(),
            "瘦金体".to_string(),
            1,
        ), // count < 2 -> skipped
        (
            "shoujinti".to_string(),
            "受精体".to_string(),
            "瘦金体".to_string(),
            2,
        ), // count >= 2 -> mined
        (
            "unrelated".to_string(),
            "苹果手机".to_string(),
            "宇宙飞船".to_string(),
            5,
        ), // non-homophone -> rejected
    ];
    let mined = mine_implicit_edits(&[], &negs);
    assert_eq!(mined.len(), 1, "mined={mined:?}");
    assert_eq!(mined[0].slip, "受精体");
    assert_eq!(mined[0].canonical, "瘦金体");
    assert_eq!(mined[0].source, "negative_feedback");
}

#[test]
fn e2e_1357_compute_surface_features_all_eight_dimensions_matrix() {
    let f_mixed = compute_surface_features("Rust语言", true, false, true, false, true, true, true);
    assert_eq!(f_mixed.len(), RERANKER_FEATURE_DIM);
    assert_eq!(f_mixed, [1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0]);

    let f_cjk = compute_surface_features("瘦金体", false, true, false, true, false, false, false);
    assert_eq!(f_cjk, [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);

    let f_ascii = compute_surface_features("GitHub", true, false, false, false, true, false, true);
    assert_eq!(f_ascii, [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]);
}

#[test]
fn e2e_1358_personal_reranker_pairwise_positive_only_and_wildcard_bias() {
    let pairs = vec![
        RerankerTrainingPair {
            reading: "zhuliu".into(),
            app_bundle_id: APP_TERM.into(),
            chosen_surface: "驻留".into(),
            rejected_surface: "主流".into(),
            weight: 2.0,
        },
        // Positive-only reinforcement sample (`rejected_surface == ""`).
        RerankerTrainingPair {
            reading: "chime".into(),
            app_bundle_id: APP_TERM.into(),
            chosen_surface: "Chime".into(),
            rejected_surface: String::new(),
            weight: 2.0,
        },
    ];
    let mut w = train_personal_reranker(&pairs, NOW);
    assert!(!w.is_empty());
    let (wins, total) = evaluate_personal_reranker_pairs(&w, &pairs);
    // Positive-only pair is skipped in pairwise eval (`total == 1`).
    assert_eq!((wins, total), (1, 1));
    assert!(
        w.score_candidate_delta(
            "chime",
            APP_TERM,
            "Chime",
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0]
        ) > 0.0
    );

    // Wildcard global bias `*\tsurface` contributes `0.5 * bias`.
    w.app_surface_bias
        .insert("*\tGlobalEntity".to_string(), 0.8);
    let d_global = w.score_candidate_delta("", APP_CHAT, "GlobalEntity", [0.0; 8]);
    assert!((d_global - 0.4).abs() < 1e-5, "d_global={d_global}");
}

#[test]
fn e2e_1359_canary_gate_report_accept_vs_reject_matrix() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("canary_gate.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();

    let good = make_report("2026-12-25", NOW, true, true);
    let bad = make_report("2026-12-26", NOW + 86_400, false, false);
    store.record_daily_evolution_report(&good);
    store.record_daily_evolution_report(&bad);

    let reports = store.recent_evolution_reports(5);
    assert_eq!(reports.len(), 2);
    assert!(!reports[0].canary_passed && !reports[0].promoted);
    assert_eq!(
        reports[0].rejection_reason.as_deref(),
        Some("canary regression")
    );
    assert!(reports[1].canary_passed && reports[1].promoted);
    assert_eq!(reports[1].rejection_reason, None);
    assert_eq!(store.last_evolution_secs(), NOW + 86_400);
}

#[test]
fn e2e_1360_habit_memory_port_generic_trait_dispatch_matrix() {
    fn exercise_port<H: HabitMemoryPort>(h: &mut H) {
        h.record_commit("shoujinti", "瘦金体", APP_NOTES, NOW);
        assert_eq!(h.app_affinity_count(APP_NOTES, "瘦金体"), 1);
        assert_eq!(h.lookup_custom_phrases("shoujinti")[0].0, "瘦金体");
        assert!(h.score_boost("shoujinti", "瘦金体", APP_NOTES, NOW + 5) > 0.0);
        assert_eq!(
            h.candidate_authority("shoujinti", "瘦金体", NOW + 5)
                .commit_count,
            1
        );

        h.record_negative_feedback("shoujinti", "受精体", "瘦金体");
        assert_eq!(
            h.candidate_authority("shoujinti", "瘦金体", NOW + 5)
                .neg_pref_count,
            1
        );

        h.revert_commit_for_app("shoujinti", "瘦金体", APP_NOTES);
        assert_eq!(h.app_affinity_count(APP_NOTES, "瘦金体"), 0);
        assert!(h.lookup_custom_phrases("shoujinti").is_empty());
        assert_eq!(h.bigram_boost("未见", "词"), 0.0);
        assert!(h.personal_reranker().is_empty());
    }

    let mut store = UserStore::new();
    exercise_port(&mut store);
}

// ============================================================================
// Axis F: Full Lifecycle Persistence, Migration, Rollback & Reload Closure (E2E-1361..E2E-1376)
// ============================================================================

#[test]
fn e2e_1361_full_sqlite_end_to_end_lifecycle_across_close_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("full_lifecycle.db");

    // Stage 1: Learn -> Revert -> Re-learn -> Negative feedback -> Demote -> Consolidate.
    {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        s.record_commit("accidental", "误触词", APP_CHAT, NOW);
        s.revert_commit_for_app("accidental", "误触词", APP_CHAT);
        assert_eq!(s.habit_count(), 0);

        for i in 0..3u64 {
            s.record_commit("shoujinti", "瘦金体", APP_NOTES, NOW + i);
        }
        s.record_commit("shoujinti", "受精体", APP_NOTES, NOW + 5);
        s.record_negative_feedback("shoujinti", "受精体", "瘦金体");
        s.demote_or_purge_misrecognition("shoujinti", "受精体");
        let _ = s.consolidate_entities_at(NOW + 10, true);

        // Stage 2: Snapshot -> Promote bad evolution -> Rollback.
        s.upsert_personal_confusion("F C", "RFC", APP_TERM, "manual", NOW + 15, 2);
        s.snapshot_personalization_before_promotion(NOW + 20);
        s.upsert_personal_confusion("误规则", "错目标", APP_TERM, "mined", NOW + 25, 2);
        assert_eq!(s.personal_confusions().len(), 2);
    }

    // Stage 3: Reopen -> Rollback -> Reset personalization -> Re-learn.
    {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        assert!(s.rollback_personalization_snapshot());
        assert_eq!(s.personal_confusions().len(), 1);
        assert_eq!(s.personal_confusions()[0].canonical, "RFC");
        assert!(s.is_suppressed_entity("受精体"));

        s.reset_personalization();
        assert!(s.personal_confusions().is_empty());
        assert_eq!(s.habit_count(), 1); // `瘦金体` survives personalization reset

        s.record_commit("luomo", "落墨", APP_NOTES, NOW + 100);
    }

    // Stage 4: Final reopen verifies complete durable closure.
    let final_s = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(final_s.habit_count(), 2);
    assert_eq!(final_s.lookup_custom_phrases("luomo")[0].0, "落墨");
    assert!(final_s.personal_confusions().is_empty());
}

#[test]
fn e2e_1362_demote_or_purge_threshold_persistence_across_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("demote.db");
    {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        // Low-count entry (`commit_count == 2 <= 3`) -> purged completely.
        s.record_commit("low", "低频错词", APP_CHAT, NOW);
        s.record_commit("low", "低频错词", APP_CHAT, NOW + 1);
        // High-count entry (`commit_count == 5 > 3`) -> decremented by 1, NOT purged.
        for i in 0..5u64 {
            s.record_commit("high", "高频词", APP_CHAT, NOW + i);
        }
        s.demote_or_purge_misrecognition("low", "低频错词");
        s.demote_or_purge_misrecognition("high", "高频词");
    }

    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert!(reopened.lookup_custom_phrases("low").is_empty());
    assert_eq!(
        reopened
            .candidate_authority("high", "高频词", NOW + 10)
            .commit_count,
        4
    );
}

#[test]
fn e2e_1363_multigen_snapshot_and_rollback_persists_confusions_and_reranker_across_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("multigen.db");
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
    let w2 = train_personal_reranker(
        &[RerankerTrainingPair {
            reading: "zhuliu".into(),
            app_bundle_id: APP_TERM.into(),
            chosen_surface: "主流".into(),
            rejected_surface: "驻留".into(),
            weight: 3.0,
        }],
        NOW + 100,
    );

    {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        s.upsert_personal_confusion("哭得", "CUDA", APP_TERM, "manual", NOW, 3);
        s.save_personal_reranker(w1.clone(), NOW);
        s.snapshot_personalization_before_promotion(NOW + 10);

        // Promote v2 challenger.
        s.upsert_personal_confusion("Pitoc", "PyTorch", APP_TERM, "mined", NOW + 20, 2);
        s.save_personal_reranker(w2, NOW + 20);
    }

    // Reopen and rollback v2 -> v1.
    {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        assert_eq!(s.personal_confusions().len(), 2);
        assert!(s.rollback_personalization_snapshot());
    }

    // Reopen again to confirm rollback wrote back to `personal_confusion_map` & `reranker_active`.
    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(reopened.personal_confusions().len(), 1);
    assert_eq!(reopened.personal_confusions()[0].canonical, "CUDA");
    assert_eq!(reopened.personal_reranker(), &w1);
}

#[test]
fn e2e_1364_reset_personalization_preserves_habits_bigrams_and_affinities_across_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("reset_keep.db");
    {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        s.record_commit("shoujinti", "瘦金体", APP_NOTES, NOW);
        s.record_bigram("宋徽宗", "瘦金体", NOW);
        s.upsert_personal_confusion("哭得", "CUDA", APP_TERM, "manual", NOW, 2);
        s.record_daily_evolution_report(&make_report("2026-12-25", NOW, true, true));

        s.reset_personalization();
    }

    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(reopened.habit_count(), 1);
    assert!(reopened.bigram_boost("宋徽宗", "瘦金体") > 0.0);
    assert_eq!(reopened.app_affinity_count(APP_NOTES, "瘦金体"), 1);
    assert!(reopened.personal_confusions().is_empty());
    assert!(reopened.recent_evolution_reports(10).is_empty());
    assert_eq!(reopened.last_evolution_secs(), 0);
}

#[test]
fn e2e_1365_chimesync_three_device_merge_chain_sqlite_and_reload() {
    let dir = tempfile::tempdir().unwrap();
    let db_a = dir.path().join("mac.db");
    let db_b = dir.path().join("iphone.db");
    let db_c = dir.path().join("ipad.db");

    let mut a = UserStore::open_sqlite(&db_a).unwrap();
    a.record_commit("mac词", "桌面词", APP_TERM, NOW);
    a.record_bigram("桌面", "词典", NOW);

    let mut b = UserStore::open_sqlite(&db_b).unwrap();
    b.record_commit("ios词", "手机词", APP_CHAT, NOW + 10);
    b.record_negative_feedback("shishi", "事实", "试试");

    let mut c = UserStore::open_sqlite(&db_c).unwrap();
    c.record_commit("pad词", "平板词", APP_NOTES, NOW + 20);
    c.record_commit("mac词", "桌面词", APP_NOTES, NOW + 30);

    // Chain: A -> B -> C -> A.
    b.import_sync_snapshot(a.export_sync_snapshot()).unwrap();
    c.import_sync_snapshot(b.export_sync_snapshot()).unwrap();
    a.import_sync_snapshot(c.export_sync_snapshot()).unwrap();
    b.import_sync_snapshot(c.export_sync_snapshot()).unwrap();

    // Reopen all 3 databases from disk and confirm full convergence.
    drop((a, b, c));
    let ra = UserStore::open_sqlite(&db_a).unwrap();
    let rb = UserStore::open_sqlite(&db_b).unwrap();
    let rc = UserStore::open_sqlite(&db_c).unwrap();
    assert_eq!(ra.habit_count(), 3);
    assert_eq!(
        normalized_sync_tuple(&ra.export_sync_snapshot()),
        normalized_sync_tuple(&rb.export_sync_snapshot())
    );
    assert_eq!(
        normalized_sync_tuple(&rb.export_sync_snapshot()),
        normalized_sync_tuple(&rc.export_sync_snapshot())
    );
}

#[test]
fn e2e_1366_chimesync_tombstone_propagation_across_three_devices_and_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let db_mac = dir.path().join("t_mac.db");
    let db_phone = dir.path().join("t_phone.db");
    let db_pad = dir.path().join("t_pad.db");

    let mut mac = UserStore::open_sqlite(&db_mac).unwrap();
    let mut phone = UserStore::open_sqlite(&db_phone).unwrap();
    let mut pad = UserStore::open_sqlite(&db_pad).unwrap();

    for dev in [&mut mac, &mut phone, &mut pad] {
        dev.record_commit("old", "旧词", APP_NOTES, 1_000);
        dev.record_bigram("旧前", "旧后", 1_000);
    }
    let stale_pad_snap = pad.export_sync_snapshot();

    // Mac clears at t=2000 and learns a new word at t=2500.
    mac.clear_all_at(2_000);
    mac.record_commit("fresh", "新词", APP_NOTES, 2_500);
    let mac_snap = mac.export_sync_snapshot();

    // Propagate Mac -> Phone -> Pad, then try to re-inject stale Pad snapshot.
    phone.import_sync_snapshot(mac_snap).unwrap();
    pad.import_sync_snapshot(phone.export_sync_snapshot())
        .unwrap();
    drop((mac, phone, pad));

    let mut pad_reopened = UserStore::open_sqlite(&db_pad).unwrap();
    assert_eq!(pad_reopened.cleared_before_epoch(), 2_000);
    assert!(pad_reopened.lookup_custom_phrases("old").is_empty());
    assert_eq!(pad_reopened.bigram_boost("旧前", "旧后"), 0.0);
    assert_eq!(pad_reopened.lookup_custom_phrases("fresh")[0].0, "新词");

    let stale_rep = pad_reopened.import_sync_snapshot(stale_pad_snap).unwrap();
    assert_eq!(stale_rep.habits_merged, 0);
    assert_eq!(stale_rep.bigrams_merged, 0);
}

#[test]
fn e2e_1367_legacy_v1_sqlite_schema_silent_migration_to_v3() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("legacy_v1_full.db");
    {
        let conn = Connection::open(&db).unwrap();
        // Minimal v1 schema: missing voice_debug_log v2 columns & all RFC-119/121 tables.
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
            CREATE TABLE voice_debug_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT, created_ms INTEGER NOT NULL,
                app_bundle_id TEXT NOT NULL, stop_reason TEXT NOT NULL, audio_ms INTEGER NOT NULL,
                pass1_ms INTEGER NOT NULL, pass2_ms INTEGER NOT NULL, pass1_draft TEXT NOT NULL,
                rag_terms TEXT NOT NULL, prev_commit TEXT NOT NULL, pass2_raw TEXT NOT NULL,
                final_text TEXT NOT NULL, noop_guarded INTEGER NOT NULL DEFAULT 0,
                wav_path TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE sync_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            INSERT INTO user_habits VALUES ('zhangjufu', '张聚夫', 4.0, 1750000000, 4);",
        )
        .unwrap();
    }

    let store = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(store.habit_count(), 1);
    assert!(
        store
            .consolidated_entities()
            .iter()
            .any(|e| e.canonical == "张聚夫")
    );
    // Verify migrated voice_debug_log accepts new provenance columns.
    let rid = store.record_voice_debug_event(
        NOW * 1000,
        APP_TERM,
        "release",
        800,
        90,
        70,
        "draft",
        "",
        "",
        "final",
        "final",
        false,
        "",
        "0.45.1",
        "wave10-q4",
        "{}",
    );
    assert!(rid > 0);
}

#[test]
fn e2e_1368_personalization_schema_v2_to_v3_upgrade_preserves_manual_purges_old_auto() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("upgrade_p2_to_p3.db");
    {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        s.upsert_personal_confusion("F C", "RFC", APP_TERM, "manual", NOW, 3);
        s.upsert_personal_confusion(
            "哭得",
            "CUDA",
            APP_TERM,
            "cross_modal_voice_keyboard",
            NOW,
            2,
        );
    }
    // Downgrade `personalization_schema_version` in `sync_meta` to 2 to simulate a v2 DB.
    {
        let conn = Connection::open(&db).unwrap();
        conn.execute(
            "INSERT OR REPLACE INTO sync_meta (key, value) VALUES \
             ('personalization_schema_version', '2')",
            [],
        )
        .unwrap();
    }

    let upgraded = UserStore::open_sqlite(&db).unwrap();
    // Manual entry MUST survive; stale uncorroborated auto entry is purged cleanly.
    assert_eq!(upgraded.personal_confusions().len(), 1);
    assert_eq!(upgraded.personal_confusions()[0].canonical, "RFC");
    assert_eq!(upgraded.personal_confusions()[0].source, "manual");

    let conn = Connection::open(&db).unwrap();
    let ver: String = conn
        .query_row(
            "SELECT value FROM sync_meta WHERE key = 'personalization_schema_version'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(ver, PERSONALIZATION_SCHEMA_VERSION.to_string());
}

#[test]
fn e2e_1369_entity_consolidation_v2_to_v3_upgrade_updates_sync_meta() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("upgrade_e2_to_e3.db");
    {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        for i in 0..4u64 {
            s.record_commit("qiuruixin", "邱睿欣", APP_CHAT, NOW + i);
        }
    }
    {
        let conn = Connection::open(&db).unwrap();
        conn.execute(
            "INSERT OR REPLACE INTO sync_meta (key, value) VALUES \
             ('entity_consolidation_version', '2')",
            [],
        )
        .unwrap();
    }

    let mut reopened = UserStore::open_sqlite(&db).unwrap();
    let lex = Lexicon::with_builtin_seed();
    let rep = reopened.consolidate_entities_with_lexicon(Some(&lex), NOW + 100, false);
    assert!(
        rep.ran,
        "pending v2->v3 schema upgrade must run even with force=false"
    );
    assert!(
        reopened
            .consolidated_entities()
            .iter()
            .any(|e| e.canonical == "邱睿欣")
    );
    let conn = Connection::open(&db).unwrap();
    let ver: String = conn
        .query_row(
            "SELECT value FROM sync_meta WHERE key = 'entity_consolidation_version'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(ver, ENTITY_CONSOLIDATION_VERSION.to_string());
}

#[test]
fn e2e_1370_chimesync_legacy_v1_json_omitting_optional_fields_merges_cleanly() {
    let legacy_json = r#"{
        "version": 1,
        "exported_at_secs": 1750000000,
        "habits": [
            {"reading": "chime", "surface": "清鸣", "weight": 3.0, "last_used_secs": 1750000000, "commit_count": 3}
        ]
    }"#;
    let snap: UserSyncSnapshot = serde_json::from_str(legacy_json).unwrap();
    assert_eq!(snap.cleared_before_epoch, 0);
    assert!(snap.user_bigrams.is_empty());

    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("legacy_sync.db");
    {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        let rep = s.import_sync_snapshot(snap).unwrap();
        assert_eq!(rep.habits_merged, 1);
    }
    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(reopened.lookup_custom_phrases("chime")[0].0, "清鸣");
}

#[test]
fn e2e_1371_trim_memory_and_sqlite_vacuum_recovery_lifecycle() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("vacuum.db");
    {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        s.with_batch_transaction(|st| {
            for i in 0..200u64 {
                st.record_commit(&format!("k{i}"), &format!("词条{i}"), APP_NOTES, NOW + i);
                st.record_timeline_event(
                    (NOW + i) * 1000,
                    "keyboard",
                    APP_NOTES,
                    &format!("词条{i}"),
                    "",
                    "",
                    0,
                );
            }
        });
        s.clear_all_at(NOW + 500);
        s.record_commit("aftervac", "清理后词", APP_NOTES, NOW + 600);
        s.trim_memory();
    }

    // Run SQLite VACUUM and integrity_check, then reopen and continue writing.
    {
        let conn = Connection::open(&db).unwrap();
        conn.execute_batch("VACUUM;").unwrap();
        let check: String = conn
            .query_row("PRAGMA integrity_check;", [], |r| r.get(0))
            .unwrap();
        assert_eq!(check, "ok");
    }

    let mut reopened = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(reopened.habit_count(), 1);
    assert_eq!(reopened.lookup_custom_phrases("aftervac")[0].0, "清理后词");
    reopened.record_commit("post", "压缩后可写", APP_NOTES, NOW + 700);
    assert_eq!(reopened.habit_count(), 2);
}

#[test]
fn e2e_1372_timeline_events_ordering_filtering_and_limit_across_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("timeline_order.db");
    {
        let s = UserStore::open_sqlite(&db).unwrap();
        // Insert out-of-order timestamps; query must return ascending `created_ms`.
        for &(ms, txt) in &[
            (1_760_000_030_000u64, "第三"),
            (1_760_000_010_000u64, "第一"),
            (1_760_000_020_000u64, "第二"),
            (1_760_000_040_000u64, "第四"),
        ] {
            s.record_timeline_event(ms, "keyboard", APP_NOTES, txt, "", "", 0);
        }
    }

    let reopened = UserStore::open_sqlite(&db).unwrap();
    let all = reopened.timeline_events_since(0, 10);
    let texts: Vec<&str> = all.iter().map(|e| e.text.as_str()).collect();
    assert_eq!(texts, vec!["第一", "第二", "第三", "第四"]);

    let sliced = reopened.timeline_events_since(1_760_000_020_000, 2);
    let sliced_texts: Vec<&str> = sliced.iter().map(|e| e.text.as_str()).collect();
    assert_eq!(sliced_texts, vec!["第二", "第三"]);
}

#[test]
fn e2e_1373_consolidated_cjk_entity_boosts_keyboard_custom_trie_after_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("boost_trie.db");
    {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        // Record voice repair for `瘦金体` without any prior habit entry!
        for i in 0..3u64 {
            s.record_timeline_event(
                (NOW + i) * 1000,
                "voice_repair",
                APP_NOTES,
                "瘦金体",
                "受精体",
                "瘦金体",
                i.cast_signed() + 1,
            );
        }
        let rep = s.consolidate_entities_at(NOW + 50, true);
        assert!(rep.active_entities >= 1);
    }

    // Reopen must automatically run `boost_keyboard_from_consolidated_ram()`.
    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert!(
        reopened
            .lookup_custom_phrases("shoujinti")
            .iter()
            .any(|(surf, _)| surf == "瘦金体"),
        "consolidated CJK repair entity must boost keyboard custom trie after reopen"
    );
}

#[test]
fn e2e_1374_with_batch_transaction_multi_table_atomic_persistence() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("batch_multi.db");
    {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        s.with_batch_transaction(|st| {
            st.record_commit("luomo", "落墨", APP_NOTES, NOW);
            st.record_bigram("使用", "落墨", NOW);
            st.record_negative_feedback("luomo", "落寞", "落墨");
            st.record_typing_sample(
                &TypingSample {
                    left_context: "使用".into(),
                    raw_keys: "luomo".into(),
                    committed_surface: "落墨".into(),
                    app_bundle_id: APP_NOTES.into(),
                },
                NOW,
            );
            st.record_timeline_event(NOW * 1000, "keyboard", APP_NOTES, "落墨", "", "", 0);
        });
    }

    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(reopened.habit_count(), 1);
    assert!(reopened.bigram_boost("使用", "落墨") > 0.0);
    assert_eq!(reopened.negative_feedback_entries().len(), 1);
    assert_eq!(reopened.export_typing_samples().unwrap().len(), 1);
    assert_eq!(reopened.timeline_events_since(0, 10).len(), 1);
}

#[test]
fn e2e_1375_external_writer_reload_from_db_syncs_all_tables() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("ext_reload.db");

    let mut reader = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(reader.habit_count(), 0);
    assert!(reader.personal_confusions().is_empty());

    {
        let mut writer = UserStore::open_sqlite(&db).unwrap();
        writer.record_commit("waibu", "外部词", APP_TERM, NOW);
        writer.record_bigram("外部", "词条", NOW);
        writer.record_negative_feedback("waibu", "歪部", "外部词");
        writer.upsert_personal_confusion("F C", "RFC", APP_TERM, "manual", NOW, 2);
        let w = train_personal_reranker(
            &[RerankerTrainingPair {
                reading: "waibu".into(),
                app_bundle_id: APP_TERM.into(),
                chosen_surface: "外部词".into(),
                rejected_surface: "歪部".into(),
                weight: 2.0,
            }],
            NOW,
        );
        writer.save_personal_reranker(w, NOW);
    }

    reader.reload_from_db().unwrap();
    assert_eq!(reader.habit_count(), 1);
    assert_eq!(reader.app_affinity_count(APP_TERM, "外部词"), 1);
    assert!(reader.bigram_boost("外部", "词条") > 0.0);
    assert_eq!(reader.negative_feedback_entries().len(), 1);
    assert_eq!(reader.personal_confusions().len(), 1);
    assert!(!reader.personal_reranker().is_empty());
}

#[test]
fn e2e_1376_clear_all_at_wipes_all_personal_tables_and_allows_clean_relearn() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("clear_relearn.db");
    {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        s.record_commit("old", "旧词", APP_CHAT, NOW);
        s.record_bigram("旧", "词", NOW);
        s.record_negative_feedback("old", "酒词", "旧词");
        s.upsert_personal_confusion("哭得", "CUDA", APP_TERM, "manual", NOW, 2);
        s.record_daily_evolution_report(&make_report("2026-12-25", NOW, true, true));
        let _ = s.consolidate_entities_at(NOW + 10, true);

        s.clear_all_at(NOW + 100);
        assert_eq!(s.habit_count(), 0);
        assert_eq!(s.consolidated_entity_count(), 0);
        assert!(s.personal_confusions().is_empty());
        assert_eq!(s.cleared_before_epoch(), NOW + 100);

        s.record_commit("new", "新学词", APP_CHAT, NOW + 200);
    }

    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(reopened.cleared_before_epoch(), NOW + 100);
    assert_eq!(reopened.habit_count(), 1);
    assert_eq!(reopened.lookup_custom_phrases("new")[0].0, "新学词");
    assert!(reopened.personal_confusions().is_empty());
    assert!(reopened.recent_evolution_reports(10).is_empty());
}

// ============================================================================
// Axis G: Differential, Algebraic & Metamorphic Oracle Verification (E2E-1377..E2E-1392)
// ============================================================================

fn build_device_snapshots() -> (UserSyncSnapshot, UserSyncSnapshot, UserSyncSnapshot) {
    let mut a = UserStore::new();
    a.record_commit("shared", "共享词", APP_TERM, 2_100);
    a.record_commit("shared", "共享词", APP_TERM, 2_105);
    a.record_commit("onlya", "甲专有", APP_TERM, 2_200);
    a.record_commit("stale", "过期词", APP_TERM, 1_500);
    a.record_bigram("共享", "词甲", 2_200);
    a.record_negative_feedback("nf", "错甲", "对甲");

    let mut b = UserStore::new();
    b.clear_all_at(2_000);
    b.record_commit("shared", "共享词", APP_CHAT, 2_300);
    b.record_commit("onlyb", "乙专有", APP_CHAT, 2_350);
    b.record_bigram("共享", "词甲", 2_400);
    b.record_bigram("共享", "词甲", 2_405);
    b.record_negative_feedback("nf", "错甲", "对甲");
    b.record_negative_feedback("nf", "错甲", "对甲");

    let mut c = UserStore::new();
    c.record_commit("onlyc", "丙专有", APP_NOTES, 2_500);
    c.record_commit("shared", "共享词", APP_NOTES, 2_050);
    c.record_bigram("丙前", "丙后", 2_500);
    c.record_negative_feedback("nf2", "错丙", "对丙");

    (
        a.export_sync_snapshot(),
        b.export_sync_snapshot(),
        c.export_sync_snapshot(),
    )
}

#[test]
fn e2e_1377_chimesync_merge_commutativity_oracle() {
    let (sa, sb, _) = build_device_snapshots();

    let mut ab = UserStore::new();
    ab.import_sync_snapshot(sa.clone()).unwrap();
    ab.import_sync_snapshot(sb.clone()).unwrap();

    let mut ba = UserStore::new();
    ba.import_sync_snapshot(sb).unwrap();
    ba.import_sync_snapshot(sa).unwrap();

    assert_eq!(
        normalized_sync_tuple(&ab.export_sync_snapshot()),
        normalized_sync_tuple(&ba.export_sync_snapshot()),
        "merge(A, B) must equal merge(B, A)"
    );
}

#[test]
fn e2e_1378_chimesync_merge_associativity_oracle() {
    let (sa, sb, sc) = build_device_snapshots();

    // merge(merge(A, B), C)
    let mut ab = UserStore::new();
    ab.import_sync_snapshot(sa.clone()).unwrap();
    ab.import_sync_snapshot(sb.clone()).unwrap();
    let mut left = UserStore::new();
    left.import_sync_snapshot(ab.export_sync_snapshot())
        .unwrap();
    left.import_sync_snapshot(sc.clone()).unwrap();

    // merge(A, merge(B, C))
    let mut bc = UserStore::new();
    bc.import_sync_snapshot(sb).unwrap();
    bc.import_sync_snapshot(sc).unwrap();
    let mut right = UserStore::new();
    right.import_sync_snapshot(sa).unwrap();
    right
        .import_sync_snapshot(bc.export_sync_snapshot())
        .unwrap();

    assert_eq!(
        normalized_sync_tuple(&left.export_sync_snapshot()),
        normalized_sync_tuple(&right.export_sync_snapshot()),
        "merge(merge(A, B), C) must equal merge(A, merge(B, C))"
    );
}

#[test]
fn e2e_1379_chimesync_merge_idempotency_oracle() {
    let (sa, sb, _) = build_device_snapshots();

    let mut s1 = UserStore::new();
    s1.import_sync_snapshot(sa.clone()).unwrap();
    let snap_once = s1.export_sync_snapshot();
    s1.import_sync_snapshot(sa.clone()).unwrap();
    assert_eq!(
        normalized_sync_tuple(&snap_once),
        normalized_sync_tuple(&s1.export_sync_snapshot()),
        "merge(A, A) must equal A"
    );

    s1.import_sync_snapshot(sb.clone()).unwrap();
    let snap_ab = s1.export_sync_snapshot();
    for _ in 0..3 {
        s1.import_sync_snapshot(sb.clone()).unwrap();
        s1.import_sync_snapshot(sa.clone()).unwrap();
    }
    assert_eq!(
        normalized_sync_tuple(&snap_ab),
        normalized_sync_tuple(&s1.export_sync_snapshot()),
        "repeated merges must be strictly idempotent"
    );
}

#[test]
fn e2e_1380_chimesync_ram_vs_sqlite_differential_parity() {
    let (sa, sb, sc) = build_device_snapshots();

    let mut ram = UserStore::new();
    ram.import_sync_snapshot(sa.clone()).unwrap();
    ram.import_sync_snapshot(sb.clone()).unwrap();
    ram.import_sync_snapshot(sc.clone()).unwrap();

    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("diff_sync.db");
    {
        let mut disk = UserStore::open_sqlite(&db).unwrap();
        disk.import_sync_snapshot(sa).unwrap();
        disk.import_sync_snapshot(sb).unwrap();
        disk.import_sync_snapshot(sc).unwrap();
    }
    let reopened = UserStore::open_sqlite(&db).unwrap();

    assert_eq!(
        normalized_sync_tuple(&ram.export_sync_snapshot()),
        normalized_sync_tuple(&reopened.export_sync_snapshot())
    );
}

#[test]
fn e2e_1381_canary_gate_monotonicity_good_accepted_bad_rejected() {
    let holdout = vec![
        RerankerTrainingPair {
            reading: "zhuliu".into(),
            app_bundle_id: APP_TERM.into(),
            chosen_surface: "驻留".into(),
            rejected_surface: "主流".into(),
            weight: 2.0,
        },
        RerankerTrainingPair {
            reading: "shangxian".into(),
            app_bundle_id: APP_TERM.into(),
            chosen_surface: "上线".into(),
            rejected_surface: "上限".into(),
            weight: 2.0,
        },
        RerankerTrainingPair {
            reading: "bianyi".into(),
            app_bundle_id: APP_TERM.into(),
            chosen_surface: "编译".into(),
            rejected_surface: "便宜".into(),
            weight: 2.0,
        },
    ];
    let inverted: Vec<RerankerTrainingPair> = holdout
        .iter()
        .map(|p| RerankerTrainingPair {
            reading: p.reading.clone(),
            app_bundle_id: p.app_bundle_id.clone(),
            chosen_surface: p.rejected_surface.clone(),
            rejected_surface: p.chosen_surface.clone(),
            weight: p.weight,
        })
        .collect();

    let good_w = train_personal_reranker(&holdout, NOW);
    let bad_w = train_personal_reranker(&inverted, NOW);
    let neutral_w = PersonalRerankerWeights::default();

    let (good_wins, total) = evaluate_personal_reranker_pairs(&good_w, &holdout);
    let (neutral_wins, _) = evaluate_personal_reranker_pairs(&neutral_w, &holdout);
    let (bad_wins, _) = evaluate_personal_reranker_pairs(&bad_w, &holdout);

    assert_eq!(good_wins, total);
    assert_eq!(neutral_wins, 0);
    assert_eq!(bad_wins, 0);
    assert!(good_wins > bad_wins);
}

#[test]
fn e2e_1382_reranker_weight_clamping_and_map_cap_invariants() {
    let mut pairs = Vec::new();
    for i in 0..600usize {
        pairs.push(RerankerTrainingPair {
            reading: format!("read{i}"),
            app_bundle_id: format!("com.app.{i}"),
            chosen_surface: format!("选词{i}"),
            rejected_surface: format!("拒词{i}"),
            weight: 100.0,
        });
    }
    let w = train_personal_reranker(&pairs, NOW);
    assert!(
        w.feature_weights
            .iter()
            .all(|v| v.is_finite() && v.abs() <= 0.6001)
    );
    assert!(w.app_surface_bias.len() <= 512);
    assert!(w.reading_surface_bias.len() <= 512);
    assert!(
        w.app_surface_bias
            .values()
            .all(|v| v.is_finite() && v.abs() <= 1.2001)
    );
    assert!(
        w.reading_surface_bias
            .values()
            .all(|v| v.is_finite() && v.abs() <= 1.2001)
    );

    let d = w.score_candidate_delta("read0", "com.app.0", "选词0", [1.0; 8]);
    assert!(d.is_finite() && (-1.5..=1.5).contains(&d));
}

#[test]
fn e2e_1383_mining_zero_false_positive_on_common_zh_en_and_transient_backspace() {
    let base_ms: i64 = 1_760_000_000_000;
    let events = vec![
        // Stopwords must never produce a confusion entry.
        TimelineEventRecord {
            id: 1,
            created_ms: base_ms,
            modality: "voice_repair".into(),
            app_bundle_id: APP_NOTES.into(),
            text: "the cat".into(),
            diff_old: "and cat".into(),
            diff_new: "the cat".into(),
            voice_log_id: 1,
        },
        TimelineEventRecord {
            id: 2,
            created_ms: base_ms + 5_000,
            modality: "keyboard_repair".into(),
            app_bundle_id: APP_NOTES.into(),
            text: "今天天气".into(),
            diff_old: "今天天气".into(),
            diff_new: "今天天气".into(),
            voice_log_id: 0,
        },
        // Unrelated normal Chinese phrases.
        TimelineEventRecord {
            id: 3,
            created_ms: base_ms + 10_000,
            modality: "voice_repair".into(),
            app_bundle_id: APP_NOTES.into(),
            text: "我们去吃饭吧".into(),
            diff_old: "我们去睡觉吧".into(),
            diff_new: "我们去吃饭吧".into(),
            voice_log_id: 2,
        },
    ];
    assert!(mine_implicit_edits(&events, &[]).is_empty());

    // Mid-backspace transient truncations (`fly -> fl`, `record -> rec`) must not fire.
    let transient1 = extract_in_field_manual_edits(
        "今天我们来测试一下 fly 这个命令",
        "今天我们来测试一下 fl 这个命令",
    );
    let transient2 = extract_in_field_manual_edits(
        "请打开刚才的 record 文件检查一下",
        "请打开刚才的 rec 文件检查一下",
    );
    assert!(
        transient1.is_empty(),
        "transient backspace leaked: {transient1:?}"
    );
    assert!(
        transient2.is_empty(),
        "transient backspace leaked: {transient2:?}"
    );
}

#[test]
fn e2e_1384_score_boost_recency_decay_monotonicity_and_app_affinity_cap() {
    let mut store = UserStore::new();
    for i in 0..500u64 {
        store.record_commit("k8s", "Kubernetes", APP_TERM, NOW + i);
    }
    let t_ref = NOW + 500;
    // App affinity component is strictly capped at `3.4`.
    let with_app = store.score_boost("k8s", "Kubernetes", APP_TERM, t_ref);
    let no_app = store.score_boost("k8s", "Kubernetes", APP_CHAT, t_ref);
    let app_contrib = with_app - no_app;
    assert!(
        app_contrib > 3.3 && app_contrib <= 3.4001,
        "app affinity cap violated: {app_contrib}"
    );

    // Strictly non-increasing across increasing ages.
    let mut prev = f32::INFINITY;
    for days in [0u64, 7, 14, 30, 90, 365, 1000] {
        let cur = store.score_boost("k8s", "Kubernetes", APP_CHAT, t_ref + days * 86_400);
        assert!(cur.is_finite() && cur >= 0.0);
        assert!(
            cur <= prev + 1e-6,
            "decay non-monotonic at day {days}: {prev} -> {cur}"
        );
        prev = cur;
    }
}

#[test]
fn e2e_1385_revert_commit_for_app_exact_algebraic_symmetry_ram_and_sqlite() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("sym.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();

    let apps = [APP_TERM, APP_CHAT, APP_NOTES];
    for (idx, app) in apps.iter().enumerate() {
        for rep in 0..4u64 {
            store.record_commit("sym", "对称词", app, NOW + (idx as u64) * 10 + rep);
        }
    }
    assert_eq!(
        store
            .candidate_authority("sym", "对称词", NOW + 50)
            .commit_count,
        12
    );

    // Revert every single commit across all 3 apps.
    for app in apps {
        for _ in 0..4 {
            store.revert_commit_for_app("sym", "对称词", app);
        }
    }
    assert_eq!(store.habit_count(), 0);
    assert!(store.lookup_custom_phrases("sym").is_empty());
    for app in apps {
        assert_eq!(store.app_affinity_count(app, "对称词"), 0);
        assert_eq!(store.score_boost("sym", "对称词", app, NOW + 60), 0.0);
    }

    drop(store);
    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(reopened.habit_count(), 0);
    assert_eq!(reopened.app_affinity_count(APP_TERM, "对称词"), 0);
}

#[test]
fn e2e_1386_revert_commit_for_app_partial_decrement_precision() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("partial_rev.db");
    {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        for i in 0..5u64 {
            s.record_commit("part", "部分撤销", APP_NOTES, NOW + i);
        }
        s.revert_commit_for_app("part", "部分撤销", APP_NOTES);
        s.revert_commit_for_app("part", "部分撤销", APP_NOTES);
    }
    let reopened = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(
        reopened
            .candidate_authority("part", "部分撤销", NOW + 10)
            .commit_count,
        3
    );
    assert_eq!(reopened.app_affinity_count(APP_NOTES, "部分撤销"), 3);
}

#[test]
fn e2e_1387_matching_personal_entities_is_exact_substring_subset_of_active() {
    let mut store = UserStore::new();
    for (r, s) in [
        ("shoujinti", "瘦金体"),
        ("zhangjufu", "张聚夫"),
        ("wangxiaofeng", "王晓峰"),
        ("luomozhuzi", "落墨铸字"),
    ] {
        store.record_commit(r, s, APP_NOTES, NOW);
    }
    let all = store.active_personal_entities(NOW + 10, 50);
    let raw = "woxihuanshoujintiheluomozhuzi";
    let matched = store.matching_personal_entities(raw, NOW + 10, 50);

    assert_eq!(matched.len(), 2);
    for item in &matched {
        assert!(raw.contains(&item.0));
        assert!(all.iter().any(|a| a.0 == item.0 && a.1 == item.1));
    }
    // Inputs shorter than 4 chars return empty cleanly.
    assert!(
        store
            .matching_personal_entities("abc", NOW + 10, 10)
            .is_empty()
    );
}

#[test]
fn e2e_1388_lifetime_entities_retain_stale_terms_after_active_voice_decay() {
    let mut store = UserStore::new();
    let one_year_ago = NOW - 365 * 86_400;
    store.record_commit("shoujinti", "瘦金体", APP_NOTES, one_year_ago);
    store.record_commit("xinci", "新词条", APP_NOTES, NOW);

    let active = store.active_voice_bias_entities(NOW + 10, 16);
    assert!(active.contains(&"新词条".to_string()));
    assert!(
        !active.contains(&"瘦金体".to_string()),
        "365-day single commit should decay below active cutoff"
    );

    let lifetime = store.all_lifetime_personal_entities(16);
    assert!(lifetime.iter().any(|(s, _)| s == "瘦金体"));
    assert!(lifetime.iter().any(|(s, _)| s == "新词条"));
}

#[test]
fn e2e_1389_extract_in_field_manual_edits_sentence_isolation_and_identity_oracle() {
    let voice = "今天先验证 face one 的指标。";
    let field = "开场白，今天先验证 phase 1 的指标。第二句完全无关的内容。";
    let edits = extract_in_field_manual_edits(voice, field);
    assert_eq!(edits.len(), 1, "edits={edits:?}");
    assert_eq!(edits[0].0.to_ascii_lowercase(), "face one");
    assert_eq!(edits[0].1, "phase 1");
    assert!(!edits[0].1.contains("第二句"));

    // Identical or substring-contained text always yields empty vec.
    assert!(extract_in_field_manual_edits(voice, voice).is_empty());
    assert!(extract_in_field_manual_edits("今天先验证", "前缀今天先验证后缀").is_empty());
}

#[test]
fn e2e_1390_acoustic_plausibility_bounds_and_normalization_invariance() {
    for (a, b) in [
        ("F C", "RFC"),
        ("  f   c. ", "RFC"),
        ("Get Up!", "GitHub"),
        ("哭得。", "CUDA"),
        ("受精体", "瘦金体"),
        ("完全无关", "Kubernetes"),
    ] {
        let s = acoustic_plausibility(a, b);
        assert!(
            s.is_finite() && (0.0..=1.0).contains(&s),
            "score={s} out of [0,1]"
        );
    }
    let p1 = acoustic_plausibility("F C", "RFC");
    let p2 = acoustic_plausibility("  \"f   c\"! ", "RFC");
    assert!(
        (p1 - p2).abs() < 1e-6,
        "normalization invariance failed: {p1} vs {p2}"
    );
}

#[test]
fn e2e_1391_personal_confusions_deterministic_sort_order_ram_and_sqlite() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("sort_conf.db");
    {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        s.upsert_personal_confusion("Pitoc", "PyTorch", APP_TERM, "manual", NOW, 1);
        s.upsert_personal_confusion("哭得", "CUDA", APP_TERM, "manual", NOW, 5);
        s.upsert_personal_confusion("F C", "RFC", APP_TERM, "manual", NOW, 3);
        s.upsert_personal_confusion("Get Up", "GitHub", APP_TERM, "manual", NOW, 3);
        let ram_order: Vec<&str> = s
            .personal_confusions()
            .iter()
            .map(|c| c.slip_norm.as_str())
            .collect();
        assert_eq!(ram_order, vec!["哭得", "f c", "get up", "pitoc"]);
    }

    let reopened = UserStore::open_sqlite(&db).unwrap();
    let disk_order: Vec<&str> = reopened
        .personal_confusions()
        .iter()
        .map(|c| c.slip_norm.as_str())
        .collect();
    assert_eq!(disk_order, vec!["哭得", "f c", "get up", "pitoc"]);
}

#[test]
fn e2e_1392_negative_feedback_penalty_strictly_bounded_after_100_rejections() {
    let mut store = UserStore::new();
    for _ in 0..100 {
        store.record_negative_feedback("shishi", "事实", "试试");
    }
    let rej_score = store.score_boost("shishi", "事实", APP_NOTES, NOW);
    let pref_score = store.score_boost("shishi", "试试", APP_NOTES, NOW);
    assert!(rej_score.is_finite() && (-2.1501..0.0).contains(&rej_score));
    assert!(pref_score.is_finite() && pref_score > 0.0 && pref_score <= 6.0);
}

// ============================================================================
// Axis H: Fault Injection, Corruption, Secret Fuzzing & Concurrency (E2E-1393..E2E-1408)
// ============================================================================

#[test]
fn e2e_1393_corrupt_sqlite_header_truncated_and_corrupt_btree_pages() {
    let dir = tempfile::tempdir().unwrap();

    // 1. Corrupt magic header.
    let bad_hdr = dir.path().join("bad_hdr.db");
    std::fs::write(&bad_hdr, b"CORRUPT_HEADER_NOT_SQLITE_3\0\0\0").unwrap();
    assert!(UserStore::open_sqlite(&bad_hdr).is_err());

    // 2. Truncated 100-byte SQLite header file.
    let valid_db = dir.path().join("valid_seed.db");
    {
        let mut s = UserStore::open_sqlite(&valid_db).unwrap();
        s.record_commit("a", "甲词", APP_NOTES, NOW);
        s.trim_memory();
    }
    let raw = std::fs::read(&valid_db).unwrap();
    let trunc_db = dir.path().join("trunc.db");
    std::fs::write(&trunc_db, &raw[..100.min(raw.len())]).unwrap();
    assert!(UserStore::open_sqlite(&trunc_db).is_err());

    // 3. Flipped interior page bytes -> must return Err or recover cleanly, NEVER panic.
    let flipped_db = dir.path().join("flipped.db");
    let mut corrupted = raw;
    for b in corrupted.iter_mut().skip(100) {
        *b ^= 0xAA;
    }
    std::fs::write(&flipped_db, &corrupted).unwrap();
    assert!(UserStore::open_sqlite(&flipped_db).is_err());
}

#[test]
fn e2e_1394_readonly_db_file_and_readonly_dir_fault_injection() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("ro_file.db");
    {
        let mut s = UserStore::open_sqlite(&db).unwrap();
        s.record_commit("seed", "种子", APP_NOTES, NOW);
        s.trim_memory();
    }

    // Make the DB file read-only (`0o444`): opening or writing via transactional sync must fail
    // cleanly without panicking or leaving RAM ahead of disk.
    std::fs::set_permissions(&db, std::fs::Permissions::from_mode(0o444)).unwrap();
    let write_failed = match UserStore::open_sqlite(&db) {
        Err(_) => true,
        Ok(mut ro_store) => {
            let snap = UserSyncSnapshot {
                version: 1,
                exported_at_secs: NOW + 10,
                cleared_before_epoch: 0,
                habits: vec![UserSyncHabit {
                    reading: "blocked".into(),
                    surface: "只读拦截".into(),
                    weight: 2.0,
                    last_used_secs: NOW + 10,
                    commit_count: 1,
                }],
                user_bigrams: vec![],
                app_affinity: vec![],
                negative_feedback: vec![],
            };
            let res = ro_store.import_sync_snapshot(snap);
            assert!(
                ro_store.lookup_custom_phrases("blocked").is_empty(),
                "failed write on read-only DB must not leave RAM ahead of disk"
            );
            res.is_err()
        }
    };
    std::fs::set_permissions(&db, std::fs::Permissions::from_mode(0o644)).unwrap();
    assert!(write_failed, "read-only SQLite file must reject writes");

    // Read-only directory (`0o555`): creating a new DB fails cleanly.
    let ro_dir = dir.path().join("ro_dir");
    std::fs::create_dir(&ro_dir).unwrap();
    std::fs::set_permissions(&ro_dir, std::fs::Permissions::from_mode(0o555)).unwrap();
    let res_ro_dir = UserStore::open_sqlite(&ro_dir.join("new.db"));
    std::fs::set_permissions(&ro_dir, std::fs::Permissions::from_mode(0o755)).unwrap();
    assert!(res_ro_dir.is_err());
}

#[test]
fn e2e_1395_malformed_chimesync_json_gzip_and_hostile_snapshot_filtering() {
    // Truncated JSON, garbage, and raw gzip magic bytes rejected cleanly by serde_json.
    for bad in [
        &b""[..],
        &b"{truncated"[..],
        &b"\x1F\x8B\x08\x00\x00\x00\x00\x00\x00\x03\xAB\xE6"[..],
        &b"{\"version\":\"not_u32\"}"[..],
    ] {
        assert!(serde_json::from_slice::<UserSyncSnapshot>(bad).is_err());
    }

    // Hostile in-memory snapshot with NaN/Inf/negative weights, empty keys, 0 counts, extreme ts.
    let hostile = UserSyncSnapshot {
        version: 1,
        exported_at_secs: u64::MAX,
        cleared_before_epoch: 100,
        habits: vec![
            UserSyncHabit {
                reading: String::new(),
                surface: "空读音".into(),
                weight: 2.0,
                last_used_secs: 500,
                commit_count: 1,
            },
            UserSyncHabit {
                reading: "nan".into(),
                surface: "非数".into(),
                weight: f32::NAN,
                last_used_secs: 500,
                commit_count: 1,
            },
            UserSyncHabit {
                reading: "inf".into(),
                surface: "无穷".into(),
                weight: f32::INFINITY,
                last_used_secs: 500,
                commit_count: 1,
            },
            UserSyncHabit {
                reading: "huge".into(),
                surface: "超大权".into(),
                weight: 9999.0,
                last_used_secs: 500,
                commit_count: 0,
            },
        ],
        user_bigrams: vec![UserSyncBigram {
            prev_surface: "前".into(),
            next_surface: "后".into(),
            count: 0,
            last_used_secs: 500,
        }],
        app_affinity: vec![UserSyncAppAffinity {
            app_bundle_id: String::new(),
            surface: "词".into(),
            count: 5,
        }],
        negative_feedback: vec![UserSyncNegativeFeedback {
            reading: "r".into(),
            rejected_surface: "a".into(),
            preferred_surface: "b".into(),
            count: 0,
        }],
    };

    let mut store = UserStore::new();
    let rep = store.import_sync_snapshot(hostile).unwrap();
    assert_eq!(rep.habits_merged, 1);
    assert_eq!(rep.bigrams_merged, 0);
    assert_eq!(rep.app_affinity_merged, 0);
    assert_eq!(rep.negative_feedback_merged, 0);
    // Clamped weight <= 20.0 and commit_count >= 1.
    let exported = store.export_sync_snapshot();
    assert_eq!(exported.habits[0].surface, "超大权");
    assert!((exported.habits[0].weight - 20.0).abs() < 1e-5);
    assert_eq!(exported.habits[0].commit_count, 1);
}

#[test]
fn e2e_1396_train_personal_reranker_nan_inf_extreme_weights_zero_contamination() {
    let pairs = vec![
        RerankerTrainingPair {
            reading: "nan_case".into(),
            app_bundle_id: APP_TERM.into(),
            chosen_surface: "选甲".into(),
            rejected_surface: "拒甲".into(),
            weight: f32::NAN,
        },
        RerankerTrainingPair {
            reading: "inf_case".into(),
            app_bundle_id: APP_TERM.into(),
            chosen_surface: "选乙".into(),
            rejected_surface: "拒乙".into(),
            weight: f32::INFINITY,
        },
        RerankerTrainingPair {
            reading: "ninf_case".into(),
            app_bundle_id: APP_TERM.into(),
            chosen_surface: "选丙".into(),
            rejected_surface: "拒丙".into(),
            weight: f32::NEG_INFINITY,
        },
        RerankerTrainingPair {
            reading: "neg_case".into(),
            app_bundle_id: APP_TERM.into(),
            chosen_surface: "选丁".into(),
            rejected_surface: "拒丁".into(),
            weight: -50.0,
        },
    ];
    let w = train_personal_reranker(&pairs, NOW);
    assert!(w.feature_weights.iter().all(|v| v.is_finite()));
    assert!(w.app_surface_bias.values().all(|v| v.is_finite()));
    assert!(w.reading_surface_bias.values().all(|v| v.is_finite()));

    // Must serialize & deserialize cleanly via JSON (NaN would break JSON roundtrip).
    let json = serde_json::to_string(&w).unwrap();
    let back: PersonalRerankerWeights = serde_json::from_str(&json).unwrap();
    assert_eq!(back, w);
}

#[test]
fn e2e_1397_poisoned_reranker_weights_nan_inf_never_leak_from_scoring() {
    let mut poisoned = PersonalRerankerWeights {
        version: 1,
        updated_secs: NOW,
        train_pairs: 5,
        feature_weights: [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.2,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        app_surface_bias: HashMap::new(),
        reading_surface_bias: HashMap::new(),
    };
    poisoned
        .app_surface_bias
        .insert(format!("{APP_TERM}\t驻留"), f32::NAN);
    poisoned
        .app_surface_bias
        .insert("*\t驻留".to_string(), f32::INFINITY);
    poisoned
        .reading_surface_bias
        .insert("zhuliu\t驻留".to_string(), f32::NEG_INFINITY);

    for feat in [
        [f32::NAN; 8],
        [f32::INFINITY; 8],
        [f32::NEG_INFINITY; 8],
        [1.0; 8],
    ] {
        let d = poisoned.score_candidate_delta("zhuliu", APP_TERM, "驻留", feat);
        assert!(
            d.is_finite() && (-1.5..=1.5).contains(&d),
            "leaked delta={d}"
        );
    }
}

#[test]
fn e2e_1398_extreme_timestamps_zero_u64_max_and_clock_skew_safe() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("extreme_ts.db");
    let mut store = UserStore::open_sqlite(&db).unwrap();

    for ts in [0u64, 1, i64::MAX as u64, u64::MAX] {
        store.record_commit("ts", "极值时间", APP_NOTES, ts);
        store.record_bigram("极值", "时间", ts);
        store.upsert_personal_confusion("哭得", "CUDA", APP_TERM, "manual", ts, 1);
        let b = store.score_boost("ts", "极值时间", APP_NOTES, 1_000);
        assert!(b.is_finite() && b >= 0.0);
    }
    let _ = store.consolidate_entities_at(u64::MAX, true);
    let _ = store.consolidate_entities_at(0, true);
    store.clear_all_at(u64::MAX);
    assert_eq!(store.cleared_before_epoch(), u64::MAX);
}

#[test]
fn e2e_1399_secret_redaction_fuzzing_cloud_and_api_credentials() {
    let stripe_live = format!("{}{}", "sk_live_", "abcdefghijklmnopqrstuvwx");
    let stripe_test = format!("{}{}", "sk_test_", "abcdefghijklmnopqrstuvwx");
    let stripe_rk = format!("{}{}", "rk_live_", "abcdefghijklmnopqrstuvwx");
    let stripe_wh = format!("{}{}", "whsec_", "abcdefghijklmnopqrstuvwx");
    let ghp_tok = format!("{}{}", "ghp_", "1234567890abcdefghijklmnopqrstuvwxyz");
    let gho_tok = format!("{}{}", "gho_", "1234567890abcdefghijklmnopqrstuvwxyz");
    let ghu_tok = format!("{}{}", "ghu_", "1234567890abcdefghijklmnopqrstuvwxyz");
    let ghs_tok = format!("{}{}", "ghs_", "1234567890abcdefghijklmnopqrstuvwxyz");
    let ghr_tok = format!("{}{}", "ghr_", "1234567890abcdefghijklmnopqrstuvwxyz");
    let gh_pat = format!("{}{}", "github_pat_", "11AAAAAA01234567890123456");
    let openai_tok = format!("{}{}", "sk-proj-", "abcdefghijklmnopqrstuvwxyz1234");
    let anth_tok = format!("{}{}", "sk-ant-api03-", "abcdefghijklmnop");
    let google_key = format!("{}{}", "AIzaSy", "DaGmWKa4JsXZ-HjGw7ISLn_3namBGqeQe");
    let slack_b = format!("{}{}", "xoxb-", "12345-67890-abcdefghijklmnop");
    let slack_p = format!("{}{}", "xoxp-", "abcdef-ghijkl-mnopqrstuvwx");
    let slack_a = format!("{}{}", "xoxa-", "abcdef-ghijkl-mnopqrstuvwx");
    let slack_r = format!("{}{}", "xoxr-", "abcdef-ghijkl-mnopqrstuvwx");
    let must_block = [
        "AKIAIOSFODNN7EXAMPLE",
        "ASIAIOSFODNN7EXAMPLE",
        ghp_tok.as_str(),
        gho_tok.as_str(),
        ghu_tok.as_str(),
        ghs_tok.as_str(),
        ghr_tok.as_str(),
        gh_pat.as_str(),
        openai_tok.as_str(),
        anth_tok.as_str(),
        stripe_live.as_str(),
        stripe_test.as_str(),
        stripe_rk.as_str(),
        stripe_wh.as_str(),
        google_key.as_str(),
        slack_b.as_str(),
        slack_p.as_str(),
        slack_a.as_str(),
        slack_r.as_str(),
    ];
    for s in must_block {
        assert!(
            contains_sensitive_or_noise_pattern(s),
            "credential `{s}` must be redacted"
        );
    }

    // Zero false positives on ordinary words sharing short prefixes (`Asia`, `GitHub`, `Stripe`).
    for safe in [
        "Asia",
        "Asian",
        "GitHub",
        "Stripe",
        "Slack",
        "Kubernetes",
        "瘦金体",
        "落墨",
    ] {
        assert!(
            !contains_sensitive_or_noise_pattern(safe),
            "normal word `{safe}` falsely flagged as sensitive!"
        );
    }
}

#[test]
fn e2e_1400_secret_redaction_fuzzing_tokens_keys_db_urls_and_pii() {
    let must_block = [
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiJhYmNkZWYifQ.\
         SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c",
        "Bearer abcdefghijklmnopqrstuvwxyz",
        "-----BEGIN PRIVATE KEY-----",
        "-----BEGIN RSA PRIVATE KEY-----",
        "-----BEGIN OPENSSH PRIVATE KEY-----",
        "ssh-rsa AAAAB3NzaC1yc2EAAAADAQABAAABAQ",
        "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAI",
        "postgres://admin:secret@localhost:5432/prod",
        "postgresql://dbuser:pw@localhost/app",
        "mysql://root:pass@localhost:3306/db",
        "mongodb+srv://usr:pw@cluster/db",
        "redis://:secret@localhost:6379/0",
        "amqp://guest:guest@localhost:5672/",
        "https://api.internal.corp/v1/secret",
        "http://127.0.0.1:8080/admin",
        "/Users/tchen/.ssh/id_ed25519",
        "/tmp/secret.key",
        "~/.aws/credentials",
        "alice.smith@company.io",
        "13800138000",
        "4155550199",
        "28e05dc",
    ];
    for s in must_block {
        assert!(
            contains_sensitive_or_noise_pattern(s),
            "token/URL/PII `{s}` must be redacted"
        );
    }
}

#[test]
fn e2e_1401_end_to_end_secret_scrubbing_across_all_evolution_apis() {
    let stripe_live = format!("{}{}", "sk_live_", "abcdefghijklmnopqrstuvwx");
    let secrets = [
        "AKIAIOSFODNN7EXAMPLE",
        stripe_live.as_str(),
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiJhYmNkZWYifQ.signature_token_value",
        "postgres://admin:secret@localhost:5432/prod",
        "alice@example.com",
    ];

    let mut store = UserStore::new();
    let mut events = Vec::new();
    let mut rr_pairs = Vec::new();
    for (idx, sec) in secrets.iter().enumerate() {
        assert!(!is_safe_confusion_pair("slipword", sec));
        assert!(!is_safe_confusion_pair(sec, "Canonical"));
        assert!(!store.upsert_personal_confusion("slipword", sec, APP_TERM, "manual", NOW, 2));
        let idx_i64 = i64::try_from(idx).unwrap();
        events.push(TimelineEventRecord {
            id: idx_i64 + 1,
            created_ms: 1_760_000_000_000 + idx_i64 * 1000,
            modality: "user_manual_edit".into(),
            app_bundle_id: APP_TERM.into(),
            text: String::new(),
            diff_old: "oldtoken".into(),
            diff_new: (*sec).to_string(),
            voice_log_id: 0,
        });
        rr_pairs.push(RerankerTrainingPair {
            reading: "sec".into(),
            app_bundle_id: APP_TERM.into(),
            chosen_surface: (*sec).to_string(),
            rejected_surface: "other".into(),
            weight: 3.0,
        });
    }

    assert!(store.personal_confusions().is_empty());
    assert!(mine_implicit_edits(&events, &[]).is_empty());
    let w = train_personal_reranker(&rr_pairs, NOW);
    assert!(w.app_surface_bias.is_empty());
    assert!(w.reading_surface_bias.is_empty());
}

#[test]
fn e2e_1402_corrupt_json_in_sqlite_personalization_tables_graceful_recovery() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("corrupt_json.db");
    {
        let _ = UserStore::open_sqlite(&db).unwrap();
        let conn = Connection::open(&db).unwrap();
        conn.execute_batch(
            "INSERT OR REPLACE INTO personal_reranker_state VALUES ('reranker_active', \
             '{bad_json', 10);
             INSERT OR REPLACE INTO personal_reranker_state VALUES ('reranker_prev', 'not_json', \
             10);
             INSERT OR REPLACE INTO personal_reranker_state VALUES ('confusions_prev', '[[[', 10);
             INSERT INTO daily_evolution_reports (created_secs, day_key, summary_json)
             VALUES (1760000000, '2026-12-26', '{corrupt');",
        )
        .unwrap();
    }

    let mut store = UserStore::open_sqlite(&db).unwrap();
    assert!(store.personal_reranker().is_empty());
    assert!(!store.rollback_personalization_snapshot());
    assert!(store.recent_evolution_reports(10).is_empty());
}

#[test]
fn e2e_1403_corrupt_sync_meta_values_graceful_fallback_to_zero() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("bad_meta.db");
    {
        let _ = UserStore::open_sqlite(&db).unwrap();
        let conn = Connection::open(&db).unwrap();
        conn.execute_batch(
            "INSERT OR REPLACE INTO sync_meta VALUES ('cleared_before_epoch', 'not_a_number');
             INSERT OR REPLACE INTO sync_meta VALUES ('last_nightly_evolution_secs', '-999');
             INSERT OR REPLACE INTO sync_meta VALUES ('entity_consolidation_version', \
             '99999999999999999999');
             INSERT OR REPLACE INTO sync_meta VALUES ('personalization_schema_version', 'abc');",
        )
        .unwrap();
    }

    let store = UserStore::open_sqlite(&db).unwrap();
    assert_eq!(store.cleared_before_epoch(), 0);
    assert_eq!(store.last_evolution_secs(), 0);
}

#[test]
fn e2e_1404_hostile_unicode_bidi_nul_zwj_and_8kb_strings_zero_panic() {
    let huge = "字".repeat(2800);
    let samples = [
        "\u{202E}reversed\0null",
        "👨‍👩‍👧‍👦\u{200D}emoji",
        "a\u{0301}\u{0302}\u{0303}",
        huge.as_str(),
    ];

    let mut store = UserStore::new();
    for s in samples {
        store.record_commit("key", s, APP_NOTES, NOW);
        let _ = store.upsert_personal_confusion(s, "正常词", APP_NOTES, "manual", NOW, 1);
        let _ = normalize_confusion_slip(s);
        let _ = acoustic_plausibility(s, "瘦金体");
        let _ = extract_minimal_diff_span(s, "正常句子");
        let _ = extract_in_field_manual_edits(s, "正常句子");
    }
}

#[test]
fn e2e_1405_export_typing_samples_readonly_fault_injection() {
    let dir = tempfile::tempdir().unwrap();
    assert!(UserStore::export_typing_samples_readonly(&dir.path().join("missing.db")).is_err());

    let corrupt = dir.path().join("corrupt.db");
    std::fs::write(&corrupt, b"NOT_SQLITE").unwrap();
    assert!(UserStore::export_typing_samples_readonly(&corrupt).is_err());

    let no_table = dir.path().join("no_table.db");
    {
        let conn = Connection::open(&no_table).unwrap();
        conn.execute_batch("CREATE TABLE other (id INTEGER);")
            .unwrap();
    }
    assert!(UserStore::export_typing_samples_readonly(&no_table).is_err());
}

#[test]
fn e2e_1406_six_thread_concurrent_sqlite_wal_rw_contention_stress() {
    let dir = tempfile::tempdir().unwrap();
    let db = Arc::new(dir.path().join("wal_6t_rw.db"));
    {
        let mut init = UserStore::open_sqlite(&db).unwrap();
        init.record_commit("seed", "初始种子", APP_NOTES, NOW);
        init.record_typing_sample(
            &TypingSample {
                left_context: "前".into(),
                raw_keys: "seed".into(),
                committed_surface: "初始种子".into(),
                app_bundle_id: APP_NOTES.into(),
            },
            NOW,
        );
    }

    let mut handles = Vec::new();
    // 3 writer threads exercising habits, bigrams, negative feedback, and confusions.
    for tid in 0..3u64 {
        let p = Arc::clone(&db);
        handles.push(thread::spawn(move || {
            let mut w = UserStore::open_sqlite(&p).unwrap();
            for j in 0..20u64 {
                w.record_commit(
                    &format!("w{tid}_{j}"),
                    &format!("写入{tid}_{j}"),
                    APP_TERM,
                    NOW + tid * 100 + j,
                );
                w.record_bigram(&format!("前{tid}"), &format!("后{j}"), NOW + j);
                w.record_negative_feedback(&format!("nf{tid}_{j}"), "错词", "对词");
            }
            w.upsert_personal_confusion(
                &format!("slip{tid}x"),
                &format!("Canon{tid}"),
                APP_TERM,
                "manual",
                NOW + tid,
                2,
            );
        }));
    }
    // 3 reader threads exercising reload_from_db, score_boost, export_sync_snapshot, readonly
    // export.
    for _ in 0..3 {
        let p = Arc::clone(&db);
        handles.push(thread::spawn(move || {
            let mut r = UserStore::open_sqlite(&p).unwrap();
            for _ in 0..15 {
                let _ = r.reload_from_db();
                let _ = r.score_boost("seed", "初始种子", APP_NOTES, NOW + 50);
                let _ = r.export_sync_snapshot();
                let samples = UserStore::export_typing_samples_readonly(&p).unwrap();
                assert!(!samples.is_empty());
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    let conn = Connection::open(db.as_ref()).unwrap();
    let ok: String = conn
        .query_row("PRAGMA integrity_check;", [], |r| r.get(0))
        .unwrap();
    assert_eq!(ok, "ok");

    let final_s = UserStore::open_sqlite(&db).unwrap();
    assert!(
        final_s.habit_count() >= 55,
        "habit_count={}",
        final_s.habit_count()
    );
}

#[test]
fn e2e_1407_six_thread_concurrent_wal_sync_merge_timeline_and_consolidation_stress() {
    let dir = tempfile::tempdir().unwrap();
    let db = Arc::new(dir.path().join("wal_6t_sync.db"));
    {
        let mut init = UserStore::open_sqlite(&db).unwrap();
        init.record_commit("base", "基线词", APP_TERM, NOW);
    }

    let mut handles = Vec::new();
    for tid in 0..3u64 {
        let p = Arc::clone(&db);
        handles.push(thread::spawn(move || {
            let mut s = UserStore::open_sqlite(&p).unwrap();
            let snap = UserSyncSnapshot {
                version: 1,
                exported_at_secs: NOW + tid,
                cleared_before_epoch: 0,
                habits: (0..10u64)
                    .map(|j| UserSyncHabit {
                        reading: format!("sync{tid}_{j}"),
                        surface: format!("同步词{tid}_{j}"),
                        weight: 2.5,
                        last_used_secs: NOW + j,
                        commit_count: 2,
                    })
                    .collect(),
                user_bigrams: vec![],
                app_affinity: vec![],
                negative_feedback: vec![],
            };
            // Retry briefly if another transaction holds SQLite IMMEDIATE lock transiently.
            for _ in 0..5 {
                if s.import_sync_snapshot(snap.clone()).is_ok() {
                    break;
                }
            }
            for j in 0..10u64 {
                s.record_timeline_event(
                    (NOW + tid * 100 + j) * 1000,
                    "keyboard",
                    APP_TERM,
                    &format!("Entity{tid}X{j}"),
                    "",
                    "",
                    0,
                );
            }
        }));
    }
    for tid in 0..3u64 {
        let p = Arc::clone(&db);
        handles.push(thread::spawn(move || {
            let mut s = UserStore::open_sqlite(&p).unwrap();
            for j in 0..5u64 {
                let _ = s.consolidate_entities_at(NOW + tid * 50 + j, true);
                let _ = s.timeline_events_since(0, 50);
                s.trim_memory();
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    let conn = Connection::open(db.as_ref()).unwrap();
    let ok: String = conn
        .query_row("PRAGMA integrity_check;", [], |r| r.get(0))
        .unwrap();
    assert_eq!(ok, "ok");
}

#[test]
fn e2e_1408_deterministic_fuzz_evolution_mining_and_plausibility_500_iters() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let alphabet = [
        "face", "phase", "1", "two", "六", "瘦", "金", "体", "受", "精", "CUDA", "哭得", " ", "，",
        "。", "\n", "🦀", "sk-", "F", "C",
    ];

    for iter in 0..500usize {
        let len_a = ((next() % 8) + 1) as usize;
        let len_b = ((next() % 8) + 1) as usize;
        let mut a = String::new();
        let mut b = String::new();
        for _ in 0..len_a {
            a.push_str(alphabet[(next() as usize) % alphabet.len()]);
        }
        for _ in 0..len_b {
            b.push_str(alphabet[(next() as usize) % alphabet.len()]);
        }
        let p = acoustic_plausibility(&a, &b);
        assert!(
            p.is_finite() && (0.0..=1.0).contains(&p),
            "iter {iter}: p={p}"
        );
        let _ = extract_minimal_diff_span(&a, &b);
        let _ = extract_in_field_manual_edits(&a, &b);
        let _ = synthesize_numeral_slot_template(&a, &b);
        let iter_i64 = i64::try_from(iter).unwrap();
        let evs = vec![TimelineEventRecord {
            id: iter_i64,
            created_ms: 1_760_000_000_000 + iter_i64 * 500,
            modality: if iter % 2 == 0 {
                "voice_repair".into()
            } else {
                "user_manual_edit".into()
            },
            app_bundle_id: APP_TERM.into(),
            text: b.clone(),
            diff_old: a,
            diff_new: b,
            voice_log_id: 0,
        }];
        let _ = mine_implicit_edits(&evs, &[]);
    }
}
