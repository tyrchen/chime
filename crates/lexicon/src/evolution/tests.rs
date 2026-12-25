use super::*;

#[test]
fn acoustic_plausibility_captures_live_voice_confusions() {
    assert!(acoustic_plausibility("F C", "RFC") >= 0.65);
    assert!(acoustic_plausibility("Get Up", "GitHub") >= 0.65);
    assert!(acoustic_plausibility("哭得", "CUDA") >= 0.65);
    assert!(acoustic_plausibility("Qura", "CUDA") >= 0.65);
    assert!(acoustic_plausibility("LAI", "CLI") >= 0.65);
    assert!(acoustic_plausibility("Pitoc", "PyTorch") >= 0.55);
    assert!(acoustic_plausibility("Time", "Chime") >= 0.60);
    // Unrelated words must stay low.
    assert!(acoustic_plausibility("今天天气很好", "PostgreSQL") < 0.35);
}

#[test]
fn mines_cross_modal_and_explicit_repair_triples_with_privacy_scrubbing() {
    let events = vec![
        TimelineEventRecord {
            id: 1,
            created_ms: 1_700_000_000_000,
            modality: "voice".to_string(),
            app_bundle_id: "com.mitchellh.ghostty".to_string(),
            text: "哭得。".to_string(),
            diff_old: String::new(),
            diff_new: String::new(),
            voice_log_id: 10,
        },
        TimelineEventRecord {
            id: 2,
            created_ms: 1_700_000_008_000,
            modality: "keyboard".to_string(),
            app_bundle_id: "com.mitchellh.ghostty".to_string(),
            text: "CUDA".to_string(),
            diff_old: String::new(),
            diff_new: String::new(),
            voice_log_id: 0,
        },
        TimelineEventRecord {
            id: 3,
            created_ms: 1_700_000_100_000,
            modality: "voice_repair".to_string(),
            app_bundle_id: "com.mitchellh.ghostty".to_string(),
            text: "然后就启动这个RFC".to_string(),
            diff_old: "然后就启动这个F C".to_string(),
            diff_new: "然后就启动这个RFC".to_string(),
            voice_log_id: 11,
        },
        TimelineEventRecord {
            id: 4,
            created_ms: 1_700_000_200_000,
            modality: "voice_repair".to_string(),
            app_bundle_id: "com.mitchellh.ghostty".to_string(),
            text: "token sk-1234567890abcdef".to_string(),
            diff_old: "token sk-oldsecret".to_string(),
            diff_new: "token sk-1234567890abcdef".to_string(),
            voice_log_id: 12,
        },
    ];

    let mined = mine_implicit_edits(&events, &[]);
    assert!(
        mined
            .iter()
            .any(|m| m.slip == "哭得" && m.canonical == "CUDA"),
        "mined={mined:?}"
    );
    assert!(
        mined
            .iter()
            .any(|m| m.slip == "F C" && m.canonical == "RFC"),
        "mined={mined:?}"
    );
    assert!(
        !mined.iter().any(|m| m.canonical.contains("sk-")),
        "secrets must be scrubbed: {mined:?}"
    );
}

#[test]
fn personal_reranker_learns_pairwise_preferences_and_stays_bounded() {
    let pairs = vec![
        RerankerTrainingPair {
            reading: "zhuliu".to_string(),
            app_bundle_id: "com.mitchellh.ghostty".to_string(),
            chosen_surface: "驻留".to_string(),
            rejected_surface: "主流".to_string(),
            weight: 2.0,
        },
        RerankerTrainingPair {
            reading: "shangxian".to_string(),
            app_bundle_id: "com.mitchellh.ghostty".to_string(),
            chosen_surface: "上线".to_string(),
            rejected_surface: "上限".to_string(),
            weight: 1.5,
        },
    ];
    let weights = train_personal_reranker(&pairs, 1_700_000_000);
    let (wins, total) = evaluate_personal_reranker_pairs(&weights, &pairs);
    assert_eq!(wins, total);
    let delta = weights.score_candidate_delta(
        "zhuliu",
        "com.mitchellh.ghostty",
        "驻留",
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
    );
    assert!(delta > 0.1 && delta <= 1.5, "delta={delta}");
}

#[test]
fn in_field_manual_edit_captures_face_to_phase_and_synthesizes_template() {
    let voice = "我的输入的记录里面，经常性的会出现 face one, face two。";
    let edited =
        "像这样的东西我第一次说了，我的输入的记录里面，经常性的会出现 phase 1, phase 2。然后继续。";
    let diffs = extract_in_field_manual_edits(voice, edited);
    assert!(
        diffs
            .iter()
            .any(|(o, n)| o.eq_ignore_ascii_case("face one") && n == "phase 1"),
        "diffs={diffs:?}"
    );
    assert!(
        diffs
            .iter()
            .any(|(o, n)| o.eq_ignore_ascii_case("face two") && n == "phase 2"),
        "diffs={diffs:?}"
    );
    assert_eq!(
        synthesize_numeral_slot_template("face one", "phase 1"),
        Some(("face <n>".to_string(), "phase <n>".to_string()))
    );
    assert_eq!(
        synthesize_numeral_slot_template("Face六", "Phase 6"),
        Some(("face <n>".to_string(), "Phase <n>".to_string()))
    );
    assert_eq!(
        synthesize_numeral_slot_template("Hugging Face", "Hugging Face"),
        None
    );
}
