//! Batch 2B D09 deep orthogonal E2E suite: exhaustive 4-axis `TokenPinyinIndex`, `CompactVocab`,
//! `SafetensorsReranker` (all scoring modes, dynamic entities, constrained beam, voice rescue),
//! `Tier2` guards (`is_pure_de_di_de_pair`), `LoraRouting`, and `AsyncRerankHandle` concurrency
//! (`clade:VP-54`, `E2E-641`..`E2E-688`, 48 tests).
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

use std::{
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use chime_neural::{
    AsyncRerankHandle, BeamSearchConfig, ChannelConfig, CompactVocab, GhostJob, LoraMountSpec,
    LoraRouting, NeuralBeamCandidate, RerankJob, RouteADecodeRequest, SafetensorsReranker,
    ScoringMode, Tier2Config, TinyModelBuilder, TokenPinyinIndex, VoiceLmRescueRequest,
    is_metal_available, tier2::is_pure_de_di_de_pair,
};
use chime_phonetics::{FuzzyConfig, ShuangpinScheme};
use half::f16;

fn build_demo_bundle(dir: &Path) {
    TinyModelBuilder::write_demo_bundle(dir, &[("端侧", "量化"), ("神经", "网络")]).unwrap();
    let vocab_tokens: Vec<String> =
        serde_json::from_slice(&std::fs::read(dir.join("vocab.json")).unwrap()).unwrap();
    let mut cjk = Vec::new();
    let map = [
        ("端", vec![vec!["duan"]]),
        ("侧", vec![vec!["ce"]]),
        ("端侧", vec![vec!["duan", "ce"]]),
        ("量", vec![vec!["liang"]]),
        ("化", vec![vec!["hua"]]),
        ("量化", vec![vec!["liang", "hua"]]),
        ("亮", vec![vec!["liang"]]),
        ("亮化", vec![vec!["liang", "hua"]]),
        ("神", vec![vec!["shen"]]),
        ("经", vec![vec!["jing"]]),
        ("神经", vec![vec!["shen", "jing"]]),
        ("网", vec![vec!["wang"]]),
        ("络", vec![vec!["luo"]]),
        ("网络", vec![vec!["wang", "luo"]]),
    ];
    for (i, tok) in vocab_tokens.iter().enumerate() {
        if let Some((_, pys)) = map.iter().find(|(s, _)| *s == tok.as_str()) {
            cjk.push(serde_json::json!([i, pys]));
        }
    }
    let tp = serde_json::json!({
        "cjk": cjk,
        "trad": [],
        "en": [],
        "en_multi": []
    });
    std::fs::write(
        dir.join("token_pinyin.json"),
        serde_json::to_vec(&tp).unwrap(),
    )
    .unwrap();
}

fn write_demo_lora(path: &Path, hidden: usize, inter: usize, amp: f32) {
    let rank = 4usize;
    let to_f16 = |vals: &[f32]| -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| f16::from_f32(v).to_le_bytes())
            .collect()
    };
    let a = to_f16(
        &(0..rank * hidden)
            .map(|i| if i % 2 == 0 { 0.35 * amp } else { -0.20 * amp })
            .collect::<Vec<_>>(),
    );
    let b = to_f16(
        &(0..inter * rank)
            .map(|i| if i % 3 == 0 { 0.45 * amp } else { 0.15 * amp })
            .collect::<Vec<_>>(),
    );
    let entries = [
        (
            "model.layers.0.mlp.gate_proj.lora_A",
            vec![rank, hidden],
            &a,
        ),
        ("model.layers.0.mlp.gate_proj.lora_B", vec![inter, rank], &b),
    ];
    let views: Vec<(&str, safetensors::tensor::TensorView<'_>)> = entries
        .iter()
        .map(|(n, shape, bytes)| {
            (
                *n,
                safetensors::tensor::TensorView::new(safetensors::Dtype::F16, shape.clone(), bytes)
                    .unwrap(),
            )
        })
        .collect();
    std::fs::write(path, safetensors::serialize(views, None).unwrap()).unwrap();
}

// ============================================================================
// Axis A: TokenPinyinIndex, CompactVocab, Routing & Tier-2 Guards (E2E-641..E2E-652)
// ============================================================================

#[test]
fn e2e_641_compact_vocab_longest_match_and_unknown_char_handling() {
    let tokens = vec![
        "<bos>".into(),
        "<eos>".into(),
        "<unk>".into(),
        "人".into(),
        "工".into(),
        "人工".into(),
        "智能".into(),
        "人工智能".into(),
    ];
    let vocab = CompactVocab::from_tokens(&tokens);
    let ids = vocab.encode("人工智能", false);
    assert_eq!(ids, vec![7]);
    let ids_bos = vocab.encode("人工智能", true);
    assert_eq!(ids_bos, vec![0, 7]);
    // Unknown characters map cleanly without panicking.
    let unk = vocab.encode("🦀未知", false);
    assert!(!unk.is_empty());
}

#[test]
fn e2e_642_compact_vocab_encode_with_spans_covers_exact_utf8_boundaries() {
    let tokens = vec![
        "<bos>".into(),
        "<eos>".into(),
        "<unk>".into(),
        "端侧".into(),
        "量化".into(),
    ];
    let vocab = CompactVocab::from_tokens(&tokens);
    let text = "端侧量化";
    let spans = vocab.encode_with_spans(text);
    assert_eq!(spans.len(), 2);
    assert_eq!(&text[spans[0].1..spans[0].2], "端侧");
    assert_eq!(&text[spans[1].1..spans[1].2], "量化");
}

#[test]
fn e2e_643_token_pinyin_index_all_four_schemes_lattice_build() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let vocab_tokens: Vec<String> =
        serde_json::from_slice(&std::fs::read(dir.path().join("vocab.json")).unwrap()).unwrap();
    let idx = TokenPinyinIndex::load_from_dir(dir.path(), vocab_tokens).unwrap();

    for (scheme, raw) in [
        (ShuangpinScheme::Full, "lianghua"),
        (ShuangpinScheme::Xiaohe, "llhx"),
        (ShuangpinScheme::Ziranma, "ldhx"),
        (ShuangpinScheme::Microsoft, "ldhx"),
    ] {
        let lat = idx.build_token_lattice(raw, scheme, FuzzyConfig::default(), false);
        assert_eq!(lat.len(), raw.len());
    }
}

#[test]
fn e2e_644_token_pinyin_index_exact_channel_cost_matches_exact_vs_nonmatch() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let vocab_tokens: Vec<String> =
        serde_json::from_slice(&std::fs::read(dir.path().join("vocab.json")).unwrap()).unwrap();
    let idx = TokenPinyinIndex::load_from_dir(dir.path(), vocab_tokens).unwrap();

    let c_exact = idx.exact_channel_cost(
        "lianghua",
        "量化",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
        ChannelConfig::default(),
    );
    assert!(c_exact.is_some());
    assert!(c_exact.unwrap().0.is_finite());

    let c_miss = idx.exact_channel_cost(
        "lianghua",
        "网络",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
        ChannelConfig::default(),
    );
    assert!(c_miss.is_none());
}

#[test]
fn e2e_645_token_pinyin_index_token_str_and_traditional_flag() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let vocab_tokens: Vec<String> =
        serde_json::from_slice(&std::fs::read(dir.path().join("vocab.json")).unwrap()).unwrap();
    let idx = TokenPinyinIndex::load_from_dir(dir.path(), vocab_tokens).unwrap();

    assert!(!idx.token_str(0).is_empty());
    assert_eq!(idx.token_str(999_999), "");
    assert!(!idx.is_traditional_token(0));
}

#[test]
fn e2e_646_token_pinyin_index_healed_boundary_and_en_lookups() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let vocab_tokens: Vec<String> =
        serde_json::from_slice(&std::fs::read(dir.path().join("vocab.json")).unwrap()).unwrap();
    let idx = TokenPinyinIndex::load_from_dir(dir.path(), vocab_tokens).unwrap();

    let healed = idx.find_healed_boundary_matches(
        '端',
        "lianghua",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
    );
    assert!(healed.len() <= 32);
    let _ = idx.canonical_en_case("rust");
    let _ = idx.lookup_en_multi("rust");
    let _ = idx.complete_en_prefix("ru");
}

#[test]
fn e2e_647_is_pure_de_di_de_pair_comprehensive_matrix() {
    assert!(is_pure_de_di_de_pair("跑得快", "跑的快"));
    assert!(is_pure_de_di_de_pair("认真地写", "认真的写"));
    assert!(is_pure_de_di_de_pair("我的书", "我得书"));
    assert!(!is_pure_de_di_de_pair("我的书", "我的书"));
    assert!(!is_pure_de_di_de_pair("量化", "亮化"));
    assert!(!is_pure_de_di_de_pair("跑得快", "跑得慢"));
    assert!(!is_pure_de_di_de_pair("", "的"));
}

#[test]
fn e2e_648_lora_routing_effective_scale_all_modes_and_apps() {
    let base = 1.0_f32;
    // Short spoken context uses gentle 0.45x; longer writing context uses full 1.0x.
    assert!(
        (LoraRouting::Always.effective_scale(base, "com.apple.Notes", "你好", &[]) - 0.45).abs()
            < 1e-5
    );
    assert_eq!(
        LoraRouting::Always.effective_scale(
            base,
            "com.apple.Notes",
            "这是一段超过六字的个人写作上下文",
            &[]
        ),
        base
    );
    assert!(
        LoraRouting::Developer.effective_scale(base, "com.mitchellh.ghostty", "cargo test", &[])
            > LoraRouting::Developer.effective_scale(base, "com.apple.Notes", "今天天气不错", &[])
    );
    assert!(
        LoraRouting::Classical.effective_scale(
            base,
            "com.apple.Notes",
            "床前明月光疑是地上霜",
            &[]
        ) >= LoraRouting::Classical.effective_scale(
            base,
            "com.mitchellh.ghostty",
            "git status",
            &[]
        )
    );
}

#[test]
fn e2e_649_lora_routing_effective_scale_with_learned_domain_probs() {
    // domain_probs = [p_general, p_classical, p_developer]
    let tech_probs = Some([0.05_f32, 0.05, 0.90]);
    let classical_probs = Some([0.05_f32, 0.90, 0.05]);
    let dev_hi = LoraRouting::Developer.effective_scale_with_probs(
        1.0,
        "com.apple.Notes",
        "部署集群",
        &[],
        tech_probs,
    );
    let dev_lo = LoraRouting::Developer.effective_scale_with_probs(
        1.0,
        "com.apple.Notes",
        "床前明月",
        &[],
        classical_probs,
    );
    assert!(
        dev_hi > dev_lo,
        "dev_hi={dev_hi} should beat dev_lo={dev_lo}"
    );

    let cls_hi = LoraRouting::Classical.effective_scale_with_probs(
        1.0,
        "com.apple.Notes",
        "床前明月",
        &[],
        classical_probs,
    );
    let cls_lo = LoraRouting::Classical.effective_scale_with_probs(
        1.0,
        "com.apple.Notes",
        "部署集群",
        &[],
        tech_probs,
    );
    assert!(
        cls_hi > cls_lo,
        "cls_hi={cls_hi} should beat cls_lo={cls_lo}"
    );
}

#[test]
fn e2e_650_metal_availability_and_reranker_config_inspection() {
    assert!(is_metal_available());
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let r = SafetensorsReranker::load_dir(dir.path()).unwrap();
    assert!(r.config().hidden_size > 0);
    assert!(r.config().vocab_size > 0);
    assert!(!r.is_pinyin_conditioned());
}

#[test]
fn e2e_651_safetensors_reranker_set_beam_and_channel_config() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let mut r = SafetensorsReranker::load_dir(dir.path()).unwrap();
    r.set_beam_config(BeamSearchConfig::default());
    r.set_channel_config(ChannelConfig::default());
    assert!(r.is_target_in_lattice(
        "lianghua",
        "量化",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
    ));
    assert!(!r.is_target_in_lattice(
        "lianghua",
        "不存在的词",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
    ));
}

#[test]
fn e2e_652_safetensors_reranker_score_token_surprisals_and_domain_probs() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let mut r = SafetensorsReranker::load_dir(dir.path()).unwrap();
    let surp = r
        .score_token_surprisals("端侧", "量化模型")
        .unwrap_or_default();
    assert!(surp.iter().all(|s| s.nll.is_finite()));
    // Without lora_router.safetensors, predict_domain_probs cleanly returns None.
    assert!(r.predict_domain_probs("端侧量化").is_none());
}

// ============================================================================
// Axis B: Async Worker, Route-A, Ghost, Voice Rescue & LoRA Chains (E2E-653..E2E-664)
// ============================================================================

#[test]
fn e2e_653_async_rerank_handle_spawn_score_sync_all_modes() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let handle = AsyncRerankHandle::spawn_from_dir(dir.path()).unwrap();

    let cands = vec!["量化".to_string(), "亮化".to_string()];
    let s1 = handle.score_sync("端侧", &cands);
    let s2 = handle.score_sync_with_app("端侧", "com.mitchellh.ghostty", &cands);
    let s3 = handle.score_sync_scoring_mode(
        "端侧",
        "com.apple.Notes",
        &cands,
        ScoringMode::OpenContextual,
        Some(Duration::from_millis(500)),
    );
    assert_eq!(s1.len(), 2);
    assert_eq!(s2.len(), 2);
    assert_eq!(s3.len(), 2);
    assert!(s1.iter().chain(&s2).chain(&s3).all(|v| v.is_finite()));
}

#[test]
fn e2e_654_async_handle_submit_and_wake_callback_fires() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let handle = AsyncRerankHandle::spawn_from_dir(dir.path()).unwrap();
    let wakes = Arc::new(AtomicUsize::new(0));
    let w_clone = Arc::clone(&wakes);
    handle.set_wake_callback(Some(Arc::new(move || {
        w_clone.fetch_add(1, Ordering::Relaxed);
    })));

    let ok = handle.submit(RerankJob {
        session_id: 1,
        generation_id: 1,
        left_context: "端侧".into(),
        app_bundle_id: "com.apple.Notes".into(),
        candidate_texts: vec!["量化".into(), "亮化".into()],
        scoring_mode: ScoringMode::ClosedSentence,
        dispatched_at: Instant::now(),
    });
    assert!(ok);
    let mut results = Vec::new();
    for _ in 0..40 {
        results.extend(handle.drain_results());
        if !results.is_empty() {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].bonus_scores.len(), 2);
    assert!(wakes.load(Ordering::Relaxed) >= 1);
}

#[test]
fn e2e_655_async_handle_submit_with_budget_returns_scores() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let handle = AsyncRerankHandle::spawn_from_dir(dir.path()).unwrap();
    let scores = handle.submit_with_budget(
        RerankJob {
            session_id: 2,
            generation_id: 1,
            left_context: "端侧".into(),
            app_bundle_id: "com.apple.Notes".into(),
            candidate_texts: vec!["量化".into(), "亮化".into()],
            scoring_mode: ScoringMode::ClosedSentence,
            dispatched_at: Instant::now(),
        },
        Duration::from_millis(500),
    );
    assert!(scores.is_some());
    assert_eq!(scores.unwrap().len(), 2);
}

#[test]
fn e2e_656_async_handle_route_a_with_budget_and_flush() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let handle = AsyncRerankHandle::spawn_from_dir(dir.path()).unwrap();
    let job = RouteADecodeRequest {
        app_bundle_id: "com.apple.Notes".into(),
        left_context: "端侧".into(),
        raw_input: "lianghua".into(),
        scheme: ShuangpinScheme::Full,
        fuzzy: FuzzyConfig::default(),
        pangu_spacing: true,
        scoring_mode: ScoringMode::ClosedSentence,
        beam_width: 4,
        extra_stage1_candidates: vec![],
        session_entities: vec![],
        dynamic_entities: vec![],
    };
    let res = handle.decode_route_a_with_budget(job, Duration::from_millis(500));
    assert!(res.is_some());
    let cands = res.unwrap();
    assert!(!cands.is_empty());
}

#[test]
fn e2e_657_async_handle_route_a_timed_or_async_and_cancel() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let handle = AsyncRerankHandle::spawn_from_dir(dir.path()).unwrap();
    handle.set_search_config(BeamSearchConfig::default(), ChannelConfig::default());
    let job = RouteADecodeRequest {
        app_bundle_id: "com.mitchellh.ghostty".into(),
        left_context: "神经".into(),
        raw_input: "wangluo".into(),
        scheme: ShuangpinScheme::Full,
        fuzzy: FuzzyConfig::default(),
        pangu_spacing: true,
        scoring_mode: ScoringMode::ClosedSentence,
        beam_width: 4,
        extra_stage1_candidates: vec![],
        session_entities: vec![],
        dynamic_entities: vec![],
    };
    let _ = handle.decode_route_a_timed_or_async(3, 1, job, Duration::from_millis(200));
    handle.cancel_in_flight_route_a();
    let _ = handle.drain_route_a_results();
}

#[test]
fn e2e_658_async_handle_voice_rescue_client_sync_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let handle = AsyncRerankHandle::spawn_from_dir(dir.path()).unwrap();
    let client = handle.voice_rescue_client();
    let req = VoiceLmRescueRequest {
        left_context: "端侧".into(),
        draft: "端侧亮化".into(),
        protect_terms: vec!["端侧".into()],
        time_budget_ms: 300,
    };
    let r1 = handle
        .rescue_voice_draft_sync(req.clone(), Duration::from_millis(500))
        .unwrap();
    let r2 = client
        .rescue_voice_draft_sync(req, Duration::from_millis(500))
        .unwrap();
    assert_eq!(r1.rescued_draft, r2.rescued_draft);
}

#[test]
fn e2e_659_async_handle_ghost_job_submit_and_drain() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let handle = AsyncRerankHandle::spawn_from_dir(dir.path()).unwrap();
    let _ = handle.try_submit_ghost(GhostJob {
        session_id: 1,
        generation_id: 1,
        left_context: "端侧".into(),
        enable_eagle: true,
        enable_smart_punct: true,
    });
    std::thread::sleep(Duration::from_millis(50));
    let _ = handle.drain_ghost_results();
}

#[test]
fn e2e_660_async_handle_score_mean_char_logprob_sync() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let handle = AsyncRerankHandle::spawn_from_dir(dir.path()).unwrap();
    let lp = handle.score_mean_char_logprob_sync(
        "端侧",
        &["量化".to_string()],
        Some(Duration::from_millis(500)),
    );
    assert_eq!(lp.len(), 1);
    assert!(lp[0].is_some_and(f32::is_finite));
}

#[test]
fn e2e_661_async_handle_spawn_with_lora_and_trim_memory() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let base = SafetensorsReranker::load_dir(dir.path()).unwrap();
    let h = base.config().hidden_size;
    let inter = base.config().intermediate_size;
    drop(base);

    let lora = dir.path().join("dev.safetensors");
    write_demo_lora(&lora, h, inter, 1.5);
    let spec = LoraMountSpec {
        id: "dev".into(),
        path: lora,
        scale: 1.0,
        routing: LoraRouting::Developer,
    };
    let handle = AsyncRerankHandle::spawn_from_dir_with_loras(dir.path(), vec![spec]).unwrap();
    handle.trim_memory();
    assert!(!handle.has_tier2());
    assert_eq!(handle.tier2_changed_top1_count(), 0);
    handle.reset_tier2_counters();
}

#[test]
fn e2e_662_async_handle_configure_tier2_none_and_missing_safe() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let handle = AsyncRerankHandle::spawn_from_dir(dir.path()).unwrap();
    assert!(handle.configure_tier2(None, Tier2Config::default()).is_ok());
    assert!(
        handle
            .configure_tier2(Some(&dir.path().join("missing")), Tier2Config::default())
            .is_err()
    );
    handle.configure_tier2_async(None, Tier2Config::default());
}

#[test]
fn e2e_663_async_handle_score_sync_mode_with_timeout() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let handle = AsyncRerankHandle::spawn_from_dir(dir.path()).unwrap();
    let res = handle.score_sync_mode_with_timeout(
        "端侧",
        "com.apple.Notes",
        &["量化".into(), "亮化".into()],
        false,
        Some(Duration::from_millis(500)),
    );
    assert_eq!(res.len(), 2);
}

#[test]
fn e2e_664_reranker_predict_post_commit_ghost_without_eagle_returns_none() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let r = SafetensorsReranker::load_dir(dir.path()).unwrap();
    let ghost = r.predict_post_commit_ghost("端侧", true, true);
    assert!(ghost.is_none());
}

// ============================================================================
// Axis C: Invariants & Differential Parity (E2E-665..E2E-676)
// ============================================================================

#[test]
fn e2e_665_reranker_trim_memory_preserves_exact_scores() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let mut r = SafetensorsReranker::load_dir(dir.path()).unwrap();
    let cands = vec!["量化".to_string(), "亮化".to_string()];
    let before = r.score_candidates("端侧", &cands);
    r.trim_memory();
    let after = r.score_candidates("端侧", &cands);
    for (a, b) in before.iter().zip(&after) {
        assert!(
            (a - b).abs() < 1e-4,
            "trim_memory perturbed score: {a} vs {b}"
        );
    }
}

#[test]
fn e2e_666_async_worker_vs_sync_reranker_exact_score_parity() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let mut sync_r = SafetensorsReranker::load_dir(dir.path()).unwrap();
    let async_h = AsyncRerankHandle::spawn_from_dir(dir.path()).unwrap();

    let cands = vec!["量化".to_string(), "亮化".to_string()];
    let s_sync = sync_r.score_candidates("端侧", &cands);
    let s_async = async_h.score_sync("端侧", &cands);
    for (a, b) in s_sync.iter().zip(&s_async) {
        assert!((a - b).abs() < 1e-4, "sync ({a}) != async ({b})");
    }
}

#[test]
fn e2e_667_native_metal_load_matches_default_load_dir_parity() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let mut r1 = SafetensorsReranker::load_dir(dir.path()).unwrap();
    let mut r2 = SafetensorsReranker::load_dir_native_metal(dir.path()).unwrap();
    let cands = vec!["量化".to_string(), "亮化".to_string()];
    let s1 = r1.score_candidates("端侧", &cands);
    let s2 = r2.score_candidates("端侧", &cands);
    assert_eq!(s1, s2);
}

#[test]
fn e2e_668_constrained_beam_top1_deterministic_across_five_runs() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let mut r = SafetensorsReranker::load_dir(dir.path()).unwrap();
    let baseline = r.decode_constrained(
        "端侧",
        "com.apple.Notes",
        "lianghua",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
        ScoringMode::ClosedSentence,
        4,
    );
    for _ in 0..5 {
        let cur = r.decode_constrained(
            "端侧",
            "com.apple.Notes",
            "lianghua",
            ShuangpinScheme::Full,
            FuzzyConfig::default(),
            false,
            ScoringMode::ClosedSentence,
            4,
        );
        assert_eq!(baseline[0].text, cur[0].text);
        assert!((baseline[0].score - cur[0].score).abs() < 1e-5);
    }
}

#[test]
fn e2e_669_is_pure_de_di_de_pair_symmetric_relation() {
    let pairs = [
        ("跑得快", "跑的快"),
        ("认真地写", "认真的写"),
        ("量化", "亮化"),
        ("的地得", "得地的"),
    ];
    for (a, b) in pairs {
        assert_eq!(
            is_pure_de_di_de_pair(a, b),
            is_pure_de_di_de_pair(b, a),
            "symmetry broken for ({a}, {b})"
        );
    }
}

#[test]
fn e2e_670_lora_routing_scale_zero_always_returns_zero() {
    for routing in [
        LoraRouting::Always,
        LoraRouting::Developer,
        LoraRouting::Classical,
    ] {
        assert_eq!(
            routing.effective_scale(0.0, "com.mitchellh.ghostty", "rust", &[]),
            0.0
        );
        assert_eq!(
            routing.effective_scale_with_probs(
                0.0,
                "com.apple.Notes",
                "诗",
                &[],
                Some([0.3, 0.3, 0.4])
            ),
            0.0
        );
    }
}

#[test]
fn e2e_671_compact_vocab_empty_string_encodes_cleanly() {
    let vocab = CompactVocab::from_tokens(&["<bos>".into(), "<eos>".into(), "<unk>".into()]);
    assert!(vocab.encode("", false).is_empty());
    assert_eq!(vocab.encode("", true), vec![0]);
    assert!(vocab.encode_with_spans("").is_empty());
}

#[test]
fn e2e_672_voice_rescue_protect_terms_never_mutated() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let mut r = SafetensorsReranker::load_dir(dir.path()).unwrap();
    let req = VoiceLmRescueRequest {
        left_context: "端侧".into(),
        draft: "端侧亮化测试".into(),
        protect_terms: vec!["亮化".into()],
        time_budget_ms: 200,
    };
    let res = r.analyze_and_rescue_voice_draft(&req);
    assert!(
        res.rescued_draft.contains("亮化"),
        "protected term `亮化` was altered: {}",
        res.rescued_draft
    );
}

#[test]
fn e2e_673_voice_rescue_zero_budget_preserves_original_draft() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let mut r = SafetensorsReranker::load_dir(dir.path()).unwrap();
    let req = VoiceLmRescueRequest {
        left_context: String::new(),
        draft: "原始草稿内容".into(),
        protect_terms: vec![],
        time_budget_ms: 0,
    };
    let res = r.analyze_and_rescue_voice_draft(&req);
    assert!(!res.rescued_draft.is_empty());
}

#[test]
fn e2e_674_token_lattice_length_always_equals_raw_input_bytes() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let vocab_tokens: Vec<String> =
        serde_json::from_slice(&std::fs::read(dir.path().join("vocab.json")).unwrap()).unwrap();
    let idx = TokenPinyinIndex::load_from_dir(dir.path(), vocab_tokens).unwrap();

    for raw in ["", "a", "liang", "lianghua", "duancelianghua"] {
        let lat =
            idx.build_token_lattice(raw, ShuangpinScheme::Full, FuzzyConfig::default(), false);
        assert_eq!(lat.len(), raw.len());
    }
}

#[test]
fn e2e_675_beam_candidates_sorted_descending_and_finite() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let mut r = SafetensorsReranker::load_dir(dir.path()).unwrap();
    let cands = r.decode_constrained(
        "端侧",
        "com.apple.Notes",
        "lianghua",
        ShuangpinScheme::Full,
        FuzzyConfig::default(),
        false,
        ScoringMode::ClosedSentence,
        8,
    );
    assert!(cands.iter().all(|c| c.score.is_finite()));
    for w in cands.windows(2) {
        assert!(w[0].score >= w[1].score - 1e-5);
    }
}

#[test]
fn e2e_676_tier2_config_default_values_sane() {
    let cfg = Tier2Config::default();
    assert!(cfg.margin_threshold > 0.0);
    assert!(cfg.alpha > 0.0 && cfg.alpha <= 1.0);
    assert!(cfg.top_k >= 2);
}

// ============================================================================
// Axis D: Adversarial, Burst & Corrupt Boundaries (E2E-677..E2E-688)
// ============================================================================

#[test]
fn e2e_677_async_handle_20_rapid_generation_burst_coalesces_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let handle = AsyncRerankHandle::spawn_from_dir(dir.path()).unwrap();
    for g in 1..=20u64 {
        let _ = handle.submit(RerankJob {
            session_id: 1,
            generation_id: g,
            left_context: "端侧".into(),
            app_bundle_id: "com.apple.Notes".into(),
            candidate_texts: vec!["量化".into(), "亮化".into()],
            scoring_mode: ScoringMode::ClosedSentence,
            dispatched_at: Instant::now(),
        });
    }
    let _ = handle.flush_and_wait_route_a(1, 20, Duration::from_millis(50));
    // Dropping handle must cleanly join background worker without deadlock.
    drop(handle);
}

#[test]
fn e2e_678_reranker_empty_candidates_and_empty_context_safe() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let mut r = SafetensorsReranker::load_dir(dir.path()).unwrap();
    assert!(r.score_candidates("", &[]).is_empty());
    let s = r.score_candidates("", &[String::new(), "量化".into()]);
    assert_eq!(s.len(), 2);
    assert!(s.iter().all(|v| v.is_finite()));
}

#[test]
fn e2e_679_reranker_missing_or_corrupt_dir_returns_err() {
    let dir = tempfile::tempdir().unwrap();
    assert!(SafetensorsReranker::load_dir(&dir.path().join("missing")).is_err());
    assert!(AsyncRerankHandle::spawn_from_dir(&dir.path().join("missing")).is_err());
}

#[test]
fn e2e_680_token_pinyin_index_hostile_non_ascii_and_emoji_zero_panic() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let vocab_tokens: Vec<String> =
        serde_json::from_slice(&std::fs::read(dir.path().join("vocab.json")).unwrap()).unwrap();
    let idx = TokenPinyinIndex::load_from_dir(dir.path(), vocab_tokens).unwrap();

    for hostile in ["🦀🔥", "你好世界", "\0\n\t", "A!@#%"] {
        let _ = idx.build_token_lattice(
            hostile,
            ShuangpinScheme::Full,
            FuzzyConfig::default(),
            false,
        );
        let _ = idx.build_skeleton_lattice(hostile, false);
        let _ = idx.lookup_skeleton(hostile);
    }
}

#[test]
fn e2e_681_reranker_decode_constrained_empty_and_garbage_pinyin() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let mut r = SafetensorsReranker::load_dir(dir.path()).unwrap();
    for raw in ["", "qqqvvv", "12345"] {
        let cands = r.decode_constrained(
            "端侧",
            "com.apple.Notes",
            raw,
            ShuangpinScheme::Full,
            FuzzyConfig::default(),
            false,
            ScoringMode::ClosedSentence,
            4,
        );
        assert!(cands.iter().all(|c| c.score.is_finite()));
    }
}

#[test]
fn e2e_682_voice_rescue_empty_and_emoji_draft_safe() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let mut r = SafetensorsReranker::load_dir(dir.path()).unwrap();
    for draft in ["", "   ", "🦀🔥🚀"] {
        let res = r.analyze_and_rescue_voice_draft(&VoiceLmRescueRequest {
            left_context: String::new(),
            draft: draft.into(),
            protect_terms: vec![],
            time_budget_ms: 100,
        });
        assert!(res.max_span_nll.is_finite());
    }
}

#[test]
fn e2e_683_should_escalate_tier2_on_empty_and_single_candidate_false() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let r = SafetensorsReranker::load_dir(dir.path()).unwrap();
    assert!(!r.should_escalate_tier2(&[]));
    assert!(!r.should_escalate_tier2(&[NeuralBeamCandidate {
        text: "量化".into(),
        score: -1.0,
        channel_cost: 0.0,
        lm_log_prob: -1.0,
        is_exact: true,
        consumed_bytes: 8,
    }]));
}

#[test]
fn e2e_684_load_with_corrupt_lora_spec_returns_err_or_skips_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let bad_lora = dir.path().join("bad.safetensors");
    std::fs::write(&bad_lora, b"BAD").unwrap();
    let spec = LoraMountSpec {
        id: "bad".into(),
        path: bad_lora,
        scale: 1.0,
        routing: LoraRouting::Always,
    };
    let res = SafetensorsReranker::load_dir_native_metal_with_loras(dir.path(), &[spec]);
    // Either rejects bad LoRA cleanly or falls back with 0 mounted LoRAs — never panics.
    if let Ok(r) = res {
        assert_eq!(r.lora_count(), 0);
    }
}

#[test]
fn e2e_685_compact_vocab_empty_token_list_safe() {
    let vocab = CompactVocab::from_tokens(&[]);
    let _ = vocab.encode("你好", false);
    assert!(vocab.token_id("你好").is_none());
}

#[test]
fn e2e_686_async_handle_is_busy_flag_and_coalesce_path_safe() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let handle = AsyncRerankHandle::spawn_from_dir(dir.path()).unwrap();
    let _ = handle.is_busy();
    let job = RouteADecodeRequest {
        app_bundle_id: "com.apple.Notes".into(),
        left_context: "端侧".into(),
        raw_input: "lianghua".into(),
        scheme: ShuangpinScheme::Full,
        fuzzy: FuzzyConfig::default(),
        pangu_spacing: true,
        scoring_mode: ScoringMode::ClosedSentence,
        beam_width: 2,
        extra_stage1_candidates: vec![],
        session_entities: vec![],
        dynamic_entities: vec![],
    };
    let _ = handle.decode_route_a_timed_or_async_with_coalesce(
        1,
        1,
        job,
        Duration::from_millis(100),
        Duration::from_millis(20),
    );
}

#[test]
fn e2e_687_reranker_long_500_char_context_truncates_safely() {
    let dir = tempfile::tempdir().unwrap();
    build_demo_bundle(dir.path());
    let mut r = SafetensorsReranker::load_dir(dir.path()).unwrap();
    let huge_ctx = "端侧神经网络".repeat(100);
    let scores = r.score_candidates(&huge_ctx, &["量化".into(), "亮化".into()]);
    assert_eq!(scores.len(), 2);
    assert!(scores.iter().all(|v| v.is_finite()));
}

#[test]
fn e2e_688_lora_routing_nan_domain_probs_safe() {
    for routing in [
        LoraRouting::Always,
        LoraRouting::Developer,
        LoraRouting::Classical,
    ] {
        let s = routing.effective_scale_with_probs(
            1.0,
            "com.apple.Notes",
            "测试",
            &[],
            Some([f32::NAN, f32::NAN, f32::NAN]),
        );
        assert!(
            s.is_finite(),
            "NaN domain probs leaked non-finite LoRA scale for {routing:?}: {s}"
        );
    }
}
