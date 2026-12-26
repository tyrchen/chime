//! Batch 3B D07 orthogonal E2E matrix suite: pairwise `ChimeConfig` / `VoiceConfig` /
//! `FuzzyConfig` / `TuningConfig` / `.imepack` v2 / `assets` / `sanitize` interactions, full
//! persistence/upgrade/sync lifecycles, algebraic & differential oracles, and fault-injection +
//! 6-thread concurrency torture (`clade:VP-55`, `E2E-1409`..`E2E-1472`, 64 tests).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::field_reassign_with_default,
    clippy::too_many_lines,
    clippy::float_cmp,
    clippy::assert_is_empty
)]

use std::{
    path::{Path, PathBuf},
    process::Command,
    sync::Arc,
    thread,
};

use chime_core::{
    CandidateLayout, CandidateMaterial, CandidateTheme, ChimeConfig, ChimeEngine, EnglishToggleKey,
    FusionWeightsConfig, ImePackManifest, PackBuildOptions, ShiftCommitMode, TuningConfig,
    VoiceConfig, build_colab_training_jsonl, build_imepack_dir, build_imepack_v2,
    config::MenuBarEnglishIcon,
    discover_installed_packs,
    evolution::NightlyEvolutionOptions,
    install_imepack_dir,
    personalize::{LoraRouting, TrainingRecord},
    sanitize::sanitize_corpus_text,
};
use chime_lexicon::{
    CompiledDictBuilder, Lexicon, TypingSample, UserStore, UserSyncAppAffinity, UserSyncBigram,
    UserSyncHabit, UserSyncNegativeFeedback, UserSyncSnapshot,
};
use chime_phonetics::{FuzzyConfig, ShuangpinScheme};

const NOW: u64 = 1_760_000_000;
const APP_IDE: &str = "com.microsoft.VSCode";
const APP_TERM: &str = "com.mitchellh.ghostty";
const APP_NOTES: &str = "com.apple.Notes";

fn build_pack_with_opts(
    dir: &Path,
    id: &str,
    version: &str,
    routing: LoraRouting,
    lora_scale: f32,
    private_pack: bool,
    tsv_body: &str,
) -> PathBuf {
    let pack_dir = dir.join(format!("{id}.imepack"));
    let tsv = dir.join(format!("{id}_{version}.tsv"));
    std::fs::write(&tsv, tsv_body).unwrap();
    build_imepack_v2(
        &PackBuildOptions {
            id,
            name: id,
            description: "matrix e2e cartridge",
            version,
            routing,
            lora_scale,
            lexicon_tsv: Some(&tsv),
            continuations_tsv: None,
            ngrams_tsv: None,
            lora_safetensors: None,
            neural_dir: None,
            private_pack,
        },
        &pack_dir,
    )
    .unwrap();
    pack_dir
}

fn create_zip_of_dir(src_dir: &Path, zip_path: &Path) {
    let ditto = Path::new("/usr/bin/ditto");
    let status = if ditto.exists() {
        Command::new(ditto)
            .args(["-c", "-k", "--keepParent"])
            .arg(src_dir)
            .arg(zip_path)
            .status()
            .unwrap()
    } else {
        let parent = src_dir.parent().unwrap();
        let name = src_dir.file_name().unwrap();
        Command::new("zip")
            .current_dir(parent)
            .args(["-q", "-r"])
            .arg(zip_path)
            .arg(name)
            .status()
            .unwrap()
    };
    assert!(
        status.success(),
        "zip creation failed for {}",
        zip_path.display()
    );
}

fn canonical_snapshot(mut s: UserSyncSnapshot) -> UserSyncSnapshot {
    s.exported_at_secs = 0;
    s
}

fn rich_store(tag: &str, base_ts: u64) -> UserStore {
    let mut store = UserStore::new();
    store.record_commit(
        &format!("rd{tag}a"),
        &format!("词甲{tag}"),
        APP_NOTES,
        base_ts,
    );
    store.record_commit(
        &format!("rd{tag}b"),
        &format!("词乙{tag}"),
        APP_TERM,
        base_ts + 10,
    );
    store.record_bigram(&format!("词甲{tag}"), &format!("词乙{tag}"), base_ts + 20);
    store.record_negative_feedback(
        &format!("rd{tag}a"),
        &format!("错词{tag}"),
        &format!("词甲{tag}"),
    );
    store
}

// ============================================================================
// Axis E: Combinatorial / Pairwise Feature-Flag & Mode Interaction Matrix
// (`E2E-1409`..`E2E-1424`, 16 tests)
// ============================================================================

#[test]
fn e2e_1409_pairwise_scheme_layout_theme_material_full_matrix() {
    let schemes = [
        ShuangpinScheme::Full,
        ShuangpinScheme::Xiaohe,
        ShuangpinScheme::Ziranma,
        ShuangpinScheme::Microsoft,
    ];
    let layouts = [CandidateLayout::Horizontal, CandidateLayout::Vertical];
    let themes = [
        CandidateTheme::System,
        CandidateTheme::AppleNative,
        CandidateTheme::MistBlue,
        CandidateTheme::Celadon,
        CandidateTheme::RicePaper,
        CandidateTheme::SakuraMist,
        CandidateTheme::InkSlate,
    ];
    let materials = [CandidateMaterial::Vibrancy, CandidateMaterial::Glass];

    for (idx, &theme) in themes.iter().enumerate() {
        let mut cfg = ChimeConfig::default();
        cfg.scheme = schemes[idx % schemes.len()];
        cfg.candidate_layout = layouts[idx % layouts.len()];
        cfg.candidate_theme = theme;
        cfg.candidate_material = materials[idx % materials.len()];
        cfg.candidate_panel_radius = (idx as f64) * 3.5;
        cfg.candidate_padding_v = (idx as f64) * 2.0;
        cfg.candidate_padding_h = (idx as f64) * 3.0;

        let norm = cfg.normalized();
        let toml_rt = ChimeConfig::from_toml_str(&toml::to_string(&norm).unwrap()).unwrap();
        let json_rt: ChimeConfig =
            serde_json::from_str(&serde_json::to_string(&norm).unwrap()).unwrap();
        assert_eq!(toml_rt, norm);
        assert_eq!(json_rt, norm);
    }
}

#[test]
fn e2e_1410_pairwise_english_toggle_shift_commit_reset_on_activate() {
    let toggles = [
        EnglishToggleKey::BothShift,
        EnglishToggleKey::LeftShift,
        EnglishToggleKey::RightShift,
        EnglishToggleKey::CapsLock,
        EnglishToggleKey::BothControl,
        EnglishToggleKey::LeftControl,
        EnglishToggleKey::RightControl,
        EnglishToggleKey::None,
    ];
    let shift_modes = [
        ShiftCommitMode::CommitAndToggle,
        ShiftCommitMode::CommitKeepChinese,
    ];
    for (i, &toggle) in toggles.iter().enumerate() {
        for &shift_mode in &shift_modes {
            let mut cfg = ChimeConfig::default();
            cfg.english_toggle_key = toggle;
            cfg.shift_commit_mode = shift_mode;
            cfg.reset_to_chinese_on_activate = i % 2 == 0;
            cfg.uppercase_triggers_english = i % 3 != 0;
            cfg.english_auto_correct = i % 2 == 1;

            let parsed = ChimeConfig::from_toml_str(&toml::to_string(&cfg).unwrap()).unwrap();
            assert_eq!(parsed.english_toggle_key, toggle);
            assert_eq!(parsed.shift_commit_mode, shift_mode);
            assert_eq!(parsed.reset_to_chinese_on_activate, i % 2 == 0);
            assert_eq!(parsed.uppercase_triggers_english, i % 3 != 0);
            assert_eq!(parsed.english_auto_correct, i % 2 == 1);
        }
    }
}

#[test]
fn e2e_1411_pairwise_paging_and_quick_select_flags_matrix() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = ChimeEngine::with_data_dir(&dir.path().join("app"), None).unwrap();
    for mask in 0u8..16 {
        let mut cfg = ChimeConfig::default();
        cfg.minus_equal_paging = (mask & 1) != 0;
        cfg.bracket_paging = (mask & 2) != 0;
        cfg.comma_period_paging = (mask & 4) != 0;
        cfg.semicolon_apostrophe_select = (mask & 8) != 0;
        cfg.page_size = 3 + usize::from(mask % 7);

        eng.update_config(cfg.clone()).unwrap();
        assert_eq!(eng.config().minus_equal_paging, cfg.minus_equal_paging);
        assert_eq!(eng.config().bracket_paging, cfg.bracket_paging);
        assert_eq!(eng.config().comma_period_paging, cfg.comma_period_paging);
        assert_eq!(
            eng.config().semicolon_apostrophe_select,
            cfg.semicolon_apostrophe_select
        );
        assert_eq!(eng.config().page_size, cfg.page_size);
    }
}

#[test]
fn e2e_1412_voice_config_hotkey_trigger_style_idle_matrix() {
    let hotkeys = [
        "right_option",
        "left_option",
        "any_option",
        "right_command",
        "right_control",
        "fn",
    ];
    let trigger_aliases = [
        ("hold", "hold"),
        ("HYBRID", "hybrid"),
        ("tap_or_hold", "hybrid"),
        ("typeless", "hybrid"),
        ("toggle", "toggle"),
        ("tap", "toggle"),
    ];
    let style_aliases = [
        ("raw", "raw"),
        ("light_clean", "light_clean"),
        ("written", "written_polish"),
        ("polish", "written_polish"),
        ("written_polish", "written_polish"),
        ("unexpected", "light_clean"),
    ];

    for i in 0..hotkeys.len() {
        let (raw_trig, exp_trig) = trigger_aliases[i];
        let (raw_style, exp_style) = style_aliases[i];
        let mut cfg = ChimeConfig::default();
        cfg.voice = VoiceConfig {
            enabled: i % 2 == 0,
            hotkey: hotkeys[i].to_string(),
            trigger_mode: raw_trig.to_string(),
            live_preview: i % 2 == 1,
            context_biasing: i % 3 == 0,
            max_record_secs: if i == 0 { 5 } else { 100 * (i as u64 + 1) },
            output_style: raw_style.to_string(),
            custom_fillers: format!("  嗯{i}, 那个  "),
            debug_mode: i % 2 == 0,
            allow_clipboard_fallback: i % 3 == 1,
            auto_unload_idle: i % 2 == 1,
            idle_unload_minutes: if i == 1 { 0 } else { (i as u64) * 30 },
        };
        let parsed = ChimeConfig::from_toml_str(&toml::to_string(&cfg).unwrap()).unwrap();
        assert_eq!(parsed.voice.hotkey, hotkeys[i]);
        assert_eq!(parsed.voice.trigger_mode, exp_trig);
        assert_eq!(parsed.voice.output_style, exp_style);
        assert_eq!(parsed.voice.custom_fillers, format!("嗯{i}, 那个"));
        assert!((10..=1800).contains(&parsed.voice.max_record_secs));
        if parsed.voice.auto_unload_idle {
            assert_eq!(
                parsed.voice.effective_idle_timeout_secs(),
                parsed.voice.idle_unload_minutes * 60
            );
        } else {
            assert_eq!(parsed.voice.effective_idle_timeout_secs(), 0);
        }
    }
}

#[test]
fn e2e_1413_menu_bar_badge_icon_variants_and_custom_text_combinations() {
    let icons = [
        MenuBarEnglishIcon::EnText,
        MenuBarEnglishIcon::BoxedYing,
        MenuBarEnglishIcon::BoxedA,
        MenuBarEnglishIcon::Custom,
    ];
    let labels = [
        ("英", "英"),
        ("  AB  ", "AB"),
        ("中文输入", "中文"),
        ("", ""),
    ];
    for (i, &icon) in icons.iter().enumerate() {
        let (raw, expected) = labels[i];
        let mut cfg = ChimeConfig::default();
        cfg.show_menu_bar_en_badge = i % 2 == 0;
        cfg.show_status_toast = i % 2 == 1;
        cfg.menu_bar_en_icon = icon;
        cfg.menu_bar_en_custom_text = raw.to_string();

        let norm = cfg.normalized();
        assert_eq!(norm.menu_bar_en_icon, icon);
        assert_eq!(norm.menu_bar_en_custom_text, expected);
        let parsed = ChimeConfig::from_toml_str(&toml::to_string(&cfg).unwrap()).unwrap();
        assert_eq!(parsed, norm);
    }
}

#[test]
fn e2e_1414_fuzzy_config_all_12_flags_pairwise_toml_json_roundtrip() {
    let penalties = [0.0_f32, 0.52, 2.5, 5.0, -3.0, 99.0];
    for (i, &pen) in penalties.iter().enumerate() {
        let mut cfg = ChimeConfig::default();
        cfg.fuzzy = FuzzyConfig {
            z_zh: i % 2 == 0,
            c_ch: i % 2 == 1,
            s_sh: i % 3 == 0,
            n_l: i % 3 == 1,
            f_h: i % 3 == 2,
            r_l: i >= 3,
            an_ang: i < 3,
            en_eng: i % 2 == 0,
            in_ing: i % 2 == 1,
            ian_iang: i == 2 || i == 5,
            uan_uang: i == 1 || i == 4,
            ue_ve: i != 0,
            fuzzy_penalty: pen,
        };
        let norm = cfg.normalized();
        assert!(norm.fuzzy.fuzzy_penalty.is_finite());
        assert!((0.0..=5.0).contains(&norm.fuzzy.fuzzy_penalty));
        let parsed = ChimeConfig::from_toml_str(&toml::to_string(&cfg).unwrap()).unwrap();
        assert_eq!(parsed.fuzzy, norm.fuzzy);
    }
}

#[test]
fn e2e_1415_tier2_and_ghost_feature_flags_interaction_matrix() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = ChimeEngine::with_data_dir(&dir.path().join("app"), None).unwrap();

    for (idx, (enabled, margin, alpha, ghost, punct, norm_var)) in [
        (false, 0.1_f32, -0.5_f32, true, true, true),
        (true, 2.2, 0.45, false, true, false),
        (true, 15.0, 2.5, true, false, true),
        (false, 5.0, 1.0, false, false, false),
    ]
    .into_iter()
    .enumerate()
    {
        let mut cfg = ChimeConfig::default();
        cfg.tier2_enabled = enabled;
        cfg.tier2_model_dir = format!("/tmp/chime_nonexistent_tier2_{idx}");
        cfg.tier2_margin_threshold = margin;
        cfg.tier2_alpha = alpha;
        cfg.neural_ghost_tab = ghost;
        cfg.smart_punct_ghost = punct;
        cfg.normalize_variants = norm_var;

        eng.update_config(cfg).unwrap();
        assert_eq!(eng.config().tier2_enabled, enabled);
        assert!((0.5..=10.0).contains(&eng.config().tier2_margin_threshold));
        assert!((0.0..=1.0).contains(&eng.config().tier2_alpha));
        assert_eq!(eng.config().neural_ghost_tab, ghost);
        assert_eq!(eng.config().smart_punct_ghost, punct);
        assert_eq!(eng.config().normalize_variants, norm_var);
    }
}

#[test]
fn e2e_1416_emoji_kaomoji_ide_and_shortcut_flags_matrix() {
    for mask in 0u8..8 {
        let mut cfg = ChimeConfig::default();
        cfg.date_time_shortcuts = (mask & 1) != 0;
        cfg.single_letter_shortcuts = (mask & 2) != 0;
        cfg.emoji_suggestions = (mask & 4) != 0;
        cfg.kaomoji_suggestions = (mask & 1) == 0;
        cfg.suppress_emoji_in_ide = (mask & 2) == 0;
        cfg.pangu_spacing = (mask & 4) == 0;
        cfg.chinese_punctuation = mask % 2 == 0;
        cfg.record_training_samples = mask % 3 == 0;
        cfg.auto_check_updates = mask % 2 == 1;

        let rt = ChimeConfig::from_toml_str(&toml::to_string(&cfg).unwrap()).unwrap();
        assert_eq!(rt, cfg.normalized());
    }
}

#[test]
fn e2e_1417_imepack_v2_routing_modes_and_private_flag_priority_order() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");

    let specs = [
        ("z-private-always", LoraRouting::Always, 0.9, true),
        ("b-public-dev", LoraRouting::Developer, 0.8, false),
        ("a-public-classics", LoraRouting::Classical, 0.7, false),
        ("a-private-dev", LoraRouting::Developer, 1.1, true),
    ];
    for (id, routing, scale, priv_flag) in specs {
        let src = build_pack_with_opts(
            dir.path(),
            id,
            "1.0.0",
            routing,
            scale,
            priv_flag,
            "词条甲\tci tiao jia\t400\n",
        );
        install_imepack_dir(&src, &app_dir).unwrap();
    }

    let discovered = discover_installed_packs(&app_dir);
    let ordered_ids: Vec<String> = discovered
        .iter()
        .map(|p| p.manifest.effective_id())
        .collect();
    // Public packs sorted alphabetically come BEFORE private packs sorted alphabetically.
    assert_eq!(
        ordered_ids,
        vec![
            "a-public-classics",
            "b-public-dev",
            "a-private-dev",
            "z-private-always",
        ]
    );
    assert_eq!(discovered[0].manifest.routing, LoraRouting::Classical);
    assert_eq!(discovered[1].manifest.routing, LoraRouting::Developer);
    assert_eq!(discovered[3].manifest.routing, LoraRouting::Always);
    assert!((discovered[3].manifest.lora_scale - 0.9).abs() < 1e-5);
}

#[test]
fn e2e_1418_imepack_v2_en_terms_tech_flag_ngrams_continuations_combo() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("mixed.tsv");
    let ng = dir.path().join("ng.tsv");
    let cont = dir.path().join("cont.tsv");
    std::fs::write(
        &tsv,
        "# comment line\n\nEN\tKubernetes\t-1.5\t1\nRustacean\tEN\t-2.0\n量子纠缠\tliang zi jiu \
         chan\t-1.8\t1\n星河漫游\txing he man you\t-2.2\n",
    )
    .unwrap();
    std::fs::write(&ng, "2\t量子\t纠缠\t2.5\n").unwrap();
    std::fs::write(&cont, "量子纠缠\t贝尔不等式\n").unwrap();

    let pack_src = dir.path().join("tech-combo.imepack");
    let manifest = build_imepack_v2(
        &PackBuildOptions {
            id: "tech-combo",
            name: "Tech Combo",
            description: "EN + CJK + ngrams + continuations",
            version: "3.1.0",
            routing: LoraRouting::Developer,
            lora_scale: 0.65,
            lexicon_tsv: Some(&tsv),
            continuations_tsv: Some(&cont),
            ngrams_tsv: Some(&ng),
            lora_safetensors: None,
            neural_dir: None,
            private_pack: false,
        },
        &pack_src,
    )
    .unwrap();
    assert!(manifest.has_dictionary);
    assert!(!manifest.has_lora);

    let app_dir = dir.path().join("app");
    let before = ChimeEngine::with_data_dir(&app_dir, None)
        .unwrap()
        .status()
        .word_entries;
    install_imepack_dir(&pack_src, &app_dir).unwrap();
    let after = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    assert_eq!(after.status().installed_packs, 1);
    assert!(after.status().word_entries > before);
}

#[test]
fn e2e_1419_imepack_v2_lora_and_legacy_neural_dir_bundle_matrix() {
    let dir = tempfile::tempdir().unwrap();
    let lora_src = dir.path().join("dummy_lora.safetensors");
    std::fs::write(&lora_src, b"FAKE_LORA_BYTES").unwrap();

    let neural_src = dir.path().join("src_neural");
    std::fs::create_dir_all(&neural_src).unwrap();
    std::fs::write(neural_src.join("config.json"), b"{}").unwrap();
    std::fs::write(neural_src.join("vocab.json"), b"{}").unwrap();
    std::fs::write(neural_src.join("model.safetensors"), b"FAKE_MODEL").unwrap();

    let pack_src = dir.path().join("bundled.imepack");
    let manifest = build_imepack_v2(
        &PackBuildOptions {
            id: "bundled-pack",
            name: "Bundled Pack",
            description: "Has LoRA + legacy neural",
            version: "2.1.0",
            routing: LoraRouting::Always,
            lora_scale: 0.5,
            lexicon_tsv: None,
            continuations_tsv: None,
            ngrams_tsv: None,
            lora_safetensors: Some(&lora_src),
            neural_dir: Some(&neural_src),
            private_pack: true,
        },
        &pack_src,
    )
    .unwrap();
    assert!(manifest.has_lora);
    assert!(manifest.has_safetensors);
    assert!(!manifest.has_dictionary);

    let app_dir = dir.path().join("app");
    install_imepack_dir(&pack_src, &app_dir).unwrap();
    let packs = discover_installed_packs(&app_dir);
    assert_eq!(packs.len(), 1);
    assert!(packs[0].lora_path.as_ref().is_some_and(|p| p.is_file()));
    assert!(packs[0].dict_path.is_none());
    assert!(app_dir.join("neural/model.safetensors").is_file());
    assert!(app_dir.join("neural/config.json").is_file());
    assert!(app_dir.join("neural/vocab.json").is_file());
}

#[test]
fn e2e_1420_user_dict_layer_tagging_and_multiple_imedict_mount_order() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let dicts_dir = app_dir.join("dicts");
    std::fs::create_dir_all(&dicts_dir).unwrap();

    for (name, surface, py) in [
        ("01_first.imedict", "天琴座星", "tian qin zuo xing"),
        ("02_second.imedict", "仙女座系", "xian nv zuo xi"),
    ] {
        let mut lex = Lexicon::new();
        lex.insert_pinyin_word(surface, py, -1.2, false);
        CompiledDictBuilder::from_lexicon(&lex)
            .write_to_file(&dicts_dir.join(name))
            .unwrap();
    }

    let baseline = ChimeEngine::with_data_dir(&dir.path().join("empty_app"), None).unwrap();
    let mounted = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    assert!(mounted.status().word_entries >= baseline.status().word_entries + 2);
    assert!(mounted.status().pinyin_keys >= baseline.status().pinyin_keys);
}

#[test]
fn e2e_1421_build_colab_training_jsonl_mixes_corpus_and_typing_samples() {
    let raw_corpus = "\
今天在终端里编译测试通过，速度非常快。
SECRET_KEY=sk-proj-abc12345678901234567890
邮箱 user@secret.example.com 不该出现。
";
    let samples = vec![
        TypingSample {
            left_context: "打开".to_string(),
            raw_keys: "chime".to_string(),
            committed_surface: "Chime".to_string(),
            app_bundle_id: APP_IDE.to_string(),
        },
        // Secret sample must be excluded
        TypingSample {
            left_context: "token".to_string(),
            raw_keys: "ghp".to_string(),
            committed_surface: "ghp_1234567890abcdefghijklmnop".to_string(),
            app_bundle_id: APP_TERM.to_string(),
        },
        // Empty raw_keys sample must be excluded
        TypingSample {
            left_context: "空".to_string(),
            raw_keys: String::new(),
            committed_surface: "跳过".to_string(),
            app_bundle_id: APP_NOTES.to_string(),
        },
    ];

    let (jsonl, report, count) = build_colab_training_jsonl(raw_corpus, &samples);
    assert!(report.redacted_items >= 2);
    assert!(count >= 2);
    assert!(!jsonl.contains("sk-proj-"));
    assert!(!jsonl.contains("ghp_1234"));
    assert!(!jsonl.contains("user@secret.example.com"));

    let parsed: Vec<TrainingRecord> = jsonl
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(parsed.len(), count);
    assert!(parsed.iter().any(|r| r.target == "Chime"));
    assert!(!parsed.iter().any(|r| r.target == "跳过"));
}

#[test]
fn e2e_1422_sanitize_corpus_secret_markers_all_15_classes() {
    let secret_lines = [
        "-----BEGIN RSA PRIVATE KEY-----",
        "MY PRIVATE KEY DATA",
        "token sk-abcdef1234567890",
        "token ghp_abcdef1234567890",
        "token gho_abcdef1234567890",
        "token github_pat_1234567890",
        "aws AKIAIOSFODNN7EXAMPLE",
        "aws ASIAIOSFODNN7EXAMPLE",
        "slack xoxb-123456-789012",
        "slack xoxp-123456-789012",
        "jwt eyJhbGciOiJIUzI1NiJ9.payload.sig",
        "db password=hunter2",
        "db passwd=hunter2",
        "cfg secret=topsecret",
        "cfg api_key=12345",
        "high_entropy AbCdEfGhIjKlMnOpQrStUvWxYz012345",
    ];
    let mut text = String::from("干净开篇句。\n");
    for line in secret_lines {
        text.push_str(line);
        text.push('\n');
    }
    text.push_str("干净结尾句。\n");

    let (clean, report) = sanitize_corpus_text(&text);
    assert_eq!(report.total_lines, secret_lines.len() + 2);
    assert_eq!(report.redacted_items, secret_lines.len());
    let joined = clean.join("\n");
    assert!(joined.contains("干净开篇句。"));
    assert!(joined.contains("干净结尾句。"));
    assert!(!joined.contains("AbCdEfGhIjKlMnOpQrStUvWxYz012345"));
    assert!(!joined.contains("hunter2"));
}

#[test]
fn e2e_1423_tuning_config_all_subsections_partial_and_full_toml_matrix() {
    let custom_toml = r"
[merge]
habit_min_clamp = -0.8
habit_max_clamp = 1.2
habit_scale = 1.15
bigram_scale = 0.9
short_no_ctx_lex_alpha = 0.12

[timing]
route_a_freeze_floor_ms = 220
commit_flush_max_age_ms = 60
commit_flush_timeout_ms = 110
oov_rerank_budget_ms = 20
sentence_rerank_budget_ms = 30
exempt_uninteracted_freeze = false
flush_whenever_route_a_pending = false

[entity]
live_session_boost = 2.0
ascii_entity_boost = 1.8
cjk_entity_boost = 1.6
max_entity_bonus = 5.0

[fusion]
enabled = true
w_lm = 1.1
w_channel = 0.95
w_lex_prior = 0.1
w_lex_prior_no_ctx_short = 0.3
w_user_habit = 0.4
w_user_bigram = 0.2
w_entity = 0.15
w_exact_bonus = 0.05
w_cache_lm = 0.02
";
    let cfg = TuningConfig::from_toml_str(custom_toml).unwrap();
    let rt = TuningConfig::from_toml_str(&toml::to_string(&cfg).unwrap()).unwrap();
    assert_eq!(cfg, rt);

    // 2x2 interaction of (is_no_ctx_short, is_exact) on FusionWeightsConfig::score.
    let s00 = cfg.fusion.score(-2.0, -0.5, 1.0, false, 0.5, 0.2, false);
    let s10 = cfg.fusion.score(-2.0, -0.5, 1.0, true, 0.5, 0.2, false);
    let s01 = cfg.fusion.score(-2.0, -0.5, 1.0, false, 0.5, 0.2, true);
    let s11 = cfg.fusion.score(-2.0, -0.5, 1.0, true, 0.5, 0.2, true);
    assert!(((s10 - s00) - 0.3).abs() < 1e-5);
    assert!(((s01 - s00) - 0.05).abs() < 1e-5);
    assert!(((s11 - s00) - 0.35).abs() < 1e-5);
}

#[test]
fn e2e_1424_nightly_evolution_dry_run_vs_live_and_personal_confusions_matrix() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = ChimeEngine::with_data_dir(&dir.path().join("app"), None).unwrap();

    assert!(eng.upsert_personal_confusion("受精体", "瘦金体", 3, NOW));
    assert_eq!(eng.personal_confusions().len(), 1);
    assert!(eng.personal_confusions()[0].enabled);

    assert!(eng.set_personal_confusion_enabled("受精体", false));
    assert!(!eng.personal_confusions()[0].enabled);
    assert!(eng.set_personal_confusion_enabled("受精体", true));
    assert!(eng.personal_confusions()[0].enabled);

    let dry_opts = NightlyEvolutionOptions {
        force: true,
        dry_run: true,
        enable_lora: false,
        enable_resident_llm_review: false,
        now_secs: NOW + 100,
    };
    let dry_rep = eng.run_nightly_evolution(&dry_opts);
    assert!(!dry_rep.day_key.is_empty());
    assert_eq!(dry_rep.created_secs, NOW + 100);

    let live_opts = NightlyEvolutionOptions {
        dry_run: false,
        now_secs: NOW + 200,
        ..dry_opts
    };
    let live_rep = eng.run_nightly_evolution(&live_opts);
    assert!(!live_rep.day_key.is_empty());
    assert_eq!(live_rep.created_secs, NOW + 200);
    assert!(!eng.recent_evolution_reports(5).is_empty());

    assert!(eng.delete_personal_confusion("受精体"));
    assert!(eng.personal_confusions().is_empty());
}

// ============================================================================
// Axis F: Full Lifecycle Persistence, Reload, Upgrade & Closure
// (`E2E-1425`..`E2E-1440`, 16 tests)
// ============================================================================

#[test]
fn e2e_1425_config_save_edit_reload_unknown_keys_forward_compat_lifecycle() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("config.toml");

    let init = ChimeConfig::load_or_init(&path).unwrap();
    assert_eq!(init, ChimeConfig::default());

    let mut content = std::fs::read_to_string(&path).unwrap();
    content = content.replace("page_size = 5", "page_size = 8");
    content.push_str("\nfuture_v99_feature = true\n[future_section]\nalpha = 42\n");
    std::fs::write(&path, &content).unwrap();

    let reloaded = ChimeConfig::load_or_init(&path).unwrap();
    assert_eq!(reloaded.page_size, 8);
    reloaded.save(&path).unwrap();

    let clean_raw = std::fs::read_to_string(&path).unwrap();
    assert!(!clean_raw.contains("future_v99_feature"));
    assert_eq!(ChimeConfig::load_or_init(&path).unwrap(), reloaded);
}

#[test]
fn e2e_1426_engine_update_config_ram_and_disk_strict_parity_after_clamping() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();

    let mut wild = ChimeConfig::default();
    wild.page_size = 99;
    wild.candidate_font_size = 4;
    wild.candidate_panel_radius = f64::NAN;
    wild.candidate_padding_v = -8.0;
    wild.candidate_padding_h = 120.0;
    wild.tier2_margin_threshold = f32::INFINITY;
    wild.tier2_alpha = f32::NEG_INFINITY;
    wild.fuzzy.fuzzy_penalty = f32::NAN;
    wild.voice.trigger_mode = "TAP".to_string();
    wild.voice.output_style = "WRITTEN".to_string();
    wild.network_proxy = "  http://127.0.0.1:8080 \n".to_string();

    eng.update_config(wild).unwrap();
    let in_ram = eng.config().clone();
    let from_disk = ChimeConfig::load_or_init(&app_dir.join("config.toml")).unwrap();
    assert_eq!(
        in_ram, from_disk,
        "update_config RAM state must strictly match normalized disk config"
    );
    assert_eq!(in_ram.page_size, 9);
    assert_eq!(in_ram.candidate_font_size, 13);
    assert!(in_ram.candidate_panel_radius.is_finite());
    assert!(in_ram.fuzzy.fuzzy_penalty.is_finite());
    assert_eq!(in_ram.voice.trigger_mode, "toggle");
    assert_eq!(in_ram.voice.output_style, "written_polish");
    assert_eq!(in_ram.network_proxy, "http://127.0.0.1:8080");
}

#[test]
fn e2e_1427_imepack_build_install_upgrade_reload_remove_zero_residue() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let v1_dir = dir.path().join("v1");
    let v2_dir = dir.path().join("v2");
    std::fs::create_dir_all(&v1_dir).unwrap();
    std::fs::create_dir_all(&v2_dir).unwrap();

    let p1 = build_pack_with_opts(
        &v1_dir,
        "astro-pack",
        "1.0.0",
        LoraRouting::Always,
        0.5,
        false,
        "白矮星\tbai ai xing\t-1.5\n",
    );
    install_imepack_dir(&p1, &app_dir).unwrap();

    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    assert_eq!(eng.status().installed_packs, 1);
    assert_eq!(eng.status().pack_details[0].version, "1.0.0");

    // Upgrade in-place to v2.0.0
    let p2 = build_pack_with_opts(
        &v2_dir,
        "astro-pack",
        "2.0.0",
        LoraRouting::Developer,
        0.85,
        false,
        "中子星\tzhong zi xing\t-1.2\n脉冲星\tmai chong xing\t-1.3\n",
    );
    install_imepack_dir(&p2, &app_dir).unwrap();
    eng.reload_assets();
    assert_eq!(eng.status().installed_packs, 1);
    assert_eq!(eng.status().pack_details[0].version, "2.0.0");

    // Remove and verify zero residue
    assert!(eng.remove_installed_pack("astro-pack"));
    assert_eq!(eng.status().installed_packs, 0);
    assert!(eng.status().pack_details.is_empty());
    assert!(!app_dir.join("packs/astro-pack.imepack").exists());
    assert!(discover_installed_packs(&app_dir).is_empty());
}

#[test]
fn e2e_1428_imepack_zip_archive_install_and_hot_reload_lifecycle() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let pack_src = build_pack_with_opts(
        dir.path(),
        "zip-cartridge",
        "1.4.0",
        LoraRouting::Classical,
        0.7,
        false,
        "兰亭集序\tlan ting ji xu\t-1.0\n",
    );
    let zip_path = dir.path().join("zip-cartridge.imepack.zip");
    create_zip_of_dir(&pack_src, &zip_path);

    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    let imported = eng.import_external_asset(&zip_path).unwrap();
    assert_eq!(imported, 1);
    assert_eq!(eng.status().installed_packs, 1);
    assert_eq!(eng.status().pack_details[0].id, "zip-cartridge");
    assert_eq!(eng.status().pack_details[0].version, "1.4.0");
    assert!(
        app_dir
            .join("packs/zip-cartridge.imepack/pack.imedict")
            .is_file()
    );
}

#[test]
fn e2e_1429_imepack_legacy_build_imepack_dir_compat_lifecycle() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("personal.tsv");
    std::fs::write(&tsv, "落墨引擎\tluo mo yin qing\t-1.1\n").unwrap();
    let pack_out = dir.path().join("personal-legacy.imepack");

    let manifest = build_imepack_dir("Personal Legacy", Some(&tsv), None, &pack_out).unwrap();
    assert!(manifest.private_pack);
    assert_eq!(manifest.routing, LoraRouting::Always);
    assert!((manifest.lora_scale - 1.0).abs() < 1e-6);
    assert!(manifest.has_dictionary);

    let app_dir = dir.path().join("app");
    install_imepack_dir(&pack_out, &app_dir).unwrap();
    let found = discover_installed_packs(&app_dir);
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].manifest.effective_id(), "personal-legacy");
    assert!(found[0].dict_path.is_some());
}

#[test]
fn e2e_1430_chimesync_file_export_transfer_import_idempotent_two_engines() {
    let dir = tempfile::tempdir().unwrap();
    let dir_a = dir.path().join("eng_a");
    let dir_b = dir.path().join("eng_b");
    let sync_file = dir.path().join("transfer.chimesync");

    let seed = rich_store("one", NOW).export_sync_snapshot();
    {
        let mut eng_a = ChimeEngine::with_data_dir(&dir_a, None).unwrap();
        eng_a.import_user_sync_snapshot(seed).unwrap();
        let exported = eng_a.export_user_sync_snapshot();
        std::fs::write(&sync_file, serde_json::to_vec_pretty(&exported).unwrap()).unwrap();
    }

    let mut eng_b = ChimeEngine::with_data_dir(&dir_b, None).unwrap();
    let merged_first = eng_b.import_external_asset(&sync_file).unwrap();
    assert!(merged_first >= 4);
    let snap_after_first = canonical_snapshot(eng_b.export_user_sync_snapshot());

    // Idempotent re-imports must never double-count weights, bigrams, affinities, or neg-feedback.
    for _ in 0..3 {
        let _ = eng_b.import_external_asset(&sync_file).unwrap();
    }
    assert_eq!(
        canonical_snapshot(eng_b.export_user_sync_snapshot()),
        snap_after_first
    );

    drop(eng_b);
    let eng_b_restarted = ChimeEngine::with_data_dir(&dir_b, None).unwrap();
    assert_eq!(
        canonical_snapshot(eng_b_restarted.export_user_sync_snapshot()),
        snap_after_first
    );
}

#[test]
fn e2e_1431_chimesync_utf8_bom_and_utf16le_file_import_via_engine() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = ChimeEngine::with_data_dir(&dir.path().join("app"), None).unwrap();

    // 1. UTF-8 with BOM
    let mut s1 = UserStore::new();
    s1.record_commit("bomci", "编码词甲", APP_NOTES, NOW);
    let json1 = serde_json::to_string(&s1.export_sync_snapshot()).unwrap();
    let mut bom_bytes = vec![0xEF, 0xBB, 0xBF];
    bom_bytes.extend_from_slice(json1.as_bytes());
    let p_bom = dir.path().join("utf8_bom.chimesync");
    std::fs::write(&p_bom, bom_bytes).unwrap();
    assert!(eng.import_external_asset(&p_bom).unwrap() >= 1);

    // 2. UTF-16 LE with BOM
    let mut s2 = UserStore::new();
    s2.record_commit("u16ci", "编码词乙", APP_TERM, NOW + 10);
    let json2 = serde_json::to_string(&s2.export_sync_snapshot()).unwrap();
    let mut u16_bytes = vec![0xFF, 0xFE];
    for unit in json2.encode_utf16() {
        u16_bytes.extend_from_slice(&unit.to_le_bytes());
    }
    let p_u16 = dir.path().join("utf16le.chimesync");
    std::fs::write(&p_u16, u16_bytes).unwrap();
    assert!(eng.import_external_asset(&p_u16).unwrap() >= 1);

    assert_eq!(
        eng.user_store().lookup_custom_phrases("bomci")[0].0,
        "编码词甲"
    );
    assert_eq!(
        eng.user_store().lookup_custom_phrases("u16ci")[0].0,
        "编码词乙"
    );
}

#[test]
fn e2e_1432_chimesync_bidirectional_two_engine_restart_convergence() {
    let dir = tempfile::tempdir().unwrap();
    let dir_a = dir.path().join("a");
    let dir_b = dir.path().join("b");

    let mut sa = UserStore::new();
    sa.record_commit("shared", "共享词", APP_NOTES, NOW);
    sa.record_commit("onlya", "甲专词", APP_IDE, NOW + 5);
    sa.record_bigram("甲专词", "共享词", NOW + 6);

    let mut sb = UserStore::new();
    sb.record_commit("shared", "共享词", APP_NOTES, NOW + 50);
    sb.record_commit("shared", "共享词", APP_NOTES, NOW + 60);
    sb.record_commit("onlyb", "乙专词", APP_TERM, NOW + 7);
    sb.record_negative_feedback("onlyb", "误词", "乙专词");

    {
        let mut eng_a = ChimeEngine::with_data_dir(&dir_a, None).unwrap();
        let mut eng_b = ChimeEngine::with_data_dir(&dir_b, None).unwrap();
        eng_a
            .import_user_sync_snapshot(sa.export_sync_snapshot())
            .unwrap();
        eng_b
            .import_user_sync_snapshot(sb.export_sync_snapshot())
            .unwrap();

        let snap_a = eng_a.export_user_sync_snapshot();
        let snap_b = eng_b.export_user_sync_snapshot();
        eng_a.import_user_sync_snapshot(snap_b).unwrap();
        eng_b.import_user_sync_snapshot(snap_a).unwrap();
    }

    let restarted_a = ChimeEngine::with_data_dir(&dir_a, None).unwrap();
    let restarted_b = ChimeEngine::with_data_dir(&dir_b, None).unwrap();
    assert_eq!(
        canonical_snapshot(restarted_a.export_user_sync_snapshot()),
        canonical_snapshot(restarted_b.export_user_sync_snapshot())
    );
    assert_eq!(restarted_a.status().learned_habits, 3);
}

#[test]
fn e2e_1433_reload_user_habits_cross_process_shared_sqlite_visibility() {
    let dir = tempfile::tempdir().unwrap();
    let shared_dir = dir.path().join("shared_group");

    let mut host_app = ChimeEngine::with_data_dir(&shared_dir, None).unwrap();
    let mut kb_ext = ChimeEngine::with_data_dir(&shared_dir, None).unwrap();
    assert_eq!(kb_ext.user_store().habit_count(), 0);

    let mut incoming = UserStore::new();
    incoming.record_commit("appgroup", "跨进程词", APP_NOTES, NOW);
    incoming.record_bigram("前置", "跨进程词", NOW + 1);
    host_app
        .import_user_sync_snapshot(incoming.export_sync_snapshot())
        .unwrap();

    // Keyboard extension reloads from shared SQLite WAL and sees updates immediately.
    kb_ext.reload_user_habits().unwrap();
    assert_eq!(kb_ext.user_store().habit_count(), 1);
    assert_eq!(
        kb_ext.user_store().lookup_custom_phrases("appgroup")[0].0,
        "跨进程词"
    );
    assert!(kb_ext.user_store().bigram_boost("前置", "跨进程词") > 0.0);
}

#[test]
fn e2e_1434_clear_user_habits_tombstone_persists_and_blocks_stale_sync() {
    let dir = tempfile::tempdir().unwrap();
    let dir_a = dir.path().join("a");
    let dir_b = dir.path().join("b");

    let mut stale = UserStore::new();
    stale.record_commit("oldkey", "旧习惯", APP_NOTES, 1_000_000);
    let stale_snap = stale.export_sync_snapshot();

    let clear_snap = {
        let mut eng_a = ChimeEngine::with_data_dir(&dir_a, None).unwrap();
        eng_a.import_user_sync_snapshot(stale_snap.clone()).unwrap();
        assert_eq!(eng_a.user_store().habit_count(), 1);
        eng_a.clear_user_habits();
        assert_eq!(eng_a.user_store().habit_count(), 0);
        eng_a.export_user_sync_snapshot()
    };

    {
        let mut eng_b = ChimeEngine::with_data_dir(&dir_b, None).unwrap();
        eng_b.import_user_sync_snapshot(stale_snap.clone()).unwrap();
        assert_eq!(eng_b.user_store().habit_count(), 1);
        eng_b.import_user_sync_snapshot(clear_snap).unwrap();
        assert_eq!(eng_b.user_store().habit_count(), 0);
    }

    // After restart, re-importing stale_snap must still be blocked by persisted tombstone.
    let mut eng_b_restarted = ChimeEngine::with_data_dir(&dir_b, None).unwrap();
    eng_b_restarted
        .import_user_sync_snapshot(stale_snap)
        .unwrap();
    assert_eq!(eng_b_restarted.user_store().habit_count(), 0);
}

#[test]
fn e2e_1435_import_external_imedict_copies_to_dicts_and_persists_across_reload() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let ext_dict = dir.path().join("domain_ext.imedict");

    let mut lex = Lexicon::new();
    lex.insert_pinyin_word("超导磁体", "chao dao ci ti", -1.4, true);
    lex.insert_pinyin_word("托卡马克", "tuo ka ma ke", -1.5, true);
    CompiledDictBuilder::from_lexicon(&lex)
        .write_to_file(&ext_dict)
        .unwrap();

    let before = {
        let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
        let base_words = eng.status().word_entries;
        let n = eng.import_external_asset(&ext_dict).unwrap();
        assert_eq!(n, 1);
        assert!(app_dir.join("dicts/domain_ext.imedict").is_file());
        base_words
    };

    let reloaded = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    assert!(reloaded.status().word_entries >= before + 2);
}

#[test]
fn e2e_1436_import_external_rime_yaml_without_yaml_extension_auto_detected() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let disguised_rime = dir.path().join("my_rime_list.txt");
    std::fs::write(
        &disguised_rime,
        "\u{FEFF}---\nname: disguised\nversion: \"1.0\"\n...\n量子比特\tliang zi bi te\t300\n",
    )
    .unwrap();

    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    let count = eng.import_external_asset(&disguised_rime).unwrap();
    assert_eq!(count, 1);
    assert!(app_dir.join("dicts/my_rime_list.imedict").is_file());

    let reloaded = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    assert!(reloaded.status().word_entries >= eng.status().word_entries);
}

#[test]
fn e2e_1437_bundle_resources_core_imedict_overrides_builtin_seed_on_boot() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let bundle_dir = dir.path().join("Resources");
    std::fs::create_dir_all(&bundle_dir).unwrap();

    let mut core_lex = Lexicon::new();
    core_lex.insert_pinyin_word("核心词甲", "he xin ci jia", -1.0, false);
    core_lex.insert_pinyin_word("核心词乙", "he xin ci yi", -1.1, false);
    CompiledDictBuilder::from_lexicon(&core_lex)
        .write_to_file(&bundle_dir.join("core.imedict"))
        .unwrap();

    let mut eng = ChimeEngine::with_data_dir(&app_dir, Some(&bundle_dir)).unwrap();
    let count_boot = eng.status().word_entries;
    assert!(count_boot >= 2);

    eng.reload_assets();
    assert_eq!(eng.status().word_entries, count_boot);
}

#[test]
fn e2e_1438_handle_memory_warning_preserves_config_packs_and_user_store() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let pack = build_pack_with_opts(
        dir.path(),
        "mem-pack",
        "1.0.0",
        LoraRouting::Always,
        0.5,
        false,
        "内存保护\tnei cun bao hu\t-1.2\n",
    );
    install_imepack_dir(&pack, &app_dir).unwrap();

    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    let mut cfg = eng.config().clone();
    cfg.page_size = 7;
    eng.update_config(cfg).unwrap();
    eng.import_user_sync_snapshot(rich_store("mem", NOW).export_sync_snapshot())
        .unwrap();

    for _ in 0..5 {
        let _ = eng.create_session(APP_NOTES);
    }
    eng.handle_memory_warning();

    assert_eq!(eng.config().page_size, 7);
    assert_eq!(eng.status().installed_packs, 1);
    assert_eq!(eng.user_store().habit_count(), 2);
}

#[test]
fn e2e_1439_personalization_consolidate_rollback_and_reset_lifecycle() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();

    eng.upsert_personal_confusion("错音甲", "专名甲", 3, NOW);
    let cons = eng.consolidate_personal_entities(NOW + 10, true);
    assert!(cons.ran);

    let rep = eng.run_nightly_evolution(&NightlyEvolutionOptions {
        force: true,
        dry_run: false,
        enable_lora: false,
        enable_resident_llm_review: false,
        now_secs: NOW + 20,
    });
    assert!(!rep.day_key.is_empty());
    assert_eq!(rep.created_secs, NOW + 20);

    let _rolled = eng.rollback_personalization();
    eng.reset_personalization();
    assert!(eng.personal_confusions().is_empty());
    assert!(eng.recent_evolution_reports(10).is_empty());
}

#[test]
fn e2e_1440_variants_tsv_hot_reload_from_app_support_dir() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();

    let variants_path = app_dir.join("variants.tsv");
    std::fs::write(&variants_path, "測試變體\t测试变体\n").unwrap();
    eng.reload_assets();
    assert_eq!(eng.status().installed_packs, 0);

    std::fs::write(&variants_path, "另一變體\t另一变体\n").unwrap();
    eng.reload_assets();

    std::fs::remove_file(&variants_path).unwrap();
    eng.reload_assets();
    assert!(eng.config().normalize_variants);
}

// ============================================================================
// Axis G: Differential, Algebraic & Metamorphic Oracle Verification
// (`E2E-1441`..`E2E-1456`, 16 tests)
// ============================================================================

#[test]
fn e2e_1441_chime_config_normalized_strict_idempotency_over_20_wild_configs() {
    for i in 0..20usize {
        let mut cfg = ChimeConfig::default();
        cfg.page_size = match i % 4 {
            0 => 0,
            1 => 3,
            2 => 9,
            _ => 999,
        };
        cfg.candidate_font_size = match i % 4 {
            0 => 0,
            1 => 13,
            2 => 48,
            _ => 200,
        };
        cfg.candidate_panel_radius = match i % 5 {
            0 => f64::NAN,
            1 => f64::INFINITY,
            2 => f64::NEG_INFINITY,
            3 => -5.0,
            _ => 50.0,
        };
        cfg.candidate_padding_v = if i % 3 == 0 {
            f64::NAN
        } else {
            (i as f64) * 3.0 - 10.0
        };
        cfg.candidate_padding_h = if i % 4 == 0 {
            f64::INFINITY
        } else {
            (i as f64) * 4.0 - 8.0
        };
        cfg.tier2_margin_threshold = if i % 2 == 0 {
            f32::NAN
        } else {
            (i as f32) * 1.5 - 3.0
        };
        cfg.tier2_alpha = if i % 3 == 1 {
            f32::NEG_INFINITY
        } else {
            (i as f32) * 0.2 - 1.0
        };
        cfg.fuzzy.fuzzy_penalty = if i % 5 == 0 {
            f32::NAN
        } else {
            (i as f32) - 4.0
        };
        cfg.voice.max_record_secs = i as u64 * 250;
        cfg.voice.idle_unload_minutes = i as u64 * 200;
        cfg.voice.trigger_mode =
            ["TAP", "HYBRID", "typeless", "hold", "garbage"][i % 5].to_string();
        cfg.voice.output_style =
            ["RAW", "written", "polish", "light_clean", "???"][i % 5].to_string();
        cfg.menu_bar_en_custom_text = format!(" \u{202E}X{i}\x07Y ");

        let n1 = cfg.normalized();
        let n2 = n1.normalized();
        assert_eq!(n1, n2, "normalized() not idempotent on case {i}");
        assert!(n1.candidate_panel_radius.is_finite());
        assert!(n1.candidate_padding_v.is_finite());
        assert!(n1.candidate_padding_h.is_finite());
        assert!(n1.tier2_margin_threshold.is_finite());
        assert!(n1.tier2_alpha.is_finite());
        assert!(n1.fuzzy.fuzzy_penalty.is_finite());
    }
}

#[test]
fn e2e_1442_config_toml_and_json_cross_format_equivalence_oracle() {
    let mut cfg = ChimeConfig::default();
    cfg.scheme = ShuangpinScheme::Xiaohe;
    cfg.fuzzy.z_zh = true;
    cfg.fuzzy.an_ang = true;
    cfg.fuzzy.fuzzy_penalty = 0.88;
    cfg.candidate_layout = CandidateLayout::Vertical;
    cfg.candidate_theme = CandidateTheme::Celadon;
    cfg.candidate_material = CandidateMaterial::Glass;
    cfg.candidate_panel_radius = 16.5;
    cfg.candidate_padding_v = 9.0;
    cfg.candidate_padding_h = 14.0;
    cfg.english_toggle_key = EnglishToggleKey::LeftControl;
    cfg.shift_commit_mode = ShiftCommitMode::CommitKeepChinese;
    cfg.menu_bar_en_icon = MenuBarEnglishIcon::Custom;
    cfg.menu_bar_en_custom_text = "En".to_string();
    cfg.voice.enabled = true;
    cfg.voice.trigger_mode = "hybrid".to_string();
    cfg.voice.output_style = "written_polish".to_string();
    cfg.voice.auto_unload_idle = true;
    cfg.voice.idle_unload_minutes = 15;

    let expected = cfg.normalized();
    let via_toml = ChimeConfig::from_toml_str(&toml::to_string(&expected).unwrap()).unwrap();
    let toml_then_json: ChimeConfig =
        serde_json::from_str(&serde_json::to_string(&via_toml).unwrap()).unwrap();

    let via_json: ChimeConfig =
        serde_json::from_str(&serde_json::to_string(&expected).unwrap()).unwrap();
    let json_then_toml = ChimeConfig::from_toml_str(&toml::to_string(&via_json).unwrap()).unwrap();

    assert_eq!(toml_then_json, expected);
    assert_eq!(json_then_toml, expected);
}

#[test]
fn e2e_1443_chimesync_merge_commutativity_with_overlapping_keys_max_oracle() {
    let snap_a = UserSyncSnapshot {
        version: 1,
        exported_at_secs: NOW,
        cleared_before_epoch: 0,
        habits: vec![UserSyncHabit {
            reading: "chime".to_string(),
            surface: "落墨".to_string(),
            weight: 3.5,
            last_used_secs: NOW + 100,
            commit_count: 4,
        }],
        user_bigrams: vec![UserSyncBigram {
            prev_surface: "使用".to_string(),
            next_surface: "落墨".to_string(),
            count: 2,
            last_used_secs: NOW + 50,
        }],
        app_affinity: vec![UserSyncAppAffinity {
            app_bundle_id: APP_IDE.to_string(),
            surface: "落墨".to_string(),
            count: 7,
        }],
        negative_feedback: vec![UserSyncNegativeFeedback {
            reading: "chime".to_string(),
            rejected_surface: "迟暮".to_string(),
            preferred_surface: "落墨".to_string(),
            count: 1,
        }],
    };
    let snap_b = UserSyncSnapshot {
        version: 1,
        exported_at_secs: NOW + 200,
        cleared_before_epoch: 0,
        habits: vec![UserSyncHabit {
            reading: "chime".to_string(),
            surface: "落墨".to_string(),
            weight: 6.25,
            last_used_secs: NOW + 40,
            commit_count: 9,
        }],
        user_bigrams: vec![UserSyncBigram {
            prev_surface: "使用".to_string(),
            next_surface: "落墨".to_string(),
            count: 5,
            last_used_secs: NOW + 20,
        }],
        app_affinity: vec![UserSyncAppAffinity {
            app_bundle_id: APP_IDE.to_string(),
            surface: "落墨".to_string(),
            count: 3,
        }],
        negative_feedback: vec![UserSyncNegativeFeedback {
            reading: "chime".to_string(),
            rejected_surface: "迟暮".to_string(),
            preferred_surface: "落墨".to_string(),
            count: 4,
        }],
    };

    let mut ab = UserStore::new();
    ab.import_sync_snapshot(snap_a.clone()).unwrap();
    ab.import_sync_snapshot(snap_b.clone()).unwrap();

    let mut ba = UserStore::new();
    ba.import_sync_snapshot(snap_b).unwrap();
    ba.import_sync_snapshot(snap_a).unwrap();

    let out_ab = canonical_snapshot(ab.export_sync_snapshot());
    let out_ba = canonical_snapshot(ba.export_sync_snapshot());
    assert_eq!(out_ab, out_ba, "overlapping sync merge must be commutative");

    // Verify exact element-wise max oracle!
    assert_eq!(out_ab.habits[0].weight, 6.25);
    assert_eq!(out_ab.habits[0].last_used_secs, NOW + 100);
    assert_eq!(out_ab.habits[0].commit_count, 9);
    assert_eq!(out_ab.user_bigrams[0].count, 5);
    assert_eq!(out_ab.user_bigrams[0].last_used_secs, NOW + 50);
    assert_eq!(out_ab.app_affinity[0].count, 7);
    assert_eq!(out_ab.negative_feedback[0].count, 4);
}

#[test]
fn e2e_1444_chimesync_merge_associativity_with_tombstones_and_overlaps() {
    let mut sa = UserStore::new();
    sa.record_commit("k_old", "旧词", APP_NOTES, NOW + 10);
    sa.record_commit("k_new", "新词", APP_NOTES, NOW + 300);

    let mut sb = UserStore::new();
    sb.clear_all_at(NOW + 100);
    sb.record_commit("k_new", "新词", APP_NOTES, NOW + 350);

    let mut sc = UserStore::new();
    sc.record_commit("k_mid", "中词", APP_TERM, NOW + 50);
    sc.record_commit("k_fresh", "鲜词", APP_TERM, NOW + 400);
    sc.record_bigram("新词", "鲜词", NOW + 401);

    let a = sa.export_sync_snapshot();
    let b = sb.export_sync_snapshot();
    let c = sc.export_sync_snapshot();

    // (A ⊕ B) ⊕ C
    let mut ab = UserStore::new();
    ab.import_sync_snapshot(a.clone()).unwrap();
    ab.import_sync_snapshot(b.clone()).unwrap();
    let ab_snap = ab.export_sync_snapshot();
    let mut lhs = UserStore::new();
    lhs.import_sync_snapshot(ab_snap).unwrap();
    lhs.import_sync_snapshot(c.clone()).unwrap();

    // A ⊕ (B ⊕ C)
    let mut bc = UserStore::new();
    bc.import_sync_snapshot(b).unwrap();
    bc.import_sync_snapshot(c).unwrap();
    let bc_snap = bc.export_sync_snapshot();
    let mut rhs = UserStore::new();
    rhs.import_sync_snapshot(a).unwrap();
    rhs.import_sync_snapshot(bc_snap).unwrap();

    let out_l = canonical_snapshot(lhs.export_sync_snapshot());
    let out_r = canonical_snapshot(rhs.export_sync_snapshot());
    assert_eq!(out_l, out_r);
    assert_eq!(out_l.cleared_before_epoch, NOW + 100);
    assert_eq!(out_l.habits.len(), 2);
}

#[test]
fn e2e_1445_chimesync_merge_strict_idempotency_f_x_x_eq_x() {
    let mut store = rich_store("idem", NOW);
    store.clear_all_at(NOW - 500);
    let snap = store.export_sync_snapshot();
    let baseline = canonical_snapshot(snap.clone());

    for _ in 0..5 {
        store.import_sync_snapshot(snap.clone()).unwrap();
    }
    assert_eq!(canonical_snapshot(store.export_sync_snapshot()), baseline);
}

#[test]
fn e2e_1446_chimesync_ram_vs_sqlite_differential_merge_oracle() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("oracle.db");

    let mut ram = UserStore::new();
    let mut sql = UserStore::open_sqlite(&db_path).unwrap();

    let mut clear_store = UserStore::new();
    clear_store.clear_all_at(NOW + 15);
    let snapshots = [
        rich_store("s1", NOW).export_sync_snapshot(),
        rich_store("s2", NOW + 10).export_sync_snapshot(),
        clear_store.export_sync_snapshot(),
        rich_store("s3", NOW + 100).export_sync_snapshot(),
        rich_store("s3", NOW + 200).export_sync_snapshot(),
    ];

    for snap in snapshots {
        ram.import_sync_snapshot(snap.clone()).unwrap();
        sql.import_sync_snapshot(snap).unwrap();
    }
    drop(sql);

    let sql_reopened = UserStore::open_sqlite(&db_path).unwrap();
    assert_eq!(
        canonical_snapshot(ram.export_sync_snapshot()),
        canonical_snapshot(sql_reopened.export_sync_snapshot())
    );
}

#[test]
fn e2e_1447_chimesync_export_canonical_deterministic_sorting() {
    let mut fwd = UserStore::new();
    for (r, s) in [("aaa", "甲"), ("mmm", "乙"), ("zzz", "丙")] {
        fwd.record_commit(r, s, APP_NOTES, NOW);
    }
    let mut rev = UserStore::new();
    for (r, s) in [("zzz", "丙"), ("mmm", "乙"), ("aaa", "甲")] {
        rev.record_commit(r, s, APP_NOTES, NOW);
    }

    let sf = canonical_snapshot(fwd.export_sync_snapshot());
    let sr = canonical_snapshot(rev.export_sync_snapshot());
    assert_eq!(sf, sr);
    let keys: Vec<&str> = sf.habits.iter().map(|h| h.reading.as_str()).collect();
    assert_eq!(keys, vec!["aaa", "mmm", "zzz"]);
}

#[test]
fn e2e_1448_sanitize_corpus_text_strict_idempotency_and_line_accounting() {
    let inputs = [
        "普通第一行\n\nKEY=sk-1234567890abcdef\n联系 bob@test.io 电话 13800138000\n正常末行",
        "   \n单行干净中文与 English 12345\n",
        "ONLY_SECRET=ghp_0000000000000000000000\nonly@email.com",
    ];
    for raw in inputs {
        let (out1, rep1) = sanitize_corpus_text(raw);
        assert_eq!(rep1.kept_lines, out1.len());
        assert!(rep1.kept_lines <= rep1.total_lines);

        let joined = out1.join("\n");
        let (out2, rep2) = sanitize_corpus_text(&joined);
        assert_eq!(rep2.redacted_items, 0);
        assert_eq!(out1, out2);
    }
}

#[test]
fn e2e_1449_build_colab_training_jsonl_deterministic_and_zero_secret_leak() {
    let corpus = "今天测试双拼输入法，顺便验证离线大模型。\nAPI_KEY=sk-test-secret-0000\n";
    let samples = vec![TypingSample {
        left_context: "打开".to_string(),
        raw_keys: "shurufa".to_string(),
        committed_surface: "输入法".to_string(),
        app_bundle_id: APP_NOTES.to_string(),
    }];

    let (j1, r1, c1) = build_colab_training_jsonl(corpus, &samples);
    let (j2, r2, c2) = build_colab_training_jsonl(corpus, &samples);
    assert_eq!(j1, j2);
    assert_eq!(r1, r2);
    assert_eq!(c1, c2);
    assert!(c1 >= 2);
    assert!(!j1.contains("sk-test-secret"));
}

#[test]
fn e2e_1450_imepack_v2_build_deterministic_manifest_and_dict_parity() {
    let dir = tempfile::tempdir().unwrap();
    let d1 = dir.path().join("run1");
    let d2 = dir.path().join("run2");
    std::fs::create_dir_all(&d1).unwrap();
    std::fs::create_dir_all(&d2).unwrap();

    let body = "星尘\txing chen\t-1.2\n银河\tyin he\t-1.1\n";
    let p1 = build_pack_with_opts(
        &d1,
        "det-pack",
        "1.0.0",
        LoraRouting::Always,
        0.8,
        false,
        body,
    );
    let p2 = build_pack_with_opts(
        &d2,
        "det-pack",
        "1.0.0",
        LoraRouting::Always,
        0.8,
        false,
        body,
    );

    assert_eq!(
        std::fs::read(p1.join("manifest.json")).unwrap(),
        std::fs::read(p2.join("manifest.json")).unwrap()
    );
    assert_eq!(
        std::fs::metadata(p1.join("pack.imedict")).unwrap().len(),
        std::fs::metadata(p2.join("pack.imedict")).unwrap().len()
    );
}

#[test]
fn e2e_1451_effective_id_slug_canonicalization_and_idempotency_oracle() {
    let cases = [
        ("Tech Developer!", "ignored", "tech-developer"),
        ("", "My  Cool  Pack", "my-cool-pack"),
        ("../../../etc/passwd", "x", "etcpasswd"),
        ("纯中文包名", "纯中文", "custom-pack"),
        ("", "", "custom-pack"),
        ("a_b-c123", "", "a_b-c123"),
    ];
    for (id, name, expected) in cases {
        let mut m = ImePackManifest {
            format_version: "2.0".to_string(),
            id: id.to_string(),
            name: name.to_string(),
            description: String::new(),
            version: "1.0.0".to_string(),
            base_model: "base".to_string(),
            routing: LoraRouting::Always,
            lora_scale: 1.0,
            has_lora: false,
            has_safetensors: false,
            has_dictionary: false,
            private_pack: false,
        };
        let slug1 = m.effective_id();
        assert_eq!(slug1, expected, "id={id:?} name={name:?}");
        m.id = slug1.clone();
        assert_eq!(m.effective_id(), slug1, "effective_id must be idempotent");
    }
}

#[test]
fn e2e_1452_fusion_weights_score_linearity_and_monotonicity_oracle() {
    let fw = FusionWeightsConfig::default();
    let base = fw.score(-3.0, -0.5, 0.4, true, 0.2, 0.1, false);
    let scaled = fw.score(-6.0, -1.0, 0.8, true, 0.4, 0.2, false);
    assert!(
        (scaled - 2.0 * base).abs() < 1e-5,
        "score without exact bonus must be homogeneous degree 1"
    );

    // Strict monotonicity in lm_log_prob, user_habit, user_bigram
    let better_lm = fw.score(-2.0, -0.5, 0.4, true, 0.2, 0.1, false);
    let better_habit = fw.score(-3.0, -0.5, 0.4, true, 0.8, 0.1, false);
    let better_bigram = fw.score(-3.0, -0.5, 0.4, true, 0.2, 0.9, false);
    assert!(better_lm > base);
    assert!(better_habit > base);
    assert!(better_bigram > base);
}

#[test]
fn e2e_1453_tuning_config_toml_roundtrip_and_zero_drift_from_default() {
    let def = TuningConfig::default();
    let encoded = toml::to_string_pretty(&def).unwrap();
    let from_str = TuningConfig::from_toml_str(&encoded).unwrap();
    assert_eq!(def, from_str);

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tuning.toml");
    std::fs::write(&path, &encoded).unwrap();
    let from_file = TuningConfig::load_from_path(&path).unwrap();
    assert_eq!(def, from_file);
}

#[test]
fn e2e_1454_voice_effective_idle_timeout_monotonic_piecewise_oracle() {
    let mut prev = 0u64;
    for mins in [0u64, 1, 5, 60, 720, 1440, 9999] {
        let mut vc = VoiceConfig::default();
        vc.idle_unload_minutes = mins;
        vc.auto_unload_idle = false;
        assert_eq!(vc.effective_idle_timeout_secs(), 0);

        vc.auto_unload_idle = true;
        let secs = vc.effective_idle_timeout_secs();
        assert_eq!(secs, mins.clamp(1, 1440) * 60);
        assert!(secs >= prev);
        prev = secs;
    }
}

#[test]
fn e2e_1455_menu_bar_custom_text_sanitization_idempotency_and_length_bound() {
    let samples = [
        "\u{202A}A\u{202B}B\u{202C}C",
        "\u{2060}\u{2066}\u{2069}中英法",
        "\x00\x01\x1F\x7F E n",
        "  \t\r\n  ",
        "🦀🐍🦊",
        "123456",
        "a",
        "",
    ];
    for s in samples {
        let mut c = ChimeConfig::default();
        c.menu_bar_en_icon = MenuBarEnglishIcon::Custom;
        c.menu_bar_en_custom_text = s.to_string();
        let n1 = c.normalized();
        let n2 = n1.normalized();
        assert_eq!(n1.menu_bar_en_custom_text, n2.menu_bar_en_custom_text);
        assert!(n1.menu_bar_en_custom_text.chars().count() <= 2);
        assert!(
            !n1.menu_bar_en_custom_text
                .chars()
                .any(|ch| ch.is_control() || ch.is_whitespace())
        );
    }
}

#[test]
fn e2e_1456_config_upper_bound_clamping_oracle_all_numeric_fields() {
    let huge = r"
page_size = 999
candidate_font_size = 500
candidate_panel_radius = 999.0
candidate_padding_v = 999.0
candidate_padding_h = 999.0
tier2_margin_threshold = 999.0
tier2_alpha = 99.0
[fuzzy]
fuzzy_penalty = 999.0
[voice]
max_record_secs = 999999
idle_unload_minutes = 999999
";
    let cfg = ChimeConfig::from_toml_str(huge).unwrap();
    assert_eq!(cfg.page_size, 9);
    assert_eq!(cfg.candidate_font_size, 48);
    assert_eq!(cfg.candidate_panel_radius, 24.0);
    assert_eq!(cfg.candidate_padding_v, 16.0);
    assert_eq!(cfg.candidate_padding_h, 24.0);
    assert_eq!(cfg.tier2_margin_threshold, 10.0);
    assert_eq!(cfg.tier2_alpha, 1.0);
    assert_eq!(cfg.fuzzy.fuzzy_penalty, 5.0);
    assert_eq!(cfg.voice.max_record_secs, 1800);
    assert_eq!(cfg.voice.idle_unload_minutes, 1440);
}

// ============================================================================
// Axis H: Fault Injection, Corrupt Binaries/Files & Concurrency Torture
// (`E2E-1457`..`E2E-1472`, 16 tests)
// ============================================================================

#[test]
fn e2e_1457_config_nan_inf_negative_huge_floats_in_toml_and_json() {
    let hostile_toml = r"
candidate_panel_radius = nan
candidate_padding_v = inf
candidate_padding_h = -inf
tier2_margin_threshold = nan
tier2_alpha = inf
[fuzzy]
fuzzy_penalty = nan
";
    let cfg = ChimeConfig::from_toml_str(hostile_toml).unwrap();
    assert!(cfg.candidate_panel_radius.is_finite());
    assert_eq!(cfg.candidate_padding_v, 16.0);
    assert_eq!(cfg.candidate_padding_h, 0.0);
    assert!((cfg.tier2_margin_threshold - 2.2).abs() < 1e-6);
    assert_eq!(cfg.tier2_alpha, 1.0);
    assert!((cfg.fuzzy.fuzzy_penalty - 0.52).abs() < 1e-6);

    // JSON does not support NaN/Inf literals, so serde_json must reject them cleanly.
    assert!(serde_json::from_str::<ChimeConfig>(r#"{"candidate_panel_radius": NaN}"#).is_err());
    assert!(serde_json::from_str::<ChimeConfig>(r#"{"tier2_alpha": Infinity}"#).is_err());
}

#[test]
fn e2e_1458_config_truncated_and_wrong_type_toml_graceful_err_and_engine_fallback() {
    for bad in [
        "page_size = \"five\"\n",
        "candidate_layout = 123\n",
        "[voice\nenabled = true",
        "scheme = \"full\"\0\x01\x02",
    ] {
        assert!(ChimeConfig::from_toml_str(bad).is_err());
    }

    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    std::fs::create_dir_all(&app_dir).unwrap();
    std::fs::write(app_dir.join("config.toml"), "page_size = \"not_a_num\"\n").unwrap();

    let eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    assert_eq!(*eng.config(), ChimeConfig::default());
}

#[test]
fn e2e_1459_corrupt_and_truncated_chimesync_json_rejected_atomically() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    eng.import_user_sync_snapshot(rich_store("keep", NOW).export_sync_snapshot())
        .unwrap();
    let before = canonical_snapshot(eng.export_user_sync_snapshot());

    for (name, payload) in [
        (
            "truncated.chimesync",
            b"{\"version\":1,\"habits\":[{\"read".as_slice(),
        ),
        ("empty.chimesync", b"".as_slice()),
        (
            "wrong_type.chimesync",
            b"{\"version\":\"bad\",\"exported_at_secs\":0}".as_slice(),
        ),
        ("binary.chimesync", &[0x80, 0xFF, 0x00, 0xFE, 0x11]),
    ] {
        let path = dir.path().join(name);
        std::fs::write(&path, payload).unwrap();
        assert!(
            eng.import_external_asset(&path).is_err(),
            "corrupt {name} must return Err"
        );
    }

    // Pre-existing habits must remain untouched.
    assert_eq!(canonical_snapshot(eng.export_user_sync_snapshot()), before);
}

#[test]
fn e2e_1460_chimesync_nan_inf_empty_keys_zero_counts_filtered_safely() {
    let hostile = UserSyncSnapshot {
        version: 1,
        exported_at_secs: NOW,
        cleared_before_epoch: 0,
        habits: vec![
            UserSyncHabit {
                reading: "nan_w".to_string(),
                surface: "错一".to_string(),
                weight: f32::NAN,
                last_used_secs: NOW,
                commit_count: 1,
            },
            UserSyncHabit {
                reading: "inf_w".to_string(),
                surface: "错二".to_string(),
                weight: f32::INFINITY,
                last_used_secs: NOW,
                commit_count: 1,
            },
            UserSyncHabit {
                reading: String::new(),
                surface: "空读音".to_string(),
                weight: 2.0,
                last_used_secs: NOW,
                commit_count: 1,
            },
            UserSyncHabit {
                reading: "huge_w".to_string(),
                surface: "超大权".to_string(),
                weight: 9999.0,
                last_used_secs: NOW,
                commit_count: 0,
            },
        ],
        user_bigrams: vec![UserSyncBigram {
            prev_surface: "甲".to_string(),
            next_surface: "乙".to_string(),
            count: 0,
            last_used_secs: NOW,
        }],
        app_affinity: vec![UserSyncAppAffinity {
            app_bundle_id: String::new(),
            surface: "甲".to_string(),
            count: 5,
        }],
        negative_feedback: vec![UserSyncNegativeFeedback {
            reading: "r".to_string(),
            rejected_surface: "a".to_string(),
            preferred_surface: "b".to_string(),
            count: 0,
        }],
    };

    let mut store = UserStore::new();
    let rep = store.import_sync_snapshot(hostile).unwrap();
    assert_eq!(rep.habits_merged, 1);
    assert_eq!(rep.bigrams_merged, 0);
    assert_eq!(rep.app_affinity_merged, 0);
    assert_eq!(rep.negative_feedback_merged, 0);

    let out = store.export_sync_snapshot();
    assert_eq!(out.habits.len(), 1);
    assert_eq!(out.habits[0].reading, "huge_w");
    assert_eq!(out.habits[0].weight, 20.0);
    assert_eq!(out.habits[0].commit_count, 1);
}

#[test]
fn e2e_1461_corrupt_and_truncated_imepack_zip_rejected_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");

    // 1. Truncated PK zip header
    let trunc_zip = dir.path().join("trunc.imepack.zip");
    std::fs::write(&trunc_zip, b"PK\x03\x04\x14\x00truncated").unwrap();
    assert!(install_imepack_dir(&trunc_zip, &app_dir).is_err());

    // 2. Valid zip with no manifest.json inside
    let no_manifest_dir = dir.path().join("no_manifest");
    std::fs::create_dir_all(&no_manifest_dir).unwrap();
    std::fs::write(no_manifest_dir.join("readme.txt"), b"hi").unwrap();
    let valid_no_manifest_zip = dir.path().join("empty_pack.zip");
    create_zip_of_dir(&no_manifest_dir, &valid_no_manifest_zip);
    assert!(install_imepack_dir(&valid_no_manifest_zip, &app_dir).is_err());

    assert!(discover_installed_packs(&app_dir).is_empty());
}

#[test]
fn e2e_1462_imepack_missing_or_corrupt_manifest_and_missing_referenced_files() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");

    let missing_m = dir.path().join("missing.imepack");
    std::fs::create_dir_all(&missing_m).unwrap();
    assert!(install_imepack_dir(&missing_m, &app_dir).is_err());

    let corrupt_m = dir.path().join("corrupt.imepack");
    std::fs::create_dir_all(&corrupt_m).unwrap();
    std::fs::write(corrupt_m.join("manifest.json"), b"{not valid json").unwrap();
    assert!(install_imepack_dir(&corrupt_m, &app_dir).is_err());

    // Valid manifest claiming dict + lora that don't actually exist on disk -> degrades safely
    let ghost_m = dir.path().join("ghost.imepack");
    std::fs::create_dir_all(&ghost_m).unwrap();
    std::fs::write(
        ghost_m.join("manifest.json"),
        r#"{
            "format_version": "2.0",
            "id": "ghost-pack",
            "name": "Ghost",
            "base_model": "base",
            "has_dictionary": true,
            "has_lora": true
        }"#,
    )
    .unwrap();
    let installed = install_imepack_dir(&ghost_m, &app_dir).unwrap();
    assert_eq!(installed.effective_id(), "ghost-pack");
    let found = discover_installed_packs(&app_dir);
    assert_eq!(found.len(), 1);
    assert!(found[0].dict_path.is_none());
    assert!(found[0].lora_path.is_none());
}

#[test]
fn e2e_1463_path_traversal_and_nul_byte_pack_ids_neutralized() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let sentinel = dir.path().join("outside_sentinel.txt");
    std::fs::write(&sentinel, b"protected").unwrap();

    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    for hostile in [
        "../outside_sentinel.txt",
        "/etc/passwd",
        "bad\0id",
        "..\\..\\escape",
        "sub/dir",
        ".",
        "..",
    ] {
        assert!(!eng.remove_installed_pack(hostile));
    }
    assert!(sentinel.exists());

    // Also test manifest with traversal + NUL id
    let bad_dir = dir.path().join("bad_id.imepack");
    std::fs::create_dir_all(&bad_dir).unwrap();
    std::fs::write(
        bad_dir.join("manifest.json"),
        r#"{"format_version":"2.0","id":"../../\u0000evil/path","name":"Evil","base_model":"b"}"#,
    )
    .unwrap();
    let m = install_imepack_dir(&bad_dir, &app_dir).unwrap();
    let slug = m.effective_id();
    assert!(!slug.contains('/') && !slug.contains("..") && !slug.contains('\0'));
    assert!(
        app_dir
            .join("packs")
            .join(format!("{slug}.imepack"))
            .is_dir()
    );
    assert!(sentinel.exists());
}

#[test]
fn e2e_1464_corrupt_imedict_scel_bdict_files_never_crash_engine() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    std::fs::create_dir_all(app_dir.join("dicts")).unwrap();
    std::fs::write(app_dir.join("dicts/broken.imedict"), b"NOT_IMEDICT_MAGIC").unwrap();

    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    assert!(eng.status().word_entries > 0);

    for (name, bytes) in [
        ("bad.scel", b"GARBAGE_SCEL".as_slice()),
        ("bad.bdict", b"GARBAGE_BDICT".as_slice()),
        ("bad.imedict", b"GARBAGE_IMEDICT".as_slice()),
    ] {
        let p = dir.path().join(name);
        std::fs::write(&p, bytes).unwrap();
        assert!(eng.import_external_asset(&p).is_err());
    }
}

#[cfg(unix)]
#[test]
fn e2e_1465_readonly_data_dir_config_save_and_engine_error_handling() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().unwrap();
    let ro_dir = dir.path().join("readonly");
    std::fs::create_dir_all(&ro_dir).unwrap();
    std::fs::set_permissions(&ro_dir, std::fs::Permissions::from_mode(0o555)).unwrap();

    let cfg_path = ro_dir.join("config.toml");
    let save_res = ChimeConfig::default().save(&cfg_path);
    let init_res = ChimeConfig::load_or_init(&cfg_path);

    // Restore write permission immediately so tempdir drops cleanly even if assertions fail.
    std::fs::set_permissions(&ro_dir, std::fs::Permissions::from_mode(0o755)).unwrap();

    // Note: if running as root, chmod 0555 may still allow writes; only assert Err for non-root.
    if std::env::var("USER").as_deref() != Ok("root") {
        assert!(save_res.is_err());
        assert!(init_res.is_err());
    }
}

#[test]
fn e2e_1466_tuning_config_corrupt_and_missing_file_errors_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    assert!(TuningConfig::from_toml_str("[merge\nhabit_scale = \"nan\"").is_err());
    assert!(TuningConfig::from_toml_str("[timing]\nroute_a_freeze_floor_ms = -5\n").is_err());
    assert!(TuningConfig::load_from_path(&dir.path().join("absent.toml")).is_err());
    assert!(TuningConfig::load_from_path(dir.path()).is_err());
}

#[test]
fn e2e_1467_discover_installed_packs_ignores_files_and_partial_dirs() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let packs_dir = app_dir.join("packs");
    std::fs::create_dir_all(&packs_dir).unwrap();

    // Regular file, empty dir, dir with broken manifest
    std::fs::write(packs_dir.join("stray_file.txt"), b"noise").unwrap();
    std::fs::create_dir_all(packs_dir.join("empty.imepack")).unwrap();
    std::fs::create_dir_all(packs_dir.join("broken.imepack")).unwrap();
    std::fs::write(packs_dir.join("broken.imepack/manifest.json"), b"[]").unwrap();

    let valid = build_pack_with_opts(
        dir.path(),
        "valid-one",
        "1.0.0",
        LoraRouting::Always,
        1.0,
        false,
        "有效词\tyou xiao ci\t-1.0\n",
    );
    install_imepack_dir(&valid, &app_dir).unwrap();

    let discovered = discover_installed_packs(&app_dir);
    assert_eq!(discovered.len(), 1);
    assert_eq!(discovered[0].manifest.effective_id(), "valid-one");
}

#[test]
fn e2e_1468_six_thread_concurrent_config_save_and_reload_stress() {
    let dir = Arc::new(tempfile::tempdir().unwrap());
    let shared_path = dir.path().join("shared.toml");
    ChimeConfig::default().save(&shared_path).unwrap();

    let mut handles = Vec::new();
    for t in 0..6usize {
        let dir_clone = Arc::clone(&dir);
        handles.push(thread::spawn(move || {
            let own_path = dir_clone.path().join(format!("cfg_{t}.toml"));
            let shared = dir_clone.path().join("shared.toml");
            for iter in 0..30usize {
                let mut cfg = ChimeConfig::default();
                cfg.page_size = 3 + ((t + iter) % 7);
                cfg.candidate_font_size = 13 + ((t * 5 + iter) as u32 % 36);
                cfg.candidate_panel_radius = ((iter % 25) as f64) + 0.5;
                cfg.save(&own_path).unwrap();
                let loaded = ChimeConfig::load_or_init(&own_path).unwrap();
                assert_eq!(loaded, cfg.normalized());
                let shared_loaded = ChimeConfig::load_or_init(&shared).unwrap();
                assert_eq!(shared_loaded, ChimeConfig::default());
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_1469_six_thread_concurrent_chimesync_export_import_sqlite_stress() {
    let dir = Arc::new(tempfile::tempdir().unwrap());
    let snaps: Arc<Vec<UserSyncSnapshot>> = Arc::new(
        (0..6usize)
            .map(|i| rich_store(&format!("t{i}"), NOW + (i as u64) * 100).export_sync_snapshot())
            .collect(),
    );

    let mut handles = Vec::new();
    for t in 0..6usize {
        let dir_clone = Arc::clone(&dir);
        let snaps_clone = Arc::clone(&snaps);
        handles.push(thread::spawn(move || {
            let app_dir = dir_clone.path().join(format!("eng_{t}"));
            let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
            for offset in 0..6usize {
                let snap = snaps_clone[(t + offset) % 6].clone();
                eng.import_user_sync_snapshot(snap).unwrap();
            }
            assert_eq!(eng.user_store().habit_count(), 12);
            canonical_snapshot(eng.export_user_sync_snapshot())
        }));
    }

    let results: Vec<UserSyncSnapshot> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    for r in &results[1..] {
        assert_eq!(
            r, &results[0],
            "all 6 concurrent engines must converge identically"
        );
    }
}

#[test]
fn e2e_1470_six_thread_concurrent_imepack_zip_install_isolation() {
    let dir = Arc::new(tempfile::tempdir().unwrap());
    let mut zip_paths = Vec::new();
    for i in 0..6usize {
        let sub = dir.path().join(format!("src_{i}"));
        std::fs::create_dir_all(&sub).unwrap();
        let pack = build_pack_with_opts(
            &sub,
            &format!("conc-pack-{i}"),
            &format!("1.{i}.0"),
            LoraRouting::Always,
            0.6,
            false,
            &format!("并发词{i}\tbing fa ci\t-1.2\n"),
        );
        let zp = dir.path().join(format!("conc_pack_{i}.imepack.zip"));
        create_zip_of_dir(&pack, &zp);
        zip_paths.push(zp);
    }

    let mut handles = Vec::new();
    for (i, zp) in zip_paths.into_iter().enumerate() {
        let dir_clone = Arc::clone(&dir);
        handles.push(thread::spawn(move || {
            let app_dir = dir_clone.path().join(format!("app_{i}"));
            let m = install_imepack_dir(&zp, &app_dir).unwrap();
            assert_eq!(m.effective_id(), format!("conc-pack-{i}"));
            let found = discover_installed_packs(&app_dir);
            assert_eq!(found.len(), 1);
            assert_eq!(found[0].manifest.version, format!("1.{i}.0"));
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_1471_six_thread_concurrent_sanitize_and_colab_jsonl_stress() {
    let corpus = Arc::new(
        "今天在 Apple Silicon 上压测输入法引擎。\nTOKEN=ghp_1234567890abcdefghijklmnop\n邮箱 \
         dev@example.org 手机 13987654321\n所有本地隐私数据都不会上传云端。\n"
            .to_string(),
    );

    let mut handles = Vec::new();
    for _ in 0..6usize {
        let c = Arc::clone(&corpus);
        handles.push(thread::spawn(move || {
            let (clean, rep) = sanitize_corpus_text(&c);
            assert!(rep.redacted_items >= 3);
            let (jsonl, jrep, count) = build_colab_training_jsonl(&c, &[]);
            assert_eq!(jrep, rep);
            assert!(count >= 2);
            assert!(!jsonl.contains("ghp_1234"));
            assert!(!jsonl.contains("dev@example.org"));
            (clean.len(), count)
        }));
    }
    let outs: Vec<(usize, usize)> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    assert!(outs.iter().all(|&x| x == outs[0]));
}

#[test]
fn e2e_1472_chimesync_large_1000_entry_snapshot_roundtrip_and_sql_integrity() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let sync_file = dir.path().join("large_1000.chimesync");

    let habits: Vec<UserSyncHabit> = (0..1_000usize)
        .map(|i| UserSyncHabit {
            reading: format!("py{i:04}"),
            surface: format!("词条{i:04}"),
            weight: 1.0 + (i % 15) as f32 * 0.5,
            last_used_secs: NOW + i as u64,
            commit_count: (i % 20 + 1) as u64,
        })
        .collect();
    let bigrams: Vec<UserSyncBigram> = (0..200usize)
        .map(|i| UserSyncBigram {
            prev_surface: format!("词条{i:04}"),
            next_surface: format!("词条{:04}", i + 1),
            count: (i % 5 + 1) as u32,
            last_used_secs: NOW + i as u64,
        })
        .collect();
    let affinities: Vec<UserSyncAppAffinity> = (0..100usize)
        .map(|i| UserSyncAppAffinity {
            app_bundle_id: if i % 2 == 0 { APP_IDE } else { APP_NOTES }.to_string(),
            surface: format!("词条{i:04}"),
            count: (i % 7 + 1) as u32,
        })
        .collect();
    let negs: Vec<UserSyncNegativeFeedback> = (0..100usize)
        .map(|i| UserSyncNegativeFeedback {
            reading: format!("py{i:04}"),
            rejected_surface: format!("误词{i:04}"),
            preferred_surface: format!("词条{i:04}"),
            count: (i % 3 + 1) as u32,
        })
        .collect();

    let big_snap = UserSyncSnapshot {
        version: 1,
        exported_at_secs: NOW,
        cleared_before_epoch: 0,
        habits,
        user_bigrams: bigrams,
        app_affinity: affinities,
        negative_feedback: negs,
    };
    std::fs::write(&sync_file, serde_json::to_vec(&big_snap).unwrap()).unwrap();

    {
        let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
        let merged = eng.import_external_asset(&sync_file).unwrap();
        assert_eq!(merged, 1_400);
        assert_eq!(eng.user_store().habit_count(), 1_000);
    }

    let restarted = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    let exported = restarted.export_user_sync_snapshot();
    assert_eq!(exported.habits.len(), 1_000);
    assert_eq!(exported.user_bigrams.len(), 200);
    assert_eq!(exported.app_affinity.len(), 100);
    assert_eq!(exported.negative_feedback.len(), 100);
}
