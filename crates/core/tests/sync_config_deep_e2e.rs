//! Batch 2B D07 deep orthogonal E2E suite: exhaustive 4-axis `.chimesync` multi-device mesh
//! convergence, `ChimeConfig` full-field clamping & silent upgrades, menu-bar badge sanitization,
//! corpus secret redaction, and `.imepack` v2 cartridge install/discover/remove lifecycles
//! (`clade:VP-54`, `E2E-545`..`E2E-592`, 48 tests).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::field_reassign_with_default,
    clippy::assert_is_empty
)]

use chime_core::{
    CandidateLayout, CandidateMaterial, CandidateTheme, ChimeConfig, ChimeEngine, EnglishToggleKey,
    config::{MenuBarEnglishIcon, ShiftCommitMode},
    personalize::{
        ImePackManifest, LoraRouting, PackBuildOptions, build_imepack_v2, discover_installed_packs,
        install_imepack_dir,
    },
    sanitize::sanitize_corpus_text,
};
use chime_lexicon::{UserStore, UserSyncSnapshot};
use chime_phonetics::ShuangpinScheme;

const NOW: u64 = 1_750_000_000;
const APP_TERM: &str = "com.mitchellh.ghostty";
const APP_NOTES: &str = "com.apple.Notes";

fn build_demo_pack(dir: &std::path::Path, id: &str, word: &str, py: &str) -> std::path::PathBuf {
    let pack_dir = dir.join(format!("{id}.imepack"));
    let tsv = dir.join(format!("{id}.tsv"));
    std::fs::write(&tsv, format!("{word}\t{py}\t500\n")).unwrap();
    build_imepack_v2(
        &PackBuildOptions {
            id,
            name: id,
            description: "deep e2e pack",
            version: "1.2.3",
            routing: LoraRouting::Always,
            lora_scale: 0.75,
            private_pack: false,
            lexicon_tsv: Some(&tsv),
            continuations_tsv: None,
            ngrams_tsv: None,
            lora_safetensors: None,
            neural_dir: None,
        },
        &pack_dir,
    )
    .unwrap();
    pack_dir
}

// ============================================================================
// Axis A: Exhaustive Config, Enum, Clamping & Sanitizer Matrix (E2E-545..E2E-556)
// ============================================================================

#[test]
fn e2e_545_all_shuangpin_schemes_toml_and_json_roundtrip() {
    for scheme in [
        ShuangpinScheme::Full,
        ShuangpinScheme::Xiaohe,
        ShuangpinScheme::Ziranma,
        ShuangpinScheme::Microsoft,
    ] {
        let mut cfg = ChimeConfig::default();
        cfg.scheme = scheme;
        let toml_str = toml::to_string(&cfg).unwrap();
        let parsed = ChimeConfig::from_toml_str(&toml_str).unwrap();
        assert_eq!(parsed.scheme, scheme);
        let json = serde_json::to_string(&cfg).unwrap();
        let from_json: ChimeConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(from_json.scheme, scheme);
    }
}

#[test]
fn e2e_546_all_candidate_themes_and_materials_roundtrip() {
    for theme in [
        CandidateTheme::System,
        CandidateTheme::AppleNative,
        CandidateTheme::MistBlue,
        CandidateTheme::Celadon,
        CandidateTheme::RicePaper,
        CandidateTheme::SakuraMist,
        CandidateTheme::InkSlate,
    ] {
        for mat in [CandidateMaterial::Vibrancy, CandidateMaterial::Glass] {
            let mut cfg = ChimeConfig::default();
            cfg.candidate_theme = theme;
            cfg.candidate_material = mat;
            let s = toml::to_string(&cfg).unwrap();
            let parsed = ChimeConfig::from_toml_str(&s).unwrap();
            assert_eq!(parsed.candidate_theme, theme);
            assert_eq!(parsed.candidate_material, mat);
        }
    }
}

#[test]
fn e2e_547_all_english_toggle_and_shift_commit_modes_roundtrip() {
    for toggle in [
        EnglishToggleKey::BothShift,
        EnglishToggleKey::LeftShift,
        EnglishToggleKey::RightShift,
        EnglishToggleKey::CapsLock,
        EnglishToggleKey::BothControl,
        EnglishToggleKey::LeftControl,
        EnglishToggleKey::RightControl,
        EnglishToggleKey::None,
    ] {
        for shift_mode in [
            ShiftCommitMode::CommitAndToggle,
            ShiftCommitMode::CommitKeepChinese,
        ] {
            let mut cfg = ChimeConfig::default();
            cfg.english_toggle_key = toggle;
            cfg.shift_commit_mode = shift_mode;
            let s = toml::to_string(&cfg).unwrap();
            let parsed = ChimeConfig::from_toml_str(&s).unwrap();
            assert_eq!(parsed.english_toggle_key, toggle);
            assert_eq!(parsed.shift_commit_mode, shift_mode);
        }
    }
}

#[test]
fn e2e_548_all_menu_bar_en_icon_variants_roundtrip() {
    for icon in [
        MenuBarEnglishIcon::EnText,
        MenuBarEnglishIcon::BoxedYing,
        MenuBarEnglishIcon::BoxedA,
        MenuBarEnglishIcon::Custom,
    ] {
        let mut cfg = ChimeConfig::default();
        cfg.menu_bar_en_icon = icon;
        cfg.menu_bar_en_custom_text = "英".to_string();
        let s = toml::to_string(&cfg).unwrap();
        let parsed = ChimeConfig::from_toml_str(&s).unwrap();
        assert_eq!(parsed.menu_bar_en_icon, icon);
    }
}

#[test]
fn e2e_549_lower_bound_clamping_page_size_font_radius_and_voice() {
    let tiny = r"
page_size = 0
candidate_font_size = 1
candidate_panel_radius = -10.0
candidate_padding_v = -5.0
candidate_padding_h = -5.0
[voice]
max_record_secs = 0
idle_unload_minutes = 0
";
    let cfg = ChimeConfig::from_toml_str(tiny).unwrap();
    assert!(cfg.page_size >= 3);
    assert!(cfg.candidate_font_size >= 10);
    assert!(cfg.candidate_panel_radius >= 0.0);
    assert!(cfg.candidate_padding_v >= 0.0);
    assert!(cfg.candidate_padding_h >= 0.0);
    assert!(cfg.voice.max_record_secs >= 10);
    assert!(cfg.voice.idle_unload_minutes >= 1);
}

#[test]
fn e2e_550_voice_output_style_and_trigger_mode_normalization() {
    for valid_mode in ["hold", "toggle", "hybrid"] {
        let c = ChimeConfig::from_toml_str(&format!("[voice]\ntrigger_mode = \"{valid_mode}\"\n"))
            .unwrap();
        assert_eq!(c.voice.trigger_mode, valid_mode);
    }
    // Legacy `"tap"` alias silently normalizes to `"toggle"`.
    let tap_alias = ChimeConfig::from_toml_str("[voice]\ntrigger_mode = \"tap\"\n").unwrap();
    assert_eq!(tap_alias.voice.trigger_mode, "toggle");
    for valid_style in ["raw", "light_clean", "written_polish"] {
        let c = ChimeConfig::from_toml_str(&format!("[voice]\noutput_style = \"{valid_style}\"\n"))
            .unwrap();
        assert_eq!(c.voice.output_style, valid_style);
    }
    let invalid_style =
        ChimeConfig::from_toml_str("[voice]\noutput_style = \"shakespeare\"\n").unwrap();
    assert_eq!(invalid_style.voice.output_style, "light_clean");
}

#[test]
fn e2e_551_menu_bar_custom_text_keeps_2_graphemes_cjk_and_ascii() {
    let c1 = ChimeConfig::from_toml_str(
        "menu_bar_en_icon = \"custom\"\nmenu_bar_en_custom_text = \"英文输入\"\n",
    )
    .unwrap();
    assert_eq!(c1.menu_bar_en_custom_text, "英文");

    let c2 = ChimeConfig::from_toml_str(
        "menu_bar_en_icon = \"custom\"\nmenu_bar_en_custom_text = \"ABCDE\"\n",
    )
    .unwrap();
    assert_eq!(c2.menu_bar_en_custom_text, "AB");
}

#[test]
fn e2e_552_sanitize_corpus_redacts_all_major_secret_classes() {
    let raw = "\
普通中文训练语料。
OPENAI_API_KEY=sk-proj-abc12345678901234567890
GITHUB_TOKEN=ghp_1234567890abcdefghijklmnopqrstuvwxyz
AWS_ACCESS=AKIAIOSFODNN7EXAMPLE
JWT=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxIn0.sig
MAIL=alice.chen@example.org
PHONE=13912345678
CARD=4532-1234-5678-9012
干净结尾句。
";
    let (clean, report) = sanitize_corpus_text(raw);
    assert!(report.redacted_items >= 5, "report={report:?}");
    let joined = clean.join("\n");
    assert!(joined.contains("普通中文训练语料。"));
    assert!(joined.contains("干净结尾句。"));
    for leak in [
        "sk-proj-",
        "ghp_",
        "AKIAIOSFODNN7EXAMPLE",
        "eyJhbGci",
        "alice.chen@example.org",
        "13912345678",
    ] {
        assert!(
            !joined.contains(leak),
            "secret `{leak}` leaked in `{joined}`"
        );
    }
}

#[test]
fn e2e_553_config_layout_horizontal_and_vertical_roundtrip() {
    for layout in [CandidateLayout::Horizontal, CandidateLayout::Vertical] {
        let mut cfg = ChimeConfig::default();
        cfg.candidate_layout = layout;
        let parsed = ChimeConfig::from_toml_str(&toml::to_string(&cfg).unwrap()).unwrap();
        assert_eq!(parsed.candidate_layout, layout);
    }
}

#[test]
fn e2e_554_retired_legacy_keys_silently_ignored_on_load() {
    let legacy = r#"
scheme = "full"
legacy_removed_flag = true
old_mlx_backend_option = "mlx"
candidate_radius_coupling = "concentric"
candidate_cell_radius = 9.0
"#;
    let cfg = ChimeConfig::from_toml_str(legacy).unwrap();
    assert_eq!(cfg.scheme, ShuangpinScheme::Full);
}

#[test]
fn e2e_555_imepack_manifest_v2_serialization_and_effective_id() {
    let dir = tempfile::tempdir().unwrap();
    let pack = build_demo_pack(dir.path(), "legal-cn", "民法典", "min fa dian");
    let manifest = ImePackManifest::load_file(&pack.join("manifest.json")).unwrap();
    assert_eq!(manifest.effective_id(), "legal-cn");
    assert_eq!(manifest.version, "1.2.3");
    assert_eq!(manifest.routing, LoraRouting::Always);
    assert!((manifest.lora_scale - 0.75).abs() < 1e-5);
}

#[test]
fn e2e_556_fuzzy_config_nested_table_roundtrip_in_chime_config() {
    let mut cfg = ChimeConfig::default();
    cfg.fuzzy.z_zh = true;
    cfg.fuzzy.n_l = true;
    cfg.fuzzy.en_eng = true;
    cfg.fuzzy.fuzzy_penalty = 0.77;
    let parsed = ChimeConfig::from_toml_str(&toml::to_string(&cfg).unwrap()).unwrap();
    assert!(parsed.fuzzy.z_zh && parsed.fuzzy.n_l && parsed.fuzzy.en_eng);
    assert!((parsed.fuzzy.fuzzy_penalty - 0.77).abs() < 1e-5);
}

// ============================================================================
// Axis B: Multi-Device Mesh & Cartridge Lifecycles (E2E-557..E2E-568)
// ============================================================================

#[test]
fn e2e_557_five_device_star_and_ring_mesh_sync_convergence() {
    let mut devices: Vec<UserStore> = (0..5).map(|_| UserStore::new()).collect();
    for (i, d) in devices.iter_mut().enumerate() {
        d.record_commit(
            &format!("dev{i}"),
            &format!("设备词{i}"),
            APP_NOTES,
            NOW + i as u64,
        );
        d.record_bigram(&format!("前{i}"), &format!("设备词{i}"), NOW + i as u64);
    }

    // Ring propagation twice ensures all 5 nodes converge identically.
    for _round in 0..2 {
        for i in 0..5 {
            let next = (i + 1) % 5;
            let snap = devices[i].export_sync_snapshot();
            devices[next].import_sync_snapshot(snap).unwrap();
        }
    }
    for (idx, d) in devices.iter().enumerate() {
        assert_eq!(d.habit_count(), 5, "device {idx} failed to converge");
        for i in 0..5 {
            assert_eq!(
                d.lookup_custom_phrases(&format!("dev{i}"))[0].0,
                format!("设备词{i}")
            );
            assert!(d.bigram_boost(&format!("前{i}"), &format!("设备词{i}")) > 0.0);
        }
    }
}

#[test]
fn e2e_558_chimesync_tombstone_then_fresh_readd_propagates_cleanly() {
    let mut a = UserStore::new();
    a.record_commit("term", "旧版本", APP_TERM, NOW);
    a.clear_all_at(NOW + 100);
    a.record_commit("term", "新版本", APP_TERM, NOW + 200);

    let mut b = UserStore::new();
    b.record_commit("term", "旧版本", APP_TERM, NOW);
    b.import_sync_snapshot(a.export_sync_snapshot()).unwrap();

    let phrases = b.lookup_custom_phrases("term");
    assert_eq!(phrases.len(), 1);
    assert_eq!(phrases[0].0, "新版本");
}

#[test]
fn e2e_559_chimesync_negative_feedback_and_app_affinity_merge() {
    let mut a = UserStore::new();
    a.record_commit("zhuliu", "驻留", APP_TERM, NOW);
    a.record_negative_feedback("zhuliu", "主流", "驻留");
    a.record_negative_feedback("zhuliu", "主流", "驻留");

    let mut b = UserStore::new();
    b.import_sync_snapshot(a.export_sync_snapshot()).unwrap();
    assert_eq!(b.app_affinity_count(APP_TERM, "驻留"), 1);
    assert_eq!(b.negative_feedback_entries().len(), 1);
}

#[test]
fn e2e_560_pack_install_discover_engine_reload_and_remove_lifecycle() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let pack1 = build_demo_pack(dir.path(), "pack-alpha", "阿尔法", "a er fa");
    let pack2 = build_demo_pack(dir.path(), "pack-beta", "贝塔词", "bei ta ci");

    install_imepack_dir(&pack1, &app_dir).unwrap();
    install_imepack_dir(&pack2, &app_dir).unwrap();
    let found = discover_installed_packs(&app_dir);
    assert_eq!(found.len(), 2);

    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    assert_eq!(eng.status().installed_packs, 2);

    assert!(eng.remove_installed_pack("pack-alpha"));
    assert!(!eng.remove_installed_pack("nonexistent-pack"));
    eng.reload_assets();
    assert_eq!(eng.status().installed_packs, 1);
}

#[test]
fn e2e_561_pack_reinstall_same_id_upgrades_in_place() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let p1 = build_demo_pack(dir.path(), "upgrade-pack", "初版词", "chu ban ci");
    install_imepack_dir(&p1, &app_dir).unwrap();

    // Rebuild with same id and different word -> reinstall overwrites cleanly.
    let sub = dir.path().join("v2");
    std::fs::create_dir(&sub).unwrap();
    let p2 = build_demo_pack(&sub, "upgrade-pack", "新版词", "xin ban ci");
    install_imepack_dir(&p2, &app_dir).unwrap();

    let found = discover_installed_packs(&app_dir);
    assert_eq!(found.len(), 1);
}

#[test]
fn e2e_562_engine_update_config_persists_to_disk_and_reloads() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    {
        let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
        let mut cfg = eng.config().clone();
        cfg.scheme = ShuangpinScheme::Ziranma;
        cfg.page_size = 7;
        eng.update_config(cfg).unwrap();
    }
    let reloaded = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    assert_eq!(reloaded.config().scheme, ShuangpinScheme::Ziranma);
    assert_eq!(reloaded.config().page_size, 7);
}

#[test]
fn e2e_563_import_external_asset_tsv_and_yaml_into_engine() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();

    let tsv = dir.path().join("custom.txt");
    std::fs::write(&tsv, "星际迷航\txing ji mi hang\t600\n").unwrap();
    let n1 = eng.import_external_asset(&tsv).unwrap();
    assert!(n1 >= 1);

    let yaml = dir.path().join("custom.dict.yaml");
    std::fs::write(
        &yaml,
        "---\nname: test\nversion: \"1\"\n...\n赛博朋克\tsai bo peng ke\t500\n",
    )
    .unwrap();
    let n2 = eng.import_external_asset(&yaml).unwrap();
    assert!(n2 >= 1);
}

#[test]
fn e2e_564_config_load_or_init_creates_missing_file_with_defaults() {
    let dir = tempfile::tempdir().unwrap();
    let cfg_path = dir.path().join("nested/sub/config.toml");
    let cfg = ChimeConfig::load_or_init(&cfg_path).unwrap();
    assert!(cfg_path.exists());
    assert_eq!(cfg, ChimeConfig::default());
}

#[test]
fn e2e_565_chimesync_engine_export_import_with_persistence_across_restart() {
    let dir = tempfile::tempdir().unwrap();
    let dir_a = dir.path().join("a");
    let dir_b = dir.path().join("b");

    let mut store = UserStore::new();
    store.record_commit("luomo", "落墨", APP_NOTES, NOW);
    let snap = store.export_sync_snapshot();

    {
        let mut eng_a = ChimeEngine::with_data_dir(&dir_a, None).unwrap();
        eng_a.import_user_sync_snapshot(snap).unwrap();
        let out = eng_a.export_user_sync_snapshot();
        let mut eng_b = ChimeEngine::with_data_dir(&dir_b, None).unwrap();
        eng_b.import_user_sync_snapshot(out).unwrap();
    }
    let eng_b_restarted = ChimeEngine::with_data_dir(&dir_b, None).unwrap();
    assert_eq!(
        eng_b_restarted.user_store().lookup_custom_phrases("luomo")[0].0,
        "落墨"
    );
}

#[test]
fn e2e_566_pack_with_ngrams_and_continuations_builds_and_installs() {
    let dir = tempfile::tempdir().unwrap();
    let tsv = dir.path().join("w.tsv");
    let ng = dir.path().join("ng.tsv");
    let cont = dir.path().join("cont.tsv");
    std::fs::write(&tsv, "人工智能\tren gong zhi neng\t800\n").unwrap();
    std::fs::write(&ng, "2\t人工\t智能\t3.0\n").unwrap();
    std::fs::write(&cont, "人工\t智能\n").unwrap();

    let pack_src = dir.path().join("full.imepack");
    build_imepack_v2(
        &PackBuildOptions {
            id: "full-features",
            name: "Full Features",
            description: "All optional sections",
            version: "2.0.0",
            routing: LoraRouting::Classical,
            lora_scale: 0.9,
            private_pack: true,
            lexicon_tsv: Some(&tsv),
            continuations_tsv: Some(&cont),
            ngrams_tsv: Some(&ng),
            lora_safetensors: None,
            neural_dir: None,
        },
        &pack_src,
    )
    .unwrap();

    let app_dir = dir.path().join("app");
    let manifest = install_imepack_dir(&pack_src, &app_dir).unwrap();
    assert!(manifest.private_pack);
    assert_eq!(manifest.routing, LoraRouting::Classical);
}

#[test]
fn e2e_567_chime_engine_status_json_schema_fields_complete() {
    let dir = tempfile::tempdir().unwrap();
    let eng = ChimeEngine::with_data_dir(&dir.path().join("app"), None).unwrap();
    let val = serde_json::to_value(eng.status()).unwrap();
    assert!(val.get("installed_packs").is_some());
    assert!(val.get("learned_habits").is_some());
    assert!(val.get("word_entries").is_some());
}

#[test]
fn e2e_568_empty_chimesync_snapshot_import_is_safe_noop() {
    let mut store = UserStore::new();
    store.record_commit("keep", "保留词", APP_NOTES, NOW);
    let empty_snap = UserStore::new().export_sync_snapshot();
    let rep = store.import_sync_snapshot(empty_snap).unwrap();
    assert_eq!(rep.habits_merged, 0);
    assert_eq!(store.habit_count(), 1);
}

// ============================================================================
// Axis C: Invariants & Metamorphic Properties (E2E-569..E2E-580)
// ============================================================================

#[test]
fn e2e_569_config_toml_double_roundtrip_bit_identical() {
    let mut cfg = ChimeConfig::default();
    cfg.scheme = ShuangpinScheme::Xiaohe;
    cfg.page_size = 7;
    cfg.voice.hotkey = "right_option".to_string();
    let s1 = toml::to_string(&cfg).unwrap();
    let c1 = ChimeConfig::from_toml_str(&s1).unwrap();
    let s2 = toml::to_string(&c1).unwrap();
    assert_eq!(s1, s2);
}

#[test]
fn e2e_570_chimesync_import_commutativity_for_disjoint_sets() {
    let mut s_a = UserStore::new();
    s_a.record_commit("alpha", "甲词", APP_NOTES, NOW);
    let mut s_b = UserStore::new();
    s_b.record_commit("beta", "乙词", APP_TERM, NOW + 5);

    let mut ab = UserStore::new();
    ab.import_sync_snapshot(s_a.export_sync_snapshot()).unwrap();
    ab.import_sync_snapshot(s_b.export_sync_snapshot()).unwrap();

    let mut ba = UserStore::new();
    ba.import_sync_snapshot(s_b.export_sync_snapshot()).unwrap();
    ba.import_sync_snapshot(s_a.export_sync_snapshot()).unwrap();

    assert_eq!(ab.habit_count(), ba.habit_count());
    assert_eq!(
        ab.lookup_custom_phrases("alpha")[0].0,
        ba.lookup_custom_phrases("alpha")[0].0
    );
    assert_eq!(
        ab.lookup_custom_phrases("beta")[0].0,
        ba.lookup_custom_phrases("beta")[0].0
    );
}

#[test]
fn e2e_571_chimesync_import_associativity_three_snapshots() {
    let mut stores = [UserStore::new(), UserStore::new(), UserStore::new()];
    stores[0].record_commit("k1", "一词", APP_NOTES, NOW + 1);
    stores[1].record_commit("k2", "二词", APP_NOTES, NOW + 2);
    stores[2].record_commit("k3", "三词", APP_NOTES, NOW + 3);
    let snaps: Vec<_> = stores.iter().map(UserStore::export_sync_snapshot).collect();

    // (A + B) + C
    let mut left = UserStore::new();
    left.import_sync_snapshot(snaps[0].clone()).unwrap();
    left.import_sync_snapshot(snaps[1].clone()).unwrap();
    let ab = left.export_sync_snapshot();
    let mut left_all = UserStore::new();
    left_all.import_sync_snapshot(ab).unwrap();
    left_all.import_sync_snapshot(snaps[2].clone()).unwrap();

    // A + (B + C)
    let mut bc_store = UserStore::new();
    bc_store.import_sync_snapshot(snaps[1].clone()).unwrap();
    bc_store.import_sync_snapshot(snaps[2].clone()).unwrap();
    let bc = bc_store.export_sync_snapshot();
    let mut right_all = UserStore::new();
    right_all.import_sync_snapshot(snaps[0].clone()).unwrap();
    right_all.import_sync_snapshot(bc).unwrap();

    assert_eq!(left_all.habit_count(), right_all.habit_count());
    assert_eq!(left_all.habit_count(), 3);
}

#[test]
fn e2e_572_sanitize_corpus_idempotent_second_pass_zero_redactions() {
    let raw = "普通文本\nkey=sk-proj-1234567890abcdef123456\nmail=a@b.com\n";
    let (clean1, r1) = sanitize_corpus_text(raw);
    assert!(r1.redacted_items >= 2);
    let joined = clean1.join("\n");
    let (clean2, r2) = sanitize_corpus_text(&joined);
    assert_eq!(r2.redacted_items, 0);
    assert_eq!(clean1, clean2);
}

#[test]
fn e2e_573_config_default_passes_validation_unchanged() {
    let def = ChimeConfig::default();
    let toml_str = toml::to_string(&def).unwrap();
    let reparsed = ChimeConfig::from_toml_str(&toml_str).unwrap();
    assert_eq!(def, reparsed);
}

#[test]
fn e2e_574_menu_bar_badge_never_contains_control_or_bidi_chars() {
    let hostile_samples = [
        "\u{202E}EN",
        "\u{200B}\u{FEFF}A",
        "A\x00B\x07C",
        "\r\n\tX",
        "🎉🎊🎈",
    ];
    for sample in hostile_samples {
        let mut cfg = ChimeConfig::default();
        cfg.menu_bar_en_icon = MenuBarEnglishIcon::Custom;
        cfg.menu_bar_en_custom_text = sample.to_string();
        let reparsed = ChimeConfig::from_toml_str(&toml::to_string(&cfg).unwrap()).unwrap();
        assert!(
            !reparsed
                .menu_bar_en_custom_text
                .chars()
                .any(|c| c.is_control() || matches!(c, '\u{202E}' | '\u{200B}' | '\u{FEFF}')),
            "unsanitized control/bidi char in {:?}",
            reparsed.menu_bar_en_custom_text
        );
    }
}

#[test]
fn e2e_575_discover_installed_packs_empty_or_missing_dir_returns_empty() {
    let dir = tempfile::tempdir().unwrap();
    assert!(discover_installed_packs(&dir.path().join("nonexistent")).is_empty());
    assert!(discover_installed_packs(dir.path()).is_empty());
}

#[test]
fn e2e_576_network_proxy_whitespace_trim_idempotent() {
    let c =
        ChimeConfig::from_toml_str("network_proxy = \"  socks5://127.0.0.1:7890  \"\n").unwrap();
    assert_eq!(c.network_proxy, "socks5://127.0.0.1:7890");
    let c2 = ChimeConfig::from_toml_str(&toml::to_string(&c).unwrap()).unwrap();
    assert_eq!(c.network_proxy, c2.network_proxy);
}

#[test]
fn e2e_577_config_json_deserialization_with_empty_object_uses_defaults() {
    let cfg: ChimeConfig = serde_json::from_str("{}").unwrap();
    assert_eq!(cfg, ChimeConfig::default());
}

#[test]
fn e2e_578_chimesync_tombstone_monotonically_takes_latest_clear_time() {
    let mut a = UserStore::new();
    a.clear_all_at(NOW + 100);
    let mut b = UserStore::new();
    b.clear_all_at(NOW + 500);
    a.import_sync_snapshot(b.export_sync_snapshot()).unwrap();

    // Even an entry at NOW + 300 (newer than A's old clear 100, older than B's clear 500) is
    // dropped.
    let mut c = UserStore::new();
    c.record_commit("mid", "中间词", APP_NOTES, NOW + 300);
    a.import_sync_snapshot(c.export_sync_snapshot()).unwrap();
    assert!(a.lookup_custom_phrases("mid").is_empty());
}

#[test]
fn e2e_579_sanitize_corpus_preserves_clean_bilingual_code_lines() {
    let clean_in = "今天在 Rust 里调优 Metal GPU 算子。\n使用 cargo test 运行全部验证。";
    let (out, rep) = sanitize_corpus_text(clean_in);
    assert_eq!(rep.redacted_items, 0);
    assert_eq!(out.len(), 2);
}

#[test]
fn e2e_580_config_float_nan_or_inf_rejected_by_toml_or_clamped() {
    // TOML supports `nan` and `inf` literals! Ensure config clamping turns them into safe finite
    // defaults.
    let nan_toml =
        "candidate_panel_radius = nan\ncandidate_padding_v = inf\ncandidate_padding_h = -inf\n";
    let cfg = ChimeConfig::from_toml_str(nan_toml).unwrap();
    assert!(
        cfg.candidate_panel_radius.is_finite(),
        "NaN panel radius leaked: {}",
        cfg.candidate_panel_radius
    );
    assert!(
        cfg.candidate_padding_v.is_finite(),
        "Inf padding_v leaked: {}",
        cfg.candidate_padding_v
    );
    assert!(
        cfg.candidate_padding_h.is_finite(),
        "-Inf padding_h leaked: {}",
        cfg.candidate_padding_h
    );
}

// ============================================================================
// Axis D: Adversarial, Path Traversal & Corrupt Asset Boundaries (E2E-581..E2E-592)
// ============================================================================

#[test]
fn e2e_581_remove_imepack_rejects_path_traversal_ids() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    std::fs::create_dir_all(&app_dir).unwrap();
    let sentinel = dir.path().join("sentinel.txt");
    std::fs::write(&sentinel, b"do not delete").unwrap();

    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    for hostile in ["../sentinel.txt", "../../etc", "a/b", "", "..", ".hidden"] {
        let _ = eng.remove_installed_pack(hostile);
    }
    assert!(sentinel.exists(), "path traversal deleted external file!");
}

#[test]
fn e2e_582_install_imepack_rejects_traversal_id_in_manifest() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let bad_pack = dir.path().join("evil.imepack");
    std::fs::create_dir_all(&bad_pack).unwrap();
    std::fs::write(
        bad_pack.join("manifest.json"),
        r#"{"format_version":"2.0","id":"../../escape","name":"Evil","description":"x","version":"1.0"}"#,
    )
    .unwrap();
    let res = install_imepack_dir(&bad_pack, &app_dir);
    assert!(
        res.is_err() || !dir.path().join("escape.imepack").exists(),
        "traversal pack id must not write outside packs dir"
    );
}

#[test]
fn e2e_583_import_external_asset_missing_file_returns_err() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = ChimeEngine::with_data_dir(&dir.path().join("app"), None).unwrap();
    assert!(
        eng.import_external_asset(&dir.path().join("missing.chimesync"))
            .is_err()
    );
}

#[test]
fn e2e_584_import_external_asset_unknown_extension_or_binary_garbage_safe() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = ChimeEngine::with_data_dir(&dir.path().join("app"), None).unwrap();
    let bin = dir.path().join("random.bin");
    std::fs::write(&bin, [0x00, 0xFF, 0xFE, 0x13, 0x37]).unwrap();
    let _ = eng.import_external_asset(&bin);
}

#[test]
fn e2e_585_chimesync_future_unknown_fields_tolerated_or_cleanly_handled() {
    let json = r#"{
        "version": 1,
        "exported_at_secs": 1750000000,
        "habits": [],
        "bigrams": [],
        "negative_feedback": [],
        "app_affinity": [],
        "unknown_future_field": [1, 2, 3]
    }"#;
    let parsed: Result<UserSyncSnapshot, _> = serde_json::from_str(json);
    assert!(
        parsed.is_ok(),
        "forward-compatible unknown fields failed: {parsed:?}"
    );
}

#[test]
fn e2e_586_config_10kb_garbage_toml_fails_parse_without_panic() {
    let garbage = "=[[[invalid".repeat(1_000);
    assert!(ChimeConfig::from_toml_str(&garbage).is_err());
}

#[test]
fn e2e_587_sanitize_corpus_empty_whitespace_and_100kb_input() {
    let (c0, r0) = sanitize_corpus_text("");
    assert!(c0.is_empty() && r0.redacted_items == 0);
    let (c1, _) = sanitize_corpus_text("   \n\t\n  ");
    assert!(c1.is_empty());

    let big = "这是一段正常的中文技术文档内容。\n".repeat(2_000);
    let (cb, rb) = sanitize_corpus_text(&big);
    assert_eq!(cb.len(), 2_000);
    assert_eq!(rb.redacted_items, 0);
}

#[test]
fn e2e_588_config_save_creates_parent_directories_automatically() {
    let dir = tempfile::tempdir().unwrap();
    let nested = dir.path().join("a/b/c/config.toml");
    ChimeConfig::default().save(&nested).unwrap();
    assert!(nested.exists());
}

#[test]
fn e2e_589_discover_installed_packs_ignores_corrupt_pack_subdirectories() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let good = build_demo_pack(dir.path(), "good-one", "好词", "hao ci");
    install_imepack_dir(&good, &app_dir).unwrap();

    // Drop a corrupt `.imepack` folder next to the good one.
    let corrupt_dir = app_dir.join("packs/corrupt.imepack");
    std::fs::create_dir_all(&corrupt_dir).unwrap();
    std::fs::write(corrupt_dir.join("manifest.json"), b"{broken").unwrap();

    let found = discover_installed_packs(&app_dir);
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].manifest.effective_id(), "good-one");
}

#[test]
fn e2e_590_chimesync_negative_and_zero_weights_sanitized_on_import() {
    let json = r#"{
        "version": 1,
        "exported_at_secs": 1750000000,
        "habits": [
            {"reading": "bad", "surface": "坏词", "weight": -99.0, "last_used_secs": 1750000000, "commit_count": 0}
        ],
        "bigrams": [],
        "negative_feedback": [],
        "app_affinity": []
    }"#;
    let snap: UserSyncSnapshot = serde_json::from_str(json).unwrap();
    let mut store = UserStore::new();
    let _ = store.import_sync_snapshot(snap);
    let b = store.score_boost("bad", "坏词", APP_NOTES, NOW + 10);
    assert!(b.is_finite());
}

#[test]
fn e2e_591_config_empty_toml_returns_exact_defaults() {
    let cfg = ChimeConfig::from_toml_str("").unwrap();
    assert_eq!(cfg, ChimeConfig::default());
}

#[test]
fn e2e_592_engine_with_data_dir_survives_corrupt_user_db_gracefully() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("corrupt_app");
    std::fs::create_dir_all(&app_dir).unwrap();
    std::fs::write(app_dir.join("user_store.db"), b"NOT_SQLITE_GARBAGE").unwrap();

    // Engine must fall back cleanly to in-memory UserStore rather than crashing IME boot!
    let eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    assert_eq!(eng.user_store().habit_count(), 0);
}
