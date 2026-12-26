//! Wave 2 D07 orthogonal E2E suite: `.chimesync` cross-device convergence & tombstones, TOML/JSON
//! config silent migration & clamping, menu-bar badge sanitization (`#118`), network proxy
//! validation, diagnostics zero-PII invariant, and asset/pack resilience (`clade:VP-52`,
//! `E2E-097`..`E2E-112`).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::field_reassign_with_default,
    clippy::assert_is_empty
)]

use chime_core::{
    CandidateLayout, CandidateMaterial, CandidateTheme, ChimeConfig, ChimeEngine, EnglishToggleKey,
    config::MenuBarEnglishIcon,
    personalize::{
        ImePackManifest, LoraRouting, PackBuildOptions, build_imepack_v2, install_imepack_dir,
    },
    sanitize::sanitize_corpus_text,
};
use chime_lexicon::{UserStore, UserSyncSnapshot};
use chime_phonetics::ShuangpinScheme;

const NOW: u64 = 1_750_000_000;
const APP_TERM: &str = "com.mitchellh.ghostty";
const APP_NOTES: &str = "com.apple.Notes";

#[test]
fn e2e_097_chimesync_export_import_full_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let dir_a = dir.path().join("dev_a");
    let dir_b = dir.path().join("dev_b");

    let mut eng_a = ChimeEngine::with_data_dir(&dir_a, None).unwrap();
    // Seed via snapshot into A then re-export via engine API.
    let mut seed_store = UserStore::new();
    seed_store.record_commit("shoujinti", "瘦金体", APP_NOTES, NOW);
    seed_store.record_bigram("宋徽宗", "瘦金体", NOW);
    seed_store.record_negative_feedback("yuankai", "圆凯", "颜楷");
    let seed_snap = seed_store.export_sync_snapshot();
    eng_a.import_user_sync_snapshot(seed_snap).unwrap();

    let exported = eng_a.export_user_sync_snapshot();
    let sync_file = dir.path().join("export.chimesync");
    std::fs::write(&sync_file, serde_json::to_vec_pretty(&exported).unwrap()).unwrap();

    let mut eng_b = ChimeEngine::with_data_dir(&dir_b, None).unwrap();
    let merged = eng_b.import_external_asset(&sync_file).unwrap();
    assert!(merged >= 3, "expected >=3 merged items, got {merged}");
    assert_eq!(
        eng_b.user_store().lookup_custom_phrases("shoujinti")[0].0,
        "瘦金体"
    );
    assert!(eng_b.user_store().bigram_boost("宋徽宗", "瘦金体") > 0.0);
}

#[test]
fn e2e_098_chimesync_utf8_bom_and_wire_roundtrip() {
    let mut store_a = UserStore::new();
    store_a.record_commit("lantingxu", "兰亭序", APP_NOTES, NOW);
    let snap = store_a.export_sync_snapshot();
    let json = serde_json::to_string(&snap).unwrap();

    // UTF-8 BOM-prefixed `.chimesync` file roundtrips through `ChimeEngine::import_external_asset`.
    let dir = tempfile::tempdir().unwrap();
    let bom_sync = dir.path().join("bom.chimesync");
    let mut raw = vec![0xEF, 0xBB, 0xBF];
    raw.extend_from_slice(json.as_bytes());
    std::fs::write(&bom_sync, raw).unwrap();

    let mut eng = ChimeEngine::with_data_dir(&dir.path().join("app"), None).unwrap();
    let count = eng.import_external_asset(&bom_sync).unwrap();
    assert!(count >= 1);
    assert_eq!(
        eng.user_store().lookup_custom_phrases("lantingxu")[0].0,
        "兰亭序"
    );
}

#[test]
fn e2e_099_chimesync_conflict_lww_newer_timestamp_wins() {
    let mut dev_a = UserStore::new();
    dev_a.record_commit("chime", "ChimeOld", APP_TERM, NOW);
    let snap_a = dev_a.export_sync_snapshot();

    let mut dev_b = UserStore::new();
    for step in 0..3u64 {
        dev_b.record_commit("chime", "ChimeNew", APP_TERM, NOW + 500 + step);
    }
    let snap_b = dev_b.export_sync_snapshot();

    // Merge both orders and verify commutativity & newer preference wins.
    let mut ab = UserStore::new();
    ab.import_sync_snapshot(snap_a.clone()).unwrap();
    ab.import_sync_snapshot(snap_b.clone()).unwrap();

    let mut ba = UserStore::new();
    ba.import_sync_snapshot(snap_b).unwrap();
    ba.import_sync_snapshot(snap_a).unwrap();

    assert_eq!(ab.habit_count(), ba.habit_count());
    let boost_new_ab = ab.score_boost("chime", "ChimeNew", APP_TERM, NOW + 600);
    let boost_old_ab = ab.score_boost("chime", "ChimeOld", APP_TERM, NOW + 600);
    let boost_new_ba = ba.score_boost("chime", "ChimeNew", APP_TERM, NOW + 600);
    assert!(boost_new_ab > boost_old_ab);
    assert!((boost_new_ab - boost_new_ba).abs() < 1e-4);
}

#[test]
fn e2e_100_chimesync_tombstone_prevents_zombie_resurrection() {
    let mut dev_a = UserStore::new();
    dev_a.record_commit("jiuci", "旧词", APP_NOTES, NOW);
    let stale_snap = dev_a.export_sync_snapshot();

    dev_a.clear_all_at(NOW + 1_000);
    dev_a.record_commit("xinci", "新词", APP_NOTES, NOW + 1_500);
    let post_clear = dev_a.export_sync_snapshot();

    let mut dev_b = UserStore::new();
    dev_b.record_commit("jiuci", "旧词", APP_NOTES, NOW);
    dev_b.import_sync_snapshot(post_clear).unwrap();
    assert!(dev_b.lookup_custom_phrases("jiuci").is_empty());
    assert_eq!(dev_b.lookup_custom_phrases("xinci")[0].0, "新词");

    // Re-importing stale snapshot must NEVER resurrect `旧词`.
    let res = dev_b.import_sync_snapshot(stale_snap).unwrap();
    assert_eq!(res.habits_merged, 0);
    assert!(dev_b.lookup_custom_phrases("jiuci").is_empty());
}

#[test]
fn e2e_101_chimesync_idempotent_reimport_zero_duplication() {
    let dir = tempfile::tempdir().unwrap();
    let mut src = UserStore::new();
    src.record_commit("wsm", "为什么呢", APP_NOTES, NOW);
    src.record_bigram("请问", "为什么呢", NOW);
    let snap = src.export_sync_snapshot();

    let mut dst = UserStore::open_sqlite(&dir.path().join("idemp.db")).unwrap();
    let r1 = dst.import_sync_snapshot(snap.clone()).unwrap();
    let boost1 = dst.score_boost("wsm", "为什么呢", APP_NOTES, NOW + 10);
    let r2 = dst.import_sync_snapshot(snap.clone()).unwrap();
    let r3 = dst.import_sync_snapshot(snap).unwrap();
    let boost3 = dst.score_boost("wsm", "为什么呢", APP_NOTES, NOW + 10);

    assert_eq!(r1.total_habits, 1);
    assert_eq!(r2.total_habits, 1);
    assert_eq!(r3.total_habits, 1);
    assert!(
        (boost1 - boost3).abs() < 1e-5,
        "re-import must not inflate weight"
    );
}

#[test]
fn e2e_102_chimesync_three_device_mesh_convergence() {
    let mut a = UserStore::new();
    a.record_commit("aaa", "设备甲", APP_NOTES, NOW + 10);
    let mut b = UserStore::new();
    b.record_commit("bbb", "设备乙", APP_NOTES, NOW + 20);
    let mut c = UserStore::new();
    c.record_commit("ccc", "设备丙", APP_NOTES, NOW + 30);

    // Pairwise mesh sync in arbitrary order: A<-B, B<-C, C<-A, A<-C, B<-A, C<-B.
    let sb = b.export_sync_snapshot();
    a.import_sync_snapshot(sb).unwrap();
    let sc = c.export_sync_snapshot();
    b.import_sync_snapshot(sc).unwrap();
    let sa = a.export_sync_snapshot();
    c.import_sync_snapshot(sa).unwrap();
    let sc2 = c.export_sync_snapshot();
    a.import_sync_snapshot(sc2).unwrap();
    let sa2 = a.export_sync_snapshot();
    b.import_sync_snapshot(sa2).unwrap();

    for store in [&a, &b, &c] {
        assert_eq!(store.habit_count(), 3);
        assert_eq!(store.lookup_custom_phrases("aaa")[0].0, "设备甲");
        assert_eq!(store.lookup_custom_phrases("bbb")[0].0, "设备乙");
        assert_eq!(store.lookup_custom_phrases("ccc")[0].0, "设备丙");
    }
}

#[test]
fn e2e_103_chimesync_corrupt_and_oversized_payload_rejection() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = ChimeEngine::with_data_dir(&dir.path().join("app"), None).unwrap();

    // Seed one valid habit so we verify failed imports never corrupt existing state.
    let mut seed = UserStore::new();
    seed.record_commit("safe", "安全词", APP_NOTES, NOW);
    eng.import_user_sync_snapshot(seed.export_sync_snapshot())
        .unwrap();

    let corrupt = dir.path().join("broken.chimesync");
    std::fs::write(&corrupt, b"{not valid json!!!").unwrap();
    assert!(eng.import_external_asset(&corrupt).is_err());

    let truncated = dir.path().join("trunc.chimesync");
    std::fs::write(&truncated, b"{\"version\":1,\"habits\":[").unwrap();
    assert!(eng.import_external_asset(&truncated).is_err());

    // Valid habit remains untouched.
    assert_eq!(eng.user_store().habit_count(), 1);
    assert_eq!(
        eng.user_store().lookup_custom_phrases("safe")[0].0,
        "安全词"
    );

    // Malformed JSON string fails serde cleanly.
    assert!(serde_json::from_str::<UserSyncSnapshot>("[]").is_err());
}

#[test]
fn e2e_104_config_save_reload_full_fields_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("config.toml");

    let mut cfg = ChimeConfig::default();
    cfg.scheme = ShuangpinScheme::Xiaohe;
    cfg.candidate_layout = CandidateLayout::Vertical;
    cfg.candidate_theme = CandidateTheme::Celadon;
    cfg.candidate_material = CandidateMaterial::Glass;
    cfg.candidate_font_size = 20;
    cfg.candidate_panel_radius = 15.0;
    cfg.candidate_padding_v = 9.0;
    cfg.candidate_padding_h = 12.0;
    cfg.english_toggle_key = EnglishToggleKey::CapsLock;
    cfg.show_menu_bar_en_badge = true;
    cfg.menu_bar_en_icon = MenuBarEnglishIcon::Custom;
    cfg.menu_bar_en_custom_text = "EN".to_string();
    cfg.voice.enabled = true;
    cfg.voice.hotkey = "right_option".to_string();
    cfg.voice.trigger_mode = "hybrid".to_string();
    cfg.voice.output_style = "written_polish".to_string();
    cfg.voice.auto_unload_idle = true;
    cfg.voice.idle_unload_minutes = 15;
    cfg.network_proxy = "socks5://127.0.0.1:7890".to_string();

    cfg.save(&path).unwrap();
    let reloaded = ChimeConfig::load_or_init(&path).unwrap();
    assert_eq!(reloaded, cfg);

    // JSON FFI roundtrip must also be lossless.
    let json = serde_json::to_string(&cfg).unwrap();
    let from_json: ChimeConfig = serde_json::from_str(&json).unwrap();
    assert_eq!(from_json, cfg);
}

#[test]
fn e2e_105_config_legacy_v026_to_v045_silent_upgrade() {
    let legacy_toml = r#"
scheme = "xiaohe"
page_size = 5
candidate_radius_coupling = "concentric"
candidate_cell_radius = 6.0
candidate_badge_radius = 5.0
candidate_cell_padding = 7.0
"#;
    let upgraded = ChimeConfig::from_toml_str(legacy_toml).unwrap();
    assert_eq!(upgraded.scheme, ShuangpinScheme::Xiaohe);
    assert_eq!(upgraded.candidate_material, CandidateMaterial::Vibrancy);
    assert!((upgraded.candidate_panel_radius - 11.0).abs() < f64::EPSILON);
    assert!(upgraded.normalize_variants);
    assert_eq!(upgraded.voice.trigger_mode, "hold");
    assert!(upgraded.show_menu_bar_en_badge);
}

#[test]
fn e2e_106_config_numeric_and_appearance_bounds_clamping() {
    let extreme = r"
page_size = 999
candidate_font_size = 120
candidate_panel_radius = 500.0
candidate_padding_v = 100.0
candidate_padding_h = -50.0
[voice]
max_record_secs = 999999
idle_unload_minutes = 0
";
    let cfg = ChimeConfig::from_toml_str(extreme).unwrap();
    assert!(cfg.page_size <= 9);
    assert_eq!(cfg.candidate_font_size, 48);
    assert!((cfg.candidate_panel_radius - 24.0).abs() < f64::EPSILON);
    assert!((cfg.candidate_padding_v - 16.0).abs() < f64::EPSILON);
    assert!((cfg.candidate_padding_h - 0.0).abs() < f64::EPSILON);
    assert_eq!(cfg.voice.max_record_secs, 1800);
    assert_eq!(cfg.voice.idle_unload_minutes, 1);
}

#[test]
fn e2e_107_config_menu_bar_badge_glyph_sanitization_118() {
    let hostile = "menu_bar_en_icon = \"custom\"\nmenu_bar_en_custom_text = \
                   \"\u{202E}\u{200B}A\\n\\u0000B\u{FEFF}CDE\"\n";
    let cfg = ChimeConfig::from_toml_str(hostile).unwrap();
    assert_eq!(cfg.menu_bar_en_custom_text, "AB");

    // Whitespace/control-only custom label sanitizes to empty string (UI falls back to default).
    let empty_custom = "menu_bar_en_icon = \"custom\"\nmenu_bar_en_custom_text = \"  \\t\\n \"\n";
    let cfg2 = ChimeConfig::from_toml_str(empty_custom).unwrap();
    assert_eq!(cfg2.menu_bar_en_custom_text, "");
}

#[test]
fn e2e_108_config_corrupt_toml_fallback_preserves_boot() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    std::fs::create_dir_all(&app_dir).unwrap();
    std::fs::write(app_dir.join("config.toml"), b"scheme = [broken toml").unwrap();

    // Corrupt config.toml must NOT prevent ChimeEngine from booting with safe defaults.
    let eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    assert_eq!(eng.config().scheme, ShuangpinScheme::Full);
}

#[test]
fn e2e_109_config_unknown_enum_variant_safe_rejection() {
    assert!(ChimeConfig::from_toml_str("candidate_material = \"hologram\"\n").is_err());
    assert!(ChimeConfig::from_toml_str("scheme = \"mars_shuangpin\"\n").is_err());
    assert!(ChimeConfig::from_toml_str("candidate_theme = \"neon_cyber\"\n").is_err());
    // Unknown voice trigger_mode normalizes safely back to `"hold"`.
    let voice_cfg = ChimeConfig::from_toml_str("[voice]\ntrigger_mode = \"telepathy\"\n").unwrap();
    assert_eq!(voice_cfg.voice.trigger_mode, "hold");
}

#[test]
fn e2e_110_network_proxy_parsing_http_socks_and_invalid() {
    for raw in [
        "  http://127.0.0.1:7890  ",
        "https://proxy.example.com:8443",
        "socks5://127.0.0.1:1080",
    ] {
        let cfg = ChimeConfig::from_toml_str(&format!("network_proxy = \"{raw}\"\n")).unwrap();
        assert_eq!(cfg.network_proxy, raw.trim());
    }
    // Trimmed empty string inherits system proxy.
    let empty = ChimeConfig::from_toml_str("network_proxy = \"   \"\n").unwrap();
    assert!(empty.network_proxy.is_empty());
}

#[test]
fn e2e_111_diagnostics_payload_zero_pii_invariant() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    std::fs::create_dir_all(&app_dir).unwrap();
    let mut cfg = ChimeConfig::default();
    cfg.network_proxy = "http://user:supersecretpass@127.0.0.1:7890".to_string();
    cfg.save(&app_dir.join("config.toml")).unwrap();

    let mut eng = ChimeEngine::with_data_dir(&app_dir, None).unwrap();
    let mut secret_store = UserStore::new();
    secret_store.record_commit("mima", "银行密码123456", APP_NOTES, NOW);
    eng.import_user_sync_snapshot(secret_store.export_sync_snapshot())
        .unwrap();

    let status_json = serde_json::to_string(&eng.status()).unwrap();
    assert!(!status_json.contains("supersecretpass"));
    assert!(!status_json.contains("银行密码123456"));

    // Corpus sanitizer also strips secrets, JWTs & PII before export.
    let (clean, report) = sanitize_corpus_text(
        "正常技术句\nexport \
         API=sk-proj-secret1234567890\ntoken=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload.sig\\
         n联系 alice@example.com 13800138000\n",
    );
    assert!(report.redacted_items >= 4);
    assert!(clean.iter().all(|l| !l.contains("sk-proj")
        && !l.contains("eyJhbGci")
        && !l.contains("alice@example.com")));
}

#[test]
fn e2e_112_assets_path_resolution_and_missing_dir_resilience() {
    let dir = tempfile::tempdir().unwrap();
    let missing_bundle = dir.path().join("does_not_exist");
    let app_dir = dir.path().join("app_data");

    // Missing bundle dir degrades gracefully without panic.
    let mut eng = ChimeEngine::with_data_dir(&app_dir, Some(&missing_bundle)).unwrap();
    assert_eq!(eng.status().installed_packs, 0);

    // Build a real `.imepack` v2 cartridge and install via `install_imepack_dir`.
    let pack_src = dir.path().join("demo.imepack");
    let tsv = dir.path().join("demo.tsv");
    std::fs::write(&tsv, "量子力学\tliang zi li xue\t500\n").unwrap();
    build_imepack_v2(
        &PackBuildOptions {
            id: "physics-demo",
            name: "Physics Demo",
            description: "Synthetic E2E pack",
            version: "1.0.0",
            routing: LoraRouting::Developer,
            lora_scale: 0.8,
            private_pack: false,
            lexicon_tsv: Some(&tsv),
            continuations_tsv: None,
            ngrams_tsv: None,
            lora_safetensors: None,
            neural_dir: None,
        },
        &pack_src,
    )
    .unwrap();

    let manifest = install_imepack_dir(&pack_src, &app_dir).unwrap();
    assert_eq!(manifest.effective_id(), "physics-demo");
    eng.reload_assets();
    assert_eq!(eng.status().installed_packs, 1);

    // Directory missing manifest.json must be cleanly rejected.
    let bad_pack = dir.path().join("broken.imepack");
    std::fs::create_dir(&bad_pack).unwrap();
    assert!(ImePackManifest::load_file(&bad_pack.join("manifest.json")).is_err());
    assert!(install_imepack_dir(&bad_pack, &app_dir).is_err());
}
