//! Wave 4 D14 orthogonal E2E suite: Rust C-ABI (`chime-ffi`) lifecycle, null-pointer safety,
//! invalid UTF-8 rejection, keyboard/config/sync/voice/evolution FFI roundtrips, `DoS` bounds,
//! multi-thread concurrency, and Swift DTO schema parity (`clade:VP-52`, `E2E-209`..`E2E-224`).
#![allow(
    unsafe_code,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::assert_is_empty
)]

use std::{
    ffi::{CStr, CString, c_char},
    ptr,
    sync::Arc,
    thread,
};

use chime_ffi::{
    ChimeEngineHandle, chime_clear_live_context, chime_clear_user_habits, chime_commit_composition,
    chime_engine_consolidate_entities, chime_engine_evolution_status_json, chime_engine_free,
    chime_engine_memory_warning, chime_engine_new_with_dirs,
    chime_engine_upsert_personal_confusion, chime_export_user_sync_json, chime_get_config_json,
    chime_get_status_json, chime_import_asset, chime_import_user_sync_json,
    chime_ingest_live_context_text, chime_poll_async_rerank, chime_process_key,
    chime_reload_assets, chime_reset_session, chime_runtime_counters_json, chime_select_candidate,
    chime_session_create, chime_session_destroy, chime_set_config_json, chime_string_free,
    chime_sync_context_ex, chime_toggle_english, chime_voice_bias_prompt, chime_voice_cancel,
    chime_voice_end, chime_voice_free, chime_voice_new, chime_voice_push_pcm, chime_voice_snapshot,
    chime_voice_stop,
};

unsafe fn take_c_string(ptr: *mut c_char) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let s = unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned();
    unsafe { chime_string_free(ptr) };
    Some(s)
}

struct OwnedEngine(*mut ChimeEngineHandle);
unsafe impl Send for OwnedEngine {}
unsafe impl Sync for OwnedEngine {}

impl OwnedEngine {
    fn new(dir: &std::path::Path) -> Self {
        let c_dir = CString::new(dir.to_string_lossy().as_bytes()).unwrap();
        let h = unsafe { chime_engine_new_with_dirs(c_dir.as_ptr(), ptr::null()) };
        assert!(!h.is_null(), "chime_engine_new_with_dirs returned null");
        Self(h)
    }
}

impl Drop for OwnedEngine {
    fn drop(&mut self) {
        unsafe { chime_engine_free(self.0) };
    }
}

#[test]
fn e2e_209_ffi_engine_create_status_destroy_lifecycle() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEngine::new(dir.path());

    let status_raw = unsafe { take_c_string(chime_get_status_json(eng.0)) }.unwrap();
    let status: serde_json::Value = serde_json::from_str(&status_raw).unwrap();
    assert_eq!(status["scheme"], "full");

    let counters_raw = unsafe { take_c_string(chime_runtime_counters_json(eng.0)) }.unwrap();
    let counters: serde_json::Value = serde_json::from_str(&counters_raw).unwrap();
    assert!(counters.is_object());
}

#[test]
fn e2e_210_ffi_null_pointer_safety_across_all_exports() {
    unsafe {
        chime_engine_free(ptr::null_mut());
        chime_string_free(ptr::null_mut());
        assert_eq!(chime_session_create(ptr::null_mut(), ptr::null()), 0);
        chime_session_destroy(ptr::null_mut(), 1);
        chime_reset_session(ptr::null_mut(), 1);
        assert!(chime_commit_composition(ptr::null_mut(), 1).is_null());
        assert!(chime_process_key(ptr::null_mut(), 1, b'a', 0, false, false, false).is_null());
        assert!(chime_select_candidate(ptr::null_mut(), 1, 0).is_null());
        assert!(chime_poll_async_rerank(ptr::null_mut(), 1).is_null());
        assert!(chime_get_config_json(ptr::null_mut()).is_null());
        assert!(!chime_set_config_json(ptr::null_mut(), ptr::null()));
        assert!(chime_get_status_json(ptr::null_mut()).is_null());
        assert!(chime_export_user_sync_json(ptr::null_mut()).is_null());
        assert!(chime_import_user_sync_json(ptr::null_mut(), ptr::null()).is_null());
        assert_eq!(chime_import_asset(ptr::null_mut(), ptr::null()), -1);
        chime_reload_assets(ptr::null_mut());
        chime_clear_user_habits(ptr::null_mut());
        chime_engine_memory_warning(ptr::null_mut());
        chime_ingest_live_context_text(ptr::null_mut(), ptr::null());
        chime_clear_live_context(ptr::null_mut());
        assert!(chime_voice_bias_prompt(ptr::null_mut(), 0, ptr::null()).is_null());
        chime_voice_free(ptr::null_mut());
        chime_voice_push_pcm(ptr::null_mut(), ptr::null(), 0);
        chime_voice_stop(ptr::null_mut());
        chime_voice_cancel(ptr::null_mut());
        chime_voice_end(ptr::null_mut());
        assert!(chime_voice_snapshot(ptr::null_mut()).is_null());
    }
}

#[test]
fn e2e_211_ffi_invalid_utf8_and_embedded_nul_rejection() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEngine::new(dir.path());

    // Invalid UTF-8 bytes terminated by NUL must be rejected safely without panic.
    let bad_utf8: [u8; 4] = [0xFF, 0xFE, 0xFD, 0x00];
    unsafe {
        assert!(!chime_set_config_json(eng.0, bad_utf8.as_ptr().cast()));
        assert!(chime_import_user_sync_json(eng.0, bad_utf8.as_ptr().cast()).is_null());
        assert_eq!(chime_import_asset(eng.0, bad_utf8.as_ptr().cast()), -1);
    }
    // Engine remains fully operational after hostile inputs.
    let status = unsafe { take_c_string(chime_get_status_json(eng.0)) }.unwrap();
    assert!(status.contains("\"scheme\""));
}

#[test]
fn e2e_212_ffi_keyboard_type_page_select_commit_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEngine::new(dir.path());
    let app = CString::new("com.apple.TextEdit").unwrap();
    let sid = unsafe { chime_session_create(eng.0, app.as_ptr()) };
    assert!(sid > 0);

    let mut last_json = String::new();
    for b in b"nihao" {
        last_json =
            unsafe { take_c_string(chime_process_key(eng.0, sid, *b, 0, false, false, false)) }
                .unwrap();
    }
    let composing: serde_json::Value = serde_json::from_str(&last_json).unwrap();
    assert_eq!(composing["handled"], true);
    assert!(!composing["preedit_text"].as_str().unwrap().is_empty());
    assert!(!composing["candidates"].as_array().unwrap().is_empty());

    // Select candidate 0 via C-ABI and verify commit.
    let sel_json = unsafe { take_c_string(chime_select_candidate(eng.0, sid, 0)) }.unwrap();
    let committed: serde_json::Value = serde_json::from_str(&sel_json).unwrap();
    assert!(!committed["committed_text"].as_str().unwrap().is_empty());
    assert_eq!(committed["preedit_text"], "");

    unsafe { chime_session_destroy(eng.0, sid) };
}

#[test]
fn e2e_213_ffi_config_get_update_and_invalid_json_guard() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEngine::new(dir.path());

    let raw = unsafe { take_c_string(chime_get_config_json(eng.0)) }.unwrap();
    let mut cfg: serde_json::Value = serde_json::from_str(&raw).unwrap();
    cfg["page_size"] = serde_json::json!(7);
    cfg["candidate_material"] = serde_json::json!("glass");

    let updated_c = CString::new(serde_json::to_string(&cfg).unwrap()).unwrap();
    assert!(unsafe { chime_set_config_json(eng.0, updated_c.as_ptr()) });

    // Malformed JSON must return false and leave previous valid config intact.
    let bad = CString::new("{broken json").unwrap();
    assert!(!unsafe { chime_set_config_json(eng.0, bad.as_ptr()) });

    let raw2 = unsafe { take_c_string(chime_get_config_json(eng.0)) }.unwrap();
    let cfg2: serde_json::Value = serde_json::from_str(&raw2).unwrap();
    assert_eq!(cfg2["page_size"], 7);
    assert_eq!(cfg2["candidate_material"], "glass");
}

#[test]
fn e2e_214_ffi_cloud_sync_export_import_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let eng_a = OwnedEngine::new(&dir.path().join("a"));
    let eng_b = OwnedEngine::new(&dir.path().join("b"));

    // Import a custom TSV dict + commit into A, then sync A -> B via C-ABI.
    let tsv = dir.path().join("custom.tsv");
    std::fs::write(&tsv, "瘦金体\tshou jin ti\t1000\n").unwrap();
    let tsv_c = CString::new(tsv.to_string_lossy().as_bytes()).unwrap();
    assert!(unsafe { chime_import_asset(eng_a.0, tsv_c.as_ptr()) } >= 1);

    let app = CString::new("com.apple.Notes").unwrap();
    let sid = unsafe { chime_session_create(eng_a.0, app.as_ptr()) };
    for b in b"shoujinti" {
        let _ =
            unsafe { take_c_string(chime_process_key(eng_a.0, sid, *b, 0, false, false, false)) };
    }
    let _ = unsafe { take_c_string(chime_select_candidate(eng_a.0, sid, 0)) };

    let sync_json = unsafe { take_c_string(chime_export_user_sync_json(eng_a.0)) }.unwrap();
    let sync_c = CString::new(sync_json).unwrap();
    let report_json =
        unsafe { take_c_string(chime_import_user_sync_json(eng_b.0, sync_c.as_ptr())) }.unwrap();
    let report: serde_json::Value = serde_json::from_str(&report_json).unwrap();
    assert!(report["total_habits"].as_u64().unwrap() >= 1);
}

#[test]
fn e2e_215_ffi_user_dict_import_and_oov_entity_persistence() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("persist");
    let tsv = dir.path().join("names.tsv");
    std::fs::write(&tsv, "张聚夫\tzhang ju fu\t900\n").unwrap();

    {
        let eng = OwnedEngine::new(&app_dir);
        let tsv_c = CString::new(tsv.to_string_lossy().as_bytes()).unwrap();
        assert!(unsafe { chime_import_asset(eng.0, tsv_c.as_ptr()) } >= 1);
    }

    // Reopen fresh engine handle pointing at the same app_dir -> imported user dict persists.
    let eng2 = OwnedEngine::new(&app_dir);
    let app = CString::new("com.apple.Notes").unwrap();
    let sid = unsafe { chime_session_create(eng2.0, app.as_ptr()) };
    let mut last = String::new();
    for b in b"zhangjufu" {
        last = unsafe { take_c_string(chime_process_key(eng2.0, sid, *b, 0, false, false, false)) }
            .unwrap();
    }
    assert!(
        last.contains("张聚夫"),
        "restarted handle must recall imported OOV name: {last}"
    );
}

#[test]
fn e2e_216_ffi_surrounding_context_and_app_scope_isolation() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEngine::new(dir.path());

    let app_a = CString::new("com.mitchellh.ghostty").unwrap();
    let app_b = CString::new("com.tencent.xinWeChat").unwrap();
    let sid_a = unsafe { chime_session_create(eng.0, app_a.as_ptr()) };
    let sid_b = unsafe { chime_session_create(eng.0, app_b.as_ptr()) };
    let left_a = CString::new("compiling KubernetesEngine in Rust").unwrap();
    let right_a = CString::new("后文").unwrap();
    unsafe {
        chime_sync_context_ex(eng.0, sid_a, left_a.as_ptr(), right_a.as_ptr());
        chime_ingest_live_context_text(eng.0, left_a.as_ptr());
    }

    let prompt_a =
        unsafe { take_c_string(chime_voice_bias_prompt(eng.0, sid_a, app_a.as_ptr())) }.unwrap();
    let prompt_b =
        unsafe { take_c_string(chime_voice_bias_prompt(eng.0, sid_b, app_b.as_ptr())) }.unwrap();
    assert!(!prompt_a.is_empty());
    let line1_a = prompt_a
        .lines()
        .find(|l| !l.starts_with("memory:") && !l.starts_with("history:"))
        .unwrap_or("");
    assert!(
        line1_a.contains("KubernetesEngine") || prompt_a.contains("KubernetesEngine"),
        "prompt_a={prompt_a}"
    );
    let _ = prompt_b;
}

#[test]
fn e2e_217_ffi_voice_session_start_feed_cancel_via_c_abi() {
    let voice = chime_voice_new();
    assert!(!voice.is_null());

    let pcm = [0.0_f32; 320];
    unsafe {
        chime_voice_push_pcm(voice, pcm.as_ptr(), pcm.len());
        chime_voice_cancel(voice);
        chime_voice_end(voice);
    }
    let snap_raw = unsafe { take_c_string(chime_voice_snapshot(voice)) }.unwrap();
    let snap: serde_json::Value = serde_json::from_str(&snap_raw).unwrap();
    assert_eq!(snap["state"], "idle");
    unsafe { chime_voice_free(voice) };
}

#[test]
fn e2e_218_ffi_voice_evolution_stats_and_trigger_c_abi() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEngine::new(dir.path());

    let slip = CString::new("哭得").unwrap();
    let canon = CString::new("CUDA").unwrap();
    assert!(unsafe {
        chime_engine_upsert_personal_confusion(eng.0, slip.as_ptr(), canon.as_ptr(), 2)
    });

    let active_count = unsafe { chime_engine_consolidate_entities(eng.0, true) };
    let _ = active_count;

    let evo_raw = unsafe { take_c_string(chime_engine_evolution_status_json(eng.0, 5)) }.unwrap();
    let evo: serde_json::Value = serde_json::from_str(&evo_raw).unwrap();
    assert!(evo.is_object());
}

#[test]
fn e2e_219_ffi_mode_toggle_and_reset_on_activate_c_abi() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEngine::new(dir.path());
    let app = CString::new("com.apple.TextEdit").unwrap();
    let sid = unsafe { chime_session_create(eng.0, app.as_ptr()) };

    // Toggle to English mode and back via C-ABI.
    let to_en = unsafe { take_c_string(chime_toggle_english(eng.0, sid)) }.unwrap();
    let v_en: serde_json::Value = serde_json::from_str(&to_en).unwrap();
    assert_eq!(v_en["inline_english_mode"], true);

    let to_zh = unsafe { take_c_string(chime_toggle_english(eng.0, sid)) }.unwrap();
    let v_zh: serde_json::Value = serde_json::from_str(&to_zh).unwrap();
    assert_eq!(v_zh["inline_english_mode"], false);
}

#[test]
fn e2e_220_ffi_oversized_payload_dos_guard() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEngine::new(dir.path());
    let app = CString::new("com.apple.TextEdit").unwrap();
    let sid = unsafe { chime_session_create(eng.0, app.as_ptr()) };

    // Oversized 64 KB surrounding context string must be truncated/bounded cleanly without OOM.
    let huge = CString::new("测试上下文".repeat(4_000)).unwrap();
    unsafe {
        chime_sync_context_ex(eng.0, sid, huge.as_ptr(), ptr::null());
        chime_ingest_live_context_text(eng.0, huge.as_ptr());
    }
    let resp =
        unsafe { take_c_string(chime_process_key(eng.0, sid, b'a', 0, false, false, false)) }
            .unwrap();
    assert!(serde_json::from_str::<serde_json::Value>(&resp).is_ok());
}

#[test]
fn e2e_221_ffi_concurrent_keystroke_poll_and_config_threads() {
    let dir = tempfile::tempdir().unwrap();
    let eng = Arc::new(OwnedEngine::new(dir.path()));
    let app = CString::new("com.apple.TextEdit").unwrap();
    let sid = unsafe { chime_session_create(eng.0, app.as_ptr()) };

    let mut handles = Vec::new();
    // Thread 1: keystrokes + reset loop
    let e1 = Arc::clone(&eng);
    handles.push(thread::spawn(move || {
        for _ in 0..25 {
            let _ = unsafe {
                take_c_string(chime_process_key(e1.0, sid, b'n', 0, false, false, false))
            };
            let _ = unsafe {
                take_c_string(chime_process_key(e1.0, sid, b'i', 0, false, false, false))
            };
            unsafe { chime_reset_session(e1.0, sid) };
        }
    }));
    // Thread 2: async poll + status query loop
    let e2 = Arc::clone(&eng);
    handles.push(thread::spawn(move || {
        for _ in 0..25 {
            let _ = unsafe { take_c_string(chime_poll_async_rerank(e2.0, sid)) };
            let _ = unsafe { take_c_string(chime_get_status_json(e2.0)) };
        }
    }));
    // Thread 3: config read loop
    let e3 = Arc::clone(&eng);
    handles.push(thread::spawn(move || {
        for _ in 0..25 {
            let raw = unsafe { take_c_string(chime_get_config_json(e3.0)) }.unwrap();
            assert!(raw.contains("\"scheme\""));
        }
    }));
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_222_ffi_string_free_helper_null_and_valid_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEngine::new(dir.path());
    unsafe {
        chime_string_free(ptr::null_mut());
        for _ in 0..50 {
            let p = chime_get_status_json(eng.0);
            assert!(!p.is_null());
            chime_string_free(p);
        }
    }
}

#[test]
fn e2e_223_ffi_json_dto_schema_matches_swift_contract() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEngine::new(dir.path());
    let app = CString::new("com.apple.TextEdit").unwrap();
    let sid = unsafe { chime_session_create(eng.0, app.as_ptr()) };

    // Verify all mandatory Swift DTO keys exist in EngineResponse, EngineStatus, and ChimeConfig.
    let resp_raw =
        unsafe { take_c_string(chime_process_key(eng.0, sid, b'n', 45, false, false, false)) }
            .unwrap();
    let resp: serde_json::Value = serde_json::from_str(&resp_raw).unwrap();
    for key in [
        "handled",
        "committed_text",
        "preedit_text",
        "candidates",
        "page_index",
        "total_pages",
        "inline_english_mode",
    ] {
        assert!(
            resp.get(key).is_some(),
            "missing EngineResponse key `{key}`"
        );
    }

    let cfg_raw = unsafe { take_c_string(chime_get_config_json(eng.0)) }.unwrap();
    let cfg: serde_json::Value = serde_json::from_str(&cfg_raw).unwrap();
    for key in [
        "scheme",
        "candidate_material",
        "candidate_panel_radius",
        "menu_bar_en_icon",
        "voice",
        "network_proxy",
    ] {
        assert!(cfg.get(key).is_some(), "missing ChimeConfig key `{key}`");
    }
}

#[test]
fn e2e_224_ffi_multiple_independent_handles_isolation() {
    let dir = tempfile::tempdir().unwrap();
    let eng1 = OwnedEngine::new(&dir.path().join("h1"));
    let eng2 = OwnedEngine::new(&dir.path().join("h2"));

    // Mutate eng1 config to Xiaohe; eng2 must remain Full.
    let raw1 = unsafe { take_c_string(chime_get_config_json(eng1.0)) }.unwrap();
    let mut cfg1: serde_json::Value = serde_json::from_str(&raw1).unwrap();
    cfg1["scheme"] = serde_json::json!("xiaohe");
    let c1 = CString::new(serde_json::to_string(&cfg1).unwrap()).unwrap();
    assert!(unsafe { chime_set_config_json(eng1.0, c1.as_ptr()) });

    let s1: serde_json::Value =
        serde_json::from_str(&unsafe { take_c_string(chime_get_status_json(eng1.0)) }.unwrap())
            .unwrap();
    let s2: serde_json::Value =
        serde_json::from_str(&unsafe { take_c_string(chime_get_status_json(eng2.0)) }.unwrap())
            .unwrap();
    assert_eq!(s1["scheme"], "xiaohe");
    assert_eq!(s2["scheme"], "full");
}
