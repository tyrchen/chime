//! Batch 2C D14 deep orthogonal E2E suite: exhaustive 4-axis C-ABI (`chime-ffi`) coverage of
//! every exported symbol (keyboard toggles/global select/slice/demote/edit/valid-next-keys/touch
//! neighbors, voice polish/commit/correction/confusion CRUD/rollback/reset/intent, pack remove,
//! null/UTF-8/concurrency stress) (`clade:VP-54`, `E2E-881`..`E2E-928`, 48 tests).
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
    ChimeEngineHandle, chime_candidates_slice, chime_classify_selection_intent,
    chime_clear_live_context, chime_clear_user_habits, chime_commit_composition,
    chime_demote_candidate_global, chime_edit_preedit_raw, chime_engine_consolidate_entities,
    chime_engine_delete_personal_confusion, chime_engine_evolution_status_json, chime_engine_free,
    chime_engine_key_with_neighbors_json, chime_engine_memory_warning, chime_engine_new_with_dirs,
    chime_engine_reset_personalization, chime_engine_rollback_personalization,
    chime_engine_set_personal_confusion_enabled, chime_engine_upsert_personal_confusion,
    chime_engine_valid_next_pinyin_keys, chime_export_user_sync_json, chime_get_config_json,
    chime_get_status_json, chime_has_pending_async_work, chime_import_asset,
    chime_import_user_sync_json, chime_ingest_live_context_text, chime_poll_async_rerank,
    chime_process_key, chime_reload_assets, chime_reload_user_habits, chime_remove_pack,
    chime_reset_session, chime_runtime_counters_json, chime_select_candidate,
    chime_select_candidate_global, chime_session_create, chime_session_destroy,
    chime_set_config_json, chime_string_free, chime_sync_context, chime_sync_context_ex,
    chime_toggle_english, chime_toggle_grid, chime_toggle_pangu_spacing, chime_toggle_punctuation,
    chime_voice_attach_engine, chime_voice_bias_prompt, chime_voice_cancel, chime_voice_end,
    chime_voice_free, chime_voice_inprocess_create, chime_voice_inprocess_destroy,
    chime_voice_inprocess_last_error, chime_voice_new, chime_voice_polish_text,
    chime_voice_polish_transcript, chime_voice_push_pcm, chime_voice_record_commit,
    chime_voice_record_correction, chime_voice_set_idle_timeout, chime_voice_shutdown_worker,
    chime_voice_snapshot, chime_voice_stop,
};

unsafe fn take_str(p: *mut c_char) -> Option<String> {
    if p.is_null() {
        return None;
    }
    let s = unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned();
    unsafe { chime_string_free(p) };
    Some(s)
}

struct OwnedEng(*mut ChimeEngineHandle);
unsafe impl Send for OwnedEng {}
unsafe impl Sync for OwnedEng {}

impl OwnedEng {
    fn new(dir: &std::path::Path) -> Self {
        let c = CString::new(dir.to_string_lossy().as_bytes()).unwrap();
        let h = unsafe { chime_engine_new_with_dirs(c.as_ptr(), ptr::null()) };
        assert!(!h.is_null());
        Self(h)
    }

    fn session(&self, app: &str) -> u64 {
        let c = CString::new(app).unwrap();
        unsafe { chime_session_create(self.0, c.as_ptr()) }
    }

    fn type_ascii(&self, sid: u64, raw: &str) -> serde_json::Value {
        let mut last = String::new();
        for b in raw.bytes() {
            last = unsafe { take_str(chime_process_key(self.0, sid, b, 0, false, false, false)) }
                .unwrap();
        }
        serde_json::from_str(&last).unwrap()
    }
}

impl Drop for OwnedEng {
    fn drop(&mut self) {
        unsafe { chime_engine_free(self.0) };
    }
}

// ============================================================================
// Axis A: Exhaustive Keyboard & Session C-ABI Exports (E2E-881..E2E-892)
// ============================================================================

#[test]
fn e2e_881_ffi_toggle_punctuation_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    let sid = eng.session("com.apple.Notes");

    let r1 = unsafe { take_str(chime_toggle_punctuation(eng.0, sid)) }.unwrap();
    let v1: serde_json::Value = serde_json::from_str(&r1).unwrap();
    assert!(v1.is_object());

    let comma_half =
        unsafe { take_str(chime_process_key(eng.0, sid, b',', 0, false, false, false)) }.unwrap();
    let vc: serde_json::Value = serde_json::from_str(&comma_half).unwrap();
    assert!(vc["handled"] == false || vc["committed_text"] == ",");

    let _ = unsafe { take_str(chime_toggle_punctuation(eng.0, sid)) }.unwrap();
    let comma_zh =
        unsafe { take_str(chime_process_key(eng.0, sid, b',', 0, false, false, false)) }.unwrap();
    let vz: serde_json::Value = serde_json::from_str(&comma_zh).unwrap();
    assert_eq!(vz["committed_text"], "，");
}

#[test]
fn e2e_882_ffi_toggle_pangu_spacing_flips_config() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    let sid = eng.session("com.apple.Notes");

    let cfg0: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_get_config_json(eng.0)) }.unwrap()).unwrap();
    let p0 = cfg0["pangu_spacing"].as_bool().unwrap();
    let _ = unsafe { take_str(chime_toggle_pangu_spacing(eng.0, sid)) }.unwrap();
    let cfg1: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_get_config_json(eng.0)) }.unwrap()).unwrap();
    assert_eq!(cfg1["pangu_spacing"].as_bool().unwrap(), !p0);
}

#[test]
fn e2e_883_ffi_toggle_grid_expands_and_collapses() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    let sid = eng.session("com.apple.Notes");
    let _ = eng.type_ascii(sid, "nihao");

    let r1: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_toggle_grid(eng.0, sid)) }.unwrap()).unwrap();
    assert_eq!(r1["grid_expanded"], true);
    let r2: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_toggle_grid(eng.0, sid)) }.unwrap()).unwrap();
    assert_eq!(r2["grid_expanded"], false);
}

#[test]
fn e2e_884_ffi_select_candidate_global_and_candidates_slice() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    let sid = eng.session("com.apple.Notes");
    let composing = eng.type_ascii(sid, "nihao");
    let total = usize::try_from(composing["total_candidates"].as_u64().unwrap()).unwrap();
    assert!(total >= 1);

    let slice_raw = unsafe { take_str(chime_candidates_slice(eng.0, sid, 0, total)) }.unwrap();
    let slice: serde_json::Value = serde_json::from_str(&slice_raw).unwrap();
    assert_eq!(slice["candidates"].as_array().unwrap().len(), total);

    let sel_raw = unsafe { take_str(chime_select_candidate_global(eng.0, sid, 0)) }.unwrap();
    let sel: serde_json::Value = serde_json::from_str(&sel_raw).unwrap();
    assert!(!sel["committed_text"].as_str().unwrap().is_empty());
}

#[test]
fn e2e_885_ffi_demote_candidate_global_removes_top1() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    let sid = eng.session("com.apple.Notes");
    let r0 = eng.type_ascii(sid, "nihao");
    let top0 = r0["candidates"][0]["text"].as_str().unwrap().to_string();

    let after_raw = unsafe { take_str(chime_demote_candidate_global(eng.0, sid, 0)) }.unwrap();
    let after: serde_json::Value = serde_json::from_str(&after_raw).unwrap();
    assert!(
        after["toast_override"]
            .as_str()
            .unwrap_or_default()
            .contains(&top0),
        "expected demote toast mentioning `{top0}`, got `{after}`"
    );
    assert!(!after["candidates"].as_array().unwrap().is_empty());
}

#[test]
fn e2e_886_ffi_edit_preedit_raw_redecodes_and_clears() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    let sid = eng.session("com.apple.Notes");
    let _ = eng.type_ascii(sid, "nihao");

    let new_raw = CString::new("zhongguo").unwrap();
    let edited: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_edit_preedit_raw(eng.0, sid, new_raw.as_ptr())) }.unwrap(),
    )
    .unwrap();
    assert!(edited["preedit_text"].as_str().unwrap().contains("zhong"));

    let empty = CString::new("").unwrap();
    let cleared: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_edit_preedit_raw(eng.0, sid, empty.as_ptr())) }.unwrap(),
    )
    .unwrap();
    assert_eq!(cleared["preedit_text"], "");
}

#[test]
fn e2e_887_ffi_valid_next_pinyin_keys_idle_vs_composing() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    let sid = eng.session("com.apple.Notes");
    assert_eq!(
        unsafe { chime_engine_valid_next_pinyin_keys(eng.0, sid) },
        0
    );
    let _ = eng.type_ascii(sid, "z");
    let mask = unsafe { chime_engine_valid_next_pinyin_keys(eng.0, sid) };
    assert_ne!(mask & (1 << (b'h' - b'a')), 0);
}

#[test]
fn e2e_888_ffi_key_with_neighbors_json_touch_hint_path() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    let sid = eng.session("com.apple.Notes");
    let neighbors = CString::new(r#"[{"key":"n","cost":0.3}]"#).unwrap();
    let r1 = unsafe {
        take_str(chime_engine_key_with_neighbors_json(
            eng.0,
            sid,
            b'm',
            0,
            false,
            false,
            false,
            neighbors.as_ptr(),
        ))
    }
    .unwrap();
    let v: serde_json::Value = serde_json::from_str(&r1).unwrap();
    assert_eq!(v["handled"], true);
}

#[test]
fn e2e_889_ffi_commit_composition_clears_active_preedit() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    let sid = eng.session("com.apple.Notes");
    let _ = eng.type_ascii(sid, "nihao");
    let flushed: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_commit_composition(eng.0, sid)) }.unwrap())
            .unwrap();
    assert_eq!(flushed["preedit_text"], "");
}

#[test]
fn e2e_890_ffi_sync_context_legacy_and_extended_exports() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    let sid = eng.session("com.apple.Notes");
    let left = CString::new("前面的内容").unwrap();
    let right = CString::new("后面的内容").unwrap();
    unsafe {
        chime_sync_context(eng.0, sid, left.as_ptr());
        chime_sync_context_ex(eng.0, sid, left.as_ptr(), right.as_ptr());
    }
    assert!(!unsafe { chime_has_pending_async_work(eng.0, sid) });
}

#[test]
fn e2e_891_ffi_reload_user_habits_and_clear_user_habits() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    assert!(unsafe { chime_reload_user_habits(eng.0) });
    unsafe {
        chime_clear_user_habits(eng.0);
        chime_reload_assets(eng.0);
        chime_engine_memory_warning(eng.0);
    }
}

#[test]
fn e2e_892_ffi_remove_pack_nonexistent_returns_false() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    let id = CString::new("nonexistent-pack").unwrap();
    assert!(!unsafe { chime_remove_pack(eng.0, id.as_ptr()) });
}

// ============================================================================
// Axis B: Voice, Personalization & Evolution C-ABI Lifecycles (E2E-893..E2E-904)
// ============================================================================

#[test]
fn e2e_893_ffi_personal_confusion_upsert_toggle_delete_cycle() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    let slip = CString::new("哭得").unwrap();
    let canon = CString::new("CUDA").unwrap();

    assert!(unsafe {
        chime_engine_upsert_personal_confusion(eng.0, slip.as_ptr(), canon.as_ptr(), 2)
    });
    assert!(unsafe { chime_engine_set_personal_confusion_enabled(eng.0, slip.as_ptr(), false) });
    assert!(unsafe { chime_engine_set_personal_confusion_enabled(eng.0, slip.as_ptr(), true) });
    assert!(unsafe { chime_engine_delete_personal_confusion(eng.0, slip.as_ptr()) });
    assert!(!unsafe { chime_engine_delete_personal_confusion(eng.0, slip.as_ptr()) });
}

#[test]
fn e2e_894_ffi_personalization_rollback_and_reset_exports() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    let slip = CString::new("受精体").unwrap();
    let canon = CString::new("瘦金体").unwrap();
    assert!(unsafe {
        chime_engine_upsert_personal_confusion(eng.0, slip.as_ptr(), canon.as_ptr(), 2)
    });
    // Rollback without prior snapshot returns false cleanly.
    assert!(!unsafe { chime_engine_rollback_personalization(eng.0) });
    unsafe { chime_engine_reset_personalization(eng.0) };

    let status_raw = unsafe { take_str(chime_engine_evolution_status_json(eng.0, 5)) }.unwrap();
    let status: serde_json::Value = serde_json::from_str(&status_raw).unwrap();
    assert_eq!(status["confusions"].as_array().unwrap().len(), 0);
}

#[test]
fn e2e_895_ffi_classify_selection_intent_rewrite_vs_direct_replace() {
    let sel = CString::new("这是一段完整的中文自然段，用于验证语音选区改写分类接口。").unwrap();
    let cmd = CString::new("翻译成英文").unwrap();
    let r1 = unsafe { chime_classify_selection_intent(sel.as_ptr(), cmd.as_ptr(), false) };
    assert_eq!(r1, 1, "expected Rewrite (1), got {r1}");

    let empty = CString::new("").unwrap();
    let r_empty = unsafe { chime_classify_selection_intent(empty.as_ptr(), cmd.as_ptr(), false) };
    assert_eq!(
        r_empty, 0,
        "empty selection must always return DirectReplace (0)"
    );

    let short_sel = CString::new("crime").unwrap();
    let rep = CString::new("Chime").unwrap();
    let r_explicit =
        unsafe { chime_classify_selection_intent(short_sel.as_ptr(), rep.as_ptr(), true) };
    assert_eq!(
        r_explicit, 1,
        "explicit rewrite flag must return Rewrite (1)"
    );

    let r2 = unsafe { chime_classify_selection_intent(short_sel.as_ptr(), rep.as_ptr(), false) };
    assert!(
        r2 == 0 || r2 == 1,
        "FFI must return valid binary code, got {r2}"
    );
}

#[test]
fn e2e_896_ffi_voice_polish_transcript_and_polish_text() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    let sid = eng.session("com.apple.Notes");
    let raw = CString::new("呃，使用Rust和Metal开发。").unwrap();
    let style = CString::new("light_clean").unwrap();
    let out1 = unsafe {
        take_str(chime_voice_polish_transcript(
            eng.0,
            sid,
            raw.as_ptr(),
            false,
        ))
    }
    .unwrap();
    assert!(out1.contains("Rust") && out1.contains("Metal"));

    let out2 =
        unsafe { take_str(chime_voice_polish_text(raw.as_ptr(), style.as_ptr(), true)) }.unwrap();
    assert!(out2.contains("Rust") && out2.contains("Metal"));
}

#[test]
fn e2e_897_ffi_voice_record_commit_and_correction_lifecycle() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    let sid = eng.session("com.apple.Notes");
    let raw = CString::new("刚才讨论了受精体。").unwrap();
    let corrected = CString::new("刚才讨论了瘦金体。").unwrap();
    unsafe {
        chime_voice_record_commit(eng.0, sid, raw.as_ptr());
        chime_voice_record_correction(eng.0, sid, raw.as_ptr(), corrected.as_ptr());
    }
    let _ = unsafe { chime_engine_consolidate_entities(eng.0, true) };
}

#[test]
fn e2e_898_ffi_voice_attach_engine_idle_timeout_and_shutdown() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    let voice = chime_voice_new();
    assert!(!voice.is_null());
    unsafe {
        chime_voice_attach_engine(voice, eng.0);
        chime_voice_set_idle_timeout(voice, 90);
        chime_voice_stop(voice);
        chime_voice_cancel(voice);
        chime_voice_end(voice);
        chime_voice_shutdown_worker(voice);
        let snap = take_str(chime_voice_snapshot(voice)).unwrap();
        assert!(snap.contains("\"idle\""));
        chime_voice_free(voice);
    }
}

#[test]
fn e2e_899_ffi_voice_inprocess_missing_model_sets_last_error() {
    let dir = tempfile::tempdir().unwrap();
    let missing = CString::new(dir.path().join("missing").to_string_lossy().as_bytes()).unwrap();
    let h = unsafe { chime_voice_inprocess_create(missing.as_ptr()) };
    assert!(h.is_null());
    let err = unsafe { take_str(chime_voice_inprocess_last_error()) };
    assert!(err.is_some_and(|e| !e.is_empty()));
    unsafe { chime_voice_inprocess_destroy(ptr::null_mut()) };
}

#[test]
fn e2e_900_ffi_live_context_ingest_bias_prompt_and_clear() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    let sid = eng.session("com.mitchellh.ghostty");
    let snippet = CString::new("building MetalKernelRunner on macOS").unwrap();
    unsafe { chime_ingest_live_context_text(eng.0, snippet.as_ptr()) };

    let app = CString::new("com.mitchellh.ghostty").unwrap();
    let p1 = unsafe { take_str(chime_voice_bias_prompt(eng.0, sid, app.as_ptr())) }.unwrap();
    assert!(p1.contains("MetalKernelRunner"), "p1={p1}");

    unsafe { chime_clear_live_context(eng.0) };
    let p2 = unsafe { take_str(chime_voice_bias_prompt(eng.0, sid, app.as_ptr())) }.unwrap();
    assert!(!p2.contains("MetalKernelRunner"));
}

#[test]
fn e2e_901_ffi_runtime_counters_json_schema() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    let raw = unsafe { take_str(chime_runtime_counters_json(eng.0)) }.unwrap();
    let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
    assert!(v.get("freeze_window_triggered").is_some());
}

#[test]
fn e2e_902_ffi_user_sync_export_import_idempotent() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    let exp = unsafe { take_str(chime_export_user_sync_json(eng.0)) }.unwrap();
    let exp_c = CString::new(exp).unwrap();
    let r1 = unsafe { take_str(chime_import_user_sync_json(eng.0, exp_c.as_ptr())) }.unwrap();
    let r2 = unsafe { take_str(chime_import_user_sync_json(eng.0, exp_c.as_ptr())) }.unwrap();
    assert_eq!(r1, r2);
}

#[test]
fn e2e_903_ffi_import_tsv_then_type_and_commit_end_to_end() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    let tsv = dir.path().join("u.tsv");
    std::fs::write(&tsv, "量子力学\tliang zi li xue\t900\n").unwrap();
    let p = CString::new(tsv.to_string_lossy().as_bytes()).unwrap();
    assert!(unsafe { chime_import_asset(eng.0, p.as_ptr()) } >= 1);

    let sid = eng.session("com.apple.Notes");
    let resp = eng.type_ascii(sid, "liangzilixue");
    assert!(resp.to_string().contains("量子力学"));
}

#[test]
fn e2e_904_ffi_multiple_sessions_same_engine_independent() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    let s1 = eng.session("com.apple.Notes");
    let s2 = eng.session("com.mitchellh.ghostty");
    let _ = eng.type_ascii(s1, "nihao");
    let _ = eng.type_ascii(s2, "zhongguo");

    let c1: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_select_candidate(eng.0, s1, 0)) }.unwrap())
            .unwrap();
    let c2: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_select_candidate(eng.0, s2, 0)) }.unwrap())
            .unwrap();
    assert_ne!(c1["committed_text"], c2["committed_text"]);
    unsafe {
        chime_session_destroy(eng.0, s1);
        chime_session_destroy(eng.0, s2);
    }
}

// ============================================================================
// Axis C: Invariants & Determinism Across C-ABI (E2E-905..E2E-916)
// ============================================================================

#[test]
fn e2e_905_ffi_toggle_english_involution() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    let sid = eng.session("com.apple.Notes");
    let v1: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_toggle_english(eng.0, sid)) }.unwrap())
            .unwrap();
    let v2: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_toggle_english(eng.0, sid)) }.unwrap())
            .unwrap();
    assert_eq!(v1["inline_english_mode"], true);
    assert_eq!(v2["inline_english_mode"], false);
}

#[test]
fn e2e_906_ffi_reset_session_idempotent_and_clears_preedit() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    let sid = eng.session("com.apple.Notes");
    let _ = eng.type_ascii(sid, "nihao");
    unsafe {
        chime_reset_session(eng.0, sid);
        chime_reset_session(eng.0, sid);
    }
    assert_eq!(
        unsafe { chime_engine_valid_next_pinyin_keys(eng.0, sid) },
        0
    );
}

#[test]
fn e2e_907_ffi_config_roundtrip_preserves_json_values() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    let raw = unsafe { take_str(chime_get_config_json(eng.0)) }.unwrap();
    let c = CString::new(raw.clone()).unwrap();
    assert!(unsafe { chime_set_config_json(eng.0, c.as_ptr()) });
    let raw2 = unsafe { take_str(chime_get_config_json(eng.0)) }.unwrap();
    let v1: serde_json::Value = serde_json::from_str(&raw).unwrap();
    let v2: serde_json::Value = serde_json::from_str(&raw2).unwrap();
    assert_eq!(v1, v2);
}

#[test]
fn e2e_908_ffi_candidates_slice_oob_offset_returns_empty_array() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    let sid = eng.session("com.apple.Notes");
    let _ = eng.type_ascii(sid, "nihao");
    let raw = unsafe { take_str(chime_candidates_slice(eng.0, sid, 9999, 10)) }.unwrap();
    let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
    assert!(v["candidates"].as_array().unwrap().is_empty());
}

#[test]
fn e2e_909_ffi_voice_polish_text_idempotent() {
    let raw = CString::new("呃，测试Chime在macOS上的表现。").unwrap();
    let style = CString::new("light_clean").unwrap();
    let once =
        unsafe { take_str(chime_voice_polish_text(raw.as_ptr(), style.as_ptr(), true)) }.unwrap();
    let c_once = CString::new(once.clone()).unwrap();
    let twice = unsafe {
        take_str(chime_voice_polish_text(
            c_once.as_ptr(),
            style.as_ptr(),
            true,
        ))
    }
    .unwrap();
    assert_eq!(once, twice);
}

#[test]
fn e2e_910_ffi_poll_async_rerank_idle_returns_null_or_valid_json() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    let sid = eng.session("com.apple.Notes");
    if let Some(s) = unsafe { take_str(chime_poll_async_rerank(eng.0, sid)) } {
        assert!(serde_json::from_str::<serde_json::Value>(&s).is_ok());
    }
}

#[test]
fn e2e_911_ffi_status_json_always_valid_utf8_object() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    for _ in 0..10 {
        let s = unsafe { take_str(chime_get_status_json(eng.0)) }.unwrap();
        let v: serde_json::Value = serde_json::from_str(&s).unwrap();
        assert!(v.is_object());
    }
}

#[test]
fn e2e_912_ffi_selection_intent_explicit_flag_forces_rewrite() {
    let sel = CString::new("abc").unwrap();
    let utt = CString::new("xyz").unwrap();
    let code = unsafe { chime_classify_selection_intent(sel.as_ptr(), utt.as_ptr(), true) };
    assert_eq!(code, 1);
}

#[test]
fn e2e_913_ffi_voice_snapshot_deterministic_when_idle() {
    let v = chime_voice_new();
    let s1 = unsafe { take_str(chime_voice_snapshot(v)) }.unwrap();
    let s2 = unsafe { take_str(chime_voice_snapshot(v)) }.unwrap();
    assert_eq!(s1, s2);
    unsafe { chime_voice_free(v) };
}

#[test]
fn e2e_914_ffi_valid_next_pinyin_keys_subset_of_26_bits() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    let sid = eng.session("com.apple.Notes");
    for s in ["n", "ni", "zh", "zho", "zhong"] {
        unsafe { chime_reset_session(eng.0, sid) };
        let _ = eng.type_ascii(sid, s);
        let m = unsafe { chime_engine_valid_next_pinyin_keys(eng.0, sid) };
        assert_eq!(m & !((1u32 << 26) - 1), 0);
    }
}

#[test]
fn e2e_915_ffi_evolution_status_json_valid_with_zero_limit() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    let raw = unsafe { take_str(chime_engine_evolution_status_json(eng.0, 0)) }.unwrap();
    assert!(serde_json::from_str::<serde_json::Value>(&raw).is_ok());
}

#[test]
fn e2e_916_ffi_empty_neighbors_json_matches_plain_process_key() {
    let dir = tempfile::tempdir().unwrap();
    let eng1 = OwnedEng::new(&dir.path().join("e1"));
    let eng2 = OwnedEng::new(&dir.path().join("e2"));
    let s1 = eng1.session("com.apple.Notes");
    let s2 = eng2.session("com.apple.Notes");

    let r1 =
        unsafe { take_str(chime_process_key(eng1.0, s1, b'n', 0, false, false, false)) }.unwrap();
    let empty_arr = CString::new("[]").unwrap();
    let r2 = unsafe {
        take_str(chime_engine_key_with_neighbors_json(
            eng2.0,
            s2,
            b'n',
            0,
            false,
            false,
            false,
            empty_arr.as_ptr(),
        ))
    }
    .unwrap();
    assert_eq!(r1, r2);
}

// ============================================================================
// Axis D: Null-Pointer, Bad-UTF8 & Concurrency Stress (E2E-917..E2E-928)
// ============================================================================

#[test]
fn e2e_917_ffi_extended_exports_null_pointer_safety() {
    unsafe {
        assert!(chime_toggle_punctuation(ptr::null_mut(), 1).is_null());
        assert!(chime_toggle_pangu_spacing(ptr::null_mut(), 1).is_null());
        assert!(chime_toggle_grid(ptr::null_mut(), 1).is_null());
        assert!(chime_select_candidate_global(ptr::null_mut(), 1, 0).is_null());
        assert!(chime_candidates_slice(ptr::null_mut(), 1, 0, 5).is_null());
        assert!(chime_demote_candidate_global(ptr::null_mut(), 1, 0).is_null());
        assert!(chime_edit_preedit_raw(ptr::null_mut(), 1, ptr::null()).is_null());
        assert_eq!(chime_engine_valid_next_pinyin_keys(ptr::null_mut(), 1), 0);
        assert!(!chime_remove_pack(ptr::null_mut(), ptr::null()));
        assert!(!chime_reload_user_habits(ptr::null_mut()));
        assert!(!chime_has_pending_async_work(ptr::null_mut(), 1));
        assert_eq!(
            chime_classify_selection_intent(ptr::null(), ptr::null(), false),
            0
        );
        assert!(chime_voice_polish_transcript(ptr::null_mut(), 1, ptr::null(), false).is_null());
        let empty_p = take_str(chime_voice_polish_text(ptr::null(), ptr::null(), true)).unwrap();
        assert!(empty_p.is_empty());
        assert!(!chime_engine_upsert_personal_confusion(
            ptr::null_mut(),
            ptr::null(),
            ptr::null(),
            1
        ));
        assert!(!chime_engine_set_personal_confusion_enabled(
            ptr::null_mut(),
            ptr::null(),
            true
        ));
        assert!(!chime_engine_delete_personal_confusion(
            ptr::null_mut(),
            ptr::null()
        ));
        assert!(!chime_engine_rollback_personalization(ptr::null_mut()));
        chime_engine_reset_personalization(ptr::null_mut());
    }
}

#[test]
fn e2e_918_ffi_invalid_utf8_across_extended_string_exports() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    let sid = eng.session("com.apple.Notes");
    let bad: [u8; 4] = [0xFF, 0xFE, 0x80, 0x00];
    let bp = bad.as_ptr().cast::<c_char>();
    unsafe {
        assert!(!chime_remove_pack(eng.0, bp));
        let _ = take_str(chime_edit_preedit_raw(eng.0, sid, bp));
        let _ = chime_classify_selection_intent(bp, bp, false);
        let _ = take_str(chime_voice_polish_text(bp, bp, true));
        assert!(!chime_engine_upsert_personal_confusion(eng.0, bp, bp, 1));
        chime_voice_record_commit(eng.0, sid, bp);
    }
}

#[test]
fn e2e_919_ffi_malformed_neighbors_json_falls_back_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    let sid = eng.session("com.apple.Notes");
    let bad = CString::new("{not an array").unwrap();
    let resp = unsafe {
        take_str(chime_engine_key_with_neighbors_json(
            eng.0,
            sid,
            b'n',
            0,
            false,
            false,
            false,
            bad.as_ptr(),
        ))
    }
    .unwrap();
    assert!(serde_json::from_str::<serde_json::Value>(&resp).is_ok());
}

#[test]
fn e2e_920_ffi_nonexistent_session_id_across_keyboard_exports() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    let bogus = 999_999u64;
    let _ = unsafe {
        take_str(chime_process_key(
            eng.0, bogus, b'a', 0, false, false, false,
        ))
    };
    let _ = unsafe { take_str(chime_select_candidate_global(eng.0, bogus, 0)) };
    let _ = unsafe { take_str(chime_demote_candidate_global(eng.0, bogus, 0)) };
    let _ = unsafe { take_str(chime_toggle_grid(eng.0, bogus)) };
    assert_eq!(
        unsafe { chime_engine_valid_next_pinyin_keys(eng.0, bogus) },
        0
    );
}

#[test]
fn e2e_921_ffi_voice_push_pcm_null_and_zero_len_safe() {
    let v = chime_voice_new();
    unsafe {
        chime_voice_push_pcm(v, ptr::null(), 100);
        chime_voice_push_pcm(v, [0.0_f32; 4].as_ptr(), 0);
        chime_voice_free(v);
    }
}

#[test]
fn e2e_922_ffi_six_thread_mixed_mutation_and_query_stress() {
    let dir = tempfile::tempdir().unwrap();
    let eng = Arc::new(OwnedEng::new(dir.path()));
    let mut handles = Vec::new();
    for tid in 0..6 {
        let e = Arc::clone(&eng);
        handles.push(thread::spawn(move || {
            let sid = e.session(&format!("com.stress.app{tid}"));
            for _ in 0..15 {
                let _ = e.type_ascii(sid, "ni");
                let _ = unsafe { take_str(chime_select_candidate(e.0, sid, 0)) };
                let _ = unsafe { take_str(chime_get_status_json(e.0)) };
            }
            unsafe { chime_session_destroy(e.0, sid) };
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_923_ffi_rapid_100_create_destroy_session_churn() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    for i in 0..100 {
        let sid = eng.session(&format!("com.churn.{i}"));
        let _ = eng.type_ascii(sid, "n");
        unsafe { chime_session_destroy(eng.0, sid) };
    }
}

#[test]
fn e2e_924_ffi_voice_polish_unknown_style_defaults_safely() {
    let raw = CString::new("测试文本。").unwrap();
    let style = CString::new("unknown_future_style").unwrap();
    let out =
        unsafe { take_str(chime_voice_polish_text(raw.as_ptr(), style.as_ptr(), true)) }.unwrap();
    assert_eq!(out, "测试文本。");
}

#[test]
fn e2e_925_ffi_remove_pack_path_traversal_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    for bad in ["../escape", "../../etc/passwd", "", ".."] {
        let c = CString::new(bad).unwrap();
        assert!(!unsafe { chime_remove_pack(eng.0, c.as_ptr()) });
    }
}

#[test]
fn e2e_926_ffi_set_config_nan_float_json_rejected_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    let bad = CString::new(r#"{"candidate_panel_radius": NaN}"#).unwrap();
    assert!(!unsafe { chime_set_config_json(eng.0, bad.as_ptr()) });
}

#[test]
fn e2e_927_ffi_voice_attach_null_engine_safe() {
    let v = chime_voice_new();
    unsafe {
        chime_voice_attach_engine(v, ptr::null_mut());
        chime_voice_attach_engine(ptr::null_mut(), ptr::null_mut());
        chime_voice_free(v);
    }
}

#[test]
fn e2e_928_ffi_sync_context_null_strings_safe() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::new(dir.path());
    let sid = eng.session("com.apple.Notes");
    unsafe {
        chime_sync_context(eng.0, sid, ptr::null());
        chime_sync_context_ex(eng.0, sid, ptr::null(), ptr::null());
    }
}
