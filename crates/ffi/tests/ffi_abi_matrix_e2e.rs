//! Batch 3D Part 1 — D14 C-ABI (`chime-ffi`) Combinatorial Matrix & Torture E2E Suite
//! (`clade:VP-55`, `E2E-1857`..`E2E-1920`, 64 orthogonal tests across 4 axes:
//! - Axis E (`e2e_1857`..`e2e_1872`): Combinatorial / Pairwise Feature-Flag & Mode Interaction
//!   Matrix
//! - Axis F (`e2e_1873`..`e2e_1888`): Full Multi-Stage Lifecycle, Persistence & Recovery Closure
//! - Axis G (`e2e_1889`..`e2e_1904`): Differential, Algebraic & Metamorphic Oracle Verification
//! - Axis H (`e2e_1905`..`e2e_1920`): Fault Injection, Hostile Inputs, ABI Safety & Concurrency
//!   Torture).
#![allow(
    unsafe_code,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::assert_is_empty
)]

use std::{
    ffi::{CStr, CString, c_char, c_void},
    ptr,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
};

use chime_core::{ChimeConfig, ChimeEngine, KeyEvent, UserSyncSnapshot};
use chime_ffi::{
    ChimeEngineHandle, ChimeVoiceHandle, chime_candidates_slice, chime_classify_selection_intent,
    chime_clear_live_context, chime_clear_user_habits, chime_commit_composition,
    chime_demote_candidate_global, chime_edit_preedit_raw, chime_engine_consolidate_entities,
    chime_engine_delete_personal_confusion, chime_engine_evolution_status_json, chime_engine_free,
    chime_engine_key_with_neighbors_json, chime_engine_memory_warning, chime_engine_new,
    chime_engine_new_with_dirs, chime_engine_reset_personalization,
    chime_engine_rollback_personalization, chime_engine_run_nightly_evolution_json,
    chime_engine_set_personal_confusion_enabled, chime_engine_upsert_personal_confusion,
    chime_engine_valid_next_pinyin_keys, chime_export_user_sync_json, chime_get_config_json,
    chime_get_status_json, chime_has_pending_async_work, chime_import_asset,
    chime_import_user_sync_json, chime_ingest_live_context_text, chime_poll_async_rerank,
    chime_process_key, chime_register_async_wake_callback, chime_reload_assets,
    chime_reload_user_habits, chime_remove_pack, chime_reset_session, chime_runtime_counters_json,
    chime_select_candidate, chime_select_candidate_global, chime_session_create,
    chime_session_destroy, chime_session_rescore_guided, chime_set_config_json, chime_string_free,
    chime_sync_context, chime_sync_context_ex, chime_toggle_english, chime_toggle_grid,
    chime_toggle_pangu_spacing, chime_toggle_punctuation, chime_voice_attach_engine,
    chime_voice_bias_prompt, chime_voice_cancel, chime_voice_end, chime_voice_free,
    chime_voice_inprocess_create, chime_voice_inprocess_destroy, chime_voice_inprocess_flush,
    chime_voice_inprocess_last_error, chime_voice_inprocess_push_pcm, chime_voice_inprocess_reset,
    chime_voice_inprocess_set_cpu_mode, chime_voice_new, chime_voice_polish_text,
    chime_voice_polish_transcript, chime_voice_push_pcm, chime_voice_record_commit,
    chime_voice_record_correction, chime_voice_record_debug_event, chime_voice_set_idle_timeout,
    chime_voice_shutdown_worker, chime_voice_snapshot, chime_voice_start, chime_voice_stop,
};
use chime_voice::VoiceOutputStyle;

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
    fn in_memory() -> Self {
        let h = chime_engine_new();
        assert!(!h.is_null(), "chime_engine_new returned null");
        Self(h)
    }

    fn with_dir(dir: &std::path::Path) -> Self {
        let c = CString::new(dir.to_string_lossy().as_bytes()).unwrap();
        let h = unsafe { chime_engine_new_with_dirs(c.as_ptr(), ptr::null()) };
        assert!(!h.is_null(), "chime_engine_new_with_dirs returned null");
        Self(h)
    }

    fn session(&self, app: &str) -> u64 {
        let c = CString::new(app).unwrap();
        let sid = unsafe { chime_session_create(self.0, c.as_ptr()) };
        assert_ne!(sid, 0);
        sid
    }

    fn type_ascii(&self, sid: u64, raw: &str) -> serde_json::Value {
        let mut last = String::new();
        for b in raw.bytes() {
            last = unsafe { take_str(chime_process_key(self.0, sid, b, 0, false, false, false)) }
                .unwrap();
        }
        serde_json::from_str(&last).unwrap()
    }

    fn get_config(&self) -> serde_json::Value {
        let raw = unsafe { take_str(chime_get_config_json(self.0)) }.unwrap();
        serde_json::from_str(&raw).unwrap()
    }

    fn set_config(&self, cfg: &serde_json::Value) -> bool {
        let c = CString::new(serde_json::to_string(cfg).unwrap()).unwrap();
        unsafe { chime_set_config_json(self.0, c.as_ptr()) }
    }

    fn status(&self) -> serde_json::Value {
        let raw = unsafe { take_str(chime_get_status_json(self.0)) }.unwrap();
        serde_json::from_str(&raw).unwrap()
    }
}

impl Drop for OwnedEng {
    fn drop(&mut self) {
        unsafe { chime_engine_free(self.0) };
    }
}

struct OwnedVoice(*mut ChimeVoiceHandle);
unsafe impl Send for OwnedVoice {}
unsafe impl Sync for OwnedVoice {}

impl OwnedVoice {
    fn new() -> Self {
        let v = chime_voice_new();
        assert!(!v.is_null());
        Self(v)
    }
}

impl Drop for OwnedVoice {
    fn drop(&mut self) {
        unsafe { chime_voice_free(self.0) };
    }
}

// ============================================================================
// Axis E: Combinatorial / Pairwise Feature-Flag & Mode Interaction Matrix
// (E2E-1857..E2E-1872)
// ============================================================================

#[test]
fn e2e_1857_ffi_scheme_matrix_full_xiaohe_ziranma_double_pinyin() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session("com.apple.Notes");

    for (scheme, seq) in [("full", "nihao"), ("xiaohe", "nihc"), ("ziranma", "nihc")] {
        let mut cfg = eng.get_config();
        cfg["scheme"] = serde_json::json!(scheme);
        assert!(eng.set_config(&cfg), "failed to set scheme `{scheme}`");
        assert_eq!(eng.status()["scheme"], scheme);

        unsafe { chime_reset_session(eng.0, sid) };
        let resp = eng.type_ascii(sid, seq);
        assert_eq!(resp["handled"], true);
        assert!(
            !resp["candidates"].as_array().unwrap().is_empty(),
            "no candidates for scheme `{scheme}`"
        );
    }
}

#[test]
fn e2e_1858_ffi_fuzzy_pinyin_and_variant_config_matrix() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session("com.apple.TextEdit");

    let mut cfg = eng.get_config();
    if let Some(fuzzy) = cfg.get_mut("fuzzy").and_then(|v| v.as_object_mut()) {
        for (_, val) in fuzzy.iter_mut() {
            if val.is_boolean() {
                *val = serde_json::json!(true);
            }
        }
    }
    cfg["page_size"] = serde_json::json!(9);
    assert!(eng.set_config(&cfg));

    let reloaded = eng.get_config();
    assert_eq!(reloaded["page_size"], 9);

    let resp = eng.type_ascii(sid, "zongguo");
    assert_eq!(resp["handled"], true);
    assert!(!resp["candidates"].as_array().unwrap().is_empty());
}

#[test]
fn e2e_1859_ffi_key_event_modifier_flag_matrix_shift_cmd_secure() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session("com.apple.Terminal");

    // Command/Ctrl shortcut must pass through unhandled.
    let cmd_r: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_process_key(eng.0, sid, b'c', 8, false, true, false)) }.unwrap(),
    )
    .unwrap();
    assert_eq!(cmd_r["handled"], false);

    // Secure input (password field) must pass through unhandled.
    let sec_r: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_process_key(eng.0, sid, b'a', 0, false, false, true)) }.unwrap(),
    )
    .unwrap();
    assert_eq!(sec_r["handled"], false);

    // Both cmd + secure -> unhandled.
    let both_r: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_process_key(eng.0, sid, b'v', 9, true, true, true)) }.unwrap(),
    )
    .unwrap();
    assert_eq!(both_r["handled"], false);

    // Normal lowercase handled.
    let norm_r: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_process_key(eng.0, sid, b'n', 45, false, false, false)) }.unwrap(),
    )
    .unwrap();
    assert_eq!(norm_r["handled"], true);
}

#[test]
fn e2e_1860_ffi_touch_neighbors_json_char_byte_cost_and_cap_matrix() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session("app.tyrchen.chime.ios");

    // Mix valid char keys, uppercase char keys, ASCII byte keys, negative cost (ignored),
    // invalid multi-char key (ignored), and >3 items (capped at 3).
    let mixed = CString::new(
        r#"[
            {"key":"N","cost":0.15},
            {"key":105,"cost":0.30},
            {"key":"bad","cost":0.10},
            {"key":"b","cost":-1.0},
            {"key":"h","cost":0.45},
            {"key":"j","cost":0.60}
        ]"#,
    )
    .unwrap();
    let r1: serde_json::Value = serde_json::from_str(
        &unsafe {
            take_str(chime_engine_key_with_neighbors_json(
                eng.0,
                sid,
                b'm',
                0,
                false,
                false,
                false,
                mixed.as_ptr(),
            ))
        }
        .unwrap(),
    )
    .unwrap();
    assert_eq!(r1["handled"], true);

    // Null neighbors_json falls back cleanly to default empty TouchKeyHint.
    let r2: serde_json::Value = serde_json::from_str(
        &unsafe {
            take_str(chime_engine_key_with_neighbors_json(
                eng.0,
                sid,
                b'i',
                0,
                false,
                false,
                false,
                ptr::null(),
            ))
        }
        .unwrap(),
    )
    .unwrap();
    assert_eq!(r2["handled"], true);
}

#[test]
fn e2e_1861_ffi_candidate_slice_pagination_and_select_global_matrix() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session("com.apple.Notes");
    let composing = eng.type_ascii(sid, "shi");
    let total = usize::try_from(composing["total_candidates"].as_u64().unwrap()).unwrap();
    assert!(total >= 3, "expected >=3 candidates for `shi`, got {total}");

    let s0: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_candidates_slice(eng.0, sid, 0, 2)) }.unwrap(),
    )
    .unwrap();
    let s1: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_candidates_slice(eng.0, sid, 2, 2)) }.unwrap(),
    )
    .unwrap();
    assert_eq!(s0["candidates"].as_array().unwrap().len(), 2);
    assert!(!s1["candidates"].as_array().unwrap().is_empty());

    let expected_text = s1["candidates"][0]["text"].as_str().unwrap().to_string();
    let committed: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_select_candidate_global(eng.0, sid, 2)) }.unwrap(),
    )
    .unwrap();
    assert_eq!(committed["committed_text"], expected_text);
    assert_eq!(committed["preedit_text"], "");
}

#[test]
fn e2e_1862_ffi_edit_preedit_raw_apostrophe_split_and_truncation() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session("com.apple.Notes");

    let _ = eng.type_ascii(sid, "xian");
    let split = CString::new("xi'an").unwrap();
    let r_split: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_edit_preedit_raw(eng.0, sid, split.as_ptr())) }.unwrap(),
    )
    .unwrap();
    assert!(
        r_split["preedit_text"].as_str().unwrap().contains("xi"),
        "r_split={r_split}"
    );
    assert!(!r_split["candidates"].as_array().unwrap().is_empty());

    // Truncate back to `xi`.
    let trunc = CString::new("xi").unwrap();
    let r_trunc: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_edit_preedit_raw(eng.0, sid, trunc.as_ptr())) }.unwrap(),
    )
    .unwrap();
    assert_eq!(r_trunc["preedit_text"], "xi");

    // Passing NULL clears preedit cleanly.
    let r_null: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_edit_preedit_raw(eng.0, sid, ptr::null())) }.unwrap(),
    )
    .unwrap();
    assert_eq!(r_null["preedit_text"], "");
}

#[test]
fn e2e_1863_ffi_toggles_pairwise_english_punctuation_pangu_grid() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session("com.apple.Notes");

    let _ = eng.type_ascii(sid, "nihao");
    let g1: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_toggle_grid(eng.0, sid)) }.unwrap()).unwrap();
    assert_eq!(g1["grid_expanded"], true);

    let p_before = eng.get_config()["pangu_spacing"].as_bool().unwrap();
    let _ = unsafe { take_str(chime_toggle_pangu_spacing(eng.0, sid)) }.unwrap();
    assert_eq!(
        eng.get_config()["pangu_spacing"].as_bool().unwrap(),
        !p_before
    );

    let _ = unsafe { take_str(chime_toggle_punctuation(eng.0, sid)) }.unwrap();

    let en: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_toggle_english(eng.0, sid)) }.unwrap())
            .unwrap();
    assert_eq!(en["inline_english_mode"], true);
    // Pangu config change must not be clobbered by toggling inline English.
    assert_eq!(
        eng.get_config()["pangu_spacing"].as_bool().unwrap(),
        !p_before
    );
}

unsafe extern "C" fn scorer_boost_last(
    ctx: *mut c_void,
    _left: *const c_char,
    _cands: *const *const c_char,
    count: usize,
    out: *mut f32,
) -> bool {
    if !ctx.is_null() {
        let counter = unsafe { &*(ctx.cast::<AtomicUsize>()) };
        counter.fetch_add(1, Ordering::Relaxed);
    }
    for i in 0..count {
        unsafe {
            *out.add(i) = if i + 1 == count { 50.0 } else { 0.0 };
        }
    }
    true
}

unsafe extern "C" fn scorer_nan_and_inf(
    _ctx: *mut c_void,
    _left: *const c_char,
    _cands: *const *const c_char,
    count: usize,
    out: *mut f32,
) -> bool {
    for i in 0..count {
        unsafe {
            *out.add(i) = match i % 3 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                _ => f32::NEG_INFINITY,
            };
        }
    }
    true
}

unsafe extern "C" fn scorer_returns_false(
    _ctx: *mut c_void,
    _left: *const c_char,
    _cands: *const *const c_char,
    _count: usize,
    _out: *mut f32,
) -> bool {
    false
}

#[test]
fn e2e_1864_ffi_guided_rescore_callback_boost_nan_guard_and_false_fallback() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session("app.tyrchen.chime.ios");
    let resp = eng.type_ascii(sid, "wode");
    let gen_id = resp["generation_id"].as_u64().unwrap();
    assert!(gen_id > 0);

    // (a) None callback -> NULL
    assert!(
        unsafe { chime_session_rescore_guided(eng.0, sid, gen_id, ptr::null_mut(), None) }
            .is_null()
    );
    // (b) Stale generation -> NULL
    let calls = AtomicUsize::new(0);
    assert!(
        unsafe {
            chime_session_rescore_guided(
                eng.0,
                sid,
                gen_id.saturating_sub(1),
                (&raw const calls).cast_mut().cast::<c_void>(),
                Some(scorer_boost_last),
            )
        }
        .is_null()
    );
    assert_eq!(calls.load(Ordering::Relaxed), 0);

    // (c) Fresh generation with boosting scorer -> invokes callback and returns valid JSON
    let boosted = unsafe {
        take_str(chime_session_rescore_guided(
            eng.0,
            sid,
            gen_id,
            (&raw const calls).cast_mut().cast::<c_void>(),
            Some(scorer_boost_last),
        ))
    }
    .unwrap();
    assert!(calls.load(Ordering::Relaxed) >= 1);
    let bv: serde_json::Value = serde_json::from_str(&boosted).unwrap();
    assert!(!bv["candidates"].as_array().unwrap().is_empty());

    // (d) NaN/Inf scores sanitized cleanly without panic
    let gen2 = bv["generation_id"].as_u64().unwrap();
    if let Some(nan_out) = unsafe {
        take_str(chime_session_rescore_guided(
            eng.0,
            sid,
            gen2,
            ptr::null_mut(),
            Some(scorer_nan_and_inf),
        ))
    } {
        assert!(serde_json::from_str::<serde_json::Value>(&nan_out).is_ok());
    }

    // (e) Callback returning false degrades gracefully
    let resp3 = eng.type_ascii(sid, "a");
    let gen3 = resp3["generation_id"].as_u64().unwrap();
    if let Some(false_out) = unsafe {
        take_str(chime_session_rescore_guided(
            eng.0,
            sid,
            gen3,
            ptr::null_mut(),
            Some(scorer_returns_false),
        ))
    } {
        assert!(serde_json::from_str::<serde_json::Value>(&false_out).is_ok());
    }
}

unsafe extern "C" fn wake_cb_a(ctx: *mut c_void) {
    if !ctx.is_null() {
        unsafe { &*(ctx.cast::<AtomicUsize>()) }.fetch_add(1, Ordering::Relaxed);
    }
}

unsafe extern "C" fn wake_cb_b(ctx: *mut c_void) {
    if !ctx.is_null() {
        unsafe { &*(ctx.cast::<AtomicUsize>()) }.fetch_add(10, Ordering::Relaxed);
    }
}

#[test]
fn e2e_1865_ffi_async_wake_callback_register_replace_and_unregister() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let hits = AtomicUsize::new(0);
    let ctx = (&raw const hits).cast_mut().cast::<c_void>();

    unsafe {
        chime_register_async_wake_callback(eng.0, ctx, Some(wake_cb_a));
        chime_register_async_wake_callback(eng.0, ctx, Some(wake_cb_b));
        chime_register_async_wake_callback(eng.0, ptr::null_mut(), None);
        chime_register_async_wake_callback(ptr::null_mut(), ctx, Some(wake_cb_a));
    }
    // Engine still processes keys cleanly after callback registration/unregistration.
    let sid = eng.session("com.apple.Notes");
    let r = eng.type_ascii(sid, "ni");
    assert_eq!(r["handled"], true);
}

#[test]
fn e2e_1866_ffi_voice_coordinator_full_export_matrix() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let voice = OwnedVoice::new();

    unsafe {
        let _attached = chime_voice_attach_engine(voice.0, eng.0);
        chime_voice_set_idle_timeout(voice.0, 0);
        chime_voice_set_idle_timeout(voice.0, 60);
        chime_voice_set_idle_timeout(voice.0, 180);

        // Starting with null exe/model returns non-null localized error C string.
        let err_null = take_str(chime_voice_start(
            voice.0,
            ptr::null(),
            ptr::null(),
            ptr::null(),
            ptr::null(),
            false,
            30,
            ptr::null(),
        ))
        .unwrap();
        assert!(!err_null.is_empty());

        let pcm = [0.01_f32; 160];
        chime_voice_push_pcm(voice.0, pcm.as_ptr(), pcm.len());
        chime_voice_stop(voice.0);
        chime_voice_cancel(voice.0);
        chime_voice_end(voice.0);
        chime_voice_shutdown_worker(voice.0);

        let snap: serde_json::Value =
            serde_json::from_str(&take_str(chime_voice_snapshot(voice.0)).unwrap()).unwrap();
        assert_eq!(snap["state"], "idle");
    }
}

#[test]
fn e2e_1867_ffi_voice_inprocess_all_exports_and_cpu_mode_toggle() {
    unsafe {
        assert!(chime_voice_inprocess_set_cpu_mode(true));
        assert!(chime_voice_inprocess_set_cpu_mode(false));

        // Null model_dir sets last error and returns null.
        assert!(chime_voice_inprocess_create(ptr::null()).is_null());
        let err = take_str(chime_voice_inprocess_last_error()).unwrap();
        assert!(err.contains("null") || !err.is_empty());

        // Null handle safety across push/reset/flush/destroy.
        let samples = [0.0_f32; 32];
        chime_voice_inprocess_push_pcm(ptr::null_mut(), samples.as_ptr(), samples.len());
        chime_voice_inprocess_reset(ptr::null_mut());
        let flush_raw = take_str(chime_voice_inprocess_flush(
            ptr::null_mut(),
            ptr::null(),
            ptr::null(),
        ))
        .unwrap();
        let flush: serde_json::Value = serde_json::from_str(&flush_raw).unwrap();
        assert_eq!(flush["error"], "voice handle is null");
        assert_eq!(flush["audio_ms"], 0);
        chime_voice_inprocess_destroy(ptr::null_mut());
    }
}

#[test]
fn e2e_1868_ffi_voice_polish_text_all_styles_and_pangu_matrix() {
    let raw = CString::new("呃，我在macOS上用Rust跑了100个测试。").unwrap();
    for style in [
        Some("raw"),
        Some("light_clean"),
        Some("written_polish"),
        None,
    ] {
        let style_c = style.map(|s| CString::new(s).unwrap());
        let style_ptr = style_c.as_ref().map_or(ptr::null(), |c| c.as_ptr());
        for pangu in [true, false] {
            let out = unsafe { take_str(chime_voice_polish_text(raw.as_ptr(), style_ptr, pangu)) }
                .unwrap();
            assert!(
                out.contains("macOS") && out.contains("Rust") && out.contains("100"),
                "lost content for style={style:?} pangu={pangu}: `{out}`"
            );
        }
    }
}

#[test]
fn e2e_1869_ffi_voice_polish_transcript_native_written_flag_matrix() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session("com.apple.Notes");

    let raw = CString::new("呃，嗯，测试语音输出质量。").unwrap();
    let out_legacy = unsafe {
        take_str(chime_voice_polish_transcript(
            eng.0,
            sid,
            raw.as_ptr(),
            false,
        ))
    }
    .unwrap();
    let out_native = unsafe {
        take_str(chime_voice_polish_transcript(
            eng.0,
            sid,
            raw.as_ptr(),
            true,
        ))
    }
    .unwrap();
    assert!(out_legacy.contains("测试语音输出质量"));
    assert!(out_native.contains("测试语音输出质量"));
}

#[test]
fn e2e_1870_ffi_voice_debug_event_and_nightly_evolution_json_exports() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session("com.apple.Notes");

    let raw = CString::new("刚才提到了受精体。").unwrap();
    let corrected = CString::new("刚才提到了瘦金体。").unwrap();
    let dbg_json = CString::new(
        r#"{"raw_draft":"受精体","final_text":"瘦金体","app_version":"0.45.1","model_version":"w10"}"#,
    )
    .unwrap();
    unsafe {
        chime_voice_record_commit(eng.0, sid, raw.as_ptr());
        chime_voice_record_correction(eng.0, sid, raw.as_ptr(), corrected.as_ptr());
        chime_voice_record_debug_event(eng.0, sid, dbg_json.as_ptr());
        let _active = chime_engine_consolidate_entities(eng.0, true);

        let report_raw =
            take_str(chime_engine_run_nightly_evolution_json(eng.0, true, false)).unwrap();
        let report: serde_json::Value = serde_json::from_str(&report_raw).unwrap();
        assert!(report.is_object(), "expected JSON object report: {report}");
    }
}

#[test]
fn e2e_1871_ffi_classify_selection_intent_deterministic_contract_matrix() {
    let empty = CString::new("").unwrap();
    let ws = CString::new("   \t\n ").unwrap();
    let sel = CString::new("这是一段完整的中文自然段，包含多个技术细节与上下文。").unwrap();
    let cmd_zh1 = CString::new("翻译成英文").unwrap();
    let cmd_zh2 = CString::new("请帮我润色一下").unwrap();
    let short = CString::new("foo").unwrap();
    let rep = CString::new("bar").unwrap();

    unsafe {
        // 100% deterministic null / empty / explicit contracts.
        assert_eq!(
            chime_classify_selection_intent(ptr::null(), ptr::null(), false),
            0
        );
        assert_eq!(
            chime_classify_selection_intent(ptr::null(), ptr::null(), true),
            1
        );
        assert_eq!(
            chime_classify_selection_intent(empty.as_ptr(), cmd_zh1.as_ptr(), false),
            0
        );
        assert_eq!(
            chime_classify_selection_intent(ws.as_ptr(), cmd_zh1.as_ptr(), false),
            0
        );
        assert_eq!(
            chime_classify_selection_intent(sel.as_ptr(), empty.as_ptr(), false),
            0
        );
        assert_eq!(
            chime_classify_selection_intent(short.as_ptr(), rep.as_ptr(), true),
            1
        );
        assert_eq!(
            chime_classify_selection_intent(empty.as_ptr(), rep.as_ptr(), true),
            1
        );
        // Clear Chinese rewrite commands always return 1.
        assert_eq!(
            chime_classify_selection_intent(sel.as_ptr(), cmd_zh1.as_ptr(), false),
            1
        );
        assert_eq!(
            chime_classify_selection_intent(sel.as_ptr(), cmd_zh2.as_ptr(), false),
            1
        );
        // Output is strictly binary `{0, 1}`.
        let bin = chime_classify_selection_intent(short.as_ptr(), rep.as_ptr(), false);
        assert!(bin == 0 || bin == 1);
    }
}

#[test]
fn e2e_1872_ffi_in_memory_engine_new_and_valid_next_pinyin_keys_matrix() {
    let eng = OwnedEng::in_memory();
    let sid = eng.session("com.apple.Notes");

    assert_eq!(
        unsafe { chime_engine_valid_next_pinyin_keys(eng.0, sid) },
        0
    );

    let bit = |ch: u8| 1u32 << (ch - b'a');
    for (prefix, must_include, must_exclude) in [
        ("z", b'h', b'q'),
        ("c", b'h', b'w'),
        ("s", b'h', b'v'),
        ("zh", b'a', b'h'),
        ("j", b'i', b'h'),
        ("q", b'i', b'h'),
        ("x", b'i', b'h'),
        ("l", b'v', b'h'),
        ("n", b'v', b'h'),
    ] {
        unsafe { chime_reset_session(eng.0, sid) };
        let _ = eng.type_ascii(sid, prefix);
        let mask = unsafe { chime_engine_valid_next_pinyin_keys(eng.0, sid) };
        assert_ne!(
            mask & bit(must_include),
            0,
            "prefix `{prefix}` should allow `{}` (mask={mask:#x})",
            must_include as char
        );
        assert_eq!(
            mask & bit(must_exclude),
            0,
            "prefix `{prefix}` should forbid `{}` (mask={mask:#x})",
            must_exclude as char
        );
    }
}

// ============================================================================
// Axis F: Full Multi-Stage Lifecycle, Persistence & Recovery Closure
// (E2E-1873..E2E-1888)
// ============================================================================

#[test]
fn e2e_1873_ffi_full_persistence_lifecycle_tsv_config_confusion_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("app");
    let tsv = dir.path().join("custom_terms.tsv");
    std::fs::write(&tsv, "落墨字体\tluo mo zi ti\t950\n").unwrap();

    {
        let eng = OwnedEng::with_dir(&app_dir);
        let tsv_c = CString::new(tsv.to_string_lossy().as_bytes()).unwrap();
        assert!(unsafe { chime_import_asset(eng.0, tsv_c.as_ptr()) } >= 1);

        let mut cfg = eng.get_config();
        cfg["page_size"] = serde_json::json!(8);
        cfg["scheme"] = serde_json::json!("xiaohe");
        assert!(eng.set_config(&cfg));

        let slip = CString::new("受精体").unwrap();
        let canon = CString::new("瘦金体").unwrap();
        assert!(unsafe {
            chime_engine_upsert_personal_confusion(eng.0, slip.as_ptr(), canon.as_ptr(), 3)
        });
    }

    // Reopen fresh engine handle on the exact same app_dir and verify every layer persisted.
    let eng2 = OwnedEng::with_dir(&app_dir);
    assert_eq!(eng2.get_config()["page_size"], 8);
    assert_eq!(eng2.status()["scheme"], "xiaohe");

    let evo_raw = unsafe { take_str(chime_engine_evolution_status_json(eng2.0, 5)) }.unwrap();
    let evo: serde_json::Value = serde_json::from_str(&evo_raw).unwrap();
    let confs = evo["confusions"].as_array().unwrap();
    assert_eq!(confs.len(), 1);
    assert_eq!(confs[0]["slip_raw"], "受精体");
    assert_eq!(confs[0]["canonical"], "瘦金体");

    // Switch back to full pinyin and verify the imported TSV term is still recalled.
    let mut cfg2 = eng2.get_config();
    cfg2["scheme"] = serde_json::json!("full");
    assert!(eng2.set_config(&cfg2));
    let sid = eng2.session("com.apple.Notes");
    let resp = eng2.type_ascii(sid, "luomoziti");
    assert!(resp.to_string().contains("落墨字体"), "resp={resp}");
}

#[test]
fn e2e_1874_ffi_cross_engine_chimesync_export_import_and_reload_habits() {
    let dir = tempfile::tempdir().unwrap();
    let eng_a = OwnedEng::with_dir(&dir.path().join("a"));
    let eng_b = OwnedEng::with_dir(&dir.path().join("b"));

    let tsv = dir.path().join("sync_vocab.tsv");
    std::fs::write(&tsv, "端侧编译\tduan ce bian yi\t900\n").unwrap();
    let tsv_c = CString::new(tsv.to_string_lossy().as_bytes()).unwrap();
    assert!(unsafe { chime_import_asset(eng_a.0, tsv_c.as_ptr()) } >= 1);

    let sid_a = eng_a.session("com.apple.Notes");
    let _ = eng_a.type_ascii(sid_a, "duancebianyi");
    let _ = unsafe { take_str(chime_select_candidate(eng_a.0, sid_a, 0)) }.unwrap();
    let _ = eng_a.type_ascii(sid_a, "nihao");
    let _ = unsafe { take_str(chime_demote_candidate_global(eng_a.0, sid_a, 0)) }.unwrap();

    let exported = unsafe { take_str(chime_export_user_sync_json(eng_a.0)) }.unwrap();
    let exp_c = CString::new(exported).unwrap();

    let rep1: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_import_user_sync_json(eng_b.0, exp_c.as_ptr())) }.unwrap(),
    )
    .unwrap();
    assert!(rep1["total_habits"].as_u64().unwrap() >= 1);
    assert!(unsafe { chime_reload_user_habits(eng_b.0) });

    // Second import is idempotent and produces identical report.
    let rep2: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_import_user_sync_json(eng_b.0, exp_c.as_ptr())) }.unwrap(),
    )
    .unwrap();
    assert_eq!(rep1["total_habits"], rep2["total_habits"]);
}

#[test]
fn e2e_1875_ffi_clear_user_habits_persists_across_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("clear_habits");

    {
        let eng = OwnedEng::with_dir(&app_dir);
        let sid = eng.session("com.apple.Notes");
        let _ = eng.type_ascii(sid, "nihao");
        let _ = unsafe { take_str(chime_select_candidate(eng.0, sid, 0)) }.unwrap();
        let before: UserSyncSnapshot =
            serde_json::from_str(&unsafe { take_str(chime_export_user_sync_json(eng.0)) }.unwrap())
                .unwrap();
        assert!(!before.habits.is_empty());

        unsafe { chime_clear_user_habits(eng.0) };
    }

    let eng2 = OwnedEng::with_dir(&app_dir);
    let after: UserSyncSnapshot =
        serde_json::from_str(&unsafe { take_str(chime_export_user_sync_json(eng2.0)) }.unwrap())
            .unwrap();
    assert!(after.habits.is_empty());
}

#[test]
fn e2e_1876_ffi_personal_confusion_crud_persists_across_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("conf_crud");

    {
        let eng = OwnedEng::with_dir(&app_dir);
        for (s, c, cnt) in [
            ("哭得", "CUDA", 2),
            ("受精体", "瘦金体", 3),
            ("麦特", "Metal", 4),
        ] {
            let cs = CString::new(s).unwrap();
            let cc = CString::new(c).unwrap();
            assert!(unsafe {
                chime_engine_upsert_personal_confusion(eng.0, cs.as_ptr(), cc.as_ptr(), cnt)
            });
        }
        let s_dis = CString::new("受精体").unwrap();
        assert!(unsafe {
            chime_engine_set_personal_confusion_enabled(eng.0, s_dis.as_ptr(), false)
        });
        let s_del = CString::new("麦特").unwrap();
        assert!(unsafe { chime_engine_delete_personal_confusion(eng.0, s_del.as_ptr()) });
    }

    let eng2 = OwnedEng::with_dir(&app_dir);
    let evo: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_engine_evolution_status_json(eng2.0, 10)) }.unwrap(),
    )
    .unwrap();
    let confs = evo["confusions"].as_array().unwrap();
    assert_eq!(confs.len(), 2);
    let cuda = confs.iter().find(|e| e["slip_raw"] == "哭得").unwrap();
    assert_eq!(cuda["enabled"], true);
    let sjt = confs.iter().find(|e| e["slip_raw"] == "受精体").unwrap();
    assert_eq!(sjt["enabled"], false);
}

#[test]
fn e2e_1877_ffi_personalization_evolution_reset_preserves_typing_habits() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session("com.apple.Notes");

    // Train a keyboard typing habit.
    let _ = eng.type_ascii(sid, "zhongguo");
    let _ = unsafe { take_str(chime_select_candidate(eng.0, sid, 0)) }.unwrap();

    // Add personal confusion and reset personalization.
    let slip = CString::new("哭得").unwrap();
    let canon = CString::new("CUDA").unwrap();
    assert!(unsafe {
        chime_engine_upsert_personal_confusion(eng.0, slip.as_ptr(), canon.as_ptr(), 2)
    });
    assert!(!unsafe { chime_engine_rollback_personalization(eng.0) });
    unsafe { chime_engine_reset_personalization(eng.0) };

    let evo: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_engine_evolution_status_json(eng.0, 5)) }.unwrap(),
    )
    .unwrap();
    assert!(evo["confusions"].as_array().unwrap().is_empty());

    // Keyboard typing habits must remain intact after resetting personalization.
    let sync: UserSyncSnapshot =
        serde_json::from_str(&unsafe { take_str(chime_export_user_sync_json(eng.0)) }.unwrap())
            .unwrap();
    assert!(!sync.habits.is_empty());
}

#[test]
fn e2e_1878_ffi_live_context_ingest_bias_prompt_clear_reingest_cycle() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session("com.mitchellh.ghostty");
    let app = CString::new("com.mitchellh.ghostty").unwrap();

    let s1 = CString::new("debugging ChunkedKvCache in ChimeMetal").unwrap();
    let n1 = unsafe { chime_ingest_live_context_text(eng.0, s1.as_ptr()) };
    assert!(n1 >= 1, "expected ingested entities >= 1");

    let p1 = unsafe { take_str(chime_voice_bias_prompt(eng.0, sid, app.as_ptr())) }.unwrap();
    assert!(p1.contains("ChunkedKvCache"), "p1={p1}");

    unsafe { chime_clear_live_context(eng.0) };
    let p2 = unsafe { take_str(chime_voice_bias_prompt(eng.0, sid, app.as_ptr())) }.unwrap();
    assert!(!p2.contains("ChunkedKvCache"));

    let s2 = CString::new("deploying VoiceCoordinator over UnixSocket").unwrap();
    assert!(unsafe { chime_ingest_live_context_text(eng.0, s2.as_ptr()) } >= 1);
    let p3 = unsafe { take_str(chime_voice_bias_prompt(eng.0, sid, app.as_ptr())) }.unwrap();
    assert!(p3.contains("VoiceCoordinator") && !p3.contains("ChunkedKvCache"));
}

#[test]
fn e2e_1879_ffi_multi_session_context_sync_and_isolation_lifecycle() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());

    let s1 = eng.session("com.mitchellh.ghostty");
    let s2 = eng.session("com.apple.Notes");
    let s3 = eng.session("com.tencent.xinWeChat");

    let l1 = CString::new("cargo test --release").unwrap();
    let r1 = CString::new(" --nocapture").unwrap();
    let l2 = CString::new("今天会议纪要：").unwrap();
    let l3 = CString::new("晚上吃什么").unwrap();
    unsafe {
        chime_sync_context_ex(eng.0, s1, l1.as_ptr(), r1.as_ptr());
        chime_sync_context(eng.0, s2, l2.as_ptr());
        chime_sync_context_ex(eng.0, s3, l3.as_ptr(), ptr::null());
    }

    let r_a = eng.type_ascii(s1, "nihao");
    let r_b = eng.type_ascii(s2, "zhongguo");
    let r_c = eng.type_ascii(s3, "wanshang");

    assert!(r_a["preedit_text"].as_str().unwrap().contains("ni"));
    assert!(r_b["preedit_text"].as_str().unwrap().contains("zhong"));
    assert!(r_c["preedit_text"].as_str().unwrap().contains("wan"));

    // Resetting s2 must not touch s1 or s3.
    unsafe { chime_reset_session(eng.0, s2) };
    assert_eq!(unsafe { chime_engine_valid_next_pinyin_keys(eng.0, s2) }, 0);
    let flush1: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_commit_composition(eng.0, s1)) }.unwrap())
            .unwrap();
    assert_eq!(flush1["preedit_text"], "");

    let sel3: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_select_candidate(eng.0, s3, 0)) }.unwrap())
            .unwrap();
    assert!(!sel3["committed_text"].as_str().unwrap().is_empty());

    unsafe {
        chime_session_destroy(eng.0, s1);
        chime_session_destroy(eng.0, s2);
        chime_session_destroy(eng.0, s3);
    }
}

#[test]
fn e2e_1880_ffi_demote_candidate_lifecycle_and_reselection_recovery() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session("com.apple.Notes");

    let r0 = eng.type_ascii(sid, "zhongguo");
    let top0 = r0["candidates"][0]["text"].as_str().unwrap().to_string();

    let demoted: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_demote_candidate_global(eng.0, sid, 0)) }.unwrap(),
    )
    .unwrap();
    assert!(
        demoted["toast_override"]
            .as_str()
            .unwrap_or_default()
            .contains(&top0)
    );
    assert!(!demoted["candidates"].as_array().unwrap().is_empty());

    let committed: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_select_candidate(eng.0, sid, 0)) }.unwrap())
            .unwrap();
    assert!(!committed["committed_text"].as_str().unwrap().is_empty());
    assert_eq!(committed["preedit_text"], "");
}

#[test]
fn e2e_1881_ffi_commit_composition_vs_reset_session_lifecycle() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session("com.apple.Notes");

    // Idle commit_composition returns empty preedit & empty commit.
    let idle_c: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_commit_composition(eng.0, sid)) }.unwrap())
            .unwrap();
    assert_eq!(idle_c["preedit_text"], "");
    assert_eq!(idle_c["committed_text"], "");

    // Active preedit -> commit_composition flushes preedit.
    let _ = eng.type_ascii(sid, "nihao");
    let active_c: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_commit_composition(eng.0, sid)) }.unwrap())
            .unwrap();
    assert_eq!(active_c["preedit_text"], "");

    // Active preedit -> reset_session wipes preedit completely.
    let _ = eng.type_ascii(sid, "zhongguo");
    unsafe { chime_reset_session(eng.0, sid) };
    assert_eq!(
        unsafe { chime_engine_valid_next_pinyin_keys(eng.0, sid) },
        0
    );
}

#[test]
fn e2e_1882_ffi_reload_assets_picks_up_disk_config_changes() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session("com.apple.Notes");

    let mut cfg = eng.get_config();
    cfg["page_size"] = serde_json::json!(6);
    assert!(eng.set_config(&cfg));

    unsafe { chime_reload_assets(eng.0) };
    assert_eq!(eng.get_config()["page_size"], 6);
    let r = eng.type_ascii(sid, "nihao");
    assert!(!r["candidates"].as_array().unwrap().is_empty());
}

#[test]
fn e2e_1883_ffi_memory_warning_preserves_active_session_and_config() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session("app.tyrchen.chime.ios");

    let mut cfg = eng.get_config();
    cfg["page_size"] = serde_json::json!(7);
    assert!(eng.set_config(&cfg));

    let _ = eng.type_ascii(sid, "zhongguo");
    unsafe { chime_engine_memory_warning(eng.0) };

    assert_eq!(eng.get_config()["page_size"], 7);
    let sel: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_select_candidate(eng.0, sid, 0)) }.unwrap())
            .unwrap();
    assert!(!sel["committed_text"].as_str().unwrap().is_empty());
}

#[test]
fn e2e_1884_ffi_voice_commit_correction_consolidation_end_to_end() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session("com.apple.Notes");

    let raw = CString::new("我们在用哭得跑推理。").unwrap();
    let fixed = CString::new("我们在用CUDA跑推理。").unwrap();
    unsafe {
        chime_voice_record_commit(eng.0, sid, raw.as_ptr());
        chime_voice_record_correction(eng.0, sid, raw.as_ptr(), fixed.as_ptr());
        chime_voice_record_commit(eng.0, sid, raw.as_ptr());
        chime_voice_record_correction(eng.0, sid, raw.as_ptr(), fixed.as_ptr());
        let _active = chime_engine_consolidate_entities(eng.0, true);
    }

    let app = CString::new("com.apple.Notes").unwrap();
    let prompt = unsafe { take_str(chime_voice_bias_prompt(eng.0, sid, app.as_ptr())) }.unwrap();
    assert!(prompt.is_ascii() || !prompt.is_empty());
    let evo: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_engine_evolution_status_json(eng.0, 5)) }.unwrap(),
    )
    .unwrap();
    assert!(evo.get("reports").is_some() && evo.get("confusions").is_some());
}

#[test]
fn e2e_1885_ffi_config_toggle_punctuation_and_pangu_persist_to_disk() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("toggle_persist");

    let (orig_pangu, orig_punct) = {
        let eng = OwnedEng::with_dir(&app_dir);
        let sid = eng.session("com.apple.Notes");
        let cfg0 = eng.get_config();
        let p0 = cfg0["pangu_spacing"].as_bool().unwrap();
        let pu0 = cfg0["chinese_punctuation"].as_bool().unwrap();

        let _ = unsafe { take_str(chime_toggle_pangu_spacing(eng.0, sid)) }.unwrap();
        let _ = unsafe { take_str(chime_toggle_punctuation(eng.0, sid)) }.unwrap();
        (p0, pu0)
    };

    let eng2 = OwnedEng::with_dir(&app_dir);
    let cfg1 = eng2.get_config();
    assert_eq!(cfg1["pangu_spacing"].as_bool().unwrap(), !orig_pangu);
    assert_eq!(cfg1["chinese_punctuation"].as_bool().unwrap(), !orig_punct);
}

#[test]
fn e2e_1886_ffi_multi_engine_independent_voice_coordinators_lifecycle() {
    let dir = tempfile::tempdir().unwrap();
    let eng1 = OwnedEng::with_dir(&dir.path().join("e1"));
    let eng2 = OwnedEng::with_dir(&dir.path().join("e2"));
    let v1 = OwnedVoice::new();
    let v2 = OwnedVoice::new();

    unsafe {
        let _ = chime_voice_attach_engine(v1.0, eng1.0);
        let _ = chime_voice_attach_engine(v2.0, eng2.0);
        chime_voice_set_idle_timeout(v1.0, 30);
        chime_voice_set_idle_timeout(v2.0, 300);

        let pcm = [0.0_f32; 80];
        chime_voice_push_pcm(v1.0, pcm.as_ptr(), pcm.len());
        chime_voice_cancel(v1.0);
        chime_voice_shutdown_worker(v2.0);

        let s1: serde_json::Value =
            serde_json::from_str(&take_str(chime_voice_snapshot(v1.0)).unwrap()).unwrap();
        let s2: serde_json::Value =
            serde_json::from_str(&take_str(chime_voice_snapshot(v2.0)).unwrap()).unwrap();
        assert_eq!(s1["state"], "idle");
        assert_eq!(s2["state"], "idle");
    }
}

#[test]
fn e2e_1887_ffi_import_multiple_tsv_dicts_cumulative_recall() {
    let dir = tempfile::tempdir().unwrap();
    let app_dir = dir.path().join("multi_tsv");
    let t1 = dir.path().join("d1.tsv");
    let t2 = dir.path().join("d2.tsv");
    std::fs::write(&t1, "零拷贝协议\tling kao bei xie yi\t900\n").unwrap();
    std::fs::write(&t2, "端侧大模型\tduan ce da mo xing\t900\n").unwrap();

    {
        let eng = OwnedEng::with_dir(&app_dir);
        let c1 = CString::new(t1.to_string_lossy().as_bytes()).unwrap();
        let c2 = CString::new(t2.to_string_lossy().as_bytes()).unwrap();
        assert!(unsafe { chime_import_asset(eng.0, c1.as_ptr()) } >= 1);
        assert!(unsafe { chime_import_asset(eng.0, c2.as_ptr()) } >= 1);
    }

    let eng2 = OwnedEng::with_dir(&app_dir);
    let sid = eng2.session("com.apple.Notes");
    let r1 = eng2.type_ascii(sid, "lingkaobeixieyi");
    assert!(r1.to_string().contains("零拷贝协议"));
    unsafe { chime_reset_session(eng2.0, sid) };
    let r2 = eng2.type_ascii(sid, "duancedamoxing");
    assert!(r2.to_string().contains("端侧大模型"));
}

#[test]
fn e2e_1888_ffi_session_reuse_after_destroy_gets_fresh_id_and_clean_state() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let s1 = eng.session("com.apple.Notes");
    let _ = eng.type_ascii(s1, "nihao");
    assert_ne!(unsafe { chime_engine_valid_next_pinyin_keys(eng.0, s1) }, 0);
    unsafe { chime_session_destroy(eng.0, s1) };

    let s2 = eng.session("com.apple.Notes");
    assert_ne!(s2, s1);
    assert_eq!(unsafe { chime_engine_valid_next_pinyin_keys(eng.0, s2) }, 0);
    assert!(!unsafe { chime_has_pending_async_work(eng.0, s2) });
}

// ============================================================================
// Axis G: Differential, Algebraic & Metamorphic Oracle Verification
// (E2E-1889..E2E-1904)
// ============================================================================

#[test]
fn e2e_1889_ffi_differential_parity_process_key_vs_chime_core() {
    let dir = tempfile::tempdir().unwrap();
    let ffi_eng = OwnedEng::with_dir(&dir.path().join("ffi"));
    let mut core_eng = ChimeEngine::with_data_dir(&dir.path().join("core"), None).unwrap();

    let ffi_sid = ffi_eng.session("com.apple.Notes");
    let core_sid = core_eng.create_session("com.apple.Notes".to_string());

    for b in b"nihaoshijie" {
        let ffi_raw = unsafe {
            take_str(chime_process_key(
                ffi_eng.0, ffi_sid, *b, 0, false, false, false,
            ))
        }
        .unwrap();
        let ffi_resp: serde_json::Value = serde_json::from_str(&ffi_raw).unwrap();
        let core_raw = serde_json::to_string(&core_eng.process_key(
            core_sid,
            KeyEvent {
                ascii_char: *b,
                key_code: 0,
                shift: false,
                has_command_or_ctrl: false,
                secure_input: false,
            },
            1_700_000_000,
        ))
        .unwrap();
        let core_resp: serde_json::Value = serde_json::from_str(&core_raw).unwrap();
        assert_eq!(ffi_resp["handled"], core_resp["handled"]);
        assert_eq!(ffi_resp["preedit_text"], core_resp["preedit_text"]);
        assert_eq!(ffi_resp["committed_text"], core_resp["committed_text"]);
        assert_eq!(ffi_resp["total_candidates"], core_resp["total_candidates"]);
        assert_eq!(ffi_resp["candidates"], core_resp["candidates"]);
    }
}

#[test]
fn e2e_1890_ffi_differential_parity_get_config_json_vs_chime_core_default() {
    let eng = OwnedEng::in_memory();
    let ffi_raw = unsafe { take_str(chime_get_config_json(eng.0)) }.unwrap();
    let ffi_cfg: ChimeConfig = serde_json::from_str(&ffi_raw).unwrap();
    assert_eq!(ffi_cfg, ChimeConfig::default());
}

#[test]
fn e2e_1891_ffi_differential_parity_candidates_slice_vs_chime_core() {
    let dir = tempfile::tempdir().unwrap();
    let ffi_eng = OwnedEng::with_dir(&dir.path().join("ffi"));
    let mut core_eng = ChimeEngine::with_data_dir(&dir.path().join("core"), None).unwrap();

    let ffi_sid = ffi_eng.session("com.apple.Notes");
    let core_sid = core_eng.create_session("com.apple.Notes".to_string());

    for b in b"zhongguo" {
        let _ = unsafe {
            take_str(chime_process_key(
                ffi_eng.0, ffi_sid, *b, 0, false, false, false,
            ))
        };
        let _ = core_eng.process_key(
            core_sid,
            KeyEvent {
                ascii_char: *b,
                key_code: 0,
                shift: false,
                has_command_or_ctrl: false,
                secure_input: false,
            },
            1_700_000_000,
        );
    }

    for (offset, limit) in [(0, 10), (2, 5), (50, 5)] {
        let ffi_raw =
            unsafe { take_str(chime_candidates_slice(ffi_eng.0, ffi_sid, offset, limit)) }.unwrap();
        let core_raw =
            serde_json::to_string(&core_eng.candidates_slice(core_sid, offset, limit)).unwrap();
        let ffi_slice: serde_json::Value = serde_json::from_str(&ffi_raw).unwrap();
        let core_slice: serde_json::Value = serde_json::from_str(&core_raw).unwrap();
        assert_eq!(ffi_slice, core_slice);
    }
}

#[test]
fn e2e_1892_ffi_differential_parity_valid_next_pinyin_keys_vs_chime_core() {
    let ffi_eng = OwnedEng::in_memory();
    let mut core_eng = ChimeEngine::new(ChimeConfig::default());
    let ffi_sid = ffi_eng.session("com.apple.Notes");
    let core_sid = core_eng.create_session("com.apple.Notes".to_string());

    for prefix in [
        "", "a", "n", "ni", "z", "zh", "zho", "zhon", "zhong", "q", "x", "l",
    ] {
        unsafe { chime_reset_session(ffi_eng.0, ffi_sid) };
        core_eng.reset_session(core_sid);
        for b in prefix.bytes() {
            let _ = unsafe {
                take_str(chime_process_key(
                    ffi_eng.0, ffi_sid, b, 0, false, false, false,
                ))
            };
            let _ = core_eng.process_key(
                core_sid,
                KeyEvent {
                    ascii_char: b,
                    key_code: 0,
                    shift: false,
                    has_command_or_ctrl: false,
                    secure_input: false,
                },
                1_700_000_000,
            );
        }
        let ffi_mask = unsafe { chime_engine_valid_next_pinyin_keys(ffi_eng.0, ffi_sid) };
        let core_mask = core_eng.valid_next_pinyin_keys(core_sid);
        assert_eq!(ffi_mask, core_mask, "bitmask diverged on `{prefix}`");
    }
}

#[test]
fn e2e_1893_ffi_differential_parity_voice_polish_text_vs_chime_voice() {
    let sample = "呃，我们在macOS上用Rust测试Chime2026版本。";
    let c_sample = CString::new(sample).unwrap();

    for (style_name, style_enum) in [
        ("raw", VoiceOutputStyle::Raw),
        ("light_clean", VoiceOutputStyle::LightClean),
        ("written_polish", VoiceOutputStyle::WrittenPolish),
    ] {
        let c_style = CString::new(style_name).unwrap();
        for pangu in [true, false] {
            let ffi_out = unsafe {
                take_str(chime_voice_polish_text(
                    c_sample.as_ptr(),
                    c_style.as_ptr(),
                    pangu,
                ))
            }
            .unwrap();
            let direct_out = chime_voice::polish_voice_transcript(sample, style_enum, pangu);
            assert_eq!(
                ffi_out, direct_out,
                "parity failed for style={style_name} pangu={pangu}"
            );
        }
    }
}

#[test]
fn e2e_1894_ffi_differential_parity_export_user_sync_vs_chime_core() {
    let dir = tempfile::tempdir().unwrap();
    let ffi_eng = OwnedEng::with_dir(&dir.path().join("ffi"));
    let core_eng = ChimeEngine::with_data_dir(&dir.path().join("core"), None).unwrap();

    let ffi_snap: UserSyncSnapshot =
        serde_json::from_str(&unsafe { take_str(chime_export_user_sync_json(ffi_eng.0)) }.unwrap())
            .unwrap();
    let core_snap = core_eng.export_user_sync_snapshot();
    assert_eq!(ffi_snap.habits.len(), core_snap.habits.len());
    assert_eq!(ffi_snap.user_bigrams.len(), core_snap.user_bigrams.len());
    assert_eq!(ffi_snap.app_affinity.len(), core_snap.app_affinity.len());
}

#[test]
fn e2e_1895_ffi_toggle_involutions_all_four_toggles_squared_eq_identity() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session("com.apple.Notes");

    // 1. toggle_english^2 == id
    let e1: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_toggle_english(eng.0, sid)) }.unwrap())
            .unwrap();
    let e2: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_toggle_english(eng.0, sid)) }.unwrap())
            .unwrap();
    assert_eq!(e1["inline_english_mode"], true);
    assert_eq!(e2["inline_english_mode"], false);

    // 2. toggle_punctuation^2 == id
    let pu0 = eng.get_config()["chinese_punctuation"].as_bool().unwrap();
    let _ = unsafe { take_str(chime_toggle_punctuation(eng.0, sid)) }.unwrap();
    assert_eq!(
        eng.get_config()["chinese_punctuation"].as_bool().unwrap(),
        !pu0
    );
    let _ = unsafe { take_str(chime_toggle_punctuation(eng.0, sid)) }.unwrap();
    assert_eq!(
        eng.get_config()["chinese_punctuation"].as_bool().unwrap(),
        pu0
    );

    // 3. toggle_pangu_spacing^2 == id
    let pa0 = eng.get_config()["pangu_spacing"].as_bool().unwrap();
    let _ = unsafe { take_str(chime_toggle_pangu_spacing(eng.0, sid)) }.unwrap();
    assert_eq!(eng.get_config()["pangu_spacing"].as_bool().unwrap(), !pa0);
    let _ = unsafe { take_str(chime_toggle_pangu_spacing(eng.0, sid)) }.unwrap();
    assert_eq!(eng.get_config()["pangu_spacing"].as_bool().unwrap(), pa0);

    // 4. toggle_grid^2 == id
    let _ = eng.type_ascii(sid, "nihao");
    let g1: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_toggle_grid(eng.0, sid)) }.unwrap()).unwrap();
    let g2: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_toggle_grid(eng.0, sid)) }.unwrap()).unwrap();
    assert_eq!(g1["grid_expanded"], true);
    assert_eq!(g2["grid_expanded"], false);
}

#[test]
fn e2e_1896_ffi_config_json_roundtrip_invariance_across_mutated_fields() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());

    let mut cfg = eng.get_config();
    cfg["page_size"] = serde_json::json!(6);
    cfg["scheme"] = serde_json::json!("xiaohe");
    cfg["pangu_spacing"] = serde_json::json!(false);
    cfg["candidate_material"] = serde_json::json!("glass");
    cfg["candidate_panel_radius"] = serde_json::json!(14.0);
    cfg["menu_bar_en_icon"] = serde_json::json!("custom");

    assert!(eng.set_config(&cfg));
    let snap1 = eng.get_config();
    assert!(eng.set_config(&snap1));
    let snap2 = eng.get_config();
    assert_eq!(snap1, snap2);
    assert_eq!(snap2["page_size"], 6);
    assert_eq!(snap2["scheme"], "xiaohe");
    assert_eq!(snap2["pangu_spacing"], false);
}

#[test]
fn e2e_1897_ffi_candidates_slice_partition_reconstructs_full_list() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session("com.apple.Notes");

    let r = eng.type_ascii(sid, "shi");
    let total = usize::try_from(r["total_candidates"].as_u64().unwrap()).unwrap();
    assert!(total >= 3);

    let full: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_candidates_slice(eng.0, sid, 0, total)) }.unwrap(),
    )
    .unwrap();
    let full_texts: Vec<String> = full["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["text"].as_str().unwrap().to_string())
        .collect();

    let mut stitched = Vec::new();
    let mut off = 0usize;
    while off < total {
        let part: serde_json::Value = serde_json::from_str(
            &unsafe { take_str(chime_candidates_slice(eng.0, sid, off, 3)) }.unwrap(),
        )
        .unwrap();
        let arr = part["candidates"].as_array().unwrap();
        assert!(!arr.is_empty());
        for c in arr {
            stitched.push(c["text"].as_str().unwrap().to_string());
        }
        off += arr.len();
    }
    assert_eq!(stitched, full_texts);
}

#[test]
fn e2e_1898_ffi_runtime_counters_json_schema_and_monotonicity() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session("com.apple.Notes");

    let c0: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_runtime_counters_json(eng.0)) }.unwrap())
            .unwrap();
    assert!(c0.is_object());
    assert!(c0.get("freeze_window_triggered").is_some());

    let _ = eng.type_ascii(sid, "nihao");
    let _ = unsafe { take_str(chime_select_candidate(eng.0, sid, 0)) }.unwrap();

    let c1: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_runtime_counters_json(eng.0)) }.unwrap())
            .unwrap();
    for (k, v0) in c0.as_object().unwrap() {
        if let (Some(n0), Some(n1)) = (v0.as_u64(), c1.get(k).and_then(serde_json::Value::as_u64)) {
            assert!(n1 >= n0, "counter `{k}` decreased: {n0} -> {n1}");
        }
    }
}

#[test]
fn e2e_1899_ffi_status_json_deterministic_schema_across_operations() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session("com.apple.Notes");

    let s0 = eng.status();
    let _ = eng.type_ascii(sid, "zhongguo");
    let s1 = eng.status();
    unsafe {
        chime_reset_session(eng.0, sid);
        chime_engine_memory_warning(eng.0);
    }
    let s2 = eng.status();

    for s in [&s0, &s1, &s2] {
        assert!(s.is_object());
        assert_eq!(s["scheme"], "full");
    }
    assert_eq!(
        s0.as_object().unwrap().keys().collect::<Vec<_>>(),
        s2.as_object().unwrap().keys().collect::<Vec<_>>()
    );
}

#[test]
fn e2e_1900_ffi_500_cstring_alloc_free_cycles_zero_corruption() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let voice = OwnedVoice::new();
    let text = CString::new("测试Rust和Metal。").unwrap();
    let style = CString::new("light_clean").unwrap();

    for i in 0..500 {
        let s = match i % 7 {
            0 => unsafe { take_str(chime_get_status_json(eng.0)) }.unwrap(),
            1 => unsafe { take_str(chime_get_config_json(eng.0)) }.unwrap(),
            2 => unsafe { take_str(chime_runtime_counters_json(eng.0)) }.unwrap(),
            3 => unsafe { take_str(chime_export_user_sync_json(eng.0)) }.unwrap(),
            4 => unsafe { take_str(chime_engine_evolution_status_json(eng.0, 3)) }.unwrap(),
            5 => unsafe { take_str(chime_voice_polish_text(text.as_ptr(), style.as_ptr(), true)) }
                .unwrap(),
            _ => unsafe { take_str(chime_voice_snapshot(voice.0)) }.unwrap(),
        };
        assert!(!s.is_empty(), "empty C string at cycle {i}");
    }
}

#[test]
fn e2e_1901_ffi_edit_preedit_raw_equals_sequential_keystrokes_oracle() {
    let dir = tempfile::tempdir().unwrap();
    let e1 = OwnedEng::with_dir(&dir.path().join("seq"));
    let e2 = OwnedEng::with_dir(&dir.path().join("raw"));
    let s1 = e1.session("com.apple.Notes");
    let s2 = e2.session("com.apple.Notes");

    let r_seq = e1.type_ascii(s1, "nihao");
    let raw = CString::new("nihao").unwrap();
    let r_raw: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_edit_preedit_raw(e2.0, s2, raw.as_ptr())) }.unwrap(),
    )
    .unwrap();

    assert_eq!(r_seq["preedit_text"], r_raw["preedit_text"]);
    assert_eq!(r_seq["candidates"], r_raw["candidates"]);
}

#[test]
fn e2e_1902_ffi_personal_confusion_upsert_idempotency_and_count_update() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let slip = CString::new("哭得").unwrap();
    let canon1 = CString::new("CUDA").unwrap();
    let canon2 = CString::new("CuDNN").unwrap();

    // First upsert inserts a new mapping (`true`); second updates in-place (`false`).
    assert!(unsafe {
        chime_engine_upsert_personal_confusion(eng.0, slip.as_ptr(), canon1.as_ptr(), 1)
    });
    assert!(!unsafe {
        chime_engine_upsert_personal_confusion(eng.0, slip.as_ptr(), canon2.as_ptr(), 5)
    });

    let evo: serde_json::Value = serde_json::from_str(
        &unsafe { take_str(chime_engine_evolution_status_json(eng.0, 5)) }.unwrap(),
    )
    .unwrap();
    let confs = evo["confusions"].as_array().unwrap();
    assert_eq!(confs.len(), 1, "upsert must update in-place, not duplicate");
    assert_eq!(confs[0]["canonical"], "CuDNN");

    assert!(unsafe { chime_engine_delete_personal_confusion(eng.0, slip.as_ptr()) });
    assert!(!unsafe { chime_engine_delete_personal_confusion(eng.0, slip.as_ptr()) });
}

#[test]
fn e2e_1903_ffi_voice_bias_prompt_null_vs_empty_surrounding_equivalence() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session("com.apple.Notes");
    let empty = CString::new("").unwrap();

    let p_null = unsafe { take_str(chime_voice_bias_prompt(eng.0, sid, ptr::null())) }.unwrap();
    let p_empty = unsafe { take_str(chime_voice_bias_prompt(eng.0, sid, empty.as_ptr())) }.unwrap();
    assert_eq!(p_null, p_empty);

    unsafe {
        chime_sync_context_ex(eng.0, sid, ptr::null(), ptr::null());
        chime_sync_context_ex(eng.0, sid, empty.as_ptr(), empty.as_ptr());
    }
    let p_after = unsafe { take_str(chime_voice_bias_prompt(eng.0, sid, ptr::null())) }.unwrap();
    assert_eq!(p_after, p_empty);
}

#[test]
fn e2e_1904_ffi_key_with_neighbors_null_vs_empty_array_vs_process_key_parity() {
    let dir = tempfile::tempdir().unwrap();
    let e1 = OwnedEng::with_dir(&dir.path().join("p1"));
    let e2 = OwnedEng::with_dir(&dir.path().join("p2"));
    let e3 = OwnedEng::with_dir(&dir.path().join("p3"));
    let s1 = e1.session("com.apple.Notes");
    let s2 = e2.session("com.apple.Notes");
    let s3 = e3.session("com.apple.Notes");
    let empty_arr = CString::new("[]").unwrap();

    for b in b"nihao" {
        let r1 =
            unsafe { take_str(chime_process_key(e1.0, s1, *b, 0, false, false, false)) }.unwrap();
        let r2 = unsafe {
            take_str(chime_engine_key_with_neighbors_json(
                e2.0,
                s2,
                *b,
                0,
                false,
                false,
                false,
                ptr::null(),
            ))
        }
        .unwrap();
        let r3 = unsafe {
            take_str(chime_engine_key_with_neighbors_json(
                e3.0,
                s3,
                *b,
                0,
                false,
                false,
                false,
                empty_arr.as_ptr(),
            ))
        }
        .unwrap();
        assert_eq!(r1, r2);
        assert_eq!(r2, r3);
    }
}

// ============================================================================
// Axis H: Fault Injection, Hostile Inputs, ABI Safety & Concurrency Torture
// (E2E-1905..E2E-1920)
// ============================================================================

#[test]
fn e2e_1905_ffi_null_engine_and_null_args_exhaustive_all_exports() {
    unsafe {
        chime_engine_free(ptr::null_mut());
        chime_string_free(ptr::null_mut());
        assert_eq!(chime_session_create(ptr::null_mut(), ptr::null()), 0);
        chime_session_destroy(ptr::null_mut(), 0);
        chime_reset_session(ptr::null_mut(), 0);
        assert!(chime_commit_composition(ptr::null_mut(), 0).is_null());
        chime_sync_context(ptr::null_mut(), 0, ptr::null());
        chime_sync_context_ex(ptr::null_mut(), 0, ptr::null(), ptr::null());
        chime_register_async_wake_callback(ptr::null_mut(), ptr::null_mut(), None);

        assert!(chime_toggle_english(ptr::null_mut(), 0).is_null());
        assert!(chime_toggle_punctuation(ptr::null_mut(), 0).is_null());
        assert!(chime_toggle_pangu_spacing(ptr::null_mut(), 0).is_null());
        assert!(chime_toggle_grid(ptr::null_mut(), 0).is_null());
        assert!(chime_process_key(ptr::null_mut(), 0, b'a', 0, false, false, false).is_null());
        assert!(
            chime_engine_key_with_neighbors_json(
                ptr::null_mut(),
                0,
                b'a',
                0,
                false,
                false,
                false,
                ptr::null()
            )
            .is_null()
        );
        chime_engine_memory_warning(ptr::null_mut());
        assert!(chime_select_candidate(ptr::null_mut(), 0, 0).is_null());
        assert!(chime_select_candidate_global(ptr::null_mut(), 0, 0).is_null());
        assert!(chime_candidates_slice(ptr::null_mut(), 0, 0, 5).is_null());
        assert!(chime_demote_candidate_global(ptr::null_mut(), 0, 0).is_null());
        assert!(chime_edit_preedit_raw(ptr::null_mut(), 0, ptr::null()).is_null());
        assert!(chime_poll_async_rerank(ptr::null_mut(), 0).is_null());
        assert!(chime_runtime_counters_json(ptr::null_mut()).is_null());
        assert!(!chime_has_pending_async_work(ptr::null_mut(), 0));
        assert!(
            chime_session_rescore_guided(
                ptr::null_mut(),
                0,
                1,
                ptr::null_mut(),
                Some(scorer_returns_false)
            )
            .is_null()
        );
        assert_eq!(chime_engine_valid_next_pinyin_keys(ptr::null_mut(), 0), 0);

        assert_eq!(chime_import_asset(ptr::null_mut(), ptr::null()), -1);
        assert!(!chime_remove_pack(ptr::null_mut(), ptr::null()));
        chime_reload_assets(ptr::null_mut());
        chime_clear_user_habits(ptr::null_mut());
        assert!(chime_export_user_sync_json(ptr::null_mut()).is_null());
        assert!(chime_import_user_sync_json(ptr::null_mut(), ptr::null()).is_null());
        assert!(!chime_reload_user_habits(ptr::null_mut()));
        assert!(chime_get_config_json(ptr::null_mut()).is_null());
        assert!(!chime_set_config_json(ptr::null_mut(), ptr::null()));
        assert!(chime_get_status_json(ptr::null_mut()).is_null());
        assert_eq!(
            chime_ingest_live_context_text(ptr::null_mut(), ptr::null()),
            0
        );
        chime_clear_live_context(ptr::null_mut());

        chime_voice_free(ptr::null_mut());
        assert!(!chime_voice_attach_engine(ptr::null_mut(), ptr::null()));
        let start_err = take_str(chime_voice_start(
            ptr::null_mut(),
            ptr::null(),
            ptr::null(),
            ptr::null(),
            ptr::null(),
            false,
            10,
            ptr::null(),
        ))
        .unwrap();
        assert!(start_err.contains("null"));
        chime_voice_push_pcm(ptr::null_mut(), ptr::null(), 10);
        chime_voice_stop(ptr::null_mut());
        chime_voice_cancel(ptr::null_mut());
        chime_voice_end(ptr::null_mut());
        chime_voice_set_idle_timeout(ptr::null_mut(), 10);
        chime_voice_shutdown_worker(ptr::null_mut());
        assert!(chime_voice_snapshot(ptr::null_mut()).is_null());

        assert!(chime_voice_bias_prompt(ptr::null_mut(), 0, ptr::null()).is_null());
        assert!(chime_voice_polish_transcript(ptr::null_mut(), 0, ptr::null(), false).is_null());
        chime_voice_record_commit(ptr::null_mut(), 0, ptr::null());
        chime_voice_record_correction(ptr::null_mut(), 0, ptr::null(), ptr::null());
        chime_voice_record_debug_event(ptr::null_mut(), 0, ptr::null());
        assert_eq!(chime_engine_consolidate_entities(ptr::null_mut(), true), 0);
        assert!(chime_engine_run_nightly_evolution_json(ptr::null_mut(), true, false).is_null());
        assert!(chime_engine_evolution_status_json(ptr::null_mut(), 5).is_null());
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
fn e2e_1906_ffi_invalid_non_utf8_bytes_across_all_string_taking_exports() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let bad: [u8; 6] = [0xFF, 0xFE, 0xC0, 0xAF, 0x80, 0x00];
    let bp = bad.as_ptr().cast::<c_char>();

    unsafe {
        let sid = chime_session_create(eng.0, bp);
        assert_ne!(sid, 0);
        chime_sync_context(eng.0, sid, bp);
        chime_sync_context_ex(eng.0, sid, bp, bp);
        let _ = take_str(chime_engine_key_with_neighbors_json(
            eng.0, sid, b'a', 0, false, false, false, bp,
        ));
        let _ = take_str(chime_edit_preedit_raw(eng.0, sid, bp));
        assert_eq!(chime_import_asset(eng.0, bp), -1);
        assert!(!chime_remove_pack(eng.0, bp));
        assert!(chime_import_user_sync_json(eng.0, bp).is_null());
        assert!(!chime_set_config_json(eng.0, bp));
        let _ = chime_ingest_live_context_text(eng.0, bp);
        let _ = take_str(chime_voice_bias_prompt(eng.0, sid, bp));
        let _ = take_str(chime_voice_polish_transcript(eng.0, sid, bp, false));
        chime_voice_record_commit(eng.0, sid, bp);
        chime_voice_record_correction(eng.0, sid, bp, bp);
        chime_voice_record_debug_event(eng.0, sid, bp);
        let _ = chime_engine_upsert_personal_confusion(eng.0, bp, bp, 1);
        let _ = chime_engine_set_personal_confusion_enabled(eng.0, bp, false);
        let _ = chime_engine_delete_personal_confusion(eng.0, bp);
        let intent_code = chime_classify_selection_intent(bp, bp, false);
        assert!(intent_code == 0 || intent_code == 1);
        let _ = take_str(chime_voice_polish_text(bp, bp, true));
        assert!(chime_voice_inprocess_create(bp).is_null());
    }
    // Engine remains completely healthy afterwards.
    assert_eq!(eng.status()["scheme"], "full");
}

#[test]
fn e2e_1907_ffi_malformed_json_and_toml_injection_torture() {
    let dir = tempfile::tempdir().unwrap();
    // Write a corrupt `config.toml` before opening engine -> must recover cleanly.
    std::fs::write(dir.path().join("config.toml"), b"[[[not valid toml ===\x00").unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session("com.apple.Notes");

    let deep_nested = format!("{}{}", "{".repeat(256), "}".repeat(256));
    let payloads = [
        "",
        "{",
        "[]",
        "null",
        "true",
        "12345",
        &deep_nested,
        r#"{"page_size":"not_a_number"}"#,
        r#"{"page_size":-42}"#,
        r#"{"candidate_panel_radius":Infinity}"#,
        r#"{"scheme":"invalid_scheme_xyz"}"#,
    ];
    for p in payloads {
        let c = CString::new(p).unwrap();
        assert!(!unsafe { chime_set_config_json(eng.0, c.as_ptr()) });
        assert!(unsafe { chime_import_user_sync_json(eng.0, c.as_ptr()) }.is_null());
        let r = unsafe {
            take_str(chime_engine_key_with_neighbors_json(
                eng.0,
                sid,
                b'a',
                0,
                false,
                false,
                false,
                c.as_ptr(),
            ))
        }
        .unwrap();
        assert!(serde_json::from_str::<serde_json::Value>(&r).is_ok());
        unsafe { chime_voice_record_debug_event(eng.0, sid, c.as_ptr()) };
    }
}

#[test]
fn e2e_1908_ffi_oob_candidate_and_slice_indices_including_usize_max() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session("com.apple.Notes");

    // Both idle and composing states must handle extreme indices without panic or overflow.
    for is_composing in [false, true] {
        if is_composing {
            let _ = eng.type_ascii(sid, "nihao");
        }
        for idx in [999usize, 100_000, usize::MAX] {
            let s1 = unsafe { take_str(chime_select_candidate(eng.0, sid, idx)) }.unwrap();
            assert!(serde_json::from_str::<serde_json::Value>(&s1).is_ok());
            let s2 = unsafe { take_str(chime_select_candidate_global(eng.0, sid, idx)) }.unwrap();
            assert!(serde_json::from_str::<serde_json::Value>(&s2).is_ok());
            let s3 = unsafe { take_str(chime_demote_candidate_global(eng.0, sid, idx)) }.unwrap();
            assert!(serde_json::from_str::<serde_json::Value>(&s3).is_ok());
        }
        for (off, lim) in [
            (0, 0),
            (999, 10),
            (usize::MAX, 10),
            (0, usize::MAX),
            (1, usize::MAX),
            (usize::MAX, usize::MAX),
        ] {
            let sl = unsafe { take_str(chime_candidates_slice(eng.0, sid, off, lim)) }.unwrap();
            let v: serde_json::Value = serde_json::from_str(&sl).unwrap();
            assert!(v["candidates"].is_array());
        }
    }
}

#[test]
fn e2e_1909_ffi_path_traversal_and_hostile_pack_ids_and_asset_paths() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());

    let long_slug = "a".repeat(4096);
    for slug in [
        "",
        ".",
        "..",
        "../",
        "../../etc/passwd",
        "packs/../user_store.db",
        "foo/bar",
        "foo\\..\\bar",
        &long_slug,
    ] {
        let c = CString::new(slug).unwrap();
        assert!(
            !unsafe { chime_remove_pack(eng.0, c.as_ptr()) },
            "hostile pack slug `{slug}` must be rejected"
        );
    }

    // Hostile asset import paths: empty, nonexistent, directory, corrupt binary/JSON assets.
    let corrupt_imedict = dir.path().join("corrupt.imedict");
    let corrupt_zip = dir.path().join("corrupt.imepack.zip");
    let corrupt_scel = dir.path().join("corrupt.scel");
    let corrupt_sync = dir.path().join("corrupt.chimesync");
    std::fs::write(&corrupt_imedict, b"\x00\x01\x02not a valid imedict").unwrap();
    std::fs::write(&corrupt_zip, b"not a zip archive").unwrap();
    std::fs::write(&corrupt_scel, b"not a scel dict").unwrap();
    std::fs::write(&corrupt_sync, b"{broken chimesync").unwrap();
    for bad_path in [
        "",
        "/nonexistent/path/dict.tsv",
        &dir.path().to_string_lossy(),
        &corrupt_imedict.to_string_lossy(),
        &corrupt_zip.to_string_lossy(),
        &corrupt_scel.to_string_lossy(),
        &corrupt_sync.to_string_lossy(),
    ] {
        let c = CString::new(bad_path).unwrap();
        assert_eq!(
            unsafe { chime_import_asset(eng.0, c.as_ptr()) },
            -1,
            "bad asset path `{bad_path}` should return -1"
        );
    }
}

#[test]
fn e2e_1910_ffi_nonexistent_zero_and_u64_max_session_ids_torture() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let destroyed = eng.session("com.apple.Notes");
    unsafe { chime_session_destroy(eng.0, destroyed) };

    let txt = CString::new("hello").unwrap();
    for bogus in [0u64, 999_999, u64::MAX, destroyed] {
        unsafe {
            let _ = take_str(chime_process_key(
                eng.0, bogus, b'a', 0, false, false, false,
            ));
            let _ = take_str(chime_select_candidate(eng.0, bogus, 0));
            let _ = take_str(chime_select_candidate_global(eng.0, bogus, 0));
            let _ = take_str(chime_demote_candidate_global(eng.0, bogus, 0));
            let _ = take_str(chime_candidates_slice(eng.0, bogus, 0, 5));
            let _ = take_str(chime_edit_preedit_raw(eng.0, bogus, txt.as_ptr()));
            let _ = take_str(chime_commit_composition(eng.0, bogus));
            chime_reset_session(eng.0, bogus);
            chime_sync_context_ex(eng.0, bogus, txt.as_ptr(), txt.as_ptr());
            let _ = take_str(chime_toggle_english(eng.0, bogus));
            let _ = take_str(chime_toggle_punctuation(eng.0, bogus));
            let _ = take_str(chime_toggle_pangu_spacing(eng.0, bogus));
            let _ = take_str(chime_toggle_grid(eng.0, bogus));
            let _ = take_str(chime_poll_async_rerank(eng.0, bogus));
            assert!(!chime_has_pending_async_work(eng.0, bogus));
            assert_eq!(chime_engine_valid_next_pinyin_keys(eng.0, bogus), 0);
            let _ = take_str(chime_voice_bias_prompt(eng.0, bogus, txt.as_ptr()));
            let _ = take_str(chime_voice_polish_transcript(
                eng.0,
                bogus,
                txt.as_ptr(),
                false,
            ));
            chime_voice_record_commit(eng.0, bogus, txt.as_ptr());
            chime_session_destroy(eng.0, bogus);
        }
    }
}

#[test]
fn e2e_1911_ffi_rapid_200_session_churn_and_interleaved_typing() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let mut prev_sid = 0u64;
    for i in 0..200u64 {
        let sid = eng.session(&format!("com.churn.app{i}"));
        assert!(sid > prev_sid, "session_id must be strictly monotonic");
        prev_sid = sid;
        let resp = eng.type_ascii(sid, "ni");
        assert_eq!(resp["handled"], true);
        if i % 3 == 0 {
            let _ = unsafe { take_str(chime_select_candidate(eng.0, sid, 0)) }.unwrap();
        } else {
            unsafe { chime_reset_session(eng.0, sid) };
        }
        unsafe { chime_session_destroy(eng.0, sid) };
    }
}

#[test]
fn e2e_1912_ffi_hostile_ascii_and_keycode_sweep_all_256_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session("com.apple.Notes");

    let keycodes = [0u16, 36, 48, 51, 53, 123, u16::MAX];
    for b in 0u8..=255u8 {
        let kc = keycodes[usize::from(b) % keycodes.len()];
        let raw =
            unsafe { take_str(chime_process_key(eng.0, sid, b, kc, false, false, false)) }.unwrap();
        assert!(
            serde_json::from_str::<serde_json::Value>(&raw).is_ok(),
            "invalid JSON for byte={b} key_code={kc}"
        );
    }
    unsafe { chime_reset_session(eng.0, sid) };
}

#[test]
fn e2e_1913_ffi_voice_start_hostile_paths_and_pcm_extremes() {
    let voice = OwnedVoice::new();
    let bad_exe = CString::new("/nonexistent/chime-worker-bin").unwrap();
    let bad_dir = CString::new("/nonexistent/voice-model-dir").unwrap();
    let style = CString::new("light_clean").unwrap();

    unsafe {
        let err = take_str(chime_voice_start(
            voice.0,
            bad_exe.as_ptr(),
            bad_dir.as_ptr(),
            ptr::null(),
            ptr::null(),
            true,
            15,
            style.as_ptr(),
        ));
        assert!(
            err.is_some_and(|e| !e.is_empty()),
            "expected error for missing voice worker executable"
        );

        let extreme_pcm = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            f32::MIN,
            0.0,
            -0.0,
        ];
        chime_voice_push_pcm(voice.0, extreme_pcm.as_ptr(), extreme_pcm.len());
        chime_voice_cancel(voice.0);
        chime_voice_end(voice.0);
        let snap: serde_json::Value =
            serde_json::from_str(&take_str(chime_voice_snapshot(voice.0)).unwrap()).unwrap();
        assert_eq!(snap["state"], "idle");
    }
}

#[test]
fn e2e_1914_ffi_oversized_preedit_and_live_context_dos_bounds() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session("com.apple.Notes");

    let huge_preedit = CString::new("a".repeat(10_000)).unwrap();
    let r_pre =
        unsafe { take_str(chime_edit_preedit_raw(eng.0, sid, huge_preedit.as_ptr())) }.unwrap();
    assert!(serde_json::from_str::<serde_json::Value>(&r_pre).is_ok());

    let huge_ctx = CString::new("RustMetalKernel ".repeat(6_000)).unwrap();
    let _ = unsafe { chime_ingest_live_context_text(eng.0, huge_ctx.as_ptr()) };

    let huge_voice = CString::new("呃，测试超长语音内容。".repeat(2_000)).unwrap();
    let style = CString::new("light_clean").unwrap();
    let p1 = unsafe {
        take_str(chime_voice_polish_text(
            huge_voice.as_ptr(),
            style.as_ptr(),
            true,
        ))
    }
    .unwrap();
    assert!(!p1.is_empty());

    let p2 = unsafe {
        take_str(chime_voice_polish_transcript(
            eng.0,
            sid,
            huge_voice.as_ptr(),
            false,
        ))
    }
    .unwrap();
    assert!(!p2.is_empty());
}

#[test]
fn e2e_1915_ffi_guided_rescore_callback_extreme_scores_and_empty_session() {
    let dir = tempfile::tempdir().unwrap();
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session("app.tyrchen.chime.ios");

    // Idle session must return NULL cleanly.
    assert!(
        unsafe {
            chime_session_rescore_guided(eng.0, sid, 0, ptr::null_mut(), Some(scorer_nan_and_inf))
        }
        .is_null()
    );

    // Active session with extreme NaN/Inf/-Inf scores must never panic.
    let resp = eng.type_ascii(sid, "nihao");
    let gen_id = resp["generation_id"].as_u64().unwrap();
    if let Some(out) = unsafe {
        take_str(chime_session_rescore_guided(
            eng.0,
            sid,
            gen_id,
            ptr::null_mut(),
            Some(scorer_nan_and_inf),
        ))
    } {
        assert!(serde_json::from_str::<serde_json::Value>(&out).is_ok());
    }
}

#[test]
fn e2e_1916_ffi_corrupt_sqlite_and_config_graceful_recovery() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("user_store.db"),
        b"NOT A SQLITE DATABASE!!!",
    )
    .unwrap();
    std::fs::write(dir.path().join("config.toml"), b"broken = [").unwrap();

    // Must recover gracefully without aborting or returning null.
    let eng = OwnedEng::with_dir(dir.path());
    let sid = eng.session("com.apple.Notes");
    let resp = eng.type_ascii(sid, "nihao");
    assert_eq!(resp["handled"], true);
    assert!(!resp["candidates"].as_array().unwrap().is_empty());
}

#[test]
fn e2e_1917_ffi_eight_thread_concurrent_mixed_mutation_query_torture() {
    let dir = tempfile::tempdir().unwrap();
    let eng = Arc::new(OwnedEng::with_dir(dir.path()));
    let mut handles = Vec::new();

    // Threads 0-1: keyboard session create/type/neighbors/select/demote/edit/destroy.
    for tid in 0..2 {
        let e = Arc::clone(&eng);
        handles.push(thread::spawn(move || {
            let neighbors = CString::new(r#"[{"key":"n","cost":0.2}]"#).unwrap();
            let raw = CString::new("zhongguo").unwrap();
            for iter in 0..20 {
                let sid = e.session(&format!("com.torture.kbd{tid}_{iter}"));
                let _ = unsafe {
                    take_str(chime_engine_key_with_neighbors_json(
                        e.0,
                        sid,
                        b'm',
                        0,
                        false,
                        false,
                        false,
                        neighbors.as_ptr(),
                    ))
                };
                let _ = e.type_ascii(sid, "ihao");
                let _ = unsafe { take_str(chime_demote_candidate_global(e.0, sid, 0)) };
                let _ = unsafe { take_str(chime_edit_preedit_raw(e.0, sid, raw.as_ptr())) };
                let _ = unsafe { take_str(chime_select_candidate_global(e.0, sid, 0)) };
                unsafe { chime_session_destroy(e.0, sid) };
            }
        }));
    }

    // Thread 2: config get/set + toggles.
    {
        let e = Arc::clone(&eng);
        handles.push(thread::spawn(move || {
            let sid = e.session("com.torture.cfg");
            for _ in 0..20 {
                let cfg = e.get_config();
                assert!(e.set_config(&cfg));
                let _ = unsafe { take_str(chime_toggle_punctuation(e.0, sid)) };
                let _ = unsafe { take_str(chime_toggle_pangu_spacing(e.0, sid)) };
            }
            unsafe { chime_session_destroy(e.0, sid) };
        }));
    }

    // Thread 3: personal confusion CRUD + evolution status.
    {
        let e = Arc::clone(&eng);
        handles.push(thread::spawn(move || {
            for i in 0..20 {
                let slip = CString::new(format!("滑词{i}")).unwrap();
                let canon = CString::new(format!("Term{i}")).unwrap();
                let _ = unsafe {
                    chime_engine_upsert_personal_confusion(e.0, slip.as_ptr(), canon.as_ptr(), 2)
                };
                let _ = unsafe {
                    chime_engine_set_personal_confusion_enabled(e.0, slip.as_ptr(), i % 2 == 0)
                };
                let evo = unsafe { take_str(chime_engine_evolution_status_json(e.0, 5)) }.unwrap();
                assert!(serde_json::from_str::<serde_json::Value>(&evo).is_ok());
                let _ = unsafe { chime_engine_delete_personal_confusion(e.0, slip.as_ptr()) };
            }
        }));
    }

    // Thread 4: live context ingest + voice bias prompt + clear.
    {
        let e = Arc::clone(&eng);
        handles.push(thread::spawn(move || {
            let sid = e.session("com.torture.ctx");
            let app = CString::new("com.torture.ctx").unwrap();
            for i in 0..20 {
                let snippet = CString::new(format!("building KernelModule{i} in Rust")).unwrap();
                let _ = unsafe { chime_ingest_live_context_text(e.0, snippet.as_ptr()) };
                let p = unsafe { take_str(chime_voice_bias_prompt(e.0, sid, app.as_ptr())) };
                assert!(p.is_some());
                unsafe { chime_clear_live_context(e.0) };
            }
            unsafe { chime_session_destroy(e.0, sid) };
        }));
    }

    // Thread 5: sync export/import + reload habits.
    {
        let e = Arc::clone(&eng);
        handles.push(thread::spawn(move || {
            for _ in 0..20 {
                let exp = unsafe { take_str(chime_export_user_sync_json(e.0)) }.unwrap();
                let c = CString::new(exp).unwrap();
                let rep = unsafe { take_str(chime_import_user_sync_json(e.0, c.as_ptr())) };
                assert!(rep.is_some());
                assert!(unsafe { chime_reload_user_habits(e.0) });
            }
        }));
    }

    // Thread 6: memory_warning + status + runtime counters + valid_next_pinyin_keys.
    {
        let e = Arc::clone(&eng);
        handles.push(thread::spawn(move || {
            let sid = e.session("com.torture.mem");
            for _ in 0..20 {
                unsafe { chime_engine_memory_warning(e.0) };
                assert!(e.status().is_object());
                let c = unsafe { take_str(chime_runtime_counters_json(e.0)) }.unwrap();
                assert!(serde_json::from_str::<serde_json::Value>(&c).is_ok());
                let _ = unsafe { chime_engine_valid_next_pinyin_keys(e.0, sid) };
            }
            unsafe { chime_session_destroy(e.0, sid) };
        }));
    }

    // Thread 7: voice polish transcript + record commit/correction/debug event.
    {
        let e = Arc::clone(&eng);
        handles.push(thread::spawn(move || {
            let sid = e.session("com.torture.voice");
            let raw = CString::new("呃，测试并发语音提交。").unwrap();
            let fixed = CString::new("测试并发语音提交。").unwrap();
            let dbg = CString::new(r#"{"raw_draft":"a","final_text":"b"}"#).unwrap();
            for _ in 0..20 {
                let p = unsafe {
                    take_str(chime_voice_polish_transcript(e.0, sid, raw.as_ptr(), false))
                };
                assert!(p.is_some());
                unsafe {
                    chime_voice_record_commit(e.0, sid, raw.as_ptr());
                    chime_voice_record_correction(e.0, sid, raw.as_ptr(), fixed.as_ptr());
                    chime_voice_record_debug_event(e.0, sid, dbg.as_ptr());
                }
            }
            unsafe { chime_session_destroy(e.0, sid) };
        }));
    }

    for h in handles {
        h.join().unwrap();
    }
    assert!(eng.status().is_object());
}

#[test]
fn e2e_1918_ffi_eight_thread_concurrent_session_churn_and_candidates_slice() {
    let dir = tempfile::tempdir().unwrap();
    let eng = Arc::new(OwnedEng::with_dir(dir.path()));
    let mut handles = Vec::new();

    for tid in 0..8 {
        let e = Arc::clone(&eng);
        handles.push(thread::spawn(move || {
            for i in 0..25 {
                let sid = e.session(&format!("com.churn.t{tid}_{i}"));
                let _ = e.type_ascii(sid, "shi");
                let sl = unsafe { take_str(chime_candidates_slice(e.0, sid, 0, 5)) }.unwrap();
                let v: serde_json::Value = serde_json::from_str(&sl).unwrap();
                assert!(!v["candidates"].as_array().unwrap().is_empty());
                let _ = unsafe { take_str(chime_toggle_grid(e.0, sid)) };
                let _ = unsafe { take_str(chime_commit_composition(e.0, sid)) };
                unsafe {
                    chime_reset_session(e.0, sid);
                    chime_session_destroy(e.0, sid);
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn e2e_1919_ffi_six_thread_concurrent_voice_coordinator_pcm_and_snapshot_torture() {
    let voice = Arc::new(OwnedVoice::new());
    let mut handles = Vec::new();

    for tid in 0..6u64 {
        let v = Arc::clone(&voice);
        handles.push(thread::spawn(move || {
            let pcm = [0.005_f32; 160];
            for i in 0..50u64 {
                unsafe {
                    match (tid + i) % 4 {
                        0 => chime_voice_push_pcm(v.0, pcm.as_ptr(), pcm.len()),
                        1 => {
                            let snap = take_str(chime_voice_snapshot(v.0)).unwrap();
                            assert!(serde_json::from_str::<serde_json::Value>(&snap).is_ok());
                        }
                        2 => chime_voice_set_idle_timeout(v.0, i * 5),
                        _ => {
                            chime_voice_cancel(v.0);
                            chime_voice_end(v.0);
                        }
                    }
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let snap: serde_json::Value =
        serde_json::from_str(&unsafe { take_str(chime_voice_snapshot(voice.0)) }.unwrap()).unwrap();
    assert_eq!(snap["state"], "idle");
}

#[test]
fn e2e_1920_ffi_four_thread_stateless_voice_polish_and_intent_torture() {
    let mut handles = Vec::new();
    for tid in 0..4 {
        handles.push(thread::spawn(move || {
            let raw = CString::new(format!("呃，线程{tid}在macOS上用Rust运行测试。")).unwrap();
            let style = CString::new("light_clean").unwrap();
            let empty = CString::new("").unwrap();
            let sel = CString::new("这是一段完整的中文自然段，用于测试并发意图分类。").unwrap();
            let cmd = CString::new("翻译成英文").unwrap();
            unsafe {
                assert_eq!(
                    chime_classify_selection_intent(sel.as_ptr(), cmd.as_ptr(), false),
                    1
                );
            }
            for i in 0..100 {
                unsafe {
                    let out = take_str(chime_voice_polish_text(
                        raw.as_ptr(),
                        style.as_ptr(),
                        i % 2 == 0,
                    ))
                    .unwrap();
                    assert!(out.contains("Rust") && out.contains("macOS"));
                    assert_eq!(
                        chime_classify_selection_intent(empty.as_ptr(), cmd.as_ptr(), false),
                        0
                    );
                    assert_eq!(
                        chime_classify_selection_intent(sel.as_ptr(), cmd.as_ptr(), true),
                        1
                    );
                    assert!(chime_voice_inprocess_set_cpu_mode(i % 2 == 0));
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}
