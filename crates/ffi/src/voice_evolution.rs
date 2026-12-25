//! Voice closed-loop biasing/polishing/telemetry, `RFC-119` entity consolidation, `RFC-121`
//! nightly personalization evolution, and rewrite worker C-ABI exports.

use std::{
    ffi::{CStr, c_char},
    time::{SystemTime, UNIX_EPOCH},
};

use crate::{ChimeEngineHandle, current_epoch_secs, to_c_string, with_engine_mut, with_engine_ref};

/// Builds a read-only context & personal-entity biasing prompt for offline `Qwen3-ASR-0.6B`,
/// incorporating high-surprisal entities from both `user_store` and optional `surrounding_text`.
///
/// # Safety
///
/// `engine` must be valid; `surrounding_text` may be null or a valid NUL-terminated UTF-8 string.
/// Returned string must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_bias_prompt(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
    surrounding_text: *const c_char,
) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_ref(engine, std::ptr::null_mut(), |eng| {
            let surrounding = if surrounding_text.is_null() {
                std::borrow::Cow::Borrowed("")
            } else {
                CStr::from_ptr(surrounding_text).to_string_lossy()
            };
            let prompt =
                eng.voice_bias_prompt_with_context(session_id, &surrounding, current_epoch_secs());
            to_c_string(&prompt)
        })
    }
}

/// Applies user custom fillers and optional `BI-12L` contextual polishing to a finalized voice
/// transcript. When `native_written` is true, legacy hardcoded filler-pruning rules are bypassed.
///
/// # Safety
///
/// `engine` must be valid; `transcript` must be a valid NUL-terminated UTF-8 string. Returned
/// string must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_polish_transcript(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
    transcript: *const c_char,
    native_written: bool,
) -> *mut c_char {
    if transcript.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, std::ptr::null_mut(), |eng| {
            let text = CStr::from_ptr(transcript).to_string_lossy();
            let polished = eng.polish_voice_transcript_ex(session_id, &text, native_written);
            to_c_string(&polished)
        })
    }
}

/// Records a finalized voice commit into the session's rolling context and short-window keyboard
/// correction tracker.
///
/// # Safety
///
/// `engine` must be valid; `committed` must be a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_record_commit(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
    committed: *const c_char,
) {
    if committed.is_null() {
        return;
    }
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, (), |eng| {
            let text = CStr::from_ptr(committed).to_string_lossy();
            eng.record_voice_commit(session_id, &text, current_epoch_secs());
        });
    }
}

/// Records an explicit voice repair (`[REPLACE]` or Selection-as-Replace), diff-extracting the
/// corrected entity directly into personal context-biasing memory.
///
/// # Safety
///
/// `engine` must be valid; `old_text` and `new_text` must be valid NUL-terminated UTF-8 strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_record_correction(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
    old_text: *const c_char,
    new_text: *const c_char,
) {
    if old_text.is_null() || new_text.is_null() {
        return;
    }
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, (), |eng| {
            let old_s = CStr::from_ptr(old_text).to_string_lossy();
            let new_s = CStr::from_ptr(new_text).to_string_lossy();
            let _ = eng.record_voice_correction(session_id, &old_s, &new_s, current_epoch_secs());
        });
    }
}

/// Records a structured voice flight-recorder debug event (`voice_debug_log` + `input_timeline`)
/// in local `SQLite` (`user_store.db`).
///
/// # Safety
///
/// `engine` must be valid; `payload_json` must be a valid NUL-terminated UTF-8 JSON string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_record_debug_event(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
    payload_json: *const c_char,
) {
    if payload_json.is_null() {
        return;
    }
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, (), |eng| {
            let json_s = CStr::from_ptr(payload_json).to_string_lossy();
            let now_ms = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
            eng.record_voice_debug_event_json(session_id, &json_s, now_ms);
        });
    }
}

/// Runs local daily proper-noun consolidation (no-op unless >= 24h elapsed or `force == true`,
/// `clade:RFC-119`), returning the number of active verified personal entities.
///
/// # Safety
///
/// `engine` must be null or a valid pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_engine_consolidate_entities(
    engine: *mut ChimeEngineHandle,
    force: bool,
) -> u32 {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, 0, |eng| {
            let now_secs = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_secs());
            let rep = eng.consolidate_personal_entities(now_secs, force);
            u32::try_from(rep.active_entities).unwrap_or(u32::MAX)
        })
    }
}

/// Runs the `RFC-121` Nightly Personalization Flywheel and returns the resulting
/// [`chime_lexicon::DailyEvolutionReport`] serialized as a heap-allocated UTF-8 JSON string (must
/// be freed with [`chime_string_free`]).
///
/// # Safety
///
/// `engine` must be null or a valid pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_engine_run_nightly_evolution_json(
    engine: *mut ChimeEngineHandle,
    force: bool,
    enable_lora: bool,
) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, std::ptr::null_mut(), |eng| {
            let opts = chime_core::evolution::NightlyEvolutionOptions {
                force,
                dry_run: false,
                enable_lora,
                enable_resident_llm_review: true,
                now_secs: 0,
            };
            let rep = eng.run_nightly_evolution(&opts);
            serde_json::to_string(&rep)
                .ok()
                .map_or(std::ptr::null_mut(), |s| to_c_string(&s))
        })
    }
}

/// Returns recent `RFC-121` daily evolution reports (`limit` newest first) + active personal
/// confusion mappings as a single UTF-8 JSON payload for the macOS Settings transparency panel
/// (must be freed with [`chime_string_free`]).
///
/// # Safety
///
/// `engine` must be null or a valid pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_engine_evolution_status_json(
    engine: *mut ChimeEngineHandle,
    report_limit: u32,
) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_ref(engine, std::ptr::null_mut(), |eng| {
            let reports = eng.recent_evolution_reports(usize::try_from(report_limit).unwrap_or(7));
            let confusions = eng.personal_confusions();
            let payload = serde_json::json!({
                "reports": reports,
                "confusions": confusions,
            });
            serde_json::to_string(&payload)
                .ok()
                .map_or(std::ptr::null_mut(), |s| to_c_string(&s))
        })
    }
}

/// Manually adds or updates a personal acoustic confusion mapping (`slip -> canonical`).
///
/// # Safety
///
/// `engine`, `slip`, and `canonical` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_engine_upsert_personal_confusion(
    engine: *mut ChimeEngineHandle,
    slip: *const c_char,
    canonical: *const c_char,
    confirm_count: u32,
) -> bool {
    if slip.is_null() || canonical.is_null() {
        return false;
    }
    // SAFETY: Caller guarantees valid NUL-terminated UTF-8 strings.
    let slip_str = unsafe { CStr::from_ptr(slip) }.to_string_lossy();
    // SAFETY: Caller guarantees valid NUL-terminated UTF-8 strings.
    let canon_str = unsafe { CStr::from_ptr(canonical) }.to_string_lossy();
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, false, |eng| {
            let now_secs = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_secs());
            eng.upsert_personal_confusion(&slip_str, &canon_str, confirm_count.max(1), now_secs)
        })
    }
}

/// Enables or disables one personal confusion mapping by `slip`.
///
/// # Safety
///
/// `engine` and `slip` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_engine_set_personal_confusion_enabled(
    engine: *mut ChimeEngineHandle,
    slip: *const c_char,
    enabled: bool,
) -> bool {
    if slip.is_null() {
        return false;
    }
    // SAFETY: Caller guarantees valid NUL-terminated UTF-8 string.
    let slip_str = unsafe { CStr::from_ptr(slip) }.to_string_lossy();
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, false, |eng| {
            eng.set_personal_confusion_enabled(&slip_str, enabled)
        })
    }
}

/// Permanently deletes one personal confusion mapping by `slip`.
///
/// # Safety
///
/// `engine` and `slip` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_engine_delete_personal_confusion(
    engine: *mut ChimeEngineHandle,
    slip: *const c_char,
) -> bool {
    if slip.is_null() {
        return false;
    }
    // SAFETY: Caller guarantees valid NUL-terminated UTF-8 string.
    let slip_str = unsafe { CStr::from_ptr(slip) }.to_string_lossy();
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, false, |eng| {
            eng.delete_personal_confusion(&slip_str)
        })
    }
}

/// Rolls back the previous nightly personalization snapshot (`personal_confusion_map`,
/// `personal_reranker_state`, and `personal-daily.imepack`).
///
/// # Safety
///
/// `engine` must be null or a valid pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_engine_rollback_personalization(
    engine: *mut ChimeEngineHandle,
) -> bool {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(
            engine,
            false,
            chime_core::ChimeEngine::rollback_personalization,
        )
    }
}

/// Resets all `RFC-121` personal evolution artifacts while keeping basic keyboard typing habits.
///
/// # Safety
///
/// `engine` must be null or a valid pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_engine_reset_personalization(engine: *mut ChimeEngineHandle) {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, (), |eng| {
            eng.reset_personalization();
        });
    }
}

/// Runs the isolated offline MLX selection-rewrite worker (`Chime --rewrite-worker`, `DES-370
/// §2.1`) in default resident mode (`idle_timeout_secs = 0`).
#[unsafe(no_mangle)]
pub extern "C" fn chime_rewrite_worker_main() -> i32 {
    chime_rewrite_worker_main_with_timeout(0)
}

/// Runs the isolated offline MLX selection-rewrite worker (`Chime --rewrite-worker`) with a
/// configurable idle auto-exit timeout (`0` = stay resident forever; `> 0` = exit cleanly after
/// that many seconds of inactivity; `clade:DES-409`).
#[unsafe(no_mangle)]
pub extern "C" fn chime_rewrite_worker_main_with_timeout(idle_timeout_secs: u64) -> i32 {
    #[cfg(feature = "rewrite-mlx")]
    {
        chime_rewrite::run_worker_main_with_idle_timeout(idle_timeout_secs)
    }
    #[cfg(not(feature = "rewrite-mlx"))]
    {
        let _ = idle_timeout_secs;
        1
    }
}

/// Classifies whether `(selected_text, spoken_utterance)` should route to offline voice rewrite
/// (`1`) or classic Selection-as-Replace (`0`) (`DES-370 §2.2`).
///
/// # Safety
///
/// `selected_text` and `spoken_utterance` must be null or valid NUL-terminated UTF-8 strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_classify_selection_intent(
    selected_text: *const c_char,
    spoken_utterance: *const c_char,
    explicit_rewrite: bool,
) -> i32 {
    #[cfg(feature = "rewrite-mlx")]
    {
        if selected_text.is_null() || spoken_utterance.is_null() {
            return i32::from(explicit_rewrite);
        }
        // SAFETY: Caller guarantees valid NUL-terminated UTF-8 strings when non-null.
        let sel = unsafe { CStr::from_ptr(selected_text) }.to_string_lossy();
        // SAFETY: Caller guarantees valid NUL-terminated UTF-8 strings when non-null.
        let utt = unsafe { CStr::from_ptr(spoken_utterance) }.to_string_lossy();
        if explicit_rewrite {
            return 1;
        }
        if sel.trim().is_empty() || utt.trim().is_empty() {
            return 0;
        }
        // Prefer the shared resident `Qwen3-1.7B` 1-token Selection Intent Gate (`~25 ms`) over
        // `rewrite-worker.sock`; fall back only when no rewrite worker is running.
        if let Some(is_cmd) = chime_rewrite::try_remote_selection_intent_gate(&sel, &utt) {
            return i32::from(is_cmd);
        }
        match chime_rewrite::classify_selection_intent(&sel, &utt, false) {
            chime_rewrite::SelectionIntent::Rewrite { .. } => 1,
            chime_rewrite::SelectionIntent::DirectReplace => 0,
        }
    }
    #[cfg(not(feature = "rewrite-mlx"))]
    {
        let _ = (selected_text, spoken_utterance);
        i32::from(explicit_rewrite)
    }
}

/// Applies Chime's canonical Rust offline voice transcript polishing pipeline (`postprocess` +
/// `deliver_hygiene` + CJK/Latin spacing) so macOS and iOS share one single source of truth with
/// zero duplicated regex logic.
///
/// Caller must free the returned pointer with [`chime_string_free`].
///
/// # Safety
///
/// `raw_text` and `output_style` must be null or valid NUL-terminated UTF-8 strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_polish_text(
    raw_text: *const c_char,
    output_style: *const c_char,
    pangu_spacing: bool,
) -> *mut c_char {
    if raw_text.is_null() {
        return to_c_string("");
    }
    // SAFETY: Caller guarantees valid NUL-terminated UTF-8 string when non-null.
    let raw = unsafe { CStr::from_ptr(raw_text) }.to_string_lossy();
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return to_c_string("");
    }
    let style_str = if output_style.is_null() {
        "light_clean".to_string()
    } else {
        // SAFETY: Caller guarantees valid NUL-terminated UTF-8 string when non-null.
        unsafe { CStr::from_ptr(output_style) }
            .to_string_lossy()
            .into_owned()
    };

    #[cfg(feature = "voice-mlx")]
    {
        let style = chime_voice::VoiceOutputStyle::from_config_str(&style_str);
        let final_text = chime_voice::polish_voice_transcript(trimmed, style, pangu_spacing);
        to_c_string(&final_text)
    }
    #[cfg(not(feature = "voice-mlx"))]
    {
        let _ = (style_str, pangu_spacing);
        to_c_string(trimmed)
    }
}
