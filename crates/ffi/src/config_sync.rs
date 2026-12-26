//! Asset import/reload, `.chimesync` habit synchronization, runtime configuration/status, and
//! live surrounding-text ingestion C-ABI exports.

use std::ffi::{CStr, c_char};

use chime_core::{ChimeConfig, ChimeEngine};

use crate::{ChimeEngineHandle, encode_json, opt_cstr_to_path, with_engine_mut, with_engine_ref};

/// Imports an external dictionary or `.imepack` path and hot-mounts it. Returns imported count, or
/// `-1` on error.
///
/// # Safety
///
/// `engine` and `asset_path` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_import_asset(
    engine: *mut ChimeEngineHandle,
    asset_path: *const c_char,
) -> i64 {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, -1, |eng| {
            let Some(path) = opt_cstr_to_path(asset_path) else {
                return -1;
            };
            eng.import_external_asset(&path)
                .ok()
                .and_then(|n| i64::try_from(n).ok())
                .unwrap_or(-1)
        })
    }
}

/// Removes an installed `.imepack` cartridge by slug (`"classics-poetry"`, `"tech-developer"`, …)
/// and hot-reloads active lexicons and `LoRA` adapters.
///
/// # Safety
///
/// `engine` and `pack_id` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_remove_pack(
    engine: *mut ChimeEngineHandle,
    pack_id: *const c_char,
) -> bool {
    if pack_id.is_null() {
        return false;
    }
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, false, |eng| {
            let slug = CStr::from_ptr(pack_id).to_string_lossy();
            eng.remove_installed_pack(&slug)
        })
    }
}

/// Reloads `config.toml`, dictionaries, and neural models from disk.
///
/// # Safety
///
/// `engine` must be null or a valid pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_reload_assets(engine: *mut ChimeEngineHandle) {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, (), ChimeEngine::reload_assets);
    }
}

/// Clears all learned personal word habits and negative feedback from RAM and `SQLite`.
///
/// # Safety
///
/// `engine` must be null or a valid pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_clear_user_habits(engine: *mut ChimeEngineHandle) {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, (), ChimeEngine::clear_user_habits);
    }
}

/// Exports a privacy-safe `.chimesync` JSON snapshot of personal habits, bigrams, app affinities,
/// and negative overrides (excluding raw logs and voice recordings).
///
/// # Safety
///
/// `engine` must be valid. Returned string must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_export_user_sync_json(
    engine: *mut ChimeEngineHandle,
) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_ref(engine, std::ptr::null_mut(), |eng| {
            encode_json(&eng.export_user_sync_snapshot())
        })
    }
}

/// Idempotently merges a `.chimesync` JSON snapshot into RAM and `SQLite`, returning a JSON
/// `UserSyncImportReport` (or `NULL` on parse/DB error).
///
/// # Safety
///
/// `engine` and `sync_json` must be valid pointers. Returned string must be freed via
/// [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_import_user_sync_json(
    engine: *mut ChimeEngineHandle,
    sync_json: *const c_char,
) -> *mut c_char {
    if sync_json.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, std::ptr::null_mut(), |eng| {
            let raw = CStr::from_ptr(sync_json).to_string_lossy();
            let Ok(snapshot) = serde_json::from_str::<chime_core::UserSyncSnapshot>(&raw) else {
                return std::ptr::null_mut();
            };
            match eng.import_user_sync_snapshot(snapshot) {
                Ok(report) => encode_json(&report),
                Err(_) => std::ptr::null_mut(),
            }
        })
    }
}

/// Reloads personal habits from `SQLite` WAL into RAM after cross-process `.chimesync` import.
///
/// # Safety
///
/// `engine` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_reload_user_habits(engine: *mut ChimeEngineHandle) -> bool {
    // SAFETY: Caller contract.
    unsafe { with_engine_mut(engine, false, |eng| eng.reload_user_habits().is_ok()) }
}

/// Serializes the active [`ChimeConfig`] as JSON for the `SwiftUI` Settings window.
///
/// # Safety
///
/// `engine` must be valid. Returned string must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_get_config_json(engine: *mut ChimeEngineHandle) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_ref(engine, std::ptr::null_mut(), |eng| {
            encode_json(eng.config())
        })
    }
}

/// Updates and saves [`ChimeConfig`] from a JSON string emitted by the `SwiftUI` Settings window.
///
/// # Safety
///
/// `engine` and `config_json` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_set_config_json(
    engine: *mut ChimeEngineHandle,
    config_json: *const c_char,
) -> bool {
    if config_json.is_null() {
        return false;
    }
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, false, |eng| {
            let raw = CStr::from_ptr(config_json).to_string_lossy();
            if !raw.trim_start().starts_with('{') {
                return false;
            }
            let Ok(new_cfg) = serde_json::from_str::<ChimeConfig>(&raw) else {
                return false;
            };
            eng.update_config(new_cfg).is_ok()
        })
    }
}

/// Returns live [`chime_core::EngineStatus`] diagnostics as JSON.
///
/// # Safety
///
/// `engine` must be valid. Returned string must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_get_status_json(engine: *mut ChimeEngineHandle) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_ref(engine, std::ptr::null_mut(), |eng| {
            encode_json(&eng.status())
        })
    }
}

/// Ingests sanitized, RAM-only live screen/window/clipboard text into the shared cross-modal
/// entity bus feeding BOTH Keyboard (Stage-1 + Route A) and Voice (`PhoneticRAG` + Pass 1).
///
/// # Safety
///
/// `engine` must be valid; `text` must be a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_ingest_live_context_text(
    engine: *mut ChimeEngineHandle,
    text: *const c_char,
) -> usize {
    if text.is_null() {
        return 0;
    }
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, 0, |eng| {
            let s = CStr::from_ptr(text).to_string_lossy();
            eng.ingest_live_context_text(&s)
        })
    }
}

/// Clears all RAM-only live screen/window/clipboard entities immediately.
///
/// # Safety
///
/// `engine` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_clear_live_context(engine: *mut ChimeEngineHandle) {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, (), ChimeEngine::clear_live_context);
    }
}
