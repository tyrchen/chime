//! Narrow C-ABI hourglass waist bridging `chime-core` to Swift 6 (`@MainActor` `AppKit`/IMK
//! on `macOS` and pure `UIKit` keyboard extension on `iOS`).

mod config_sync;
mod keyboard;
#[cfg(feature = "voice-mlx")]
mod voice;
mod voice_evolution;

use std::{
    ffi::{CStr, CString, c_char, c_void},
    panic::{AssertUnwindSafe, catch_unwind},
    path::PathBuf,
    sync::{Mutex, PoisonError},
    time::{SystemTime, UNIX_EPOCH},
};

use chime_core::{ChimeConfig, ChimeEngine};
pub use config_sync::*;
pub use keyboard::*;
#[cfg(feature = "voice-mlx")]
pub use voice::*;
pub use voice_evolution::*;

/// Opaque handle owned by Swift's `@MainActor final class ChimeEngineBridge`.
///
/// Internally synchronized with a [`Mutex`] so concurrent C-ABI calls (e.g., background
/// persistence, voice callbacks, or multi-threaded host probes) can never alias `&mut ChimeEngine`.
#[derive(Debug)]
pub struct ChimeEngineHandle {
    inner: Mutex<ChimeEngine>,
}

pub(crate) fn current_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Panic boundary ensuring no Rust panic can ever unwind across an `extern "C"` ABI boundary and
/// abort the host `macOS` `IMKServer` process.
pub(crate) fn ffi_guard<T>(fallback: T, f: impl FnOnce() -> T) -> T {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(fallback)
}

pub(crate) fn to_c_string(s: &str) -> *mut c_char {
    if !s.as_bytes().contains(&0) {
        return CString::new(s).map_or(std::ptr::null_mut(), CString::into_raw);
    }
    CString::new(s.replace('\0', "")).map_or(std::ptr::null_mut(), CString::into_raw)
}

/// Serializes `val` directly into a NUL-terminated JSON `Vec<u8>` buffer (single allocation).
pub(crate) fn encode_json<T: serde::Serialize>(val: &T) -> *mut c_char {
    let mut buf = Vec::with_capacity(256);
    if serde_json::to_writer(&mut buf, val).is_err() {
        buf.clear();
        buf.extend_from_slice(b"{}");
    }
    if buf.contains(&0) {
        buf.retain(|&b| b != 0);
    }
    buf.push(0);
    CString::from_vec_with_nul(buf).map_or(std::ptr::null_mut(), CString::into_raw)
}

pub(crate) unsafe fn with_engine_mut<T>(
    engine: *mut ChimeEngineHandle,
    fallback: T,
    f: impl FnOnce(&mut ChimeEngine) -> T,
) -> T {
    if engine.is_null() {
        return fallback;
    }
    ffi_guard(fallback, || {
        // SAFETY: Caller guarantees `engine` points to a live `ChimeEngineHandle`.
        // Only a shared reference is formed before locking the internal `Mutex`, preventing
        // aliasing `&mut` UB under concurrent FFI threads.
        let eng = unsafe { &*engine };
        let mut guard = eng.inner.lock().unwrap_or_else(PoisonError::into_inner);
        f(&mut guard)
    })
}

pub(crate) unsafe fn with_engine_ref<T>(
    engine: *mut ChimeEngineHandle,
    fallback: T,
    f: impl FnOnce(&ChimeEngine) -> T,
) -> T {
    if engine.is_null() {
        return fallback;
    }
    ffi_guard(fallback, || {
        // SAFETY: Caller guarantees `engine` points to a live `ChimeEngineHandle`.
        let eng = unsafe { &*engine };
        let guard = eng.inner.lock().unwrap_or_else(PoisonError::into_inner);
        f(&guard)
    })
}

pub(crate) unsafe fn opt_cstr_to_path(ptr: *const c_char) -> Option<PathBuf> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: Caller passes either null or a valid NUL-terminated UTF-8 string.
    let s = unsafe { CStr::from_ptr(ptr) }.to_string_lossy();
    if s.is_empty() {
        None
    } else {
        Some(PathBuf::from(s.into_owned()))
    }
}

/// Allocates an in-memory [`ChimeEngineHandle`] configured with default settings.
#[unsafe(no_mangle)]
pub extern "C" fn chime_engine_new() -> *mut ChimeEngineHandle {
    ffi_guard(std::ptr::null_mut(), || {
        Box::into_raw(Box::new(ChimeEngineHandle {
            inner: Mutex::new(ChimeEngine::new(ChimeConfig::default())),
        }))
    })
}

/// Allocates a persistent [`ChimeEngineHandle`] backed by `app_support_dir` (`config.toml`,
/// `user_store.db`, `dicts/`, `neural/`) and optional `bundle_resources_dir/core.imedict`.
///
/// # Safety
///
/// Both pointers must be either null or valid NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_engine_new_with_dirs(
    app_support_dir: *const c_char,
    bundle_resources_dir: *const c_char,
) -> *mut ChimeEngineHandle {
    ffi_guard(std::ptr::null_mut(), || {
        // SAFETY: Validated by `opt_cstr_to_path` precondition.
        let support = unsafe { opt_cstr_to_path(app_support_dir) };
        // SAFETY: Validated by `opt_cstr_to_path` precondition.
        let res = unsafe { opt_cstr_to_path(bundle_resources_dir) };

        let inner = if let Some(dir) = support {
            ChimeEngine::with_data_dir(&dir, res.as_deref()).unwrap_or_default()
        } else {
            ChimeEngine::default()
        };
        Box::into_raw(Box::new(ChimeEngineHandle {
            inner: Mutex::new(inner),
        }))
    })
}

/// Frees a [`ChimeEngineHandle`] previously created by [`chime_engine_new`] or
/// [`chime_engine_new_with_dirs`].
///
/// # Safety
///
/// `engine` must be null or a valid un-freed pointer returned by `chime_engine_new*`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_engine_free(engine: *mut ChimeEngineHandle) {
    if !engine.is_null() {
        ffi_guard((), || {
            // SAFETY: Allocated via `Box::into_raw`.
            unsafe {
                drop(Box::from_raw(engine));
            }
        });
    }
}

/// Creates a lightweight session for `app_bundle_id` and returns its `session_id`.
///
/// # Safety
///
/// `engine` must be valid; `app_bundle_id` may be null or a valid NUL-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_session_create(
    engine: *mut ChimeEngineHandle,
    app_bundle_id: *const c_char,
) -> u64 {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, 0, |eng| {
            let bundle = if app_bundle_id.is_null() {
                String::new()
            } else {
                // SAFETY: Valid NUL-terminated string when non-null.
                CStr::from_ptr(app_bundle_id).to_string_lossy().into_owned()
            };
            eng.create_session(bundle)
        })
    }
}

/// Destroys `session_id` when an `IMKInputController` deactivates.
///
/// # Safety
///
/// `engine` must be null or a valid pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_session_destroy(engine: *mut ChimeEngineHandle, session_id: u64) {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, (), |eng| eng.destroy_session(session_id));
    }
}

/// Resets active preedit state in `session_id`.
///
/// # Safety
///
/// `engine` must be null or a valid pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_reset_session(engine: *mut ChimeEngineHandle, session_id: u64) {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, (), |eng| eng.reset_session(session_id));
    }
}

/// Clears active preedit on `IMKInputController.commitComposition` without wiping post-commit
/// `ghost_suggestion` (`⇥ 联想`)!
///
/// # Safety
///
/// `engine` must be valid. Non-null return must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_commit_composition(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, std::ptr::null_mut(), |eng| {
            encode_json(&eng.commit_composition_if_active(session_id))
        })
    }
}

/// Synchronizes `session_id`'s sliding `left_context` window from the host app's live text before
/// cursor when idle.
///
/// # Safety
///
/// `engine` must be valid; `surrounding_left` may be null or a valid NUL-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_sync_context(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
    surrounding_left: *const c_char,
) {
    if surrounding_left.is_null() {
        return;
    }
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, (), |eng| {
            let text = CStr::from_ptr(surrounding_left).to_string_lossy();
            eng.sync_surrounding_context(session_id, &text);
        });
    }
}

/// Synchronizes both left and right surrounding document text around the cursor (`clade:RFC-64`
/// M2.6).
///
/// # Safety
///
/// `engine` must be valid; `surrounding_left` and `surrounding_right` may be null or valid
/// NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_sync_context_ex(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
    surrounding_left: *const c_char,
    surrounding_right: *const c_char,
) {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, (), |eng| {
            let left = if surrounding_left.is_null() {
                std::borrow::Cow::Borrowed("")
            } else {
                CStr::from_ptr(surrounding_left).to_string_lossy()
            };
            let right = if surrounding_right.is_null() {
                std::borrow::Cow::Borrowed("")
            } else {
                CStr::from_ptr(surrounding_right).to_string_lossy()
            };
            eng.sync_surrounding_context_with_right(session_id, &left, &right);
        });
    }
}

/// C callback signature fired by the background Metal GPU worker immediately upon emitting an
/// asynchronous Route-A, rerank, or ghost result (`clade:RFC-64` M4.2).
///
/// The callback MUST be non-blocking and thread-safe (e.g., `DispatchQueue.main.async`).
pub type ChimeAsyncWakeCallbackFn = unsafe extern "C" fn(ctx: *mut c_void);

#[cfg(feature = "neural-mlx")]
struct SendWakeCtx(*mut c_void);
#[cfg(feature = "neural-mlx")]
impl SendWakeCtx {
    const fn as_ptr(&self) -> *mut c_void {
        self.0
    }
}
// SAFETY: Caller guarantees `ctx` remains valid and thread-safe until unregistered (pass `NULL`
// callback) or engine destruction.
#[cfg(feature = "neural-mlx")]
unsafe impl Send for SendWakeCtx {}
#[cfg(feature = "neural-mlx")]
unsafe impl Sync for SendWakeCtx {}

/// Registers (or clears when `cb` is `NULL`) a push-notification callback invoked from the GPU
/// worker thread whenever an async result is ready to poll (`clade:RFC-64` M4.2).
///
/// # Safety
///
/// `engine` must be valid. When `cb` is `Some`, `ctx` must remain valid and safe to pass across
/// threads until unregistered via `cb = None` or `chime_engine_free(engine)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_register_async_wake_callback(
    engine: *mut ChimeEngineHandle,
    ctx: *mut c_void,
    cb: Option<ChimeAsyncWakeCallbackFn>,
) {
    #[cfg(feature = "neural-mlx")]
    {
        let wrapped = cb.map(|cb_fn| {
            let wake_ctx = SendWakeCtx(ctx);
            let cb_arc: chime_core::AsyncWakeCallback = std::sync::Arc::new(move || {
                // SAFETY: Caller guarantees `cb_fn` and `wake_ctx` are thread-safe and valid.
                unsafe {
                    cb_fn(wake_ctx.as_ptr());
                }
            });
            cb_arc
        });
        // SAFETY: Caller contract.
        unsafe {
            with_engine_mut(engine, (), |eng| {
                eng.set_async_wake_callback(wrapped);
            });
        }
    }
    #[cfg(not(feature = "neural-mlx"))]
    let _ = (engine, ctx, cb);
}

/// Frees a C string returned by any `chime_*` FFI function.
///
/// # Safety
///
/// `ptr` must be null or a pointer previously returned by `chime_*`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_string_free(ptr: *mut c_char) {
    if !ptr.is_null() {
        ffi_guard((), || {
            // SAFETY: `ptr` was allocated via `CString::into_raw`.
            unsafe {
                drop(CString::from_raw(ptr));
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use chime_core::EngineResponse;

    use super::{keyboard::parse_touch_neighbors_json, *};

    #[test]
    fn test_should_parse_2d_touch_neighbors_json_safely() {
        let hint = parse_touch_neighbors_json(
            r#"[{"key":"i","cost":0.22},{"key":112,"cost":0.75},{"key":"invalid","cost":0.1}]"#,
        );
        assert_eq!(hint.neighbors.len(), 2);
        assert_eq!(hint.neighbors[0].key, b'i');
        assert!((hint.neighbors[0].cost - 0.22).abs() < 1e-4);
        assert_eq!(hint.neighbors[1].key, b'p');
        assert!((hint.neighbors[1].cost - 0.75).abs() < 1e-4);

        let empty = parse_touch_neighbors_json("not-json");
        assert!(empty.neighbors.is_empty());
    }

    unsafe extern "C" fn mock_guided_scorer(
        ctx: *mut c_void,
        _left_context: *const c_char,
        candidates: *const *const c_char,
        candidate_count: usize,
        out_scores: *mut f32,
    ) -> bool {
        if !ctx.is_null() {
            // SAFETY: Test passes a valid `&mut usize` counter.
            let calls = unsafe { &mut *ctx.cast::<usize>() };
            *calls += 1;
        }
        for i in 0..candidate_count {
            // SAFETY: `candidates` and `out_scores` have `candidate_count` elements.
            let ptr = unsafe { *candidates.add(i) };
            let text = unsafe { CStr::from_ptr(ptr) }.to_string_lossy();
            let score = if text.contains('得') { 4.0 } else { 0.0 };
            unsafe {
                *out_scores.add(i) = score;
            }
        }
        true
    }

    #[test]
    fn test_guided_rescore_ffi_respects_generation_and_invokes_callback()
    -> Result<(), Box<dyn std::error::Error>> {
        let engine = chime_engine_new();
        assert!(!engine.is_null());
        let bundle = CString::new("app.tyrchen.chime.ios")?;
        // SAFETY: Valid engine and C string.
        let sid = unsafe { chime_session_create(engine, bundle.as_ptr()) };
        assert_ne!(sid, 0);

        let mut last_gen = 0u64;
        for ch in b"wode" {
            // SAFETY: Valid engine and session id.
            let ptr = unsafe { chime_process_key(engine, sid, *ch, 0, false, false, false) };
            assert!(!ptr.is_null());
            let json = unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned();
            unsafe { chime_string_free(ptr) };
            let resp: EngineResponse = serde_json::from_str(&json)?;
            last_gen = resp.generation_id;
        }
        assert!(last_gen > 0);

        // Stale generation returns NULL without invoking callback.
        let mut call_count = 0usize;
        // SAFETY: Valid engine, session id, and callback context.
        let stale = unsafe {
            chime_session_rescore_guided(
                engine,
                sid,
                last_gen.saturating_sub(1),
                (&raw mut call_count).cast::<c_void>(),
                Some(mock_guided_scorer),
            )
        };
        assert!(stale.is_null());
        assert_eq!(call_count, 0);

        // Current generation invokes callback and returns valid JSON snapshot.
        // SAFETY: Valid engine, session id, and callback context.
        let fresh = unsafe {
            chime_session_rescore_guided(
                engine,
                sid,
                last_gen,
                (&raw mut call_count).cast::<c_void>(),
                Some(mock_guided_scorer),
            )
        };
        assert!(!fresh.is_null());
        assert!(call_count >= 1);
        let json = unsafe { CStr::from_ptr(fresh) }
            .to_string_lossy()
            .into_owned();
        unsafe { chime_string_free(fresh) };
        let resp: EngineResponse = serde_json::from_str(&json)?;
        assert!(
            resp.candidates
                .first()
                .is_some_and(|c| c.text.contains('得'))
        );

        // SAFETY: Clean up test engine.
        unsafe { chime_engine_free(engine) };
        Ok(())
    }

    unsafe extern "C" fn noop_wake_cb(_ctx: *mut c_void) {}

    #[test]
    fn rfc64_p5_ffi_fuzz_json_and_null_safety() -> Result<(), Box<dyn std::error::Error>> {
        let engine = chime_engine_new();
        assert!(!engine.is_null());

        // Null-engine / null-string safety across FFI boundaries.
        unsafe {
            chime_sync_context_ex(std::ptr::null_mut(), 0, std::ptr::null(), std::ptr::null());
            chime_register_async_wake_callback(engine, std::ptr::null_mut(), Some(noop_wake_cb));
            chime_register_async_wake_callback(engine, std::ptr::null_mut(), None);
        }

        let bundle = CString::new("app.tyrchen.chime.fuzz")?;
        let sid = unsafe { chime_session_create(engine, bundle.as_ptr()) };
        assert_ne!(sid, 0);

        let left = CString::new("前面有一段上下文")?;
        let right = CString::new("后面还有文本")?;
        unsafe {
            chime_sync_context_ex(engine, sid, left.as_ptr(), right.as_ptr());
            chime_sync_context_ex(engine, sid, std::ptr::null(), std::ptr::null());
        }

        // Malformed / adversarial JSON must return false or safe error JSON without panicking.
        for bad in [
            "",
            "{",
            "[]",
            "null",
            "{\"unknown_field\": 123}",
            "{\"page_size\": -999999999999999999999}",
        ] {
            let cstr = CString::new(bad)?;
            let ok = unsafe { chime_set_config_json(engine, cstr.as_ptr()) };
            let _ = ok;
            let sync_ptr = unsafe { chime_import_user_sync_json(engine, cstr.as_ptr()) };
            if !sync_ptr.is_null() {
                unsafe { chime_string_free(sync_ptr) };
            }
        }

        let counters_ptr = unsafe { chime_runtime_counters_json(engine) };
        assert!(!counters_ptr.is_null());
        let counters_json = unsafe { CStr::from_ptr(counters_ptr) }
            .to_string_lossy()
            .into_owned();
        unsafe { chime_string_free(counters_ptr) };
        let parsed: serde_json::Value = serde_json::from_str(&counters_json)?;
        assert!(parsed.get("freeze_window_triggered").is_some());

        // Fuzz arbitrary ASCII bytes and key codes through `chime_process_key`.
        for b in [0u8, b'a', b'z', b' ', b'\'', b'1', 0x7F, 0xFF] {
            let ptr = unsafe { chime_process_key(engine, sid, b, 0, false, false, false) };
            assert!(!ptr.is_null());
            unsafe { chime_string_free(ptr) };
        }

        unsafe { chime_engine_free(engine) };
        Ok(())
    }
}
