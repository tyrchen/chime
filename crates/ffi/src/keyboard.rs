//! Keyboard input, candidate selection, paging, touch-neighbor decoding, and external guided
//! reranking C-ABI exports.

use std::{
    ffi::{CStr, CString, c_char, c_void},
    sync::Arc,
};

use chime_core::{Candidate, EngineResponse, KeyEvent, NeuralReranker, TouchKeyAlt, TouchKeyHint};
use serde::Deserialize;

use crate::{ChimeEngineHandle, current_epoch_secs, encode_json, with_engine_mut, with_engine_ref};

/// Toggles inline English mode on a clean `< 250ms` single Left-Shift tap, returning JSON.
///
/// # Safety
///
/// `engine` must be valid. Returned string must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_toggle_english(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, std::ptr::null_mut(), |eng| {
            let resp: EngineResponse = eng.toggle_inline_english(session_id);
            encode_json(&resp)
        })
    }
}

/// Toggles Chinese full-width (`。，`) vs ASCII (`.,`) punctuation, persisting to `config.toml`.
///
/// # Safety
///
/// `engine` must be valid. Returned string must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_toggle_punctuation(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, std::ptr::null_mut(), |eng| {
            let resp: EngineResponse = eng.toggle_punctuation(session_id);
            encode_json(&resp)
        })
    }
}

/// Toggles Chinese-English/number Pangu auto-spacing, persisting to `config.toml`.
///
/// # Safety
///
/// `engine` must be valid. Returned string must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_toggle_pangu_spacing(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, std::ptr::null_mut(), |eng| {
            let resp: EngineResponse = eng.toggle_pangu_spacing(session_id);
            encode_json(&resp)
        })
    }
}

/// Toggles the Doubao-style `5x5` expanded candidate grid (`grid_expanded`).
///
/// # Safety
///
/// `engine` must be valid. Returned string must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_toggle_grid(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, std::ptr::null_mut(), |eng| {
            let resp: EngineResponse = eng.toggle_grid_expanded(session_id);
            encode_json(&resp)
        })
    }
}

/// Processes a single key event synchronously and returns a newly allocated JSON snapshot string.
///
/// # Safety
///
/// `engine` must be valid. Returned string must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_process_key(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
    ascii_char: u8,
    key_code: u16,
    shift: bool,
    has_command_or_ctrl: bool,
    secure_input: bool,
) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, std::ptr::null_mut(), |eng| {
            let resp = eng.process_key(
                session_id,
                KeyEvent {
                    ascii_char,
                    key_code,
                    shift,
                    has_command_or_ctrl,
                    secure_input,
                },
                current_epoch_secs(),
            );
            encode_json(&resp)
        })
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum JsonTouchKey {
    Char(String),
    Byte(u8),
}

#[derive(Debug, Deserialize)]
struct JsonTouchNeighbor {
    key: JsonTouchKey,
    cost: f32,
}

pub(crate) fn parse_touch_neighbors_json(raw: &str) -> TouchKeyHint {
    let mut hint = TouchKeyHint::default();
    let Ok(items) = serde_json::from_str::<Vec<JsonTouchNeighbor>>(raw) else {
        return hint;
    };
    for item in items {
        if hint.neighbors.len() >= 3 || !item.cost.is_finite() || item.cost < 0.0 {
            continue;
        }
        let key_byte = match item.key {
            JsonTouchKey::Byte(b) => b.to_ascii_lowercase(),
            JsonTouchKey::Char(s) => {
                let bytes = s.as_bytes();
                if bytes.len() == 1 {
                    bytes[0].to_ascii_lowercase()
                } else {
                    continue;
                }
            }
        };
        if key_byte.is_ascii_lowercase() {
            hint.neighbors.push(TouchKeyAlt {
                key: key_byte,
                cost: item.cost,
            });
        }
    }
    hint
}

/// Processes a single key event with optional 2D touchscreen neighbor hints encoded as a JSON
/// array of `[{"key": "i", "cost": 0.25}, ...]` (`DES-359 §4.2`).
///
/// # Safety
///
/// `engine` must be valid; `neighbors_json` may be null or a valid NUL-terminated UTF-8 JSON
/// string. Returned string must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_engine_key_with_neighbors_json(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
    ascii_char: u8,
    key_code: u16,
    shift: bool,
    has_command_or_ctrl: bool,
    secure_input: bool,
    neighbors_json: *const c_char,
) -> *mut c_char {
    if engine.is_null() {
        return std::ptr::null_mut();
    }
    let hint = if neighbors_json.is_null() {
        TouchKeyHint::default()
    } else {
        // SAFETY: Caller guarantees valid NUL-terminated UTF-8 C string when non-null.
        let raw = unsafe { CStr::from_ptr(neighbors_json) }.to_string_lossy();
        parse_touch_neighbors_json(&raw)
    };
    // SAFETY: `engine` is valid and non-null.
    let eng = unsafe { &mut *engine };
    let resp = eng.inner.process_key_with_touch_hint(
        session_id,
        KeyEvent {
            ascii_char,
            key_code,
            shift,
            has_command_or_ctrl,
            secure_input,
        },
        hint,
        current_epoch_secs(),
    );
    encode_json(&resp)
}

/// Flushes transient caches and trims `SQLite` page caches on OS memory warnings (iOS Jetsam
/// headroom safeguard).
///
/// # Safety
///
/// `engine` must be null or a valid pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_engine_memory_warning(engine: *mut ChimeEngineHandle) {
    if !engine.is_null() {
        // SAFETY: `engine` is valid and non-null.
        let eng = unsafe { &mut *engine };
        eng.inner.handle_memory_warning();
    }
}

/// Selects candidate `index` (0-based on active page) and returns a newly allocated JSON snapshot.
///
/// # Safety
///
/// `engine` must be valid. Returned string must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_select_candidate(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
    index: usize,
) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, std::ptr::null_mut(), |eng| {
            encode_json(&eng.select_candidate(session_id, index, current_epoch_secs()))
        })
    }
}

/// Selects candidate `global_index` (0-based across all ranked candidates) and returns a newly
/// allocated JSON `EngineResponse` snapshot.
///
/// # Safety
///
/// `engine` must be valid. Returned string must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_select_candidate_global(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
    global_index: usize,
) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, std::ptr::null_mut(), |eng| {
            encode_json(&eng.select_candidate_global(
                session_id,
                global_index,
                current_epoch_secs(),
            ))
        })
    }
}

/// Returns a newly allocated JSON `CandidateSliceResponse` covering `offset..offset+limit` of the
/// session's ranked candidate list without mutating page state.
///
/// # Safety
///
/// `engine` must be valid. Returned string must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_candidates_slice(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
    offset: usize,
    limit: usize,
) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, std::ptr::null_mut(), |eng| {
            encode_json(&eng.candidates_slice(session_id, offset, limit))
        })
    }
}

/// Demotes or removes a learned candidate at `global_index` and returns a refreshed JSON
/// `EngineResponse` snapshot.
///
/// # Safety
///
/// `engine` must be valid. Returned string must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_demote_candidate_global(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
    global_index: usize,
) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, std::ptr::null_mut(), |eng| {
            encode_json(&eng.demote_candidate_global(
                session_id,
                global_index,
                current_epoch_secs(),
            ))
        })
    }
}

/// Replaces the session's raw composing buffer (e.g. inserting `'` syllable splits or truncating
/// back to an earlier syllable) and returns a refreshed JSON `EngineResponse` snapshot.
///
/// # Safety
///
/// `engine` must be valid and `raw_utf8` must be null or a valid NUL-terminated UTF-8 string.
/// Returned string must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_edit_preedit_raw(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
    raw_utf8: *const c_char,
) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, std::ptr::null_mut(), |eng| {
            let raw = if raw_utf8.is_null() {
                std::borrow::Cow::Borrowed("")
            } else {
                CStr::from_ptr(raw_utf8).to_string_lossy()
            };
            encode_json(&eng.edit_preedit_raw(session_id, &raw, current_epoch_secs()))
        })
    }
}

/// Polls completed asynchronous Stage-2 neural reranks. Returns null if no update is ready,
/// or a JSON `EngineResponse` string if `session_id`'s candidates were updated.
///
/// # Safety
///
/// `engine` must be valid. Non-null return must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_poll_async_rerank(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_mut(engine, std::ptr::null_mut(), |eng| {
            eng.poll_async_rerank(session_id)
                .map_or(std::ptr::null_mut(), |resp| encode_json(&resp))
        })
    }
}

/// Returns a JSON snapshot of runtime diagnostic counters (`freeze_window_triggered`,
/// `commit_stage1_under_80ms_rule`, `tier2_changed_top1`, `tier2_displayed`, etc.) for
/// flight-recorder diagnostics (`clade:RFC-64` M0.7).
///
/// # Safety
///
/// `engine` must be valid. Non-null return must be freed via [`chime_string_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_runtime_counters_json(
    engine: *mut ChimeEngineHandle,
) -> *mut c_char {
    // SAFETY: Caller contract.
    unsafe {
        with_engine_ref(engine, std::ptr::null_mut(), |eng| {
            encode_json(&eng.runtime_counters())
        })
    }
}

/// Returns `true` while `session_id` still has pending asynchronous Route A or Phase-2 Tier-2
/// neural work for its current generation so macOS polling continues until Tier-2 lands
/// (`clade:RFC-64` M1.3).
///
/// # Safety
///
/// `engine` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_has_pending_async_work(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
) -> bool {
    // SAFETY: Caller contract.
    unsafe { with_engine_ref(engine, false, |eng| eng.has_pending_async_work(session_id)) }
}

/// C callback used by [`chime_session_rescore_guided`] to score a batch of candidate prefixes or
/// full sentences on an external accelerator (such as iOS `CoreML` Apple Neural Engine).
///
/// The callback writes `candidate_count` additive log-likelihood scores into `out_scores` and
/// returns `true` on success or `false` on degradation/cancellation.
pub type ChimeExternalBatchScorerFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    left_context: *const c_char,
    candidates: *const *const c_char,
    candidate_count: usize,
    out_scores: *mut f32,
) -> bool;

struct CallbackNeuralReranker {
    ctx: *mut c_void,
    scorer_fn: ChimeExternalBatchScorerFn,
}

impl std::fmt::Debug for CallbackNeuralReranker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CallbackNeuralReranker").finish()
    }
}

// SAFETY: `CallbackNeuralReranker` is exclusively used synchronously within the duration of a
// single `chime_session_rescore_guided` call on the caller's thread and never escapes.
unsafe impl Send for CallbackNeuralReranker {}
// SAFETY: Same synchronous single-thread lifetime invariant as `Send`.
unsafe impl Sync for CallbackNeuralReranker {}

impl CallbackNeuralReranker {
    fn invoke_batch(&self, left_context: &str, candidates: &[Candidate]) -> Vec<f32> {
        if candidates.is_empty() {
            return Vec::new();
        }
        let Ok(c_left) = CString::new(left_context.replace('\0', "")) else {
            return vec![0.0; candidates.len()];
        };
        let c_cands: Vec<CString> = candidates
            .iter()
            .map(|c| CString::new(c.text.replace('\0', "")).unwrap_or_else(|_| CString::default()))
            .collect();
        let ptrs: Vec<*const c_char> = c_cands.iter().map(|s| s.as_ptr()).collect();
        let mut out = vec![0.0_f32; candidates.len()];
        // SAFETY: All CString buffers and `out` remain live and valid for the duration of the
        // synchronous callback invocation.
        let ok = unsafe {
            (self.scorer_fn)(
                self.ctx,
                c_left.as_ptr(),
                ptrs.as_ptr(),
                ptrs.len(),
                out.as_mut_ptr(),
            )
        };
        if ok {
            for v in &mut out {
                if !v.is_finite() {
                    *v = 0.0;
                }
            }
            out
        } else {
            vec![0.0; candidates.len()]
        }
    }
}

impl NeuralReranker for CallbackNeuralReranker {
    fn score_batch(
        &self,
        left_context: &str,
        _app_bundle_id: &str,
        candidates: &[Candidate],
    ) -> Vec<f32> {
        self.invoke_batch(left_context, candidates)
    }

    fn score_open_prefix_batch(
        &self,
        left_context: &str,
        _app_bundle_id: &str,
        candidates: &[Candidate],
    ) -> Vec<f32> {
        self.invoke_batch(left_context, candidates)
    }
}

/// Synchronously re-decodes an active composing session with an external batch scorer callback
/// (for example iOS `CoreMLMicroReranker` on ANE) to enable mid-sentence open-prefix beam
/// guidance, full-sentence reranking, and `{的, 地, 得}` polish (`RES-150 Wave 11c`).
///
/// Returns `NULL` if `generation_id` is stale, `scorer_fn` is null, or the session is not
/// eligible. Non-null return must be freed via [`chime_string_free`].
///
/// # Safety
///
/// `engine` must be valid, and `scorer_ctx` must remain valid for all synchronous invocations of
/// `scorer_fn` before this function returns.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_session_rescore_guided(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
    generation_id: u64,
    scorer_ctx: *mut c_void,
    scorer_fn: Option<ChimeExternalBatchScorerFn>,
) -> *mut c_char {
    let Some(scorer_fn) = scorer_fn else {
        return std::ptr::null_mut();
    };
    let reranker: Arc<dyn NeuralReranker> = Arc::new(CallbackNeuralReranker {
        ctx: scorer_ctx,
        scorer_fn,
    });
    // SAFETY: Caller contract guarantees `engine` and `scorer_ctx` are valid for this call.
    unsafe {
        with_engine_mut(engine, std::ptr::null_mut(), |eng| {
            eng.rescore_session_with_external_reranker(
                session_id,
                generation_id,
                &reranker,
                current_epoch_secs(),
            )
            .map_or(std::ptr::null_mut(), |resp| encode_json(&resp))
        })
    }
}

/// Returns a 26-bit lowercase ASCII bitmask (`bit 0 = 'a' .. bit 25 = 'z'`) of keys that can
/// validly continue `session_id`'s trailing syllable (`DES-370 §1.1`).
///
/// # Safety
///
/// `engine` must be null or a valid pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_engine_valid_next_pinyin_keys(
    engine: *mut ChimeEngineHandle,
    session_id: u64,
) -> u32 {
    if engine.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees `engine` is valid when non-null.
    let eng = unsafe { &*engine };
    eng.inner.valid_next_pinyin_keys(session_id)
}
