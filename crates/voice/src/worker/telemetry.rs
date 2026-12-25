//! Pass-2 decision-path telemetry counters (`clade:RFC-64` M0.7) and off-path debug WAV
//! recording & auto-pruning.

use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    thread,
    time::{SystemTime, UNIX_EPOCH},
};

/// Cumulative Pass-2 decision-path counters recorded into every flight-recorder `stage_trace`
/// (`clade:RFC-64` M0.7).
struct Pass2DecisionCounters {
    keep: AtomicU64,
    repair: AtomicU64,
    replace_prev: AtomicU64,
    noop: AtomicU64,
    skipped_high_conf: AtomicU64,
    skipped_unavailable: AtomicU64,
    truncated_preflight: AtomicU64,
    fallback_light_clean: AtomicU64,
    other: AtomicU64,
}

static PASS2_DECISIONS: Pass2DecisionCounters = Pass2DecisionCounters {
    keep: AtomicU64::new(0),
    repair: AtomicU64::new(0),
    replace_prev: AtomicU64::new(0),
    noop: AtomicU64::new(0),
    skipped_high_conf: AtomicU64::new(0),
    skipped_unavailable: AtomicU64::new(0),
    truncated_preflight: AtomicU64::new(0),
    fallback_light_clean: AtomicU64::new(0),
    other: AtomicU64::new(0),
};

pub(super) fn record_pass2_decision(
    guard_reason: &str,
    replace_prev: bool,
    noop: bool,
) -> &'static str {
    if guard_reason == "high_conf_skip_pass2" {
        PASS2_DECISIONS
            .skipped_high_conf
            .fetch_add(1, Ordering::Relaxed);
        "skipped_high_conf"
    } else if guard_reason == "rewrite_backend_unavailable" {
        PASS2_DECISIONS
            .skipped_unavailable
            .fetch_add(1, Ordering::Relaxed);
        "skipped_unavailable"
    } else if guard_reason == "preflight_token_budget_skip" {
        PASS2_DECISIONS
            .truncated_preflight
            .fetch_add(1, Ordering::Relaxed);
        "truncated_preflight"
    } else if guard_reason == "stock_acoustic_light_clean_fallback" {
        PASS2_DECISIONS
            .fallback_light_clean
            .fetch_add(1, Ordering::Relaxed);
        "fallback_light_clean"
    } else if noop {
        PASS2_DECISIONS.noop.fetch_add(1, Ordering::Relaxed);
        "noop"
    } else if replace_prev {
        PASS2_DECISIONS.replace_prev.fetch_add(1, Ordering::Relaxed);
        "replace_prev"
    } else if guard_reason.contains("keep") || guard_reason == "none" {
        PASS2_DECISIONS.keep.fetch_add(1, Ordering::Relaxed);
        "keep"
    } else if guard_reason.contains("repair")
        || guard_reason.contains("polish")
        || guard_reason.contains("tagger")
    {
        PASS2_DECISIONS.repair.fetch_add(1, Ordering::Relaxed);
        "repair"
    } else {
        PASS2_DECISIONS.other.fetch_add(1, Ordering::Relaxed);
        "other"
    }
}

pub(super) fn snapshot_pass2_decisions() -> serde_json::Value {
    serde_json::json!({
        "keep": PASS2_DECISIONS.keep.load(Ordering::Relaxed),
        "repair": PASS2_DECISIONS.repair.load(Ordering::Relaxed),
        "replace_prev": PASS2_DECISIONS.replace_prev.load(Ordering::Relaxed),
        "noop": PASS2_DECISIONS.noop.load(Ordering::Relaxed),
        "skipped_high_conf": PASS2_DECISIONS.skipped_high_conf.load(Ordering::Relaxed),
        "skipped_unavailable": PASS2_DECISIONS.skipped_unavailable.load(Ordering::Relaxed),
        "truncated_preflight": PASS2_DECISIONS.truncated_preflight.load(Ordering::Relaxed),
        "fallback_light_clean": PASS2_DECISIONS.fallback_light_clean.load(Ordering::Relaxed),
        "other": PASS2_DECISIONS.other.load(Ordering::Relaxed),
    })
}

/// Reserves the target WAV filename in `< 5 µs` without touching the filesystem so
/// `WorkerMsg::Final` can report `wav_path` immediately while the actual 16-bit RIFF write and
/// 200-clip pruning run asynchronously off the critical latency path.
pub(super) fn plan_debug_wav_path(dir: &Path, pcm_len: usize) -> Option<(PathBuf, String)> {
    if pcm_len == 0 {
        return None;
    }
    let ts_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis());
    let path = dir.join(format!("utt_{ts_ms}.wav"));
    let path_str = path.to_string_lossy().into_owned();
    Some((path, path_str))
}

/// Spawns a detached background thread to write `pcm_16k` as a 16-bit RIFF WAV to `path` and
/// prune older clips beyond the latest `200` utterances so key-up delivery never stalls on disk
/// I/O.
pub(super) fn spawn_save_debug_wav(dir: PathBuf, path: PathBuf, pcm_16k: Vec<f32>) {
    if pcm_16k.is_empty() {
        return;
    }
    let _ = thread::Builder::new()
        .name("chime-voice-wav".into())
        .spawn(move || {
            let _ = write_debug_wav_to_path(&dir, &path, &pcm_16k);
        });
}

pub(super) fn write_debug_wav_to_path(dir: &Path, path: &Path, pcm_16k: &[f32]) -> Option<()> {
    if pcm_16k.is_empty() {
        return None;
    }
    fs::create_dir_all(dir).ok()?;

    let num_samples = u32::try_from(pcm_16k.len()).ok()?;
    let data_bytes = num_samples.checked_mul(2)?;
    let riff_size = data_bytes.checked_add(36)?;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&1u16.to_le_bytes()); // mono
    buf.extend_from_slice(&16_000u32.to_le_bytes()); // 16 kHz
    buf.extend_from_slice(&32_000u32.to_le_bytes()); // byte rate
    buf.extend_from_slice(&2u16.to_le_bytes()); // block align
    buf.extend_from_slice(&16u16.to_le_bytes()); // bits/sample
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in pcm_16k {
        let clamped = s.clamp(-1.0, 1.0);
        #[allow(clippy::cast_possible_truncation)]
        let q = (clamped * 32_767.0).round() as i16;
        buf.extend_from_slice(&q.to_le_bytes());
    }
    fs::write(path, &buf).ok()?;

    // Auto-prune oldest WAVs if > 200 files exist.
    if let Ok(entries) = fs::read_dir(dir) {
        let mut wavs: Vec<PathBuf> = entries
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "wav"))
            .collect();
        if wavs.len() > 200 {
            wavs.sort();
            for old in wavs.iter().take(wavs.len() - 200) {
                let _ = fs::remove_file(old);
            }
        }
    }
    Some(())
}
