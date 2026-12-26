//! Adaptive streaming preview scheduling, GPU duty-cycle throttling, and trailing-silence
//! settling (`GitHub #101`).

use std::time::Duration;

use crate::mel::SAMPLE_RATE;

/// Target frame period between incremental streaming preview decodes on short utterances (`< 8 s`,
/// ~7.5 FPS smooth live text + warm `stream_cache` tail; lock-free `PreviewCancel` aborts
/// immediately on `Fn` key-up).
pub(super) const STREAM_PREVIEW_INTERVAL: Duration = Duration::from_millis(130);
/// Target frame period between previews on medium utterances (`8 s .. 12 s`).
pub(super) const STREAM_PREVIEW_INTERVAL_MEDIUM: Duration = Duration::from_millis(220);
/// Target frame period between previews on long utterances (`12 s .. 20 s`).
pub(super) const STREAM_PREVIEW_INTERVAL_LONG: Duration = Duration::from_millis(360);
/// Target frame period between previews on very long utterances (`>= 20 s`) to avoid saturating
/// GPU KV prefill over stabilized tokens (GitHub #101).
pub(super) const STREAM_PREVIEW_INTERVAL_VERY_LONG: Duration = Duration::from_millis(520);

/// Returns the adaptive target preview frame period for the current active PCM buffer length.
pub(super) const fn effective_preview_interval(active_pcm_samples: usize) -> Duration {
    if active_pcm_samples >= SAMPLE_RATE * 20 {
        STREAM_PREVIEW_INTERVAL_VERY_LONG
    } else if active_pcm_samples >= SAMPLE_RATE * 12 {
        STREAM_PREVIEW_INTERVAL_LONG
    } else if active_pcm_samples >= SAMPLE_RATE * 8 {
        STREAM_PREVIEW_INTERVAL_MEDIUM
    } else {
        STREAM_PREVIEW_INTERVAL
    }
}

/// Minimum newly captured audio (`0.12 s`) before triggering another live preview decode on short
/// utterances.
const STREAM_MIN_NEW_SAMPLES: usize = (SAMPLE_RATE * 12) / 100;

/// Scales the minimum new-audio delta with utterance length so long utterances do not re-prefill
/// the entire stabilized text prefix for tiny 120 ms slices (GitHub #101).
pub(super) const fn effective_min_new_samples(active_pcm_samples: usize) -> usize {
    if active_pcm_samples >= SAMPLE_RATE * 12 {
        (SAMPLE_RATE * 32) / 100
    } else if active_pcm_samples >= SAMPLE_RATE * 8 {
        (SAMPLE_RATE * 20) / 100
    } else {
        STREAM_MIN_NEW_SAMPLES
    }
}

/// Minimum trailing silence (`0.25 s`) before a final settling preview is allowed to park GPU
/// streaming previews until new speech resumes (GitHub #101).
pub(super) const STREAM_SILENCE_SETTLE_SAMPLES: usize = (SAMPLE_RATE * 25) / 100;
/// Minimum new speech duration (`0.04 s`) past the settled speech boundary to wake previews back
/// up after a silence pause.
pub(super) const STREAM_SPEECH_WAKE_SAMPLES: usize = (SAMPLE_RATE * 4) / 100;

/// Computes the post-preview idle breather:
/// - Short utterances (`< 8 s`) keep a crisp `35 ms` floor so live previews stay responsive and
///   `StreamCache` stays warm for `fn_up` even when another GPU workload is running concurrently.
/// - Long utterances (`>= 8 s`) enforce a `<= 50%` GPU duty-cycle breather (`60..=480 ms`) so
///   160-token KV prefills never pin Metal continuously (GitHub #101).
#[must_use]
pub fn preview_gpu_cooldown(active_pcm_samples: usize, preview_elapsed: Duration) -> Duration {
    if active_pcm_samples < SAMPLE_RATE * 8 {
        Duration::from_millis(35)
    } else {
        preview_elapsed.clamp(Duration::from_millis(60), Duration::from_millis(480))
    }
}

/// Decides whether streaming preview should run given the current active audio length, trailing
/// silence, and previous preview speech boundary (`GitHub #101`).
///
/// Returns `(should_run, mark_settled_at_speech_end)`:
/// - On the first preview (`last_preview_samples == 0`), requires overall `has_any_speech`.
/// - During active speech (`speech_end` advanced), runs normally.
/// - Once speech stops (`trailing_silence >= 0.25 s`), allows at most ONE final settling preview so
///   the trailing syllable and punctuation stabilize, then parks previews at 0% GPU until new
///   speech resumes.
#[must_use]
pub fn should_trigger_streaming_preview(
    active_pcm_len: usize,
    trailing_silence_samples: usize,
    last_preview_samples: usize,
    last_preview_speech_end: usize,
    silence_settled_speech_end: Option<usize>,
    has_any_speech: bool,
) -> (bool, Option<usize>) {
    if !has_any_speech {
        return (false, None);
    }
    let speech_end = active_pcm_len.saturating_sub(trailing_silence_samples);
    if last_preview_samples == 0 {
        let settled = (trailing_silence_samples >= STREAM_SILENCE_SETTLE_SAMPLES && speech_end > 0)
            .then_some(speech_end);
        return (true, settled);
    }
    // Already settled in trailing silence: stay parked at 0% GPU until genuine new speech arrives.
    if let Some(settled_end) = silence_settled_speech_end {
        if speech_end <= settled_end.saturating_add(STREAM_SPEECH_WAKE_SAMPLES) {
            return (false, None);
        }
        return (true, None);
    }
    // New speech arrived since the previous preview.
    if speech_end > last_preview_speech_end.saturating_add(STREAM_SPEECH_WAKE_SAMPLES) {
        let settled = (trailing_silence_samples >= STREAM_SILENCE_SETTLE_SAMPLES && speech_end > 0)
            .then_some(speech_end);
        return (true, settled);
    }
    // User just stopped speaking: fire ONE final settling preview after `>= 250 ms` of trailing
    // silence so the last syllable has clean acoustic context, then park.
    if trailing_silence_samples >= STREAM_SILENCE_SETTLE_SAMPLES && speech_end > 0 {
        return (true, Some(speech_end));
    }
    (false, None)
}
/// Minimum captured audio (`0.22 s`) before firing the very first preview (guarded by
/// `has_speech_energy` and Wave 5+ `0/10` silence-echo training).
pub(super) const FIRST_PREVIEW_MIN_SAMPLES: usize = (SAMPLE_RATE * 22) / 100;
/// Maximum active audio window (`36 s`) before forcing an emergency low-energy rolling cut on
/// continuous breathless speech with no natural pause.
pub(super) const MAX_ACTIVE_WINDOW_SAMPLES: usize = SAMPLE_RATE * 36;
/// Minimum prefix chunk length when emergency-rolling a breathless utterance (`26 s`).
pub(super) const ROLL_MIN_SAMPLES: usize = SAMPLE_RATE * 26;
/// Maximum split search point (`34 s`).
pub(super) const ROLL_MAX_SAMPLES: usize = SAMPLE_RATE * 34;
/// Minimum active audio (`10 s`) before a genuine long inter-sentence pause triggers an O(1)
/// incremental checkpoint commit (`CommitSegment`), keeping normal sentences intact while bounding
/// multi-sentence dictations in latency and memory.
pub(super) const PAUSE_ROLL_MIN_AUDIO_SAMPLES: usize = SAMPLE_RATE * 10;
/// Contiguous true trailing silence (`1.60 s`) required to treat a pause as an intentional long
/// pause rather than continuous speech or brief mid-sentence thinking (`0.3–1.0 s`).
pub(super) const PAUSE_ROLL_SILENCE_SAMPLES: usize = (SAMPLE_RATE * 160) / 100;
/// Minimum preview character count before pause-triggered sentence commit fires.
pub(super) const PAUSE_ROLL_MIN_CHARS: usize = 12;
/// Maximum leading silence (`0.40 s`) retained while the user pauses before speaking the next
/// sentence, preventing long thinking pauses from bloating `active_pcm` or slowing subsequent ASR.
pub(super) const IDLE_SILENCE_RING_SAMPLES: usize = (SAMPLE_RATE * 40) / 100;

/// Returns `true` when `text` ends cleanly on terminal sentence punctuation (`。/？/！/.?!`),
/// excluding decimal numbers (`0.32`).
#[must_use]
pub fn ends_with_terminal_sentence_punct(text: &str) -> bool {
    let trimmed = text.trim_end_matches(|c: char| {
        c.is_whitespace() || matches!(c, '"' | '\'' | '”' | '’' | '）' | ')' | '」' | '』')
    });
    let mut chars = trimmed.chars().rev();
    match chars.next() {
        Some('。' | '？' | '！' | '?' | '!') => true,
        Some('.') => !chars.next().is_some_and(|c| c.is_ascii_digit()),
        _ => false,
    }
}

/// Measures exact contiguous trailing silence at the end of `pcm` in 20 ms frames using an
/// adaptive silence threshold that handles both normal-gain mics (`0.0025` RMS) and low-gain
/// high-SNR inputs ducked `-25..-35 dB` by macOS `VoiceProcessing` / call apps (`EchoTalk`, Zoom,
/// Meet, `FaceTime`).
///
/// Scanning `active_pcm` directly from the tail is completely invariant to `CoreAudio` callback
/// chunk size (`20 ms`, `32 ms`, `100 ms`), so continuous speech NEVER gets misclassified as
/// silence even when `CoreAudio` delivers sub-60 ms callbacks or attenuated audio.
#[must_use]
pub fn trailing_silence_samples_from_tail(pcm: &[f32]) -> usize {
    const FRAME_SAMPLES: usize = SAMPLE_RATE / 50; // 20 ms (320 samples)
    const MAX_SILENCE_RMS_THRESHOLD: f32 = 0.0025;
    let full_frames = pcm.len() / FRAME_SAMPLES;
    if full_frames == 0 {
        return 0;
    }
    let mut frame_rms = Vec::with_capacity(full_frames);
    for idx in 0..full_frames {
        let start = idx * FRAME_SAMPLES;
        let frame = &pcm[start..start + FRAME_SAMPLES];
        let sum_sq: f32 = frame.iter().map(|&s| s * s).sum();
        #[allow(clippy::cast_precision_loss)]
        frame_rms.push((sum_sq / (FRAME_SAMPLES as f32)).sqrt());
    }
    // Derive an adaptive silence threshold from the utterance's own non-zero frame distribution so
    // low-gain speech (`rms ~ 0.0006..0.0020`, `floor ~ 0.00003`) is never mistaken for silence.
    let mut nz: Vec<f32> = frame_rms.iter().copied().filter(|&r| r > 1e-6).collect();
    let silence_thr = if nz.len() >= 12 {
        nz.sort_by(f32::total_cmp);
        let floor_nz = nz[nz.len() * 15 / 100];
        let speech_ref = nz[nz.len() * 95 / 100];
        if speech_ref < 0.010 && speech_ref >= floor_nz * 3.0 {
            (floor_nz * 2.5)
                .max(speech_ref * 0.22)
                .min(MAX_SILENCE_RMS_THRESHOLD)
        } else {
            MAX_SILENCE_RMS_THRESHOLD
        }
    } else {
        MAX_SILENCE_RMS_THRESHOLD
    };

    let mut silent_frames = 0usize;
    for &rms in frame_rms.iter().rev() {
        if rms < silence_thr {
            silent_frames += 1;
        } else {
            break;
        }
    }
    silent_frames * FRAME_SAMPLES
}
