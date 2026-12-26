//! Batch 3C Part 1 D10 orthogonal matrix E2E suite:
//! - Axis E (`e2e_1601`..`e2e_1616`): Combinatorial / pairwise feature-flag & mode interaction
//!   matrix across `WhisperMelExtractor`, `CausalMelVad` (calibrated hysteresis onset/offset,
//!   `preserve_leading`, internal pause compression), `find_low_energy_split`, `has_speech_energy`,
//!   `normalize_low_gain_speech_pcm`, `should_trigger_streaming_preview`, `preview_gpu_cooldown`,
//!   and `discover_vad_model_path`.
//! - Axis F (`e2e_1617`..`e2e_1632`): Full streaming audio lifecycle (20ms/40ms/100ms chunks,
//!   onset, mid-sentence short pause bridging, long pause compression, trailing silence flush,
//!   10-utterance reset zero-bleed, ring-trim rollback, hot-swap VAD weights, 36s rolling cuts).
//! - Axis G (`e2e_1633`..`e2e_1648`): Differential, algebraic & metamorphic oracle verification
//!   (direct DFT + Slaney oracle, naive Conv+GRU reference oracle, chunk parity, amplitude scaling,
//!   polarity inversion, causality prefix invariance, trim conservation law).
//! - Axis H (`e2e_1649`..`e2e_1664`): Fault injection, corrupt/wrong-shape/NaN weights, adversarial
//!   PCM (`NaN`, `±Inf`, `1e25`, subnormals, pure DC, `±100`, 0..3 samples, 30s) & 6-thread
//!   concurrency torture.
//!
//! (`clade:VP-55`, `E2E-1601`..`E2E-1664`, 64 tests).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::assert_is_empty
)]

use std::{
    borrow::Cow,
    collections::BTreeMap,
    f32::consts::PI,
    path::Path,
    sync::{Arc, OnceLock},
    time::{Duration, Instant},
};

use chime_voice::{
    CausalMelVad, HOP_LENGTH, N_FFT, NUM_MEL_BINS, SAMPLE_RATE, VadFrame, VadStreamCache,
    VadStreamState, WhisperMelExtractor, compress_long_silences, compute_level,
    discover_vad_model_path, ends_with_terminal_sentence_punct, find_low_energy_split,
    has_speech_energy, normalize_low_gain_speech_pcm, preview_gpu_cooldown,
    should_trigger_streaming_preview, trailing_silence_samples_from_tail,
};
use half::f16;
use safetensors::{Dtype, tensor::TensorView};
use tempfile::TempDir;

// ============================================================================
// Synthetic Signal & Calibrated Neural VAD Weight Helpers
// ============================================================================

fn sine(freq_hz: f32, amp: f32, samples: usize) -> Vec<f32> {
    (0..samples)
        .map(|i| amp * (2.0 * PI * freq_hz * (i as f32) / (SAMPLE_RATE as f32)).sin())
        .collect()
}

fn speech_burst(samples: usize, amp: f32) -> Vec<f32> {
    (0..samples)
        .map(|i| {
            let t = i as f32 / SAMPLE_RATE as f32;
            let env = 0.55 + 0.45 * (2.0 * PI * 4.5 * t).sin();
            amp * env
                * (0.50 * (2.0 * PI * 300.0 * t).sin()
                    + 0.35 * (2.0 * PI * 850.0 * t).sin()
                    + 0.15 * (2.0 * PI * 1950.0 * t).sin())
        })
        .collect()
}

fn f16_vec(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| f16::from_f32(v).to_le_bytes())
        .collect()
}

/// Builds calibrated `CausalMelVad` weights where:
/// - silence (`ln(power) ≈ -13.8`) yields `speech_prob < 0.10` and `eou_prob > 0.80`
/// - active speech (`ln(power) > -4.0` in speech bins) yields `speech_prob > 0.85` and `eou_prob <
///   0.15`
///
/// This genuinely exercises `trim_and_compress_pcm`'s `on >= 0.50 / off < 0.30` hysteresis FSM!
fn write_calibrated_vad(path: &Path, speech_bias: f32, eou_bias: f32) {
    let (h, m, k, g) = (48usize, NUM_MEL_BINS, 3usize, 48 * 3);
    let mut map: BTreeMap<&str, (Vec<usize>, Vec<u8>)> = BTreeMap::new();

    // conv1: average bins across tap=2 (current frame) with positive weight so high log-power ->
    // positive pre-activation, silence (-13.8) -> negative (SiLU ≈ 0).
    let mut c1_w = vec![0.0_f32; h * m * k];
    for o in 0..h {
        for c in 0..m {
            // Focus on tap 2 (current frame) across voice band bins 2..64
            if (2..64).contains(&c) {
                c1_w[(o * m + c) * k + 2] = 0.04;
            }
        }
    }
    // For silence (~-13.8): sum(62 * 0.04 * -13.8) = -34.2 + 24.0 = -10.2 -> SiLU ≈ 0.
    // For speech (~-2.0 to +2.0): sum(62 * 0.04 * -2.0) = -5.0 + 24.0 = +19.0 -> SiLU ≈ +19.0.
    map.insert("conv1.weight", (vec![h, m, k], f16_vec(&c1_w)));
    map.insert("conv1.bias", (vec![h], f16_vec(&vec![24.0; h])));

    // conv2: identity passthrough on tap 2 with small scaling
    let mut c2_w = vec![0.0_f32; h * h * k];
    for o in 0..h {
        c2_w[(o * h + o) * k + 2] = 0.25;
    }
    map.insert("conv2.weight", (vec![h, h, k], f16_vec(&c2_w)));
    map.insert("conv2.bias", (vec![h], f16_vec(&vec![-0.2; h])));

    // GRU: update gate z slightly negative (fast tracking, z ≈ 0.25), candidate n tracks c2.
    let mut w_ih = vec![0.0_f32; g * h];
    let mut b_ih = vec![0.0_f32; g];
    for i in 0..h {
        // z gate (h..2h): bias -1.0 -> z ≈ 0.27 so hidden state adapts in ~3 frames (30ms)
        b_ih[h + i] = -1.0;
        // n gate (2h..3h): direct diagonal tracking from c2
        w_ih[(2 * h + i) * h + i] = 0.8;
    }
    map.insert("gru.weight_ih_l0", (vec![g, h], f16_vec(&w_ih)));
    map.insert("gru.bias_ih_l0", (vec![g], f16_vec(&b_ih)));
    map.insert("gru.weight_hh_l0", (vec![g, h], f16_vec(&vec![0.0; g * h])));
    map.insert("gru.bias_hh_l0", (vec![g], f16_vec(&vec![0.0; g])));

    // Linear head: h_i ≈ 0 in silence, h_i ≈ +1 in speech.
    // Speech logit = speech_bias + sum_i (0.15 * h_i) -> -3.0 in silence (~0.047), +4.2 in speech
    // (~0.985) EOU logit = eou_bias + sum_i (-0.15 * h_i) -> +2.0 in silence (~0.88), -5.2 in
    // speech (~0.005)
    let mut head_w = vec![0.0_f32; 2 * h];
    for i in 0..h {
        head_w[i] = 0.15;
        head_w[h + i] = -0.15;
    }
    map.insert("head.weight", (vec![2, h], f16_vec(&head_w)));
    map.insert("head.bias", (vec![2], f16_vec(&[speech_bias, eou_bias])));

    let views: Vec<(&str, TensorView<'_>)> = map
        .iter()
        .map(|(n, (s, d))| (*n, TensorView::new(Dtype::F16, s.clone(), d).unwrap()))
        .collect();
    std::fs::write(path, safetensors::serialize(views, None).unwrap()).unwrap();
}

fn shared_calibrated_vad() -> &'static CausalMelVad {
    static VAD: OnceLock<(TempDir, CausalMelVad)> = OnceLock::new();
    &VAD.get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        let vp = dir.path().join("vad_causal_mel_fp16.safetensors");
        write_calibrated_vad(&vp, -3.0, 2.0);
        let vad = CausalMelVad::load_from_file(&vp).unwrap();
        (dir, vad)
    })
    .1
}

// ============================================================================
// Axis E: Combinatorial / Pairwise Feature-Flag & Mode Interaction Matrix
// (E2E-1601 .. E2E-1616)
// ============================================================================

#[test]
fn e2e_1601_mel_edge_lengths_around_nfft_hop_and_rate_equivalents() {
    let mel = WhisperMelExtractor::new().unwrap();
    // Edge lengths around HOP_LENGTH=160, N_FFT=400, and 8k/16k/48k sample counts.
    for len in [1usize, 159, 160, 161, 399, 400, 401, 8_000, 16_000, 48_000] {
        let pcm = sine(600.0, 0.2, len);
        let (feats, frames, max_v) = mel.extract_f32_with_max(&pcm);
        let expected_frames = (len / HOP_LENGTH).max(1);
        assert_eq!(
            frames, expected_frames,
            "len={len}: frames={frames} != expected={expected_frames}"
        );
        assert_eq!(feats.len(), NUM_MEL_BINS * frames);
        assert!(max_v.is_finite());
        assert!(feats.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn e2e_1602_mel_slaney_linear_vs_log_band_spacing_verification() {
    let mel = WhisperMelExtractor::new().unwrap();
    let peak_bin = |freq: f32| -> usize {
        let pcm = sine(freq, 0.3, SAMPLE_RATE / 2);
        let (feats, frames, _) = mel.extract_f32_with_max(&pcm);
        let mid = frames / 2;
        (0..NUM_MEL_BINS)
            .max_by(|&a, &b| feats[a * frames + mid].total_cmp(&feats[b * frames + mid]))
            .unwrap()
    };

    // Linear Slaney region (< 1000 Hz): equal +200 Hz steps yield roughly equal mel bin jumps.
    let b200 = peak_bin(200.0);
    let b400 = peak_bin(400.0);
    let b600 = peak_bin(600.0);
    let b800 = peak_bin(800.0);
    let d1 = b400.saturating_sub(b200);
    let d2 = b600.saturating_sub(b400);
    let d3 = b800.saturating_sub(b600);
    assert!(d1 >= 4 && d2 >= 4 && d3 >= 4);
    assert!(d1.abs_diff(d2) <= 2 && d2.abs_diff(d3) <= 2);

    // Log Slaney region (>= 1000 Hz): doubling frequency (1k->2k vs 2k->4k) yields similar octave
    // bin jumps even though Hz delta doubles.
    let b1k = peak_bin(1_000.0);
    let b2k = peak_bin(2_000.0);
    let b4k = peak_bin(4_000.0);
    let oct1 = b2k.saturating_sub(b1k);
    let oct2 = b4k.saturating_sub(b2k);
    assert!(oct1 >= 20 && oct2 >= 20);
    assert!(
        oct1.abs_diff(oct2) <= 3,
        "Slaney log octaves should have equal mel spacing: oct1={oct1} oct2={oct2}"
    );
}

#[test]
fn e2e_1603_mel_dynamic_range_80db_floor_and_normalization_bounds() {
    let mel = WhisperMelExtractor::new().unwrap();
    let pcm = speech_burst(SAMPLE_RATE, 0.3);
    let (feats, frames, max_v) = mel.extract_f32_with_max(&pcm);
    assert_eq!(frames, 100);

    let expected_floor = (max_v - 8.0 + 4.0) * 0.25;
    let expected_ceil = (max_v + 4.0) * 0.25;
    let mut obs_min = f32::INFINITY;
    let mut obs_max = f32::NEG_INFINITY;
    for &v in &feats {
        obs_min = obs_min.min(v);
        obs_max = obs_max.max(v);
    }
    assert!(
        obs_min >= expected_floor - 1e-4,
        "mel bin fell below 80 dB floor: {obs_min} < {expected_floor}"
    );
    assert!(
        (obs_max - expected_ceil).abs() < 1e-4,
        "mel max {obs_max} != expected_ceil {expected_ceil}"
    );
}

#[test]
fn e2e_1604_has_speech_energy_snr_x_gain_x_duration_matrix() {
    // 1. Normal gain speech (120ms vs 500ms) -> true
    assert!(has_speech_energy(&speech_burst(
        SAMPLE_RATE * 12 / 100,
        0.15
    )));
    assert!(has_speech_energy(&speech_burst(SAMPLE_RATE / 2, 0.15)));

    // 2. Steady moderate hum (floor ~0.005, peak/floor < 1.8) -> rejected as non-speech
    let steady_hum = sine(120.0, 0.007, SAMPLE_RATE);
    assert!(
        !has_speech_energy(&steady_hum),
        "steady ambient hum with flat envelope must be rejected"
    );

    // 3. -28 dB ducked high-SNR speech (floor 0.00004, speech burst 0.0035 for 0.6s) -> true
    let mut ducked = vec![0.0_f32; SAMPLE_RATE * 2];
    for (i, s) in ducked.iter_mut().enumerate() {
        let phase = i as f32 * 0.15;
        let amp = if (SAMPLE_RATE / 2..SAMPLE_RATE + SAMPLE_RATE / 2).contains(&i) {
            0.0035
        } else {
            0.00004
        };
        *s = amp * phase.sin();
    }
    assert!(has_speech_energy(&ducked));

    // 4. Brief 40ms click on quiet floor -> rejected (< 5 active frames)
    let mut click = vec![0.0_f32; SAMPLE_RATE];
    for (i, s) in click.iter_mut().enumerate() {
        let amp = if i < 640 { 0.0035 } else { 0.00004 };
        *s = amp * (i as f32 * 0.2).sin();
    }
    assert!(!has_speech_energy(&click));
}

#[test]
fn e2e_1605_normalize_low_gain_cow_borrowed_vs_owned_decision_matrix() {
    // Short < 100ms -> Borrowed
    let short = speech_burst(1_000, 0.005);
    assert!(matches!(
        normalize_low_gain_speech_pcm(&short),
        Cow::Borrowed(_)
    ));

    // Normal peak >= 0.03 -> Borrowed
    let normal = speech_burst(SAMPLE_RATE, 0.15);
    assert!(matches!(
        normalize_low_gain_speech_pcm(&normal),
        Cow::Borrowed(_)
    ));

    // Ultra-quiet peak < 0.001 -> Borrowed
    let ultra_quiet = speech_burst(SAMPLE_RATE, 0.0004);
    assert!(matches!(
        normalize_low_gain_speech_pcm(&ultra_quiet),
        Cow::Borrowed(_)
    ));

    // Poor SNR steady low-level tone -> Borrowed
    let steady = sine(250.0, 0.006, SAMPLE_RATE);
    assert!(matches!(
        normalize_low_gain_speech_pcm(&steady),
        Cow::Borrowed(_)
    ));

    // High-SNR ducked speech -> Owned, boosted near TARGET_PEAK (0.14), bounded <= 0.98
    let mut ducked = vec![0.0_f32; SAMPLE_RATE * 2];
    for (i, s) in ducked.iter_mut().enumerate() {
        let amp = if (SAMPLE_RATE / 2..SAMPLE_RATE * 3 / 2).contains(&i) {
            0.004
        } else {
            0.00004
        };
        *s = amp * (i as f32 * 0.11).sin();
    }
    let out = normalize_low_gain_speech_pcm(&ducked);
    assert!(matches!(out, Cow::Owned(_)));
    let peak = out.iter().fold(0.0_f32, |m, x| m.max(x.abs()));
    assert!(
        (0.10..=0.16).contains(&peak),
        "unexpected boosted peak {peak}"
    );
}

#[test]
fn e2e_1606_calibrated_vad_hysteresis_onset_offset_and_trim_stats() {
    let vad = shared_calibrated_vad();
    // 1.2s leading silence + 1.0s speech + 1.8s internal pause + 1.0s speech + 1.2s trailing
    // silence
    let mut pcm = vec![0.0_f32; (SAMPLE_RATE * 12) / 10];
    pcm.extend(speech_burst(SAMPLE_RATE, 0.30));
    pcm.extend(vec![0.0_f32; (SAMPLE_RATE * 18) / 10]);
    pcm.extend(speech_burst(SAMPLE_RATE, 0.30));
    pcm.extend(vec![0.0_f32; (SAMPLE_RATE * 12) / 10]);

    let (trimmed, stats) = vad.trim_and_compress_pcm(&pcm, false);
    assert!(
        stats.applied,
        "calibrated VAD must trim dead air: {stats:?}"
    );
    assert!(stats.saved_leading_ms >= 700, "stats={stats:?}");
    assert!(stats.saved_trailing_ms >= 700, "stats={stats:?}");
    assert!(stats.saved_internal_ms >= 700, "stats={stats:?}");
    assert!(trimmed.len() < pcm.len());
    assert!(
        stats.tail_eou_prob > 0.6,
        "trailing silence should give high EOU: {stats:?}"
    );
    assert!(has_speech_energy(&trimmed));
}

#[test]
fn e2e_1607_calibrated_vad_preserve_leading_true_keeps_sample_zero_intact() {
    let vad = shared_calibrated_vad();
    let mut pcm = vec![0.0_f32; SAMPLE_RATE];
    pcm.extend(speech_burst(SAMPLE_RATE, 0.30));
    pcm.extend(vec![0.0_f32; SAMPLE_RATE * 2]);

    let (trimmed, stats) = vad.trim_and_compress_pcm(&pcm, true);
    assert!(stats.applied, "trailing silence should still be trimmed");
    assert_eq!(stats.saved_leading_ms, 0);
    assert_eq!(stats.saved_internal_ms, 0);
    assert!(stats.saved_trailing_ms >= 1_200, "stats={stats:?}");
    // Sample 0 through trimmed.len() must match prefix of input bit-for-bit!
    assert_eq!(trimmed.as_slice(), &pcm[..trimmed.len()]);
}

#[test]
fn e2e_1608_calibrated_vad_preserve_leading_min_save_threshold_guard() {
    let vad = shared_calibrated_vad();
    // Speech with only 0.20s trailing silence -> after 180ms margin, savings < 250ms -> not
    // applied!
    let mut pcm = speech_burst(SAMPLE_RATE * 2, 0.30);
    pcm.extend(vec![0.0_f32; SAMPLE_RATE / 5]);

    let (trimmed, stats) = vad.trim_and_compress_pcm(&pcm, true);
    assert!(
        !stats.applied,
        "tiny trailing silence must not rewrite buffer"
    );
    assert_eq!(trimmed.len(), pcm.len());
}

#[test]
fn e2e_1609_calibrated_vad_sub_50ms_speech_fallback_preserves_audio() {
    let vad = shared_calibrated_vad();
    // Pure silence (2.0s) -> 0 active frames -> fallback preserves unmodified buffer.
    let sil = vec![0.0_f32; SAMPLE_RATE * 2];
    let (out, stats) = vad.trim_and_compress_pcm(&sil, false);
    assert!(!stats.applied);
    assert_eq!(out.len(), sil.len());
    assert_eq!(stats.orig_ms, 2000);
    assert_eq!(stats.trimmed_ms, 2000);
}

#[test]
fn e2e_1610_calibrated_vad_short_sub_1s_utterance_never_trimmed() {
    let vad = shared_calibrated_vad();
    let short = speech_burst(SAMPLE_RATE - 1, 0.30);
    let (out, stats) = vad.trim_and_compress_pcm(&short, false);
    assert!(!stats.applied);
    assert_eq!(out.len(), short.len());
    assert_eq!(stats.orig_ms, stats.trimmed_ms);
}

#[test]
fn e2e_1611_hysteresis_min_cut_prefers_long_pause_over_short_dip_matrix() {
    let mut pcm = speech_burst(SAMPLE_RATE, 0.35);
    // Short 100ms zero dip (brief consonant stop) -> MUST be skipped in favor of 360ms pause!
    pcm.extend(vec![0.0_f32; SAMPLE_RATE / 10]);
    pcm.extend(speech_burst(SAMPLE_RATE, 0.35));
    let long_start = pcm.len();
    pcm.extend(vec![0.0005_f32; (SAMPLE_RATE * 36) / 100]); // 360ms real pause
    let long_end = pcm.len();
    pcm.extend(speech_burst(SAMPLE_RATE, 0.35));

    let split = find_low_energy_split(&pcm, SAMPLE_RATE / 2, pcm.len() - SAMPLE_RATE / 2);
    assert!(
        (long_start..=long_end).contains(&split),
        "expected split inside 360ms pause [{long_start}..{long_end}], got {split}"
    );
}

#[test]
fn e2e_1612_hysteresis_min_cut_continuous_breathless_speech_fallback() {
    // Continuous breathless speech with no silence valley, only a softer dip in the middle.
    let mut pcm = speech_burst(SAMPLE_RATE, 0.40);
    let soft_start = pcm.len();
    pcm.extend(speech_burst((SAMPLE_RATE * 4) / 10, 0.12)); // softer 400ms dip, still > quiet_thresh
    let soft_end = pcm.len();
    pcm.extend(speech_burst(SAMPLE_RATE, 0.40));

    let split = find_low_energy_split(&pcm, SAMPLE_RATE / 2, pcm.len() - SAMPLE_RATE / 2);
    assert!(
        (soft_start..=soft_end).contains(&split),
        "fallback 240ms min-energy window should land in softer dip [{soft_start}..{soft_end}], \
         got {split}"
    );
}

#[test]
fn e2e_1613_streaming_preview_pairwise_settled_wake_and_first_preview_matrix() {
    let settle_thr = (SAMPLE_RATE * 25) / 100; // 4000 samples (250 ms)
    let wake_thr = (SAMPLE_RATE * 4) / 100; // 640 samples (40 ms)

    // First preview with trailing silence >= 250ms immediately returns settled mark.
    let (r0, s0) = should_trigger_streaming_preview(SAMPLE_RATE * 2, settle_thr, 0, 0, None, true);
    assert!(r0);
    assert_eq!(s0, Some(SAMPLE_RATE * 2 - settle_thr));

    // Trailing silence 1 sample below 250ms threshold with no new speech -> does NOT settle yet.
    let (r1, s1) = should_trigger_streaming_preview(
        SAMPLE_RATE * 2,
        settle_thr - 1,
        SAMPLE_RATE * 2 - settle_thr + 1,
        SAMPLE_RATE * 2 - settle_thr + 1,
        None,
        true,
    );
    assert!(!r1 && s1.is_none());

    // Exact 250ms trailing silence -> triggers ONE final settling preview.
    let (r2, s2) = should_trigger_streaming_preview(
        SAMPLE_RATE * 2,
        settle_thr,
        SAMPLE_RATE * 2 - settle_thr,
        SAMPLE_RATE * 2 - settle_thr,
        None,
        true,
    );
    assert!(r2 && s2 == Some(SAMPLE_RATE * 2 - settle_thr));

    // Wake boundary: speech_end == settled + wake_thr -> still parked; +1 -> wakes!
    let settled_end = SAMPLE_RATE * 2 - settle_thr;
    let (r_park, _) = should_trigger_streaming_preview(
        settled_end + wake_thr,
        0,
        SAMPLE_RATE * 2,
        settled_end,
        Some(settled_end),
        true,
    );
    assert!(!r_park);
    let (r_wake, s_wake) = should_trigger_streaming_preview(
        settled_end + wake_thr + 1,
        0,
        SAMPLE_RATE * 2,
        settled_end,
        Some(settled_end),
        true,
    );
    assert!(r_wake && s_wake.is_none());
}

#[test]
fn e2e_1614_thermal_cooldown_exact_8s_boundary_and_clamp_extremes() {
    // Strictly below 8s -> always 35ms regardless of preview_elapsed.
    for ms in [0u64, 30, 100, 900] {
        assert_eq!(
            preview_gpu_cooldown(SAMPLE_RATE * 8 - 1, Duration::from_millis(ms)),
            Duration::from_millis(35)
        );
    }
    // At and above 8s -> clamped to [60ms, 480ms].
    assert_eq!(
        preview_gpu_cooldown(SAMPLE_RATE * 8, Duration::from_millis(0)),
        Duration::from_millis(60)
    );
    assert_eq!(
        preview_gpu_cooldown(SAMPLE_RATE * 8, Duration::from_millis(59)),
        Duration::from_millis(60)
    );
    assert_eq!(
        preview_gpu_cooldown(SAMPLE_RATE * 8, Duration::from_millis(180)),
        Duration::from_millis(180)
    );
    assert_eq!(
        preview_gpu_cooldown(SAMPLE_RATE * 8, Duration::from_millis(2_000)),
        Duration::from_millis(480)
    );
}

#[test]
fn e2e_1615_discover_vad_model_path_hierarchy_direct_parent_and_subdir() {
    let root = tempfile::tempdir().unwrap();
    let model_dir = root.path().join("pack");
    std::fs::create_dir_all(&model_dir).unwrap();

    // 1. Subdir `parent/vad/vad_causal_mel_fp16.safetensors`
    let sub_vad = root
        .path()
        .join("vad")
        .join("vad_causal_mel_fp16.safetensors");
    std::fs::create_dir_all(sub_vad.parent().unwrap()).unwrap();
    std::fs::write(&sub_vad, b"stub").unwrap();
    assert_eq!(
        discover_vad_model_path(&model_dir).as_deref(),
        Some(sub_vad.as_path())
    );

    // 2. Parent `parent/vad_causal_mel_fp16.safetensors` takes precedence over `parent/vad/`
    let parent_vad = root.path().join("vad_causal_mel_fp16.safetensors");
    std::fs::write(&parent_vad, b"stub").unwrap();
    assert_eq!(
        discover_vad_model_path(&model_dir).as_deref(),
        Some(parent_vad.as_path())
    );

    // 3. Direct `model_dir/vad_causal_mel_fp16.safetensors` takes highest local precedence
    let direct_vad = model_dir.join("vad_causal_mel_fp16.safetensors");
    std::fs::write(&direct_vad, b"stub").unwrap();
    assert_eq!(
        discover_vad_model_path(&model_dir).as_deref(),
        Some(direct_vad.as_path())
    );
}

#[test]
fn e2e_1616_ends_with_terminal_punct_closing_brackets_quotes_and_decimals() {
    for yes in [
        "好了。”",
        "对吗？’",
        "完成！）",
        "Done!\")",
        "明白。』",
        "结束。」  \n",
        "Yes.'",
    ] {
        assert!(
            ends_with_terminal_sentence_punct(yes),
            "`{yes}` should be terminal"
        );
    }
    for no in [
        "v1.0.",
        "3.14.",
        "0.5",
        "等待…",
        "第一项；",
        "说明：",
        "\"\"",
    ] {
        assert!(
            !ends_with_terminal_sentence_punct(no),
            "`{no}` must not be terminal"
        );
    }
}

// ============================================================================
// Axis F: Full Lifecycle State, Hot-Swap, Streaming & Recovery Closure
// (E2E-1617 .. E2E-1632)
// ============================================================================

#[test]
fn e2e_1617_streaming_lifecycle_20ms_chunks_onset_midpause_resume_flush() {
    let vad = shared_calibrated_vad();
    // 0.7s sil + 1.0s speech + 0.5s mid-sentence short pause (must stay bridged!) + 1.0s speech +
    // 1.0s sil
    let mut full = vec![0.0_f32; (SAMPLE_RATE * 7) / 10];
    full.extend(speech_burst(SAMPLE_RATE, 0.30));
    full.extend(vec![0.0_f32; SAMPLE_RATE / 2]); // 500ms < 900ms trigger -> bridged!
    full.extend(speech_burst(SAMPLE_RATE, 0.30));
    full.extend(vec![0.0_f32; SAMPLE_RATE]);

    let mut cache = VadStreamCache::new();
    let mut buf = Vec::with_capacity(full.len());
    for chunk in full.chunks(320) {
        // 20 ms chunks
        buf.extend_from_slice(chunk);
        vad.advance_stream(&buf, &mut cache);
    }

    let (trimmed, stats) = vad.trim_and_compress_pcm_cached(&buf, false, &mut cache);
    assert!(stats.applied);
    assert_eq!(
        stats.saved_internal_ms, 0,
        "500ms mid-sentence pause must stay bridged, not compressed: {stats:?}"
    );
    assert!(stats.saved_leading_ms >= 300);
    assert!(stats.saved_trailing_ms >= 500);

    let (offline_trim, offline_stats) = vad.trim_and_compress_pcm(&full, false);
    assert_eq!(trimmed, offline_trim);
    assert_eq!(stats.trimmed_ms, offline_stats.trimmed_ms);
}

#[test]
fn e2e_1618_streaming_lifecycle_40ms_and_100ms_chunks_long_internal_pause() {
    let vad = shared_calibrated_vad();
    let mut full = vec![0.0_f32; (SAMPLE_RATE * 8) / 10];
    full.extend(speech_burst(SAMPLE_RATE, 0.30));
    full.extend(vec![0.0_f32; (SAMPLE_RATE * 15) / 10]); // 1.5s > 0.9s -> compressed!
    full.extend(speech_burst(SAMPLE_RATE, 0.30));
    full.extend(vec![0.0_f32; SAMPLE_RATE]);

    let (offline_pcm, offline_stats) = vad.trim_and_compress_pcm(&full, false);
    assert!(offline_stats.saved_internal_ms >= 500);

    for chunk_sz in [640usize, 1_600] {
        let mut cache = VadStreamCache::new();
        let mut acc = Vec::with_capacity(full.len());
        for c in full.chunks(chunk_sz) {
            acc.extend_from_slice(c);
            vad.advance_stream(&acc, &mut cache);
        }
        let (stream_pcm, stream_stats) = vad.trim_and_compress_pcm_cached(&acc, false, &mut cache);
        assert_eq!(stream_pcm, offline_pcm, "chunk_sz={chunk_sz} drifted");
        assert_eq!(
            stream_stats.saved_internal_ms,
            offline_stats.saved_internal_ms
        );
    }
}

#[test]
fn e2e_1619_streaming_lifecycle_10_consecutive_utterances_reset_zero_bleed() {
    let vad = shared_calibrated_vad();
    let mut cache = VadStreamCache::new();

    for utt in 0..10usize {
        cache.reset();
        let pcm = match utt % 5 {
            0 => speech_burst(SAMPLE_RATE / 2, 0.30),
            1 => vec![0.0_f32; SAMPLE_RATE / 2],
            2 => {
                let mut v = vec![0.0_f32; 3_200];
                v.extend(speech_burst(6_400, 0.22));
                v.extend(vec![0.0_f32; 3_200]);
                v
            }
            3 => sine(440.0 + (utt as f32) * 50.0, 0.15, 4_800),
            _ => speech_burst(2_400, 0.05),
        };
        for end in (320..=pcm.len()).step_by(320) {
            vad.advance_stream(&pcm[..end], &mut cache);
        }
        let streamed = vad.predict_pcm_cached(&pcm, &mut cache);
        let offline = vad.predict_pcm(&pcm);
        assert_eq!(streamed.len(), offline.len(), "utt={utt}");
        for (a, b) in streamed.iter().zip(&offline) {
            assert_eq!(
                a.speech_prob.to_bits(),
                b.speech_prob.to_bits(),
                "utt={utt}"
            );
            assert_eq!(a.eou_prob.to_bits(), b.eou_prob.to_bits(), "utt={utt}");
        }
    }
}

#[test]
fn e2e_1620_streaming_lifecycle_vad_stream_state_10_utterances_zero_bleed() {
    let vad = shared_calibrated_vad();
    for utt in 0..10usize {
        let mut st_a = VadStreamState::new();
        let mut st_b = VadStreamState::default();
        let val = -10.0 + (utt as f32) * 1.5;
        let feat = [val; NUM_MEL_BINS];
        for _ in 0..8 {
            let fa = vad.step_frame(&feat, &mut st_a);
            let fb = vad.step_frame(&feat, &mut st_b);
            assert_eq!(fa.speech_prob.to_bits(), fb.speech_prob.to_bits());
            assert_eq!(fa.eou_prob.to_bits(), fb.eou_prob.to_bits());
        }
    }
}

#[test]
fn e2e_1621_streaming_lifecycle_cache_auto_reset_on_ring_trim_and_rollback() {
    let vad = shared_calibrated_vad();
    let mut cache = VadStreamCache::new();

    // Feed 3.0s audio
    let long_pcm = speech_burst(SAMPLE_RATE * 3, 0.25);
    vad.advance_stream(&long_pcm, &mut cache);

    // Simulate silence ring-trim: buffer shrinks to 1.2s without calling cache.reset(), then grows
    // to 2.0s.
    let mut rolled = vec![0.0_f32; SAMPLE_RATE / 2];
    rolled.extend(speech_burst((SAMPLE_RATE * 7) / 10, 0.30));
    vad.advance_stream(&rolled, &mut cache);

    rolled.extend(speech_burst((SAMPLE_RATE * 8) / 10, 0.28));
    let streamed = vad.predict_pcm_cached(&rolled, &mut cache);
    let offline = vad.predict_pcm(&rolled);
    assert_eq!(streamed.len(), offline.len());
    for (a, b) in streamed.iter().zip(&offline) {
        assert_eq!(a.speech_prob.to_bits(), b.speech_prob.to_bits());
        assert_eq!(a.eou_prob.to_bits(), b.eou_prob.to_bits());
    }
}

#[test]
fn e2e_1622_streaming_lifecycle_sub_200_sample_onset_ramp_parity() {
    let vad = shared_calibrated_vad();
    let pcm = speech_burst(500, 0.25);
    let mut cache = VadStreamCache::new();

    for end in (10..=500).step_by(10) {
        let slice = &pcm[..end];
        let streamed = vad.predict_pcm_cached(slice, &mut cache);
        let offline = vad.predict_pcm(slice);
        assert_eq!(streamed.len(), offline.len(), "end={end}");
        for (a, b) in streamed.iter().zip(&offline) {
            assert_eq!(
                a.speech_prob.to_bits(),
                b.speech_prob.to_bits(),
                "end={end}"
            );
            assert_eq!(a.eou_prob.to_bits(), b.eou_prob.to_bits(), "end={end}");
        }
    }
}

#[test]
fn e2e_1623_streaming_lifecycle_preview_parking_wake_settle_3_cycles() {
    // Drive real synthetic PCM through trailing_silence_samples_from_tail +
    // should_trigger_streaming_preview across 3 full speech -> pause -> park -> wake cycles.
    let mut pcm = Vec::new();
    let mut last_preview_len = 0usize;
    let mut last_speech_end = 0usize;
    let mut settled: Option<usize> = None;

    for cycle in 0..3 {
        // Speak for 0.8s
        pcm.extend(speech_burst((SAMPLE_RATE * 8) / 10, 0.30));
        let trail_sp = trailing_silence_samples_from_tail(&pcm);
        let (run_sp, new_settled) = should_trigger_streaming_preview(
            pcm.len(),
            trail_sp,
            last_preview_len,
            last_speech_end,
            settled,
            true,
        );
        assert!(run_sp, "cycle {cycle}: active speech must trigger preview");
        last_preview_len = pcm.len();
        last_speech_end = pcm.len().saturating_sub(trail_sp);
        settled = new_settled;

        // Pause 0.5s -> triggers settling preview once
        pcm.extend(vec![0.0_f32; SAMPLE_RATE / 2]);
        let trail_p1 = trailing_silence_samples_from_tail(&pcm);
        let (run_settle, mark) = should_trigger_streaming_preview(
            pcm.len(),
            trail_p1,
            last_preview_len,
            last_speech_end,
            settled,
            true,
        );
        assert!(run_settle && mark.is_some(), "cycle {cycle}: must settle");
        last_preview_len = pcm.len();
        settled = mark;

        // Extended pause +0.6s -> must stay parked at 0% GPU
        pcm.extend(vec![0.0_f32; (SAMPLE_RATE * 6) / 10]);
        let trail_p2 = trailing_silence_samples_from_tail(&pcm);
        let (run_parked, _) = should_trigger_streaming_preview(
            pcm.len(),
            trail_p2,
            last_preview_len,
            last_speech_end,
            settled,
            true,
        );
        assert!(!run_parked, "cycle {cycle}: must remain parked in silence");
    }
}

#[test]
fn e2e_1624_streaming_lifecycle_long_utterance_40s_rolling_min_cut_loop() {
    let vad = shared_calibrated_vad();
    // 40s monologue with natural 400ms pauses every 5s.
    let mut monologue = Vec::with_capacity(SAMPLE_RATE * 40);
    for _ in 0..8 {
        monologue.extend(speech_burst((SAMPLE_RATE * 46) / 10, 0.28));
        monologue.extend(vec![0.0_f32; (SAMPLE_RATE * 4) / 10]);
    }

    let mut cache = VadStreamCache::new();
    let mut cursor = 0usize;
    let mut emitted_segments = 0usize;
    while monologue.len() - cursor > SAMPLE_RATE * 12 {
        let window_end = (cursor + SAMPLE_RATE * 14).min(monologue.len());
        let active = &monologue[cursor..window_end];
        vad.advance_stream(active, &mut cache);
        let split = find_low_energy_split(active, SAMPLE_RATE * 8, SAMPLE_RATE * 12);
        assert!((SAMPLE_RATE * 8..=SAMPLE_RATE * 12).contains(&split));
        assert!(has_speech_energy(&active[..split]));
        cursor += split;
        cache.reset();
        emitted_segments += 1;
    }
    assert!(emitted_segments >= 2);
}

#[test]
fn e2e_1625_streaming_lifecycle_tail_eou_prob_tracks_speech_to_silence() {
    let vad = shared_calibrated_vad();
    let speech = speech_burst(SAMPLE_RATE, 0.30);
    let p0 = vad.tail_eou_prob(&speech);

    let mut with_200ms = speech.clone();
    with_200ms.extend(vec![0.0_f32; SAMPLE_RATE / 5]);
    let p200 = vad.tail_eou_prob(&with_200ms);

    let mut with_800ms = speech;
    with_800ms.extend(vec![0.0_f32; (SAMPLE_RATE * 8) / 10]);
    let p800 = vad.tail_eou_prob(&with_800ms);

    assert!(
        p0 < 0.25 && p800 > 0.70 && p0 <= p200 + 1e-4 && p200 <= p800 + 1e-4,
        "EOU prob should rise from speech to silence: p0={p0} p200={p200} p800={p800}"
    );
}

#[test]
fn e2e_1626_streaming_lifecycle_ducked_call_mode_end_to_end_pipeline() {
    let vad = shared_calibrated_vad();
    let mel = WhisperMelExtractor::new().unwrap();

    // Simulate -28 dB CoreAudio VoiceProcessing ducked speech + 0.6s trailing floor.
    let mut pcm = vec![0.0_f32; (SAMPLE_RATE * 26) / 10];
    for (i, s) in pcm.iter_mut().enumerate() {
        let amp = if (SAMPLE_RATE / 2..SAMPLE_RATE * 2).contains(&i) {
            0.0042
        } else {
            0.00004
        };
        *s = amp * (i as f32 * 0.13).sin();
    }

    assert!(has_speech_energy(&pcm));
    let tail_sil = trailing_silence_samples_from_tail(&pcm);
    assert!(tail_sil >= (SAMPLE_RATE * 4) / 10, "tail_sil={tail_sil}");

    let boosted = normalize_low_gain_speech_pcm(&pcm);
    assert!(matches!(boosted, Cow::Owned(_)));
    let compressed = compress_long_silences(&boosted);
    let (feats, frames, max_v) = mel.extract_f32_with_max(&compressed);
    assert!(frames > 50 && max_v.is_finite());
    assert!(feats.iter().all(|v| v.is_finite()));

    let vad_frames = vad.predict_pcm(&compressed);
    assert!(!vad_frames.is_empty());
    assert!(
        vad_frames
            .iter()
            .all(|f| f.speech_prob.is_finite() && f.eou_prob.is_finite())
    );
}

#[test]
fn e2e_1627_streaming_lifecycle_hot_swap_vad_weights_between_utterances() {
    let dir = tempfile::tempdir().unwrap();
    let p_a = dir.path().join("vad_a.safetensors");
    let p_b = dir.path().join("vad_b.safetensors");
    write_calibrated_vad(&p_a, -3.0, 2.0); // standard
    write_calibrated_vad(&p_b, 2.5, -2.5); // aggressive speech bias

    let pcm = vec![0.0_f32; SAMPLE_RATE / 2];
    let vad_a = CausalMelVad::load_from_file(&p_a).unwrap();
    let fa = vad_a.predict_pcm(&pcm);
    drop(vad_a);

    let vad_b = CausalMelVad::load_from_file(&p_b).unwrap();
    let fb = vad_b.predict_pcm(&pcm);

    assert!(
        fa.last().unwrap().speech_prob < 0.20 && fb.last().unwrap().speech_prob > 0.80,
        "hot-swapped weights must cleanly change silence probability: a={:?} b={:?}",
        fa.last(),
        fb.last()
    );
}

#[test]
fn e2e_1628_streaming_lifecycle_mel_extractor_reused_across_15_varying_lengths() {
    let reused = WhisperMelExtractor::new().unwrap();
    let lengths = [
        0usize, 1, 160, 400, 16_000, 32_000, 320, 48_000, 159, 401, 8_000, 0, 1_600, 12_345, 640,
    ];
    for len in lengths {
        let pcm = speech_burst(len, 0.25);
        let (f_reused, n_reused, m_reused) = reused.extract_f32_with_max(&pcm);
        let fresh = WhisperMelExtractor::new().unwrap();
        let (f_fresh, n_fresh, m_fresh) = fresh.extract_f32_with_max(&pcm);
        assert_eq!(n_reused, n_fresh);
        assert_eq!(m_reused.to_bits(), m_fresh.to_bits());
        assert_eq!(f_reused, f_fresh);
    }
}

#[test]
fn e2e_1629_streaming_lifecycle_compress_then_vad_trim_composition() {
    let vad = shared_calibrated_vad();
    let mut pcm = vec![0.0_f32; SAMPLE_RATE * 2];
    pcm.extend(speech_burst(SAMPLE_RATE, 0.30));
    pcm.extend(vec![0.0_f32; SAMPLE_RATE * 3]);
    pcm.extend(speech_burst(SAMPLE_RATE, 0.30));
    pcm.extend(vec![0.0_f32; SAMPLE_RATE * 2]);

    let step1 = compress_long_silences(&pcm);
    assert!(step1.len() < pcm.len());
    let (step2, stats) = vad.trim_and_compress_pcm(&step1, false);
    assert!(step2.len() <= step1.len());
    assert!(stats.tail_eou_prob.is_finite());
    assert!(has_speech_energy(&step2));
}

#[test]
fn e2e_1630_streaming_lifecycle_trailing_silence_chunk_size_invariance() {
    let mut full = speech_burst(SAMPLE_RATE, 0.30);
    full.extend(vec![0.0_f32; (SAMPLE_RATE * 15) / 10]); // total 2.5s = 40,000 samples

    let ref_at_full = trailing_silence_samples_from_tail(&full);
    for chunk_sz in [320usize, 512, 1_600] {
        let mut acc = Vec::with_capacity(full.len());
        for c in full.chunks(chunk_sz) {
            acc.extend_from_slice(c);
            let ts = trailing_silence_samples_from_tail(&acc);
            assert!(ts <= acc.len());
        }
        assert_eq!(trailing_silence_samples_from_tail(&acc), ref_at_full);
    }
}

#[test]
fn e2e_1631_streaming_lifecycle_thermal_pacing_ramp_0s_to_36s() {
    let stages = [
        (
            SAMPLE_RATE,
            Duration::from_millis(80),
            Duration::from_millis(35),
        ),
        (
            SAMPLE_RATE * 7,
            Duration::from_millis(120),
            Duration::from_millis(35),
        ),
        (
            SAMPLE_RATE * 8,
            Duration::from_millis(40),
            Duration::from_millis(60),
        ),
        (
            SAMPLE_RATE * 15,
            Duration::from_millis(180),
            Duration::from_millis(180),
        ),
        (
            SAMPLE_RATE * 30,
            Duration::from_millis(360),
            Duration::from_millis(360),
        ),
        (
            SAMPLE_RATE * 36,
            Duration::from_millis(800),
            Duration::from_millis(480),
        ),
    ];
    let mut prev = Duration::ZERO;
    for (samples, elapsed, expected) in stages {
        let cd = preview_gpu_cooldown(samples, elapsed);
        assert_eq!(cd, expected);
        assert!(cd >= prev);
        prev = cd;
    }
}

#[test]
fn e2e_1632_streaming_lifecycle_cached_trim_vs_uncached_trim_stats_parity() {
    let vad = shared_calibrated_vad();
    let mut pcm = vec![0.0_f32; SAMPLE_RATE];
    pcm.extend(speech_burst(SAMPLE_RATE, 0.30));
    pcm.extend(vec![0.0_f32; SAMPLE_RATE * 2]);
    pcm.extend(speech_burst(SAMPLE_RATE, 0.30));
    pcm.extend(vec![0.0_f32; SAMPLE_RATE]);

    for preserve_leading in [false, true] {
        let (unc_pcm, unc_st) = vad.trim_and_compress_pcm(&pcm, preserve_leading);
        let mut cache = VadStreamCache::new();
        for end in (800..=pcm.len()).step_by(800) {
            vad.advance_stream(&pcm[..end], &mut cache);
        }
        let (c_pcm, c_st) = vad.trim_and_compress_pcm_cached(&pcm, preserve_leading, &mut cache);
        assert_eq!(unc_pcm, c_pcm);
        assert_eq!(unc_st.orig_ms, c_st.orig_ms);
        assert_eq!(unc_st.trimmed_ms, c_st.trimmed_ms);
        assert_eq!(unc_st.saved_leading_ms, c_st.saved_leading_ms);
        assert_eq!(unc_st.saved_trailing_ms, c_st.saved_trailing_ms);
        assert_eq!(unc_st.saved_internal_ms, c_st.saved_internal_ms);
        assert_eq!(unc_st.applied, c_st.applied);
        assert_eq!(unc_st.tail_eou_prob.to_bits(), c_st.tail_eou_prob.to_bits());
    }
}

// ============================================================================
// Axis G: Differential, Algebraic & Metamorphic Oracle Verification
// (E2E-1633 .. E2E-1648)
// ============================================================================

#[test]
fn e2e_1633_oracle_mel_stft_differential_vs_direct_dft_and_slaney_oracle() {
    // Independent direct O(N^2) DFT + Slaney Mel filterbank oracle.
    let pcm = speech_burst(1_600, 0.25);
    let mel = WhisperMelExtractor::new().unwrap();
    let (got, got_frames, got_max) = mel.extract_f32_with_max(&pcm);

    let pad = N_FFT / 2;
    let n = pcm.len();
    let reflect = |idx: isize| -> usize {
        let period = (2 * (n - 1)).cast_signed();
        let m = idx.rem_euclid(period).cast_unsigned();
        if m < n { m } else { period.cast_unsigned() - m }
    };
    let mut padded = Vec::with_capacity(n + 2 * pad);
    for i in -pad.cast_signed()..(n + pad).cast_signed() {
        padded.push(pcm[reflect(i)]);
    }
    let ref_frames = ((padded.len() - N_FFT) / HOP_LENGTH + 1) - 1;
    assert_eq!(got_frames, ref_frames);

    // Build independent f64 Slaney filterbank
    let hz_to_mel = |f: f64| -> f64 {
        let f_sp = 200.0 / 3.0;
        let min_log_mel = 1000.0 / f_sp;
        let logstep = 6.4_f64.ln() / 27.0;
        if f >= 1000.0 {
            min_log_mel + (f / 1000.0).ln() / logstep
        } else {
            f / f_sp
        }
    };
    let mel_to_hz = |m: f64| -> f64 {
        let f_sp = 200.0 / 3.0;
        let min_log_mel = 1000.0 / f_sp;
        let logstep = 6.4_f64.ln() / 27.0;
        if m >= min_log_mel {
            1000.0 * (logstep * (m - min_log_mel)).exp()
        } else {
            f_sp * m
        }
    };
    let n_freqs = N_FFT / 2 + 1;
    let m_min = hz_to_mel(0.0);
    let m_max = hz_to_mel(8000.0);
    let pts: Vec<f64> = (0..NUM_MEL_BINS + 2)
        .map(|i| mel_to_hz(m_min + (m_max - m_min) * (i as f64) / ((NUM_MEL_BINS + 1) as f64)))
        .collect();
    let fft_hz: Vec<f64> = (0..n_freqs)
        .map(|k| 8000.0 * (k as f64) / ((n_freqs - 1) as f64))
        .collect();

    let mut ref_mel = vec![0.0_f64; NUM_MEL_BINS * ref_frames];
    let mut ref_max = f64::NEG_INFINITY;
    for f in 0..ref_frames {
        let slice = &padded[f * HOP_LENGTH..f * HOP_LENGTH + N_FFT];
        let mut pwr = vec![0.0_f64; n_freqs];
        for (k, p_slot) in pwr.iter_mut().enumerate() {
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            for (i, &x) in slice.iter().enumerate() {
                let w = 0.5 * (1.0 - (2.0 * std::f64::consts::PI * (i as f64) / 400.0).cos());
                let ang = -2.0 * std::f64::consts::PI * ((i * k) as f64) / 400.0;
                re += f64::from(x) * w * ang.cos();
                im += f64::from(x) * w * ang.sin();
            }
            *p_slot = re * re + im * im;
        }
        for m in 0..NUM_MEL_BINS {
            let (fl, fc, fr) = (pts[m], pts[m + 1], pts[m + 2]);
            let enorm = 2.0 / (fr - fl);
            let mut acc = 0.0_f64;
            for k in 0..n_freqs {
                let down = (fft_hz[k] - fl) / (fc - fl);
                let up = (fr - fft_hz[k]) / (fr - fc);
                let w = down.min(up).max(0.0) * enorm;
                acc += pwr[k] * w;
            }
            let lv = acc.max(1e-10).log10();
            ref_max = ref_max.max(lv);
            ref_mel[m * ref_frames + f] = lv;
        }
    }
    assert!((f64::from(got_max) - ref_max).abs() < 1e-3);
    let mut max_err = 0.0_f64;
    for (g, &r) in got.iter().zip(&ref_mel) {
        let norm_r = (r.max(ref_max - 8.0) + 4.0) * 0.25;
        max_err = max_err.max((f64::from(*g) - norm_r).abs());
    }
    assert!(
        max_err < 1e-3,
        "Cooley-Tukey Mel extractor drifted from direct DFT oracle: max_err={max_err}"
    );
}

#[test]
fn e2e_1634_oracle_vad_stft_causal_conv_gru_differential_vs_naive_reference() {
    // Compare CausalMelVad::step_frame on known hand-computable weights against naive math.
    let dir = tempfile::tempdir().unwrap();
    let vp = dir.path().join("simple_vad.safetensors");
    let (hid, mel_bins, ksz, gates) = (48usize, NUM_MEL_BINS, 3usize, 48 * 3);
    let mut map: BTreeMap<&str, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
    // Constant uniform weights -> closed-form scalar tracking across all 48 identical channels!
    map.insert(
        "conv1.weight",
        (
            vec![hid, mel_bins, ksz],
            f16_vec(&vec![0.01; hid * mel_bins * ksz]),
        ),
    );
    map.insert("conv1.bias", (vec![hid], f16_vec(&vec![0.5; hid])));
    map.insert(
        "conv2.weight",
        (vec![hid, hid, ksz], f16_vec(&vec![0.02; hid * hid * ksz])),
    );
    map.insert("conv2.bias", (vec![hid], f16_vec(&vec![-0.1; hid])));
    map.insert(
        "gru.weight_ih_l0",
        (vec![gates, hid], f16_vec(&vec![0.015; gates * hid])),
    );
    map.insert("gru.bias_ih_l0", (vec![gates], f16_vec(&vec![0.1; gates])));
    map.insert(
        "gru.weight_hh_l0",
        (vec![gates, hid], f16_vec(&vec![0.01; gates * hid])),
    );
    map.insert(
        "gru.bias_hh_l0",
        (vec![gates], f16_vec(&vec![-0.05; gates])),
    );
    let mut hw = vec![0.0_f32; 2 * hid];
    for i in 0..hid {
        hw[i] = 0.05;
        hw[hid + i] = -0.03;
    }
    map.insert("head.weight", (vec![2, hid], f16_vec(&hw)));
    map.insert("head.bias", (vec![2], f16_vec(&[0.2, -0.4])));
    let views: Vec<(&str, TensorView<'_>)> = map
        .iter()
        .map(|(n, (s, d))| (*n, TensorView::new(Dtype::F16, s.clone(), d).unwrap()))
        .collect();
    std::fs::write(&vp, safetensors::serialize(views, None).unwrap()).unwrap();

    let vad = CausalMelVad::load_from_file(&vp).unwrap();
    let sig = |val: f32| 1.0 / (1.0 + (-val).exp());
    let silu = |val: f32| val * sig(val);

    // Exact f16-quantized weights
    let w1 = f16::from_f32(0.01).to_f32();
    let b1 = f16::from_f32(0.5).to_f32();
    let w2 = f16::from_f32(0.02).to_f32();
    let b2 = f16::from_f32(-0.1).to_f32();
    let wih = f16::from_f32(0.015).to_f32();
    let bih = f16::from_f32(0.1).to_f32();
    let whh = f16::from_f32(0.01).to_f32();
    let bhh = f16::from_f32(-0.05).to_f32();
    let hw0 = f16::from_f32(0.05).to_f32();
    let hw1 = f16::from_f32(-0.03).to_f32();
    let hb0 = f16::from_f32(0.2).to_f32();
    let hb1 = f16::from_f32(-0.4).to_f32();

    let mut st = VadStreamState::new();
    let mut c1_hist = [0.0_f32; 2];
    let mut c2_hist = [0.0_f32; 2];
    let mut gru_h = 0.0_f32;

    for step in 0..10 {
        let feat_val = -2.0 + (step as f32) * 0.6;
        let got = vad.step_frame(&[feat_val; NUM_MEL_BINS], &mut st);

        let c1 = silu(b1 + (c1_hist[0] + c1_hist[1] + feat_val) * w1 * (mel_bins as f32));
        c1_hist = [c1_hist[1], feat_val];
        let c2 = silu(b2 + (c2_hist[0] + c2_hist[1] + c1) * w2 * (hid as f32));
        c2_hist = [c2_hist[1], c1];
        let ih = bih + c2 * wih * (hid as f32);
        let hh = bhh + gru_h * whh * (hid as f32);
        let reset_g = sig(ih + hh);
        let update_g = sig(ih + hh);
        let cand_n = (ih + reset_g * hh).tanh();
        gru_h = (1.0 - update_g) * cand_n + update_g * gru_h;
        let exp_sp = sig(hb0 + gru_h * hw0 * (hid as f32));
        let exp_eou = sig(hb1 + gru_h * hw1 * (hid as f32));

        assert!((got.speech_prob - exp_sp).abs() < 1e-4, "step={step}");
        assert!((got.eou_prob - exp_eou).abs() < 1e-4, "step={step}");
    }
}

#[test]
fn e2e_1635_oracle_mel_interior_slice_matches_full_buffer_up_to_global_max() {
    let mel = WhisperMelExtractor::new().unwrap();
    let full = speech_burst(SAMPLE_RATE, 0.25); // 100 frames
    let slice_start = 1_600; // frame 10
    let slice_end = 14_400; // frame 90
    let sub = &full[slice_start..slice_end]; // 80 frames

    let (f_full, n_full, max_full) = mel.extract_f32_with_max(&full);
    let (f_sub, n_sub, max_sub) = mel.extract_f32_with_max(sub);
    assert_eq!(n_full, 100);
    assert_eq!(n_sub, 80);

    // Interior frames (>= 3 frames away from slice boundaries) have identical STFT windows!
    let expected_shift = (max_full - max_sub) * 0.25;
    for f_sub_idx in 5..75 {
        let f_full_idx = f_sub_idx + 10;
        for m in 0..NUM_MEL_BINS {
            let v_full = f_full[m * n_full + f_full_idx];
            let v_sub = f_sub[m * n_sub + f_sub_idx];
            // Away from the dynamic floor, unnormalized log10 values are bit-close.
            if v_full > (max_full - 7.5 + 4.0) * 0.25 && v_sub > (max_sub - 7.5 + 4.0) * 0.25 {
                assert!(
                    (v_full - v_sub).abs() <= expected_shift.abs() + 1e-4,
                    "interior frame mismatch at m={m} f={f_sub_idx}: full={v_full} sub={v_sub}"
                );
            }
        }
    }
}

#[test]
fn e2e_1636_oracle_vad_chunk_by_chunk_vs_batch_parity_prime_chunk_sizes() {
    let vad = shared_calibrated_vad();
    let mut pcm = vec![0.0_f32; 1_234];
    pcm.extend(speech_burst(5_678, 0.28));
    pcm.extend(vec![0.0_f32; 2_345]);
    let offline = vad.predict_pcm(&pcm);

    for chunk in [1usize, 13, 79, 199, 200, 201, 401, 997] {
        let mut cache = VadStreamCache::new();
        let mut pos = 0usize;
        while pos < pcm.len() {
            pos = (pos + chunk).min(pcm.len());
            vad.advance_stream(&pcm[..pos], &mut cache);
        }
        let streamed = vad.predict_pcm_cached(&pcm, &mut cache);
        assert_eq!(streamed.len(), offline.len(), "chunk={chunk}");
        for (a, b) in streamed.iter().zip(&offline) {
            assert_eq!(
                a.speech_prob.to_bits(),
                b.speech_prob.to_bits(),
                "chunk={chunk}"
            );
            assert_eq!(a.eou_prob.to_bits(), b.eou_prob.to_bits(), "chunk={chunk}");
        }
    }
}

#[test]
fn e2e_1637_oracle_mel_amplitude_scaling_exact_max_shift() {
    let mel = WhisperMelExtractor::new().unwrap();
    let base = speech_burst(SAMPLE_RATE / 2, 0.15);
    let (f_base, n, max_base) = mel.extract_f32_with_max(&base);

    for k in [0.5_f32, 2.0, 4.0] {
        let scaled: Vec<f32> = base.iter().map(|&x| x * k).collect();
        let (f_scaled, n2, max_scaled) = mel.extract_f32_with_max(&scaled);
        assert_eq!(n, n2);
        // Power scales as k^2 -> log10(power) shifts by exactly 2 * log10(k)!
        let expected_delta = 2.0 * k.log10();
        assert!(
            ((max_scaled - max_base) - expected_delta).abs() < 1e-3,
            "k={k}: max shift {} != {expected_delta}",
            max_scaled - max_base
        );
        // After subtracting the 0.25 * (2*log10(k)) shift, active bins match!
        let feat_shift = 0.25 * expected_delta;
        let active_floor = (max_base - 6.0 + 4.0) * 0.25;
        for (&a, &b) in f_base.iter().zip(&f_scaled) {
            if a > active_floor {
                assert!(
                    ((b - a) - feat_shift).abs() < 1e-3,
                    "k={k}: active bin shift {} != {feat_shift}",
                    b - a
                );
            }
        }
    }
}

#[test]
fn e2e_1638_oracle_vad_polarity_inversion_exact_invariance() {
    let vad = shared_calibrated_vad();
    let mut pcm = vec![0.0_f32; SAMPLE_RATE / 4];
    pcm.extend(speech_burst(SAMPLE_RATE / 2, 0.30));
    pcm.extend(vec![0.0_f32; SAMPLE_RATE / 4]);
    let neg: Vec<f32> = pcm.iter().map(|&x| -x).collect();

    let f_pos = vad.predict_pcm(&pcm);
    let f_neg = vad.predict_pcm(&neg);
    assert_eq!(f_pos.len(), f_neg.len());
    for (a, b) in f_pos.iter().zip(&f_neg) {
        assert!((a.speech_prob - b.speech_prob).abs() < 1e-5);
        assert!((a.eou_prob - b.eou_prob).abs() < 1e-5);
    }
}

#[test]
fn e2e_1639_oracle_mel_and_vad_frame_counts_monotonic_with_audio_length() {
    let mel = WhisperMelExtractor::new().unwrap();
    let vad = shared_calibrated_vad();
    let mut prev_mel = 0usize;
    let mut prev_vad = 0usize;

    for len in (0..=4_000).step_by(17) {
        let pcm = vec![0.1_f32; len];
        let (feats, mf, _) = mel.extract_f32_with_max(&pcm);
        let vf = vad.predict_pcm(&pcm).len();
        assert_eq!(feats.len(), NUM_MEL_BINS * mf);
        assert!(mf >= prev_mel, "mel frames regressed at len={len}");
        assert!(vf >= prev_vad, "vad frames regressed at len={len}");
        if len > 0 {
            assert_eq!(vf, len / HOP_LENGTH + 1);
        }
        prev_mel = mf;
        prev_vad = vf;
    }
}

#[test]
fn e2e_1640_oracle_mel_finite_energy_bounds_across_8_signal_classes() {
    let mel = WhisperMelExtractor::new().unwrap();
    let mut impulse = vec![0.0_f32; 1_600];
    impulse[800] = 0.8;
    let chirp: Vec<f32> = (0..3_200)
        .map(|i| {
            let t = i as f32 / SAMPLE_RATE as f32;
            0.3 * (2.0 * PI * (200.0 + 3000.0 * t) * t).sin()
        })
        .collect();
    let square: Vec<f32> = (0..1_600)
        .map(|i| if (i / 20) % 2 == 0 { 0.4 } else { -0.4 })
        .collect();

    let signals = [
        vec![0.0_f32; 1_600],
        impulse,
        chirp,
        square,
        sine(100.0, 0.2, 1_600),
        sine(7_500.0, 0.2, 1_600),
        speech_burst(3_200, 0.35),
        speech_burst(3_200, 0.002),
    ];
    for sig in signals {
        let (feats, frames, max_v) = mel.extract_f32_with_max(&sig);
        assert!(frames > 0 && max_v >= -10.0 - 1e-5 && max_v.is_finite());
        let lo = (max_v - 4.0) * 0.25 - 1e-4;
        let hi = (max_v + 4.0) * 0.25 + 1e-4;
        assert!(feats.iter().all(|&v| v.is_finite() && v >= lo && v <= hi));
        let attained = feats.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!((attained - (max_v + 4.0) * 0.25).abs() < 1e-4);
    }
}

#[test]
fn e2e_1641_oracle_min_cut_index_bounds_and_window_containment() {
    let mut pcm = speech_burst(SAMPLE_RATE, 0.3);
    pcm.extend(vec![0.0_f32; SAMPLE_RATE / 2]);
    pcm.extend(speech_burst(SAMPLE_RATE, 0.3));
    pcm.extend(vec![0.0_f32; SAMPLE_RATE / 2]);
    pcm.extend(speech_burst(SAMPLE_RATE, 0.3));

    for &(min_s, max_s) in &[
        (0usize, pcm.len()),
        (SAMPLE_RATE / 4, SAMPLE_RATE * 2),
        (SAMPLE_RATE, SAMPLE_RATE * 3),
        (SAMPLE_RATE * 2, pcm.len()),
        (500, 1_000), // narrow window < 6 frames -> clamps to end
    ] {
        let cut = find_low_energy_split(&pcm, min_s, max_s);
        assert!(cut <= pcm.len());
        assert!(
            (min_s..=max_s).contains(&cut),
            "cut={cut} outside [{min_s}, {max_s}]"
        );
    }
}

#[test]
fn e2e_1642_oracle_min_cut_polarity_and_scaling_invariance() {
    let mut pcm = speech_burst(SAMPLE_RATE, 0.25);
    let gap_s = pcm.len();
    pcm.extend(vec![0.0_f32; SAMPLE_RATE / 2]);
    let gap_e = pcm.len();
    pcm.extend(speech_burst(SAMPLE_RATE, 0.25));

    let neg: Vec<f32> = pcm.iter().map(|&x| -x).collect();
    let scaled: Vec<f32> = pcm.iter().map(|&x| x * 2.0).collect();

    let c_pos = find_low_energy_split(&pcm, SAMPLE_RATE / 2, SAMPLE_RATE * 2);
    let c_neg = find_low_energy_split(&neg, SAMPLE_RATE / 2, SAMPLE_RATE * 2);
    let c_scl = find_low_energy_split(&scaled, SAMPLE_RATE / 2, SAMPLE_RATE * 2);

    assert_eq!(
        c_pos, c_neg,
        "polarity inversion must produce exact same min-cut"
    );
    assert!((gap_s..=gap_e).contains(&c_pos));
    assert!((gap_s..=gap_e).contains(&c_scl));
}

#[test]
fn e2e_1643_oracle_compute_level_exact_closed_form_formula() {
    let cases: &[(&[f32], f32)] = &[
        (&[], 0.0),
        (&[0.0, 0.0], 0.0),
        (&[-0.1, 0.05], 0.4),
        (&[0.25], 1.0),
        (&[-0.5, 0.2], 1.0),
        (&[0.01, -0.02, 0.015], 0.08),
    ];
    for &(pcm, expected) in cases {
        let got = compute_level(pcm);
        assert!(
            (got - expected).abs() < 1e-6,
            "compute_level({pcm:?})={got} != {expected}"
        );
    }
}

#[test]
fn e2e_1644_oracle_trailing_silence_monotonic_with_appended_zeros() {
    let base = speech_burst(SAMPLE_RATE, 0.30);
    let mut prev = trailing_silence_samples_from_tail(&base);
    let mut buf = base;
    for step in 1..=10usize {
        buf.extend(vec![0.0_f32; 320]); // +20 ms
        let cur = trailing_silence_samples_from_tail(&buf);
        assert!(
            cur >= prev + 320,
            "step={step}: trailing silence must increase by at least 320: prev={prev} cur={cur}"
        );
        prev = cur;
    }
}

#[test]
fn e2e_1645_oracle_vad_causality_prefix_invariance_under_future_perturbation() {
    let vad = shared_calibrated_vad();
    let pcm_a = speech_burst(SAMPLE_RATE * 2, 0.25);
    let mut pcm_b = pcm_a.clone();
    // Perturb strictly in the future after sample 16,000 + N_FFT (16,400).
    for s in &mut pcm_b[SAMPLE_RATE + N_FFT..] {
        *s = 0.0;
    }
    let fa = vad.predict_pcm(&pcm_a);
    let fb = vad.predict_pcm(&pcm_b);
    assert_eq!(fa.len(), fb.len());

    // Every frame f whose right window edge (f*160 + 200) <= 16_400 must be bit-identical!
    let strict_prefix_frames = (SAMPLE_RATE + N_FFT - N_FFT / 2) / HOP_LENGTH;
    for f in 0..strict_prefix_frames {
        assert_eq!(
            fa[f].speech_prob.to_bits(),
            fb[f].speech_prob.to_bits(),
            "causality violated at frame {f}"
        );
        assert_eq!(
            fa[f].eou_prob.to_bits(),
            fb[f].eou_prob.to_bits(),
            "causality violated (eou) at frame {f}"
        );
    }
}

#[test]
fn e2e_1646_oracle_vad_trim_stats_conservation_law() {
    let vad = shared_calibrated_vad();
    let mut pcm = vec![0.0_f32; SAMPLE_RATE];
    pcm.extend(speech_burst(SAMPLE_RATE, 0.30));
    pcm.extend(vec![0.0_f32; SAMPLE_RATE * 2]);
    pcm.extend(speech_burst(SAMPLE_RATE, 0.30));
    pcm.extend(vec![0.0_f32; SAMPLE_RATE]);

    for preserve_leading in [false, true] {
        let (_, st) = vad.trim_and_compress_pcm(&pcm, preserve_leading);
        assert!(st.applied);
        assert!(st.trimmed_ms <= st.orig_ms);
        let reconstructed =
            st.trimmed_ms + st.saved_leading_ms + st.saved_trailing_ms + st.saved_internal_ms;
        assert!(
            reconstructed.abs_diff(st.orig_ms) <= 3,
            "conservation law broken (preserve_leading={preserve_leading}): {reconstructed} vs {} \
             ({st:?})",
            st.orig_ms
        );
    }
}

#[test]
fn e2e_1647_oracle_compress_long_silences_polarity_invariance() {
    let mut pcm = vec![0.0_f32; SAMPLE_RATE];
    pcm.extend(speech_burst(SAMPLE_RATE, 0.30));
    pcm.extend(vec![0.0_f32; SAMPLE_RATE * 2]);
    pcm.extend(speech_burst(SAMPLE_RATE, 0.30));
    let neg: Vec<f32> = pcm.iter().map(|&x| -x).collect();

    let c_pos = compress_long_silences(&pcm);
    let c_neg = compress_long_silences(&neg);
    assert_eq!(c_pos.len(), c_neg.len());
    for (a, b) in c_pos.iter().zip(&c_neg) {
        assert!((a + b).abs() < 1e-6);
    }
}

#[test]
fn e2e_1648_oracle_normalize_low_gain_preserves_sign_and_amplifies_magnitude() {
    let mut ducked = vec![0.0_f32; SAMPLE_RATE * 2];
    for (i, s) in ducked.iter_mut().enumerate() {
        let amp = if (SAMPLE_RATE / 2..SAMPLE_RATE * 3 / 2).contains(&i) {
            0.004
        } else {
            0.00004
        };
        *s = amp * (i as f32 * 0.13).sin();
    }
    let out = normalize_low_gain_speech_pcm(&ducked);
    assert!(matches!(out, Cow::Owned(_)));
    for (&x, &y) in ducked.iter().zip(out.iter()) {
        if x > 0.0 {
            assert!(y > 0.0 && y >= x);
        } else if x < 0.0 {
            assert!(y < 0.0 && y <= x);
        } else {
            assert_eq!(y, 0.0);
        }
    }
}

// ============================================================================
// Axis H: Fault Injection, Corrupt Weights, Adversarial Inputs & Concurrency
// Torture (E2E-1649 .. E2E-1664)
// ============================================================================

#[test]
fn e2e_1649_adversarial_mel_mixed_nan_inf_huge_1e25_and_clipping_100() {
    let mel = WhisperMelExtractor::new().unwrap();
    let cases = [
        vec![1e25_f32; 1_600],
        vec![-1e25_f32; 1_600],
        vec![100.0_f32; 1_600],
        vec![-100.0_f32; 1_600],
        {
            let mut v = speech_burst(1_600, 0.25);
            v[0] = f32::NAN;
            v[100] = f32::INFINITY;
            v[200] = f32::NEG_INFINITY;
            v[300] = 1e25;
            v[400] = -100.0;
            v
        },
    ];
    for (idx, pcm) in cases.iter().enumerate() {
        let (feats, frames, max_v) = mel.extract_f32_with_max(pcm);
        assert!(frames > 0, "case {idx}");
        assert!(max_v.is_finite(), "case {idx}: max_v={max_v} not finite");
        assert!(
            feats.iter().all(|v| v.is_finite()),
            "case {idx}: non-finite mel feature leaked"
        );
    }
}

#[test]
fn e2e_1650_adversarial_vad_predict_pcm_nan_inf_subnormal_and_huge_1e25() {
    let vad = shared_calibrated_vad();
    let cases = [
        vec![f32::NAN; 1_600],
        vec![f32::INFINITY; 1_600],
        vec![f32::NEG_INFINITY; 1_600],
        vec![1e25_f32; 1_600],
        vec![-100.0_f32; 1_600],
        vec![f32::MIN_POSITIVE * 1e-6; 1_600],
        {
            let mut v = speech_burst(1_600, 0.3);
            v[50] = f32::NAN;
            v[250] = f32::INFINITY;
            v[500] = 1e25;
            v
        },
    ];
    for (idx, pcm) in cases.iter().enumerate() {
        let frames = vad.predict_pcm(pcm);
        assert!(!frames.is_empty(), "case {idx}");
        for (f_i, fr) in frames.iter().enumerate() {
            assert!(
                fr.speech_prob.is_finite() && (0.0..=1.0).contains(&fr.speech_prob),
                "case {idx} frame {f_i}: invalid speech_prob={}",
                fr.speech_prob
            );
            assert!(
                fr.eou_prob.is_finite() && (0.0..=1.0).contains(&fr.eou_prob),
                "case {idx} frame {f_i}: invalid eou_prob={}",
                fr.eou_prob
            );
        }
        let eou = vad.tail_eou_prob(pcm);
        assert!(
            eou.is_finite() && (0.0..=1.0).contains(&eou),
            "case {idx} eou={eou}"
        );
    }
}

#[test]
fn e2e_1651_adversarial_vad_step_frame_nan_inf_extreme_logits_finite_and_bounded() {
    let vad = shared_calibrated_vad();
    let mut st = VadStreamState::new();
    for feat in [
        [f32::NAN; NUM_MEL_BINS],
        [f32::INFINITY; NUM_MEL_BINS],
        [f32::NEG_INFINITY; NUM_MEL_BINS],
        [1e30_f32; NUM_MEL_BINS],
        [-1e30_f32; NUM_MEL_BINS],
        [-2.0_f32; NUM_MEL_BINS], // recovery frame after hostile inputs
    ] {
        let fr = vad.step_frame(&feat, &mut st);
        assert!(
            fr.speech_prob.is_finite() && (0.0..=1.0).contains(&fr.speech_prob),
            "invalid speech_prob={} for feat[0]={}",
            fr.speech_prob,
            feat[0]
        );
        assert!(
            fr.eou_prob.is_finite() && (0.0..=1.0).contains(&fr.eou_prob),
            "invalid eou_prob={} for feat[0]={}",
            fr.eou_prob,
            feat[0]
        );
    }
}

#[test]
fn e2e_1652_adversarial_dsp_gates_mixed_nan_inf_and_clipping_100() {
    // Low-gain speech with an isolated NaN/Inf sample to stress normalize_low_gain_speech_pcm!
    let mut hostile_low = vec![0.0_f32; SAMPLE_RATE * 2];
    for (i, s) in hostile_low.iter_mut().enumerate() {
        let amp = if (SAMPLE_RATE / 2..SAMPLE_RATE * 3 / 2).contains(&i) {
            0.004
        } else {
            0.00004
        };
        *s = amp * (i as f32 * 0.12).sin();
    }
    hostile_low[SAMPLE_RATE] = f32::NAN;
    hostile_low[SAMPLE_RATE + 1] = f32::INFINITY;
    hostile_low[SAMPLE_RATE + 2] = f32::NEG_INFINITY;

    let norm = normalize_low_gain_speech_pcm(&hostile_low);
    assert_eq!(norm.len(), hostile_low.len());
    // Pure clipped ±100 buffer
    let clipped: Vec<f32> = (0..SAMPLE_RATE * 2)
        .map(|i| if i % 2 == 0 { 100.0 } else { -100.0 })
        .collect();
    for buf in [&hostile_low, &clipped] {
        let lvl = compute_level(buf);
        assert!(lvl.is_finite() && (0.0..=1.0).contains(&lvl));
        let _ = has_speech_energy(buf);
        let sp = find_low_energy_split(buf, SAMPLE_RATE / 2, SAMPLE_RATE * 3 / 2);
        assert!(sp <= buf.len());
        let comp = compress_long_silences(buf);
        assert!(comp.len() <= buf.len());
        let ts = trailing_silence_samples_from_tail(buf);
        assert!(ts <= buf.len());
    }
}

#[test]
fn e2e_1653_adversarial_pure_dc_and_subnormal_across_full_vad_and_dsp_stack() {
    let mel = WhisperMelExtractor::new().unwrap();
    let vad = shared_calibrated_vad();

    for buf in [
        vec![1.0_f32; SAMPLE_RATE * 2],
        vec![-1.0_f32; SAMPLE_RATE * 2],
        vec![100.0_f32; SAMPLE_RATE * 2],
        vec![f32::from_bits(1); SAMPLE_RATE * 2],
    ] {
        let (feats, frames, max_v) = mel.extract_f32_with_max(&buf);
        assert!(frames > 0 && max_v.is_finite());
        assert!(feats.iter().all(|v| v.is_finite()));

        let vframes = vad.predict_pcm(&buf);
        assert!(
            vframes
                .iter()
                .all(|f| f.speech_prob.is_finite() && f.eou_prob.is_finite())
        );
        let (trimmed, stats) = vad.trim_and_compress_pcm(&buf, false);
        assert!(trimmed.len() <= buf.len());
        assert!(stats.tail_eou_prob.is_finite());
        assert!(find_low_energy_split(&buf, 1_000, SAMPLE_RATE) <= buf.len());
        assert!(compress_long_silences(&buf).len() <= buf.len());
        assert!(trailing_silence_samples_from_tail(&buf) <= buf.len());
    }
}

#[test]
fn e2e_1654_adversarial_zero_one_two_three_sample_micro_buffers() {
    let mel = WhisperMelExtractor::new().unwrap();
    let vad = shared_calibrated_vad();

    for len in [0usize, 1, 2, 3, 159, 160, 199, 200, 201] {
        let buf = vec![0.25_f32; len];
        let (feats, frames, max_v) = mel.extract_f32_with_max(&buf);
        assert_eq!(feats.len(), NUM_MEL_BINS * frames);
        assert!(max_v.is_finite());

        let mut cache = VadStreamCache::new();
        vad.advance_stream(&buf, &mut cache);
        let vf_c = vad.predict_pcm_cached(&buf, &mut cache);
        let vf_o = vad.predict_pcm(&buf);
        assert_eq!(vf_c.len(), vf_o.len());
        assert!(vad.tail_eou_prob(&buf).is_finite());
        assert_eq!(vad.trim_and_compress_pcm(&buf, false).0.len(), len);
        assert!(compute_level(&buf).is_finite());
        assert!(!has_speech_energy(&buf));
        assert_eq!(normalize_low_gain_speech_pcm(&buf).len(), len);
        assert!(find_low_energy_split(&buf, 0, len) <= len);
        assert!(compress_long_silences(&buf).len() <= len);
        assert!(trailing_silence_samples_from_tail(&buf) <= len);
    }
}

#[test]
fn e2e_1655_adversarial_30s_full_audio_buffer_mel_and_vad_streaming_budget() {
    let mel = WhisperMelExtractor::new().unwrap();
    let vad = shared_calibrated_vad();

    // 30s audio (480,000 samples): 5x (4s speech + 2s pause)
    let mut pcm = Vec::with_capacity(SAMPLE_RATE * 30);
    for _ in 0..5 {
        pcm.extend(speech_burst(SAMPLE_RATE * 4, 0.25));
        pcm.extend(vec![0.0_f32; SAMPLE_RATE * 2]);
    }
    assert_eq!(pcm.len(), SAMPLE_RATE * 30);

    let t0 = Instant::now();
    let (feats, frames, max_v) = mel.extract_f32_with_max(&pcm);
    assert_eq!(frames, 3_000);
    assert_eq!(feats.len(), NUM_MEL_BINS * 3_000);
    assert!(max_v.is_finite() && feats.iter().all(|v| v.is_finite()));

    let mut cache = VadStreamCache::new();
    let (trimmed, stats) = vad.trim_and_compress_pcm_cached(&pcm, false, &mut cache);
    assert!(stats.applied);
    assert!(trimmed.len() < pcm.len());
    assert!(stats.saved_internal_ms > 2_000);
    assert!(
        t0.elapsed() < Duration::from_secs(5),
        "30s mel+vad took too long: {:?}",
        t0.elapsed()
    );
}

#[test]
fn e2e_1656_adversarial_vad_corrupt_missing_tensor_and_header_truncation() {
    let dir = tempfile::tempdir().unwrap();

    // 1. Empty 0-byte file
    let p_empty = dir.path().join("empty.safetensors");
    std::fs::write(&p_empty, b"").unwrap();
    assert!(CausalMelVad::load_from_file(&p_empty).is_err());

    // 2. Truncated valid safetensors
    let p_valid = dir.path().join("valid.safetensors");
    write_calibrated_vad(&p_valid, -3.0, 2.0);
    let raw = std::fs::read(&p_valid).unwrap();
    let p_trunc = dir.path().join("trunc.safetensors");
    std::fs::write(&p_trunc, &raw[..raw.len() / 2]).unwrap();
    assert!(CausalMelVad::load_from_file(&p_trunc).is_err());

    // 3. Missing head.bias
    let st = safetensors::SafeTensors::deserialize(&raw).unwrap();
    let views: Vec<(&str, TensorView<'_>)> = st
        .tensors()
        .into_iter()
        .filter(|(name, _)| name != "head.bias")
        .map(|(n, tv)| {
            (
                Box::leak(n.into_boxed_str()) as &str,
                TensorView::new(tv.dtype(), tv.shape().to_vec(), tv.data()).unwrap(),
            )
        })
        .collect();
    let p_missing = dir.path().join("missing_head_bias.safetensors");
    std::fs::write(&p_missing, safetensors::serialize(views, None).unwrap()).unwrap();
    assert!(CausalMelVad::load_from_file(&p_missing).is_err());

    // 4. Directory path instead of file
    assert!(CausalMelVad::load_from_file(dir.path()).is_err());
}

#[test]
fn e2e_1657_adversarial_vad_wrong_shapes_all_10_tensors() {
    let dir = tempfile::tempdir().unwrap();
    let (h, m, k, g) = (48usize, NUM_MEL_BINS, 3usize, 48 * 3);
    let tensor_specs: [(&str, Vec<usize>, Vec<usize>); 10] = [
        ("conv1.weight", vec![h, m, k], vec![h, m, 2]),
        ("conv1.bias", vec![h], vec![h - 1]),
        ("conv2.weight", vec![h, h, k], vec![h, h - 1, k]),
        ("conv2.bias", vec![h], vec![h + 1]),
        ("gru.weight_ih_l0", vec![g, h], vec![g, h - 1]),
        ("gru.bias_ih_l0", vec![g], vec![g - 1]),
        ("gru.weight_hh_l0", vec![g, h], vec![g - 1, h]),
        ("gru.bias_hh_l0", vec![g], vec![g + 1]),
        ("head.weight", vec![2, h], vec![3, h]),
        ("head.bias", vec![2], vec![3]),
    ];

    for bad_idx in 0..10usize {
        let mut bufs: Vec<(&str, Vec<usize>, Vec<u8>)> = Vec::with_capacity(10);
        for (i, (name, good_sh, bad_sh)) in tensor_specs.iter().enumerate() {
            let sh = if i == bad_idx {
                bad_sh.clone()
            } else {
                good_sh.clone()
            };
            let elems: usize = sh.iter().product();
            bufs.push((*name, sh, vec![0u8; elems * 2]));
        }
        let views: Vec<(&str, TensorView<'_>)> = bufs
            .iter()
            .map(|(n, s, d)| (*n, TensorView::new(Dtype::F16, s.clone(), d).unwrap()))
            .collect();
        let path = dir.path().join(format!("bad_{bad_idx}.safetensors"));
        std::fs::write(&path, safetensors::serialize(views, None).unwrap()).unwrap();
        assert!(
            CausalMelVad::load_from_file(&path).is_err(),
            "corrupted shape of tensor `{}` must be rejected",
            tensor_specs[bad_idx].0
        );
    }
}

#[test]
fn e2e_1658_adversarial_vad_f32_loads_and_i32_dtype_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let (h, m, k, g) = (48usize, NUM_MEL_BINS, 3usize, 48 * 3);
    let specs: [(&str, Vec<usize>); 10] = [
        ("conv1.weight", vec![h, m, k]),
        ("conv1.bias", vec![h]),
        ("conv2.weight", vec![h, h, k]),
        ("conv2.bias", vec![h]),
        ("gru.weight_ih_l0", vec![g, h]),
        ("gru.bias_ih_l0", vec![g]),
        ("gru.weight_hh_l0", vec![g, h]),
        ("gru.bias_hh_l0", vec![g]),
        ("head.weight", vec![2, h]),
        ("head.bias", vec![2]),
    ];

    // Valid F32 weights load cleanly.
    let f32_bufs: Vec<(&str, Vec<usize>, Vec<u8>)> = specs
        .iter()
        .map(|(n, s)| (*n, s.clone(), vec![0u8; s.iter().product::<usize>() * 4]))
        .collect();
    let p_f32 = dir.path().join("f32.safetensors");
    let views_f32: Vec<(&str, TensorView<'_>)> = f32_bufs
        .iter()
        .map(|(n, s, d)| (*n, TensorView::new(Dtype::F32, s.clone(), d).unwrap()))
        .collect();
    std::fs::write(&p_f32, safetensors::serialize(views_f32, None).unwrap()).unwrap();
    let vad = CausalMelVad::load_from_file(&p_f32).unwrap();
    let out = vad.predict_pcm(&speech_burst(1_600, 0.2));
    assert!(!out.is_empty());

    // Unsupported I32 weights must return Err.
    let p_i32 = dir.path().join("i32.safetensors");
    let views_i32: Vec<(&str, TensorView<'_>)> = f32_bufs
        .iter()
        .map(|(n, s, d)| (*n, TensorView::new(Dtype::I32, s.clone(), d).unwrap()))
        .collect();
    std::fs::write(&p_i32, safetensors::serialize(views_i32, None).unwrap()).unwrap();
    assert!(CausalMelVad::load_from_file(&p_i32).is_err());
}

#[test]
fn e2e_1659_adversarial_vad_nan_weights_in_safetensors_safe() {
    let dir = tempfile::tempdir().unwrap();
    let (hid, mel_bins, ksz, gates) = (48usize, NUM_MEL_BINS, 3usize, 48 * 3);
    let mut map: BTreeMap<&str, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
    map.insert(
        "conv1.weight",
        (
            vec![hid, mel_bins, ksz],
            f16_vec(&vec![f32::NAN; hid * mel_bins * ksz]),
        ),
    );
    map.insert(
        "conv1.bias",
        (vec![hid], f16_vec(&vec![f32::INFINITY; hid])),
    );
    map.insert(
        "conv2.weight",
        (vec![hid, hid, ksz], f16_vec(&vec![0.0; hid * hid * ksz])),
    );
    map.insert("conv2.bias", (vec![hid], f16_vec(&vec![0.0; hid])));
    map.insert(
        "gru.weight_ih_l0",
        (vec![gates, hid], f16_vec(&vec![0.0; gates * hid])),
    );
    map.insert("gru.bias_ih_l0", (vec![gates], f16_vec(&vec![0.0; gates])));
    map.insert(
        "gru.weight_hh_l0",
        (vec![gates, hid], f16_vec(&vec![0.0; gates * hid])),
    );
    map.insert("gru.bias_hh_l0", (vec![gates], f16_vec(&vec![0.0; gates])));
    map.insert("head.weight", (vec![2, hid], f16_vec(&vec![0.0; 2 * hid])));
    map.insert("head.bias", (vec![2], f16_vec(&[0.0, 0.0])));

    let path = dir.path().join("nan_weights.safetensors");
    let views: Vec<(&str, TensorView<'_>)> = map
        .iter()
        .map(|(n, (s, d))| (*n, TensorView::new(Dtype::F16, s.clone(), d).unwrap()))
        .collect();
    std::fs::write(&path, safetensors::serialize(views, None).unwrap()).unwrap();

    if let Ok(vad) = CausalMelVad::load_from_file(&path) {
        let frames = vad.predict_pcm(&speech_burst(1_600, 0.25));
        for fr in frames {
            assert!(fr.speech_prob.is_finite() && (0.0..=1.0).contains(&fr.speech_prob));
            assert!(fr.eou_prob.is_finite() && (0.0..=1.0).contains(&fr.eou_prob));
        }
    }
}

#[test]
fn e2e_1660_adversarial_streaming_preview_usize_max_and_extreme_durations() {
    let cd = preview_gpu_cooldown(usize::MAX, Duration::MAX);
    assert_eq!(cd, Duration::from_millis(480));
    let cd0 = preview_gpu_cooldown(usize::MAX, Duration::ZERO);
    assert_eq!(cd0, Duration::from_millis(60));

    let _ = should_trigger_streaming_preview(
        usize::MAX,
        usize::MAX,
        usize::MAX,
        usize::MAX,
        Some(usize::MAX),
        true,
    );
    let _ = should_trigger_streaming_preview(usize::MAX, 0, 1, usize::MAX - 10, None, true);
}

#[test]
fn e2e_1661_adversarial_impulse_and_sparse_click_train_rejection() {
    // Sparse 1-sample impulses on quiet background must not trigger low-gain amplification.
    let mut clicks = vec![0.00004_f32; SAMPLE_RATE * 2];
    clicks[4_000] = 0.008;
    clicks[20_000] = -0.008;
    assert!(!has_speech_energy(&clicks));
    assert!(matches!(
        normalize_low_gain_speech_pcm(&clicks),
        Cow::Borrowed(_)
    ));

    let mel = WhisperMelExtractor::new().unwrap();
    let (feats, frames, max_v) = mel.extract_f32_with_max(&clicks);
    assert!(frames > 0 && max_v.is_finite() && feats.iter().all(|v| v.is_finite()));
}

#[test]
fn e2e_1662_concurrency_6_threads_shared_mel_extractor_torture() {
    let mel = Arc::new(WhisperMelExtractor::new().unwrap());
    let mut threads = Vec::new();
    for tid in 0..6usize {
        let m = Arc::clone(&mel);
        threads.push(std::thread::spawn(move || {
            let freq = 250.0 + (tid as f32) * 550.0;
            let pcm = sine(freq, 0.25, SAMPLE_RATE / 4 + tid * 160);
            let (ref_f, ref_n, ref_max) = m.extract_f32_with_max(&pcm);
            for _ in 0..40 {
                let (f, n, mx) = m.extract_f32_with_max(&pcm);
                assert_eq!(n, ref_n);
                assert_eq!(mx.to_bits(), ref_max.to_bits());
                assert_eq!(f, ref_f);
            }
        }));
    }
    for th in threads {
        th.join().unwrap();
    }
}

#[test]
fn e2e_1663_concurrency_6_threads_shared_causal_vad_streaming_torture() {
    let dir = tempfile::tempdir().unwrap();
    let vp = dir.path().join("vad.safetensors");
    write_calibrated_vad(&vp, -3.0, 2.0);
    let vad = Arc::new(CausalMelVad::load_from_file(&vp).unwrap());

    let chunk_sizes = [64usize, 160, 320, 512, 800, 1_024];
    let mut threads = Vec::new();
    for &cs in &chunk_sizes {
        let v = Arc::clone(&vad);
        threads.push(std::thread::spawn(move || {
            let mut pcm = vec![0.0_f32; 1_600];
            pcm.extend(speech_burst(6_400, 0.28));
            pcm.extend(vec![0.0_f32; 1_600]);
            let offline: Vec<VadFrame> = v.predict_pcm(&pcm);
            for _ in 0..15 {
                let mut cache = VadStreamCache::new();
                let mut pos = 0usize;
                while pos < pcm.len() {
                    pos = (pos + cs).min(pcm.len());
                    v.advance_stream(&pcm[..pos], &mut cache);
                }
                let streamed = v.predict_pcm_cached(&pcm, &mut cache);
                assert_eq!(streamed.len(), offline.len());
                for (a, b) in streamed.iter().zip(&offline) {
                    assert_eq!(a.speech_prob.to_bits(), b.speech_prob.to_bits());
                    assert_eq!(a.eou_prob.to_bits(), b.eou_prob.to_bits());
                }
            }
        }));
    }
    for th in threads {
        th.join().unwrap();
    }
}

#[test]
fn e2e_1664_concurrency_6_threads_combined_mel_vad_dsp_preview_torture() {
    let mel = Arc::new(WhisperMelExtractor::new().unwrap());
    let dir = tempfile::tempdir().unwrap();
    let vp = dir.path().join("vad.safetensors");
    write_calibrated_vad(&vp, -3.0, 2.0);
    let vad = Arc::new(CausalMelVad::load_from_file(&vp).unwrap());

    let mut threads = Vec::new();
    for tid in 0..6usize {
        let m = Arc::clone(&mel);
        let v = Arc::clone(&vad);
        threads.push(std::thread::spawn(move || {
            for iter in 0..10usize {
                let mut pcm = vec![0.0_f32; 8_000];
                pcm.extend(speech_burst(
                    16_000 + tid * 320,
                    0.25 + (iter as f32) * 0.01,
                ));
                pcm.extend(vec![0.0_f32; 16_000]);

                let norm = normalize_low_gain_speech_pcm(&pcm);
                let comp = compress_long_silences(&norm);
                let cut = find_low_energy_split(&comp, 4_000, comp.len().saturating_sub(1));
                assert!(cut <= comp.len());
                let ts = trailing_silence_samples_from_tail(&pcm);
                let (run, _) = should_trigger_streaming_preview(pcm.len(), ts, 0, 0, None, true);
                assert!(run);
                let cd = preview_gpu_cooldown(pcm.len(), Duration::from_millis(100));
                assert!(cd >= Duration::from_millis(35));

                let (feats, frames, max_v) = m.extract_f32_with_max(&comp);
                assert!(frames > 0 && max_v.is_finite() && feats.iter().all(|x| x.is_finite()));

                let mut cache = VadStreamCache::new();
                let (trimmed, stats) = v.trim_and_compress_pcm_cached(&pcm, false, &mut cache);
                assert!(trimmed.len() <= pcm.len());
                assert!(stats.tail_eou_prob.is_finite());
            }
        }));
    }
    for th in threads {
        th.join().unwrap();
    }
}
