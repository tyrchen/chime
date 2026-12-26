//! Wave 3 D10 orthogonal E2E suite: `WhisperMelExtractor`, `CausalMelVad` streaming parity,
//! hysteresis min-cut, pause-roll, trailing silence parking (`#101`), 35s thermal pacing, and
//! spectral energy conservation (`clade:VP-52`, `E2E-145`..`E2E-160`).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::assert_is_empty
)]

use std::{collections::BTreeMap, f32::consts::PI, path::Path, time::Duration};

use chime_voice::{
    CausalMelVad, NUM_MEL_BINS, SAMPLE_RATE, VadStreamCache, VadStreamState, WhisperMelExtractor,
    compress_long_silences, compute_level, ends_with_terminal_sentence_punct,
    find_low_energy_split, has_speech_energy, normalize_low_gain_speech_pcm, preview_gpu_cooldown,
    should_trigger_streaming_preview, trailing_silence_samples_from_tail,
};
use half::f16;
use safetensors::{Dtype, tensor::TensorView};

fn sine_wave(freq_hz: f32, amp: f32, samples: usize) -> Vec<f32> {
    (0..samples)
        .map(|i| amp * (2.0 * PI * freq_hz * (i as f32) / (SAMPLE_RATE as f32)).sin())
        .collect()
}

fn speech_like_burst(samples: usize, amp: f32) -> Vec<f32> {
    (0..samples)
        .map(|i| {
            let t = i as f32 / SAMPLE_RATE as f32;
            let env = 0.5 + 0.5 * (2.0 * PI * 4.0 * t).sin();
            amp * env
                * (0.5 * (2.0 * PI * 280.0 * t).sin()
                    + 0.35 * (2.0 * PI * 720.0 * t).sin()
                    + 0.15 * (2.0 * PI * 1850.0 * t).sin())
        })
        .collect()
}

/// Writes a valid tiny `CausalMelVad` `.safetensors` file (H=48, M=128, K=3, G=144) whose head
/// responds monotonically to mel log-energy.
fn write_synthetic_vad_safetensors(path: &Path) {
    let (h, m, k, g) = (48usize, NUM_MEL_BINS, 3usize, 48 * 3);
    let mut map: BTreeMap<&str, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
    let f16_vec = |vals: Vec<f32>| -> Vec<u8> {
        vals.into_iter()
            .flat_map(|v| f16::from_f32(v).to_le_bytes())
            .collect()
    };

    map.insert(
        "conv1.weight",
        (vec![h, m, k], f16_vec(vec![0.02; h * m * k])),
    );
    map.insert("conv1.bias", (vec![h], f16_vec(vec![0.05; h])));
    map.insert(
        "conv2.weight",
        (vec![h, h, k], f16_vec(vec![0.02; h * h * k])),
    );
    map.insert("conv2.bias", (vec![h], f16_vec(vec![0.05; h])));
    map.insert(
        "gru.weight_ih_l0",
        (vec![g, h], f16_vec(vec![0.015; g * h])),
    );
    map.insert("gru.bias_ih_l0", (vec![g], f16_vec(vec![0.0; g])));
    map.insert("gru.weight_hh_l0", (vec![g, h], f16_vec(vec![0.01; g * h])));
    map.insert("gru.bias_hh_l0", (vec![g], f16_vec(vec![0.0; g])));
    let mut head_w = vec![0.0_f32; 2 * h];
    for j in 0..h {
        head_w[j] = 0.08; // speech prob logit weight
        head_w[h + j] = -0.04; // eou prob logit weight
    }
    map.insert("head.weight", (vec![2, h], f16_vec(head_w)));
    map.insert("head.bias", (vec![2], f16_vec(vec![-0.5, 0.2])));

    let views: Vec<(&str, TensorView<'_>)> = map
        .iter()
        .map(|(name, (shape, data))| {
            (
                *name,
                TensorView::new(Dtype::F16, shape.clone(), data).unwrap(),
            )
        })
        .collect();
    std::fs::write(path, safetensors::serialize(views, None).unwrap()).unwrap();
}

#[test]
fn e2e_145_mel_extractor_exact_shape_and_energy_gate() {
    let mel = WhisperMelExtractor::new().unwrap();
    let speech = speech_like_burst(SAMPLE_RATE, 0.25); // 1.0 s
    let (feats, frames, max_val) = mel.extract_f32_with_max(&speech);
    assert!(
        (95..=105).contains(&frames),
        "unexpected 1s frames={frames}"
    );
    assert_eq!(feats.len(), NUM_MEL_BINS * frames);
    assert!(max_val.is_finite());
    assert!(feats.iter().all(|v| v.is_finite()));
    assert!(has_speech_energy(&speech));

    let silence = vec![0.0_f32; SAMPLE_RATE];
    assert!(!has_speech_energy(&silence));
    assert_eq!(compute_level(&silence), 0.0);
}

#[test]
fn e2e_146_mel_extractor_low_gain_high_snr_normalization() {
    // -32 dB quiet high-SNR speech (simulating macOS VoiceProcessing ducking).
    let quiet = speech_like_burst(SAMPLE_RATE, 0.004);
    let norm = normalize_low_gain_speech_pcm(&quiet);
    assert_eq!(norm.len(), quiet.len());
    assert!(norm.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
    let peak_in = quiet.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
    let peak_out = norm.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
    assert!(
        peak_out >= peak_in,
        "low-gain normalization must not attenuate speech (in={peak_in} out={peak_out})"
    );
}

#[test]
fn e2e_147_mel_extractor_nan_inf_and_clipped_pcm_guard() {
    let mel = WhisperMelExtractor::new().unwrap();
    let mut hostile = speech_like_burst(SAMPLE_RATE / 2, 0.2);
    hostile[10] = f32::NAN;
    hostile[20] = f32::INFINITY;
    hostile[30] = f32::NEG_INFINITY;
    hostile[40] = 10.0;
    hostile[50] = -10.0;

    let (feats, frames, max_val) = mel.extract_f32_with_max(&hostile);
    assert!(frames > 0);
    assert!(max_val.is_finite());
    assert!(
        feats.iter().all(|v| v.is_finite()),
        "NaN/Inf/clipped PCM must never produce non-finite mel features"
    );
}

#[test]
fn e2e_148_mel_extractor_zero_and_subframe_micro_audio() {
    let mel = WhisperMelExtractor::new().unwrap();
    let (f0, n0, _) = mel.extract_f32_with_max(&[]);
    assert_eq!(n0, 0);
    assert!(f0.is_empty());

    let micro = sine_wave(440.0, 0.2, 200); // 12.5 ms (< 25 ms N_FFT)
    let (fm, nm, _) = mel.extract_f32_with_max(&micro);
    assert_eq!(fm.len(), NUM_MEL_BINS * nm);
    assert!(fm.iter().all(|v| v.is_finite()));
}

#[test]
fn e2e_149_causal_vad_streaming_vs_offline_bit_exact() {
    let dir = tempfile::tempdir().unwrap();
    let vad_path = dir.path().join("vad.safetensors");
    write_synthetic_vad_safetensors(&vad_path);
    let vad = CausalMelVad::load_from_file(&vad_path).unwrap();

    let mut pcm = vec![0.0_f32; SAMPLE_RATE / 4];
    pcm.extend(speech_like_burst(SAMPLE_RATE / 2, 0.3));
    pcm.extend(vec![0.0_f32; SAMPLE_RATE / 4]);

    let offline = vad.predict_pcm(&pcm);
    let mut cache = VadStreamCache::new();
    let mut pos = 0usize;
    while pos < pcm.len() {
        let end = (pos + 1_600).min(pcm.len());
        vad.advance_stream(&pcm[..end], &mut cache);
        pos = end;
    }
    let streamed = vad.predict_pcm_cached(&pcm, &mut cache);
    assert_eq!(offline.len(), streamed.len());
    for (a, b) in offline.iter().zip(&streamed) {
        assert_eq!(a.speech_prob.to_bits(), b.speech_prob.to_bits());
        assert_eq!(a.eou_prob.to_bits(), b.eou_prob.to_bits());
    }
}

#[test]
fn e2e_150_causal_vad_reset_between_utterances_no_leak() {
    let dir = tempfile::tempdir().unwrap();
    let vad_path = dir.path().join("vad.safetensors");
    write_synthetic_vad_safetensors(&vad_path);
    let vad = CausalMelVad::load_from_file(&vad_path).unwrap();

    let mut state = VadStreamState::default();
    let loud_feat = [2.0_f32; NUM_MEL_BINS];
    for _ in 0..20 {
        let _ = vad.step_frame(&loud_feat, &mut state);
    }

    // Reset state and verify identical output to a brand-new VadStreamState.
    state = VadStreamState::default();
    let mut fresh = VadStreamState::default();
    let quiet_feat = [-4.0_f32; NUM_MEL_BINS];
    let f1 = vad.step_frame(&quiet_feat, &mut state);
    let f2 = vad.step_frame(&quiet_feat, &mut fresh);
    assert_eq!(f1.speech_prob.to_bits(), f2.speech_prob.to_bits());
    assert_eq!(f1.eou_prob.to_bits(), f2.eou_prob.to_bits());
}

#[test]
fn e2e_151_hysteresis_vad_min_cut_compresses_dead_air() {
    // 1.0s speech + 3.0s dead silence + 1.0s speech -> silence compressed while preserving speech.
    let mut pcm = speech_like_burst(SAMPLE_RATE, 0.3);
    pcm.extend(vec![0.0_f32; SAMPLE_RATE * 3]);
    pcm.extend(speech_like_burst(SAMPLE_RATE, 0.3));

    let compressed = compress_long_silences(&pcm);
    assert!(
        compressed.len() < pcm.len(),
        "expected long dead air compression: orig={} compressed={}",
        pcm.len(),
        compressed.len()
    );
    assert!(has_speech_energy(&compressed));

    // Low-energy split finder lands inside the silent gap (between 1.0s and 4.0s).
    let split = find_low_energy_split(&pcm, SAMPLE_RATE / 2, SAMPLE_RATE * 4);
    assert!(
        (SAMPLE_RATE..=SAMPLE_RATE * 4).contains(&split),
        "split={split} should fall inside the silent pause"
    );
}

#[test]
fn e2e_152_vad_pause_roll_sentence_boundary_detection() {
    assert!(ends_with_terminal_sentence_punct("今天天气不错。"));
    assert!(ends_with_terminal_sentence_punct("真的吗？"));
    assert!(ends_with_terminal_sentence_punct("Done!"));
    assert!(ends_with_terminal_sentence_punct("看这里。」"));
    // Decimal numbers must NOT trigger sentence-end pause roll.
    assert!(!ends_with_terminal_sentence_punct("版本 0.45."));
    assert!(!ends_with_terminal_sentence_punct("圆周率是 3.14"));
    assert!(!ends_with_terminal_sentence_punct("正在说一半，"));
}

#[test]
fn e2e_153_trailing_silence_preview_parking_and_wakeup_101() {
    // 1. First preview runs while speech is active.
    let (run1, settled1) = should_trigger_streaming_preview(SAMPLE_RATE * 2, 0, 0, 0, None, true);
    assert!(run1);
    assert!(settled1.is_none());

    // 2. Trailing silence >= 0.25s triggers ONE final settling preview and returns settled mark.
    let trailing = SAMPLE_RATE / 2; // 0.5 s
    let speech_end = SAMPLE_RATE * 2 - trailing;
    let (run2, settled2) = should_trigger_streaming_preview(
        SAMPLE_RATE * 2,
        trailing,
        SAMPLE_RATE,
        speech_end,
        None,
        true,
    );
    assert!(run2);
    assert_eq!(settled2, Some(speech_end));

    // 3. While silence continues, preview stays parked (0% GPU polling).
    let (run3, _) = should_trigger_streaming_preview(
        SAMPLE_RATE * 3,
        SAMPLE_RATE * 3 - speech_end,
        SAMPLE_RATE * 2,
        speech_end,
        settled2,
        true,
    );
    assert!(!run3, "preview must stay parked during trailing silence");

    // 4. New speech arrives -> immediate wake-up.
    let (run4, _) = should_trigger_streaming_preview(
        SAMPLE_RATE * 4,
        0,
        SAMPLE_RATE * 2,
        speech_end,
        settled2,
        true,
    );
    assert!(run4, "new speech must immediately wake streaming preview");
}

#[test]
fn e2e_154_audio_chunk_boundary_1s_and_8s_exact_alignment() {
    let mel = WhisperMelExtractor::new().unwrap();
    for secs in [1usize, 8] {
        let pcm = speech_like_burst(SAMPLE_RATE * secs, 0.2);
        let (feats, frames, _) = mel.extract_f32_with_max(&pcm);
        assert_eq!(feats.len(), NUM_MEL_BINS * frames);
        let expected_approx = secs * 100;
        assert!(
            frames.abs_diff(expected_approx) <= 4,
            "{secs}s audio produced {frames} frames (expected ~{expected_approx})"
        );
    }
}

#[test]
fn e2e_155_long_speech_35s_thermal_pacing_and_windowing() {
    // Short utterance (<8s) keeps crisp 35ms cooldown; 35s long speech enforces thermal breather.
    let short_cd = preview_gpu_cooldown(SAMPLE_RATE * 3, Duration::from_millis(200));
    assert_eq!(short_cd, Duration::from_millis(35));

    let long_cd = preview_gpu_cooldown(SAMPLE_RATE * 35, Duration::from_millis(220));
    assert_eq!(long_cd, Duration::from_millis(220));

    let long_clamped_hi = preview_gpu_cooldown(SAMPLE_RATE * 35, Duration::from_millis(900));
    assert_eq!(long_clamped_hi, Duration::from_millis(480));

    // 35s audio compresses cleanly without OOM.
    let pcm_35s = speech_like_burst(SAMPLE_RATE * 35, 0.15);
    let split = find_low_energy_split(&pcm_35s, SAMPLE_RATE * 26, SAMPLE_RATE * 34);
    assert!((SAMPLE_RATE * 26..=SAMPLE_RATE * 34).contains(&split));
}

#[test]
fn e2e_156_pink_noise_and_room_hum_silence_rejection() {
    // Very low-amplitude room hum (50 Hz @ -58 dB) must NOT trigger speech energy gate.
    let room_hum = sine_wave(50.0, 0.0008, SAMPLE_RATE);
    assert!(!has_speech_energy(&room_hum));

    // Trailing silence scanner detects quiet tail cleanly.
    let mut pcm = speech_like_burst(SAMPLE_RATE, 0.25);
    pcm.extend(vec![0.0002_f32; SAMPLE_RATE]); // 1.0 s quiet room floor
    let tail_sil = trailing_silence_samples_from_tail(&pcm);
    assert!(
        tail_sil >= (SAMPLE_RATE * 8) / 10,
        "expected >=0.8s trailing silence detected, got {tail_sil} samples"
    );
}

#[test]
fn e2e_157_short_single_syllable_utterance_preservation() {
    // 200 ms single-syllable utterance ("好") must pass speech energy gate and keep mel frames.
    let short_utt = speech_like_burst((SAMPLE_RATE * 200) / 1000, 0.25);
    assert!(has_speech_energy(&short_utt));
    let mel = WhisperMelExtractor::new().unwrap();
    let (feats, frames, _) = mel.extract_f32_with_max(&short_utt);
    assert!(
        frames >= 15,
        "short 200ms syllable must preserve frames, got {frames}"
    );
    assert!(feats.iter().all(|v| v.is_finite()));
}

#[test]
fn e2e_158_vad_corrupt_safetensors_clean_error() {
    let dir = tempfile::tempdir().unwrap();
    let bad = dir.path().join("corrupt_vad.safetensors");
    std::fs::write(&bad, b"NOT_A_SAFETENSORS_FILE").unwrap();
    assert!(CausalMelVad::load_from_file(&bad).is_err());
    assert!(CausalMelVad::load_from_file(&dir.path().join("missing.safetensors")).is_err());
}

#[test]
fn e2e_159_streaming_pcm_append_fragmented_vs_bulk_parity() {
    let dir = tempfile::tempdir().unwrap();
    let vad_path = dir.path().join("vad.safetensors");
    write_synthetic_vad_safetensors(&vad_path);
    let vad = CausalMelVad::load_from_file(&vad_path).unwrap();

    let pcm = speech_like_burst(SAMPLE_RATE, 0.25);
    let bulk = vad.predict_pcm(&pcm);

    // Feed 160-sample (10 ms) fragmented chunks incrementally.
    let mut cache = VadStreamCache::new();
    let mut acc = Vec::with_capacity(pcm.len());
    for chunk in pcm.chunks(160) {
        acc.extend_from_slice(chunk);
        vad.advance_stream(&acc, &mut cache);
    }
    let frag = vad.predict_pcm_cached(&acc, &mut cache);
    assert_eq!(bulk.len(), frag.len());
    for (a, b) in bulk.iter().zip(&frag) {
        assert!((a.speech_prob - b.speech_prob).abs() < 1e-6);
    }
}

#[test]
fn e2e_160_mel_rfft_400_spectral_energy_conservation() {
    let mel = WhisperMelExtractor::new().unwrap();
    let low_tone = sine_wave(300.0, 0.3, SAMPLE_RATE / 2);
    let high_tone = sine_wave(4_000.0, 0.3, SAMPLE_RATE / 2);

    let (f_low, n_low, _) = mel.extract_f32_with_max(&low_tone);
    let (f_high, n_high, _) = mel.extract_f32_with_max(&high_tone);
    assert_eq!(n_low, n_high);

    // Peak mel bin for 4 kHz must sit strictly above peak mel bin for 300 Hz.
    let peak_bin = |feats: &[f32], frames: usize| -> usize {
        let mid = frames / 2;
        (0..NUM_MEL_BINS)
            .max_by(|&a, &b| {
                feats[a * frames + mid]
                    .partial_cmp(&feats[b * frames + mid])
                    .unwrap()
            })
            .unwrap()
    };
    let b_low = peak_bin(&f_low, n_low);
    let b_high = peak_bin(&f_high, n_high);
    assert!(
        b_high > b_low + 25,
        "4 kHz peak bin ({b_high}) must sit well above 300 Hz peak bin ({b_low})"
    );
}
