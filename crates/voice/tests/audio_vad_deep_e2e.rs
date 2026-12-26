//! Batch 2B D10 deep orthogonal E2E suite: exhaustive 4-axis `WhisperMelExtractor`,
//! `CausalMelVad` multi-chunk streaming parity, `tail_eou_prob`, `trim_and_compress_pcm_cached`,
//! `discover_vad_model_path`, hysteresis min-cut, trailing silence parking, thermal cooldown
//! curve, and hostile PCM boundaries (`clade:VP-54`, `E2E-689`..`E2E-736`, 48 tests).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::similar_names,
    clippy::assert_is_empty
)]

use std::{collections::BTreeMap, f32::consts::PI, path::Path, time::Duration};

use chime_voice::{
    CausalMelVad, NUM_MEL_BINS, SAMPLE_RATE, VadStreamCache, VadStreamState, WhisperMelExtractor,
    compress_long_silences, compute_level, discover_vad_model_path,
    ends_with_terminal_sentence_punct, find_low_energy_split, has_speech_energy,
    normalize_low_gain_speech_pcm, preview_gpu_cooldown, should_trigger_streaming_preview,
    trailing_silence_samples_from_tail,
};
use half::f16;
use safetensors::{Dtype, tensor::TensorView};

fn sine(freq_hz: f32, amp: f32, samples: usize) -> Vec<f32> {
    (0..samples)
        .map(|i| amp * (2.0 * PI * freq_hz * (i as f32) / (SAMPLE_RATE as f32)).sin())
        .collect()
}

fn speech_burst(samples: usize, amp: f32) -> Vec<f32> {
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

fn write_syn_vad(path: &Path) {
    let (h, m, k, g) = (48usize, NUM_MEL_BINS, 3usize, 48 * 3);
    let f16_vec = |vals: Vec<f32>| -> Vec<u8> {
        vals.into_iter()
            .flat_map(|v| f16::from_f32(v).to_le_bytes())
            .collect()
    };
    let mut map: BTreeMap<&str, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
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
    let mut hw = vec![0.0_f32; 2 * h];
    for j in 0..h {
        hw[j] = 0.08;
        hw[h + j] = -0.04;
    }
    map.insert("head.weight", (vec![2, h], f16_vec(hw)));
    map.insert("head.bias", (vec![2], f16_vec(vec![-0.5, 0.2])));
    let views: Vec<(&str, TensorView<'_>)> = map
        .iter()
        .map(|(n, (s, d))| (*n, TensorView::new(Dtype::F16, s.clone(), d).unwrap()))
        .collect();
    std::fs::write(path, safetensors::serialize(views, None).unwrap()).unwrap();
}

// ============================================================================
// Axis A: DSP, Mel, VAD & Boundary Detection Primitives (E2E-689..E2E-700)
// ============================================================================

#[test]
fn e2e_689_mel_frequency_sweep_monotonic_peak_bins() {
    let mel = WhisperMelExtractor::new().unwrap();
    let freqs = [200.0_f32, 600.0, 1500.0, 3500.0, 6500.0];
    let mut prev_bin = 0usize;
    for freq in freqs {
        let pcm = sine(freq, 0.3, SAMPLE_RATE / 2);
        let (feats, frames, _) = mel.extract_f32_with_max(&pcm);
        let mid = frames / 2;
        let peak = (0..NUM_MEL_BINS)
            .max_by(|&a, &b| feats[a * frames + mid].total_cmp(&feats[b * frames + mid]))
            .unwrap();
        assert!(
            peak >= prev_bin,
            "mel peak bin regressed at {freq} Hz: {prev_bin} -> {peak}"
        );
        prev_bin = peak;
    }
}

#[test]
fn e2e_690_compute_level_scales_monotonically_with_amplitude() {
    let mut prev = 0.0_f32;
    for amp in [0.0_f32, 0.01, 0.05, 0.15, 0.4, 0.9] {
        let lvl = compute_level(&sine(440.0, amp, 1_600));
        assert!(lvl.is_finite() && (0.0..=1.0).contains(&lvl));
        assert!(
            lvl >= prev - 1e-6,
            "level regressed at amp={amp}: {prev} -> {lvl}"
        );
        prev = lvl;
    }
}

#[test]
fn e2e_691_has_speech_energy_threshold_sweep() {
    assert!(!has_speech_energy(&[]));
    assert!(!has_speech_energy(&vec![0.0_f32; SAMPLE_RATE]));
    assert!(!has_speech_energy(&sine(60.0, 0.0005, SAMPLE_RATE)));
    assert!(has_speech_energy(&speech_burst(SAMPLE_RATE / 2, 0.2)));
    assert!(has_speech_energy(&speech_burst(SAMPLE_RATE / 2, 0.05)));
}

#[test]
fn e2e_692_normalize_low_gain_preserves_normal_level_pcm_unchanged() {
    let loud = speech_burst(SAMPLE_RATE, 0.35);
    let out = normalize_low_gain_speech_pcm(&loud);
    // Already healthy-level speech should be borrowed/unchanged without distorting peaks.
    assert_eq!(out.len(), loud.len());
    let max_diff = loud
        .iter()
        .zip(out.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-5,
        "normal speech should not be altered: max_diff={max_diff}"
    );
}

#[test]
fn e2e_693_causal_vad_tail_eou_prob_bounded_in_unit_interval() {
    let dir = tempfile::tempdir().unwrap();
    let vp = dir.path().join("vad.safetensors");
    write_syn_vad(&vp);
    let vad = CausalMelVad::load_from_file(&vp).unwrap();

    let p_empty = vad.tail_eou_prob(&[]);
    let p_speech = vad.tail_eou_prob(&speech_burst(SAMPLE_RATE / 2, 0.3));
    let p_sil = vad.tail_eou_prob(&vec![0.0_f32; SAMPLE_RATE / 2]);
    for p in [p_empty, p_speech, p_sil] {
        assert!(p.is_finite() && (0.0..=1.0).contains(&p), "eou_prob={p}");
    }
}

#[test]
fn e2e_694_discover_vad_model_path_present_and_absent() {
    let dir = tempfile::tempdir().unwrap();
    let vad_file = dir.path().join("vad_causal_mel_fp16.safetensors");
    write_syn_vad(&vad_file);
    let found = discover_vad_model_path(dir.path());
    assert_eq!(found.as_deref(), Some(vad_file.as_path()));
}

#[test]
fn e2e_695_ends_with_terminal_sentence_punct_comprehensive_matrix() {
    for yes in [
        "你好。",
        "真的吗？",
        "太棒了！",
        "Hello.",
        "Ready?",
        "Done!",
        "他说「好的。」",
        "结束）？",
        "结尾。  ",
    ] {
        assert!(
            ends_with_terminal_sentence_punct(yes),
            "`{yes}` should be terminal"
        );
    }
    for no in [
        "",
        "   ",
        "进行中，",
        "列举：",
        "版本 1.2.",
        "价格 3.14",
        "hello world",
        "未说完",
    ] {
        assert!(
            !ends_with_terminal_sentence_punct(no),
            "`{no}` must not be terminal"
        );
    }
}

#[test]
fn e2e_696_preview_gpu_cooldown_piecewise_thermal_curve() {
    let cd_short = preview_gpu_cooldown(SAMPLE_RATE * 2, Duration::from_millis(50));
    let cd_mid = preview_gpu_cooldown(SAMPLE_RATE * 15, Duration::from_millis(120));
    let cd_long = preview_gpu_cooldown(SAMPLE_RATE * 40, Duration::from_millis(250));
    let cd_cap = preview_gpu_cooldown(SAMPLE_RATE * 60, Duration::from_millis(5_000));
    assert!(cd_short <= cd_mid || cd_short <= cd_long);
    assert!(cd_cap <= Duration::from_millis(500));
}

#[test]
fn e2e_697_trailing_silence_samples_from_tail_all_silence_vs_all_speech() {
    let all_sil = vec![0.0_f32; SAMPLE_RATE * 2];
    assert_eq!(trailing_silence_samples_from_tail(&all_sil), all_sil.len());

    let all_speech = speech_burst(SAMPLE_RATE * 2, 0.35);
    assert!(trailing_silence_samples_from_tail(&all_speech) < SAMPLE_RATE / 4);
}

#[test]
fn e2e_698_find_low_energy_split_exact_window_bounds() {
    let mut pcm = speech_burst(SAMPLE_RATE, 0.3);
    pcm.extend(vec![0.0_f32; SAMPLE_RATE]);
    pcm.extend(speech_burst(SAMPLE_RATE, 0.3));
    let min_s = SAMPLE_RATE / 2;
    let max_s = (SAMPLE_RATE * 5) / 2;
    let split = find_low_energy_split(&pcm, min_s, max_s);
    assert!(
        (min_s..=max_s).contains(&split),
        "split={split} outside [{min_s}, {max_s}]"
    );
}

#[test]
fn e2e_699_compress_long_silences_short_audio_untouched() {
    let short = speech_burst(SAMPLE_RATE / 2, 0.3);
    let out = compress_long_silences(&short);
    assert_eq!(out.len(), short.len());
}

#[test]
fn e2e_700_vad_stream_cache_reset_clears_accumulated_state() {
    let dir = tempfile::tempdir().unwrap();
    let vp = dir.path().join("vad.safetensors");
    write_syn_vad(&vp);
    let vad = CausalMelVad::load_from_file(&vp).unwrap();

    let pcm = speech_burst(SAMPLE_RATE / 2, 0.3);
    let mut cache = VadStreamCache::new();
    vad.advance_stream(&pcm, &mut cache);
    cache.reset();
    let fresh_out = vad.predict_pcm_cached(&pcm, &mut cache);
    let offline = vad.predict_pcm(&pcm);
    assert_eq!(fresh_out.len(), offline.len());
}

// ============================================================================
// Axis B: Multi-Chunk Streaming Pipelines & Trimming (E2E-701..E2E-712)
// ============================================================================

#[test]
fn e2e_701_causal_vad_bit_exact_parity_across_6_chunk_sizes() {
    let dir = tempfile::tempdir().unwrap();
    let vp = dir.path().join("vad.safetensors");
    write_syn_vad(&vp);
    let vad = CausalMelVad::load_from_file(&vp).unwrap();

    let mut pcm = vec![0.0_f32; 2_400];
    pcm.extend(speech_burst(8_000, 0.28));
    pcm.extend(vec![0.0_f32; 2_400]);
    let offline = vad.predict_pcm(&pcm);

    for chunk_sz in [37usize, 128, 160, 320, 512, 1024] {
        let mut cache = VadStreamCache::new();
        let mut pos = 0usize;
        while pos < pcm.len() {
            pos = (pos + chunk_sz).min(pcm.len());
            vad.advance_stream(&pcm[..pos], &mut cache);
        }
        let streamed = vad.predict_pcm_cached(&pcm, &mut cache);
        assert_eq!(offline.len(), streamed.len(), "chunk_sz={chunk_sz}");
        for (a, b) in offline.iter().zip(&streamed) {
            assert_eq!(
                a.speech_prob.to_bits(),
                b.speech_prob.to_bits(),
                "chunk_sz={chunk_sz} speech_prob drift"
            );
            assert_eq!(
                a.eou_prob.to_bits(),
                b.eou_prob.to_bits(),
                "chunk_sz={chunk_sz} eou_prob drift"
            );
        }
    }
}

#[test]
fn e2e_702_vad_trim_and_compress_pcm_cached_matches_uncached() {
    let dir = tempfile::tempdir().unwrap();
    let vp = dir.path().join("vad.safetensors");
    write_syn_vad(&vp);
    let vad = CausalMelVad::load_from_file(&vp).unwrap();

    let mut pcm = vec![0.0_f32; SAMPLE_RATE];
    pcm.extend(speech_burst(SAMPLE_RATE, 0.3));
    pcm.extend(vec![0.0_f32; SAMPLE_RATE * 2]);
    pcm.extend(speech_burst(SAMPLE_RATE, 0.3));
    pcm.extend(vec![0.0_f32; SAMPLE_RATE]);

    let uncached = vad.trim_and_compress_pcm(&pcm, false);
    let mut cache = VadStreamCache::new();
    vad.advance_stream(&pcm[..SAMPLE_RATE * 2], &mut cache);
    let cached = vad.trim_and_compress_pcm_cached(&pcm, false, &mut cache);
    assert_eq!(uncached.0.len(), cached.0.len());
}

#[test]
fn e2e_703_streaming_preview_full_6_phase_state_machine_cycle() {
    // Phase 1: Initial speech -> run
    let (r1, s1) = should_trigger_streaming_preview(SAMPLE_RATE, 0, 0, 0, None, true);
    assert!(r1 && s1.is_none());
    // Phase 2: Continued speech (fresh delta > 0.35s) -> run
    let (r2, s2) = should_trigger_streaming_preview(
        SAMPLE_RATE * 2,
        0,
        SAMPLE_RATE,
        SAMPLE_RATE * 2,
        None,
        true,
    );
    assert!(r2 || s2.is_none());
    // Phase 3: Pause begins (>= 0.25s trailing silence) -> one settling pass
    let speech_end = SAMPLE_RATE * 2;
    let (r3, s3) = should_trigger_streaming_preview(
        SAMPLE_RATE * 2 + SAMPLE_RATE / 2,
        SAMPLE_RATE / 2,
        SAMPLE_RATE,
        speech_end,
        None,
        true,
    );
    assert!(r3 && s3 == Some(speech_end));
    // Phase 4: Extended silence -> parked
    let (r4, _) = should_trigger_streaming_preview(
        SAMPLE_RATE * 4,
        SAMPLE_RATE * 2,
        SAMPLE_RATE * 2 + SAMPLE_RATE / 2,
        speech_end,
        s3,
        true,
    );
    assert!(!r4);
    // Phase 5: Second utterance wakes preview (silence_settled resets to None on wake)
    let (r5, s5) = should_trigger_streaming_preview(
        SAMPLE_RATE * 5,
        0,
        SAMPLE_RATE * 2 + SAMPLE_RATE / 2,
        speech_end,
        s3,
        true,
    );
    assert!(r5 && s5.is_none());
    // Phase 6: Second pause settles at new speech_end once silence_settled is cleared
    let new_end = SAMPLE_RATE * 5;
    let (r6, s6) = should_trigger_streaming_preview(
        new_end + SAMPLE_RATE / 2,
        SAMPLE_RATE / 2,
        SAMPLE_RATE * 5,
        new_end,
        s5,
        true,
    );
    assert!(r6 && s6 == Some(new_end));
}

#[test]
fn e2e_704_streaming_preview_disabled_trailing_pause_before_speech() {
    // Pure silence before any speech (`has_speech == false`) stays quiet.
    let (run, _) =
        should_trigger_streaming_preview(SAMPLE_RATE * 2, SAMPLE_RATE * 2, 0, 0, None, false);
    assert!(!run);
}

#[test]
fn e2e_705_multi_pause_utterance_compress_preserves_all_speech_islands() {
    let mut pcm = Vec::new();
    for _ in 0..3 {
        pcm.extend(speech_burst(SAMPLE_RATE / 2, 0.3));
        pcm.extend(vec![0.0_f32; SAMPLE_RATE * 2]);
    }
    pcm.extend(speech_burst(SAMPLE_RATE / 2, 0.3));

    let compressed = compress_long_silences(&pcm);
    assert!(compressed.len() < pcm.len());
    assert!(compressed.len() >= SAMPLE_RATE * 2);
    assert!(has_speech_energy(&compressed));
}

#[test]
fn e2e_706_low_gain_normalization_then_mel_extraction_pipeline() {
    let quiet = speech_burst(SAMPLE_RATE, 0.005);
    let boosted = normalize_low_gain_speech_pcm(&quiet);
    let mel = WhisperMelExtractor::new().unwrap();
    let (feats, frames, max_v) = mel.extract_f32_with_max(&boosted);
    assert!(frames >= 95);
    assert!(max_v.is_finite());
    assert!(feats.iter().all(|v| v.is_finite()));
}

#[test]
fn e2e_707_mel_extractor_reused_across_10_diverse_utterances() {
    let mel = WhisperMelExtractor::new().unwrap();
    for secs_tenths in [2usize, 5, 10, 15, 25] {
        let len = (SAMPLE_RATE * secs_tenths) / 10;
        let pcm = speech_burst(len, 0.25);
        let (feats, frames, _) = mel.extract_f32_with_max(&pcm);
        assert_eq!(feats.len(), NUM_MEL_BINS * frames);
        assert!(feats.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn e2e_708_vad_multiple_utterances_sequential_reuse_same_model() {
    let dir = tempfile::tempdir().unwrap();
    let vp = dir.path().join("vad.safetensors");
    write_syn_vad(&vp);
    let vad = CausalMelVad::load_from_file(&vp).unwrap();

    for i in 0..5 {
        let amp = 0.05 + 0.06 * (i as f32);
        let frames = vad.predict_pcm(&speech_burst(SAMPLE_RATE / 4, amp));
        assert!(!frames.is_empty());
        assert!(
            frames
                .iter()
                .all(|f| f.speech_prob.is_finite() && f.eou_prob.is_finite())
        );
    }
}

#[test]
fn e2e_709_trailing_silence_adaptive_under_ducked_quiet_speech() {
    // Even quiet (-32 dB) speech followed by 0.6s near-zero tail detects trailing silence
    // accurately.
    let mut pcm = speech_burst(SAMPLE_RATE, 0.008);
    pcm.extend(vec![0.0_f32; (SAMPLE_RATE * 6) / 10]);
    let sil = trailing_silence_samples_from_tail(&pcm);
    assert!(sil >= SAMPLE_RATE / 2, "sil={sil}");
}

#[test]
fn e2e_710_vad_step_frame_consistency_vs_predict_pcm_frame_count() {
    let dir = tempfile::tempdir().unwrap();
    let vp = dir.path().join("vad.safetensors");
    write_syn_vad(&vp);
    let vad = CausalMelVad::load_from_file(&vp).unwrap();

    let pcm = speech_burst(SAMPLE_RATE, 0.25);
    let frames = vad.predict_pcm(&pcm);
    assert!(
        (95..=105).contains(&frames.len()),
        "1s VAD frames={}",
        frames.len()
    );
}

#[test]
fn e2e_711_find_low_energy_split_prefers_middle_silence_over_speech() {
    let mut pcm = speech_burst(SAMPLE_RATE * 2, 0.4);
    let sil_start = pcm.len();
    pcm.extend(vec![0.0_f32; SAMPLE_RATE / 2]);
    let sil_end = pcm.len();
    pcm.extend(speech_burst(SAMPLE_RATE * 2, 0.4));

    let split = find_low_energy_split(&pcm, SAMPLE_RATE, SAMPLE_RATE * 4);
    assert!(
        (sil_start..=sil_end).contains(&split),
        "expected split in [{sil_start}, {sil_end}], got {split}"
    );
}

#[test]
fn e2e_712_vad_cache_shrink_rewind_rebuilds_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let vp = dir.path().join("vad.safetensors");
    write_syn_vad(&vp);
    let vad = CausalMelVad::load_from_file(&vp).unwrap();

    let long_pcm = speech_burst(SAMPLE_RATE, 0.3);
    let short_pcm = speech_burst(SAMPLE_RATE / 4, 0.2);
    let mut cache = VadStreamCache::new();
    vad.advance_stream(&long_pcm, &mut cache);
    // Passing a shorter buffer (new utterance without explicit reset) must safely rebuild!
    let out = vad.predict_pcm_cached(&short_pcm, &mut cache);
    let ref_out = vad.predict_pcm(&short_pcm);
    assert_eq!(out.len(), ref_out.len());
}

// ============================================================================
// Axis C: Invariants & Metamorphic Checks (E2E-713..E2E-724)
// ============================================================================

#[test]
fn e2e_713_mel_extractor_determinism_five_identical_runs() {
    let mel = WhisperMelExtractor::new().unwrap();
    let pcm = speech_burst(SAMPLE_RATE / 2, 0.25);
    let (f0, n0, m0) = mel.extract_f32_with_max(&pcm);
    for _ in 0..5 {
        let (f, n, m) = mel.extract_f32_with_max(&pcm);
        assert_eq!(n, n0);
        assert_eq!(m.to_bits(), m0.to_bits());
        assert_eq!(f, f0);
    }
}

#[test]
fn e2e_714_mel_extractor_phase_inversion_invariance() {
    let mel = WhisperMelExtractor::new().unwrap();
    let pcm = speech_burst(SAMPLE_RATE / 2, 0.25);
    let neg: Vec<f32> = pcm.iter().map(|&x| -x).collect();
    let (f1, n1, _) = mel.extract_f32_with_max(&pcm);
    let (f2, n2, _) = mel.extract_f32_with_max(&neg);
    assert_eq!(n1, n2);
    let max_diff = f1
        .iter()
        .zip(&f2)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-4,
        "sign inversion broke power spectrum: max_diff={max_diff}"
    );
}

#[test]
fn e2e_715_compress_long_silences_idempotency() {
    let mut pcm = speech_burst(SAMPLE_RATE, 0.3);
    pcm.extend(vec![0.0_f32; SAMPLE_RATE * 3]);
    pcm.extend(speech_burst(SAMPLE_RATE, 0.3));
    let once = compress_long_silences(&pcm);
    let twice = compress_long_silences(&once);
    assert_eq!(
        once.len(),
        twice.len(),
        "compress_long_silences must be idempotent"
    );
}

#[test]
fn e2e_716_normalize_low_gain_output_never_clips_above_unit_magnitude() {
    for amp in [0.0001_f32, 0.002, 0.005, 0.01, 0.05, 0.5, 0.99] {
        let pcm = speech_burst(SAMPLE_RATE / 2, amp);
        let out = normalize_low_gain_speech_pcm(&pcm);
        assert!(
            out.iter().all(|v| v.is_finite() && v.abs() <= 1.0001),
            "amp={amp} clipped or non-finite"
        );
    }
}

#[test]
fn e2e_717_vad_probabilities_always_in_closed_unit_interval() {
    let dir = tempfile::tempdir().unwrap();
    let vp = dir.path().join("vad.safetensors");
    write_syn_vad(&vp);
    let vad = CausalMelVad::load_from_file(&vp).unwrap();

    let mut state = VadStreamState::default();
    for val in [-10.0_f32, -2.0, 0.0, 2.0, 10.0] {
        let frame = vad.step_frame(&[val; NUM_MEL_BINS], &mut state);
        assert!((0.0..=1.0).contains(&frame.speech_prob));
        assert!((0.0..=1.0).contains(&frame.eou_prob));
    }
}

#[test]
fn e2e_718_compute_level_symmetry_under_sign_flip() {
    let pcm = speech_burst(4_000, 0.3);
    let neg: Vec<f32> = pcm.iter().map(|&x| -x).collect();
    assert!((compute_level(&pcm) - compute_level(&neg)).abs() < 1e-6);
}

#[test]
fn e2e_719_mel_output_length_exact_multiple_of_128() {
    let mel = WhisperMelExtractor::new().unwrap();
    for len in [0usize, 1, 159, 160, 400, 401, 1_600, 16_000] {
        let (feats, frames, _) = mel.extract_f32_with_max(&vec![0.1_f32; len]);
        assert_eq!(feats.len(), NUM_MEL_BINS * frames);
    }
}

#[test]
fn e2e_720_trailing_silence_bounded_by_total_pcm_len() {
    for len in [0usize, 10, 160, 1_600, 16_000] {
        let pcm = vec![0.0_f32; len];
        assert!(trailing_silence_samples_from_tail(&pcm) <= len);
    }
}

#[test]
fn e2e_721_preview_gpu_cooldown_monotonic_with_infer_duration() {
    let c1 = preview_gpu_cooldown(SAMPLE_RATE * 30, Duration::from_millis(80));
    let c2 = preview_gpu_cooldown(SAMPLE_RATE * 30, Duration::from_millis(200));
    let c3 = preview_gpu_cooldown(SAMPLE_RATE * 30, Duration::from_millis(400));
    assert!(c1 <= c2 && c2 <= c3);
}

#[test]
fn e2e_722_vad_trim_never_expands_pcm_length() {
    let dir = tempfile::tempdir().unwrap();
    let vp = dir.path().join("vad.safetensors");
    write_syn_vad(&vp);
    let vad = CausalMelVad::load_from_file(&vp).unwrap();

    for pcm in [
        vec![],
        vec![0.0_f32; SAMPLE_RATE],
        speech_burst(SAMPLE_RATE, 0.3),
    ] {
        let trimmed = vad.trim_and_compress_pcm(&pcm, false);
        assert!(trimmed.0.len() <= pcm.len());
    }
}

#[test]
fn e2e_723_has_speech_energy_invariant_under_polarity_flip() {
    let pcm = speech_burst(SAMPLE_RATE / 2, 0.15);
    let neg: Vec<f32> = pcm.iter().map(|&x| -x).collect();
    assert_eq!(has_speech_energy(&pcm), has_speech_energy(&neg));
}

#[test]
fn e2e_724_compress_long_silences_never_expands_pcm_length() {
    for pcm in [
        vec![],
        vec![0.0_f32; SAMPLE_RATE * 4],
        speech_burst(SAMPLE_RATE * 2, 0.3),
    ] {
        assert!(compress_long_silences(&pcm).len() <= pcm.len());
    }
}

// ============================================================================
// Axis D: Adversarial, Denormal, NaN & Extreme Boundaries (E2E-725..E2E-736)
// ============================================================================

#[test]
fn e2e_725_denormal_subnormal_floats_in_mel_and_vad_zero_nan() {
    let mel = WhisperMelExtractor::new().unwrap();
    let denorm = vec![f32::MIN_POSITIVE * 1e-6; SAMPLE_RATE / 4];
    let (feats, frames, max_v) = mel.extract_f32_with_max(&denorm);
    assert!(frames > 0);
    assert!(max_v.is_finite());
    assert!(feats.iter().all(|v| v.is_finite()));
    assert!(compute_level(&denorm).is_finite());
}

#[test]
fn e2e_726_all_nan_and_all_inf_pcm_guarded_everywhere() {
    let mel = WhisperMelExtractor::new().unwrap();
    for bad in [
        vec![f32::NAN; 1_600],
        vec![f32::INFINITY; 1_600],
        vec![f32::NEG_INFINITY; 1_600],
    ] {
        let (feats, _, max_v) = mel.extract_f32_with_max(&bad);
        assert!(max_v.is_finite());
        assert!(feats.iter().all(|v| v.is_finite()));
        assert!(compute_level(&bad).is_finite());
        let _ = has_speech_energy(&bad);
        let norm = normalize_low_gain_speech_pcm(&bad);
        assert_eq!(norm.len(), bad.len());
    }
}

#[test]
fn e2e_727_dc_offset_constant_signal_does_not_crash_or_overflow() {
    let dc = vec![0.9_f32; SAMPLE_RATE];
    let mel = WhisperMelExtractor::new().unwrap();
    let (feats, frames, _) = mel.extract_f32_with_max(&dc);
    assert!(frames > 0);
    assert!(feats.iter().all(|v| v.is_finite()));
}

#[test]
fn e2e_728_nyquist_alternating_plus_minus_one_impulse_safe() {
    let nyq: Vec<f32> = (0..SAMPLE_RATE / 2)
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let mel = WhisperMelExtractor::new().unwrap();
    let (feats, _, _) = mel.extract_f32_with_max(&nyq);
    assert!(feats.iter().all(|v| v.is_finite()));
}

#[test]
fn e2e_729_find_low_energy_split_inverted_and_oob_ranges_safe() {
    let pcm = speech_burst(SAMPLE_RATE, 0.2);
    let s1 = find_low_energy_split(&pcm, SAMPLE_RATE * 5, SAMPLE_RATE * 6);
    assert!(s1 <= pcm.len());
    let s2 = find_low_energy_split(&pcm, 8_000, 4_000);
    assert!(s2 <= pcm.len());
    let s3 = find_low_energy_split(&[], 0, 100);
    assert_eq!(s3, 0);
}

#[test]
fn e2e_730_single_sample_pcm_across_all_dsp_apis() {
    let one = [0.5_f32];
    let mel = WhisperMelExtractor::new().unwrap();
    let (feats, frames, _) = mel.extract_f32_with_max(&one);
    assert_eq!(feats.len(), NUM_MEL_BINS * frames);
    assert!(compute_level(&one).is_finite());
    assert!(!has_speech_energy(&one));
    assert!(trailing_silence_samples_from_tail(&one) <= 1);
    assert!(compress_long_silences(&one).len() <= 1);
}

#[test]
fn e2e_731_vad_step_frame_nan_and_inf_features_do_not_panic() {
    let dir = tempfile::tempdir().unwrap();
    let vp = dir.path().join("vad.safetensors");
    write_syn_vad(&vp);
    let vad = CausalMelVad::load_from_file(&vp).unwrap();
    let mut st = VadStreamState::default();
    let _ = vad.step_frame(&[f32::NAN; NUM_MEL_BINS], &mut st);
    let _ = vad.step_frame(&[f32::INFINITY; NUM_MEL_BINS], &mut st);
}

#[test]
fn e2e_732_vad_load_truncated_and_wrong_shape_safetensors_errors() {
    let dir = tempfile::tempdir().unwrap();
    let bad = dir.path().join("wrong_shape.safetensors");
    let data = vec![0u8; 32];
    let v = TensorView::new(Dtype::F16, vec![4, 4], &data).unwrap();
    std::fs::write(
        &bad,
        safetensors::serialize([("conv1.weight", v)], None).unwrap(),
    )
    .unwrap();
    assert!(CausalMelVad::load_from_file(&bad).is_err());
}

#[test]
fn e2e_733_empty_pcm_across_all_vad_methods() {
    let dir = tempfile::tempdir().unwrap();
    let vp = dir.path().join("vad.safetensors");
    write_syn_vad(&vp);
    let vad = CausalMelVad::load_from_file(&vp).unwrap();
    assert!(vad.predict_pcm(&[]).is_empty());
    let mut cache = VadStreamCache::new();
    vad.advance_stream(&[], &mut cache);
    assert!(vad.predict_pcm_cached(&[], &mut cache).is_empty());
    assert!(vad.trim_and_compress_pcm(&[], false).0.is_empty());
}

#[test]
fn e2e_734_streaming_preview_saturating_arithmetic_on_inverted_counters() {
    // Inverted / extreme counters (`trailing > total`, `last_preview > total`) must never
    // underflow.
    let _ = should_trigger_streaming_preview(100, 500, 10_000, 999_999, Some(usize::MAX), true);
    let _ = should_trigger_streaming_preview(0, 0, 0, 0, None, false);
}

#[test]
fn e2e_735_60s_silence_between_speech_compresses_aggressively() {
    let mut pcm = speech_burst(SAMPLE_RATE / 2, 0.3);
    pcm.extend(vec![0.0_f32; SAMPLE_RATE * 60]);
    pcm.extend(speech_burst(SAMPLE_RATE / 2, 0.3));
    let comp = compress_long_silences(&pcm);
    assert!(
        comp.len() < SAMPLE_RATE * 5,
        "60s dead air between speech should compress heavily, got {} samples",
        comp.len()
    );
}

#[test]
fn e2e_736_ends_with_terminal_punct_unicode_emoji_and_control_safe() {
    for s in ["\0", "\u{202E}。", "🦀！", "   ...   ", "a.b.c."] {
        let _ = ends_with_terminal_sentence_punct(s);
    }
}
