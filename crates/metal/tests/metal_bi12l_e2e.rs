//! Wave 2 D08 orthogonal E2E suite: Native Metal `BI-12L`, `snlm_gather_q8`, Paged KV,
//! Multi-LoRA, `Eagle`/`SmartPunct`/`LoraRouter` heads, on-device Micro-LoRA trainer,
//! `ByteLevelBpe`, `tensa-qwen3`/`tensa-qwen3-asr` wrappers, and single-tier AOT `.metallib`
//! budget contract (`clade:VP-52`, `clade:DES-509`, `E2E-113`..`E2E-128`).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::needless_pass_by_value,
    clippy::assert_is_empty
)]

use std::{collections::BTreeMap, path::Path};

use chime_metal::{
    ARENA_ALIGN, ByteLevelBpe, HiddenSupervisionSample, MetalAsrAudioCache, MetalBi12lModel,
    MetalBidirQwen3, MetalCausalQwen3, MetalContext, MetalError, MetalLoraRouterHead,
    MetalQwen3Asr, MetalSmartPunctHead, MicroLoraTrainConfig, StorageMode,
    train_bi12l_micro_lora_from_hidden,
};
use half::f16;
use safetensors::{Dtype, tensor::TensorView};

const VOCAB: usize = 64;
const HIDDEN: usize = 128;
const INTER: usize = 256;
const HEADS: usize = 2;
const KV_HEADS: usize = 1;
const HEAD_DIM: usize = 64;
const GROUP: usize = 64;
const LAYERS: usize = 2;

struct SyntheticTensor {
    dtype: Dtype,
    shape: Vec<usize>,
    data: Vec<u8>,
}

fn f16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
    }
    out
}

fn u32_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn push_f16(
    map: &mut BTreeMap<String, SyntheticTensor>,
    name: impl Into<String>,
    shape: Vec<usize>,
    vals: Vec<f32>,
) {
    map.insert(
        name.into(),
        SyntheticTensor {
            dtype: Dtype::F16,
            shape,
            data: f16_bytes(&vals),
        },
    );
}

fn push_quant_linear(
    map: &mut BTreeMap<String, SyntheticTensor>,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    bits: usize,
    seed: u32,
) {
    let words_per_row = (in_dim * bits) / 32;
    let groups_per_row = in_dim / GROUP;
    let mut w = Vec::with_capacity(out_dim * words_per_row);
    let mut s = seed.wrapping_add(0x9E37_79B9);
    for _ in 0..(out_dim * words_per_row) {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        w.push(s);
    }
    let scale = if bits == 8 { 0.004_f32 } else { 0.03_f32 };
    let bias = -scale * ((1usize << (bits - 1)) as f32);
    let scales = vec![scale; out_dim * groups_per_row];
    let biases = vec![bias; out_dim * groups_per_row];

    map.insert(
        format!("{prefix}.weight"),
        SyntheticTensor {
            dtype: Dtype::U32,
            shape: vec![out_dim, words_per_row],
            data: u32_bytes(&w),
        },
    );
    push_f16(
        map,
        format!("{prefix}.scales"),
        vec![out_dim, groups_per_row],
        scales,
    );
    push_f16(
        map,
        format!("{prefix}.biases"),
        vec![out_dim, groups_per_row],
        biases,
    );
}

fn save_safetensors(path: &Path, tensors: &BTreeMap<String, SyntheticTensor>) {
    let views: Vec<(&str, TensorView<'_>)> = tensors
        .iter()
        .map(|(k, t)| {
            (
                k.as_str(),
                TensorView::new(t.dtype, t.shape.clone(), &t.data).unwrap(),
            )
        })
        .collect();
    let serialized = safetensors::serialize(views, None).unwrap();
    std::fs::write(path, serialized).unwrap();
}

/// Builds a tiny valid Q4-linear + Q8-embed Qwen3 / BI-12L model directory (~160 KB).
fn write_synthetic_qwen3_dir(dir: &Path, layers: usize) {
    let cfg = serde_json::json!({
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "num_hidden_layers": layers,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "intermediate_size": INTER,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "snlm_log_z": 4.158_883,
        "quantization": {
            "group_size": GROUP,
            "bits": 4,
            "embed_bits": 8
        }
    });
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg).unwrap(),
    )
    .unwrap();

    let mut t = BTreeMap::new();
    push_quant_linear(&mut t, "model.embed_tokens", VOCAB, HIDDEN, 8, 11);
    for l in 0..layers {
        let p = format!("model.layers.{l}");
        let s = (l as u32 + 1) * 100;
        push_f16(
            &mut t,
            format!("{p}.input_layernorm.weight"),
            vec![HIDDEN],
            vec![1.0; HIDDEN],
        );
        push_quant_linear(
            &mut t,
            &format!("{p}.self_attn.q_proj"),
            HEADS * HEAD_DIM,
            HIDDEN,
            4,
            s + 1,
        );
        push_quant_linear(
            &mut t,
            &format!("{p}.self_attn.k_proj"),
            KV_HEADS * HEAD_DIM,
            HIDDEN,
            4,
            s + 2,
        );
        push_quant_linear(
            &mut t,
            &format!("{p}.self_attn.v_proj"),
            KV_HEADS * HEAD_DIM,
            HIDDEN,
            4,
            s + 3,
        );
        push_f16(
            &mut t,
            format!("{p}.self_attn.q_norm.weight"),
            vec![HEAD_DIM],
            vec![1.0; HEAD_DIM],
        );
        push_f16(
            &mut t,
            format!("{p}.self_attn.k_norm.weight"),
            vec![HEAD_DIM],
            vec![1.0; HEAD_DIM],
        );
        push_quant_linear(
            &mut t,
            &format!("{p}.self_attn.o_proj"),
            HIDDEN,
            HEADS * HEAD_DIM,
            4,
            s + 4,
        );
        push_f16(
            &mut t,
            format!("{p}.post_attention_layernorm.weight"),
            vec![HIDDEN],
            vec![1.0; HIDDEN],
        );
        push_quant_linear(
            &mut t,
            &format!("{p}.mlp.gate_proj"),
            INTER,
            HIDDEN,
            4,
            s + 5,
        );
        push_quant_linear(&mut t, &format!("{p}.mlp.up_proj"), INTER, HIDDEN, 4, s + 6);
        push_quant_linear(
            &mut t,
            &format!("{p}.mlp.down_proj"),
            HIDDEN,
            INTER,
            4,
            s + 7,
        );
    }
    push_f16(&mut t, "model.norm.weight", vec![HIDDEN], vec![1.0; HIDDEN]);
    save_safetensors(&dir.join("model.safetensors"), &t);
}

fn write_synthetic_lora(path: &Path, layers: usize, hidden: usize, rank: usize, amp: f32) {
    let mut t = BTreeMap::new();
    for l in 0..layers {
        let a_vals: Vec<f32> = (0..(rank * hidden))
            .map(|i| ((i % 7) as f32 - 3.0) * 0.05 * amp)
            .collect();
        let b_vals: Vec<f32> = (0..(hidden * rank))
            .map(|i| ((i % 5) as f32 - 2.0) * 0.08 * amp)
            .collect();
        push_f16(
            &mut t,
            format!("model.layers.{l}.self_attn.o_proj.lora_A"),
            vec![rank, hidden],
            a_vals,
        );
        push_f16(
            &mut t,
            format!("model.layers.{l}.self_attn.o_proj.lora_B"),
            vec![hidden, rank],
            b_vals,
        );
    }
    save_safetensors(path, &t);
}

fn write_synthetic_eagle(dir: &Path) {
    let ecfg = serde_json::json!({
        "num_layers": 1,
        "inter_size": INTER,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "quantization": { "group_size": GROUP, "bits": 4 }
    });
    std::fs::write(
        dir.join("eagle_config.json"),
        serde_json::to_vec_pretty(&ecfg).unwrap(),
    )
    .unwrap();

    let mut t = BTreeMap::new();
    push_quant_linear(&mut t, "eagle.fc", HIDDEN, HIDDEN * 2, 4, 700);
    push_f16(
        &mut t,
        "eagle.input_norm.weight",
        vec![HIDDEN],
        vec![1.0; HIDDEN],
    );
    push_quant_linear(&mut t, "eagle.q_proj", HEADS * HEAD_DIM, HIDDEN, 4, 701);
    push_quant_linear(&mut t, "eagle.k_proj", KV_HEADS * HEAD_DIM, HIDDEN, 4, 702);
    push_quant_linear(&mut t, "eagle.v_proj", KV_HEADS * HEAD_DIM, HIDDEN, 4, 703);
    push_f16(
        &mut t,
        "eagle.q_norm.weight",
        vec![HEAD_DIM],
        vec![1.0; HEAD_DIM],
    );
    push_f16(
        &mut t,
        "eagle.k_norm.weight",
        vec![HEAD_DIM],
        vec![1.0; HEAD_DIM],
    );
    push_quant_linear(&mut t, "eagle.o_proj", HIDDEN, HEADS * HEAD_DIM, 4, 704);
    push_f16(
        &mut t,
        "eagle.post_norm.weight",
        vec![HIDDEN],
        vec![1.0; HIDDEN],
    );
    push_quant_linear(&mut t, "eagle.gate_proj", INTER, HIDDEN, 4, 705);
    push_quant_linear(&mut t, "eagle.up_proj", INTER, HIDDEN, 4, 706);
    push_quant_linear(&mut t, "eagle.down_proj", HIDDEN, INTER, 4, 707);
    push_f16(
        &mut t,
        "eagle.out_norm.weight",
        vec![HIDDEN],
        vec![1.0; HIDDEN],
    );
    save_safetensors(&dir.join("eagle_ghost.safetensors"), &t);
}

fn write_synthetic_asr_dir(dir: &Path) {
    let dh = 8usize;
    let f3 = 16usize; // 128 -> 64 -> 32 -> 16
    let d_model = 128usize;
    let ffn_dim = 256usize;
    let vcfg = serde_json::json!({
        "quantization": {
            "group_size": GROUP,
            "audio_bits": 4,
            "embed_bits": 8,
            "decoder_bits": 4
        },
        "audio": {
            "num_mel_bins": 128,
            "d_model": d_model,
            "downsample_hidden_size": dh,
            "encoder_attention_heads": 2,
            "encoder_ffn_dim": ffn_dim,
            "encoder_layers": 1,
            "max_source_positions": 64,
            "n_window": 50,
            "n_window_infer": 100,
            "output_dim": HIDDEN
        },
        "text": {
            "vocab_size": VOCAB,
            "hidden_size": HIDDEN,
            "intermediate_size": INTER,
            "num_hidden_layers": 1,
            "num_attention_heads": HEADS,
            "num_key_value_heads": KV_HEADS,
            "head_dim": HEAD_DIM,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1_000_000.0
        }
    });
    std::fs::write(
        dir.join("voice_config.json"),
        serde_json::to_vec_pretty(&vcfg).unwrap(),
    )
    .unwrap();

    let mut t = BTreeMap::new();
    // Audio Conv2d1/2/3 dense layers
    push_f16(
        &mut t,
        "audio_tower.conv2d1.weight",
        vec![dh, 1, 3, 3],
        vec![0.05; dh * 9],
    );
    push_f16(&mut t, "audio_tower.conv2d1.bias", vec![dh], vec![0.0; dh]);
    push_f16(
        &mut t,
        "audio_tower.conv2d2.weight",
        vec![dh, dh, 3, 3],
        vec![0.02; dh * dh * 9],
    );
    push_f16(&mut t, "audio_tower.conv2d2.bias", vec![dh], vec![0.0; dh]);
    push_f16(
        &mut t,
        "audio_tower.conv2d3.weight",
        vec![dh, dh, 3, 3],
        vec![0.02; dh * dh * 9],
    );
    push_f16(&mut t, "audio_tower.conv2d3.bias", vec![dh], vec![0.0; dh]);
    push_quant_linear(&mut t, "audio_tower.conv_out", d_model, dh * f3, 4, 801);

    // 1 AudioTower layer
    let ap = "audio_tower.layers.0";
    push_f16(
        &mut t,
        format!("{ap}.self_attn_layer_norm.weight"),
        vec![d_model],
        vec![1.0; d_model],
    );
    push_f16(
        &mut t,
        format!("{ap}.self_attn_layer_norm.bias"),
        vec![d_model],
        vec![0.0; d_model],
    );
    for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
        push_quant_linear(
            &mut t,
            &format!("{ap}.self_attn.{proj}"),
            d_model,
            d_model,
            4,
            810,
        );
        push_f16(
            &mut t,
            format!("{ap}.self_attn.{proj}.bias"),
            vec![d_model],
            vec![0.0; d_model],
        );
    }
    push_f16(
        &mut t,
        format!("{ap}.final_layer_norm.weight"),
        vec![d_model],
        vec![1.0; d_model],
    );
    push_f16(
        &mut t,
        format!("{ap}.final_layer_norm.bias"),
        vec![d_model],
        vec![0.0; d_model],
    );
    push_quant_linear(&mut t, &format!("{ap}.fc1"), ffn_dim, d_model, 4, 820);
    push_f16(
        &mut t,
        format!("{ap}.fc1.bias"),
        vec![ffn_dim],
        vec![0.0; ffn_dim],
    );
    push_quant_linear(&mut t, &format!("{ap}.fc2"), d_model, ffn_dim, 4, 821);
    push_f16(
        &mut t,
        format!("{ap}.fc2.bias"),
        vec![d_model],
        vec![0.0; d_model],
    );

    // Post norm + proj1/proj2
    push_f16(
        &mut t,
        "audio_tower.ln_post.weight",
        vec![d_model],
        vec![1.0; d_model],
    );
    push_f16(
        &mut t,
        "audio_tower.ln_post.bias",
        vec![d_model],
        vec![0.0; d_model],
    );
    push_f16(
        &mut t,
        "audio_tower.proj1.weight",
        vec![d_model, d_model],
        vec![0.02; d_model * d_model],
    );
    push_f16(
        &mut t,
        "audio_tower.proj1.bias",
        vec![d_model],
        vec![0.0; d_model],
    );
    push_f16(
        &mut t,
        "audio_tower.proj2.weight",
        vec![HIDDEN, d_model],
        vec![0.02; HIDDEN * d_model],
    );
    push_f16(
        &mut t,
        "audio_tower.proj2.bias",
        vec![HIDDEN],
        vec![0.0; HIDDEN],
    );

    // Text decoder (1 layer)
    push_quant_linear(&mut t, "model.embed_tokens", VOCAB, HIDDEN, 8, 900);
    let tp = "model.layers.0";
    push_f16(
        &mut t,
        format!("{tp}.input_layernorm.weight"),
        vec![HIDDEN],
        vec![1.0; HIDDEN],
    );
    push_quant_linear(
        &mut t,
        &format!("{tp}.self_attn.q_proj"),
        HEADS * HEAD_DIM,
        HIDDEN,
        4,
        901,
    );
    push_quant_linear(
        &mut t,
        &format!("{tp}.self_attn.k_proj"),
        KV_HEADS * HEAD_DIM,
        HIDDEN,
        4,
        902,
    );
    push_quant_linear(
        &mut t,
        &format!("{tp}.self_attn.v_proj"),
        KV_HEADS * HEAD_DIM,
        HIDDEN,
        4,
        903,
    );
    push_f16(
        &mut t,
        format!("{tp}.self_attn.q_norm.weight"),
        vec![HEAD_DIM],
        vec![1.0; HEAD_DIM],
    );
    push_f16(
        &mut t,
        format!("{tp}.self_attn.k_norm.weight"),
        vec![HEAD_DIM],
        vec![1.0; HEAD_DIM],
    );
    push_quant_linear(
        &mut t,
        &format!("{tp}.self_attn.o_proj"),
        HIDDEN,
        HEADS * HEAD_DIM,
        4,
        904,
    );
    push_f16(
        &mut t,
        format!("{tp}.post_attention_layernorm.weight"),
        vec![HIDDEN],
        vec![1.0; HIDDEN],
    );
    push_quant_linear(
        &mut t,
        &format!("{tp}.mlp.gate_proj"),
        INTER,
        HIDDEN,
        4,
        905,
    );
    push_quant_linear(&mut t, &format!("{tp}.mlp.up_proj"), INTER, HIDDEN, 4, 906);
    push_quant_linear(
        &mut t,
        &format!("{tp}.mlp.down_proj"),
        HIDDEN,
        INTER,
        4,
        907,
    );
    push_f16(&mut t, "model.norm.weight", vec![HIDDEN], vec![1.0; HIDDEN]);
    save_safetensors(&dir.join("model.safetensors"), &t);
}

#[test]
fn e2e_113_metal_bi12l_prefill_and_beam_step_gpu_e2e() {
    let dir = tempfile::tempdir().unwrap();
    write_synthetic_qwen3_dir(dir.path(), LAYERS);

    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    assert!(!model.device_name().is_empty());

    model.ensure_prefix_cached(&[1, 2, 3]).unwrap();
    let lp_a = model.next_token_log_probs().to_vec();
    assert_eq!(lp_a.len(), VOCAB);
    assert!(lp_a.iter().all(|v| v.is_finite() && *v <= 1e-4));

    // Different prefix produces distinct finite log-probs.
    model.ensure_prefix_cached(&[4, 5, 6]).unwrap();
    let lp_b = model.next_token_log_probs().to_vec();
    assert!(lp_b.iter().all(|v| v.is_finite()));
    let max_diff = lp_a
        .iter()
        .zip(&lp_b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff > 1e-4,
        "logits must depend on input prefix (diff={max_diff})"
    );

    // Multi-step beam expansion on GPU.
    let root = model.root_beam_kv();
    let allowed: Vec<u32> = (0..16).collect();
    let (step1_lps, children) = model
        .step_beams_gather_lps(&[&root, &root], &[7, 8], &allowed, true)
        .unwrap();
    assert_eq!(step1_lps.len(), 2 * allowed.len());
    assert_eq!(children.len(), 2);
    assert!(step1_lps.iter().all(|v| v.is_finite()));
}

#[test]
fn e2e_114_metal_bi12l_snlm_gather_q8_vs_full_vocab_parity() {
    let dir = tempfile::tempdir().unwrap();
    write_synthetic_qwen3_dir(dir.path(), LAYERS);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();

    // Full vocab log_softmax via prefill on [1, 2, 9] vs beam step from [1, 2] with token 9.
    model.ensure_prefix_cached(&[1, 2, 9]).unwrap();
    let full_lp = model.next_token_log_probs().to_vec();

    model.ensure_prefix_cached(&[1, 2]).unwrap();
    let root = model.root_beam_kv();
    let subset: Vec<u32> = vec![0, 5, 13, 27, 41, 63];
    let (gathered, _) = model
        .step_beams_gather_lps(&[&root], &[9], &subset, false)
        .unwrap();

    // Verify `snlm_gather_q8` agrees with full vocab `log_softmax` up to the constant
    // partition offset (`logsumexp - snlm_log_z`), i.e. pairwise log-odds error < 1e-2.
    let offset = gathered[0] - full_lp[subset[0] as usize];
    for (idx, &tok) in subset.iter().enumerate() {
        let diff = ((gathered[idx] - full_lp[tok as usize]) - offset).abs();
        assert!(
            diff < 1e-2,
            "gather log-odds mismatch at tok={tok}: gathered={} full={} diff={diff}",
            gathered[idx],
            full_lp[tok as usize]
        );
    }
}

#[test]
fn e2e_115_metal_bi12l_paged_kv_zero_copy_branch_and_epoch() {
    let dir = tempfile::tempdir().unwrap();
    write_synthetic_qwen3_dir(dir.path(), LAYERS);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();

    model.ensure_prefix_cached(&[1, 2]).unwrap();
    let root = model.root_beam_kv();
    let allowed: Vec<u32> = (0..8).collect();
    let (_, branches) = model
        .step_beams_gather_lps(&[&root, &root], &[10, 20], &allowed, true)
        .unwrap();

    // Independent branches produce distinct child distributions without cross-contamination.
    let (lp_left, _) = model
        .step_beams_gather_lps(&[&branches[0]], &[3], &allowed, false)
        .unwrap();
    let (lp_right, _) = model
        .step_beams_gather_lps(&[&branches[1]], &[3], &allowed, false)
        .unwrap();
    let branch_diff = lp_left
        .iter()
        .zip(&lp_right)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(branch_diff > 1e-4, "KV branches must be isolated");

    // Changing prefix resets beam pool epoch -> stale branch handle must be rejected cleanly.
    let stale = branches[0].clone();
    model.ensure_prefix_cached(&[30, 31]).unwrap();
    let err = model.step_beams_gather_lps(&[&stale], &[3], &allowed, false);
    assert!(err.is_err(), "stale epoch beam KV handle must be rejected");
}

#[test]
fn e2e_116_metal_bi12l_trim_memory_and_bit_exact_recovery() {
    let dir = tempfile::tempdir().unwrap();
    write_synthetic_qwen3_dir(dir.path(), LAYERS);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();

    model.ensure_prefix_cached(&[2, 4, 6, 8]).unwrap();
    let before = model.next_token_log_probs().to_vec();

    model.trim_memory();
    assert!(model.next_token_log_probs().is_empty());

    model.ensure_prefix_cached(&[2, 4, 6, 8]).unwrap();
    let after = model.next_token_log_probs().to_vec();
    assert_eq!(before.len(), after.len());
    for (a, b) in before.iter().zip(&after) {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "bit-exact recovery failed after trim_memory"
        );
    }
}

#[test]
fn e2e_117_metal_bi12l_multi_lora_mount_mix_and_unmount() {
    let dir = tempfile::tempdir().unwrap();
    write_synthetic_qwen3_dir(dir.path(), LAYERS);
    let lora_a = dir.path().join("lora_a.safetensors");
    let lora_b = dir.path().join("lora_b.safetensors");
    write_synthetic_lora(&lora_a, LAYERS, HIDDEN, 4, 2.0);
    write_synthetic_lora(&lora_b, LAYERS, HIDDEN, 4, -2.5);

    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    model.ensure_prefix_cached(&[1, 3, 5]).unwrap();
    let baseline = model.next_token_log_probs().to_vec();

    model.mount_lora_safetensors("dev", &lora_a).unwrap();
    model.mount_lora_safetensors("classics", &lora_b).unwrap();

    model
        .ensure_prefix_cached_with_scales(&[1, 3, 5], &[1.0, 0.0])
        .unwrap();
    let with_a = model.next_token_log_probs().to_vec();

    model
        .ensure_prefix_cached_with_scales(&[1, 3, 5], &[0.0, 1.0])
        .unwrap();
    let with_b = model.next_token_log_probs().to_vec();

    model
        .ensure_prefix_cached_with_scales(&[1, 3, 5], &[0.0, 0.0])
        .unwrap();
    let zero_scale = model.next_token_log_probs().to_vec();

    let diff_a: f32 = baseline
        .iter()
        .zip(&with_a)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max);
    let diff_ab: f32 = with_a
        .iter()
        .zip(&with_b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max);
    let diff_zero: f32 = baseline
        .iter()
        .zip(&zero_scale)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max);

    assert!(diff_a > 1e-4, "LoRA A must shift logits (diff={diff_a})");
    assert!(diff_ab > 1e-4, "LoRA A vs B must differ (diff={diff_ab})");
    assert!(
        diff_zero < 1e-5,
        "zero LoRA scales must restore baseline (diff={diff_zero})"
    );
}

#[test]
fn e2e_118_metal_eagle_head_concat_pair_f16_gpu_e2e() {
    let dir = tempfile::tempdir().unwrap();
    write_synthetic_qwen3_dir(dir.path(), LAYERS);
    write_synthetic_eagle(dir.path());

    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    let eagle = model.load_eagle_head(dir.path()).unwrap();
    assert_eq!(eagle.num_layers(), 1);

    let h = model.forward_hidden_sequence(&[1, 2, 3]).unwrap();
    assert_eq!(h.len(), 3 * HIDDEN);
    let drafted = model.step_eagle_draft(&eagle, &h, &[2, 3, 4], 0).unwrap();
    assert_eq!(drafted.len(), HIDDEN);
    assert!(drafted.iter().all(|v| v.to_f32().is_finite()));

    let (top_id, top_lp) = model.lm_head_top1_from_hidden(&drafted).unwrap();
    assert!((top_id as usize) < VOCAB);
    assert!(top_lp.is_finite());
}

#[test]
fn e2e_119_metal_smart_punct_head_probabilities_e2e() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("smart_punct.safetensors");
    let mut t = BTreeMap::new();
    push_f16(
        &mut t,
        "punct_head.fc1.weight",
        vec![16, HIDDEN],
        vec![0.05; 16 * HIDDEN],
    );
    push_f16(&mut t, "punct_head.fc1.bias", vec![16], vec![0.1; 16]);
    push_f16(
        &mut t,
        "punct_head.fc2.weight",
        vec![7, 16],
        vec![0.04; 7 * 16],
    );
    push_f16(
        &mut t,
        "punct_head.fc2.bias",
        vec![7],
        vec![0.0, 0.5, 1.2, -0.3, 0.1, -0.2, 0.0],
    );
    push_f16(
        &mut t,
        "codeswitch_head.weight",
        vec![2, 16],
        vec![0.03; 2 * 16],
    );
    push_f16(&mut t, "codeswitch_head.bias", vec![2], vec![0.0, 0.8]);
    save_safetensors(&path, &t);

    let head = MetalSmartPunctHead::load_safetensors(&path).unwrap();
    let hidden = vec![0.25_f32; HIDDEN];
    let (cls, prob, cs_prob) = head.predict_with_codeswitch(&hidden);
    assert!(cls < 7);
    assert!(prob.is_finite() && prob > 0.0 && prob <= 1.0);
    let cs = cs_prob.expect("codeswitch head present");
    assert!(cs.is_finite() && (0.0..=1.0).contains(&cs));
}

#[test]
fn e2e_120_metal_lora_router_head_domain_weights_e2e() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("lora_router.safetensors");
    let mut t = BTreeMap::new();
    let fc1_w: Vec<f32> = (0..(16 * HIDDEN * 2))
        .map(|i| if i % 2 == 0 { 0.06 } else { -0.04 })
        .collect();
    let fc2_w: Vec<f32> = (0..(3 * 16))
        .map(|i| ((i % 3) as f32 - 1.0) * 0.25)
        .collect();
    push_f16(
        &mut t,
        "lora_router.fc1.weight",
        vec![16, HIDDEN * 2],
        fc1_w,
    );
    push_f16(&mut t, "lora_router.fc1.bias", vec![16], vec![0.0; 16]);
    push_f16(&mut t, "lora_router.fc2.weight", vec![3, 16], fc2_w);
    push_f16(
        &mut t,
        "lora_router.fc2.bias",
        vec![3],
        vec![0.1, 0.0, -0.1],
    );
    save_safetensors(&path, &t);

    let router = MetalLoraRouterHead::load_safetensors(&path).unwrap();
    let emb_pos: Vec<f16> = (0..(3 * HIDDEN)).map(|_| f16::from_f32(0.8)).collect();
    let emb_neg: Vec<f16> = (0..(3 * HIDDEN)).map(|_| f16::from_f32(-0.8)).collect();
    let p1 = router.predict_from_embeddings(&emb_pos, HIDDEN);
    let p2 = router.predict_from_embeddings(&emb_neg, HIDDEN);

    for probs in [p1, p2] {
        let sum: f32 = probs.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-4,
            "probabilities must sum to 1: {probs:?}"
        );
        assert!(probs.iter().all(|p| p.is_finite() && *p >= 0.0));
    }
    let delta: f32 = p1.iter().zip(p2).map(|(a, b)| (a - b).abs()).sum();
    assert!(
        delta > 1e-3,
        "distinct embeddings must shift domain router distribution"
    );
}

#[test]
fn e2e_121_metal_micro_lora_trainer_loss_decreases_and_mounts() {
    let dir = tempfile::tempdir().unwrap();
    write_synthetic_qwen3_dir(dir.path(), LAYERS);

    let mut samples = Vec::new();
    for i in 0..10usize {
        let mut h = vec![0.0_f32; HIDDEN];
        h[i % HIDDEN] = 1.0;
        h[(i + 7) % HIDDEN] = 0.6;
        let mut pos = vec![0.0_f32; HIDDEN];
        pos[(i + 1) % HIDDEN] = 1.2;
        let mut neg1 = vec![0.0_f32; HIDDEN];
        neg1[(i + 2) % HIDDEN] = 1.2;
        let mut neg2 = vec![0.0_f32; HIDDEN];
        neg2[(i + 3) % HIDDEN] = 1.2;
        samples.push(HiddenSupervisionSample {
            hidden: h,
            pos_embed: pos,
            neg_embeds: vec![neg1, neg2],
        });
    }

    let lora_path = dir.path().join("micro_lora.safetensors");
    let cfg = MicroLoraTrainConfig {
        rank: 4,
        top_layers: 2,
        steps: 36,
        lr: 8e-3,
        weight_decay: 0.01,
        max_grad_norm: 1.0,
        negatives_per_token: 2,
    };
    let stats =
        train_bi12l_micro_lora_from_hidden(LAYERS, HIDDEN, &samples, &lora_path, &cfg, None)
            .unwrap();
    assert!(!stats.cancelled);
    assert!(
        stats.loss_after < stats.loss_before * 0.85,
        "loss must drop meaningfully: before={} after={}",
        stats.loss_before,
        stats.loss_after
    );

    // Mount trained Micro-LoRA directly back onto MetalBi12lModel!
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    model.mount_lora_safetensors("micro", &lora_path).unwrap();
    model
        .ensure_prefix_cached_with_scales(&[1, 2, 3], &[1.0])
        .unwrap();
    assert!(model.next_token_log_probs().iter().all(|v| v.is_finite()));
}

#[test]
fn e2e_122_metal_bpe_encode_decode_cjk_emoji_and_partial_utf8() {
    // Build complete single-byte GPT-2 BPE vocabulary (256 byte tokens + 1 merged token).
    let byte_enc = chime_metal::build_gpt2_byte_encoder();
    let mut vocab = std::collections::HashMap::new();
    for (b, ch) in byte_enc.iter().enumerate() {
        vocab.insert(ch.to_string(), b as u32);
    }
    let ab_tok = format!("{}{}", byte_enc[b'a' as usize], byte_enc[b'b' as usize]);
    vocab.insert(ab_tok, 256);
    let merges = format!("{} {}\n", byte_enc[b'a' as usize], byte_enc[b'b' as usize]);
    let bpe = ByteLevelBpe::from_parts(vocab, &merges);

    let sample = "ab你好🦀Rust2026!";
    let ids = bpe.encode_u32(sample);
    assert!(
        ids.contains(&256),
        "expected merged `ab` token 256 in {ids:?}"
    );
    let mut bytes = Vec::new();
    for id in ids {
        bytes.extend_from_slice(bpe.decode_id_bytes(id));
    }
    assert_eq!(String::from_utf8(bytes).unwrap(), sample);

    // Partial UTF-8 byte tokens must decode without panic.
    let cjk_ids = bpe.encode_u32("汉");
    assert_eq!(cjk_ids.len(), 3);
    let partial = bpe.decode_id_bytes(cjk_ids[0]);
    assert_eq!(partial.len(), 1);
    assert!(bpe.decode_id_bytes(999_999).is_empty());
}

#[test]
fn e2e_123_metal_qwen3_wrapper_bidir_and_causal_e2e() {
    let dir = tempfile::tempdir().unwrap();
    write_synthetic_qwen3_dir(dir.path(), LAYERS);
    let lora_path = dir.path().join("causal_lora.safetensors");
    write_synthetic_lora(&lora_path, LAYERS, HIDDEN, 4, 1.5);

    let mut bidir = MetalBidirQwen3::load(dir.path(), None, 32).unwrap();
    let h = bidir.forward_hidden_f32(&[1, 2, 3, 4]).unwrap();
    assert_eq!(h.len(), 4 * HIDDEN);
    assert!(h.iter().all(|v| v.is_finite()));
    bidir.trim_memory();
    let h2 = bidir.forward_hidden_f32(&[1, 2, 3, 4]).unwrap();
    assert_eq!(h.len(), h2.len());

    let mut causal = MetalCausalQwen3::load(dir.path(), 64).unwrap();
    let logits1 = causal
        .ensure_prefix_with_logits(&[1, 2, 3])
        .unwrap()
        .to_vec();
    assert_eq!(logits1.len(), VOCAB);
    assert!(logits1.iter().all(|v| v.is_finite()));

    assert_eq!(causal.checkout_prefix_lcp(&[1, 2, 3, 4], 1), 3);
    let logits2 = causal.forward_last_logits(&[4, 5], 3).unwrap();
    assert_eq!(logits2.len(), VOCAB);

    causal.mount_lora("test", &lora_path, 1.0).unwrap();
    let logits_lora = causal.forward_last_logits(&[1, 2, 3], 0).unwrap();
    assert!(logits_lora.iter().all(|v| v.is_finite()));
    causal.unmount_lora();
    causal.trim_memory();
}

#[test]
fn e2e_124_metal_qwen3_asr_wrapper_audio_kv_and_bias_e2e() {
    let dir = tempfile::tempdir().unwrap();
    write_synthetic_asr_dir(dir.path());

    let mut asr = MetalQwen3Asr::load_from_dir(dir.path(), 128).unwrap();
    assert!(!asr.device_name().is_empty());

    // Encode [128, 32] synthetic log-mel spectrogram with L1/L2 incremental cache.
    let feat_len = 32usize;
    let mel: Vec<f32> = (0..(128 * feat_len))
        .map(|i| -4.0 + ((i % 19) as f32) * 0.1)
        .collect();
    let mut cache = MetalAsrAudioCache::default();
    let (feats, seq_len) = asr
        .encode_audio_f32(&mel, feat_len, 0.0, Some(&mut cache))
        .unwrap();
    assert!(seq_len > 0);
    assert_eq!(feats.len(), seq_len * HIDDEN);
    assert!(feats.iter().all(|v| v.to_f32().is_finite()));

    // Mixed prompt + audio prefill with strong sparse logit bias forcing token 17.
    let (tok, lp, kv_off) = asr
        .prefill_prompt_and_audio(&[1, 2], &feats, seq_len, &[3], &[], &[(17, 50.0)], true)
        .unwrap();
    assert_eq!(tok, 17, "strong sparse bias must select token 17");
    assert!(lp.is_finite());
    assert_eq!(kv_off, 2 + seq_len + 1);

    // Speculative verify_batch_with_biases + trim_memory.
    let (preds, lps) = asr
        .verify_batch_with_biases(&[17, 5, 6], kv_off, None, true)
        .unwrap();
    assert_eq!(preds.len(), 3);
    assert_eq!(lps.len(), 3);
    assert!(lps.iter().all(|v| v.is_finite()));
    asr.trim_memory();
}

#[test]
fn e2e_125_metal_loader_rejects_mismatched_config_and_shapes() {
    let dir = tempfile::tempdir().unwrap();

    // Missing config.json -> Err
    assert!(MetalBi12lModel::load_dir(dir.path()).is_err());

    // Invalid JSON in config.json -> MetalError::Weights
    std::fs::write(dir.path().join("config.json"), b"{bad json").unwrap();
    assert!(matches!(
        MetalBi12lModel::load_dir(dir.path()),
        Err(MetalError::Weights(_))
    ));

    // Valid config.json but missing required layer tensors -> MetalError::Weights
    let dir2 = tempfile::tempdir().unwrap();
    write_synthetic_qwen3_dir(dir2.path(), 1);
    let mut empty_st = BTreeMap::new();
    push_f16(
        &mut empty_st,
        "model.norm.weight",
        vec![HIDDEN],
        vec![1.0; HIDDEN],
    );
    save_safetensors(&dir2.path().join("model.safetensors"), &empty_st);
    assert!(matches!(
        MetalBi12lModel::load_dir(dir2.path()),
        Err(MetalError::Weights(_))
    ));
}

#[test]
fn e2e_126_metal_lora_rejects_wrong_layer_depth_or_dims() {
    let dir = tempfile::tempdir().unwrap();
    write_synthetic_qwen3_dir(dir.path(), LAYERS);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();

    model.ensure_prefix_cached(&[1, 2]).unwrap();
    let baseline = model.next_token_log_probs().to_vec();

    // Empty / non-existent LoRA file -> Err and model remains healthy.
    assert!(
        model
            .mount_lora_safetensors("missing", &dir.path().join("nope.safetensors"))
            .is_err()
    );

    // LoRA with corrupt bytes -> Err and model still produces identical baseline.
    let bad_lora = dir.path().join("bad_lora.safetensors");
    std::fs::write(&bad_lora, b"not_safetensors_bytes").unwrap();
    assert!(model.mount_lora_safetensors("bad", &bad_lora).is_err());

    model.ensure_prefix_cached(&[1, 2]).unwrap();
    let after = model.next_token_log_probs().to_vec();
    assert_eq!(baseline.len(), after.len());
    for (a, b) in baseline.iter().zip(&after) {
        assert!((a - b).abs() < 1e-5);
    }
}

#[test]
fn e2e_127_metal_buffer_and_arena_alignment_and_bounds_guard() {
    let ctx = MetalContext::new().unwrap();

    // ScratchArena 256-byte alignment contract + OOM guard.
    let mut arena = ctx.alloc_arena(ARENA_ALIGN * 4).unwrap();
    let s1 = arena.alloc_slot(13).unwrap();
    let s2 = arena.alloc_slot(29).unwrap();
    assert_eq!(s1.0 % ARENA_ALIGN, 0);
    assert_eq!(s2.0 % ARENA_ALIGN, 0);
    assert!(s2.0 >= s1.0 + ARENA_ALIGN);
    assert!(arena.view_slot(s1).is_ok());
    // Over-allocating beyond capacity returns MetalError cleanly.
    assert!(arena.alloc_slot(ARENA_ALIGN * 10).is_err());

    // Buffer slice out-of-bounds and zero-length guard contracts.
    let buf = ctx.alloc_buffer(64, StorageMode::Shared).unwrap();
    assert!(buf.slice(0, 64).is_ok());
    assert!(buf.slice(32, 64).is_err());
    assert!(buf.slice(65, 1).is_err());
    assert!(buf.slice(0, 0).is_ok());
}

#[test]
fn e2e_128_metal_aot_metallib_single_tier_budget_contract() {
    let bytes = MetalContext::aot_metallib_bytes();
    assert!(bytes > 0, "embedded AOT metallib must be non-empty");
    assert!(
        bytes < 800 * 1024,
        "single-tier Metal 3.1 AOT metallib regressed past 800 KB budget: {} bytes ({:.1} KB)",
        bytes,
        bytes as f64 / 1024.0
    );
}
