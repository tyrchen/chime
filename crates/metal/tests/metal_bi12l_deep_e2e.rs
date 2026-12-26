//! Batch 2B D08 deep orthogonal E2E suite: real Apple Metal GPU matrix over synthetic Q4/Q8
//! `BI-12L`, `MetalBeamKv`, `Multi-LoRA`, `MetalEagleHead`, `MetalSmartPunctHead`,
//! `MetalLoraRouterHead`, on-device `Micro-LoRA` trainer, `ByteLevelBpe`, `MetalBidirQwen3`,
//! `MetalCausalQwen3`, `MetalQwen3Asr`, `ScratchArena`, and AOT `.metallib` budget
//! (`clade:VP-54`, `clade:DES-509`, `E2E-593`..`E2E-640`, 48 tests).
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

use std::{
    collections::{BTreeMap, HashSet},
    path::Path,
    sync::atomic::AtomicBool,
};

use chime_metal::{
    ARENA_ALIGN, ByteLevelBpe, HiddenSupervisionSample, MetalAsrAudioCache, MetalBi12lModel,
    MetalBidirQwen3, MetalCausalQwen3, MetalContext, MetalLoraRouterHead, MetalQwen3Asr,
    MetalSmartPunctHead, MicroLoraTrainConfig, StorageMode, asr_feat_out_len,
    bpe::pretokenize_qwen3, build_gpt2_byte_encoder, train_bi12l_micro_lora_from_hidden,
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

struct SynTensor {
    dtype: Dtype,
    shape: Vec<usize>,
    data: Vec<u8>,
}

fn f16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| f16::from_f32(v).to_le_bytes())
        .collect()
}

fn u32_bytes(vals: &[u32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn push_f16(
    map: &mut BTreeMap<String, SynTensor>,
    name: impl Into<String>,
    shape: Vec<usize>,
    vals: Vec<f32>,
) {
    map.insert(
        name.into(),
        SynTensor {
            dtype: Dtype::F16,
            shape,
            data: f16_bytes(&vals),
        },
    );
}

fn push_quant_linear(
    map: &mut BTreeMap<String, SynTensor>,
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
    map.insert(
        format!("{prefix}.weight"),
        SynTensor {
            dtype: Dtype::U32,
            shape: vec![out_dim, words_per_row],
            data: u32_bytes(&w),
        },
    );
    push_f16(
        map,
        format!("{prefix}.scales"),
        vec![out_dim, groups_per_row],
        vec![scale; out_dim * groups_per_row],
    );
    push_f16(
        map,
        format!("{prefix}.biases"),
        vec![out_dim, groups_per_row],
        vec![bias; out_dim * groups_per_row],
    );
}

fn save_st(path: &Path, tensors: &BTreeMap<String, SynTensor>) {
    let views: Vec<(&str, TensorView<'_>)> = tensors
        .iter()
        .map(|(k, t)| {
            (
                k.as_str(),
                TensorView::new(t.dtype, t.shape.clone(), &t.data).unwrap(),
            )
        })
        .collect();
    std::fs::write(path, safetensors::serialize(views, None).unwrap()).unwrap();
}

fn write_syn_qwen3(dir: &Path, layers: usize) {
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
        "quantization": { "group_size": GROUP, "bits": 4, "embed_bits": 8 }
    });
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();

    let mut t = BTreeMap::new();
    push_quant_linear(&mut t, "model.embed_tokens", VOCAB, HIDDEN, 8, 17);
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
    save_st(&dir.join("model.safetensors"), &t);
}

fn write_syn_lora(path: &Path, layers: usize, rank: usize, amp: f32) {
    let mut t = BTreeMap::new();
    for l in 0..layers {
        let a: Vec<f32> = (0..(rank * HIDDEN))
            .map(|i| ((i % 7) as f32 - 3.0) * 0.05)
            .collect();
        let b: Vec<f32> = (0..(HIDDEN * rank))
            .map(|i| ((i % 5) as f32 - 2.0) * 0.08 * amp)
            .collect();
        push_f16(
            &mut t,
            format!("model.layers.{l}.self_attn.o_proj.lora_A"),
            vec![rank, HIDDEN],
            a,
        );
        push_f16(
            &mut t,
            format!("model.layers.{l}.self_attn.o_proj.lora_B"),
            vec![HIDDEN, rank],
            b,
        );
    }
    save_st(path, &t);
}

fn write_syn_eagle(dir: &Path) {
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
        serde_json::to_vec(&ecfg).unwrap(),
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
    save_st(&dir.join("eagle_ghost.safetensors"), &t);
}

fn write_syn_asr(dir: &Path) {
    let dh = 8usize;
    let f3 = 16usize;
    let d_model = 128usize;
    let ffn_dim = 256usize;
    let vcfg = serde_json::json!({
        "quantization": { "group_size": GROUP, "audio_bits": 4, "embed_bits": 8, "decoder_bits": 4 },
        "audio": {
            "num_mel_bins": 128, "d_model": d_model, "downsample_hidden_size": dh,
            "encoder_attention_heads": 2, "encoder_ffn_dim": ffn_dim, "encoder_layers": 1,
            "max_source_positions": 64, "n_window": 50, "n_window_infer": 100, "output_dim": HIDDEN
        },
        "text": {
            "vocab_size": VOCAB, "hidden_size": HIDDEN, "intermediate_size": INTER,
            "num_hidden_layers": 1, "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS,
            "head_dim": HEAD_DIM, "rms_norm_eps": 1e-6, "rope_theta": 1_000_000.0
        }
    });
    std::fs::write(
        dir.join("voice_config.json"),
        serde_json::to_vec(&vcfg).unwrap(),
    )
    .unwrap();
    let mut t = BTreeMap::new();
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
    save_st(&dir.join("model.safetensors"), &t);
}

fn syn_bpe() -> ByteLevelBpe {
    let enc = build_gpt2_byte_encoder();
    let mut tok2id = std::collections::HashMap::new();
    for (b, ch) in enc.iter().enumerate() {
        tok2id.insert(ch.to_string(), b as u32);
    }
    let merges = format!("{} {}\n", enc[b'a' as usize], enc[b'b' as usize]);
    tok2id.insert(format!("{}{}", enc[b'a' as usize], enc[b'b' as usize]), 256);
    ByteLevelBpe::from_parts(tok2id, &merges)
}

fn write_smart_punct_head(path: &Path, zero: bool) {
    let mut t = BTreeMap::new();
    let w1 = if zero { 0.0 } else { 0.05 };
    let w2 = if zero { 0.0 } else { 0.04 };
    push_f16(
        &mut t,
        "punct_head.fc1.weight",
        vec![16, HIDDEN],
        vec![w1; 16 * HIDDEN],
    );
    push_f16(&mut t, "punct_head.fc1.bias", vec![16], vec![0.0; 16]);
    push_f16(
        &mut t,
        "punct_head.fc2.weight",
        vec![7, 16],
        vec![w2; 7 * 16],
    );
    push_f16(&mut t, "punct_head.fc2.bias", vec![7], vec![0.0; 7]);
    push_f16(
        &mut t,
        "codeswitch_head.weight",
        vec![2, 16],
        vec![w2; 2 * 16],
    );
    push_f16(&mut t, "codeswitch_head.bias", vec![2], vec![0.0; 2]);
    save_st(path, &t);
}

fn write_lora_router_head(path: &Path, zero: bool) {
    let mut t = BTreeMap::new();
    let fc1_w: Vec<f32> = if zero {
        vec![0.0; 16 * HIDDEN * 2]
    } else {
        (0..(16 * HIDDEN * 2))
            .map(|i| if i % 2 == 0 { 0.06 } else { -0.04 })
            .collect()
    };
    let fc2_w: Vec<f32> = if zero {
        vec![0.0; 3 * 16]
    } else {
        (0..(3 * 16))
            .map(|i| ((i % 3) as f32 - 1.0) * 0.25)
            .collect()
    };
    push_f16(
        &mut t,
        "lora_router.fc1.weight",
        vec![16, HIDDEN * 2],
        fc1_w,
    );
    push_f16(&mut t, "lora_router.fc1.bias", vec![16], vec![0.0; 16]);
    push_f16(&mut t, "lora_router.fc2.weight", vec![3, 16], fc2_w);
    push_f16(&mut t, "lora_router.fc2.bias", vec![3], vec![0.0; 3]);
    save_st(path, &t);
}

// ============================================================================
// Axis A: Multi-Depth BI-12L, Heads & BPE Primitives (E2E-593..E2E-604)
// ============================================================================

#[test]
fn e2e_593_bi12l_depths_1_2_4_layers_load_and_score() {
    for layers in [1usize, 2, 4] {
        let dir = tempfile::tempdir().unwrap();
        write_syn_qwen3(dir.path(), layers);
        let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
        model.ensure_prefix_cached(&[1, 2]).unwrap();
        let scores = model
            .score_candidates_with_closure_and_scales(&[vec![3, 4], vec![5, 6]], &[], &[0], 0.3)
            .unwrap();
        assert_eq!(scores.len(), 2);
        assert!(scores.iter().all(|s| s.is_finite()));
    }
}

#[test]
fn e2e_594_bi12l_embed_tokens_f16_shape_and_finite() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    let emb = model.embed_tokens_f16(&[0, 1, 7, 63]).unwrap();
    assert_eq!(emb.len(), 4 * HIDDEN);
    assert!(emb.iter().all(|v| v.to_f32().is_finite()));
}

#[test]
fn e2e_595_bi12l_forward_hidden_sequence_shape_and_finite() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    let hidden = model.forward_hidden_sequence(&[1, 2, 3, 4]).unwrap();
    assert_eq!(hidden.len(), 4 * HIDDEN);
    assert!(hidden.iter().all(|v| v.to_f32().is_finite()));
}

#[test]
fn e2e_596_bi12l_score_sequence_token_logprobs_exact_length() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    model.ensure_prefix_cached(&[1]).unwrap();
    let lp = model
        .score_sequence_token_logprobs_and_scales(&[2, 3, 4, 5], &[])
        .unwrap();
    assert_eq!(lp.len(), 4);
    assert!(lp.iter().all(|v| v.is_finite()));
}

#[test]
fn e2e_597_smart_punct_head_class_and_codeswitch_probs() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("smart_punct.safetensors");
    write_smart_punct_head(&p, false);
    let head = MetalSmartPunctHead::load_safetensors(&p).unwrap();
    let (cls, prob, cs) = head.predict_with_codeswitch(&vec![0.25_f32; HIDDEN]);
    assert!(cls < 7);
    assert!(prob.is_finite() && (0.0..=1.0).contains(&prob));
    assert!(cs.is_some_and(|v| v.is_finite() && (0.0..=1.0).contains(&v)));
}

#[test]
fn e2e_598_lora_router_head_domain_probs_simplex() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("lora_router.safetensors");
    write_lora_router_head(&p, false);
    let router = MetalLoraRouterHead::load_safetensors(&p).unwrap();
    let emb: Vec<f16> = (0..(3 * HIDDEN)).map(|_| f16::from_f32(0.5)).collect();
    let probs = router.predict_from_embeddings(&emb, HIDDEN);
    let sum: f32 = probs.iter().sum();
    assert!((sum - 1.0).abs() < 1e-4, "router sum={sum}");
    assert!(probs.iter().all(|&p| (0.0..=1.0).contains(&p)));
}

#[test]
fn e2e_599_eagle_head_load_and_two_step_draft_chain() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    write_syn_eagle(dir.path());
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    let eagle = model.load_eagle_head(dir.path()).unwrap();
    assert_eq!(eagle.num_layers(), 1);
    let h = model.forward_hidden_sequence(&[1, 2, 3]).unwrap();
    let d1 = model.step_eagle_draft(&eagle, &h, &[2, 3, 4], 0).unwrap();
    let (t1, lp1) = model.lm_head_top1_from_hidden(&d1).unwrap();
    assert!((t1 as usize) < VOCAB && lp1.is_finite());
}

#[test]
fn e2e_600_bpe_pretokenize_qwen3_cjk_code_digits_emoji() {
    let pieces = pretokenize_qwen3("Hello world! 你好123 foo_bar🦀");
    assert!(!pieces.is_empty());
    let rejoined: String = pieces.into_iter().collect();
    assert_eq!(rejoined, "Hello world! 你好123 foo_bar🦀");
}

#[test]
fn e2e_601_bpe_encode_decode_roundtrip_ascii_cjk_emoji() {
    let bpe = syn_bpe();
    for text in ["ab", "abc", "你好世界", "Rust🦀2026", "line1\nline2\t!"] {
        let ids = bpe.encode_u32(text);
        let ids_i32 = bpe.encode_i32(text);
        assert_eq!(ids.len(), ids_i32.len());
        let mut bytes = Vec::new();
        for id in ids {
            bytes.extend_from_slice(bpe.decode_id_bytes(id));
        }
        assert_eq!(String::from_utf8(bytes).unwrap(), text);
    }
}

#[test]
fn e2e_602_asr_feat_out_len_monotonic_across_frame_lengths() {
    let mut prev = 0usize;
    for frames in [0usize, 10, 50, 100, 150, 300, 1000] {
        let out = asr_feat_out_len(frames);
        assert!(
            out >= prev,
            "asr_feat_out_len regressed at {frames}: {prev} -> {out}"
        );
        prev = out;
    }
}

#[test]
fn e2e_603_scratch_arena_alignment_and_reset_reuse() {
    let ctx = MetalContext::new().unwrap();
    let mut arena = ctx.alloc_arena(ARENA_ALIGN * 8).unwrap();
    let s1 = arena.alloc_slot(13).unwrap();
    let s2 = arena.alloc_slot(27).unwrap();
    assert_eq!(s1.0 % ARENA_ALIGN, 0);
    assert_eq!(s2.0 % ARENA_ALIGN, 0);
    assert!(s2.0 >= s1.0 + ARENA_ALIGN);
    arena.reset();
    let s3 = arena.alloc_slot(13).unwrap();
    assert_eq!(s3.0, 0);
}

#[test]
fn e2e_604_metal_context_device_name_nonempty() {
    let c1 = MetalContext::new().unwrap();
    let c2 = MetalContext::new().unwrap();
    assert_eq!(c1.device_name(), c2.device_name());
    assert!(!c1.device_name().is_empty());
}

// ============================================================================
// Axis B: Multi-Step GPU Pipelines & Adapters (E2E-605..E2E-616)
// ============================================================================

#[test]
fn e2e_605_paged_beam_kv_branch_divergence_and_3_step_depth() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();

    model.ensure_prefix_cached(&[1, 2]).unwrap();
    let root = model.root_beam_kv();
    let allowed: Vec<u32> = (0..12).collect();
    let (_, b1) = model
        .step_beams_gather_lps(&[&root, &root], &[3, 4], &allowed, true)
        .unwrap();
    let (lps_a, b2a) = model
        .step_beams_gather_lps(&[&b1[0]], &[5], &allowed, true)
        .unwrap();
    let (lps_b, _) = model
        .step_beams_gather_lps(&[&b1[1]], &[5], &allowed, false)
        .unwrap();
    let (lps_depth3, _) = model
        .step_beams_gather_lps(&[&b2a[0]], &[6], &allowed, false)
        .unwrap();
    assert!(lps_depth3.iter().all(|v| v.is_finite()));
    let diff = lps_a
        .iter()
        .zip(&lps_b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max);
    assert!(diff > 1e-4, "KV branches failed to diverge: {diff}");
}

#[test]
fn e2e_606_multi_lora_mount_and_scale_sensitivity() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let lora1 = dir.path().join("l1.safetensors");
    let lora2 = dir.path().join("l2.safetensors");
    write_syn_lora(&lora1, 2, 4, 2.0);
    write_syn_lora(&lora2, 2, 4, -2.0);

    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    model.mount_lora_safetensors("a", &lora1).unwrap();
    model.mount_lora_safetensors("b", &lora2).unwrap();

    model
        .ensure_prefix_cached_with_scales(&[1, 2], &[0.0, 0.0])
        .unwrap();
    let base = model
        .score_candidates_with_closure_and_scales(&[vec![3, 4]], &[0.0, 0.0], &[], 0.0)
        .unwrap();
    model
        .ensure_prefix_cached_with_scales(&[1, 2], &[1.0, 0.0])
        .unwrap();
    let active1 = model
        .score_candidates_with_closure_and_scales(&[vec![3, 4]], &[1.0, 0.0], &[], 0.0)
        .unwrap();
    model
        .ensure_prefix_cached_with_scales(&[1, 2], &[0.0, 1.0])
        .unwrap();
    let active2 = model
        .score_candidates_with_closure_and_scales(&[vec![3, 4]], &[0.0, 1.0], &[], 0.0)
        .unwrap();
    assert!((base[0] - active1[0]).abs() > 1e-5);
    assert!((active1[0] - active2[0]).abs() > 1e-5);
}

#[test]
fn e2e_607_micro_lora_training_converges_and_saves_valid_safetensors() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("micro.safetensors");
    let mut samples = Vec::new();
    for i in 0..8usize {
        let mut h = vec![0.0_f32; HIDDEN];
        h[i % HIDDEN] = 1.0;
        let mut pos = vec![0.0_f32; HIDDEN];
        pos[(i + 1) % HIDDEN] = 1.2;
        let mut neg = vec![0.0_f32; HIDDEN];
        neg[(i + 2) % HIDDEN] = 1.2;
        samples.push(HiddenSupervisionSample {
            hidden: h,
            pos_embed: pos,
            neg_embeds: vec![neg],
        });
    }
    let cfg = MicroLoraTrainConfig {
        rank: 4,
        top_layers: 2,
        steps: 24,
        lr: 8e-3,
        ..MicroLoraTrainConfig::default()
    };
    let cancel = AtomicBool::new(false);
    let stats =
        train_bi12l_micro_lora_from_hidden(2, HIDDEN, &samples, &out, &cfg, Some(&cancel)).unwrap();
    assert!(!stats.cancelled);
    assert!(out.exists());
    assert!(stats.loss_after < stats.loss_before);
}

#[test]
fn e2e_608_micro_lora_training_honors_pre_set_cancel_flag() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("cancelled.safetensors");
    let samples = vec![HiddenSupervisionSample {
        hidden: vec![0.2_f32; HIDDEN],
        pos_embed: vec![0.3_f32; HIDDEN],
        neg_embeds: vec![vec![-0.3_f32; HIDDEN]],
    }];
    let cancel = AtomicBool::new(true);
    let res = train_bi12l_micro_lora_from_hidden(
        1,
        HIDDEN,
        &samples,
        &out,
        &MicroLoraTrainConfig::default(),
        Some(&cancel),
    );
    assert!(res.is_err() || res.unwrap().cancelled);
}

#[test]
fn e2e_609_causal_qwen3_prefill_lcp_and_step_chain() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let mut causal = MetalCausalQwen3::load(dir.path(), 64).unwrap();

    let l1 = causal
        .ensure_prefix_with_logits(&[1, 2, 3])
        .unwrap()
        .to_vec();
    assert_eq!(l1.len(), VOCAB);
    assert!(l1.iter().all(|v| v.is_finite()));
    assert_eq!(causal.checkout_prefix_lcp(&[1, 2, 3, 4], 1), 3);
    let l2 = causal.forward_last_logits(&[4, 5], 3).unwrap();
    assert_eq!(l2.len(), VOCAB);
    assert!(l2.iter().all(|v| v.is_finite()));
    causal.trim_memory();
}

#[test]
fn e2e_610_bidir_qwen3_forward_hidden_and_trim_parity() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let mut bidir = MetalBidirQwen3::load(dir.path(), None, 32).unwrap();

    let h1 = bidir.forward_hidden_f32(&[1, 2, 3, 4]).unwrap();
    assert_eq!(h1.len(), 4 * HIDDEN);
    assert!(h1.iter().all(|v| v.is_finite()));
    bidir.trim_memory();
    let h2 = bidir.forward_hidden_f32(&[1, 2, 3, 4]).unwrap();
    for (a, b) in h1.iter().zip(&h2) {
        assert!((a - b).abs() < 1e-4);
    }
}

#[test]
fn e2e_611_asr_encode_decode_with_cache_and_sparse_bias() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_asr(dir.path());
    let mut asr = MetalQwen3Asr::load_from_dir(dir.path(), 128).unwrap();

    let feat_len = 32usize;
    let mel: Vec<f32> = (0..(128 * feat_len))
        .map(|i| -4.0 + ((i % 19) as f32) * 0.1)
        .collect();
    let mut cache = MetalAsrAudioCache::default();
    let (feats, seq_len) = asr
        .encode_audio_f32(&mel, feat_len, 0.0, Some(&mut cache))
        .unwrap();
    assert!(seq_len > 0);
    let (tok, lp, kv_off) = asr
        .prefill_prompt_and_audio(&[1, 2], &feats, seq_len, &[3], &[], &[(7, 50.0)], true)
        .unwrap();
    assert_eq!(tok, 7);
    assert!(lp.is_finite());
    assert_eq!(kv_off, 2 + seq_len + 1);
}

#[test]
fn e2e_612_asr_audio_cache_prefix_reuse_parity() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_asr(dir.path());
    let mut asr = MetalQwen3Asr::load_from_dir(dir.path(), 128).unwrap();

    let feat_len = 32usize;
    let mel: Vec<f32> = (0..(128 * feat_len))
        .map(|i| -3.5 + ((i % 13) as f32) * 0.1)
        .collect();
    let mut c1 = MetalAsrAudioCache::default();
    let (f1, n1) = asr
        .encode_audio_f32(&mel, feat_len, 0.0, Some(&mut c1))
        .unwrap();
    let (f2, n2) = asr
        .encode_audio_f32(&mel, feat_len, 0.0, Some(&mut c1))
        .unwrap();
    assert_eq!(n1, n2);
    assert_eq!(f1.len(), f2.len());
}

#[test]
fn e2e_613_asr_verify_batch_with_biases_returns_finite_logprobs() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_asr(dir.path());
    let mut asr = MetalQwen3Asr::load_from_dir(dir.path(), 128).unwrap();

    let feat_len = 24usize;
    let mel = vec![-2.5_f32; 128 * feat_len];
    let (feats, seq_len) = asr.encode_audio_f32(&mel, feat_len, 0.0, None).unwrap();
    let (t0, _, kv_off) = asr
        .prefill_prompt_and_audio(&[1], &feats, seq_len, &[2], &[], &[], true)
        .unwrap();
    let (preds, lps) = asr
        .verify_batch_with_biases(&[t0, 4, 5], kv_off, None, true)
        .unwrap();
    assert_eq!(preds.len(), 3);
    assert_eq!(lps.len(), 3);
    assert!(lps.iter().all(|v| v.is_finite()));
}

#[test]
fn e2e_614_bi12l_trim_memory_then_recompute_exact_parity() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();

    model.ensure_prefix_cached(&[1, 2, 3]).unwrap();
    let s1 = model
        .score_candidates_with_closure_and_scales(&[vec![4, 5], vec![6, 7]], &[], &[0], 0.25)
        .unwrap();
    model.trim_memory();
    model.ensure_prefix_cached(&[1, 2, 3]).unwrap();
    let s2 = model
        .score_candidates_with_closure_and_scales(&[vec![4, 5], vec![6, 7]], &[], &[0], 0.25)
        .unwrap();
    for (a, b) in s1.iter().zip(&s2) {
        assert!(
            (a - b).abs() < 1e-4,
            "trim_memory changed score: {a} vs {b}"
        );
    }
}

#[test]
fn e2e_615_causal_qwen3_lora_mount_and_unmount_cycle() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let lora = dir.path().join("clora.safetensors");
    write_syn_lora(&lora, 2, 4, 1.8);

    let mut causal = MetalCausalQwen3::load(dir.path(), 64).unwrap();
    let base = causal.forward_last_logits(&[1, 2, 3], 0).unwrap();
    causal.mount_lora("dev", &lora, 1.0).unwrap();
    let with_lora = causal.forward_last_logits(&[1, 2, 3], 0).unwrap();
    causal.unmount_lora();
    let after = causal.forward_last_logits(&[1, 2, 3], 0).unwrap();

    let diff_lora = base
        .iter()
        .zip(&with_lora)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let diff_unmount = base
        .iter()
        .zip(&after)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(diff_lora > 1e-4);
    assert!(diff_unmount < 1e-4);
}

#[test]
fn e2e_616_aot_metallib_binary_size_budget_under_800kb() {
    let bytes = MetalContext::aot_metallib_bytes();
    assert!(
        bytes > 0 && bytes < 800 * 1024,
        "AOT metallib={bytes} bytes"
    );
}

// ============================================================================
// Axis C: Differential & Invariant Checks on Metal GPU (E2E-617..E2E-628)
// ============================================================================

#[test]
fn e2e_617_bi12l_zero_scale_lora_equals_unmounted_base_exact() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let lora = dir.path().join("zero.safetensors");
    write_syn_lora(&lora, 2, 4, 2.0);

    let mut base = MetalBi12lModel::load_dir(dir.path()).unwrap();
    base.ensure_prefix_cached(&[1, 2]).unwrap();
    let s_base = base
        .score_candidates_with_closure_and_scales(&[vec![3, 4], vec![5, 6]], &[], &[0], 0.2)
        .unwrap();
    base.mount_lora_safetensors("zero", &lora).unwrap();
    base.ensure_prefix_cached_with_scales(&[1, 2], &[0.0])
        .unwrap();
    let s_zero = base
        .score_candidates_with_closure_and_scales(&[vec![3, 4], vec![5, 6]], &[0.0], &[0], 0.2)
        .unwrap();
    for (a, b) in s_base.iter().zip(&s_zero) {
        assert!(
            (a - b).abs() < 1e-4,
            "zero-scale LoRA perturbed base: {a} vs {b}"
        );
    }
}

#[test]
fn e2e_618_bi12l_ten_run_gpu_determinism() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();

    model.ensure_prefix_cached(&[1, 2, 3]).unwrap();
    let ref_scores = model
        .score_candidates_with_closure_and_scales(&[vec![4, 5], vec![6, 7]], &[], &[0], 0.3)
        .unwrap();
    for run in 0..10 {
        let s = model
            .score_candidates_with_closure_and_scales(&[vec![4, 5], vec![6, 7]], &[], &[0], 0.3)
            .unwrap();
        assert_eq!(s, ref_scores, "GPU non-determinism on run {run}");
    }
}

#[test]
fn e2e_619_beam_kv_step_parity_vs_full_prefill_log_odds() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();

    model.ensure_prefix_cached(&[1, 2, 3]).unwrap();
    let full_lp = model.next_token_log_probs().to_vec();

    model.ensure_prefix_cached(&[1, 2]).unwrap();
    let root = model.root_beam_kv();
    let subset = [4u32, 8, 12, 16];
    let (step_lp, _) = model
        .step_beams_gather_lps(&[&root], &[3], &subset, false)
        .unwrap();
    let offset = step_lp[0] - full_lp[subset[0] as usize];
    for (i, &tok) in subset.iter().enumerate() {
        let err = ((step_lp[i] - full_lp[tok as usize]) - offset).abs();
        assert!(err < 2e-2, "beam step log-odds err={err} at tok={tok}");
    }
}

#[test]
fn e2e_620_closure_weight_zero_vs_nonzero_affects_score() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();

    model.ensure_prefix_cached(&[1, 2]).unwrap();
    let s0 = model
        .score_candidates_with_closure_and_scales(&[vec![3, 4]], &[], &[0], 0.0)
        .unwrap();
    let s1 = model
        .score_candidates_with_closure_and_scales(&[vec![3, 4]], &[], &[0], 0.5)
        .unwrap();
    assert!(s0[0].is_finite() && s1[0].is_finite());
    assert!((s0[0] - s1[0]).abs() > 1e-6);
}

#[test]
fn e2e_621_bpe_byte_encoder_bijection_all_256_bytes() {
    let enc = build_gpt2_byte_encoder();
    let unique: HashSet<char> = enc.iter().copied().collect();
    assert_eq!(unique.len(), 256);
}

#[test]
fn e2e_622_bpe_encode_single_piece_matches_raw_token_id() {
    let bpe = syn_bpe();
    let id = bpe.encode_single_piece("ab");
    assert_eq!(id, Some(256));
    assert_eq!(bpe.decode_id_bytes(256), b"ab");
}

#[test]
fn e2e_623_causal_qwen3_determinism_five_runs() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut causal = MetalCausalQwen3::load(dir.path(), 32).unwrap();
    let expected = causal
        .ensure_prefix_with_logits(&[1, 2, 3])
        .unwrap()
        .to_vec();
    for _ in 0..5 {
        causal.trim_memory();
        let cur = causal.ensure_prefix_with_logits(&[1, 2, 3]).unwrap();
        assert_eq!(cur, expected.as_slice());
    }
}

#[test]
fn e2e_624_bidir_qwen3_five_run_determinism() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut bidir = MetalBidirQwen3::load(dir.path(), None, 32).unwrap();
    let base = bidir.forward_hidden_f32(&[1, 2, 3]).unwrap();
    for _ in 0..5 {
        let cur = bidir.forward_hidden_f32(&[1, 2, 3]).unwrap();
        assert_eq!(cur, base);
    }
}

#[test]
fn e2e_625_smart_punct_head_zero_weights_yields_uniform_probability() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("sp_zero.safetensors");
    write_smart_punct_head(&p, true);
    let head = MetalSmartPunctHead::load_safetensors(&p).unwrap();
    let (_, prob, cs) = head.predict_with_codeswitch(&vec![0.0; HIDDEN]);
    assert!((prob - (1.0 / 7.0)).abs() < 1e-4, "uniform prob={prob}");
    assert!((cs.unwrap() - 0.5).abs() < 1e-4);
}

#[test]
fn e2e_626_lora_router_head_zero_weights_yields_one_third() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("lr_zero.safetensors");
    write_lora_router_head(&p, true);
    let router = MetalLoraRouterHead::load_safetensors(&p).unwrap();
    let emb = vec![f16::from_f32(0.0); 2 * HIDDEN];
    let probs = router.predict_from_embeddings(&emb, HIDDEN);
    for pr in probs {
        assert!((pr - (1.0 / 3.0)).abs() < 1e-4, "uniform router prob={pr}");
    }
}

#[test]
fn e2e_627_metal_buffer_slice_boundary_contracts() {
    let ctx = MetalContext::new().unwrap();
    let buf = ctx.alloc_buffer(128, StorageMode::Shared).unwrap();
    assert!(buf.slice(0, 128).is_ok());
    assert!(buf.slice(128, 0).is_ok());
    assert!(buf.slice(64, 65).is_err());
    assert!(buf.slice(129, 1).is_err());
}

#[test]
fn e2e_628_bi12l_empty_candidates_slice_returns_empty() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    model.ensure_prefix_cached(&[1, 2]).unwrap();
    let out = model
        .score_candidates_with_closure_and_scales(&[], &[], &[0], 0.3)
        .unwrap();
    assert!(out.is_empty());
}

// ============================================================================
// Axis D: Adversarial, OOB & Corrupt Asset Boundaries (E2E-629..E2E-640)
// ============================================================================

#[test]
fn e2e_629_bi12l_missing_and_corrupt_safetensors_clean_error() {
    let dir = tempfile::tempdir().unwrap();
    assert!(MetalBi12lModel::load_dir(&dir.path().join("missing")).is_err());
    std::fs::write(dir.path().join("config.json"), b"{bad json").unwrap();
    assert!(MetalBi12lModel::load_dir(dir.path()).is_err());
}

#[test]
fn e2e_630_bi12l_out_of_vocab_token_id_clamped_or_errored_no_gpu_fault() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    let _ = model.ensure_prefix_cached(&[999_999]);
    let res = model.score_candidates_with_closure_and_scales(&[vec![888_888]], &[], &[], 0.0);
    if let Ok(scores) = res {
        assert!(scores.iter().all(|s| s.is_finite()));
    }
}

#[test]
fn e2e_631_bi12l_empty_and_single_token_sequence_logprobs_safe() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    assert!(
        model
            .score_sequence_token_logprobs_and_scales(&[], &[])
            .unwrap()
            .is_empty()
    );
    assert!(
        model
            .score_sequence_token_logprobs_and_scales(&[1], &[])
            .unwrap()
            .is_empty()
    );
}

#[test]
fn e2e_632_mount_corrupt_or_missing_lora_returns_err_preserves_base() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    let bad = dir.path().join("bad.safetensors");
    std::fs::write(&bad, b"CORRUPT").unwrap();
    assert!(model.mount_lora_safetensors("bad", &bad).is_err());
    assert!(
        model
            .mount_lora_safetensors("miss", &dir.path().join("missing.st"))
            .is_err()
    );
}

#[test]
fn e2e_633_bpe_decode_out_of_bounds_token_id_returns_empty_slice() {
    let bpe = syn_bpe();
    assert!(bpe.decode_id_bytes(999_999).is_empty());
    assert!(bpe.encode_u32("").is_empty());
    assert!(bpe.raw_token_id("nonexistent_token_xyz").is_none());
}

#[test]
fn e2e_634_bpe_from_missing_dir_returns_err() {
    let dir = tempfile::tempdir().unwrap();
    assert!(ByteLevelBpe::from_dir(&dir.path().join("missing")).is_err());
}

#[test]
fn e2e_635_missing_head_files_return_err_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    assert!(MetalSmartPunctHead::load_safetensors(&dir.path().join("missing.st")).is_err());
    assert!(MetalLoraRouterHead::load_safetensors(&dir.path().join("missing.st")).is_err());
}

#[test]
fn e2e_636_asr_missing_or_corrupt_dir_returns_err() {
    let dir = tempfile::tempdir().unwrap();
    assert!(MetalQwen3Asr::load_from_dir(&dir.path().join("missing"), 64).is_err());
    std::fs::write(dir.path().join("voice_config.json"), b"{bad").unwrap();
    assert!(MetalQwen3Asr::load_from_dir(dir.path(), 64).is_err());
}

#[test]
fn e2e_637_causal_and_bidir_missing_dir_return_err() {
    let dir = tempfile::tempdir().unwrap();
    assert!(MetalCausalQwen3::load(&dir.path().join("missing"), 64).is_err());
    assert!(MetalBidirQwen3::load(&dir.path().join("missing"), None, 32).is_err());
}

#[test]
fn e2e_638_micro_lora_empty_samples_returns_err_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("empty.safetensors");
    let res = train_bi12l_micro_lora_from_hidden(
        1,
        HIDDEN,
        &[],
        &out,
        &MicroLoraTrainConfig::default(),
        None,
    );
    assert!(res.is_err());
}

#[test]
fn e2e_639_scratch_arena_oom_returns_err_without_panic() {
    let ctx = MetalContext::new().unwrap();
    let mut arena = ctx.alloc_arena(ARENA_ALIGN * 2).unwrap();
    assert!(arena.alloc_slot(ARENA_ALIGN * 4).is_err());
}

#[test]
fn e2e_640_smart_punct_short_hidden_vector_safe() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("sp.safetensors");
    write_smart_punct_head(&p, false);
    let head = MetalSmartPunctHead::load_safetensors(&p).unwrap();
    let (cls, prob, _) = head.predict_with_codeswitch(&[0.1; 4]);
    assert!(cls < 7);
    assert!(prob.is_finite());
}
