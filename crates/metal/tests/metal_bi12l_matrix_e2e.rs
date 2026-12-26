//! Batch 3B D08 orthogonal E2E matrix suite: real Apple Silicon Metal GPU verification across
//! Q4/Q8/G64/G128 quantization, F16/BF16/F32 weight conversion, 7-projection Multi-LoRA,
//! 1L/2L EAGLE draft heads, `SmartPunct` & `LoraRouter` heads, BPE, Causal/Bidir/ASR wrappers,
//! end-to-end GPU Micro-LoRA trainer, CPU FP32 differential oracles, fault injection, and
//! multi-thread Metal GPU concurrency (`clade:VP-55`, `E2E-1473`..`E2E-1536`, 64 tests).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::needless_pass_by_value,
    clippy::float_cmp,
    clippy::assert_is_empty
)]

use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
    sync::{Arc, atomic::AtomicBool},
    thread,
};

use chime_metal::{
    ARENA_ALIGN, ByteLevelBpe, HiddenSupervisionSample, MetalAsrAudioCache, MetalBi12lModel,
    MetalBidirQwen3, MetalCausalQwen3, MetalContext, MetalLoraRouterHead, MetalQwen3Asr,
    MetalSmartPunctHead, MicroLoraTrainConfig, StorageMode, bpe::pretokenize_qwen3,
    build_gpt2_byte_encoder, load_optional_tensors_f32, load_qwen3_weights, load_tensor_f32,
    lora::load_lora_adapter, train_bi12l_micro_lora_from_hidden, train_bi12l_micro_lora_on_metal,
};
use half::{bf16, f16};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};

const VOCAB: usize = 64;
const HIDDEN: usize = 128;
const INTER: usize = 256;
const HEADS: usize = 2;
const KV_HEADS: usize = 1;
const HEAD_DIM: usize = 64;
const GROUP: usize = 64;

#[derive(Clone)]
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

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
        .collect()
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|&v| v.to_le_bytes()).collect()
}

fn u32_bytes(vals: &[u32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn push_float(
    map: &mut BTreeMap<String, SynTensor>,
    name: impl Into<String>,
    dtype: Dtype,
    shape: Vec<usize>,
    vals: &[f32],
) {
    let data = match dtype {
        Dtype::F16 => f16_bytes(vals),
        Dtype::BF16 => bf16_bytes(vals),
        Dtype::F32 => f32_bytes(vals),
        _ => panic!("expected float dtype"),
    };
    map.insert(name.into(), SynTensor { dtype, shape, data });
}

fn push_f16(
    map: &mut BTreeMap<String, SynTensor>,
    name: impl Into<String>,
    shape: Vec<usize>,
    vals: Vec<f32>,
) {
    push_float(map, name, Dtype::F16, shape, &vals);
}

fn gen_quant_u32(out_dim: usize, in_dim: usize, bits: usize, seed: u32) -> Vec<u32> {
    let words_per_row = (in_dim * bits) / 32;
    let mut w = Vec::with_capacity(out_dim * words_per_row);
    let mut s = seed.wrapping_add(0x9E37_79B9);
    for _ in 0..(out_dim * words_per_row) {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        w.push(s);
    }
    w
}

#[allow(clippy::too_many_arguments)]
fn push_quant_linear_ext(
    map: &mut BTreeMap<String, SynTensor>,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    bits: usize,
    group_size: usize,
    float_dtype: Dtype,
    seed: u32,
) {
    let words_per_row = (in_dim * bits) / 32;
    let groups_per_row = in_dim / group_size;
    let w = gen_quant_u32(out_dim, in_dim, bits, seed);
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
    push_float(
        map,
        format!("{prefix}.scales"),
        float_dtype,
        vec![out_dim, groups_per_row],
        &vec![scale; out_dim * groups_per_row],
    );
    push_float(
        map,
        format!("{prefix}.biases"),
        float_dtype,
        vec![out_dim, groups_per_row],
        &vec![bias; out_dim * groups_per_row],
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
    push_quant_linear_ext(map, prefix, out_dim, in_dim, bits, GROUP, Dtype::F16, seed);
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

#[derive(Clone, Copy)]
struct SynQwen3Opts {
    layers: usize,
    linear_bits: usize,
    embed_bits: usize,
    group_size: usize,
    float_dtype: Dtype,
    with_qk_norm: bool,
    untied_lm_head: bool,
}

impl Default for SynQwen3Opts {
    fn default() -> Self {
        Self {
            layers: 1,
            linear_bits: 4,
            embed_bits: 8,
            group_size: GROUP,
            float_dtype: Dtype::F16,
            with_qk_norm: true,
            untied_lm_head: false,
        }
    }
}

fn build_syn_qwen3_tensors(opts: SynQwen3Opts) -> (serde_json::Value, BTreeMap<String, SynTensor>) {
    let cfg = serde_json::json!({
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "num_hidden_layers": opts.layers,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "intermediate_size": INTER,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "snlm_log_z": 4.158_883,
        "tie_word_embeddings": !opts.untied_lm_head,
        "quantization": {
            "group_size": opts.group_size,
            "bits": opts.linear_bits,
            "embed_bits": opts.embed_bits
        }
    });

    let mut t = BTreeMap::new();
    push_quant_linear_ext(
        &mut t,
        "model.embed_tokens",
        VOCAB,
        HIDDEN,
        opts.embed_bits,
        opts.group_size,
        opts.float_dtype,
        17,
    );
    if opts.untied_lm_head {
        push_quant_linear_ext(
            &mut t,
            "lm_head",
            VOCAB,
            HIDDEN,
            opts.embed_bits,
            opts.group_size,
            opts.float_dtype,
            29,
        );
    }
    for l in 0..opts.layers {
        let p = format!("model.layers.{l}");
        let s = (l as u32 + 1) * 100;
        push_float(
            &mut t,
            format!("{p}.input_layernorm.weight"),
            opts.float_dtype,
            vec![HIDDEN],
            &vec![1.0; HIDDEN],
        );
        push_quant_linear_ext(
            &mut t,
            &format!("{p}.self_attn.q_proj"),
            HEADS * HEAD_DIM,
            HIDDEN,
            opts.linear_bits,
            opts.group_size,
            opts.float_dtype,
            s + 1,
        );
        push_quant_linear_ext(
            &mut t,
            &format!("{p}.self_attn.k_proj"),
            KV_HEADS * HEAD_DIM,
            HIDDEN,
            opts.linear_bits,
            opts.group_size,
            opts.float_dtype,
            s + 2,
        );
        push_quant_linear_ext(
            &mut t,
            &format!("{p}.self_attn.v_proj"),
            KV_HEADS * HEAD_DIM,
            HIDDEN,
            opts.linear_bits,
            opts.group_size,
            opts.float_dtype,
            s + 3,
        );
        if opts.with_qk_norm {
            push_float(
                &mut t,
                format!("{p}.self_attn.q_norm.weight"),
                opts.float_dtype,
                vec![HEAD_DIM],
                &vec![1.0; HEAD_DIM],
            );
            push_float(
                &mut t,
                format!("{p}.self_attn.k_norm.weight"),
                opts.float_dtype,
                vec![HEAD_DIM],
                &vec![1.0; HEAD_DIM],
            );
        }
        push_quant_linear_ext(
            &mut t,
            &format!("{p}.self_attn.o_proj"),
            HIDDEN,
            HEADS * HEAD_DIM,
            opts.linear_bits,
            opts.group_size,
            opts.float_dtype,
            s + 4,
        );
        push_float(
            &mut t,
            format!("{p}.post_attention_layernorm.weight"),
            opts.float_dtype,
            vec![HIDDEN],
            &vec![1.0; HIDDEN],
        );
        push_quant_linear_ext(
            &mut t,
            &format!("{p}.mlp.gate_proj"),
            INTER,
            HIDDEN,
            opts.linear_bits,
            opts.group_size,
            opts.float_dtype,
            s + 5,
        );
        push_quant_linear_ext(
            &mut t,
            &format!("{p}.mlp.up_proj"),
            INTER,
            HIDDEN,
            opts.linear_bits,
            opts.group_size,
            opts.float_dtype,
            s + 6,
        );
        push_quant_linear_ext(
            &mut t,
            &format!("{p}.mlp.down_proj"),
            HIDDEN,
            INTER,
            opts.linear_bits,
            opts.group_size,
            opts.float_dtype,
            s + 7,
        );
    }
    push_float(
        &mut t,
        "model.norm.weight",
        opts.float_dtype,
        vec![HIDDEN],
        &vec![1.0; HIDDEN],
    );
    (cfg, t)
}

fn write_syn_qwen3_ext(dir: &Path, opts: SynQwen3Opts) {
    let (cfg, tensors) = build_syn_qwen3_tensors(opts);
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    save_st(&dir.join("model.safetensors"), &tensors);
}

fn write_syn_qwen3(dir: &Path, layers: usize) {
    write_syn_qwen3_ext(
        dir,
        SynQwen3Opts {
            layers,
            ..SynQwen3Opts::default()
        },
    );
}

fn write_lora_targets(path: &Path, layers: usize, rank: usize, amp: f32, targets: &[&str]) {
    let mut t = BTreeMap::new();
    for l in 0..layers {
        for &target in targets {
            let (in_dim, out_dim) = match target {
                "self_attn.q_proj" => (HIDDEN, HEADS * HEAD_DIM),
                "self_attn.k_proj" | "self_attn.v_proj" => (HIDDEN, KV_HEADS * HEAD_DIM),
                "self_attn.o_proj" => (HEADS * HEAD_DIM, HIDDEN),
                "mlp.gate_proj" | "mlp.up_proj" => (HIDDEN, INTER),
                "mlp.down_proj" => (INTER, HIDDEN),
                _ => panic!("unknown lora target {target}"),
            };
            let a: Vec<f32> = (0..(rank * in_dim))
                .map(|i| ((i % 7) as f32 - 3.0) * 0.05)
                .collect();
            let b: Vec<f32> = (0..(out_dim * rank))
                .map(|i| ((i % 5) as f32 - 2.0) * 0.08 * amp)
                .collect();
            push_f16(
                &mut t,
                format!("model.layers.{l}.{target}.lora_A"),
                vec![rank, in_dim],
                a,
            );
            push_f16(
                &mut t,
                format!("model.layers.{l}.{target}.lora_B"),
                vec![out_dim, rank],
                b,
            );
        }
    }
    save_st(path, &t);
}

fn write_syn_eagle_layers(dir: &Path, num_layers: usize) {
    let ecfg = serde_json::json!({
        "num_layers": num_layers,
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
    let mut write_layer = |prefix: &str, seed: u32| {
        push_f16(
            &mut t,
            format!("{prefix}.input_norm.weight"),
            vec![HIDDEN],
            vec![1.0; HIDDEN],
        );
        push_quant_linear(
            &mut t,
            &format!("{prefix}.q_proj"),
            HEADS * HEAD_DIM,
            HIDDEN,
            4,
            seed + 1,
        );
        push_quant_linear(
            &mut t,
            &format!("{prefix}.k_proj"),
            KV_HEADS * HEAD_DIM,
            HIDDEN,
            4,
            seed + 2,
        );
        push_quant_linear(
            &mut t,
            &format!("{prefix}.v_proj"),
            KV_HEADS * HEAD_DIM,
            HIDDEN,
            4,
            seed + 3,
        );
        push_f16(
            &mut t,
            format!("{prefix}.q_norm.weight"),
            vec![HEAD_DIM],
            vec![1.0; HEAD_DIM],
        );
        push_f16(
            &mut t,
            format!("{prefix}.k_norm.weight"),
            vec![HEAD_DIM],
            vec![1.0; HEAD_DIM],
        );
        push_quant_linear(
            &mut t,
            &format!("{prefix}.o_proj"),
            HIDDEN,
            HEADS * HEAD_DIM,
            4,
            seed + 4,
        );
        push_f16(
            &mut t,
            format!("{prefix}.post_norm.weight"),
            vec![HIDDEN],
            vec![1.0; HIDDEN],
        );
        push_quant_linear(
            &mut t,
            &format!("{prefix}.gate_proj"),
            INTER,
            HIDDEN,
            4,
            seed + 5,
        );
        push_quant_linear(
            &mut t,
            &format!("{prefix}.up_proj"),
            INTER,
            HIDDEN,
            4,
            seed + 6,
        );
        push_quant_linear(
            &mut t,
            &format!("{prefix}.down_proj"),
            HIDDEN,
            INTER,
            4,
            seed + 7,
        );
    };
    write_layer("eagle", 700);
    for extra in 0..num_layers.saturating_sub(1) {
        write_layer(
            &format!("eagle.extra_layers.{extra}"),
            750 + extra as u32 * 20,
        );
    }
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

type SmartPunctWeights = (
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Option<(Vec<f32>, Vec<f32>)>,
);

fn write_smart_punct(path: &Path, dtype: Dtype, with_cs: bool) -> SmartPunctWeights {
    let fc1_w: Vec<f32> = (0..(16 * HIDDEN))
        .map(|i| (((i * 17) % 11) as f32 - 5.0) * 0.03)
        .collect();
    let fc1_b: Vec<f32> = (0..16).map(|i| (i as f32 - 7.5) * 0.02).collect();
    let fc2_w: Vec<f32> = (0..(7 * 16))
        .map(|i| (((i * 13) % 9) as f32 - 4.0) * 0.05)
        .collect();
    let fc2_b: Vec<f32> = (0..7).map(|i| (i as f32 - 3.0) * 0.04).collect();
    let mut t = BTreeMap::new();
    push_float(
        &mut t,
        "punct_head.fc1.weight",
        dtype,
        vec![16, HIDDEN],
        &fc1_w,
    );
    push_float(&mut t, "punct_head.fc1.bias", dtype, vec![16], &fc1_b);
    push_float(&mut t, "punct_head.fc2.weight", dtype, vec![7, 16], &fc2_w);
    push_float(&mut t, "punct_head.fc2.bias", dtype, vec![7], &fc2_b);
    let cs = if with_cs {
        let cw: Vec<f32> = (0..(2 * 16))
            .map(|i| (((i * 7) % 5) as f32 - 2.0) * 0.06)
            .collect();
        let cb = vec![-0.1_f32, 0.25_f32];
        push_float(&mut t, "codeswitch_head.weight", dtype, vec![2, 16], &cw);
        push_float(&mut t, "codeswitch_head.bias", dtype, vec![2], &cb);
        Some((cw, cb))
    } else {
        None
    };
    save_st(path, &t);
    (fc1_w, fc1_b, fc2_w, fc2_b, cs)
}

fn write_lora_router(path: &Path, dtype: Dtype) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let fc1_w: Vec<f32> = (0..(16 * HIDDEN * 2))
        .map(|i| (((i * 19) % 13) as f32 - 6.0) * 0.02)
        .collect();
    let fc1_b: Vec<f32> = (0..16).map(|i| (i as f32 - 8.0) * 0.01).collect();
    let fc2_w: Vec<f32> = (0..(3 * 16))
        .map(|i| (((i * 11) % 7) as f32 - 3.0) * 0.08)
        .collect();
    let fc2_b = vec![0.1_f32, -0.05, 0.02];
    let mut t = BTreeMap::new();
    push_float(
        &mut t,
        "lora_router.fc1.weight",
        dtype,
        vec![16, HIDDEN * 2],
        &fc1_w,
    );
    push_float(&mut t, "lora_router.fc1.bias", dtype, vec![16], &fc1_b);
    push_float(&mut t, "lora_router.fc2.weight", dtype, vec![3, 16], &fc2_w);
    push_float(&mut t, "lora_router.fc2.bias", dtype, vec![3], &fc2_b);
    save_st(path, &t);
    (fc1_w, fc1_b, fc2_w, fc2_b)
}

fn cpu_dequant_row(
    w_u32: &[u32],
    row: usize,
    in_dim: usize,
    bits: usize,
    group_size: usize,
    scale: f32,
    bias: f32,
) -> Vec<f32> {
    let words_per_row = (in_dim * bits) / 32;
    let elems_per_word = 32 / bits;
    let mask = (1u32 << bits) - 1;
    let scale_f16 = f16::from_f32(scale).to_f32();
    let bias_f16 = f16::from_f32(bias).to_f32();
    let mut out = vec![0.0_f32; in_dim];
    let _ = group_size;
    for col in 0..in_dim {
        let word = w_u32[row * words_per_row + col / elems_per_word];
        let shift = (col % elems_per_word) * bits;
        let q = ((word >> shift) & mask) as f32;
        out[col] = q * scale_f16 + bias_f16;
    }
    out
}

fn syn_samples(count: usize) -> Vec<HiddenSupervisionSample> {
    (0..count)
        .map(|i| {
            let mut h = vec![0.0_f32; HIDDEN];
            h[i % HIDDEN] = 1.0;
            h[(i * 7 + 3) % HIDDEN] = 0.6;
            let mut pos = vec![0.0_f32; HIDDEN];
            pos[(i + 1) % HIDDEN] = 1.25;
            let mut neg1 = vec![0.0_f32; HIDDEN];
            neg1[(i + 2) % HIDDEN] = 1.25;
            let mut neg2 = vec![0.0_f32; HIDDEN];
            neg2[(i + 3) % HIDDEN] = 1.25;
            HiddenSupervisionSample {
                hidden: h,
                pos_embed: pos,
                neg_embeds: vec![neg1, neg2],
            }
        })
        .collect()
}

// ============================================================================
// Axis E: Combinatorial / Pairwise Feature-Flag & Mode Interaction Matrix
// (`E2E-1473`..`E2E-1488`, 16 tests)
// ============================================================================

#[test]
fn e2e_1473_quantization_matrix_q4_q8_linear_and_embed_bits() {
    for linear_bits in [4usize, 8] {
        for embed_bits in [4usize, 8] {
            let dir = tempfile::tempdir().unwrap();
            write_syn_qwen3_ext(
                dir.path(),
                SynQwen3Opts {
                    layers: 1,
                    linear_bits,
                    embed_bits,
                    ..SynQwen3Opts::default()
                },
            );
            let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
            let emb = model.embed_tokens_f16(&[0, 5, 19]).unwrap();
            assert_eq!(emb.len(), 3 * HIDDEN);
            assert!(emb.iter().all(|v| v.to_f32().is_finite()));

            model.ensure_prefix_cached(&[1, 2]).unwrap();
            assert_eq!(model.next_token_log_probs().len(), VOCAB);
            assert!(model.next_token_log_probs().iter().all(|v| v.is_finite()));
            if embed_bits == 8 {
                let s = model
                    .score_candidates_with_closure(&[vec![3, 4], vec![5, 6]], &[0], 0.25)
                    .unwrap();
                assert_eq!(s.len(), 2);
                assert!(s.iter().all(|v| v.is_finite()));
            }
        }
    }
}

#[test]
fn e2e_1474_quantization_group_size_64_vs_128_and_untied_lm_head() {
    let ctx = MetalContext::new().unwrap();
    for (group_size, untied) in [(64usize, true), (128, false), (128, true)] {
        let dir = tempfile::tempdir().unwrap();
        write_syn_qwen3_ext(
            dir.path(),
            SynQwen3Opts {
                layers: 1,
                linear_bits: 4,
                embed_bits: 8,
                group_size,
                untied_lm_head: untied,
                ..SynQwen3Opts::default()
            },
        );
        let weights = load_qwen3_weights(&ctx, dir.path(), None).unwrap();
        assert_eq!(weights.lm_head.is_some(), untied);
        assert_eq!(weights.embed_tokens.group_size as usize, group_size);
        assert_eq!(weights.lm_head_weights().out_dim as usize, VOCAB);

        let mut causal = MetalCausalQwen3::load(dir.path(), 32).unwrap();
        let logits = causal.forward_last_logits(&[1, 2, 3], 0).unwrap();
        assert_eq!(logits.len(), VOCAB);
        assert!(logits.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn e2e_1475_loader_f16_bf16_f32_norm_and_scale_conversion_matrix() {
    let mut scores_by_dtype = Vec::new();
    for dtype in [Dtype::F16, Dtype::BF16, Dtype::F32] {
        let dir = tempfile::tempdir().unwrap();
        write_syn_qwen3_ext(
            dir.path(),
            SynQwen3Opts {
                layers: 1,
                float_dtype: dtype,
                ..SynQwen3Opts::default()
            },
        );
        let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
        model.ensure_prefix_cached(&[1, 2]).unwrap();
        let s = model
            .score_candidates_with_closure(&[vec![3, 4], vec![5, 6]], &[0], 0.2)
            .unwrap();
        assert!(s.iter().all(|v| v.is_finite()));
        scores_by_dtype.push(s);
    }
    // F16 vs F32 should be nearly identical; BF16 closely matches within quantization rounding.
    for i in 0..2 {
        assert!((scores_by_dtype[0][i] - scores_by_dtype[2][i]).abs() < 1e-3);
        assert!((scores_by_dtype[0][i] - scores_by_dtype[1][i]).abs() < 5e-2);
    }
}

#[test]
fn e2e_1476_multi_lora_all_seven_projections_q_k_v_o_gate_up_down() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut base_model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    base_model.ensure_prefix_cached(&[1, 2]).unwrap();
    let base_scores = base_model
        .score_candidates_with_closure_and_scales(&[vec![3, 4]], &[], &[], 0.0)
        .unwrap();

    let all_targets = [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    ];
    for target in all_targets {
        let lp = dir
            .path()
            .join(format!("{}.safetensors", target.replace('.', "_")));
        write_lora_targets(&lp, 1, 4, 3.0, &[target]);
        let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
        m.mount_lora_safetensors("one", &lp).unwrap();

        m.ensure_prefix_cached_with_scales(&[1, 2], &[0.0]).unwrap();
        let zero_s = m
            .score_candidates_with_closure_and_scales(&[vec![3, 4]], &[0.0], &[], 0.0)
            .unwrap();
        assert!(
            (zero_s[0] - base_scores[0]).abs() < 1e-4,
            "zero-scale {target} perturbed base"
        );

        m.ensure_prefix_cached_with_scales(&[1, 2], &[1.0]).unwrap();
        let act_s = m
            .score_candidates_with_closure_and_scales(&[vec![3, 4]], &[1.0], &[], 0.0)
            .unwrap();
        assert!(act_s[0].is_finite());
        assert!(
            (act_s[0] - base_scores[0]).abs() > 1e-5,
            "active {target} LoRA had zero effect"
        );
    }

    // Also test all 7 projections mounted simultaneously in a single adapter!
    let all_lp = dir.path().join("all7.safetensors");
    write_lora_targets(&all_lp, 1, 4, 2.0, &all_targets);
    let mut m = MetalBi12lModel::load_dir(dir.path()).unwrap();
    m.mount_lora_safetensors("all7", &all_lp).unwrap();
    m.ensure_prefix_cached_with_scales(&[1, 2], &[1.0]).unwrap();
    let s = m
        .score_candidates_with_closure_and_scales(&[vec![3, 4]], &[1.0], &[0], 0.3)
        .unwrap();
    assert!(s[0].is_finite() && (s[0] - base_scores[0]).abs() > 1e-4);
}

#[test]
fn e2e_1477_multi_lora_weighted_three_adapter_blend_and_negative_scale() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let l1 = dir.path().join("r2.safetensors");
    let l2 = dir.path().join("r4.safetensors");
    let l3 = dir.path().join("r8.safetensors");
    write_lora_targets(&l1, 2, 2, 2.5, &["self_attn.o_proj"]);
    write_lora_targets(&l2, 2, 4, 2.0, &["mlp.down_proj"]);
    write_lora_targets(&l3, 2, 8, -2.0, &["self_attn.q_proj", "mlp.up_proj"]);

    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    model.mount_lora_safetensors("a", &l1).unwrap();
    model.mount_lora_safetensors("b", &l2).unwrap();
    model.mount_lora_safetensors("c", &l3).unwrap();
    assert_eq!(model.lora_count(), 3);

    let mut seen = Vec::new();
    for scales in [
        [0.0_f32, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.5, 0.5],
        [-0.5, 0.25, 0.75],
    ] {
        model
            .ensure_prefix_cached_with_scales(&[1, 2], &scales)
            .unwrap();
        let sc = model
            .score_candidates_with_closure_and_scales(&[vec![3, 4]], &scales, &[], 0.0)
            .unwrap();
        assert!(sc[0].is_finite());
        seen.push(sc[0]);
    }
    for i in 0..seen.len() {
        for j in (i + 1)..seen.len() {
            assert!(
                (seen[i] - seen[j]).abs() > 1e-5,
                "distinct LoRA blends collided: {seen:?}"
            );
        }
    }
}

#[test]
fn e2e_1478_eagle_head_1l_vs_2l_extra_layer_gpu_draft_matrix() {
    for num_layers in [1usize, 2] {
        let dir = tempfile::tempdir().unwrap();
        write_syn_qwen3(dir.path(), 1);
        write_syn_eagle_layers(dir.path(), num_layers);

        let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
        let eagle = model.load_eagle_head(dir.path()).unwrap();
        assert_eq!(eagle.num_layers(), num_layers);

        let h_seq = model.forward_hidden_sequence(&[1, 2, 3]).unwrap();
        let d0 = model
            .step_eagle_draft(&eagle, &h_seq, &[2, 3, 4], 0)
            .unwrap();
        let (t1, p1) = model.lm_head_top1_from_hidden(&d0).unwrap();
        assert!((t1 as usize) < VOCAB && p1.is_finite() && p1 > 0.0);

        let d1 = model.step_eagle_draft(&eagle, &d0, &[t1], 3).unwrap();
        let (t2, p2) = model.lm_head_top1_from_hidden(&d1).unwrap();
        assert!((t2 as usize) < VOCAB && p2.is_finite() && p2 > 0.0);
    }
}

#[test]
fn e2e_1479_smart_punct_head_with_and_without_codeswitch_f16_and_f32() {
    let dir = tempfile::tempdir().unwrap();
    let h: Vec<f32> = (0..HIDDEN).map(|i| ((i % 9) as f32 - 4.0) * 0.1).collect();

    for (dtype, with_cs) in [
        (Dtype::F16, true),
        (Dtype::F16, false),
        (Dtype::F32, true),
        (Dtype::F32, false),
    ] {
        let path = dir
            .path()
            .join(format!("sp_{dtype:?}_{with_cs}.safetensors"));
        let _ = write_smart_punct(&path, dtype, with_cs);
        let head = MetalSmartPunctHead::load_safetensors(&path).unwrap();
        let (c1, p1) = head.predict(&h);
        let (c2, p2, cs) = head.predict_with_codeswitch(&h);
        assert_eq!(c1, c2);
        assert_eq!(p1, p2);
        assert!(c1 < 7 && (0.0..=1.0).contains(&p1));
        assert_eq!(cs.is_some(), with_cs);
        if let Some(cs_p) = cs {
            assert!((0.0..=1.0).contains(&cs_p));
        }
    }
}

#[test]
fn e2e_1480_lora_router_head_f16_vs_f32_and_varying_sequence_lengths() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();

    let p16 = dir.path().join("r16.safetensors");
    let p32 = dir.path().join("r32.safetensors");
    let _ = write_lora_router(&p16, Dtype::F16);
    let _ = write_lora_router(&p32, Dtype::F32);
    let r16 = MetalLoraRouterHead::load_safetensors(&p16).unwrap();
    let r32 = MetalLoraRouterHead::load_safetensors(&p32).unwrap();

    for len in [1usize, 2, 8, 32] {
        let toks: Vec<u32> = (0..len).map(|i| (i % VOCAB) as u32).collect();
        let emb = model.embed_tokens_f16(&toks).unwrap();
        let probs16 = r16.predict_from_embeddings(&emb, HIDDEN);
        let probs32 = r32.predict_from_embeddings(&emb, HIDDEN);
        let s16: f32 = probs16.iter().sum();
        let s32: f32 = probs32.iter().sum();
        assert!((s16 - 1.0).abs() < 1e-4);
        assert!((s32 - 1.0).abs() < 1e-4);
        for k in 0..3 {
            assert!((probs16[k] - probs32[k]).abs() < 5e-3);
        }
    }
}

#[test]
fn e2e_1481_bpe_cjk_ascii_contractions_special_tokens_and_byte_fallback() {
    let enc = build_gpt2_byte_encoder();
    let mut vocab = HashMap::new();
    for (b, &ch) in enc.iter().enumerate() {
        vocab.insert(ch.to_string(), b as u32);
    }
    // Special tokens
    vocab.insert("<|im_start|>".to_string(), 500);
    vocab.insert("<|im_end|>".to_string(), 501);
    // CJK merge for "你" UTF-8 bytes [0xE4, 0xBD, 0xA0]: merge first two bytes into a PRUNED
    // intermediate symbol (absent from vocab!) then merge with third byte into a real vocab token.
    let b0 = enc[0xE4];
    let b1 = enc[0xBD];
    let b2 = enc[0xA0];
    let ni_tok = format!("{b0}{b1}{b2}");
    vocab.insert(ni_tok, 502);
    let merges = format!("#version: 0.2\n{b0} {b1}\n{b0}{b1} {b2}\n");

    let bpe = ByteLevelBpe::from_parts(vocab, &merges);
    assert_eq!(bpe.raw_token_id("<|im_start|>"), Some(500));
    assert_eq!(bpe.raw_token_id("<|im_end|>"), Some(501));
    assert_eq!(bpe.encode_single_piece("你"), Some(502));

    // Contractions pretokenization
    let pieces = pretokenize_qwen3("I'm you're they've we'll he'd it's don't");
    for contr in ["'m", "'re", "'ve", "'ll", "'d", "'s", "'t"] {
        assert!(
            pieces.contains(&contr),
            "missing contraction {contr}: {pieces:?}"
        );
    }

    // "好" starts with 0xE5 (not merged) while [0xE4, 0xBD, 0x8D] ("位") triggers intermediate
    // pruned symbol fallback back to raw bytes without losing a single byte!
    let text = "你位好! I'm Rust🦀";
    let ids = bpe.encode_u32(text);
    assert!(ids.contains(&502));
    let mut decoded = Vec::new();
    for id in ids {
        decoded.extend_from_slice(bpe.decode_id_bytes(id));
    }
    assert_eq!(String::from_utf8(decoded).unwrap(), text);
}

#[test]
fn e2e_1482_bpe_from_dir_and_sparse_high_vocab_ids() {
    let dir = tempfile::tempdir().unwrap();
    let enc = build_gpt2_byte_encoder();
    let mut vocab = HashMap::new();
    for (b, &ch) in enc.iter().enumerate() {
        vocab.insert(ch.to_string(), b as u32);
    }
    // Insert a sparse vocab ID > 262_144 to exercise `sparse_id_to_bytes`.
    let sparse_id = 300_005u32;
    vocab.insert("xy".to_string(), sparse_id);
    std::fs::write(
        dir.path().join("vocab.json"),
        serde_json::to_vec(&vocab).unwrap(),
    )
    .unwrap();
    std::fs::write(dir.path().join("merges.txt"), "#version: 0.2\nx y\n").unwrap();

    let bpe = ByteLevelBpe::from_dir(dir.path()).unwrap();
    assert_eq!(bpe.encode_u32("xy"), vec![sparse_id]);
    assert_eq!(bpe.decode_id_bytes(sparse_id), b"xy");
}

#[test]
fn e2e_1483_lora_trainer_rank_top_layers_lr_weight_decay_matrix() {
    let dir = tempfile::tempdir().unwrap();
    let ctx = MetalContext::new().unwrap();
    let samples = syn_samples(10);

    for (idx, (rank, top_layers, wd, grad_norm)) in [
        (1usize, 1usize, 0.0_f32, 0.5_f32),
        (2, 2, 0.05, 1.0),
        (4, 3, 0.1, 0.2),
        (8, 4, 0.2, 2.0),
    ]
    .into_iter()
    .enumerate()
    {
        let out = dir.path().join(format!("m_{idx}.safetensors"));
        let cfg = MicroLoraTrainConfig {
            rank,
            top_layers,
            steps: 16,
            lr: 6e-3,
            weight_decay: wd,
            max_grad_norm: grad_norm,
            negatives_per_token: 2,
        };
        let stats =
            train_bi12l_micro_lora_from_hidden(4, HIDDEN, &samples, &out, &cfg, None).unwrap();
        assert!(!stats.cancelled);
        assert_eq!(stats.steps_run, 16);
        assert!(stats.loss_after < stats.loss_before);
        let adapter = load_lora_adapter(&ctx, "cfg", &out, 4).unwrap();
        assert_eq!(adapter.layers.len(), 4);
        for layer in adapter.layers.iter().take(4 - top_layers) {
            assert!(layer.o.is_none());
        }
        for layer in adapter.layers.iter().take(4).skip(4 - top_layers) {
            assert!(layer.o.is_some());
        }
    }
}

#[test]
fn e2e_1484_bi12l_model_without_qk_norm_and_with_qk_norm() {
    let ctx = MetalContext::new().unwrap();
    for with_qk_norm in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        write_syn_qwen3_ext(
            dir.path(),
            SynQwen3Opts {
                layers: 1,
                with_qk_norm,
                ..SynQwen3Opts::default()
            },
        );
        let w = load_qwen3_weights(&ctx, dir.path(), None).unwrap();
        assert_eq!(w.layers[0].has_qk_norm, with_qk_norm);

        let mut bidir = MetalBidirQwen3::load(dir.path(), None, 32).unwrap();
        let h = bidir.forward_hidden_f32(&[1, 2, 3]).unwrap();
        assert_eq!(h.len(), 3 * HIDDEN);
        assert!(h.iter().all(|v| v.is_finite()));

        let mut causal = MetalCausalQwen3::load(dir.path(), 32).unwrap();
        let logits = causal.forward_last_logits(&[1, 2, 3], 0).unwrap();
        assert!(logits.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn e2e_1485_causal_qwen3_forward_argmax_seq_and_score_candidate_after_prefix() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let mut causal = MetalCausalQwen3::load(dir.path(), 64).unwrap();
    assert_eq!(causal.max_kv_slots(), 64);
    assert!(!causal.device_name().is_empty());

    let argmax = causal.forward_argmax_seq(&[1, 2, 3, 4], 0).unwrap();
    assert_eq!(argmax.len(), 4);
    assert!(argmax.iter().all(|&id| (id as usize) < VOCAB));

    let _ = causal.ensure_prefix_with_logits(&[1, 2]).unwrap();
    let s0 = causal
        .score_candidate_after_prefix(2, &[3, 4, 5], &[0, 6], 0.0)
        .unwrap();
    let s1 = causal
        .score_candidate_after_prefix(2, &[3, 4, 5], &[0, 6], 0.4)
        .unwrap();
    assert!(s0.is_finite() && s1.is_finite());
    assert!((s0 - s1).abs() > 1e-6);
}

#[test]
fn e2e_1486_asr_prefill_text_only_and_decode_step_with_biases_matrix() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_asr(dir.path());
    let mut asr = MetalQwen3Asr::load_from_dir(dir.path(), 64).unwrap();
    assert!(!asr.device_name().is_empty());
    assert!(asr.active_lora_names().is_empty());

    let (t0, lp0, kv_off) = asr.prefill_text_only(&[1, 2, 3]).unwrap();
    assert!((t0 as usize) < VOCAB && lp0.is_finite() && kv_off == 3);

    // Force token 11 via large positive bias
    let (t_forced, lp_forced) = asr
        .decode_step_with_biases(t0, kv_off, &[(11, 80.0)], true)
        .unwrap();
    assert_eq!(t_forced, 11);
    assert!(lp_forced.is_finite());

    // Suppress token 11 via large negative bias, without collecting logprobs
    let (t_next, _) = asr
        .decode_step_with_biases(t_forced, kv_off + 1, &[(11, -80.0)], false)
        .unwrap();
    assert_ne!(t_next, 11);
    assert!((t_next as usize) < VOCAB);
}

#[test]
fn e2e_1487_loader_load_tensor_f32_and_load_optional_tensors_f32_all_dtypes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mixed.safetensors");
    let mut t = BTreeMap::new();
    push_float(
        &mut t,
        "t_f32",
        Dtype::F32,
        vec![4],
        &[1.25, -2.5, 0.0, 3.5],
    );
    push_float(
        &mut t,
        "t_f16",
        Dtype::F16,
        vec![2, 2],
        &[0.5, -1.0, 2.0, 4.0],
    );
    push_float(&mut t, "t_bf16", Dtype::BF16, vec![3], &[1.0, -3.0, 8.0]);
    save_st(&path, &t);

    let bytes = std::fs::read(&path).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let (s32, v32) = load_tensor_f32(&st, "t_f32").unwrap();
    assert_eq!(s32, vec![4]);
    assert_eq!(v32, vec![1.25, -2.5, 0.0, 3.5]);

    let opt = load_optional_tensors_f32(&path, &["t_f16", "t_bf16", "nonexistent"]).unwrap();
    assert_eq!(opt.len(), 2);
    assert_eq!(opt["t_f16"].0, vec![2, 2]);
    assert_eq!(opt["t_f16"].1, vec![0.5, -1.0, 2.0, 4.0]);
    assert_eq!(opt["t_bf16"].1, vec![1.0, -3.0, 8.0]);
}

#[test]
fn e2e_1488_buffer_storage_modes_shared_vs_private_and_command_batch_copy() {
    let ctx = MetalContext::new().unwrap();
    assert!(MetalContext::is_available());

    let mut shared = ctx.buffer_from_bytes(&[1u8, 2, 3, 4, 5, 6, 7, 8]).unwrap();
    shared.write_bytes(4, &[9, 10, 11, 12]).unwrap();
    assert_eq!(
        shared.read_vec::<u8>(8).unwrap(),
        vec![1, 2, 3, 4, 9, 10, 11, 12]
    );

    let priv_buf = ctx.alloc_buffer(512, StorageMode::Private).unwrap();
    assert_eq!(priv_buf.len_bytes(), 512);
    assert_eq!(priv_buf.slice(128, 64).unwrap().offset(), 128);

    assert!(ctx.pipeline("snlm_gather_q8").is_ok());
    assert!(ctx.pipeline("concat_pair_f16").is_ok());
    assert!(ctx.pipeline("infer_rms_norm_f16").is_ok());
    assert!(ctx.pipeline("does_not_exist_kernel_99").is_err());
}

// ============================================================================
// Axis F: Full Lifecycle Persistence, Reload, Upgrade & GPU Cache Closure
// (`E2E-1489`..`E2E-1504`, 16 tests)
// ============================================================================

#[test]
fn e2e_1489_bi12l_prefill_incremental_prefix_extend_and_rewind_lifecycle() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);

    let mut stateful = MetalBi12lModel::load_dir(dir.path()).unwrap();
    let mut fresh = MetalBi12lModel::load_dir(dir.path()).unwrap();

    for seq in [
        &[1u32, 2][..],
        &[1, 2, 3, 4][..],
        &[1, 2][..],
        &[1, 5, 6][..],
    ] {
        stateful.ensure_prefix_cached(seq).unwrap();
        fresh.trim_memory();
        fresh.ensure_prefix_cached(seq).unwrap();

        let max_err = stateful
            .next_token_log_probs()
            .iter()
            .zip(fresh.next_token_log_probs())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 2e-2,
            "incremental/rewind prefix drift={max_err} on seq={seq:?}"
        );
    }
}

#[test]
fn e2e_1490_bi12l_beam_kv_root_branch_reset_pool_and_stale_epoch_guard() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    model.ensure_prefix_cached(&[1, 2]).unwrap();

    let free_initial = model.free_beam_slots();
    let root = model.root_beam_kv();
    assert_eq!(root.seq_len(), 2);
    assert_eq!(root.suffix_len(), 0);

    let (_, children) = model
        .step_beams_gather_lps(&[&root, &root], &[3, 4], &[5, 6], true)
        .unwrap();
    assert_eq!(children[0].seq_len(), 3);
    assert_eq!(children[0].suffix_len(), 1);
    assert_eq!(model.free_beam_slots(), free_initial - 2);

    // Reset reclaims all beam slots and invalidates prior epoch child KVs.
    model.reset_beam_pool();
    assert_eq!(model.free_beam_slots(), free_initial);
    assert!(
        model
            .step_beams_gather_lps(&[&children[0]], &[7], &[8], false)
            .is_err(),
        "stale MetalBeamKv must be rejected after reset_beam_pool"
    );
    // Root (epoch 0) remains valid.
    assert!(
        model
            .step_beams_gather_lps(&[&root], &[7], &[8], false)
            .is_ok()
    );
}

#[test]
fn e2e_1491_bi12l_lora_attach_hot_replace_same_id_and_scale_invalidation() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let l_pos = dir.path().join("pos.safetensors");
    let l_neg = dir.path().join("neg.safetensors");
    write_lora_targets(&l_pos, 2, 4, 2.0, &["self_attn.o_proj"]);
    write_lora_targets(&l_neg, 2, 4, -2.0, &["self_attn.o_proj"]);

    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    model.mount_lora_safetensors("domain", &l_pos).unwrap();
    assert_eq!(model.lora_count(), 1);
    model
        .ensure_prefix_cached_with_scales(&[1, 2], &[1.0])
        .unwrap();
    let s_pos = model
        .score_candidates_with_closure_and_scales(&[vec![3, 4]], &[1.0], &[], 0.0)
        .unwrap();

    // Hot-replace the same adapter ID -> count stays 1, cache invalidated, scores update.
    model.mount_lora_safetensors("domain", &l_neg).unwrap();
    assert_eq!(model.lora_count(), 1);
    model
        .ensure_prefix_cached_with_scales(&[1, 2], &[1.0])
        .unwrap();
    let s_neg = model
        .score_candidates_with_closure_and_scales(&[vec![3, 4]], &[1.0], &[], 0.0)
        .unwrap();
    assert!((s_pos[0] - s_neg[0]).abs() > 1e-4);
}

#[test]
fn e2e_1492_end_to_end_gpu_micro_lora_train_export_mount_and_infer() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();

    let seqs = vec![
        vec![1, 2, 3, 4, 5, 6],
        vec![1, 2, 3, 4, 7, 8],
        vec![10, 11, 12, 13, 14],
    ];
    let lora_out = dir.path().join("trained_micro.safetensors");
    let cfg = MicroLoraTrainConfig {
        rank: 4,
        top_layers: 2,
        steps: 24,
        lr: 8e-3,
        weight_decay: 0.02,
        max_grad_norm: 1.0,
        negatives_per_token: 4,
    };
    let stats = train_bi12l_micro_lora_on_metal(&mut model, &seqs, &lora_out, &cfg, None).unwrap();
    assert!(!stats.cancelled);
    assert!(stats.positions_used >= 10);
    assert!(stats.bytes_written > 0 && lora_out.is_file());
    assert!(
        stats.loss_after < stats.loss_before,
        "GPU micro-LoRA training did not decrease loss: {} -> {}",
        stats.loss_before,
        stats.loss_after
    );

    // Mount the newly trained adapter directly onto the same BI-12L Metal model and score!
    model.mount_lora_safetensors("personal", &lora_out).unwrap();
    model
        .ensure_prefix_cached_with_scales(&[1, 2], &[0.0])
        .unwrap();
    let s_base = model
        .score_candidates_with_closure_and_scales(&[vec![3, 4, 5]], &[0.0], &[], 0.0)
        .unwrap();
    model
        .ensure_prefix_cached_with_scales(&[1, 2], &[1.0])
        .unwrap();
    let s_lora = model
        .score_candidates_with_closure_and_scales(&[vec![3, 4, 5]], &[1.0], &[], 0.0)
        .unwrap();
    assert!(s_lora[0].is_finite());
    assert!((s_lora[0] - s_base[0]).abs() > 1e-5);
}

#[test]
fn e2e_1493_bi12l_forward_hidden_sequence_preserves_active_prefix_kv() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();

    model.ensure_prefix_cached(&[1, 2, 3]).unwrap();
    let lp_before = model.next_token_log_probs().to_vec();
    let s_before = model
        .score_candidates_with_closure(&[vec![4, 5], vec![6, 7]], &[0], 0.2)
        .unwrap();

    // Standalone hidden extraction uses tail scratch KV slots without disturbing slots 0..3.
    let h = model
        .forward_hidden_sequence(&[20, 21, 22, 23, 24])
        .unwrap();
    assert_eq!(h.len(), 5 * HIDDEN);

    let s_after = model
        .score_candidates_with_closure(&[vec![4, 5], vec![6, 7]], &[0], 0.2)
        .unwrap();
    assert_eq!(model.next_token_log_probs(), lp_before.as_slice());
    assert_eq!(s_before, s_after);
}

#[test]
fn e2e_1494_eagle_head_prefill_then_multi_step_autoregressive_chain() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    write_syn_eagle_layers(dir.path(), 1);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    let eagle = model.load_eagle_head(dir.path()).unwrap();

    let h0 = model.forward_hidden_sequence(&[1, 2, 3]).unwrap();
    let mut cur_h = model.step_eagle_draft(&eagle, &h0, &[2, 3, 4], 0).unwrap();
    let mut drafted = Vec::new();
    for kv_off in 3usize..6 {
        let (tok, prob) = model.lm_head_top1_from_hidden(&cur_h).unwrap();
        assert!((tok as usize) < VOCAB && prob.is_finite() && prob > 0.0);
        drafted.push(tok);
        cur_h = model
            .step_eagle_draft(&eagle, &cur_h, &[tok], kv_off)
            .unwrap();
    }
    assert_eq!(drafted.len(), 3);
}

#[test]
fn e2e_1495_causal_qwen3_save_prefix_checkout_lcp_and_trim_lifecycle() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut causal = MetalCausalQwen3::load(dir.path(), 64).unwrap();

    let l1 = causal.forward_last_logits(&[1, 2, 3, 4], 0).unwrap();
    causal.save_prefix(&[1, 2, 3, 4], 4);
    assert_eq!(causal.checkout_prefix_lcp(&[1, 2, 3, 9], 1), 3);
    assert_eq!(causal.checkout_prefix_lcp(&[1, 2, 3, 9], 4), 0);

    causal.trim_memory();
    assert_eq!(causal.checkout_prefix_lcp(&[1, 2, 3, 4], 1), 0);
    let l2 = causal.forward_last_logits(&[1, 2, 3, 4], 0).unwrap();
    assert_eq!(l1, l2);
}

#[test]
fn e2e_1496_causal_qwen3_lora_mount_invalidates_kv_and_unmount_restores_exact() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let lora = dir.path().join("causal_l.safetensors");
    write_lora_targets(&lora, 2, 4, 2.5, &["self_attn.o_proj", "mlp.down_proj"]);

    let mut causal = MetalCausalQwen3::load(dir.path(), 64).unwrap();
    let base = causal
        .ensure_prefix_with_logits(&[1, 2, 3])
        .unwrap()
        .to_vec();
    assert_eq!(causal.checkout_prefix_lcp(&[1, 2, 3, 4], 1), 3);

    causal.mount_lora("dev", &lora, 1.0).unwrap();
    assert_eq!(causal.checkout_prefix_lcp(&[1, 2, 3, 4], 1), 0);
    let with_lora = causal
        .ensure_prefix_with_logits(&[1, 2, 3])
        .unwrap()
        .to_vec();

    causal.unmount_lora();
    assert_eq!(causal.checkout_prefix_lcp(&[1, 2, 3, 4], 1), 0);
    let restored = causal
        .ensure_prefix_with_logits(&[1, 2, 3])
        .unwrap()
        .to_vec();

    let diff_lora = base
        .iter()
        .zip(&with_lora)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let diff_restored = base
        .iter()
        .zip(&restored)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(diff_lora > 1e-4);
    assert!(diff_restored < 1e-4);
}

#[test]
fn e2e_1497_asr_incremental_audio_cache_growth_and_trim_memory_lifecycle() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_asr(dir.path());
    let mut asr = MetalQwen3Asr::load_from_dir(dir.path(), 128).unwrap();

    let make_mel = |frames: usize| -> Vec<f32> {
        let mut out = vec![0.0_f32; 128 * frames];
        for m in 0..128 {
            for t in 0..frames {
                out[m * frames + t] = -3.0 + ((m + t) % 17) as f32 * 0.08;
            }
        }
        out
    };

    let mut cache = MetalAsrAudioCache::default();
    let (_, n24) = asr
        .encode_audio_f32(&make_mel(24), 24, 0.0, Some(&mut cache))
        .unwrap();
    let (f48_cached, n48_cached) = asr
        .encode_audio_f32(&make_mel(48), 48, 0.0, Some(&mut cache))
        .unwrap();
    assert!(n48_cached > n24);

    asr.trim_memory();
    let (f48_fresh, n48_fresh) = asr.encode_audio_f32(&make_mel(48), 48, 0.0, None).unwrap();
    assert_eq!(n48_cached, n48_fresh);
    assert_eq!(f48_cached.len(), f48_fresh.len());
}

#[test]
fn e2e_1498_asr_full_prefill_decode_verify_multi_turn_lifecycle() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_asr(dir.path());
    let mut asr = MetalQwen3Asr::load_from_dir(dir.path(), 128).unwrap();

    let mel = vec![-2.0_f32; 128 * 24];
    let (feats, seq_len) = asr.encode_audio_f32(&mel, 24, 0.0, None).unwrap();
    let (mut cur, _, mut kv_off) = asr
        .prefill_prompt_and_audio(&[1], &feats, seq_len, &[2], &[3, 4], &[], true)
        .unwrap();
    assert_eq!(kv_off, 1 + seq_len + 1 + 2);

    for step in 0..3 {
        let (nxt, lp) = asr.decode_step_with_biases(cur, kv_off, &[], true).unwrap();
        assert!((nxt as usize) < VOCAB && lp.is_finite(), "step={step}");
        cur = nxt;
        kv_off += 1;
    }

    let step_biases = vec![vec![(9u32, 80.0_f32)], vec![(12u32, 80.0_f32)]];
    let (preds, lps) = asr
        .verify_batch_with_biases(&[cur, 9], kv_off, Some(&step_biases), true)
        .unwrap();
    assert_eq!(preds, vec![9, 12]);
    assert!(lps.iter().all(|v| v.is_finite()));
}

#[test]
fn e2e_1499_scratch_arena_100_scope_alloc_reset_reuse_stability() {
    let ctx = MetalContext::new().unwrap();
    let mut arena = ctx.alloc_arena(ARENA_ALIGN * 32).unwrap();
    for _cycle in 0..100 {
        arena.reset();
        let mut prev_end = 0usize;
        for sz in [1usize, 17, 128, 255, 256, 513, 32, 100] {
            let slot = arena.alloc_slot(sz).unwrap();
            assert_eq!(slot.0 % ARENA_ALIGN, 0);
            assert!(slot.0 >= prev_end);
            let view = arena.view_slot(slot).unwrap();
            assert_eq!(view.offset(), slot.0);
            assert_eq!(view.len_bytes(), sz);
            prev_end = slot.0 + sz.max(16);
        }
    }
}

#[test]
fn e2e_1500_buffer_pool_repeated_alloc_write_read_drop_stability() {
    let ctx = MetalContext::new().unwrap();
    for round in 0..32u32 {
        let payload: Vec<u32> = (0..64).map(|i| round * 100 + i).collect();
        let mut shared = ctx.alloc_buffer(256, StorageMode::Shared).unwrap();
        shared.write_slice(&payload).unwrap();
        assert_eq!(shared.read_vec::<u32>(64).unwrap(), payload);
        let _priv = ctx.alloc_buffer(1024, StorageMode::Private).unwrap();
    }

    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    model.ensure_prefix_cached(&[1, 2]).unwrap();
    let expected = model.next_token_log_probs().to_vec();
    for _ in 0..10 {
        model.trim_memory();
        model.ensure_prefix_cached(&[1, 2]).unwrap();
        assert_eq!(model.next_token_log_probs(), expected.as_slice());
    }
}

#[test]
fn e2e_1501_bi12l_sharded_safetensors_index_json_load_and_infer() {
    let dir_single = tempfile::tempdir().unwrap();
    let dir_sharded = tempfile::tempdir().unwrap();
    let (cfg, all_tensors) = build_syn_qwen3_tensors(SynQwen3Opts {
        layers: 2,
        ..SynQwen3Opts::default()
    });

    // Write single-file reference
    std::fs::write(
        dir_single.path().join("config.json"),
        serde_json::to_vec(&cfg).unwrap(),
    )
    .unwrap();
    save_st(&dir_single.path().join("model.safetensors"), &all_tensors);

    // Split across 2 shard files + `model.safetensors.index.json`
    std::fs::write(
        dir_sharded.path().join("config.json"),
        serde_json::to_vec(&cfg).unwrap(),
    )
    .unwrap();
    let mut shard1 = BTreeMap::new();
    let mut shard2 = BTreeMap::new();
    let mut weight_map = serde_json::Map::new();
    for (idx, (k, v)) in all_tensors.into_iter().enumerate() {
        let shard_name = if idx % 2 == 0 {
            shard1.insert(k.clone(), v);
            "model-00001-of-00002.safetensors"
        } else {
            shard2.insert(k.clone(), v);
            "model-00002-of-00002.safetensors"
        };
        weight_map.insert(k, serde_json::Value::String(shard_name.to_string()));
    }
    save_st(
        &dir_sharded.path().join("model-00001-of-00002.safetensors"),
        &shard1,
    );
    save_st(
        &dir_sharded.path().join("model-00002-of-00002.safetensors"),
        &shard2,
    );
    let index = serde_json::json!({ "metadata": {}, "weight_map": weight_map });
    std::fs::write(
        dir_sharded.path().join("model.safetensors.index.json"),
        serde_json::to_vec(&index).unwrap(),
    )
    .unwrap();

    let mut m_single = MetalBi12lModel::load_dir(dir_single.path()).unwrap();
    let mut m_sharded = MetalBi12lModel::load_dir(dir_sharded.path()).unwrap();
    assert_eq!(m_single.weight_bytes(), m_sharded.weight_bytes());

    m_single.ensure_prefix_cached(&[1, 2, 3]).unwrap();
    m_sharded.ensure_prefix_cached(&[1, 2, 3]).unwrap();
    assert_eq!(
        m_single.next_token_log_probs(),
        m_sharded.next_token_log_probs()
    );
}

#[test]
fn e2e_1502_bidir_qwen3_explicit_st_file_load_and_reload_parity() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let custom_st = dir.path().join("custom_weights.safetensors");
    std::fs::copy(dir.path().join("model.safetensors"), &custom_st).unwrap();

    let mut m_default = MetalBidirQwen3::load(dir.path(), None, 32).unwrap();
    let mut m_explicit = MetalBidirQwen3::load(dir.path(), Some(&custom_st), 32).unwrap();
    assert_eq!(m_default.config().hidden_size, HIDDEN);
    assert!(!m_explicit.device_name().is_empty());

    let h1 = m_default.forward_hidden_f32(&[1, 2, 3, 4]).unwrap();
    let h2 = m_explicit.forward_hidden_f32(&[1, 2, 3, 4]).unwrap();
    assert_eq!(h1, h2);
}

#[test]
fn e2e_1503_micro_lora_trainer_mid_run_atomic_cancellation_clean_no_file() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();

    let cancel_out = dir.path().join("aborted.safetensors");
    let cancel = AtomicBool::new(true);
    let stats = train_bi12l_micro_lora_on_metal(
        &mut model,
        &[vec![1, 2, 3, 4]],
        &cancel_out,
        &MicroLoraTrainConfig::default(),
        Some(&cancel),
    )
    .unwrap();
    assert!(stats.cancelled);
    assert_eq!(stats.steps_run, 0);
    assert_eq!(stats.bytes_written, 0);
    assert!(!cancel_out.exists());

    // Verify completed atomic write leaves no leftover `.safetensors.tmp` file!
    let ok_out = dir.path().join("ok.safetensors");
    let ok_stats = train_bi12l_micro_lora_on_metal(
        &mut model,
        &[vec![1, 2, 3, 4, 5]],
        &ok_out,
        &MicroLoraTrainConfig {
            steps: 8,
            ..MicroLoraTrainConfig::default()
        },
        None,
    )
    .unwrap();
    assert!(!ok_stats.cancelled && ok_out.is_file());
    assert!(!ok_out.with_extension("safetensors.tmp").exists());
}

#[test]
fn e2e_1504_bi12l_lora_scale_switch_triggers_prefix_recompute_accurately() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let lora = dir.path().join("sw.safetensors");
    write_lora_targets(&lora, 1, 4, 3.0, &["self_attn.o_proj"]);

    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    model.mount_lora_safetensors("sw", &lora).unwrap();

    model
        .ensure_prefix_cached_with_scales(&[1, 2], &[1.0])
        .unwrap();
    let s1_a = model
        .score_candidates_with_closure_and_scales(&[vec![3, 4]], &[1.0], &[], 0.0)
        .unwrap();

    model
        .ensure_prefix_cached_with_scales(&[1, 2], &[0.5])
        .unwrap();
    let s_half = model
        .score_candidates_with_closure_and_scales(&[vec![3, 4]], &[0.5], &[], 0.0)
        .unwrap();

    model
        .ensure_prefix_cached_with_scales(&[1, 2], &[1.0])
        .unwrap();
    let s1_b = model
        .score_candidates_with_closure_and_scales(&[vec![3, 4]], &[1.0], &[], 0.0)
        .unwrap();

    assert!((s1_a[0] - s_half[0]).abs() > 1e-5);
    assert_eq!(s1_a, s1_b);
}

// ============================================================================
// Axis G: Differential, Algebraic & Metamorphic Oracle Verification
// (`E2E-1505`..`E2E-1520`, 16 tests)
// ============================================================================

#[test]
fn e2e_1505_differential_gpu_vs_cpu_fp32_embed_tokens_q8_exact_parity() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();

    let w_u32 = gen_quant_u32(VOCAB, HIDDEN, 8, 17);
    let scale = 0.004_f32;
    let bias = -scale * 128.0;
    let ids = [0u32, 1, 7, 31, 63];
    let gpu = model.embed_tokens_f16(&ids).unwrap();

    for (r_idx, &tok) in ids.iter().enumerate() {
        let cpu = cpu_dequant_row(&w_u32, tok as usize, HIDDEN, 8, GROUP, scale, bias);
        let gpu_row = &gpu[r_idx * HIDDEN..(r_idx + 1) * HIDDEN];
        let max_err = cpu
            .iter()
            .zip(gpu_row)
            .map(|(&c, g)| (c - g.to_f32()).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1e-3,
            "Q8 embed GPU vs CPU err={max_err} at tok={tok}"
        );
    }
}

#[test]
fn e2e_1506_differential_gpu_vs_cpu_fp32_embed_tokens_q4_exact_parity() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3_ext(
        dir.path(),
        SynQwen3Opts {
            layers: 1,
            embed_bits: 4,
            ..SynQwen3Opts::default()
        },
    );
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();

    let w_u32 = gen_quant_u32(VOCAB, HIDDEN, 4, 17);
    let scale = 0.03_f32;
    let bias = -scale * 8.0;
    let ids = [0u32, 3, 15, 42, 63];
    let gpu = model.embed_tokens_f16(&ids).unwrap();

    for (r_idx, &tok) in ids.iter().enumerate() {
        let cpu = cpu_dequant_row(&w_u32, tok as usize, HIDDEN, 4, GROUP, scale, bias);
        let gpu_row = &gpu[r_idx * HIDDEN..(r_idx + 1) * HIDDEN];
        let max_err = cpu
            .iter()
            .zip(gpu_row)
            .map(|(&c, g)| (c - g.to_f32()).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1e-3,
            "Q4 embed GPU vs CPU err={max_err} at tok={tok}"
        );
    }
}

#[test]
fn e2e_1507_differential_gpu_vs_cpu_fp32_lm_head_top1_and_softmax_prob() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();

    let w_u32 = gen_quant_u32(VOCAB, HIDDEN, 8, 17);
    let scale = 0.004_f32;
    let bias = -scale * 128.0;
    // Choose hidden vector aligned strongly with row 19 so top1 is unambiguous.
    let target_row = cpu_dequant_row(&w_u32, 19, HIDDEN, 8, GROUP, scale, bias);
    let h_f16: Vec<f16> = target_row.iter().map(|&v| f16::from_f32(v * 3.0)).collect();
    let h_f32: Vec<f32> = h_f16.iter().map(|v| v.to_f32()).collect();

    let mut cpu_logits = Vec::with_capacity(VOCAB);
    for v in 0..VOCAB {
        let row = cpu_dequant_row(&w_u32, v, HIDDEN, 8, GROUP, scale, bias);
        let dot: f32 = row.iter().zip(&h_f32).map(|(a, b)| a * b).sum();
        cpu_logits.push(dot);
    }
    let (cpu_best_i, &cpu_best_v) = cpu_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    let sum_exp: f64 = cpu_logits
        .iter()
        .map(|&l| f64::from(l - cpu_best_v).exp())
        .sum();
    let cpu_prob = (1.0 / sum_exp) as f32;

    let (gpu_tok, gpu_prob) = model.lm_head_top1_from_hidden(&h_f16).unwrap();
    assert_eq!(gpu_tok as usize, cpu_best_i);
    assert!(
        (gpu_prob - cpu_prob).abs() < 2e-2,
        "GPU lm_head prob {gpu_prob} vs CPU {cpu_prob}"
    );
}

#[test]
fn e2e_1508_differential_gpu_vs_cpu_fp32_rms_norm_kernel_exact_parity() {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RawNormParams {
        m: u32,
        d: u32,
        eps: f32,
    }

    let ctx = MetalContext::new().unwrap();
    let pipe = ctx.pipeline("infer_rms_norm_f16").unwrap();
    let m = 2usize;
    let d = 64usize;
    let eps = 1e-6_f32;

    let x_vals: Vec<f32> = (0..(m * d))
        .map(|i| ((i % 13) as f32 - 6.0) * 0.25)
        .collect();
    let w_vals: Vec<f32> = (0..d).map(|i| 0.5 + (i % 7) as f32 * 0.15).collect();
    let x_f16: Vec<f16> = x_vals.iter().map(|&v| f16::from_f32(v)).collect();
    let w_f16: Vec<f16> = w_vals.iter().map(|&v| f16::from_f32(v)).collect();

    let mut x_buf = ctx.alloc_buffer(m * d * 2, StorageMode::Shared).unwrap();
    x_buf.write_slice(&x_f16).unwrap();
    let mut w_buf = ctx.alloc_buffer(d * 2, StorageMode::Shared).unwrap();
    w_buf.write_slice(&w_f16).unwrap();
    let y_buf = ctx.alloc_buffer(m * d * 2, StorageMode::Shared).unwrap();

    let params = RawNormParams {
        m: m as u32,
        d: d as u32,
        eps,
    };
    let mut batch = ctx.begin_batch().unwrap();
    batch.set_pipeline(&pipe).unwrap();
    batch.set_buffer(0, x_buf.view()).unwrap();
    batch.set_buffer(1, w_buf.view()).unwrap();
    batch.set_buffer(2, y_buf.view()).unwrap();
    batch.set_bytes(3, &params).unwrap();
    batch.dispatch_threadgroups((m, 1, 1), (32, 1, 1)).unwrap();
    batch.commit_and_wait().unwrap();

    let gpu_out: Vec<f16> = y_buf.read_vec(m * d).unwrap();
    for row in 0..m {
        let xr = &x_f16[row * d..(row + 1) * d];
        let mean_sq: f32 = xr.iter().map(|v| v.to_f32() * v.to_f32()).sum::<f32>() / (d as f32);
        let inv_rms = 1.0 / (mean_sq + eps).sqrt();
        for col in 0..d {
            let expected = xr[col].to_f32() * inv_rms * w_f16[col].to_f32();
            let actual = gpu_out[row * d + col].to_f32();
            assert!(
                (actual - expected).abs() < 5e-3,
                "RMSNorm mismatch row={row} col={col}: gpu={actual} cpu={expected}"
            );
        }
    }
}

#[test]
fn e2e_1509_differential_gpu_vs_cpu_fp32_concat_pair_f16_exact_parity() {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RawConcatParams {
        m: u32,
        inter: u32,
    }

    let ctx = MetalContext::new().unwrap();
    let pipe = ctx.pipeline("concat_pair_f16").unwrap();
    let m = 3usize;
    let d = 32usize;

    let a_f16: Vec<f16> = (0..(m * d))
        .map(|i| f16::from_f32(i as f32 * 0.25))
        .collect();
    let b_f16: Vec<f16> = (0..(m * d))
        .map(|i| f16::from_f32(-(i as f32) * 0.5))
        .collect();

    let mut a_buf = ctx.alloc_buffer(m * d * 2, StorageMode::Shared).unwrap();
    a_buf.write_slice(&a_f16).unwrap();
    let mut b_buf = ctx.alloc_buffer(m * d * 2, StorageMode::Shared).unwrap();
    b_buf.write_slice(&b_f16).unwrap();
    let out_buf = ctx
        .alloc_buffer(m * 2 * d * 2, StorageMode::Shared)
        .unwrap();

    let p = RawConcatParams {
        m: m as u32,
        inter: d as u32,
    };
    let mut batch = ctx.begin_batch().unwrap();
    batch.set_pipeline(&pipe).unwrap();
    batch.set_buffer(0, a_buf.view()).unwrap();
    batch.set_buffer(1, b_buf.view()).unwrap();
    batch.set_buffer(2, out_buf.view()).unwrap();
    batch.set_bytes(3, &p).unwrap();
    batch.dispatch_threads((d, m, 1), (32, 1, 1)).unwrap();
    batch.commit_and_wait().unwrap();

    let gpu: Vec<f16> = out_buf.read_vec(m * 2 * d).unwrap();
    for row in 0..m {
        let lhs = &gpu[row * 2 * d..row * 2 * d + d];
        let rhs = &gpu[row * 2 * d + d..(row + 1) * 2 * d];
        assert_eq!(lhs, &a_f16[row * d..(row + 1) * d]);
        assert_eq!(rhs, &b_f16[row * d..(row + 1) * d]);
    }
}

#[test]
fn e2e_1510_differential_gpu_vs_cpu_fp32_smart_punct_head_exact_parity() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("sp_ref.safetensors");
    let (w1, b1, w2, b2, cs_opt) = write_smart_punct(&p, Dtype::F32, true);
    let (cw, cb) = cs_opt.unwrap();
    let head = MetalSmartPunctHead::load_safetensors(&p).unwrap();

    let x: Vec<f32> = (0..HIDDEN)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.12)
        .collect();

    // Independent FP32 CPU oracle
    let mut h1 = [0.0_f32; 16];
    for r in 0..16 {
        let mut acc = b1[r];
        for c in 0..HIDDEN {
            acc += x[c] * w1[r * HIDDEN + c];
        }
        h1[r] = acc / (1.0 + (-acc).exp());
    }
    let mut logits = [0.0_f32; 7];
    for r in 0..7 {
        let mut acc = b2[r];
        for c in 0..16 {
            acc += h1[c] * w2[r * 16 + c];
        }
        logits[r] = acc;
    }
    let (exp_cls, &max_l) = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    let denom: f64 = logits.iter().map(|&l| f64::from(l - max_l).exp()).sum();
    let exp_prob = (1.0 / denom) as f32;

    let cs0: f32 = cb[0] + h1.iter().zip(&cw[0..16]).map(|(a, b)| a * b).sum::<f32>();
    let cs1: f32 = cb[1] + h1.iter().zip(&cw[16..32]).map(|(a, b)| a * b).sum::<f32>();
    let exp_cs = (1.0 / (1.0 + (-f64::from(cs1 - cs0)).exp())) as f32;

    let (got_cls, got_prob, got_cs) = head.predict_with_codeswitch(&x);
    assert_eq!(got_cls, exp_cls);
    assert!((got_prob - exp_prob).abs() < 1e-5);
    assert!((got_cs.unwrap() - exp_cs).abs() < 1e-5);
}

#[test]
fn e2e_1511_differential_gpu_vs_cpu_fp32_lora_router_head_exact_parity() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("lr_ref.safetensors");
    let (w1, b1, w2, b2) = write_lora_router(&path, Dtype::F32);
    let router = MetalLoraRouterHead::load_safetensors(&path).unwrap();

    let seq_len = 4usize;
    let emb_f16: Vec<f16> = (0..(seq_len * HIDDEN))
        .map(|i| f16::from_f32((((i * 7) % 15) as f32 - 7.0) * 0.1))
        .collect();

    // Independent CPU FP32 oracle: [mean_pool, max_pool] -> fc1 -> SiLU -> fc2 -> softmax
    let mut feat = vec![0.0_f32; HIDDEN * 2];
    for d in 0..HIDDEN {
        let mut sum = 0.0_f32;
        let mut mx = f32::NEG_INFINITY;
        for step in 0..seq_len {
            let val = emb_f16[step * HIDDEN + d].to_f32();
            sum += val;
            mx = mx.max(val);
        }
        feat[d] = sum / (seq_len as f32);
        feat[HIDDEN + d] = mx;
    }
    let mut h1 = [0.0_f32; 16];
    for r in 0..16 {
        let mut acc = b1[r];
        for c in 0..(HIDDEN * 2) {
            acc += feat[c] * w1[r * HIDDEN * 2 + c];
        }
        h1[r] = acc / (1.0 + (-acc).exp());
    }
    let mut logits = [0.0_f32; 3];
    for r in 0..3 {
        let mut acc = b2[r];
        for c in 0..16 {
            acc += h1[c] * w2[r * 16 + c];
        }
        logits[r] = acc;
    }
    let max_v = logits[0].max(logits[1]).max(logits[2]);
    let exps = [
        f64::from(logits[0] - max_v).exp(),
        f64::from(logits[1] - max_v).exp(),
        f64::from(logits[2] - max_v).exp(),
    ];
    let denom = exps[0] + exps[1] + exps[2];
    let exp = [
        (exps[0] / denom) as f32,
        (exps[1] / denom) as f32,
        (exps[2] / denom) as f32,
    ];

    let got = router.predict_from_embeddings(&emb_f16, HIDDEN);
    for k in 0..3 {
        assert!(
            (got[k] - exp[k]).abs() < 1e-5,
            "k={k}: got={} exp={}",
            got[k],
            exp[k]
        );
    }
}

#[test]
fn e2e_1512_differential_bi12l_causal_mask_invariance_to_future_tokens() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();

    let h_a = model.forward_hidden_sequence(&[1, 2, 3, 4]).unwrap();
    let h_b = model.forward_hidden_sequence(&[1, 2, 3, 55]).unwrap();

    // Positions 0, 1, 2 must be unaffected by token 3 (strict causal mask!).
    let prefix_err = h_a[..3 * HIDDEN]
        .iter()
        .zip(&h_b[..3 * HIDDEN])
        .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        prefix_err < 1e-3,
        "causal mask leaked future token: err={prefix_err}"
    );

    // Position 3 MUST differ.
    let pos3_diff = h_a[3 * HIDDEN..]
        .iter()
        .zip(&h_b[3 * HIDDEN..])
        .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        pos3_diff > 1e-2,
        "position 3 did not respond to input token"
    );
}

#[test]
fn e2e_1513_differential_bidir_vs_causal_future_token_sensitivity() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let mut bidir = MetalBidirQwen3::load(dir.path(), None, 32).unwrap();

    let h_a = bidir.forward_hidden_f32(&[1, 2, 3, 4]).unwrap();
    let h_b = bidir.forward_hidden_f32(&[1, 2, 3, 55]).unwrap();

    // Bidirectional encoder has NO causal mask, so position 0 MUST attend to position 3!
    let pos0_diff = h_a[..HIDDEN]
        .iter()
        .zip(&h_b[..HIDDEN])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        pos0_diff > 1e-4,
        "bidirectional attention did not propagate future token to pos 0: {pos0_diff}"
    );
}

#[test]
fn e2e_1514_differential_single_prefill_vs_token_by_token_causal_kv_parity() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let mut m_full = MetalCausalQwen3::load(dir.path(), 64).unwrap();
    let mut m_step = MetalCausalQwen3::load(dir.path(), 64).unwrap();

    let seq = [1u32, 2, 3, 4, 5];
    let full_logits = m_full.forward_last_logits(&seq, 0).unwrap();

    let mut step_logits = Vec::new();
    for (pos, &tok) in seq.iter().enumerate() {
        step_logits = m_step.forward_last_logits(&[tok], pos).unwrap();
    }

    let max_err = full_logits
        .iter()
        .zip(&step_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_err < 5e-2,
        "prefill vs token-by-token KV drift={max_err}"
    );

    let argmax_full = full_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    let argmax_step = step_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    assert_eq!(argmax_full, argmax_step);
}

#[test]
fn e2e_1515_differential_bi12l_sequence_logprobs_sum_equals_candidate_score() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();

    model.ensure_prefix_cached(&[1, 2]).unwrap();
    let cand = vec![3u32, 4, 5, 6];
    let token_lps = model
        .score_sequence_token_logprobs_and_scales(&cand, &[])
        .unwrap();
    let cand_score = model
        .score_candidates_with_closure(&[cand], &[], 0.0)
        .unwrap()[0];
    let lp_sum: f32 = token_lps.iter().sum();
    assert!(
        (lp_sum - cand_score).abs() < 1e-3,
        "sum(token_lps)={lp_sum} vs candidate_score={cand_score}"
    );
}

#[test]
fn e2e_1516_metamorphic_bi12l_next_token_log_probs_logsumexp_equals_zero() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    model.ensure_prefix_cached(&[1, 2, 3]).unwrap();

    let lps = model.next_token_log_probs();
    assert_eq!(lps.len(), VOCAB);
    assert!(lps.iter().all(|&lp| lp.is_finite() && lp <= 1e-5));
    let max_lp = lps.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let lse = max_lp
        + lps
            .iter()
            .map(|&v| f64::from(v - max_lp).exp())
            .sum::<f64>()
            .ln() as f32;
    assert!(lse.abs() < 1e-4, "logsumexp(log_probs)={lse}, expected 0.0");
}

#[test]
fn e2e_1517_metamorphic_zero_scale_and_canceling_opposite_loras_identity() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let l_pos = dir.path().join("plus.safetensors");
    let l_neg = dir.path().join("minus.safetensors");
    // Same A, exact opposite B -> (A@B) + (A@(-B)) == 0!
    write_lora_targets(&l_pos, 2, 4, 2.0, &["self_attn.o_proj", "mlp.down_proj"]);
    write_lora_targets(&l_neg, 2, 4, -2.0, &["self_attn.o_proj", "mlp.down_proj"]);

    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    model.mount_lora_safetensors("plus", &l_pos).unwrap();
    model.mount_lora_safetensors("minus", &l_neg).unwrap();

    model
        .ensure_prefix_cached_with_scales(&[1, 2], &[0.0, 0.0])
        .unwrap();
    let s_base = model
        .score_candidates_with_closure_and_scales(&[vec![3, 4], vec![5, 6]], &[0.0, 0.0], &[], 0.0)
        .unwrap();

    model
        .ensure_prefix_cached_with_scales(&[1, 2], &[1.0, 1.0])
        .unwrap();
    let s_cancel = model
        .score_candidates_with_closure_and_scales(&[vec![3, 4], vec![5, 6]], &[1.0, 1.0], &[], 0.0)
        .unwrap();

    for (a, b) in s_base.iter().zip(&s_cancel) {
        assert!(
            (a - b).abs() < 2e-3,
            "canceling opposite LoRAs failed to cancel: base={a} cancel={b}"
        );
    }
}

#[test]
fn e2e_1518_metamorphic_ten_run_gpu_determinism_across_beam_and_hidden() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 2);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();

    let ref_emb = model.embed_tokens_f16(&[1, 5, 19, 63]).unwrap();
    let ref_hid = model.forward_hidden_sequence(&[1, 2, 3, 4]).unwrap();
    model.ensure_prefix_cached(&[1, 2]).unwrap();
    let root = model.root_beam_kv();
    let allowed = [3u32, 7, 11, 15, 19];
    let (ref_beam, _) = model
        .step_beams_gather_lps(&[&root], &[4], &allowed, false)
        .unwrap();

    for run in 0..10 {
        assert_eq!(
            model.embed_tokens_f16(&[1, 5, 19, 63]).unwrap(),
            ref_emb,
            "emb run {run}"
        );
        assert_eq!(
            model.forward_hidden_sequence(&[1, 2, 3, 4]).unwrap(),
            ref_hid,
            "hid run {run}"
        );
        let (beam, _) = model
            .step_beams_gather_lps(&[&root], &[4], &allowed, false)
            .unwrap();
        assert_eq!(beam, ref_beam, "beam run {run}");
    }
}

#[test]
fn e2e_1519_algebraic_bpe_roundtrip_and_pretokenize_concat_invariance() {
    let enc = build_gpt2_byte_encoder();
    let mut vocab = HashMap::new();
    for (b, &ch) in enc.iter().enumerate() {
        vocab.insert(ch.to_string(), b as u32);
    }
    vocab.insert("th".to_string(), 256);
    vocab.insert("the".to_string(), 257);
    let bpe = ByteLevelBpe::from_parts(vocab, "t h\nth e\n");

    let corpus = [
        "",
        " ",
        "   ",
        "\n\r\n\t",
        "the quick brown fox",
        "don't you're we've I'm he'll she'd it's",
        "你好，世界！2026年。",
        "日本語ひらがなカタカナ",
        "한국어 테스트",
        "café naïve résumé",
        "👨‍👩‍👧‍👦🦀🚀✨",
        "fn main() -> Result<(), Error> { Ok(()) }",
        "   leading and trailing   ",
        "1234567890",
        "!@#$%^&*()_+-=[]{}|;':\",./<>?",
    ];

    for text in corpus {
        let joined: String = pretokenize_qwen3(text).into_iter().collect();
        assert_eq!(
            joined, text,
            "pretokenize concat invariant failed for {text:?}"
        );

        let ids = bpe.encode_u32(text);
        let mut bytes = Vec::new();
        for id in ids {
            bytes.extend_from_slice(bpe.decode_id_bytes(id));
        }
        assert_eq!(
            String::from_utf8(bytes).unwrap(),
            text,
            "BPE roundtrip failed for {text:?}"
        );
    }
}

#[test]
fn e2e_1520_algebraic_lora_trainer_l2_weight_decay_shrinks_norm_and_monotonic_steps() {
    let dir = tempfile::tempdir().unwrap();
    let samples = syn_samples(12);

    let out_short = dir.path().join("short.safetensors");
    let out_no_wd = dir.path().join("no_wd.safetensors");
    let out_hi_wd = dir.path().join("hi_wd.safetensors");

    let st_short = train_bi12l_micro_lora_from_hidden(
        2,
        HIDDEN,
        &samples,
        &out_short,
        &MicroLoraTrainConfig {
            rank: 4,
            top_layers: 2,
            steps: 3,
            lr: 6e-3,
            weight_decay: 0.0,
            ..MicroLoraTrainConfig::default()
        },
        None,
    )
    .unwrap();
    let st_no_wd = train_bi12l_micro_lora_from_hidden(
        2,
        HIDDEN,
        &samples,
        &out_no_wd,
        &MicroLoraTrainConfig {
            rank: 4,
            top_layers: 2,
            steps: 30,
            lr: 6e-3,
            weight_decay: 0.0,
            ..MicroLoraTrainConfig::default()
        },
        None,
    )
    .unwrap();
    let st_hi_wd = train_bi12l_micro_lora_from_hidden(
        2,
        HIDDEN,
        &samples,
        &out_hi_wd,
        &MicroLoraTrainConfig {
            rank: 4,
            top_layers: 2,
            steps: 30,
            lr: 6e-3,
            weight_decay: 2.0,
            ..MicroLoraTrainConfig::default()
        },
        None,
    )
    .unwrap();

    assert!(st_no_wd.loss_after < st_short.loss_after);

    let names = [
        "model.layers.0.self_attn.o_proj.lora_A",
        "model.layers.0.self_attn.o_proj.lora_B",
        "model.layers.1.self_attn.o_proj.lora_A",
        "model.layers.1.self_attn.o_proj.lora_B",
    ];
    let frob_norm = |p: &Path| -> f32 {
        let map = load_optional_tensors_f32(p, &names).unwrap();
        map.values()
            .flat_map(|(_, vals)| vals.iter())
            .map(|x| x * x)
            .sum::<f32>()
            .sqrt()
    };
    let n_no_wd = frob_norm(&out_no_wd);
    let n_hi_wd = frob_norm(&out_hi_wd);
    assert!(
        n_hi_wd < n_no_wd,
        "higher L2 weight decay must shrink Frobenius norm: hi_wd={n_hi_wd} vs no_wd={n_no_wd}"
    );
    assert!(st_hi_wd.loss_after < st_hi_wd.loss_before);
}

// ============================================================================
// Axis H: Fault Injection, Corrupt Binaries/Files & Concurrency Torture
// (`E2E-1521`..`E2E-1536`, 16 tests)
// ============================================================================

#[test]
fn e2e_1521_truncated_and_corrupt_safetensors_headers_rejected_everywhere() {
    let dir = tempfile::tempdir().unwrap();
    let ctx = MetalContext::new().unwrap();
    let bad_payloads: &[(&str, &[u8])] = &[
        ("empty.safetensors", b""),
        ("short4.safetensors", b"\x04\x00\x00\x00"),
        (
            "huge_hdr.safetensors",
            b"\xFF\xFF\xFF\xFF\xFF\xFF\xFF\x7F{}",
        ),
        (
            "trunc_json.safetensors",
            b"\x10\x00\x00\x00\x00\x00\x00\x00{\"a\":{\"dtype\":",
        ),
    ];

    for (name, bytes) in bad_payloads {
        let p = dir.path().join(name);
        std::fs::write(&p, bytes).unwrap();
        assert!(load_optional_tensors_f32(&p, &["x"]).is_err(), "{name}");
        assert!(MetalSmartPunctHead::load_safetensors(&p).is_err(), "{name}");
        assert!(MetalLoraRouterHead::load_safetensors(&p).is_err(), "{name}");
        assert!(load_lora_adapter(&ctx, "bad", &p, 1).is_err(), "{name}");
    }
}

#[test]
fn e2e_1522_missing_required_tensors_in_qwen3_and_eagle_safetensors() {
    for drop_key in [
        "model.norm.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.embed_tokens.scales",
    ] {
        let dir = tempfile::tempdir().unwrap();
        let (cfg, mut tensors) = build_syn_qwen3_tensors(SynQwen3Opts::default());
        tensors.remove(drop_key);
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&cfg).unwrap(),
        )
        .unwrap();
        save_st(&dir.path().join("model.safetensors"), &tensors);
        assert!(
            MetalBi12lModel::load_dir(dir.path()).is_err(),
            "missing `{drop_key}` must fail load_dir"
        );
    }

    // Missing eagle.fc.weight
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    save_st(
        &dir.path().join("eagle_ghost.safetensors"),
        &BTreeMap::new(),
    );
    let model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    assert!(model.load_eagle_head(dir.path()).is_err());
}

#[test]
fn e2e_1523_mismatched_tensor_shapes_and_wrong_dtypes_rejected() {
    let ctx = MetalContext::new().unwrap();

    // 1. Wrong dtype on quantized weight (F32 instead of U32)
    {
        let dir = tempfile::tempdir().unwrap();
        let (cfg, mut tensors) = build_syn_qwen3_tensors(SynQwen3Opts::default());
        push_float(
            &mut tensors,
            "model.layers.0.self_attn.o_proj.weight",
            Dtype::F32,
            vec![HIDDEN, HIDDEN / 8],
            &vec![0.0; HIDDEN * (HIDDEN / 8)],
        );
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&cfg).unwrap(),
        )
        .unwrap();
        save_st(&dir.path().join("model.safetensors"), &tensors);
        assert!(load_qwen3_weights(&ctx, dir.path(), None).is_err());
    }

    // 2. Mismatched gate_proj vs up_proj shapes
    {
        let dir = tempfile::tempdir().unwrap();
        let (cfg, mut tensors) = build_syn_qwen3_tensors(SynQwen3Opts::default());
        push_quant_linear(
            &mut tensors,
            "model.layers.0.mlp.up_proj",
            INTER / 2,
            HIDDEN,
            4,
            99,
        );
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&cfg).unwrap(),
        )
        .unwrap();
        save_st(&dir.path().join("model.safetensors"), &tensors);
        assert!(load_qwen3_weights(&ctx, dir.path(), None).is_err());
    }

    // 3. Unsupported attention bias tensor present
    {
        let dir = tempfile::tempdir().unwrap();
        let (cfg, mut tensors) = build_syn_qwen3_tensors(SynQwen3Opts::default());
        push_f16(
            &mut tensors,
            "model.layers.0.self_attn.q_proj.bias",
            vec![HEADS * HEAD_DIM],
            vec![0.0; HEADS * HEAD_DIM],
        );
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&cfg).unwrap(),
        )
        .unwrap();
        save_st(&dir.path().join("model.safetensors"), &tensors);
        assert!(load_qwen3_weights(&ctx, dir.path(), None).is_err());
    }
}

#[test]
fn e2e_1524_unsupported_quant_bits_and_bf16_f32_overflow_rejected() {
    let ctx = MetalContext::new().unwrap();

    // Unsupported bit width (bits = 3)
    {
        let dir = tempfile::tempdir().unwrap();
        let (mut cfg, tensors) = build_syn_qwen3_tensors(SynQwen3Opts::default());
        cfg["quantization"]["bits"] = serde_json::json!(3);
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&cfg).unwrap(),
        )
        .unwrap();
        save_st(&dir.path().join("model.safetensors"), &tensors);
        assert!(load_qwen3_weights(&ctx, dir.path(), None).is_err());
    }

    // F32 -> FP16 overflow on norm weight (1e30 exceeds FP16 max 65504)
    {
        let dir = tempfile::tempdir().unwrap();
        let (cfg, mut tensors) = build_syn_qwen3_tensors(SynQwen3Opts::default());
        push_float(
            &mut tensors,
            "model.norm.weight",
            Dtype::F32,
            vec![HIDDEN],
            &vec![1e30_f32; HIDDEN],
        );
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&cfg).unwrap(),
        )
        .unwrap();
        save_st(&dir.path().join("model.safetensors"), &tensors);
        assert!(load_qwen3_weights(&ctx, dir.path(), None).is_err());
    }
}

#[test]
fn e2e_1525_lora_wrong_layer_depth_or_corrupt_rank_rejected_without_corrupting_model() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    model.ensure_prefix_cached(&[1, 2]).unwrap();
    let baseline = model
        .score_candidates_with_closure(&[vec![3, 4]], &[], 0.0)
        .unwrap();

    // 1. Out-of-bounds layer index only (layer 5 on 1-layer model -> 0 matching pairs -> Err)
    let deep_lora = dir.path().join("deep.safetensors");
    let mut deep_t = BTreeMap::new();
    push_f16(
        &mut deep_t,
        "model.layers.5.self_attn.o_proj.lora_A",
        vec![4, HIDDEN],
        vec![0.1; 4 * HIDDEN],
    );
    push_f16(
        &mut deep_t,
        "model.layers.5.self_attn.o_proj.lora_B",
        vec![HIDDEN, 4],
        vec![0.1; HIDDEN * 4],
    );
    save_st(&deep_lora, &deep_t);
    assert!(model.mount_lora_safetensors("deep", &deep_lora).is_err());

    // 2. Mismatched A/B rank
    let bad_rank = dir.path().join("bad_rank.safetensors");
    let mut t = BTreeMap::new();
    push_f16(
        &mut t,
        "model.layers.0.self_attn.o_proj.lora_A",
        vec![4, HIDDEN],
        vec![0.1; 4 * HIDDEN],
    );
    push_f16(
        &mut t,
        "model.layers.0.self_attn.o_proj.lora_B",
        vec![HIDDEN, 8],
        vec![0.1; HIDDEN * 8],
    );
    save_st(&bad_rank, &t);
    assert!(model.mount_lora_safetensors("bad_rank", &bad_rank).is_err());

    // Base model remains intact and unscathed.
    assert_eq!(model.lora_count(), 0);
    let after = model
        .score_candidates_with_closure(&[vec![3, 4]], &[], 0.0)
        .unwrap();
    assert_eq!(baseline, after);
}

#[test]
fn e2e_1526_nan_inf_inputs_in_smart_punct_and_lora_router_heads_safe() {
    let dir = tempfile::tempdir().unwrap();
    let sp_path = dir.path().join("sp.safetensors");
    let lr_path = dir.path().join("lr.safetensors");
    let _ = write_smart_punct(&sp_path, Dtype::F16, true);
    let _ = write_lora_router(&lr_path, Dtype::F16);

    let sp = MetalSmartPunctHead::load_safetensors(&sp_path).unwrap();
    let lr = MetalLoraRouterHead::load_safetensors(&lr_path).unwrap();

    for hostile_h in [
        vec![f32::NAN; HIDDEN],
        vec![f32::INFINITY; HIDDEN],
        vec![f32::NEG_INFINITY; HIDDEN],
        vec![0.1_f32; HIDDEN * 4], // Oversized input must never panic!
        Vec::new(),
    ] {
        let (cls, prob, cs) = sp.predict_with_codeswitch(&hostile_h);
        assert!(cls < 7);
        assert!(prob.is_finite());
        assert!(cs.unwrap().is_finite());
    }

    for hostile_emb in [
        vec![f16::NAN; HIDDEN],
        vec![f16::INFINITY; 2 * HIDDEN],
        Vec::new(),
    ] {
        let probs = lr.predict_from_embeddings(&hostile_emb, HIDDEN);
        assert!(probs.iter().all(|v| v.is_finite()));
    }
    assert_eq!(
        lr.predict_from_embeddings(&[f16::from_f32(1.0); 4], 0),
        [1.0, 0.0, 0.0]
    );
}

#[test]
fn e2e_1527_zero_length_and_oversized_token_sequences_safe_or_err() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut bi = MetalBi12lModel::load_dir(dir.path()).unwrap();

    assert!(bi.ensure_prefix_cached(&[]).is_ok());
    assert!(bi.embed_tokens_f16(&[]).unwrap().is_empty());
    assert!(bi.forward_hidden_sequence(&[]).unwrap().is_empty());
    assert!(
        bi.step_beams_gather_lps(&[], &[], &[], false)
            .unwrap()
            .0
            .is_empty()
    );

    let huge = vec![1u32; 300];
    assert!(bi.ensure_prefix_cached(&huge).is_err());
    assert!(bi.embed_tokens_f16(&huge).is_err());
    assert!(bi.forward_hidden_sequence(&huge).is_err());

    let mut causal = MetalCausalQwen3::load(dir.path(), 16).unwrap();
    let cap = causal.max_kv_slots();
    assert!(causal.forward_last_logits(&[], 0).is_err());
    assert!(causal.forward_last_logits(&vec![1; cap + 1], 0).is_err());
}

#[test]
fn e2e_1528_oob_token_ids_and_batch_mismatch_errors_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    write_syn_eagle_layers(dir.path(), 1);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    let eagle = model.load_eagle_head(dir.path()).unwrap();

    model.ensure_prefix_cached(&[1, 2]).unwrap();
    let root = model.root_beam_kv();

    // Mismatched parents vs next_tokens
    assert!(
        model
            .step_beams_gather_lps(&[&root], &[3, 4], &[5], false)
            .is_err()
    );
    // Gather width > MAX_GATHER_WIDTH (512)
    let too_wide: Vec<u32> = (0..520).map(|i| i % VOCAB as u32).collect();
    assert!(
        model
            .step_beams_gather_lps(&[&root], &[3], &too_wide, false)
            .is_err()
    );
    // Wrong hidden dimension for lm_head
    assert!(
        model
            .lm_head_top1_from_hidden(&[f16::from_f32(0.0); 16])
            .is_err()
    );
    // Invalid eagle draft args
    assert!(model.step_eagle_draft(&eagle, &[], &[], 0).is_err());
    assert!(
        model
            .step_eagle_draft(&eagle, &vec![f16::from_f32(0.0); HIDDEN], &[1], 256)
            .is_err()
    );
}

#[test]
fn e2e_1529_asr_undersized_mel_and_kv_overflow_errors_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_asr(dir.path());
    let mut asr = MetalQwen3Asr::load_from_dir(dir.path(), 64).unwrap();

    assert!(asr.encode_audio_f32(&[], 0, 0.0, None).is_err());
    assert!(asr.encode_audio_f32(&[0.0; 10], 24, 0.0, None).is_err());
    assert!(asr.prefill_text_only(&[]).is_err());
    assert!(asr.prefill_text_only(&[1; 1024]).is_err());
    assert!(asr.decode_step_with_biases(1, 1024, &[], false).is_err());
}

#[test]
fn e2e_1530_empty_and_malformed_bpe_vocab_and_merges_safe() {
    let empty_bpe = ByteLevelBpe::from_parts(HashMap::new(), "onlyone\n   \n#version: 0.2\n");
    assert!(empty_bpe.encode_u32("hello 你好").is_empty());
    assert!(empty_bpe.decode_id_bytes(0).is_empty());
    assert!(empty_bpe.encode_single_piece("a").is_none());

    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("vocab.json"), b"{broken json").unwrap();
    std::fs::write(dir.path().join("merges.txt"), "").unwrap();
    assert!(ByteLevelBpe::from_dir(dir.path()).is_err());
}

#[test]
fn e2e_1531_lora_trainer_nan_inf_mismatched_dims_and_bad_hyperparams_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("bad.safetensors");
    let valid = syn_samples(2);

    // NaN in hidden
    let mut nan_s = valid.clone();
    nan_s[0].hidden[0] = f32::NAN;
    assert!(
        train_bi12l_micro_lora_from_hidden(
            1,
            HIDDEN,
            &nan_s,
            &out,
            &MicroLoraTrainConfig::default(),
            None
        )
        .is_err()
    );

    // Inf in pos_embed
    let mut inf_s = valid.clone();
    inf_s[0].pos_embed[3] = f32::INFINITY;
    assert!(
        train_bi12l_micro_lora_from_hidden(
            1,
            HIDDEN,
            &inf_s,
            &out,
            &MicroLoraTrainConfig::default(),
            None
        )
        .is_err()
    );

    // Mismatched neg_embeds length & empty neg_embeds
    let mut short_neg = valid.clone();
    short_neg[0].neg_embeds[0].pop();
    assert!(
        train_bi12l_micro_lora_from_hidden(
            1,
            HIDDEN,
            &short_neg,
            &out,
            &MicroLoraTrainConfig::default(),
            None
        )
        .is_err()
    );
    let mut empty_neg = valid.clone();
    empty_neg[0].neg_embeds.clear();
    assert!(
        train_bi12l_micro_lora_from_hidden(
            1,
            HIDDEN,
            &empty_neg,
            &out,
            &MicroLoraTrainConfig::default(),
            None
        )
        .is_err()
    );

    // Bad hyperparameters (rank=0, negative lr, NaN lr, max_grad_norm=0)
    for bad_cfg in [
        MicroLoraTrainConfig {
            rank: 0,
            ..MicroLoraTrainConfig::default()
        },
        MicroLoraTrainConfig {
            lr: -1e-3,
            ..MicroLoraTrainConfig::default()
        },
        MicroLoraTrainConfig {
            lr: f32::NAN,
            ..MicroLoraTrainConfig::default()
        },
        MicroLoraTrainConfig {
            max_grad_norm: 0.0,
            ..MicroLoraTrainConfig::default()
        },
    ] {
        assert!(
            train_bi12l_micro_lora_from_hidden(1, HIDDEN, &valid, &out, &bad_cfg, None).is_err()
        );
    }
    assert!(!out.exists());
}

#[test]
fn e2e_1532_lora_trainer_on_metal_empty_or_single_token_sequences_rejected() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    let out = dir.path().join("no_samples.safetensors");

    assert!(
        train_bi12l_micro_lora_on_metal(
            &mut model,
            &[],
            &out,
            &MicroLoraTrainConfig::default(),
            None
        )
        .is_err()
    );
    assert!(
        train_bi12l_micro_lora_on_metal(
            &mut model,
            &[vec![1], vec![2]],
            &out,
            &MicroLoraTrainConfig::default(),
            None
        )
        .is_err()
    );
    assert!(!out.exists());
}

#[test]
fn e2e_1533_buffer_private_host_access_and_overflow_bounds_rejected() {
    let ctx = MetalContext::new().unwrap();
    let mut priv_buf = ctx.alloc_buffer(256, StorageMode::Private).unwrap();
    assert!(priv_buf.write_bytes(0, &[1, 2, 3]).is_err());
    assert!(priv_buf.write_slice(&[1u32, 2]).is_err());
    assert!(priv_buf.read_vec::<u8>(4).is_err());

    let mut shared = ctx.alloc_buffer(64, StorageMode::Shared).unwrap();
    assert!(shared.write_bytes(usize::MAX, &[1]).is_err());
    assert!(shared.write_bytes(60, &[1, 2, 3, 4, 5]).is_err());
    assert!(shared.read_vec::<u32>(usize::MAX / 2).is_err());
    assert!(shared.slice(60, 8).is_err());

    let mut batch = ctx.begin_batch().unwrap();
    let too_big = [0u8; 4097];
    assert!(batch.set_bytes(0, &too_big).is_err());
}

#[test]
fn e2e_1534_beam_kv_pool_exhaustion_returns_err_and_recovers_after_reset() {
    let dir = tempfile::tempdir().unwrap();
    write_syn_qwen3(dir.path(), 1);
    let mut model = MetalBi12lModel::load_dir(dir.path()).unwrap();
    model.ensure_prefix_cached(&[1, 2]).unwrap();

    let root = model.root_beam_kv();
    let parents: Vec<&chime_metal::MetalBeamKv> = vec![&root; 64];
    let toks = vec![3u32; 64];
    let mut exhausted = false;
    for _ in 0..20 {
        if model
            .step_beams_gather_lps(&parents, &toks, &[4], true)
            .is_err()
        {
            exhausted = true;
            break;
        }
    }
    assert!(exhausted, "expected paged KV pool exhaustion error");

    // Resetting beam pool immediately recovers clean capacity.
    model.reset_beam_pool();
    assert!(model.free_beam_slots() >= 1000);
    let (lps, children) = model
        .step_beams_gather_lps(&[&root], &[3], &[4, 5], true)
        .unwrap();
    assert_eq!(lps.len(), 2);
    assert_eq!(children.len(), 1);
}

#[test]
fn e2e_1535_four_thread_concurrent_metal_bi12l_inference_safety() {
    let dir = Arc::new(tempfile::tempdir().unwrap());
    write_syn_qwen3(dir.path(), 2);

    let mut handles = Vec::new();
    for _ in 0..4usize {
        let d = Arc::clone(&dir);
        handles.push(thread::spawn(move || {
            let mut model = MetalBi12lModel::load_dir(d.path()).unwrap();
            model.ensure_prefix_cached(&[1, 2, 3]).unwrap();
            let mut last = Vec::new();
            for _ in 0..8 {
                let s = model
                    .score_candidates_with_closure(&[vec![4, 5], vec![6, 7]], &[0], 0.25)
                    .unwrap();
                let h = model.forward_hidden_sequence(&[1, 2, 3]).unwrap();
                assert_eq!(h.len(), 3 * HIDDEN);
                assert!(s.iter().all(|v| v.is_finite()));
                last = s;
            }
            last
        }));
    }

    let results: Vec<Vec<f32>> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    for r in &results[1..] {
        assert_eq!(
            r, &results[0],
            "concurrent Metal GPU threads must match identically"
        );
    }
}

#[test]
fn e2e_1536_four_thread_concurrent_bpe_heads_and_micro_lora_trainer_safety() {
    let dir = Arc::new(tempfile::tempdir().unwrap());
    let sp_path = dir.path().join("sp.safetensors");
    let lr_path = dir.path().join("lr.safetensors");
    let _ = write_smart_punct(&sp_path, Dtype::F16, true);
    let _ = write_lora_router(&lr_path, Dtype::F16);

    let enc = build_gpt2_byte_encoder();
    let mut vocab = HashMap::new();
    for (b, &ch) in enc.iter().enumerate() {
        vocab.insert(ch.to_string(), b as u32);
    }
    let bpe = Arc::new(ByteLevelBpe::from_parts(vocab, ""));
    let sp = Arc::new(MetalSmartPunctHead::load_safetensors(&sp_path).unwrap());
    let lr = Arc::new(MetalLoraRouterHead::load_safetensors(&lr_path).unwrap());
    let samples = Arc::new(syn_samples(6));

    let mut handles = Vec::new();
    for tid in 0..4usize {
        let d = Arc::clone(&dir);
        let bpe = Arc::clone(&bpe);
        let sp = Arc::clone(&sp);
        let lr = Arc::clone(&lr);
        let samples = Arc::clone(&samples);
        handles.push(thread::spawn(move || {
            let ids = bpe.encode_u32("并发测试 Concurrent 2026🦀");
            assert!(!ids.is_empty());
            let (cls, prob, cs) = sp.predict_with_codeswitch(&vec![0.15; HIDDEN]);
            assert!(cls < 7 && prob.is_finite() && cs.unwrap().is_finite());
            let probs = lr.predict_from_embeddings(&vec![f16::from_f32(0.2); 2 * HIDDEN], HIDDEN);
            assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-4);

            let out = d.path().join(format!("thread_{tid}.safetensors"));
            let stats = train_bi12l_micro_lora_from_hidden(
                2,
                HIDDEN,
                &samples,
                &out,
                &MicroLoraTrainConfig {
                    steps: 10,
                    lr: 6e-3,
                    ..MicroLoraTrainConfig::default()
                },
                None,
            )
            .unwrap();
            assert!(stats.loss_after < stats.loss_before && out.is_file());
            (cls, stats.steps_run)
        }));
    }

    let results: Vec<(usize, usize)> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    assert!(results.iter().all(|&r| r == results[0]));
}
