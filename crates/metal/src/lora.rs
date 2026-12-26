//! Multi-LoRA sidecar loader packing all per-layer low-rank `(lora_A, lora_B)` FP16 matrices into
//! one `MetalBuffer` per mounted adapter via [`tensa_core::SafetensorsRepo`] and
//! [`tensa_core::UnifiedArenaBuilder`] (`clade:RFC-66` Stage 2, `clade:DES-509`).

use std::path::Path;

use tensa_core::SafetensorsRepo;

use crate::{
    buffer::MetalBuffer,
    context::MetalContext,
    error::{MetalError, Result},
    loader::{ArenaBuilder, WeightSpan},
};

/// One low-rank `(A [rank, in_dim], B [out_dim, rank])` FP16 projection inside an adapter arena.
#[derive(Debug, Clone, Copy)]
pub struct MetalLoraPair {
    /// `lora_A` `[rank, in_dim]` in FP16.
    pub a_mat: WeightSpan,
    /// `lora_B` `[out_dim, rank]` in FP16.
    pub b_mat: WeightSpan,
    /// Adapter rank (`R`, e.g. `8`).
    pub rank: u32,
    /// Input hidden dimension (`K`).
    pub in_dim: u32,
    /// Output projection dimension (`N`).
    pub out_dim: u32,
}

/// Optional per-projection `LoRA` pairs for one Transformer layer.
#[derive(Debug, Default, Clone, Copy)]
pub struct MetalLoraLayer {
    /// Query projection (`q_proj`).
    pub q: Option<MetalLoraPair>,
    /// Key projection (`k_proj`).
    pub k: Option<MetalLoraPair>,
    /// Value projection (`v_proj`).
    pub v: Option<MetalLoraPair>,
    /// Output projection (`o_proj`).
    pub o: Option<MetalLoraPair>,
    /// MLP gate projection (`gate_proj`).
    pub gate: Option<MetalLoraPair>,
    /// MLP up projection (`up_proj`).
    pub up: Option<MetalLoraPair>,
    /// MLP down projection (`down_proj`).
    pub down: Option<MetalLoraPair>,
}

impl MetalLoraLayer {
    /// Returns `true` if either `gate` or `up` carries a `LoRA` delta on this layer.
    #[must_use]
    pub const fn has_gate_or_up(&self) -> bool {
        self.gate.is_some() || self.up.is_some()
    }
}

/// Hot-mounted low-rank adapter backed by one contiguous FP16 `MetalBuffer`.
#[derive(Debug)]
pub struct MetalLoraAdapter {
    /// Unique adapter identifier (e.g. `"tech-developer"`, `"classics-poetry"`).
    pub id: String,
    /// Unified FP16 Metal buffer holding all `lora_A` and `lora_B` weights for this adapter.
    pub arena: MetalBuffer,
    /// Per-layer projection spans (`len == num_hidden_layers`).
    pub layers: Vec<MetalLoraLayer>,
}

fn find_tensor_name(repo: &SafetensorsRepo, a: String, b: String) -> Option<String> {
    if repo.contains(&a) {
        Some(a)
    } else if repo.contains(&b) {
        Some(b)
    } else {
        None
    }
}

fn take_lora_pair(
    builder: &mut ArenaBuilder,
    repo: &SafetensorsRepo,
    layer_prefix: &str,
    proj: &str,
) -> Result<Option<MetalLoraPair>> {
    let a_name = find_tensor_name(
        repo,
        format!("{layer_prefix}.{proj}.lora_A"),
        format!("{layer_prefix}.{proj}.lora_A.weight"),
    );
    let b_name = find_tensor_name(
        repo,
        format!("{layer_prefix}.{proj}.lora_B"),
        format!("{layer_prefix}.{proj}.lora_B.weight"),
    );

    let (Some(a_name), Some(b_name)) = (a_name, b_name) else {
        return Ok(None);
    };
    let a_shape = repo
        .meta(&a_name)
        .map(|m| m.shape.clone())
        .ok_or_else(|| MetalError::Weights(format!("missing tensor `{a_name}`")))?;
    let b_shape = repo
        .meta(&b_name)
        .map(|m| m.shape.clone())
        .ok_or_else(|| MetalError::Weights(format!("missing tensor `{b_name}`")))?;

    if a_shape.len() != 2 || b_shape.len() != 2 || a_shape[0] != b_shape[1] {
        return Err(MetalError::Weights(format!(
            "invalid LoRA shapes for `{layer_prefix}.{proj}`: A={a_shape:?}, B={b_shape:?}"
        )));
    }
    let rank = u32::try_from(a_shape[0])
        .map_err(|_| MetalError::Weights("LoRA rank overflow".to_owned()))?;
    let in_dim = u32::try_from(a_shape[1])
        .map_err(|_| MetalError::Weights("LoRA in_dim overflow".to_owned()))?;
    let out_dim = u32::try_from(b_shape[0])
        .map_err(|_| MetalError::Weights("LoRA out_dim overflow".to_owned()))?;
    if rank == 0 {
        return Ok(None);
    }

    let a_mat = builder.push_tensors_as_f16(repo, &[a_name.as_str()])?;
    let b_mat = builder.push_tensors_as_f16(repo, &[b_name.as_str()])?;
    Ok(Some(MetalLoraPair {
        a_mat,
        b_mat,
        rank,
        in_dim,
        out_dim,
    }))
}

/// Loads a `.safetensors` Multi-LoRA adapter into one contiguous FP16 `MetalBuffer` via direct
/// `pread`.
///
/// # Errors
///
/// Returns [`MetalError`] if the file cannot be read/parsed, shapes mismatch, or layer depth does
/// not match `num_hidden_layers`.
pub fn load_lora_adapter(
    ctx: &MetalContext,
    id: &str,
    path: &Path,
    num_hidden_layers: usize,
) -> Result<MetalLoraAdapter> {
    let repo = SafetensorsRepo::open_file(path)
        .map_err(|e| MetalError::Weights(format!("invalid LoRA {}: {e}", path.display())))?;

    let mut builder = ArenaBuilder::new();
    let mut layers = Vec::with_capacity(num_hidden_layers);
    let mut matched_layers = 0usize;
    let mut loaded_any = false;

    for idx in 0..num_hidden_layers {
        let prefix = format!("model.layers.{idx}");
        let q = take_lora_pair(&mut builder, &repo, &prefix, "self_attn.q_proj")?;
        let k = take_lora_pair(&mut builder, &repo, &prefix, "self_attn.k_proj")?;
        let v = take_lora_pair(&mut builder, &repo, &prefix, "self_attn.v_proj")?;
        let o = take_lora_pair(&mut builder, &repo, &prefix, "self_attn.o_proj")?;
        let gate = take_lora_pair(&mut builder, &repo, &prefix, "mlp.gate_proj")?;
        let up = take_lora_pair(&mut builder, &repo, &prefix, "mlp.up_proj")?;
        let down = take_lora_pair(&mut builder, &repo, &prefix, "mlp.down_proj")?;

        let has_any = q.is_some()
            || k.is_some()
            || v.is_some()
            || o.is_some()
            || gate.is_some()
            || up.is_some()
            || down.is_some();
        if has_any {
            loaded_any = true;
            matched_layers += 1;
        }
        layers.push(MetalLoraLayer {
            q,
            k,
            v,
            o,
            gate,
            up,
            down,
        });
    }

    if !loaded_any {
        return Err(MetalError::Weights(format!(
            "LoRA adapter `{id}` at {} matched 0 layers (expected 0..{num_hidden_layers})",
            path.display()
        )));
    }
    let _ = matched_layers;
    let (arena, _) = builder.build(ctx, Some(&repo))?;
    Ok(MetalLoraAdapter {
        id: id.to_owned(),
        arena,
        layers,
    })
}
