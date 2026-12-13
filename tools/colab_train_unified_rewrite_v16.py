#!/usr/bin/env python3
"""
Chime `clade:RFC-112`: `Rewrite-LoRA v16` Training on Colab GPU (Warm-Start from `golden_base` `v15`).

Adds universal Chinese/bilingual spoken-number ITN (ordinals like `第三十七个 -> 第37个`,
digit-by-digit strings `四零二 -> 402`, exact multi-digit quantities `一万零三十五 -> 10035`,
`万/亿` shorthand `三万五 -> 3.5万`, dates/clock minutes/decimals/percentages) while preserving
casual single-char everyday numerals, idioms, lexicalized terms (`第一性原理`, `第一时间`,
`三言两语`, `十分`, `万一`), proper nouns, and approximations — AND preserving 100% of `v13`,
`v14`, and `v15` capabilities (open-domain homophone rescue, swallowed-syllable restoration,
anti-deletion, `CANCEL`, `REPLACE`, `[HISTORY]`, and ~22 ms 1-token `KEEP` early-exit).

Usage:
  python3 tools/colab_train_unified_rewrite_v16.py --smoke-test
  python3 tools/colab_train_unified_rewrite_v16.py --out-dir /content/out_rewrite_v16 --hf-repo mlpupil/chime-models
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import pathlib
import random
import shutil
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F

for _p in (str(pathlib.Path(__file__).resolve().parent), "/content"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from batch_label_v13_claude_haiku import format_v13_input  # noqa: E402
from colab_train_unified_rewrite_v13 import (  # noqa: E402
    attach_quant_parity_lora,
    build_lora_soup,
    build_qwen3_chatml,
    compute_response_logp,
    compute_weighted_dpo_loss,
    export_clean_lora_safetensors,
    load_bit_exact_mlx_4bit_student,
    load_warm_start_lora,
    run_smoke_test as v13_smoke_test,
    tokenize_sft_example,
    write_progress,
)
from colab_train_unified_rewrite_v14 import (  # noqa: E402
    build_targeted_contrastive_boost,
    ensure_v14_delta_files,
)
from colab_train_unified_rewrite_v15 import (  # noqa: E402
    V15_DPO_WEIGHTS,
    build_v15_r2_precision_boost,
    make_clean_keep_mirrors,
)
from gpu_synth_rewrite_v15 import (  # noqa: E402
    VOICE_UNIFIED_POLISH_V15_INSTRUCTION,
    violates_heldout_leakage,
)
from synth_rewrite_v16_numeric import (  # noqa: E402
    VOICE_UNIFIED_POLISH_V16_INSTRUCTION,
    contains_candidate_spoken_chinese_number,
    load_v16_heldout_guard,
    synthesize_v16_numeric_dataset,
)

V16_DPO_WEIGHTS: Dict[str, float] = {
    **V15_DPO_WEIGHTS,
    "numeric_over_itn": 5.5,
    "missed_numeric_itn": 5.0,
    "numeric_carry_error": 5.0,
    "numeric_clean_keep_mirror": 3.5,
}


def extract_raw_from_formatted_input(inp: str) -> str:
    marker = "[RAW]"
    idx = inp.rfind(marker)
    if idx >= 0:
        return inp[idx + len(marker) :].strip()
    return inp.strip()


def is_conflicting_legacy_keep(row: Dict[str, Any], target_key: str) -> bool:
    """Filters legacy v13/v14/v15 `KEEP` rows whose `[RAW]` contains multi-digit Chinese numerals
    that v16 Rule 6 now converts to Arabic numerals, preventing contradictory supervision."""
    if str(row.get(target_key, "")).strip() != "KEEP":
        return False
    raw = extract_raw_from_formatted_input(str(row.get("input", "")))
    return contains_candidate_spoken_chinese_number(raw)


def harmonize_v16_instruction(row: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
    instr = str(row.get("instruction", ""))
    if not instr.startswith("Polish this speech recognition"):
        return row
    out = dict(row)
    out["instruction"] = VOICE_UNIFIED_POLISH_V16_INSTRUCTION if rng.random() < 0.92 else VOICE_UNIFIED_POLISH_V15_INSTRUCTION
    return out


def ensure_v16_assets(
    work_dir: pathlib.Path,
    v14_delta_dir: pathlib.Path,
    v15_clean_dir: pathlib.Path,
    warm_start_lora: pathlib.Path,
    hf_repo: str = "mlpupil/chime-models",
) -> Dict[str, pathlib.Path]:
    """Downloads cached v13/v14/v15 replay datasets + golden_base v15 LoRA from HuggingFace Hub."""
    from huggingface_hub import hf_hub_download

    work_dir.mkdir(parents=True, exist_ok=True)
    v15_clean_dir.mkdir(parents=True, exist_ok=True)
    ensure_v14_delta_files(v14_delta_dir, hf_repo=hf_repo)

    targets = {
        "v13_sft": (work_dir / "v13_sft_train.jsonl", "voice/datasets/v13_unified_replay/v13_sft_train.jsonl"),
        "v13_dpo": (work_dir / "v13_dpo_pairs.jsonl", "voice/datasets/v13_unified_replay/v13_dpo_pairs.jsonl"),
        "v15_sft": (v15_clean_dir / "v15_clean_sft_train.jsonl", "voice/datasets/v15_open_homophone_clean/v15_clean_sft_train.jsonl"),
        "v15_val": (v15_clean_dir / "v15_clean_sft_val.jsonl", "voice/datasets/v15_open_homophone_clean/v15_clean_sft_val.jsonl"),
        "v15_dpo": (v15_clean_dir / "v15_clean_dpo_pairs.jsonl", "voice/datasets/v15_open_homophone_clean/v15_clean_dpo_pairs.jsonl"),
    }
    paths: Dict[str, pathlib.Path] = {}
    for key, (dst, hf_path) in targets.items():
        if not dst.is_file():
            print(f"[HF Fetch] Downloading {hf_repo}:{hf_path} ...", flush=True)
            cached = hf_hub_download(repo_id=hf_repo, filename=hf_path, repo_type="model")
            shutil.copy2(cached, dst)
        paths[key] = dst

    if not warm_start_lora.is_file():
        warm_start_lora.parent.mkdir(parents=True, exist_ok=True)
        print(f"[HF Fetch] Downloading golden_base v15 LoRA from {hf_repo} ...", flush=True)
        cached = hf_hub_download(
            repo_id=hf_repo,
            filename="rewrite/qwen3_17b_rewrite_r16_v15/rewrite_lora.safetensors",
            repo_type="model",
        )
        shutil.copy2(cached, warm_start_lora)

    return paths


def stamp_v16_config(out_dir: pathlib.Path, extra: Optional[Dict[str, Any]] = None) -> None:
    cfg_p = out_dir / "rewrite_lora_config.json"
    cfg = json.loads(cfg_p.read_text("utf-8"))
    cfg["version"] = "v16"
    cfg["supports_open_homophone_rescue"] = True
    cfg["supports_general_numeric_itn"] = True
    cfg["keep_early_exit_margin"] = 6.0
    if extra:
        cfg.update(extra)
    cfg_p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def run_smoke_test() -> None:
    """Gate 3 mandatory local CPU smoke test (< 8s)."""
    v13_smoke_test()
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    hom_bench = repo_root / "benchmarks" / "voice_homophone_open_domain.json"
    num_bench = repo_root / "benchmarks" / "voice_numeric_itn_open_domain.json"
    train_v16, val_v16, dpo_v16, summary = synthesize_v16_numeric_dataset(
        seed=20261216,
        total_pos=2600,
        total_neg=2000,
        homophone_bench=hom_bench,
        numeric_bench=num_bench,
    )
    assert len(train_v16) >= 3800 and len(val_v16) >= 160 and len(dpo_v16) >= 3500
    assert is_conflicting_legacy_keep(
        {"input": format_v13_input("这是第三十七个问题。", []), "output": "KEEP"}, "output"
    )
    assert not is_conflicting_legacy_keep(
        {"input": format_v13_input("今天下午三点在二号会议室开会。", []), "output": "KEEP"}, "output"
    )
    print(f"[v16 SMOKE PASS] Gate 3 passed | {json.dumps(summary, ensure_ascii=False)}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Rewrite-LoRA v16 (Universal Chinese Spoken-Number ITN + v15 Homophone Rescue)")
    ap.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("/content/v16_work"))
    ap.add_argument("--v14-delta-dir", type=pathlib.Path, default=pathlib.Path("/content/qwen4_v34_data"))
    ap.add_argument("--v15-clean-dir", type=pathlib.Path, default=pathlib.Path("/content/v15_open_homophone_clean"))
    ap.add_argument("--warm-start-lora", type=pathlib.Path, default=pathlib.Path("/content/rewrite_lora_v15.safetensors"))
    ap.add_argument("--homophone-bench", type=pathlib.Path, default=pathlib.Path("/content/voice_homophone_open_domain.json"))
    ap.add_argument("--numeric-bench", type=pathlib.Path, default=pathlib.Path("/content/voice_numeric_itn_open_domain.json"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/content/out_rewrite_v16"))
    ap.add_argument("--mlx-base-repo", type=str, default="mlx-community/Qwen3-1.7B-4bit")
    ap.add_argument("--hf-repo", type=str, default="mlpupil/chime-models")
    ap.add_argument("--max-sft-steps", type=int, default=650)
    ap.add_argument("--dpo-steps", type=int, default=250)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--lr-sft", type=float, default=2.8e-5)
    ap.add_argument("--lr-dpo", type=float, default=6.5e-6)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    assert torch.cuda.is_available(), "CUDA GPU required"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    rng = random.Random(20261217)

    from transformers import AutoTokenizer

    paths = ensure_v16_assets(
        args.work_dir, args.v14_delta_dir, args.v15_clean_dir, args.warm_start_lora, hf_repo=args.hf_repo
    )
    hom_bench = args.homophone_bench if args.homophone_bench.is_file() else (
        pathlib.Path(__file__).resolve().parent.parent / "benchmarks" / "voice_homophone_open_domain.json"
    )
    num_bench = args.numeric_bench if args.numeric_bench.is_file() else (
        pathlib.Path(__file__).resolve().parent.parent / "benchmarks" / "voice_numeric_itn_open_domain.json"
    )
    banned_spans, banned_ngrams = load_v16_heldout_guard(hom_bench, num_bench)

    # 1. Synthesize zero-leakage v16 numeric ITN SFT + DPO
    v16_sft_train, v16_sft_val, v16_dpo, v16_summary = synthesize_v16_numeric_dataset(
        seed=20261216,
        total_pos=2600,
        total_neg=2000,
        homophone_bench=hom_bench,
        numeric_bench=num_bench,
    )
    print(f"[v16 Numeric Data Ready] {json.dumps(v16_summary, ensure_ascii=False)}", flush=True)

    # 2. Load canonical multi-task replay (v13 + v14 + v15) and drop only conflicting legacy KEEP rows
    v13_sft_all = [json.loads(ln) for ln in paths["v13_sft"].read_text("utf-8").splitlines() if ln.strip()]
    v13_dpo_all = [json.loads(ln) for ln in paths["v13_dpo"].read_text("utf-8").splitlines() if ln.strip()]
    v14_sft_all = [json.loads(ln) for ln in (args.v14_delta_dir / "v14_delta_sft_train.jsonl").read_text("utf-8").splitlines() if ln.strip()]
    v14_val = [json.loads(ln) for ln in (args.v14_delta_dir / "v14_delta_sft_val.jsonl").read_text("utf-8").splitlines() if ln.strip()]
    v14_dpo_all = [json.loads(ln) for ln in (args.v14_delta_dir / "v14_delta_dpo_pairs.jsonl").read_text("utf-8").splitlines() if ln.strip()]
    v15_sft_all = [json.loads(ln) for ln in paths["v15_sft"].read_text("utf-8").splitlines() if ln.strip()]
    v15_val = [json.loads(ln) for ln in paths["v15_val"].read_text("utf-8").splitlines() if ln.strip()]
    v15_dpo_all = [json.loads(ln) for ln in paths["v15_dpo"].read_text("utf-8").splitlines() if ln.strip()]

    v13_sft = [r for r in v13_sft_all if not is_conflicting_legacy_keep(r, "output")]
    v14_sft = [r for r in v14_sft_all if not is_conflicting_legacy_keep(r, "output")]
    v15_sft = [r for r in v15_sft_all if not is_conflicting_legacy_keep(r, "output")]
    v13_dpo = [d for d in v13_dpo_all if not is_conflicting_legacy_keep(d, "chosen")]
    v14_dpo = [d for d in v14_dpo_all if not is_conflicting_legacy_keep(d, "chosen")]
    v15_dpo = [d for d in v15_dpo_all if not is_conflicting_legacy_keep(d, "chosen")]

    v14_boost_sft, v14_boost_dpo = build_targeted_contrastive_boost(rng)
    v15_boost_sft, v15_boost_dpo = build_v15_r2_precision_boost(rng, banned_spans, banned_ngrams)
    v15_boost_sft = [r for r in v15_boost_sft if not is_conflicting_legacy_keep(r, "output")]
    v15_boost_dpo = [d for d in v15_boost_dpo if not is_conflicting_legacy_keep(d, "chosen")]
    keep_mirror_sft, keep_mirror_dpo = make_clean_keep_mirrors(v15_sft, rng, max_count=1400)
    keep_mirror_sft = [r for r in keep_mirror_sft if not is_conflicting_legacy_keep(r, "output")]
    keep_mirror_dpo = [d for d in keep_mirror_dpo if not is_conflicting_legacy_keep(d, "chosen")]

    # Gate 0 leakage assertion on v16 + v15_boost
    for tag, dataset in (("v16_sft", v16_sft_train), ("v15_boost", v15_boost_sft)):
        leaked = sum(
            1 for r in dataset
            if violates_heldout_leakage(r["input"], banned_spans, banned_ngrams)
            or violates_heldout_leakage(r["output"], banned_spans, banned_ngrams)
        )
        assert leaked == 0, f"Gate 0 FAIL: {tag} has {leaked} held-out leakage rows!"

    v13_non_unified = [r for r in v13_sft if not str(r.get("instruction", "")).startswith("Polish this speech recognition")]
    v13_unified = [r for r in v13_sft if str(r.get("instruction", "")).startswith("Polish this speech recognition")]
    v13_cancel = [r for r in v13_unified if str(r.get("output", "")).strip() == "CANCEL"]
    v13_replace = [r for r in v13_unified if str(r.get("output", "")).strip().startswith("REPLACE:")]
    assert len(v13_non_unified) >= 500 and len(v13_cancel) >= 20 and len(v15_sft) >= 1800

    # Balanced multi-task SFT mix (v16 numeric 2x + full v13/v14/v15 replay + 8x CANCEL)
    sft_raw = (
        v13_non_unified
        + v13_unified
        + (v13_cancel * 8)
        + (v13_replace * 2)
        + v14_sft
        + (v14_boost_sft * 2)
        + v15_sft
        + keep_mirror_sft
        + (v15_boost_sft * 3)
        + (v16_sft_train * 2)
    )
    val_inputs = {r["input"] for r in v14_val} | {r["input"] for r in v15_val} | {r["input"] for r in v16_sft_val}
    sft_rows = [harmonize_v16_instruction(r, rng) for r in sft_raw if r["input"] not in val_inputs]
    rng.shuffle(sft_rows)

    # Strictly structured 1000-pair DPO pool (50% edit/cancel vs 50% KEEP, explicit quotas!)
    cancel_dpo: List[Dict[str, Any]] = [
        {
            "instruction": VOICE_UNIFIED_POLISH_V16_INSTRUCTION,
            "input": r["input"],
            "chosen": "CANCEL",
            "rejected": "KEEP",
            "neg_kind": "missed_cancel",
        }
        for r in v13_cancel
    ]
    v16_missed_dpo = [d for d in v16_dpo if d["neg_kind"] == "missed_numeric_itn"]
    v16_carry_dpo = [d for d in v16_dpo if d["neg_kind"] == "numeric_carry_error"]
    v16_over_keep = [d for d in v16_dpo if d["neg_kind"] == "numeric_over_itn"]
    v16_mirror_keep = [d for d in v16_dpo if d["neg_kind"] == "numeric_clean_keep_mirror"]

    v15_dpo_clean = [harmonize_v16_instruction(d, rng) for d in v15_dpo if d["input"] not in val_inputs]
    v15_boost_dpo_h = [harmonize_v16_instruction(d, rng) for d in v15_boost_dpo if d["input"] not in val_inputs]
    legacy_dpo = [
        harmonize_v16_instruction(d, rng)
        for d in (v14_dpo + v14_boost_dpo + v13_dpo)
        if d["input"] not in val_inputs
    ]

    v15_edit = [d for d in (v15_boost_dpo_h + v15_dpo_clean) if not str(d.get("chosen", "")).strip().startswith("KEEP")]
    v15_keep = [d for d in (v15_boost_dpo_h + v15_dpo_clean) if str(d.get("chosen", "")).strip().startswith("KEEP")]
    leg_edit = [d for d in legacy_dpo if not str(d.get("chosen", "")).strip().startswith("KEEP")]
    leg_keep = [d for d in legacy_dpo if str(d.get("chosen", "")).strip().startswith("KEEP")]

    for lst in (cancel_dpo, v16_missed_dpo, v16_carry_dpo, v16_over_keep, v16_mirror_keep, v15_edit, v15_keep, leg_edit, leg_keep, keep_mirror_dpo):
        rng.shuffle(lst)

    n_total_dpo = args.dpo_steps * 4  # 1000 pairs
    dpo_edit_pool = (
        cancel_dpo[:40]
        + v16_missed_dpo[:180]
        + v16_carry_dpo[:60]
        + v15_edit[:140]
        + leg_edit[:80]
    )
    dpo_keep_pool = (
        v16_over_keep[:200]
        + v16_mirror_keep[:60]
        + v15_keep[:140]
        + leg_keep[:70]
        + keep_mirror_dpo[:30]
    )
    dpo_rows = (dpo_edit_pool + dpo_keep_pool)[:n_total_dpo]
    rng.shuffle(dpo_rows)

    n_keep_sft = sum(1 for r in sft_rows if str(r.get("output", "")).strip() == "KEEP")
    print(
        f"[Gate 0 PASS] v16 sft={len(sft_rows)} (keep_rows={n_keep_sft}, v16_train={len(v16_sft_train)}x2, "
        f"cancel={len(v13_cancel)}x9) | dpo={len(dpo_rows)} kinds={dict(Counter(r.get('neg_kind', 'unk') for r in dpo_rows))}",
        flush=True,
    )

    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model, snap, _ = load_bit_exact_mlx_4bit_student(args.mlx_base_repo, device, model_dtype=amp_dtype)
    tok = AutoTokenizer.from_pretrained(str(snap), trust_remote_code=False)
    eos_id = tok.convert_tokens_to_ids("<|im_end|>") or tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    attached = attach_quant_parity_lora(model, rank=args.rank, alpha=args.alpha, group_size=64, already_quantized=True)
    assert attached == 112
    load_warm_start_lora(model, args.warm_start_lora, device)

    sft_enc = [
        item for r in sft_rows
        if (item := tokenize_sft_example(tok, build_qwen3_chatml(r["input"], r["instruction"]), r["output"], eos_id, max_len=args.max_seq_len)) is not None
    ]
    v16_val_enc = [
        item for r in v16_sft_val[:160]
        if (item := tokenize_sft_example(tok, build_qwen3_chatml(r["input"], r["instruction"]), r["output"], eos_id, max_len=args.max_seq_len)) is not None
    ]
    v15_val_enc = [
        item for r in v15_val[:120]
        if (item := tokenize_sft_example(tok, build_qwen3_chatml(r["input"], VOICE_UNIFIED_POLISH_V16_INSTRUCTION), r["output"], eos_id, max_len=args.max_seq_len)) is not None
    ]

    def collate_padded(batch: List[Tuple[List[int], List[int]]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mx_l = max(len(x[0]) for x in batch)
        ids = torch.full((len(batch), mx_l), pad_id, dtype=torch.long, device=device)
        lbs = torch.full((len(batch), mx_l), -100, dtype=torch.long, device=device)
        att = torch.zeros((len(batch), mx_l), dtype=torch.long, device=device)
        for bi, (inp, lab) in enumerate(batch):
            n = len(inp)
            ids[bi, :n] = torch.tensor(inp, dtype=torch.long, device=device)
            lbs[bi, :n] = torch.tensor(lab, dtype=torch.long, device=device)
            att[bi, :n] = 1
        return ids, lbs, att

    def eval_nll(enc: List[Tuple[List[int], List[int]]]) -> float:
        model.eval()
        losses: List[float] = []
        with torch.no_grad():
            for i in range(0, len(enc), 8):
                ids, lbs, att = collate_padded(enc[i : i + 8])
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out = model(input_ids=ids, attention_mask=att)
                    ls = F.cross_entropy(
                        out.logits[:, :-1, :].float().reshape(-1, out.logits.size(-1)),
                        lbs[:, 1:].reshape(-1),
                        ignore_index=-100,
                    )
                if torch.isfinite(ls):
                    losses.append(float(ls.item()))
        model.train()
        return sum(losses) / max(1, len(losses))

    base_v16_val = eval_nll(v16_val_enc)
    base_v15_val = eval_nll(v15_val_enc)
    print(f"[Baseline golden v15 Val NLL] v16_numeric={base_v16_val:.4f} | v15_homophone={base_v15_val:.4f}", flush=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr_sft, weight_decay=0.01)
    sft_sorted = sorted(sft_enc, key=lambda x: len(x[0]))
    microbatches = [sft_sorted[j : j + args.batch_size] for j in range(0, len(sft_sorted), args.batch_size)]
    rng.shuffle(microbatches)
    total_sft_steps = min(args.max_sft_steps, max(1, len(microbatches) // args.grad_accum))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_sft_steps, eta_min=args.lr_sft * 0.08)

    model.train()
    opt.zero_grad()
    opt_step = 0
    acc_loss = 0.0
    t0 = time.perf_counter()
    for mb_idx, batch in enumerate(microbatches):
        if opt_step >= total_sft_steps:
            break
        ids, lbs, att = collate_padded(batch)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            out = model(input_ids=ids, attention_mask=att)
            loss = F.cross_entropy(
                out.logits[:, :-1, :].float().reshape(-1, out.logits.size(-1)),
                lbs[:, 1:].reshape(-1),
                ignore_index=-100,
            ) / args.grad_accum
        loss.backward()
        acc_loss += float(loss.item())
        if (mb_idx + 1) % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            opt_step += 1
            if opt_step % 25 == 0 or opt_step <= 5 or opt_step == total_sft_steps:
                print(
                    f"[v16 SFT {opt_step}/{total_sft_steps}] loss={acc_loss:.4f} lr={sched.get_last_lr()[0]:.2e} "
                    f"elapsed={(time.perf_counter()-t0)/60:.1f}m",
                    flush=True,
                )
                write_progress("v16_sft", opt_step, total_sft_steps, acc_loss)
            acc_loss = 0.0

    sft_v16_val = eval_nll(v16_val_enc)
    sft_v15_val = eval_nll(v15_val_enc)
    sft_dir = args.out_dir / "sft"
    sft_st, _ = export_clean_lora_safetensors(model, sft_dir, rank=args.rank, alpha=args.alpha)
    stamp_v16_config(sft_dir, {
        "v16_val_nll": round(sft_v16_val, 5),
        "base_v16_val_nll": round(base_v16_val, 5),
        "v15_val_nll": round(sft_v15_val, 5),
        "base_v15_val_nll": round(base_v15_val, 5),
    })
    print(
        f"[v16 SFT Saved] v16_val={sft_v16_val:.4f} ({sft_v16_val-base_v16_val:+.4f}) | "
        f"v15_val={sft_v15_val:.4f} ({sft_v15_val-base_v15_val:+.4f}) -> {sft_st}",
        flush=True,
    )

    # Stage 2: 50/50 Balanced Numeric ITN + Anti-Over-ITN + Homophone/Cancel DPO
    dpo_enc: List[Tuple[Tuple[List[int], List[int]], Tuple[List[int], List[int]], float]] = []
    for r in dpo_rows:
        p = build_qwen3_chatml(r["input"], r["instruction"])
        c = tokenize_sft_example(tok, p, r["chosen"], eos_id, max_len=args.max_seq_len)
        j = tokenize_sft_example(tok, p, r["rejected"], eos_id, max_len=args.max_seq_len)
        if c is not None and j is not None:
            dpo_enc.append((c, j, float(V16_DPO_WEIGHTS.get(r.get("neg_kind", ""), 2.0))))
    dpo_enc = dpo_enc[: args.dpo_steps * 4]
    print(f"[v16 DPO] Precomputing frozen SFT reference logps for {len(dpo_enc)} pairs...", flush=True)

    model.eval()
    ref_lps: List[Tuple[float, float]] = []
    with torch.no_grad():
        for i in range(0, len(dpo_enc), 4):
            sl = dpo_enc[i : i + 4]
            c_ids, c_lbs, c_att = collate_padded([x[0] for x in sl])
            r_ids, r_lbs, r_att = collate_padded([x[1] for x in sl])
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                c_lp = compute_response_logp(model(input_ids=c_ids, attention_mask=c_att).logits, c_lbs)
                r_lp = compute_response_logp(model(input_ids=r_ids, attention_mask=r_att).logits, r_lbs)
            ref_lps.extend(zip(c_lp.tolist(), r_lp.tolist()))

    n_dpo = max(1, len(dpo_enc) // 4)
    opt_dpo = torch.optim.AdamW(trainable, lr=args.lr_dpo, weight_decay=0.01)
    sched_dpo = torch.optim.lr_scheduler.CosineAnnealingLR(opt_dpo, T_max=n_dpo, eta_min=args.lr_dpo * 0.05)
    model.train()
    opt_dpo.zero_grad()
    t_dpo0 = time.perf_counter()
    dpo_step = 0
    for i in range(0, len(dpo_enc), 4):
        sl = dpo_enc[i : i + 4]
        rl = ref_lps[i : i + 4]
        c_ids, c_lbs, c_att = collate_padded([x[0] for x in sl])
        r_ids, r_lbs, r_att = collate_padded([x[1] for x in sl])
        w_t = torch.tensor([x[2] for x in sl], dtype=torch.float32, device=device)
        ref_c = torch.tensor([x[0] for x in rl], dtype=torch.float32, device=device)
        ref_r = torch.tensor([x[1] for x in rl], dtype=torch.float32, device=device)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            pol_c = compute_response_logp(model(input_ids=c_ids, attention_mask=c_att).logits, c_lbs)
            pol_r = compute_response_logp(model(input_ids=r_ids, attention_mask=r_att).logits, r_lbs)
            loss = compute_weighted_dpo_loss(
                pol_c, pol_r, ref_c, ref_r, w_t, beta=0.15, sft_nll_bonus=0.15,
                chosen_tok_counts=(c_lbs[:, 1:] != -100).sum(dim=-1).float(),
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt_dpo.step()
        sched_dpo.step()
        opt_dpo.zero_grad()
        dpo_step += 1
        if dpo_step % 25 == 0 or dpo_step <= 5 or dpo_step == n_dpo:
            print(
                f"[v16 DPO {dpo_step}/{n_dpo}] loss={float(loss.item()):.4f} elapsed={(time.perf_counter()-t_dpo0)/60:.1f}m",
                flush=True,
            )
            write_progress("v16_dpo", dpo_step, n_dpo, float(loss.item()))

    dpo_dir = args.out_dir / "dpo"
    dpo_st, n_t = export_clean_lora_safetensors(model, dpo_dir, rank=args.rank, alpha=args.alpha)
    stamp_v16_config(dpo_dir)
    for w, tag in ((0.20, "soup_20"), (0.35, "soup_35"), (0.50, "soup_50")):
        sd_dir = args.out_dir / tag
        build_lora_soup(sft_st, dpo_st, sd_dir, dpo_weight=w, rank=args.rank, alpha=args.alpha)
        stamp_v16_config(sd_dir, {"soup_dpo_weight": w})
    print(f"[v16 COMPLETE] Exported {n_t} tensors across sft/dpo/soup_20/soup_35/soup_50 -> {args.out_dir}", flush=True)

    # Gate 4.1: Immediately persist all exported candidates off-VM to HuggingFace Hub!
    if args.hf_repo and os.environ.get("HF_TOKEN"):
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ["HF_TOKEN"])
        for tag in ("sft", "dpo", "soup_20", "soup_35", "soup_50"):
            cdir = args.out_dir / tag
            for fname in ("rewrite_lora.safetensors", "rewrite_lora_config.json"):
                fp = cdir / fname
                if fp.is_file():
                    api.upload_file(
                        path_or_fileobj=str(fp),
                        path_in_repo=f"rewrite/qwen3_17b_rewrite_r16_v16_candidates/{tag}/{fname}",
                        repo_id=args.hf_repo,
                        repo_type="model",
                    )
        print(f"[HF Backup COMPLETE] Uploaded all 5 v16 candidate checkpoints to {args.hf_repo}", flush=True)

    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
