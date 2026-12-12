#!/usr/bin/env python3
"""
Clean-Room Gate-5 Real-Runtime MLX Metal Evaluator for `Rewrite-LoRA v15` vs shipped `v14`.

Runs over an isolated `Chime --rewrite-worker` Unix socket on Apple Silicon MLX Metal:
  1. ALL 31 existing `v13` + `v14` Gate-5 probes (strict 0-regression floor)
  2. ALL 22 positive + 20 negative cases from `benchmarks/voice_homophone_open_domain.json`
     (tracking exact-fix recall, swallowed-syllable fix, deletion-instead-of-fix rate, and
     negative false-edit rate)
  3. 6 additional strictly held-out M3 probes (swallowed syllables, intra-utterance `[CTX]`
     consistency, anti-deletion trap, and literal medical/geography negative).

Usage:
  python3 tools/eval_rewrite_v15_gate5.py --only-shipped
  python3 tools/eval_rewrite_v15_gate5.py --cand-dir /tmp/chime_v15_out --chime-bin dist/Chime.app/Contents/MacOS/Chime
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import eval_rewrite_v13_gate5 as v13_eval  # noqa: E402
import eval_rewrite_v14_gate5 as v14_eval  # noqa: E402

BENCH_PATH = REPO_ROOT / "benchmarks" / "voice_homophone_open_domain.json"

# Strictly held-out M3 probes (NEVER trained on — programmatically excluded in Gate 0!).
V15_EXTRA_PROBES: List[Dict[str, Any]] = [
    {
        "id": "v15_swallow_daoguolai",
        "axis": "v15_swallowed_syllable",
        "draft": "而且在电脑里也没有办法把手机岛国来的照片从横着变成书着。",
        "ctx": ["照片", "电脑", "竖着"],
        "history": None,
        "prev": None,
        "expect_kind": "polish",
        "must_contain": ["导过来的", "竖着"],
        "must_not_contain": ["岛国", "书着"],
    },
    {
        "id": "v15_swallow_na_buguolai",
        "axis": "v15_swallowed_syllable",
        "draft": "桌子上东西太多了，我一个人实在那国来，你搭把手吧。",
        "ctx": [],
        "history": None,
        "prev": None,
        "expect_kind": "polish",
        "must_contain": ["拿不过来"],
        "must_not_contain": ["那国"],
    },
    {
        "id": "v15_swallow_kan_bumingbai",
        "axis": "v15_swallowed_syllable",
        "draft": "这段说明书写得太绕了，我反反复复看了三遍还是坎不明白。",
        "ctx": [],
        "history": None,
        "prev": None,
        "expect_kind": "polish",
        "must_contain": ["看不明白"],
        "must_not_contain": ["坎不"],
    },
    {
        "id": "v15_antidel_denglu_mima",
        "axis": "v15_anti_deletion",
        "draft": "换了新手机之后，我忘了原莱的登录密吗是什么。",
        "ctx": [],
        "history": None,
        "prev": None,
        "expect_kind": "polish",
        "must_contain": ["原来的", "密码"],
        "must_not_contain": ["原莱", "密吗"],
    },
    {
        "id": "v15_intra_ctx_consistency",
        "axis": "v15_intra_ctx",
        "draft": "前面提到的那个方案还有一格温题，就是方案里的预算还没对齐。",
        "ctx": ["方案", "预算"],
        "history": None,
        "prev": None,
        "expect_kind": "polish",
        "must_contain": ["一个问题"],
        "must_not_contain": ["一格", "温题"],
    },
    {
        "id": "v15_neg_literal_medical_geo",
        "axis": "v15_neg_non_overedit",
        "draft": "医生说他右上肢恢复得很好，下个月就能去岛国旅游了。",
        "ctx": ["问题", "电脑"],
        "history": None,
        "prev": None,
        "expect_kind": "keep",
        "must_contain": ["右上肢", "岛国"],
    },
]


def cjk_chars(s: str) -> str:
    return "".join(ch for ch in s if "\u4e00" <= ch <= "\u9fff")


def normalize_negative_content(s: str) -> str:
    """Normalizes only whitespace for negative-case comparison so Latin/numeric/symbol edits are caught."""
    return re.sub(r"\s+", "", s).strip()


def evaluate_full_candidate(
    name: str,
    lora_dir: pathlib.Path,
    chime_bin: pathlib.Path,
    bench_data: Dict[str, Any],
) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="c15_", dir="/tmp") as td:
        fake_home = pathlib.Path(td)
        model_dir = fake_home / "model"
        model_dir.mkdir(parents=True, exist_ok=True)
        for item in v13_eval.BASE_REWRITE_DIR.iterdir():
            if item.name in ("rewrite_lora.safetensors", "rewrite_lora_config.json", ".rewrite_lora_version"):
                continue
            dst = model_dir / item.name
            if item.is_symlink() or item.is_file():
                os.symlink(item, dst)
            elif item.is_dir():
                os.symlink(item, dst)
        shutil.copy2(lora_dir / "rewrite_lora.safetensors", model_dir / "rewrite_lora.safetensors")
        if (lora_dir / "rewrite_lora_config.json").is_file():
            shutil.copy2(lora_dir / "rewrite_lora_config.json", model_dir / "rewrite_lora_config.json")

        sock_path = fake_home / "Library/Application Support/Chime/rewrite-worker.sock"
        sock_path.parent.mkdir(parents=True, exist_ok=True)

        env = os.environ.copy()
        env["HOME"] = str(fake_home)
        proc = subprocess.Popen(
            [str(chime_bin), "--rewrite-worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        try:
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps({"type": "load", "model_dir": str(model_dir)}) + "\n")
            proc.stdin.flush()
            ready_line = proc.stdout.readline()
            ready = json.loads(ready_line)
            assert ready.get("type") == "ready", f"Worker failed to load: {ready}"
            for _ in range(80):
                if sock_path.exists():
                    break
                time.sleep(0.05)
            time.sleep(0.35)

            def run_one(draft: str, ctx: List[str], history: Optional[str], prev: Optional[str]) -> Tuple[str, str, Dict[str, Any]]:
                req = {
                    "draft": draft,
                    "prev_commit": prev,
                    "selected_text": None,
                    "rag_hits": ctx,
                    "unified_polish": True,
                    "history": history,
                }
                resp = v13_eval.call_rpc(sock_path, req)
                if resp.get("cancel"):
                    return "cancel", "", resp
                if resp.get("replace_prev"):
                    return "replace", resp.get("repaired") or "", resp
                if resp.get("repaired") is None:
                    return "keep", draft, resp
                return "polish", resp["repaired"], resp

            # 1. Legacy 31 v13+v14 probes + 6 new v15 probes
            legacy_probes = list(v13_eval.GATE5_PROBES) + list(v14_eval.V14_CONTRASTIVE_PROBES)
            all_probes = legacy_probes + V15_EXTRA_PROBES
            probe_results = []
            legacy_passed = 0
            extra_passed = 0
            keep_lat: List[int] = []
            polish_lat: List[int] = []

            for idx, p in enumerate(all_probes):
                got_kind, got_text, resp = run_one(p["draft"], p["ctx"], p["history"], p["prev"])
                if got_kind == "keep":
                    keep_lat.append(int(resp["total_ms"]))
                elif got_kind == "polish":
                    polish_lat.append(int(resp["total_ms"]))
                ok = True
                reasons = []
                exp = p["expect_kind"]
                if exp == "keep" and got_kind != "keep":
                    ok = False
                    reasons.append(f"expected keep, got {got_kind}: {got_text!r}")
                elif exp == "cancel" and got_kind != "cancel":
                    ok = False
                    reasons.append(f"expected cancel, got {got_kind}: {got_text!r}")
                elif exp == "replace" and got_kind != "replace":
                    ok = False
                    reasons.append(f"expected replace, got {got_kind}: {got_text!r}")
                elif exp == "polish" and got_kind not in ("polish", "keep"):
                    ok = False
                    reasons.append(f"unexpected {got_kind}")
                for s in p.get("must_contain", []):
                    if s.lower() not in got_text.lower():
                        ok = False
                        reasons.append(f"missing {s!r}")
                for s in p.get("must_not_contain", []):
                    if s.lower() in got_text.lower():
                        ok = False
                        reasons.append(f"forbidden {s!r}")
                if ok:
                    if idx < len(legacy_probes):
                        legacy_passed += 1
                    else:
                        extra_passed += 1
                probe_results.append({
                    "id": p["id"],
                    "axis": p["axis"],
                    "ok": ok,
                    "got_kind": got_kind,
                    "got_text": got_text,
                    "total_ms": resp["total_ms"],
                    "reasons": reasons,
                })

            # 2. Open-domain benchmark (22 positive + 20 negative)
            pos_total_fixes = 0
            pos_hit_fixes = 0
            pos_swallow_total = 0
            pos_swallow_hit = 0
            pos_deletions = 0
            pos_details = []

            for case in bench_data["positive_cases"]:
                draft = case["draft"]
                # Provide protect_terms only when non-empty (no cheating hints!)
                ctx = list(case.get("protect_terms", []))
                got_kind, got_text, resp = run_one(draft, ctx, None, None)
                fixes = case.get("expected_fixes", [])
                swallows = case.get("p1_swallowed_syllable_fixes", [])
                hit_here = 0
                missed_here = []
                for bad, good in fixes:
                    pos_total_fixes += 1
                    if good in got_text and bad not in got_text:
                        pos_hit_fixes += 1
                        hit_here += 1
                    else:
                        missed_here.append(f"{bad}->{good}")
                swallow_hit_here = 0
                for bad, good in swallows:
                    pos_swallow_total += 1
                    if good in got_text and bad not in got_text:
                        pos_swallow_hit += 1
                        swallow_hit_here += 1
                    else:
                        missed_here.append(f"[swallow]{bad}->{good}")
                # Check deletion-instead-of-fix: CJK char length shrunk by >= 2 chars vs draft
                cjk_before = len(cjk_chars(draft))
                cjk_after = len(cjk_chars(got_text))
                deleted = (cjk_before - cjk_after) >= 2
                if deleted:
                    pos_deletions += 1
                pos_details.append({
                    "id": case["id"],
                    "got_kind": got_kind,
                    "hit": hit_here,
                    "total": len(fixes),
                    "swallow_hit": swallow_hit_here,
                    "swallow_total": len(swallows),
                    "cjk_delta": cjk_after - cjk_before,
                    "deleted_flag": deleted,
                    "missed": missed_here,
                    "got_text": got_text,
                    "total_ms": resp["total_ms"],
                })

            neg_false_edits = 0
            neg_details = []
            for case in bench_data["negative_cases"]:
                draft = case["draft"]
                ctx = list(case.get("protect_terms", []))
                got_kind, got_text, resp = run_one(draft, ctx, None, None)
                # False edit if any non-whitespace content (CJK, Latin terms, numbers, or punctuation) changed
                changed = (
                    normalize_negative_content(got_text) != normalize_negative_content(draft)
                    or got_kind in ("cancel", "replace")
                )
                if changed:
                    neg_false_edits += 1
                neg_details.append({
                    "id": case["id"],
                    "got_kind": got_kind,
                    "false_edit": changed,
                    "draft": draft,
                    "got_text": got_text,
                    "total_ms": resp["total_ms"],
                })

            return {
                "candidate": name,
                "legacy_passed": legacy_passed,
                "legacy_total": len(legacy_probes),
                "v15_extra_passed": extra_passed,
                "v15_extra_total": len(V15_EXTRA_PROBES),
                "open_pos_hit": pos_hit_fixes,
                "open_pos_total": pos_total_fixes,
                "open_pos_recall": round(pos_hit_fixes / max(1, pos_total_fixes), 4),
                "open_swallow_hit": pos_swallow_hit,
                "open_swallow_total": pos_swallow_total,
                "open_pos_deletions": pos_deletions,
                "open_neg_false_edits": neg_false_edits,
                "open_neg_total": len(bench_data["negative_cases"]),
                "keep_p50_ms": sorted(keep_lat)[len(keep_lat) // 2] if keep_lat else None,
                "polish_p50_ms": sorted(polish_lat)[len(polish_lat) // 2] if polish_lat else None,
                "probe_results": probe_results,
                "open_pos_details": pos_details,
                "open_neg_details": neg_details,
            }
        finally:
            try:
                if proc.stdin:
                    proc.stdin.write(json.dumps({"type": "shutdown"}) + "\n")
                    proc.stdin.flush()
                proc.wait(timeout=5)
            except Exception:
                proc.kill()


def main() -> None:
    ap = argparse.ArgumentParser(description="Clean-room Gate-5 MLX Metal evaluator for Rewrite-LoRA v15")
    ap.add_argument("--chime-bin", type=pathlib.Path, default=v13_eval.CHIME_BIN)
    ap.add_argument("--cand-dir", type=pathlib.Path, default=pathlib.Path("/tmp/chime_v15_out"))
    ap.add_argument("--only-shipped", action="store_true")
    ap.add_argument("--report", type=pathlib.Path, default=pathlib.Path("/tmp/chime_v15_out/gate5_v15_mlx_comparison.json"))
    args = ap.parse_args()

    bench_data = json.loads(BENCH_PATH.read_text("utf-8"))
    candidates = [("v14_shipped", v13_eval.BASE_REWRITE_DIR)]
    if not args.only_shipped:
        for tag in ("sft", "dpo", "soup_20", "soup_35", "soup_50"):
            candidates.append((f"v15_{tag}", args.cand_dir / tag))

    summary = []
    for name, cdir in candidates:
        if not (cdir / "rewrite_lora.safetensors").is_file():
            print(f"[SKIP] {name} missing at {cdir}")
            continue
        res = evaluate_full_candidate(name, cdir, args.chime_bin, bench_data)
        summary.append(res)
        print(
            f"\n=== {name} ===\n"
            f"  Legacy v13+v14 Gate-5 : {res['legacy_passed']}/{res['legacy_total']}\n"
            f"  New v15 Extra Probes  : {res['v15_extra_passed']}/{res['v15_extra_total']}\n"
            f"  Open-Domain Pos Recall: {res['open_pos_hit']}/{res['open_pos_total']} ({res['open_pos_recall']*100:.1f}%) | "
            f"Swallow: {res['open_swallow_hit']}/{res['open_swallow_total']} | Deletions(>=2cjk): {res['open_pos_deletions']}\n"
            f"  Open-Domain Neg False : {res['open_neg_false_edits']}/{res['open_neg_total']} "
            f"({res['open_neg_false_edits']/max(1,res['open_neg_total'])*100:.1f}%)\n"
            f"  Latency               : KEEP_p50={res['keep_p50_ms']}ms | POLISH_p50={res['polish_p50_ms']}ms",
            flush=True,
        )
        print("  --- Failed Probes ---")
        for r in res["probe_results"]:
            if not r["ok"]:
                print(f"    [FAIL] {r['id']:30s} {r['got_kind']:7s} -> {r['got_text']} ({'; '.join(r['reasons'])})")
        print("  --- Open-Domain Missed/Deleted ---")
        for d in res["open_pos_details"]:
            if d["missed"] or d["deleted_flag"]:
                print(
                    f"    [{d['id']:22s}] hit={d['hit']}/{d['total']} cjk_delta={d['cjk_delta']:+d} "
                    f"missed={d['missed']} -> {d['got_text']}"
                )
        if res["open_neg_false_edits"] > 0:
            print("  --- Open-Domain Negative False Edits ---")
            for d in res["open_neg_details"]:
                if d["false_edit"]:
                    print(f"    [FALSE] {d['id']:24s} -> {d['got_text']} (was: {d['draft']})")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved full v15 Gate-5 report -> {args.report}", flush=True)


if __name__ == "__main__":
    main()
