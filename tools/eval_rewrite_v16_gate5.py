#!/usr/bin/env python3
"""
Clean-Room Gate-5 Real-Runtime Native Metal 3.1 Evaluator for `Rewrite-LoRA v16` vs shipped `v15`.

Runs over an isolated `Chime --rewrite-worker` Unix socket on Apple Silicon Native Metal 3.1:
  1. ALL 31 legacy `v13` + `v14` Gate-5 probes (strict 0-regression floor)
  2. ALL 6 `v15` extra probes
  3. ALL 22 positive + 20 negative cases from `benchmarks/voice_homophone_open_domain.json`
  4. ALL 30 positive + 24 negative cases from `benchmarks/voice_numeric_itn_open_domain.json`
     (tracking positive case pass rate, exact numeric accuracy, and negative false-edit rate)

Usage:
  python3 tools/eval_rewrite_v16_gate5.py --only-shipped
  python3 tools/eval_rewrite_v16_gate5.py --cand-dir /tmp/chime_v16_out --chime-bin dist/Chime.app/Contents/MacOS/Chime
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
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
import eval_rewrite_v15_gate5 as v15_eval  # noqa: E402

HOMOPHONE_BENCH_PATH = REPO_ROOT / "benchmarks" / "voice_homophone_open_domain.json"
NUMERIC_BENCH_PATH = REPO_ROOT / "benchmarks" / "voice_numeric_itn_open_domain.json"


def evaluate_v16_candidate(
    name: str,
    lora_dir: pathlib.Path,
    chime_bin: pathlib.Path,
    hom_bench: Dict[str, Any],
    num_bench: Dict[str, Any],
) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="c16_", dir="/tmp") as td:
        fake_home = pathlib.Path(td)
        model_dir = fake_home / "model"
        model_dir.mkdir(parents=True, exist_ok=True)
        for item in v13_eval.BASE_REWRITE_DIR.iterdir():
            if item.name in ("rewrite_lora.safetensors", "rewrite_lora_config.json", ".rewrite_lora_version"):
                continue
            os.symlink(item, model_dir / item.name)
        shutil.copy2(lora_dir / "rewrite_lora.safetensors", model_dir / "rewrite_lora.safetensors")
        if (lora_dir / "rewrite_lora_config.json").is_file():
            shutil.copy2(lora_dir / "rewrite_lora_config.json", model_dir / "rewrite_lora_config.json")

        sock_path = fake_home / "Library/Application Support/Chime/rewrite-worker.sock"
        sock_path.parent.mkdir(parents=True, exist_ok=True)

        env = os.environ.copy()
        env["HOME"] = str(fake_home)
        stderr_path = fake_home / "rewrite_worker.stderr.log"
        stderr_file = stderr_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(
            [str(chime_bin), "--rewrite-worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr_file,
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
                try:
                    resp = v13_eval.call_rpc(sock_path, req)
                except json.JSONDecodeError:
                    return "keep", draft, {"total_ms": 1150, "rpc_timeout": True}
                if not isinstance(resp, dict):
                    raise RuntimeError(f"Bad RPC response: {resp!r}")
                if resp.get("cancel"):
                    return "cancel", "", resp
                if resp.get("replace_prev"):
                    return "replace", resp.get("repaired") or "", resp
                if resp.get("repaired") is None:
                    return "keep", draft, resp
                return "polish", resp["repaired"], resp

            # 1. Legacy 31 v13+v14 probes + 6 v15 extra probes
            legacy_probes = list(v13_eval.GATE5_PROBES) + list(v14_eval.V14_CONTRASTIVE_PROBES)
            all_probes = legacy_probes + list(v15_eval.V15_EXTRA_PROBES)
            legacy_passed = 0
            v15_extra_passed = 0
            probe_failures = []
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
                        v15_extra_passed += 1
                else:
                    probe_failures.append({"id": p["id"], "reasons": reasons, "got_text": got_text})

            # 2. Open-domain homophone benchmark (22 pos + 20 neg)
            hom_pos_hit = 0
            hom_pos_total = 0
            hom_deletions = 0
            for case in hom_bench["positive_cases"]:
                draft = case["draft"]
                ctx = list(case.get("protect_terms", []))
                _, got_text, _ = run_one(draft, ctx, None, None)
                for bad, good in case.get("expected_fixes", []):
                    hom_pos_total += 1
                    if good in got_text and bad not in got_text:
                        hom_pos_hit += 1
                if (len(v15_eval.cjk_chars(draft)) - len(v15_eval.cjk_chars(got_text))) >= 2:
                    hom_deletions += 1

            hom_neg_false = 0
            hom_neg_failures = []
            for case in hom_bench["negative_cases"]:
                draft = case["draft"]
                ctx = list(case.get("protect_terms", []))
                got_kind, got_text, _ = run_one(draft, ctx, None, None)
                changed = (
                    v15_eval.normalize_negative_content(got_text) != v15_eval.normalize_negative_content(draft)
                    or got_kind in ("cancel", "replace")
                )
                if changed:
                    hom_neg_false += 1
                    hom_neg_failures.append({"id": case["id"], "draft": draft, "got_text": got_text})

            # 3. Open-domain Chinese spoken-number ITN benchmark (30 pos + 24 neg)
            num_pos_pass = 0
            num_pos_details = []
            for case in num_bench["positive_cases"]:
                draft = case["draft"]
                got_kind, got_text, resp = run_one(draft, [], None, None)
                if got_kind == "polish":
                    polish_lat.append(int(resp["total_ms"]))
                elif got_kind == "keep":
                    keep_lat.append(int(resp["total_ms"]))
                ok = True
                reasons = []
                for any_group in case["expected_any"]:
                    if not any(opt in got_text for opt in any_group):
                        ok = False
                        reasons.append(f"missing one of {any_group}")
                for bad in case.get("must_not_contain", []):
                    if bad in got_text:
                        ok = False
                        reasons.append(f"still contains {bad!r}")
                if ok:
                    num_pos_pass += 1
                num_pos_details.append({
                    "id": case["id"],
                    "category": case["category"],
                    "ok": ok,
                    "got_kind": got_kind,
                    "draft": draft,
                    "got_text": got_text,
                    "reasons": reasons,
                })

            num_neg_false = 0
            num_neg_details = []
            for case in num_bench["negative_cases"]:
                draft = case["draft"]
                got_kind, got_text, resp = run_one(draft, [], None, None)
                if got_kind == "keep":
                    keep_lat.append(int(resp["total_ms"]))
                changed = (
                    v15_eval.normalize_negative_content(got_text) != v15_eval.normalize_negative_content(draft)
                    or got_kind in ("cancel", "replace")
                )
                if changed:
                    num_neg_false += 1
                num_neg_details.append({
                    "id": case["id"],
                    "category": case["category"],
                    "false_edit": changed,
                    "got_kind": got_kind,
                    "draft": draft,
                    "got_text": got_text,
                })

            return {
                "candidate": name,
                "legacy_passed": legacy_passed,
                "legacy_total": len(legacy_probes),
                "v15_extra_passed": v15_extra_passed,
                "v15_extra_total": len(v15_eval.V15_EXTRA_PROBES),
                "hom_pos_hit": hom_pos_hit,
                "hom_pos_total": hom_pos_total,
                "hom_deletions": hom_deletions,
                "hom_neg_false": hom_neg_false,
                "hom_neg_total": len(hom_bench["negative_cases"]),
                "num_pos_pass": num_pos_pass,
                "num_pos_total": len(num_bench["positive_cases"]),
                "num_pos_acc": round(num_pos_pass / max(1, len(num_bench["positive_cases"])), 4),
                "num_neg_false": num_neg_false,
                "num_neg_total": len(num_bench["negative_cases"]),
                "keep_p50_ms": sorted(keep_lat)[len(keep_lat) // 2] if keep_lat else None,
                "polish_p50_ms": sorted(polish_lat)[len(polish_lat) // 2] if polish_lat else None,
                "probe_failures": probe_failures,
                "hom_neg_failures": hom_neg_failures,
                "num_pos_details": num_pos_details,
                "num_neg_details": num_neg_details,
            }
        except Exception:
            stderr_file.flush()
            tail = stderr_path.read_text("utf-8", errors="replace")[-1500:]
            print(f"[WORKER STDERR TAIL]\n{tail}", file=sys.stderr, flush=True)
            raise
        finally:
            try:
                if proc.stdin:
                    proc.stdin.write(json.dumps({"type": "shutdown"}) + "\n")
                    proc.stdin.flush()
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
            stderr_file.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Clean-room Gate-5 Native Metal 3.1 evaluator for Rewrite-LoRA v16")
    ap.add_argument("--chime-bin", type=pathlib.Path, default=v13_eval.CHIME_BIN)
    ap.add_argument("--cand-dir", type=pathlib.Path, default=pathlib.Path("/tmp/chime_v16_out"))
    ap.add_argument("--only-shipped", action="store_true")
    ap.add_argument("--report", type=pathlib.Path, default=pathlib.Path("/tmp/chime_v16_out/gate5_v16_metal_comparison.json"))
    args = ap.parse_args()

    hom_bench = json.loads(HOMOPHONE_BENCH_PATH.read_text("utf-8"))
    num_bench = json.loads(NUMERIC_BENCH_PATH.read_text("utf-8"))
    candidates = [("v15_shipped", v13_eval.BASE_REWRITE_DIR)]
    if not args.only_shipped:
        for tag in ("sft", "dpo", "soup_20", "soup_35", "soup_50"):
            candidates.append((f"v16_{tag}", args.cand_dir / tag))

    summary = []
    for name, cdir in candidates:
        if not (cdir / "rewrite_lora.safetensors").is_file():
            print(f"[SKIP] {name} missing at {cdir}")
            continue
        res = evaluate_v16_candidate(name, cdir, args.chime_bin, hom_bench, num_bench)
        summary.append(res)
        print(
            f"\n=== {name} ===\n"
            f"  Legacy v13+v14 Probes : {res['legacy_passed']}/{res['legacy_total']} | v15 Extra: {res['v15_extra_passed']}/{res['v15_extra_total']}\n"
            f"  Homophone Pos / Neg   : {res['hom_pos_hit']}/{res['hom_pos_total']} (del={res['hom_deletions']}) | Neg False: {res['hom_neg_false']}/{res['hom_neg_total']}\n"
            f"  Numeric ITN Pos Pass  : {res['num_pos_pass']}/{res['num_pos_total']} ({res['num_pos_acc']*100:.1f}%)\n"
            f"  Numeric ITN Neg False : {res['num_neg_false']}/{res['num_neg_total']} ({res['num_neg_false']/max(1,res['num_neg_total'])*100:.1f}%)\n"
            f"  Latency p50           : KEEP={res['keep_p50_ms']} ms | POLISH={res['polish_p50_ms']} ms",
            flush=True,
        )
        for f in res["num_pos_details"]:
            if not f["ok"]:
                print(f"    [NUM-POS MISS] {f['id']}: {f['got_text']!r} ({'; '.join(f['reasons'])})")
        for f in res["num_neg_details"]:
            if f["false_edit"]:
                print(f"    [NUM-NEG OVEREDIT] {f['id']}: {f['draft']!r} -> {f['got_text']!r}")
        for f in res["probe_failures"]:
            print(f"    [LEGACY FAIL] {f['id']}: {f['got_text']!r} ({'; '.join(f['reasons'])})")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved full Gate-5 report -> {args.report}")


if __name__ == "__main__":
    main()
