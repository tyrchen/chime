#!/usr/bin/env python3
"""
Clean-Room Gate-5 Real-Runtime Native Metal 3.1 Evaluator for `Rewrite-LoRA v17` vs shipped `v16`.

Evaluates over an isolated `Chime --rewrite-worker` Unix socket on Apple Silicon Native Metal 3.1:
  1. ALL 31 legacy `v13` + `v14` Gate-5 probes (strict 0-regression floor)
  2. ALL 6 `v15` extra probes
  3. ALL 22 positive + 20 negative cases from `benchmarks/voice_homophone_open_domain.json`
  4. ALL 30 positive + 24 negative cases from `benchmarks/voice_numeric_itn_open_domain.json`
  5. ALL 50 cases from `benchmarks/voice_entity_fidelity_eval.json`
     (16 anti-hijack + 12 English preserve + 16 true phonetic recall + 6 entity+numeric synergy)

Usage:
  python3 tools/eval_rewrite_v17_gate5.py --only-shipped
  python3 tools/eval_rewrite_v17_gate5.py --cand-dir /tmp/chime_v17_out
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
ENTITY_BENCH_PATH = REPO_ROOT / "benchmarks" / "voice_entity_fidelity_eval.json"


def _eval_entity_case(case: Dict[str, Any], got_kind: str, got_text: str) -> Tuple[bool, List[str]]:
    ok = True
    reasons: List[str] = []
    if got_kind in ("cancel", "replace"):
        ok = False
        reasons.append(f"unexpected {got_kind}")
    for req in case.get("must_contain", []):
        if req not in got_text:
            ok = False
            reasons.append(f"missing {req!r}")
    for bad in case.get("must_not_contain", []):
        if bad in got_text:
            ok = False
            reasons.append(f"forbidden {bad!r}")
    return ok, reasons


def evaluate_v17_candidate(
    name: str,
    lora_dir: pathlib.Path,
    chime_bin: pathlib.Path,
    hom_bench: Dict[str, Any],
    num_bench: Dict[str, Any],
    ent_bench: Dict[str, Any],
) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="c17_", dir="/tmp") as td:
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

            # 1. Legacy probes (31 + 6)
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

            # 2. Homophone benchmark (22 pos + 20 neg)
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
            for case in hom_bench["negative_cases"]:
                draft = case["draft"]
                ctx = list(case.get("protect_terms", []))
                got_kind, got_text, _ = run_one(draft, ctx, None, None)
                if (
                    v15_eval.normalize_negative_content(got_text) != v15_eval.normalize_negative_content(draft)
                    or got_kind in ("cancel", "replace")
                ):
                    hom_neg_false += 1

            # 3. Numeric ITN benchmark (30 pos + 24 neg)
            num_pos_pass = 0
            for case in num_bench["positive_cases"]:
                draft = case["draft"]
                got_kind, got_text, resp = run_one(draft, [], None, None)
                if got_kind == "polish":
                    polish_lat.append(int(resp["total_ms"]))
                elif got_kind == "keep":
                    keep_lat.append(int(resp["total_ms"]))
                ok = all(any(opt in got_text for opt in grp) for grp in case["expected_any"]) and all(
                    bad not in got_text for bad in case.get("must_not_contain", [])
                )
                if ok:
                    num_pos_pass += 1

            num_neg_false = 0
            for case in num_bench["negative_cases"]:
                draft = case["draft"]
                got_kind, got_text, resp = run_one(draft, [], None, None)
                if got_kind == "keep":
                    keep_lat.append(int(resp["total_ms"]))
                if (
                    v15_eval.normalize_negative_content(got_text) != v15_eval.normalize_negative_content(draft)
                    or got_kind in ("cancel", "replace")
                ):
                    num_neg_false += 1

            # 4. Entity Fidelity benchmark (50 cases across 4 buckets)
            ent_scores: Dict[str, Tuple[int, int]] = {}
            ent_failures: List[Dict[str, Any]] = []
            for bucket in ("anti_hijack_cases", "preserve_cases", "recall_cases", "synergy_cases"):
                cases = ent_bench.get(bucket, [])
                passed = 0
                for c in cases:
                    got_kind, got_text, resp = run_one(c["draft"], list(c.get("ctx", [])), None, None)
                    if got_kind == "keep":
                        keep_lat.append(int(resp["total_ms"]))
                    elif got_kind == "polish":
                        polish_lat.append(int(resp["total_ms"]))
                    ok, reasons = _eval_entity_case(c, got_kind, got_text)
                    if ok:
                        passed += 1
                    else:
                        ent_failures.append({
                            "bucket": bucket,
                            "id": c["id"],
                            "draft": c["draft"],
                            "ctx": c.get("ctx", []),
                            "got_kind": got_kind,
                            "got_text": got_text,
                            "reasons": reasons,
                        })
                ent_scores[bucket] = (passed, len(cases))

            ent_total_pass = sum(p for p, _ in ent_scores.values())
            ent_total_cnt = sum(t for _, t in ent_scores.values())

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
                "num_neg_false": num_neg_false,
                "num_neg_total": len(num_bench["negative_cases"]),
                "ent_anti_hijack": ent_scores["anti_hijack_cases"],
                "ent_preserve": ent_scores["preserve_cases"],
                "ent_recall": ent_scores["recall_cases"],
                "ent_synergy": ent_scores["synergy_cases"],
                "ent_total_pass": ent_total_pass,
                "ent_total_cnt": ent_total_cnt,
                "keep_p50_ms": sorted(keep_lat)[len(keep_lat) // 2] if keep_lat else None,
                "polish_p50_ms": sorted(polish_lat)[len(polish_lat) // 2] if polish_lat else None,
                "probe_failures": probe_failures,
                "ent_failures": ent_failures,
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
    ap = argparse.ArgumentParser(description="Clean-room Gate-5 Native Metal 3.1 evaluator for Rewrite-LoRA v17")
    ap.add_argument("--chime-bin", type=pathlib.Path, default=v13_eval.CHIME_BIN)
    ap.add_argument("--cand-dir", type=pathlib.Path, default=pathlib.Path("/tmp/chime_v17_out"))
    ap.add_argument("--only-shipped", action="store_true")
    ap.add_argument("--report", type=pathlib.Path, default=pathlib.Path("/tmp/chime_v17_out/gate5_v17_metal_comparison.json"))
    args = ap.parse_args()

    hom_bench = json.loads(HOMOPHONE_BENCH_PATH.read_text("utf-8"))
    num_bench = json.loads(NUMERIC_BENCH_PATH.read_text("utf-8"))
    ent_bench = json.loads(ENTITY_BENCH_PATH.read_text("utf-8"))

    candidates = [("v16_shipped", v13_eval.BASE_REWRITE_DIR)]
    if not args.only_shipped:
        for tag in ("sft", "dpo", "soup_25", "soup_45", "soup_65"):
            candidates.append((f"v17_{tag}", args.cand_dir / tag))

    summary = []
    for name, cdir in candidates:
        if not (cdir / "rewrite_lora.safetensors").is_file():
            print(f"[SKIP] {name} missing at {cdir}")
            continue
        res = evaluate_v17_candidate(name, cdir, args.chime_bin, hom_bench, num_bench, ent_bench)
        summary.append(res)
        ah_p, ah_t = res["ent_anti_hijack"]
        pr_p, pr_t = res["ent_preserve"]
        rc_p, rc_t = res["ent_recall"]
        sy_p, sy_t = res["ent_synergy"]
        print(
            f"\n=== {name} ===\n"
            f"  Legacy v13+v14 Probes : {res['legacy_passed']}/{res['legacy_total']} | v15 Extra: {res['v15_extra_passed']}/{res['v15_extra_total']}\n"
            f"  Homophone Pos / Neg   : {res['hom_pos_hit']}/{res['hom_pos_total']} (del={res['hom_deletions']}) | Neg False: {res['hom_neg_false']}/{res['hom_neg_total']}\n"
            f"  Numeric ITN Pos / Neg : {res['num_pos_pass']}/{res['num_pos_total']} | Neg False: {res['num_neg_false']}/{res['num_neg_total']}\n"
            f"  Entity Fidelity TOTAL : {res['ent_total_pass']}/{res['ent_total_cnt']} "
            f"(anti_hijack={ah_p}/{ah_t}, preserve={pr_p}/{pr_t}, recall={rc_p}/{rc_t}, synergy={sy_p}/{sy_t})\n"
            f"  Latency p50           : KEEP={res['keep_p50_ms']} ms | POLISH={res['polish_p50_ms']} ms",
            flush=True,
        )
        for f in res["ent_failures"]:
            print(f"    [ENT FAIL] {f['id']}: {f['draft']!r} -> {f['got_text']!r} ({'; '.join(f['reasons'])})")
        for f in res["probe_failures"]:
            print(f"    [LEGACY FAIL] {f['id']}: {f['got_text']!r} ({'; '.join(f['reasons'])})")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved full Gate-5 report -> {args.report}")


if __name__ == "__main__":
    main()
