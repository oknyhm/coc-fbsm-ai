"""P4.10.7 P0-1 Paired 25-Second Wall-Clock Benchmark (Plan A exact_only vs Plan B noisy_select).

Strictly follows GPT's audit protocol (docs/p4-10-6-night2-audit.md §6.1):
  - End-to-end 25.0s wall-clock budget starting from raw structured `doc` (includes analyze_base,
    candidate generation, compilation, worker queue tail latency, and final executable plan return).
  - Evaluates ALL 16 Stage A bases (4 regression4 + 12 development12) from docs/p4-10-6-night2-proposed.csv,
    alternating arm execution order per base to eliminate thermal/cache bias.
  - Verifies frozen winners on 16 BRAND-NEW independent empirical holdout seeds (710901..710916)
    with ZERO overlap with Night 1 (570301..570316), Night 2 (620801..620816), dev (101..116), or 881/943 series.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.p4_10_6_night2 import PROPOSED_CSV, load_case_doc
from src.planning.live_25s_search import DEFAULT_LIVE_CFG, run_live_25s_search
from src.planning.macro_plan import MacroPlan, analyze_base, compile_macro_plan
from src.planning.selection import DEFAULT_RISK_CAP, stage2_summary
from src.sim.closed_loop_sim import run_closed_loop_sim
from src.sim.offline_pool import AlignedReplayPool, runtime
from src.sim.robustness_eval import NOISE_PROFILES

HOLDOUT_SEEDS_25S = tuple(range(710901, 710917))  # 16 completely fresh holdout seeds!
OUT_PATH = ROOT / "results/p4_10_7/live_25s_16bases.json"


def _percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
    return round(s[idx], 2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--budget", type=float, default=25.0)
    ap.add_argument("--reserve", type=float, default=9.0)
    ap.add_argument("--max-screen", type=int, default=48)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=16)
    ap.add_argument("--holdout-n", type=int, default=16)
    args = ap.parse_args()

    with PROPOSED_CSV.open(encoding="utf-8-sig") as f:
        stage_a = [r for r in csv.DictReader(f) if r["stage"] == "A"][:args.limit]

    verify_seeds = HOLDOUT_SEEDS_25S[:args.holdout_n]
    emp_prof = NOISE_PROFILES["empirical"]
    t_all = time.time()

    per_base: list[dict[str, Any]] = []
    with runtime(apply_combat_patches=True) as opts, AlignedReplayPool(args.workers, **opts) as pool, ThreadPoolExecutor(max_workers=args.workers) as ex:
        # Warm up 1 trivial base analysis / pool readiness so base #1 isn't penalized by cold WSL start
        print(f"Starting P4.10.7 25s benchmark on {len(stage_a)} Stage-A bases (workers={args.workers}, budget={args.budget}s, reserve={args.reserve}s, holdout={len(verify_seeds)} seeds)", flush=True)

        for idx, row in enumerate(stage_a):
            cid = row["case_id"]
            grp = row["analysis_group"]
            doc = load_case_doc(row)
            seed_base = int(hashlib.sha256(f"p4_10_7_25s:{cid}".encode()).hexdigest()[:8], 16)

            # Alternate mode execution order across bases to eliminate thermal/order bias
            modes = ("exact_only", "noisy_select") if (idx % 2 == 0) else ("noisy_select", "exact_only")
            search_res: dict[str, dict[str, Any]] = {}
            for m in modes:
                search_res[m] = run_live_25s_search(
                    pool,
                    ex,
                    doc,
                    mode=m,
                    budget_s=args.budget,
                    reserve_select_s=args.reserve,
                    workers=args.workers,
                    support_policy="gm_v3",
                    max_screen_cands=args.max_screen,
                    select_top_k=4,
                    risk_cap=DEFAULT_RISK_CAP,
                    seed=seed_base,
                    cfg=DEFAULT_LIVE_CFG,
                )

            # Independent fresh 16-seed holdout verification (reuse if both modes picked identical sig!)
            base_an = analyze_base(doc["level"])
            ver_cache: dict[str, dict[str, Any]] = {}

            def _verify(pl_dict: dict[str, Any], sig: str) -> dict[str, Any]:
                if sig in ver_cache:
                    return ver_cache[sig]
                cd = compile_macro_plan(MacroPlan(**pl_dict), doc, base_analysis=base_an)
                raw = list(ex.map(
                    lambda sd: run_closed_loop_sim(pool, cd, cfg=DEFAULT_LIVE_CFG, noise_profile=emp_prof, noise_seed=sd),
                    verify_seeds,
                ))
                summ = stage2_summary(raw)
                v_out = {
                    "sig": sig,
                    "summary": summ,
                    "n_3star": sum(1 for r in raw if int(r.get("stars", 0)) == 3),
                    "n_2star": sum(1 for r in raw if int(r.get("stars", 0)) == 2),
                    "n_1star": sum(1 for r in raw if int(r.get("stars", 0)) <= 1),
                    "n_th": sum(1 for r in raw if r.get("th_destroyed")),
                    "n_timeout": sum(1 for r in raw if r.get("end_reason") == "natural_timeout"),
                    "n_wipe": sum(1 for r in raw if r.get("end_reason") == "natural_wipe"),
                    "mean_dest": round(sum(int(r.get("destruction", 0)) for r in raw) / max(1, len(raw)), 2),
                    "runs": [[int(r.get("stars", 0)), int(r.get("destruction", 0)), str(r.get("end_reason", ""))] for r in raw],
                }
                ver_cache[sig] = v_out
                return v_out

            va = _verify(search_res["exact_only"]["winner_plan"], search_res["exact_only"]["winner_sig"])
            vb = _verify(search_res["noisy_select"]["winner_plan"], search_res["noisy_select"]["winner_sig"])
            vb_atk = _verify(search_res["noisy_select"]["attack_plan"], search_res["noisy_select"]["attack_sig"])

            rec = {
                "case_id": cid,
                "analysis_group": grp,
                "order_run": list(modes),
                "plan_a_exact_only": {
                    "search": {k: v for k, v in search_res["exact_only"].items() if k not in ("winner_plan", "attack_plan")},
                    "verify": va,
                },
                "plan_b_noisy_select": {
                    "search": {k: v for k, v in search_res["noisy_select"].items() if k not in ("winner_plan", "attack_plan")},
                    "verify_winner": vb,
                    "verify_attack": vb_atk,
                },
            }
            per_base.append(rec)
            ta = search_res["exact_only"]["timing_s"]["total"]
            tb = search_res["noisy_select"]["timing_s"]["total"]
            na = search_res["exact_only"]["screen_evaluated"]
            nb_s = search_res["noisy_select"]["screen_evaluated"]
            nb_n = search_res["noisy_select"]["noisy_sims"]
            sel_m = search_res["noisy_select"]["selection_mode"]
            print(
                f"[{idx+1:2d}/{len(stage_a)}] {cid:16s} ({grp:13s}) | "
                f"A(exact): {ta:4.1f}s n={na:2d} -> 3*={va['n_3star']:2d}/{len(verify_seeds)} 1*={va['n_1star']:2d} dest={va['mean_dest']:5.1f}% | "
                f"B(noisy): {tb:4.1f}s n={nb_s:2d}+{nb_n:2d}({sel_m}) -> 3*={vb['n_3star']:2d}/{len(verify_seeds)} 1*={vb['n_1star']:2d} dest={vb['mean_dest']:5.1f}%",
                flush=True,
            )

    def _agg(sub: list[dict[str, Any]], key: str, vkey: str) -> dict[str, Any]:
        if not sub:
            return {"bases": 0}
        runs = sum(len(r[key][vkey]["runs"]) for r in sub)
        s3 = sum(r[key][vkey]["n_3star"] for r in sub)
        s1 = sum(r[key][vkey]["n_1star"] for r in sub)
        th = sum(r[key][vkey]["n_th"] for r in sub)
        to = sum(r[key][vkey]["n_timeout"] for r in sub)
        wp = sum(r[key][vkey]["n_wipe"] for r in sub)
        dest_sum = sum(x[1] for r in sub for x in r[key][vkey]["runs"])
        walls = [float(r[key]["search"]["timing_s"]["total"]) for r in sub]
        in_b = sum(1 for r in sub if r[key]["search"]["delivered_in_budget"])
        b_any3 = sum(1 for r in sub if r[key][vkey]["n_3star"] >= 1)
        b_rep3 = sum(1 for r in sub if r[key][vkey]["n_3star"] >= 2)
        return {
            "bases": len(sub),
            "runs": runs,
            "p3": round(s3 / max(1, runs), 4),
            "p_le1": round(s1 / max(1, runs), 4),
            "th_rate": round(th / max(1, runs), 4),
            "mean_dest": round(dest_sum / max(1, runs), 2),
            "n_3star": s3,
            "n_1star": s1,
            "n_timeout": to,
            "n_wipe": wp,
            "bases_any_3star": b_any3,
            "bases_rep_3star_ge2": b_rep3,
            "delivered_in_budget": f"{in_b}/{len(sub)}",
            "wall_p50_s": _percentile(walls, 0.50),
            "wall_p95_s": _percentile(walls, 0.95),
            "wall_max_s": round(max(walls), 2),
            "mean_screen_cands": round(sum(r[key]["search"]["screen_evaluated"] for r in sub) / len(sub), 1),
            "mean_noisy_sims": round(sum(r[key]["search"]["noisy_sims"] for r in sub) / len(sub), 1),
        }

    dev12 = [r for r in per_base if r["analysis_group"] == "development12"]
    reg4 = [r for r in per_base if r["analysis_group"] == "regression4"]
    out = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "config": {
            "budget_s": args.budget,
            "reserve_select_s": args.reserve,
            "max_screen_cands": args.max_screen,
            "workers": args.workers,
            "risk_cap": DEFAULT_RISK_CAP,
            "holdout_seeds": list(verify_seeds),
        },
        "elapsed_s": round(time.time() - t_all, 1),
        "summary": {
            "development12": {
                "plan_a_exact_only": _agg(dev12, "plan_a_exact_only", "verify"),
                "plan_b_noisy_winner": _agg(dev12, "plan_b_noisy_select", "verify_winner"),
                "plan_b_noisy_attack": _agg(dev12, "plan_b_noisy_select", "verify_attack"),
            },
            "regression4": {
                "plan_a_exact_only": _agg(reg4, "plan_a_exact_only", "verify"),
                "plan_b_noisy_winner": _agg(reg4, "plan_b_noisy_select", "verify_winner"),
                "plan_b_noisy_attack": _agg(reg4, "plan_b_noisy_select", "verify_attack"),
            },
            "all16": {
                "plan_a_exact_only": _agg(per_base, "plan_a_exact_only", "verify"),
                "plan_b_noisy_winner": _agg(per_base, "plan_b_noisy_select", "verify_winner"),
                "plan_b_noisy_attack": _agg(per_base, "plan_b_noisy_select", "verify_attack"),
            },
        },
        "bases": per_base,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== P4.10.7 25s BENCHMARK SUMMARY ===", flush=True)
    print(json.dumps(out["summary"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
