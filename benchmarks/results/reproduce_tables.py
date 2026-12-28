"""Reproduce all README and docs/benchmarks.md summary tables directly from committed per-base CSVs.

Run from repository root (no native engine required):
    python benchmarks/results/reproduce_tables.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent


def _pct(num: int, den: int) -> str:
    return f"{(100.0 * num / den):.1f}%" if den else "0.0%"


def _pctile(vals: list[float], q: float) -> float:
    s = sorted(vals)
    if not s:
        return 0.0
    # Matches benchmarks/p4_10_7_25s_bench.py::_percentile exactly
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
    return s[idx]


def compute_all() -> dict:
    with (HERE / "night2_per_base.csv").open(encoding="utf-8") as f:
        n2_rows = list(csv.DictReader(f))
    with (HERE / "live25s_per_base.csv").open(encoding="utf-8") as f:
        s25_rows = list(csv.DictReader(f))
    s25_meta = json.loads((HERE / "live25s_summary.json").read_text(encoding="utf-8"))

    dev12 = [r for r in n2_rows if r["analysis_group"] == "development12"]
    q1 = {
        "bases": len(dev12),
        "runs": sum(int(r["gm_v3_holdout_n"]) for r in dev12),
        "lane_v2_3star": sum(int(r["lane_v2_holdout_3star"]) for r in dev12),
        "lane_v2_1star": sum(int(r["lane_v2_holdout_1star"]) for r in dev12),
        "lane_v2_th": sum(int(r["lane_v2_holdout_th"]) for r in dev12),
        "lane_v2_mean_dest": round(sum(float(r["lane_v2_mean_dest"]) for r in dev12) / len(dev12), 2),
        "gm_v3_3star": sum(int(r["gm_v3_holdout_3star"]) for r in dev12),
        "gm_v3_1star": sum(int(r["gm_v3_holdout_1star"]) for r in dev12),
        "gm_v3_th": sum(int(r["gm_v3_holdout_th"]) for r in dev12),
        "gm_v3_mean_dest": round(sum(float(r["gm_v3_mean_dest"]) for r in dev12) / len(dev12), 2),
    }

    q2 = {
        "bases": len(n2_rows),
        "runs": sum(int(r["gm_v3_holdout_n"]) for r in n2_rows),
        "n_3star": sum(int(r["gm_v3_holdout_3star"]) for r in n2_rows),
        "n_1star": sum(int(r["gm_v3_holdout_1star"]) for r in n2_rows),
        "n_th": sum(int(r["gm_v3_holdout_th"]) for r in n2_rows),
        "mean_dest": round(sum(float(r["gm_v3_mean_dest"]) for r in n2_rows) / len(n2_rows), 2),
        "ge1": sum(int(r["gm_v3_holdout_3star"]) >= 1 for r in n2_rows),
        "ge2": sum(int(r["gm_v3_holdout_3star"]) >= 2 for r in n2_rows),
        "full16": sum(int(r["gm_v3_holdout_3star"]) == 16 for r in n2_rows),
    }

    q3 = {
        "bases": len(n2_rows),
        "deep_bases": sum(int(r["stage_c_deep_run"]) for r in n2_rows),
        "ge1": sum(int(r["merged_best_holdout_3star"]) >= 1 for r in n2_rows),
        "ge2": sum(int(r["merged_best_holdout_3star"]) >= 2 for r in n2_rows),
        "full16": sum(int(r["merged_best_holdout_3star"]) == 16 for r in n2_rows),
    }

    d12_25 = [r for r in s25_rows if r["analysis_group"] == "development12"]
    pa_t = [float(r["plan_a_total_s"]) for r in s25_rows]
    pb_t = [float(r["plan_b_total_s"]) for r in s25_rows]
    live25 = {
        "config": s25_meta["config"],
        "all16_plan_a_delivered": sum(int(r["plan_a_delivered"]) for r in s25_rows),
        "all16_plan_a_p50": round(_pctile(pa_t, 0.50), 2),
        "all16_plan_a_p95": round(_pctile(pa_t, 0.95), 2),
        "all16_plan_a_max": round(max(pa_t), 2),
        "all16_plan_b_delivered": sum(int(r["plan_b_delivered"]) for r in s25_rows),
        "all16_plan_b_p50": round(_pctile(pb_t, 0.50), 2),
        "all16_plan_b_p95": round(_pctile(pb_t, 0.95), 2),
        "all16_plan_b_max": round(max(pb_t), 2),
        "dev12_runs": len(d12_25) * 16,
        "dev12_plan_a_3star": sum(int(r["plan_a_n_3star"]) for r in d12_25),
        "dev12_plan_a_1star": sum(int(r["plan_a_n_1star"]) for r in d12_25),
        "dev12_plan_a_th": sum(int(r["plan_a_n_th"]) for r in d12_25),
        "dev12_plan_a_dest": round(sum(float(r["plan_a_mean_dest"]) for r in d12_25) / len(d12_25), 2),
        "dev12_plan_b_3star": sum(int(r["plan_b_n_3star"]) for r in d12_25),
        "dev12_plan_b_1star": sum(int(r["plan_b_n_1star"]) for r in d12_25),
        "dev12_plan_b_th": sum(int(r["plan_b_n_th"]) for r in d12_25),
        "dev12_plan_b_dest": round(sum(float(r["plan_b_mean_dest"]) for r in d12_25) / len(d12_25), 2),
    }
    return {"q1": q1, "q2": q2, "q3": q3, "live25": live25}


def main() -> None:
    res = compute_all()
    q1, q2, q3, l25 = res["q1"], res["q2"], res["q3"], res["live25"]
    print("=== Q1: Equal-Budget A/B (12 dev bases, 16 held-out empirical seeds = 192 runs/arm) ===")
    print(f"  lane_v2 : 3*={q1['lane_v2_3star']}/{q1['runs']} ({_pct(q1['lane_v2_3star'], q1['runs'])}), "
          f"<=1*={q1['lane_v2_1star']}/{q1['runs']} ({_pct(q1['lane_v2_1star'], q1['runs'])}), "
          f"TH={_pct(q1['lane_v2_th'], q1['runs'])}, dest={q1['lane_v2_mean_dest']}%")
    print(f"  gm_v3   : 3*={q1['gm_v3_3star']}/{q1['runs']} ({_pct(q1['gm_v3_3star'], q1['runs'])}), "
          f"<=1*={q1['gm_v3_1star']}/{q1['runs']} ({_pct(q1['gm_v3_1star'], q1['runs'])}), "
          f"TH={_pct(q1['gm_v3_th'], q1['runs'])}, dest={q1['gm_v3_mean_dest']}%")

    print("\n=== Q2: Preselected Single-Run Performance (Stage A+B, 198 bases, 3,168 held-out runs) ===")
    print(f"  gm_v3   : 3*={q2['n_3star']}/{q2['runs']} ({100.0*q2['n_3star']/q2['runs']:.2f}%), "
          f"<=1*={q2['n_1star']}/{q2['runs']} ({_pct(q2['n_1star'], q2['runs'])}), "
          f"TH={_pct(q2['n_th'], q2['runs'])}, dest={q2['mean_dest']}%")
    print(f"  Coverage: >=1/16={q2['ge1']}/{q2['bases']} ({_pct(q2['ge1'], q2['bases'])}), "
          f">=2/16={q2['ge2']}/{q2['bases']} ({_pct(q2['ge2'], q2['bases'])}), "
          f"16/16={q2['full16']}/{q2['bases']}")

    print(f"\n=== Q3: Post-Hoc Multi-Round Coverage (A+B + {q3['deep_bases']} Stage C deep bases, 198 bases) ===")
    print(f"  Coverage: >=1/16={q3['ge1']}/{q3['bases']} ({_pct(q3['ge1'], q3['bases'])}), "
          f">=2/16={q3['ge2']}/{q3['bases']} ({_pct(q3['ge2'], q3['bases'])}), "
          f"16/16={q3['full16']}/{q3['bases']}")

    print("\n=== Live 25s Wall-Clock Benchmark (timing: all 16 bases; outcomes: 12 dev bases = 192 runs/arm) ===")
    print(f"  Config  : budget_s={l25['config']['budget_s']}, reserve_select_s={l25['config']['reserve_select_s']}, "
          f"max_screen_cands={l25['config']['max_screen_cands']}, workers={l25['config']['workers']}")
    print(f"  Plan A (exact_only)   : delivered={l25['all16_plan_a_delivered']}/16, "
          f"P50/P95/max={l25['all16_plan_a_p50']}/{l25['all16_plan_a_p95']}/{l25['all16_plan_a_max']}s | "
          f"<=1*={l25['dev12_plan_a_1star']}/192 ({_pct(l25['dev12_plan_a_1star'], 192)}), "
          f"3*={l25['dev12_plan_a_3star']}/192 ({_pct(l25['dev12_plan_a_3star'], 192)}), "
          f"TH={_pct(l25['dev12_plan_a_th'], 192)}, dest={l25['dev12_plan_a_dest']}%")
    print(f"  Plan B (noisy_select) : delivered={l25['all16_plan_b_delivered']}/16, "
          f"P50/P95/max={l25['all16_plan_b_p50']}/{l25['all16_plan_b_p95']}/{l25['all16_plan_b_max']}s | "
          f"<=1*={l25['dev12_plan_b_1star']}/192 ({_pct(l25['dev12_plan_b_1star'], 192)}), "
          f"3*={l25['dev12_plan_b_3star']}/192 ({_pct(l25['dev12_plan_b_3star'], 192)}), "
          f"TH={_pct(l25['dev12_plan_b_th'], 192)}, dest={l25['dev12_plan_b_dest']}%")


if __name__ == "__main__":
    main()
