"""Reproduce all README and docs/benchmarks.md summary tables directly from committed per-base CSVs.

Run from repository root (no native engine required):
    python benchmarks/results/reproduce_tables.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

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


def _pctile_floor(vals: list[float], q: float) -> float:
    s = sorted(vals)
    if not s:
        return 0.0
    idx = min(len(s) - 1, max(0, int(len(s) * q)))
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

    # --- v0.2.0 Benchmarks (6-garrison multi-CC TH19 evaluation) ---
    with (HERE / "night4_200base_per_base.csv").open(encoding="utf-8") as f:
        n4_rows = list(csv.DictReader(f))
    n4_sm = [r for r in n4_rows if r["guardian"] == "smasher"]
    n4_runs = sum(int(r["n_runs"]) for r in n4_rows)
    n4_sm_runs = sum(int(r["n_runs"]) for r in n4_sm)
    night4 = {
        "bases": len(n4_rows),
        "runs": n4_runs,
        "old_3star": sum(int(r["old_3star"]) for r in n4_rows),
        "old_low": sum(int(r["old_low"]) for r in n4_rows),
        "old_dest": round(sum(float(r["old_mean_dest"]) for r in n4_rows) / len(n4_rows), 2),
        "new_3star": sum(int(r["new_3star"]) for r in n4_rows),
        "new_low": sum(int(r["new_low"]) for r in n4_rows),
        "new_dest": round(sum(float(r["new_mean_dest"]) for r in n4_rows) / len(n4_rows), 2),
        "smasher_bases": len(n4_sm),
        "smasher_runs": n4_sm_runs,
        "smasher_old_3star": sum(int(r["old_3star"]) for r in n4_sm),
        "smasher_old_low": sum(int(r["old_low"]) for r in n4_sm),
        "smasher_new_3star": sum(int(r["new_3star"]) for r in n4_sm),
        "smasher_new_low": sum(int(r["new_low"]) for r in n4_sm),
        "extra_total": sum(int(r["extra_total"]) for r in n4_rows),
    }

    with (HERE / "live25s_v2_3s2c_33reserve.csv").open(encoding="utf-8") as f:
        t2_rows = list(csv.DictReader(f))
    t2_runs = sum(int(r["n_runs"]) for r in t2_rows)
    t1s = [float(r["elapsed_1s6c_s"]) for r in t2_rows]
    t3s = [float(r["elapsed_3s2c_s"]) for r in t2_rows]
    live25_v2 = {
        "bases": len(t2_rows),
        "runs": t2_runs,
        "delivered_1s6c": sum(int(r["delivered_1s6c"]) for r in t2_rows),
        "p50_1s6c": round(_pctile_floor(t1s, 0.50), 2),
        "p95_1s6c": round(_pctile_floor(t1s, 0.95), 2),
        "max_1s6c": round(max(t1s), 2),
        "three_star_1s6c": sum(int(r["three_star_1s6c"]) for r in t2_rows),
        "low_star_1s6c": sum(int(r["low_star_1s6c"]) for r in t2_rows),
        "dest_1s6c": round(sum(float(r["mean_dest_1s6c"]) for r in t2_rows) / len(t2_rows), 2),
        "delivered_3s2c": sum(int(r["delivered_3s2c"]) for r in t2_rows),
        "p50_3s2c": round(_pctile_floor(t3s, 0.50), 2),
        "p95_3s2c": round(_pctile_floor(t3s, 0.95), 2),
        "max_3s2c": round(max(t3s), 2),
        "three_star_3s2c": sum(int(r["three_star_3s2c"]) for r in t2_rows),
        "low_star_3s2c": sum(int(r["low_star_3s2c"]) for r in t2_rows),
        "dest_3s2c": round(sum(float(r["mean_dest_3s2c"]) for r in t2_rows) / len(t2_rows), 2),
        "changed_winner": sum(int(r["changed_winner"]) for r in t2_rows),
        "extra_total": sum(int(r["extra_total"]) for r in t2_rows),
    }

    with (HERE / "funnel_32dev_p4119c.csv").open(encoding="utf-8") as f:
        t1_rows = list(csv.DictReader(f))
    t1_runs = sum(int(r["n_runs"]) for r in t1_rows)
    funnel = {
        "bases": len(t1_rows),
        "runs": t1_runs,
        "elim_beat_fin_bases": sum(int(r["elim_beat_fin"]) for r in t1_rows),
        "extra_total": sum(int(r["extra_total"]) for r in t1_rows),
    }
    for k in ("pool_best", "finalist_best", "winner_1s6c", "winner_3s2c", "incumbent_only", "winner_3s2c_inc"):
        funnel[f"{k}_3star"] = sum(int(r[f"{k}_3star"]) for r in t1_rows)
        funnel[f"{k}_low"] = sum(int(r[f"{k}_low"]) for r in t1_rows)
        funnel[f"{k}_dest"] = round(sum(float(r[f"{k}_dest"]) for r in t1_rows) / len(t1_rows), 2)
        funnel[f"{k}_cov"] = sum(int(r[f"{k}_3star"]) > 0 for r in t1_rows)

    with (HERE / "wizard_p0_20base_ablation.csv").open(encoding="utf-8") as f:
        w_rows = list(csv.DictReader(f))
    wizard_p0 = {"bases": len(w_rows), "runs_per_arm": len(w_rows) * 24}
    for arm in ("A", "B", "S", "C", "D", "E", "F", "G", "H"):
        wizard_p0[f"{arm}_3star"] = sum(int(r[f"{arm}_triples"]) for r in w_rows)
        wizard_p0[f"{arm}_low"] = sum(int(r[f"{arm}_low"]) for r in w_rows)
        wizard_p0[f"{arm}_dest"] = round(sum(float(r[f"{arm}_dest"]) for r in w_rows) / len(w_rows), 2)
        wizard_p0[f"{arm}_casts"] = sum(int(r[f"{arm}_casts"]) for r in w_rows)
        wizard_p0[f"{arm}_seen"] = sum(int(r[f"{arm}_seen"]) for r in w_rows)

    return {
        "q1": q1,
        "q2": q2,
        "q3": q3,
        "live25": live25,
        "night4": night4,
        "live25_v2": live25_v2,
        "funnel": funnel,
        "wizard_p0": wizard_p0,
    }


def main() -> None:
    res = compute_all()
    q1, q2, q3, l25 = res["q1"], res["q2"], res["q3"], res["live25"]
    n4, l25v2, fn, wiz = res["night4"], res["live25_v2"], res["funnel"], res["wizard_p0"]

    print("=== [v0.1.0] Q1: Equal-Budget A/B (12 dev bases × 16 held-out seeds = 192 runs/arm, 4 Ice Golems) ===")
    print(f"  lane_v2 : 3*={q1['lane_v2_3star']}/{q1['runs']} ({_pct(q1['lane_v2_3star'], q1['runs'])}), "
          f"<=1*={q1['lane_v2_1star']}/{q1['runs']} ({_pct(q1['lane_v2_1star'], q1['runs'])}), "
          f"TH={_pct(q1['lane_v2_th'], q1['runs'])}, dest={q1['lane_v2_mean_dest']}%")
    print(f"  gm_v3   : 3*={q1['gm_v3_3star']}/{q1['runs']} ({_pct(q1['gm_v3_3star'], q1['runs'])}), "
          f"<=1*={q1['gm_v3_1star']}/{q1['runs']} ({_pct(q1['gm_v3_1star'], q1['runs'])}), "
          f"TH={_pct(q1['gm_v3_th'], q1['runs'])}, dest={q1['gm_v3_mean_dest']}%")

    print("\n=== [v0.1.0] Q2/Q3: Night 2 198-Base Benchmark (4 Ice Golems, 3,168 held-out runs) ===")
    print(f"  Q2 preselected : 3*={q2['n_3star']}/{q2['runs']} ({100.0*q2['n_3star']/q2['runs']:.2f}%), "
          f"<=1*={q2['n_1star']}/{q2['runs']} ({_pct(q2['n_1star'], q2['runs'])}), "
          f"TH={_pct(q2['n_th'], q2['runs'])}, dest={q2['mean_dest']}%, >=1={q2['ge1']}/198, 16/16={q2['full16']}/198")
    print(f"  Q3 post-hoc    : >=1/16={q3['ge1']}/198 ({_pct(q3['ge1'], 198)}), >=2/16={q3['ge2']}/198, 16/16={q3['full16']}/198")

    print("\n=== [v0.1.0] Live 25s Benchmark v1 (16 bases timing; 12 dev bases = 192 runs/arm) ===")
    print(f"  Plan A : delivered={l25['all16_plan_a_delivered']}/16 P50/P95={l25['all16_plan_a_p50']}/{l25['all16_plan_a_p95']}s | "
          f"<=1*={l25['dev12_plan_a_1star']}/192 ({_pct(l25['dev12_plan_a_1star'], 192)}), 3*={l25['dev12_plan_a_3star']}/192 ({_pct(l25['dev12_plan_a_3star'], 192)})")
    print(f"  Plan B : delivered={l25['all16_plan_b_delivered']}/16 P50/P95={l25['all16_plan_b_p50']}/{l25['all16_plan_b_p95']}s | "
          f"<=1*={l25['dev12_plan_b_1star']}/192 ({_pct(l25['dev12_plan_b_1star'], 192)}), 3*={l25['dev12_plan_b_3star']}/192 ({_pct(l25['dev12_plan_b_3star'], 192)})")

    print(f"\n=== [v0.2.0] Night 4 Stage B: Guardian Gating + Smasher Counterplay + 3-Invis ({n4['bases']} bases × 6 CCs × 4 seeds = {n4['runs']} runs/arm) ===")
    print(f"  Old incumbent : 3*={n4['old_3star']}/{n4['runs']} ({100.0*n4['old_3star']/n4['runs']:.2f}%), "
          f"<2*={n4['old_low']}/{n4['runs']} ({100.0*n4['old_low']/n4['runs']:.2f}%), dest={n4['old_dest']}%")
    print(f"  New gated     : 3*={n4['new_3star']}/{n4['runs']} ({100.0*n4['new_3star']/n4['runs']:.2f}%), "
          f"<2*={n4['new_low']}/{n4['runs']} ({100.0*n4['new_low']/n4['runs']:.2f}%), dest={n4['new_dest']}% (extra={n4['extra_total']})")
    print(f"  Smasher ({n4['smasher_bases']} bases) : 3*={100.0*n4['smasher_old_3star']/n4['smasher_runs']:.2f}% -> {100.0*n4['smasher_new_3star']/n4['smasher_runs']:.2f}%, "
          f"<2*={100.0*n4['smasher_old_low']/n4['smasher_runs']:.2f}% -> {100.0*n4['smasher_new_low']/n4['smasher_runs']:.2f}%")

    print(f"\n=== [v0.2.0] Live 25s Benchmark v2: Pure 1s6c vs 3s2c ({l25v2['bases']} reserve bases × 24 fresh sims = {l25v2['runs']} runs/arm) ===")
    print(f"  1s6c : delivered={l25v2['delivered_1s6c']}/{l25v2['bases']} P50/P95/max={l25v2['p50_1s6c']}/{l25v2['p95_1s6c']}/{l25v2['max_1s6c']}s | "
          f"3*={l25v2['three_star_1s6c']}/{l25v2['runs']} ({100.0*l25v2['three_star_1s6c']/l25v2['runs']:.2f}%), "
          f"<2*={l25v2['low_star_1s6c']}/{l25v2['runs']} ({100.0*l25v2['low_star_1s6c']/l25v2['runs']:.2f}%), dest={l25v2['dest_1s6c']}%")
    print(f"  3s2c : delivered={l25v2['delivered_3s2c']}/{l25v2['bases']} P50/P95/max={l25v2['p50_3s2c']}/{l25v2['p95_3s2c']}/{l25v2['max_3s2c']}s | "
          f"3*={l25v2['three_star_3s2c']}/{l25v2['runs']} ({100.0*l25v2['three_star_3s2c']/l25v2['runs']:.2f}%), "
          f"<2*={l25v2['low_star_3s2c']}/{l25v2['runs']} ({100.0*l25v2['low_star_3s2c']/l25v2['runs']:.2f}%), dest={l25v2['dest_3s2c']}% (chg={l25v2['changed_winner']}/{l25v2['bases']}, extra={l25v2['extra_total']})")

    print(f"\n=== [v0.2.0] Candidate Loss Funnel & Incumbent Protection ({fn['bases']} paired_dev bases × 24 sims = {fn['runs']} runs) ===")
    for k in ("pool_best", "finalist_best", "winner_1s6c", "winner_3s2c", "incumbent_only", "winner_3s2c_inc"):
        print(f"  {k:16s}: 3*={fn[f'{k}_3star']:3d}/{fn['runs']} ({100.0*fn[f'{k}_3star']/fn['runs']:5.2f}%), "
              f"<2*={100.0*fn[f'{k}_low']/fn['runs']:5.2f}%, dest={fn[f'{k}_dest']:5.2f}%, cov={fn[f'{k}_cov']:2d}/{fn['bases']}")
    print(f"  Eliminated beat finalists: {fn['elim_beat_fin_bases']}/{fn['bases']} bases (extra={fn['extra_total']})")

    print(f"\n=== [v0.2.0] Dynamic Closed-Loop Wizard P0 Isolation ({wiz['bases']} balanced bases × 24 sims = {wiz['runs_per_arm']} runs/arm) ===")
    for arm, label in (("A", "9RL control"), ("B", "8RL empty"), ("S", "8RL+2Wiz shadow"), ("G", "8RL+2Wiz safe-grid 82s"), ("H", "8RL+2Wiz hall/110s")):
        print(f"  {arm} ({label:22s}): 3*={wiz[f'{arm}_3star']:3d}/{wiz['runs_per_arm']} ({100.0*wiz[f'{arm}_3star']/wiz['runs_per_arm']:5.2f}%), "
              f"1*={wiz[f'{arm}_low']}, dest={wiz[f'{arm}_dest']:5.2f}%, seen/casts={wiz[f'{arm}_seen']}/{wiz[f'{arm}_casts']}")


if __name__ == "__main__":
    main()
