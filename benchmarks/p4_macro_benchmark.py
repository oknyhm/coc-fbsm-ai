"""P4 Benchmark: Autonomous base-agnostic Fireball Super Minion MacroPlan search on:
  - 3 real Legend 1 human bases (Base A / replay4, Base B / replay6, Base C / replay7) — ZERO human cmds!
  - 10 D4-deduplicated debug bases from layouts/th19-batch1 (maxed TH19 Legend 1 + 4x Ice Golem CC).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.sim.base_loader import BATCH1_DIR, SPLITS_PATH, build_batch1_splits, load_th19_layout_as_legend1_doc
from src.planning.macro_search import search_base_macro_plan
from src.sim.offline_pool import AlignedReplayPool, runtime

REAL_BASES = [
    ("BaseA_r4", ROOT / "datasets/replays/unstable/replay4_ts1798120058_sim.json"),
    ("BaseB_r6", ROOT / "datasets/replays/unstable/replay6_ts1798185911_sim.json"),
    ("BaseC_r7", ROOT / "datasets/replays/unstable/replay7_ts1798198123_sim.json"),
]


def main() -> int:
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8")) if SPLITS_PATH.exists() else build_batch1_splits(save=True)
    debug_ids = splits["debug"]
    print(f"Loaded D4 splits: {splits['counts']} (unique families={splits['unique_d4_families']})", flush=True)

    # Strip human commands from Base A/B/C so search is 100% blind!
    targets: list[tuple[str, dict]] = []
    for name, p in REAL_BASES:
        doc = json.loads(p.read_text(encoding="utf-8"))
        doc["cmd"] = [e for e in doc["cmd"] if int(e.get("ct", 0)) in (7130, 8040)]
        targets.append((name, doc))
    for lid in debug_ids:
        targets.append((lid, load_th19_layout_as_legend1_doc(BATCH1_DIR / f"{lid}.json")))

    report: dict = {"splits_counts": splits["counts"], "bases": {}, "summary": {}}
    t_all = time.perf_counter()

    with runtime(apply_combat_patches=True) as opts:
        with AlignedReplayPool(8, **opts) as pool, ThreadPoolExecutor(max_workers=8) as ex:
            for idx, (bname, bdoc) in enumerate(targets):
                res = search_base_macro_plan(
                    pool,
                    ex,
                    bdoc,
                    max_initial=40,
                    round2_elites=8,
                    round2_mutants=18,
                    round2_seeds=4,
                    verify_seeds=16,
                    seed=2026 + idx * 17,
                )
                report["bases"][bname] = res
                if res.get("ok"):
                    v = res["winner_verify_empirical"]
                    lo, hi = v["p3_wilson_95"]
                    print(
                        f"[{idx+1:2d}/{len(targets)}] {bname:16s} | tag={res['winner_tag']:24s} | "
                        f"exact={res['winner_exact'][0]}*{res['winner_exact'][1]:3d}% | "
                        f"Emp16={v['three_stars']:2d}/16 ({v['p3']*100:5.1f}% CI[{lo*100:.0f}-{hi*100:.0f}%]) "
                        f"D={v['mean_dest_pct']:5.1f}% S={v['score_S']:+.3f} | "
                        f"search={res['search_elapsed_s']:.1f}s sims={res['total_sims']}",
                        flush=True,
                    )
                else:
                    print(f"[{idx+1:2d}/{len(targets)}] {bname:16s} FAILED: {res}", flush=True)

    # Aggregate summary
    ok_rows = [r for r in report["bases"].values() if r.get("ok")]
    if ok_rows:
        exact_3 = sum(1 for r in ok_rows if r["winner_exact"][0] == 3)
        any_emp_3 = sum(1 for r in ok_rows if r["winner_verify_empirical"]["three_stars"] > 0)
        mean_d = sum(r["winner_verify_empirical"]["mean_dest_pct"] for r in ok_rows) / len(ok_rows)
        mean_p3 = sum(r["winner_verify_empirical"]["p3"] for r in ok_rows) / len(ok_rows)
        mean_s = sum(r["winner_verify_empirical"]["score_S"] for r in ok_rows) / len(ok_rows)
        mean_t = sum(r["search_elapsed_s"] for r in ok_rows) / len(ok_rows)
        report["summary"] = {
            "bases_tested": len(ok_rows),
            "bases_with_exact_3star": exact_3,
            "bases_with_empirical_3star": any_emp_3,
            "mean_empirical_p3_pct": round(mean_p3 * 100.0, 2),
            "mean_empirical_dest_pct": round(mean_d, 2),
            "mean_score_S": round(mean_s, 4),
            "mean_search_s": round(mean_t, 2),
            "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        }
        print("\n=== P4 SUMMARY ===", json.dumps(report["summary"], indent=2), flush=True)

    out = ROOT / "results/p4_macro_benchmark.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
