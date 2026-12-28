"""P3: 32-seed Open-Loop vs Closed-Loop Skill Ablation on Tier B & Empirical noise profiles."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.sim.battle_state import LatencyModel
from src.sim.closed_loop_sim import ClosedLoopConfig
from src.sim.offline_pool import AlignedReplayPool, runtime
from src.sim.robustness_eval import evaluate_suite

REPLAYS = [
    ("replay4", ROOT / "datasets/replays/unstable/replay4_ts1798120058_sim.json"),
    ("replay6", ROOT / "datasets/replays/unstable/replay6_ts1798185911_sim.json"),
    ("replay7", ROOT / "datasets/replays/unstable/replay7_ts1798198123_sim.json"),
]

ABLATIONS: list[tuple[str, ClosedLoopConfig]] = [
    ("open_loop", ClosedLoopConfig.open_loop()),
    (
        "plus_fireball",
        ClosedLoopConfig(
            enable_fireball=True,
            enable_recall=False,
            enable_hero_guard=False,
            latency=LatencyModel.empirical_1280x960(),
        ),
    ),
    (
        "plus_recall",
        ClosedLoopConfig(
            enable_fireball=False,
            enable_recall=True,
            enable_hero_guard=False,
            latency=LatencyModel.empirical_1280x960(),
        ),
    ),
    (
        "full_closed_loop",
        ClosedLoopConfig(
            enable_fireball=True,
            enable_recall=True,
            enable_hero_guard=True,
            latency=LatencyModel.empirical_1280x960(),
        ),
    ),
]


def main() -> int:
    seeds_32 = tuple(range(1, 33))
    profiles = ("exact", "tier_b", "empirical")
    report: dict = {"seeds": 32, "latency": LatencyModel.empirical_1280x960().__dict__, "replays": {}}
    t_all = time.perf_counter()

    with runtime(apply_combat_patches=True) as opts:
        with AlignedReplayPool(8, **opts) as pool, ThreadPoolExecutor(max_workers=8) as ex:
            for rname, rpath in REPLAYS:
                doc = json.loads(rpath.read_text(encoding="utf-8"))
                report["replays"][rname] = {}
                print(f"\n================ P3 ABLATION (32 seeds): {rname} ================", flush=True)
                for aname, cfg in ABLATIONS:
                    report["replays"][rname][aname] = {}
                    parts = []
                    for pname in profiles:
                        t0 = time.perf_counter()
                        res = evaluate_suite(pool, ex, doc, profile_name=pname, cfg=cfg, seeds=seeds_32)
                        dt = time.perf_counter() - t0
                        res["elapsed_s"] = round(dt, 2)
                        res["sims_per_s"] = round(res["n"] / max(1e-6, dt), 2)
                        report["replays"][rname][aname][pname] = res
                        if pname == "exact":
                            r0 = res["runs"][0]
                            parts.append(f"exact={r0[0]}*{r0[1]}%")
                        else:
                            lo, hi = res["p3_wilson_95"]
                            parts.append(
                                f"{pname}={res['three_stars']}/32({res['p3']*100:.1f}% CI[{lo*100:.0f}-{hi*100:.0f}%], "
                                f"D={res['mean_dest_pct']:.1f}%, S={res['score_S']:+.3f}, {res['sims_per_s']:.1f}/s, calls={res['mean_step_calls']:.0f})"
                            )
                    print(f"  [{aname:16s}] " + " | ".join(parts), flush=True)

    report["total_elapsed_s"] = round(time.perf_counter() - t_all, 2)
    out = ROOT / "results/p3_closed_loop_ablation.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out} (total {report['total_elapsed_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
