"""P0 Benchmark: Simulator alignment regression check + Event-Driven live_step throughput benchmark."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.sim.offline_pool import AlignedReplayPool, runtime

REPLAY_DIR = ROOT / "datasets/replays/unstable"
TEST_REPLAYS = [
    ("replay4", REPLAY_DIR / "replay4_ts1798120058_sim.json"),
    ("replay6", REPLAY_DIR / "replay6_ts1798185911_sim.json"),
    ("replay7", REPLAY_DIR / "replay7_ts1798198123_sim.json"),
]


def prep_doc(doc: dict, end_tick: int = 11250) -> dict:
    d = copy.deepcopy(doc)
    d["cmd"] = [e for e in d["cmd"] if int(e.get("ct", 0)) != 7871]
    d["end_tick"] = end_tick
    return d


def run_fixed_step(pool: AlignedReplayPool, doc: dict, step_ticks: int = 10) -> tuple[dict, int]:
    d = prep_doc(doc, 11250)
    calls = 0
    with pool.session(d) as s:
        t = step_ticks
        res = None
        while t < 11250:
            res = s.live_step(t, (), buildings=True, actors=True, actor_visuals=True)
            calls += 1
            if res.get("ended") or res.get("destruction", 0) >= 100:
                break
            t += step_ticks
        if res is None or (not res.get("ended") and res.get("destruction", 0) < 100):
            res = s.live_step(11250, (), buildings=False, actors=False, actor_visuals=False)
            calls += 1
    return res, calls


def run_event_driven_step(pool: AlignedReplayPool, doc: dict) -> tuple[dict, int]:
    """Event-driven adaptive stepping matching GPT + Gemini merged P1 design:
    - Fast-forward to GW deploy
    - 24t during normal GW walk (actors only, no buildings)
    - 4t inside Fireball/Invisibility critical window (buildings + actors)
    - 8t during post-FB GW danger window up to Recall (actors only)
    - 32t during main push hero-ability window (actors only)
    - Single jump to end_tick=11250 after last monitored event
    """
    d = prep_doc(doc, 11250)
    gw_dep = next((e["c"]["base"]["t"] for e in d["cmd"] if e["ct"] == 7731 and e["c"].get("d") == 28000002), 500)
    fb_t = next((e["c"]["base"]["t"] for e in d["cmd"] if e["ct"] == 7060 and e["c"].get("d") == 28000002), gw_dep + 200)
    rec_t = next((e["c"]["base"]["t"] for e in d["cmd"] if e["ct"] == 7495 and e["c"].get("d") == 26000053), fb_t + 3000)
    last_cmd_t = max((e.get("c", {}).get("base", {}).get("t", 0) for e in d["cmd"]), default=rec_t)

    calls = 0
    with pool.session(d) as s:
        res = None
        t = max(gw_dep, 16)
        while t < min(last_cmd_t + 60, 11250):
            in_fb_win = (fb_t - 260 <= t <= fb_t + 16)
            in_danger_win = (fb_t + 16 < t <= rec_t + 20)
            if in_fb_win:
                need_b, need_a, step = (t >= fb_t - 240 and t <= fb_t + 4), True, 4
            elif in_danger_win:
                need_b, need_a, step = False, True, 8
            elif t < fb_t - 260:
                need_b, need_a, step = False, True, 24
            else:
                need_b, need_a, step = False, True, 32

            # Snap cleanly to critical boundary
            next_t = t + step
            if t < fb_t - 260 < next_t:
                next_t = fb_t - 260
            res = s.live_step(t, (), buildings=need_b, actors=need_a, actor_visuals=need_a)
            calls += 1
            if res.get("ended") or res.get("destruction", 0) >= 100:
                break
            t = next_t

        if res is None or (not res.get("ended") and res.get("destruction", 0) < 100):
            res = s.live_step(11250, (), buildings=False, actors=False, actor_visuals=False)
            calls += 1
    return res, calls


def main() -> int:
    docs = [(name, json.loads(p.read_text(encoding="utf-8"))) for name, p in TEST_REPLAYS]
    report = {"regression": {}, "throughput": {}}

    with runtime(apply_combat_patches=True) as opts:
        with AlignedReplayPool(8, **opts) as pool, ThreadPoolExecutor(max_workers=8) as ex:
            # 1. Zero-regression alignment check (both real 180s=11250t and orig end_tick)
            print("=== P0.1 Alignment Regression Check ===")
            for name, doc in docs:
                r_orig = pool.run(doc)
                r_180s = pool.run(prep_doc(doc, 11250))
                r_ev, calls = run_event_driven_step(pool, doc)
                report["regression"][name] = {
                    "orig_end_tick": doc.get("end_tick"),
                    "orig": [r_orig["stars"], r_orig["destruction"]],
                    "sim_180s": [r_180s["stars"], r_180s["destruction"]],
                    "event_driven_180s": [r_ev["stars"], r_ev["destruction"]],
                    "event_driven_calls": calls,
                    "exact_match": (r_180s["stars"] == r_ev["stars"] and r_180s["destruction"] == r_ev["destruction"]),
                }
                print(
                    f"  {name}: orig={r_orig['stars']}*{r_orig['destruction']}% | "
                    f"180s={r_180s['stars']}*{r_180s['destruction']}% | "
                    f"event_driven={r_ev['stars']}*{r_ev['destruction']}% (calls={calls}, match={report['regression'][name]['exact_match']})"
                )

            # 2. Throughput benchmarks using replay6 (full 180s complex Fireball battle)
            doc6 = docs[1][1]
            print("\n=== P0.2 Stepping Throughput Benchmark (replay6, 180s) ===")

            # (a) Open-loop 1-worker (4 runs)
            t0 = time.perf_counter()
            for _ in range(4):
                pool.run(prep_doc(doc6, 11250))
            dt = time.perf_counter() - t0
            ol_1w = 4.0 / dt
            print(f"  Open-loop 1-worker:       {ol_1w:6.2f} sims/s ({dt/4*1000:.0f} ms/sim)")

            # (b) Open-loop 8-worker (16 runs)
            t0 = time.perf_counter()
            list(ex.map(lambda _: pool.run(prep_doc(doc6, 11250)), range(16)))
            dt = time.perf_counter() - t0
            ol_8w = 16.0 / dt
            print(f"  Open-loop 8-worker:       {ol_8w:6.2f} sims/s ({dt/16*1000:.0f} ms/sim eff)")

            # (c) Fixed 10-tick full-state live_step 1-worker (1 run)
            t0 = time.perf_counter()
            _, c_fix = run_fixed_step(pool, doc6, step_ticks=10)
            dt = time.perf_counter() - t0
            fix_1w = 1.0 / dt
            print(f"  Fixed 10t full 1-worker:  {fix_1w:6.2f} sims/s ({dt*1000:.0f} ms/sim, calls={c_fix})")

            # (d) Event-driven adaptive live_step 1-worker (2 runs)
            t0 = time.perf_counter()
            c_ev = 0
            for _ in range(2):
                _, c_ev = run_event_driven_step(pool, doc6)
            dt = time.perf_counter() - t0
            ev_1w = 2.0 / dt
            print(f"  Event-driven 1-worker:    {ev_1w:6.2f} sims/s ({dt/2*1000:.0f} ms/sim, calls={c_ev})")

            # (e) Event-driven adaptive live_step 8-worker (16 runs)
            t0 = time.perf_counter()
            list(ex.map(lambda _: run_event_driven_step(pool, doc6), range(16)))
            dt = time.perf_counter() - t0
            ev_8w = 16.0 / dt
            print(f"  Event-driven 8-worker:    {ev_8w:6.2f} sims/s ({dt/16*1000:.0f} ms/sim eff, calls={c_ev})")

            report["throughput"] = {
                "open_loop_1w_sims_s": round(ol_1w, 2),
                "open_loop_8w_sims_s": round(ol_8w, 2),
                "fixed_10t_1w_sims_s": round(fix_1w, 2),
                "fixed_10t_calls": c_fix,
                "event_driven_1w_sims_s": round(ev_1w, 2),
                "event_driven_8w_sims_s": round(ev_8w, 2),
                "event_driven_calls": c_ev,
                "speedup_vs_fixed_10t": round(ev_1w / max(1e-6, fix_1w), 2),
            }

    out = ROOT / "results/p0_throughput_bench.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
