"""P4.10.2. One persistent WSL pool. Each attempt has its own immutable prefix."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import signal
import time
import traceback

from benchmarks.p4_10_report import ROOT, BUDGETS, atomic, read, row, summarize, event, stamp
from src.planning.anytime_search import run_search, verify_winner, CFG, PROFILE, VERIFY
from src.planning.macro_search import search_base_macro_plan, _canonical_sha
from src.sim.base_loader import (BATCH1_DIR, SPLITS_PATH, CANONICAL_FIREBALL_TEMPLATE,
                                 layout_symmetry_family, load_th19_layout_as_legend1_doc)
from src.sim.offline_pool import runtime, AlignedReplayPool

LIST = ROOT / "docs/p4-10-2-night1.csv"
SMOKE_SEEDS = tuple(range(410201, 410217))


def code_id():
    files = [*sorted((ROOT / "src").rglob("*.py")),
             *sorted((ROOT / "benchmarks").glob("p4_10*.py")), CANONICAL_FIREBALL_TEMPLATE]
    h = hashlib.sha256()
    for p in sorted(files, key=lambda x: x.relative_to(ROOT).as_posix()):
        h.update(p.relative_to(ROOT).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def load_doc(r):
    p = ROOT / r["path"]
    if r["source"] == "replay":
        doc = read(p)
        doc["cmd"] = [e for e in doc["cmd"] if int(e["ct"]) in (7130, 8040)]
    else:
        doc = load_th19_layout_as_legend1_doc(p)
    if doc["battleModifier"] != 92000001 or [(e["id"], e["cnt"]) for e in
            doc["defender"]["alliance_units"]] != [(4000058, 4)]:
        raise ValueError("Unexpected modifier or defending garrison")
    if len(doc["level"]["heroFlags"]) != 4 or not doc["level"]["traps"]:
        raise ValueError("Incomplete base")
    if r.get("input_sha") and _canonical_sha(doc) != r["input_sha"]:
        raise ValueError("Frozen input changed")
    return doc


def prepare(out, smoke=False):
    if (out / "plan.json").exists():
        raise FileExistsError("Use the saved plan")
    splits = read(SPLITS_PATH)
    blocked = {layout_symmetry_family(read(BATCH1_DIR / (k + ".json")))
               for k in splits["val"] + splits["test"]}
    with LIST.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if smoke:
        rows = [next(r for r in rows if r["case_id"] == "th19-atrasis-09")]
    used = set()
    for r in rows:
        doc = load_doc(r)
        family = layout_symmetry_family({"village": {"layout": {"objects": [
            dict(kind="building", data=dict(global_id=b["data"]), x=b["x"], y=b["y"])
            for b in doc["level"]["buildings"]]}}})
        if family in used or family in blocked or family != r["d4_family"]:
            raise ValueError(f"Duplicate, reserved or changed family {r['case_id']}")
        used.add(family)
        r["input_sha"] = _canonical_sha(doc)
        required = [b for b in BUDGETS if b <= int(r["max_search_s"])]
        if required != list(map(int, r["checkpoints_s"].split("|"))) or int(r["heldout_per_snapshot"]) != 16:
            raise ValueError("Invalid budget")
        r["required"] = [5, 25, 34] if smoke else required
        r["optional_long"] = required[-1] == 600 and not smoke
    if not smoke and (len(used) != 200 or sum(r["required"][-1] for r in rows) != 24160):
        raise ValueError("Unexpected night list")
    # Keep the four flexible promotions last. Only time remaining affects promotion.
    rows.sort(key=lambda r: r["optional_long"])
    plan = dict(schema="p4.10.2-night-v1", code_sha=code_id(), created=stamp(), smoke=smoke,
                workers=8, cfg=asdict(CFG), noise=asdict(PROFILE), combat_patches=True,
                seed=4102, heldout=list(SMOKE_SEEDS if smoke else VERIFY), cases=rows)
    atomic(out / "plan.json", plan)
    return plan


def finished(out, cases):
    data = {}
    for case in cases:
        key = case["case_id"]
        p = out / "cases" / key / "done.json"
        if p.exists():
            data[key] = read(p)
    return data


def attempt_path(root):
    root.mkdir(parents=True, exist_ok=True)
    all_dirs = sorted(root.glob("run-*"))
    # A complete search can resume independent verification only. Never splice
    # a stopped trajectory into a new search.
    if all_dirs and (all_dirs[-1] / "locked.json").is_file():
        return all_dirs[-1]
    path = root / f"run-{len(all_dirs) + 1:03d}"
    path.mkdir()
    return path


def execute(case, doc, budgets, out, plan, pool, ex, pulse):
    key = case["case_id"]
    root = out / "cases" / key
    path = attempt_path(root)
    folder = path.relative_to(out).as_posix()
    lock = path / "locked.json"
    if not lock.exists():
        started = time.monotonic()
        atomic(path / "input.json", doc)
        event(out, "search", case=key, family=case["d4_family"], folder=folder, budgets=budgets)

        def save(limit, snap):
            if snap["last_completed_s"] > limit:
                raise ValueError("Post-deadline snapshot")
            atomic(path / f"snapshot-{limit}.json", snap)
            event(out, "snapshot", case=key, budget=limit, status=snap["selection_status"],
                  counters=snap["counters"])
            pulse("snapshot", budget=limit)

        run_search(pool, ex, doc, budgets, save, seed=plan["seed"],
                   beat=lambda x: pulse("search", **x))
        atomic(lock, dict(budgets=budgets, search_wall_s=time.monotonic() - started, closed=stamp()))
    # Lock every budget before using even one verification result.
    meta = read(lock)
    rows = []
    for b in meta["budgets"]:
        pulse("verify", budget=b)
        s = read(path / f"snapshot-{b}.json")
        vpath = path / f"verify-{b}.json"
        if not vpath.exists():
            t = time.monotonic()
            v = verify_winner(pool, ex, doc, s, seeds=tuple(plan["heldout"]))
            v["wall_s"] = time.monotonic() - t
            atomic(vpath, v)
        v = read(vpath)
        rows.append(row(case, folder, s, v))
    result = dict(folder=folder, rows=rows, finished=stamp(), **meta)
    atomic(root / "done.json", result)
    return result


def baseline(out, cases, plan, pool, ex, left, pulse):
    """Separate production controls, never used to rank the anytime candidates."""
    controls = out / "controls"
    controls.mkdir(exist_ok=True)
    priority = sorted(cases, key=lambda r: r["cohort"] != "diagnostic")
    for r in priority:
        if left() < 80 or (out / "STOP").exists():
            return
        key = r["case_id"]
        path = controls / (key + ".json")
        if path.exists():
            continue
        pulse("production_control", case_id=key)
        event(out, "production_control", case=key)
        try:
            doc = load_doc(r)
            t = time.monotonic()
            result = search_base_macro_plan(pool, ex, doc, time_budget_s=25, verify_seeds=0, seed=4102)
            wall = time.monotonic() - t
            result.update(request_to_plan_s=wall, delivered_in_25s=wall <= 25)
            if result.get("ok"):
                from src.planning.macro_plan import MacroPlan, compile_macro_plan
                from src.sim.robustness_eval import evaluate_suite
                p = MacroPlan(**result["winner_plan"])
                result["independent_control"] = evaluate_suite(
                    pool, ex, compile_macro_plan(p, doc), profile_name="empirical",
                    cfg=CFG, seeds=plan["heldout"])
            atomic(path, result)
        except Exception:
            event(out, "control_error", case=key, error=traceback.format_exc())


def work(out):
    plan = read(out / "plan.json")
    if plan["code_sha"] != code_id():
        raise ValueError("Code changed since plan freeze")
    cases = plan["cases"]
    completed = finished(out, cases)
    meta = read(out / "control.json")
    hard_end = time.monotonic() + min(meta["duration_s"], meta["end_epoch"] - time.time())

    def left():
        return min(hard_end - time.monotonic(), meta["end_epoch"] - time.time())

    key = None
    last_beat = 0

    def pulse(phase, **data):
        nonlocal last_beat
        if (out / "STOP").exists() or left() < 12:
            raise SystemExit(0)
        signal.alarm(180)
        now = time.monotonic()
        if phase == "search" and now - last_beat < 12:
            return
        last_beat = now
        info = dict(case_id=key, phase=phase, updated=stamp(), remaining_s=round(left(), 1),
                    done=len(completed), total=len(cases), linux_pid=os.getpid())
        info.update(data)
        atomic(out / "heartbeat.json", info)

    pulse("initializing")
    event(out, "worker_ready", pid=os.getpid(), done=len(completed))
    with runtime(apply_combat_patches=True) as opts, AlignedReplayPool(8, **opts) as pool, \
            ThreadPoolExecutor(max_workers=8) as ex:
        remaining = [r for r in cases if r["case_id"] not in completed]
        failures = 0
        for i, case in enumerate(remaining):
            key = case["case_id"]
            pulse("loading")
            root = out / "cases" / key
            if len(list(root.glob("error-*.json"))) >= 2:
                event(out, "error_limit", case=key)
                continue
            tries = len(list(root.glob("run-*")))
            if tries >= 2 and not any(root.glob("run-*/locked.json")):
                event(out, "retry_limit", case=key)
                continue
            budgets = list(case["required"])
            future = sum(r["required"][-1] + 7 * len(r["required"]) + 2 for r in remaining[i + 1:])
            if case["optional_long"] and left() >= future + 1800 + 4 * 7 + 80:
                budgets.append(1800)
            if not plan["smoke"]:
                # Keep time for unstarted short cases even after a worker restart.
                while len(budgets) > 1 and left() < budgets[-1] + 34 * (len(remaining) - i - 1) + 60:
                    budgets.pop()
                if left() < 55:
                    break
            try:
                result = execute(case, load_doc(case), budgets, out, plan, pool, ex, pulse)
                completed[key] = result
                failures = 0
                event(out, "done", case=key, n=len(completed), budgets=result["budgets"])
                summarize(out, completed, len(cases), "运行中")
            except Exception:
                failures += 1
                err = traceback.format_exc()
                atomic(root / f"error-{time.time_ns()}.json", dict(at=stamp(), error=err))
                event(out, "case_error", case=key, error=err)
                if failures >= 2 or plan["smoke"]:
                    raise
        if len(completed) < len(cases) and left() > 90 and not plan["smoke"]:
            retry = [r for r in cases if r["case_id"] not in completed]
            for r in retry:
                root = out / "cases" / r["case_id"]
                if len(list(root.glob("error-*.json"))) < 2 and len(list(root.glob("run-*"))) < 2:
                    return 75
        if len(completed) == len(cases) and not plan["smoke"]:
            baseline(out, cases, plan, pool, ex, left, pulse)
    signal.alarm(0)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    raise SystemExit(work(args.directory))
