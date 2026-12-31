"""Compact, reproducible artifacts for offline replay analysis."""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def new_run(root):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(root) / (stamp + "_" + uuid4().hex[:8])
    out.mkdir(parents=True, exist_ok=False)
    return out


def save_setup(folder, base, config, profile, **params):
    root = Path(__file__).resolve().parents[2]
    sources = [*root.glob("src/**/*.py"), root / "benchmarks/p4_10_5_gm_v3_bench.py"]
    hashes = {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in sorted(sources)}
    sig = hashlib.sha256(json.dumps(base, sort_keys=True).encode()).hexdigest()
    write_json(folder / "base.json", base)
    write_json(folder / "setup.json", dict(base_sha256=sig, config=asdict(config),
               noise=asdict(profile), parameters=params, source_sha256=hashes))


def command_tick(command):
    payload = command["c"]
    return int(payload.get("base", payload)["t"])


def viewer_doc(base, result, *, end_tick=None):
    # Keep the actual deployment offset of unified battles. Siege release (7855)
    # stores the time directly in c.t, not c.base.t.
    doc = copy.deepcopy(base)
    # Extending a natural wipe to the viewer's nominal limit lets lingering
    # projectiles change destruction after the closed-loop label was recorded.
    final_tick = int((result.get("battle_clock") or {}).get("final_tick") or result.get("finalTick") or 0)
    end = int(end_tick) if end_tick is not None else (final_tick if final_tick > 0 else 11250)
    commands = [c for c in result["executed_commands"] if c["ct"] not in (7130, 8040, 7871)]
    if any(command_tick(c) > end for c in commands):
        raise ValueError("Refusing to truncate a replay with late commands")
    doc.update(cmd=copy.deepcopy(commands), end_tick=end)
    for building in doc["level"]["buildings"]:
        if building["data"] == 1000070 and building.get("lvl", 0) > 9:
            building["lvl"] = 9
    doc.pop("_phase_meta", None)
    doc.pop("_lane_support", None)
    return doc


def check_score(result, native):
    expected = (result["stars"], result["destruction"])
    obtained = (native["stars"], native["destruction"])
    if expected != obtained or native.get("status", 0) or native.get("pendingCommands", 0):
        raise ValueError(f"Replay differs: {expected} vs {obtained}, status={native.get('status')}, pending={native.get('pendingCommands')}")


def capture(pool, base, result, folder, name, *, interval=24):
    """Re-run issued commands independently. Sampling never feeds decisions back into the original battle."""
    doc = viewer_doc(base, result)
    ticks = list(range(0, doc["end_tick"], interval)) + [doc["end_tick"]]
    native = pool.run(doc, ticks, actor_ticks=ticks, actor_health=True, actor_visuals=True)
    check_score(result, native)
    folder = Path(folder)
    target = folder / "replays" / f"{name}.json"
    write_json(target, doc)
    trace = folder / "traces" / f"{name}.json.gz"
    trace.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(trace, "wt", encoding="utf-8", compresslevel=2) as f:
        json.dump(native, f, separators=(",", ":"))
    return dict(name=name, stars=native["stars"], destruction=native["destruction"],
                end_tick=doc["end_tick"], frames=len(native["frames"]), interval=interval,
                commands=len(doc["cmd"]), sha256=hashlib.sha256(target.read_bytes()).hexdigest())


def save_attempt(folder, plan, result, seed, *, provenance=None):
    # Preserve events, command audit, actual commands, seed, clock and final
    # state. The base/config are shared per run, compiled plan is stored separately.
    folder = Path(folder)
    write_json(folder / f"s{seed}.json", dict(
        seed=seed, plan=asdict(plan), provenance=provenance,
        result={k: v for k, v in result.items() if not k.endswith("Microseconds")}))
