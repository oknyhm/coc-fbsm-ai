"""Load any TH19 layout JSON into a canonical maxed Legend 1 Fireball Super Minion sim document,
and generate the leakage-free D4-deduplicated 10 / 60 / 15 / 15 benchmark split.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from src.sim.fireball_solver import load_building_specs

ROOT = Path(__file__).resolve().parents[2]
BATCH1_DIR = ROOT / "layouts/th19-batch1"
CANONICAL_FIREBALL_TEMPLATE = ROOT / "datasets/replays/unstable/replay6_ts1798185911_sim.json"
SPLITS_PATH = ROOT / "datasets/th19_splits.json"

TESLA_ID = 1000019

_TEMPLATE_CACHE: dict[str, Any] | None = None


def _load_canonical_template() -> dict[str, Any]:
    global _TEMPLATE_CACHE
    if _TEMPLATE_CACHE is None:
        _TEMPLATE_CACHE = json.loads(CANONICAL_FIREBALL_TEMPLATE.read_text(encoding="utf-8"))
    return _TEMPLATE_CACHE


def _build_maxed_prototypes(tpl: dict[str, Any]) -> tuple[dict[int, dict], dict[int, dict], list[dict]]:
    """Extract canonical maxed 19.32.4 building/trap/heroFlag prototypes from replay6_sim.json."""
    b_proto: dict[int, dict] = {}
    for b in tpl["level"].get("buildings") or []:
        did = int(b["data"])
        if did not in b_proto or int(b.get("lvl", 0)) > int(b_proto[did].get("lvl", 0)):
            b_proto[did] = copy.deepcopy(b)
    t_proto: dict[int, dict] = {}
    for tr in tpl["level"].get("traps") or []:
        did = int(tr["data"])
        if did not in t_proto or int(tr.get("lvl", 0)) > int(t_proto[did].get("lvl", 0)):
            t_proto[did] = copy.deepcopy(tr)
    hf_protos = [copy.deepcopy(hf) for hf in (tpl["level"].get("heroFlags") or [])]
    return b_proto, t_proto, hf_protos


def layout_symmetry_family(layout_doc: dict[str, Any]) -> str:
    """D4 (rotations + reflections) + translation invariant hash of visible building footprints."""
    specs = load_building_specs()
    objs = layout_doc.get("village", {}).get("layout", {}).get("objects") or []
    rows: list[tuple[int, int, int, int, int]] = []
    for o in objs:
        if o.get("kind") != "building":
            continue
        gid = int(o["data"]["global_id"])
        if gid == TESLA_ID:
            continue
        sp = specs.get(gid)
        w = sp.width if sp else 3
        h = sp.height if sp else 3
        rows.append((gid, int(o["x"]), int(o["y"]), w, h))
    if not rows:
        return "empty"

    def _xform(r: tuple[int, int, int, int, int], k: int) -> tuple[int, int, int, int, int]:
        gid, x, y, w, h = r
        cx2, cy2 = 2 * x + w, 2 * y + h
        if k >= 4:
            cx2 = -cx2
        for _ in range(k % 4):
            cx2, cy2, w, h = -cy2, cx2, h, w
        return gid, cx2, cy2, w, h

    def _norm(k: int) -> list[tuple[int, int, int, int, int]]:
        pts = [_xform(r, k) for r in rows]
        dx = min(p[1] for p in pts)
        dy = min(p[2] for p in pts)
        return sorted((g, x - dx, y - dy, w, h) for g, x, y, w, h in pts)

    canon = min(_norm(k) for k in range(8))
    return hashlib.sha256(json.dumps(canon, separators=(",", ":")).encode()).hexdigest()[:16]


def build_batch1_splits(*, save: bool = True) -> dict[str, Any]:
    """Build deterministic D4-grouped leakage-free 10 / 60 / 15 / 15 split over th19-batch1."""
    manifest = json.loads((BATCH1_DIR / "manifest.json").read_text(encoding="utf-8"))
    entries = manifest.get("layouts") or []
    families: dict[str, list[str]] = {}
    for row in entries:
        lid = str(row["id"])
        p = BATCH1_DIR / f"{lid}.json"
        if not p.exists():
            continue
        fam = layout_symmetry_family(json.loads(p.read_text(encoding="utf-8")))
        families.setdefault(fam, []).append(lid)

    # Sort families deterministically by their lexicographically first layout ID
    grouped = sorted(families.items(), key=lambda kv: kv[1][0])
    debug_ids: list[str] = []
    train_ids: list[str] = []
    val_ids: list[str] = []
    test_ids: list[str] = []

    # Assign whole D4 symmetry families to splits (never split a family across train & val/test!)
    for fam, lids in grouped:
        if len(debug_ids) < 10:
            debug_ids.extend(lids)
        elif len(val_ids) < 15:
            val_ids.extend(lids)
        elif len(test_ids) < 15:
            test_ids.extend(lids)
        else:
            train_ids.extend(lids)

    # P4.9.1 P2: Merge standalone datasets/exposure_registry.json so regenerating splits NEVER wipes exposure flags!
    exposure_reg_path = SPLITS_PATH.parent / "exposure_registry.json"
    exposure_audit: dict[str, Any] | None = None
    if exposure_reg_path.exists():
        reg = json.loads(exposure_reg_path.read_text(encoding="utf-8"))
        exposed_set = set(reg.get("exposed_base_ids") or [])
        val_exp = sum(1 for x in val_ids if x in exposed_set)
        test_exp = sum(1 for x in test_ids if x in exposed_set)
        exposure_audit = {
            "audited_at": reg.get("audited_at"),
            "policy": reg.get("policy", "P4.9.1-P2"),
            "registry_file": str(exposure_reg_path.relative_to(ROOT)).replace("\\", "/"),
            "val_exposed": val_exp > 0,
            "test_exposed": test_exp > 0,
            "exposed_counts": {"val_exposed": val_exp, "test_exposed": test_exp},
            "note": reg.get("note", ""),
        }

    splits = {
        "schema": "th19-batch1-d4-splits-v1",
        "total_layouts": len(debug_ids) + len(train_ids) + len(val_ids) + len(test_ids),
        "unique_d4_families": len(grouped),
        **({"exposure_audit": exposure_audit} if exposure_audit is not None else {}),
        "counts": {
            "debug": len(debug_ids),
            "train": len(train_ids),
            "val": len(val_ids),
            "test": len(test_ids),
        },
        "debug": debug_ids,
        "train": train_ids,
        "val": val_ids,
        "test": test_ids,
    }
    if save:
        SPLITS_PATH.parent.mkdir(parents=True, exist_ok=True)
        SPLITS_PATH.write_text(json.dumps(splits, indent=2, ensure_ascii=False), encoding="utf-8")
    return splits


def training_castle(doc, *, seed: int, scenario="auto", weights=None):
    """Six ranked scenarios. legacy_auto reproduces the old three-way curriculum."""
    from src.sim.garrison import configure_defense
    from random import Random
    from src.planning.macro_plan import analyze_base
    import math
    if scenario == "legacy_auto":
        groups = ("ice4", "ice2_golem", "hunters_furnace")
        base = analyze_base(doc["level"], include_fireball_candidates=False)
        dist = min((math.dist(base.cc_xy,p) for p in base.redline_tiles), default=50)
        # Curriculum heuristic, not an estimate of real opponent frequencies.
        scenario = Random(seed).choices(list(groups), weights=(1,1,4) if dist <= 10 else (3,3,1))[0]
    return configure_defense(doc, castle=scenario, seed=seed, **({"weights": weights} if weights is not None else {}))


def load_th19_layout_as_legend1_doc(
    layout_path: Path,
    *,
    gold: int = 33_000_000,
    seed: int = 1798200001,
    training_cc_seed: int | None = None,
    castle: str | None = None,
    guardian: str | None = None,
    variant: str | None = None,
) -> dict[str, Any]:
    """Convert any ``th19-batch1`` layout JSON into a runnable maxed TH19 Legend 1 Fireball SM sim doc."""
    tpl = _load_canonical_template()
    b_proto, t_proto, hf_protos = _build_maxed_prototypes(tpl)

    raw = json.loads(layout_path.read_text(encoding="utf-8"))
    objs = raw["village"]["layout"]["objects"]

    doc = copy.deepcopy(tpl)
    doc["timestamp"] = int(seed)
    doc["battleModifier"] = 92000001  # Legend 1
    doc["end_tick"] = 11250
    doc["cmd"] = [copy.deepcopy(e) for e in tpl["cmd"] if int(e.get("ct", 0)) in (7130, 8040)]

    # Normalize attacker gold for deterministic RNG parity
    for r in doc["attacker"].get("resources") or []:
        if int(r.get("id", 0)) == 3000001:
            r["cnt"] = int(gold)

    buildings: list[dict[str, Any]] = []
    traps: list[dict[str, Any]] = []
    hero_flags: list[dict[str, Any]] = []
    b_uid = 500000000
    t_uid = 504000000
    hf_uid = 510000000

    for o in objs:
        kind = o.get("kind")
        gid = int(o["data"]["global_id"])
        x, y = int(o["x"]), int(o["y"])
        st = o.get("state") or {}
        if kind == "building":
            entry = copy.deepcopy(b_proto.get(gid, {"data": gid, "lvl": 0}))
            entry["data"] = gid
            entry["id"] = b_uid
            b_uid += 1
            entry["x"] = x
            entry["y"] = y
            if "aim_angle" in st and st["aim_angle"] is not None:
                entry["aim_angle"] = int(st["aim_angle"])
            elif o.get("orientation") is not None:
                entry["aim_angle"] = int(o["orientation"])
            if "attack_mode" in st and st["attack_mode"] is not None:
                entry["attack_mode"] = bool(st["attack_mode"])
            if "attack_mode_weapon" in st and st["attack_mode_weapon"] is not None:
                entry["attack_mode_weapon"] = int(st["attack_mode_weapon"])
            if "m_currentGuardians_0" in st and st["m_currentGuardians_0"] is not None:
                entry["m_currentGuardians_0"] = int(st["m_currentGuardians_0"])
            buildings.append(entry)
        elif kind == "trap":
            entry = copy.deepcopy(t_proto.get(gid, {"data": gid, "lvl": 0}))
            entry["data"] = gid
            entry["id"] = t_uid
            t_uid += 1
            entry["x"] = x
            entry["y"] = y
            if "air_mode" in st and st["air_mode"] is not None:
                entry["air_mode"] = int(st["air_mode"])
            traps.append(entry)
        elif kind == "hero_flag" or gid == 94000000:
            proto = hf_protos[len(hero_flags) % len(hf_protos)] if hf_protos else {"data": 94000000}
            entry = copy.deepcopy(proto)
            entry["data"] = 94000000
            entry["id"] = hf_uid
            hf_uid += 1
            entry["x"] = x
            entry["y"] = y
            if "m_defendingHero_0" in st and st["m_defendingHero_0"] is not None:
                entry["m_defendingHero_0"] = int(st["m_defendingHero_0"])
            hero_flags.append(entry)

    doc["level"]["buildings"] = buildings
    doc["level"]["traps"] = traps
    if hero_flags:
        doc["level"]["heroFlags"] = hero_flags
    if guardian is not None or variant is not None:
        from src.sim.garrison import configure_defense
        doc = configure_defense(doc, guardian=guardian, variant=variant)
    if castle is not None or training_cc_seed is not None:
        doc = training_castle(doc, seed=training_cc_seed or 0, scenario=castle or "auto")
    return doc
