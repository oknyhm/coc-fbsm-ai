"""Canonical replay/simulation alignment helpers eliminating the three systematic
drifts between offline 19.32.4 simulation and live 19.32.18/19.32.23 Atrasis battles.

Verified root causes addressed here (without modifying NathanNT-engine binaries):
  1. Missing ``attacker.resources`` Gold (``id=3000001``):
     ``spawnDefendingHero`` computes each defending hero's starting patrol waypoint via
     ``((hero_global_id * 10 + attacker_gold) & 0x7fffffff) % patrol_path_size``.
     Synthetic NathanNT fixtures leave ``cnt=-5`` (``-5 % 8 == 3``), shifting all four
     defending heroes off their live patrol phase.
  2. Missing ``globals.KillSwitches.WardenGroupRefreshInterval`` (live: ``1800``):
     When Grand Warden's ``m_friendlyGroup`` is cleared (e.g. by death-freeze),
     ``selectSupportTarget`` clamps ``m_groupTimer`` to ``min(m_groupTimer, interval)``
     only if ``interval > 0``. Leaving it at ``0`` prevents Warden from refreshing its
     group after thawing and causes fallback targeting divergence.
  3. Missing ``globals.KillSwitches.MinRangeForAvoidingWallsInAttackPositionSelection``
     (live: ``1500``) and sibling combat ``LogicConfiguration`` fields
     (``AirWardenRetargetingDelay=800``, ``AbortAttackAtRangeMultiplier=150``, etc.):
     Leaving ``MinRangeForAvoidingWalls...`` at ``0`` alters ranged-unit attack-position
     wall avoidance and pathing.

In addition, ``apply_csv_combat_patches()`` applies the six verified ``19.32.4 -> 19.32.23``
combat CSV balance adjustments directly to an ephemeral worker bundle's ``assets/logic/``
without needing to extract an APK at runtime.
"""
from __future__ import annotations

import copy
import csv
from pathlib import Path
from typing import Any, Mapping

GOLD_RESOURCE_ID = 3000001
PLACEHOLDER_ATTACKER_GOLD = -5
DEFAULT_PATROL_PATH_SIZE = 8

# Verified live 19.32.18/19.32.23 Atrasis LogicConfiguration combat KillSwitches
# (read directly from live LogicLevel -> +0x58 LogicGameMode -> +0x28 LogicConfiguration).
LIVE_COMBAT_KILL_SWITCHES: dict[str, int | bool] = {
    "MinRangeForAvoidingWallsInAttackPositionSelection": 1500,
    "AirWardenRetargetingDelay": 800,
    "WardenGroupRefreshInterval": 1800,
    "SiegeUnloadMaxTime": 1750,
    "RemoveInvalidBlockingObstacles": True,
    "DestroyProjectilesOnStageComplete": True,
    "SkipRetargetingIfOldTargetIsValid": True,
    "AbortAttackAtRangeMultiplier": 150,
    "SpikeRetaliationCooldown": False,
}

# Verified 19.32.4 -> 19.32.23 combat CSV table differences (identical to rule-diff.json).
# Keyed by (file, row_name, 1-based level_rank, column_name) -> new string value.
CSV_COMBAT_PATCHES: tuple[dict[str, Any], ...] = (
    {
        "key": "characters:Guardian Logger:1:Pushback",
        "file": "characters.csv",
        "name": "Guardian Logger",
        "level": 1,
        "field": "Pushback",
        "old": "150",
        "new": "100",
    },
    {
        "key": "buildings:Firecracker Tower:1:DPS",
        "file": "buildings.csv",
        "name": "Firecracker Tower",
        "level": 1,
        "field": "DPS",
        "old": "270",
        "new": "300",
    },
    {
        "key": "buildings:Firecracker Tower:2:DPS",
        "file": "buildings.csv",
        "name": "Firecracker Tower",
        "level": 2,
        "field": "DPS",
        "old": "280",
        "new": "310",
    },
    {
        "key": "buildings:Scattershot:1:MiniLevels",
        "file": "buildings.csv",
        "name": "Scattershot",
        "level": 1,
        "field": "MiniLevels",
        "old": "Scattershot Mini Levels",
        "new": "",
    },
    {
        "key": "spells:Firecracker Tower Hit Spell:1:FalloffDamageNotAppliedInsideMinRadius",
        "file": "spells.csv",
        "name": "Firecracker Tower Hit Spell",
        "level": 1,
        "field": "FalloffDamageNotAppliedInsideMinRadius",
        "old": "",
        "new": "TRUE",
    },
    {
        "key": "spells:Firecracker Tower Hit Spell:1:MinRadius",
        "file": "spells.csv",
        "name": "Firecracker Tower Hit Spell",
        "level": 1,
        "field": "MinRadius",
        "old": "",
        "new": "100",
    },
)


def patrol_start_index(
    hero_global_id: int,
    attacker_gold: int,
    patrol_path_size: int = DEFAULT_PATROL_PATH_SIZE,
) -> int:
    """Return the exact defending hero patrol starting waypoint index used by libg.so."""
    if patrol_path_size <= 0:
        raise ValueError("patrol_path_size must be positive")
    mixed = ((int(hero_global_id) * 10 + int(attacker_gold)) & 0x7FFFFFFF)
    return mixed % patrol_path_size


def get_attacker_gold(doc: Mapping[str, Any]) -> int | None:
    """Read attacker Gold (resource 3000001) from a replay document, if present."""
    attacker = doc.get("attacker")
    if not isinstance(attacker, Mapping):
        return None
    resources = attacker.get("resources")
    if not isinstance(resources, list):
        return None
    for entry in resources:
        if isinstance(entry, Mapping) and entry.get("id") == GOLD_RESOURCE_ID:
            cnt = entry.get("cnt")
            return int(cnt) if isinstance(cnt, int) else None
    return None


def is_placeholder_gold(doc: Mapping[str, Any]) -> bool:
    """True when attacker Gold is missing or equals NathanNT's synthetic -5 placeholder."""
    gold = get_attacker_gold(doc)
    return gold is None or gold == PLACEHOLDER_ATTACKER_GOLD


def set_attacker_gold(
    doc: dict[str, Any],
    gold: int,
    *,
    inplace: bool = False,
) -> dict[str, Any]:
    """Set attacker Gold (resource 3000001) on a replay document."""
    out = doc if inplace else copy.deepcopy(doc)
    attacker = out.setdefault("attacker", {})
    resources = list(attacker.get("resources") or [])
    updated = False
    for i, entry in enumerate(resources):
        if isinstance(entry, Mapping) and entry.get("id") == GOLD_RESOURCE_ID:
            resources[i] = dict(entry, id=GOLD_RESOURCE_ID, cnt=int(gold))
            updated = True
            break
    if not updated:
        resources.append({"id": GOLD_RESOURCE_ID, "cnt": int(gold)})
    attacker["resources"] = resources
    return out


def apply_live_kill_switches(
    doc: dict[str, Any],
    *,
    overrides: Mapping[str, Any] | None = None,
    overwrite: bool = False,
    inplace: bool = False,
) -> dict[str, Any]:
    """Ensure ``doc['globals']['KillSwitches']`` contains live combat parameters.

    By default (``overwrite=False``), any key already present in the replay document is
    preserved (so authentic server-exported replays keep their exact values) while
    missing keys are filled from ``LIVE_COMBAT_KILL_SWITCHES``. Explicit ``overrides``
    always take precedence.
    """
    out = doc if inplace else copy.deepcopy(doc)
    globals_obj = out.setdefault("globals", {})
    ks = dict(globals_obj.get("KillSwitches") or {})
    for key, value in LIVE_COMBAT_KILL_SWITCHES.items():
        if overwrite or key not in ks:
            ks[key] = value
    if overrides:
        for key, value in overrides.items():
            ks[key] = value
    globals_obj["KillSwitches"] = ks
    return out


def normalize_replay_document(
    doc: dict[str, Any],
    *,
    attacker_gold: int | None = None,
    kill_switches: Mapping[str, Any] | None = None,
    overwrite_kill_switches: bool = False,
    inplace: bool = False,
) -> dict[str, Any]:
    """Normalize a replay/simulation document to eliminate live-vs-sim combat drift.

    - Populates missing ``globals.KillSwitches`` combat keys from live 19.32 values
      (plus any caller-supplied ``kill_switches`` overrides).
    - Sets ``attacker.resources[3000001]`` (Gold) when ``attacker_gold`` is provided.
    """
    out = apply_live_kill_switches(
        doc,
        overrides=kill_switches,
        overwrite=overwrite_kill_switches,
        inplace=inplace,
    )
    if attacker_gold is not None:
        set_attacker_gold(out, attacker_gold, inplace=True)
    return out


def _index_csv_rows(records: list[list[str]]) -> dict[tuple[str, int], int]:
    indexed: dict[tuple[str, int], int] = {}
    name = ""
    rank = 0
    for i, row in enumerate(records[2:], 2):
        if not row:
            continue
        if row[0]:
            name = row[0]
            rank = 0
        rank += 1
        indexed[(name, rank)] = i
    return indexed


def apply_csv_combat_patches(
    logic_dir: Path | str,
    *,
    exclude: tuple[str, ...] | set[str] = (),
) -> list[dict[str, Any]]:
    """Apply the 6 verified 19.32.4 -> 19.32.23 combat CSV patches in-place.

    Designed for ephemeral worker bundles created by ``src.sim.offline_pool.install()``.
    Never call this on installed/original ``NathanNT-engine`` directories.
    """
    logic_path = Path(logic_dir)
    excluded = set(exclude)
    by_file: dict[str, list[dict[str, Any]]] = {}
    for patch in CSV_COMBAT_PATCHES:
        if patch["key"] not in excluded:
            by_file.setdefault(patch["file"], []).append(patch)

    applied: list[dict[str, Any]] = []
    for filename, patches in by_file.items():
        csv_path = logic_path / filename
        with csv_path.open(encoding="utf-8-sig", newline="") as stream:
            records = list(csv.reader(stream))
        header = records[0]
        row_index = _index_csv_rows(records)
        changed = False
        for patch in patches:
            row_idx = row_index[(patch["name"], patch["level"])]
            col_idx = header.index(patch["field"])
            current = records[row_idx][col_idx]
            if current != patch["new"]:
                records[row_idx][col_idx] = patch["new"]
                changed = True
                applied.append(
                    {
                        "key": patch["key"],
                        "file": filename,
                        "row": row_idx,
                        "col": col_idx,
                        "old": current,
                        "new": patch["new"],
                    }
                )
        if changed:
            with csv_path.open("w", encoding="utf8", newline="") as stream:
                csv.writer(stream, quoting=csv.QUOTE_ALL).writerows(records)
    return applied
