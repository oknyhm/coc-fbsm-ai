"""TH19 / 19.32.4. Separate the patrol, Town Hall spawns and defending CC."""
from copy import deepcopy
from random import Random

# Donation id -> (housing, zero-based level, defending actor id).
# Both Ice Golem and Furnace change IDs on defense.
TROOPS = {
    4000058: (15, 8, 4000069),
    4000082: (6, 4, 4000082),
    4000150: (18, 3, 4000151),
    4000001: (1, 14, 4000001),
    4000013: (30, 15, 4000013),
}
CASTLES = {
    "ice2_hunters5": ((4000058, 2), (4000082, 5)),
    "ice4": ((4000058, 4),),
    "ice2_golem": ((4000058, 2), (4000013, 1)),
    "hunters6_archers6_furnace": ((4000082, 6), (4000001, 6), (4000150, 1)),
    "furnace_ice2_hunters2": ((4000150, 1), (4000058, 2), (4000082, 2)),
    "hunters_furnace": ((4000082, 7), (4000150, 1)),
}
# Ordinal prior for training, not measured opponent frequencies.
RANK_WEIGHTS = (6, 5, 4, 3, 2, 1)
CASTLE_WEIGHTS: dict[str, int] = dict(zip(CASTLES.keys(), RANK_WEIGHTS))
LEGACY_CASTLE_WEIGHTS: dict[str, int] = {
    "ice2_hunters5": 6,
    "ice4": 5,
    "hunters6_archers6_furnace": 4,
    "furnace_ice2_hunters2": 3,
    "hunters_furnace": 2,
    "ice2_golem": 1,
}
GUARDIANS = {"longshot": 107000000, "smasher": 107000001, "logger": 107000008}
GUARDIAN_ID_TO_NAME = {v: k for k, v in GUARDIANS.items()}
VARIANTS = {"wizard": 119000000, "archer": 119000001, "barbarian": 119000002}


def detect_guardian(level_or_doc) -> str:
    """Return scouted TH19 Town Hall Guardian name ('smasher'|'logger'|'longshot'|'unknown').

    Fog-of-War compliant: the Guardian Altar (1000105) and active Guardian are visibly shown
    on the enemy village during the 30-second scouting phase.
    """
    if not isinstance(level_or_doc, dict):
        return "unknown"
    level = level_or_doc.get("level") if "level" in level_or_doc and isinstance(level_or_doc.get("level"), dict) else level_or_doc
    for b in level.get("buildings") or ():
        if int(b.get("data", 0)) == 1000105:
            gid = b.get("m_currentGuardians_0")
            if gid is not None:
                return GUARDIAN_ID_TO_NAME.get(int(gid), "unknown")
    return "unknown"


def castle_units(scenario, *, seed=0, weights=RANK_WEIGHTS):
    if scenario == "auto":
        scenario = Random(seed).choices(tuple(CASTLES), weights=weights)[0]
    group = CASTLES[scenario]
    if sum(TROOPS[unit][0] * n for unit, n in group) != 60:
        raise ValueError("Expected 60 housing")
    return [dict(id=unit, cnt=n, lvl=TROOPS[unit][1]) for unit, n in group]


def configure_defense(doc, *, guardian=None, variant=None, castle=None, seed=0, weights=RANK_WEIGHTS):
    """Return an independent sim document. None keeps the original dimension."""
    out = deepcopy(doc)
    if castle is not None:
        out["defender"]["alliance_units"] = castle_units(castle, seed=seed, weights=weights)
    if guardian is not None:
        altar, = (b for b in out["level"]["buildings"] if b["data"] == 1000105)
        altar["m_currentGuardians_0"] = GUARDIANS[guardian]
    if variant is not None:
        hall, = (b for b in out["level"]["buildings"] if b["data"] == 1000001)
        keys = set(hall.get("building_variant") or {}) | {"0"}
        hall["building_variant"] = dict.fromkeys(sorted(keys), VARIANTS[variant])
    return out
