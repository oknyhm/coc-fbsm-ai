"""Shared closed-loop tactical support spell policies (Poison, Freeze, Ice Block).

Pure decision functions usable identically by both ``closed_loop_sim.py`` and
``live_deployer.py``:
  - Poison (26000009): STRICTLY targets Town Hall Guardians (Longshot 4000169, Smasher 4000170,
    Logger 4000183, etc.) and Defending Heroes (28000000..28000010) ONLY when they are actively
    attacking or imminently about to attack our live Heroes — NEVER dropped early!
  - Freeze (26000005): STRICTLY cast on verified LIVE (``hp > 0``) threatening defense(s) within
    actual attack range of our damaged live heroes, with cast center verified to cover >= 1 live
    defense within 3.20 tiles (NEVER empty ground, NEVER empty Clan Castle!).
  - Ice Block (26000109): optional (disabled by default for Totem-Spell loadout).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

from src.sim.battle_state import (
    ARCHER_QUEEN_ID,
    BARBARIAN_KING_ID,
    DRAGON_DUKE_ID,
    GRAND_WARDEN_ID,
    UnitSnapshot,
)
from src.sim.fireball_solver import DefenseBuilding

POISON_SPELL_ID = 26000009
FREEZE_SPELL_ID = 26000005
ICE_BLOCK_SPELL_ID = 26000109
TOTEM_SPELL_ID = 26000120
TOTEM_UNIT_ID = 4000175
CLAN_CASTLE_ID = 1000014

# TH18/TH19 Town Hall Guardians (verified against 19.32.4 characters.csv & live libg.so actorFrames!)
GUARDIAN_UNIT_IDS: frozenset[int] = frozenset({
    4000076,  # Longshot (legacy ID)
    4000077,  # Smasher (legacy ID)
    4000157,  # Guardian Eagle
    4000158,  # Guardian Giga Inferno
    4000159,  # Guardian Assassins
    4000160,  # Guardian Reviver
    4000169,  # Longshot (live TH19 ID!)
    4000170,  # Smasher (live TH19 ID!)
    4000181,  # Guardian Sniffer
    4000182,  # Guardian Builder
    4000183,  # Guardian Logger (滚木手)
    4000184,  # Guardian Returner
})

MELEE_DEFENDER_IDS: frozenset[int] = frozenset({
    28000000,  # Defending Barbarian King (melee)
    4000077,   # Smasher (melee)
    4000170,   # Smasher live ID (melee)
})

THREAT_WEIGHTS: dict[int, float] = {
    1000077: 8.5,  # Monolith (Tier 1 highest!)
    1000086: 7.2,  # Revenge Tower (Tier 2!)
    1000072: 7.2,  # Rage Spell Tower (Tier 2!)
    1000089: 6.2,  # Firespitter (Tier 3!)
    1000108: 6.2,  # Firecracker Tower (Tier 3!)
    1000001: 6.0,  # Town Hall weapon
    1000102: 4.2,  # Super Wizard Tower
    1000079: 4.2,  # Multi-Gear Tower
    1000084: 3.8,  # Multi-Archer Tower
    1000085: 3.8,  # Ricochet Cannon
    1000027: 2.5,  # Inferno Tower (multi is NOT high-threat)
    1000021: 2.8,  # X-Bow
    1000067: 1.5,  # Scattershot (NOT high-threat)
}

# Actual attack ranges in tiles (from 19.32.4 buildings.csv) for verifying live Freeze threat
DEFENSE_ATTACK_RANGES: dict[int, float] = {
    1000089: 16.0,  # Firespitter
    1000021: 14.0,  # X-Bow
    1000077: 11.0,  # Monolith
    1000086: 11.0,  # Revenge Tower
    1000013: 11.0,  # Mortar
    1000108: 10.0,  # Firecracker Tower
    1000067: 10.0,  # Scattershot
    1000027: 10.0,  # Inferno Tower
    1000084: 10.0,  # Multi-Archer Tower
    1000001: 10.0,  # Town Hall
    1000085: 9.0,   # Ricochet Cannon
    1000079: 9.5,   # Multi-Gear Tower
    1000102: 8.0,   # Super Wizard Tower
    1000072: 9.0,   # Spell Tower
}


def is_poison_priority_defender(data_id: int) -> bool:
    """Return True iff ``data_id`` is a TH Guardian or high-DPS Defending Hero.

    User grandmaster rule: NEVER waste Poison on Defending Dragon Duke (``28000007``) —
    his defensive DPS is very low; save Poison for TH Guardians or BK/AQ/RC/MP!
    """
    if data_id == DRAGON_DUKE_ID:
        return False
    return (data_id in GUARDIAN_UNIT_IDS) or (28000000 <= data_id < 29000000)


@dataclass(frozen=True)
class SupportSpellDecision:
    spell_id: int
    cast_tile_xy: tuple[float, float]
    reason: str


def decide_ice_block_cast(
    heroes: Mapping[int, UnitSnapshot],
    *,
    hp_trigger: float = 0.52,
    min_hp_ratio: float = 0.05,
) -> SupportSpellDecision | None:
    """Cast Ice Block on the highest-priority live hero taking heavy burst DPS."""
    for hid in (ARCHER_QUEEN_ID, BARBARIAN_KING_ID, DRAGON_DUKE_ID, GRAND_WARDEN_ID):
        h = heroes.get(hid)
        if h is not None and h.alive and min_hp_ratio <= h.hp_ratio <= hp_trigger:
            return SupportSpellDecision(
                spell_id=ICE_BLOCK_SPELL_ID,
                cast_tile_xy=(h.tile_x, h.tile_y),
                reason=f"ice_block_hero_{hid}_hp{int(round(h.hp_ratio * 100))}",
            )
    return None


def warden_can_survive_poison(gw, defenses, recent_drop):
    """Do not spend poison when direct defensive fire already overwhelms GW."""
    from src.skills.gw_protection import GW_KILLER_DEFENSE_SPECS
    if not gw or not gw.alive or gw.hp_ratio <= 0.4 or recent_drop >= 0.20:
        return False
    danger = 0.0
    for b in defenses:
        if b.hidden or b.hp <= 0:
            continue
        radius, weight = GW_KILLER_DEFENSE_SPECS.get(b.data_id, (0, 0))
        if math.hypot(b.cx-gw.tile_x, b.cy-gw.tile_y) <= radius + 0.5:
            danger += weight
    return danger < 10.0


def decide_poison_cast(
    heroes: Mapping[int, UnitSnapshot],
    enemy_units: Sequence[tuple[int, float, float] | tuple[int, float, float, int]],
    *,
    friendly_hero_actor_ids: Sequence[int] | set[int] | frozenset[int] = (),
    ignored_hero_ids: Sequence[int] | set[int] | frozenset[int] = (),
    melee_engage_radius: float = 4.5,
    ranged_engage_radius: float = 6.5,
    guardian_engage_radius: float = 7.0,
) -> SupportSpellDecision | None:
    """Cast Poison STRICTLY when a TH Guardian or Defending Hero is attacking or about to attack our Heroes.

    Never casts early while defenders are patrolling far away, and ignores untargetable dashing heroes
    (passed via ``ignored_hero_ids``) and defending CC Ice Golems.
    """
    ign = set(ignored_hero_ids)
    live_heroes = [h for hid, h in heroes.items() if h.alive and hid not in ign]
    if not live_heroes or not enemy_units:
        return None
    hero_aids = set(friendly_hero_actor_ids)

    engaged_guardians: list[tuple[bool, float, int, float, float, UnitSnapshot]] = []
    engaged_def_heroes: list[tuple[bool, float, int, float, float, UnitSnapshot]] = []

    for row in enemy_units:
        did = int(row[0])
        ex, ey = float(row[1]), float(row[2])
        target_aid = int(row[3]) if len(row) >= 4 else 0
        if not is_poison_priority_defender(did):
            continue

        nearest_h = min(live_heroes, key=lambda h: math.hypot(ex - h.tile_x, ey - h.tile_y))
        min_d = math.hypot(ex - nearest_h.tile_x, ey - nearest_h.tile_y)
        is_targeting_hero = bool(hero_aids and target_aid in hero_aids)

        # Require ACTUAL engagement: either locked onto one of our heroes (within reasonable range)
        # OR imminently entering attack range of one of our live heroes!
        if did in GUARDIAN_UNIT_IDS:
            lim = melee_engage_radius if did in MELEE_DEFENDER_IDS else guardian_engage_radius
            if (is_targeting_hero and min_d <= lim + 2.5) or (min_d <= lim):
                engaged_guardians.append((is_targeting_hero, min_d, did, ex, ey, nearest_h))
        elif 28000000 <= did < 29000000:
            lim = melee_engage_radius if did in MELEE_DEFENDER_IDS else ranged_engage_radius
            if (is_targeting_hero and min_d <= lim + 2.5) or (min_d <= lim):
                engaged_def_heroes.append((is_targeting_hero, min_d, did, ex, ey, nearest_h))

    def _lead_toward_hero(dx: float, dy: float, h: UnitSnapshot, lead: float = 0.55) -> tuple[float, float]:
        vx, vy = h.tile_x - dx, h.tile_y - dy
        dist = math.hypot(vx, vy)
        if dist < 1e-3:
            return (dx, dy)
        s = min(lead, dist * 0.35) / dist
        return (dx + vx * s, dy + vy * s)

    # Priority 1: Town Hall Guardian actively attacking / about to attack our Heroes!
    if engaged_guardians:
        engaged_guardians.sort(key=lambda item: (not item[0], item[1]))
        locked, _, gdid, gx, gy, nh = engaged_guardians[0]
        # Shift slightly toward nearby engaged defending hero (within 4.5t) or slightly ahead toward our hero
        nearby = [(gx, gy)] + [
            (hx, hy) for _, _, _, hx, hy, _ in engaged_def_heroes if math.hypot(hx - gx, hy - gy) <= 4.5
        ]
        if len(nearby) > 1:
            cx = sum(p[0] for p in nearby) / len(nearby)
            cy = sum(p[1] for p in nearby) / len(nearby)
        else:
            cx, cy = _lead_toward_hero(gx, gy, nh)
        return SupportSpellDecision(
            spell_id=POISON_SPELL_ID,
            cast_tile_xy=(cx, cy),
            reason=f"poison_guardian_{gdid}_{'locked' if locked else 'imminent'}_n{len(nearby)}",
        )

    # Priority 2: Defending Hero(es) actively attacking / about to attack our Heroes!
    if engaged_def_heroes:
        engaged_def_heroes.sort(key=lambda item: (not item[0], item[1]))
        locked, _, hdid, hx, hy, nh = engaged_def_heroes[0]
        grp = [(bx, by) for _, _, _, bx, by, _ in engaged_def_heroes if math.hypot(bx - hx, by - hy) <= 4.5]
        if len(grp) > 1:
            cx = sum(p[0] for p in grp) / len(grp)
            cy = sum(p[1] for p in grp) / len(grp)
        else:
            cx, cy = _lead_toward_hero(hx, hy, nh)
        return SupportSpellDecision(
            spell_id=POISON_SPELL_ID,
            cast_tile_xy=(cx, cy),
            reason=f"poison_def_hero_{hdid}_{'locked' if locked else 'imminent'}_n{len(grp)}",
        )
    return None


def decide_freeze_cast(
    heroes: Mapping[int, UnitSnapshot],
    defenses: Sequence[DefenseBuilding],
    *,
    freeze_radius: float = 3.5,
    strict_cover_radius: float = 3.15,
    min_cluster_weight: float = 7.0,
) -> SupportSpellDecision | None:
    """Cast Freeze STRICTLY on verified LIVE (``hp > 0``) threatening defense(s) — NEVER empty ground!

    Enforces:
      1. At least one attacking main hero (AQ/BK/DD) is alive and taking damage (< 0.85 HP).
      2. Primary defense ``d`` is alive (``hp > 0``), not hidden, not Clan Castle, and within its
         ACTUAL firing range (+1.5t buffer) of that damaged hero.
      3. Final cast coordinate ``(cx, cy)`` MUST strictly cover ``d`` (and every counted cluster member)
         within ``strict_cover_radius <= 3.15 tiles`` (< 3.50t Freeze radius). If weighted centroid drifts
         too far from ``d``, snaps directly onto ``(d.cx, d.cy)``.
    """
    live_heroes = [
        h for hid, h in heroes.items()
        if h.alive and hid in (ARCHER_QUEEN_ID, BARBARIAN_KING_ID, DRAGON_DUKE_ID)
    ]
    if not live_heroes:
        return None
    damaged_heroes = [h for h in live_heroes if h.hp_ratio < 0.85]
    if not damaged_heroes:
        return None

    alive_defs = [
        b for b in defenses
        if b.hp > 0 and not b.hidden and b.data_id != CLAN_CASTLE_ID
    ]
    if not alive_defs:
        return None

    best_score = 0.0
    best_xy: tuple[float, float] | None = None
    best_name = ""
    best_cnt = 0

    for d in alive_defs:
        eff_range = DEFENSE_ATTACK_RANGES.get(d.data_id, 9.5) + 1.5
        if not any(math.hypot(d.cx - h.tile_x, d.cy - h.tile_y) <= eff_range for h in damaged_heroes):
            continue
        # Consider neighbors that can ACTUALLY be co-frozen inside a single 3.5t circle!
        neighbors = [o for o in alive_defs if math.hypot(o.cx - d.cx, o.cy - d.cy) <= strict_cover_radius * 1.85]
        # Candidate centers: exact building center (d.cx, d.cy) + pairwise midpoints with high-value neighbors
        cand_pts: list[tuple[float, float]] = [(d.cx, d.cy)]
        for o in neighbors:
            if o.uid != d.uid:
                cand_pts.append((0.5 * (d.cx + o.cx), 0.5 * (d.cy + o.cy)))

        for cx, cy in cand_pts:
            # STRICT verification: ONLY count alive defenses actually inside strict_cover_radius!
            covered = [o for o in alive_defs if math.hypot(o.cx - cx, o.cy - cy) <= strict_cover_radius]
            if not covered or not any(o.uid == d.uid for o in covered):
                continue
            w_sum = sum(THREAT_WEIGHTS.get(o.data_id, 2.0) for o in covered)
            if w_sum > best_score:
                best_score = w_sum
                best_xy = (cx, cy)
                best_name = d.name
                best_cnt = len(covered)

    if best_xy is None or best_score < min_cluster_weight:
        return None
    return SupportSpellDecision(
        spell_id=FREEZE_SPELL_ID,
        cast_tile_xy=best_xy,
        reason=f"freeze_{best_name}_n{best_cnt}_w{best_score:.1f}",
    )


def decide_totem_cast(
    heroes: Mapping[int, UnitSnapshot],
    defenses: Sequence[DefenseBuilding],
    *,
    hp_trigger: float = 0.82,
    stun_radius: float = 4.6,
    min_cluster_weight: float = 7.5,
) -> SupportSpellDecision | None:
    """Cast Totem Spell (26000120) to stun-reset & tank heavy live defenses hitting our main heroes.

    Totem Spell physics (19.32.4 spells.csv & characters.csv):
      - Radius = 5.00 tiles with 200 ms impact stun/freeze -> immediately resets Monolith / Single
        Inferno / Revenge Tower / Firespitter / Air Defense targeting onto the summoned Totem!
      - Summoned Totem (4000175): 10,000+ HP (Lv5 even higher), TargetableByGroundAndAir=TRUE,
        HealerWeight=0 (never steals Healers!), TriggersTraps=FALSE, DoesNotOpenCC=TRUE.
      - Casts ~1.4 tiles in front of the highest-threat alive defense toward our damaged hero
        (strictly inside ``stun_radius <= 4.6t`` so impact reset & tanking BOTH connect!).
    """
    live_heroes = [
        h for hid, h in heroes.items()
        if h.alive and hid in (ARCHER_QUEEN_ID, BARBARIAN_KING_ID, DRAGON_DUKE_ID)
    ]
    if not live_heroes:
        return None
    damaged_heroes = [h for h in live_heroes if h.hp_ratio <= hp_trigger]
    if not damaged_heroes:
        return None

    alive_defs = [
        b for b in defenses
        if b.hp > 0 and not b.hidden and b.data_id != CLAN_CASTLE_ID
    ]
    if not alive_defs:
        return None

    best_score = 0.0
    best_xy: tuple[float, float] | None = None
    best_name = ""
    best_cnt = 0

    for d in alive_defs:
        eff_range = DEFENSE_ATTACK_RANGES.get(d.data_id, 9.5) + 1.5
        threatened = [h for h in damaged_heroes if math.hypot(d.cx - h.tile_x, d.cy - h.tile_y) <= eff_range]
        if not threatened:
            continue
        nh = min(threatened, key=lambda h: math.hypot(d.cx - h.tile_x, d.cy - h.tile_y))
        # Place Totem 1.4 tiles from primary threat toward our damaged hero (blocks & resets aggro!)
        vx, vy = nh.tile_x - d.cx, nh.tile_y - d.cy
        dist_h = math.hypot(vx, vy)
        if dist_h > 0.5:
            step = min(1.4, dist_h * 0.40)
            cx = max(1.0, min(49.0, d.cx + vx * (step / dist_h)))
            cy = max(1.0, min(49.0, d.cy + vy * (step / dist_h)))
        else:
            cx, cy = d.cx, d.cy

        covered = [o for o in alive_defs if math.hypot(o.cx - cx, o.cy - cy) <= stun_radius]
        if not covered or not any(o.uid == d.uid for o in covered):
            continue
        w_sum = sum(THREAT_WEIGHTS.get(o.data_id, 2.0) for o in covered)
        if w_sum > best_score:
            best_score = w_sum
            best_xy = (cx, cy)
            best_name = d.name
            best_cnt = len(covered)

    if best_xy is None or best_score < min_cluster_weight:
        return None
    return SupportSpellDecision(
        spell_id=TOTEM_SPELL_ID,
        cast_tile_xy=best_xy,
        reason=f"totem_{best_name}_n{best_cnt}_w{best_score:.1f}",
    )
