"""Shared closed-loop Grand Warden Walk active-protection skill (P4.8).

Single source of truth used identically by ``src/sim/closed_loop_sim.py`` and
``src/collector/live_deployer.py`` to prevent premature Grand Warden deaths when
incoming damage exceeds 5 Healers' healing throughput:

  1. **Headhunter (4000082)** vs enemy Defending Hero attacking/approaching GW:
     deploys on the closest red-line tile to slow the enemy hero's attack speed.
  2. **Spare Invisibility Spell (26000035)** when GW HP drops critically (<= 44%
     or rapid burst drop): drops Invis directly on GW to break enemy target locks
     so Healers top GW back up, STRICTLY avoiding cloaking the Fireball target!
  3. **Rocket Balloons (4000057) / Super Minion (4000084)** when incoming defense
     DPS exceeds Healer throughput (GW HP <= 72% or rapid drop): snipes the
     highest-DPS outer defense currently firing at GW from the tightest red-line tile.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from src.sim.battle_state import INVIS_SPELL_ID, UnitSnapshot, clamp_tile_xy
from src.sim.fireball_solver import INVIS_RADIUS, DefenseBuilding

ROCKET_LOON_ID = 4000057
SUPER_MINION_ID = 4000084
HEADHUNTER_ID = 4000082

DEFENDING_HERO_IDS = frozenset({28000000, 28000001, 28000002, 28000004, 28000006, 28000007})
GUARDIAN_IDS = frozenset({4000169, 4000183})

# Threat priority + attack range of defenses capable of overwhelming Healers on GW (ground/air)
GW_KILLER_DEFENSE_SPECS: dict[int, tuple[float, float]] = {
    # data_id -> (attack_range_tiles, priority_weight)
    1000077: (11.0, 10.0),  # Monolith (tank-buster %HP)
    1000027: (10.0, 9.5),   # Inferno Tower (Single Inferno shreds GW!)
    1000086: (11.0, 9.0),   # Revenge Tower
    1000021: (14.0, 8.0),   # X-Bow
    1000097: (12.0, 8.0),
    1000089: (16.0, 8.0),   # Firespitter
    1000084: (10.0, 7.5),   # Multi-Archer Tower
    1000085: (9.0, 7.2),    # Ricochet Cannon
    1000067: (10.0, 7.0),   # Scattershot
    1000079: (12.0, 6.8),   # Multi-Gear Tower
    1000108: (10.0, 6.8),   # Firecracker Tower
    1000102: (8.0, 6.2),    # Super Wizard Tower
    1000009: (10.0, 5.5),   # Archer Tower
    1000008: (9.0, 5.0),    # Cannon
    1000107: (9.0, 5.5),    # Spiky Tower
    1000011: (7.0, 4.5),    # Wizard Tower
    1000019: (7.0, 5.5),    # Hidden Tesla
}


@dataclass(frozen=True)
class GWProtectionAction:
    kind: str  # "headhunter" | "invis" | "rocket_loon" | "super_minion"
    data_id: int
    count: int
    cast_tile_xy: tuple[float, float]
    reason: str
    target_name: str = ""


def _nearest_redline(
    target_xy: tuple[float, float],
    redline_tiles: Sequence[tuple[float, float]],
    fallback_xy: tuple[float, float],
) -> tuple[float, float]:
    if not redline_tiles:
        return fallback_xy
    tx, ty = target_xy
    return min(redline_tiles, key=lambda p: (p[0] - tx) ** 2 + (p[1] - ty) ** 2)


def _nearest_deployable_to_point(
    target_xy: tuple[float, float],
    redline_tiles: Sequence[tuple[float, float]],
    deployable_grid: Sequence[Sequence[bool]] | None = None,
) -> tuple[float, float]:
    """Return the closest legal deployable tile to ``target_xy`` (GW's exact tile if already outside red-line)."""
    if deployable_grid is not None:
        from src.planning.macro_plan import snap_to_deployable
        return snap_to_deployable(target_xy[0], target_xy[1], deployable_grid)
    return _nearest_redline(target_xy, redline_tiles, target_xy)


def decide_gw_protection(
    *,
    gw: UnitSnapshot | None,
    gw_recent_hp_drop: float,
    alive_defenses: Sequence[DefenseBuilding],
    defending_heroes: Sequence[tuple[int, float, float, int]],  # (data_id, tx, ty, hp)
    redline_tiles: Sequence[tuple[float, float]],
    deployable_grid: Sequence[Sequence[bool]] | None = None,
    fb_target: DefenseBuilding | None,
    fireball_done: bool,
    headhunters_left: int,
    rloons_left: int,
    sminions_left: int,
    spare_invis_left: int,
    can_hh: bool = True,
    can_invis: bool = True,
    can_snipe_unit: bool = True,
    archived_escort: bool = False,
) -> GWProtectionAction | None:
    """Decide whether to deploy an active GW-protection troop or spare Invisibility spell right now.

    Priority order (fastest lethal threat mitigation first):
      1. **Headhunter** if an enemy Defending Hero is actively fighting GW (<= 9.5t & GW < 90% HP).
      2. **Spare Invisibility** if GW is in acute lethal danger (<= 44% HP, or <= 56% with rapid drop),
         strictly ensuring the Fireball target is NOT cloaked when ``not fireball_done``!
      3. **Rocket Balloons (2x) / Super Minion (1x)** if GW HP <= 74% (or <= 84% with rapid drop)
         to destroy the highest-DPS outer defense currently hitting GW!
    """
    if gw is None or not gw.alive:
        return None
    gx, gy = gw.tile_x, gw.tile_y

    # 1. Headhunter vs Defending Hero locking onto or approaching GW (1 HH is enough unless it dies within 2s!)
    if can_hh and headhunters_left > 0 and defending_heroes:
        near_heroes = []
        for entry in defending_heroes:
            hid, hx, hy, hhp = entry[0], entry[1], entry[2], entry[3]
            locking_gw = bool(entry[4]) if len(entry) >= 5 else False
            if hid in DEFENDING_HERO_IDS and hhp > 0:
                dh = math.hypot(hx - gx, hy - gy)
                if locking_gw or dh <= 10.5:
                    near_heroes.append((0 if locking_gw else 1, dh, hid, hx, hy, locking_gw))
        if near_heroes:
            near_heroes.sort()
            _, dist_h, hid, hx, hy, locking_gw = near_heroes[0]
            if locking_gw or gw.hp_ratio <= 0.92 or dist_h <= 8.2:
                # User grandmaster rule: ALWAYS deploy Headhunter from the deployable tile CLOSEST to
                # Grand Warden (NOT closest to the enemy hero across defenses!) so HH enters safely under GW!
                drop_xy = _nearest_deployable_to_point((gx, gy), redline_tiles, deployable_grid)
                if math.hypot(drop_xy[0] - hx, drop_xy[1] - hy) <= 16.5:
                    return GWProtectionAction(
                        kind="headhunter",
                        data_id=HEADHUNTER_ID,
                        count=1,
                        cast_tile_xy=drop_xy,
                        reason=f"gw_protect_hh_hero_{hid}_d{dist_h:.1f}",
                        target_name=f"hero_{hid}",
                    )

    # 2. Spare Invisibility Spell on GW when acute burst threatens death (especially vs TH Guardian / Defending Hero!)
    hero_or_guardian_near = any(
        (entry[0] in DEFENDING_HERO_IDS or entry[0] in GUARDIAN_IDS)
        and entry[3] > 0
        and (
            (len(entry) >= 5 and bool(entry[4]))
            or math.hypot(entry[1] - gx, entry[2] - gy) <= 10.5
        )
        for entry in defending_heroes
    )
    invis_hp_thresh = 0.58 if hero_or_guardian_near else 0.44
    if (
        can_invis
        and spare_invis_left > 0
        and (gw.hp_ratio <= invis_hp_thresh or (gw.hp_ratio <= 0.62 and gw_recent_hp_drop >= 0.20))
    ):
        ix, iy = gx, gy
        safe_for_fb = True
        if not fireball_done and fb_target is not None:
            d_fb = math.hypot(ix - fb_target.cx, iy - fb_target.cy)
            min_safe = INVIS_RADIUS + 0.65
            if d_fb < min_safe:
                # Try shifting Invis slightly away from fb_target while still covering GW (<= 3.2t from GW)
                vx, vy = ix - fb_target.cx, iy - fb_target.cy
                vn = math.hypot(vx, vy)
                if vn > 0.2:
                    shift = min_safe - d_fb + 0.15
                    if shift <= 2.9:
                        ix, iy = clamp_tile_xy(ix + (vx / vn) * shift, iy + (vy / vn) * shift)
                    else:
                        safe_for_fb = False
                else:
                    safe_for_fb = False
        if safe_for_fb:
            return GWProtectionAction(
                kind="invis",
                data_id=INVIS_SPELL_ID,
                count=1,
                cast_tile_xy=(round(ix, 2), round(iy, 2)),
                reason=f"gw_protect_invis_hp{int(gw.hp_ratio * 100)}",
                target_name="Grand Warden",
            )

    # 3. Rocket Balloons (2x) or Super Minion (1x) to eliminate outer defense overwhelming Healers!
    if (
        can_snipe_unit
        and (rloons_left >= 2 or sminions_left >= 1)
        and (gw.hp_ratio <= 0.74 or (gw.hp_ratio <= 0.84 and gw_recent_hp_drop >= 0.16))
    ):
        attacking_defs: list[tuple[float, DefenseBuilding, tuple[float, float], float, int]] = []
        vis_defs = [b for b in alive_defenses if b.hp > 0 and not b.hidden]
        for b in vis_defs:
            spec = GW_KILLER_DEFENSE_SPECS.get(b.data_id)
            if archived_escort:
                # Restore the pre-review threat table only for the historical control.
                spec = {1000097: None, 1000009: None, 1000008: (10.,5.5),
                        1000007: (9.,5.)}.get(b.data_id, spec)
            if spec is None:
                continue
            atk_range, weight = spec
            d_gw = math.hypot(b.cx - gx, b.cy - gy)
            if d_gw > atk_range + 1.5:
                continue
            # Never waste GW-bodyguard troops on the Fireball target itself right before Fireball
            if (not fireball_done) and fb_target is not None and b.uid == fb_target.uid:
                continue
            rxy = _nearest_redline((b.cx, b.cy), redline_tiles, (gx, gy))
            d_red = math.hypot(b.cx - rxy[0], b.cy - rxy[1])
            if d_red > 11.5:
                continue
            blockers = sum(
                1 for o in vis_defs
                if o.uid != b.uid and math.hypot(o.cx - rxy[0], o.cy - rxy[1]) < d_red - 0.15
            )
            score = weight - 0.45 * d_red - 2.2 * blockers
            attacking_defs.append((score, b, rxy, d_red, blockers))

        if attacking_defs:
            attacking_defs.sort(key=lambda item: -item[0])
            _, best_b, rxy, d_red, blockers = attacking_defs[0]
            # Prefer 2x Rocket Balloons for tight direct outer defense snipe (<= 9.2t & <= 1 blocker)
            direct = blockers == 0 and best_b.data_id not in (1000008, 1000085)
            if rloons_left >= 2 and d_red <= 9.2 and (blockers <= 1 if archived_escort else direct):
                return GWProtectionAction(
                    kind="rocket_loon",
                    data_id=ROCKET_LOON_ID,
                    count=2,
                    cast_tile_xy=rxy,
                    reason=f"gw_protect_rl2_{best_b.name}_d{d_red:.1f}",
                    target_name=best_b.name,
                )
            # Otherwise (or when RL unavailable / slightly deeper behind trash), use Super Minion long-range burst!
            if sminions_left >= 1 and d_red <= 11.2:
                return GWProtectionAction(
                    kind="super_minion",
                    data_id=SUPER_MINION_ID,
                    count=1,
                    cast_tile_xy=rxy,
                    reason=f"gw_protect_sm1_{best_b.name}_d{d_red:.1f}",
                    target_name=best_b.name,
                )

    return None
