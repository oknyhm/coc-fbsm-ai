"""P4.11.9c Dynamic Closed-Loop Wizard Cleanup Policy (Zero-Cheat / Fog-of-War Compliant).

Implements dynamic endgame cleanup for the optional `8 Rocket Balloons + 2 Wizards`
(4000006, 4 housing each = 8 housing = 1 Rocket Balloon) army variant:
  1. Classifies remaining live buildings into 4 categories:
       - `cat1_outer_undefended`: outside ALL live ground-defense attack ranges (+1.0t margin)
         AND outside defending Hero/Guardian aggro radius (9.5t). ONLY Category 1 receives Wizards!
       - `cat2_outer_protected`: outer building still covered by live defense/hero -> HOLD.
       - `cat3_core_defense`: interior/core defense -> HOLD.
       - `cat4_hero_corridor`: live friendly hero already close (<= 8.0t) or will arrive first -> HOLD.
  2. The simulator defaults to original legal tile centers. A destroyed building
     does not guarantee its exclusion zone is open in the native engine.
  3. Checks ground-defense ranges, walls along approach, enemy heroes/guardians, and Hero ETA vs Wizard ETA.
  4. Wizard #2 either picks an independent safe Category-1 building (>= 7.5t away) OR doubles up on
     Wizard #1's high-HP target (hp >= 2200) to halve clear time — NEVER force-splits onto unsafe tiles!
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

from src.planning.macro_plan import GROUND_RANGES, BaseAnalysis, VisibleBuilding
from src.sim.battle_state import (
    ARCHER_QUEEN_ID,
    BARBARIAN_KING_ID,
    DRAGON_DUKE_ID,
    GRAND_WARDEN_ID,
    UnitSnapshot,
)
from src.sim.fireball_solver import DefenseBuilding

WIZARD_UNIT_ID = 4000006
WIZARD_DPS = 275.0      # TH19 Lv13 Wizard ~275 DPS
WIZARD_RANGE = 3.0      # Attack range in tiles (can shoot over 1 wall within 3.0t!)
WIZARD_SPEED = 2.0      # Movement speed in tiles/sec
HERO_CLEANUP_SPEED = 2.2
AIR_ONLY_DEFENSE_IDS = frozenset({1000012, 1000028})  # Air Defense, Air Sweeper (cannot hit ground Wizard!)


@dataclass(frozen=True)
class WizardCleanupDecision:
    drop_xy: tuple[float, float]
    target_uid: int
    target_name: str
    target_hp: int
    category: str
    reason: str
    hero_eta_s: float
    wiz_clear_s: float


def _is_dynamically_deployable(
    px: float,
    py: float,
    base: BaseAnalysis,
    alive_nonwall_buildings: Sequence[VisibleBuilding],
    alive_walls: Sequence[tuple[float, float]],
) -> bool:
    """True iff `(px, py)` is inside map bounds and outside the 1-tile exclusion zone of all ALIVE structures."""
    if not (0.5 <= px <= 49.5 and 0.5 <= py <= 49.5):
        return False
    gx, gy = int(px), int(py)
    if 0 <= gy < len(base.deployable) and 0 <= gx < len(base.deployable[0]) and base.deployable[gy][gx]:
        return True
    for b in alive_nonwall_buildings:
        excl = b.half_w + 1.05
        if abs(px - b.cx) < excl and abs(py - b.cy) < excl:
            return False
    for wx, wy in alive_walls:
        if abs(px - wx) < 1.55 and abs(py - wy) < 1.55:
            return False
    return True


def _is_safe_for_ground_wizard(
    pt: tuple[float, float],
    alive_defenses: Sequence[DefenseBuilding],
    live_enemies: Sequence[tuple[int, float, float, int]],
    *,
    margin: float = 1.0,
) -> bool:
    """Return True iff NO live ground-targeting defense or enemy hero/guardian threatens `pt`."""
    px, py = pt
    for d in alive_defenses:
        if d.hp <= 0 or d.hidden or d.data_id in AIR_ONLY_DEFENSE_IDS:
            continue
        rng = float(GROUND_RANGES.get(d.data_id, 10.5))
        if math.hypot(px - d.cx, py - d.cy) <= rng + margin:
            return False
    for did, ex, ey, _tgt in live_enemies:
        # Enemy heroes (28M), TH Guardians (4000169/4000170/4000183), or live CC defenders
        if math.hypot(px - ex, py - ey) <= 9.5:
            return False
    return True


def _wall_blocks_approach(
    drop_xy: tuple[float, float],
    target: VisibleBuilding,
    alive_walls: Sequence[tuple[float, float]],
) -> bool:
    """If Wizard can't shoot target immediately from drop_xy, verify no wall blocks the short walk segment."""
    dx, dy = target.cx - drop_xy[0], target.cy - drop_xy[1]
    dist_c = math.hypot(dx, dy)
    edge_dist = max(0.0, dist_c - target.half_w)
    if edge_dist <= WIZARD_RANGE - 0.15:
        return False  # Wizard shoots directly over wall from drop tile!
    if dist_c < 0.2:
        return False
    ux, uy = dx / dist_c, dy / dist_c
    walk_need = edge_dist - WIZARD_RANGE + 0.5
    for wx, wy in alive_walls:
        rx, ry = wx - drop_xy[0], wy - drop_xy[1]
        proj = rx * ux + ry * uy
        if 0.3 <= proj <= walk_need:
            lat = abs(rx * uy - ry * ux)
            if lat <= 0.95:
                return True
    return False


def _find_best_drop_for_building(
    target: VisibleBuilding,
    base: BaseAnalysis,
    alive_nonwall_buildings: Sequence[VisibleBuilding],
    alive_defenses: Sequence[DefenseBuilding],
    alive_walls: Sequence[tuple[float, float]],
    live_enemies: Sequence[tuple[int, float, float, int]],
    *,
    precise: bool = True,
    safe_grid: bool = False,
) -> tuple[float, float] | None:
    """Find the closest dynamically-deployable, defense-safe tile around `target`."""
    best_pt: tuple[float, float] | None = None
    best_d = 999.0
    for rad in (target.half_w + 1.25, target.half_w + 2.35, target.half_w + 3.60):
        for ang_deg in range(0, 360, 20):
            ang = math.radians(ang_deg)
            px = round(target.cx + rad * math.cos(ang), 2)
            py = round(target.cy + rad * math.sin(ang), 2)
            if safe_grid:
                if not (0 <= px < 50 and 0 <= py < 50 and base.deployable[int(py)][int(px)]):
                    continue
                px, py = int(px) + .5, int(py) + .5
            if not _is_dynamically_deployable(px, py, base, alive_nonwall_buildings, alive_walls):
                continue
            if not _is_safe_for_ground_wizard((px, py), alive_defenses, live_enemies):
                continue
            if precise:
                # Keep the intended building nearest, including on diagonals.
                # Reserve a little room for the calibrated click error.
                edge = math.hypot(max(0, abs(px-target.cx)-target.half_w),
                                  max(0, abs(py-target.cy)-target.half_w))
                if any(other.uid != target.uid and
                       math.hypot(max(0, abs(px-other.cx)-other.half_w),
                                  max(0, abs(py-other.cy)-other.half_w)) < edge + .35
                       for other in alive_nonwall_buildings):
                    continue
                if any(abs(px-o.cx)<o.half_w+1.12 and abs(py-o.cy)<o.half_w+1.12
                       for o in alive_nonwall_buildings):
                    continue
            # Also check stand point where Wizard actually shoots (3.0t from target edge along drop->target)
            dx, dy = target.cx - px, target.cy - py
            dc = max(0.1, math.hypot(dx, dy))
            walk = max(0.0, dc - target.half_w - WIZARD_RANGE + 0.3)
            stand = (px + dx * (walk / dc), py + dy * (walk / dc))
            if not _is_safe_for_ground_wizard(stand, alive_defenses, live_enemies, margin=0.75):
                continue
            if _wall_blocks_approach((px, py), target, alive_walls):
                continue
            if dc < best_d:
                best_d = dc
                best_pt = (px, py)
        if best_pt is not None:
            return best_pt
    return None


def classify_and_pick_wizard_cleanup(
    *,
    now_tick: int,
    first_dep_tick: int,
    wizards_left: int,
    base: BaseAnalysis,
    live_all_bldg_hp: Mapping[int, int],
    alive_defenses: Sequence[DefenseBuilding],
    alive_walls: Sequence[tuple[float, float]],
    live_heroes: Mapping[int, UnitSnapshot],
    live_enemies: Sequence[tuple[int, float, float, int]],
    prior_wizard_targets: Sequence[tuple[int, tuple[float, float]]] = (),
    min_elapsed_s: float = 82.0,
    precise: bool = True,
    reaction_s: float = 0.2,
    safe_grid: bool = False,
) -> WizardCleanupDecision | None:
    """Select a safe, high-leverage Category-1 outer undefended target for a cleanup Wizard.

    Returns `None` (holds Wizard!) if:
      - `wizards_left <= 0` or battle elapsed < `min_elapsed_s`;
      - No Category-1 outer undefended building exists;
      - Friendly live heroes are already close (`<= 8.0t`) or will arrive & kill it sooner;
      - For Wizard #2, neither an independent safe target (`>= 7.5t` from Wiz #1) nor a
        still-alive high-HP (`>= 2200`) Wiz #1 target justifies deployment.
    """
    if wizards_left <= 0:
        return None
    elapsed_s = (now_tick - first_dep_tick) / 62.5
    if elapsed_s < min_elapsed_s:
        return None

    alive_nonwall = [
        b for b in base.visible_buildings
        if b.data_id not in (1000010, 1000019) and live_all_bldg_hp.get(b.uid, 0) > 0
    ]
    if not alive_nonwall:
        return None

    friendly_xys = [
        (h.tile_x, h.tile_y)
        for hid, h in live_heroes.items()
        if h is not None and h.alive and hid in (ARCHER_QUEEN_ID, BARBARIAN_KING_ID, DRAGON_DUKE_ID, GRAND_WARDEN_ID)
    ]
    defense_uids = {d.uid for d in alive_defenses if d.hp > 0 and not d.hidden}
    rem_battle_s = 180.0 - elapsed_s

    # Check if Wizard #2 should double up on Wizard #1's high-HP target (only if independent target absent)
    prior_uids = {uid for uid, _ in prior_wizard_targets}
    prior_xys = [xy for _, xy in prior_wizard_targets]

    best_indep: tuple[float, WizardCleanupDecision] | None = None
    best_double: tuple[float, WizardCleanupDecision] | None = None

    for b in alive_nonwall:
        hp = int(live_all_bldg_hp.get(b.uid, 0))
        if hp <= 0:
            continue
        is_outer = (b.cx <= 11.0 or b.cx >= 39.0 or b.cy <= 11.0 or b.cy >= 39.0)
        if precise and not is_outer:
            continue
        # Category 3 exclusion: skip interior armed defenses (except defenseless/outer or Air-only)
        if b.uid in defense_uids and b.data_id not in AIR_ONLY_DEFENSE_IDS:
            continue
        # Distance from nearest live hero (Category 4 exclusion: don't waste Wizard where hero already is!)
        if friendly_xys:
            d_hero = min(math.hypot(b.cx - hx, b.cy - hy) for hx, hy in friendly_xys)
        else:
            d_hero = 25.0
        hero_eta_s = d_hero / HERO_CLEANUP_SPEED
        if d_hero <= 8.0 and elapsed_s < 152.0:
            continue

        # Must have a dynamically deployable, ground-defense-safe & enemy-hero-safe drop tile (Category 1!)
        clear_budget = hp / WIZARD_DPS + reaction_s + .8
        if precise and clear_budget > rem_battle_s:
            continue
        drop = _find_best_drop_for_building(b, base, alive_nonwall, alive_defenses, alive_walls,
                                            live_enemies, precise=precise, safe_grid=safe_grid)
        if drop is None:
            continue

        walk_d = max(0.0, math.hypot(b.cx - drop[0], b.cy - drop[1]) - b.half_w - WIZARD_RANGE)
        wiz_arrive_s = walk_d / WIZARD_SPEED
        wiz_clear_s = wiz_arrive_s + clear_budget
        # Arrival is not a kill. Use a conservative hero damage estimate for
        # comparing completion times on high-HP storages.
        if precise and (wiz_clear_s > rem_battle_s or
                        (friendly_xys and hero_eta_s + hp/700 < wiz_clear_s and elapsed_s < 152)):
            continue

        # Only deploy if Wizard actually arrives meaningfully before our heroes (saves real seconds!)
        if hero_eta_s < wiz_arrive_s + 2.8 and elapsed_s < 152.0:
            continue
        # Skip if building takes longer than remaining time AND isn't even partial progress worth 1 Wiz
        if wiz_arrive_s > rem_battle_s - 2.0:
            continue

        score = (
            d_hero * 1.15
            + (4.0 if is_outer else 0.0)
            + min(6.0, hp / 600.0)
            - walk_d * 1.2
        )

        # Check independence relative to prior Wizard targets
        if b.uid in prior_uids:
            # Co-drop Wizard #2 on same building ONLY if still high-HP (>= 2200) so 2nd Wizard truly cuts time!
            if hp >= 2200 and (best_double is None or score > best_double[0]):
                best_double = (
                    score,
                    WizardCleanupDecision(
                        drop_xy=drop,
                        target_uid=b.uid,
                        target_name=b.name,
                        target_hp=hp,
                        category="cat1_outer_undefended",
                        reason="wiz_double_high_hp",
                        hero_eta_s=round(hero_eta_s, 1),
                        wiz_clear_s=round(wiz_clear_s, 1),
                    ),
                )
            continue

        ref = drop if precise else (b.cx,b.cy)
        if prior_xys and min(math.dist(ref, xy) for xy in prior_xys) < 7.5:
            continue

        if best_indep is None or score > best_indep[0]:
            best_indep = (
                score,
                WizardCleanupDecision(
                    drop_xy=drop,
                    target_uid=b.uid,
                    target_name=b.name,
                    target_hp=hp,
                    category="cat1_outer_undefended",
                    reason="wiz_indep_cat1",
                    hero_eta_s=round(hero_eta_s, 1),
                    wiz_clear_s=round(wiz_clear_s, 1),
                ),
            )

    if best_indep is not None:
        return best_indep[1]
    if best_double is not None:
        return best_double[1]
    return None
