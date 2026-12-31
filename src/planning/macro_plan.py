"""Base-agnostic hierarchical MacroPlan & Fireball Super Minion compiler (P4.6).

Design principles (merged Gemini + GPT + human grandmaster review):
  1. Zero hardcoded base coordinates and zero base-specific instance UIDs.
  2. Strict Fog-of-War parity: never inspects Hidden Teslas or traps during planning.
  3. Tight red-line deployable boundary: Rocket Balloons & Giant Arrow deploy right on the
     1-tile red-line boundary next to their target (never wasting Haste from outer corners!).
  4. Exact libg.so-verified snipe geometry:
       - Rocket Backpack (DragonDukeDeadlyDashMapCenter): straight line through MapCenter (25, 25),
         activated immediately (+0.22s) so DD does not drift sideways before dashing!
       - Giant Arrow (ArcherQueenGiantArrow): exact ray from AQ's red-line deploy point through
         her strictly nearest surviving anchor building B_anchor (footprint distance margin >= 0.65t).
       - Lured Clan Castle priority drop: if GW/FF/Loons trigger CC before push, CC weight 13.0 -> 1.0!
  5. Exact Flame Flinger threat model:
       - Long-range defenses: X-Bow (14.0t Ground / 11.5t Air&Ground), Mortar (11.0t), Monolith/Revenge (11.0t),
         Firespitter (16.0t cone along aim_angle).
       - Non-defense killers: Defending Hero flags, Clan Castle troops, and Town Hall Guardian.
       - ONLY spend escort Rocket Balloons on TRUE Flame Flinger threats (0 RL if corner is already safe!).
"""
from __future__ import annotations

from collections import deque
import copy
from dataclasses import asdict, dataclass
from src.planning.route_value import Protection, protection, route_factor
import math
from typing import Any, Mapping, Sequence

from src.sim.battle_state import (
    ARCHER_QUEEN_ID,
    BARBARIAN_KING_ID,
    DRAGON_DUKE_ID,
    EQ_SPELL_ID,
    GRAND_WARDEN_ID,
    HEALER_UNIT_ID,
    INVIS_SPELL_ID,
    RECALL_SPELL_ID,
    SUBTILE_SCALE,
    clamp_tile_xy,
    nearest_deployable_perimeter_tiles,
)
from src.sim.fireball_solver import (
    FIREBALL_RADIUS,
    INVIS_RADIUS,
    DefenseBuilding,
    extract_defenses_from_level,
    load_building_specs,
    solve_invisibility_for_target,
)

# Unit & Spell canonical 19.32.4 IDs (Fireball Super Minion Legend 1 composition)
ARCHER_ID = 4000001
MINION_ID = 4000010
WALL_BREAKER_ID = 4000004
YETI_ID = 4000053
ROCKET_BALLOON_ID = 4000057
ICE_GOLEM_ID = 4000058
HEADHUNTER_ID = 4000082
SUPER_MINION_ID = 4000084
FLAME_FLINGER_ID = 4000091
DRUID_ID = 4000123
FURNACE_ID = 4000150
BARCHER_SQUAD_ID = 4000195

POISON_SPELL_ID = 26000009
FREEZE_SPELL_ID = 26000005
ICE_BLOCK_SPELL_ID = 26000109
TOTEM_SPELL_ID = 26000120

TOWN_HALL_ID = 1000001
CLAN_CASTLE_ID = 1000014
WALL_ID = 1000010
MORTAR_ID = 1000013
XBOW_ID = 1000021
MONOLITH_ID = 1000077
REVENGE_TOWER_ID = 1000086
FIRESPITTER_ID = 1000089
HIDDEN_TESLA_ID = 1000019

SPELL_TOWER_RAGE_WEAPON = 49000009  # Verified in 19.32.4 weapons.csv: SpellTowerRage
MAP_CENTER_XY: tuple[float, float] = (25.0, 25.0)  # Exact DragonDukeDeadlyDashMapCenter target!
FLAME_FLINGER_RANGE = 10.5  # Exact Flame Flinger attack range in tiles (outranges 10.0t Multi-Archer Towers!)

# Tactical value weights for TH19 Legend 1 Fireball 6.0-tile splash scoring
DEFENSE_VALUE_WEIGHTS: dict[int, float] = {
    1000077: 7.5,  # Monolith (Tier 1 highest!)
    1000086: 6.5,  # Revenge Tower (Tier 2!)
    1000072: 6.5,  # Rage Spell Tower (Tier 2!)
    1000097: 5.5,  # Crafting Station, all three modes
    1000089: 5.5,  # Firespitter (Tier 3!)
    1000108: 5.5,  # Firecracker Tower (Tier 3!)
    1000079: 4.0,  # Multi-Gear Tower
    1000102: 4.0,  # Super Wizard Tower
    1000084: 3.8,  # Multi-Archer Tower
    1000085: 3.8,  # Ricochet Cannon
    1000031: 3.5,  # Eagle Artillery (if present)
    1000021: 2.5,  # X-Bow
    1000027: 2.0,  # Inferno Tower (multi is NOT high-threat)
    1000067: 1.5,  # Scattershot (NOT high-threat)
    1000012: 1.8,  # Air Defense
    1000015: 1.8,  # Armed Builder Hut
    1000032: 1.5,  # Bomb Tower
    1000013: 1.2,  # Mortar
    1000028: 1.0,  # Air Sweeper
}

# Key building weights for Rocket Backpack (DD) + Giant Arrow (AQ) + 3x EQ crossfire one-shot snipe!
#   Tier 1 (Highest): Monolith (1000077) == UNLURED Clan Castle (1000014) -> 13.0 (Lured CC -> 1.0!)
#   Tier 2 (2nd):     Revenge Tower (1000086) == Rage Spell Tower (1000072/49000009) -> 10.5
#   Tier 3 (Equal):   Firespitter (1000089) == Firecracker Tower (1000108) -> 8.5
#   Demoted:          Multi-Inferno -> 1.2, Scattershot -> 1.2
SNIPE_TARGET_WEIGHTS: dict[int, float] = {
    1000077: 14.0,  # Monolith (Tier 1 highest!)
    1000014: 13.0,  # Clan Castle (Tier 1 ONLY while unlured; drops to 1.0 once CC troops lured!)
    1000086: 12.0,  # Revenge Tower (Tier 2!)
    1000072: 11.5,  # Rage Spell Tower / 狂暴法术塔 (Tier 2, adjusted by mode below!)
    1000089: 8.5,   # Firespitter / 喷火器 (Tier 3!)
    1000108: 8.5,   # Firecracker Tower / 烟花炮手塔 (Tier 3!)
    1000097: 8.5,   # Crafting Station (Tier 3!)
    1000001: 4.5,   # Town Hall
    1000102: 4.0,   # Super Wizard Tower
    1000079: 4.0,   # Multi-Gear Tower
    1000084: 3.5,   # Multi-Archer Tower
    1000085: 3.5,   # Ricochet Cannon
    1000027: 4.0,   # Inferno Tower (Single=4.0; Multi demoted to 1.2 below!)
    1000021: 2.2,   # X-Bow
    1000015: 2.0,   # Armed Builder Hut
    1000067: 1.2,   # Scattershot (NOT high-threat!)
}
HIGH_THREAT_BASE_IDS: frozenset[int] = frozenset({
    1000077,  # Monolith (Tier 1)
    1000014,  # Clan Castle (Tier 1 unlured only!)
    1000086,  # Revenge Tower (Tier 2)
    1000097,  # Crafting Station (Tier 3)
    1000089,  # Firespitter (Tier 3)
    1000108,  # Firecracker Tower (Tier 3)
})
EQ_RADIUS = 4.70  # Lv5+ Earthquake Spell radius in tiles


@dataclass(frozen=True)
class FireballCandidate:
    target_cx: float
    target_cy: float
    target_name: str
    target_uid: int
    gw_entry_xy: tuple[float, float]
    eq_center_xy: tuple[float, float]
    invis_centers: tuple[tuple[float, float], ...]
    invis_bottleneck: float
    splash_value: float
    splash_count: int
    dist_gw_to_target: float
    instant_feasible: bool = False


@dataclass(frozen=True)
class FlameFlingerCandidate:
    corner_name: str
    ff_xy: tuple[float, float]
    snipe_xy: tuple[float, float]
    snipe_target_xy: tuple[float, float]
    safety_score: float
    mortar_threat: int
    xbow_threat: int
    recommended_rl_count: int = 0
    hero_threat: int = 0
    cc_threat: bool = False
    th_threat: bool = False
    snipe_target_name: str = ""


@dataclass(frozen=True)
class VisibleBuilding:
    data_id: int
    name: str
    cx: float
    cy: float
    half_w: float
    attack_mode: bool | None = None          # Inferno: True=Multi; X-Bow: True=Air&Ground, False=Ground
    attack_mode_weapon: int | None = None    # Spell Tower: 49000009=Rage, 49000007=Invis, 49000008=Poison
    aim_angle: int | None = None             # Firespitter / Air Sweeper orientation degrees
    uid: int = 0


def _is_high_threat_snipe(b: VisibleBuilding, *, cc_lured: bool = False) -> bool:
    if b.data_id == CLAN_CASTLE_ID:
        return not cc_lured
    if b.data_id in HIGH_THREAT_BASE_IDS:
        return True
    if b.data_id == 1000072 and (b.attack_mode_weapon is None or b.attack_mode_weapon == SPELL_TOWER_RAGE_WEAPON):
        return True
    return False


def _snipe_weight(b: VisibleBuilding, *, cc_lured: bool = False) -> float:
    if b.data_id == CLAN_CASTLE_ID:
        return 1.0 if cc_lured else 13.0
    if b.data_id == 1000027:
        return 1.2 if b.attack_mode is True else 4.0
    if b.data_id == 1000072:
        return 11.5 if (b.attack_mode_weapon is None or b.attack_mode_weapon == SPELL_TOWER_RAGE_WEAPON) else 3.5
    return SNIPE_TARGET_WEIGHTS.get(b.data_id, 0.0)


@dataclass(frozen=True)
class SnipeCombo:
    """Collinear Rocket Backpack (DD via MapCenter) + Aimed Giant Arrow (AQ via anchor) + 3x EQ combo."""
    aq_xy: tuple[float, float]
    aq_edge: str
    aq_edge_pos: float
    dd_xy: tuple[float, float]
    core_eq_xy: tuple[float, float]
    score: float
    triple_hit_names: tuple[str, ...]
    aq_anchor_name: str = ""
    aq_anchor_xy: tuple[float, float] | None = None


@dataclass
class BaseAnalysis:
    defenses: tuple[DefenseBuilding, ...]
    visible_buildings: tuple[VisibleBuilding, ...]
    th_xy: tuple[float, float]
    cc_xy: tuple[float, float]
    village_center_xy: tuple[float, float]
    deployable: list[list[bool]]  # 50x50 grid [y][x]
    fb_candidates: tuple[FireballCandidate, ...]
    hero_flag_xys: tuple[tuple[float, float], ...] = ()
    redline_tiles: tuple[tuple[float, float], ...] = ()
    furnace_tiles: tuple[tuple[float, float], ...] | None = None
    hidden_hazards: tuple[DefenseBuilding, ...] = ()
    protection_map: dict[int, Protection] | None = None


@dataclass(frozen=True)
class MacroPlan:
    """Base-invariant hierarchical Fireball Super Minion plan."""

    # Module 1: Warden Walk + Fireball
    fb_target_xy: tuple[float, float]
    gw_entry_xy: tuple[float, float]
    gw_walk_s: float              # 1.2s (instant corner FB) .. 44s (walked FB)
    fb_invis_budget: int          # 1 or 2
    fb_eq_count: int              # 0 or 2
    fb_eq_xy: tuple[float, float]

    # Module 2: Flame Flinger safe corner
    ff_xy: tuple[float, float]
    ff_snipe_xy: tuple[float, float]
    ff_delay_s: float             # 10..26s
    rl_snipe_count: int           # 0 (safe corner) .. 3 (true FF threat snipe)

    # Module 3: Main Push + Rocket Backpack (DD) + Aimed Giant Arrow (AQ) + 3x EQ Snipe
    push_edge: str                # "N", "S", "W", "E"
    push_center_pos: float        # 2..48 along push edge (TH-aligned main push center!)
    push_spread: float            # 5..14 tiles
    push_start_s: float           # 55..98s
    dd_flank_sign: int            # -1 or +1 relative to push_center_pos
    aq_ability_delay_s: float     # ~0.40s (immediate aimed Giant Arrow + Action Figure!)
    bk_axe_cadence_s: tuple[float, float, float] = (5.0, 15.5, 27.0)
    dd_pincer: bool = True        # True: Rocket Backpack DD aims straight through MapCenter (25,25)!
    aq_xy: tuple[float, float] | None = None   # Exact red-line Giant Arrow tile aimed through anchor!
    dd_xy: tuple[float, float] | None = None   # Exact MapCenter-aligned Rocket Backpack tile!

    # Module 4: Core EQ, Safe-Corner Recall & Support Spells
    core_eq_xy: tuple[float, float] = (25.0, 25.0)
    recall_plan_s: float = 112.0
    redeploy_mode: str = "safe_corner"
    recall_redeploy_xy: tuple[float, float] | None = None
    freeze_xy: tuple[float, float] = (25.0, 25.0)
    ice_block_xy: tuple[float, float] = (25.0, 25.0)
    extra_invis_s: float = 98.0
    gw_landing_guard: str = "auto"  # "auto" | "none" | "ice_golem" | "invis" | "both"
    tag: str = "base"
    # Untagged historical snapshots use the original choreography.
    support_policy: str = "legacy"  # "legacy" | "lane_v2" | "gm_v3"
    # P4.10.5 human-mined 3-star degrees of freedom (backward-compatible defaults!)
    eq_order: str = "after_dd"      # "after_dd" | "before_dd" (8/8 human 3* replays use "before_dd"!)
    bk_mode: str = "co_push"        # "co_push" | "delayed_follow" | "delayed_flank" (11/11 human 3* delay BK!)
    bk_delay_s: float = 5.4         # Delay after t_push (15..22s for delayed_follow, 24..38s for delayed_flank)
    gw_wb_probe: bool = False       # Send 1 Wall Breaker along GW's path pre-FB strictly to probe Hidden Teslas!
    flank_sign: int = 1             # +1 or -1 adjacent flank for post-push Yeti+Barcher & delayed_flank BK
    healer_offset_ticks: int = 0    # Optional micro-phase shift for the 5 Healers (e.g. 0 or -2 ticks)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_deployable_grid(level_doc: Mapping[str, Any]) -> list[list[bool]]:
    """Return 50x50 boolean grid ``grid[y][x]`` of EXTERIOR legal troop deployment tiles.

    Matches native libg.so exact red-zone physics (while keeping fog-of-war parity by ignoring Hidden Teslas):
      - All buildings INCLUDING Walls (1000010, 1x1) create a 1-tile no-deploy red zone around their footprint.
      - Hero Flags (heroFlags, 2x2) create a 1-tile no-deploy red zone around their footprint.
      - Obstacles (obstacles) block their occupied tiles.
      - Exterior flood-fill from (0, 0) removes interior holes surrounded by walls/buildings so troops and
        heroes NEVER drop into an unspawnable interior pocket!
    """
    specs = load_building_specs()
    raw = [[True for _ in range(50)] for _ in range(50)]
    for b in level_doc.get("buildings") or []:
        did = int(b["data"])
        if did == HIDDEN_TESLA_ID:
            continue
        sp = specs.get(did)
        w = 1 if did == WALL_ID else (sp.width if sp else 3)
        h = 1 if did == WALL_ID else (sp.height if sp else 3)
        bx, by = int(b["x"]), int(b["y"])
        for yy in range(max(0, by - 1), min(50, by + h + 1)):
            for xx in range(max(0, bx - 1), min(50, bx + w + 1)):
                raw[yy][xx] = False
    for hf in level_doc.get("heroFlags") or []:
        if isinstance(hf, Mapping) and "x" in hf and "y" in hf:
            bx, by = int(hf["x"]), int(hf["y"])
            for yy in range(max(0, by - 1), min(50, by + 3)):
                for xx in range(max(0, bx - 1), min(50, bx + 3)):
                    raw[yy][xx] = False
    for ob in level_doc.get("obstacles") or []:
        if isinstance(ob, Mapping) and "x" in ob and "y" in ob:
            bx, by = int(ob["x"]), int(ob["y"])
            for yy in range(max(0, by), min(50, by + 3)):
                for xx in range(max(0, bx), min(50, bx + 3)):
                    raw[yy][xx] = False
    # Outer 1-tile border strip is ALWAYS deployable in CoC
    for i in range(50):
        raw[0][i] = True
        raw[49][i] = True
        raw[i][0] = True
        raw[i][49] = True

    # Exterior flood-fill from (0, 0): eliminates isolated interior gaps inside the base!
    grid = [[False for _ in range(50)] for _ in range(50)]
    q: deque[tuple[int, int]] = deque([(0, 0)])
    grid[0][0] = True
    while q:
        x, y = q.popleft()
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < 50 and 0 <= ny < 50 and raw[ny][nx] and not grid[ny][nx]:
                grid[ny][nx] = True
                q.append((nx, ny))
    return grid


def extract_redline_tiles(grid: Sequence[Sequence[bool]]) -> tuple[tuple[float, float], ...]:
    """Return all legal deployable tiles immediately adjacent to the 1-tile no-deploy red zone."""
    out: list[tuple[float, float]] = []
    for y in range(50):
        row = grid[y]
        for x in range(50):
            if not row[x]:
                continue
            if (
                (x > 0 and not row[x - 1])
                or (x < 49 and not row[x + 1])
                or (y > 0 and not grid[y - 1][x])
                or (y < 49 and not grid[y + 1][x])
            ):
                out.append((x + 0.5, y + 0.5))
    return tuple(out)


def snap_to_deployable(tx: float, ty: float, grid: Sequence[Sequence[bool]]) -> tuple[float, float]:
    """Snap ``(tx, ty)`` to the closest legal deployable tile center."""
    tx, ty = clamp_tile_xy(tx, ty)
    ix = max(0, min(49, int(tx)))
    iy = max(0, min(49, int(ty)))
    if grid[iy][ix]:
        return (tx, ty)
    best_pt = nearest_deployable_perimeter_tiles(tx, ty)
    best_d2 = (best_pt[0] - tx) ** 2 + (best_pt[1] - ty) ** 2
    for r in range(1, 14):
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if abs(dx) != r and abs(dy) != r:
                    continue
                nx, ny = ix + dx, iy + dy
                if 0 <= nx < 50 and 0 <= ny < 50 and grid[ny][nx]:
                    cx, cy = nx + 0.5, ny + 0.5
                    d2 = (cx - tx) ** 2 + (cy - ty) ** 2
                    if d2 < best_d2:
                        best_d2 = d2
                        best_pt = (cx, cy)
        if best_d2 <= (r + 1.0) ** 2:
            break
    return best_pt


def nearest_redline_tile(
    target_xy: tuple[float, float],
    grid: Sequence[Sequence[bool]],
    *,
    redline_tiles: Sequence[tuple[float, float]] = (),
    prefer_from_xy: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """Return the closest legal red-line deployable tile directly next to ``target_xy``.

    Prevents Rocket Balloons / troops from dropping at distant map borders (0.5 / 49.5)
    where their 4-second Haste boost gets completely wasted over empty grass!
    """
    candidates = redline_tiles if redline_tiles else extract_redline_tiles(grid)
    if not candidates:
        return snap_to_deployable(target_xy[0], target_xy[1], grid)
    tx, ty = target_xy
    if prefer_from_xy is None:
        return min(candidates, key=lambda p: (p[0] - tx) ** 2 + (p[1] - ty) ** 2)
    px, py = prefer_from_xy
    return min(
        candidates,
        key=lambda p: math.hypot(p[0] - tx, p[1] - ty) + 0.08 * math.hypot(p[0] - px, p[1] - py),
    )


def nearest_redline_tile_for_defense(
    target: DefenseBuilding,
    defenses: Sequence[DefenseBuilding],
    grid: Sequence[Sequence[bool]],
    *,
    redline_tiles: Sequence[tuple[float, float]] = (),
) -> tuple[float, float, int]:
    """Return ``(rx, ry, blockers_closer)`` for deploying Rocket Balloons directly onto ``target``.

    Strictly minimizes deploy-to-target distance on the red-line boundary while preferring tiles
    where ``target`` IS the nearest defense (so Balloons immediately lock onto ``target``!).
    """
    candidates = redline_tiles if redline_tiles else extract_redline_tiles(grid)
    if not candidates:
        p = snap_to_deployable(target.cx, target.cy, grid)
        return p[0], p[1], 0

    alive_defs = [b for b in defenses if b.hp > 0 and not b.hidden]
    # Narrow to top 32 closest red-line tiles to target for speed
    near = sorted(candidates, key=lambda p: (p[0] - target.cx) ** 2 + (p[1] - target.cy) ** 2)[:32]
    best_pt = near[0]
    best_key = (999, 999.0)
    best_blk = 0
    for px, py in near:
        dt = math.hypot(target.cx - px, target.cy - py)
        closer = sum(
            1 for b in alive_defs
            if b.uid != target.uid and math.hypot(b.cx - px, b.cy - py) < dt - 0.15
        )
        # Prefer 0-blocker direct lock if within +3.5 tiles of absolute closest red-line tile
        key = (closer if dt <= 10.5 else closer + 2, dt)
        if key < best_key:
            best_key = key
            best_pt = (px, py)
            best_blk = closer
    return best_pt[0], best_pt[1], best_blk


def _building_edge_dist(b: VisibleBuilding, px: float, py: float) -> float:
    """Exact tile distance from point ``(px, py)`` to building ``b``'s axis-aligned footprint."""
    dx = max(0.0, abs(b.cx - px) - b.half_w)
    dy = max(0.0, abs(b.cy - py) - b.half_w)
    return math.hypot(dx, dy)


def _point_to_edge_and_pos(pt: tuple[float, float]) -> tuple[str, float]:
    x, y = pt
    dists = [("N", y, x), ("S", 50.0 - y, x), ("W", x, y), ("E", 50.0 - x, y)]
    edge, _, pos = min(dists, key=lambda item: item[1])
    return edge, max(4.0, min(46.0, round(pos, 1)))


def _ray_hits_building(
    origin: tuple[float, float],
    unit_dir: tuple[float, float],
    b: VisibleBuilding,
    extra_radius: float,
) -> bool:
    vx, vy = b.cx - origin[0], b.cy - origin[1]
    proj = vx * unit_dir[0] + vy * unit_dir[1]
    if proj <= 0.2:
        return False
    perp = abs(vx * unit_dir[1] - vy * unit_dir[0])
    return perp <= b.half_w + extra_radius


def predict_dd_landing_xy(dd_deploy_xy: tuple[float, float]) -> tuple[float, float]:
    """Predict exact map-edge landing coordinate of Dragon Duke's Rocket Backpack dash!

    Verified in libg.so: ``DragonDukeDeadlyDashMapCenter`` (``MovementOverrideDistance=71``)
    flies in a straight line from ``dd_deploy_xy`` across ``MapCenter = (25.0, 25.0)`` all the
    way to the OPPOSITE boundary of the 50x50 map (~5.2s flight), then begins fighting there.
    """
    mx, my = MAP_CENTER_XY
    dx, dy = mx - dd_deploy_xy[0], my - dd_deploy_xy[1]
    norm = math.hypot(dx, dy)
    if norm < 1e-3:
        return (mx, my)
    ux, uy = dx / norm, dy / norm
    ts: list[float] = []
    if ux > 1e-6:
        ts.append((49.5 - mx) / ux)
    elif ux < -1e-6:
        ts.append((0.5 - mx) / ux)
    if uy > 1e-6:
        ts.append((49.5 - my) / uy)
    elif uy < -1e-6:
        ts.append((0.5 - my) / uy)
    pos_ts = [t for t in ts if t > 0.0]
    t_exit = min(pos_ts) if pos_ts else 24.5
    lx = max(0.5, min(49.5, mx + ux * t_exit))
    ly = max(0.5, min(49.5, my + uy * t_exit))
    return (round(lx, 2), round(ly, 2))


def aim_rocket_backpack_for_target(
    target_xy: tuple[float, float],
    grid: Sequence[Sequence[bool]],
    *,
    prefer_near_xy: tuple[float, float] | None = None,
    prefer_land_near_xy: tuple[float, float] | None = None,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Compute exact Dragon Duke Rocket Backpack deploy points piercing ``target_xy`` via MapCenter (25, 25).

    Returns list of ``(dd_xy, unit_dash_dir)`` candidates (both near-side and far-side of MapCenter)
    where ``dd_xy`` lies STRICTLY on the ray through ``(25.0, 25.0)`` and ``target_xy`` AND is legal.
    """
    mx, my = MAP_CENTER_XY
    dx, dy = target_xy[0] - mx, target_xy[1] - my
    dist_c = math.hypot(dx, dy)
    if dist_c < 0.75:
        # Target sits directly on MapCenter: ANY outer tile dashes through it!
        dirs = [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)]
    else:
        ux, uy = dx / dist_c, dy / dist_c
        # +u side: DD deploys beyond target and dashes IN through target -> MapCenter (tightest!)
        # -u side: DD deploys opposite MapCenter and dashes through MapCenter -> target
        dirs = [(ux, uy), (-ux, -uy)]
        # Near-center targets (e.g. central Revenge Tower / Monolith within ~4.5t of MapCenter):
        # cardinal N/S/E/W dashes through MapCenter ALSO clip the target within Rocket Backpack splash!
        if dist_c <= 4.5:
            for cx_d, cy_d in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
                perp = abs(dx * cy_d - dy * cx_d)
                if perp <= 2.1:
                    dirs.append((cx_d, cy_d))

    results: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for ox, oy in dirs:
        # Step outward from MapCenter along (ox, oy); start past target if same side
        start_r = (dist_c + 2.5) if (ox * dx + oy * dy) > 0 else 4.0
        found: tuple[float, float] | None = None
        for step_i in range(0, 60):
            r = start_r + step_i * 0.5
            px = mx + ox * r
            py = my + oy * r
            if not (0.5 <= px <= 49.5 and 0.5 <= py <= 49.5):
                # Also test exact boundary intersection point along the ray
                ts = []
                if ox > 1e-6:
                    ts.append((49.5 - mx) / ox)
                elif ox < -1e-6:
                    ts.append((0.5 - mx) / ox)
                if oy > 1e-6:
                    ts.append((49.5 - my) / oy)
                elif oy < -1e-6:
                    ts.append((0.5 - my) / oy)
                pos_ts = [t for t in ts if t > 0]
                if pos_ts:
                    t_b = min(pos_ts)
                    bx = max(0.5, min(49.5, mx + ox * t_b))
                    by = max(0.5, min(49.5, my + oy * t_b))
                    if grid[int(by)][int(bx)]:
                        found = (round(bx, 2), round(by, 2))
                break
            if grid[int(py)][int(px)]:
                found = (round(px, 2), round(py, 2))
                break
        if found is not None:
            # Dash direction is ALWAYS from dd_xy -> MapCenter (25.0, 25.0)!
            ddx, ddy = mx - found[0], my - found[1]
            dn = math.hypot(ddx, ddy)
            if dn > 0.5:
                results.append((found, (ddx / dn, ddy / dn)))

    if prefer_land_near_xy is not None and len(results) > 1:
        results.sort(
            key=lambda item: math.hypot(
                predict_dd_landing_xy(item[0])[0] - prefer_land_near_xy[0],
                predict_dd_landing_xy(item[0])[1] - prefer_land_near_xy[1],
            )
        )
    elif prefer_near_xy is not None and len(results) > 1:
        results.sort(key=lambda item: math.hypot(item[0][0] - prefer_near_xy[0], item[0][1] - prefer_near_xy[1]))
    return results


def aim_giant_arrow_for_target(
    target_xy: tuple[float, float],
    alive_buildings: Sequence[VisibleBuilding],
    grid: Sequence[Sequence[bool]],
    *,
    excluded_anchor_zones: Sequence[tuple[float, float, float]] = (),
    min_anchor_margin: float = 0.65,
    max_candidates: int = 8,
) -> list[tuple[tuple[float, float], tuple[float, float], VisibleBuilding]]:
    """Compute exact red-line Archer Queen deploy points so Giant Arrow strictly pierces ``target_xy``.

    Physics verified in libg.so:
      - AQ locks onto her strictly nearest alive building ``B_anchor`` (by footprint edge distance).
      - When Giant Arrow triggers (``ProjectileOnActivationCopyTarget=TRUE``), the arrow travels along
        the straight ray ``AQ_pos -> B_anchor.center`` across the entire map.
      - We step backwards from each surviving outer anchor ``B_anchor`` along ``-(target - B_anchor)``
        and pick the FIRST legal deployable tile where ``B_anchor`` beats every other alive building
        by at least ``min_anchor_margin`` tiles (robust to ±16st tap jitter!).

    Returns list of ``(aq_xy, unit_ray_dir, anchor_building)`` sorted by tightness & margin.
    """
    if not alive_buildings:
        return []
    tx, ty = target_xy
    found: list[tuple[float, tuple[float, float], tuple[float, float], VisibleBuilding]] = []

    for b in alive_buildings:
        dx, dy = tx - b.cx, ty - b.cy
        lv = math.hypot(dx, dy)
        if lv < 3.5:
            continue
        # Skip anchors inside areas expected to be cleared before AQ drops (GW walk / Fireball / FF)
        if any(math.hypot(b.cx - zx, b.cy - zy) <= zr for zx, zy, zr in excluded_anchor_zones):
            continue
        ux, uy = dx / lv, dy / lv

        # Step backwards from B_anchor along (-ux, -uy) to find the tightest legal red-line tile
        for step_i in range(4, 30):  # 2.0 .. 14.5 tiles behind anchor center
            step = step_i * 0.5
            px = b.cx - ux * step
            py = b.cy - uy * step
            if not (0.5 <= px <= 49.5 and 0.5 <= py <= 49.5):
                break
            ix, iy = int(px), int(py)
            if not grid[iy][ix]:
                continue
            # Check exact footprint edge distance to ALL alive buildings: B MUST be strictly nearest!
            d_anchor = _building_edge_dist(b, px, py)
            if d_anchor > 7.5:
                # Too far from anchor: AQ would walk far & risk retargeting before firing
                break
            d_second = 999.0
            beaten = False
            for o in alive_buildings:
                if o is b:
                    continue
                do = _building_edge_dist(o, px, py)
                if do < d_anchor + min_anchor_margin:
                    beaten = True
                    break
                if do < d_second:
                    d_second = do
            if beaten:
                continue
            margin = d_second - d_anchor
            # Prefer tight red-line distance (AQ locks immediately!) + high anchor lock margin
            rank_score = margin * 1.5 - d_anchor * 0.45
            found.append((rank_score, (round(px, 2), round(py, 2)), (ux, uy), b))
            break  # Found tightest valid point for this anchor

    found.sort(key=lambda item: -item[0])
    # Deduplicate spatially similar AQ launch points
    out: list[tuple[tuple[float, float], tuple[float, float], VisibleBuilding]] = []
    for _, pt, udir, anc in found:
        if all(math.hypot(pt[0] - o[0][0], pt[1] - o[0][1]) >= 3.0 for o in out):
            out.append((pt, udir, anc))
        if len(out) >= max_candidates:
            break
    return out


def _defense_weight(b: DefenseBuilding) -> float:
    return DEFENSE_VALUE_WEIGHTS.get(b.data_id, 2.2)


def _perimeter_point_along_ray(origin: tuple[float, float], target: tuple[float, float], grid: Sequence[Sequence[bool]]) -> tuple[float, float]:
    """Cast a ray from ``origin`` through ``target`` out to the map perimeter and snap to deployable."""
    dx = target[0] - origin[0]
    dy = target[1] - origin[1]
    norm = math.hypot(dx, dy)
    if norm < 1e-3:
        dx, dy = 1.0, -1.0
        norm = math.hypot(dx, dy)
    ux, uy = dx / norm, dy / norm
    ts = []
    if ux > 1e-6:
        ts.append((49.5 - target[0]) / ux)
    elif ux < -1e-6:
        ts.append((0.5 - target[0]) / ux)
    if uy > 1e-6:
        ts.append((49.5 - target[1]) / uy)
    elif uy < -1e-6:
        ts.append((0.5 - target[1]) / uy)
    t_hit = min(t for t in ts if t >= 0.0) if ts else 10.0
    px = max(0.5, min(49.5, target[0] + ux * t_hit))
    py = max(0.5, min(49.5, target[1] + uy * t_hit))
    return snap_to_deployable(px, py, grid)


def _angle_diff_deg(a: float, b: float) -> float:
    d = (a - b + 180.0) % 360.0 - 180.0
    return abs(d)


def _firespitter_hits_point(spitter: VisibleBuilding, pt: tuple[float, float]) -> bool:
    """Return True iff ``pt`` lies inside Firespitter's 16.0-tile firing cone."""
    dx = pt[0] - spitter.cx
    dy = pt[1] - spitter.cy
    dist = math.hypot(dx, dy)
    if dist > 16.5 or dist < 1.5:
        return False
    if spitter.aim_angle is None:
        return True  # Conservative if orientation unknown
    # CoC aim_angle: 0=+X/SE or 45/135/225/315; allow conservative ±65° cone
    pt_ang = math.degrees(math.atan2(dy, dx)) % 360.0
    return _angle_diff_deg(pt_ang, float(spitter.aim_angle) % 360.0) <= 65.0


def _gw_landing_danger(
    entry: tuple[float, float],
    target: DefenseBuilding,
    defs: Sequence[DefenseBuilding],
    hero_flags: Sequence[tuple[float, float]],
    th_xy: tuple[float, float],
) -> tuple[float, int]:
    """Estimate immediate post-Fireball lethality on Grand Warden at ``entry``.

    Threats inside ``FIREBALL_RADIUS`` of ``target`` are assumed destroyed/crippled by the Fireball.
    Returns ``(penalty_score, lethal_actor_count)`` where ``lethal_actor_count`` counts surviving
    Defending Heroes + Town Hall Guardian within immediate engagement range of ``entry``.
    """
    ex, ey = entry
    pen = 0.0
    lethal_actors = 0

    for hx, hy in hero_flags:
        if math.hypot(hx - target.cx, hy - target.cy) <= FIREBALL_RADIUS - 0.4:
            continue
        d = math.hypot(hx - ex, hy - ey)
        if d <= 10.5:
            pen += 4.5
            lethal_actors += 1
        elif d <= 13.0:
            pen += 2.2

    if math.hypot(th_xy[0] - target.cx, th_xy[1] - target.cy) > FIREBALL_RADIUS - 0.4:
        d_th = math.hypot(th_xy[0] - ex, th_xy[1] - ey)
        if d_th <= 11.5:
            pen += 5.0
            lethal_actors += 1
        elif d_th <= 14.0:
            pen += 2.2

    heavy_dps_names = {
        "Monolith",
        "Revenge Tower",
        "Inferno Tower",
        "Multi-Gear Tower",
        "Ricochet Cannon",
        "Multi-Archer Tower",
        "Scattershot",
        "X-Bow",
        "Firespitter",
        "Firecracker Tower",
        "Spell Tower",
    }
    dps_hits = 0
    for b in defs:
        if math.hypot(b.cx - target.cx, b.cy - target.cy) <= FIREBALL_RADIUS - 0.3:
            continue
        d_b = math.hypot(b.cx - ex, b.cy - ey)
        if b.name in heavy_dps_names and d_b <= 10.5:
            dps_hits += 1
            pen += 1.6
        elif d_b <= 8.5:
            pen += 0.55

    if dps_hits >= 3:
        pen += 2.5
    return pen, lethal_actors


def _shifted_perimeter_entries(
    base_entry: tuple[float, float],
    grid: Sequence[Sequence[bool]],
    offsets: Sequence[float] = (-7.5, 7.5),
) -> list[tuple[float, float]]:
    """Generate safe perimeter alternatives shifted tangentially along the nearest map edge."""
    ex, ey = base_entry
    out: list[tuple[float, float]] = []
    # Determine which map boundary base_entry sits closest to
    dists = [(ey, "N"), (50.0 - ey, "S"), (ex, "W"), (50.0 - ex, "E")]
    _, edge = min(dists, key=lambda kv: kv[0])
    for off in offsets:
        if edge in ("N", "S"):
            cand = snap_to_deployable(max(0.5, min(49.5, ex + off)), ey, grid)
        else:
            cand = snap_to_deployable(ex, max(0.5, min(49.5, ey + off)), grid)
        if math.hypot(cand[0] - ex, cand[1] - ey) >= 2.5:
            out.append(cand)
    return out


_HIGH_HP_EQ_IDS: frozenset[int] = frozenset({
    1000001,  # Town Hall
    1000014,  # Clan Castle
    1000077,  # Monolith
    1000097,  # Crafting Station
    1000086,  # Revenge Tower
    1000089,  # Firespitter
    1000027,  # Inferno Tower
    1000067,  # Scattershot
    1000021,  # X-Bow
    1000079,  # Multi-Gear Tower
    1000084,  # Multi-Archer Tower
    1000085,  # Ricochet Cannon
    1000102,  # Super Wizard Tower
    1000108,  # Firecracker Tower
    1000072,  # Spell Tower
})


def _optimize_fireball_eq_xy(
    target: DefenseBuilding,
    in_blast: list[DefenseBuilding],
    th_xy: tuple[float, float],
    cc_xy: tuple[float, float],
    eq_radius: float = 4.7,
) -> tuple[float, float]:
    """Choose the 2x Earthquake center maximizing covered high-HP value inside Fireball splash.

    Fragile buildings (Builder's Hut, Air Sweeper, Air Defense) already die to a bare Fireball;
    biasing 2xEQ onto surviving high-HP core structures (Monolith, Crafting Station, Inferno,
    Revenge Tower, Firespitter, TH, CC) yields far more actual kills per Fireball.
    """
    pts: list[tuple[float, float, float, float]] = []  # (cx, cy, half_w, weight)
    for b in in_blast:
        if b.data_id in _HIGH_HP_EQ_IDS:
            hw = float(getattr(b, "half_w", 1.5))
            pts.append((b.cx, b.cy, hw, max(2.0, _defense_weight(b))))
    if math.hypot(th_xy[0] - target.cx, th_xy[1] - target.cy) <= FIREBALL_RADIUS + 0.25:
        pts.append((th_xy[0], th_xy[1], 2.0, 5.5))
    if math.hypot(cc_xy[0] - target.cx, cc_xy[1] - target.cy) <= FIREBALL_RADIUS + 0.25:
        pts.append((cc_xy[0], cc_xy[1], 1.5, 6.0))
    if not pts:
        w_sum = sum(_defense_weight(b) for b in in_blast) or 1.0
        return (
            round(sum(b.cx * _defense_weight(b) for b in in_blast) / w_sum, 2),
            round(sum(b.cy * _defense_weight(b) for b in in_blast) / w_sum, 2),
        )
    w_hi = sum(w for _, _, _, w in pts)
    cands: list[tuple[float, float]] = [
        (sum(x * w for x, _, _, w in pts) / w_hi, sum(y * w for _, y, _, w in pts) / w_hi),
        (target.cx, target.cy),
    ]
    top_pts = sorted(pts, key=lambda p: -p[3])[:6]
    for x, y, _, _ in top_pts:
        cands.append((x, y))
    for i in range(len(top_pts)):
        for j in range(i + 1, len(top_pts)):
            cands.append(((top_pts[i][0] + top_pts[j][0]) * 0.5, (top_pts[i][1] + top_pts[j][1]) * 0.5))

    def _eq_score(cx: float, cy: float) -> tuple[float, float]:
        covered = 0.0
        margin_sum = 0.0
        for px, py, hw, w in pts:
            d = math.hypot(px - cx, py - cy)
            # EQ hits building if center or footprint edge lies inside eq_radius
            eff_r = eq_radius + min(0.6, hw * 0.35)
            if d <= eff_r:
                covered += w
                margin_sum += (eff_r - d) * w
        return (round(covered, 3), round(margin_sum, 3))

    best_xy = max(cands, key=lambda p: _eq_score(p[0], p[1]))
    return (round(best_xy[0], 2), round(best_xy[1], 2))


def analyze_base(level_doc: Mapping[str, Any], *, include_fireball_candidates: bool = True,
                 route_aware: bool = False) -> BaseAnalysis:
    """Analyze any scouted TH19 base into Fireball candidates, hero flags, & red-line deployable geometry."""
    specs = load_building_specs()
    observed = extract_defenses_from_level(dict(level_doc), specs=specs, include_hidden_tesla=False)
    defs = tuple(b for b in observed if not b.hidden)
    hazards = tuple(b for b in observed if b.hidden)
    grid = build_deployable_grid(level_doc)
    redline = extract_redline_tiles(grid)

    th_xy = (25.0, 25.0)
    cc_xy = (25.0, 25.0)
    vis_buildings: list[VisibleBuilding] = []
    for idx, b in enumerate(level_doc.get("buildings") or []):
        did = int(b["data"])
        if did == WALL_ID or did == HIDDEN_TESLA_ID:
            continue
        sp = specs.get(did)
        w = sp.width if sp else 3
        h = sp.height if sp else 3
        bcx = float(b["x"]) + w * 0.5
        bcy = float(b["y"]) + h * 0.5
        vis_buildings.append(
            VisibleBuilding(
                data_id=did,
                name=sp.name if sp else str(did),
                cx=bcx,
                cy=bcy,
                half_w=0.5 * max(w, h),
                attack_mode=bool(b["attack_mode"]) if "attack_mode" in b else None,
                attack_mode_weapon=int(b["attack_mode_weapon"]) if "attack_mode_weapon" in b and b["attack_mode_weapon"] is not None else None,
                aim_angle=int(b["aim_angle"]) if "aim_angle" in b and b["aim_angle"] is not None else None,
                uid=int(b.get("id", 500000000 + idx)),
            )
        )
        if did == TOWN_HALL_ID:
            th_xy = (bcx, bcy)
        elif did == CLAN_CASTLE_ID:
            cc_xy = (bcx, bcy)

    hero_flags: list[tuple[float, float]] = []
    for hf in level_doc.get("heroFlags") or []:
        if isinstance(hf, Mapping) and "x" in hf and "y" in hf:
            # Only defending hero banners (ignore empty banners if explicitly marked with no hero)
            hero_flags.append((float(hf["x"]) + 1.0, float(hf["y"]) + 1.0))

    cx = sum(b.cx for b in defs) / max(1, len(defs))
    cy = sum(b.cy for b in defs) / max(1, len(defs))
    vcenter = (cx, cy)
    profiles = protection(level_doc,vis_buildings,defs,hero_flags,vcenter) if route_aware else None

    if not include_fireball_candidates:
        return BaseAnalysis(
            defenses=defs,
            visible_buildings=tuple(vis_buildings),
            th_xy=th_xy,
            cc_xy=cc_xy,
            village_center_xy=vcenter,
            deployable=grid,
            fb_candidates=(),
            protection_map=profiles,
            hidden_hazards=hazards,
            hero_flag_xys=tuple(hero_flags),
            redline_tiles=redline,
        )

    # Score every visible defense as a Fireball center (6.0-tile splash + 2-spell max-margin invis!)
    scored: list[FireballCandidate] = []
    fallback_scored: list[FireballCandidate] = []
    corners = ((0.5, 0.5), (49.5, 0.5), (49.5, 49.5), (0.5, 49.5))

    for t in defs:
        in_blast = [b for b in defs if math.hypot(b.cx - t.cx, b.cy - t.cy) <= FIREBALL_RADIUS + 0.15]
        val = sum(_defense_weight(b) * (profiles[b.uid].factor() if profiles and b.uid in profiles else 1.)
                  for b in in_blast)
        if math.hypot(th_xy[0] - t.cx, th_xy[1] - t.cy) <= FIREBALL_RADIUS + 0.15:
            val += 4.5
        # Bonus if Fireball directly deletes Clan Castle before CC troops ever spawn!
        if math.hypot(cc_xy[0] - t.cx, cc_xy[1] - t.cy) <= FIREBALL_RADIUS - 0.15:
            val += 6.0
        if len(in_blast) < 2:
            continue

        eq_x, eq_y = _optimize_fireball_eq_xy(t, in_blast, th_xy, cc_xy)

        ray_entry = _perimeter_point_along_ray(vcenter, (t.cx, t.cy), grid)
        near_corner = min(corners, key=lambda c: math.hypot(c[0] - t.cx, c[1] - t.cy))
        entry_cands: list[tuple[float, float]] = [ray_entry, near_corner]
        entry_cands.extend(_shifted_perimeter_entries(ray_entry, grid, offsets=(-6.5, 6.5, -11.0, 11.0)))
        dedup_entries: list[tuple[float, float]] = []
        for ept in entry_cands:
            if all(math.hypot(ept[0] - q[0], ept[1] - q[1]) >= 1.5 for q in dedup_entries):
                dedup_entries.append(ept)

        safe_entries_for_t: list[FireballCandidate] = []
        best_fallback: FireballCandidate | None = None
        for entry in dedup_entries:
            d_ent = math.hypot(t.cx - entry[0], t.cy - entry[1])
            danger_pen, lethal_actors = _gw_landing_danger(entry, t, defs, hero_flags, th_xy)
            high_danger = (lethal_actors >= 2) or (danger_pen >= 8.5)
            sol = solve_invisibility_for_target(
                entry, t, defs, max_spells=2, min_desired_margin=0.45, dist_margin=0.35
            )
            instant_ok = bool(sol.feasible and sol.bottleneck_margin >= 0.20 and not high_danger)
            if instant_ok:
                chosen_sol = sol
            else:
                inward_ratio = min(0.35, 5.5 / max(1.0, d_ent))
                walk_xy = (entry[0] + (t.cx - entry[0]) * inward_ratio, entry[1] + (t.cy - entry[1]) * inward_ratio)
                defs_post_walk = [b for b in defs if b.uid == t.uid or b.dist_to_point(*entry) > 9.0]
                sol_w = solve_invisibility_for_target(
                    walk_xy, t, defs_post_walk, max_spells=2, min_desired_margin=0.45, dist_margin=0.35
                )
                chosen_sol = sol if (sol.feasible and sol.bottleneck_margin >= sol_w.bottleneck_margin - 0.15) else sol_w
                # Deep 2-Invis / 3-Invis ultra-deep core target pass (Crafting Station / Monolith / TH+CC core):
                # First try 2-Invis after deeper walk (12.5t clear); if STILL infeasible or weak on an ultra-high-value
                # core cluster (val >= 22.0), allow 3-Invis ultra-deep solving (max_spells=3)!
                if (not chosen_sol.feasible or chosen_sol.bottleneck_margin < 0.10) and val >= 18.0:
                    deep_ratio = min(0.45, 7.5 / max(1.0, d_ent))
                    walk_deep = (entry[0] + (t.cx - entry[0]) * deep_ratio, entry[1] + (t.cy - entry[1]) * deep_ratio)
                    defs_deep = [b for b in defs if b.uid == t.uid or b.dist_to_point(*entry) > 12.5]
                    sol_d = solve_invisibility_for_target(
                        walk_deep, t, defs_deep, max_spells=2, min_desired_margin=0.40, dist_margin=0.30
                    )
                    if sol_d.feasible and sol_d.bottleneck_margin >= 0.10:
                        chosen_sol = sol_d
                if (not chosen_sol.feasible or chosen_sol.bottleneck_margin < 0.15) and val >= 22.0:
                    sol_3 = solve_invisibility_for_target(
                        entry, t, defs, max_spells=3, min_desired_margin=0.40, dist_margin=0.30
                    )
                    if not (sol_3.feasible and sol_3.bottleneck_margin >= 0.15):
                        deep_ratio = min(0.45, 7.5 / max(1.0, d_ent))
                        walk_deep = (entry[0] + (t.cx - entry[0]) * deep_ratio, entry[1] + (t.cy - entry[1]) * deep_ratio)
                        defs_deep = [b for b in defs if b.uid == t.uid or b.dist_to_point(*entry) > 12.5]
                        sol_3w = solve_invisibility_for_target(
                            walk_deep, t, defs_deep, max_spells=3, min_desired_margin=0.40, dist_margin=0.30
                        )
                        if sol_3w.feasible and sol_3w.bottleneck_margin > (sol_3.bottleneck_margin if sol_3.feasible else -99.0):
                            sol_3 = sol_3w
                    if sol_3.feasible and sol_3.bottleneck_margin >= 0.12:
                        chosen_sol = sol_3
                        if not high_danger and sol_3.num_spells == 3 and sol_3.bottleneck_margin >= 0.20:
                            instant_ok = bool(sol_3.centers and all(b.dist_to_point(*entry) >= 0.0 for b in defs[:1])) and (
                                solve_invisibility_for_target(entry, t, defs, max_spells=3, min_desired_margin=0.40, dist_margin=0.30).bottleneck_margin >= 0.18
                            )
            if not chosen_sol.feasible or chosen_sol.bottleneck_margin < 0.10:
                continue
            eff_score = (
                val
                + (3.0 if instant_ok else 0.0)
                + (4.0 if instant_ok and any(b.data_id == MONOLITH_ID for b in in_blast) else 0.0)
                + min(1.5, chosen_sol.bottleneck_margin) * 1.5
                - (6.0 if len(chosen_sol.centers) >= 3 else 0.0)
                - 0.12 * d_ent
                - danger_pen
            )
            cand = FireballCandidate(
                target_cx=t.cx,
                target_cy=t.cy,
                target_name=t.name,
                target_uid=t.uid,
                gw_entry_xy=entry,
                eq_center_xy=(round(eq_x, 2), round(eq_y, 2)),
                invis_centers=tuple(chosen_sol.centers),
                invis_bottleneck=round(chosen_sol.bottleneck_margin, 3),
                splash_value=round(eff_score, 2),
                splash_count=len(in_blast),
                dist_gw_to_target=round(d_ent, 2),
                instant_feasible=instant_ok,
            )
            if high_danger:
                if best_fallback is None or cand.splash_value > best_fallback.splash_value:
                    best_fallback = cand
                continue
            safe_entries_for_t.append(cand)
        if safe_entries_for_t:
            safe_entries_for_t.sort(key=lambda c: (-c.splash_value, -c.invis_bottleneck))
            # Retain primary entry PLUS up to 1 distinct alternate angle (>= 10t apart) for this target!
            kept_t: list[FireballCandidate] = [safe_entries_for_t[0]]
            for alt in safe_entries_for_t[1:]:
                if math.hypot(alt.gw_entry_xy[0] - kept_t[0].gw_entry_xy[0], alt.gw_entry_xy[1] - kept_t[0].gw_entry_xy[1]) >= 10.0:
                    if alt.splash_value >= kept_t[0].splash_value - 4.0:
                        kept_t.append(alt)
                        break
            scored.extend(kept_t)
        elif best_fallback is not None:
            fallback_scored.append(best_fallback)

    if not scored:
        scored = fallback_scored

    scored.sort(key=lambda c: (-c.splash_value, -c.invis_bottleneck))
    diverse: list[FireballCandidate] = []
    # Pick up to 10 distinct Fireball targets with 4.5t spacing (keeps Crafting Station / Monolith / TH-core
    # distinct instead of 6.5t suppressing a 6.0t-away core target like Crafting Station on extra-156!)
    for c in scored:
        if all(math.hypot(c.target_cx - d.target_cx, c.target_cy - d.target_cy) >= 4.5 for d in diverse):
            diverse.append(c)
        if len(diverse) >= 10:
            break
    # Then append up to 2 high-value alternate-angle entries for top targets (>= 10t entry separation, max 12 total)
    for c in scored:
        if len(diverse) >= 12:
            break
        if any(
            math.hypot(c.target_cx - d.target_cx, c.target_cy - d.target_cy) < 2.0
            and math.hypot(c.gw_entry_xy[0] - d.gw_entry_xy[0], c.gw_entry_xy[1] - d.gw_entry_xy[1]) < 10.0
            for d in diverse
        ):
            continue
        if any(math.hypot(c.target_cx - d.target_cx, c.target_cy - d.target_cy) < 2.0 for d in diverse):
            diverse.append(c)
    return BaseAnalysis(
        defenses=defs,
        visible_buildings=tuple(vis_buildings),
        th_xy=th_xy,
        cc_xy=cc_xy,
        village_center_xy=vcenter,
        deployable=grid,
        fb_candidates=tuple(diverse or scored[:4]),
        protection_map=profiles,
        hidden_hazards=hazards,
        hero_flag_xys=tuple(hero_flags),
        redline_tiles=redline,
    )


GROUND_RANGES: dict[int, float] = {
    1000021: 14.0,
    1000097: 12.0,
    1000089: 16.0,
    1000019: 7.0,
    1000015: 7.0,
    1000011: 7.0,   # Wizard Tower
    1000102: 8.0,   # Super Wizard Tower
    1000032: 6.0,   # Bomb Tower
    1000008: 9.0,   # Cannon
    1000085: 9.0,   # Ricochet Cannon
    1000009: 10.0,  # Archer Tower
    1000084: 10.0,  # Multi-Archer Tower
    1000067: 10.0,  # Scattershot
    1000027: 10.0,  # Inferno Tower
    1000108: 10.0,  # Firecracker Tower
    1000107: 9.0,   # Spiky Tower
    1000079: 12.0,  # Multi-Gear Tower (long mode conservative)
    1000013: 11.0,  # Mortar
    1000077: 11.0,  # Monolith
    1000086: 11.0,  # Revenge Tower
}


def rank_flame_flinger_corners(
    base: BaseAnalysis,
    gw_entry_xy: tuple[float, float],
    fb_target_xy: tuple[float, float] | None = None,
) -> list[FlameFlingerCandidate]:
    """Score corners & mid-edges for Flame Flinger safety against ALL real ground-hitting FF killers:

    1. Complete ground-defense attack-range check across ``ff_xy`` (deploy spot), ``ff_stand`` (11.0t standoff),
       and ``ff_deep`` (+3.0t advance):
         - Long-range: X-Bow (14.0t Ground / 11.5t Air&Ground), Mortar (11.0t), Monolith/Revenge (11.0t),
           Firespitter (16.0t cone), Multi-Gear Tower (12.0t long / 8.0t fast)
         - Short/Mid-range (KILL FF if placed too close or FF walks in!): Wizard Tower (7.0t),
           Super Wizard Tower (8.0t), Bomb Tower (6.0t), Cannon/Ricochet (9.0t), Archer/Multi-Archer (10.0t),
           Scattershot (10.0t), Inferno (10.0t), Firecracker Tower (10.0t), Spiky Tower (9.0t)
    2. Non-defense killers: Defending Heroes (13.5t), Clan Castle (12.5t), Town Hall Guardian (13.0t).
    3. Deploy points pushed comfortably to outer edge (0.45 / 49.55) so ±20st tap jitter NEVER grazes red-line!
    """
    spots = [
        ("NW", (0.7, 0.7)),
        ("NE", (49.3, 0.7)),
        ("SE", (49.3, 49.3)),
        ("SW", (0.7, 49.3)),
        ("N_mid", (25.0, 0.45)),
        ("E_mid", (49.55, 25.0)),
        ("S_mid", (25.0, 49.55)),
        ("W_mid", (0.45, 25.0)),
    ]
    from src.skills.flame_flinger import assess_ff_corner_threats

    # Complete ground-targeting defense attack ranges (tiles)
    ff_ground_ranges = GROUND_RANGES
    vis_by_uid = {b.uid: b for b in base.visible_buildings}
    # Exclude defenses already deleted by Fireball!
    rem_defs = [
        b for b in base.defenses
        if fb_target_xy is None or math.hypot(b.cx - fb_target_xy[0], b.cy - fb_target_xy[1]) > FIREBALL_RADIUS
    ]

    out: list[FlameFlingerCandidate] = []
    for name, pt in spots:
        d_gw = math.hypot(pt[0] - gw_entry_xy[0], pt[1] - gw_entry_xy[1])
        if d_gw < 22.0:
            continue
        ff_xy = snap_to_deployable(pt[0], pt[1], base.deployable)
        if not rem_defs:
            continue

        # 1. Identify ALL TRUE defense threats that hit Flame Flinger at deploy/standoff (immediate)
        #    or +3.0t advance — using exact X-Bow Ground(14.0t)/Air&Ground(11.5t) & Mortar(11.0t) ranges!
        first_t = min(rem_defs, key=lambda b: math.hypot(b.cx - ff_xy[0], b.cy - ff_xy[1]))
        rep = assess_ff_corner_threats(
            ff_xy,
            rem_defs,
            ff_ground_ranges,
            vis_by_uid=vis_by_uid,
            firespitter_hits_fn=_firespitter_hits_point,
        )
        ff_stand = rep.ff_stand
        ff_deep = rep.ff_deep
        xbow_threats = list(rep.xbow_threats)
        mortar_threats = list(rep.mortar_threats)
        immediate_killers = list(rep.immediate_killers)
        advance_killers = list(rep.advance_killers)
        all_true_defs = list(rep.all_threats)

        # 2. Non-defense Flame Flinger killers: Defending Heroes (14.5t), CC troops (14.0t), TH Guardian (15.0t)!
        #    TH19 Town Hall Guardian (Longshot/Logger) INSTANT-KILLS Flame Flinger once lured!
        hero_threats = sum(
            1 for hx, hy in base.hero_flag_xys
            if min(math.hypot(hx - ff_xy[0], hy - ff_xy[1]), math.hypot(hx - ff_stand[0], hy - ff_stand[1]), math.hypot(hx - ff_deep[0], hy - ff_deep[1])) <= 14.5
        )
        cc_hit = min(
            math.hypot(base.cc_xy[0] - ff_xy[0], base.cc_xy[1] - ff_xy[1]),
            math.hypot(base.cc_xy[0] - ff_stand[0], base.cc_xy[1] - ff_stand[1]),
            math.hypot(base.cc_xy[0] - ff_deep[0], base.cc_xy[1] - ff_deep[1]),
        ) <= 14.0
        th_hit = min(
            math.hypot(base.th_xy[0] - ff_xy[0], base.th_xy[1] - ff_xy[1]),
            math.hypot(base.th_xy[0] - ff_stand[0], base.th_xy[1] - ff_stand[1]),
            math.hypot(base.th_xy[0] - ff_deep[0], base.th_xy[1] - ff_deep[1]),
        ) <= 15.0

        # 3. Pick Rocket Balloon escort target STRICTLY from true defense threats.
        #    CRITICAL FIX: NEVER snipe a front Mortar while leaving an unsnipeable Ground X-Bow
        #    inside FF's immediate deploy/standoff range! Only commit escort RLs when sniping
        #    leaves ZERO remaining immediate killers (or when all threats are advance-only).
        snipe_xy = ff_xy
        snipe_target_xy = (first_t.cx, first_t.cy)
        snipe_target_name = ""
        rec_rl = 0
        snipeable_threat = False
        sniped_uid: int | None = None

        snipe_pool = immediate_killers if immediate_killers else advance_killers
        if snipe_pool and len(immediate_killers) <= 1:
            threat_evals: list[tuple[int, int, float, DefenseBuilding, tuple[float, float]]] = []
            for tb in snipe_pool:
                rx, ry, n_blk = nearest_redline_tile_for_defense(
                    tb, rem_defs, base.deployable, redline_tiles=base.redline_tiles
                )
                d_r = math.hypot(tb.cx - rx, tb.cy - ry)
                prio = 0 if tb.data_id in (XBOW_ID, MONOLITH_ID, FIRESPITTER_ID) else (1 if tb.data_id == MORTAR_ID else 2)
                threat_evals.append((n_blk, prio, d_r, tb, (rx, ry)))
            threat_evals.sort(key=lambda item: (item[0] > 0, item[1], item[0], item[2]))
            best_blk, _, best_dr, best_tb, best_rxy = threat_evals[0]
            if best_blk == 0 and best_dr <= 9.5:
                snipeable_threat = True
                sniped_uid = best_tb.uid
                snipe_xy = best_rxy
                snipe_target_xy = (best_tb.cx, best_tb.cy)
                snipe_target_name = best_tb.name
                # Mortar/Wizard/Cannon/Archer die to 2 Rocket Loons; X-Bow/Monolith/Firespitter need 3
                rec_rl = 2 if (best_tb.data_id in (MORTAR_ID, 1000011, 1000007, 1000008, 1000032) and best_blk == 0) else 3

        # Grandmaster principle: Flame Flinger's PRIMARY job is funneling & compressing the base
        # corridor (clearing BOTH defenses AND trash buildings!); destroying defenses is a bonus.
        clearable_bldgs = [
            b for b in base.visible_buildings
            if b.data_id != WALL_ID
            and (fb_target_xy is None or math.hypot(b.cx - fb_target_xy[0], b.cy - fb_target_xy[1]) > FIREBALL_RADIUS)
            and min(math.hypot(b.cx - ff_stand[0], b.cy - ff_stand[1]), math.hypot(b.cx - ff_deep[0], b.cy - ff_deep[1])) <= 15.5
        ]
        nearby_defs = [b for b in rem_defs if math.hypot(b.cx - ff_stand[0], b.cy - ff_stand[1]) <= 13.5]
        funnel_bonus = 2.5 if 28.0 <= d_gw <= 54.0 else 0.5
        rem_imm = [b for b in immediate_killers if b.uid != sniped_uid]
        rem_adv = [b for b in advance_killers if b.uid != sniped_uid]
        # Hard-penalize any remaining UNSNIPED immediate killer (X-Bow/Monolith/Firespitter/Mortar/Multi-Archer/etc.)
        # so FF NEVER drops into an active X-Bow, Mortar, or Multi-Archer Tower's range!
        imm_pen = 0.0
        for b in rem_imm:
            if b.data_id in (XBOW_ID, MONOLITH_ID, FIRESPITTER_ID, 1000079, 1000097):
                imm_pen += 34.0
            elif b.data_id in (MORTAR_ID, 1000084, 1000027, 1000067, 1000085, 1000108, 1000102):
                imm_pen += 28.0
            else:
                imm_pen += 20.0
        adv_pen = 5.5 * len(rem_adv)
        score = (
            funnel_bonus
            + 0.50 * min(14, len(clearable_bldgs))
            + 0.25 * min(6, len(nearby_defs))
            - imm_pen
            - adv_pen
            - (1.2 if snipeable_threat else 0.0)
            - 18.0 * hero_threats
            - (26.0 if cc_hit else 0.0)
            - (30.0 if th_hit else 0.0)
        )
        out.append(
            FlameFlingerCandidate(
                corner_name=name,
                ff_xy=ff_xy,
                snipe_xy=snipe_xy,
                snipe_target_xy=snipe_target_xy,
                safety_score=round(score, 2),
                mortar_threat=len(mortar_threats),
                xbow_threat=len(xbow_threats),
                recommended_rl_count=rec_rl,
                hero_threat=hero_threats,
                cc_threat=cc_hit,
                th_threat=th_hit,
                snipe_target_name=snipe_target_name,
            )
        )
    out.sort(key=lambda c: -c.safety_score)
    return out


def solve_snipe_combos(
    base: BaseAnalysis,
    fb_target_xy: tuple[float, float],
    gw_entry_xy: tuple[float, float],
    ff_xy: tuple[float, float],
    *,
    top_k: int = 3,
    alive_buildings_override: Sequence[VisibleBuilding] | None = None,
    cc_lured_override: bool | None = None,
    legacy: bool = False,
) -> list[SnipeCombo]:
    """Solve EXACT aimed Rocket Backpack (DD via MapCenter) + Giant Arrow (AQ via surviving anchor) + 3x EQ combos.

    Can run BOTH pre-battle (on scouted layout) AND live at ``t_push`` (passing live ``hp > 0`` buildings
    and real ``cc_lured`` status for closed-loop re-aiming!).
    """
    if alive_buildings_override is not None:
        rem_all = list(alive_buildings_override)
        excluded_zones: tuple[tuple[float, float, float], ...] = ()
    else:
        rem_all = [
            b for b in base.visible_buildings
            if math.hypot(b.cx - fb_target_xy[0], b.cy - fb_target_xy[1]) > FIREBALL_RADIUS + 0.3
        ]
        # Exclude GW walk zone, Fireball zone, and Flame Flinger zone as Giant Arrow anchors so B_anchor stays alive!
        excluded_zones = (
            (fb_target_xy[0], fb_target_xy[1], FIREBALL_RADIUS + 1.5),
            (gw_entry_xy[0], gw_entry_xy[1], 11.0),
            (ff_xy[0], ff_xy[1], 13.5),
        )

    # Determine if Clan Castle troops are ALREADY lured before main push!
    # CRITICAL FIX: Fireball splash NEVER lures Clan Castle — only a unit physically walking within
    # CC trigger radius (~12.0t) lures CC! Checking dist(CC, fb_target_xy) <= 12.5 falsely demoted
    # unlured CC on bases like public-07 where GW dropped at (0.5, 0.5) (29.7t away from CC)!
    if cc_lured_override is not None:
        cc_lured = cc_lured_override
    else:
        fb_kills_cc = math.hypot(base.cc_xy[0] - fb_target_xy[0], base.cc_xy[1] - fb_target_xy[1]) <= FIREBALL_RADIUS
        gw_lures_cc = math.hypot(base.cc_xy[0] - gw_entry_xy[0], base.cc_xy[1] - gw_entry_xy[1]) <= 13.0
        ff_lures_cc = math.hypot(base.cc_xy[0] - ff_xy[0], base.cc_xy[1] - ff_xy[1]) <= 13.5
        cc_lured = (not fb_kills_cc) and (gw_lures_cc or ff_lures_cc)

    key_targets = [b for b in rem_all if _snipe_weight(b, cc_lured=cc_lured) > 0.0]
    if not rem_all or not key_targets:
        return []
    kt_weights = [_snipe_weight(kt, cc_lured=cc_lured) for kt in key_targets]
    kt_high = [_is_high_threat_snipe(kt, cc_lured=cc_lured) for kt in key_targets]
    profiles = base.protection_map if not legacy else None
    route_cache = {}
    def factor(k, entry):
        if not profiles:
            return 1.
        key = (k,entry)
        if key not in route_cache:
            kt = key_targets[k]
            route_cache[key] = route_factor(kt,profiles.get(kt.uid),entry,
                                             base.village_center_xy,_firespitter_hits_point)
        return route_cache[key]

    # 1. Build EXACT Giant Arrow rays (AQ red-line -> surviving anchor -> key targets)
    #    and EXACT Rocket Backpack rays (DD -> MapCenter (25, 25))!
    aq_rays: list[tuple[tuple[float, float], str, float, set[int], float, int, VisibleBuilding]] = []
    dd_rays: list[tuple[tuple[float, float], set[int], float, int]] = []
    seen_aq: list[tuple[float, float]] = []
    seen_dd: list[tuple[float, float]] = []

    priority_targets = sorted(
        range(len(key_targets)),
        key=lambda i: (-int(kt_high[i]), -kt_weights[i]),
    )[:10]

    for idx_t in priority_targets:
        kt = key_targets[idx_t]
        # AQ Giant Arrow exact aimed candidates (7 candidates to preserve edge diversity & speed)
        for aq_pt, udir, anchor_b in aim_giant_arrow_for_target(
            (kt.cx, kt.cy), rem_all, base.deployable, excluded_anchor_zones=excluded_zones, max_candidates=7
        ):
            if any(math.hypot(aq_pt[0] - p[0], aq_pt[1] - p[1]) < 1.5 for p in seen_aq):
                continue
            seen_aq.append(aq_pt)
            hit_idxs = {
                j for j, o in enumerate(key_targets)
                if _ray_hits_building(aq_pt, udir, o, extra_radius=0.55)
            }
            if hit_idxs:
                edge, pos = _point_to_edge_and_pos(aq_pt)
                rval = sum(kt_weights[j] for j in hit_idxs)
                hcnt = sum(1 for j in hit_idxs if kt_high[j])
                aq_rays.append((aq_pt, edge, pos, hit_idxs, rval, hcnt, anchor_b))

        # DD Rocket Backpack exact MapCenter (25, 25) candidates
        for dd_pt, ddir in aim_rocket_backpack_for_target((kt.cx, kt.cy), base.deployable):
            if any(math.hypot(dd_pt[0] - p[0], dd_pt[1] - p[1]) < 1.5 for p in seen_dd):
                continue
            seen_dd.append(dd_pt)
            hit_idxs = {
                j for j, o in enumerate(key_targets)
                if _ray_hits_building(dd_pt, ddir, o, extra_radius=0.80)
            }
            if hit_idxs:
                rval = sum(kt_weights[j] for j in hit_idxs)
                hcnt = sum(1 for j in hit_idxs if kt_high[j])
                dd_rays.append((dd_pt, hit_idxs, rval, hcnt))

    if not aq_rays or not dd_rays:
        return []

    # 2. Candidate 3x EQ centers: STRICTLY center on High-Threat targets (Monolith, unlured CC,
    #    Revenge Tower, Spell Tower, Firespitter, Firecracker) + pairs of High-Threat targets whenever any exist!
    #    NEVER waste the 3xEQ + Giant Arrow + Rocket Backpack combo on Builders Huts / X-Bows / Infernos!
    has_any_high = any(kt_high)
    eq_centers: list[tuple[float, float]] = [
        (kt.cx, kt.cy) for idx, kt in enumerate(key_targets)
        if (kt_high[idx] if has_any_high else kt_weights[idx] >= 4.2)
    ]
    for i in range(len(key_targets)):
        if has_any_high and not kt_high[i]:
            continue
        for j in range(i + 1, len(key_targets)):
            if has_any_high and not kt_high[j]:
                continue
            a, b = key_targets[i], key_targets[j]
            pair_limit = (EQ_RADIUS - 0.35) * 1.90
            if profiles:
                # Native extra-151 probe: a single quake damages both 3x3 buildings
                # with centers 10.05 tiles apart. Use a conservative inner footprint.
                pair_limit = 2 * (EQ_RADIUS - .35 + min(1., a.half_w, b.half_w))
            if math.hypot(a.cx - b.cx, a.cy - b.cy) <= pair_limit:
                eq_centers.append((0.5 * (a.cx + b.cx), 0.5 * (a.cy + b.cy)))

    # 3. Pair best aimed AQ + aimed DD + 3x EQ (strictly inside EQ_RADIUS - 0.35 = 4.35t for ±16st safety!)
    combos: list[SnipeCombo] = []
    eq_eff_r = EQ_RADIUS - 0.35
    for ex, ey in eq_centers:
        eq_idxs = {
            idx for idx, kt in enumerate(key_targets)
            if math.hypot(kt.cx - ex, kt.cy - ey) <= eq_eff_r + (min(1.,kt.half_w) if profiles else 0.)
        }
        if not eq_idxs:
            continue
        eq_high_idxs = {idx for idx in eq_idxs if kt_high[idx]}
        if has_any_high and not eq_high_idxs:
            continue

        aq_hit = [
            (r, r[3] & eq_idxs, sum(kt_weights[k] for k in (r[3] & eq_idxs)))
            for r in aq_rays if r[3] & eq_idxs
        ]
        dd_hit = [
            (r, r[1] & eq_idxs, sum(kt_weights[k] for k in (r[1] & eq_idxs)))
            for r in dd_rays if r[1] & eq_idxs
        ]
        if not aq_hit and not dd_hit:
            continue
        aq_pool = sorted(aq_hit, key=lambda x: -(x[2] + 0.35 * x[0][4] + 4.0 * x[0][5]))[:10] if aq_hit else [
            (r, set(), 0.0) for r in sorted(aq_rays, key=lambda x: -x[4])[:4]
        ]
        dd_pool = sorted(dd_hit, key=lambda x: -(x[2] + 0.35 * x[0][2] + 4.0 * x[0][3]))[:10] if dd_hit else [
            (r, set(), 0.0) for r in sorted(dd_rays, key=lambda x: -x[2])[:4]
        ]

        best_pair: SnipeCombo | None = None
        for r_aq, aq_eq, _ in aq_pool:
            for r_dd, dd_eq, _ in dd_pool:
                # CRITICAL PHYSICS (verified in libg.so!):
                # Rocket Backpack flies from r_dd[0] across MapCenter (25, 25) and LANDS on the
                # OPPOSITE edge at `dd_land_xy = predict_dd_landing_xy(r_dd[0])`!
                # For DD, AQ, and BK to advance TOGETHER in one synchronized corridor, DD's
                # LANDING position (NOT his launch position!) MUST be right next to AQ!
                dd_land = predict_dd_landing_xy(r_dd[0])
                d_land_aq = math.hypot(dd_land[0] - r_aq[0][0], dd_land[1] - r_aq[0][1])
                if d_land_aq > (22 if legacy else MAX_LANDING_GAP):
                    continue
                both_eq = aq_eq & dd_eq
                either_eq = aq_eq | dd_eq
                all_hit_high = {k for k in (r_aq[3] | r_dd[1]) if kt_high[k]}
                eq_hit_high = {k for k in either_eq if kt_high[k]}
                triple_high = {k for k in both_eq if kt_high[k]}

                triple_w = sum(kt_weights[k] for k in both_eq)
                double_only_w = sum(kt_weights[k] for k in (either_eq - both_eq))
                eq_other_w = sum(kt_weights[k] for k in (eq_idxs - either_eq))
                # Strongly reward TRUE triple-hits (3xEQ + AQ + DD actually ONE-SHOTTING High-Threat targets!)
                multi_high_bonus = (
                    22.0 * len(triple_high)
                    + 14.0 * max(0, len(triple_high) - 1)
                    + 6.0 * max(0, len(eq_hit_high) - len(triple_high))
                    + 4.0 * len(all_hit_high)
                )
                line_bonus = 0.25 * (r_aq[4] + r_dd[2])

                # Reward the predicted landing gap continuously for lane_v2.
                conv_bonus = ((12 if d_land_aq <= 14 else 6) if legacy
                              else 15.0 - 1.5 * max(0, d_land_aq - 3))
                fb_hits_th = math.hypot(base.th_xy[0] - fb_target_xy[0], base.th_xy[1] - fb_target_xy[1]) <= FIREBALL_RADIUS + 1.0
                th_bonus = 0.0
                if not fb_hits_th:
                    min_th_d = min(
                        math.hypot(r_aq[0][0] - base.th_xy[0], r_aq[0][1] - base.th_xy[1]),
                        math.hypot(dd_land[0] - base.th_xy[0], dd_land[1] - base.th_xy[1]),
                    )
                    if min_th_d <= 22.0:
                        th_bonus = 12.0
                    elif min_th_d <= 30.0:
                        th_bonus = 5.0
                    else:
                        th_bonus = -8.0

                ff_clear = 1.5 if math.hypot(r_aq[0][0] - ff_xy[0], r_aq[0][1] - ff_xy[1]) >= 12.0 else -2.0
                score = (
                    2.8 * triple_w
                    + 1.15 * double_only_w
                    + 0.35 * eq_other_w
                    + multi_high_bonus
                    + line_bonus
                    + conv_bonus
                    + th_bonus
                    + ff_clear
                )
                if profiles:
                    # Scale both damage and the old flat high-threat bonuses. A cone facing
                    # away from the push should not get a full high-threat bonus.
                    for k in either_eq | all_hit_high:
                        weight = kt_weights[k] * (2.8 if k in both_eq else 1.15 if k in either_eq else 0.)
                        if kt_high[k]:
                            weight += 4 + (22 if k in both_eq else 6 if k in either_eq else 0)
                        score += weight * (factor(k,r_aq[0])-1)
                if has_any_high and not eq_hit_high:
                    score -= 60.0
                elif has_any_high and not triple_high:
                    score -= 24.0
                elif not eq_high_idxs:
                    score -= 25.0
                if best_pair is None or score > best_pair.score:
                    focus = [k for k in (both_eq or either_eq) if kt_high[k]] or list(both_eq or either_eq)
                    names = tuple(sorted({key_targets[k].name for k in focus}))
                    anc = r_aq[6]
                    best_pair = SnipeCombo(
                        aq_xy=r_aq[0],
                        aq_edge=r_aq[1],
                        aq_edge_pos=r_aq[2],
                        dd_xy=r_dd[0],
                        core_eq_xy=(round(ex, 1), round(ey, 1)),
                        score=round(score, 2),
                        triple_hit_names=names,
                        aq_anchor_name=anc.name,
                        aq_anchor_xy=(anc.cx, anc.cy),
                    )
        if best_pair is not None:
            combos.append(best_pair)

    combos.sort(key=lambda c: -c.score)
    distinct: list[SnipeCombo] = []
    # Guarantee multi-edge coverage first: keep the top combo on EACH available edge (N, E, S, W)
    # so search never collapses onto a single edge and misses 3-star corridors on the other 3 sides!
    seen_edges: set[str] = set()
    for c in combos:
        if c.aq_edge not in seen_edges:
            distinct.append(c)
            seen_edges.add(c.aq_edge)
        if len(distinct) >= top_k:
            return distinct
    for c in combos:
        if all(
            math.hypot(c.core_eq_xy[0] - d.core_eq_xy[0], c.core_eq_xy[1] - d.core_eq_xy[1]) >= 4.5
            or c.aq_edge != d.aq_edge
            for d in distinct
        ):
            distinct.append(c)
        if len(distinct) >= top_k:
            break
    return distinct


def pick_safe_recall_corner(
    base: BaseAnalysis,
    gw_entry_xy: tuple[float, float],
    ff_xy: tuple[float, float],
    aq_xy: tuple[float, float],
    dd_xy: tuple[float, float],
    fb_target_xy: tuple[float, float],
) -> tuple[float, float]:
    """Pick the safest untouched corner for recalled GW + 5 Healers (NEVER merging with the 3 main heroes!)."""
    corners = [
        (1.5, 1.5), (48.5, 1.5), (48.5, 48.5), (1.5, 48.5),
        (12.0, 0.8), (38.0, 0.8), (12.0, 49.2), (38.0, 49.2),
        (0.8, 12.0), (0.8, 38.0), (49.2, 12.0), (49.2, 38.0),
    ]
    heavy_ids = {1000077, 1000086, 1000027, 1000067, 1000089}
    rem_heavy = [
        b for b in base.defenses
        if b.data_id in heavy_ids and math.hypot(b.cx - fb_target_xy[0], b.cy - fb_target_xy[1]) > FIREBALL_RADIUS
    ]

    dd_fight_xy = predict_dd_landing_xy(dd_xy)
    best_pt = (1.5, 48.5)
    best_score = -1e9
    for idx, pt in enumerate(corners):
        s_pt = snap_to_deployable(pt[0], pt[1], base.deployable)
        d_aq = math.hypot(s_pt[0] - aq_xy[0], s_pt[1] - aq_xy[1])
        d_dd = math.hypot(s_pt[0] - dd_fight_xy[0], s_pt[1] - dd_fight_xy[1])
        d_gw = math.hypot(s_pt[0] - gw_entry_xy[0], s_pt[1] - gw_entry_xy[1])
        d_ff = math.hypot(s_pt[0] - ff_xy[0], s_pt[1] - ff_xy[1])
        min_hero_sep = min(d_aq, d_dd)
        heavy_near = sum(1 for b in rem_heavy if math.hypot(b.cx - s_pt[0], b.cy - s_pt[1]) <= 13.5)
        corner_bonus = 8.0 if idx < 4 else 0.0
        score = corner_bonus + 0.65 * min_hero_sep + 0.25 * min(d_gw, 30.0) + 0.15 * min(d_ff, 25.0) - 5.0 * heavy_near
        if score > best_score:
            best_score = score
            best_pt = s_pt
    return best_pt


def _edge_point(edge: str, pos: float, grid: Sequence[Sequence[bool]], *, redline_tiles: Sequence[tuple[float, float]] = ()) -> tuple[float, float]:
    """Return a tight deployable point along ``edge`` at coordinate ``pos`` (snapped toward red-line, not wasted far corner)."""
    pos = max(2.0, min(48.0, float(pos)))
    if edge == "N":
        raw = (pos, 0.5)
        inward = (pos, 16.0)
    elif edge == "S":
        raw = (pos, 49.5)
        inward = (pos, 34.0)
    elif edge == "W":
        raw = (0.5, pos)
        inward = (16.0, pos)
    else:
        raw = (49.5, pos)
        inward = (34.0, pos)
    # Snap inward onto tight red-line near this edge slot so troops/heroes don't hike 10 empty tiles!
    if redline_tiles:
        near = [
            p for p in redline_tiles
            if (abs(p[0] - pos) <= 5.5 if edge in ("N", "S") else abs(p[1] - pos) <= 5.5)
            and math.hypot(p[0] - raw[0], p[1] - raw[1]) <= 14.0
        ]
        if near:
            return min(near, key=lambda p: math.hypot(p[0] - inward[0], p[1] - inward[1]))
    return snap_to_deployable(raw[0], raw[1], grid)


def _pick_redline_rloon_drop(
    near_xy: tuple[float, float],
    base: BaseAnalysis,
    *,
    exclude_center: tuple[float, float] | None = None,
    exclude_radius: float = 0.0,
) -> tuple[float, float]:
    """Pick the tightest red-line Rocket Balloon drop right next to a real outer defense near ``near_xy``!"""
    cands = [
        b for b in base.defenses
        if exclude_center is None or math.hypot(b.cx - exclude_center[0], b.cy - exclude_center[1]) > exclude_radius
    ]
    if not cands:
        return nearest_redline_tile(near_xy, base.deployable, redline_tiles=base.redline_tiles)
    # Choose outer defense closest to near_xy that is also close to the red-line (so 4s Haste reaches it!)
    best_pt = nearest_redline_tile(near_xy, base.deployable, redline_tiles=base.redline_tiles)
    best_cost = 999.0
    for b in sorted(cands, key=lambda d: math.hypot(d.cx - near_xy[0], d.cy - near_xy[1]))[:8]:
        rx, ry, n_blk = nearest_redline_tile_for_defense(
            b, cands, base.deployable, redline_tiles=base.redline_tiles
        )
        d_def = math.hypot(b.cx - rx, b.cy - ry)
        cost = d_def + 2.5 * n_blk + 0.18 * math.hypot(b.cx - near_xy[0], b.cy - near_xy[1])
        if cost < best_cost:
            best_cost = cost
            best_pt = (rx, ry)
    return best_pt


AIR_DEFENSE_ID = 1000012
MAX_LANDING_GAP = 9.0


def _safe_furnace_tiles(base):
    # Include hidden defenses. No dependence on a successful Fireball.
    zones = [(b.cx, b.cy, GROUND_RANGES.get(b.data_id, 11.0) + 1.0)
             for b in (*base.defenses, *base.hidden_hazards) if b.data_id not in (AIR_DEFENSE_ID, 1000028)]
    zones.extend((x, y, 14.5) for x, y in base.hero_flag_xys)
    zones.append((*base.th_xy, 14.0))
    return tuple((x + 0.5, y + 0.5) for y, row in enumerate(base.deployable)
                 for x, ok in enumerate(row) if ok
                 and all((x + 0.5 - cx)**2 + (y + 0.5 - cy)**2 > r*r for cx, cy, r in zones))


def _warden_support(base, entry, blast, push):
    # Predict the next surviving perimeter target. The two Minions are a single pull.
    candidates = [b for b in base.visible_buildings if b.data_id != WALL_ID
                  and math.dist(blast, (b.cx, b.cy)) > FIREBALL_RADIUS
                  and math.dist(entry, (b.cx, b.cy)) <= 16]
    if not candidates:
        return None, ()
    b = min(candidates, key=lambda b: _building_edge_dist(b, *entry) + .32 * math.dist(push, (b.cx, b.cy)))
    pt = nearest_redline_tile((b.cx,b.cy), base.deployable, redline_tiles=base.redline_tiles)
    dx, dy = b.cx-entry[0], b.cy-entry[1]
    if base.furnace_tiles is None:
        base.furnace_tiles = _safe_furnace_tiles(base)
    safe = [p for p in base.furnace_tiles if math.dist(p, entry) <= 14 and math.dist(p, pt) <= 9
            and (p[0]-entry[0])*dx + (p[1]-entry[1])*dy >= 0]
    safe.sort(key=lambda p: math.dist(p, pt) + .3*math.dist(p, entry))
    spots = []
    for p in safe:
        if not spots or math.dist(p, spots[0]) >= 2:
            spots.append(p)
            if len(spots) == 2:
                break
    return pt, spots


def _funnel_sides(base, center, blast, *, avoid_anchor_xy: tuple[float, float] | None = None, avoid_anchor_uid: int | None = None):
    # Find actual trash on opposite sides of the entry, outside the hero corridor.
    # NEVER destroy AQ's Giant Arrow anchor building before AQ drops!
    ux, uy = center[0]-25, center[1]-25
    n = max(1, math.hypot(ux,uy))
    defenses = {b.uid for b in base.defenses}
    sides = [[], []]
    for b in base.visible_buildings:
        xy = b.cx, b.cy
        lateral = ((b.cx-center[0])*uy - (b.cy-center[1])*ux)/n
        if (b.uid in defenses or b.data_id in (WALL_ID, TOWN_HALL_ID, CLAN_CASTLE_ID)
                or not 4 <= abs(lateral) <= 12 or math.dist(xy,center) > 14
                or math.dist(xy,blast) <= FIREBALL_RADIUS):
            continue
        if avoid_anchor_uid is not None and b.uid == avoid_anchor_uid:
            continue
        if avoid_anchor_xy is not None and math.dist(xy, avoid_anchor_xy) < 5.5:
            continue
        pt = nearest_redline_tile(xy, base.deployable, redline_tiles=base.redline_tiles)
        if avoid_anchor_xy is not None and math.dist(pt, avoid_anchor_xy) < 5.0:
            continue
        if math.dist(pt,xy) <= 5 and 3 <= math.dist(pt,center) <= 13:
            sides[int(lateral>0)].append((math.dist(pt,xy)+abs(abs(lateral)-7)*.4,pt))
    return [min(side)[1] for side in sides if side]


def push_balloon_targets(base, defenses, duke, queen, *, secondary=True):
    """Rank reachable air defenses and monoliths threatening this hero group."""
    ranked = []
    for b in defenses:
        primary = b.data_id in (AIR_DEFENSE_ID, MONOLITH_ID)
        if b.hp <= 0 or b.hidden or (not primary and (
                not secondary or b.data_id not in (1000009, 1000084, 1000027, 1000102, 1000097, 1000067, 1000089, 1000011, 1000086, 1000021, 1000108, 1000079, 1000015, 1000019))):
            continue
        dist = math.dist((b.cx,b.cy),duke)
        if b.data_id != AIR_DEFENSE_ID:
            dist = min(dist, math.dist((b.cx,b.cy),queen))
        if dist > (18 if primary else 22):
            continue
        x,y,blocked = nearest_redline_tile_for_defense(b, defenses, base.deployable, redline_tiles=base.redline_tiles)
        flight = math.dist((x,y), (b.cx,b.cy))
        if blocked == 0 and flight <= 10.5:
            if any(o.uid != b.uid and not o.hidden and o.hp > 0 and math.dist((x,y),(o.cx,o.cy)) <= flight+.1
                   for o in defenses):
                continue
            ranked.append(((0 if primary else 40) + (8 if b.data_id == 1000015 else 0) + dist + .7*flight - (2 if b.data_id == AIR_DEFENSE_ID else 0), b.uid, (x,y)))
    return [xy for _,_,xy in sorted(ranked)]


def _pick_flank_corridor_point(
    base: BaseAnalysis,
    p_center: tuple[float, float],
    gw_xy: tuple[float, float],
    ff_xy: tuple[float, float],
    *,
    flank_sign: int = 1,
    avoid_anchor_xy: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """Pick an adjacent unfunneled flank red-line point (~16..28t from push center) for post-push
    Yeti + Barcher #1 (+ optional delayed_flank BK), staying away from GW, FF, and AQ's anchor!"""
    cx, cy = p_center
    # Tangential unit vector around map center (25, 25)
    rx, ry = cx - 25.0, cy - 25.0
    rn = max(1.0, math.hypot(rx, ry))
    tx, ty = (-ry / rn) * (1 if flank_sign >= 0 else -1), (rx / rn) * (1 if flank_sign >= 0 else -1)
    target_guess = (
        max(1.0, min(49.0, cx + tx * 20.0)),
        max(1.0, min(49.0, cy + ty * 20.0)),
    )
    rl = base.redline_tiles or extract_redline_tiles(base.deployable)
    if not rl:
        return snap_to_deployable(target_guess[0], target_guess[1], base.deployable)

    def _score(pt: tuple[float, float]) -> float:
        d_push = math.hypot(pt[0] - cx, pt[1] - cy)
        d_guess = math.hypot(pt[0] - target_guess[0], pt[1] - target_guess[1])
        d_gw = math.hypot(pt[0] - gw_xy[0], pt[1] - gw_xy[1])
        d_ff = math.hypot(pt[0] - ff_xy[0], pt[1] - ff_xy[1])
        pen = 0.0
        if d_push < 12.0 or d_push > 32.0:
            pen += 25.0
        if d_gw < 16.0:
            pen += 20.0
        if d_ff < 14.0:
            pen += 18.0
        if avoid_anchor_xy is not None and math.hypot(pt[0] - avoid_anchor_xy[0], pt[1] - avoid_anchor_xy[1]) < 8.0:
            pen += 30.0
        return d_guess + pen

    return min(rl, key=_score)


def compile_macro_plan(plan: MacroPlan, base_doc: Mapping[str, Any], *, base_analysis: BaseAnalysis | None = None) -> dict[str, Any]:
    """Compile a base-invariant ``MacroPlan`` into a complete schema-valid Fireball SM replay doc."""
    base = base_analysis or analyze_base(base_doc["level"])
    if plan.support_policy not in ("legacy", "lane_v2", "gm_v3"):
        raise ValueError("Unknown support policy")
    gm_v3 = plan.support_policy == "gm_v3"
    lane_v2 = plan.support_policy in ("lane_v2", "gm_v3")
    grid = base.deployable
    rl_tiles = base.redline_tiles
    atk = base_doc.get("attacker") or {}

    u_cap = {int(r["id"]): int(r["cnt"]) for r in (atk.get("units") or [])}
    s_cap = {int(r["id"]): int(r["cnt"]) for r in (atk.get("spells") or [])}
    for r in atk.get("alliance_units") or []:
        rid = int(r["id"])
        if 26000000 <= rid < 27000000:
            s_cap[rid] = s_cap.get(rid, 0) + int(r.get("cnt", 0))
    siege_cap = {int(r["id"]): int(r["cnt"]) for r in (atk.get("sieges") or [])}

    u_used: dict[int, int] = {}
    s_used: dict[int, int] = {}
    cmds: list[dict[str, Any]] = [
        copy.deepcopy(e) for e in (base_doc.get("cmd") or []) if int(e.get("ct", 0)) in (7130, 8040)
    ]
    cmd_role_by_id: dict[int, str] = {}

    def _t(sec: float) -> int:
        return max(32, min(11100, int(round(sec * 62.5))))

    def add_unit(sec: float, did: int, tx: float, ty: float, *, role: str = "", tick_delta: int = 0) -> bool:
        if u_used.get(did, 0) >= u_cap.get(did, 0):
            return False
        sx, sy = snap_to_deployable(tx, ty, grid)
        u_used[did] = u_used.get(did, 0) + 1
        t_val = max(32, min(11100, _t(sec) + int(tick_delta)))
        entry = {"ct": 7962, "c": {"base": {"t": t_val}, "d": did, "x": int(round(sx * SUBTILE_SCALE)), "y": int(round(sy * SUBTILE_SCALE))}}
        cmds.append(entry)
        if role:
            cmd_role_by_id[id(entry)] = role
        return True

    def add_siege(sec: float, did: int, tx: float, ty: float, *, role: str = "ff_deploy") -> bool:
        if siege_cap.get(did, 0) <= 0:
            return False
        sx, sy = snap_to_deployable(tx, ty, grid)
        siege_cap[did] = 0
        entry = {"ct": 7962, "c": {"base": {"t": _t(sec)}, "d": did, "x": int(round(sx * SUBTILE_SCALE)), "y": int(round(sy * SUBTILE_SCALE))}}
        cmds.append(entry)
        if role:
            cmd_role_by_id[id(entry)] = role
        return True

    def add_hero(sec: float, hid: int, tx: float, ty: float, *, role: str = "") -> None:
        sx, sy = snap_to_deployable(tx, ty, grid)
        entry = {"ct": 7731, "c": {"base": {"t": _t(sec)}, "d": hid, "x": int(round(sx * SUBTILE_SCALE)), "y": int(round(sy * SUBTILE_SCALE))}}
        cmds.append(entry)
        if role:
            cmd_role_by_id[id(entry)] = role

    def add_ability(sec: float, hid: int, *, role: str = "") -> None:
        entry = {"ct": 7060, "c": {"base": {"t": _t(sec)}, "d": hid}}
        cmds.append(entry)
        if role:
            cmd_role_by_id[id(entry)] = role

    def add_spell(sec: float, sid: int, tx: float, ty: float, *, role: str = "") -> bool:
        if s_used.get(sid, 0) >= s_cap.get(sid, 0):
            return False
        tx, ty = clamp_tile_xy(tx, ty)
        s_used[sid] = s_used.get(sid, 0) + 1
        entry = {"ct": 7495, "c": {"base": {"t": _t(sec)}, "d": sid, "x": int(round(tx * SUBTILE_SCALE)), "y": int(round(ty * SUBTILE_SCALE))}}
        cmds.append(entry)
        if role:
            cmd_role_by_id[id(entry)] = role
        return True

    def add_recall_redeploy(sec: float, tx: float, ty: float) -> None:
        sx, sy = snap_to_deployable(tx, ty, grid)
        entry = {"ct": 7760, "c": {"base": {"t": _t(sec)}, "a": False, "i": 0, "x": int(round(sx * SUBTILE_SCALE)), "y": int(round(sy * SUBTILE_SCALE))}}
        cmds.append(entry)
        cmd_role_by_id[id(entry)] = "recall_redeploy"

    # =========================================================================
    # PHASE 1: WARDEN WALK + FIREBALL OPENING (tighter Invis timing so Invis NEVER expires before FB!)
    # =========================================================================
    gx, gy = snap_to_deployable(plan.gw_entry_xy[0], plan.gw_entry_xy[1], grid)
    t_open = 1.0
    add_unit(t_open, ARCHER_ID, gx, gy, role="gw_probe")

    instant_fb = plan.gw_walk_s <= 3.0
    t_gw_walk_start = t_open + 1.5
    # Exact walk-time parity: gw_walk_s is TRUE walk duration from GW deploy to Fireball (no hidden +3.0s offset!)
    t_fb = (t_open + 6.5) if instant_fb else (t_gw_walk_start + max(3.5, plan.gw_walk_s))

    target_b = min(base.defenses, key=lambda b: math.hypot(b.cx - plan.fb_target_xy[0], b.cy - plan.fb_target_xy[1]))
    d_gw_t = math.hypot(target_b.cx - gx, target_b.cy - gy)
    if instant_fb:
        est_gw_xy = (gx, gy)
        defs_est = list(base.defenses)
    else:
        walk_frac = min(0.35, 5.5 / max(1.0, d_gw_t))
        est_gw_xy = (gx + (target_b.cx - gx) * walk_frac, gy + (target_b.cy - gy) * walk_frac)
        defs_est = [b for b in base.defenses if b.uid == target_b.uid or b.dist_to_point(gx, gy) > 9.0]

    max_invis_req = max(1, min(3, plan.fb_invis_budget))
    invis_sol = solve_invisibility_for_target(
        est_gw_xy, target_b, defs_est, max_spells=max_invis_req, min_desired_margin=0.45, dist_margin=0.40
    )
    invis_pts = list(invis_sol.centers) if (invis_sol.feasible and invis_sol.centers) else []
    if max_invis_req == 3 and len(invis_pts) < 3:
        # For explicit 3-Invis ultra-deep plans, solve against full unstripped defenses if defs_est
        # dropped blockers (or was statically infeasible), so closed-loop receives full 3-slot budget
        # (unused slots are still cancelled automatically by decide_max_margin_invis at live t_fb!).
        sol_full = solve_invisibility_for_target(
            est_gw_xy, target_b, list(base.defenses), max_spells=3, min_desired_margin=0.45, dist_margin=0.40
        )
        if sol_full.feasible and len(sol_full.centers) > len(invis_pts):
            invis_pts = list(sol_full.centers)
        elif not invis_pts:
            sol_entry = solve_invisibility_for_target(
                (gx, gy), target_b, list(base.defenses), max_spells=3, min_desired_margin=0.45, dist_margin=0.40
            )
            if sol_entry.feasible and sol_entry.centers:
                invis_pts = list(sol_entry.centers)

    if instant_fb:
        # Evaluate landing-zone lethality to decide pre-Ice Golem tanking & pre-Invis cloak on GW!
        danger_pen, lethal_actors = _gw_landing_danger(
            (gx, gy), target_b, base.defenses, base.hero_flag_xys, base.th_xy
        )
        guard_mode = str(plan.gw_landing_guard or "auto").lower()
        can_spare_invis = (len(invis_pts) < s_cap.get(INVIS_SPELL_ID, 0)) and (
            math.hypot(gx - target_b.cx, gy - target_b.cy) > INVIS_RADIUS + 0.6
        )
        if guard_mode == "auto":
            use_pre_ig = (danger_pen >= 3.2) or (lethal_actors >= 1)
            use_pre_invis = can_spare_invis and ((danger_pen >= 6.0) or (lethal_actors >= 1))
        elif guard_mode == "ice_golem":
            use_pre_ig = True
            use_pre_invis = False
        elif guard_mode == "invis":
            use_pre_ig = False
            use_pre_invis = can_spare_invis
        elif guard_mode == "both":
            use_pre_ig = True
            use_pre_invis = can_spare_invis
        else:
            use_pre_ig = False
            use_pre_invis = False

        # Invis lands in 0.8s & lasts 4.6s -> drop 1-2 blocker Invis at t_fb - 1.9 / -1.45s;
        # for 3-Invis ultra-deep Fireball, start at t_fb - 2.35s (-2.35, -1.90, -1.45) so ALL 3 overlap cleanly at t_fb!
        t_inv0_inst = (t_fb - 2.35) if len(invis_pts) >= 3 else (t_fb - 1.9)
        for k, (ix, iy) in enumerate(invis_pts):
            add_spell(t_inv0_inst + k * 0.45, INVIS_SPELL_ID, ix, iy)
        # Pre-drop 1x Ice Golem right in front of GW's landing spot to soak burst & freeze defenses/heroes!
        if use_pre_ig:
            ig_step = 1.2 / max(1.0, d_gw_t)
            ig_x = gx + (target_b.cx - gx) * ig_step
            ig_y = gy + (target_b.cy - gy) * ig_step
            add_unit(t_fb - 1.25, ICE_GOLEM_ID, ig_x, ig_y)
        for k in range(plan.fb_eq_count):
            add_spell(t_fb - 1.0 + k * 0.14, EQ_SPELL_ID, plan.fb_eq_xy[0], plan.fb_eq_xy[1])
        # Pre-drop 1x Protective Invis right on GW's landing tile (lands at t_fb -> 4.6s cloak while Healers lock on!)
        if use_pre_invis:
            add_spell(t_fb - 0.80, INVIS_SPELL_ID, gx, gy)
        add_hero(t_fb - 0.18, GRAND_WARDEN_ID, gx, gy)
        add_ability(t_fb, GRAND_WARDEN_ID)
        # User rule: instant drop-and-Fireball MUST keep GW safe immediately!
        # Deploy all 5 Healers right behind GW (+0.35s, NOT +3.5s!) slightly toward the outer map edge.
        hx_out = gx + (-0.6 if gx < 25.0 else 0.6)
        hy_out = gy + (-0.6 if gy < 25.0 else 0.6)
        for h in range(5):
            add_unit(t_fb + 0.35 + h * 0.12, HEALER_UNIT_ID, hx_out, hy_out, tick_delta=plan.healer_offset_ticks)
    else:
        t_gw = t_open + 1.5
        add_hero(t_gw, GRAND_WARDEN_ID, gx, gy)
        for h in range(5):
            add_unit(t_gw + 1.0 + h * 0.14, HEALER_UNIT_ID, gx, gy, tick_delta=plan.healer_offset_ticks)
        if not lane_v2:
            add_unit(t_gw + 8, FURNACE_ID, gx+(2 if gx<25 else -2), gy+(2 if gy<25 else -2))
        if plan.gw_wb_probe:
            # User grandmaster technique: 1 Wall Breaker along GW's path BEFORE Fireball
            # strictly to pop Hidden Teslas so a surprise Tesla never steals Fireball!
            t_wb_p = min(t_fb - 4.0, t_gw + 6.5)
            add_unit(max(t_gw + 2.0, t_wb_p), WALL_BREAKER_ID, gx, gy, role="gw_tesla_probe_wb")
        add_unit(t_gw + 12.0, ARCHER_ID, gx, gy)
        # Drop 1-2 Invis at t_fb - 1.85s / -1.40s; 3-Invis ultra-deep starts at t_fb - 2.30s (-2.30, -1.85, -1.40)
        t_inv0_walk = (t_fb - 2.30) if len(invis_pts) >= 3 else (t_fb - 1.85)
        for k, (ix, iy) in enumerate(invis_pts):
            add_spell(t_inv0_walk + k * 0.45, INVIS_SPELL_ID, ix, iy)
        for k in range(plan.fb_eq_count):
            add_spell(t_fb - 0.40 + k * 0.14, EQ_SPELL_ID, plan.fb_eq_xy[0], plan.fb_eq_xy[1])
        add_ability(t_fb, GRAND_WARDEN_ID)

    # =========================================================================
    # PHASE 2: FLAME FLINGER SAFE-CORNER SIEGE + TRUE-THREAT RED-LINE ROCKET BALLOON SNIPE
    # =========================================================================
    t_ff = max(2.0 if gm_v3 else 10.0, plan.ff_delay_s)
    # HARD GW-FF SPATIAL SEPARATION: NEVER drop Flame Flinger in the same corner as Grand Warden!
    ff_xy = snap_to_deployable(plan.ff_xy[0], plan.ff_xy[1], grid)
    ff_snipe_xy = plan.ff_snipe_xy
    rl_snipe_count = plan.rl_snipe_count
    if math.hypot(ff_xy[0] - gx, ff_xy[1] - gy) < 22.0:
        alt_ffs = rank_flame_flinger_corners(base, (gx, gy), plan.fb_target_xy)
        if alt_ffs:
            ff_xy = alt_ffs[0].ff_xy
            ff_snipe_xy = alt_ffs[0].snipe_xy
            rl_snipe_count = alt_ffs[0].recommended_rl_count
    # ONLY deploy FF escort Rocket Balloons when rl_snipe_count > 0 (i.e. a TRUE FF threat exists!),
    # and deploy on the tight red-line point `ff_snipe_xy` right beside that X-Bow / Mortar / Multi-Archer!
    t_ff_rl = max(0.5, t_ff - 4.5)
    if not lane_v2:
        for k in range(rl_snipe_count):
            add_unit(t_ff_rl + k*.15, ROCKET_BALLOON_ID, *ff_snipe_xy, role="ff_snipe_rloon")
    elif rl_snipe_count and base.defenses:
        # Recheck archived plans and mutated drops against the actual first target.
        # Allow ANY ground-hitting defense in GROUND_RANGES (including Multi-Archer Tower, Ricochet, Wizard, Mortar, X-Bow!)
        xy = snap_to_deployable(*ff_snipe_xy, grid)
        visible = [b for b in base.defenses if not b.hidden and b.hp > 0]
        target = min(visible, key=lambda b: math.dist(xy, (b.cx,b.cy)), default=None)
        if target and target.data_id in GROUND_RANGES:
            txy = target.cx, target.cy
            if math.dist(txy, ff_xy) <= GROUND_RANGES[target.data_id] + 4.5 and math.dist(xy,txy) <= 10.5:
                for k in range(min(3, rl_snipe_count)):
                    add_unit(t_ff_rl + k*.15, ROCKET_BALLOON_ID, *xy, role="ff_snipe_rloon")
    # Pre-FF Hidden Tesla / Skeleton Trap probe: drop 1 Archer 1.5s BEFORE Flame Flinger on the
    # tight red-line right in front of ff_xy so corner Hidden Teslas pop BEFORE FF walks into them!
    ff_probe_xy = nearest_redline_tile(ff_xy, grid, redline_tiles=rl_tiles) if gm_v3 else ff_xy
    if gm_v3:
        add_unit(max(1.2, t_ff - 1.5), ARCHER_ID, ff_probe_xy[0], ff_probe_xy[1], role="ff_trap_probe")
    add_siege(t_ff, FLAME_FLINGER_ID, ff_xy[0], ff_xy[1], role="ff_deploy")
    if not gm_v3:
        add_unit(t_ff + 3.5, ARCHER_ID, ff_xy[0], ff_xy[1], role="ff_trap_probe")
    if gm_v3:
        # User grandmaster rule: once Flame Flinger clears defenses on its side, outer trash
        # buildings lose defense coverage -> snipe them with Minion & Archers to actually compress the funnel!
        add_unit(t_ff + 24.0, MINION_ID, ff_xy[0], ff_xy[1], role="ff_trash_snipe")
        for k_ar in range(3):
            add_unit(t_ff + 28.0 + k_ar * 7.0, ARCHER_ID, ff_xy[0], ff_xy[1], role="ff_trash_snipe")
    else:
        add_unit(t_ff + 8.0, MINION_ID, ff_xy[0], ff_xy[1], role="ff_trap_probe")

    # =========================================================================
    # PHASE 3: WARDEN WALK + FLAME FLINGER CARVING SUPPORT (tight red-line Rocket Loons!)
    # =========================================================================
    t_push = max(t_fb + (16.0 if gm_v3 else 24.0), plan.push_start_s)
    edge = plan.push_edge
    p_mid = plan.push_center_pos
    half_w = plan.push_spread * 0.5
    p_left = _edge_point(edge, p_mid - half_w, grid, redline_tiles=rl_tiles)
    p_push = _edge_point(edge, p_mid, grid, redline_tiles=rl_tiles)
    p_right = _edge_point(edge, p_mid + half_w, grid, redline_tiles=rl_tiles)
    # Preserve exact aimed Giant Arrow (p_aq) and exact MapCenter Rocket Backpack (p_dd) coordinates!
    p_aq = snap_to_deployable(plan.aq_xy[0], plan.aq_xy[1], grid) if plan.aq_xy is not None else p_push
    # Identify AQ's planned Giant Arrow anchor building so pre-push funneling NEVER destroys it!
    aq_anchor_b = (
        min(base.visible_buildings, key=lambda b: _building_edge_dist(b, p_aq[0], p_aq[1]))
        if base.visible_buildings
        else None
    )
    aq_anchor_xy = (aq_anchor_b.cx, aq_anchor_b.cy) if aq_anchor_b is not None else None
    aq_anchor_uid = aq_anchor_b.uid if aq_anchor_b is not None else None
    p_center = p_push
    if plan.dd_xy is not None:
        p_dd = snap_to_deployable(plan.dd_xy[0], plan.dd_xy[1], grid)
    else:
        # Synchronized 3-hero co-advance: NEVER drop DD on opposite edge from AQ/BK!
        p_dd = _edge_point(edge, p_mid + plan.dd_flank_sign * (half_w + 3.0), grid, redline_tiles=rl_tiles)
    flank_pair_xy: tuple[float, float] | None = None
    opp_flank_xy: tuple[float, float] | None = None
    if not lane_v2:
        # Compatibility for archived winners. Preserve the old number and order of
        # commands so a fixed noise seed can reproduce the original deployment.
        p_opp = _edge_point(edge, p_mid-plan.dd_flank_sign*(half_w+6), grid, redline_tiles=rl_tiles)
        pt = nearest_redline_tile((gx+.25*(p_center[0]-gx), gy+.25*(p_center[1]-gy)), grid, redline_tiles=rl_tiles)
        rl = _pick_redline_rloon_drop(pt, base, exclude_center=plan.fb_target_xy, exclude_radius=FIREBALL_RADIUS)
        t_sup = t_fb + 12
        for k in range(2):
            add_unit(t_sup+k*.2, SUPER_MINION_ID, *pt, role="gw_flank_sm")
        add_unit(t_sup+6, FURNACE_ID, *pt, role="gw_flank_furnace")
        for k in range(2):
            add_unit(t_sup+12+k*.2, ROCKET_BALLOON_ID, *rl, role="gw_flank_rloon")
        add_unit(t_sup+18, BARCHER_SQUAD_ID, *pt, role="gw_flank_barcher")
        t_fun = max(t_sup+20,t_push-10)
        add_unit(t_fun, FURNACE_ID, *p_opp, role="push_funnel_furnace")
        add_unit(t_fun+2.5, YETI_ID, *p_opp, role="push_funnel_yeti")
        add_unit(t_fun+3.5, BARCHER_SQUAD_ID, *p_opp, role="push_funnel_barcher")
    elif gm_v3:
        # P4.10.5 Grandmaster human-mined choreography (verified across 11/11 human 3* replays):
        #   - ZERO Barcher Squad near healthy walking GW (prevents GW path disruption!)
        #   - ZERO Yeti/Barcher BEFORE AQ deploys (prevents destroying AQ's Giant Arrow anchor!)
        #   - Furnace #1 supports GW walk; Furnace #2 follows GW's Recall redeploy safe corner!
        #   - Yeti + Barcher #1 deploy POST-PUSH (+11.5s/+13.0s) as a flank tank+clear pair!
        #   - BK deploys DELAYED (+16..34s) either behind dd_land or behind the Yeti+Barcher flank!
        if math.dist(p_aq, predict_dd_landing_xy(p_dd)) > MAX_LANDING_GAP:
            far = predict_dd_landing_xy(p_aq)
            p_dd = snap_to_deployable(*far, grid)
        land = predict_dd_landing_xy(p_dd)
        p_push = p_center = snap_to_deployable((land[0]+p_aq[0])/2, (land[1]+p_aq[1])/2, grid)
        p_left, p_right = p_aq, land
        p_opp = p_center
        flank, ovens = _warden_support(base, (gx,gy), plan.fb_target_xy, p_center)
        t_sup = t_fb + 14.0
        if flank is not None and u_cap.get(SUPER_MINION_ID, 0) >= 2:
            for k in range(2):
                add_unit(t_sup + 0.2 * k, SUPER_MINION_ID, *flank, role="gw_flank_sm")
        # Only 1 Furnace during GW walk; 2nd Furnace reserved for GW's Recall redeploy safe corner!
        if ovens:
            add_unit(t_fb + 6.0, FURNACE_ID, *ovens[0], role="gw_flank_furnace")
        flank_pair_xy = _pick_flank_corridor_point(
            base, p_center, (gx, gy), ff_xy, flank_sign=plan.flank_sign, avoid_anchor_xy=aq_anchor_xy
        )
        opp_flank_xy = _pick_flank_corridor_point(
            base, p_center, (gx, gy), ff_xy, flank_sign=-plan.flank_sign, avoid_anchor_xy=aq_anchor_xy
        )
    else:
        # Keep the Queen's aimed shot. For wide legacy/fallback plans move the
        # Duke's launch to the opposite edge, so the dash finishes beside her.
        if math.dist(p_aq, predict_dd_landing_xy(p_dd)) > MAX_LANDING_GAP:
            far = predict_dd_landing_xy(p_aq)
            p_dd = snap_to_deployable(*far, grid)
        land = predict_dd_landing_xy(p_dd)
        p_push = p_center = snap_to_deployable((land[0]+p_aq[0])/2, (land[1]+p_aq[1])/2, grid)
        p_left, p_right = p_aq, land
        p_opp = p_center
        flank, ovens = _warden_support(base, (gx,gy), plan.fb_target_xy, p_center)
        t_sup = t_fb + 12
        if flank is not None and u_cap.get(SUPER_MINION_ID,0) >= 2:
            for k in range(2):
                add_unit(t_sup + .2*k, SUPER_MINION_ID, *flank, role="gw_flank_sm")
        for k, pt in enumerate(ovens):
            add_unit(t_fb + 4 + 6*k, FURNACE_ID, *pt, role="gw_flank_furnace")

        sides = _funnel_sides(base, p_center, plan.fb_target_xy, avoid_anchor_xy=aq_anchor_xy, avoid_anchor_uid=aq_anchor_uid)
        if not sides:
            # Move the funnel out along the same edge if the first ring has no trash.
            sides = (
                _funnel_sides(base, p_aq, plan.fb_target_xy, avoid_anchor_xy=aq_anchor_xy, avoid_anchor_uid=aq_anchor_uid)
                or _funnel_sides(base, land, plan.fb_target_xy, avoid_anchor_xy=aq_anchor_xy, avoid_anchor_uid=aq_anchor_uid)
            )
        if sides:
            add_unit(t_push-12, YETI_ID, *sides[0], role="push_funnel_yeti")
            add_unit(t_push-10, BARCHER_SQUAD_ID, *sides[-1], role="push_funnel_barcher")
        if flank is not None and (u_cap.get(SUPER_MINION_ID,0) < 2 or not sides):
            add_unit(t_sup+1, BARCHER_SQUAD_ID, *flank, role="gw_flank_barcher")
        elif len(sides) > 1:
            add_unit(t_push-8, BARCHER_SQUAD_ID, *sides[0], role="push_funnel_barcher")
        elif flank and sides:
            add_unit(t_sup+6, BARCHER_SQUAD_ID, *flank, role="gw_flank_barcher")

    # Push and hero combination:
    # User rule: in gm_v3 ALWAYS fire 3x Core EQ FIRST -> Dragon Duke Rocket Backpack -> Archer Queen instant Giant Arrow!
    eff_eq_order = "before_dd" if gm_v3 else plan.eq_order
    rem_eq = s_cap.get(EQ_SPELL_ID, 0) - s_used.get(EQ_SPELL_ID, 0)
    if eff_eq_order == "before_dd":
        for k in range(rem_eq):
            add_spell(t_push - 1.45 + k * 0.14, EQ_SPELL_ID, plan.core_eq_xy[0], plan.core_eq_xy[1], role="push_core_eq")
    add_hero(t_push, DRAGON_DUKE_ID, p_dd[0], p_dd[1], role="push_dd")
    add_ability(t_push + 0.22, DRAGON_DUKE_ID, role="push_dd_ability")
    if eff_eq_order != "before_dd":
        for k in range(rem_eq):
            add_spell(t_push + 0.8 + k * 0.14, EQ_SPELL_ID, plan.core_eq_xy[0], plan.core_eq_xy[1], role="push_core_eq")

    # Archer Queen deploys on her exact red-line Giant Arrow tile & pops Giant Arrow IMMEDIATELY (+0.18s / ~11t)
    # so neither destroyed anchors nor newly popped Hidden Teslas can hijack AQ's aim!
    t_aq_dep = t_push + (1.9 if gm_v3 else 2.4)
    aq_ab_dt = max(0.17, min(0.20, plan.aq_ability_delay_s)) if gm_v3 else max(0.40, plan.aq_ability_delay_s)
    add_hero(t_aq_dep, ARCHER_QUEEN_ID, p_aq[0], p_aq[1], role="push_aq")
    add_ability(t_aq_dep + aq_ab_dt, ARCHER_QUEEN_ID, role="push_aq_ability")

    # Ice Golems + Druids drop right as DD lands beside AQ!
    add_unit(t_push + 3.8, ICE_GOLEM_ID, p_left[0], p_left[1])
    add_unit(t_push + 4.0, ICE_GOLEM_ID, p_right[0], p_right[1])
    if lane_v2:
        add_unit(t_push + 3.1, DRUID_ID, *p_aq)
        add_unit(t_push + 6.2, DRUID_ID, *land)
    else:
        add_unit(t_push + 4.4, DRUID_ID, *p_left)
        add_unit(t_push + 4.6, DRUID_ID, *p_right)
    if not gm_v3:
        add_unit(t_push + 4.8, SUPER_MINION_ID, p_push[0], p_push[1])
    else:
        # Human pattern (9/11 3* replays): Yeti + Barcher #1 deploy POST-PUSH (+11.5s/+13.0s)
        # on the adjacent unfunneled flank as a tank+clear pair, NEVER before AQ!
        # Barcher #2 (`late_cleanup_barcher`) stays on the hero-tanked push/flank side (and redirects
        # dynamically in closed-loop to live BK/AQ/DD/GW) — NEVER feeding solo on the far edge!
        fp = flank_pair_xy or p_push
        add_unit(t_push + 11.5, YETI_ID, *fp, role="post_flank_yeti")
        add_unit(t_push + 13.0, BARCHER_SQUAD_ID, *fp, role="post_flank_barcher")
        add_unit(min(150.0, t_push + 30.0), BARCHER_SQUAD_ID, *p_push, role="late_cleanup_barcher")

    # Barbarian King + remaining Wall Breakers + Headhunters
    if gm_v3 and plan.bk_mode == "delayed_flank":
        t_bk = min(132.0, t_push + max(20.0, plan.bk_delay_s))
        p_bk = flank_pair_xy or p_push
    elif gm_v3 and plan.bk_mode == "delayed_follow":
        t_bk = min(126.0, t_push + max(14.0, plan.bk_delay_s))
        p_bk = land if lane_v2 else p_push
    else:
        t_bk = t_push + (max(5.4, plan.bk_delay_s) if gm_v3 else 5.4)
        p_bk = p_push

    rem_wb = u_cap.get(WALL_BREAKER_ID, 0) - u_used.get(WALL_BREAKER_ID, 0)
    wb_pre = min(3, rem_wb)
    for k in range(wb_pre):
        add_unit(t_bk - 1.2 + k * 0.22, WALL_BREAKER_ID, p_bk[0], p_bk[1], role="bk_wb")
    add_hero(t_bk, BARBARIAN_KING_ID, p_bk[0], p_bk[1], role="push_bk")
    for ax_dt in plan.bk_axe_cadence_s:
        add_ability(t_bk + ax_dt, BARBARIAN_KING_ID)
    if u_cap.get(WALL_BREAKER_ID, 0) - u_used.get(WALL_BREAKER_ID, 0) > 0:
        add_unit(t_bk + 3.0, WALL_BREAKER_ID, p_bk[0], p_bk[1], role="bk_wb")
    if gm_v3:
        # Reserve 2nd Headhunter after Recall so post-Recall GW protection ALWAYS has a Headhunter
        # available if a defending Hero locks onto recalled GW (while 1st HH supports AQ+DD+BK push)!
        add_unit(t_push + 8.5, HEADHUNTER_ID, p_push[0], p_push[1], role="push_hh")
        t_hh2 = min(148.0, max(t_push + 22.0, plan.recall_plan_s + 12.0))
        add_unit(t_hh2, HEADHUNTER_ID, p_bk[0], p_bk[1], role="reserve_hh")
    else:
        for k in range(2):
            add_unit(t_bk + 5.0 + k * 0.25, HEADHUNTER_ID, p_bk[0], p_bk[1], role="push_hh")

    # =========================================================================
    # PHASE 5: SAFE-CORNER RECALL PIVOT (+ Furnace #2 & SM #3 in gm_v3!)
    # =========================================================================
    t_rec = max(t_fb + (20.0 if gm_v3 else 24.0), min(145.0, plan.recall_plan_s))
    if plan.recall_redeploy_xy is not None:
        redeploy_xy = snap_to_deployable(plan.recall_redeploy_xy[0], plan.recall_redeploy_xy[1], grid)
    else:
        redeploy_xy = pick_safe_recall_corner(base, (gx, gy), ff_xy, p_center, p_dd, plan.fb_target_xy)
    if add_spell(t_rec, RECALL_SPELL_ID, est_gw_xy[0], est_gw_xy[1], role="recall_cast"):
        add_recall_redeploy(t_rec + 1.65, redeploy_xy[0], redeploy_xy[1])
        if gm_v3:
            # Human pattern (5/8 3* replays): drop Furnace #2 & 3rd Super Minion right beside
            # GW's Recall redeploy safe corner to power a third independent cleanup lane!
            add_unit(min(152.0, t_rec + 3.2), FURNACE_ID, redeploy_xy[0], redeploy_xy[1], role="recall_furnace")
            add_unit(min(155.0, t_rec + 6.0), SUPER_MINION_ID, redeploy_xy[0], redeploy_xy[1], role="recall_sm")
    elif gm_v3:
        add_unit(min(150.0, t_push + 28.0), SUPER_MINION_ID, p_push[0], p_push[1], role="cleanup_sm")

    # =========================================================================
    # PHASE 6: BACK-END RED-LINE ROCKET BALLOONS & CLEANUP ARCHERS
    # =========================================================================
    t_clean = min(156.0, t_push + 24.0)
    if not lane_v2:
        cleanup = [_pick_redline_rloon_drop(xy,base,exclude_center=plan.fb_target_xy,
                                            exclude_radius=FIREBALL_RADIUS) for xy in (p_left,p_right)]
        for k in range(u_cap.get(ROCKET_BALLOON_ID,0)-u_used.get(ROCKET_BALLOON_ID,0)):
            add_unit(t_clean+k*.35, ROCKET_BALLOON_ID, *cleanup[k%2], role="cleanup_rloon")
    else:
        targets = push_balloon_targets(base, base.defenses, land, p_aq)
        rem_rl = u_cap.get(ROCKET_BALLOON_ID, 0) - u_used.get(ROCKET_BALLOON_ID, 0)
        for i, pt in enumerate(targets):
            if rem_rl < 2:
                break
            first = min((b for b in base.defenses if b.hp>0 and not b.hidden),
                        key=lambda b: math.dist(pt,(b.cx,b.cy)))
            count = 2 if first.data_id == AIR_DEFENSE_ID else min(3, rem_rl)
            for k in range(count):
                add_unit(t_push + 5.8 + i*2.0 + k*.18, ROCKET_BALLOON_ID, *pt, role="push_rloon")
            rem_rl -= count
    rem_arch = u_cap.get(ARCHER_ID, 0) - u_used.get(ARCHER_ID, 0)
    for k in range(rem_arch):
        pt_a = p_dd if (k % 2 == 0) else p_opp
        add_unit(t_clean + 2.0 + k * 0.4, ARCHER_ID, pt_a[0], pt_a[1], role="cleanup_archer")

    def _sort_key(e: dict[str, Any]) -> int:
        b = e.get("c", {}).get("base")
        return int(b["t"]) if isinstance(b, dict) and "t" in b else -1

    cmds.sort(key=_sort_key)
    out = copy.deepcopy(dict(base_doc))
    out["cmd"] = cmds
    # Non-engine phase metadata for closed-loop left/right-brain coupling (stripped before libg.so).
    dyn_cmds = [
        e for e in cmds
        if int(e.get("ct", 0)) not in (7130, 8040, 7871)
        and isinstance(e.get("c", {}).get("base"), Mapping) and "t" in e["c"]["base"]
    ]
    dyn_roles = {
        idx: cmd_role_by_id[id(e)]
        for idx, e in enumerate(dyn_cmds)
        if id(e) in cmd_role_by_id
    }
    out["_phase_meta"] = {
        "roles": dyn_roles,
        "gw_entry_xy": [round(gx, 2), round(gy, 2)],
        "ff_xy": [round(ff_xy[0], 2), round(ff_xy[1], 2)],
        "push_center_xy": [round(p_center[0], 2), round(p_center[1], 2)],
        "aq_anchor_uid": aq_anchor_uid,
        "aq_anchor_xy": [round(aq_anchor_xy[0], 2), round(aq_anchor_xy[1], 2)] if aq_anchor_xy is not None else None,
        "t_fb_tick": _t(t_fb),
        "t_push_tick": _t(t_push),
        "t_aq_tick": _t(t_push + 2.4),
    }
    # Allow the simulation to re-evaluate these reserves. Never infer from human replays.
    if lane_v2:
        out["_lane_support"] = dict(
            push=_t(t_push),
            center=p_center,
            blast=plan.fb_target_xy,
            blast_budget=max_invis_req,
            aq_anchor_xy=aq_anchor_xy,
            t_aq_tick=_t(t_aq_dep),
            reserve_recall_oven=gm_v3,
        )
    dep_ticks = [
        int(c["c"]["base"]["t"])
        for c in cmds
        if int(c.get("ct", 0)) in (7962, 7731, 7495) and isinstance((c.get("c") or {}).get("base"), Mapping)
    ]
    first_dep_t = min(dep_ticks) if dep_ticks else 62
    out["end_tick"] = min(16000, first_dep_t + 11250 + 64)
    return out
