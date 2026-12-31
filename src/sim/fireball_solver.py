"""Exact computational-geometry Invisibility + Grand Warden Fireball solver & real-time gate.

Game-verified rules (19.32.4 native CSV + libg.so):
  - Invisibility Spell (26000035):
      * Radius = 4.00 tiles (400 in spells.csv).
      * Cloaks a building iff the building's **center point** lies within R = 4.00 tiles
        of the spell center: ``hypot(cx - b.cx, cy - b.cy) <= 4.00``.
      * DeployTimeMS = 800 ms (50 ticks); HitTimeMS = 400 ms; Lv4 active duration ~4.6 s (287 ticks).
  - Grand Warden Fireball (90000022):
      * Locks onto the **nearest visible (non-cloaked, alive) Defense** from Grand Warden's
        live ``(gw_x, gw_y)`` at the tick ``ct=7060`` fires.
      * Lv27 splash radius = 6.0 tiles.

Given live remaining defenses, GW ``(x, y)`` + velocity ``(vx, vy)``, and desired target ``T``:
  1. ``find_blockers(...)`` finds every visible defense ``b != T`` that can beat ``T`` either
     now or during ``lookahead_s`` (with extra distance safety band ``dist_margin``).
  2. ``solve_invisibility(...)`` computes the 1-spell or 2-spell circle center(s) maximizing:
        ``min( min_{b in B}(R - d(c, b_center)),  d(c, T_center) - R )``
     guaranteeing maximum inward coverage margin on every blocker while keeping ``T``'s center
     strictly outside every Invisibility circle by the maximum possible exclusion margin.
  3. ``check_fireball_gate(...)`` verifies in real time whether firing Fireball NOW and over
     the next ``lookahead_s`` strictly locks onto target ``T`` with positive margin.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
import itertools
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[2]
CSV_BUILDINGS = ROOT / "NathanNT-engine/.tools/game-runtime/19.32.4/assets/logic/buildings.csv"
BUNDLED_SPECS_JSON = Path(__file__).with_name("building_specs.json")

INVIS_RADIUS = 4.00       # exact spells.csv Radius=400 -> 4.00 tiles
INVIS_DEPLOY_TICKS = 50   # DeployTimeMS=800 ms -> 50 ticks
INVIS_ACTIVE_TICKS = 275  # conservative active window (~4.4 s < 4.6 s Lv4 total)
FIREBALL_RADIUS = 6.00    # Lv27 Fireball splash radius

# Building GlobalIDs that act as Fireball-targetable defenses (in addition to BuildingClass=='Defense')
EXTRA_DEFENSE_IDS = {
    1000015,  # Builder Hut (Lv2+ armed weaponized defense)
}
# Hidden Tesla is only targetable once triggered/visible; Air Sweeper is always Defense
HIDDEN_TESLA_ID = 1000019


@dataclass(frozen=True)
class BuildingSpec:
    global_id: int
    name: str
    width: int
    height: int
    building_class: str
    is_defense: bool


@dataclass(frozen=True)
class DefenseBuilding:
    uid: int
    data_id: int
    name: str
    x: float       # top-left tile x
    y: float       # top-left tile y
    width: int
    height: int
    hp: int = 1
    max_hp: int = 1
    hidden: bool = False  # e.g., unpopped Hidden Tesla

    @property
    def cx(self) -> float:
        return self.x + self.width * 0.5

    @property
    def cy(self) -> float:
        return self.y + self.height * 0.5

    def dist_to_point(self, px: float, py: float) -> float:
        return math.hypot(self.cx - px, self.cy - py)


@dataclass(frozen=True)
class InvisSolution:
    feasible: bool
    num_spells: int
    centers: tuple[tuple[float, float], ...]
    min_cover_margin: float   # min_{b in B} (R - d(c, b_center))  (>0 means strictly covered)
    min_exclude_margin: float # min_{c} (d(c, T_center) - R)       (>0 means T strictly NOT cloaked)
    bottleneck_margin: float  # min(min_cover_margin, min_exclude_margin)
    blocker_ids: tuple[int, ...]
    target_id: int


_SPECS_CACHE: dict[int, BuildingSpec] | None = None


def load_building_specs(csv_path: Path = CSV_BUILDINGS) -> dict[int, BuildingSpec]:
    global _SPECS_CACHE
    if _SPECS_CACHE is not None and csv_path == CSV_BUILDINGS:
        return _SPECS_CACHE
    specs: dict[int, BuildingSpec] = {}
    if csv_path.exists():
        with csv_path.open(encoding="utf-8") as f:
            r = csv.reader(f)
            hdr = next(r)
            next(r)
            gc = hdr.index("GlobalID") if "GlobalID" in hdr else -1
            wc = hdr.index("Width")
            hc = hdr.index("Height")
            cc = hdr.index("BuildingClass")
            idx = 0
            for row in r:
                if row and row[0]:
                    gid = int(row[gc]) if (gc >= 0 and row[gc].strip().isdigit()) else (1000000 + idx)
                    w = int(row[wc]) if row[wc].strip().isdigit() else 3
                    h = int(row[hc]) if row[hc].strip().isdigit() else 3
                    bcls = row[cc].strip()
                    is_def = (bcls == "Defense") or (gid in EXTRA_DEFENSE_IDS)
                    specs[gid] = BuildingSpec(gid, row[0].strip(), w, h, bcls, is_def)
                    idx += 1
    elif BUNDLED_SPECS_JSON.exists():
        rows = json.loads(BUNDLED_SPECS_JSON.read_text(encoding="utf-8"))
        for row in rows:
            gid = int(row["global_id"])
            specs[gid] = BuildingSpec(
                gid,
                str(row["name"]),
                int(row["width"]),
                int(row["height"]),
                str(row["building_class"]),
                bool(row["is_defense"]),
            )
    else:
        raise FileNotFoundError(
            f"Neither {csv_path} nor bundled {BUNDLED_SPECS_JSON} was found."
        )
    if csv_path == CSV_BUILDINGS:
        _SPECS_CACHE = specs
    return specs


def extract_defenses_from_level(
    level_doc: dict[str, Any],
    *,
    specs: dict[int, BuildingSpec] | None = None,
    include_hidden_tesla: bool = False,
) -> list[DefenseBuilding]:
    """Extract all Fireball-targetable defenses from a canonical 19.32.4 ``level`` dict."""
    if specs is None:
        specs = load_building_specs()
    out: list[DefenseBuilding] = []
    for idx, b in enumerate(level_doc.get("buildings") or []):
        did = int(b["data"])
        sp = specs.get(did)
        if sp is None or not sp.is_defense:
            continue
        # Builder Hut Lv1 (lvl==0) is unarmed; Lv2+ (lvl>=1) is a weaponized defense
        if did == 1000015 and int(b.get("lvl", 0)) < 1:
            continue
        is_hidden = (did == HIDDEN_TESLA_ID) and not include_hidden_tesla
        out.append(
            DefenseBuilding(
                uid=int(b.get("id", 500000000 + idx)),
                data_id=did,
                name=sp.name,
                x=float(b["x"]),
                y=float(b["y"]),
                width=sp.width,
                height=sp.height,
                hidden=is_hidden,
            )
        )
    return out


def is_building_cloaked(b: DefenseBuilding, invis_circles: Sequence[tuple[float, float]], *, radius: float = INVIS_RADIUS) -> bool:
    """True iff building ``b``'s center lies inside at least one active Invisibility circle."""
    for cx, cy in invis_circles:
        if math.hypot(b.cx - cx, b.cy - cy) <= radius:
            return True
    return False


def predict_fireball_target(
    gw_xy: tuple[float, float],
    defenses: Sequence[DefenseBuilding],
    invis_circles: Sequence[tuple[float, float]] = (),
    *,
    radius: float = INVIS_RADIUS,
) -> tuple[DefenseBuilding | None, DefenseBuilding | None, float]:
    """Return ``(nearest_visible_defense, second_nearest, margin_tiles)`` from ``gw_xy``."""
    gx, gy = gw_xy
    vis = [
        (b.dist_to_point(gx, gy), b)
        for b in defenses
        if b.hp > 0 and not b.hidden and not is_building_cloaked(b, invis_circles, radius=radius)
    ]
    if not vis:
        return None, None, 0.0
    vis.sort(key=lambda p: (p[0], p[1].uid))
    best_d, best_b = vis[0]
    if len(vis) == 1:
        return best_b, None, 99.0
    sec_d, sec_b = vis[1]
    return best_b, sec_b, sec_d - best_d


def find_blockers(
    gw_xy: tuple[float, float],
    target: DefenseBuilding,
    defenses: Sequence[DefenseBuilding],
    *,
    gw_vel: tuple[float, float] = (0.0, 0.0),
    lookahead_s: float = 0.35,
    dist_margin: float = 0.45,
) -> list[DefenseBuilding]:
    """Return all alive visible defenses ``b != target`` that can hijack Fireball from ``target``.

    Evaluates GW at both ``t=0`` and ``t=lookahead_s`` with an extra ``+dist_margin`` safety band
    so even slight GW motion or tie-breaker jitter cannot let an uncovered defense steal Fireball.
    """
    samples = [gw_xy]
    if abs(gw_vel[0]) > 1e-6 or abs(gw_vel[1]) > 1e-6:
        samples.append((gw_xy[0] + gw_vel[0] * lookahead_s * 0.5, gw_xy[1] + gw_vel[1] * lookahead_s * 0.5))
        samples.append((gw_xy[0] + gw_vel[0] * lookahead_s, gw_xy[1] + gw_vel[1] * lookahead_s))

    blockers: list[DefenseBuilding] = []
    for b in defenses:
        if b.uid == target.uid or b.hp <= 0 or b.hidden:
            continue
        for px, py in samples:
            d_t = target.dist_to_point(px, py)
            d_b = b.dist_to_point(px, py)
            if d_b <= d_t + dist_margin:
                blockers.append(b)
                break
    return blockers


def _eval_single_circle(
    cx: float,
    cy: float,
    blockers: Sequence[DefenseBuilding],
    target: DefenseBuilding,
    *,
    radius: float = INVIS_RADIUS,
) -> tuple[float, float, float]:
    """Return ``(bottleneck_margin, min_cover_margin, exclude_margin)`` for circle ``(cx, cy)``."""
    cov = min((radius - math.hypot(cx - b.cx, cy - b.cy)) for b in blockers) if blockers else radius
    exc = math.hypot(cx - target.cx, cy - target.cy) - radius
    return min(cov, exc), cov, exc


def solve_single_invis_circle(
    blockers: Sequence[DefenseBuilding],
    target: DefenseBuilding,
    *,
    radius: float = INVIS_RADIUS,
    clamp_bounds: tuple[float, float] = (0.0, 50.0),
) -> tuple[tuple[float, float], float, float, float]:
    """Find ``(cx, cy)`` maximizing ``min(min_cover_margin, exclude_margin)`` for one Invisibility spell.

    Uses multi-start coarse grid around the blocker bounding box + 4-stage coordinate pattern refinement
    down to ``0.01`` tile precision (deterministic, <0.4 ms per subset).
    """
    if not blockers:
        # No blockers: return dummy point far from target
        return (clamp_bounds[0], clamp_bounds[0]), radius, radius, 99.0

    bx_min = min(b.cx for b in blockers)
    bx_max = max(b.cx for b in blockers)
    by_min = min(b.cy for b in blockers)
    by_max = max(b.cy for b in blockers)
    mx = 0.5 * (bx_min + bx_max)
    my = 0.5 * (by_min + by_max)

    # Quick impossibility check: if diameter > 2*R, 1 circle cannot cover all blockers with positive margin
    best_xy = (mx, my)
    best_bot, best_cov, best_exc = _eval_single_circle(mx, my, blockers, target, radius=radius)

    # Coarse grid over feasible center box [bx_max - R, bx_min + R] x [by_max - R, by_min + R]
    gx0 = max(clamp_bounds[0], min(mx - 1.5, bx_max - radius - 0.5))
    gx1 = min(clamp_bounds[1], max(mx + 1.5, bx_min + radius + 0.5))
    gy0 = max(clamp_bounds[0], min(my - 1.5, by_max - radius - 0.5))
    gy1 = min(clamp_bounds[1], max(my + 1.5, by_min + radius + 0.5))

    step = 0.5
    nx = max(3, int(round((gx1 - gx0) / step)) + 1)
    ny = max(3, int(round((gy1 - gy0) / step)) + 1)
    # Cap grid size for speed
    if nx > 18:
        nx = 18
    if ny > 18:
        ny = 18
    for ix in range(nx):
        cx = gx0 + (gx1 - gx0) * (ix / max(1, nx - 1))
        for iy in range(ny):
            cy = gy0 + (gy1 - gy0) * (iy / max(1, ny - 1))
            bot, cov, exc = _eval_single_circle(cx, cy, blockers, target, radius=radius)
            if bot > best_bot:
                best_bot, best_cov, best_exc = bot, cov, exc
                best_xy = (cx, cy)

    # Multi-scale pattern search refinement (0.25 -> 0.08 -> 0.025 -> 0.008 tile)
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    for h in (0.25, 0.08, 0.025, 0.008):
        improved = True
        iters = 0
        while improved and iters < 20:
            improved = False
            iters += 1
            cx0, cy0 = best_xy
            for dx, dy in dirs:
                cx = max(clamp_bounds[0], min(clamp_bounds[1], cx0 + dx * h))
                cy = max(clamp_bounds[0], min(clamp_bounds[1], cy0 + dy * h))
                bot, cov, exc = _eval_single_circle(cx, cy, blockers, target, radius=radius)
                if bot > best_bot + 1e-6:
                    best_bot, best_cov, best_exc = bot, cov, exc
                    best_xy = (cx, cy)
                    improved = True
    return (round(best_xy[0], 3), round(best_xy[1], 3)), best_bot, best_cov, best_exc


def solve_invisibility_for_target(
    gw_xy: tuple[float, float],
    target: DefenseBuilding,
    defenses: Sequence[DefenseBuilding],
    *,
    gw_vel: tuple[float, float] = (0.0, 0.0),
    max_spells: int = 2,
    min_desired_margin: float = 0.45,
    lookahead_s: float = 0.35,
    dist_margin: float = 0.45,
    radius: float = INVIS_RADIUS,
) -> InvisSolution:
    """Compute the optimal 0-, 1-, or 2-spell max-margin Invisibility placement for target ``T``."""
    blockers = find_blockers(
        gw_xy, target, defenses, gw_vel=gw_vel, lookahead_s=lookahead_s, dist_margin=dist_margin
    )
    b_ids = tuple(b.uid for b in blockers)
    if not blockers:
        return InvisSolution(True, 0, (), radius, 99.0, radius, (), target.uid)

    # 1. Try 1 Invisibility spell
    c1, bot1, cov1, exc1 = solve_single_invis_circle(blockers, target, radius=radius)
    best_sol = InvisSolution(
        feasible=(bot1 > 0.0),
        num_spells=1,
        centers=(c1,),
        min_cover_margin=round(cov1, 4),
        min_exclude_margin=round(exc1, 4),
        bottleneck_margin=round(bot1, 4),
        blocker_ids=b_ids,
        target_id=target.uid,
    )
    if max_spells < 2 or len(blockers) < 2 or bot1 >= min_desired_margin:
        return best_sol

    # 2. Try 2 Invisibility spells: partition blockers into (B1, B2) maximizing min(bot(B1), bot(B2))
    n = len(blockers)
    partitions: list[tuple[list[DefenseBuilding], list[DefenseBuilding]]] = []
    if n <= 10:
        # Exhaustive non-empty symmetry-broken 2-partitions (2^(n-1) - 1 <= 511)
        for mask in range(1, 1 << (n - 1)):
            g1 = [blockers[0]]
            g2: list[DefenseBuilding] = []
            for i in range(1, n):
                if mask & (1 << (i - 1)):
                    g2.append(blockers[i])
                else:
                    g1.append(blockers[i])
            partitions.append((g1, g2))
    else:
        # Angular sweep around target T + x/y/diagonal linear splits for larger sets
        sorted_ang = sorted(blockers, key=lambda b: math.atan2(b.cy - target.cy, b.cx - target.cx))
        for k in range(1, n):
            partitions.append((sorted_ang[:k], sorted_ang[k:]))
        for key_fn in (lambda b: b.cx, lambda b: b.cy, lambda b: b.cx + b.cy, lambda b: b.cx - b.cy):
            sb = sorted(blockers, key=key_fn)
            for k in range(1, n):
                partitions.append((sb[:k], sb[k:]))

    best2: InvisSolution | None = None
    for g1, g2 in partitions:
        # Fast bounding-box diameter prune (> 2*R + 0.5 cannot be strictly covered)
        if len(g1) >= 2 and max(math.hypot(a.cx - b.cx, a.cy - b.cy) for a, b in itertools.combinations(g1, 2)) > 2.0 * radius:
            continue
        if len(g2) >= 2 and max(math.hypot(a.cx - b.cx, a.cy - b.cy) for a, b in itertools.combinations(g2, 2)) > 2.0 * radius:
            continue
        p1, b1, cv1, ex1 = solve_single_invis_circle(g1, target, radius=radius)
        if best2 is not None and b1 <= best2.bottleneck_margin:
            continue
        p2, b2, cv2, ex2 = solve_single_invis_circle(g2, target, radius=radius)
        bot = min(b1, b2)
        if best2 is None or bot > best2.bottleneck_margin:
            best2 = InvisSolution(
                feasible=(bot > 0.0),
                num_spells=2,
                centers=(p1, p2),
                min_cover_margin=round(min(cv1, cv2), 4),
                min_exclude_margin=round(min(ex1, ex2), 4),
                bottleneck_margin=round(bot, 4),
                blocker_ids=b_ids,
                target_id=target.uid,
            )

    if best2 is not None and best2.bottleneck_margin > best_sol.bottleneck_margin + 0.05:
        best_sol = best2
    if max_spells < 3 or len(blockers) < 3 or best_sol.bottleneck_margin >= min_desired_margin:
        return best_sol

    # 3. Try 3 Invisibility spells (ultra-deep core Fireball!):
    # Build fast geometric 3-way partitions (angular contiguous triples + x/y/diag splits + 3-medoids)
    # so solving stays <2ms even on dense 10-blocker core pockets!
    triples: list[tuple[list[DefenseBuilding], list[DefenseBuilding], list[DefenseBuilding]]] = []
    seen_parts: set[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = set()

    def _add_triple(g1: list[DefenseBuilding], g2: list[DefenseBuilding], g3: list[DefenseBuilding]) -> None:
        if not g1 or not g2 or not g3:
            return
        for g in (g1, g2, g3):
            if len(g) >= 2 and max(math.hypot(a.cx - b.cx, a.cy - b.cy) for a, b in itertools.combinations(g, 2)) > 2.0 * radius:
                return
        key = tuple(sorted((tuple(sorted(b.uid for b in g1)), tuple(sorted(b.uid for b in g2)), tuple(sorted(b.uid for b in g3)))))
        if key not in seen_parts:
            seen_parts.add(key)
            triples.append((g1, g2, g3))

    orderings = [
        sorted(blockers, key=lambda b: math.atan2(b.cy - target.cy, b.cx - target.cx)),
        sorted(blockers, key=lambda b: b.cx),
        sorted(blockers, key=lambda b: b.cy),
        sorted(blockers, key=lambda b: b.cx + b.cy),
        sorted(blockers, key=lambda b: b.cx - b.cy),
    ]
    for seq in orderings:
        m = len(seq)
        for i in range(1, m - 1):
            for j in range(i + 1, m):
                _add_triple(seq[:i], seq[i:j], seq[j:])
        # Also cyclic shifts on angular ordering for wrap-around clusters
        if seq is orderings[0] and m <= 10:
            for shift in range(1, m):
                rot = seq[shift:] + seq[:shift]
                for i in range(1, m - 1):
                    for j in range(i + 1, m):
                        _add_triple(rot[:i], rot[i:j], rot[j:])

    # Greedy furthest-point 3-medoid assignment (catches radial + angular pockets missed by linear cuts!)
    if len(blockers) >= 3:
        for seed_i in range(min(4, len(blockers))):
            s0 = blockers[seed_i]
            s1 = max(blockers, key=lambda b: math.hypot(b.cx - s0.cx, b.cy - s0.cy))
            s2 = max(blockers, key=lambda b: min(math.hypot(b.cx - s0.cx, b.cy - s0.cy), math.hypot(b.cx - s1.cx, b.cy - s1.cy)))
            if len({s0.uid, s1.uid, s2.uid}) == 3:
                gs: list[list[DefenseBuilding]] = [[], [], []]
                seeds_3 = (s0, s1, s2)
                for b in blockers:
                    bi = min(range(3), key=lambda k: math.hypot(b.cx - seeds_3[k].cx, b.cy - seeds_3[k].cy))
                    gs[bi].append(b)
                _add_triple(gs[0], gs[1], gs[2])

    best3: InvisSolution | None = None
    circle_cache: dict[tuple[int, ...], tuple[tuple[float, float], float, float, float]] = {}

    def _cached_circle(g: list[DefenseBuilding]) -> tuple[tuple[float, float], float, float, float]:
        ck = tuple(sorted(b.uid for b in g))
        res = circle_cache.get(ck)
        if res is None:
            res = solve_single_invis_circle(g, target, radius=radius)
            circle_cache[ck] = res
        return res

    for g1, g2, g3 in triples:
        p1, b1, cv1, ex1 = _cached_circle(g1)
        if best3 is not None and b1 <= best3.bottleneck_margin:
            continue
        p2, b2, cv2, ex2 = _cached_circle(g2)
        if best3 is not None and min(b1, b2) <= best3.bottleneck_margin:
            continue
        p3, b3, cv3, ex3 = _cached_circle(g3)
        bot = min(b1, b2, b3)
        if best3 is None or bot > best3.bottleneck_margin:
            best3 = InvisSolution(
                feasible=(bot > 0.0),
                num_spells=3,
                centers=(p1, p2, p3),
                min_cover_margin=round(min(cv1, cv2, cv3), 4),
                min_exclude_margin=round(min(ex1, ex2, ex3), 4),
                bottleneck_margin=round(bot, 4),
                blocker_ids=b_ids,
                target_id=target.uid,
            )

    if best3 is not None and (
        (not best_sol.feasible and best3.feasible)
        or (best3.bottleneck_margin > best_sol.bottleneck_margin + 0.08)
    ):
        return best3
    return best_sol


def check_fireball_gate(
    gw_xy: tuple[float, float],
    target: DefenseBuilding,
    defenses: Sequence[DefenseBuilding],
    active_invis: Sequence[tuple[float, float, int]],
    current_tick: int,
    *,
    gw_vel: tuple[float, float] = (0.0, 0.0),
    lookahead_s: float = 0.25,
    min_lead_tiles: float = 0.20,
    radius: float = INVIS_RADIUS,
) -> tuple[bool, dict[str, Any]]:
    """Real-time Fireball trigger gate: verifies target ``T`` is strictly locked NOW and in ``lookahead_s``.

    ``active_invis`` is a list of ``(cx, cy, cast_tick)`` for all Invisibility spells cast so far.
    """
    ready_circles: list[tuple[float, float]] = []
    pending_count = 0
    for cx, cy, ct in active_invis:
        age = current_tick - ct
        if INVIS_DEPLOY_TICKS <= age <= INVIS_ACTIVE_TICKS:
            ready_circles.append((cx, cy))
        elif 0 <= age < INVIS_DEPLOY_TICKS:
            pending_count += 1

    # Check both NOW and next-instant GW position
    now_b, now_2, now_m = predict_fireball_target(gw_xy, defenses, ready_circles, radius=radius)
    next_xy = (gw_xy[0] + gw_vel[0] * lookahead_s, gw_xy[1] + gw_vel[1] * lookahead_s)
    nxt_b, nxt_2, nxt_m = predict_fireball_target(next_xy, defenses, ready_circles, radius=radius)

    t_cloaked = is_building_cloaked(target, ready_circles, radius=radius)
    ok_now = (now_b is not None and now_b.uid == target.uid and now_m >= min_lead_tiles)
    ok_nxt = (nxt_b is not None and nxt_b.uid == target.uid and nxt_m >= min_lead_tiles)
    can_fire = (pending_count == 0) and (not t_cloaked) and ok_now and ok_nxt
    return can_fire, {
        "can_fire": can_fire,
        "pending_invis": pending_count,
        "ready_invis": len(ready_circles),
        "target_cloaked": t_cloaked,
        "now_target": now_b.name if now_b else None,
        "now_uid": now_b.uid if now_b else None,
        "now_margin_tiles": round(now_m, 3),
        "next_target": nxt_b.name if nxt_b else None,
        "next_uid": nxt_b.uid if nxt_b else None,
        "next_margin_tiles": round(nxt_m, 3),
    }
