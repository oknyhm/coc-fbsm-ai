"""Shared closed-loop Max-Margin Invisibility + Fireball Trigger Gate policy."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

from src.sim.battle_state import BattleState
from src.sim.fireball_solver import (
    INVIS_RADIUS,
    DefenseBuilding,
    check_fireball_gate,
    predict_fireball_target,
    solve_invisibility_for_target,
)


@dataclass(frozen=True)
class FireballInvisDecision:
    target: DefenseBuilding
    applied: bool
    centers: tuple[tuple[float, float], ...]
    matched_indices: tuple[int, ...]  # maps each solved center -> planned invis index
    blocker_count: int
    human_bottleneck_tiles: float
    solver_bottleneck_tiles: float
    gain_tiles: float
    pred_2nd: str | None
    pred_lead_tiles: float


@dataclass(frozen=True)
class FireballGateDecision:
    can_fire: bool
    pending_invis: int
    ready_invis: int
    target_cloaked: bool
    now_target: str | None
    now_uid: int | None
    now_margin_tiles: float
    next_target: str | None
    next_uid: int | None
    next_margin_tiles: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "can_fire": self.can_fire,
            "pending_invis": self.pending_invis,
            "ready_invis": self.ready_invis,
            "target_cloaked": self.target_cloaked,
            "now_target": self.now_target,
            "now_uid": self.now_uid,
            "now_margin_tiles": self.now_margin_tiles,
            "next_target": self.next_target,
            "next_uid": self.next_uid,
            "next_margin_tiles": self.next_margin_tiles,
        }


def infer_intended_fireball_target(
    gw_xy: tuple[float, float],
    base_defenses: Sequence[DefenseBuilding],
    planned_invis_tiles: Sequence[tuple[float, float]],
    *,
    pre_fb_eq_tiles: Sequence[tuple[float, float]] = (),
    walked_before_fb: bool = False,
) -> tuple[DefenseBuilding | None, DefenseBuilding | None, float]:
    """Infer the intended Fireball target building from planned post-walk geometry."""
    if walked_before_fb and planned_invis_tiles:
        intended_defs = [
            b
            for b in base_defenses
            if not (
                b.dist_to_point(*gw_xy) < 9.5
                and min(math.hypot(b.cx - ix, b.cy - iy) for ix, iy in planned_invis_tiles) > INVIS_RADIUS + 0.50
                and (
                    not pre_fb_eq_tiles
                    or min(math.hypot(b.cx - ex, b.cy - ey) for ex, ey in pre_fb_eq_tiles) > 4.50
                )
            )
        ]
    else:
        intended_defs = list(base_defenses)
    return predict_fireball_target(gw_xy, intended_defs, planned_invis_tiles)


def find_alive_outer_blockers(
    gw_xy: tuple[float, float],
    target: DefenseBuilding,
    live_defenses: Sequence[DefenseBuilding],
    planned_invis_tiles: Sequence[tuple[float, float]],
    *,
    max_outer_dist: float = 11.5,
) -> list[DefenseBuilding]:
    """Return still-alive uncloaked outer defenses closer than ``target`` that GW should clear first."""
    if not planned_invis_tiles:
        return []
    d_target = target.dist_to_point(*gw_xy)
    return [
        b
        for b in live_defenses
        if b.uid != target.uid
        and b.hp > 0
        and not b.hidden
        and b.dist_to_point(*gw_xy) <= min(max_outer_dist, d_target + 0.45)
        and min(math.hypot(b.cx - ix, b.cy - iy) for ix, iy in planned_invis_tiles) > INVIS_RADIUS + 0.50
    ]


def decide_max_margin_invis(
    gw_xy: tuple[float, float],
    gw_vel: tuple[float, float],
    target: DefenseBuilding,
    live_defenses: Sequence[DefenseBuilding],
    planned_invis_tiles: Sequence[tuple[float, float]],
    *,
    min_desired_margin: float = 0.55,
    min_gain_to_override: float = 0.05,
    lookahead_s: float = 0.35,
    dist_margin: float = 0.45,
) -> FireballInvisDecision:
    """Compute max-margin 0/1/2-spell Invisibility overrides against REAL live alive defenses.

    Also overrides automatically whenever human planned invisibility leaves an alive blocker
    uncloaked (``human_bottleneck <= 0``) and the solver finds a strictly feasible cover!
    """
    sol = solve_invisibility_for_target(
        gw_xy,
        target,
        live_defenses,
        gw_vel=gw_vel,
        max_spells=max(1, len(planned_invis_tiles)),
        min_desired_margin=min_desired_margin,
        lookahead_s=lookahead_s,
        dist_margin=dist_margin,
    )
    bmap = {b.uid: b for b in live_defenses}
    blk_objs = [bmap[uid] for uid in sol.blocker_ids if uid in bmap]
    if planned_invis_tiles:
        human_cov = (
            min(
                INVIS_RADIUS - min(math.hypot(b.cx - ix, b.cy - iy) for ix, iy in planned_invis_tiles)
                for b in blk_objs
            )
            if blk_objs
            else INVIS_RADIUS
        )
        human_exc = min(math.hypot(target.cx - ix, target.cy - iy) - INVIS_RADIUS for ix, iy in planned_invis_tiles)
        human_bot = min(human_cov, human_exc)
    else:
        human_bot = -99.0

    # Match solved circles to nearest planned invisibility slots so cast ordering stays intact.
    # CRITICAL: If 0 blockers remain (sol.num_spells == 0) OR fewer spells are needed than planned
    # (e.g. 1 instead of 2), mark `applied = True` with ONLY the needed centers so caller CANCELS
    # all unused planned Invis slots (preventing wasted Invis on empty rubble or accidental target cloak!).
    applied = False
    matched: list[int] = []
    if sol.feasible and sol.num_spells == 0 and len(planned_invis_tiles) > 0:
        applied = True
    elif sol.feasible and sol.num_spells > 0 and (
        sol.num_spells < len(planned_invis_tiles)
        or sol.bottleneck_margin > human_bot + min_gain_to_override
        or (human_bot <= 0.0 and sol.bottleneck_margin > 0.0)
    ):
        used: set[int] = set()
        for cx, cy in sol.centers:
            best_k = min(
                (k for k in range(len(planned_invis_tiles)) if k not in used),
                key=lambda k: math.hypot(planned_invis_tiles[k][0] - cx, planned_invis_tiles[k][1] - cy),
            )
            used.add(best_k)
            matched.append(best_k)
        applied = True

    _, pred_2, pred_m = predict_fireball_target(
        gw_xy, live_defenses, sol.centers if applied else planned_invis_tiles
    )
    return FireballInvisDecision(
        target=target,
        applied=applied,
        centers=tuple(sol.centers),
        matched_indices=tuple(matched),
        blocker_count=len(blk_objs),
        human_bottleneck_tiles=round(human_bot, 4),
        solver_bottleneck_tiles=round(sol.bottleneck_margin, 4),
        gain_tiles=round(sol.bottleneck_margin - human_bot, 4),
        pred_2nd=pred_2.name if pred_2 else None,
        pred_lead_tiles=round(pred_m, 3),
    )


def decide_fireball_gate(
    state: BattleState,
    target: DefenseBuilding,
    *,
    fallback_gw_xy: tuple[float, float] | None = None,
    lookahead_s: float = 0.25,
    min_lead_tiles: float = 0.20,
) -> FireballGateDecision:
    """Shared real-time Fireball Trigger Gate operating directly on ``BattleState``."""
    if state.gw is not None and state.gw.alive:
        gw_xy = (state.gw.tile_x, state.gw.tile_y)
        gw_vel = state.gw.vel_tiles_s
    elif fallback_gw_xy is not None:
        gw_xy = fallback_gw_xy
        gw_vel = (0.0, 0.0)
    else:
        return FireballGateDecision(False, 0, 0, False, None, None, 0.0, None, None, 0.0)

    can_fire, info = check_fireball_gate(
        gw_xy,
        target,
        state.defenses,
        state.deployed_invis,
        state.tick,
        gw_vel=gw_vel,
        lookahead_s=lookahead_s,
        min_lead_tiles=min_lead_tiles,
    )
    return FireballGateDecision(
        can_fire=bool(can_fire),
        pending_invis=int(info["pending_invis"]),
        ready_invis=int(info["ready_invis"]),
        target_cloaked=bool(info["target_cloaked"]),
        now_target=info["now_target"],
        now_uid=info["now_uid"],
        now_margin_tiles=float(info["now_margin_tiles"]),
        next_target=info["next_target"],
        next_uid=info["next_uid"],
        next_margin_tiles=float(info["next_margin_tiles"]),
    )


def reselect_live_fireball_target(
    gw_xy: tuple[float, float],
    gw_vel: tuple[float, float],
    live_defenses: Sequence[DefenseBuilding],
    *,
    max_spells: int = 2,
    min_desired_margin: float = 0.45,
    lookahead_s: float = 0.35,
    dist_margin: float = 0.40,
) -> tuple[DefenseBuilding, tuple[tuple[float, float], ...], float, float] | None:
    """When GW drifted so the planned Fireball target is infeasible within ``max_spells`` Invis,
    reselect the highest 6.0-tile splash-value alive defense that IS strictly lockable!

    Returns ``(new_target, invis_centers, bottleneck_margin, splash_value)`` or ``None``.
    """
    from src.planning.macro_plan import DEFENSE_VALUE_WEIGHTS
    from src.sim.fireball_solver import FIREBALL_RADIUS

    alive = [b for b in live_defenses if b.hp > 0 and not b.hidden]
    if not alive:
        return None
    best: tuple[float, DefenseBuilding, tuple[tuple[float, float], ...], float, float] | None = None
    for cand in alive:
        d_gw = cand.dist_to_point(*gw_xy)
        if d_gw > 26.0:
            continue
        splash_val = sum(
            DEFENSE_VALUE_WEIGHTS.get(o.data_id, 1.0)
            for o in alive
            if math.hypot(o.cx - cand.cx, o.cy - cand.cy) <= FIREBALL_RADIUS
        )
        if splash_val < 5.0:
            continue
        sol = solve_invisibility_for_target(
            gw_xy,
            cand,
            alive,
            gw_vel=gw_vel,
            max_spells=max(0, max_spells),
            min_desired_margin=min_desired_margin,
            lookahead_s=lookahead_s,
            dist_margin=dist_margin,
        )
        if not sol.feasible or sol.bottleneck_margin < 0.20:
            continue
        score = splash_val + min(1.2, sol.bottleneck_margin) * 1.5 - 0.10 * d_gw - 0.6 * sol.num_spells
        if best is None or score > best[0]:
            best = (score, cand, tuple(sol.centers), float(sol.bottleneck_margin), float(splash_val))
    if best is None:
        return None
    return best[1], best[2], best[3], best[4]


def compute_single_blocker_invis_xy(
    blocker: DefenseBuilding,
    target: DefenseBuilding,
    *,
    min_exclude_margin: float = 0.45,
) -> tuple[float, float] | None:
    """Compute a safe 1-Invis center covering ``blocker`` while keeping ``target`` outside R + margin."""
    dx = blocker.cx - target.cx
    dy = blocker.cy - target.cy
    d = math.hypot(dx, dy)
    if d < 1e-3:
        return None
    # Shift circle center away from target along (blocker - target) so both margins are maximized!
    # We need: |c - blocker| <= INVIS_RADIUS - 0.35 and |c - target| >= INVIS_RADIUS + min_exclude_margin.
    max_shift = INVIS_RADIUS - 0.45  # 3.55t from blocker -> cover margin >= 0.45t
    needed_shift = max(0.0, (INVIS_RADIUS + min_exclude_margin) - d)
    if needed_shift > max_shift:
        return None
    shift = min(max_shift, max(needed_shift + 0.35, 0.5 * max_shift))
    cx = max(0.5, min(49.5, blocker.cx + (dx / d) * shift))
    cy = max(0.5, min(49.5, blocker.cy + (dy / d) * shift))
    if math.hypot(cx - target.cx, cy - target.cy) <= INVIS_RADIUS + min_exclude_margin * 0.8:
        return None
    if math.hypot(cx - blocker.cx, cy - blocker.cy) >= INVIS_RADIUS - 0.25:
        return None
    return (round(cx, 2), round(cy, 2))
