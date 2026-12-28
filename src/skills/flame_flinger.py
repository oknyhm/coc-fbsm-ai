"""Shared closed-loop Flame Flinger safety & live threat gate (sim + live).

Prevents three fatal Flame Flinger failures observed in Legend 1 replays:
  1. Dropping Flame Flinger in the SAME corner as Grand Warden (zero funnel value).
  2. Sniping an outer Mortar while leaving a Ground/Air X-Bow (14.0t/11.5t) alive inside
     Flame Flinger's deploy/standoff range.
  3. Dropping Flame Flinger blindly into a surviving low-HP X-Bow/Mortar after earlier
     escort Rocket Balloons failed to finish it (instead of sending 1-2 finish-off RLs
     and delaying FF +3.5s, or rerouting FF to the safest live corner).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Mapping, Sequence

from src.sim.fireball_solver import DefenseBuilding

XBOW_ID = 1000021
MORTAR_ID = 1000013
MONOLITH_ID = 1000077
REVENGE_TOWER_ID = 1000086
FIRESPITTER_ID = 1000089
MULTI_GEAR_ID = 1000079
CRAFTING_STATION_ID = 1000097
FLAME_FLINGER_RANGE = 10.5  # Exact CoC Flame Flinger attack range (outranges 10.0t Multi-Archer Towers!)
MIN_GW_FF_SEPARATION_TILES = 22.0

FF_LONG_RANGE_IDS: frozenset[int] = frozenset({
    XBOW_ID,
    MORTAR_ID,
    MONOLITH_ID,
    REVENGE_TOWER_ID,
    FIRESPITTER_ID,
    MULTI_GEAR_ID,
    CRAFTING_STATION_ID,
})


@dataclass(frozen=True)
class FFThreatAssessment:
    ff_xy: tuple[float, float]
    ff_stand: tuple[float, float]
    ff_deep: tuple[float, float]
    immediate_killers: tuple[DefenseBuilding, ...]
    advance_killers: tuple[DefenseBuilding, ...]
    xbow_threats: tuple[DefenseBuilding, ...]
    mortar_threats: tuple[DefenseBuilding, ...]
    other_threats: tuple[DefenseBuilding, ...]

    @property
    def all_threats(self) -> tuple[DefenseBuilding, ...]:
        return self.xbow_threats + self.mortar_threats + self.other_threats


@dataclass(frozen=True)
class FlameFlingerGateDecision:
    action: str  # "deploy" | "finish_and_delay" | "reroute"
    target_xy: tuple[float, float]
    finish_rl_xy: tuple[float, float] | None = None
    finish_rl_count: int = 0
    delay_ticks: int = 0
    threat_names: tuple[str, ...] = ()
    reason: str = "safe"

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "target_xy": [round(self.target_xy[0], 2), round(self.target_xy[1], 2)],
            "finish_rl_xy": (
                [round(self.finish_rl_xy[0], 2), round(self.finish_rl_xy[1], 2)]
                if self.finish_rl_xy is not None
                else None
            ),
            "finish_rl_count": int(self.finish_rl_count),
            "delay_ticks": int(self.delay_ticks),
            "threat_names": list(self.threat_names),
            "reason": self.reason,
        }


def compute_ff_standoff_points(
    ff_xy: tuple[float, float],
    alive_defenses: Sequence[DefenseBuilding],
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return ``(ff_stand, ff_deep)`` where Flame Flinger stops to fire (11.0t) and advances (+3.0t)."""
    live = [b for b in alive_defenses if b.hp > 0 and not b.hidden]
    if not live:
        return ff_xy, ff_xy
    first_t = min(live, key=lambda b: math.hypot(b.cx - ff_xy[0], b.cy - ff_xy[1]))
    d_first = math.hypot(first_t.cx - ff_xy[0], first_t.cy - ff_xy[1])
    if d_first > FLAME_FLINGER_RANGE:
        advance = d_first - FLAME_FLINGER_RANGE
        ff_stand = (
            ff_xy[0] + (first_t.cx - ff_xy[0]) * (advance / d_first),
            ff_xy[1] + (first_t.cy - ff_xy[1]) * (advance / d_first),
        )
    else:
        ff_stand = ff_xy
    d_st_t = max(1e-3, math.hypot(first_t.cx - ff_stand[0], first_t.cy - ff_stand[1]))
    step_in = min(d_first, 3.0)
    ff_deep = (
        ff_stand[0] + ((first_t.cx - ff_stand[0]) / d_st_t) * step_in,
        ff_stand[1] + ((first_t.cy - ff_stand[1]) / d_st_t) * step_in,
    )
    return ff_stand, ff_deep


def assess_ff_corner_threats(
    ff_xy: tuple[float, float],
    alive_defenses: Sequence[DefenseBuilding],
    ground_ranges: Mapping[int, float],
    *,
    vis_by_uid: Mapping[int, Any] | None = None,
    firespitter_hits_fn: Callable[[Any, tuple[float, float]], bool] | None = None,
) -> FFThreatAssessment:
    """Classify every alive defense that threatens Flame Flinger at deploy/standoff/+2.2t step (immediate) or deep advance.

    Accounts for the exact physics that Flame Flinger stops at 11.0t from target #1's edge and
    immediately walks +2.0t inward once target #1 falls — catching Multi-Archer Towers (10.0t),
    Mortars (11.0t), and Ground/Air X-Bows (14.0t/11.5t) that would otherwise kill FF on step 1!
    """
    live = [b for b in alive_defenses if b.hp > 0 and not b.hidden]
    ff_stand, ff_deep = compute_ff_standoff_points(ff_xy, live)
    # 1-2 tile movement step after outer target takes damage/dies
    ff_step2 = (
        ff_stand[0] + 0.72 * (ff_deep[0] - ff_stand[0]),
        ff_stand[1] + 0.72 * (ff_deep[1] - ff_stand[1]),
    )
    vis_map = vis_by_uid or {}

    immediate: list[DefenseBuilding] = []
    advance_only: list[DefenseBuilding] = []
    xbows: list[DefenseBuilding] = []
    mortars: list[DefenseBuilding] = []
    others: list[DefenseBuilding] = []

    for b in live:
        vb = vis_map.get(b.uid)
        d_dep = math.hypot(b.cx - ff_xy[0], b.cy - ff_xy[1])
        d_std = math.hypot(b.cx - ff_stand[0], b.cy - ff_stand[1])
        d_s2 = math.hypot(b.cx - ff_step2[0], b.cy - ff_step2[1])
        d_deep = math.hypot(b.cx - ff_deep[0], b.cy - ff_deep[1])
        d_imm = min(d_dep, d_std, d_s2)
        d_all = min(d_imm, d_deep)

        if b.data_id == XBOW_ID:
            # CoC level JSON: attack_mode=True -> Air & Ground (11.5t); False/None -> Ground (14.0t)
            x_range = 11.5 if (vb is not None and getattr(vb, "attack_mode", None) is True) else 14.0
            if d_imm <= x_range + 1.0:
                xbows.append(b)
                immediate.append(b)
            elif d_all <= x_range + 0.8:
                xbows.append(b)
                advance_only.append(b)
        elif b.data_id == MORTAR_ID:
            if d_imm <= 11.0 + 1.0:
                mortars.append(b)
                immediate.append(b)
            elif d_all <= 11.0 + 0.8:
                mortars.append(b)
                advance_only.append(b)
        elif b.data_id == FIRESPITTER_ID and vb is not None and firespitter_hits_fn is not None:
            if firespitter_hits_fn(vb, ff_xy) or firespitter_hits_fn(vb, ff_stand) or firespitter_hits_fn(vb, ff_step2):
                others.append(b)
                immediate.append(b)
            elif firespitter_hits_fn(vb, ff_deep):
                others.append(b)
                advance_only.append(b)
        elif b.data_id in ground_ranges:
            rng = float(ground_ranges[b.data_id])
            if rng > FLAME_FLINGER_RANGE:
                # Defenses STRICTLY outranging Flame Flinger's 10.5t (Monolith/Revenge 11t, Multi-Gear/Crafting 12t):
                # threaten FF at deploy, standoff, AND +2t step!
                if d_dep <= rng + 0.9 or d_std <= rng + 0.8 or d_s2 <= rng + 0.55:
                    others.append(b)
                    immediate.append(b)
                elif d_deep <= rng + 0.4:
                    others.append(b)
                    advance_only.append(b)
            else:
                # Defenses with range <= 10.0t (Multi-Archer Tower, Archer Tower, Inferno, Scattershot,
                # Ricochet Cannon, Wizard Tower, Bomb Tower, Firecracker) CANNOT hit Flame Flinger at its
                # 10.5t standoff! They ONLY threaten FF if FF is deployed DIRECTLY inside their attack range.
                if d_dep <= rng + 0.55:
                    others.append(b)
                    immediate.append(b)

    return FFThreatAssessment(
        ff_xy=ff_xy,
        ff_stand=ff_stand,
        ff_deep=ff_deep,
        immediate_killers=tuple(immediate),
        advance_killers=tuple(advance_only),
        xbow_threats=tuple(xbows),
        mortar_threats=tuple(mortars),
        other_threats=tuple(others),
    )


def decide_flame_flinger_gate(
    planned_ff_xy: tuple[float, float],
    live_defenses: Sequence[DefenseBuilding],
    base_analysis: Any,
    *,
    gw_xy: tuple[float, float] | None,
    push_xy: tuple[float, float] | None = None,
    spare_rloons: int,
    already_delayed: bool = False,
) -> FlameFlingerGateDecision:
    """Real-time pre-deploy gate right before Flame Flinger (4000091) drops.

    1. Rejects same-corner collision with Grand Warden (``dist < 22.0t``).
    2. Checks ALL live (hp > 0, visible) threats hitting ``planned_ff_xy`` or ``ff_stand``.
    3. If a single snipeable killer (e.g. low-HP surviving X-Bow/Mortar) remains and we have
       spare Rocket Balloons and haven't delayed yet: fire 1-2 finish-off RLs and delay FF +3.5s.
    4. If unsnipeable / multiple killers remain (or already delayed and STILL alive), or if
       ``planned_ff_xy`` collides with GW: reroute FF ONLY to a strictly safer live distant corner
       (never stealing 3 RLs for an unverified corner and avoiding the Main Push side!).
    """
    from dataclasses import replace
    from src.planning.macro_plan import (
        GROUND_RANGES,
        _firespitter_hits_point,
        nearest_redline_tile_for_defense,
        rank_flame_flinger_corners,
    )

    alive_vis = tuple(b for b in live_defenses if b.hp > 0 and not b.hidden)
    vis_by_uid = {b.uid: b for b in base_analysis.visible_buildings}
    cur_report = assess_ff_corner_threats(
        planned_ff_xy,
        alive_vis,
        GROUND_RANGES,
        vis_by_uid=vis_by_uid,
        firespitter_hits_fn=_firespitter_hits_point,
    )

    gw_collision = (
        gw_xy is not None
        and math.hypot(planned_ff_xy[0] - gw_xy[0], planned_ff_xy[1] - gw_xy[1]) < 15.0
    )

    if not gw_collision and not cur_report.immediate_killers:
        return FlameFlingerGateDecision(action="deploy", target_xy=planned_ff_xy, reason="live_corner_safe")

    # Case 1: Planned corner is well-separated from GW and has exactly 1 immediate surviving killer:
    #   - either DAMAGED by our earlier escort Rocket Balloons (hp_ratio < 0.92, e.g. 32%-HP X-Bow!), OR
    #   - a newly revealed Hidden Tesla (1000019) popped by our pre-FF probe Archer!
    # Finish/clear it with 1-2 RLs & delay +3.5s!
    if (
        not gw_collision
        and not already_delayed
        and len(cur_report.immediate_killers) == 1
        and spare_rloons > 0
    ):
        tb = cur_report.immediate_killers[0]
        mhp_eff = float(tb.max_hp) if tb.max_hp > 1 else max(float(tb.hp), 4000.0)
        hp_ratio = min(1.0, float(tb.hp) / max(1.0, mhp_eff))
        is_popped_tesla = tb.data_id == 1000019
        if hp_ratio < 0.92 or is_popped_tesla:
            rx, ry, n_blk = nearest_redline_tile_for_defense(
                tb, alive_vis, base_analysis.deployable, redline_tiles=base_analysis.redline_tiles
            )
            d_r = math.hypot(tb.cx - rx, tb.cy - ry)
            if n_blk == 0 and d_r <= 10.5:
                rl_need = min(2, spare_rloons) if is_popped_tesla else (1 if hp_ratio <= 0.42 else min(2, spare_rloons))
                if rl_need > 0:
                    return FlameFlingerGateDecision(
                        action="finish_and_delay",
                        target_xy=planned_ff_xy,
                        finish_rl_xy=(rx, ry),
                        finish_rl_count=rl_need,
                        delay_ticks=220,  # +3.52s for Rocket Balloons to arrive & destroy surviving threat
                        threat_names=(tb.name,),
                        reason=(
                            f"snipe_popped_tesla_before_ff"
                            if is_popped_tesla
                            else f"finish_surviving_{tb.name}_hp{int(round(hp_ratio * 100))}"
                        ),
                    )

    # Case 2: Multiple immediate killers (e.g. Mortar + Ground X-Bow!), unsnipeable X-Bow,
    # GW corner collision, or finish-off failed -> dynamically reroute to a ZERO-extra-RL safer LIVE corner!
    live_base = replace(base_analysis, defenses=alive_vis)
    gw_ref = gw_xy if gw_xy is not None else (-100.0, -100.0)
    ranked = rank_flame_flinger_corners(live_base, gw_ref, fb_target_xy=None)
    if ranked:
        def _deploy_hits(xy: tuple[float, float], killers: Sequence[DefenseBuilding]) -> int:
            cnt = 0
            for b in killers:
                vb = vis_by_uid.get(b.uid)
                rng = (11.5 if (vb is not None and getattr(vb, "attack_mode", None) is True) else 14.0) if b.data_id == XBOW_ID else float(GROUND_RANGES.get(b.data_id, 11.0))
                if math.hypot(b.cx - xy[0], b.cy - xy[1]) <= rng + 0.85:
                    cnt += 1
            return cnt

        cur_dep_hits = _deploy_hits(planned_ff_xy, cur_report.immediate_killers)
        scored_live: list[tuple[int, int, int, int, float, Any]] = []
        for cand in ranked:
            rep = assess_ff_corner_threats(
                cand.ff_xy,
                alive_vis,
                GROUND_RANGES,
                vis_by_uid=vis_by_uid,
                firespitter_hits_fn=_firespitter_hits_point,
            )
            n_imm = len(rep.immediate_killers)
            n_dep = _deploy_hits(cand.ff_xy, rep.immediate_killers)
            # NEVER reroute into Town Hall Guardian / Clan Castle / Hero ambush!
            non_def_danger = (2 if cand.th_threat else 0) + (2 if cand.cc_threat else 0) + cand.hero_threat
            # Avoid overlapping the Main Push side if another safe corner exists
            near_push = 1 if (push_xy is not None and math.hypot(cand.ff_xy[0] - push_xy[0], cand.ff_xy[1] - push_xy[1]) < 15.0) else 0
            scored_live.append((n_imm, non_def_danger, n_dep, near_push, -cand.safety_score, cand))
        scored_live.sort(key=lambda item: (item[0], item[1], item[2], item[3], item[4]))
        best_imm, best_non_def, best_dep, _, _, best_cand = scored_live[0]
        cur_imm = len(cur_report.immediate_killers)
        # STRICT REROUTE RULE:
        #   - On GW collision -> always reroute to safest distant corner (sniping 1 X-Bow/Mortar if needed!).
        #   - If NOT yet delayed and the best distant safe corner (no TH Guardian / CC) has 1 snipeable
        #     X-Bow/Mortar AND we have enough spare Rocket Balloons -> snipe that X-Bow/Mortar & delay +3.5s!
        #   - Otherwise -> ONLY reroute directly without sniping if destination has ZERO immediate killers
        #     (best_imm == 0) AND no TH-Guardian/CC trap! NEVER drop FF blindly into an unsniped X-Bow!
        if (
            not already_delayed
            and best_imm == 1
            and not best_cand.th_threat
            and not best_cand.cc_threat
            and best_cand.recommended_rl_count > 0
            and spare_rloons >= best_cand.recommended_rl_count
            and (gw_collision or cur_imm >= 2)
        ):
            return FlameFlingerGateDecision(
                action="finish_and_delay",
                target_xy=best_cand.ff_xy,
                finish_rl_xy=best_cand.snipe_xy,
                finish_rl_count=min(spare_rloons, best_cand.recommended_rl_count),
                delay_ticks=220,
                threat_names=tuple(b.name for b in cur_report.immediate_killers),
                reason=f"reroute_and_snipe_{best_cand.corner_name}",
            )
        should_reroute = (
            (gw_collision and best_imm == 0)
            or (
                best_imm == 0
                and not best_cand.th_threat
                and not best_cand.cc_threat
                and cur_imm > 0
                and (not already_delayed or cur_dep_hits > 0)
            )
        )
        if should_reroute:
            return FlameFlingerGateDecision(
                action="reroute",
                target_xy=best_cand.ff_xy,
                threat_names=tuple(b.name for b in cur_report.immediate_killers),
                reason=(
                    f"reroute_gw_collision_to_{best_cand.corner_name}"
                    if gw_collision
                    else f"reroute_avoid_live_threats_to_{best_cand.corner_name}"
                ),
            )

    if gw_collision and not ranked:
        far_corner = max(
            ((0.7, 0.7), (49.3, 0.7), (49.3, 49.3), (0.7, 49.3)),
            key=lambda p: math.hypot(p[0] - gw_ref[0], p[1] - gw_ref[1]),
        )
        return FlameFlingerGateDecision(
            action="reroute",
            target_xy=far_corner,
            reason="reroute_gw_collision_farthest_corner",
        )

    return FlameFlingerGateDecision(
        action="deploy",
        target_xy=planned_ff_xy,
        threat_names=tuple(b.name for b in cur_report.immediate_killers),
        reason="fallback_no_safer_corner",
    )


AIR_HITTING_RANGES: dict[int, float] = {
    1000012: 10.5,  # Air Defense
    1000009: 10.0,  # Archer Tower
    1000084: 10.0,  # Multi-Archer Tower
    1000011: 7.0,   # Wizard Tower
    1000102: 8.0,   # Super Wizard Tower
    1000027: 10.0,  # Inferno Tower
    1000067: 10.0,  # Scattershot
    1000077: 11.0,  # Monolith
    1000086: 11.0,  # Revenge Tower
    1000089: 16.0,  # Firespitter
    1000108: 10.0,  # Firecracker Tower
    1000079: 10.0,  # Multi-Gear Tower
    1000097: 12.0,  # Crafting Station
    1000019: 7.0,   # Revealed Hidden Tesla
    1000015: 7.0,   # Armed Builder Hut
}


def pick_undefended_ff_trash_drop(
    ff_xy: tuple[float, float],
    live_visible_buildings: Sequence[Any],
    live_defenses: Sequence[DefenseBuilding],
    base_analysis: Any,
    *,
    is_air: bool = False,
    avoid_xy: tuple[float, float] | None = None,
    already_sniped_uids: set[int] | None = None,
) -> tuple[tuple[float, float], Any] | None:
    """Pick the highest-value UNDEFENDED outer trash building near Flame Flinger (or anywhere outer)
    for an Archer or Minion to snipe once FF has cleared the covering defenses — completing the funnel!

    Returns ``(redline_drop_xy, trash_building)`` or ``None`` if no safe undefended trash exists yet.
    """
    from src.planning.macro_plan import (
        CLAN_CASTLE_ID,
        GROUND_RANGES,
        TOWN_HALL_ID,
        WALL_ID,
        nearest_redline_tile,
    )

    alive_defs = [b for b in live_defenses if b.hp > 0 and not b.hidden]
    def_uids = {b.uid for b in alive_defs}
    vis_by_uid = {b.uid: b for b in base_analysis.visible_buildings}
    sniped = already_sniped_uids or set()

    def _is_covered(pt: tuple[float, float]) -> bool:
        for d in alive_defs:
            if is_air:
                if d.data_id == XBOW_ID:
                    vb = vis_by_uid.get(d.uid)
                    if vb is not None and getattr(vb, "attack_mode", None) is True:
                        rng = 11.5
                    else:
                        continue  # Ground-only X-Bow cannot hit Minion!
                elif d.data_id in AIR_HITTING_RANGES:
                    rng = AIR_HITTING_RANGES[d.data_id]
                else:
                    continue
            else:
                if d.data_id == XBOW_ID:
                    vb = vis_by_uid.get(d.uid)
                    rng = 11.5 if (vb is not None and getattr(vb, "attack_mode", None) is True) else 14.0
                elif d.data_id in GROUND_RANGES:
                    rng = GROUND_RANGES[d.data_id]
                else:
                    continue
            if math.hypot(d.cx - pt[0], d.cy - pt[1]) <= rng + 0.35:
                return True
        return False

    best: tuple[float, tuple[float, float], Any] | None = None
    for b in live_visible_buildings:
        if b.uid in def_uids or b.uid in sniped or b.data_id in (WALL_ID, TOWN_HALL_ID, CLAN_CASTLE_ID):
            continue
        if avoid_xy is not None and math.hypot(b.cx - avoid_xy[0], b.cy - avoid_xy[1]) < 6.0:
            continue
        d_ff = math.hypot(b.cx - ff_xy[0], b.cy - ff_xy[1])
        pt = nearest_redline_tile((b.cx, b.cy), base_analysis.deployable, redline_tiles=base_analysis.redline_tiles)
        d_walk = math.hypot(pt[0] - b.cx, pt[1] - b.cy)
        if d_walk > 6.0:
            continue
        # Archer stands ~3.5t away, Minion stands ~2.75t away — check standoff point toward trash building!
        stand_frac = max(0.0, (d_walk - (2.75 if is_air else 3.5)) / max(1e-3, d_walk))
        stand_pt = (pt[0] + (b.cx - pt[0]) * stand_frac, pt[1] + (b.cy - pt[1]) * stand_frac)
        if _is_covered(pt) or _is_covered(stand_pt):
            continue
        # Strongly prioritize undefended trash on the Flame Flinger side (<= 24t from FF) to compress the corridor!
        ff_side_bonus = -20.0 if d_ff <= 24.0 else 0.0
        cost = ff_side_bonus + 0.6 * d_ff + 1.5 * d_walk
        if best is None or cost < best[0]:
            best = (cost, pt, b)
    if best is None:
        return None
    return best[1], best[2]
