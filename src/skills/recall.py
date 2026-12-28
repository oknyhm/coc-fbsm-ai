"""Shared closed-loop Grand Warden / Healer / Archer Queen Recall policy.

Single source of truth used identically by ``src/sim/closed_loop_sim.py`` and
``src/collector/live_deployer.py`` — zero duplicated thresholds or phase guards.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from src.sim.battle_state import (
    BattleState,
    nearest_deployable_perimeter_tiles,
    shift_toward_tile,
)

# Unified emergency recall thresholds shared by sim and live (accounts for obs + tap + 54t Recall beam)
# Raised from 0.12 -> 0.34 after live Atrasis audit showed 0.12 left too little margin for the 0.86s Recall beam!
DEFAULT_GW_EMERGENCY_HP_RATIO = 0.34
DEFAULT_GW_BURST_HP_CEILING = 0.56
DEFAULT_GW_BURST_DROP_RATIO = 0.22
DEFAULT_HEALER_EMERGENCY_TOTAL_HP_RATIO = 0.54  # Recall GW + Healers together if surviving Healer HP pool <= 54%!
DEFAULT_EMERGENCY_GW_BIAS_TILES = 0.65
DEFAULT_SCHEDULED_GW_BIAS_TILES = 0.85


@dataclass(frozen=True)
class RecallDecision:
    reason: str  # "gw_low_hp" | "healers_low_total_hp" | "gw_dead_rescue_healers" | "scheduled_gw_anchor" | "scheduled_healers_anchor"
    cast_tile_xy: tuple[float, float]
    healer_only: bool


@dataclass(frozen=True)
class RedeployDecision:
    redeploy_tile_xy: tuple[float, float]
    mode: str  # "live_aq_perimeter" | "aq_deploy_perimeter" | "planned_redeploy" | "hold_for_aq"


def decide_emergency_recall(
    state: BattleState,
    *,
    planned_recall_tile_xy: tuple[float, float] | None = None,
    gw_emergency_hp_ratio: float = DEFAULT_GW_EMERGENCY_HP_RATIO,
    healer_emergency_total_hp_ratio: float = DEFAULT_HEALER_EMERGENCY_TOTAL_HP_RATIO,
    gw_bias_tiles: float = DEFAULT_EMERGENCY_GW_BIAS_TILES,
    fireball_done: bool = True,
    gw_recent_hp_drop: float = 0.0,
    gw_invis_active: bool = False,
) -> RecallDecision | None:
    """Trigger immediate Recall if GW dies (rescue Healers), GW HP is critical, DPS overwhelms Healers,
    OR total Healer HP is low.

    Pre-Fireball phase guard & Invis–Recall mutex live directly here so sim and live behave identically:
      - If GW dies at ANY time, rescue surviving Healers immediately (``healer_only=True``).
      - If GW is currently protected by an active Invisibility spell (``gw_invis_active=True``),
        NEVER double-spend Recall right on top of Invis! Let Healers top GW up during the Invis
        window (only overriding if GW actually dies or drops to extreme splash death ``<= 0.14``).
      - Low-HP / DPS-overload emergency Recall (for GW OR Healers) ONLY fires once ``fireball_done=True``
        so we never abort a pre-Fireball Warden walk early (before Fireball, ``gw_protection`` uses
        spare Invis / Headhunter / Rocket Balloons / Super Minions to keep GW alive).
      - Healers are just as critical as Grand Warden: if total surviving Healer HP drops to
        ``<= healer_emergency_total_hp_ratio`` (with at least 1 alive Healer left to save), immediately
        recall BOTH Grand Warden and Healers together (``healer_only=False``)!
    """
    if state.recall_done or not state.gw_seen_alive:
        return None
    hc = state.healer_centroid_tiles
    if state.gw is None or not state.gw.alive:
        target_xy = hc or state.last_gw_tile_xy or planned_recall_tile_xy
        if target_xy is None:
            return None
        return RecallDecision(
            reason="gw_dead_rescue_healers",
            cast_tile_xy=target_xy,
            healer_only=True,
        )
    # Invis–Recall mutex: if we JUST cloaked GW with Invis, let Healers heal GW under invisibility
    # instead of immediately wasting Recall on top of the Invis spell!
    if gw_invis_active and state.gw.hp_ratio > 0.14:
        return None
    if fireball_done and gw_emergency_hp_ratio > 0.0 and state.gw.hp_ratio <= gw_emergency_hp_ratio:
        cast_xy = shift_toward_tile(
            (state.gw.tile_x, state.gw.tile_y),
            hc or planned_recall_tile_xy,
            gw_bias_tiles,
        )
        return RecallDecision(
            reason="gw_low_hp",
            cast_tile_xy=cast_xy,
            healer_only=False,
        )
    if (
        fireball_done
        and gw_emergency_hp_ratio > 0.0
        and state.gw.hp_ratio <= DEFAULT_GW_BURST_HP_CEILING
        and gw_recent_hp_drop >= DEFAULT_GW_BURST_DROP_RATIO
    ):
        cast_xy = shift_toward_tile(
            (state.gw.tile_x, state.gw.tile_y),
            hc or planned_recall_tile_xy,
            gw_bias_tiles,
        )
        return RecallDecision(
            reason="gw_dps_overload",
            cast_tile_xy=cast_xy,
            healer_only=False,
        )
    if (
        fireball_done
        and healer_emergency_total_hp_ratio > 0.0
        and state.max_healers_seen >= 3
        and len(state.healers) >= 1
        and state.healer_total_hp_ratio <= healer_emergency_total_hp_ratio
    ):
        # Center Recall between GW and Healer centroid (biased slightly toward Healers within 5.0t radius)
        # so BOTH Grand Warden AND surviving Healers are picked up together!
        cast_xy = shift_toward_tile(
            (state.gw.tile_x, state.gw.tile_y),
            hc or planned_recall_tile_xy,
            max(gw_bias_tiles, 2.2),
        )
        return RecallDecision(
            reason="healers_low_total_hp",
            cast_tile_xy=cast_xy,
            healer_only=False,
        )
    return None


def decide_scheduled_recall_anchor(
    state: BattleState,
    planned_recall_tile_xy: tuple[float, float],
    *,
    gw_bias_tiles: float = DEFAULT_SCHEDULED_GW_BIAS_TILES,
) -> RecallDecision:
    """Anchor a scheduled Recall cast onto live GW (or surviving Healers if GW already died)."""
    hc = state.healer_centroid_tiles
    if state.gw is not None and state.gw.alive:
        cast_xy = shift_toward_tile(
            (state.gw.tile_x, state.gw.tile_y),
            hc or planned_recall_tile_xy,
            gw_bias_tiles,
        )
        return RecallDecision(
            reason="scheduled_gw_anchor",
            cast_tile_xy=cast_xy,
            healer_only=False,
        )
    if state.gw_seen_alive and hc is not None:
        return RecallDecision(
            reason="scheduled_healers_anchor",
            cast_tile_xy=hc,
            healer_only=True,
        )
    return RecallDecision(
        reason="scheduled_planned_fallback",
        cast_tile_xy=planned_recall_tile_xy,
        healer_only=False,
    )


def decide_redeploy_xy(
    state: BattleState,
    *,
    healer_only: bool,
    planned_redeploy_tile_xy: tuple[float, float] | None,
    has_planned_aq: bool = True,
    prefer_live_aq: bool = False,
) -> RedeployDecision | None:
    """Choose Recall Redeploy destination.

    User-verified Legend 1 rule:
      - When GW survived (``healer_only=False``, default ``prefer_live_aq=False``): redeploy GW + 5 Healers
        to the planned safe untouched corner (do NOT merge with the 3 main heroes!).
      - When GW died (``healer_only=True``): attach the 5 rescued Healers to live AQ perimeter
        (or hold until AQ deploys).
    """
    if healer_only or prefer_live_aq:
        if state.aq is not None and state.aq.alive:
            return RedeployDecision(
                redeploy_tile_xy=nearest_deployable_perimeter_tiles(state.aq.tile_x, state.aq.tile_y),
                mode="live_aq_perimeter",
            )
        if healer_only and state.last_aq_deploy_tile_xy is not None:
            return RedeployDecision(
                redeploy_tile_xy=nearest_deployable_perimeter_tiles(*state.last_aq_deploy_tile_xy),
                mode="aq_deploy_perimeter",
            )
        if healer_only and has_planned_aq:
            return RedeployDecision(redeploy_tile_xy=(0.0, 0.0), mode="hold_for_aq")
    if planned_redeploy_tile_xy is not None:
        return RedeployDecision(
            redeploy_tile_xy=planned_redeploy_tile_xy,
            mode="planned_redeploy",
        )
    # Safety fallback when healer_only=False and plan had no explicit ct=7760:
    # NEVER leave a recalled Grand Warden trapped inside the Recall card forever!
    # Redeploy to the map corner farthest from live AQ (or GW's recall position).
    ref_xy = (
        (state.aq.tile_x, state.aq.tile_y)
        if (state.aq is not None and state.aq.alive)
        else ((state.gw.tile_x, state.gw.tile_y) if state.gw is not None else (25.0, 25.0))
    )
    corners = ((1.5, 1.5), (48.5, 1.5), (48.5, 48.5), (1.5, 48.5))
    safe_corner = max(corners, key=lambda c: math.hypot(c[0] - ref_xy[0], c[1] - ref_xy[1]))
    return RedeployDecision(
        redeploy_tile_xy=safe_corner,
        mode="fallback_safe_corner",
    )
