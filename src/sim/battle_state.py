"""Unified battle state and explicit latency model shared by WSL2 closed-loop sim & live Atrasis."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Sequence

from src.sim.fireball_solver import DefenseBuilding

SUBTILE_SCALE = 512.0
TICK_MS = 16.0  # 62.5 Hz CoC simulation tick

INVIS_SPELL_ID = 26000035
EQ_SPELL_ID = 26000010
RECALL_SPELL_ID = 26000053
RECALL_SLOT_ID = 99000053
GRAND_WARDEN_ID = 28000002
ARCHER_QUEEN_ID = 28000001
DRAGON_DUKE_ID = 28000007
BARBARIAN_KING_ID = 28000000
HEALER_UNIT_ID = 4000007


@dataclass(frozen=True)
class LatencyModel:
    """Explicit observation, decision, and actuation latency in native 62.5 Hz ticks.

    Distinguishes:
      t_state  -> t_obs    (obs_delay_ticks:  e.g. 150ms monitor polling = ~5-9 ticks)
      t_obs    -> t_decide (decide_delay_ticks: solver / gate compute = ~0-2 ticks)
      t_decide -> t_effect (actuation_ticks: card select + tap/pan + server intake = ~4-14 ticks)
    """

    obs_delay_ticks: int = 5
    decide_delay_ticks: int = 1
    tap_delay_ticks: int = 4
    pan_extra_ticks: int = 10

    @property
    def total_reaction_ticks(self) -> int:
        return self.obs_delay_ticks + self.decide_delay_ticks + self.tap_delay_ticks

    @classmethod
    def zero(cls) -> "LatencyModel":
        return cls(0, 0, 0, 0)

    @classmethod
    def empirical_1280x960(cls) -> "LatencyModel":
        """Calibrated from native 1280x960 Atrasis live_deployer measurements."""
        return cls(obs_delay_ticks=5, decide_delay_ticks=1, tap_delay_ticks=4, pan_extra_ticks=10)


@dataclass(frozen=True)
class UnitSnapshot:
    """Live snapshot of an attacker hero or support unit (in tile coordinates)."""

    data_id: int
    tile_x: float
    tile_y: float
    hp_ratio: float
    alive: bool
    vel_tiles_s: tuple[float, float] = (0.0, 0.0)

    @property
    def raw_xy(self) -> tuple[float, float]:
        return (self.tile_x * SUBTILE_SCALE, self.tile_y * SUBTILE_SCALE)


@dataclass
class BattleState:
    """Minimal unified battle state consumed by all shared closed-loop skill policies."""

    tick: int
    gw: UnitSnapshot | None = None
    gw_seen_alive: bool = False
    last_gw_tile_xy: tuple[float, float] | None = None
    aq: UnitSnapshot | None = None
    last_aq_deploy_tile_xy: tuple[float, float] | None = None
    healers: tuple[tuple[float, float], ...] = ()
    healer_hp_ratios: tuple[float, ...] = ()
    max_healers_seen: int = 0
    last_healer_centroid_tiles: tuple[float, float] | None = None
    defenses: tuple[DefenseBuilding, ...] = ()
    deployed_invis: tuple[tuple[float, float, int], ...] = ()  # (cx_tiles, cy_tiles, cast_tick)
    hero_deploy_ticks: dict[int, int] = field(default_factory=dict)
    recall_done: bool = False
    redeploy_done: bool = False
    healer_only_recall: bool = False
    destruction: int = 0
    stars: int = 0

    @property
    def healer_centroid_tiles(self) -> tuple[float, float] | None:
        if self.healers:
            return (
                sum(p[0] for p in self.healers) / len(self.healers),
                sum(p[1] for p in self.healers) / len(self.healers),
            )
        return self.last_healer_centroid_tiles

    @property
    def healer_total_hp_ratio(self) -> float:
        """Total surviving Healer HP normalized by initial deployed Healer count (e.g. 5 Healers = 1.0)."""
        denom = max(1, self.max_healers_seen)
        if self.healer_hp_ratios:
            return sum(max(0.0, min(1.0, r)) for r in self.healer_hp_ratios) / denom
        if self.max_healers_seen > 0:
            return len(self.healers) / denom
        return 1.0


def nearest_deployable_perimeter_tiles(tx: float, ty: float) -> tuple[float, float]:
    """Closest guaranteed-deployable outer border strip point (0.5 / 49.5 tiles)."""
    lo, hi = 0.5, 49.5
    cx = max(lo, min(hi, float(tx)))
    cy = max(lo, min(hi, float(ty)))
    candidates = ((lo, cy), (hi, cy), (cx, lo), (cx, hi))
    return min(candidates, key=lambda p: (p[0] - tx) ** 2 + (p[1] - ty) ** 2)


def clamp_tile_xy(tx: float, ty: float) -> tuple[float, float]:
    return (max(0.0, min(49.998, float(tx))), max(0.0, min(49.998, float(ty))))


def shift_toward_tile(
    origin_xy: tuple[float, float],
    bias_xy: tuple[float, float] | None,
    max_shift_tiles: float,
) -> tuple[float, float]:
    """Move from ``origin_xy`` toward ``bias_xy`` by at most ``max_shift_tiles``."""
    ox, oy = origin_xy
    if bias_xy is None or max_shift_tiles <= 0.0:
        return clamp_tile_xy(ox, oy)
    vx = bias_xy[0] - ox
    vy = bias_xy[1] - oy
    dist = math.hypot(vx, vy)
    if dist <= max_shift_tiles or dist < 1e-6:
        return clamp_tile_xy(bias_xy[0], bias_xy[1])
    sc = max_shift_tiles / dist
    return clamp_tile_xy(ox + vx * sc, oy + vy * sc)
