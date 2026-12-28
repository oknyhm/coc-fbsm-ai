"""Shared closed-loop Revive Spell (26000098) priority policy. Reserve for Duke below 15% even in the final 30s.

User-verified Legend 1 rule (using ACTUAL remaining battle time, single source of truth;
policy_version="duke_reserve_15pct_v3"):
  - When ``remaining_s > 30.0`` (``remaining_ticks > 1875``): reserve Revive strictly for
    Dragon Duke (28000007), firing promptly once Phoenix invulnerability ends / KO confirmed.
  - When ``remaining_s <= 30.0`` (``remaining_ticks <= 1875``): priority
    ``Dragon Duke > Archer Queen > Barbarian King``.
  - NEVER revive Grand Warden (28000002) at the current stage (high-difficulty micro).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import AbstractSet, Mapping

from src.sim.battle_state import (
    ARCHER_QUEEN_ID,
    BARBARIAN_KING_ID,
    DRAGON_DUKE_ID,
    GRAND_WARDEN_ID,
)

REVIVE_SPELL_ID = 26000098
PHOENIX_PET_ID = 73000004
BATTLE_DURATION_TICKS = 11250
FINAL_WINDOW_REMAINING_TICKS = 1875  # Exact 30.000s (1875 * 0.016s)


@dataclass(frozen=True)
class ReviveDecision:
    hero_id: int
    cast_tile_xy: tuple[float, float]
    reason: str
    remaining_s: float


def compute_remaining_ticks(
    tick: int,
    *,
    battle_deadline_tick: int | None = None,
    first_deploy_tick: int = 0,
) -> int:
    """Compute exact remaining battle ticks from the unified battle clock."""
    deadline = battle_deadline_tick if battle_deadline_tick is not None else (first_deploy_tick + BATTLE_DURATION_TICKS)
    return max(0, int(deadline) - int(tick))


def revive_priority_for_remaining_ticks(
    remaining_ticks: int,
    *,
    alive_healers: int | None = None,
    duke_hp_ratio: float | None = None,
) -> tuple[int, ...]:
    """Reserve for Duke below 15% even in the final window.

    User rule: NEVER revive Grand Warden (28000002) — reviving GW effectively is an
    advanced play out of scope for the current stage. Otherwise:
      - ``remaining_s > 30.0``: Dragon Duke only
      - ``remaining_s <= 30.0``: Dragon Duke > Archer Queen > Barbarian King
    """
    _ = alive_healers
    if remaining_ticks > FINAL_WINDOW_REMAINING_TICKS or (duke_hp_ratio is not None and duke_hp_ratio < 0.15):
        return (DRAGON_DUKE_ID,)
    return (DRAGON_DUKE_ID, ARCHER_QUEEN_ID, BARBARIAN_KING_ID)


def revive_priority_for_tick(
    tick: int,
    *,
    duke_hp_ratio: float | None = None,
    first_deploy_tick: int = 0,
    battle_deadline_tick: int | None = None,
) -> tuple[int, ...]:
    """Return legal hero priority tuple at ``tick`` using actual remaining battle time."""
    rem_t = compute_remaining_ticks(
        tick,
        battle_deadline_tick=battle_deadline_tick,
        first_deploy_tick=first_deploy_tick,
    )
    return revive_priority_for_remaining_ticks(rem_t, duke_hp_ratio=duke_hp_ratio)


def decide_revive_cast(
    tick: int,
    *,
    first_deploy_tick: int = 0,
    battle_deadline_tick: int | None = None,
    down_heroes: Mapping[int, tuple[int, tuple[float, float]]],  # hero_id -> (down_since_tick, last_tile_xy)
    revives_remaining: int,
    phoenix_active_heroes: AbstractSet[int] = frozenset(),
    min_down_ticks: int = 30,  # ~0.48s confirm hero is truly KO'd (after Phoenix ends)
    alive_healers: int | None = None,
    duke_hp_ratio: float | None = None,
) -> ReviveDecision | None:
    """Choose which downed hero (if any) to Revive right now.

    Respects:
      1. Actual remaining battle time (`> 30.0s` strictly Dragon Duke; `<= 30.0s` DD > AQ > BK).
      2. Strictly excludes Grand Warden (28000002) at current stage (`policy_version="duke_reserve_15pct_v3"`).
      3. Active Phoenix invulnerability (`phoenix_active_heroes` are skipped until Phoenix finishes).
      4. Brief KO confirmation (`min_down_ticks`) so Revive fires promptly once truly revivable.
    """
    if revives_remaining <= 0 or not down_heroes:
        return None
    rem_t = compute_remaining_ticks(
        tick,
        battle_deadline_tick=battle_deadline_tick,
        first_deploy_tick=first_deploy_tick,
    )
    rem_s = round(rem_t * 0.016, 3)
    if DRAGON_DUKE_ID in phoenix_active_heroes or DRAGON_DUKE_ID in down_heroes:
        duke_hp_ratio = 0.0
    for hid in revive_priority_for_remaining_ticks(rem_t, alive_healers=alive_healers, duke_hp_ratio=duke_hp_ratio):
        if hid in phoenix_active_heroes:
            continue
        if hid in down_heroes:
            down_t, xy = down_heroes[hid]
            if (tick - down_t) >= min_down_ticks:
                return ReviveDecision(
                    hero_id=hid,
                    cast_tile_xy=xy,
                    reason=f"revive_hero_{hid}_rem{rem_s:.1f}s",
                    remaining_s=rem_s,
                )
    return None
