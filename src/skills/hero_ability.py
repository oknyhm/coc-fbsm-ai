"""Shared hero ability timing guard (prevents dropped post-deploy taps like Dragon Duke)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class HeroAbilityDecision:
    hero_id: int
    safe_tick: int
    delayed_by_guard: bool


def decide_hero_ability_tick(
    hero_id: int,
    target_tick: int,
    hero_deploy_ticks: Mapping[int, int],
    *,
    lead_ticks: int = 3,
    min_post_deploy_ticks: int = 10,
) -> HeroAbilityDecision:
    """Ensure no hero ability fires before the server finishes spawning the hero."""
    raw_fire = max(0, int(target_tick) - max(0, int(lead_ticks)))
    dep_t = hero_deploy_ticks.get(hero_id)
    if dep_t is not None:
        guard_t = int(dep_t) + max(1, int(min_post_deploy_ticks))
        if guard_t > raw_fire:
            return HeroAbilityDecision(hero_id=hero_id, safe_tick=guard_t, delayed_by_guard=True)
    return HeroAbilityDecision(hero_id=hero_id, safe_tick=raw_fire, delayed_by_guard=False)
