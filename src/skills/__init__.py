"""Shared closed-loop tactical skill policies used identically by WSL2 sim and live Atrasis."""
from src.skills.fireball import (
    FireballGateDecision,
    FireballInvisDecision,
    decide_fireball_gate,
    decide_max_margin_invis,
    find_alive_outer_blockers,
    infer_intended_fireball_target,
)
from src.skills.hero_ability import HeroAbilityDecision, decide_hero_ability_tick
from src.skills.recall import (
    DEFAULT_EMERGENCY_GW_BIAS_TILES,
    DEFAULT_GW_EMERGENCY_HP_RATIO,
    DEFAULT_HEALER_EMERGENCY_TOTAL_HP_RATIO,
    DEFAULT_SCHEDULED_GW_BIAS_TILES,
    RecallDecision,
    RedeployDecision,
    decide_emergency_recall,
    decide_redeploy_xy,
    decide_scheduled_recall_anchor,
)
from src.skills.revive import (
    FINAL_WINDOW_REMAINING_TICKS,
    PHOENIX_PET_ID,
    REVIVE_SPELL_ID,
    ReviveDecision,
    compute_remaining_ticks,
    decide_revive_cast,
    revive_priority_for_remaining_ticks,
    revive_priority_for_tick,
)
from src.skills.support_spells import (
    FREEZE_SPELL_ID,
    GUARDIAN_UNIT_IDS,
    ICE_BLOCK_SPELL_ID,
    POISON_SPELL_ID,
    TOTEM_SPELL_ID,
    TOTEM_UNIT_ID,
    SupportSpellDecision,
    decide_freeze_cast,
    decide_ice_block_cast,
    decide_poison_cast,
    decide_totem_cast,
    is_poison_priority_defender,
)

# Explicit parity matrix documenting wiring status across WSL2 sim & live Atrasis!
SKILL_PARITY_MATRIX: dict[str, dict[str, bool | str]] = {
    "fireball_invis_and_gate": {
        "closed_loop_sim": True,
        "live_deployer": True,
        "shared_fn": "src.skills.fireball.{decide_max_margin_invis,decide_fireball_gate}",
    },
    "recall_emergency_and_anchor": {
        "closed_loop_sim": True,
        "live_deployer": True,
        "shared_fn": "src.skills.recall.{decide_emergency_recall,decide_scheduled_recall_anchor,decide_redeploy_xy}",
    },
    "hero_post_deploy_ability_guard": {
        "closed_loop_sim": True,
        "live_deployer": True,
        "shared_fn": "src.skills.hero_ability.decide_hero_ability_tick",
    },
    "revive_remaining_time_and_phoenix": {
        "closed_loop_sim": True,
        "live_deployer": False,  # Wired in online_attack.py live revive loop; pending live_deployer.py integration
        "online_attack": True,
        "shared_fn": "src.skills.revive.decide_revive_cast",
    },
    "support_spells_poison_freeze": {
        "closed_loop_sim": True,
        "live_deployer": False,  # Sim-active; pending live enemy-actor/defense stream wiring in live_deployer.py
        "shared_fn": "src.skills.support_spells.{decide_poison_cast,decide_freeze_cast,decide_ice_block_cast}",
    },
}

__all__ = [
    "DEFAULT_EMERGENCY_GW_BIAS_TILES",
    "DEFAULT_GW_EMERGENCY_HP_RATIO",
    "DEFAULT_HEALER_EMERGENCY_TOTAL_HP_RATIO",
    "DEFAULT_SCHEDULED_GW_BIAS_TILES",
    "FINAL_WINDOW_REMAINING_TICKS",
    "FREEZE_SPELL_ID",
    "FireballGateDecision",
    "FireballInvisDecision",
    "GUARDIAN_UNIT_IDS",
    "HeroAbilityDecision",
    "ICE_BLOCK_SPELL_ID",
    "PHOENIX_PET_ID",
    "POISON_SPELL_ID",
    "TOTEM_SPELL_ID",
    "TOTEM_UNIT_ID",
    "REVIVE_SPELL_ID",
    "RecallDecision",
    "RedeployDecision",
    "ReviveDecision",
    "SKILL_PARITY_MATRIX",
    "SupportSpellDecision",
    "compute_remaining_ticks",
    "decide_emergency_recall",
    "decide_fireball_gate",
    "decide_freeze_cast",
    "decide_hero_ability_tick",
    "decide_ice_block_cast",
    "decide_max_margin_invis",
    "decide_poison_cast",
    "decide_totem_cast",
    "decide_redeploy_xy",
    "decide_revive_cast",
    "decide_scheduled_recall_anchor",
    "find_alive_outer_blockers",
    "infer_intended_fireball_target",
    "is_poison_priority_defender",
    "revive_priority_for_remaining_ticks",
    "revive_priority_for_tick",
]
