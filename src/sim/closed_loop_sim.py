"""Event-driven closed-loop battle simulator sharing exact skill policies with live_deployer.py.

Features:
  1. Uses the exact shared decision functions in ``src/skills/{fireball,recall,hero_ability}.py``
     on unified ``BattleState``.
  2. Event-driven adaptive stepping (fast-forwards between commands; tightens to 4t in Fireball
     window & 6t when GW HP < 60%; 28t in safe GW walk; zero polling once closed-loop phases end).
  3. Explicit ``LatencyModel`` separating ``t_state -> t_obs -> t_decide -> t_effect`` so sim
     closed-loop policies cannot cheat with impossible zero-latency reactions.
  4. Independent ablation flags (``enable_fireball``, ``enable_recall``, ``enable_hero_guard``)
     for clean P3 open-loop vs closed-loop skill attribution.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, replace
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
    BattleState,
    LatencyModel,
    UnitSnapshot,
)
from src.sim.fireball_solver import (
    FIREBALL_RADIUS,
    HIDDEN_TESLA_ID,
    INVIS_ACTIVE_TICKS,
    INVIS_DEPLOY_TICKS,
    INVIS_RADIUS,
    DefenseBuilding,
    extract_defenses_from_level,
    load_building_specs,
)
from src.sim.noise_model import ExecutionNoiseInjector, NoiseProfile, apply_noise_profile, guard_action_ticks
from src.sim.offline_pool import AlignedReplayPool
from src.sim.sim_audit import (
    BATTLE_DURATION_TICKS,
    DEPLOY_CMD_TYPES,
    LIVE_STEP_LEGACY_CAP,
    LIVE_STEP_MAX_TICKS,
    CommandAuditRecord,
    classify_battle_clock,
    classify_failure_mode,
    extract_first_cmd_and_deploy_ticks,
    parse_command_receipts,
    summarize_command_audit,
)
from src.skills.fireball import (
    compute_single_blocker_invis_xy,
    decide_fireball_gate,
    decide_max_margin_invis,
    find_alive_outer_blockers,
    infer_intended_fireball_target,
    reselect_live_fireball_target,
)
from src.skills.flame_flinger import decide_flame_flinger_gate, pick_undefended_ff_trash_drop
from src.skills.gw_protection import (
    HEADHUNTER_ID,
    ROCKET_LOON_ID,
    SUPER_MINION_ID,
    decide_gw_protection,
)
from src.skills.hero_ability import decide_hero_ability_tick
from src.skills.recall import (
    DEFAULT_GW_EMERGENCY_HP_RATIO,
    DEFAULT_HEALER_EMERGENCY_TOTAL_HP_RATIO,
    decide_emergency_recall,
    decide_redeploy_xy,
    decide_scheduled_recall_anchor,
)
from src.skills.revive import PHOENIX_PET_ID, REVIVE_SPELL_ID, decide_revive_cast
from src.skills.support_spells import (
    FREEZE_SPELL_ID,
    GUARDIAN_UNIT_IDS,
    ICE_BLOCK_SPELL_ID,
    POISON_SPELL_ID,
    TOTEM_SPELL_ID,
    decide_freeze_cast,
    decide_ice_block_cast,
    decide_poison_cast,
    warden_can_survive_poison,
    decide_totem_cast,
)

from src.skills.warden_intercept import ARM_TICKS, WardenIntercept
from src.skills import garrison_budget as budget

STATIC_PRE_CMDS = {7130, 8040}
RECALL_EFFECT_TICKS = 54  # Verified native libg.so: cast -> vanish = +54 ticks (864 ms)


def _available_invisibility(capacity, planned, released, reserved):
    """Count one shared reserve. A scheduled cast is committed until the battle ends."""
    return max(0, capacity - planned + released - reserved)


@dataclass(frozen=True)
class ClosedLoopConfig:
    enable_fireball: bool = True
    enable_recall: bool = True
    enable_hero_guard: bool = True
    enable_revive: bool = False  # Opt-in dynamic Revive when plan doesn't hard-code Revive
    enable_support_spells: bool = False  # Opt-in closed-loop Totem / Poison / Freeze
    enable_snipe_reaim: bool = True  # Live t_push Giant Arrow + Rocket Backpack + 3x EQ re-aim against surviving buildings
    enable_gw_protection: bool = True  # Active GW walk protection (HH / RL / SM / spare Invis)
    enable_ff_gate: bool = True  # Pre-Flame-Flinger live threat gate (finish low-HP X-Bow/Mortar or reroute)
    enable_gw_escort_binding: bool = True  # Cancel/redirect gw_flank escorts when GW is already recalled or dead
    enable_jit_aq_reaim: bool = True  # Just-in-time AQ Giant Arrow anchor verification right before AQ deploys (incl. revealed Teslas)
    enable_fireball_retarget: bool = True  # Retarget / wait out target cloak / emergency blocker Invis instead of blind Fireball whiff
    gw_emergency_hp_ratio: float = DEFAULT_GW_EMERGENCY_HP_RATIO  # Unified 34% default with live_deployer.py
    healer_emergency_total_hp_ratio: float = DEFAULT_HEALER_EMERGENCY_TOTAL_HP_RATIO  # Recall GW+Healers if Healer pool <= 52%
    recall_gw_bias_tiles: float = 0.85
    max_outer_clear_wait_ticks: int = 530  # ~8.5s
    max_fireball_gate_wait_ticks: int = 75  # ~1.2s
    latency: LatencyModel = LatencyModel.empirical_1280x960()
    eval_mode: str = "unified_180s"  # "unified_180s" (default: 180s from confirmed first deploy + 64t settle) | "replay_repro" (keep original doc end_tick)
    inject_cc_spell_metadata: bool = True  # Add donated 'dl' (+ Revive hero actor 't') for alliance_units spells
    audit_cc_effects: bool = False  # Opt-in spellFrames/hero-revive physical verification on CC spell casts
    disabled_spell_ids: tuple[int, ...] = ()  # Optional spell IDs to skip dynamically (e.g. (26000109,) if army omits Ice Block)
    enable_garrison_intercept: bool = False  # experimental, requires enable_support_spells
    garrison_freeze_fallback: bool = True  # ablate the rescue without removing the push spell
    budget_garrison: bool = False
    save_landing_invis: bool = False
    hunter_screen: bool = False
    screen_with_furnace: bool = False
    delay_screen_furnace: bool = False
    focus_push_balloons: bool = False
    avoid_flinger_spirits: bool = False
    robust_arrow: bool = False
    flank_recall: bool = False
    finish_hall: bool = False
    queen_step_st: tuple[int,int] = (0,0)
    flank_lead_ticks: int = 1520
    # Historical P4.11.5 counterfactual only. A low HP hall never authorizes
    # sacrificing the Queen/Duke/Earthquake combo in the normal planner.
    benchmark_arrow_finish_limit: int = 0
    arrow_repair_only: bool = True
    preserve_fireball_intent: bool = False
    enable_aq_wall_breakers: bool = False
    gate_aq_wb_by_guardian: bool = False
    enable_smasher_counterplay: bool = False
    enable_dynamic_wizard_cleanup: bool = False
    wizard_precise: bool = True
    wizard_safe_grid: bool = True
    wizard_gate: str = "hall_or_110"
    wizard_shadow: bool = False
    review_tactics: tuple[str,...] = ()

    @classmethod
    def open_loop(cls) -> "ClosedLoopConfig":
        return cls(
            enable_fireball=False,
            enable_recall=False,
            enable_hero_guard=False,
            enable_revive=False,
            enable_support_spells=False,
            enable_snipe_reaim=False,
            enable_gw_protection=False,
            enable_ff_gate=False,
            enable_gw_escort_binding=False,
            enable_jit_aq_reaim=False,
            enable_fireball_retarget=False,
            latency=LatencyModel.zero(),
        )


def _sync_defenses_from_frame(
    base_defs: Sequence[DefenseBuilding],
    frame: Any,
    *,
    revealed_tesla_uids: set[int] | None = None,
) -> tuple[DefenseBuilding, ...]:
    if not isinstance(frame, dict) or "buildings" not in frame:
        return tuple(base_defs)
    by_id = {int(r["id"]): int(round(float(r.get("hp", 0)))) for r in frame["buildings"] if isinstance(r, dict)}
    mhp_by_id = {int(r["id"]): int(round(float(r.get("maxHp", 0)))) for r in frame["buildings"] if isinstance(r, dict) and r.get("maxHp")}
    rev = revealed_tesla_uids or set()
    return tuple(
        DefenseBuilding(
            b.uid, b.data_id, b.name, b.x, b.y, b.width, b.height,
            hp=by_id.get(b.uid, 0),
            max_hp=max(b.max_hp, mhp_by_id.get(b.uid, b.max_hp)),
            hidden=(False if (b.hidden and b.uid in rev) else b.hidden),
        )
        for b in base_defs
    )


def _extract_actors_into_state(
    state: BattleState,
    res: Mapping[str, Any],
    *,
    prev_gw: tuple[int, float, float] | None,
) -> tuple[int, float, float] | None:
    af = res.get("actorFrame")
    avf = res.get("actorVisualFrame")
    if not (isinstance(af, list) and len(af) >= 2 and isinstance(avf, list) and len(avf) >= 2):
        return prev_gw
    allies = {int(r[0]) for r in avf[1] if int(r[1]) == 0}
    gw_snap: UnitSnapshot | None = None
    aq_snap: UnitSnapshot | None = None
    healers: list[tuple[float, float]] = []
    healer_hps: list[float] = []
    cur_tick = int(state.tick)

    for row in af[1]:
        aid = int(row[0])
        if aid not in allies:
            continue
        did = int(row[1])
        tx = float(row[2]) / SUBTILE_SCALE
        ty = float(row[3]) / SUBTILE_SCALE
        hp = float(row[4])
        mhp = max(1.0, float(row[5])) if len(row) > 5 else max(1.0, hp)
        alive = hp > 0.0
        if did == GRAND_WARDEN_ID:
            vel = (0.0, 0.0)
            if alive and prev_gw is not None and cur_tick > prev_gw[0]:
                dt_s = (cur_tick - prev_gw[0]) * 0.016
                vx = (tx - prev_gw[1]) / dt_s
                vy = (ty - prev_gw[2]) / dt_s
                spd = math.hypot(vx, vy)
                if spd > 6.0:
                    vx *= 6.0 / spd
                    vy *= 6.0 / spd
                vel = (vx, vy)
            gw_snap = UnitSnapshot(did, tx, ty, hp / mhp if alive else 0.0, alive, vel)
            if alive:
                state.gw_seen_alive = True
                state.last_gw_tile_xy = (tx, ty)
                prev_gw = (cur_tick, tx, ty)
        elif did == ARCHER_QUEEN_ID:
            aq_snap = UnitSnapshot(did, tx, ty, hp / mhp if alive else 0.0, alive)
        elif did == HEALER_UNIT_ID and alive:
            healers.append((tx, ty))
            healer_hps.append(hp / mhp)

    state.gw = gw_snap
    state.aq = aq_snap
    state.healers = tuple(healers)
    state.healer_hp_ratios = tuple(healer_hps)
    if len(healers) > state.max_healers_seen:
        state.max_healers_seen = len(healers)
    if healers:
        state.last_healer_centroid_tiles = (
            sum(p[0] for p in healers) / len(healers),
            sum(p[1] for p in healers) / len(healers),
        )
    return prev_gw


def run_closed_loop_sim(
    pool: AlignedReplayPool,
    doc: Mapping[str, Any],
    *,
    cfg: ClosedLoopConfig | None = None,
    noise_profile: NoiseProfile | None = None,
    noise_seed: int = 0,
    paired_trial: Any = None,
) -> dict[str, Any]:
    """Simulate ``doc`` in WSL2 ``AlignedReplayPool`` using event-driven shared closed-loop skills.

    When ``noise_profile`` is provided (P4.5-3 single-point execution noise), execution jitter
    is applied ONCE at the final command emission boundary to BOTH planned and dynamically
    generated / rewritten closed-loop commands — avoiding both missed noise and double noise.
    """
    cfg = cfg or ClosedLoopConfig()
    raw_cmds = list(doc.get("cmd") or [])
    static_cmds = [copy.deepcopy(e) for e in raw_cmds if int(e.get("ct", 0)) in STATIC_PRE_CMDS]
    plan_cmds = [
        copy.deepcopy(e)
        for e in raw_cmds
        if int(e.get("ct", 0)) not in STATIC_PRE_CMDS and int(e.get("ct", 0)) != 7871
        and isinstance(e.get("c", {}).get("base"), Mapping) and "t" in e["c"]["base"]
    ]
    plan_cmds.sort(key=lambda e: int(e["c"]["base"]["t"]))

    first_cmd_t, planned_first_dep_t = extract_first_cmd_and_deploy_ticks(plan_cmds)
    first_dep_init_t = planned_first_dep_t
    if cfg.eval_mode == "replay_repro":
        # Preserve original replay timeline & end_tick verbatim (e.g. Replay6 11250 vs 11676!)
        end_tick = min(LIVE_STEP_MAX_TICKS, int(doc.get("end_tick", LIVE_STEP_LEGACY_CAP)))
    else:
        # P4.9-1 unified_180s: allocate full 180s (11250t) from first deploy + 64t settle buffer!
        end_tick = min(LIVE_STEP_MAX_TICKS, (planned_first_dep_t or 0) + BATTLE_DURATION_TICKS + 64)

    # Pure open-loop fast path (single native call, zero stepping overhead)
    if not (
        cfg.enable_fireball
        or cfg.enable_recall
        or cfg.enable_hero_guard
        or cfg.enable_revive
        or cfg.enable_support_spells
        or cfg.enable_ff_gate
        or cfg.enable_gw_escort_binding
        or cfg.enable_jit_aq_reaim
        or cfg.enable_dynamic_wizard_cleanup
    ):
        d_ol = copy.deepcopy(dict(doc))
        d_ol["cmd"] = static_cmds + plan_cmds
        sched_first_dep_ol = planned_first_dep_t
        if noise_profile is not None and noise_profile.name != "exact":
            d_ol = apply_noise_profile(d_ol, noise_profile, seed=noise_seed)
            first_cmd_t, sched_first_dep_ol = extract_first_cmd_and_deploy_ticks(d_ol["cmd"])
        if cfg.eval_mode == "replay_repro":
            ol_end = int(doc.get("end_tick", LIVE_STEP_LEGACY_CAP))
        else:
            ol_end = min(LIVE_STEP_MAX_TICKS, (sched_first_dep_ol or 0) + BATTLE_DURATION_TICKS + 64)
        d_ol["end_tick"] = ol_end
        runtime_err: str | None = None
        try:
            r = pool.run(d_ol)
        except Exception as exc:
            r = {"stars": 0, "destruction": 0, "endTick": ol_end, "finalTick": 0, "contextFinished": False, "scoreFinalized": False}
            runtime_err = f"{type(exc).__name__}: {exc}"
        clock = classify_battle_clock(
            r,
            mode=cfg.eval_mode,
            first_cmd_tick=first_cmd_t,
            first_deploy_tick=sched_first_dep_ol,
            requested_end_tick=ol_end,
            runtime_error=runtime_err,
            planned_first_deploy_tick=planned_first_dep_t,
            scheduled_first_deploy_tick=sched_first_dep_ol,
            effective_first_deploy_tick=sched_first_dep_ol,
        )
        r["step_calls"] = 1
        r["closed_loop_events"] = []
        r["end_tick_limit"] = ol_end
        r["remaining_ticks"] = clock.remaining_ticks
        r["battle_clock"] = clock.to_dict()
        r["end_reason"] = clock.end_reason
        r["is_final_score"] = clock.is_final_score
        r["eligible_for_training"] = clock.eligible_for_training
        r["is_valid_label"] = clock.is_valid_label
        r["pending_commands"] = clock.pending_commands
        st_ol = int(r.get("stars", 0))
        ds_ol = int(r.get("destruction", 0))
        th_dead_ol = (st_ol >= 2) or (st_ol == 1 and ds_ol < 50)
        r["th_destroyed"] = th_dead_ol
        r["th_destroyed_tick"] = None
        r["failure_mode"] = classify_failure_mode(stars=st_ol, destruction=ds_ol, end_reason=clock.end_reason, th_destroyed=th_dead_ol)
        r["command_audit"] = {"total_dispatched": len(plan_cmds), "receipt_counts": {}, "effect_counts": {}, "cc_spells": [], "anomaly_count": 1 if runtime_err else 0, "anomalies": [{"error": runtime_err}] if runtime_err else []}
        return r

    # Pre-index Fireball, Invis, Recall, AQ metadata from planned schedule
    specs = load_building_specs()
    base_defs = tuple(extract_defenses_from_level(doc["level"], specs=specs))

    fb_idx = next((i for i, e in enumerate(plan_cmds) if e["ct"] == 7060 and e["c"].get("d") == GRAND_WARDEN_ID), None)
    fb_plan_t = int(plan_cmds[fb_idx]["c"]["base"]["t"]) if fb_idx is not None else -1
    gw_dep_cmd = next((e for e in plan_cmds if e["ct"] == 7731 and e["c"].get("d") == GRAND_WARDEN_ID), None)
    gw_dep_t = int(gw_dep_cmd["c"]["base"]["t"]) if gw_dep_cmd is not None else -1
    gw_dep_xy = (
        (float(gw_dep_cmd["c"]["x"]) / SUBTILE_SCALE, float(gw_dep_cmd["c"]["y"]) / SUBTILE_SCALE)
        if gw_dep_cmd is not None and "x" in gw_dep_cmd["c"]
        else None
    )
    # Exclude GW-landing-protection Invis (cast directly on GW's drop tile <= 2.2t away)
    # from Fireball blocker-Invis indices so the blocker solver never moves or cancels it!
    pre_fb_invis_idxs = (
        [
            i for i, e in enumerate(plan_cmds)
            if i < fb_idx
            and e["ct"] == 7495
            and e["c"].get("d") == INVIS_SPELL_ID
            and not (
                gw_dep_xy is not None
                and "x" in e["c"]
                and "y" in e["c"]
                and math.hypot(
                    float(e["c"]["x"]) / SUBTILE_SCALE - gw_dep_xy[0],
                    float(e["c"]["y"]) / SUBTILE_SCALE - gw_dep_xy[1],
                ) <= 2.2
            )
        ]
        if fb_idx is not None
        else []
    )
    pre_fb_landing_invis_idxs = (
        [
            i for i, e in enumerate(plan_cmds)
            if i < fb_idx
            and e["ct"] == 7495
            and e["c"].get("d") == INVIS_SPELL_ID
            and i not in pre_fb_invis_idxs
        ]
        if fb_idx is not None
        else []
    )
    pre_fb_eq_idxs = (
        [
            i for i, e in enumerate(plan_cmds)
            if i < fb_idx and e["ct"] == 7495 and e["c"].get("d") == EQ_SPELL_ID
        ]
        if fb_idx is not None
        else []
    )
    pre_fb_eq_tiles = (
        [
            (float(e["c"]["x"]) / SUBTILE_SCALE, float(e["c"]["y"]) / SUBTILE_SCALE)
            for i, e in enumerate(plan_cmds)
            if i < fb_idx and e["ct"] == 7495 and e["c"].get("d") == EQ_SPELL_ID
        ]
        if fb_idx is not None
        else []
    )
    planned_invis_tiles = [
        (float(plan_cmds[i]["c"]["x"]) / SUBTILE_SCALE, float(plan_cmds[i]["c"]["y"]) / SUBTILE_SCALE)
        for i in pre_fb_invis_idxs
    ]
    recall_cmd = next((e for e in plan_cmds if e["ct"] == 7495 and e["c"].get("d") == RECALL_SPELL_ID), None)
    redeploy_cmd = next((e for e in plan_cmds if e["ct"] == 7760), None)
    has_recall = recall_cmd is not None
    planned_recall_xy = (
        (float(recall_cmd["c"]["x"]) / SUBTILE_SCALE, float(recall_cmd["c"]["y"]) / SUBTILE_SCALE)
        if recall_cmd is not None
        else None
    )
    planned_redeploy_xy = (
        (float(redeploy_cmd["c"]["x"]) / SUBTILE_SCALE, float(redeploy_cmd["c"]["y"]) / SUBTILE_SCALE)
        if redeploy_cmd is not None
        else None
    )
    has_planned_aq = any(e["ct"] == 7731 and e["c"].get("d") == ARCHER_QUEEN_ID for e in plan_cmds)
    has_planned_revive = any(e["ct"] == 7495 and e["c"].get("d") == REVIVE_SPELL_ID for e in plan_cmds)
    atk_doc = doc.get("attacker") or {}
    total_revives = (
        sum(int(r.get("cnt", 0)) for r in (atk_doc.get("spells") or []) if int(r.get("id", 0)) == REVIVE_SPELL_ID)
        + sum(int(r.get("cnt", 0)) for r in (atk_doc.get("alliance_units") or []) if int(r.get("id", 0)) == REVIVE_SPELL_ID)
    )
    use_dynamic_revive = bool(cfg.enable_revive and total_revives > 0 and not has_planned_revive)
    revives_left = total_revives if use_dynamic_revive else 0
    first_dep_t = first_dep_init_t if first_dep_init_t is not None else 0
    battle_deadline_t = first_dep_t + BATTLE_DURATION_TICKS
    phoenix_hero_ids: set[int] = {
        int(p["f"]) for p in (atk_doc.get("pets") or [])
        if isinstance(p, Mapping) and int(p.get("s", 0)) == PHOENIX_PET_ID and "f" in p
    }
    phoenix_active_heroes: set[int] = set()
    tracked_hero_xy: dict[int, tuple[float, float]] = {}
    tracked_hero_actor_id: dict[int, int] = {}
    down_heroes: dict[int, tuple[int, tuple[float, float]]] = {}
    revived_heroes: set[int] = set()
    disabled_spells = set(cfg.disabled_spell_ids)

    # Track owned vs donated (alliance_units) spell inventory & donated levels ('dl') separately!
    owned_spell_inv: dict[int, int] = {}
    for r in atk_doc.get("spells") or []:
        sid_r = int(r.get("id", 0))
        owned_spell_inv[sid_r] = owned_spell_inv.get(sid_r, 0) + int(r.get("cnt", 0))
    cc_spell_inv: dict[int, int] = {}
    cc_spell_lvl: dict[int, int] = {}
    for r in atk_doc.get("alliance_units") or []:
        sid_r = int(r.get("id", 0))
        if 26000000 <= sid_r < 27000000:
            cc_spell_inv[sid_r] = cc_spell_inv.get(sid_r, 0) + int(r.get("cnt", 0))
            if "lvl" in r and r["lvl"] is not None:
                cc_spell_lvl[sid_r] = int(r["lvl"])

    def _spell_inv(sid: int) -> int:
        return owned_spell_inv.get(sid, 0) + cc_spell_inv.get(sid, 0)

    def _make_spell_payload(now_t: int, sid: int, tx: float, ty: float, *, hero_target_id: int | None = None) -> tuple[dict[str, Any], bool]:
        """Build ct=7495 payload, attaching donated 'dl' (+ Revive 't') when drawing from alliance_units."""
        cx_s = max(0.1, min(49.9, float(tx)))
        cy_s = max(0.1, min(49.9, float(ty)))
        c_dict: dict[str, Any] = {
            "base": {"t": now_t},
            "d": sid,
            "x": int(round(cx_s * SUBTILE_SCALE)),
            "y": int(round(cy_s * SUBTILE_SCALE)),
        }
        is_cc = (owned_spell_inv.get(sid, 0) <= 0 and cc_spell_inv.get(sid, 0) > 0)
        if is_cc and cfg.inject_cc_spell_metadata:
            if sid in cc_spell_lvl:
                c_dict["dl"] = cc_spell_lvl[sid]
            if hero_target_id is not None:
                c_dict["t"] = int(hero_target_id)
        return {"ct": 7495, "c": c_dict}, is_cc

    def _has_planned_spell(sid: int) -> bool:
        return any(e["ct"] == 7495 and e["c"].get("d") == sid for e in plan_cmds)

    totem_left = (
        _spell_inv(TOTEM_SPELL_ID)
        if (cfg.enable_support_spells and TOTEM_SPELL_ID not in disabled_spells and not _has_planned_spell(TOTEM_SPELL_ID))
        else 0
    )
    ice_block_left = (
        _spell_inv(ICE_BLOCK_SPELL_ID)
        if (cfg.enable_support_spells and ICE_BLOCK_SPELL_ID not in disabled_spells and not _has_planned_spell(ICE_BLOCK_SPELL_ID))
        else 0
    )
    poison_left = (
        _spell_inv(POISON_SPELL_ID)
        if (cfg.enable_support_spells and POISON_SPELL_ID not in disabled_spells and not _has_planned_spell(POISON_SPELL_ID))
        else 0
    )
    freeze_left = (
        _spell_inv(FREEZE_SPELL_ID)
        if (cfg.enable_support_spells and FREEZE_SPELL_ID not in disabled_spells and not _has_planned_spell(FREEZE_SPELL_ID))
        else 0
    )
    live_heroes: dict[int, UnitSnapshot] = {}
    live_enemies: list[tuple[int, float, float, int]] = []
    intercept = WardenIntercept() if cfg.enable_support_spells and cfg.enable_garrison_intercept else None
    reserved_slots = {sid: [i for i,e in enumerate(plan_cmds)
                            if e["ct"] == 7495 and e["c"].get("d")==sid]
                      for sid in (POISON_SPELL_ID, FREEZE_SPELL_ID)}
    intercept_pending = set()
    fb_fired_at = None
    screened_until = -1
    screen_used = False
    screen_allies = []
    last_hold_reason = None
    ff_actor_id = None
    zone_checks = {}
    main_push_started = False
    last_buildings_tick = -9999
    live_all_bldg_hp: dict[int, int] = {}
    dd_dash_until_tick = -1
    totem_freeze_stagger_until = -1
    smasher_poison_cast = False
    wizards_left = (
        sum(int(r.get("cnt", 0)) for r in (atk_doc.get("units") or []) if int(r.get("id", 0)) == 4000006)
        - sum(1 for e in plan_cmds if int(e.get("ct", 0)) == 7962 and int((e.get("c") or {}).get("d", 0)) == 4000006)
    ) if cfg.enable_dynamic_wizard_cleanup else 0
    wizard_steps = None
    if wizards_left > 0:
        from src.sim.wizard_steps import WizardSteps
        wizard_steps = WizardSteps(wizards_left, cfg, noise_profile, noise_seed,
                                   doc["level"].get("buildings", ()))

    cc_lured = False
    cancelled_orig_idxs: set[int] = set()
    gw_hp_hist: list[tuple[int, float]] = []
    gw_prot_redline: tuple[tuple[float, float], ...] = ()
    if cfg.enable_gw_protection:
        from src.planning.macro_plan import build_deployable_grid, extract_redline_tiles
        gw_prot_redline = extract_redline_tiles(build_deployable_grid(doc["level"]))
    gw_prot_hh_cd_until = -1
    gw_prot_hh_deploy_tick = -9999
    gw_prot_hh_seen_alive = False
    gw_prot_invis_cd_until = -1
    gw_prot_unit_cd_until = -1
    ff_first_alive_tick: int | None = None
    ff_last_alive_tick: int | None = None
    total_invis_cap = _spell_inv(INVIS_SPELL_ID)
    planned_invis_total = sum(1 for e in plan_cmds if e["ct"] == 7495 and e["c"].get("d") == INVIS_SPELL_ID)
    # One reservation ledger for the fireball gate, GW and AQ. A scheduled
    # dynamic cast already consumes a slot even if it is still in transit.
    reserved_extra_invis = 0
    saved_landing = set()
    emitted_orig_idxs: set[int] = set()

    def free_invis() -> int:
        released = (
            sum(ix in cancelled_orig_idxs and ix not in emitted_orig_idxs for ix in pre_fb_invis_idxs)
            + len(saved_landing)
        )
        return _available_invisibility(total_invis_cap, planned_invis_total, released, reserved_extra_invis)

    # Pre-index t_push snipe wave (DD + AQ + post-Fireball Core EQs) for live re-aiming!
    dd_dep_idx = next((i for i, e in enumerate(plan_cmds) if e["ct"] == 7731 and e["c"].get("d") == DRAGON_DUKE_ID), None)
    aq_dep_idx = next((i for i, e in enumerate(plan_cmds) if e["ct"] == 7731 and e["c"].get("d") == ARCHER_QUEEN_ID), None)
    post_fb_eq_idxs = [
        i for i, e in enumerate(plan_cmds)
        if e["ct"] == 7495 and e["c"].get("d") == EQ_SPELL_ID
        and (fb_plan_t < 0 or int(e["c"]["base"]["t"]) > fb_plan_t + 300)
    ]
    snipe_wave_idxs = [x for x in (dd_dep_idx, aq_dep_idx, *(post_fb_eq_idxs[:1])) if x is not None]
    snipe_trigger_idx: int | None = (
        min(snipe_wave_idxs, key=lambda idx: int(plan_cmds[idx]["c"]["base"]["t"]))
        if (cfg.enable_snipe_reaim and dd_dep_idx is not None and aq_dep_idx is not None and post_fb_eq_idxs)
        else None
    )
    snipe_reaim_done = (snipe_trigger_idx is None)
    snipe_need_refresh = False

    # Phase-coupling metadata & Fog-of-War revealed Hidden Tesla tracker
    raw_phase_meta = doc.get("_phase_meta") or {}
    phase_roles: dict[int, str] = {
        int(k): str(v) for k, v in (raw_phase_meta.get("roles") or {}).items()
    }
    phase_push_center_xy: tuple[float, float] | None = (
        (float(raw_phase_meta["push_center_xy"][0]), float(raw_phase_meta["push_center_xy"][1]))
        if isinstance(raw_phase_meta.get("push_center_xy"), (list, tuple)) and len(raw_phase_meta["push_center_xy"]) == 2
        else None
    )
    t_push_plan_t = int(
        raw_phase_meta.get("t_push_tick")
        or (int(plan_cmds[dd_dep_idx]["c"]["base"]["t"]) if dd_dep_idx is not None else -1)
    )
    ff_dep_idx = next(
        (i for i, e in enumerate(plan_cmds) if e["ct"] == 7962 and e["c"].get("d") == 4000091),
        None,
    )
    ff_plan_t = int(plan_cmds[ff_dep_idx]["c"]["base"]["t"]) if ff_dep_idx is not None else -1
    ff_probe_idxs = [i for i, r in phase_roles.items() if r == "ff_trap_probe"]
    ff_trash_idxs = {i for i, r in phase_roles.items() if r == "ff_trash_snipe"}
    ff_snipe_idxs = {i for i, r in phase_roles.items() if r == "ff_snipe_rloon"}
    ff_trash_sniped_uids: set[int] = set()
    ff_trash_deferred: set[int] = set()
    ff_actual_xy: tuple[float, float] | None = (
        (float(raw_phase_meta["ff_xy"][0]), float(raw_phase_meta["ff_xy"][1]))
        if isinstance(raw_phase_meta.get("ff_xy"), (list, tuple)) and len(raw_phase_meta["ff_xy"]) == 2
        else None
    )
    phase_aq_anchor_xy: tuple[float, float] | None = (
        (float(raw_phase_meta["aq_anchor_xy"][0]), float(raw_phase_meta["aq_anchor_xy"][1]))
        if isinstance(raw_phase_meta.get("aq_anchor_xy"), (list, tuple)) and len(raw_phase_meta["aq_anchor_xy"]) == 2
        else None
    )
    ff_gate_done = (ff_dep_idx is None) or (not cfg.enable_ff_gate) or (paired_trial is not None)
    ff_need_refresh = False
    ff_delayed_once = False
    ff_waited_inflight = False
    ff_emitted = False
    ff_waiting_furnace = False
    ff_furnace_need_refresh = False
    ff_furnace_hold_start: int | None = None
    ff_furnace_poison_zones: list[tuple[int, tuple[float, float], float]] = []
    last_actors_tick = -9999
    last_early_rl_tick = -9999
    ff_live_xy: tuple[float, float] | None = None
    ff_rescued_tesla_uids: set[int] = set()
    ff_tesla_rescue_cd_until = 0
    gw_invis_grace_until = -9999
    aq_jit_done = (aq_dep_idx is None) or (not cfg.enable_jit_aq_reaim) or (paired_trial is not None)
    aq_jit_need_refresh = False
    gw_escort_deferred_idxs: set[int] = set()
    fb_emergency_invis_used = False

    # Hidden Teslas are strictly fog-of-war hidden until physically revealed (damaged / ally within 6.5t / >=51% destruction)!
    from src.planning.macro_plan import (
        BARCHER_SQUAD_ID,
        FURNACE_ID,
        VisibleBuilding,
        analyze_base as _analyze_base_cached,
    )
    has_level_buildings = bool((doc.get("level") or {}).get("buildings"))
    base_an_cache: Any = None

    def _get_base_an() -> Any:
        nonlocal base_an_cache
        if base_an_cache is None:
            base_an_cache = _analyze_base_cached(doc["level"], include_fireball_candidates=False,
                                                 route_aware="route" in cfg.review_tactics)
        return base_an_cache

    hidden_tesla_meta: dict[int, VisibleBuilding] = {}
    for b_idx_t, b_raw in enumerate((doc.get("level") or {}).get("buildings") or []):
        if int(b_raw.get("data", 0)) == HIDDEN_TESLA_ID:
            t_uid = int(b_raw.get("id", 500000000 + b_idx_t))
            bx_t, by_t = float(b_raw.get("x", 0)), float(b_raw.get("y", 0))
            hidden_tesla_meta[t_uid] = VisibleBuilding(
                HIDDEN_TESLA_ID, "Hidden Tesla", bx_t + 1.0, by_t + 1.0, 1.0, uid=t_uid
            )
    revealed_tesla_uids: set[int] = set()
    tesla_max_hp: dict[int, int] = {}

    def _live_targetable_buildings(base_an_obj: Any) -> list[VisibleBuilding]:
        vis = [vb for vb in base_an_obj.visible_buildings if live_all_bldg_hp.get(vb.uid, 0) > 0]
        for t_uid, tb_obj in hidden_tesla_meta.items():
            if t_uid in revealed_tesla_uids and live_all_bldg_hp.get(t_uid, 0) > 0:
                vis.append(tb_obj)
        return vis

    def _is_gw_flank_escort(o_idx: int, cmd_ct: int, cmd_did: Any, cmd_obj: Mapping[str, Any]) -> bool:
        role = phase_roles.get(o_idx)
        if role in ("gw_flank_sm", "gw_flank_barcher", "gw_flank_furnace"):
            return True
        if role:
            return False
        if (
            not phase_roles
            and fb_done
            and cmd_ct == 7962
            and cmd_did in (SUPER_MINION_ID, BARCHER_SQUAD_ID, FURNACE_ID)
            and gw_dep_xy is not None
            and "x" in cmd_obj["c"]
            and "y" in cmd_obj["c"]
            and (t_push_plan_t < 0 or int(cmd_obj["c"]["base"]["t"]) < t_push_plan_t)
        ):
            cx_u = float(cmd_obj["c"]["x"]) / SUBTILE_SCALE
            cy_u = float(cmd_obj["c"]["y"]) / SUBTILE_SCALE
            return math.hypot(cx_u - gw_dep_xy[0], cy_u - gw_dep_xy[1]) <= 18.0
        return False

    # P4.5-3 single-point execution noise injector (timing applied once on queue/dynamic schedule;
    # tap + camera-drift XY applied ONCE at final emission boundary for EVERY planned & dynamic cmd!)
    noise_inj = (
        ExecutionNoiseInjector(noise_profile, seed=noise_seed)
        if (noise_profile is not None and noise_profile.name != "exact")
        else None
    )

    # Mutable queue of (exec_tick, orig_idx, cmd_dict, planned_tick)
    queue: list[list[Any]] = []
    for i, e in enumerate(plan_cmds):
        pt0 = int(e["c"]["base"]["t"])
        dt0 = noise_inj.sample_tick_offset() if noise_inj is not None else 0
        t_sched = max(1, pt0 + dt0)
        queue.append([t_sched, i, e, pt0])
    timing_events = []
    if noise_inj is not None or cfg.enable_hero_guard:
        serial = noise_inj is not None and noise_inj.profile.name == "calibrated"
        for row, safe in zip(queue, guard_action_ticks(plan_cmds, [q[0] for q in queue], serial=serial)):
            if safe != row[0]:
                timing_events.append(dict(event="dependency_guard", tick=safe, raw_tick=row[0],
                                          index=row[1], data=row[2]["c"].get("d")))
                row[0] = safe
    queue.sort(key=lambda x: x[0])
    scheduled_first_dep_t: int | None = planned_first_dep_t
    if queue:
        first_cmd_t = queue[0][0]
        scheduled_first_dep_t = next(
            (item[0] for item in queue if int(item[2].get("ct", 0)) in DEPLOY_CMD_TYPES),
            queue[0][0],
        )
        first_dep_t = scheduled_first_dep_t
        battle_deadline_t = first_dep_t + BATTLE_DURATION_TICKS
    # Reserve the native session independently of the logical clock. The first
    # attempted drop can be rejected. Do not move later commands to the deadline.
    unified = cfg.eval_mode != "replay_repro"
    if unified:
        end_tick = LIVE_STEP_MAX_TICKS
    uncertain_drop: int | None = None
    expired = 0
    submitted_first_dep_t: int | None = None
    confirmed_first_dep_t: int | None = None
    first_obs_dep_t: int | None = None
    clock_start_evidence: str = "unconfirmed"
    q_ptr = 0
    time_shift = 0  # Applied to remaining planned commands when outer-clear wait delays Fireball!

    state = BattleState(tick=0, defenses=base_defs)
    obs_history: list[tuple[int, BattleState]] = []  # For explicit obs_delay_ticks modeling
    prev_gw: tuple[int, float, float] | None = None

    fb_target: DefenseBuilding | None = None
    fb_solved = False
    fb_done = (fb_idx is None) or (not cfg.enable_fireball)
    outer_wait_start: int | None = None
    fb_gate_wait_start: int | None = None
    deployed_invis: list[tuple[float, float, int]] = []
    emitted_blocker_invis_ticks: list[int] = []
    emitted_landing_invis_ticks: list[int] = []
    emitted_post_fb_invis_ticks: list[int] = []
    fb_intended_uid_init: int | None = None
    fb_intended_name_init: str | None = None
    fb_gate_actual_uid: int | None = None
    fb_gate_actual_name: str | None = None
    wb_probe_emitted = 0
    wb_aq_emitted = 0
    wb_legacy_bk_emitted = 0
    aq_wb_breach_events: list[tuple[int, float, float, set[int]]] = []  # (tick, bx, by, intact_wall_ids_nearby)
    aq_wb_emitted_orig_idxs: set[int] = set()
    smasher_cast_records: list[dict[str, Any]] = []

    pending_dynamic_cmds: list[tuple[int, dict[str, Any], str, bool]] = []  # (effect_tick, cmd, tag, is_cc_spell)
    pending_redeploy_for_aq = False
    recall_cast_tick: int | None = None
    actual_redeploy_xy: tuple[float, float] | None = None
    recall_support_deferred: set[int] = set()
    cl_events: list[dict[str, Any]] = timing_events
    all_executed_cmds: list[dict[str, Any]] = []
    audit_records: list[CommandAuditRecord] = []
    pending_revive_audits: list[tuple[int, int, set[int]]] = []  # (record_idx, check_after_tick, heroes_before)
    next_cmd_id = 1
    batch_idx = 0
    first_100_range: tuple[int, int] | None = None
    th_destroyed_tick: int | None = None
    last_alive_allies: int | None = None
    runtime_err_msg: str | None = None
    step_calls = 0

    def _observed_state(now_tick: int) -> BattleState:
        """Return delayed state snapshot reflecting ``cfg.latency.obs_delay_ticks``."""
        d = cfg.latency.obs_delay_ticks
        if d <= 0 or not obs_history:
            return state
        target_obs_t = now_tick - d
        for ht, hs in reversed(obs_history):
            if ht <= target_obs_t:
                return hs
        return obs_history[0][1]

    def _schedule_dynamic(
        now_tick: int,
        cmd: dict[str, Any],
        tag: str,
        *,
        with_pan: bool = False,
        is_cc_spell: bool = False,
    ) -> int:
        dt_dyn = noise_inj.sample_tick_offset() if noise_inj is not None else 0
        if paired_trial is not None:
            dt_dyn = paired_trial.dynamic_offset(cmd, dt_dyn)
        eff_t = now_tick + cfg.latency.decide_delay_ticks + cfg.latency.tap_delay_ticks + (cfg.latency.pan_extra_ticks if with_pan else 0) + dt_dyn
        eff_t = max(now_tick, eff_t)
        if not unified:
            eff_t = min(end_tick - 1, eff_t)
        cmd_copy = copy.deepcopy(cmd)
        cmd_copy["c"]["base"]["t"] = eff_t
        pending_dynamic_cmds.append((eff_t, cmd_copy, tag, is_cc_spell))
        pending_dynamic_cmds.sort(key=lambda x: x[0])
        return eff_t

    session_doc = copy.deepcopy(dict(doc))
    session_doc.pop("_phase_meta", None)
    lane = session_doc.pop("_lane_support", None)
    support = None
    if lane:
        from src.planning.macro_plan import DRUID_ID, analyze_base, snap_to_deployable
        from src.skills.lane_support import LaneSupport
        lane["walls"] = [b for b in doc["level"]["buildings"] if b["data"] == 1000010]
        lane["roles"] = phase_roles
        support = LaneSupport(lane, analyze_base(doc["level"], include_fireball_candidates=False),
                              doc["attacker"], plan_cmds, cancelled_orig_idxs)
        support.focus_push = cfg.focus_push_balloons
    review = set(cfg.review_tactics) if lane and paired_trial is None else set()
    from src.sim.garrison import detect_guardian
    scouted_guardian = detect_guardian(doc.get("level") or {}) if has_level_buildings else "unknown"
    late_cover = "late_cover" in review and not pre_fb_invis_idxs and cfg.enable_fireball
    reserve_decoy = ("reserve_decoy" in review and cfg.enable_smasher_counterplay
                     and scouted_guardian == "smasher")
    aq_wb_gated_off = bool(
        cfg.enable_aq_wall_breakers
        and cfg.gate_aq_wb_by_guardian
        and scouted_guardian == "smasher"
    )
    aq_wb_active = bool(
        cfg.enable_aq_wall_breakers
        and lane
        and paired_trial is None
        and not aq_wb_gated_off
    )
    if aq_wb_gated_off and lane and paired_trial is None:
        cl_events.append({"tick": 0, "event": "aq_wb_gated_off_smasher", "guardian": scouted_guardian})
    if review or aq_wb_active:
        from src.skills import review_tactics as tactics
        if "wall" in review or aq_wb_active:
            tactics.prepare_breakers(queue, phase_roles, cancelled_orig_idxs)
    ice_drops = []
    push_history = {}
    hero_targets = {}
    ff_safety_checks = 0
    ff_attempted = set()
    from src.skills import tactical_support as ts
    from src.skills import p41111_support as p11
    if "squad_early" in review or "squad_late" in review:
        p11.reschedule_squad(queue,phase_roles,-188 if "squad_early" in review else 188)
    chain = bool({"cc_archers","cc_mixed"} & review)
    chain_xy = None
    chain_step = 0
    last_bait = last_spawn = -1000
    check_ff = "ff_safe" in review
    check_barch = "barch_route" in review
    tower_watch = ts.Locks(_get_base_an()) if {"single_lock","reserve_only","break_only","reserve_near"} & review else None
    cc_center = _get_base_an().cc_xy if chain or "cc_pull" in review else None
    check_cc = bool(cc_center and min(*cc_center,50-cc_center[0],50-cc_center[1]) <= 11)
    pull_tick = None
    retried_pull = False
    cc_seen = {}
    cc_support = []
    ff_held_since = None
    last_squad = None
    trail = {}
    # Benchmark-only controls. Normal searches retain the versioned policy.
    parts = None
    if paired_trial is not None:
        parts = paired_trial.parts
        if parts:
            from src.planning.macro_plan import DRUID_ID, snap_to_deployable
            support = paired_trial.prepare(doc, plan_cmds, queue, cancelled_orig_idxs)
            lane = True
    use_druids = lane and (parts is None or "druid" in parts)
    use_balloon = lane and (parts is None or "balloon" in parts)
    use_pull = lane and (parts is None or "pull" in parts)
    use_poison = lane and (parts is None or "poison" in parts)
    session_doc["cmd"] = static_cmds
    session_doc["end_tick"] = end_tick

    def _reschedule_recall_support(redeploy_t: int, redeploy_xy: tuple[float, float] | None) -> None:
        """Align still-queued, uncancelled recall_furnace / recall_sm to ACTUAL Recall Redeploy time & XY.

        Never re-emits or double-deploys units already borrowed & cancelled by gw_protection / ff_tesla_rescue!
        """
        if not cfg.enable_gw_escort_binding or paired_trial is not None or state.healer_only_recall or redeploy_xy is None:
            return
        rx_s, ry_s = redeploy_xy
        if has_level_buildings:
            from src.planning.macro_plan import snap_to_deployable as _snap_dep
            rx_s, ry_s = _snap_dep(rx_s, ry_s, _get_base_an().deployable)
        moved = False
        for item in queue[q_ptr:]:
            oidx_r = item[1]
            if oidx_r in cancelled_orig_idxs:
                continue
            r_role = phase_roles.get(oidx_r)
            if r_role in ("recall_furnace", "recall_sm"):
                offset_t = 150 if r_role == "recall_furnace" else 310
                target_t = redeploy_t + offset_t
                item[2] = copy.deepcopy(item[2])
                item[2]["c"]["x"] = int(round(rx_s * SUBTILE_SCALE))
                item[2]["c"]["y"] = int(round(ry_s * SUBTILE_SCALE))
                item[0] = target_t - time_shift
                moved = True
                cl_events.append({
                    "tick": redeploy_t,
                    "event": f"rescheduled_{r_role}",
                    "to_tick": target_t,
                    "xy": [round(rx_s, 2), round(ry_s, 2)],
                })
        if moved:
            queue[q_ptr:] = sorted(queue[q_ptr:], key=lambda x: x[0])

    last_res: dict[str, Any] = {"stars": 0, "destruction": 0, "endTick": 0}
    with pool.session(session_doc) as sess:
        now = 0
        while now < end_tick:
            # Only observation/settlement may run past the actual deadline.
            if unified and confirmed_first_dep_t is not None and now > battle_deadline_t:
                expired += len(pending_dynamic_cmds) + len(queue) - q_ptr
                pending_dynamic_cmds.clear()
                q_ptr = len(queue)
            # 1. Gather commands firing at `now`
            emit_cmds: list[dict[str, Any]] = []
            emit_tags: list[str] = []
            source_ids = []
            emit_cc_flags: list[bool] = []

            # 1a. Dynamic commands scheduled to take effect at `now`
            while pending_dynamic_cmds and pending_dynamic_cmds[0][0] <= now:
                eff_t, dcmd, tag, is_cc = pending_dynamic_cmds.pop(0)
                dcmd["c"]["base"]["t"] = now
                emit_cmds.append(dcmd)
                emit_tags.append(tag)
                source_ids.append(None)
                emit_cc_flags.append(is_cc)
                if tag == "recall_cast":
                    recall_cast_tick = now
                    state.recall_done = True
                elif tag == "recall_redeploy":
                    state.redeploy_done = True
                    if "x" in dcmd["c"] and "y" in dcmd["c"]:
                        actual_redeploy_xy = (
                            float(dcmd["c"]["x"]) / SUBTILE_SCALE,
                            float(dcmd["c"]["y"]) / SUBTILE_SCALE,
                        )
                    _reschedule_recall_support(now, actual_redeploy_xy)
                cl_events.append({"tick": now, "event": tag, "cmd_id": next_cmd_id + len(emit_cmds) - 1})

            # 1b. Planned commands due at `now` (subject to closed-loop intercepts!)
            while q_ptr < len(queue):
                sched_t = queue[q_ptr][0] + time_shift
                if sched_t > now:
                    break
                _, orig_idx, cmd, _planned_t0 = queue[q_ptr]
                if orig_idx in cancelled_orig_idxs:
                    q_ptr += 1
                    continue
                ct = int(cmd["ct"])
                did = cmd["c"].get("d")
                if (
                    "hold_wb" in review
                    and phase_roles.get(orig_idx) == "bk_wb"
                    and ct == 7962
                    and did == 4000004
                ):
                    cl_events.append(dict(tick=now, event="bk_wb_held"))
                    q_ptr += 1
                    continue
                if (
                    ("wall" in review or aq_wb_active)
                    and phase_roles.get(orig_idx) == "bk_wb"
                    and ct == 7962
                    and did == 4000004
                ):
                    if aq_wb_active and lane is not None:
                        live_walls = [
                            (float(w["x"]) + 0.5, float(w["y"]) + 0.5)
                            for w in (lane.get("walls") or ())
                            if live_all_bldg_hp.get(int(w["id"]), 1.0) > 0.0
                        ]
                        breach = tactics.select_aq_wall_breach(
                            live_heroes, ice_drops, live_walls, state.defenses,
                            _get_base_an().th_xy, support.base.deployable,
                        )
                        if breach is None:
                            cl_events.append(dict(tick=now, event="aq_wb_skipped_open_path"))
                            q_ptr += 1
                            continue
                    else:
                        breach = tactics.breaker_xy(live_heroes, ice_drops, support.base.deployable)
                    if breach:
                        cmd = copy.deepcopy(cmd)
                        cmd["c"].update(x=round(breach[0] * 512), y=round(breach[1] * 512))
                        aq_wb_emitted_orig_idxs.add(orig_idx)
                        if lane is not None:
                            intact_ws = [
                                (int(w["id"]), float(w["x"]) + 0.5, float(w["y"]) + 0.5)
                                for w in (lane.get("walls") or ())
                                if live_all_bldg_hp.get(int(w["id"]), 1.0) > 0.0
                            ]
                            if intact_ws:
                                _, w0x, w0y = min(intact_ws, key=lambda w: math.hypot(w[1] - breach[0], w[2] - breach[1]))
                                if math.hypot(w0x - breach[0], w0y - breach[1]) <= 9.0:
                                    nearby_intact = {
                                        wid for wid, wx, wy in intact_ws
                                        if math.hypot(wx - w0x, wy - w0y) <= 3.5
                                    }
                                    aq_wb_breach_events.append((now, w0x, w0y, nearby_intact))
                        cl_events.append(dict(tick=now, event="wall_for_ice_queen", xy=breach))
                if (cfg.save_landing_invis and gw_dep_xy and ct==7495 and did==INVIS_SPELL_ID
                        and orig_idx not in pre_fb_invis_idxs and "x" in cmd["c"]
                        and -12<=gw_dep_t-_planned_t0<=90
                        and math.dist(gw_dep_xy,(cmd["c"]["x"]/512,cmd["c"]["y"]/512))<=2.2
                        and budget.safe_landing(gw_dep_xy,_get_base_an(),live_enemies)):
                    saved_landing.add(orig_idx)
                    cancelled_orig_idxs.add(orig_idx)
                    cl_events.append(dict(tick=now,event="saved_landing_invis",slot=orig_idx))
                    q_ptr+=1
                    continue
                if ct == 7060 and did not in state.hero_deploy_ticks:
                    pending = next((r for r in queue[q_ptr+1:] if r[1] not in cancelled_orig_idxs
                                    and r[2]["ct"] == 7731 and r[2]["c"].get("d") == did), None)
                    if pending is None:
                        cl_events.append(dict(event="missing_deploy", tick=now, hero=did))
                        q_ptr += 1
                    else:
                        queue[q_ptr][0] = pending[0] + 10
                        queue[q_ptr:] = sorted(queue[q_ptr:], key=lambda r: r[0])
                    continue

                # CRITICAL GUARD: If GW died (or was recalled) BEFORE Fireball, abort pre-FB Invis/EQ/Fireball
                # immediately so we NEVER waste Invis/EQ on empty ground, and free those Invis spells for AQ!
                if (
                    not fb_done
                    and fb_idx is not None
                    and (orig_idx in pre_fb_invis_idxs or orig_idx in pre_fb_eq_idxs or orig_idx == fb_idx)
                    and (state.healer_only_recall or state.recall_done or (state.gw_seen_alive and (state.gw is None or not state.gw.alive)))
                ):
                    for ix in pre_fb_invis_idxs:
                        if ix not in emitted_orig_idxs:
                            cancelled_orig_idxs.add(ix)
                    for ix in pre_fb_eq_idxs:
                        if ix not in emitted_orig_idxs:
                            cancelled_orig_idxs.add(ix)
                    cancelled_orig_idxs.add(fb_idx)
                    fb_done = True
                    fb_solved = True
                    cl_events.append({"tick": now, "event": "fireball_sequence_aborted_gw_dead"})
                    q_ptr += 1
                    continue

                # Skip scheduled Recall / Redeploy if already handled by closed-loop Recall
                if cfg.enable_recall and ct == 7495 and did == RECALL_SPELL_ID and state.recall_done:
                    q_ptr += 1
                    continue
                if cfg.enable_recall and ct == 7760 and (state.redeploy_done or pending_redeploy_for_aq):
                    q_ptr += 1
                    continue

                # Phase-Coupling Hook A: Bind GW flank escorts (Super Minions / Barcher Squad / RL / Furnace)
                # to GW's LIVE state so we NEVER drop troops into an empty corner after GW is recalled/dead!
                if (
                    cfg.enable_gw_escort_binding
                    and paired_trial is None
                    and _is_gw_flank_escort(orig_idx, ct, did, cmd)
                    and (
                        state.recall_done
                        or state.healer_only_recall
                        or (state.gw_seen_alive and (state.gw is None or not state.gw.alive))
                    )
                ):
                    from src.planning.macro_plan import snap_to_deployable as _snap_dep
                    b_an_esc = _get_base_an() if has_level_buildings else None
                    # Always prefer deferring abandoned-GW escorts (SM/Barcher/Furnace) to support
                    # the Main Push right after AQ shoots Giant Arrow, instead of dumping them into
                    # GW's empty corner or an isolated safe recall corner!
                    if t_push_plan_t > 0 and now < t_push_plan_t + 190 and orig_idx not in gw_escort_deferred_idxs:
                        push_pt = phase_push_center_xy or state.last_aq_deploy_tile_xy
                        if push_pt is None and aq_dep_idx is not None:
                            aq_q_it = next((it for it in queue[q_ptr:] if it[1] == aq_dep_idx), None)
                            if aq_q_it is not None:
                                push_pt = (
                                    float(aq_q_it[2]["c"]["x"]) / SUBTILE_SCALE,
                                    float(aq_q_it[2]["c"]["y"]) / SUBTILE_SCALE,
                                )
                        if push_pt is not None:
                            if b_an_esc is not None:
                                push_pt = _snap_dep(push_pt[0], push_pt[1], b_an_esc.deployable)
                            queue[q_ptr][2] = copy.deepcopy(cmd)
                            queue[q_ptr][2]["c"]["x"] = int(round(push_pt[0] * SUBTILE_SCALE))
                            queue[q_ptr][2]["c"]["y"] = int(round(push_pt[1] * SUBTILE_SCALE))
                        gw_escort_deferred_idxs.add(orig_idx)
                        queue[q_ptr][0] = (t_push_plan_t + 190) - time_shift
                        queue[q_ptr:] = sorted(queue[q_ptr:], key=lambda x: x[0])
                        cl_events.append({
                            "tick": now,
                            "event": "gw_escort_redirected",
                            "mode": "deferred_to_push",
                            "unit": int(did),
                            "to_tick": t_push_plan_t + 190,
                        })
                        break
                    else:
                        push_pt = state.last_aq_deploy_tile_xy or phase_push_center_xy
                        if push_pt is None and state.redeploy_done and state.gw is not None and state.gw.alive:
                            push_pt = (state.gw.tile_x, state.gw.tile_y)
                        if push_pt is not None:
                            if b_an_esc is not None:
                                push_pt = _snap_dep(push_pt[0], push_pt[1], b_an_esc.deployable)
                            cmd = copy.deepcopy(cmd)
                            cmd["c"]["x"] = int(round(push_pt[0] * SUBTILE_SCALE))
                            cmd["c"]["y"] = int(round(push_pt[1] * SUBTILE_SCALE))
                            cl_events.append({
                                "tick": now,
                                "event": "gw_escort_redirected",
                                "mode": "redirected_to_push",
                                "unit": int(did),
                                "xy": [round(push_pt[0], 2), round(push_pt[1], 2)],
                            })

                # Phase-Coupling Hook A2: Bind `recall_furnace` & `recall_sm` (gm_v3) directly to
                # GW's LIVE Recall redeploy corner (if GW was emergency-recalled early, deploy right
                # after GW lands; if GW died without safe-corner redeploy, redirect to push flank)!
                if (
                    cfg.enable_gw_escort_binding
                    and paired_trial is None
                    and phase_roles.get(orig_idx) in ("recall_furnace", "recall_sm")
                ):
                    from src.planning.macro_plan import snap_to_deployable as _snap_dep
                    b_an_rec = _get_base_an() if has_level_buildings else None
                    if actual_redeploy_xy is not None and not state.healer_only_recall:
                        rx_r, ry_r = actual_redeploy_xy
                        if b_an_rec is not None:
                            rx_r, ry_r = _snap_dep(rx_r, ry_r, b_an_rec.deployable)
                        cmd = copy.deepcopy(cmd)
                        cmd["c"]["x"] = int(round(rx_r * SUBTILE_SCALE))
                        cmd["c"]["y"] = int(round(ry_r * SUBTILE_SCALE))
                    elif state.healer_only_recall or (state.gw_seen_alive and not state.recall_done and (state.gw is None or not state.gw.alive)):
                        # GW died before Recall -> redirect to main push flank
                        pt_fb = state.last_aq_deploy_tile_xy or phase_push_center_xy
                        if pt_fb is not None:
                            if b_an_rec is not None:
                                pt_fb = _snap_dep(pt_fb[0], pt_fb[1], b_an_rec.deployable)
                            cmd = copy.deepcopy(cmd)
                            cmd["c"]["x"] = int(round(pt_fb[0] * SUBTILE_SCALE))
                            cmd["c"]["y"] = int(round(pt_fb[1] * SUBTILE_SCALE))

                if (cfg.finish_hall and lane and paired_trial is None and main_push_started
                        and phase_roles.get(orig_idx) == "recall_furnace" and did == FURNACE_ID
                        and now - last_buildings_tick <= 48):
                    from src.skills.push_resilience import furnace_finish
                    spot = furnace_finish(support.base, _live_targetable_buildings(support.base),
                                          live_all_bldg_hp, live_enemies)
                    if spot:
                        cmd = copy.deepcopy(cmd)
                        cmd["c"].update(x=round(spot[0]*SUBTILE_SCALE), y=round(spot[1]*SUBTILE_SCALE))
                        cl_events.append(dict(event="furnace_finish", tick=now, xy=spot))

                # Phase-Coupling Hook A3: Bind `late_cleanup_barcher` (Barcher #2 in gm_v3) to our LIVE
                # pushing hero group (BK / AQ / DD, fallback recalled GW) so it NEVER drops alone on
                # an un-tanked far edge and feeds for free!
                if (
                    cfg.enable_gw_escort_binding
                    and paired_trial is None
                    and phase_roles.get(orig_idx) == "late_cleanup_barcher"
                    and has_level_buildings
                ):
                    from src.planning.macro_plan import snap_to_deployable as _snap_dep
                    hero_ref: UnitSnapshot | None = None
                    for hid_ref in (BARBARIAN_KING_ID, ARCHER_QUEEN_ID, DRAGON_DUKE_ID, GRAND_WARDEN_ID):
                        hu = live_heroes.get(hid_ref)
                        if hu is not None and hu.alive:
                            hero_ref = hu
                            break
                    if hero_ref is not None:
                        b_an_bc = _get_base_an()
                        bx_c, by_c = _snap_dep(hero_ref.tile_x, hero_ref.tile_y, b_an_bc.deployable)
                        if check_barch:
                            route_pick = ts.flank(b_an_bc, live_heroes, (ARCHER_QUEEN_ID, DRAGON_DUKE_ID),
                                                  trail, hero_targets, _live_targetable_buildings(b_an_bc),
                                                  (bx_c,by_c), last_squad)
                            if route_pick:
                                _, (bx_c,by_c), route_uid = route_pick
                                cl_events.append(dict(event="tac_flank", tick=now, xy=[bx_c,by_c],
                                                      target=route_uid, previous=last_squad))
                        cmd = copy.deepcopy(cmd)
                        cmd["c"]["x"] = int(round(bx_c * SUBTILE_SCALE))
                        cmd["c"]["y"] = int(round(by_c * SUBTILE_SCALE))
                        cl_events.append({
                            "tick": now,
                            "event": "late_barcher_hero_bind",
                            "hero": int(hero_ref.data_id),
                            "xy": [round(bx_c, 2), round(by_c, 2)],
                        })

                # Pre-Flame-Flinger Enemy Furnace/Firemite Gate:
                # If a defending Furnace (4000151) or any enemy Firemite (4000152) is alive anywhere on
                # the map, hold Flame Flinger deployment until BOTH counts drop to 0 (Poison handles the
                # Furnace body proactively so FF deploys safely into a clear map).
                if (
                    cfg.avoid_flinger_spirits
                    and paired_trial is None
                    and ff_dep_idx is not None
                    and orig_idx == ff_dep_idx
                ):
                    if (now - last_actors_tick) > 12:
                        ff_furnace_need_refresh = True
                        break
                    ff_furnace_need_refresh = False
                    if budget.has_enemy_furnace_or_spirits(live_enemies):
                        if ff_furnace_hold_start is None:
                            ff_furnace_hold_start = now
                            cl_events.append({
                                "tick": now,
                                "event": "ff_hold_furnace_spirits",
                                "ovens": sum(1 for d_e, *_ in live_enemies if d_e == budget.OVEN),
                                "spirits": sum(1 for d_e, *_ in live_enemies if d_e == budget.SPIRIT),
                            })
                        if (now - ff_furnace_hold_start) < 1800 and now < (end_tick - 1800):
                            ff_waiting_furnace = True
                            next_check_t = now + 16
                            queue[q_ptr][0] = next_check_t - time_shift
                            for it_p in queue[q_ptr + 1:]:
                                if it_p[1] in ff_probe_idxs:
                                    it_p[0] = max(it_p[0], (next_check_t + 240) - time_shift)
                                elif it_p[1] in ff_trash_idxs:
                                    it_p[0] = max(it_p[0], (next_check_t + 320) - time_shift)
                            queue[q_ptr:] = sorted(queue[q_ptr:], key=lambda x: x[0])
                            continue
                        cl_events.append({
                            "tick": now,
                            "event": "ff_hold_furnace_timeout",
                            "waited_ticks": now - ff_furnace_hold_start,
                        })
                        ff_waiting_furnace = False
                    elif ff_waiting_furnace:
                        ff_waiting_furnace = False
                        cl_events.append({
                            "tick": now,
                            "event": "ff_release_furnace_clear",
                            "waited_ticks": now - (ff_furnace_hold_start or now),
                        })

                # Phase-Coupling Hook B: Pre-Flame-Flinger Live Threat Gate
                # Verifies live HP of X-Bow/Mortar/etc. right before FF deploys; sends 1-3 finish-off
                # Rocket Balloons + delays FF +3.5s if a threat survived, or reroutes to safest live corner!
                if (
                    cfg.enable_ff_gate
                    and not ff_gate_done
                    and ff_dep_idx is not None
                    and orig_idx == ff_dep_idx
                    and has_level_buildings
                ):
                    # If escort Rocket Balloons were JUST launched (< 4.5s ago), wait for them to finish
                    # flying and exploding before judging whether the X-Bow/Mortar actually survived!
                    if not ff_waited_inflight and last_early_rl_tick >= 0 and (now - last_early_rl_tick) < 270:
                        ff_waited_inflight = True
                        wait_to = last_early_rl_tick + 280
                        queue[q_ptr][0] = wait_to - time_shift
                        queue[q_ptr:] = sorted(queue[q_ptr:], key=lambda x: x[0])
                        break
                    if (now - last_buildings_tick) > 12 or not live_all_bldg_hp:
                        ff_need_refresh = True
                        break
                    ff_need_refresh = False
                    cur_ff_xy = (float(cmd["c"]["x"]) / SUBTILE_SCALE, float(cmd["c"]["y"]) / SUBTILE_SCALE)
                    gw_ref_xy = (
                        (state.gw.tile_x, state.gw.tile_y)
                        if (state.gw is not None and state.gw.alive)
                        else gw_dep_xy
                    )
                    reclaimable_rl_idxs = [
                        it[1] for it in queue[q_ptr + 1:]
                        if it[1] not in cancelled_orig_idxs
                        and it[2]["ct"] == 7962
                        and it[2]["c"].get("d") == ROCKET_LOON_ID
                    ]
                    lane_rl_avail = int(support.balloons) if (lane and support is not None) else 0
                    total_spare_rl = lane_rl_avail + len(reclaimable_rl_idxs)
                    ff_dec = decide_flame_flinger_gate(
                        cur_ff_xy,
                        state.defenses,
                        _get_base_an(),
                        gw_xy=gw_ref_xy,
                        push_xy=phase_push_center_xy,
                        spare_rloons=total_spare_rl,
                        already_delayed=ff_delayed_once,
                    )
                    if check_ff and ff_dec.action in ("deploy", "reroute"):
                        spot = ff_dec.target_xy if ff_dec.action == "reroute" else cur_ff_xy
                        danger = ts.mobile_threats(spot, state.defenses, live_enemies, GUARDIAN_UNIT_IDS)
                        if danger:
                            if ff_held_since is None:
                                ff_held_since = now
                                cl_events.append(dict(event="tac_hold",tick=now,xy=spot,danger=danger))
                            safe = None
                            # Separate waiting for the original lane from moving immediately.
                            reroute_after = 0 if "ff_now" in review else 750 if "ff_wait" in review else 125
                            if now-ff_held_since >= reroute_after:
                                safe = ts.fallback_ff(_get_base_an(),spot,state.defenses,live_enemies,
                                                      GUARDIAN_UNIT_IDS,gw_ref_xy,phase_push_center_xy,now-ff_held_since<512)
                            if safe is None:
                                if now+64 >= end_tick or now-ff_held_since >= 7500:
                                    cl_events.append(dict(event="tac_no_ff",tick=now))
                                    cancelled_orig_idxs.add(orig_idx)
                                    q_ptr += 1
                                    continue
                                queue[q_ptr][0] = now+(64 if now-ff_held_since<650 else 250)-time_shift
                                queue[q_ptr:] = sorted(queue[q_ptr:], key=lambda r:r[0])
                                break
                            ff_dec = replace(ff_dec,action="reroute",target_xy=safe,reason="mobile_threat")
                            cl_events.append(dict(event="tac_reroute",tick=now,xy=safe,danger=danger))
                        elif ff_held_since is not None:
                            cl_events.append(dict(event="tac_resume",tick=now,xy=spot))
                    if ("clear" in review and ff_dec.action=="deploy"
                            and any(t in ("Mortar","X-Bow") for t in ff_dec.threat_names)):
                        wave=tactics.clear_killer(cur_ff_xy,state.defenses,support.base,
                                                  ff_attempted,lane_rl_avail)
                        if wave:
                            uid,launch=wave
                            ff_attempted.add(uid)
                            ff_dec=replace(ff_dec,action="finish_and_delay",finish_rl_xy=launch,
                                           finish_rl_count=2,delay_ticks=270,reason="clear_ff_killer")
                            cl_events.append(dict(tick=now,event="target_ff_killer",uid=uid,xy=launch))
                    if ("flinger" in review and ff_dec.action=="deploy"
                            and any(t in ("Mortar","X-Bow") for t in ff_dec.threat_names)):
                        # A previous Tesla delay does not prove the remaining killers died.
                        if ff_safety_checks==0:
                            cl_events.append(dict(tick=now,event="hold_ff_killers",threats=ff_dec.threat_names))
                        ff_safety_checks+=1
                        if now+96>=end_tick:
                            cancelled_orig_idxs.add(orig_idx)
                            q_ptr+=1
                            continue
                        queue[q_ptr][0]=now+96-time_shift
                        queue[q_ptr:]=sorted(queue[q_ptr:],key=lambda v:v[0])
                        break
                    if ff_dec.action == "finish_and_delay" and ff_dec.finish_rl_xy is not None and ff_dec.finish_rl_count > 0:
                        need_k = ff_dec.finish_rl_count
                        pulled = 0
                        if lane and support is not None and support.balloons > 0:
                            take = min(need_k, support.balloons)
                            support.balloons -= take
                            pulled += take
                        while pulled < need_k and reclaimable_rl_idxs:
                            drop_ix = reclaimable_rl_idxs.pop()
                            cancelled_orig_idxs.add(drop_ix)
                            pulled += 1
                        if pulled > 0:
                            fx_r, fy_r = ff_dec.finish_rl_xy
                            for rk in range(pulled):
                                rl_cmd = {
                                    "ct": 7962,
                                    "c": {
                                        "base": {"t": now + rk * 10},
                                        "d": ROCKET_LOON_ID,
                                        "x": int(round(fx_r * SUBTILE_SCALE)),
                                        "y": int(round(fy_r * SUBTILE_SCALE)),
                                    },
                                }
                                _schedule_dynamic(now + rk * 10, rl_cmd, "ff_finish_rloon", with_pan=False)
                            # Update FF target coordinate & delay +3.5s for finish-off Balloons to kill the threat!
                            nx_f, ny_f = ff_dec.target_xy
                            queue[q_ptr][2] = copy.deepcopy(cmd)
                            queue[q_ptr][2]["c"]["x"] = int(round(nx_f * SUBTILE_SCALE))
                            queue[q_ptr][2]["c"]["y"] = int(round(ny_f * SUBTILE_SCALE))
                            for it_p in queue[q_ptr + 1:]:
                                if it_p[1] in ff_probe_idxs:
                                    it_p[2]["c"]["x"] = int(round(nx_f * SUBTILE_SCALE))
                                    it_p[2]["c"]["y"] = int(round(ny_f * SUBTILE_SCALE))
                                    it_p[0] = max(it_p[0], (now + ff_dec.delay_ticks + 240) - time_shift)
                            ff_delayed_once = True
                            queue[q_ptr][0] = (now + ff_dec.delay_ticks) - time_shift
                            queue[q_ptr:] = sorted(queue[q_ptr:], key=lambda x: x[0])
                            cl_events.append({"tick": now, "event": "ff_threat_gate", **ff_dec.to_dict()})
                            break
                        ff_gate_done = True
                    elif ff_dec.action == "reroute":
                        nx_f, ny_f = ff_dec.target_xy
                        ff_actual_xy = (nx_f, ny_f)
                        cmd = copy.deepcopy(cmd)
                        cmd["c"]["x"] = int(round(nx_f * SUBTILE_SCALE))
                        cmd["c"]["y"] = int(round(ny_f * SUBTILE_SCALE))
                        for it_p in queue[q_ptr + 1:]:
                            if it_p[1] in ff_probe_idxs:
                                it_p[2]["c"]["x"] = int(round(nx_f * SUBTILE_SCALE))
                                it_p[2]["c"]["y"] = int(round(ny_f * SUBTILE_SCALE))
                        ff_gate_done = True
                        cl_events.append({"tick": now, "event": "ff_threat_gate", **ff_dec.to_dict()})
                    else:
                        ff_actual_xy = cur_ff_xy
                        ff_gate_done = True
                        if ff_dec.threat_names or ff_delayed_once:
                            cl_events.append({"tick": now, "event": "ff_threat_gate", **ff_dec.to_dict()})

                # Phase-Coupling Hook B2: Closed-loop Undefended FF-Side Trash Sniping (Archers & Minion)!
                # Once Flame Flinger destroys defenses on its flank, drop Archers/Minion directly onto
                # now-undefended trash buildings to actually compress the corridor and save endgame time!
                if (
                    cfg.enable_ff_gate
                    and paired_trial is None
                    and orig_idx in ff_trash_idxs
                    and has_level_buildings
                ):
                    if (now - last_buildings_tick) > 24 or not live_all_bldg_hp:
                        ff_need_refresh = True
                        break
                    ff_need_refresh = False
                    ff_ref = ff_actual_xy or (float(cmd["c"]["x"]) / SUBTILE_SCALE, float(cmd["c"]["y"]) / SUBTILE_SCALE)
                    live_vis_tr = _live_targetable_buildings(_get_base_an())
                    avoid_anc = phase_aq_anchor_xy if (aq_dep_idx is not None and not aq_jit_done) else None
                    pull = None
                    retry_pull = (not chain and pull_tick is not None and not retried_pull and 0<sum(cc_seen.values())<60
                                  and now-pull_tick>240)
                    if (check_cc and ((pull_tick is None and not cc_seen) or retry_pull) and did == 4000001
                            and fb_done and not main_push_started and not state.recall_done
                            and now-last_actors_tick <= 48):
                        pull = ts.pull_point(_get_base_an(),state.gw,state.healers,state.defenses,
                                             live_enemies,ff_live_xy or ff_actual_xy,cc_support,retry_pull)
                        if pull:
                            retried_pull = retry_pull
                            pull_tick = now
                            if chain:
                                chain_xy, last_bait = pull, now
                            cl_events.append(dict(event="tac_pull",tick=now,xy=pull,hp=state.gw.hp_ratio,
                                                  gw=[state.gw.tile_x,state.gw.tile_y]))
                    pick = None if pull else pick_undefended_ff_trash_drop(
                        ff_ref,
                        live_vis_tr,
                        state.defenses,
                        _get_base_an(),
                        is_air=(did == 4000010),
                        avoid_xy=avoid_anc,
                        already_sniped_uids=ff_trash_sniped_uids,
                    )
                    if pull:
                        cmd = copy.deepcopy(cmd)
                        cmd["c"].update(x=round(pull[0]*SUBTILE_SCALE),y=round(pull[1]*SUBTILE_SCALE))
                    elif pick is not None:
                        tx_s, ty_s = pick[0]
                        ff_trash_sniped_uids.add(pick[1].uid)
                        cmd = copy.deepcopy(cmd)
                        cmd["c"]["x"] = int(round(tx_s * SUBTILE_SCALE))
                        cmd["c"]["y"] = int(round(ty_s * SUBTILE_SCALE))
                        cl_events.append({
                            "tick": now,
                            "event": "ff_trash_snipe",
                            "unit": int(did),
                            "target": pick[1].name,
                            "xy": [round(tx_s, 2), round(ty_s, 2)],
                        })
                    elif orig_idx not in ff_trash_deferred and now < 5600:
                        # No undefended trash yet -> wait +6s for FF to finish clearing outer defense!
                        ff_trash_deferred.add(orig_idx)
                        queue[q_ptr][0] = (now + 375) - time_shift
                        queue[q_ptr:] = sorted(queue[q_ptr:], key=lambda x: x[0])
                        break

                # Closed-loop Fireball Step A: Pre-Invisibility live-HP outer-clear wait + max-margin solve
                if (
                    cfg.enable_fireball
                    and pre_fb_invis_idxs
                    and orig_idx == pre_fb_invis_idxs[0]
                    and not fb_solved
                ):
                    obs_st = _observed_state(now)
                    gw_xy = (obs_st.gw.tile_x, obs_st.gw.tile_y) if (obs_st.gw and obs_st.gw.alive) else gw_dep_xy
                    gw_vel = obs_st.gw.vel_tiles_s if (obs_st.gw and obs_st.gw.alive) else (0.0, 0.0)
                    if gw_xy is not None:
                        if fb_target is None:
                            walked = (gw_dep_t >= 0 and (fb_plan_t - gw_dep_t) > 250)
                            t_pred, _, _ = infer_intended_fireball_target(
                                gw_xy, base_defs, planned_invis_tiles,
                                pre_fb_eq_tiles=pre_fb_eq_tiles, walked_before_fb=walked,
                            )
                            fb_target = t_pred
                            if (cfg.preserve_fireball_intent or "intent" in review) and lane and lane.get("blast"):
                                # Preserve the explicit MacroPlan target through the
                                # live solve. Dead or unreachable choices still use
                                # the normal retarget fallback below.
                                intended=next((b for b in obs_st.defenses if b.hp>0 and not b.hidden
                                               and math.dist((b.cx,b.cy),lane["blast"])<.1),None)
                                if intended:
                                    cl_events.append(dict(event="fireball_intent",tick=now,uid=intended.uid,
                                                          inferred=getattr(t_pred,"uid",None)))
                                    fb_target=intended
                        if fb_target is not None:
                            outer_alive = find_alive_outer_blockers(gw_xy, fb_target, obs_st.defenses, planned_invis_tiles)
                            if outer_alive and not state.recall_done:
                                if outer_wait_start is None:
                                    outer_wait_start = now
                                if (now - outer_wait_start) < cfg.max_outer_clear_wait_ticks:
                                    # Hold this and all subsequent planned commands until outer defense dies!
                                    break
                            waited_outer = (now - outer_wait_start) if outer_wait_start is not None else 0
                            if waited_outer > 0:
                                time_shift += waited_outer
                            fb_target_live = next((b for b in obs_st.defenses if b.uid == fb_target.uid), fb_target)
                            # If original target already died during GW walk, dynamically pick nearest high-value alive defense!
                            if fb_target_live.hp <= 0:
                                alive_fb = [b for b in obs_st.defenses if b.hp > 0 and not b.hidden]
                                if alive_fb:
                                    fb_target_live = min(alive_fb, key=lambda b: b.dist_to_point(*gw_xy))
                            dec = decide_max_margin_invis(
                                gw_xy, gw_vel, fb_target_live, obs_st.defenses, planned_invis_tiles
                            )
                            fb_target = fb_target_live
                            if fb_intended_uid_init is None and fb_target is not None:
                                fb_intended_uid_init = fb_target.uid
                                fb_intended_name_init = fb_target.name
                            fb_solved = True
                            # Anti-whiff live retarget: if planned Invis AND solver Invis BOTH fail to lock
                            # drifted target (infeasible), reselect highest-value strictly lockable live target!
                            retargeted = False
                            if (
                                cfg.enable_fireball_retarget
                                and paired_trial is None
                                and not dec.applied
                                and dec.human_bottleneck_tiles <= 0.0
                                and dec.solver_bottleneck_tiles <= 0.0
                            ):
                                rt = reselect_live_fireball_target(
                                    gw_xy,
                                    gw_vel,
                                    obs_st.defenses,
                                    max_spells=max(1, len(pre_fb_invis_idxs)),
                                )
                                if rt is not None:
                                    new_t, new_centers, new_bot, new_sval = rt
                                    fb_target = new_t
                                    used_invis_orig: set[int] = set()
                                    for c_k, cxy in enumerate(new_centers):
                                        if c_k < len(pre_fb_invis_idxs):
                                            t_idx = pre_fb_invis_idxs[c_k]
                                            used_invis_orig.add(t_idx)
                                            for item in queue[q_ptr:]:
                                                if item[1] == t_idx:
                                                    item[2]["c"]["x"] = int(round(cxy[0] * SUBTILE_SCALE))
                                                    item[2]["c"]["y"] = int(round(cxy[1] * SUBTILE_SCALE))
                                                    break
                                    for t_idx in pre_fb_invis_idxs:
                                        if t_idx not in used_invis_orig:
                                            cancelled_orig_idxs.add(t_idx)
                                    retargeted = True
                                    cl_events.append({
                                        "tick": now,
                                        "event": "fireball_live_retarget",
                                        "old_target": fb_target_live.name,
                                        "new_target": new_t.name,
                                        "splash_value": round(new_sval, 2),
                                        "bottleneck": round(new_bot, 3),
                                        "invis_used": len(used_invis_orig),
                                    })
                            if not retargeted and dec.applied:
                                used_invis_orig = set()
                                for cxy, m_k in zip(dec.centers, dec.matched_indices):
                                    t_idx = pre_fb_invis_idxs[m_k]
                                    used_invis_orig.add(t_idx)
                                    for item in queue[q_ptr:]:
                                        if item[1] == t_idx:
                                            item[2]["c"]["x"] = int(round(cxy[0] * SUBTILE_SCALE))
                                            item[2]["c"]["y"] = int(round(cxy[1] * SUBTILE_SCALE))
                                            break
                                # CRITICAL: Cancel EVERY unused planned Invis slot (0 blockers or 1 instead of 2)
                                # so we NEVER waste Invis on empty rubble or cloak our own target!
                                for t_idx in pre_fb_invis_idxs:
                                    if t_idx not in used_invis_orig:
                                        cancelled_orig_idxs.add(t_idx)
                            if not retargeted:
                                cl_events.append({
                                    "tick": now,
                                    "event": "fireball_invis_solver",
                                    "target": dec.target.name,
                                    "waited_outer_ticks": waited_outer,
                                    "human_bot": dec.human_bottleneck_tiles,
                                    "solver_bot": dec.solver_bottleneck_tiles,
                                    "applied": dec.applied,
                                    "cancelled_invis": len(cancelled_orig_idxs & set(pre_fb_invis_idxs)),
                                })
                            if orig_idx in cancelled_orig_idxs:
                                q_ptr += 1
                                continue
                    else:
                        fb_solved = True

                # Static walk estimates can generate zero blocker slots. Always audit the requested
                # target at trigger time. Only the experimental arm changes the action sequence.
                if cfg.enable_fireball and fb_idx == orig_idx and not pre_fb_invis_idxs and lane and lane.get("blast") and not fb_solved:
                    obs_st = _observed_state(now)
                    intended = next((b for b in base_defs
                                     if not b.hidden and math.dist((b.cx,b.cy),lane["blast"]) < .1),None)
                    if intended is not None:
                        fb_intended_uid_init, fb_intended_name_init = intended.uid, intended.name
                        obs_st.deployed_invis = tuple(deployed_invis)
                        audit_gate = decide_fireball_gate(obs_st, intended, fallback_gw_xy=gw_dep_xy)
                        fb_gate_actual_uid, fb_gate_actual_name = audit_gate.now_uid, audit_gate.now_target
                        cl_events.append(dict(tick=now,event="fb_zero_slot_check",**audit_gate.to_dict()))
                        if late_cover:
                            fb_target = next((b for b in obs_st.defenses if b.uid == intended.uid and b.hp>0),None)
                            budget_now = min(free_invis(), int(lane.get("blast_budget",1)))
                            if fb_target and budget_now and not audit_gate.can_fire and obs_st.gw and obs_st.gw.alive:
                                from src.sim.fireball_solver import solve_invisibility_for_target
                                g = obs_st.gw
                                cover = solve_invisibility_for_target(
                                    (g.tile_x,g.tile_y),fb_target,obs_st.defenses,
                                    gw_vel=g.vel_tiles_s,max_spells=budget_now,dist_margin=.40)
                                if cover.feasible and 0 < len(cover.centers) <= budget_now:
                                    for j,(cx,cy) in enumerate(cover.centers):
                                        reserved_extra_invis += 1
                                        inv,cc = _make_spell_payload(now,INVIS_SPELL_ID,cx,cy)
                                        _schedule_dynamic(now+22*j,inv,"fb_emergency_blocker_invis",is_cc_spell=cc)
                                    fb_emergency_invis_used = True
                                    fb_gate_wait_start = now + 22*(len(cover.centers)-1)
                                    cl_events.append(dict(tick=now,event="fb_slot_recovered",count=len(cover.centers)))
                    fb_solved = True

                # Closed-loop Fireball Step B: Real-time Fireball Trigger Gate (anti-whiff!)
                if cfg.enable_fireball and fb_idx is not None and orig_idx == fb_idx and fb_target is not None:
                    obs_st = _observed_state(now)
                    obs_st.deployed_invis = tuple(deployed_invis)
                    if any(tag == "fb_emergency_blocker_invis" for _, _, tag, _ in pending_dynamic_cmds) or "fb_emergency_blocker_invis" in emit_tags:
                        break  # wait for the submission receipt, never assume success
                    gate = decide_fireball_gate(obs_st, fb_target, fallback_gw_xy=gw_dep_xy)
                    if not gate.can_fire:
                        if fb_gate_wait_start is None:
                            fb_gate_wait_start = now
                        waited_fb = now - fb_gate_wait_start
                        if cfg.enable_fireball_retarget and paired_trial is None:
                            # 1. Target accidentally cloaked -> wait until cloaking Invis expires (up to 310t)!
                            if gate.target_cloaked and waited_fb < 310:
                                break
                            # 2. Closer uncloaked blocker stealing Fireball -> use 1 spare Invis if available!
                            if (
                                not gate.target_cloaked
                                and waited_fb >= cfg.max_fireball_gate_wait_ticks
                                and free_invis() > 0
                                and not fb_emergency_invis_used
                                and gate.now_uid is not None
                                and gate.now_uid != fb_target.uid
                            ):
                                blk_b = next((b for b in obs_st.defenses if b.uid == gate.now_uid and b.hp > 0), None)
                                cxy_em = compute_single_blocker_invis_xy(blk_b, fb_target) if blk_b is not None else None
                                if cxy_em is not None:
                                    reserved_extra_invis += 1
                                    fb_emergency_invis_used = True
                                    inv_em_cmd, inv_em_cc = _make_spell_payload(now, INVIS_SPELL_ID, cxy_em[0], cxy_em[1])
                                    _schedule_dynamic(now, inv_em_cmd, "fb_emergency_blocker_invis", with_pan=False, is_cc_spell=inv_em_cc)
                                    fb_gate_wait_start = now
                                    cl_events.append({
                                        "tick": now,
                                        "event": "fireball_gate_emergency_invis",
                                        "blocker": blk_b.name,
                                        "xy": [cxy_em[0], cxy_em[1]],
                                    })
                                    break
                            # A dying blocker can disappear just after the normal timeout.
                            # Do not spend a fourth cloak, or fire into rubble while GW is safe.
                            if (not gate.target_cloaked and gate.now_uid not in (None, fb_target.uid)
                                    and free_invis() == 0 and obs_st.gw and obs_st.gw.alive
                                    and obs_st.gw.hp_ratio >= 0.55
                                    and waited_fb < cfg.max_fireball_gate_wait_ticks + 135):
                                dying = next((b for b in obs_st.defenses if b.uid == gate.now_uid
                                              and 0 < b.hp <= 0.10 * b.max_hp), None)
                                if dying is not None:
                                    if not cl_events or cl_events[-1]["event"] != "fb_wait_dying_blocker":
                                        cl_events.append(dict(tick=now, event="fb_wait_dying_blocker",
                                                              uid=dying.uid, hp=dying.hp))
                                    break
                            # 3. Still blocked by a low-value outer junk defense while GW is healthy -> wait up to +90t!
                            if (
                                not gate.target_cloaked
                                and waited_fb < cfg.max_fireball_gate_wait_ticks + 90
                                and gate.now_uid is not None
                                and gate.now_uid != fb_target.uid
                                and obs_st.gw is not None and obs_st.gw.alive and obs_st.gw.hp_ratio >= 0.55
                            ):
                                from src.planning.macro_plan import DEFENSE_VALUE_WEIGHTS
                                blk_b = next((b for b in obs_st.defenses if b.uid == gate.now_uid and b.hp > 0), None)
                                if blk_b is not None:
                                    blk_sval = sum(
                                        DEFENSE_VALUE_WEIGHTS.get(o.data_id, 1.0)
                                        for o in obs_st.defenses
                                        if o.hp > 0 and not o.hidden and math.hypot(o.cx - blk_b.cx, o.cy - blk_b.cy) <= FIREBALL_RADIUS
                                    )
                                    if blk_sval < 5.0:
                                        break
                        if waited_fb < cfg.max_fireball_gate_wait_ticks:
                            break
                    fb_gate_actual_uid = gate.now_uid
                    fb_gate_actual_name = gate.now_target
                    cl_events.append({"tick": now, "event": "fireball_gate", **gate.to_dict()})
                    fb_done = True

                # Closed-loop Live t_push Snipe Re-Aim: verify surviving anchor & core targets right before DD+AQ+3xEQ!
                if (not snipe_reaim_done and orig_idx == snipe_trigger_idx and paired_trial is not None
                        and paired_trial.ref):
                    # A new HP observation used to move the shot by two ticks. Replay
                    # the incumbent's exact wait and aim even if the new HP differs.
                    locked = paired_trial.ref["route"][str(orig_idx)][2]
                    if now < locked:
                        snipe_need_refresh = True
                        break
                    snipe_reaim_done = True
                    snipe_need_refresh = False
                if not snipe_reaim_done and snipe_trigger_idx is not None and orig_idx == snipe_trigger_idx:
                    if (now - last_buildings_tick) > 20 or not live_all_bldg_hp:
                        snipe_need_refresh = True
                        break
                    snipe_need_refresh = False
                    snipe_reaim_done = True
                    if pull_tick is not None:
                        cc_lured = sum(cc_seen.values()) >= 60
                        cl_events.append(dict(event="tac_combo",tick=now,housing=sum(cc_seen.values()),
                                              depleted=cc_lured))
                    from src.planning.macro_plan import (
                        _building_edge_dist,
                        _is_high_threat_snipe,
                        _ray_hits_building,
                        analyze_base,
                        predict_dd_landing_xy,
                        solve_snipe_combos,
                    )
                    base_an = _get_base_an()
                    live_vis = _live_targetable_buildings(base_an)
                    if live_vis and aq_dep_idx is not None and dd_dep_idx is not None and post_fb_eq_idxs:
                        aq_item = next((it for it in queue[q_ptr:] if it[1] == aq_dep_idx), None)
                        dd_item = next((it for it in queue[q_ptr:] if it[1] == dd_dep_idx), None)
                        eq_items = [it for it in queue[q_ptr:] if it[1] in post_fb_eq_idxs]
                        if aq_item is not None and dd_item is not None and eq_items:
                            cur_aq = (aq_item[2]["c"]["x"] / SUBTILE_SCALE, aq_item[2]["c"]["y"] / SUBTILE_SCALE)
                            cur_eq = (eq_items[0][2]["c"]["x"] / SUBTILE_SCALE, eq_items[0][2]["c"]["y"] / SUBTILE_SCALE)
                            # Check if planned AQ anchor STILL pierces a live high-threat building inside cur_eq!
                            b_anc = min(live_vis, key=lambda b: _building_edge_dist(b, cur_aq[0], cur_aq[1]))
                            adx, ady = b_anc.cx - cur_aq[0], b_anc.cy - cur_aq[1]
                            anorm = math.hypot(adx, ady)
                            still_valid = False
                            if anorm > 0.2:
                                udir = (adx / anorm, ady / anorm)
                                live_eq_high = [
                                    b for b in live_vis
                                    if _is_high_threat_snipe(b, cc_lured=cc_lured)
                                    and math.hypot(b.cx - cur_eq[0], b.cy - cur_eq[1]) <= (5.35 if "route" in review else 5.0)
                                ]
                                still_valid = any(_ray_hits_building(cur_aq, udir, b, extra_radius=0.60) for b in live_eq_high)
                            if not still_valid:
                                gw_cur = (state.gw.tile_x, state.gw.tile_y) if (state.gw and state.gw.alive) else (gw_dep_xy or (0.5, 0.5))
                                fb_xy_cur = (fb_target.cx, fb_target.cy) if fb_target is not None else gw_cur
                                live_combos = solve_snipe_combos(
                                    base_an,
                                    fb_xy_cur,
                                    gw_cur,
                                    (ff_actual_xy or (49.5,49.5)) if "route" in review else (49.5, 49.5),
                                    top_k=24 if pull_tick is not None and cc_lured else 3,
                                    alive_buildings_override=live_vis,
                                    cc_lured_override=cc_lured,
                                    legacy=not lane or parts is not None,
                                )
                                # Prefer combo whose AQ & DD-landing stay closest to the planned push side!
                                # The funnel and first support drops already fixed this lane.
                                if lane and parts is None:
                                    live_combos = [c for c in live_combos if math.dist(c.aq_xy, cur_aq) <= 3.0]
                                if live_combos:
                                    best_lc = min(
                                        live_combos,
                                        key=lambda c: (
                                            -c.score + 0.65 * math.hypot(c.aq_xy[0] - cur_aq[0], c.aq_xy[1] - cur_aq[1])
                                        ),
                                    )
                                    aq_item[2]["c"]["x"] = int(round(best_lc.aq_xy[0] * SUBTILE_SCALE))
                                    aq_item[2]["c"]["y"] = int(round(best_lc.aq_xy[1] * SUBTILE_SCALE))
                                    dd_item[2]["c"]["x"] = int(round(best_lc.dd_xy[0] * SUBTILE_SCALE))
                                    dd_item[2]["c"]["y"] = int(round(best_lc.dd_xy[1] * SUBTILE_SCALE))
                                    for eq_it in eq_items:
                                        eq_it[2]["c"]["x"] = int(round(best_lc.core_eq_xy[0] * SUBTILE_SCALE))
                                        eq_it[2]["c"]["y"] = int(round(best_lc.core_eq_xy[1] * SUBTILE_SCALE))
                                    dd_land_new = predict_dd_landing_xy(best_lc.dd_xy)
                                    if lane and parts is None:
                                        from src.planning.macro_plan import snap_to_deployable
                                        group = snap_to_deployable(*[(q + d)/2 for q,d in zip(best_lc.aq_xy, dd_land_new)], base_an.deployable)
                                        for _, _, follow, _ in queue[q_ptr:]:
                                            fc = follow["c"]
                                            if (follow["ct"] == 7731 and fc.get("d") == BARBARIAN_KING_ID) or (
                                                    follow["ct"] == 7962 and fc.get("d") in (4000004, 4000058, 4000082)):
                                                fc["x"], fc["y"] = [round(v*SUBTILE_SCALE) for v in group]
                                    cl_events.append({
                                        "tick": now,
                                        "event": "snipe_live_reaim",
                                        "cc_lured": cc_lured,
                                        "targets": list(best_lc.triple_hit_names),
                                        "aq_xy": list(best_lc.aq_xy),
                                        "dd_xy": list(best_lc.dd_xy),
                                        "dd_land_xy": list(dd_land_new),
                                        "eq_xy": list(best_lc.core_eq_xy),
                                    })

                # Phase-Coupling Hook C: Just-In-Time AQ Giant Arrow Anchor Verification RIGHT at aq_dep_idx!
                # Catches anchors destroyed during the 2.4s window after t_push (DD/3xEQ/funnel/FF) AND newly
                # revealed Hidden Teslas — adjusting AQ along the SAME push edge so she stays united with BK+DD!
                if (
                    cfg.enable_jit_aq_reaim
                    and not aq_jit_done
                    and aq_dep_idx is not None
                    and orig_idx == aq_dep_idx
                    and has_level_buildings
                ):
                    if (now - last_buildings_tick) > 8 or not live_all_bldg_hp:
                        aq_jit_need_refresh = True
                        break
                    aq_jit_need_refresh = False
                    aq_jit_done = True
                    from src.planning.macro_plan import (
                        _building_edge_dist,
                        _is_high_threat_snipe,
                        _ray_hits_building,
                        _snipe_weight,
                        aim_giant_arrow_for_target,
                    )
                    base_an_aq = _get_base_an()
                    live_vis_aq = _live_targetable_buildings(base_an_aq)
                    if live_vis_aq:
                        cur_aq = (float(cmd["c"]["x"]) / SUBTILE_SCALE, float(cmd["c"]["y"]) / SUBTILE_SCALE)
                        # Resolve the ACTUAL 3x Core EQ center (either already cast in before_dd or queued in after_dd)
                        cur_eq_aq: tuple[float, float] | None = None
                        if post_fb_eq_idxs:
                            eq0 = plan_cmds[post_fb_eq_idxs[0]]
                            q_eq = next((it[2] for it in queue[q_ptr:] if it[1] == post_fb_eq_idxs[0]), eq0)
                            if "x" in q_eq["c"] and "y" in q_eq["c"]:
                                cur_eq_aq = (float(q_eq["c"]["x"]) / SUBTILE_SCALE, float(q_eq["c"]["y"]) / SUBTILE_SCALE)
                        b_anc_live = min(live_vis_aq, key=lambda b: _building_edge_dist(b, cur_aq[0], cur_aq[1]))
                        adx_l, ady_l = b_anc_live.cx - cur_aq[0], b_anc_live.cy - cur_aq[1]
                        anorm_l = math.hypot(adx_l, ady_l)
                        live_high = [b for b in live_vis_aq if _is_high_threat_snipe(b, cc_lured=cc_lured)]
                        live_val = [b for b in live_vis_aq if _snipe_weight(b, cc_lured=cc_lured) >= 4.0]
                        # CRITICAL FIX: Verify Giant Arrow hits a live target INSIDE the 3x Core EQ zone
                        # (not just some unrelated un-EQ'd defense 30 tiles away!)
                        live_eq_high = (
                            [b for b in live_high if math.hypot(b.cx - cur_eq_aq[0], b.cy - cur_eq_aq[1]) <= 5.2]
                            if cur_eq_aq is not None
                            else []
                        )
                        live_eq_val = (
                            [b for b in live_val if math.hypot(b.cx - cur_eq_aq[0], b.cy - cur_eq_aq[1]) <= 5.2]
                            if cur_eq_aq is not None
                            else []
                        )
                        check_pool = live_eq_high or live_eq_val or live_high or live_val
                        jit_valid = False
                        if anorm_l > 0.2 and check_pool:
                            udir_l = (adx_l / anorm_l, ady_l / anorm_l)
                            jit_valid = any(_ray_hits_building(cur_aq, udir_l, b, extra_radius=0.58) for b in check_pool)
                        if not jit_valid and check_pool:
                            # Re-aim AQ along the SAME push edge (<= 14.0t from cur_aq) using live buildings + revealed Teslas!
                            prio_t = sorted(
                                check_pool,
                                key=lambda b: (-int(_is_high_threat_snipe(b, cc_lured=cc_lured)), -_snipe_weight(b, cc_lured=cc_lured)),
                            )[:8]
                            best_aq_cand: tuple[float, tuple[float, float], Any, list[str]] | None = None
                            for kt in prio_t:
                                for aq_pt, udir_c, anc_c in aim_giant_arrow_for_target(
                                    (kt.cx, kt.cy), live_vis_aq, base_an_aq.deployable, min_anchor_margin=0.40, max_candidates=8
                                ):
                                    shift_d = math.hypot(aq_pt[0] - cur_aq[0], aq_pt[1] - cur_aq[1])
                                    if shift_d > 14.0:
                                        continue
                                    hit_bs = [
                                        o for o in live_vis_aq
                                        if _snipe_weight(o, cc_lured=cc_lured) > 0.0
                                        and _ray_hits_building(aq_pt, udir_c, o, extra_radius=0.55)
                                    ]
                                    if not hit_bs:
                                        continue
                                    eq_bonus = 18.0 * sum(
                                        1 for o in hit_bs
                                        if cur_eq_aq is not None and math.hypot(o.cx - cur_eq_aq[0], o.cy - cur_eq_aq[1]) <= 5.2
                                    )
                                    val_sum = sum(_snipe_weight(o, cc_lured=cc_lured) for o in hit_bs)
                                    hi_cnt = sum(1 for o in hit_bs if _is_high_threat_snipe(o, cc_lured=cc_lured))
                                    sc = eq_bonus + val_sum + 8.0 * hi_cnt - 0.30 * shift_d
                                    if best_aq_cand is None or sc > best_aq_cand[0]:
                                        best_aq_cand = (sc, aq_pt, anc_c, [o.name for o in hit_bs if _is_high_threat_snipe(o, cc_lured=cc_lured)] or [hit_bs[0].name])
                            if best_aq_cand is not None:
                                _, new_aq_pt, new_anc, hit_names = best_aq_cand
                                cmd = copy.deepcopy(cmd)
                                cmd["c"]["x"] = int(round(new_aq_pt[0] * SUBTILE_SCALE))
                                cmd["c"]["y"] = int(round(new_aq_pt[1] * SUBTILE_SCALE))
                                cl_events.append({
                                    "tick": now,
                                    "event": "aq_jit_reaim",
                                    "old_xy": [round(cur_aq[0], 2), round(cur_aq[1], 2)],
                                    "new_xy": [round(new_aq_pt[0], 2), round(new_aq_pt[1], 2)],
                                    "old_anchor": b_anc_live.name,
                                    "new_anchor": new_anc.name,
                                    "targets": hit_names,
                                    "revealed_teslas": len(revealed_tesla_uids),
                                })

                        if lane and any(cfg.queen_step_st):
                            from src.skills.push_resilience import local_step
                            start_xy = tuple(cmd["c"][k]/SUBTILE_SCALE for k in ("x","y"))
                            step = local_step(start_xy, cfg.queen_step_st, base_an_aq.deployable, live_vis_aq)
                            if step:
                                cmd = copy.deepcopy(cmd)
                                cmd["c"].update(x=round(step[0]*SUBTILE_SCALE), y=round(step[1]*SUBTILE_SCALE))
                                cl_events.append(dict(event="queen_step",tick=now,old_xy=start_xy,xy=step))
                        divert_arrow = cfg.finish_hall and cfg.benchmark_arrow_finish_limit > 0
                        if lane and (cfg.robust_arrow or divert_arrow):
                            from src.skills.push_resilience import arrow_point
                            start_xy = tuple(cmd["c"][k]/SUBTILE_SCALE for k in ("x","y"))
                            adjustment = arrow_point(start_xy, base_an_aq.deployable, live_vis_aq, check_pool,
                                                     cur_eq_aq, live_all_bldg_hp, live_enemies,
                                                     robust=cfg.robust_arrow, finish=divert_arrow,
                                                     damage_limit=cfg.benchmark_arrow_finish_limit,
                                                     repair_only=cfg.arrow_repair_only)
                            if adjustment:
                                pt, reason, anchor, old, new = adjustment
                                cmd = copy.deepcopy(cmd)
                                cmd["c"].update(x=round(pt[0]*SUBTILE_SCALE),y=round(pt[1]*SUBTILE_SCALE))
                                cl_events.append(dict(event=reason,tick=now,old_xy=start_xy,xy=pt,
                                                      anchor=anchor,old_score=old,new_score=new))

                # Closed-loop Hero Post-Deploy Ability Guard (Dragon Duke, etc.)
                if cfg.enable_hero_guard and ct == 7060 and did is not None:
                    hdec = decide_hero_ability_tick(
                        int(did), sched_t, state.hero_deploy_ticks, lead_ticks=0, min_post_deploy_ticks=10
                    )
                    if hdec.delayed_by_guard and hdec.safe_tick > now:
                        queue[q_ptr][0] = hdec.safe_tick - time_shift
                        queue[q_ptr:] = sorted(queue[q_ptr:], key=lambda x: x[0])
                        cl_events.append({"tick": now, "event": "hero_ability_guard", "hero": int(did), "to_tick": hdec.safe_tick})
                        break

                # Closed-loop Scheduled Recall anchoring onto live GW / surviving Healers
                if cfg.enable_recall and ct == 7495 and did == RECALL_SPELL_ID and planned_recall_xy is not None:
                    # Invis-Recall mutex: NEVER immediately waste Recall while GW is freshly cloaked by Invis!
                    if (
                        now < gw_invis_grace_until
                        and state.gw is not None
                        and state.gw.alive
                        and state.gw.hp_ratio > 0.14
                    ):
                        queue[q_ptr][0] = (gw_invis_grace_until + 4) - time_shift
                        queue[q_ptr:] = sorted(queue[q_ptr:], key=lambda x: x[0])
                        cl_events.append({"tick": now, "event": "recall_deferred_active_invis", "to_tick": gw_invis_grace_until + 4})
                        break
                    obs_st = _observed_state(now)
                    rdec = decide_scheduled_recall_anchor(
                        obs_st, planned_recall_xy, gw_bias_tiles=cfg.recall_gw_bias_tiles
                    )
                    cmd = copy.deepcopy(cmd)
                    rx_cl = max(0.1, min(49.9, float(rdec.cast_tile_xy[0])))
                    ry_cl = max(0.1, min(49.9, float(rdec.cast_tile_xy[1])))
                    cmd["c"]["x"] = int(round(rx_cl * SUBTILE_SCALE))
                    cmd["c"]["y"] = int(round(ry_cl * SUBTILE_SCALE))
                    state.recall_done = True
                    state.healer_only_recall = rdec.healer_only
                    recall_cast_tick = now
                    cl_events.append({"tick": now, "event": rdec.reason, "xy": [round(rdec.cast_tile_xy[0], 2), round(rdec.cast_tile_xy[1], 2)]})

                # Closed-loop Scheduled Recall Redeploy (wait for +54t beam & redirect to live AQ if healer-only)
                if cfg.enable_recall and ct == 7760:
                    if recall_cast_tick is not None and (now - recall_cast_tick) < RECALL_EFFECT_TICKS + 4:
                        queue[q_ptr][0] = (recall_cast_tick + RECALL_EFFECT_TICKS + 4) - time_shift
                        queue[q_ptr:] = sorted(queue[q_ptr:], key=lambda x: x[0])
                        break
                    obs_st = _observed_state(now)
                    rd_dec = decide_redeploy_xy(
                        obs_st,
                        healer_only=state.healer_only_recall,
                        planned_redeploy_tile_xy=planned_redeploy_xy,
                        has_planned_aq=has_planned_aq,
                        prefer_live_aq=False,  # User rule: recalled GW+Healers redeploy to safe corner, NOT merging with 3 heroes!
                    )
                    if rd_dec is not None and rd_dec.mode == "hold_for_aq":
                        pending_redeploy_for_aq = True
                        q_ptr += 1
                        continue
                    if rd_dec is not None:
                        cmd = copy.deepcopy(cmd)
                        cmd["c"]["x"] = int(round(rd_dec.redeploy_tile_xy[0] * SUBTILE_SCALE))
                        cmd["c"]["y"] = int(round(rd_dec.redeploy_tile_xy[1] * SUBTILE_SCALE))
                        actual_redeploy_xy = (float(rd_dec.redeploy_tile_xy[0]), float(rd_dec.redeploy_tile_xy[1]))
                    elif "x" in cmd["c"] and "y" in cmd["c"]:
                        actual_redeploy_xy = (float(cmd["c"]["x"]) / SUBTILE_SCALE, float(cmd["c"]["y"]) / SUBTILE_SCALE)
                    state.redeploy_done = True
                    _reschedule_recall_support(now, actual_redeploy_xy)

                # Commit command at `now`
                if paired_trial is not None:
                    paired_trial.before_emit(orig_idx, cmd)
                if use_druids and ct == 7962 and did == DRUID_ID:
                    hid = support.druids[orig_idx]
                    h = live_heroes.get(hid)
                    if not h or not h.alive or (hid == DRAGON_DUKE_ID and now < dd_dash_until_tick):
                        cl_events.append(dict(event="hold_druid", tick=now, hero=hid))
                        q_ptr += 1
                        continue
                    pt = snap_to_deployable(h.tile_x, h.tile_y, support.base.deployable)
                    if math.dist(pt, (h.tile_x,h.tile_y)) > 6:
                        cl_events.append(dict(event="hold_druid", tick=now, hero=hid))
                        q_ptr += 1
                        continue
                    cmd["c"]["x"],cmd["c"]["y"] = [round(x*SUBTILE_SCALE) for x in pt]
                    cl_events.append(dict(event="druid", tick=now, hero=hid, xy=pt))
                cmd_exec = copy.deepcopy(cmd)
                if ("wall" in review or aq_wb_active) and ct==7962 and did==4000058:
                    ice_drops.append((cmd["c"]["x"]/512,cmd["c"]["y"]/512))
                if check_barch and ct == 7962 and did == BARCHER_SQUAD_ID:
                    last_squad = (cmd["c"]["x"]/SUBTILE_SCALE,cmd["c"]["y"]/SUBTILE_SCALE)
                if orig_idx == ff_dep_idx:
                    ff_emitted = True
                    ff_waiting_furnace = False
                if ct==7060 and did==GRAND_WARDEN_ID:
                    fb_fired_at=now
                if ct == 7495 and did in reserved_slots and orig_idx in reserved_slots[did]:
                    reserved_slots[did].remove(orig_idx)
                cmd_exec["c"]["base"]["t"] = now
                emit_cmds.append(cmd_exec)
                source_ids.append(orig_idx)
                emitted_orig_idxs.add(orig_idx)
                emit_tags.append(f"planned_ct{ct}_d{did}")
                emit_cc_flags.append(ct == 7495 and ("dl" in cmd_exec["c"] or (did is not None and owned_spell_inv.get(int(did), 0) <= 0 and cc_spell_inv.get(int(did), 0) > 0)))
                q_ptr += 1

                # Track deployed Invisibility, early Rocket Balloons, DD dash window, & Hero spawn ticks
                if ct == 7962 and did == ROCKET_LOON_ID and not ff_gate_done:
                    last_early_rl_tick = now
                if ct == 7060 and did == DRAGON_DUKE_ID:
                    dd_dash_until_tick = now + 330  # ~5.3s full cross-map Rocket Backpack dash: do NOT trigger early Poison!
                if ct == 7731 and did is not None:
                    state.hero_deploy_ticks[int(did)] = now
                    if int(did) in (ARCHER_QUEEN_ID, BARBARIAN_KING_ID, DRAGON_DUKE_ID):
                        main_push_started = True
                    if int(did) == ARCHER_QUEEN_ID and "x" in cmd_exec["c"]:
                        state.last_aq_deploy_tile_xy = (
                            cmd_exec["c"]["x"] / SUBTILE_SCALE,
                            cmd_exec["c"]["y"] / SUBTILE_SCALE,
                        )
                        if pending_redeploy_for_aq and not state.redeploy_done:
                            # Use current `state` directly since we ourselves just dispatched AQ!
                            rd = decide_redeploy_xy(
                                state, healer_only=True,
                                planned_redeploy_tile_xy=planned_redeploy_xy, has_planned_aq=True,
                            )
                            if rd is not None and rd.mode != "hold_for_aq":
                                _schedule_dynamic(
                                    now + 12,
                                    {"ct": 7760, "c": {"base": {"t": now}, "a": False, "i": 0, "x": int(round(rd.redeploy_tile_xy[0] * SUBTILE_SCALE)), "y": int(round(rd.redeploy_tile_xy[1] * SUBTILE_SCALE))}},
                                    "recall_redeploy",
                                )
                                pending_redeploy_for_aq = False

            # 2a. Active Grand Warden Walk Protection (Headhunter / Spare Invis / Rocket Loons / Super Minion)
            if lane and now - last_buildings_tick <= 32:
                support.update(now, state, live_heroes, live_enemies, live_all_bldg_hp,
                               dd_dash_until_tick, _schedule_dynamic, cl_events, revives_left=revives_left)
            gw_recent_drop = 0.0
            if gw_hp_hist and state.gw is not None and state.gw.alive:
                cutoff_t = now - 78  # ~1.25s window
                gw_hp_hist = [(t_h, r_h) for t_h, r_h in gw_hp_hist if t_h >= cutoff_t]
                if gw_hp_hist:
                    gw_recent_drop = max(0.0, max(r_h for _, r_h in gw_hp_hist) - state.gw.hp_ratio)

            # Active GW protection runs BOTH before Recall AND after Recall Redeploy (when GW is alive
            # in his safe corner and may encounter defending heroes or heavy burst)!
            if (chain_xy is not None and now-last_bait>=46
                    and (sum(cc_seen.values())<45 or now-last_spawn>=34)):
                reason = None
                if sum(cc_seen.values())>=60:
                    reason = "complete"
                elif (now-pull_tick>560 or main_push_started or state.recall_done
                      or snipe_reaim_done or not cc_seen):
                    reason = "window"
                elif now-last_actors_tick<=32:
                    if not p11.cover_ok(state.gw,state.healers,cc_support,live_enemies,state.defenses,
                                        any(b.data_id==1000027 and not b.hidden and b.hp>0 and
                                            math.dist((b.cx,b.cy),(state.gw.tile_x,state.gw.tile_y))<10
                                            for b in state.defenses) if state.gw else True):
                        reason = "unsafe"
                    else:
                        bait=p11.next_bait(queue[q_ptr:],phase_roles,cancelled_orig_idxs,
                                           "cc_mixed" in review,chain_step)
                        if bait is None:
                            reason = "inventory"
                        else:
                            src_bait,unit_bait=bait
                            cancelled_orig_idxs.add(src_bait)
                            bait_cmd={"ct":7962,"c":{"base":{"t":now},"d":unit_bait,
                                      "x":round(chain_xy[0]*512),"y":round(chain_xy[1]*512)}}
                            last_bait=_schedule_dynamic(now,bait_cmd,"chain_bait")
                            chain_step+=1
                            cl_events.append(dict(event="tac_bait",tick=now,at=last_bait,unit=unit_bait,
                                                  src=src_bait,housing=sum(cc_seen.values())))
                if reason:
                    cl_events.append(dict(event="tac_stop",tick=now,reason=reason,housing=sum(cc_seen.values())))
                    chain_xy=None
            if (tower_watch and "reserve_only" not in review and tower_watch.links and fb_done and free_invis()>0
                    and now>=gw_prot_invis_cd_until and now-last_actors_tick<=40):
                exclude = phoenix_active_heroes | ({DRAGON_DUKE_ID} if now<dd_dash_until_tick else set())
                if state.recall_done and not state.redeploy_done:
                    exclude = exclude | {GRAND_WARDEN_ID}
                rescue = tower_watch.rescue(now,live_heroes,tracked_hero_actor_id,exclude,hero_targets,
                                             _live_targetable_buildings(_get_base_an()))
                if rescue:
                    hid,uid,spot,elapsed = rescue
                    reserved_extra_invis += 1
                    gw_prot_invis_cd_until = now+290
                    if hid==GRAND_WARDEN_ID:
                        gw_invis_grace_until = now+240
                    inv_cmd,inv_cc = _make_spell_payload(now,INVIS_SPELL_ID,*spot)
                    _schedule_dynamic(now,inv_cmd,"single_break",with_pan=False,is_cc_spell=inv_cc)
                    cl_events.append(dict(event="tac_break",tick=now,hero=hid,tower=uid,xy=spot,lock=elapsed))
            gw_prot_phase_ok = (not state.recall_done) or (state.redeploy_done and not state.healer_only_recall)
            if (
                cfg.enable_gw_protection
                and state.gw_seen_alive
                and gw_prot_phase_ok
                and state.gw is not None
                and state.gw.alive
                and now >= gw_dep_t + 100
            ):
                # Count pullable future escrow troops still queued (so we NEVER exceed camp capacity!)
                def _avail_future_idxs(unit_id: int) -> list[int]:
                    return [
                        it[1] for it in queue[q_ptr:]
                        if it[1] not in cancelled_orig_idxs
                        and int(it[2].get("ct", 0)) == 7962
                        and int((it[2].get("c") or {}).get("d", 0)) == unit_id
                    ]

                hh_avail = _avail_future_idxs(HEADHUNTER_ID)
                rl_avail = _avail_future_idxs(ROCKET_LOON_ID)
                # Reserve the first two as a directional pair. Do not break a push wave.
                sm_avail = _avail_future_idxs(SUPER_MINION_ID)
                if use_pull:
                    sm_avail = sm_avail[2:]
                # FF escort is already allocated. Let GW borrow a pair from the
                # remaining reserve while leaving at least two for Duke.
                rl_count = len(rl_avail)
                if use_balloon:
                    rl_count = 2 if not main_push_started and support.balloons >= 4 else 0
                cur_spare_invis = free_invis()
                gw_aid_cur = tracked_hero_actor_id.get(GRAND_WARDEN_ID)
                def_heroes_tuple = [
                    (did_e, tx_e, ty_e, 1, bool(gw_aid_cur is not None and tgt_e == gw_aid_cur))
                    for did_e, tx_e, ty_e, tgt_e in live_enemies
                    if (28000000 <= did_e < 29000000) or (did_e in GUARDIAN_UNIT_IDS)
                ]
                # Invis-Recall mutex: if Recall is armed and either scheduled Recall is imminent (<= 4.5s)
                # OR GW/Healers already meet Emergency Recall thresholds right now, do NOT waste Invis —
                # let Recall cleanly extract GW without double-spending both spells!
                next_plan_recall_t = next(
                    (
                        it[0] + time_shift
                        for it in queue[q_ptr:]
                        if it[1] not in cancelled_orig_idxs
                        and int(it[2].get("ct", 0)) == 7495
                        and int((it[2].get("c") or {}).get("d", 0)) == RECALL_SPELL_ID
                    ),
                    None,
                )
                healer_em_now = (
                    cfg.healer_emergency_total_hp_ratio > 0.0
                    and state.max_healers_seen >= 3
                    and len(state.healers) >= 1
                    and state.healer_total_hp_ratio <= cfg.healer_emergency_total_hp_ratio + 0.03
                )
                recall_imminent = bool(
                    cfg.enable_recall
                    and has_recall
                    and not state.recall_done
                    and fb_done
                    and (
                        (next_plan_recall_t is not None and (next_plan_recall_t - now) <= 280)
                        or (cfg.gw_emergency_hp_ratio > 0.0 and state.gw.hp_ratio <= cfg.gw_emergency_hp_ratio + 0.02)
                        or healer_em_now
                    )
                )
                prot_act = decide_gw_protection(
                    archived_escort=paired_trial is not None and paired_trial.archived_escort,
                    gw=state.gw,
                    gw_recent_hp_drop=gw_recent_drop,
                    alive_defenses=state.defenses,
                    defending_heroes=def_heroes_tuple,
                    redline_tiles=gw_prot_redline,
                    deployable_grid=(_get_base_an().deployable if has_level_buildings else None),
                    fb_target=fb_target,
                    fireball_done=fb_done,
                    headhunters_left=len(hh_avail),
                    rloons_left=rl_count,
                    sminions_left=len(sm_avail),
                    spare_invis_left=cur_spare_invis,
                    can_hh=(now >= gw_prot_hh_cd_until and not ("hunter" in review and
                             tactics.hold_melee_hunter(state.gw,def_heroes_tuple))),
                    can_invis=(now >= gw_prot_invis_cd_until and not recall_imminent),
                    can_snipe_unit=(now >= gw_prot_unit_cd_until and (now - last_buildings_tick) <= 60),
                )
                if (tower_watch and "break_only" not in review and prot_act and prot_act.kind=="invis" and fb_done
                        and ("reserve_near" not in review or p11.safe_to_reserve(
                            state.gw,tower_watch.towers,live_all_bldg_hp,gw_recent_drop,state.healers))
                        and cur_spare_invis==1 and state.gw.hp_ratio>=(.44 if tower_watch.saved else .55) and gw_recent_drop<.55 and len(state.healers)>=3
                        and not any(tgt==gw_aid_cur and did_e in ts.HOUSING for did_e,_,_,tgt in live_enemies)
                        and not any(a==gw_aid_cur for _,a in tower_watch.links)
                        and any(live_all_bldg_hp.get(uid,0)>0 for uid in tower_watch.towers)):
                    if not tower_watch.saved:
                        cl_events.append(dict(event="tac_save",tick=now,hp=state.gw.hp_ratio))
                        tower_watch.saved = True
                    prot_act = None
                if prot_act is not None:
                    px, py = prot_act.cast_tile_xy
                    if prot_act.kind == "headhunter" and hh_avail:
                        cancelled_orig_idxs.add(hh_avail[-1])
                        # User rule: 1 Headhunter is enough UNLESS it dies within 2.0s (125 ticks)!
                        # Default long cooldown (12s); unlocked immediately in actorFrame if HH dies <= 2.0s!
                        gw_prot_hh_deploy_tick = now
                        gw_prot_hh_seen_alive = False
                        gw_prot_hh_cd_until = now + 750
                        _schedule_dynamic(
                            now,
                            {"ct": 7962, "c": {"base": {"t": now}, "d": HEADHUNTER_ID, "x": int(round(px * SUBTILE_SCALE)), "y": int(round(py * SUBTILE_SCALE))}},
                            prot_act.reason,
                            with_pan=False,
                        )
                        cl_events.append({"tick": now, "event": prot_act.reason, "xy": [round(px, 2), round(py, 2)]})
                    elif prot_act.kind == "invis" and cur_spare_invis > 0:
                        if "cloak_offset" in review:
                            offset = tactics.offset_warden_cloak(state.gw,(px,py),live_enemies,
                                                                 fb_target if not fb_done else None)
                            if offset is not None:
                                px,py = offset
                        reserved_extra_invis += 1
                        gw_prot_invis_cd_until = now + 290
                        gw_invis_grace_until = now + 240  # ~3.8s grace: let Healers top GW up, NEVER double-spend Recall!
                        inv_cmd, inv_is_cc = _make_spell_payload(now, INVIS_SPELL_ID, px, py)
                        _schedule_dynamic(now, inv_cmd, prot_act.reason, with_pan=False, is_cc_spell=inv_is_cc)
                        cl_events.append({"tick": now, "event": prot_act.reason, "xy": [round(px, 2), round(py, 2)]})
                    elif prot_act.kind == "rocket_loon" and rl_count >= 2:
                        if use_balloon:
                            support.balloons -= 2
                        else:
                            cancelled_orig_idxs.update(rl_avail[-2:])
                        gw_prot_unit_cd_until = now + 240
                        for rk in range(2):
                            _schedule_dynamic(
                                now + rk * 8,
                                {"ct": 7962, "c": {"base": {"t": now + rk * 8}, "d": ROCKET_LOON_ID, "x": int(round(px * SUBTILE_SCALE)), "y": int(round(py * SUBTILE_SCALE))}},
                                prot_act.reason,
                                with_pan=False,
                            )
                        cl_events.append({"tick": now, "event": prot_act.reason, "xy": [round(px, 2), round(py, 2)]})
                    elif prot_act.kind == "super_minion" and sm_avail:
                        cancelled_orig_idxs.add(sm_avail[-1])
                        gw_prot_unit_cd_until = now + 260
                        _schedule_dynamic(
                            now,
                            {"ct": 7962, "c": {"base": {"t": now}, "d": SUPER_MINION_ID, "x": int(round(px * SUBTILE_SCALE)), "y": int(round(py * SUBTILE_SCALE))}},
                            prot_act.reason,
                            with_pan=False,
                        )
                        cl_events.append({"tick": now, "event": prot_act.reason, "xy": [round(px, 2), round(py, 2)]})

            # 2a-ii. If GW is dead/recalled and spare Invisibility remains, protect live Archer Queen when AQ <= 55% HP!
            if (
                cfg.enable_gw_protection
                and (state.recall_done or (state.gw_seen_alive and (state.gw is None or not state.gw.alive)))
                and now >= gw_prot_invis_cd_until
            ):
                cur_spare_invis_aq = free_invis()
                aq_u = live_heroes.get(ARCHER_QUEEN_ID)
                if "cloak" in review and cur_spare_invis_aq>0 and now-last_actors_tick<=32:
                    protected=tactics.rescue_invis(live_heroes,push_history,now,hero_targets,
                        {b.uid:b for b in _live_targetable_buildings(support.base)},
                        phoenix_active_heroes | ({DRAGON_DUKE_ID} if now<dd_dash_until_tick else set()))
                    if protected:
                        hid,xy=protected
                        reserved_extra_invis+=1
                        gw_prot_invis_cd_until=now+310
                        spell,cc=_make_spell_payload(now,INVIS_SPELL_ID,*xy)
                        _schedule_dynamic(now,spell,"push_cloak",with_pan=False,is_cc_spell=cc)
                        cl_events.append(dict(tick=now,event="push_cloak_decision",hero=hid,xy=xy))
                elif "cloak" not in review and cur_spare_invis_aq > 0 and aq_u is not None and aq_u.alive and aq_u.hp_ratio <= 0.55:
                    reserved_extra_invis += 1
                    gw_prot_invis_cd_until = now + 310
                    inv_aq_cmd, inv_aq_cc = _make_spell_payload(now, INVIS_SPELL_ID, aq_u.tile_x, aq_u.tile_y)
                    _schedule_dynamic(now, inv_aq_cmd, "aq_protect_invis", with_pan=False, is_cc_spell=inv_aq_cc)
                    cl_events.append({
                        "tick": now,
                        "event": f"aq_protect_invis_hp{int(aq_u.hp_ratio * 100)}",
                        "xy": [round(aq_u.tile_x, 2), round(aq_u.tile_y, 2)],
                    })

            # 2a-iii. Live Closed-Loop Flame Flinger Popped-Tesla Rescue!
            # Zero Fog-of-War peek: reacts ONLY AFTER a Hidden Tesla pops within 8.8t of live Flame Flinger,
            # sending 2 Rocket Balloons (or 1 Super Minion fallback) to save FF for 30+ more seconds of funneling!
            if (
                cfg.enable_ff_gate
                and paired_trial is None
                and ff_gate_done
                and ff_live_xy is not None
                and now >= ff_tesla_rescue_cd_until
                and has_level_buildings
                and revealed_tesla_uids
            ):
                popped_near_ff = [
                    b for b in state.defenses
                    if b.data_id == 1000019
                    and b.uid in revealed_tesla_uids
                    and b.uid not in ff_rescued_tesla_uids
                    and b.hp > 0
                    and not b.hidden
                    and math.hypot(b.cx - ff_live_xy[0], b.cy - ff_live_xy[1]) <= 8.8
                ]
                if popped_near_ff:
                    from src.planning.macro_plan import nearest_redline_tile_for_defense as _rl_for_def
                    tb_ts = min(popped_near_ff, key=lambda b: math.hypot(b.cx - ff_live_xy[0], b.cy - ff_live_xy[1]))
                    b_an_ts = _get_base_an()
                    alive_vis_ts = [b for b in state.defenses if b.hp > 0 and not b.hidden]
                    rx_t, ry_t, _ = _rl_for_def(tb_ts, alive_vis_ts, b_an_ts.deployable, redline_tiles=b_an_ts.redline_tiles)
                    if math.hypot(tb_ts.cx - rx_t, tb_ts.cy - ry_t) <= 10.5:
                        reclaim_rl_ts = [
                            it[1] for it in queue[q_ptr:]
                            if it[1] not in cancelled_orig_idxs
                            and int(it[2].get("ct", 0)) == 7962
                            and int((it[2].get("c") or {}).get("d", 0)) == ROCKET_LOON_ID
                        ]
                        lane_rl_ts = int(support.balloons) if (lane and support is not None) else 0
                        avail_rl_ts = lane_rl_ts + len(reclaim_rl_ts)
                        if avail_rl_ts >= 2:
                            pulled_ts = 0
                            if lane and support is not None and support.balloons > 0:
                                tk_ts = min(2, support.balloons)
                                support.balloons -= tk_ts
                                pulled_ts += tk_ts
                            while pulled_ts < 2 and reclaim_rl_ts:
                                cancelled_orig_idxs.add(reclaim_rl_ts.pop())
                                pulled_ts += 1
                            for rk in range(pulled_ts):
                                _schedule_dynamic(
                                    now + rk * 8,
                                    {"ct": 7962, "c": {"base": {"t": now + rk * 8}, "d": ROCKET_LOON_ID, "x": int(round(rx_t * SUBTILE_SCALE)), "y": int(round(ry_t * SUBTILE_SCALE))}},
                                    "ff_tesla_rescue_rl",
                                    with_pan=False,
                                )
                            ff_rescued_tesla_uids.add(tb_ts.uid)
                            ff_tesla_rescue_cd_until = now + 180
                            cl_events.append({
                                "tick": now,
                                "event": "ff_tesla_rescue",
                                "unit": ROCKET_LOON_ID,
                                "count": pulled_ts,
                                "tesla_xy": [round(tb_ts.cx, 1), round(tb_ts.cy, 1)],
                                "xy": [round(rx_t, 2), round(ry_t, 2)],
                            })
                        else:
                            reclaim_sm_ts = [
                                it[1] for it in queue[q_ptr:]
                                if it[1] not in cancelled_orig_idxs
                                and int(it[2].get("ct", 0)) == 7962
                                and int((it[2].get("c") or {}).get("d", 0)) == SUPER_MINION_ID
                            ]
                            if reclaim_sm_ts:
                                cancelled_orig_idxs.add(reclaim_sm_ts.pop())
                                _schedule_dynamic(
                                    now,
                                    {"ct": 7962, "c": {"base": {"t": now}, "d": SUPER_MINION_ID, "x": int(round(rx_t * SUBTILE_SCALE)), "y": int(round(ry_t * SUBTILE_SCALE))}},
                                    "ff_tesla_rescue_sm",
                                    with_pan=False,
                                )
                                ff_rescued_tesla_uids.add(tb_ts.uid)
                                ff_tesla_rescue_cd_until = now + 180
                                cl_events.append({
                                    "tick": now,
                                    "event": "ff_tesla_rescue",
                                    "unit": SUPER_MINION_ID,
                                    "count": 1,
                                    "tesla_xy": [round(tb_ts.cx, 1), round(tb_ts.cy, 1)],
                                    "xy": [round(rx_t, 2), round(ry_t, 2)],
                                })

            # 2. Closed-loop Emergency Recall check (unified shared policy + pre-Fireball guard in src.skills.recall!)
            if cfg.enable_recall and has_recall and not state.recall_done and state.gw_seen_alive:
                obs_st = _observed_state(now)
                em = decide_emergency_recall(
                    obs_st,
                    planned_recall_tile_xy=planned_recall_xy,
                    gw_emergency_hp_ratio=cfg.gw_emergency_hp_ratio,
                    healer_emergency_total_hp_ratio=cfg.healer_emergency_total_hp_ratio,
                    gw_bias_tiles=0.65,
                    fireball_done=fb_done,
                    gw_recent_hp_drop=gw_recent_drop,
                    gw_invis_active=(now < gw_invis_grace_until),
                )
                if (em is None and cfg.flank_recall and lane and paired_trial is None
                        and aq_dep_idx is not None and not main_push_started and fb_done):
                    from src.skills.push_resilience import transfer_due
                    aq_move = plan_cmds[aq_dep_idx]["c"]
                    if transfer_due(now, fb_fired_at, aq_move["base"]["t"]+time_shift,
                                    (aq_move["x"]/SUBTILE_SCALE, aq_move["y"]/SUBTILE_SCALE),
                                    planned_redeploy_xy, obs_st.gw, now < gw_invis_grace_until,
                                    lead=cfg.flank_lead_ticks):
                        em = replace(decide_scheduled_recall_anchor(
                            obs_st, planned_recall_xy, gw_bias_tiles=cfg.recall_gw_bias_tiles),
                            reason="flank_recall")
                if em is not None:
                    state.recall_done = True
                    state.healer_only_recall = em.healer_only
                    ex_cl = max(0.1, min(49.9, float(em.cast_tile_xy[0])))
                    ey_cl = max(0.1, min(49.9, float(em.cast_tile_xy[1])))
                    eff_cast = _schedule_dynamic(
                        now,
                        {
                            "ct": 7495,
                            "c": {
                                "base": {"t": now},
                                "d": RECALL_SPELL_ID,
                                "x": int(round(ex_cl * SUBTILE_SCALE)),
                                "y": int(round(ey_cl * SUBTILE_SCALE)),
                            },
                        },
                        "recall_cast",
                        with_pan=True,
                    )
                    cl_events.append({
                        "tick": now,
                        "effect_tick": eff_cast,
                        "event": em.reason,
                        "gw_hp": round(obs_st.gw.hp_ratio, 3) if obs_st.gw else 0.0,
                    })
                    # Schedule redeploy after +54t beam + reaction if target known, else hold for AQ
                    rd = decide_redeploy_xy(
                        obs_st,
                        healer_only=em.healer_only,
                        planned_redeploy_tile_xy=planned_redeploy_xy,
                        has_planned_aq=has_planned_aq,
                        prefer_live_aq=False,  # User rule: recalled GW+Healers go to safe corner; only healer_only attaches to AQ!
                    )
                    if rd is not None and rd.mode == "hold_for_aq":
                        pending_redeploy_for_aq = True
                    elif rd is not None:
                        _schedule_dynamic(
                            eff_cast + RECALL_EFFECT_TICKS + 6,
                            {
                                "ct": 7760,
                                "c": {
                                    "base": {"t": eff_cast},
                                    "a": False,
                                    "i": 0,
                                    "x": int(round(rd.redeploy_tile_xy[0] * SUBTILE_SCALE)),
                                    "y": int(round(rd.redeploy_tile_xy[1] * SUBTILE_SCALE)),
                                },
                            },
                            "recall_redeploy",
                            with_pan=True,
                        )

            # 2b. Reserve for DD until the final 30s and whenever DD is below 15%.
            if use_dynamic_revive and revives_left > 0 and down_heroes:
                rdec_v = decide_revive_cast(
                    now,
                    first_deploy_tick=first_dep_t,
                    battle_deadline_tick=battle_deadline_t,
                    down_heroes=down_heroes,
                    revives_remaining=revives_left,
                    duke_hp_ratio=live_heroes[DRAGON_DUKE_ID].hp_ratio if DRAGON_DUKE_ID in live_heroes else None,
                    phoenix_active_heroes=phoenix_active_heroes,
                    alive_healers=len(state.healers),
                )
                if rdec_v is not None and rdec_v.hero_id not in revived_heroes:
                    revives_left -= 1
                    revived_heroes.add(rdec_v.hero_id)
                    down_heroes.pop(rdec_v.hero_id, None)
                    rv_cmd, rv_is_cc = _make_spell_payload(
                        now,
                        REVIVE_SPELL_ID,
                        rdec_v.cast_tile_xy[0],
                        rdec_v.cast_tile_xy[1],
                        hero_target_id=tracked_hero_actor_id.get(rdec_v.hero_id),
                    )
                    _schedule_dynamic(now, rv_cmd, rdec_v.reason, with_pan=False, is_cc_spell=rv_is_cc)

            # 2c. Closed-loop Support Spells (Totem Tank / Poison / Freeze / optional Ice Block on live heroes & threats)
            hold_garrison = False
            if (intercept and state.gw and state.gw.alive
                    and (not state.recall_done or state.redeploy_done) and not state.healer_only_recall):
                def available(sid, left):
                    return (sid not in disabled_spells and _spell_inv(sid) > 0 and
                            (left > 0 or any(i not in cancelled_orig_idxs for i in reserved_slots[sid])))
                hold_reason = None
                if cfg.budget_garrison and intercept.tick==now and intercept.threats:
                    hold_reason=budget.allocate(now,state.gw,gw_recent_drop,fb_fired_at,intercept.threats,screened_until)
                    if hold_reason and last_hold_reason!=hold_reason:
                        cl_events.append(dict(tick=now,event="garrison_wait",reason=hold_reason))
                    last_hold_reason=hold_reason
                hunters=[(x,y) for did,d,x,y,speed in intercept.threats if did==budget.HUNTER and d<=9]
                incoming=[(x,y) for did,x,y,target in live_enemies if did==budget.HUNTER
                          and target in (-1,0,tracked_hero_actor_id.get(GRAND_WARDEN_ID))
                          and math.dist((x,y),(state.gw.tile_x,state.gw.tile_y))<10.5] if cfg.hunter_screen else []
                if (cfg.hunter_screen and not screen_used and not main_push_started and not state.recall_done
                        and (not cfg.screen_with_furnace or fb_fired_at is None)
                        and not hold_reason and not intercept_pending and intercept.tick==now
                        and hunters and len(incoming)>=3 and not intercept.cover and not zone_checks
                        and now>=gw_prot_invis_cd_until and free_invis()>0
                        and INVIS_SPELL_ID not in disabled_spells and state.gw.hp_ratio>.62
                        and (fb_fired_at is not None or fb_plan_t-now>450)):
                    slots={it[2]["c"].get("d"):it[1] for it in queue[q_ptr:]
                           if it[1] not in cancelled_orig_idxs and it[2]["ct"]==7962}
                    pair=(budget.YETI,budget.MINION)
                    if all(u in slots for u in pair):
                        upcoming=[(it[2]["c"]["x"]/512,it[2]["c"]["y"]/512) for it in queue[q_ptr:]
                                  if it[1] not in cancelled_orig_idxs and it[0]+time_shift<now+370
                                  and it[2]["ct"]==7962 and it[2]["c"]["d"]==budget.FURNACE]
                        gw_point=(state.gw.tile_x,state.gw.tile_y)
                        early_oven=None
                        if lane and paired_trial is None and support.ovens and not upcoming:
                            from src.planning.macro_plan import _warden_support
                            _,spots=_warden_support(support.base,gw_point,(-100,-100),support.center)
                            if cfg.screen_with_furnace and not spots:
                                # Before the fireball the normal route may exclude every
                                # tile on the safe side. Aim the spirits at the incoming
                                # group while retaining the usual safety mask.
                                spots=sorted((p for p in support.base.furnace_tiles or ()
                                              if 2.5<=math.dist(p,gw_point)<=6.5
                                              and min(math.dist(p,h) for h in incoming)<10),
                                             key=lambda p:sum(math.dist(p,h) for h in incoming))
                            early_oven=next((p for p in spots if math.dist(p,gw_point)<8
                                and all(math.dist(p,q)>=2 for q in support.oven_spots)
                                and (not support.aq_anchor_xy or math.dist(p,support.aq_anchor_xy)>=6)
                                and not any(28000000<=u<29000000 and math.dist(p,(x,y))<10
                                            for u,x,y,_ in live_enemies)),None)
                        geometry=budget.screen_geometry(gw_point,incoming,
                            screen_allies+upcoming+([early_oven] if early_oven else []),_get_base_an().redline_tiles)
                        if cfg.screen_with_furnace and not early_oven:
                            geometry=None
                        if geometry:
                            center,bait=geometry
                            for offset,unit in zip((0,7),pair):
                                cancelled_orig_idxs.add(slots[unit])
                                _schedule_dynamic(now+offset,dict(ct=7962,c=dict(base=dict(t=now+offset),d=unit,
                                    x=round(bait[0]*512),y=round(bait[1]*512))),"screen_unit",with_pan=False)
                            spell,donated=_make_spell_payload(now,INVIS_SPELL_ID,*center)
                            cast=_schedule_dynamic(now+13,spell,"screen_invis",with_pan=False,is_cc_spell=donated)
                            reserved_extra_invis+=1
                            screened_until=cast+290
                            if lane and paired_trial is None:
                                support.screen_zone=(cast+380,center)
                                if early_oven:
                                    support.ovens-=1
                                    support.oven_spots.append(early_oven)
                                    support.next_oven=now+375
                                    # Let the first hunter lock switch to the Yeti
                                    # before exposing a static Furnace to their wave.
                                    oven_t=cast+ARM_TICKS+56 if cfg.delay_screen_furnace else now+21
                                    _schedule_dynamic(oven_t,dict(ct=7962,c=dict(base=dict(t=oven_t),
                                        d=budget.FURNACE,x=round(early_oven[0]*512),y=round(early_oven[1]*512))),
                                        "screen_furnace",with_pan=False)
                            gw_prot_invis_cd_until=screened_until
                            screen_used=True
                            hold_reason="screen_active"
                            cl_events.append(dict(tick=now,event="hunter_screen",xy=center,bait=bait,cast=cast))
                decision = None if intercept_pending or hold_reason else intercept.decide(
                    now, state.gw, available(POISON_SPELL_ID, poison_left),
                    cfg.garrison_freeze_fallback and available(FREEZE_SPELL_ID, freeze_left),
                    cfg.latency.decide_delay_ticks + cfg.latency.tap_delay_ticks)
                if decision:
                    sid = decision.spell_id
                    replaced = next((i for i in reserved_slots[sid] if i not in cancelled_orig_idxs), None)
                    if replaced is not None:
                        cancelled_orig_idxs.add(replaced)
                    elif sid == POISON_SPELL_ID:
                        poison_left -= 1
                    else:
                        freeze_left -= 1
                    payload, donated = _make_spell_payload(now, sid, *decision.cast_tile_xy)
                    scheduled = _schedule_dynamic(now, payload, decision.reason, is_cc_spell=donated)
                    intercept_pending.add(sid)
                    cl_events.append(dict(event="intercept_reserved", tick=now, scheduled=scheduled,
                                          reason=decision.reason, xy=decision.cast_tile_xy, replaced=replaced))
                hold_garrison = bool(intercept_pending) or now < intercept.hold_until or hold_reason=="screen_active"
            # Pre-Flame-Flinger proactive Furnace Poison (map-wide, before FF deploys only!).
            # Once FF is already deployed, do NOT waste Poison on Firemites locked onto a doomed FF.
            # Also never steal Poison right before an imminent Fireball (<=3.5s) or while Headhunters
            # are live on the map (let WardenIntercept / hunter_screen handle Hunters+Furnace together).
            fb_imminent_for_ff = (
                cfg.enable_fireball
                and not fb_done
                and fb_fired_at is None
                and fb_plan_t >= 0
                and (fb_plan_t + time_shift - now) <= 320
            )
            ff_due_soon = ff_waiting_furnace
            hunters_near_gw = bool(
                intercept is not None
                and intercept.tick == now
                and any(did == budget.HUNTER for did, *_ in intercept.threats)
            )
            if (
                cfg.avoid_flinger_spirits
                and paired_trial is None
                and ff_dep_idx is not None
                and not ff_emitted
                and ff_dep_idx not in cancelled_orig_idxs
                and ff_due_soon
                and not fb_imminent_for_ff
                and not hunters_near_gw
                and now >= screened_until
                and live_enemies
                and POISON_SPELL_ID not in disabled_spells
                and POISON_SPELL_ID not in intercept_pending
                and _spell_inv(POISON_SPELL_ID) > 0
                and (poison_left > 0 or any(i not in cancelled_orig_idxs for i in reserved_slots[POISON_SPELL_ID]))
                and not (
                    state.gw is not None
                    and state.gw.alive
                    and budget.wait_for_impact(now, fb_fired_at, state.gw.hp_ratio, gw_recent_drop)
                )
            ):
                active_cover = list(intercept.cover) if intercept else []
                active_cover.extend(ff_furnace_poison_zones)
                ff_p_dec = budget.poison_furnace_before_flinger(
                    live_enemies,
                    cover=active_cover,
                    now=now,
                    arm_ticks=ARM_TICKS,
                    ref_xy=ff_actual_xy,
                )
                if ff_p_dec is not None:
                    replaced = next((i for i in reserved_slots[POISON_SPELL_ID] if i not in cancelled_orig_idxs), None)
                    if replaced is not None:
                        cancelled_orig_idxs.add(replaced)
                    else:
                        poison_left -= 1
                    payload, donated = _make_spell_payload(now, POISON_SPELL_ID, *ff_p_dec.cast_tile_xy)
                    scheduled = _schedule_dynamic(now, payload, ff_p_dec.reason, is_cc_spell=donated)
                    ff_furnace_poison_zones.append((scheduled + ARM_TICKS + 860, ff_p_dec.cast_tile_xy, 3.75))
                    if intercept:
                        intercept_pending.add(POISON_SPELL_ID)
                    hold_garrison = True
                    cl_events.append(dict(
                        event="intercept_reserved",
                        tick=now,
                        scheduled=scheduled,
                        reason=ff_p_dec.reason,
                        xy=ff_p_dec.cast_tile_xy,
                        replaced=replaced,
                    ))
            if (not hold_garrison and use_poison and cfg.enable_support_spells and poison_left and live_enemies and not main_push_started
                    and not state.recall_done and now - last_buildings_tick <= 60
                    and warden_can_survive_poison(state.gw, state.defenses, gw_recent_drop)):
                gid = tracked_hero_actor_id.get(GRAND_WARDEN_ID)
                threats = [r for r in live_enemies if 28000000 <= r[0] < 29000000
                           and r[0] != DRAGON_DUKE_ID
                           and (r[3] == gid or r[3] <= 0)]
                p_dec = decide_poison_cast({GRAND_WARDEN_ID: state.gw}, threats,
                                            friendly_hero_actor_ids={gid} if gid is not None else set())
                if p_dec:
                    poison_left -= 1
                    pc, cc = _make_spell_payload(now, p_dec.spell_id, *p_dec.cast_tile_xy)
                    _schedule_dynamic(now, pc, p_dec.reason, is_cc_spell=cc)
                    cl_events.append(dict(tick=now, event="gw_poison", xy=p_dec.cast_tile_xy))
            if ("totem" in review and cfg.enable_support_spells and totem_left>0 and
                    live_heroes and now-last_actors_tick<=32 and fb_fired_at is not None):
                th=next((b for b in support.base.visible_buildings if b.data_id==1000001),None)
                down=bool(th and live_all_bldg_hp.get(th.uid,1)==0)
                decoy=tactics.guardian_decoy(live_heroes, live_enemies, down,
                                              tracked_hero_actor_id.get(GRAND_WARDEN_ID))
                if decoy:
                    guardian,xy=decoy
                    totem_left-=1
                    totem_freeze_stagger_until=now+220
                    tok,cc=_make_spell_payload(now,26000120,*xy)
                    _schedule_dynamic(now,tok,"guardian_decoy",with_pan=False,is_cc_spell=cc)
                    cl_events.append(dict(tick=now,event="decoy_decision",guardian=guardian,xy=xy))
            if cfg.enable_support_spells and main_push_started and live_heroes:
                if cfg.enable_smasher_counterplay and live_enemies and not hold_garrison:
                    from src.skills.review_tactics import decide_smasher_counterplay
                    sm_dec = decide_smasher_counterplay(
                        live_heroes,
                        live_enemies,
                        th_destroyed=(th_destroyed_tick is not None),
                        poison_left=(poison_left if POISON_SPELL_ID not in disabled_spells and _spell_inv(POISON_SPELL_ID) > 0 else 0),
                        totem_left=(totem_left if TOTEM_SPELL_ID not in disabled_spells and _spell_inv(TOTEM_SPELL_ID) > 0 else 0),
                        freeze_left=(freeze_left if (FREEZE_SPELL_ID not in disabled_spells and _spell_inv(FREEZE_SPELL_ID) > 0 and now >= totem_freeze_stagger_until) else 0),
                        smasher_already_poisoned=smasher_poison_cast,
                        early_decoy=reserve_decoy,
                    )
                    if sm_dec is not None:
                        sm_sid, (sm_x, sm_y), sm_reason = sm_dec
                        if sm_sid == TOTEM_SPELL_ID:
                            totem_left -= 1
                            totem_freeze_stagger_until = now + 220
                        elif sm_sid == POISON_SPELL_ID:
                            poison_left -= 1
                            smasher_poison_cast = True
                        elif sm_sid == FREEZE_SPELL_ID:
                            freeze_left -= 1
                        sm_cmd, sm_cc = _make_spell_payload(now, sm_sid, sm_x, sm_y)
                        eff_sm = _schedule_dynamic(now, sm_cmd, sm_reason, with_pan=False, is_cc_spell=sm_cc)
                        cl_events.append({
                            "tick": now,
                            "scheduled_tick": eff_sm,
                            "event": f"{sm_reason}_scheduled",
                            "spell_id": sm_sid,
                            "xy": [sm_x, sm_y],
                        })
                if totem_left > 0 and not reserve_decoy and (now - last_buildings_tick) <= 36:
                    # On Smasher bases, reserve Totem for post-TH enraged Smasher unless a push hero is critically low (<= 0.50)
                    smasher_alive_pre_th = (
                        cfg.enable_smasher_counterplay
                        and th_destroyed_tick is None
                        and any(d_e == 4000170 for d_e, *_ in live_enemies)
                    )
                    t_dec = decide_totem_cast(
                        live_heroes,
                        state.defenses,
                        hp_trigger=(0.50 if smasher_alive_pre_th else 0.82),
                    )
                    if t_dec is not None:
                        totem_left -= 1
                        totem_freeze_stagger_until = now + 220  # Let Totem stun & soak ~3.5s before spending Freeze!
                        t_cmd, t_is_cc = _make_spell_payload(
                            now, t_dec.spell_id, t_dec.cast_tile_xy[0], t_dec.cast_tile_xy[1]
                        )
                        _schedule_dynamic(now, t_cmd, t_dec.reason, with_pan=False, is_cc_spell=t_is_cc)
                if ice_block_left > 0:
                    ib_dec = decide_ice_block_cast(live_heroes, hp_trigger=0.52)
                    if ib_dec is not None:
                        ice_block_left -= 1
                        ib_cmd, ib_is_cc = _make_spell_payload(
                            now, ib_dec.spell_id, ib_dec.cast_tile_xy[0], ib_dec.cast_tile_xy[1]
                        )
                        _schedule_dynamic(now, ib_cmd, ib_dec.reason, with_pan=False, is_cc_spell=ib_is_cc)
                if not hold_garrison and poison_left > 0 and live_enemies:
                    p_dec = decide_poison_cast(
                        live_heroes,
                        live_enemies,
                        friendly_hero_actor_ids=set(tracked_hero_actor_id.values()),
                        ignored_hero_ids=({DRAGON_DUKE_ID} if now < dd_dash_until_tick else set()) |
                            (set() if not use_poison or warden_can_survive_poison(state.gw, state.defenses, gw_recent_drop)
                             else {GRAND_WARDEN_ID}),
                    )
                    if p_dec is not None:
                        poison_left -= 1
                        p_cmd, p_is_cc = _make_spell_payload(
                            now, p_dec.spell_id, p_dec.cast_tile_xy[0], p_dec.cast_tile_xy[1]
                        )
                        _schedule_dynamic(now, p_cmd, p_dec.reason, with_pan=False, is_cc_spell=p_is_cc)
                # CRITICAL: NEVER cast Freeze on stale building HP! Require fresh buildings=True within <= 36 ticks!
                if not hold_garrison and freeze_left > 0 and now >= totem_freeze_stagger_until and (now - last_buildings_tick) <= 36:
                    f_dec = decide_freeze_cast(live_heroes, state.defenses)
                    if f_dec is not None:
                        freeze_left -= 1
                        f_cmd, f_is_cc = _make_spell_payload(
                            now, f_dec.spell_id, f_dec.cast_tile_xy[0], f_dec.cast_tile_xy[1]
                        )
                        _schedule_dynamic(now, f_cmd, f_dec.reason, with_pan=False, is_cc_spell=f_is_cc)

            # 3. Choose adaptive next_tick & minimal state flags (event-driven!)
            next_plan_t = (queue[q_ptr][0] + time_shift) if q_ptr < len(queue) else end_tick
            next_dyn_t = pending_dynamic_cmds[0][0] if pending_dynamic_cmds else end_tick
            next_event_t = min(end_tick, next_plan_t, next_dyn_t)

            # Are we waiting on an active gate (outer-clear or Fireball gate)?
            waiting_outer = (
                cfg.enable_fireball and pre_fb_invis_idxs and q_ptr < len(queue)
                and queue[q_ptr][1] == pre_fb_invis_idxs[0] and not fb_solved and outer_wait_start is not None
            )
            waiting_fb_gate = (
                cfg.enable_fireball and fb_idx is not None and q_ptr < len(queue)
                and queue[q_ptr][1] == fb_idx and fb_gate_wait_start is not None
            )
            need_fb_poll = (
                cfg.enable_fireball and not fb_done and fb_idx is not None
                and (
                    waiting_outer
                    or waiting_fb_gate
                    or (late_cover and q_ptr < len(queue) and queue[q_ptr][1] == fb_idx and next_plan_t <= now+80)
                    or (pre_fb_invis_idxs and q_ptr < len(queue) and queue[q_ptr][1] in (pre_fb_invis_idxs[0], fb_idx) and next_plan_t <= now + 80)
                )
            )
            need_recall_poll = (
                cfg.enable_recall and has_recall and not state.recall_done and GRAND_WARDEN_ID in state.hero_deploy_ticks
            )
            has_post_recall_prot_res = (
                free_invis() > 0
                or any(
                    it[1] not in cancelled_orig_idxs and it[2].get("ct") == 7962 and it[2].get("c", {}).get("d") == HEADHUNTER_ID
                    for it in queue[q_ptr:]
                )
            )
            need_post_recall_gw_poll = (
                cfg.enable_gw_protection
                and state.redeploy_done
                and not state.healer_only_recall
                and state.gw is not None
                and state.gw.alive
                and has_post_recall_prot_res
            )
            need_support_poll = cfg.enable_support_spells and main_push_started and (
                totem_left > 0 or ice_block_left > 0 or poison_left > 0 or freeze_left > 0)
            need_revive_poll = (
                (use_dynamic_revive and revives_left > 0 and bool(state.hero_deploy_ticks))
                or bool(pending_revive_audits)
            )

            hero_damaged_for_bldg_spell = (
                (totem_left > 0 or (freeze_left > 0 and now >= totem_freeze_stagger_until))
                and any(
                    h.alive and h.hp_ratio < 0.85
                    for hid, h in live_heroes.items()
                    if hid in (ARCHER_QUEEN_ID, BARBARIAN_KING_ID, DRAGON_DUKE_ID)
                )
            )

            if snipe_need_refresh or ff_need_refresh or ff_furnace_need_refresh or aq_jit_need_refresh:
                step_cap = 2
                need_b, need_a = True, True
            elif waiting_outer:
                step_cap = 8
                need_b, need_a = True, True
            elif waiting_fb_gate:
                step_cap = 4
                need_b, need_a = True, True
            elif need_fb_poll:
                step_cap = 4
                need_b, need_a = True, True
            elif need_recall_poll:
                # Tight 6t step when GW HP < 60% OR surviving Healer HP pool < 72%, else relaxed 28t step!
                gw_hp = state.gw.hp_ratio if (state.gw and state.gw.alive) else 1.0
                healer_low = state.max_healers_seen >= 3 and state.healer_total_hp_ratio < 0.72
                gw_prot_needs_b = bool(cfg.enable_gw_protection and gw_hp < 0.78 and (now - last_buildings_tick) > 48)
                ff_tesla_needs_b = bool(
                    cfg.enable_ff_gate and ff_gate_done and ff_live_xy is not None
                    and bool(revealed_tesla_uids - ff_rescued_tesla_uids)
                    and (now - last_buildings_tick) > 20
                )
                step_cap = 6 if (gw_hp < 0.65 or healer_low) else 24
                at_fb_boundary = (
                    cfg.enable_fireball and not fb_done and q_ptr < len(queue)
                    and ((pre_fb_invis_idxs and queue[q_ptr][1] == pre_fb_invis_idxs[0]) or (fb_idx is not None and queue[q_ptr][1] == fb_idx))
                    and next_event_t <= now + step_cap
                )
                bldg_spell_needs_fresh = need_support_poll and hero_damaged_for_bldg_spell
                if bldg_spell_needs_fresh and (now - last_buildings_tick) > 36:
                    step_cap = min(step_cap, 4)
                need_b, need_a = (at_fb_boundary or bldg_spell_needs_fresh or gw_prot_needs_b or ff_tesla_needs_b), True
            elif need_support_poll or need_post_recall_gw_poll:
                if need_support_poll and hero_damaged_for_bldg_spell and (now - last_buildings_tick) > 36:
                    step_cap = 4
                    need_b, need_a = True, True
                else:
                    step_cap = 16 if need_post_recall_gw_poll else 20
                    need_b, need_a = bool(need_support_poll and hero_damaged_for_bldg_spell), True
            elif need_revive_poll:
                step_cap = 48  # Low-overhead 0.77s hero KO check until Revive is spent
                need_b, need_a = False, True
            else:
                step_cap = end_tick - now
                need_b, need_a = False, False

            if (intercept and GRAND_WARDEN_ID in state.hero_deploy_ticks
                    and (not state.recall_done or state.redeploy_done)
                    and (state.gw is not None and state.gw.alive or not state.gw_seen_alive or state.redeploy_done)
                    and (poison_left or freeze_left or any(i not in cancelled_orig_idxs
                         for slots in reserved_slots.values() for i in slots))):
                # Do not shift existing recall/FB gates on ice-only defenses.
                if not need_a:
                    step_cap = min(step_cap, 20)
                    need_a = True
            if cfg.avoid_flinger_spirits and paired_trial is None and ff_dep_idx is not None and not ff_emitted:
                if ff_waiting_furnace:
                    step_cap = min(step_cap, 16)
                    need_a = True
                elif not need_a and (poison_left or any(i not in cancelled_orig_idxs for i in reserved_slots[POISON_SPELL_ID])):
                    step_cap = min(step_cap, 20)
                    need_a = True
            if lane and support.due(now, state, dd_dash_until_tick):
                need_b, need_a = True, True
                step_cap = min(step_cap, 12)
            next_tick = min(end_tick, max(now + 1, min(next_event_t, now + step_cap)))
            if waiting_outer or waiting_fb_gate or snipe_need_refresh or ff_need_refresh or ff_furnace_need_refresh or aq_jit_need_refresh:
                next_tick = min(end_tick, now + step_cap)
            # Zero-stall lookahead: if this step lands directly on ff_dep_idx, snipe_trigger_idx,
            # or aq_dep_idx, prefetch buildings=True on arrival so no-op gates add ZERO 2-tick drift!
            if q_ptr < len(queue) and next_tick >= (queue[q_ptr][0] + time_shift):
                arriving_oidx = queue[q_ptr][1]
                if (
                    (cfg.enable_ff_gate and not ff_gate_done and arriving_oidx == ff_dep_idx)
                    or (cfg.enable_ff_gate and arriving_oidx in ff_trash_idxs)
                    or (cfg.enable_jit_aq_reaim and not aq_jit_done and arriving_oidx == aq_dep_idx)
                    or (not snipe_reaim_done and arriving_oidx == snipe_trigger_idx)
                ):
                    need_b = True
                if cfg.avoid_flinger_spirits and paired_trial is None and arriving_oidx == ff_dep_idx:
                    need_a = True

            # 4. Apply single-point execution XY noise ONCE right at final emission boundary!
            noise_meta_batch: list[dict[str, Any]] = []
            if noise_inj is not None and emit_cmds:
                for src_id, ec in zip(source_ids, emit_cmds):
                    noise_meta = noise_inj.perturb_xy_in_place(ec, now)
                    if paired_trial is not None:
                        paired_trial.record(src_id, ec, noise_meta)
                    noise_meta_batch.append(noise_meta)

            # Advance native simulation with strict per-command receipt & effect audit!
            has_cc_spell_in_batch = any(emit_cc_flags)
            want_spells_audit = bool(cfg.audit_cc_effects and has_cc_spell_in_batch)
            intercept_audit = bool(intercept and any(e["ct"] == 7495 and e["c"].get("d") in reserved_slots for e in emit_cmds))
            want_actors_audit = bool(need_a or want_spells_audit)
            alive_heroes_before_step = {hid for hid, h in live_heroes.items() if h.alive}
            prev_step_tick = now

            has_revive_in_batch = any(
                c.get("ct") == 7495 and c.get("c", {}).get("d") == REVIVE_SPELL_ID
                for c in emit_cmds
            )
            if want_spells_audit:
                if has_revive_in_batch:
                    # Revive DeployTime(50t)+HitTime(25t)=75t -> sample right at +85t before battle jumps to end!
                    next_tick = min(end_tick, now + 85)
                elif next_tick - now < 25:
                    # Ensure enough post-cast ticks (~25t) to observe Freeze/Ice Block spell zone spawn
                    next_tick = min(end_tick, now + 25)

            # LIVE reports the zone at the observation boundary. Don't skip
            # the whole lifetime after the last card or delay any earlier order.
            if intercept_pending or zone_checks:
                for cast_t in [v[0] for v in zone_checks.values()] + ([now] if intercept_audit else []):
                    if now < cast_t + ARM_TICKS:
                        next_tick = min(next_tick, cast_t + ARM_TICKS)

            if unified and confirmed_first_dep_t is None and emit_cmds:
                next_tick = min(next_tick, now + BATTLE_DURATION_TICKS + 64)
                # Independent actor evidence for multi-command batches (null receipts).
                want_actors_audit = True
            if unified and confirmed_first_dep_t is not None and now > battle_deadline_t:
                assert not emit_cmds
                next_tick = end_tick
            try:
                wizard_receipts = []
                flags = dict(buildings=need_b, actors=want_actors_audit, actor_visuals=want_actors_audit,
                             spells=want_spells_audit or intercept_audit or bool(zone_checks))
                if tower_watch and tower_watch.towers and free_invis()>0:
                    flags["projectiles"] = True
                if (wizard_steps and wizard_steps.left and main_push_started and has_level_buildings
                        and next_tick > first_dep_t + 5125 and now < battle_deadline_t):
                    calls_before = wizard_steps.calls
                    res, wizard_receipts = wizard_steps.advance(
                        sess, now, next_tick, emit_cmds, flags, first_dep_t, _get_base_an(),
                        lambda frame, rev: _sync_defenses_from_frame(base_defs, frame, revealed_tesla_uids=rev),
                        revealed_tesla_uids)
                    step_calls += wizard_steps.calls - calls_before
                else:
                    res = sess.live_step(next_tick, emit_cmds, **flags)
                    step_calls += 1
            except Exception as exc:
                # P4.5-2 strict rule: NEVER swallow batch errors and silently continue scoring!
                runtime_err_msg = f"live_step_error@tick={now}: {type(exc).__name__}: {exc}"
                if emit_cmds:
                    batch_idx += 1
                    audit_records.extend(
                        parse_command_receipts(
                            emit_cmds,
                            None,
                            batch_index=batch_idx,
                            start_cmd_id=next_cmd_id,
                            tick=now,
                            tags=emit_tags,
                            donated_flags=emit_cc_flags,
                            batch_error=runtime_err_msg,
                        )
                    )
                    next_cmd_id += len(emit_cmds)
                break

            if tower_watch:
                tower_watch.observe(res.get("beamFrames",[]))
            last_res = res
            actual_final_t = int(res.get("finalTick", next_tick))
            now = min(next_tick, actual_final_t) if actual_final_t > prev_step_tick else next_tick
            state.tick = now
            state.destruction = int(res.get("destruction", 0))
            state.stars = int(res.get("stars", 0))
            if th_destroyed_tick is None and ((state.stars >= 2) or (state.stars == 1 and state.destruction < 50)):
                th_destroyed_tick = now

            if first_100_range is None and (state.destruction >= 100 or state.stars == 3):
                if actual_final_t < next_tick:
                    first_100_range = (actual_final_t, actual_final_t)
                else:
                    first_100_range = (prev_step_tick, now)

            if need_b and "frame" in res:
                if isinstance(res["frame"], dict) and "buildings" in res["frame"]:
                    live_all_bldg_hp = {}
                    for r in res["frame"]["buildings"]:
                        if isinstance(r, dict) and "id" in r:
                            b_uid_f = int(r["id"])
                            b_hp_f = int(round(float(r.get("hp", 0))))
                            live_all_bldg_hp[b_uid_f] = b_hp_f
                            if b_uid_f in hidden_tesla_meta:
                                b_mhp_f = int(round(float(r.get("maxHp", 0))))
                                if b_uid_f not in tesla_max_hp and b_mhp_f > 0:
                                    tesla_max_hp[b_uid_f] = b_mhp_f
                                if state.destruction >= 51 or (0 < b_hp_f < tesla_max_hp.get(b_uid_f, b_hp_f)):
                                    revealed_tesla_uids.add(b_uid_f)
                state.defenses = _sync_defenses_from_frame(base_defs, res["frame"], revealed_tesla_uids=revealed_tesla_uids)
                last_buildings_tick = now
            alive_heroes_after_step: set[int] = set()
            if want_actors_audit:
                prev_gw = _extract_actors_into_state(state, res, prev_gw=prev_gw)
                if state.gw is not None and state.gw.alive:
                    gw_hp_hist.append((now, state.gw.hp_ratio))
                if (use_dynamic_revive and revives_left > 0) or cfg.enable_support_spells or cfg.enable_gw_protection or cfg.avoid_flinger_spirits or want_spells_audit:
                    af = res.get("actorFrame")
                    avf = res.get("actorVisualFrame")
                    if isinstance(af, list) and len(af) >= 2 and isinstance(avf, list) and len(avf) >= 2:
                        allies_set = {int(r[0]) for r in avf[1] if int(r[1]) == 0}
                        enemies_target = {
                            int(r[0]): (int(r[5]) if len(r) >= 6 and r[5] is not None else 0)
                            for r in avf[1]
                            if int(r[1]) == 1
                        }
                        alive_hids: set[int] = set()
                        new_live_heroes: dict[int, UnitSnapshot] = {}
                        new_enemies: list[tuple[int, float, float, int]] = []
                        if check_cc:
                            cc_support = []
                        for row in af[1]:
                            aid_r = int(row[0])
                            hp_r = float(row[4])
                            if hp_r <= 0.0:
                                continue
                            did_r = int(row[1])
                            tx_r = float(row[2]) / SUBTILE_SCALE
                            ty_r = float(row[3]) / SUBTILE_SCALE
                            if aid_r in allies_set:
                                if check_cc and did_r in (FURNACE_ID,SUPER_MINION_ID,4000152):
                                    cc_support.append((tx_r,ty_r))
                                if did_r in (DRAGON_DUKE_ID, ARCHER_QUEEN_ID, BARBARIAN_KING_ID, GRAND_WARDEN_ID):
                                    mhp_r = max(1.0, float(row[5])) if len(row) > 5 else max(1.0, hp_r)
                                    alive_hids.add(did_r)
                                    tracked_hero_xy[did_r] = (tx_r, ty_r)
                                    tracked_hero_actor_id[did_r] = aid_r
                                    down_heroes.pop(did_r, None)
                                    if did_r in phoenix_hero_ids and hp_r <= 1.5:
                                        phoenix_active_heroes.add(did_r)
                                    else:
                                        phoenix_active_heroes.discard(did_r)
                                    new_live_heroes[did_r] = UnitSnapshot(did_r, tx_r, ty_r, hp_r / mhp_r, True)
                            elif aid_r in enemies_target:
                                new_enemies.append((did_r, tx_r, ty_r, enemies_target[aid_r]))
                                if (check_cc and did_r in ts.HOUSING and aid_r not in cc_seen
                                        and math.dist((tx_r,ty_r),cc_center)<4 and sum(cc_seen.values())<60):
                                    cc_seen[aid_r] = ts.HOUSING[did_r]
                                    last_spawn = now
                                    if pull_tick is not None:
                                        cl_events.append(dict(event="tac_spawn",tick=now,unit=did_r,
                                                              housing=sum(cc_seen.values()),xy=[tx_r,ty_r]))
                                # Any defending CC troop (non-hero, non-guardian, non-builder) proves CC is lured!
                                if not (28000000 <= did_r < 29000000) and did_r not in GUARDIAN_UNIT_IDS and did_r != 4000088:
                                    cc_lured = (pull_tick is None or sum(cc_seen.values())>=60)
                        last_alive_allies = sum(1 for row in af[1] if int(row[0]) in allies_set and float(row[4]) > 0.0)
                        # Track Flame Flinger survival time & live XY (for popped-Tesla rescue) &
                        # fast Headhunter death (<= 2.0s -> immediately allow backup Headhunter!)
                        live_ally_hh = 0
                        ff_seen_this_step: tuple[float, float] | None = None
                        screen_allies=[]
                        ff_actor_id=None
                        for row in af[1]:
                            if int(row[0]) in allies_set and float(row[4]) > 0.0:
                                did_a = int(row[1])
                                if cfg.hunter_screen and did_a in (budget.MINION,budget.FURNACE,budget.YETI):
                                    screen_allies.append((row[2]/512,row[3]/512))
                                if did_a == 4000091:
                                    ff_actor_id=int(row[0])
                                    if ff_first_alive_tick is None:
                                        ff_first_alive_tick = now
                                    ff_last_alive_tick = now
                                    ff_seen_this_step = (float(row[2]) / SUBTILE_SCALE, float(row[3]) / SUBTILE_SCALE)
                                elif did_a == HEADHUNTER_ID:
                                    live_ally_hh += 1
                        ff_live_xy = ff_seen_this_step
                        if gw_prot_hh_deploy_tick > 0:
                            dt_hh = now - gw_prot_hh_deploy_tick
                            if live_ally_hh > 0 and dt_hh <= 140:
                                gw_prot_hh_seen_alive = True
                            elif gw_prot_hh_seen_alive and live_ally_hh == 0 and dt_hh <= 130:
                                # Headhunter died within 2.0s of deployment -> immediately unlock 2nd HH!
                                gw_prot_hh_cd_until = now + (220 if "hunter" in review else 0)
                                gw_prot_hh_deploy_tick = -9999
                                cl_events.append({"tick": now, "event": "gw_protect_hh_fast_death_unlock", "survived_ticks": dt_hh})
                        # Fog-of-War Tesla trigger detection: any allied unit within 6.2t reveals a Hidden Tesla!
                        if hidden_tesla_meta and len(revealed_tesla_uids) < len(hidden_tesla_meta):
                            newly_rev_ts = False
                            for row in af[1]:
                                if int(row[0]) in allies_set and float(row[4]) > 0.0:
                                    ax_t = float(row[2]) / SUBTILE_SCALE
                                    ay_t = float(row[3]) / SUBTILE_SCALE
                                    for t_uid, tb_obj in hidden_tesla_meta.items():
                                        if t_uid not in revealed_tesla_uids:
                                            if math.hypot(ax_t - tb_obj.cx, ay_t - tb_obj.cy) <= 6.2:
                                                revealed_tesla_uids.add(t_uid)
                                                newly_rev_ts = True
                            if newly_rev_ts:
                                state.defenses = tuple(
                                    replace(b, hidden=False) if b.uid in revealed_tesla_uids else b
                                    for b in state.defenses
                                )
                        live_heroes = new_live_heroes
                        if check_barch:
                            for hid,h in live_heroes.items():
                                trail[hid] = [v for v in trail.get(hid,[]) if now-v[0]<=300]+[(now,h.tile_x,h.tile_y)]
                        if "cloak" in review or check_barch or tower_watch:
                            locks={int(r[0]):int(r[5] or 0) for r in avf[1] if len(r)>5 and r[1]==0}
                            hero_targets={hid:locks.get(aid,0) for hid,aid in tracked_hero_actor_id.items()}
                            for hid,h in live_heroes.items():
                                prev=[p for p in push_history.get(hid,[]) if now-p[0]<=64]
                                push_history[hid]=prev+[(now,h.hp_ratio)]
                        live_enemies = new_enemies
                        last_actors_tick = now
                        if intercept:
                            intercept.observe(now, state.gw, tracked_hero_actor_id.get(GRAND_WARDEN_ID),
                                ((a[0], a[1], a[2]/SUBTILE_SCALE, a[3]/SUBTILE_SCALE, enemies_target[a[0]])
                                 for a in af[1] if a[0] in enemies_target and a[4] > 0))
                        alive_heroes_after_step = set(alive_hids)
                        for hid in (DRAGON_DUKE_ID, ARCHER_QUEEN_ID, BARBARIAN_KING_ID, GRAND_WARDEN_ID):
                            if hid not in alive_hids:
                                phoenix_active_heroes.discard(hid)
                            if hid in tracked_hero_xy and hid not in alive_hids and hid not in down_heroes and hid not in revived_heroes:
                                down_heroes[hid] = (now, tracked_hero_xy[hid])

            if emit_cmds:
                all_executed_cmds.extend(copy.deepcopy(emit_cmds))
                batch_idx += 1
                zones_seen: set[int] | None = None
                if want_spells_audit or intercept_audit:
                    zones_seen = {
                        int(row[1])
                        for sf in (res.get("spellFrames") or [])
                        for row in sf[1]
                    }
                new_recs = parse_command_receipts(
                    emit_cmds,
                    res.get("commandApplied"),
                    batch_index=batch_idx,
                    start_cmd_id=next_cmd_id,
                    tick=prev_step_tick,
                    tags=emit_tags,
                    donated_flags=emit_cc_flags,
                    spell_zones_seen=zones_seen,
                    revived_hero_ids_before=alive_heroes_before_step if want_actors_audit else None,
                    revived_hero_ids_after=alive_heroes_after_step if want_actors_audit else None,
                )
                # P4.9.1: Register first-deploy clock start STRICTLY at submission tick (prev_step_tick, NEVER post-step `now`!),
                # and ONLY confirm after inspecting per-command receipts / independent state evidence!
                for rec_i, rec in enumerate(new_recs):
                    if intercept and rec.ct == 7495 and rec.data_id in reserved_slots:
                        sid = rec.data_id
                        confirmed = rec.receipt == "true" or rec.effect_status == "spell_zone_seen"
                        payload = emit_cmds[rec_i]["c"]
                        if confirmed:
                            intercept.add_zone(sid,prev_step_tick,(payload["x"]/512, payload["y"]/512))
                        if sid in intercept_pending and emit_tags[rec_i].startswith(("gw_poison_", "gw_freeze_")):
                            zone_checks[sid] = (prev_step_tick, rec, (payload["x"]/512, payload["y"]/512), confirmed)
                            if confirmed:
                                intercept_pending.discard(sid)
                    if rec.ct == 7495 and rec.data_id == INVIS_SPELL_ID:
                        if source_ids[rec_i] in pre_fb_invis_idxs or emit_tags[rec_i] == "fb_emergency_blocker_invis":
                            emitted_blocker_invis_ticks.append(int(prev_step_tick))
                            accepted = rec.receipt == "true" or rec.effect_status == "spell_zone_seen"
                            if accepted:
                                payload = emit_cmds[rec_i]["c"]
                                deployed_invis.append((payload["x"] / SUBTILE_SCALE, payload["y"] / SUBTILE_SCALE, prev_step_tick))
                            else:
                                cl_events.append(dict(event="invis_unconfirmed", tick=prev_step_tick,
                                                      receipt=rec.receipt, tag=emit_tags[rec_i]))
                        elif source_ids[rec_i] in pre_fb_landing_invis_idxs:
                            emitted_landing_invis_ticks.append(int(prev_step_tick))
                        else:
                            emitted_post_fb_invis_ticks.append(int(prev_step_tick))
                    if rec.ct == 7495 and emit_tags[rec_i].startswith("smasher_"):
                        smasher_cast_records.append({
                            "cmd_id": rec.cmd_id,
                            "tick": int(prev_step_tick),
                            "tag": emit_tags[rec_i],
                            "spell_id": rec.data_id,
                            "receipt": rec.receipt,
                        })
                    if rec.ct == 7962 and rec.data_id == 4000004:
                        src_w = source_ids[rec_i]
                        if src_w is not None and phase_roles.get(src_w) == "gw_tesla_probe_wb":
                            wb_probe_emitted += 1
                        elif src_w is not None and src_w in aq_wb_emitted_orig_idxs:
                            wb_aq_emitted += 1
                        else:
                            wb_legacy_bk_emitted += 1
                    if rec.ct in DEPLOY_CMD_TYPES:
                        if submitted_first_dep_t is None:
                            submitted_first_dep_t = int(prev_step_tick)
                            first_obs_dep_t = int(now)
                        if confirmed_first_dep_t is None:
                            if rec.receipt == "true":
                                confirmed_first_dep_t = int(prev_step_tick)
                                first_obs_dep_t = int(now)
                                clock_start_evidence = "receipt_true"
                                first_dep_t = confirmed_first_dep_t
                                battle_deadline_t = first_dep_t + BATTLE_DURATION_TICKS
                            elif rec.effect_status in ("spell_zone_seen", "hero_revived"):
                                confirmed_first_dep_t = int(prev_step_tick)
                                first_obs_dep_t = int(now)
                                clock_start_evidence = "state_evidence"
                                first_dep_t = confirmed_first_dep_t
                                battle_deadline_t = first_dep_t + BATTLE_DURATION_TICKS
                            elif rec.receipt == "false" and rec.effect_status == "rejected":
                                # Rejected deploy does NOT start the battle clock — keep searching subsequent commands!
                                pass
                            elif (
                                (last_alive_allies is not None and last_alive_allies > 0)
                                or state.destruction > 0
                                or bool(live_heroes)
                            ):
                                confirmed_first_dep_t = int(prev_step_tick)
                                first_obs_dep_t = int(now)
                                clock_start_evidence = "state_evidence"
                                first_dep_t = confirmed_first_dep_t
                                battle_deadline_t = first_dep_t + BATTLE_DURATION_TICKS
                            elif clock_start_evidence == "unconfirmed":
                                clock_start_evidence = "submitted_unverified"
                                uncertain_drop = prev_step_tick
                            if confirmed_first_dep_t is not None:
                                if uncertain_drop is not None and uncertain_drop < confirmed_first_dep_t:
                                    clock_start_evidence = "earlier_drop_unverified"
                                if unified:
                                    end_tick = min(LIVE_STEP_MAX_TICKS, battle_deadline_t + 64)
                    if rec_i < len(noise_meta_batch) and noise_meta_batch[rec_i]:
                        rec.evidence["noise"] = noise_meta_batch[rec_i]
                    rec_idx = len(audit_records)
                    audit_records.append(rec)
                    # Revive Spell DeployTimeMS(800ms=50t) + HitTimeMS(400ms=25t) = 75t -> verify hero resurrection at >= +85t!
                    if cfg.audit_cc_effects and rec.ct == 7495 and rec.data_id == REVIVE_SPELL_ID and rec.effect_status != "hero_revived":
                        pending_revive_audits.append((rec_idx, prev_step_tick + 85, set(alive_heroes_before_step)))
                next_cmd_id += len(emit_cmds)

            for wt, wc, applied, event in wizard_receipts:
                all_executed_cmds.append(wc)
                batch_idx += 1
                wr = parse_command_receipts([wc], applied, batch_index=batch_idx,
                    start_cmd_id=next_cmd_id, tick=wt, tags=[event["event"]], donated_flags=[False])[0]
                wr.evidence["noise"] = event["noise"]
                event["receipt"] = wr.receipt
                audit_records.append(wr)
                next_cmd_id += 1

            # Donated Freeze can return false before its zone becomes visible.
            # Poll subsequent normal steps without advancing past queued actions.
            for sid,(cast,rec,xy,confirmed) in list(zone_checks.items()):
                matches = [(t,z) for t,zones in (res.get("spellFrames") or []) for z in zones
                           if len(z)>=6 and z[1]==sid and t>=cast and
                           math.dist(xy,(z[2]/512,z[3]/512)) < .25]
                if matches:
                    rec.effect_status = "spell_zone_seen"
                    rec.evidence["spell_zone_seen"] = True
                    if not confirmed:
                        intercept.add_zone(sid,cast,xy)
                        intercept_pending.discard(sid)
                        confirmed = True
                        zone_checks[sid] = (cast,rec,xy,True)
                active = next((t for t,z in matches if z[5]),None)
                if active is not None or now >= cast+110:
                    cl_events.append(dict(event="intercept_confirmed" if active is not None else "intercept_uncertain",
                                          tick=cast, spell=sid, receipt=rec.receipt, active_tick=active,
                                          evidence=rec.effect_status))
                    intercept_pending.discard(sid)
                    del zone_checks[sid]

            # Resolve deferred Revive resurrection checks once >= +85 ticks have elapsed!
            if pending_revive_audits and want_actors_audit:
                still_pending: list[tuple[int, int, set[int]]] = []
                for rec_idx, check_t, before_set in pending_revive_audits:
                    if now < check_t:
                        still_pending.append((rec_idx, check_t, before_set))
                        continue
                    newly_alive = sorted(alive_heroes_after_step - before_set)
                    rec = audit_records[rec_idx]
                    if newly_alive:
                        rec.effect_status = "hero_revived"
                        rec.evidence["newly_alive_heroes"] = newly_alive
                        rec.evidence["verified_at_tick"] = now
                        if rec.receipt == "false" and rec.is_donated_cc_spell:
                            rec.evidence["receipt_vs_effect_note"] = "cc_revive_hero_confirmed_despite_owned_inv_receipt_false"
                pending_revive_audits = still_pending

            # Save shallow snapshot for explicit obs_delay_ticks lookup (keep last ~8 snapshots)
            if need_a or need_b:
                snap_copy = BattleState(
                    tick=state.tick,
                    gw=state.gw,
                    gw_seen_alive=state.gw_seen_alive,
                    last_gw_tile_xy=state.last_gw_tile_xy,
                    aq=state.aq,
                    last_aq_deploy_tile_xy=state.last_aq_deploy_tile_xy,
                    healers=state.healers,
                    last_healer_centroid_tiles=state.last_healer_centroid_tiles,
                    defenses=state.defenses,
                    deployed_invis=tuple(deployed_invis),
                    hero_deploy_ticks=dict(state.hero_deploy_ticks),
                    recall_done=state.recall_done,
                    redeploy_done=state.redeploy_done,
                    healer_only_recall=state.healer_only_recall,
                    destruction=state.destruction,
                    stars=state.stars,
                )
                obs_history.append((now, snap_copy))
                if len(obs_history) > 12:
                    obs_history.pop(0)

            if res.get("ended") or res.get("contextFinished") or state.destruction >= 100:
                break

    clock = classify_battle_clock(
        last_res,
        mode=cfg.eval_mode,
        first_cmd_tick=first_cmd_t,
        first_deploy_tick=confirmed_first_dep_t if confirmed_first_dep_t is not None else submitted_first_dep_t,
        requested_end_tick=end_tick,
        first_100_tick_range=first_100_range,
        runtime_error=runtime_err_msg,
        planned_first_deploy_tick=planned_first_dep_t,
        scheduled_first_deploy_tick=scheduled_first_dep_t,
        submitted_first_deploy_tick=submitted_first_dep_t,
        confirmed_first_deploy_tick=confirmed_first_dep_t,
        first_observed_deploy_tick=first_obs_dep_t,
        effective_first_deploy_tick=confirmed_first_dep_t if confirmed_first_dep_t is not None else submitted_first_dep_t,
        clock_start_evidence=clock_start_evidence,
    )
    out = dict(last_res)
    out["eval_mode"] = cfg.eval_mode
    out["step_calls"] = step_calls
    if tower_watch and tower_watch.towers:
        cl_events.append(dict(event="tac_watch",tick=now,max_lock=tower_watch.max_lock))
    out["closed_loop_events"] = cl_events
    out["end_tick_limit"] = end_tick
    out["remaining_ticks"] = clock.remaining_ticks
    out["battle_clock"] = clock.to_dict()
    out["end_reason"] = clock.end_reason
    out["is_final_score"] = clock.is_final_score
    out["eligible_for_training"] = clock.eligible_for_training
    out["is_valid_label"] = clock.is_valid_label
    out["pending_commands"] = clock.pending_commands
    th_dead_final = (th_destroyed_tick is not None) or (state.stars >= 2) or (state.stars == 1 and state.destruction < 50)
    out["th_destroyed"] = th_dead_final
    out["th_destroyed_tick"] = th_destroyed_tick
    out["failure_mode"] = classify_failure_mode(
        stars=state.stars,
        destruction=state.destruction,
        end_reason=clock.end_reason,
        th_destroyed=th_dead_final,
        alive_allies_at_end=last_alive_allies,
    )
    out["command_audit"] = summarize_command_audit(audit_records)
    if unified and confirmed_first_dep_t is not None:
        expired += sum(t > battle_deadline_t for t, *_ in pending_dynamic_cmds)
        expired += sum(t + time_shift > battle_deadline_t and i not in cancelled_orig_idxs
                       for t, i, *_ in queue[q_ptr:])
    out["command_audit"]["skipped_after_deadline"] = expired
    out["battle_clock"]["session_cap_tick"] = session_doc["end_tick"]
    out["executed_commands"] = all_executed_cmds
    if wizard_steps:
        out["wizard_audit"] = wizard_steps.events
        cl_events.extend(wizard_steps.events)
        cl_events.sort(key=lambda e:e.get("tick",0))
    out["ff_alive_s"] = (
        round((ff_last_alive_tick - ff_first_alive_tick) / 62.5, 1)
        if (ff_first_alive_tick is not None and ff_last_alive_tick is not None)
        else 0.0
    )
    out["fireball_invis_audit"] = {
        "planned_blocker_slots": len(pre_fb_invis_idxs),
        "planned_landing_slots": len(pre_fb_landing_invis_idxs),
        "emitted_blocker_count": len(emitted_blocker_invis_ticks),
        "emitted_blocker_ticks": emitted_blocker_invis_ticks,
        "emitted_landing_count": len(emitted_landing_invis_ticks),
        "emitted_landing_ticks": emitted_landing_invis_ticks,
        "cancelled_blocker_count": len(cancelled_orig_idxs & set(pre_fb_invis_idxs)),
        "post_fb_invis_count": len(emitted_post_fb_invis_ticks),
        "post_fb_invis_ticks": emitted_post_fb_invis_ticks,
        "total_invis_emitted": sum(1 for r in audit_records if r.ct == 7495 and r.data_id == INVIS_SPELL_ID),
        "fb_fired_tick": fb_fired_at,
        "fb_intended_uid": fb_intended_uid_init,
        "fb_intended_name": fb_intended_name_init,
        "fb_actual_uid": fb_gate_actual_uid,
        "fb_actual_name": fb_gate_actual_name,
        "fb_target_hit": bool(
            fb_fired_at is not None and fb_intended_uid_init is not None and fb_gate_actual_uid == fb_intended_uid_init
        ),
        "fb_target_final_hp": (live_all_bldg_hp.get(fb_intended_uid_init) if fb_intended_uid_init is not None else None),
        "is_true_3invis_fireball": bool(
            len(emitted_blocker_invis_ticks) == 3
            and fb_fired_at is not None
            and fb_intended_uid_init is not None
            and fb_gate_actual_uid == fb_intended_uid_init
        ),
    }
    out["smasher_audit"] = {
        "precontact_totem_casts": sum(r["tag"] == "smasher_precontact_totem" for r in smasher_cast_records),
        "enraged_totem_casts": sum(1 for r in smasher_cast_records if r["tag"] == "smasher_enraged_totem"),
        "enraged_poison_casts": sum(1 for r in smasher_cast_records if r["tag"] == "smasher_enraged_poison"),
        "push_poison_casts": sum(1 for r in smasher_cast_records if r["tag"] == "smasher_push_poison"),
        "enraged_freeze_casts": sum(1 for r in smasher_cast_records if r["tag"] == "smasher_enraged_freeze"),
        "casts": smasher_cast_records,
    }
    all_nearby_wall_ids: set[int] = set()
    for _t_wb, _bx_wb, _by_wb, wset in aq_wb_breach_events:
        all_nearby_wall_ids.update(wset)
    walls_broken_final = sum(1 for wid in all_nearby_wall_ids if live_all_bldg_hp.get(wid, 1.0) <= 0.0)
    out["wb_audit"] = {
        "guardian": scouted_guardian,
        "aq_wb_enabled_cfg": bool(cfg.enable_aq_wall_breakers),
        "aq_wb_gated_off": bool(aq_wb_gated_off),
        "wb_total_emitted": wb_probe_emitted + wb_aq_emitted + wb_legacy_bk_emitted,
        "wb_probe_emitted": wb_probe_emitted,
        "wb_aq_emitted": wb_aq_emitted,
        "wb_aq_skipped_open_path": sum(1 for e in cl_events if e.get("event") == "aq_wb_skipped_open_path"),
        "wb_legacy_bk_emitted": wb_legacy_bk_emitted,
        "intact_walls_near_aq_breach": len(all_nearby_wall_ids),
        "walls_broken_near_aq_breach_final": walls_broken_final,
    }
    return out
