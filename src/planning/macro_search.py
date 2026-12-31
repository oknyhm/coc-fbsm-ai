"""Successive-Halving Fireball Super Minion MacroPlan Search Engine (P4.5-4 & P4.5-5).

Key P4.5 upgrades:
  1. Round-robin allocation across ALL feasible Fireball targets (up to 8 targets, eliminating
     the old 16/16/8/0 nested-loop truncation!) + compiled action-sequence deduplication & backfill.
  2. Town Hall corridor alignment: separates AQ Giant Arrow launch tile (aq_xy) from TH-aligned
     BK/IceGolem/Druid push center (push_center_pos), plus explicit TH-direct push coverage.
  3. Paired Common Random Numbers (CRN) in Stage 2: every candidate is evaluated on the EXACT
     SAME noise seeds, eliminating selection bias; independent seeds reserved for Stage 3 verify.
  4. Separate fixed-budget AND hard wall-clock deadline mode (e.g. time_budget_s=25.0) returning
     the best fully-evaluated plan before the deadline with explicit timeout & telemetry reporting.
  5. Respects user's no-Ice-Block loadout rule (disabled_spell_ids=(26000109,) by default).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import hashlib
import json
import math
import random
import time
from typing import Any, Mapping, Sequence

from src.planning.macro_plan import (
    BaseAnalysis,
    MacroPlan,
    aim_giant_arrow_for_target,
    aim_rocket_backpack_for_target,
    analyze_base,
    compile_macro_plan,
    pick_safe_recall_corner,
    rank_flame_flinger_corners,
    solve_snipe_combos,
)
from src.sim.battle_state import LatencyModel
from src.sim.closed_loop_sim import ClosedLoopConfig, run_closed_loop_sim
from src.sim.offline_pool import AlignedReplayPool
from src.sim.robustness_eval import NOISE_PROFILES, evaluate_suite
from src.skills.support_spells import ICE_BLOCK_SPELL_ID
from src.planning.selection import DEFAULT_RISK_CAP, choose_stage2, risk_key, stage2_summary
from src.sim.replay_evidence import new_run, save_attempt, save_setup, write_json

ALL_EDGES = ("N", "E", "S", "W")
PAIRED_R2_SEEDS = (101, 102, 103, 104, 105, 106, 107, 108)


def _point_to_edge_and_pos(pt: tuple[float, float]) -> tuple[str, float]:
    x, y = pt
    dists = [("N", y, x), ("S", 50.0 - y, x), ("W", x, y), ("E", 50.0 - x, y)]
    edge, _, pos = min(dists, key=lambda item: item[1])
    return edge, max(8.0, min(42.0, pos))


def _th_aligned_push_pos(edge: str, aq_edge_pos: float, th_xy: tuple[float, float]) -> float:
    """Align BK/IceGolem/Druid corridor on ``edge`` toward the Town Hall while staying synchronized with AQ."""
    th_coord = th_xy[0] if edge in ("N", "S") else th_xy[1]
    # Blend 55% toward TH coordinate along the edge, capped within ±14t of AQ so heroes still converge!
    blended = 0.45 * aq_edge_pos + 0.55 * th_coord
    clamped = max(aq_edge_pos - 14.0, min(aq_edge_pos + 14.0, blended))
    return round(max(6.0, min(44.0, clamped)), 1)


def _compiled_action_signature(cdoc: Mapping[str, Any]) -> str:
    """Stable hash of compiled dynamic commands for post-compile deduplication.

    Preserves exact tick resolution for Healers (4000007) so micro-phase variants
    (e.g. ``healer_offset_ticks = -2`` vs ``0``) are NEVER collapsed by 16-tick bucketing!
    """
    rows = []
    for e in cdoc.get("cmd") or []:
        ct = int(e.get("ct", 0))
        if ct in (7130, 8040, 7871):
            continue
        c = e.get("c") or {}
        d = c.get("d")
        raw_t = int((c.get("base") or {}).get("t", 0))
        t = raw_t if (ct == 7962 and d == 4000007) else (raw_t // 16)
        x = int(c.get("x", -1)) // 256  # 0.5-tile bucket
        y = int(c.get("y", -1)) // 256
        rows.append((ct, d, t, x, y))
    return hashlib.sha1(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()[:16]


def _choose_push_edges(gw_xy: tuple[float, float], ff_xy: tuple[float, float], th_xy: tuple[float, float]) -> list[tuple[str, float]]:
    """Return 2 candidate push edges favoring the edge facing TH and separated from GW."""
    th_edge, th_pos = _point_to_edge_and_pos(th_xy)
    cands: list[tuple[str, float]] = []
    for e in (th_edge, "N", "E", "S", "W"):
        if all(ce != e for ce, _ in cands):
            pos = th_pos if e == th_edge else (th_xy[0] if e in ("N", "S") else th_xy[1])
            cands.append((e, max(8.0, min(42.0, round(pos, 1)))))

    def _rank(item: tuple[str, float]) -> tuple[int, float]:
        e, p = item
        ex = p if e in ("N", "S") else (0.5 if e == "W" else 49.5)
        ey = p if e in ("W", "E") else (0.5 if e == "N" else 49.5)
        d_th = math.hypot(ex - th_xy[0], ey - th_xy[1])
        d_gw = math.hypot(ex - gw_xy[0], ey - gw_xy[1])
        return (0 if d_gw >= 14.0 else 1, d_th)

    cands.sort(key=_rank)
    return cands[:2]


def generate_initial_macro_plans(
    base_doc: Mapping[str, Any],
    *,
    base_analysis: BaseAnalysis | None = None,
    max_candidates: int = 40,
    return_diagnostics: bool = False,
    support_policy: str = "legacy",
) -> list[MacroPlan] | tuple[list[MacroPlan], dict[str, Any]]:
    """Generate structurally diverse MacroPlans via round-robin across ALL valid Fireball targets + compiled dedup."""
    if support_policy not in ("legacy", "lane_v2", "gm_v3"):
        raise ValueError("Expected legacy, lane_v2, or gm_v3 support")
    gm_v3 = support_policy == "gm_v3"
    base = base_analysis or analyze_base(base_doc["level"])
    fb_cands = list(base.fb_candidates)
    if not fb_cands:
        diag = {
            "available_fb_targets": 0,
            "covered_fb_targets": 0,
            "per_target_counts": {},
            "unique_compiled_plans": 0,
            "dedup_dropped": 0,
        }
        return ([], diag) if return_diagnostics else []

    core_threats = sorted(
        base.defenses,
        key=lambda b: math.hypot(b.cx - base.th_xy[0], b.cy - base.th_xy[1]),
    )
    freeze_xy = (core_threats[0].cx, core_threats[0].cy) if core_threats else base.th_xy
    ice_xy = (
        0.5 * (base.th_xy[0] + base.village_center_xy[0]),
        0.5 * (base.th_xy[1] + base.village_center_xy[1]),
    )

    # Build an interleaved queue of candidate plans for EACH feasible Fireball target!
    per_fb_queues: list[list[MacroPlan]] = []
    for fb_i, fb in enumerate(fb_cands):
        q: list[MacroPlan] = []
        ff_limit = 4 if gm_v3 else 2
        ff_cands = rank_flame_flinger_corners(base, fb.gw_entry_xy, (fb.target_cx, fb.target_cy))[:ff_limit]
        if not ff_cands:
            per_fb_queues.append(q)
            continue
        if gm_v3:
            # P4.10.5 + P4.11.8 human-mined (r3/r4/r5 used 63-70s long GW walks!):
            # Cover instant drop-and-FB, mid walk (18..26s), AND long Warden walk (46s)!
            walk_options: tuple[float, ...] = (1.5, 18.0, 26.0, 46.0) if fb.instant_feasible else (16.0, 26.0, 46.0)
        else:
            walk_options = (1.5,) if fb.instant_feasible else ((1.5, 22.0) if fb.dist_gw_to_target <= 22.0 else (22.0,))
        th_edge, th_pos = _point_to_edge_and_pos(base.th_xy)

        # Interleave (ff, snipe, walk, timing) so the top slots of EVERY Fireball target are maximally diverse!
        sn_top_k = 5 if gm_v3 else 2
        snipe_by_ff = [
            solve_snipe_combos(base, (fb.target_cx, fb.target_cy), fb.gw_entry_xy, ff.ff_xy, top_k=sn_top_k, legacy=support_policy == "legacy")
            for ff in ff_cands
        ]
        if gm_v3:
            # Structured 4-gene round-robin across:
            #   G1 (FB target/entry + instant vs deep-walk+WB-probe)
            #   G2 (top-4 safe FF corners, early deploy 6..11s)
            #   G3 (all 4 edges from solve_snipe_combos + eq_order before_dd/after_dd)
            #   G4 (human 11/11 delayed BK: delayed_follow vs delayed_flank + early/mid Recall)
            max_sn = max((len(s) for s in snipe_by_ff), default=0)
            for sn_idx in range(max_sn):
                for w_idx, walk_s in enumerate(walk_options):
                    ff_idx = (sn_idx + w_idx) % len(ff_cands)
                    ff = ff_cands[ff_idx]
                    sns = snipe_by_ff[ff_idx]
                    if sn_idx >= len(sns):
                        continue
                    sn = sns[sn_idx]
                    # User rule: ALWAYS 3x EQ FIRST -> Dragon Duke -> Archer Queen instant Giant Arrow (+0.18s)!
                    # User rule: BK mostly co-advances with AQ + DD (`delayed_follow`, ~75%) to protect each
                    # other and slow enemy heroes/buildings with Blizzard Axe; ~25% solo `delayed_flank`!
                    eq_ord = "before_dd"
                    bk_m = "delayed_flank" if ((sn_idx + fb_i + w_idx) % 4 == 0) else "delayed_follow"
                    bk_del = 24.0 if bk_m == "delayed_flank" else 16.0
                    fl_sign = 1 if ((sn_idx + fb_i) % 2 == 0) else -1
                    # Tighter push window (56..72s) for normal walks; for long walks (46s+), push right after FB (+12..18s)!
                    if walk_s >= 40.0:
                        t_push = min(92.0, walk_s + (14.0 if (sn_idx % 2 == 0) else 20.0))
                    else:
                        t_push = (58.0 if w_idx == 0 else max(60.0, walk_s + 30.0)) if (sn_idx % 2 == 0) else (68.0 if w_idx == 0 else max(70.0, walk_s + 36.0))
                    t_rec = max(t_push + 8.0, min(122.0, t_push + (12.0 if (sn_idx % 2 == 0) else 22.0)))
                    push_pos = _th_aligned_push_pos(sn.aq_edge, sn.aq_edge_pos, base.th_xy)
                    safe_rec = pick_safe_recall_corner(
                        base, fb.gw_entry_xy, ff.ff_xy, sn.aq_xy, sn.dd_xy, (fb.target_cx, fb.target_cy)
                    )
                    guard_opt = ("auto" if ((sn_idx + ff_idx) % 2 == 0) else "both") if walk_s <= 3.0 else "none"
                    wb_probe = bool(walk_s > 3.0)
                    # Competing 1-Invis, 2-Invis, AND 3-Invis ultra-deep Fireball budgets on high-value core clusters!
                    base_invis_b = max(1, min(3, len(fb.invis_centers)))
                    if base_invis_b == 3:
                        fb_invis_b = 3
                    elif fb.splash_value >= 24.0 and fb_i < 4 and ((sn_idx + w_idx) % 3 == 2):
                        fb_invis_b = 3
                    elif fb.splash_value >= 20.0 and walk_s >= 16.0 and ((sn_idx + w_idx) % 2 == 1):
                        fb_invis_b = 2
                    else:
                        fb_invis_b = base_invis_b
                    # CC-proximity-aware Flame Flinger timing (user tactical rule):
                    # If CC is close to FF corner (< 16.5t), deploy FF LATER (>= 12s) so CC troops lure onto GW first;
                    # if CC is far from FF corner, allow early FF (2.5s before GW on half of candidates) to beat time_fail!
                    cc_close_to_ff = math.hypot(ff.ff_xy[0] - base.cc_xy[0], ff.ff_xy[1] - base.cc_xy[1]) < 16.5
                    if cc_close_to_ff:
                        ff_del = 12.0 if ff.recommended_rl_count <= 2 else 15.0
                    elif ff.recommended_rl_count == 0 and ((sn_idx + w_idx) % 2 == 0):
                        ff_del = 2.5
                    else:
                        ff_del = 6.0 if ff.recommended_rl_count <= 2 else 10.0
                    q.append(
                        MacroPlan(
                            fb_target_xy=(fb.target_cx, fb.target_cy),
                            gw_entry_xy=fb.gw_entry_xy,
                            gw_walk_s=walk_s,
                            fb_invis_budget=fb_invis_b,
                            fb_eq_count=2,
                            fb_eq_xy=fb.eq_center_xy,
                            gw_landing_guard=guard_opt,
                            ff_xy=ff.ff_xy,
                            ff_snipe_xy=ff.snipe_xy,
                            ff_delay_s=ff_del,
                            rl_snipe_count=ff.recommended_rl_count,
                            push_edge=sn.aq_edge,
                            push_center_pos=push_pos,
                            push_spread=5.5,
                            push_start_s=t_push,
                            dd_flank_sign=fl_sign,
                            aq_ability_delay_s=0.18,
                            dd_pincer=True,
                            aq_xy=sn.aq_xy,
                            dd_xy=sn.dd_xy,
                            core_eq_xy=sn.core_eq_xy,
                            recall_plan_s=t_rec,
                            redeploy_mode="safe_corner",
                            recall_redeploy_xy=safe_rec,
                            freeze_xy=freeze_xy,
                            ice_block_xy=ice_xy,
                            extra_invis_s=t_push + 10.0,
                            eq_order=eq_ord,
                            bk_mode=bk_m,
                            bk_delay_s=bk_del,
                            gw_wb_probe=wb_probe,
                            flank_sign=fl_sign,
                            support_policy="gm_v3",
                            tag=f"fb{fb_i}_w{int(walk_s)}_{ff.corner_name}_sn{sn_idx}_{sn.aq_edge}_{bk_m[:4]}_{eq_ord[:3]}",
                        )
                    )
            per_fb_queues.append(q)
            continue

        # Round A: Top snipe + TH-aligned corridor across both walk modes and FF corners
        for sn_idx in (0, 1):
            for w_idx, walk_s in enumerate(walk_options):
                for ff_idx, ff in enumerate(ff_cands):
                    sns = snipe_by_ff[ff_idx]
                    if sn_idx >= len(sns):
                        continue
                    sn = sns[sn_idx]
                    push_base, rec_offset, spd_tag = (82.0, 26.0, "gm") if ((w_idx + sn_idx) % 2 == 0) else (62.0, 24.0, "fast")
                    t_push = push_base if walk_s <= 3.0 else max(push_base, walk_s + 38.0)
                    t_rec = max(t_push + 16.0, min(142.0, t_push + rec_offset))
                    push_pos = _th_aligned_push_pos(sn.aq_edge, sn.aq_edge_pos, base.th_xy)
                    safe_rec = pick_safe_recall_corner(
                        base, fb.gw_entry_xy, ff.ff_xy, sn.aq_xy, sn.dd_xy, (fb.target_cx, fb.target_cy)
                    )
                    guard_opt = ("auto" if ((sn_idx + ff_idx) % 2 == 0) else "both") if walk_s <= 3.0 else "none"
                    q.append(
                        MacroPlan(
                            fb_target_xy=(fb.target_cx, fb.target_cy),
                            gw_entry_xy=fb.gw_entry_xy,
                            gw_walk_s=walk_s,
                            fb_invis_budget=max(1, len(fb.invis_centers)),
                            fb_eq_count=2,
                            fb_eq_xy=fb.eq_center_xy,
                            gw_landing_guard=guard_opt,
                            ff_xy=ff.ff_xy,
                            ff_snipe_xy=ff.snipe_xy,
                            ff_delay_s=14.0 if walk_s <= 3.0 else 18.0,
                            rl_snipe_count=ff.recommended_rl_count,
                            push_edge=sn.aq_edge,
                            push_center_pos=push_pos,
                            push_spread=5.5,
                            push_start_s=t_push,
                            dd_flank_sign=1 if (len(q) % 2 == 0) else -1,
                            aq_ability_delay_s=0.40,
                            dd_pincer=True,
                            aq_xy=sn.aq_xy,
                            dd_xy=sn.dd_xy,
                            core_eq_xy=sn.core_eq_xy,
                            recall_plan_s=t_rec,
                            redeploy_mode="safe_corner",
                            recall_redeploy_xy=safe_rec,
                            freeze_xy=freeze_xy,
                            ice_block_xy=ice_xy,
                            extra_invis_s=t_push + 10.0,
                            tag=f"fb{fb_i}_w{int(walk_s)}_{ff.corner_name}_sn{sn_idx}_{spd_tag}",
                        )
                    )

        # Round B: Dedicated TH-direct push candidate with AIMED Giant Arrow & MapCenter Rocket Backpack!
        ff0 = ff_cands[0]
        excl_b = (
            (fb.target_cx, fb.target_cy, 7.5),
            (fb.gw_entry_xy[0], fb.gw_entry_xy[1], 11.0),
            (ff0.ff_xy[0], ff0.ff_xy[1], 13.5),
        )
        rem_b = [b for b in base.visible_buildings if math.hypot(b.cx - fb.target_cx, b.cy - fb.target_cy) > 6.3]
        th_aq_cands = aim_giant_arrow_for_target(base.th_xy, rem_b, base.deployable, excluded_anchor_zones=excl_b, max_candidates=2)
        th_dd_cands = aim_rocket_backpack_for_target(base.th_xy, base.deployable, prefer_land_near_xy=th_aq_cands[0][0] if th_aq_cands else None)
        for w_idx, walk_s in enumerate(walk_options):
            push_edges = _choose_push_edges(fb.gw_entry_xy, ff0.ff_xy, base.th_xy)
            p_edge, p_pos = push_edges[0] if push_edges else (th_edge, th_pos)
            t_push = 78.0 if walk_s <= 3.0 else max(78.0, walk_s + 38.0)
            t_rec = max(t_push + 18.0, min(142.0, t_push + 26.0))
            aq_xy = th_aq_cands[0][0] if th_aq_cands else ((p_pos, 0.5) if p_edge == "N" else ((p_pos, 49.5) if p_edge == "S" else ((0.5, p_pos) if p_edge == "W" else (49.5, p_pos))))
            dd_xy = th_dd_cands[0][0] if th_dd_cands else aq_xy
            safe_rec = pick_safe_recall_corner(base, fb.gw_entry_xy, ff0.ff_xy, aq_xy, dd_xy, (fb.target_cx, fb.target_cy))
            q.append(
                MacroPlan(
                    fb_target_xy=(fb.target_cx, fb.target_cy),
                    gw_entry_xy=fb.gw_entry_xy,
                    gw_walk_s=walk_s,
                    fb_invis_budget=max(1, len(fb.invis_centers)),
                    fb_eq_count=2,
                    fb_eq_xy=fb.eq_center_xy,
                    ff_xy=ff0.ff_xy,
                    ff_snipe_xy=ff0.snipe_xy,
                    ff_delay_s=14.0 if walk_s <= 3.0 else 18.0,
                    rl_snipe_count=ff0.recommended_rl_count,
                    push_edge=p_edge,
                    push_center_pos=p_pos,
                    push_spread=5.5,
                    push_start_s=t_push,
                    dd_flank_sign=1,
                    aq_ability_delay_s=0.40,
                    dd_pincer=True,
                    aq_xy=aq_xy,
                    dd_xy=dd_xy,
                    core_eq_xy=base.th_xy,
                    recall_plan_s=t_rec,
                    redeploy_mode="safe_corner",
                    recall_redeploy_xy=safe_rec,
                    freeze_xy=freeze_xy,
                    ice_block_xy=ice_xy,
                    extra_invis_s=t_push + 10.0,
                    tag=f"fb{fb_i}_w{int(walk_s)}_{ff0.corner_name}_{p_edge}_thdir",
                )
            )
        per_fb_queues.append(q)

    # Round-robin across ALL feasible Fireball targets + post-compile deduplication with automatic backfill!
    plans: list[MacroPlan] = []
    seen_sigs: set[str] = set()
    per_target_counts: dict[str, int] = {f"fb{i}": 0 for i in range(len(fb_cands))}
    dedup_dropped = 0
    ptrs = [0] * len(per_fb_queues)

    progressed = True
    while len(plans) < max_candidates and progressed:
        progressed = False
        for fb_i, q in enumerate(per_fb_queues):
            if len(plans) >= max_candidates:
                break
            while ptrs[fb_i] < len(q):
                cand = replace(q[ptrs[fb_i]], support_policy=support_policy)
                ptrs[fb_i] += 1
                progressed = True
                sig = _compiled_action_signature(compile_macro_plan(cand, base_doc, base_analysis=base))
                if sig in seen_sigs:
                    dedup_dropped += 1
                    continue
                seen_sigs.add(sig)
                plans.append(cand)
                per_target_counts[f"fb{fb_i}"] += 1
                break

    diag = {
        "support_policy": support_policy,
        "available_fb_targets": len(fb_cands),
        "covered_fb_targets": sum(1 for c in per_target_counts.values() if c > 0),
        "per_target_counts": per_target_counts,
        "unique_compiled_plans": len(plans),
        "dedup_dropped": dedup_dropped,
    }
    return (plans, diag) if return_diagnostics else plans


def crossover_macro_plans(
    parent_a: MacroPlan,
    parent_b: MacroPlan,
    base: BaseAnalysis,
    rng: random.Random,
    idx: int,
) -> MacroPlan:
    """4-gene tactical crossover: splice Parent A's opening (G1 FB + G2 FF) with Parent B's push/endgame (G3 Snipe + G4 BK/Recall)."""
    ff_xy = parent_a.ff_xy
    ff_snipe_xy = parent_a.ff_snipe_xy
    rl_snipe_count = parent_a.rl_snipe_count
    if math.hypot(ff_xy[0] - parent_a.gw_entry_xy[0], ff_xy[1] - parent_a.gw_entry_xy[1]) < 22.0:
        alt_ffs = rank_flame_flinger_corners(base, parent_a.gw_entry_xy, parent_a.fb_target_xy)
        if alt_ffs:
            ff_xy = alt_ffs[0].ff_xy
            ff_snipe_xy = alt_ffs[0].snipe_xy
            rl_snipe_count = alt_ffs[0].recommended_rl_count
    aq_ref = parent_b.aq_xy or (25.0, 25.0)
    dd_ref = parent_b.dd_xy or aq_ref
    safe_rec = pick_safe_recall_corner(
        base, parent_a.gw_entry_xy, ff_xy, aq_ref, dd_ref, parent_a.fb_target_xy
    )
    t_push = max(parent_a.gw_walk_s + 32.0, parent_b.push_start_s)
    t_rec = max(t_push + 8.0, min(140.0, parent_b.recall_plan_s))
    return replace(
        parent_a,
        ff_xy=ff_xy,
        ff_snipe_xy=ff_snipe_xy,
        rl_snipe_count=rl_snipe_count,
        push_edge=parent_b.push_edge,
        push_center_pos=parent_b.push_center_pos,
        push_spread=parent_b.push_spread,
        push_start_s=round(t_push, 1),
        dd_flank_sign=parent_b.dd_flank_sign,
        aq_xy=parent_b.aq_xy,
        dd_xy=parent_b.dd_xy,
        core_eq_xy=parent_b.core_eq_xy,
        eq_order=parent_b.eq_order,
        bk_mode=parent_b.bk_mode,
        bk_delay_s=parent_b.bk_delay_s,
        flank_sign=parent_b.flank_sign,
        recall_plan_s=round(t_rec, 1),
        recall_redeploy_xy=safe_rec,
        tag=f"cx{idx}_{parent_a.tag[:12]}x{parent_b.tag[:12]}",
    )


def mutate_macro_plan(
    plan: MacroPlan,
    base: BaseAnalysis,
    rng: random.Random,
    idx: int,
    *,
    failure_mode: str | None = None,
) -> MacroPlan:
    """Create a structured local or 4-gene tactical variation (failure-mode guided for gm_v3)."""
    gm_v3 = plan.support_policy == "gm_v3"
    if gm_v3:
        # 4-gene mutation: allow switching walk depth (instant <-> deep walk+WB probe), FF corner,
        # snipe edge/combo (aq_xy/dd_xy/core_eq_xy + eq_order), and BK mode/delay + Recall timing!
        gw_walk_s = plan.gw_walk_s
        gw_wb_probe = plan.gw_wb_probe
        fb_invis_b = plan.fb_invis_budget
        fb_eq_xy = plan.fb_eq_xy
        if rng.random() < 0.35 or failure_mode in ("core_no_th", "no_core"):
            gw_walk_s = rng.choice([1.5, 14.0, 20.0, 26.0, 42.0, 54.0])
            gw_wb_probe = bool(gw_walk_s > 3.0) if rng.random() < 0.8 else (not plan.gw_wb_probe)
        elif gw_walk_s > 3.0:
            gw_walk_s = max(8.0, min(60.0, gw_walk_s + rng.choice([-8.0, -4.0, 0.0, 4.0, 8.0])))
        if rng.random() < 0.30:
            fb_invis_b = rng.choice([1, 2, 3])
        if rng.random() < 0.25:
            fb_eq_xy = (
                round(max(2.0, min(48.0, fb_eq_xy[0] + rng.choice([-2.0, -1.0, 0.0, 1.0, 2.0]))), 2),
                round(max(2.0, min(48.0, fb_eq_xy[1] + rng.choice([-2.0, -1.0, 0.0, 1.0, 2.0]))), 2),
            )
        gw_guard = (
            rng.choice(["auto", "ice_golem", "invis", "both", "none"])
            if (gw_walk_s <= 3.0 and rng.random() < 0.45)
            else ("none" if gw_walk_s > 3.0 else plan.gw_landing_guard)
        )

        # G2: Flame Flinger corner mutation among top-4 safe corners (CC-proximity-aware timing!)
        ff_xy = plan.ff_xy
        ff_snipe_xy = plan.ff_snipe_xy
        rl_snipe_count = plan.rl_snipe_count
        ff_delay_s = plan.ff_delay_s
        if rng.random() < 0.35 or math.hypot(ff_xy[0] - plan.gw_entry_xy[0], ff_xy[1] - plan.gw_entry_xy[1]) < 22.0:
            alt_ffs = rank_flame_flinger_corners(base, plan.gw_entry_xy, plan.fb_target_xy)[:4]
            if alt_ffs:
                ch_ff = rng.choice(alt_ffs)
                ff_xy = ch_ff.ff_xy
                ff_snipe_xy = ch_ff.snipe_xy
                rl_snipe_count = ch_ff.recommended_rl_count
                cc_close_m = math.hypot(ff_xy[0] - base.cc_xy[0], ff_xy[1] - base.cc_xy[1]) < 16.5
                if cc_close_m:
                    ff_delay_s = rng.choice([11.0, 14.0, 18.0])
                elif rl_snipe_count == 0:
                    ff_delay_s = rng.choice([2.5, 5.5, 9.0])
                else:
                    ff_delay_s = rng.choice([5.5, 8.0, 12.0])

        # G3: Snipe combo direction & EQ ordering mutation (unlocks ALL 4 push edges!)
        push_edge = plan.push_edge
        push_pos = plan.push_center_pos
        aq_xy = plan.aq_xy
        dd_xy = plan.dd_xy
        core_eq_xy = plan.core_eq_xy
        eq_order = plan.eq_order
        if rng.random() < 0.40 or failure_mode in ("core_no_th", "no_core"):
            alt_sns = solve_snipe_combos(base, plan.fb_target_xy, plan.gw_entry_xy, ff_xy, top_k=6, legacy=False)
            if alt_sns:
                sn = rng.choice(alt_sns)
                aq_xy = sn.aq_xy
                dd_xy = sn.dd_xy
                core_eq_xy = sn.core_eq_xy
                push_edge = sn.aq_edge
                push_pos = _th_aligned_push_pos(sn.aq_edge, sn.aq_edge_pos, base.th_xy)
        # Always keep user-mandated before_dd EQ order in gm_v3!
        eq_order = "before_dd"

        # G4: BK role (delayed_follow / delayed_flank / co_push), flank side, push & Recall timing
        # Failure-mode-guided bias for time_fail (classic 88-98% 2* timeout!): push & recall earlier + flank BK!
        if failure_mode == "time_fail":
            push_start_s = max(52.0, min(86.0, plan.push_start_s + rng.choice([-12.0, -8.0, -4.0])))
            recall_s = max(72.0, push_start_s + 12.0, min(112.0, plan.recall_plan_s + rng.choice([-14.0, -10.0, -6.0])))
            bk_mode = "delayed_follow" if rng.random() < 0.72 else "delayed_flank"
            bk_delay_s = rng.choice([14.0, 17.0, 20.0]) if bk_mode == "delayed_follow" else rng.choice([20.0, 24.0, 28.0])
        else:
            push_start_s = max(52.0, min(90.0, plan.push_start_s + rng.choice([-10.0, -5.0, 0.0, 5.0, 10.0])))
            recall_s = max(72.0, push_start_s + 12.0, min(124.0, plan.recall_plan_s + rng.choice([-14.0, -8.0, 0.0, 8.0, 14.0])))
            bk_mode = ("delayed_follow" if rng.random() < 0.75 else "delayed_flank") if rng.random() < 0.45 else plan.bk_mode
            if bk_mode == "delayed_flank":
                bk_delay_s = max(20.0, min(38.0, plan.bk_delay_s + rng.choice([-6.0, 0.0, 6.0])))
            elif bk_mode == "delayed_follow":
                bk_delay_s = max(14.0, min(24.0, plan.bk_delay_s + rng.choice([-4.0, 0.0, 4.0])))
            else:
                bk_delay_s = 5.4
        flank_sign = -plan.flank_sign if rng.random() < 0.45 else plan.flank_sign
        push_spread = max(3.5, min(9.0, plan.push_spread + rng.choice([-1.5, 0.0, 1.5])))
        corners = ((1.5, 1.5), (48.5, 1.5), (48.5, 48.5), (1.5, 48.5))
        rec_xy = plan.recall_redeploy_xy
        if rng.random() < 0.40 and aq_xy is not None and dd_xy is not None:
            safe_cands = [c for c in corners if min(math.hypot(c[0] - aq_xy[0], c[1] - aq_xy[1]), math.hypot(c[0] - dd_xy[0], c[1] - dd_xy[1])) >= 16.0]
            if safe_cands:
                rec_xy = rng.choice(safe_cands)

        healer_offset_ticks = (
            (-2 if plan.healer_offset_ticks == 0 else 0)
            if rng.random() < 0.28
            else plan.healer_offset_ticks
        )

        return replace(
            plan,
            gw_walk_s=round(gw_walk_s, 1),
            fb_invis_budget=fb_invis_b,
            fb_eq_xy=fb_eq_xy,
            gw_landing_guard=gw_guard,
            gw_wb_probe=gw_wb_probe,
            ff_xy=ff_xy,
            ff_snipe_xy=ff_snipe_xy,
            rl_snipe_count=rl_snipe_count,
            ff_delay_s=round(ff_delay_s, 1),
            push_edge=push_edge,
            push_center_pos=round(push_pos, 1),
            push_spread=round(push_spread, 1),
            push_start_s=round(push_start_s, 1),
            dd_flank_sign=flank_sign,
            aq_xy=aq_xy,
            dd_xy=dd_xy,
            core_eq_xy=core_eq_xy,
            eq_order=eq_order,
            bk_mode=bk_mode,
            bk_delay_s=round(bk_delay_s, 1),
            flank_sign=flank_sign,
            healer_offset_ticks=healer_offset_ticks,
            recall_plan_s=round(recall_s, 1),
            recall_redeploy_xy=rec_xy,
            tag=f"{plan.tag[:18]}_m{idx}",
        )

    # Legacy / lane_v2 local mutation (backward-compatible)
    gw_walk_s = max(1.5, min(42.0, plan.gw_walk_s + rng.choice([-8.0, -4.0, 0.0, 4.0, 8.0]))) if plan.gw_walk_s > 3.0 else 1.5
    gw_guard = (
        rng.choice(["auto", "ice_golem", "invis", "both", "none"])
        if (gw_walk_s <= 3.0 and rng.random() < 0.45)
        else plan.gw_landing_guard
    )
    push_start_s = max(50.0, min(102.0, plan.push_start_s + rng.choice([-14.0, -7.0, 0.0, 7.0, 14.0])))
    push_spread = max(3.5, min(9.0, plan.push_spread + rng.choice([-1.5, 0.0, 1.5])))
    dd_sign = -plan.dd_flank_sign if rng.random() < 0.45 else plan.dd_flank_sign
    recall_s = max(push_start_s + 8.0, min(144.0, plan.recall_plan_s + rng.choice([-16.0, -8.0, 0.0, 8.0, 16.0])))

    push_edge = plan.push_edge
    push_pos = plan.push_center_pos
    aq_xy = plan.aq_xy
    dd_xy = plan.dd_xy
    core_eq_xy = plan.core_eq_xy

    # Preserve exact aimed Giant Arrow (aq_xy) and MapCenter Rocket Backpack (dd_xy) coordinates!
    # Only mutate push corridor alignment, timing, spread, and safe recall corner so snipes stay surgical!
    if rng.random() < 0.25:
        th_edge, th_pos = _point_to_edge_and_pos(base.th_xy)
        push_edge = th_edge
        push_pos = max(6.0, min(44.0, round(th_pos + rng.choice([-4.0, 0.0, 4.0]), 1)))
    else:
        push_pos = max(6.0, min(44.0, round(plan.push_center_pos + rng.choice([-4.0, -2.0, 0.0, 2.0, 4.0]), 1)))

    # Occasionally test an alternative safe corner for Recall Redeploy (never merging with AQ/DD!)
    corners = ((1.5, 1.5), (48.5, 1.5), (48.5, 48.5), (1.5, 48.5))
    rec_xy = plan.recall_redeploy_xy
    if rng.random() < 0.35 and aq_xy is not None and dd_xy is not None:
        safe_cands = [c for c in corners if min(math.hypot(c[0] - aq_xy[0], c[1] - aq_xy[1]), math.hypot(c[0] - dd_xy[0], c[1] - dd_xy[1])) >= 16.0]
        if safe_cands:
            rec_xy = rng.choice(safe_cands)

    ff_xy = plan.ff_xy
    ff_snipe_xy = plan.ff_snipe_xy
    rl_snipe_count = plan.rl_snipe_count
    if math.hypot(ff_xy[0] - plan.gw_entry_xy[0], ff_xy[1] - plan.gw_entry_xy[1]) < 22.0:
        alt_ffs = rank_flame_flinger_corners(base, plan.gw_entry_xy, plan.fb_target_xy)
        if alt_ffs:
            ff_xy = alt_ffs[0].ff_xy
            ff_snipe_xy = alt_ffs[0].snipe_xy
            rl_snipe_count = alt_ffs[0].recommended_rl_count

    return replace(
        plan,
        gw_walk_s=round(gw_walk_s, 1),
        gw_landing_guard=gw_guard,
        ff_xy=ff_xy,
        ff_snipe_xy=ff_snipe_xy,
        rl_snipe_count=rl_snipe_count,
        push_edge=push_edge,
        push_center_pos=push_pos,
        push_spread=round(push_spread, 1),
        push_start_s=round(push_start_s, 1),
        dd_flank_sign=dd_sign,
        aq_xy=aq_xy,
        dd_xy=dd_xy,
        core_eq_xy=core_eq_xy,
        recall_plan_s=round(recall_s, 1),
        recall_redeploy_xy=rec_xy,
        tag=f"{plan.tag}_m{idx}",
    )


def _rank_key_stage1(res: Mapping[str, Any]) -> tuple[int, int, int, int]:
    """Rank Stage 1 plans: 3* > TH-taken 2* > 1*, then destruction, then remaining ticks."""
    st = int(res.get("stars", 0))
    th = 1 if res.get("th_destroyed") else 0
    ds = int(res.get("destruction", 0))
    rm = int(res.get("remaining_ticks", 0))
    valid = 1 if res.get("is_valid_label", True) else 0
    return (valid, st, th * 100 + ds, rm)


def _rank_key_stage2(summary, runs):
    """Older anytime/4.10.3 callers run their own paired waves."""
    return risk_key(stage2_summary(runs)) if runs else (-1,)


def _canonical_sha(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def compute_plan_provenance(
    base_doc: Mapping[str, Any],
    plan: MacroPlan,
    compiled_doc: Mapping[str, Any],
    cfg: ClosedLoopConfig,
) -> dict[str, str]:
    """Compute immutable SHA-256 provenance binding base, MacroPlan, compiled commands, and sim config (P0-3)."""
    # Include timestamp, hero flags, modes, levels, resources and both armies.
    base_sig = base_doc
    plan_dict = plan.to_dict()
    plan_dict.pop("tag", None)  # Canonical plan identity independent of cosmetic tag
    cfg_sig = {"closed_loop": asdict(cfg), "empirical": asdict(NOISE_PROFILES["empirical"])}
    return {
        "base_sha": _canonical_sha(base_sig),
        "plan_sha": _canonical_sha(plan_dict),
        "compiled_cmd_sha": _canonical_sha(compiled_doc.get("cmd") or []),
        "config_sha": _canonical_sha(cfg_sig),
    }


def _not_evaluated_bucket(source: str, *, reason: str = "not_evaluated") -> dict[str, Any]:
    return {
        "evaluated": False,
        "executed": False,
        "status": reason,
        "source": source,
        "n": 0,
        "valid_runs": 0,
        "valid_coverage": 0.0,
        "seeds": [],
        "three_stars": None,
        "p3": None,
        "p3_lower_bound": None,
        "mean_dest_pct": None,
        "score_S": None,
        "runs": [],
        "run_details": [],
    }


def search_base_macro_plan(
    pool: AlignedReplayPool,
    ex: ThreadPoolExecutor,
    base_doc: Mapping[str, Any],
    *,
    max_initial: int = 40,
    round2_elites: int = 8,
    round2_mutants: int = 18,
    round2_seeds: int = 4,
    verify_seeds: int = 16,
    verify_seed_start: int = 1001,
    seed: int = 2026,
    time_budget_s: float | None = None,
    disabled_spell_ids: tuple[int, ...] = (),
    support_policy: str = "legacy",
    risk_cap: float = DEFAULT_RISK_CAP,
    archive_root: str | None = None,
) -> dict[str, Any]:
    """Run P4.9 Successive-Halving MacroPlan search with phase timings and strictly separated eval buckets."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    t_an0 = time.perf_counter()
    base = analyze_base(base_doc["level"])
    t_analyze_s = time.perf_counter() - t_an0
    cfg = ClosedLoopConfig(
        enable_fireball=True,
        enable_recall=True,
        enable_hero_guard=True,
        enable_revive=True,
        enable_support_spells=True,
        enable_snipe_reaim=True,
        enable_gw_protection=True,
        eval_mode="unified_180s",
        latency=LatencyModel.empirical_1280x960(),
        inject_cc_spell_metadata=True,
        disabled_spell_ids=disabled_spell_ids,
    )
    emp_prof = NOISE_PROFILES["empirical"]
    total_sims = 0
    deadline_hit = False

    def _time_left() -> float:
        return (time_budget_s - (time.perf_counter() - t0)) if time_budget_s is not None else 1e9

    archive = new_run(archive_root) if archive_root else None
    if archive:
        save_setup(archive, base_doc, cfg, emp_prof, seed=seed, support_policy=support_policy,
                   risk_cap=risk_cap, max_initial=max_initial, elites=round2_elites,
                   mutants=round2_mutants, time_budget_s=time_budget_s)
    verification = tuple(range(verify_seed_start, verify_seed_start + verify_seeds))
    paired_seeds = PAIRED_R2_SEEDS[:max(1, min(len(PAIRED_R2_SEEDS), round2_seeds))]
    if 0 in verification or set(verification).intersection(paired_seeds):
        raise ValueError("Verification seeds cannot overlap exact or development seeds")

    # ---- Stage 1: Round-Robin 8-target screening ----
    t_gen0 = time.perf_counter()
    cands, gen_diag = generate_initial_macro_plans(
        base_doc, base_analysis=base, max_candidates=max_initial, return_diagnostics=True, support_policy=support_policy
    )
    t_gen_s = time.perf_counter() - t_gen0
    if not cands:
        return {"ok": False, "error": "no_feasible_macro_plans", "search_diagnostics": gen_diag}
    t_s1_0 = time.perf_counter()
    compiled_1 = [compile_macro_plan(p, base_doc, base_analysis=base) for p in cands]
    r1_outs = list(ex.map(lambda d: run_closed_loop_sim(pool, d, cfg=cfg), compiled_1))
    t_stage1_s = time.perf_counter() - t_s1_0
    total_sims += len(r1_outs)

    ranked_1 = sorted(((p, r) for p, r in zip(cands, r1_outs) if r.get("is_valid_label")),
                      key=lambda pr: _rank_key_stage1(pr[1]), reverse=True)
    if archive:
        ranks = {id(p): i for i, (p, _) in enumerate(ranked_1)}
        for i, (plan, row) in enumerate(zip(cands, r1_outs)):
            save_attempt(archive / "screen" / str(i), plan, row, 0)
        write_json(archive / "screen.json", [
            dict(index=i, plan=asdict(p), rank=ranks.get(id(p)),
                 reason="invalid" if id(p) not in ranks else
                        "advanced" if ranks[id(p)] < round2_elites else "outside_elites")
            for i, p in enumerate(cands)])
    if not ranked_1:
        return {"ok": False, "error": "no_valid_screen", "search_diagnostics": gen_diag}
    elites = [p for p, _ in ranked_1[:round2_elites]]
    r1_best = ranked_1[0][1]

    # Default winner from Stage 1 in case hard deadline triggers before Stage 2 finishes
    winner_plan = ranked_1[0][0]
    winner_source = "stage1_exact_fallback"
    winner_r2: dict[str, Any] = _not_evaluated_bucket("r2_selection", reason="stage2_not_run")
    r2_completed_plans = 0

    # ---- Stage 2: 4-Gene Mutation + Elite Crossover + PAIRED CRN Empirical screening ----
    t_s2_0 = time.perf_counter()
    r2_pool: list[MacroPlan] = list(elites)
    elite_failures = {id(p): str(r.get("failure_mode", "")) for p, r in ranked_1[:round2_elites]}
    for m_i in range(round2_mutants):
        if support_policy == "gm_v3" and len(elites) >= 2 and (m_i % 3 == 2):
            pa = elites[(m_i // 3) % len(elites)]
            pb = elites[((m_i // 3) + 1 + (m_i % max(1, len(elites) - 1))) % len(elites)]
            r2_pool.append(crossover_macro_plans(pa, pb, base, rng, m_i))
        else:
            parent = elites[m_i % len(elites)]
            r2_pool.append(mutate_macro_plan(parent, base, rng, m_i, failure_mode=elite_failures.get(id(parent))))

    candidates = []
    dev_docs = []
    dev_rows = []
    wave_size = 4
    for w_start in range(0, len(r2_pool), wave_size):
        if time_budget_s is not None and _time_left() < 2.2:
            deadline_hit = True
            break
        wave_plans = r2_pool[w_start : w_start + wave_size]
        wave_jobs: list[tuple[int, dict[str, Any], int]] = []
        for local_i, pl in enumerate(wave_plans):
            cdoc = compile_macro_plan(pl, base_doc, base_analysis=base)
            dev_docs.append(cdoc)
            for sd in paired_seeds:
                wave_jobs.append((local_i, cdoc, sd))
        wave_raw = list(
            ex.map(
                lambda item: run_closed_loop_sim(pool, item[1], cfg=cfg, noise_profile=emp_prof, noise_seed=item[2]),
                wave_jobs,
            )
        )
        total_sims += len(wave_raw)
        by_local: list[list[dict[str, Any]]] = [[] for _ in wave_plans]
        for (local_i, _, _), out in zip(wave_jobs, wave_raw):
            by_local[local_i].append(out)
        for local_i, pl in enumerate(wave_plans):
            if archive:
                for sd, row in zip(paired_seeds, by_local[local_i]):
                    save_attempt(archive / "decision" / str(len(candidates)), pl, row, sd)
            candidates.append(pl)
            dev_rows.append(by_local[local_i])
        r2_completed_plans += len(wave_plans)

    def recheck(ids, seeds):
        jobs = [(dev_docs[i], sd) for i in ids for sd in seeds]
        more = list(ex.map(
            lambda item: run_closed_loop_sim(pool, item[0], cfg=cfg, noise_profile=emp_prof, noise_seed=item[1]),
            jobs))
        return [more[n:n+len(seeds)] for n in range(0, len(more), len(seeds))]

    # No extra wave once a deadline is active without sufficient time to finish.
    wave_elapsed = time.perf_counter() - t_s2_0
    can_recheck = time_budget_s is None or _time_left() >= max(2.2, wave_elapsed * 4 / max(1, len(candidates)))
    decision = choose_stage2(dev_rows, paired_seeds, risk_cap=risk_cap,
                             recheck=recheck if can_recheck else None, excluded_seeds=verification)
    more = decision.pop("extra_runs")
    for i, results in more.items():
        total_sims += len(results)
        dev_rows[i].extend(results)
        if archive:
            for sd, row in zip(decision["extra_seeds"], results):
                save_attempt(archive / "decision" / str(i), candidates[i], row, sd)
    chosen = decision["winner"]
    for key in ("safe", "attack"):
        idx = decision[key]
        decision[key + "_plan"] = None if idx is None else asdict(candidates[idx])
    if archive:
        write_json(archive / "selection.json", dict(decision, plans=[asdict(p) for p in candidates],
                   not_screened=[asdict(p) for p in r2_pool[len(candidates):]]))
    if chosen is not None:
        winner_plan = candidates[chosen]
        winner_source = "stage2_crn"
        seeds_used = list(paired_seeds) + (decision["extra_seeds"] if chosen in more else [])
        winner_rows = dev_rows[chosen]
        winner_r2 = dict(decision["scores"][chosen], source="r2_selection", executed=True,
                         seeds=seeds_used, runs=[[r["stars"], r["destruction"]] for r in winner_rows],
                         provenance=compute_plan_provenance(base_doc, winner_plan, dev_docs[chosen], cfg))
        winner_r2["run_details"] = [
            dict(seed=sd, stars=r["stars"], destruction=r["destruction"],
                 end_reason=r.get("end_reason", "unknown"), is_final_score=bool(r.get("is_final_score")),
                 eligible_for_training=bool(r.get("eligible_for_training")),
                 final_tick=(r.get("battle_clock") or {}).get("final_tick", 0))
            for sd, r in zip(seeds_used, winner_rows)]

    t_stage2_s = time.perf_counter() - t_s2_0
    search_elapsed = time.perf_counter() - t0

    # ---- Stage 3: Final Exact + Optional Independent Held-Out Empirical Verification ----
    t_ex0 = time.perf_counter()
    winner_doc = compile_macro_plan(winner_plan, base_doc, base_analysis=base)
    provenance = compute_plan_provenance(base_doc, winner_plan, winner_doc, cfg)
    exact_res = run_closed_loop_sim(pool, winner_doc, cfg=cfg)
    t_exact_s = time.perf_counter() - t_ex0
    total_sims += 1

    if archive:
        write_json(archive / "winner.json", asdict(winner_plan))
        write_json(archive / "compiled.json", winner_doc)
        save_attempt(archive / "verify", winner_plan, exact_res, 0, provenance=provenance)

    t_ver0 = time.perf_counter()
    if verify_seeds > 0:
        v_seeds = verification
        verify_res = evaluate_suite(
            pool,
            ex,
            winner_doc,
            profile_name="empirical",
            cfg=cfg,
            seeds=v_seeds,
            on_result=(lambda sd, row: save_attempt(archive / "verify", winner_plan, row, sd, provenance=provenance)) if archive else None,
        )
        verify_res["executed"] = True
        verify_res["evaluated"] = (verify_res.get("status") == "evaluated")
        verify_res["source"] = "heldout_verify"
        verify_res["seeds"] = list(v_seeds)
        verify_res["provenance"] = dict(provenance)
        total_sims += verify_seeds
    else:
        verify_res = _not_evaluated_bucket("heldout_verify", reason="not_evaluated")
        verify_res["provenance"] = dict(provenance)
    verify_elapsed = time.perf_counter() - t_ver0
    total_elapsed = time.perf_counter() - t0

    if winner_r2.get("provenance", provenance) != provenance:
        raise ValueError("R2 winner changed during recompile")
    winner_r2["provenance"] = dict(provenance)
    exact_bucket = {
        "evaluated": bool(exact_res.get("is_final_score", False)),
        "executed": True,
        "status": "evaluated" if exact_res.get("is_final_score", False) else "failed",
        "source": "exact",
        "n": 1,
        "valid_runs": 1 if exact_res.get("is_final_score", False) else 0,
        "seeds": [0],
        "stars": int(exact_res.get("stars", 0)),
        "destruction": int(exact_res.get("destruction", 0)),
        "remaining_s": exact_res["battle_clock"]["remaining_s"],
        "battle_clock": exact_res["battle_clock"],
        "end_reason": exact_res.get("end_reason"),
        "is_final_score": bool(exact_res.get("is_final_score", False)),
        "eligible_for_training": bool(exact_res.get("eligible_for_training", False)),
        "failure_mode": exact_res.get("failure_mode"),
        "th_destroyed": bool(exact_res.get("th_destroyed", False)),
        "provenance": dict(provenance),
    }
    timings_s = {
        "analyze_base": round(t_analyze_s, 3),
        "candidate_gen": round(t_gen_s, 3),
        "stage1_screen": round(t_stage1_s, 3),
        "stage2_crn": round(t_stage2_s, 3),
        "search_total": round(search_elapsed, 3),
        "final_exact": round(t_exact_s, 3),
        "heldout_verify": round(verify_elapsed, 3),
        "total": round(total_elapsed, 3),
    }

    return {
        "ok": True,
        "eval_mode": cfg.eval_mode,
        "provenance": provenance,
        "winner_source": winner_source,
        "archive_path": str(archive) if archive else None,
        "stage2_decision": decision,
        "search_elapsed_s": round(search_elapsed, 2),
        "verify_elapsed_s": round(verify_elapsed, 2),
        "total_elapsed_s": round(total_elapsed, 2),
        "timings_s": timings_s,
        "time_budget_s": time_budget_s,
        "deadline_hit": deadline_hit,
        "total_sims": total_sims,
        "search_sims": total_sims - (verify_seeds + 1),
        "r2_completed_plans": r2_completed_plans,
        "paired_r2_seeds": list(paired_seeds),
        "disabled_spell_ids": list(disabled_spell_ids),
        "search_diagnostics": gen_diag,
        "fb_candidates_found": len(base.fb_candidates),
        "round1_best": [int(r1_best.get("stars", 0)), int(r1_best.get("destruction", 0))],
        "winner_tag": winner_plan.tag,
        "winner_plan": winner_plan.to_dict(),
        "winner_exact": [int(exact_res.get("stars", 0)), int(exact_res.get("destruction", 0))],
        "winner_exact_rem_s": exact_res["battle_clock"]["remaining_s"],
        "winner_exact_failure_mode": exact_res.get("failure_mode"),
        "winner_exact_th_destroyed": exact_res.get("th_destroyed"),
        "winner_r2_crn": winner_r2,
        "winner_verify_empirical": verify_res,
        "metrics": {
            "exact": exact_bucket,
            "r2_selection": winner_r2,
            "heldout_verify": verify_res,
        },
    }
