"""True end-to-end 25-second wall-clock tactical search (P4.10.7 P0-1).

Measures wall-clock STRICTLY from receiving raw structured ``doc`` (including ``analyze_base()``,
candidate generation, compilation, worker queue tail latency, and noisy CRN selection) until an
executable compiled plan is returned:

  - ``mode="exact_only"`` (Plan A): spends the full budget screening unique ``gm_v3`` exact
    candidates in small parallel batches and returns the best valid exact candidate.
  - ``mode="noisy_select"`` (Plan B): reserves the final ``reserve_select_s`` (~8.5–9.5s) for
    adaptive paired CRN selection across Top-K exact finalists:
      * Wave 1-2: 4 finalists × 4 dev seeds (101..104) in two 8-sim waves (~3.6s on 8 workers)
      * Wave 3:   2 runoff finalists × 4 runoff seeds (105..108) in one 8-sim wave (~1.8s)
      * Wave 4:   optional boundary recheck (109..112) if leader lands on the risky boundary
                  (0 < p_le1 <= risk_cap or mixed 3★+1★) and budget still allows!
    Always compares ONLY equally-sampled finalists and dynamically shrinks batches as the
    deadline approaches so ``delivered_in_budget`` holds cleanly.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import math
import random
import time
from typing import Any, Callable, Sequence

from src.planning.macro_plan import MacroPlan, analyze_base, compile_macro_plan
from src.planning.macro_search import (
    _compiled_action_signature,
    crossover_macro_plans,
    generate_initial_macro_plans,
    mutate_macro_plan,
)
from src.planning.selection import (
    DEFAULT_RISK_CAP,
    attack_key,
    risk_key,
    safe_key,
    stage2_summary,
)
from src.sim.closed_loop_sim import ClosedLoopConfig, run_closed_loop_sim
from src.sim.robustness_eval import NOISE_PROFILES

DEFAULT_LIVE_CFG = ClosedLoopConfig(
    enable_fireball=True,
    enable_recall=True,
    enable_hero_guard=True,
    enable_revive=True,
    enable_support_spells=True,
    enable_snipe_reaim=True,
    enable_gw_protection=True,
    enable_ff_gate=True,
    enable_gw_escort_binding=True,
    enable_jit_aq_reaim=True,
    enable_fireball_retarget=True,
    disabled_spell_ids=(26000109,),
)

DEV_SEEDS_4 = (101, 102, 103, 104)
RUNOFF_SEEDS_4 = (105, 106, 107, 108)
BOUNDARY_SEEDS_4 = (109, 110, 111, 112)


def _exact_rank_key(res: dict[str, Any]) -> tuple[int, int, int, int]:
    return (
        1 if res.get("is_valid_label", True) else 0,
        int(res.get("stars", 0)),
        (100 if res.get("th_destroyed") else 0) + int(res.get("destruction", 0)),
        int(res.get("remaining_ticks", 0)),
    )


def run_live_25s_search(
    pool: Any,
    executor: ThreadPoolExecutor,
    doc: dict[str, Any],
    *,
    mode: str = "noisy_select",
    budget_s: float = 25.0,
    reserve_select_s: float = 9.0,
    workers: int = 8,
    support_policy: str = "gm_v3",
    max_screen_cands: int = 48,
    select_top_k: int = 4,
    risk_cap: float = DEFAULT_RISK_CAP,
    seed: int = 20261228,
    cfg: ClosedLoopConfig = DEFAULT_LIVE_CFG,
    noise_profile_name: str = "empirical",
    clock: Callable[[], float] = time.monotonic,
    simulate: Callable[..., dict[str, Any]] = run_closed_loop_sim,
    candidate_scorer: Callable[[Any, Sequence[MacroPlan]], Sequence[float]] | None = None,
    prescreen_pool_size: int = 0,
) -> dict[str, Any]:
    """Run strictly deadline-bounded end-to-end tactical search within ``budget_s`` wall-clock seconds."""
    if mode not in ("exact_only", "noisy_select"):
        raise ValueError(f"Unknown mode: {mode}")
    t0 = clock()
    deadline = t0 + float(budget_s)
    rng = random.Random(seed)
    emp_profile = NOISE_PROFILES[noise_profile_name]

    def remaining() -> float:
        return deadline - clock()

    # Step 1: Base analysis (included INSIDE the 25s wall-clock budget!)
    base_an = analyze_base(doc["level"])
    analyze_s = clock() - t0

    # Generate initial diverse candidate pool (optionally pre-ranked by ValueNet scorer!)
    screen_deadline = deadline if mode == "exact_only" else (deadline - float(reserve_select_s))
    n_init_gen = max(36, int(prescreen_pool_size)) if (candidate_scorer is not None and prescreen_pool_size > 0) else 36
    raw_init = generate_initial_macro_plans(
        doc, base_analysis=base_an, max_candidates=n_init_gen, support_policy=support_policy
    )
    if candidate_scorer is not None and len(raw_init) > 1:
        sc_vals = list(candidate_scorer(base_an, raw_init))
        raw_init = [p for _, p in sorted(zip(sc_vals, raw_init), key=lambda x: -float(x[0]))]

    seen_sigs: set[str] = set()
    screen_pool: list[tuple[MacroPlan, dict[str, Any], dict[str, Any], str]] = []  # (plan, compiled_doc, res, sig)
    dedup_dropped = 0
    batch_wall_hist: list[float] = []

    def _est_batch_s() -> float:
        if not batch_wall_hist:
            return 2.0
        # Conservative P75-like estimate so we rarely overshoot deadline
        srt = sorted(batch_wall_hist)
        return srt[min(len(srt) - 1, int(math.ceil(0.75 * len(srt))) - 1)]

    def _compile_unique(cands: Sequence[MacroPlan], limit: int) -> list[tuple[MacroPlan, dict[str, Any], str]]:
        nonlocal dedup_dropped
        out_u: list[tuple[MacroPlan, dict[str, Any], str]] = []
        for pl in cands:
            if len(out_u) >= limit:
                break
            cd = compile_macro_plan(pl, doc, base_analysis=base_an)
            sig = _compiled_action_signature(cd)
            if sig in seen_sigs:
                dedup_dropped += 1
                continue
            seen_sigs.add(sig)
            out_u.append((pl, cd, sig))
        return out_u

    # Step 2: Exact Screening in small `workers`-sized parallel batches until screen_deadline!
    t_scr0 = clock()
    batch_sz = max(1, int(workers))
    # Cap exact candidates only in noisy_select mode (exact_only uses full budget!)
    screen_cap = max_screen_cands if mode == "noisy_select" else 10000
    init_queue = list(raw_init)
    gen_k = 2
    stagnant = 0

    while len(screen_pool) < screen_cap:
        rem_scr = screen_deadline - clock()
        est_b = _est_batch_s()
        # Keep strict safety margin before screen_deadline (unless we haven't run even 1 batch yet!)
        if screen_pool and rem_scr < max(1.4, est_b * 1.10):
            break
        need_n = min(batch_sz, screen_cap - len(screen_pool))
        batch_u: list[tuple[MacroPlan, dict[str, Any], str]] = []

        if init_queue:
            take_raw: list[MacroPlan] = []
            while init_queue and len(batch_u) < need_n:
                take_raw.append(init_queue.pop(0))
                if len(take_raw) >= need_n * 2:
                    batch_u.extend(_compile_unique(take_raw, need_n - len(batch_u)))
                    take_raw.clear()
            if take_raw and len(batch_u) < need_n:
                batch_u.extend(_compile_unique(take_raw, need_n - len(batch_u)))
        else:
            # Generate evolutionary crossover / failure-guided mutation batch from current elites
            ranked_now = sorted(screen_pool, key=lambda x: _exact_rank_key(x[2]), reverse=True)
            elites = ranked_now[:min(8, max(2, len(ranked_now)))]
            gen_raw: list[MacroPlan] = []
            for m_i in range(need_n * 3):
                if support_policy == "gm_v3" and m_i % 3 == 2 and len(elites) >= 2:
                    pa = elites[(m_i // 3) % len(elites)][0]
                    pb = elites[((m_i // 3) + 1 + (m_i % max(1, len(elites) - 1))) % len(elites)][0]
                    gen_raw.append(crossover_macro_plans(pa, pb, base_an, rng, gen_k * 100 + m_i))
                else:
                    p_par, _, r_par, _ = elites[m_i % len(elites)]
                    gen_raw.append(
                        mutate_macro_plan(
                            p_par, base_an, rng, gen_k * 100 + m_i, failure_mode=str(r_par.get("failure_mode", ""))
                        )
                    )
            if candidate_scorer is not None and len(gen_raw) > need_n:
                g_scores = list(candidate_scorer(base_an, gen_raw))
                gen_raw = [p for _, p in sorted(zip(g_scores, gen_raw), key=lambda x: -float(x[0]))]
            batch_u = _compile_unique(gen_raw, need_n)
            gen_k += 1

        if not batch_u:
            stagnant += 1
            if stagnant >= 3:
                break
            continue
        stagnant = 0
        tb0 = clock()
        res_batch = list(executor.map(lambda item: simulate(pool, item[1], cfg=cfg), batch_u))
        batch_wall_hist.append(clock() - tb0)
        for (pl, cd, sig), res in zip(batch_u, res_batch):
            screen_pool.append((pl, cd, res, sig))

    screen_s = clock() - t_scr0
    if not screen_pool:
        # Ultra-safe fallback if budget was impossibly small
        fb_pl = raw_init[0]
        fb_cd = compile_macro_plan(fb_pl, doc, base_analysis=base_an)
        fb_sig = _compiled_action_signature(fb_cd)
        return {
            "mode": mode,
            "support_policy": support_policy,
            "budget_s": budget_s,
            "delivered_in_budget": clock() <= deadline,
            "timing_s": {"analyze": round(analyze_s, 3), "screen": round(screen_s, 3), "select": 0.0, "total": round(clock() - t0, 3)},
            "screen_evaluated": 0,
            "noisy_sims": 0,
            "winner_plan": asdict(fb_pl),
            "winner_sig": fb_sig,
            "attack_plan": asdict(fb_pl),
            "attack_sig": fb_sig,
            "selection_mode": "zero_screen_fallback",
            "finalist_seeds": [],
            "boundary_rechecked": False,
        }

    ranked_all = sorted(screen_pool, key=lambda x: _exact_rank_key(x[2]), reverse=True)
    ranked_valid = [item for item in ranked_all if item[2].get("is_valid_label", True)] or ranked_all

    # Mode A: Exact-only stops right here and returns top valid exact candidate!
    if mode == "exact_only":
        top_pl, _, top_res, top_sig = ranked_valid[0]
        total_s = clock() - t0
        return {
            "mode": mode,
            "support_policy": support_policy,
            "budget_s": budget_s,
            "delivered_in_budget": total_s <= budget_s,
            "timing_s": {
                "analyze": round(analyze_s, 3),
                "screen": round(screen_s, 3),
                "select": 0.0,
                "total": round(total_s, 3),
            },
            "screen_evaluated": len(screen_pool),
            "exact_3star_found": sum(1 for _, _, r, _ in screen_pool if int(r.get("stars", 0)) == 3),
            "dedup_dropped": dedup_dropped,
            "noisy_sims": 0,
            "winner_plan": asdict(top_pl),
            "winner_sig": top_sig,
            "winner_exact": {"stars": int(top_res.get("stars", 0)), "destruction": int(top_res.get("destruction", 0))},
            "attack_plan": asdict(top_pl),
            "attack_sig": top_sig,
            "selection_mode": "exact_top1",
            "finalist_seeds": [],
            "boundary_rechecked": False,
        }

    # Mode B: Adaptive Paired Noisy CRN Selection inside the remaining budget!
    t_sel0 = clock()
    est_wave_s = max(1.3, _est_batch_s())
    # Dynamically size finalist count k if time is unusually tight
    rem_sel = remaining()
    if rem_sel < est_wave_s * 1.4:
        k_use = 0
    elif rem_sel < est_wave_s * 2.4:
        k_use = min(2, len(ranked_valid))
    else:
        k_use = min(int(select_top_k), len(ranked_valid))

    noisy_sims = 0
    boundary_rechecked = False
    used_dev_seeds: list[int] = []
    used_runoff_seeds: list[int] = []
    used_boundary_seeds: list[int] = []
    sel_mode = "exact_fallback_no_time"

    if k_use >= 2:
        finalists = ranked_valid[:k_use]
        per_runs: list[list[dict[str, Any]]] = [[] for _ in finalists]
        # Pack seeds into `workers`-sized parallel waves so 4 finalists x 2 seeds = 8 sims/wave!
        seeds_per_wave = max(1, batch_sz // k_use)
        dev_chunks = [DEV_SEEDS_4[i:i + seeds_per_wave] for i in range(0, len(DEV_SEEDS_4), seeds_per_wave)]

        for ch in dev_chunks:
            if used_dev_seeds and remaining() < max(1.4, _est_batch_s() * 1.12):
                break
            jobs = [(idx, sd) for idx in range(k_use) for sd in ch]
            tb0 = clock()
            raw = list(executor.map(
                lambda job: simulate(pool, finalists[job[0]][1], cfg=cfg, noise_profile=emp_profile, noise_seed=job[1]),
                jobs,
            ))
            batch_wall_hist.append(clock() - tb0)
            noisy_sims += len(jobs)
            for (idx, _sd), r in zip(jobs, raw):
                per_runs[idx].append(r)
            used_dev_seeds.extend(ch)

        if used_dev_seeds:
            sel_mode = f"dev_{len(used_dev_seeds)}s"
            scores = [stage2_summary(r) for r in per_runs]
            valid_ids = [i for i, sc in enumerate(scores) if sc.get("evaluated")] or list(range(k_use))
            active_ids = list(valid_ids)

            # Wave 3: Top-2 paired runoff on RUNOFF_SEEDS_4 (strictly equal samples among runoff finalists!)
            if len(valid_ids) >= 2 and remaining() >= max(1.5, _est_batch_s() * 1.15):
                rank_init = sorted(valid_ids, key=lambda i: risk_key(scores[i], risk_cap), reverse=True)
                atk_init = max(valid_ids, key=lambda i: attack_key(scores[i]))
                safe_init = max(valid_ids, key=lambda i: safe_key(scores[i]))
                ro_ids: list[int] = []
                for cid in (rank_init[0], atk_init, safe_init, *rank_init[1:]):
                    if cid not in ro_ids:
                        ro_ids.append(cid)
                    if len(ro_ids) == 2:
                        break
                ro_per_wave = max(1, batch_sz // len(ro_ids))
                # Pick how many runoff seeds fit comfortably in remaining time (2 or 4 seeds!)
                ro_chunks = [RUNOFF_SEEDS_4[i:i + ro_per_wave] for i in range(0, len(RUNOFF_SEEDS_4), ro_per_wave)]
                for ch in ro_chunks:
                    if remaining() < max(1.4, _est_batch_s() * 1.15):
                        break
                    jobs = [(cid, sd) for cid in ro_ids for sd in ch]
                    tb0 = clock()
                    raw = list(executor.map(
                        lambda job: simulate(pool, finalists[job[0]][1], cfg=cfg, noise_profile=emp_profile, noise_seed=job[1]),
                        jobs,
                    ))
                    batch_wall_hist.append(clock() - tb0)
                    noisy_sims += len(jobs)
                    for (cid, _sd), r in zip(jobs, raw):
                        per_runs[cid].append(r)
                    used_runoff_seeds.extend(ch)
                if used_runoff_seeds:
                    for cid in ro_ids:
                        scores[cid] = stage2_summary(per_runs[cid])
                    active_ids = [cid for cid in ro_ids if scores[cid].get("evaluated")] or ro_ids
                    sel_mode = f"runoff_{len(used_dev_seeds) + len(used_runoff_seeds)}s"

                    # Wave 4: Optional boundary recheck if leader has 0 < p_le1 <= risk_cap (or mixed 3*+1*)!
                    ranked_ro = sorted(active_ids, key=lambda i: risk_key(scores[i], risk_cap), reverse=True)
                    lead_s = scores[ranked_ro[0]]
                    on_boundary = (0.0 < lead_s["p_le1"] <= risk_cap) or (lead_s["p3"] > 0.0 and lead_s["p_le1"] > 0.0)
                    if on_boundary and len(active_ids) >= 2 and remaining() >= max(1.5, _est_batch_s() * 1.20):
                        b_take = BOUNDARY_SEEDS_4[:min(4, max(2, batch_sz // len(active_ids)))]
                        jobs = [(cid, sd) for cid in active_ids for sd in b_take]
                        tb0 = clock()
                        raw = list(executor.map(
                            lambda job: simulate(pool, finalists[job[0]][1], cfg=cfg, noise_profile=emp_profile, noise_seed=job[1]),
                            jobs,
                        ))
                        batch_wall_hist.append(clock() - tb0)
                        noisy_sims += len(jobs)
                        for (cid, _sd), r in zip(jobs, raw):
                            per_runs[cid].append(r)
                        for cid in active_ids:
                            scores[cid] = stage2_summary(per_runs[cid])
                        used_boundary_seeds.extend(b_take)
                        boundary_rechecked = True
                        sel_mode = f"boundary_{len(used_dev_seeds) + len(used_runoff_seeds) + len(used_boundary_seeds)}s"

            winner_id = max(active_ids, key=lambda i: risk_key(scores[i], risk_cap))
            attack_id = max(active_ids, key=lambda i: attack_key(scores[i]))
            win_pl, _, win_ex, win_sig = finalists[winner_id]
            atk_pl, _, _, atk_sig = finalists[attack_id]
            win_sel_summary = scores[winner_id]
        else:
            win_pl, _, win_ex, win_sig = ranked_valid[0]
            atk_pl, atk_sig = win_pl, win_sig
            win_sel_summary = None
    else:
        win_pl, _, win_ex, win_sig = ranked_valid[0]
        atk_pl, atk_sig = win_pl, win_sig
        win_sel_summary = None

    select_s = clock() - t_sel0
    total_s = clock() - t0
    return {
        "mode": mode,
        "support_policy": support_policy,
        "budget_s": budget_s,
        "reserve_select_s": reserve_select_s,
        "delivered_in_budget": total_s <= budget_s,
        "timing_s": {
            "analyze": round(analyze_s, 3),
            "screen": round(screen_s, 3),
            "select": round(select_s, 3),
            "total": round(total_s, 3),
        },
        "screen_evaluated": len(screen_pool),
        "exact_3star_found": sum(1 for _, _, r, _ in screen_pool if int(r.get("stars", 0)) == 3),
        "dedup_dropped": dedup_dropped,
        "noisy_sims": noisy_sims,
        "winner_plan": asdict(win_pl),
        "winner_sig": win_sig,
        "winner_exact": {"stars": int(win_ex.get("stars", 0)), "destruction": int(win_ex.get("destruction", 0))},
        "winner_dev_summary": win_sel_summary,
        "attack_plan": asdict(atk_pl),
        "attack_sig": atk_sig,
        "selection_mode": sel_mode,
        "finalist_seeds": used_dev_seeds + used_runoff_seeds + used_boundary_seeds,
        "boundary_rechecked": boundary_rechecked,
    }
