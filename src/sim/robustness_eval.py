"""Unified 4-tier robustness & noise evaluation framework (P2).

Unifies all simulator noise evaluation under 4 standardized suites:
  1. ``exact``      : 0-noise deterministic check (within real 180s = first_deploy + 11250t).
  2. ``tier_b``     : Legacy historical benchmark (±2 ticks, ±16 sub-tiles per axis).
  3. ``empirical``  : Post-upgrade native 1280x960 live Atrasis error model (calibrated from
                      live_fc_replay6_actual / live_fc_replay4_cl: median -1t, ~10-16st 2D
                      radial error + correlated camera-frame drift across nearby commands).
  4. ``stress``     : Heavy latency spikes, correlated camera offset, and wide timing jitter.

Also computes GPT + Gemini merged normalized multi-objective robustness score:
    S = 0.65 * P_3star + 0.20 * mean_D + 0.10 * worst_D + 0.05 * mean_T - 0.30 * P_le1star
with exact 95% Wilson score confidence intervals on ``P_3star``.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import dataclass
import math
import random
from typing import Any, Callable, Mapping, Sequence

from src.sim.closed_loop_sim import BATTLE_DURATION_TICKS, ClosedLoopConfig, run_closed_loop_sim
from src.sim.noise_model import (
    NOISE_PROFILES,
    SKIP_JITTER_CTS,
    ExecutionNoiseInjector,
    NoiseProfile,
    apply_noise_profile,
)
from src.sim.offline_pool import AlignedReplayPool


def wilson_ci_95(successes: int, n: int) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval ``(lo, hi)`` for proportion ``successes / n``."""
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def compute_robustness_score(
    results: Sequence[Mapping[str, Any]],
    *,
    min_valid_coverage: float = 0.75,
) -> dict[str, Any]:
    """Compute normalized multi-objective robustness score S & Wilson 95% CI (P4.9-1 strict validity).

    S = 0.65 * P_3star_lb + 0.20 * mean_D_lb + 0.10 * worst_D_lb + 0.05 * mean_T - 0.30 * P_le1star_ub
    where invalid / truncated / unfinalized / runtime-error attempts remain in denominator ``n``
    so truncated runs NEVER inflate scores, while valid-only summaries & coverage are reported alongside!
    """
    n = len(results)
    if n == 0:
        return {
            "n": 0,
            "valid_runs": 0,
            "eligible_for_training_runs": 0,
            "valid_coverage": 0.0,
            "status": "not_evaluated",
            "insufficient_evidence": True,
            "score_S": 0.0,
        }

    end_reasons: dict[str, int] = {}
    failure_modes: dict[str, int] = {}
    valid_runs = 0
    eligible_runs = 0
    truncated_runs = 0
    error_runs = 0
    unfinalized_runs = 0
    th_destroyed_cnt = 0

    all_dests: list[float] = []
    valid_stars: list[int] = []
    valid_dests: list[float] = []
    valid_rem_t: list[float] = []
    # Conservative all-attempts arrays (invalid/truncated/error contribute 0 to lower-bound 3★ / dest, 1 to <=1★ risk!)
    lb_dests: list[float] = []
    n3_valid = 0
    n_le1_valid = 0
    n_le1_conservative = 0

    for r in results:
        er = str(r.get("end_reason", "unknown"))
        end_reasons[er] = end_reasons.get(er, 0) + 1
        fm = str(r.get("failure_mode", "unknown"))
        failure_modes[fm] = failure_modes.get(fm, 0) + 1

        st_i = int(r.get("stars", 0))
        d_f = float(r.get("destruction", 0)) / 100.0
        rem_f = min(1.0, max(0.0, float(r.get("remaining_ticks", 0)) / float(BATTLE_DURATION_TICKS)))
        all_dests.append(d_f)

        is_final = bool(
            r.get(
                "is_final_score",
                r.get("is_valid_label", True) and er not in ("truncated_by_live_cap", "unfinalized", "runtime_error"),
            )
        )
        is_elig = bool(r.get("eligible_for_training", is_final and r.get("is_valid_label", True)))

        if r.get("th_destroyed", st_i >= 2):
            th_destroyed_cnt += 1
        if er == "runtime_error":
            error_runs += 1
        elif er == "unfinalized":
            unfinalized_runs += 1
        elif er == "truncated_by_live_cap":
            truncated_runs += 1

        if is_final:
            valid_runs += 1
            if is_elig:
                eligible_runs += 1
            valid_stars.append(st_i)
            valid_dests.append(d_f)
            valid_rem_t.append(rem_f)
            lb_dests.append(d_f)
            if st_i == 3:
                n3_valid += 1
            if st_i <= 1:
                n_le1_valid += 1
                n_le1_conservative += 1
        else:
            lb_dests.append(0.0)
            n_le1_conservative += 1

    valid_coverage = valid_runs / n
    insufficient_evidence = (valid_runs == 0) or (valid_coverage < min_valid_coverage)
    if valid_runs == 0:
        eval_status = "failed"
    elif valid_coverage < min_valid_coverage:
        eval_status = "insufficient_evidence"
    else:
        eval_status = "evaluated"

    # Lower-bound success rate over ALL attempts (truncated/error stay in denominator!)
    p3_lb = n3_valid / n
    p_le1_ub = n_le1_conservative / n
    mean_d_lb = sum(lb_dests) / n
    k_worst_all = max(1, n // 4)
    worst_d_lb = sum(sorted(lb_dests)[:k_worst_all]) / k_worst_all

    # Valid-only averages (strictly over finalized outcomes)
    valid_p3 = (n3_valid / valid_runs) if valid_runs > 0 else 0.0
    valid_p_le1 = (n_le1_valid / valid_runs) if valid_runs > 0 else 1.0
    valid_mean_d = (sum(valid_dests) / valid_runs) if valid_runs > 0 else 0.0
    k_worst_v = max(1, valid_runs // 4) if valid_runs > 0 else 1
    valid_worst_d = (sum(sorted(valid_dests)[:k_worst_v]) / k_worst_v) if valid_runs > 0 else 0.0
    mean_t = (sum(t for s, t in zip(valid_stars, valid_rem_t) if s == 3) / n3_valid) if n3_valid > 0 else 0.0

    # Conservative score S penalizes missing/truncated outcomes automatically via lower-bound terms
    score = 0.65 * p3_lb + 0.20 * mean_d_lb + 0.10 * worst_d_lb + 0.05 * mean_t - 0.30 * p_le1_ub
    if insufficient_evidence:
        score -= 0.25 * (1.0 - valid_coverage)
    ci_lo, ci_hi = wilson_ci_95(n3_valid, n)
    return {
        "n": n,
        "status": eval_status,
        "valid_runs": valid_runs,
        "eligible_for_training_runs": eligible_runs,
        "valid_coverage": round(valid_coverage, 4),
        "insufficient_evidence": insufficient_evidence,
        "truncated_runs": truncated_runs,
        "error_runs": error_runs,
        "unfinalized_runs": unfinalized_runs,
        "end_reasons": end_reasons,
        "failure_modes": failure_modes,
        "th_destroyed_rate": round(th_destroyed_cnt / n, 4),
        "three_stars": n3_valid,
        "p3": round(p3_lb, 4),
        "p3_lower_bound": round(p3_lb, 4),
        "valid_p3": round(valid_p3, 4),
        "p3_wilson_95": [ci_lo, ci_hi],
        "p_le1": round(p_le1_ub, 4),
        "valid_p_le1": round(valid_p_le1, 4),
        "mean_dest_pct": round(valid_mean_d * 100.0, 2) if valid_runs > 0 else 0.0,
        "all_attempts_mean_dest_pct": round((sum(all_dests) / n) * 100.0, 2),
        "worst_q_dest_pct": round(valid_worst_d * 100.0, 2) if valid_runs > 0 else 0.0,
        "min_dest_pct": int(round(min(valid_dests) * 100.0)) if valid_dests else 0,
        "mean_rem_s_on_3star": round(mean_t * 180.0, 2),
        "score_S": round(score, 4),
        "mean_step_calls": round(sum(int(r.get("step_calls", 1)) for r in results) / n, 1),
    }


def evaluate_suite(
    pool: AlignedReplayPool,
    ex: ThreadPoolExecutor,
    doc: Mapping[str, Any],
    *,
    profile_name: str,
    cfg: ClosedLoopConfig,
    seeds: Sequence[int] = tuple(range(1, 33)),
    on_result: Callable[[int, Mapping[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Evaluate ``doc`` under ``profile_name`` and ``cfg`` across ``seeds`` using single-point execution noise."""
    profile = NOISE_PROFILES[profile_name]
    use_seeds = (0,) if profile_name == "exact" else tuple(seeds)
    # P4.5-3: pass clean doc + (profile, seed) straight into run_closed_loop_sim so noise is injected
    # ONCE at the final execution boundary for BOTH planned and dynamically generated/rewritten commands!
    outs = list(
        ex.map(
            lambda sd: run_closed_loop_sim(pool, doc, cfg=cfg, noise_profile=profile, noise_seed=sd),
            use_seeds,
        )
    )
    if on_result is not None:
        for sd, row in zip(use_seeds, outs):
            on_result(sd, row)
    summary = compute_robustness_score(outs)
    summary["profile"] = profile_name
    summary["seeds"] = list(use_seeds)
    summary["runs"] = [[int(r.get("stars", 0)), int(r.get("destruction", 0))] for r in outs]
    summary["run_details"] = [
        {
            "seed": int(sd),
            "stars": int(r.get("stars", 0)),
            "destruction": int(r.get("destruction", 0)),
            "end_reason": str(r.get("end_reason", "unknown")),
            "is_final_score": bool(r.get("is_final_score", False)),
            "eligible_for_training": bool(r.get("eligible_for_training", False)),
            "final_tick": int((r.get("battle_clock") or {}).get("final_tick", 0)),
        }
        for sd, r in zip(use_seeds, outs)
    ]
    # Behavioral telemetry summary for clean P4.5-3 attribution
    ev_counts: dict[str, int] = {}
    invis_applied = 0
    for r in outs:
        for ev in r.get("closed_loop_events") or []:
            nm = str(ev.get("event", "unknown"))
            ev_counts[nm] = ev_counts.get(nm, 0) + 1
            if nm == "fireball_invis_solver" and ev.get("applied"):
                invis_applied += 1
    summary["behavior_events"] = ev_counts
    summary["fireball_invis_applied_runs"] = invis_applied
    return summary
