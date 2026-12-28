"""One risk policy for the macro search and development benchmark.

Only development outcomes participate in decisions. Exact and verification results
must stay outside these rows. All finalists in a tiebreak see the same extra seeds.
"""
from __future__ import annotations

from typing import Callable, Sequence
from src.sim.robustness_eval import compute_robustness_score

DEFAULT_RISK_CAP = 0.125
EXTRA_SEEDS = (105, 106, 107, 108)
BOUNDARY_SEEDS = (109, 110, 111, 112, 113, 114, 115, 116)


def attack_key(s):
    return s["p3"], s["score_S"], -s["p_le1"], s["mean_dest_pct"]


def safe_key(s):
    return -s["p_le1"], s["th_destroyed_rate"], *attack_key(s)


def risk_key(s, cap=DEFAULT_RISK_CAP):
    if not s.get("evaluated", s.get("status") == "evaluated"):
        return (-1,)
    if s["p_le1"] <= cap:
        return (1, *attack_key(s))
    return (0, *safe_key(s))


def stage2_summary(runs):
    # Never let a partial result or a failed command audit count as a win.
    checked = [
        dict(r, is_final_score=False, th_destroyed=False)
        if not r.get("is_valid_label", True)
        or not r.get("is_final_score", True)
        or r.get("end_reason") in {"runtime_error", "unfinalized", "truncated_by_live_cap"}
        else r for r in runs
    ]
    sc = compute_robustness_score(checked, min_valid_coverage=1.0)
    sc["evaluated"] = sc.get("status") == "evaluated"
    return sc


def choose_stage2(
    candidates: Sequence[Sequence[dict]],
    seeds: Sequence[int],
    *,
    risk_cap: float = DEFAULT_RISK_CAP,
    recheck: Callable[[list[int], tuple[int, ...]], list[list[dict]]] | None = None,
    excluded_seeds: Sequence[int] = (),
    boundary_recheck: bool = False,
    boundary_seeds: Sequence[int] = BOUNDARY_SEEDS,
    incumbent_index: int | None = None,
) -> dict:
    """Rank equally sampled plans. Only compare extended outcomes within the runoff.

    P4.10.7 enhancements (backward-compatible opt-in):
      - ``incumbent_index``: when deep-searching or comparing against a baseline winner, ALWAYS
        retain the incumbent inside any runoff and break exact ``risk_key`` ties in favor of
        the incumbent (prevents deep-search risk regression observed on 10/110 bases in Night 2).
      - ``boundary_recheck=True``: Night 2 proved that finalists landing right on the ``1/8``
        (``12.5%``) risk boundary suffer ``17.3%`` real holdout 1★ (vs ``2.8%`` for ``0/8``).
        When enabled, triggers an extra paired runoff (``boundary_seeds``) whenever the current
        leader has ``0 < p_le1 <= risk_cap`` (or mixed ``p3 > 0 and p_le1 > 0``) and a lower-risk
        contender exists, comparing ONLY equally-sampled finalists!
    """
    if not 0 <= risk_cap <= 1:
        raise ValueError("risk_cap must be in [0,1]")
    if not seeds or len(set(seeds)) != len(seeds) or 0 in seeds or set(seeds).intersection(excluded_seeds):
        raise ValueError("Need distinct development seeds separate from exact and verification")
    if any(len(rows) != len(seeds) for rows in candidates):
        raise ValueError("Unequal number of paired outcomes")
    rows = [list(r) for r in candidates]
    initial = [stage2_summary(r) for r in rows]
    scores = list(initial)
    valid = [i for i, s in enumerate(initial) if s["evaluated"]]

    def attack(i):
        return attack_key(scores[i])

    def safe(i):
        return safe_key(scores[i])

    def rank(i):
        # On exact risk_key tie, keep incumbent if provided.
        return (*risk_key(scores[i], risk_cap), 1 if (incumbent_index is not None and i == incumbent_index) else 0)

    initial_rank = sorted(valid, key=rank, reverse=True)
    attack_id = max(valid, key=attack, default=None)
    safe_id = max(valid, key=safe, default=None)
    mixed = [i for i in valid if scores[i]["p3"] > 0 and scores[i]["p_le1"] > 0]
    extra = tuple(i for i in EXTRA_SEEDS if i not in seeds and i not in excluded_seeds)
    finalists: list[int] = []
    reruns: dict[int, list[dict]] = {}
    active = list(valid)
    status = "not_needed"
    used_extra_seeds: list[int] = []

    if mixed and len(valid) > 1 and len(seeds) < 8:
        status = "unavailable"
        if recheck is not None and extra:
            # Preserve the current winner, incumbent (if any), attack and safety alternatives.
            cand_list = [initial_rank[0], max(mixed, key=attack), safe_id, attack_id]
            if incumbent_index is not None and incumbent_index in valid:
                cand_list.append(incumbent_index)
            finalists = list(dict.fromkeys(c for c in cand_list if c is not None))
            if len(finalists) == 1:
                finalists.append(initial_rank[1])
            fresh = recheck(finalists, extra)
            if len(fresh) != len(finalists) or any(len(r) != len(extra) for r in fresh):
                raise ValueError("Incomplete paired recheck")
            for i, more in zip(finalists, fresh):
                reruns[i] = list(more)
                rows[i].extend(more)
                scores[i] = stage2_summary(rows[i])
            used_extra_seeds.extend(extra)
            active = [i for i in finalists if scores[i]["evaluated"]]
            status = "completed" if active else "no_valid_finalist"

    ranked = sorted(active, key=rank, reverse=True)

    # P4.10.7 P0-2: Optional extra paired recheck for boundary-risk leaders (e.g. exactly 1/8 <=1★!)
    boundary_status = "not_needed"
    boundary_used: list[int] = []
    if boundary_recheck and recheck is not None and len(ranked) >= 2:
        leader = ranked[0]
        ls = scores[leader]
        on_boundary = (0.0 < ls["p_le1"] <= risk_cap) or (ls["p3"] > 0.0 and ls["p_le1"] > 0.0)
        b_pool = tuple(
            s for s in boundary_seeds
            if s not in seeds and s not in used_extra_seeds and s not in excluded_seeds
        )
        if on_boundary and b_pool:
            safe_alt = max(active, key=safe)
            b_finalists = [leader]
            for alt in (safe_alt, incumbent_index, ranked[1]):
                if alt is not None and alt in active and alt not in b_finalists:
                    b_finalists.append(alt)
                if len(b_finalists) >= 2:
                    break
            if len(b_finalists) >= 2:
                b_fresh = recheck(b_finalists, b_pool)
                if len(b_fresh) != len(b_finalists) or any(len(r) != len(b_pool) for r in b_fresh):
                    raise ValueError("Incomplete paired boundary recheck")
                for i, more in zip(b_finalists, b_fresh):
                    reruns.setdefault(i, []).extend(more)
                    rows[i].extend(more)
                    scores[i] = stage2_summary(rows[i])
                boundary_used = list(b_pool)
                used_extra_seeds.extend(b_pool)
                finalists = list(b_finalists)
                active = [i for i in b_finalists if scores[i]["evaluated"]]
                ranked = sorted(active, key=rank, reverse=True)
                boundary_status = "completed" if active else "no_valid_finalist"

    winner = ranked[0] if ranked else None
    reasons = []
    for i, s in enumerate(scores):
        if not s["evaluated"]:
            reasons.append("invalid_outcome")
        elif i not in active:
            reasons.append("not_shortlisted")
        elif i == winner:
            reasons.append("selected" if s["p_le1"] <= risk_cap else "minimum_risk_fallback")
        elif s["p_le1"] > risk_cap:
            reasons.append("over_risk_cap")
        else:
            reasons.append("lower_rank")
    return dict(winner=winner, risk_cap=risk_cap, dev_seeds=list(seeds),
                initial_rank=initial_rank, initial_scores=initial,
                initial_attack=attack_id, initial_safe=safe_id, recheck_status=status,
                boundary_recheck_status=boundary_status, boundary_seeds=boundary_used,
                extra_seeds=used_extra_seeds, finalists=finalists,
                ranked=ranked, attack=max(active, key=attack, default=None),
                safe=max(active, key=safe, default=None), scores=scores, reasons=reasons,
                extra_runs=reruns)
