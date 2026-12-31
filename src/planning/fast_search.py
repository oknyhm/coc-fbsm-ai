"""P4.11.9b/v0.2.0 Fast 25-Second Search Engine: Early Evolution + Balanced 3s×2cc Selection.

Self-contained, pure-Python search primitives shared by offline 25s benchmarks,
future ValueNet/GBDT candidate re-rankers (`candidate_scorer`), and live 25-second
scouting deployment. Zero cheating: uses only visible layout analysis (`analyze_base`)
and closed-loop simulation. Zero dependency on `benchmarks/` scripts.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import statistics
import time
from typing import Any, Callable, Sequence

from src.paths import ROOT
from src.planning.macro_plan import MacroPlan, analyze_base, compile_macro_plan
from src.planning.macro_search import (
    _compiled_action_signature,
    crossover_macro_plans,
    generate_initial_macro_plans,
    mutate_macro_plan,
)
from src.planning.paired_runoff import balanced_panel
from src.planning.selection import DEFAULT_RISK_CAP, risk_key, stage2_summary
from src.sim.base_loader import load_th19_layout_as_legend1_doc
from src.sim.closed_loop_sim import ClosedLoopConfig, run_closed_loop_sim
from src.sim.garrison import CASTLES, CASTLE_WEIGHTS, LEGACY_CASTLE_WEIGHTS, configure_defense
from src.sim.noise_model import NOISE_PROFILES

CASTLE_NAMES: tuple[str, ...] = tuple(CASTLES.keys())
_EMP_PROFILE = NOISE_PROFILES["empirical"]


def _is_valid_result(res: dict[str, Any]) -> bool:
    return bool(res.get("is_valid_label", True)) and bool(res.get("is_final_score", True))


def _exact_rank_key(res: dict[str, Any]) -> tuple[int, int, int, int]:
    return (
        1 if _is_valid_result(res) else 0,
        int(res.get("stars", 0)),
        (100 if res.get("th_destroyed") else 0) + int(res.get("destruction", 0)),
        int(res.get("remaining_ticks", 0)),
    )


def _plan_archetype(pl: MacroPlan) -> tuple[Any, Any]:
    tx, ty = pl.fb_target_xy
    return ((round(float(tx)), round(float(ty))), pl.push_edge)


def select_stratified_finalists(
    valid_cands: Sequence[tuple[MacroPlan, dict[str, Any], str, dict[str, Any]]],
    k_noise: int,
    castles: Sequence[str] = CASTLE_NAMES,
) -> list[tuple[MacroPlan, dict[str, Any], str, dict[str, Any]]]:
    """Per-castle stratified finalist promotion (eliminates easy-CC luck bias in screening).

    - Round 1: Guarantees the #1 valid candidate from each screened castle bucket advances (up to `k_noise`).
    - Round 2: Fills remaining slots by bucket-normalized destruction margin + `_exact_rank_key`,
      preferring distinct `(fb_target, push_edge)` archetype diversity first.
    """
    if len(valid_cands) <= k_noise:
        return sorted(valid_cands, key=lambda it: _exact_rank_key(it[1]), reverse=True)

    by_cc: dict[str, list[tuple[MacroPlan, dict[str, Any], str, dict[str, Any]]]] = defaultdict(list)
    for item in valid_cands:
        cc = str(item[3].get("screen_castle", castles[0]))
        by_cc[cc].append(item)
    for cc in by_cc:
        by_cc[cc].sort(key=lambda it: _exact_rank_key(it[1]), reverse=True)

    selected: list[tuple[MacroPlan, dict[str, Any], str, dict[str, Any]]] = []
    used_sigs: set[str] = set()
    used_archetypes: set[tuple[Any, Any]] = set()

    r1_picks: list[tuple[MacroPlan, dict[str, Any], str, dict[str, Any]]] = []
    for cc in castles:
        bucket = by_cc.get(cc)
        if bucket:
            r1_picks.append(bucket[0])
    if len(r1_picks) > k_noise:
        r1_picks.sort(key=lambda it: _exact_rank_key(it[1]), reverse=True)
        r1_picks = r1_picks[:k_noise]
    for item in r1_picks:
        if item[2] not in used_sigs:
            selected.append(item)
            used_sigs.add(item[2])
            used_archetypes.add(_plan_archetype(item[0]))

    if len(selected) >= k_noise:
        return selected[:k_noise]

    cc_means: dict[str, float] = {
        cc: (statistics.mean(float(it[1].get("destruction", 0)) for it in b) if b else 0.0)
        for cc, b in by_cc.items()
    }
    remaining: list[tuple[tuple[Any, ...], tuple[MacroPlan, dict[str, Any], str, dict[str, Any]]]] = []
    for cc, bucket in by_cc.items():
        mu = cc_means[cc]
        for rank_in_cc, item in enumerate(bucket):
            if item[2] in used_sigs:
                continue
            arch = _plan_archetype(item[0])
            is_novel_arch = 1 if arch not in used_archetypes else 0
            margin = float(item[1].get("destruction", 0)) - mu
            score_key = (
                1 if item[1].get("stars", 0) == 3 else 0,
                is_novel_arch,
                -rank_in_cc,
                round(margin, 3),
                _exact_rank_key(item[1]),
            )
            remaining.append((score_key, item))
    remaining.sort(key=lambda x: x[0], reverse=True)
    for _, item in remaining:
        if len(selected) >= k_noise:
            break
        if item[2] not in used_sigs:
            selected.append(item)
            used_sigs.add(item[2])
            used_archetypes.add(_plan_archetype(item[0]))
    return selected


def _stratified_parents(
    valid_cands: Sequence[tuple[MacroPlan, dict[str, Any], str, dict[str, Any]]],
    max_parents: int = 12,
) -> list[MacroPlan]:
    """Select breeding parents across all screened castle buckets."""
    top = select_stratified_finalists(valid_cands, min(max_parents, len(valid_cands)))
    return [it[0] for it in top]


def _check_inventory_extra(executed_cmds: Sequence[dict[str, Any]]) -> int:
    spells = Counter(e["c"].get("d") for e in executed_cmds if e.get("ct") == 7495)
    inv = Counter(e["c"].get("d") for e in executed_cmds if e.get("ct") == 7962)
    return int(
        spells[26000035] > 3
        or spells[26000005] > 1
        or spells[26000009] > 1
        or inv[4000053] > 1
        or inv[4000084] > 3
        or inv[4000057] > 9
        or inv[4000150] > 2
    )


def _compact_selection_run(res: dict[str, Any], *, castle: str, seed: int) -> dict[str, Any]:
    cmds = res.get("executed_commands") or []
    return {
        "castle": castle,
        "seed": int(seed),
        "stars": int(res.get("stars", 0)),
        "destruction": int(res.get("destruction", 0)),
        "th_destroyed": bool(res.get("th_destroyed", False)),
        "end_reason": str(res.get("end_reason", "")),
        "failure_mode": str(res.get("failure_mode", "")),
        "remaining_ticks": int(res.get("remaining_ticks", 0)),
        "is_valid_label": bool(res.get("is_valid_label", True)),
        "is_final_score": bool(res.get("is_final_score", True)),
        "extra": int(_check_inventory_extra(cmds)),
    }


def _summarize_selection_runs(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not runs:
        return {
            "n": 0,
            "valid_count": 0,
            "p_3star": 0.0,
            "p_le1": 0.0,
            "p_th": 0.0,
            "mean_dest": 0.0,
            "weighted_p3_new": 0.0,
            "weighted_p3_legacy": 0.0,
            "weighted_dest_new": 0.0,
            "weighted_dest_legacy": 0.0,
            "ice4_p3": None,
            "worst_cc_p3": 0.0,
            "extra_total": 0,
            "invalid_count": 0,
            "per_castle": {},
        }
    base = stage2_summary(runs)
    n_all = len(runs)
    valid_runs = [r for r in runs if _is_valid_result(r)]
    base["p_3star"] = round(sum(1 for r in valid_runs if r["stars"] == 3) / n_all, 4)
    base["p_le1"] = round(sum(1 for r in runs if (not _is_valid_result(r)) or r["stars"] <= 1) / n_all, 4)
    base["p_th"] = round(sum(1 for r in valid_runs if r.get("th_destroyed")) / n_all, 4)
    base["mean_dest"] = round(statistics.mean((r["destruction"] if _is_valid_result(r) else 0) for r in runs), 2)
    per_cc: dict[str, dict[str, Any]] = {}
    for cc in CASTLE_NAMES:
        sub = [r for r in runs if r.get("castle") == cc]
        if sub:
            nc = len(sub)
            vsub = [r for r in sub if _is_valid_result(r)]
            per_cc[cc] = {
                "n": nc,
                "p_3star": round(sum(1 for r in vsub if r["stars"] == 3) / nc, 4),
                "p_le1": round(sum(1 for r in sub if (not _is_valid_result(r)) or r["stars"] <= 1) / nc, 4),
                "p_th": round(sum(1 for r in vsub if r.get("th_destroyed")) / nc, 4),
                "mean_dest": round(statistics.mean((r["destruction"] if _is_valid_result(r) else 0) for r in sub), 2),
            }

    def _wavg(wmap: dict[str, int], field: str) -> float:
        num = sum(wmap[cc] * per_cc[cc][field] for cc in per_cc)
        den = sum(wmap[cc] for cc in per_cc) or 1
        return num / den

    base["weighted_p3_new"] = round(_wavg(CASTLE_WEIGHTS, "p_3star"), 4)
    base["weighted_p3_legacy"] = round(_wavg(LEGACY_CASTLE_WEIGHTS, "p_3star"), 4)
    base["weighted_dest_new"] = round(_wavg(CASTLE_WEIGHTS, "mean_dest"), 2)
    base["weighted_dest_legacy"] = round(_wavg(LEGACY_CASTLE_WEIGHTS, "mean_dest"), 2)
    base["ice4_p3"] = per_cc["ice4"]["p_3star"] if "ice4" in per_cc else None
    base["worst_cc_p3"] = min((v["p_3star"] for v in per_cc.values()), default=0.0)
    base["extra_total"] = sum(int(r.get("extra", 0)) for r in runs)
    base["valid_count"] = len(valid_runs)
    base["invalid_count"] = n_all - len(valid_runs)
    base["per_castle"] = per_cc
    return base


def _validate_loaded_doc(doc: dict[str, Any], label: str) -> dict[str, Any]:
    if not isinstance(doc.get("level"), dict) or not isinstance(doc.get("attacker"), dict):
        raise ValueError(f"Loaded battle doc missing 'level' or 'attacker' for {label}")
    if doc.get("battleModifier") != 92000001:
        raise ValueError(f"Unexpected battleModifier={doc.get('battleModifier')} for {label}")
    return doc


def _load_search_doc(case_or_doc: dict[str, Any] | str | Path) -> dict[str, Any]:
    """Load a TH19 Legend I battle doc from a layout/replay path, `case_row`, or preloaded doc.

    Supports both `village-layout` JSONs (`village.layout.objects`) and replay-format JSONs
    with top-level `level`/`attacker` (stripping any prior `cmd` stream while preserving init).
    """
    if isinstance(case_or_doc, dict) and "level" in case_or_doc and "attacker" in case_or_doc:
        doc = json.loads(json.dumps(case_or_doc))
        doc["cmd"] = []
        return _validate_loaded_doc(doc, str(case_or_doc.get("case_id", "<dict>")))

    if isinstance(case_or_doc, (str, Path)):
        raw_path = Path(case_or_doc)
        label = raw_path.name
    elif isinstance(case_or_doc, dict) and "path" in case_or_doc:
        raw_path = Path(case_or_doc["path"])
        label = str(case_or_doc.get("case_id", raw_path.name))
    else:
        raise ValueError("case_row must be a battle doc with 'level'/'attacker' or a mapping containing 'path'")

    p = raw_path if raw_path.is_absolute() else (ROOT / raw_path)
    if not p.exists():
        raise FileNotFoundError(f"Layout file missing: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "level" in raw and "attacker" in raw:
        # Strip prior combat commands while preserving non-combat initialization commands (e.g. ct=7130/8040)
        raw["cmd"] = [c for c in (raw.get("cmd") or []) if int(c.get("ct", 0)) in (7130, 8040)]
        raw.setdefault("battleModifier", 92000001)
        return _validate_loaded_doc(raw, label)
    doc = load_th19_layout_as_legend1_doc(p)
    return _validate_loaded_doc(doc, label)


def _default_eval_doc_on_scenario(
    pool: Any,
    compiled_doc: dict[str, Any],
    *,
    castle: str,
    cfg: ClosedLoopConfig,
    noise_seed: int | None,
) -> dict[str, Any]:
    scen_doc = configure_defense(compiled_doc, castle=castle)
    if noise_seed is None:
        return run_closed_loop_sim(pool, scen_doc, cfg=cfg, noise_profile=None)
    return run_closed_loop_sim(pool, scen_doc, cfg=cfg, noise_profile=_EMP_PROFILE, noise_seed=int(noise_seed))


def order_initial_plans_with_longwalk_cap(
    plans: Sequence[MacroPlan],
    *,
    init_quota: int,
    max_longwalk_frac: float | None = None,
) -> list[MacroPlan]:
    """Reorder initial plans so >=40s long-walk candidates stay within `max_longwalk_frac` of `init_quota`.

    Excess long-walk plans are moved to the tail (not deleted) so full-budget searches or
    backfills can still draw from them if needed.
    """
    if max_longwalk_frac is None or not plans:
        return list(plans)
    max_lw = max(1, int(math.floor(init_quota * float(max_longwalk_frac))))
    head: list[MacroPlan] = []
    deferred_lw: list[MacroPlan] = []
    lw_kept = 0
    for pl in plans:
        if float(pl.gw_walk_s) >= 40.0:
            if lw_kept < max_lw:
                head.append(pl)
                lw_kept += 1
            else:
                deferred_lw.append(pl)
        else:
            head.append(pl)
    return head + deferred_lw


def inject_incumbent_finalist(
    finalists: Sequence[tuple[MacroPlan, dict[str, Any], str, dict[str, Any]]],
    incumbent_entry: tuple[MacroPlan, dict[str, Any], str, dict[str, Any]] | None,
    k_finalists: int,
) -> list[tuple[MacroPlan, dict[str, Any], str, dict[str, Any]]]:
    """Reserve a finalist seat for a historical incumbent without increasing total finalist budget.

    If `incumbent_entry` is already in `finalists` (by compiled `sig`), returns `finalists[:k_finalists]`.
    Otherwise replaces the last seat (`finalists[k_finalists - 1]`) with `incumbent_entry`.
    """
    out = list(finalists[:k_finalists])
    if incumbent_entry is None or k_finalists <= 0:
        return out
    inc_sig = incumbent_entry[2]
    if any(it[2] == inc_sig for it in out):
        return out
    if len(out) < k_finalists:
        out.append(incumbent_entry)
    else:
        out[-1] = incumbent_entry
    return out


def build_selection_cells(
    selection_mode: str,
    dev_seeds: Sequence[int],
    *,
    castles: Sequence[str] = CASTLE_NAMES,
    panel_offset: int = 0,
) -> list[tuple[str, int]]:
    """Build exact 6 `(castle, seed)` scenarios per finalist (18 sims total for Top-3).

    - `1s6c`: 1 seed × all 6 castles = 6 cells/finalist.
    - `3s2c`: 3 distinct seeds × 2 balanced castles/seed = 6 cells/finalist.
    """
    if selection_mode == "1s6c":
        if not dev_seeds:
            raise ValueError("1s6c requires >= 1 dev seed")
        sd = int(dev_seeds[0])
        return [(cc, sd) for cc in castles]
    if selection_mode == "3s2c":
        if len(dev_seeds) < 3:
            raise ValueError("3s2c requires >= 3 distinct dev seeds")
        return list(balanced_panel(castles, tuple(int(s) for s in dev_seeds[:3]), offset=panel_offset))
    raise ValueError(f"Unknown selection_mode={selection_mode!r}; expected '1s6c' or '3s2c'")


def generate_diverse_offspring_wave(
    screen_pool: Sequence[tuple[MacroPlan, dict[str, Any], str, dict[str, Any]]],
    base_an: Any,
    doc: dict[str, Any],
    rng: random.Random,
    *,
    wave_size: int,
    seen_sigs: set[str],
    compiled_cache: dict[str, dict[str, Any]],
    gen_idx: int,
    max_per_archetype: int = 2,
    crossover_prob: float = 0.60,
) -> list[tuple[MacroPlan, dict[str, Any], str, str, list[str]]]:
    """Generate up to `wave_size` deduplicated, archetype-diverse crossover/mutation offspring.

    Returns list of `(plan, compiled_doc, sig, op, parent_tags)` ready for parallel simulation.
    """
    valid = [it for it in screen_pool if it[1].get("is_valid_label", True)] or list(screen_pool)
    parents = _stratified_parents(valid, max_parents=10)
    if not parents:
        return []
    out: list[tuple[MacroPlan, dict[str, Any], str, str, list[str]]] = []
    arch_counts: Counter = Counter()
    attempts = 0
    max_attempts = max(48, wave_size * 10)
    while len(out) < wave_size and attempts < max_attempts:
        attempts += 1
        if len(parents) >= 2 and rng.random() < crossover_prob:
            p1, p2 = rng.sample(parents[: min(10, len(parents))], 2)
            ch = crossover_macro_plans(p1, p2, base_an, rng, gen_idx * 1000 + attempts)
            op = "crossover"
            ptags = [p1.tag, p2.tag]
        else:
            p1 = rng.choice(parents[: min(10, len(parents))])
            ch = mutate_macro_plan(p1, base_an, rng, gen_idx * 1000 + attempts)
            op = "mutate"
            ptags = [p1.tag]
        if ch is None:
            continue
        arch = _plan_archetype(ch)
        if arch_counts[arch] >= max_per_archetype and attempts < max_attempts * 0.75:
            continue
        cdoc = compile_macro_plan(ch, doc, base_analysis=base_an)
        sig = _compiled_action_signature(cdoc)
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        compiled_cache[sig] = cdoc
        arch_counts[arch] += 1
        out.append((ch, cdoc, sig, op, ptags))
    return out


def run_fixed_budget_screen(
    pool: Any,
    ex: ThreadPoolExecutor | None,
    doc: dict[str, Any],
    base_an: Any,
    *,
    cfg: ClosedLoopConfig,
    exact_budget: int = 40,
    init_quota: int = 24,
    wave_size: int = 8,
    max_longwalk_frac: float | None = None,
    rng_seed: int = 870001,
    eval_fn: Callable[..., dict[str, Any]] | None = None,
    candidate_scorer: Callable[[MacroPlan, Any], float] | None = None,
) -> dict[str, Any]:
    """Fixed-budget exact screen supporting early evolution (`init_quota < exact_budget`).

    Runs up to `init_quota` initial plans in round-robin waves of `wave_size`, then
    immediately switches to `generate_diverse_offspring_wave` for all remaining slots up
    to `exact_budget`. Optional `candidate_scorer(plan, base_an) -> float` re-orders the
    initial queue (exact no-op when `None`).
    """
    eval_fn = eval_fn or _default_eval_doc_on_scenario
    t0 = time.monotonic()
    rng = random.Random(rng_seed)
    raw_init = generate_initial_macro_plans(
        doc,
        base_analysis=base_an,
        max_candidates=max(init_quota + 16, 44),
        support_policy="gm_v3",
    )
    if candidate_scorer is not None:
        raw_init = sorted(raw_init, key=lambda pl: float(candidate_scorer(pl, base_an)), reverse=True)
    init_queue = order_initial_plans_with_longwalk_cap(
        raw_init, init_quota=init_quota, max_longwalk_frac=max_longwalk_frac
    )

    seen_sigs: set[str] = set()
    compiled_cache: dict[str, dict[str, Any]] = {}
    screen_pool: list[tuple[MacroPlan, dict[str, Any], str, dict[str, Any]]] = []
    q_idx = 0
    cursor = 0
    gen_idx = 1
    stalled = 0

    while len(screen_pool) < exact_budget and stalled < 3:
        need = min(wave_size, exact_budget - len(screen_pool))
        batch: list[tuple[MacroPlan, dict[str, Any], str, str, list[str], str]] = []

        if len(screen_pool) < init_quota and q_idx < len(init_queue):
            init_need = min(need, init_quota - len(screen_pool))
            while len(batch) < init_need and q_idx < len(init_queue):
                pl = init_queue[q_idx]
                q_idx += 1
                cdoc = compile_macro_plan(pl, doc, base_analysis=base_an)
                sig = _compiled_action_signature(cdoc)
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                compiled_cache[sig] = cdoc
                cc = CASTLE_NAMES[cursor % len(CASTLE_NAMES)]
                cursor += 1
                batch.append((pl, cdoc, sig, "init", [], cc))

        if len(batch) < need and screen_pool:
            evo_need = need - len(batch)
            offspring = generate_diverse_offspring_wave(
                screen_pool,
                base_an,
                doc,
                rng,
                wave_size=evo_need,
                seen_sigs=seen_sigs,
                compiled_cache=compiled_cache,
                gen_idx=gen_idx,
            )
            gen_idx += 1
            for pl, cdoc, sig, op, ptags in offspring:
                cc = CASTLE_NAMES[cursor % len(CASTLE_NAMES)]
                cursor += 1
                batch.append((pl, cdoc, sig, op, ptags, cc))

        if not batch:
            stalled += 1
            continue

        _call = lambda item: eval_fn(pool, item[1], castle=item[5], cfg=cfg, noise_seed=None)
        res_list = list(ex.map(_call, batch)) if ex is not None else [_call(item) for item in batch]
        before = len(screen_pool)
        for (pl, _cdoc, sig, op, ptags, cc), res in zip(batch, res_list):
            screen_pool.append((
                pl,
                res,
                sig,
                {"op": op, "parents": ptags, "screen_castle": cc, "rank_order": len(screen_pool) + 1},
            ))
        stalled = stalled + 1 if len(screen_pool) == before else 0

    op_counts = Counter(it[3]["op"] for it in screen_pool)
    return {
        "elapsed_s": round(time.monotonic() - t0, 3),
        "screen_pool": screen_pool,
        "compiled_cache": compiled_cache,
        "screen_count": len(screen_pool),
        "op_counts": dict(op_counts),
        "screen_3stars": sum(1 for _, r, _, _ in screen_pool if r.get("stars") == 3),
        "longwalk_count": sum(1 for pl, _, _, _ in screen_pool if float(pl.gw_walk_s) >= 40.0),
    }


def select_from_finalists(
    pool: Any,
    ex: ThreadPoolExecutor | None,
    finalists: Sequence[tuple[MacroPlan, dict[str, Any], str, dict[str, Any]]],
    compiled_cache: dict[str, dict[str, Any]],
    *,
    cfg: ClosedLoopConfig,
    selection_mode: str,
    dev_seeds: Sequence[int],
    risk_cap: float = DEFAULT_RISK_CAP,
    panel_offset: int = 0,
    eval_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate fixed Top-K finalists under `1s6c` or `3s2c` (identical 6-sim/finalist budget)."""
    eval_fn = eval_fn or _default_eval_doc_on_scenario
    t0 = time.monotonic()
    cells = build_selection_cells(selection_mode, dev_seeds, castles=CASTLE_NAMES, panel_offset=panel_offset)
    jobs = [(fi, cc, sd) for fi in range(len(finalists)) for cc, sd in cells]
    _call = lambda j: eval_fn(pool, compiled_cache[finalists[j[0]][2]], castle=j[1], cfg=cfg, noise_seed=j[2])
    res_list = list(ex.map(_call, jobs)) if ex is not None else [_call(j) for j in jobs]
    per_runs: list[list[dict[str, Any]]] = [[] for _ in finalists]
    for (fi, cc, sd), res in zip(jobs, res_list):
        per_runs[fi].append(_compact_selection_run(res, castle=cc, seed=sd))
    summaries = [_summarize_selection_runs(r) for r in per_runs]
    valid_finalists = sum(1 for s in summaries if int(s.get("valid_count", 0)) > 0)
    all_invalid = valid_finalists == 0
    ranked = sorted(range(len(finalists)), key=lambda i: risk_key(summaries[i], risk_cap), reverse=True)
    win_i = ranked[0]
    win_pl, _exr, win_sig, win_meta = finalists[win_i]
    return {
        "elapsed_s": round(time.monotonic() - t0, 3),
        "selection_mode": selection_mode,
        "cells": cells,
        "sims": len(jobs),
        "valid_finalists": valid_finalists,
        "all_invalid": all_invalid,
        "winner_idx": win_i,
        "winner_sig": win_sig,
        "winner_plan": win_pl,
        "winner_meta": win_meta,
        "winner_dev_summary": summaries[win_i],
        "all_dev_summaries": summaries,
        "ranked_indices": ranked,
    }


def search_25s_early_evo(
    pool: Any,
    ex: ThreadPoolExecutor | None,
    case_row: dict[str, Any] | str | Path,
    *,
    cfg: ClosedLoopConfig,
    init_quota: int = 24,
    selection_mode: str = "3s2c",
    route_aware: bool = False,
    max_longwalk_frac: float | None = None,
    budget_s: float = 25.0,
    safe_deliver_s: float = 22.8,
    dev_seeds: Sequence[int] = (871101, 871102, 871103),
    runoff_seeds: Sequence[int] = (871201, 871202, 871203),
    workers: int = 8,
    rng_seed: int = 871001,
    risk_cap: float = DEFAULT_RISK_CAP,
    eval_fn: Callable[..., dict[str, Any]] | None = None,
    candidate_scorer: Callable[[MacroPlan, Any], float] | None = None,
) -> tuple[dict[str, Any], MacroPlan, dict[str, Any], str]:
    """End-to-end 25-second hard-deadline search with early evolution & balanced 3s×2cc selection.

    Wall-clock timer starts strictly before layout load, `analyze_base`, fallback compile,
    screening waves, finalist selection, optional runoff, and final payload serialization.
    Accepts either a layout path, a `case_row` dict containing `"path"`, or a preloaded
    TH19 battle doc. Optional `candidate_scorer(plan, base_an) -> float` preserves identical
    behavior when `None`.
    """
    eval_fn = eval_fn or _default_eval_doc_on_scenario
    t0 = time.monotonic()
    safe_stop = t0 + float(safe_deliver_s)
    screen_deadline = t0 + float(budget_s) - 9.8
    rng = random.Random(rng_seed)

    # 1. Load + analyze inside the 25s timer
    doc = _load_search_doc(case_row)
    load_s = time.monotonic() - t0
    base_an = analyze_base(doc["level"], route_aware=route_aware)
    analyze_s = time.monotonic() - t0 - load_s

    raw_init = generate_initial_macro_plans(
        doc,
        base_analysis=base_an,
        max_candidates=max(init_quota + 16, 44),
        support_policy="gm_v3",
    )
    if candidate_scorer is not None:
        raw_init = sorted(raw_init, key=lambda pl: float(candidate_scorer(pl, base_an)), reverse=True)
    init_queue = order_initial_plans_with_longwalk_cap(
        raw_init, init_quota=init_quota, max_longwalk_frac=max_longwalk_frac
    )

    # Compile immediate safe fallback deliverable before wave 1
    fallback_pl = init_queue[0]
    fallback_cdoc = compile_macro_plan(fallback_pl, doc, base_analysis=base_an)
    fallback_sig = _compiled_action_signature(fallback_cdoc)

    seen_sigs: set[str] = set()
    compiled_cache: dict[str, dict[str, Any]] = {fallback_sig: fallback_cdoc}
    screen_pool: list[tuple[MacroPlan, dict[str, Any], str, dict[str, Any]]] = []
    q_idx = 0
    cursor = 0
    gen_idx = 1
    wave_ewma_s = 2.2

    # Phase 1: Exact 6-castle screening with early crossover/mutation after `init_quota`
    while len(screen_pool) < 48:
        now_t = time.monotonic()
        left_screen = screen_deadline - now_t
        if left_screen < max(1.0, 0.85 * wave_ewma_s) or now_t >= safe_stop - 4.2:
            break
        batch_cap = workers if left_screen >= wave_ewma_s * 1.20 else max(2, workers // 2)
        batch: list[tuple[MacroPlan, dict[str, Any], str, str, list[str], str]] = []

        if len(screen_pool) < init_quota and q_idx < len(init_queue):
            init_need = min(batch_cap, init_quota - len(screen_pool))
            while len(batch) < init_need and q_idx < len(init_queue):
                pl = init_queue[q_idx]
                q_idx += 1
                cdoc = compile_macro_plan(pl, doc, base_analysis=base_an)
                sig = _compiled_action_signature(cdoc)
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                compiled_cache[sig] = cdoc
                cc = CASTLE_NAMES[cursor % len(CASTLE_NAMES)]
                cursor += 1
                batch.append((pl, cdoc, sig, "init", [], cc))

        if len(batch) < batch_cap and screen_pool:
            evo_need = batch_cap - len(batch)
            offspring = generate_diverse_offspring_wave(
                screen_pool,
                base_an,
                doc,
                rng,
                wave_size=evo_need,
                seen_sigs=seen_sigs,
                compiled_cache=compiled_cache,
                gen_idx=gen_idx,
            )
            gen_idx += 1
            for pl, cdoc, sig, op, ptags in offspring:
                cc = CASTLE_NAMES[cursor % len(CASTLE_NAMES)]
                cursor += 1
                batch.append((pl, cdoc, sig, op, ptags, cc))

        if not batch:
            break
        tw = time.monotonic()
        _call = lambda item: eval_fn(pool, item[1], castle=item[5], cfg=cfg, noise_seed=None)
        res_list = list(ex.map(_call, batch)) if ex is not None else [_call(item) for item in batch]
        dt = time.monotonic() - tw
        wave_ewma_s = 0.65 * dt + 0.35 * wave_ewma_s
        for (pl, _cdoc, sig, op, ptags, cc), res in zip(batch, res_list):
            screen_pool.append((
                pl,
                res,
                sig,
                {"op": op, "parents": ptags, "screen_castle": cc, "rank_order": len(screen_pool) + 1},
            ))

    valid_screen = [it for it in screen_pool if _is_valid_result(it[1])]
    valid_screen_count = len(valid_screen)
    select_sims = 0
    valid_select_sims = 0
    evaluated = False
    fallback_reason: str | None = None

    if not screen_pool:
        selection_stage = "precompiled_fallback"
        fallback_reason = "budget_exhausted_before_screen"
        win_pl, win_sig, win_meta = fallback_pl, fallback_sig, {"op": "fallback", "rank_order": 0}
    elif not valid_screen:
        selection_stage = "invalid_screen_fallback"
        fallback_reason = "all_screen_invalid"
        win_pl, win_sig, win_meta = fallback_pl, fallback_sig, {"op": "fallback", "rank_order": 0}
    else:
        evaluated = True
        k_sel = min(3, len(valid_screen))
        finalists = select_stratified_finalists(valid_screen, k_sel)
        per_runs: list[list[dict[str, Any]]] = [[] for _ in finalists]
        selection_stage = "valid_screen_only"
        winner_id = 0

        # Phase 2: 18-sim selection (`3s2c` or `1s6c`) + optional 12-sim Top-2 runoff if safe_stop allows
        est_18_s = 2.4 * wave_ewma_s
        if (safe_stop - time.monotonic()) >= max(2.8, est_18_s * 0.85) and k_sel >= 2:
            cells_1 = build_selection_cells(selection_mode, dev_seeds, castles=CASTLE_NAMES, panel_offset=0)
            jobs_1 = [(fi, cc, sd) for fi in range(k_sel) for cc, sd in cells_1]
            _call1 = lambda j: eval_fn(pool, compiled_cache[finalists[j[0]][2]], castle=j[1], cfg=cfg, noise_seed=j[2])
            res_1 = list(ex.map(_call1, jobs_1)) if ex is not None else [_call1(j) for j in jobs_1]
            select_sims += len(jobs_1)
            for (fi, cc, sd), res in zip(jobs_1, res_1):
                row = _compact_selection_run(res, castle=cc, seed=sd)
                per_runs[fi].append(row)
                if _is_valid_result(row):
                    valid_select_sims += 1
            scores_1 = [_summarize_selection_runs(r) for r in per_runs]
            if all(int(s.get("valid_count", 0)) == 0 for s in scores_1):
                selection_stage = "valid_screen_fallback"
                fallback_reason = "all_selection_invalid"
                winner_id = 0
            else:
                selection_stage = f"dev_{selection_mode}"
                ranked_1 = sorted(range(k_sel), key=lambda i: risk_key(scores_1[i], risk_cap), reverse=True)
                ro_ids = ranked_1[: min(2, k_sel)]
                if (safe_stop - time.monotonic()) >= max(2.4, 1.75 * wave_ewma_s) and len(ro_ids) == 2 and runoff_seeds:
                    cells_2 = build_selection_cells(selection_mode, runoff_seeds, castles=CASTLE_NAMES, panel_offset=1)
                    jobs_2 = [(fi, cc, sd) for fi in ro_ids for cc, sd in cells_2]
                    _call2 = lambda j: eval_fn(pool, compiled_cache[finalists[j[0]][2]], castle=j[1], cfg=cfg, noise_seed=j[2])
                    res_2 = list(ex.map(_call2, jobs_2)) if ex is not None else [_call2(j) for j in jobs_2]
                    select_sims += len(jobs_2)
                    ro_valid = 0
                    ro_rows: list[tuple[int, dict[str, Any]]] = []
                    for (fi, cc, sd), res in zip(jobs_2, res_2):
                        row = _compact_selection_run(res, castle=cc, seed=sd)
                        ro_rows.append((fi, row))
                        if _is_valid_result(row):
                            ro_valid += 1
                    valid_select_sims += ro_valid
                    if ro_valid == 0:
                        selection_stage = f"dev_{selection_mode}_runoff_fallback"
                        fallback_reason = "all_runoff_invalid"
                        winner_id = ranked_1[0]
                    else:
                        for fi, row in ro_rows:
                            per_runs[fi].append(row)
                        selection_stage = f"runoff_{selection_mode}"
                        scores_2 = [_summarize_selection_runs(r) for r in per_runs]
                        winner_id = max(ro_ids, key=lambda i: risk_key(scores_2[i], risk_cap))
                else:
                    winner_id = ranked_1[0]
        win_pl, _exr, win_sig, win_meta = finalists[winner_id]

    win_cdoc = compiled_cache[win_sig]
    payload = json.dumps({"sig": win_sig, "plan": asdict(win_pl), "cmd_count": len(win_cdoc.get("cmd") or [])})
    total_s = time.monotonic() - t0
    op_counts = Counter(it[3]["op"] for it in screen_pool)
    meta = {
        "budget_s": budget_s,
        "elapsed_s": round(total_s, 3),
        "delivered_in_budget": total_s <= budget_s,
        "delivered_before_safe": total_s <= safe_deliver_s,
        "load_s": round(load_s, 3),
        "analyze_s": round(analyze_s, 3),
        "init_quota": init_quota,
        "selection_mode": selection_mode,
        "route_aware": route_aware,
        "max_longwalk_frac": max_longwalk_frac,
        "fallback_compiled": True,
        "evaluated": evaluated,
        "fallback_reason": fallback_reason,
        "screen_count": len(screen_pool),
        "valid_screen_count": valid_screen_count,
        "op_counts": dict(op_counts),
        "select_sims": select_sims,
        "valid_select_sims": valid_select_sims,
        "selection_stage": selection_stage,
        "winner_sig": win_sig,
        "winner_tag": win_pl.tag,
        "winner_op": win_meta.get("op"),
        "winner_rank_order": win_meta.get("rank_order"),
        "winner_plan": asdict(win_pl),
        "payload_bytes": len(payload),
    }
    return meta, win_pl, win_cdoc, win_sig
