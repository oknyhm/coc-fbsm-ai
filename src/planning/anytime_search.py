"""P4.10.1 offline continuous search. Selection never consumes verification outcomes."""
from __future__ import annotations

import copy
from collections import Counter
from dataclasses import dataclass, replace
from random import Random
from time import monotonic

from src.planning.macro_search import (
    MacroPlan, analyze_base, compile_macro_plan, compute_plan_provenance,
    generate_initial_macro_plans, mutate_macro_plan, _canonical_sha, _rank_key_stage1,
    _rank_key_stage2, ALL_EDGES,
)
from src.sim.closed_loop_sim import ClosedLoopConfig, run_closed_loop_sim
from src.sim.robustness_eval import NOISE_PROFILES, compute_robustness_score

CFG = ClosedLoopConfig(enable_revive=True, enable_support_spells=True, eval_mode="unified_180s")
R2 = (101, 102, 103, 104)
VERIFY = tuple(range(570301, 570317))
PROFILE = NOISE_PROFILES["empirical"]


def compact(out, seed):
    clock = out.get("battle_clock") or {}
    item = {k: out.get(k) for k in ("stars", "destruction", "end_reason", "failure_mode",
            "remaining_ticks", "th_destroyed", "is_final_score", "eligible_for_training",
            "is_valid_label", "pending_commands", "step_calls")}
    item.update(seed=seed, final_tick=clock.get("final_tick"),
                clock_evidence=clock.get("clock_start_evidence"),
                first_deploy=clock.get("confirmed_first_deploy_tick"),
                deadline=clock.get("battle_deadline_tick"),
                expired=out.get("command_audit", {}).get("skipped_after_deadline", 0))
    return item


def scored(runs, source):
    summary = compute_robustness_score(runs)
    summary.update(source=source, seeds=[r["seed"] for r in runs], run_details=runs)
    return summary


def rank(trial):
    return _rank_key_stage2(trial.score, trial.score["run_details"])


@dataclass
class Trial:
    plan: MacroPlan
    identity: dict
    exact: dict
    score: dict | None = None

    def export(self):
        return dict(plan=self.plan.to_dict(), provenance=self.identity, exact=self.exact,
                    selection=self.score)


def run_search(pool, executor, doc, budgets, save, *, seed=4102, beat=lambda _: None,
               clock=monotonic, simulate=run_closed_loop_sim, support_policy="legacy"):
    """Only publish complete waves. Snapshot before committing any late results.

    Screening uses exact rollouts. Shortlisting uses four common seeds. After
    the initial shortlist, each challenger faces the incumbent on the same
    additional seeds, including a fresh block for each duel.
    """
    start = clock()
    budgets = tuple(budgets)
    if not budgets or budgets[0] <= 0 or sorted(set(budgets)) != list(budgets):
        raise ValueError("Expected increasing positive budgets")
    index = 0
    rng = Random(seed)
    stats = Counter()
    targets, edges = Counter(), Counter()
    seen = set()
    history = []
    hall = []
    challengers = []
    rejected = []
    winner = None
    worst = None
    last_change = None
    initial = {}
    exhausted = None
    progress = 0
    first_exact_three = first_r2_three = None

    def elapsed():
        return clock() - start

    def checkpoint():
        nonlocal index, progress
        now = elapsed()
        while index < len(budgets) and (exhausted or now >= budgets[index]):
            limit = budgets[index]
            chosen = winner or (hall[0] if hall else None)
            status = "paired" if winner else ("exact_only" if chosen else "no_result")
            sample = []
            groups = set()
            for tr in challengers:
                group = (tr.plan.fb_target_xy, tr.plan.push_edge)
                if group not in groups and tr is not chosen:
                    groups.add(group)
                    sample.append(tr.export())
                    if len(sample) == 3:
                        break
            record = dict(budget_s=limit, observed_s=now, last_completed_s=progress,
                          last_winner_change_s=last_change, stop_reason=exhausted or "budget",
                          selection_status=status, planning_seed=seed, counters=dict(stats),
                          per_target=dict(targets), push_edges=dict(edges), initial=initial,
                          winner=chosen.export() if chosen else None, alternatives=sample,
                          rejected=[t.export() for t in rejected[:2]],
                          worst_screen=worst.export() if worst else None,
                          first_exact_three_s=first_exact_three, first_r2_three_s=first_r2_three,
                          history=list(history))
            save(limit, copy.deepcopy(record))
            index += 1
            now = elapsed()
        return index < len(budgets)

    def wave(kind, trials, compiled, seeds):
        nonlocal progress
        if not checkpoint():
            return None
        jobs = [(d, sd) for d in compiled for sd in seeds]

        def play(job):
            d, sd = job
            out = simulate(pool, d, cfg=CFG, noise_profile=PROFILE if sd else None, noise_seed=sd)
            return compact(out, sd)

        results = list(executor.map(play, jobs))
        if all(r["end_reason"] == "runtime_error" for r in results):
            raise RuntimeError("All simulations failed in a wave")
        entries = []
        for i, tr in enumerate(trials):
            runs = results[i * len(seeds):(i + 1) * len(seeds)]
            if kind == "screen":
                entries.append(replace(tr, exact=runs[0]))
            else:
                sc = scored(runs, kind)
                entries.append(replace(tr, score=sc))
        if not checkpoint():
            return None
        completed = elapsed()
        if completed >= budgets[index] and not checkpoint():
            return None
        progress = completed
        stats["sims"] += len(results)
        stats[kind] += len(entries)
        stats["invalid_sims"] += sum(not r["is_final_score"] for r in results)
        stats["uncertain_or_pending"] += sum(r["is_final_score"] and not r["eligible_for_training"] for r in results)
        return entries

    def compile_trial(tr):
        compiled = compile_macro_plan(tr.plan, doc, base_analysis=base)
        if _canonical_sha(compiled["cmd"]) != tr.identity["compiled_cmd_sha"]:
            raise ValueError("Candidate command stream changed")
        return compiled

    base = analyze_base(doc["level"])
    roots, initial = generate_initial_macro_plans(doc, base_analysis=base, max_candidates=80,
                                                  return_diagnostics=True, support_policy=support_policy)
    if not roots:
        exhausted = "no_feasible_plans"
        checkpoint()
        return
    generation = 0
    stagnant = 0
    while checkpoint():
        beat({"elapsed_s": elapsed(), "round": generation, "counters": dict(stats)})
        # Mix fresh roots and local improvements. Preserve aimed hero coordinates.
        batch = []
        if not generation:
            batch = roots[:40]
        else:
            parents = [t.plan for t in challengers[:6]] + [t.plan for t in hall[:4]]
            if winner:
                parents += [winner.plan] * 4
            for j in range(24):
                serial = (generation - 1) * 6 + j // 4
                if j % 4 == 0 and serial + 40 < len(roots):
                    batch.append(roots[40 + serial])
                    continue
                p = roots[serial % len(roots)] if not parents or j % 4 == 0 else rng.choice(parents)
                child = mutate_macro_plan(p, base, rng, generation)
                if j % 6 == 1:
                    edge = ALL_EDGES[(generation + j // 6) % 4]
                    pos = base.th_xy[0 if edge in ("N", "S") else 1]
                    child = replace(child, push_edge=edge, push_center_pos=round(
                        min(44., max(6., pos + rng.choice([-5., 0., 5.]))), 1))
                batch.append(replace(child, tag=f"g{generation}_{j}"))
        screened = []
        generation += 1
        for offset in range(0, len(batch), 8):
            trials, commands = [], []
            for plan in batch[offset:offset + 8]:
                if not checkpoint():
                    return
                d = compile_macro_plan(plan, doc, base_analysis=base)
                sig = _canonical_sha(d["cmd"])
                stats["generated"] += 1
                if sig in seen:
                    stats["duplicates"] += 1
                    continue
                seen.add(sig)
                commands.append(d)
                trials.append(Trial(plan, compute_plan_provenance(doc, plan, d, CFG), {}))
            if not trials:
                continue
            entries = wave("screen", trials, commands, (0,))
            if entries is None:
                return
            for tr in entries:
                targets[str(tr.plan.fb_target_xy)] += 1
                edges[tr.plan.push_edge] += 1
                if not tr.exact["is_valid_label"]:
                    stats["invalid_screen"] += 1
                    continue
                if tr.exact["stars"] == 3 and first_exact_three is None:
                    first_exact_three = progress
                if not worst or _rank_key_stage1(tr.exact) < _rank_key_stage1(worst.exact):
                    worst = tr
                screened.append(tr)
                hall.append(tr)
            hall = sorted(hall, key=lambda t: _rank_key_stage1(t.exact), reverse=True)[:12]
        if not screened:
            stagnant += 1
            if stagnant >= 4:
                exhausted = "no_new_valid_candidates"
                checkpoint()
                return
            continue
        stagnant = 0
        screened.sort(key=lambda t: _rank_key_stage1(t.exact), reverse=True)
        take = 8 if generation == 1 else 4
        shortlist = screened[:take]
        rejected = screened[take:take + 1] + screened[-1:] if len(screened) > take else []
        round_best = None
        for i in range(0, len(shortlist), 2):
            pair = shortlist[i:i + 2]
            entries = wave("r2", pair, [compile_trial(t) for t in pair], R2)
            if entries is None:
                return
            for tr in entries:
                if tr.score["status"] != "evaluated":
                    stats["invalid_r2"] += 1
                    continue
                if tr.score["three_stars"] and first_r2_three is None:
                    first_r2_three = progress
                challengers.append(tr)
                if not round_best or rank(tr) > rank(round_best):
                    round_best = tr
                if not winner or (winner.score["source"] == "r2" and rank(tr) > rank(winner)):
                    winner, last_change = tr, progress
            challengers = sorted(challengers, key=rank, reverse=True)[:24]
        # Refresh finalists with independent, paired noise. Do not compare scores
        # measured on different seeds. Preserve the incumbent on a tie or failure.
        opponent = round_best
        if winner and round_best and winner.identity == round_best.identity:
            opponent = next((t for t in challengers if t.identity != winner.identity), None)
        duel_stats = None
        if winner and opponent:
            duel = [winner, opponent]
            fresh = tuple(range(1000000 + generation * 8, 1000008 + generation * 8))
            entries = wave("duel", duel, [compile_trial(t) for t in duel], (201, 202, 203, 204) + fresh)
            if entries is None:
                return
            duel_stats = [dict(plan_sha=t.identity["plan_sha"], valid=t.score["valid_runs"],
                               triples=t.score["three_stars"], score=t.score["score_S"],
                               fresh_start=fresh[0]) for t in entries]
            if all(t.score["status"] == "evaluated" for t in entries):
                best = max(entries, key=rank)
                if best.identity != winner.identity:
                    last_change = progress
                winner = best
            else:
                stats["invalid_duels"] += 1
        stats["rounds"] += 1
        history.append(dict(elapsed_s=round(progress, 4), screened=stats["screen"],
                            r2=stats["r2"], sims=stats["sims"],
                            winner=winner.identity["plan_sha"] if winner else None,
                            challenger=opponent.identity["plan_sha"] if opponent else None,
                            duel=duel_stats))
        if len(history) > 1000:
            history[:] = history[::2]


def verify_winner(pool, executor, doc, snapshot, *, seeds=VERIFY):
    """Recompile a deserialized snapshot, bind all four identities, then score it."""
    win = snapshot["winner"]
    if not win:
        return {"status": "not_evaluated", "reason": "no_result"}
    if len(set(seeds)) != len(seeds) or any(sd < 2000 or sd >= 1000000 for sd in seeds):
        raise ValueError("Verification must use unique, reserved noise seeds")
    plan = MacroPlan(**{k: tuple(v) if isinstance(v, list) else v for k, v in win["plan"].items()})
    compiled = compile_macro_plan(plan, doc)
    provenance = compute_plan_provenance(doc, plan, compiled, CFG)
    if provenance != win["provenance"]:
        raise ValueError("Snapshot provenance mismatch")

    def play(sd):
        res = run_closed_loop_sim(pool, compiled, cfg=CFG, noise_profile=PROFILE if sd else None,
                                  noise_seed=sd)
        return compact(res, sd)

    results = list(executor.map(play, (*seeds, 0)))
    summary = scored(results[:-1], "heldout_verify")
    exact = results[-1]
    same = all(exact[k] == win["exact"][k] for k in (
        "stars", "destruction", "end_reason", "first_deploy", "deadline", "final_tick", "is_final_score"))
    summary.update(provenance=provenance, exact=exact, exact_reproduced=same,
                   primary_eligible=same and snapshot["selection_status"] == "paired"
                   and summary["status"] == "evaluated")
    return summary
