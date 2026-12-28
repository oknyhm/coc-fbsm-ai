"""P4.10.6 Night 2 autonomous 9-hour WSL2 search runner (Stages A + B + C + Morning Report).

Designed for completely unattended 9-hour execution on 8 WSL2 workers (`AlignedReplayPool(8)`):
  - Stage A (16 bases from docs/p4-10-6-night2-proposed.csv: 4 regression + 12 development):
      STRICTLY EQUAL BUDGET A/B (`gm_v3` vs `lane_v2`, alternating `arm_first`):
      84 exact candidates + 6x4 dev (`101..104`) + fixed 2x4 runoff (`105..108`) = 116 selection sims,
      plus 25s wall-clock snapshot and 16-seed fresh holdout (`620801..620816`) for both attack & safe winners.
  - Stage B (184 remaining D4-unique bases):
      `gm_v3` 4-gene evolutionary search (target 176 exact candidates: 48 init + 4x32 crossover/mutation
      with rolling throughput governor so all 184 bases finish comfortably), 6x4 dev + fixed 2x4 runoff,
      and 16-seed fresh holdout verification on both attack & safe winners.
  - Stage C (surplus wall-clock before final 20-min wrap-up):
      Deep 320-candidate search on high-potential near-miss/mixed bases + random mid/low-tier calibration
      evaluations on `dev` seeds to reduce ValueNet selection bias.
  - Atomic per-base saves, full crash-resume, JSONL label tables (`screen_labels.jsonl`, `noisy_labels.jsonl`,
    `holdout_labels.jsonl`), verified viewer replays (including paired 3★ vs 1★ same-plan replays),
    and automated `MORNING_REPORT.md`.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import sys
import time
import traceback
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.planning.macro_plan import MacroPlan, analyze_base, compile_macro_plan
from src.planning.macro_search import (
    _canonical_sha,
    _compiled_action_signature,
    crossover_macro_plans,
    generate_initial_macro_plans,
    mutate_macro_plan,
)
from src.planning.selection import DEFAULT_RISK_CAP, attack_key, risk_key, safe_key, stage2_summary
from src.sim.base_loader import (
    BATCH1_DIR,
    CANONICAL_FIREBALL_TEMPLATE,
    SPLITS_PATH,
    layout_symmetry_family,
    load_th19_layout_as_legend1_doc,
)
from src.sim.closed_loop_sim import ClosedLoopConfig, run_closed_loop_sim
from src.sim.offline_pool import AlignedReplayPool, runtime
from src.sim.replay_evidence import viewer_doc
from src.sim.robustness_eval import NOISE_PROFILES

PROPOSED_CSV = ROOT / "datasets/night2_splits.csv"
DEV_SEEDS = (101, 102, 103, 104)
RUNOFF_SEEDS = (105, 106, 107, 108)
NIGHT2_VERIFY_SEEDS = tuple(range(620801, 620817))  # 16 fresh seeds NEVER used in Night 1 / dev / regression!
SMOKE_VERIFY_SEEDS = (620801, 620802, 620803, 620804)
WRAP_RESERVE_S = 1200  # Reserve final 20 min for summary, exports, and clean shutdown

CFG = ClosedLoopConfig(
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
EMP_PROFILE = NOISE_PROFILES["empirical"]


def stamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    if isinstance(data, str):
        tmp.write_text(data, encoding="utf-8")
    else:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def event(out: Path, kind: str, **kw: Any) -> None:
    append_jsonl(out / "events.jsonl", [{"ts": stamp(), "event": kind, **kw}])


def code_id() -> str:
    files = [
        *sorted((ROOT / "src").rglob("*.py")),
        *sorted((ROOT / "benchmarks").glob("p4_10_6*.py")),
        CANONICAL_FIREBALL_TEMPLATE,
    ]
    h = hashlib.sha256()
    for p in sorted(files, key=lambda x: x.relative_to(ROOT).as_posix()):
        h.update(p.relative_to(ROOT).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def load_case_doc(row: dict[str, Any]) -> dict[str, Any]:
    p = ROOT / row["path"]
    if row.get("source") == "replay":
        doc = read_json(p)
        doc["cmd"] = [e for e in (doc.get("cmd") or []) if int(e.get("ct", 0)) in (7130, 8040)]
    else:
        doc = load_th19_layout_as_legend1_doc(p)
    if doc["battleModifier"] != 92000001 or [(e["id"], e["cnt"]) for e in doc["defender"]["alliance_units"]] != [(4000058, 4)]:
        raise ValueError(f"Unexpected modifier/garrison for {row['case_id']}")
    if len(doc["level"]["heroFlags"]) != 4 or not doc["level"]["traps"]:
        raise ValueError(f"Incomplete base {row['case_id']}")
    return doc


def prepare_plan(out: Path, *, smoke: bool = False, risk_cap: float = DEFAULT_RISK_CAP) -> dict[str, Any]:
    if (out / "plan.json").exists():
        return read_json(out / "plan.json")
    splits = read_json(SPLITS_PATH)
    blocked = {
        layout_symmetry_family(read_json(BATCH1_DIR / f"{k}.json"))
        for k in (splits["val"] + splits["test"])
    }
    with PROPOSED_CSV.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if smoke:
        rows = [rows[0]]  # 1 base end-to-end smoke test (th19-atrasis-87)
    used_fams: set[str] = set()
    cases: list[dict[str, Any]] = []
    for r in rows:
        fam = r["d4_family"]
        if fam in blocked:
            raise ValueError(f"Val/Test leakage detected: {r['case_id']}")
        if fam in used_fams:
            raise ValueError(f"Duplicate D4 family: {r['case_id']}")
        used_fams.add(fam)
        cases.append({
            "order": int(r["proposal_order"]),
            "stage": r["stage"],
            "analysis_group": r["analysis_group"],
            "arm_first": r["arm_first"],
            "case_id": r["case_id"],
            "path": r["path"],
            "d4_family": fam,
            "original_split": r["original_split"],
            "source": r["source"],
            "kind": r["kind"],
            "exact_budget": 24 if smoke else int(r["exact_budget_per_arm"]),
            "noise_candidates": 4 if smoke else int(r["candidate_count_for_noise"]),
        })
    plan = {
        "schema": "p4.10.6-night2-v1",
        "code_sha": code_id(),
        "created": stamp(),
        "smoke": smoke,
        "workers": 4 if smoke else 8,
        "risk_cap": risk_cap,
        "dev_seeds": list(DEV_SEEDS),
        "runoff_seeds": list(RUNOFF_SEEDS),
        "verify_seeds": list(SMOKE_VERIFY_SEEDS if smoke else NIGHT2_VERIFY_SEEDS),
        "cfg": asdict(CFG),
        "noise_profile": asdict(EMP_PROFILE),
        "cases": cases,
    }
    atomic(out / "plan.json", plan)
    return plan


def _exact_rank_key(res: dict[str, Any]) -> tuple[int, int, int, int]:
    return (
        1 if res.get("is_valid_label", True) else 0,
        int(res.get("stars", 0)),
        (100 if res.get("th_destroyed") else 0) + int(res.get("destruction", 0)),
        int(res.get("remaining_ticks", 0)),
    )


def _compact_run(res: dict[str, Any], seed: int) -> dict[str, Any]:
    evs = res.get("closed_loop_events") or []
    ev_counts = Counter(str(e.get("event", "")) for e in evs)
    fb_gates = [e for e in evs if e.get("event") == "fireball_gate"]
    fb_can_fire = bool(fb_gates and fb_gates[-1].get("can_fire", False))
    clock = res.get("battle_clock") or {}
    return {
        "seed": int(seed),
        "stars": int(res.get("stars", 0)),
        "destruction": int(res.get("destruction", 0)),
        "th_destroyed": bool(res.get("th_destroyed", False)),
        "end_reason": str(res.get("end_reason", "")),
        "failure_mode": str(res.get("failure_mode", "")),
        "remaining_ticks": int(res.get("remaining_ticks", 0)),
        "is_valid_label": bool(res.get("is_valid_label", True)),
        "is_final_score": bool(res.get("is_final_score", True)),
        "ff_alive_s": round(float(res.get("ff_alive_s", 0.0) or 0.0), 1),
        "final_tick": int(clock.get("final_tick", 0) or 0),
        "fb_gate_can_fire": fb_can_fire,
        "fb_retargeted": int(ev_counts.get("fireball_live_retarget", 0)),
        "ff_tesla_rescue": int(ev_counts.get("ff_tesla_rescue", 0)),
        "ff_trash_snipe": int(ev_counts.get("ff_trash_snipe", 0)),
        "rescheduled_oven": int(ev_counts.get("rescheduled_recall_furnace", 0)),
        "hh_fast_death": int(ev_counts.get("gw_protect_hh_fast_death_unlock", 0)),
        "late_barcher_bind": int(ev_counts.get("late_barcher_hero_bind", 0)),
    }


def _equal_budget_select(
    pool: AlignedReplayPool,
    ex: ThreadPoolExecutor,
    doc: dict[str, Any],
    base_an: Any,
    ranked_valid: list[tuple[MacroPlan, dict[str, Any], str, dict[str, Any]]],
    *,
    k_noise: int,
    dev_seeds: tuple[int, ...],
    runoff_seeds: tuple[int, ...],
    risk_cap: float,
) -> dict[str, Any]:
    """Strictly equal-budget Stage 2 selection:
      - Top `k_noise` valid exact finalists each get `len(dev_seeds)` (4) dev sims.
      - Fixed 2 runoff finalists (best attack + best safe/runner-up) ALWAYS get `len(runoff_seeds)` (4) runoff sims
        so both arms spend identical compute (no conditional budget mismatch!).
      - Ranks strictly on `risk_key(cap=risk_cap)` for `safe_winner` and `attack_key` for `attack_winner`.
    """
    finalists = ranked_valid[:k_noise]
    if not finalists:
        raise ValueError("No valid finalists for Stage 2 selection")
    docs = [compile_macro_plan(p, doc, base_analysis=base_an) for p, _, _, _ in finalists]

    # Step 2a: All k_noise finalists on dev_seeds
    dev_jobs = [(i, sd) for i in range(len(finalists)) for sd in dev_seeds]
    dev_raw = list(ex.map(
        lambda job: run_closed_loop_sim(pool, docs[job[0]], cfg=CFG, noise_profile=EMP_PROFILE, noise_seed=job[1]),
        dev_jobs,
    ))
    per_cand_runs: list[list[dict[str, Any]]] = [[] for _ in finalists]
    for (idx, sd), res in zip(dev_jobs, dev_raw):
        per_cand_runs[idx].append(dict(res, _seed=sd))
    dev_scores = [stage2_summary(r) for r in per_cand_runs]
    valid_ids = [i for i, sc in enumerate(dev_scores) if sc.get("evaluated")]
    if not valid_ids:
        valid_ids = list(range(len(finalists)))

    # Step 2b: Fixed 2-finalist runoff on runoff_seeds (strictly equal budget!)
    atk_init = max(valid_ids, key=lambda i: attack_key(dev_scores[i]))
    safe_init = max(valid_ids, key=lambda i: safe_key(dev_scores[i]))
    rank_init = sorted(valid_ids, key=lambda i: risk_key(dev_scores[i], risk_cap), reverse=True)
    runoff_ids: list[int] = []
    for cid in (rank_init[0], atk_init, safe_init, *rank_init[1:]):
        if cid not in runoff_ids:
            runoff_ids.append(cid)
        if len(runoff_ids) == min(2, len(valid_ids)):
            break

    if runoff_seeds and runoff_ids:
        ro_jobs = [(cid, sd) for cid in runoff_ids for sd in runoff_seeds]
        ro_raw = list(ex.map(
            lambda job: run_closed_loop_sim(pool, docs[job[0]], cfg=CFG, noise_profile=EMP_PROFILE, noise_seed=job[1]),
            ro_jobs,
        ))
        for (cid, sd), res in zip(ro_jobs, ro_raw):
            per_cand_runs[cid].append(dict(res, _seed=sd))

    final_scores = [stage2_summary(r) for r in per_cand_runs]
    # Compare ONLY equally-sampled finalists inside runoff_ids for winner selection (GPT's selection.py rule!)
    eval_ro = [cid for cid in runoff_ids if final_scores[cid].get("evaluated")] or runoff_ids
    winner_id = max(eval_ro, key=lambda i: risk_key(final_scores[i], risk_cap))
    attack_id = max(eval_ro, key=lambda i: attack_key(final_scores[i]))
    safe_id = max(eval_ro, key=lambda i: safe_key(final_scores[i]))

    cand_records = []
    for i, (pl, ex_res, sig, meta) in enumerate(finalists):
        cand_records.append({
            "rank_exact": i,
            "sig": sig,
            "tag": pl.tag,
            "plan": asdict(pl),
            "meta": meta,
            "exact": _compact_run(ex_res, 0),
            "in_runoff": i in runoff_ids,
            "n_dev_runs": len(per_cand_runs[i]),
            "dev_runs": [_compact_run(r, int(r["_seed"])) for r in per_cand_runs[i]],
            "summary": final_scores[i],
            "selection_reason": (
                "selected" if i == winner_id else (
                    "attack_alt" if i == attack_id else (
                        "in_runoff" if i in runoff_ids else "top_k_screen"
                    )
                )
            ),
        })

    return {
        "winner_id": winner_id,
        "attack_id": attack_id,
        "safe_id": safe_id,
        "runoff_ids": runoff_ids,
        "winner_plan": asdict(finalists[winner_id][0]),
        "winner_sig": finalists[winner_id][2],
        "winner_summary": final_scores[winner_id],
        "attack_plan": asdict(finalists[attack_id][0]),
        "attack_sig": finalists[attack_id][2],
        "attack_summary": final_scores[attack_id],
        "safe_plan": asdict(finalists[safe_id][0]),
        "safe_sig": finalists[safe_id][2],
        "safe_summary": final_scores[safe_id],
        "finalists": cand_records,
        "n_noisy_sims": len(dev_jobs) + (len(runoff_ids) * len(runoff_seeds)),
    }


def run_arm_search(
    pool: AlignedReplayPool,
    ex: ThreadPoolExecutor,
    doc: dict[str, Any],
    base_an: Any,
    *,
    policy: str,
    exact_budget: int,
    k_noise: int,
    dev_seeds: tuple[int, ...],
    runoff_seeds: tuple[int, ...],
    verify_seeds: tuple[int, ...],
    risk_cap: float,
    rng: random.Random,
    case_id: str,
    record_25s_snapshot: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run one complete arm (`gm_v3` or `lane_v2`) with deduplication, 25s snapshot, equal-budget Stage 2, and 16-seed holdout."""
    t_start = time.monotonic()
    seen_sigs: set[str] = set()
    pool_all: list[tuple[MacroPlan, dict[str, Any], str, dict[str, Any]]] = []
    dedup_dropped = 0
    crossover_count = 0
    best_25s: tuple[MacroPlan, dict[str, Any], str] | None = None
    n_at_25s = 0

    def _eval_batch(plans_with_meta: list[tuple[MacroPlan, dict[str, Any]]]) -> None:
        nonlocal dedup_dropped, best_25s, n_at_25s
        to_run: list[tuple[MacroPlan, dict[str, Any], str, dict[str, Any]]] = []
        for pl, meta in plans_with_meta:
            if len(pool_all) + len(to_run) >= exact_budget:
                break
            cd = compile_macro_plan(pl, doc, base_analysis=base_an)
            sig = _compiled_action_signature(cd)
            if sig in seen_sigs:
                dedup_dropped += 1
                continue
            seen_sigs.add(sig)
            to_run.append((pl, cd, sig, meta))
        if not to_run:
            return
        results = list(ex.map(lambda item: run_closed_loop_sim(pool, item[1], cfg=CFG), to_run))
        elapsed = time.monotonic() - t_start
        for (pl, _cd, sig, meta), res in zip(to_run, results):
            pool_all.append((pl, res, sig, meta))
            if record_25s_snapshot and elapsed <= 25.0:
                n_at_25s = len(pool_all)
                if best_25s is None or _exact_rank_key(res) > _exact_rank_key(best_25s[1]):
                    best_25s = (pl, res, sig)

    # Wave 1: Initial diverse candidates
    n_init = min(exact_budget, 48 if (policy == "gm_v3" and exact_budget >= 120) else (36 if exact_budget >= 60 else exact_budget))
    init_plans = generate_initial_macro_plans(doc, base_analysis=base_an, max_candidates=n_init, support_policy=policy)
    _eval_batch([(p, {"gen": 1, "op": "init", "parents": []}) for p in init_plans])

    # Subsequent evolutionary waves until exact_budget is filled
    gen_k = 2
    stagnant_waves = 0
    while len(pool_all) < exact_budget and stagnant_waves < 3:
        before_n = len(pool_all)
        ranked_now = sorted(pool_all, key=lambda x: _exact_rank_key(x[1]), reverse=True)
        elites = ranked_now[:min(10, max(4, len(ranked_now)))]
        wave_size = min(32, max(16, exact_budget - len(pool_all) + 12))
        next_batch: list[tuple[MacroPlan, dict[str, Any]]] = []
        for m_i in range(wave_size):
            if policy == "gm_v3" and m_i % 3 == 2 and len(elites) >= 2:
                pa = elites[(m_i // 3) % len(elites)][0]
                pb = elites[((m_i // 3) + 1 + (m_i % max(1, len(elites) - 1))) % len(elites)][0]
                child = crossover_macro_plans(pa, pb, base_an, rng, gen_k * 100 + m_i)
                crossover_count += 1
                next_batch.append((child, {"gen": gen_k, "op": "crossover", "parents": [pa.tag, pb.tag]}))
            else:
                p_par, r_par, _, _ = elites[m_i % len(elites)]
                fm = str(r_par.get("failure_mode", ""))
                child = mutate_macro_plan(p_par, base_an, rng, gen_k * 100 + m_i, failure_mode=fm)
                next_batch.append((child, {"gen": gen_k, "op": "mutate", "parents": [p_par.tag], "parent_fm": fm}))
        _eval_batch(next_batch)
        if len(pool_all) == before_n:
            stagnant_waves += 1
        else:
            stagnant_waves = 0
        gen_k += 1

    search_s = time.monotonic() - t_start
    ranked_all = sorted(pool_all, key=lambda x: _exact_rank_key(x[1]), reverse=True)
    ranked_valid = [item for item in ranked_all if item[1].get("is_valid_label", True)] or ranked_all

    # Stage 2: Strictly equal-budget selection
    t_sel = time.monotonic()
    sel = _equal_budget_select(
        pool, ex, doc, base_an, ranked_valid,
        k_noise=k_noise, dev_seeds=dev_seeds, runoff_seeds=runoff_seeds, risk_cap=risk_cap,
    )
    sel_s = time.monotonic() - t_sel

    # Stage 3: Independent fresh 16-seed verification (reusing runs when safe/attack/25s share sig!)
    t_ver = time.monotonic()
    verify_cache: dict[str, dict[str, Any]] = {}
    replay_candidates: dict[str, Any] = {}

    def _verify_sig(label: str, pl_dict: dict[str, Any], sig: str) -> dict[str, Any]:
        if sig in verify_cache:
            return verify_cache[sig]
        pl = MacroPlan(**pl_dict)
        cd = compile_macro_plan(pl, doc, base_analysis=base_an)
        # Run exact (seed=0) + fresh holdout seeds in one parallel map
        all_sds = (0, *verify_seeds)
        raw_runs = list(ex.map(
            lambda sd: run_closed_loop_sim(
                pool, cd, cfg=CFG,
                noise_profile=None if sd == 0 else EMP_PROFILE,
                noise_seed=sd,
            ),
            all_sds,
        ))
        exact_r = raw_runs[0]
        noisy_rs = raw_runs[1:]
        summ = stage2_summary(noisy_rs)
        runs_compact = [_compact_run(r, sd) for sd, r in zip(verify_seeds, noisy_rs)]
        out_v = {
            "sig": sig,
            "tag": pl.tag,
            "plan": pl_dict,
            "exact": _compact_run(exact_r, 0),
            "summary": summ,
            "runs": runs_compact,
            "n_3star": sum(1 for r in runs_compact if r["stars"] == 3),
            "n_2star": sum(1 for r in runs_compact if r["stars"] == 2),
            "n_1star": sum(1 for r in runs_compact if r["stars"] <= 1),
            "n_th": sum(1 for r in runs_compact if r["th_destroyed"]),
            "n_timeout": sum(1 for r in runs_compact if r["end_reason"] == "natural_timeout"),
            "n_wipe": sum(1 for r in runs_compact if r["end_reason"] == "natural_wipe"),
            "mean_ff_alive_s": round(sum(r["ff_alive_s"] for r in runs_compact) / max(1, len(runs_compact)), 1),
        }
        verify_cache[sig] = out_v
        # Keep raw executed commands for top 3* and paired 3* vs 1* viewer replay exports!
        three_pairs = [(sd, r) for sd, r in zip(verify_seeds, noisy_rs) if int(r.get("stars", 0)) == 3]
        one_pairs = [(sd, r) for sd, r in zip(verify_seeds, noisy_rs) if int(r.get("stars", 0)) <= 1]
        if int(exact_r.get("stars", 0)) == 3 or three_pairs:
            replay_candidates[sig] = {
                "label": label,
                "sig": sig,
                "tag": pl.tag,
                "exact_3star": (0, exact_r) if int(exact_r.get("stars", 0)) == 3 else None,
                "noisy_3star": three_pairs[0] if three_pairs else None,
                "paired_1star": one_pairs[0] if (three_pairs and one_pairs) else None,
            }
        return out_v

    ver_winner = _verify_sig("winner", sel["winner_plan"], sel["winner_sig"])
    ver_attack = _verify_sig("attack", sel["attack_plan"], sel["attack_sig"])
    ver_safe = _verify_sig("safe", sel["safe_plan"], sel["safe_sig"])
    ver_25s = None
    if record_25s_snapshot and best_25s is not None:
        ver_25s = _verify_sig("snap25s", asdict(best_25s[0]), best_25s[2])
    ver_s = time.monotonic() - t_ver

    # Build clean flat label rows for ValueNet / diagnostics
    screen_rows = [
        {
            "case_id": case_id,
            "policy": policy,
            "sig": sig,
            "tag": pl.tag,
            "gen": meta.get("gen"),
            "op": meta.get("op"),
            "plan": asdict(pl),
            "exact": _compact_run(res, 0),
        }
        for pl, res, sig, meta in ranked_all
    ]
    noisy_rows = [
        {
            "case_id": case_id,
            "policy": policy,
            "source": "stage2_dev",
            "sig": rec["sig"],
            "tag": rec["tag"],
            "selection_reason": rec["selection_reason"],
            "plan": rec["plan"],
            "exact": rec["exact"],
            "summary": rec["summary"],
            "runs": rec["dev_runs"],
        }
        for rec in sel["finalists"]
    ]
    for v_lbl, v_obj in (("holdout_winner", ver_winner), ("holdout_attack", ver_attack)):
        noisy_rows.append({
            "case_id": case_id,
            "policy": policy,
            "source": v_lbl,
            "sig": v_obj["sig"],
            "tag": v_obj["tag"],
            "plan": v_obj["plan"],
            "exact": v_obj["exact"],
            "summary": v_obj["summary"],
            "runs": v_obj["runs"],
        })

    arm_summary = {
        "policy": policy,
        "exact_budget_target": exact_budget,
        "exact_evaluated": len(pool_all),
        "exact_3star_candidates": sum(1 for _, r, _, _ in pool_all if int(r.get("stars", 0)) == 3),
        "dedup_dropped": dedup_dropped,
        "crossover_count": crossover_count,
        "gens_completed": gen_k - 1,
        "n_at_25s": n_at_25s,
        "timing_s": {
            "screen": round(search_s, 1),
            "select": round(sel_s, 1),
            "verify": round(ver_s, 1),
            "total": round(search_s + sel_s + ver_s, 1),
        },
        "total_sims": len(pool_all) + sel["n_noisy_sims"] + len(verify_cache) * (1 + len(verify_seeds)),
        "selection": {
            "winner_sig": sel["winner_sig"],
            "attack_sig": sel["attack_sig"],
            "safe_sig": sel["safe_sig"],
            "winner_dev_summary": sel["winner_summary"],
            "attack_dev_summary": sel["attack_summary"],
            "safe_dev_summary": sel["safe_summary"],
        },
        "verify_winner": ver_winner,
        "verify_attack": ver_attack,
        "verify_safe": ver_safe,
        "verify_25s": ver_25s,
    }
    return arm_summary, screen_rows, noisy_rows, replay_candidates


def export_verified_replays(
    out: Path,
    pool: AlignedReplayPool,
    case_id: str,
    policy: str,
    doc: dict[str, Any],
    replay_candidates: dict[str, Any],
    *,
    max_replays: int = 3,
) -> list[dict[str, Any]]:
    """Export viewer-ready verified replays for 3★ runs and paired 3★-vs-1★ same-plan comparisons."""
    rep_dir = out / "replays" / case_id
    exported: list[dict[str, Any]] = []
    for sig, item in list(replay_candidates.items())[:2]:
        slots = []
        if item.get("noisy_3star") is not None:
            slots.append(("noisy3star", item["noisy_3star"]))
        elif item.get("exact_3star") is not None:
            slots.append(("exact3star", item["exact_3star"]))
        if item.get("paired_1star") is not None:
            slots.append(("paired1star", item["paired_1star"]))
        for kind, (sd, raw_r) in slots:
            if len(exported) >= max_replays:
                break
            cmds = raw_r.get("executed_commands") or []
            if not cmds:
                continue
            try:
                vdoc = viewer_doc(doc, raw_r)
                chk = pool.run(vdoc)
                stars = int(chk.get("stars", 0))
                dest = int(chk.get("destruction", 0))
                fn = f"{case_id}_{policy}_{sig[:8]}_{kind}_s{sd}_{stars}star_{dest}pct.json"
                p = rep_dir / fn
                atomic(p, vdoc)
                exported.append({
                    "file": p.relative_to(out).as_posix(),
                    "kind": kind,
                    "sig": sig,
                    "seed": sd,
                    "verified_stars": stars,
                    "verified_dest": dest,
                    "orig_stars": int(raw_r.get("stars", 0)),
                    "orig_dest": int(raw_r.get("destruction", 0)),
                })
            except Exception as exc:
                event(out, "replay_export_error", case_id=case_id, policy=policy, kind=kind, seed=sd, error=str(exc))
    return exported


def build_morning_report(out: Path, plan: dict[str, Any], status: str) -> dict[str, Any]:
    """Aggregate all completed Stage A, B, C cases into summary.json, scores.csv, and MORNING_REPORT.md."""
    cases_dir = out / "cases"
    done_cases: list[dict[str, Any]] = []
    for c in plan["cases"]:
        p = cases_dir / c["case_id"] / "done.json"
        if p.exists():
            done_cases.append(read_json(p))

    # Write flat scores.csv
    csv_rows: list[dict[str, Any]] = []
    for dc in done_cases:
        meta = dc["case"]
        for arm_name, arm in dc["arms"].items():
            for slot_name, vkey in (("winner", "verify_winner"), ("attack", "verify_attack"), ("safe", "verify_safe"), ("snap25s", "verify_25s")):
                vo = arm.get(vkey)
                if not vo:
                    continue
                s = vo["summary"]
                csv_rows.append({
                    "order": meta["order"],
                    "stage": meta["stage"],
                    "analysis_group": meta["analysis_group"],
                    "case_id": meta["case_id"],
                    "original_split": meta["original_split"],
                    "source": meta["source"],
                    "kind": meta["kind"],
                    "policy": arm_name,
                    "slot": slot_name,
                    "exact_evaluated": arm["exact_evaluated"],
                    "exact_3star_cands": arm["exact_3star_candidates"],
                    "exact_stars": vo["exact"]["stars"],
                    "exact_dest": vo["exact"]["destruction"],
                    "holdout_n": len(vo["runs"]),
                    "holdout_3star": vo["n_3star"],
                    "holdout_2star": vo["n_2star"],
                    "holdout_1star": vo["n_1star"],
                    "holdout_th": vo["n_th"],
                    "p3": round(float(s.get("p3", 0.0)), 4),
                    "p_le1": round(float(s.get("p_le1", 0.0)), 4),
                    "th_rate": round(float(s.get("th_destroyed_rate", 0.0)), 4),
                    "mean_dest": round(float(s.get("mean_dest_pct", 0.0)), 2),
                    "score_S": round(float(s.get("score_S", 0.0)), 4),
                    "mean_ff_alive_s": vo["mean_ff_alive_s"],
                    "n_timeout": vo["n_timeout"],
                    "n_wipe": vo["n_wipe"],
                    "wall_s": arm["timing_s"]["total"],
                })
    if csv_rows:
        csv_path = out / "scores.csv"
        tmp = csv_path.with_suffix(".csv.tmp")
        with tmp.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)
        os.replace(tmp, csv_path)

    def _agg(subset: list[dict[str, Any]], arm_name: str, vkey: str) -> dict[str, Any]:
        items = [dc["arms"][arm_name][vkey] for dc in subset if arm_name in dc["arms"] and dc["arms"][arm_name].get(vkey)]
        if not items:
            return {"bases": 0}
        runs = sum(len(v["runs"]) for v in items)
        s3 = sum(v["n_3star"] for v in items)
        s1 = sum(v["n_1star"] for v in items)
        th = sum(v["n_th"] for v in items)
        to = sum(v["n_timeout"] for v in items)
        wp = sum(v["n_wipe"] for v in items)
        dest_sum = sum(r["destruction"] for v in items for r in v["runs"])
        ff_sum = sum(r["ff_alive_s"] for v in items for r in v["runs"])
        b_any3 = sum(1 for v in items if v["n_3star"] >= 1)
        b_rep3 = sum(1 for v in items if v["n_3star"] >= 2)
        b_ex3 = sum(1 for v in items if v["exact"]["stars"] == 3)
        return {
            "bases": len(items),
            "runs": runs,
            "p3": round(s3 / max(1, runs), 4),
            "p_le1": round(s1 / max(1, runs), 4),
            "th_rate": round(th / max(1, runs), 4),
            "mean_dest": round(dest_sum / max(1, runs), 2),
            "mean_ff_alive_s": round(ff_sum / max(1, runs), 1),
            "bases_exact_3star": b_ex3,
            "bases_any_noisy_3star": b_any3,
            "bases_rep_noisy_3star_ge2": b_rep3,
            "n_3star": s3,
            "n_1star": s1,
            "n_timeout": to,
            "n_wipe": wp,
        }

    reg4 = [dc for dc in done_cases if dc["case"]["analysis_group"] == "regression4"]
    dev12 = [dc for dc in done_cases if dc["case"]["analysis_group"] == "development12"]
    ext_b = [dc for dc in done_cases if dc["case"]["stage"] == "B"]
    all_gm = [dc for dc in done_cases if "gm_v3" in dc["arms"]]
    stage_c_dir = out / "stage_c"
    c_deep = list((stage_c_dir / "deep").glob("*.json")) if (stage_c_dir / "deep").exists() else []
    c_cal = list((stage_c_dir / "calibration").glob("*.json")) if (stage_c_dir / "calibration").exists() else []

    agg = {
        "status": status,
        "updated": stamp(),
        "completed_bases": len(done_cases),
        "total_planned_bases": len(plan["cases"]),
        "stage_a_regression4": {
            "gm_v3_winner": _agg(reg4, "gm_v3", "verify_winner"),
            "gm_v3_attack": _agg(reg4, "gm_v3", "verify_attack"),
            "gm_v3_25s": _agg(reg4, "gm_v3", "verify_25s"),
            "lane_v2_winner": _agg(reg4, "lane_v2", "verify_winner"),
            "lane_v2_attack": _agg(reg4, "lane_v2", "verify_attack"),
        },
        "stage_a_development12": {
            "gm_v3_winner": _agg(dev12, "gm_v3", "verify_winner"),
            "gm_v3_attack": _agg(dev12, "gm_v3", "verify_attack"),
            "gm_v3_25s": _agg(dev12, "gm_v3", "verify_25s"),
            "lane_v2_winner": _agg(dev12, "lane_v2", "verify_winner"),
            "lane_v2_attack": _agg(dev12, "lane_v2", "verify_attack"),
        },
        "stage_b_extension": {
            "gm_v3_winner": _agg(ext_b, "gm_v3", "verify_winner"),
            "gm_v3_attack": _agg(ext_b, "gm_v3", "verify_attack"),
        },
        "all_gm_v3": {
            "winner": _agg(all_gm, "gm_v3", "verify_winner"),
            "attack": _agg(all_gm, "gm_v3", "verify_attack"),
        },
        "stage_c": {"deep_bases": len(c_deep), "calibration_bases": len(c_cal)},
    }
    atomic(out / "summary.json", agg)

    def _fmt_row(name: str, d: dict[str, Any]) -> str:
        if not d.get("bases"):
            return f"| {name} | 0 | - | - | - | - | - | - | - |"
        return (
            f"| {name} | {d['bases']} ({d['runs']}局) | **{d['p3']*100:.1f}%** ({d['n_3star']}) | "
            f"{d['p_le1']*100:.1f}% ({d['n_1star']}) | {d['th_rate']*100:.1f}% | "
            f"{d['mean_dest']:.2f}% | {d['bases_any_noisy_3star']} / {d['bases_rep_noisy_3star_ge2']} | "
            f"{d['mean_ff_alive_s']:.1f}s | {d['n_timeout']}/{d['n_wipe']} |"
        )

    lines = [
        f"# Night 2 (`P4.10.6`) 自动晨报 — {status}",
        "",
        f"- 更新时间：`{agg['updated']}` · 已完成阵型：**`{agg['completed_bases']} / {agg['total_planned_bases']}`**",
        f"- 独立验证种子：`{plan['verify_seeds'][0]}..{plan['verify_seeds'][-1]}`（共 `{len(plan['verify_seeds'])}` 个全新种子，与第一夜及开发选优零重叠）",
        f"- 风险上限：`risk_cap = {plan['risk_cap']}` · Stage C 深搜 `{len(c_deep)}` 阵 · 校准补测 `{len(c_cal)}` 阵",
        "",
        "## 一、核心指标总表（独立未见种子实测）",
        "",
        "| 分组 / 策略 | 阵数 (总对局) | 3★率 (局数) | <=1★率 (局数) | 拿本率 | 均摧毁 | 有3★ / >=2次3★阵数 | 投石车均存活 | 超时/团灭 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        _fmt_row("Stage A 回归4阵 · gm_v3 (风控赢家)", agg["stage_a_regression4"]["gm_v3_winner"]),
        _fmt_row("Stage A 回归4阵 · gm_v3 (冲三星)", agg["stage_a_regression4"]["gm_v3_attack"]),
        _fmt_row("Stage A 回归4阵 · lane_v2 (风控赢家)", agg["stage_a_regression4"]["lane_v2_winner"]),
        _fmt_row("Stage A 扩展12阵 · gm_v3 (风控赢家)", agg["stage_a_development12"]["gm_v3_winner"]),
        _fmt_row("Stage A 扩展12阵 · gm_v3 (冲三星)", agg["stage_a_development12"]["gm_v3_attack"]),
        _fmt_row("Stage A 扩展12阵 · gm_v3 (25s快照)", agg["stage_a_development12"]["gm_v3_25s"]),
        _fmt_row("Stage A 扩展12阵 · lane_v2 (风控赢家)", agg["stage_a_development12"]["lane_v2_winner"]),
        _fmt_row("Stage A 扩展12阵 · lane_v2 (冲三星)", agg["stage_a_development12"]["lane_v2_attack"]),
        _fmt_row("Stage B 剩余阵 · gm_v3 (风控赢家)", agg["stage_b_extension"]["gm_v3_winner"]),
        _fmt_row("Stage B 剩余阵 · gm_v3 (冲三星)", agg["stage_b_extension"]["gm_v3_attack"]),
        _fmt_row("**全部已完成阵 · gm_v3 (风控赢家)**", agg["all_gm_v3"]["winner"]),
        _fmt_row("**全部已完成阵 · gm_v3 (冲三星)**", agg["all_gm_v3"]["attack"]),
        "",
        "## 二、带噪可重复 3★ 阵型清单（Top 25）",
        "",
        "| 阵型 | 分组 | 策略 | 精确成绩 | 16种子 3★ | <=1★ | 均摧毁 | 已导出回放 |",
        "|---|---|---|---|---:|---:|---:|---|",
    ]
    top_3s = []
    for dc in all_gm:
        va = dc["arms"]["gm_v3"]["verify_attack"]
        if va["n_3star"] >= 1 or va["exact"]["stars"] == 3:
            top_3s.append((va["n_3star"], va["summary"]["mean_dest_pct"], dc))
    top_3s.sort(key=lambda x: (-x[0], -x[1]))
    for _, _, dc in top_3s[:25]:
        va = dc["arms"]["gm_v3"]["verify_attack"]
        reps = [r["file"] for r in dc.get("replays", [])]
        lines.append(
            f"| `{dc['case']['case_id']}` | {dc['case']['analysis_group']} | `gm_v3` | "
            f"{va['exact']['stars']}★ {va['exact']['destruction']}% | **{va['n_3star']}/{len(va['runs'])}** | "
            f"{va['n_1star']} | {va['summary']['mean_dest_pct']:.1f}% | {', '.join(reps[:2]) or '-'} |"
        )
    atomic(out / "MORNING_REPORT.md", "\n".join(lines) + "\n")
    return agg


def work(out: Path) -> None:
    plan = read_json(out / "plan.json")
    if plan["code_sha"] != code_id():
        raise ValueError("Code changed since Night 2 plan freeze! Start a fresh directory.")
    meta = read_json(out / "control.json")
    hard_end = time.monotonic() + min(meta["duration_s"], meta["end_epoch"] - time.time())
    wrap_reserve = 10 if plan["smoke"] else WRAP_RESERVE_S

    def left() -> float:
        return min(hard_end - time.monotonic(), meta["end_epoch"] - time.time())

    def pulse(phase: str, **kw: Any) -> None:
        if (out / "STOP").exists() or left() < 15:
            raise SystemExit(0)
        signal.alarm(600)
        info = {
            "phase": phase,
            "updated": stamp(),
            "remaining_s": round(left(), 1),
            "linux_pid": os.getpid(),
            **kw,
        }
        atomic(out / "heartbeat.json", info)

    workers = int(plan["workers"])
    dev_seeds = tuple(plan["dev_seeds"])
    runoff_seeds = tuple(plan["runoff_seeds"])
    verify_seeds = tuple(plan["verify_seeds"])
    risk_cap = float(plan["risk_cap"])
    cases = plan["cases"]

    pulse("initializing")
    event(out, "worker_ready", pid=os.getpid(), workers=workers)

    sim_total = 0
    wall_total = 0.0
    t_run_start = time.monotonic()

    with runtime(apply_combat_patches=True) as opts, AlignedReplayPool(workers, **opts) as pool, ThreadPoolExecutor(max_workers=workers) as ex:
        # ---- STAGES A & B: Cover all 200 bases ----
        remaining = [c for c in cases if not (out / "cases" / c["case_id"] / "done.json").exists()]
        for idx_rem, case in enumerate(remaining):
            if (out / "STOP").exists() or left() <= wrap_reserve:
                break
            cid = case["case_id"]
            c_dir = out / "cases" / cid
            if len(list(c_dir.glob("error-*.json"))) >= 2:
                continue

            # Rolling throughput governor for Stage B so all 184 bases get covered before wrap-up!
            eff_exact_budget = int(case["exact_budget"])
            if case["stage"] == "B" and not plan["smoke"]:
                rem_b = len(remaining) - idx_rem
                avail_per_base = max(20.0, (left() - wrap_reserve) / max(1, rem_b))
                sps = (sim_total / max(1.0, wall_total)) if sim_total >= 200 else 5.2
                # Estimate non-screen sims (~32 selection + ~34 verification = ~66 sims)
                max_screen_sims = int(avail_per_base * sps) - 70
                if max_screen_sims < 72:
                    eff_exact_budget = 48
                elif max_screen_sims < 110:
                    eff_exact_budget = 84
                elif max_screen_sims < 155:
                    eff_exact_budget = 128
                else:
                    eff_exact_budget = int(case["exact_budget"])

            pulse("running_case", case_id=cid, stage=case["stage"], exact_budget=eff_exact_budget,
                  done=len(cases) - len(remaining) + idx_rem, total=len(cases))
            t_c0 = time.monotonic()
            try:
                doc = load_case_doc(case)
                base_an = analyze_base(doc["level"])
                arms_order = (
                    ([case["arm_first"], "lane_v2" if case["arm_first"] == "gm_v3" else "gm_v3"])
                    if case["stage"] == "A"
                    else ["gm_v3"]
                )
                arms_out: dict[str, Any] = {}
                replays_out: list[dict[str, Any]] = []
                for arm_i, pol in enumerate(arms_order):
                    # Deterministic per-(case, arm) RNG seed so resume is 100% reproducible!
                    seed_int = int(hashlib.sha256(f"night2:{cid}:{pol}".encode()).hexdigest()[:8], 16)
                    rng = random.Random(seed_int)
                    arm_sum, s_rows, n_rows, rep_cands = run_arm_search(
                        pool, ex, doc, base_an,
                        policy=pol,
                        exact_budget=eff_exact_budget,
                        k_noise=int(case["noise_candidates"]),
                        dev_seeds=dev_seeds,
                        runoff_seeds=runoff_seeds,
                        verify_seeds=verify_seeds,
                        risk_cap=risk_cap,
                        rng=rng,
                        case_id=cid,
                        record_25s_snapshot=(case["stage"] == "A"),
                    )
                    arms_out[pol] = arm_sum
                    sim_total += int(arm_sum["total_sims"])
                    append_jsonl(out / "screen_labels.jsonl", s_rows)
                    append_jsonl(out / "noisy_labels.jsonl", n_rows)
                    if rep_cands and pol == "gm_v3":
                        replays_out.extend(export_verified_replays(out, pool, cid, pol, doc, rep_cands))
                wall_c = time.monotonic() - t_c0
                wall_total += wall_c
                done_obj = {
                    "case": case,
                    "input_sha": _canonical_sha(doc),
                    "effective_exact_budget": eff_exact_budget,
                    "wall_s": round(wall_c, 1),
                    "finished": stamp(),
                    "arms": arms_out,
                    "replays": replays_out,
                }
                atomic(c_dir / "done.json", done_obj)
                event(out, "case_done", case_id=cid, stage=case["stage"], wall_s=round(wall_c, 1),
                      sps=round(sim_total / max(1.0, wall_total), 2))
                build_morning_report(out, plan, "运行中")
            except SystemExit:
                raise
            except Exception:
                err = traceback.format_exc()
                atomic(c_dir / f"error-{time.time_ns()}.json", {"at": stamp(), "error": err})
                event(out, "case_error", case_id=cid, error=err[-500:])

        # ---- STAGE C: Surplus-time deep search on hard/mixed bases + mid/low calibration ----
        if not plan["smoke"] and not (out / "STOP").exists() and left() > wrap_reserve + 300:
            done_all = [
                read_json(out / "cases" / c["case_id"] / "done.json")
                for c in cases
                if (out / "cases" / c["case_id"] / "done.json").exists()
            ]
            # Rank high-potential Stage C deep-search targets: mixed 3*/1*, or 0-3* with mean_dest >= 85%
            deep_targets = []
            for dc in done_all:
                if "gm_v3" not in dc["arms"]:
                    continue
                va = dc["arms"]["gm_v3"]["verify_attack"]
                cid = dc["case"]["case_id"]
                if (out / "stage_c" / "deep" / f"{cid}.json").exists():
                    continue
                if (va["n_3star"] > 0 and va["n_1star"] > 0) or (va["n_3star"] == 0 and va["summary"]["mean_dest_pct"] >= 84.0):
                    prio = (1 if (va["n_3star"] > 0 and va["n_1star"] > 0) else 0, va["summary"]["mean_dest_pct"])
                    deep_targets.append((prio, dc["case"]))
            deep_targets.sort(key=lambda x: x[0], reverse=True)

            for _, case in deep_targets:
                if (out / "STOP").exists() or left() <= wrap_reserve + 240:
                    break
                cid = case["case_id"]
                pulse("stage_c_deep", case_id=cid)
                try:
                    doc = load_case_doc(case)
                    base_an = analyze_base(doc["level"])
                    rng = random.Random(int(hashlib.sha256(f"night2_c:{cid}".encode()).hexdigest()[:8], 16))
                    arm_sum, s_rows, n_rows, rep_cands = run_arm_search(
                        pool, ex, doc, base_an,
                        policy="gm_v3",
                        exact_budget=320,
                        k_noise=8,
                        dev_seeds=dev_seeds,
                        runoff_seeds=runoff_seeds,
                        verify_seeds=verify_seeds,
                        risk_cap=risk_cap,
                        rng=rng,
                        case_id=f"{cid}__deep",
                        record_25s_snapshot=False,
                    )
                    reps = export_verified_replays(out, pool, f"{cid}_deep", "gm_v3", doc, rep_cands) if rep_cands else []
                    append_jsonl(out / "screen_labels.jsonl", s_rows)
                    append_jsonl(out / "noisy_labels.jsonl", n_rows)
                    atomic(out / "stage_c" / "deep" / f"{cid}.json", {"case": case, "gm_v3_deep": arm_sum, "replays": reps, "finished": stamp()})
                    event(out, "stage_c_deep_done", case_id=cid, p3=arm_sum["verify_attack"]["summary"]["p3"])
                    build_morning_report(out, plan, "Stage C 深搜中")
                except SystemExit:
                    raise
                except Exception:
                    event(out, "stage_c_error", case_id=cid, error=traceback.format_exc()[-400:])

        build_morning_report(out, plan, "已完成")
        event(out, "worker_finished", elapsed_s=round(time.monotonic() - t_run_start, 1), total_sims=sim_total)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python3 -m benchmarks.p4_10_6_night2 <out_rel_dir>")
    work(ROOT / sys.argv[1])
