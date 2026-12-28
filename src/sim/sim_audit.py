"""P4.5-1 & P4.5-2: Battle clock semantics, end-reason classification, and per-command receipt/effect audit.

Verified native libg.so 19.32.4 engine semantics (see results/p4_5/batch1_audit.json):
  - Battle 180.0s (11,250 tick) countdown starts on ``first_deploy_tick``; the engine sets
    ``contextFinished=True, scoreFinalized=True`` at ``first_deploy_tick + 11250 + 1``
    (or earlier on natural 3-star / total army wipe).
  - ``replay_worker.c`` returns ``commandApplied`` as a tri-state JSON array (``true`` / ``false`` / ``null``)
    whose length equals the dispatched batch size. Multi-command batches return ``null`` per item;
    single-command donated CC spells (``alliance_units``) return ``false`` in ``standalone_replay.c``
    because ``deployment_quantity()`` inspects only owned spells (``avatar+0x48``), so physical
    verification (``spellFrames`` zone spawn / hero resurrection) is tracked alongside the raw receipt.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

BATTLE_DURATION_TICKS = 11250  # Exact 180.0s (11250 * 0.016s)
LIVE_STEP_LEGACY_CAP = 11250   # Legacy clash_sim.py default MAX_TICKS (caused 44-54% truncations before P4.9-1)
LIVE_STEP_MAX_TICKS = 16000    # P4.9-1 raised session cap (covers 30s prep + 180s battle + settle margin)
DEPLOY_CMD_TYPES = frozenset({7962, 7731, 7495})  # Troop/Siege, Hero, Spell


@dataclass
class BattleClockReport:
    mode: str                                  # "replay_repro" | "unified_180s"
    first_cmd_tick: int | None
    first_deploy_tick: int | None
    battle_clock_start_tick: int | None
    battle_deadline_tick: int                  # clock_start + 11250
    requested_end_tick: int
    engine_end_tick: int                       # raw res["endTick"]
    final_tick: int                            # raw res["finalTick"]
    first_100_tick_range: list[int] | None     # [prev_obs_tick, obs_tick] when destruction==100 first seen
    remaining_ticks: int
    remaining_s: float
    remaining_tick_precision: str              # "exact" | "interval" | "none"
    context_finished: bool
    score_finalized: bool
    pending_commands: int
    end_reason: str                            # natural_3star | observed_100_unfinalized | natural_timeout | natural_wipe | truncated_by_live_cap | unfinalized | runtime_error
    is_valid_label: bool                       # Alias for eligible_for_training (strictly False on truncation/error/unfinalized!)
    is_final_score: bool = False               # True iff battle reached confirmed natural completion without runtime error
    eligible_for_training: bool = False        # True iff is_final_score and pending_commands == 0 (zero truncated labels!)
    observed_100: bool = False                 # Separate from confirmed finalization (ctx_fin/score_fin)
    planned_first_deploy_tick: int | None = None
    scheduled_first_deploy_tick: int | None = None
    submitted_first_deploy_tick: int | None = None
    confirmed_first_deploy_tick: int | None = None
    first_observed_deploy_tick: int | None = None
    effective_first_deploy_tick: int | None = None
    clock_start_evidence: str = "unconfirmed"  # receipt_true | state_evidence | submitted_unverified | replay_doc | unconfirmed
    error_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CommandAuditRecord:
    cmd_id: int
    batch_index: int
    index_in_batch: int
    tick: int
    ct: int
    data_id: int | None
    is_donated_cc_spell: bool
    tag: str
    payload: dict[str, Any]
    receipt: str                               # "true" | "false" | "null" | "missing" | "length_mismatch" | "batch_error"
    effect_status: str = "unverified"          # "receipt_true" | "spell_zone_seen" | "hero_revived" | "rejected" | "unverified" | "batch_error"
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_first_cmd_and_deploy_ticks(cmds: Sequence[Mapping[str, Any]]) -> tuple[int | None, int | None]:
    """Return ``(first_cmd_tick, first_deploy_tick)`` from chronological dynamic commands."""
    first_cmd: int | None = None
    first_dep: int | None = None
    for e in cmds:
        ct = int(e.get("ct", 0))
        if ct in (7130, 8040, 7871):
            continue
        base = e.get("c", {}).get("base")
        if not isinstance(base, Mapping) or "t" not in base:
            continue
        t = int(base["t"])
        if first_cmd is None or t < first_cmd:
            first_cmd = t
        if ct in DEPLOY_CMD_TYPES and (first_dep is None or t < first_dep):
            first_dep = t
    return first_cmd, first_dep


def classify_battle_clock(
    res: Mapping[str, Any],
    *,
    mode: str,
    first_cmd_tick: int | None,
    first_deploy_tick: int | None,
    requested_end_tick: int,
    first_100_tick_range: tuple[int, int] | None = None,
    runtime_error: str | None = None,
    planned_first_deploy_tick: int | None = None,
    scheduled_first_deploy_tick: int | None = None,
    submitted_first_deploy_tick: int | None = None,
    confirmed_first_deploy_tick: int | None = None,
    first_observed_deploy_tick: int | None = None,
    effective_first_deploy_tick: int | None = None,
    clock_start_evidence: str | None = None,
) -> BattleClockReport:
    """Compute rigorous BattleClockReport and end_reason from native engine response.

    P4.9.1 strict rules:
      - Separate planned / scheduled / submitted / confirmed / first_observed first-deploy ticks.
      - Battle deadline is ``clock_start + 11250`` (native libg.so settles at deadline + 1).
      - Separate ``observed_100`` from confirmed finalization (``contextFinished`` / ``scoreFinalized``).
      - ``truncated_by_live_cap``, ``observed_100_unfinalized``, ``unfinalized``, and ``runtime_error``
        are NEVER ``eligible_for_training``.
    """
    if confirmed_first_deploy_tick is not None:
        eff_first = confirmed_first_deploy_tick
        ev_src = clock_start_evidence or "receipt_true"
    elif effective_first_deploy_tick is not None:
        eff_first = effective_first_deploy_tick
        ev_src = clock_start_evidence or "state_evidence"
    elif submitted_first_deploy_tick is not None:
        eff_first = submitted_first_deploy_tick
        ev_src = clock_start_evidence or "submitted_unverified"
    else:
        eff_first = first_deploy_tick
        ev_src = clock_start_evidence or ("replay_doc" if first_deploy_tick is not None else "unconfirmed")

    clock_start = eff_first if eff_first is not None else 0
    deadline_tick = clock_start + BATTLE_DURATION_TICKS
    engine_end_tick = int(res.get("endTick", requested_end_tick))
    final_tick = int(res.get("finalTick", engine_end_tick))
    stars = int(res.get("stars", 0))
    destruction = int(res.get("destruction", 0))
    ctx_fin = bool(res.get("contextFinished", False))
    score_fin = bool(res.get("scoreFinalized", False))
    pending = int(res.get("pendingCommands", 0))
    observed_100 = bool(stars == 3 or destruction >= 100)

    # Determine end_reason strictly from native completion flags + clock deadline
    if runtime_error is not None:
        end_reason = "runtime_error"
    elif observed_100:
        if ctx_fin and score_fin and stars == 3 and destruction == 100:
            end_reason = "natural_3star"
        else:
            end_reason = "observed_100_unfinalized"
    elif ctx_fin and score_fin:
        if final_tick >= deadline_tick:
            end_reason = "natural_timeout"
        else:
            end_reason = "natural_wipe"
    elif requested_end_tick < deadline_tick and final_tick >= requested_end_tick:
        end_reason = "truncated_by_live_cap"
    else:
        end_reason = "unfinalized"

    # Compute remaining_ticks on 3-star using actual completion tick (NOT endTick!)
    rem_ticks = 0
    precision = "none"
    rng_list: list[int] | None = list(first_100_tick_range) if first_100_tick_range is not None else None
    if observed_100:
        if first_100_tick_range is not None:
            lo, hi = first_100_tick_range
            comp_tick = hi
            rem_ticks = max(0, deadline_tick - comp_tick)
            precision = "exact" if lo == hi else "interval"
        elif final_tick < requested_end_tick:
            rng_list = [final_tick, final_tick]
            rem_ticks = max(0, deadline_tick - final_tick)
            precision = "exact"
        else:
            rem_ticks = max(0, deadline_tick - final_tick)
            precision = "lower_bound_only"

    # P4.9.1: ONLY confirmed naturally finalized outcomes without runtime errors & zero pending commands
    # qualify as training labels! (On natural_3star, native libg.so ends cleanly when 100% is reached.)
    is_final_score = (runtime_error is None) and (end_reason in ("natural_3star", "natural_timeout", "natural_wipe"))
    uncertain = mode == "unified_180s" and ev_src in {
        "unconfirmed", "submitted_unverified", "earlier_drop_unverified"
    }
    eligible_for_training = bool(is_final_score and pending == 0 and not uncertain)
    is_valid = eligible_for_training

    return BattleClockReport(
        mode=mode,
        first_cmd_tick=first_cmd_tick,
        first_deploy_tick=eff_first,
        battle_clock_start_tick=clock_start if eff_first is not None else None,
        battle_deadline_tick=deadline_tick,
        requested_end_tick=requested_end_tick,
        engine_end_tick=engine_end_tick,
        final_tick=final_tick,
        first_100_tick_range=rng_list,
        remaining_ticks=rem_ticks,
        remaining_s=round(rem_ticks * 0.016, 3),
        remaining_tick_precision=precision,
        context_finished=ctx_fin,
        score_finalized=score_fin,
        pending_commands=pending,
        end_reason=end_reason,
        is_valid_label=is_valid,
        is_final_score=is_final_score,
        eligible_for_training=eligible_for_training,
        observed_100=observed_100,
        planned_first_deploy_tick=planned_first_deploy_tick if planned_first_deploy_tick is not None else first_deploy_tick,
        scheduled_first_deploy_tick=scheduled_first_deploy_tick if scheduled_first_deploy_tick is not None else first_deploy_tick,
        submitted_first_deploy_tick=submitted_first_deploy_tick,
        confirmed_first_deploy_tick=confirmed_first_deploy_tick,
        first_observed_deploy_tick=first_observed_deploy_tick,
        effective_first_deploy_tick=eff_first,
        clock_start_evidence=ev_src,
        error_message=runtime_error,
    )


def parse_command_receipts(
    emit_cmds: Sequence[Mapping[str, Any]],
    raw_applied: Any,
    *,
    batch_index: int,
    start_cmd_id: int,
    tick: int,
    tags: Sequence[str] | None = None,
    donated_flags: Sequence[bool] | None = None,
    spell_zones_seen: set[int] | None = None,
    revived_hero_ids_after: set[int] | None = None,
    revived_hero_ids_before: set[int] | None = None,
    batch_error: str | None = None,
) -> list[CommandAuditRecord]:
    """Strictly parse per-command tri-state receipts (True/False/None/missing/mismatch/error) + physical evidence."""
    n = len(emit_cmds)
    records: list[CommandAuditRecord] = []
    if n == 0:
        return records

    arr_valid = isinstance(raw_applied, list) and len(raw_applied) == n
    for i, cmd in enumerate(emit_cmds):
        ct = int(cmd.get("ct", 0))
        c = cmd.get("c") or {}
        did = int(c["d"]) if "d" in c and c["d"] is not None else None
        is_cc_spell = (
            bool(donated_flags[i])
            if (donated_flags is not None and i < len(donated_flags))
            else (ct == 7495 and "dl" in c)
        )
        tag = tags[i] if (tags is not None and i < len(tags)) else f"planned_ct{ct}"

        if batch_error is not None:
            receipt = "batch_error"
            eff = "batch_error"
            ev: dict[str, Any] = {"error": batch_error}
        elif raw_applied is None:
            receipt = "missing"
            eff = "unverified"
            ev = {}
        elif not arr_valid:
            receipt = "length_mismatch"
            eff = "unverified"
            ev = {"raw_len": len(raw_applied) if isinstance(raw_applied, list) else None, "expected_len": n}
        else:
            val = raw_applied[i]
            if val is True:
                receipt = "true"
                eff = "receipt_true"
                ev = {}
            elif val is False:
                receipt = "false"
                eff = "rejected"
                ev = {}
            elif val is None:
                receipt = "null"
                eff = "unverified"
                ev = {}
            else:
                receipt = "missing"
                eff = "unverified"
                ev = {"raw_value": repr(val)}

        # Cross-check physical evidence for donated CC spells (where standalone_replay.c only checks avatar+0x48!)
        if batch_error is None and ct == 7495 and did is not None:
            if spell_zones_seen is not None and did in spell_zones_seen:
                eff = "spell_zone_seen"
                ev["spell_zone_seen"] = True
                if receipt == "false" and is_cc_spell:
                    ev["receipt_vs_effect_note"] = "cc_spell_zone_confirmed_despite_owned_inv_receipt_false"
            elif did == 26000098 and revived_hero_ids_before is not None and revived_hero_ids_after is not None:
                newly_alive = sorted(revived_hero_ids_after - revived_hero_ids_before)
                if newly_alive:
                    eff = "hero_revived"
                    ev["newly_alive_heroes"] = newly_alive
                    if receipt == "false" and is_cc_spell:
                        ev["receipt_vs_effect_note"] = "cc_revive_hero_confirmed_despite_owned_inv_receipt_false"

        records.append(
            CommandAuditRecord(
                cmd_id=start_cmd_id + i,
                batch_index=batch_index,
                index_in_batch=i,
                tick=tick,
                ct=ct,
                data_id=did,
                is_donated_cc_spell=is_cc_spell,
                tag=tag,
                payload=dict(cmd),
                receipt=receipt,
                effect_status=eff,
                evidence=ev,
            )
        )
    return records


def summarize_command_audit(records: Sequence[CommandAuditRecord]) -> dict[str, Any]:
    """Summarize per-command receipts and physical effect statuses across a battle."""
    receipt_counts: dict[str, int] = {}
    effect_counts: dict[str, int] = {}
    cc_spell_records: list[dict[str, Any]] = []
    anomalies: list[dict[str, Any]] = []
    for r in records:
        receipt_counts[r.receipt] = receipt_counts.get(r.receipt, 0) + 1
        effect_counts[r.effect_status] = effect_counts.get(r.effect_status, 0) + 1
        if r.is_donated_cc_spell or (r.ct == 7495 and r.data_id in (26000005, 26000098, 26000109, 26000120)):
            cc_spell_records.append(r.to_dict())
        if r.effect_status in ("rejected", "batch_error") or r.receipt in ("length_mismatch", "missing", "batch_error"):
            anomalies.append({
                "cmd_id": r.cmd_id,
                "tick": r.tick,
                "ct": r.ct,
                "data_id": r.data_id,
                "tag": r.tag,
                "receipt": r.receipt,
                "effect_status": r.effect_status,
                "evidence": r.evidence,
            })
    return {
        "total_dispatched": len(records),
        "receipt_counts": receipt_counts,
        "effect_counts": effect_counts,
        "cc_spells": cc_spell_records,
        "anomaly_count": len(anomalies),
        "anomalies": anomalies[:20],
    }


def classify_failure_mode(
    *,
    stars: int,
    destruction: int,
    end_reason: str,
    th_destroyed: bool,
    alive_allies_at_end: int | None = None,
) -> str:
    """P4.9-1 7-category failure taxonomy separating TH miss, wipe, natural time-fail, truncation, and errors."""
    if end_reason in ("runtime_error", "unfinalized", "observed_100_unfinalized"):
        return "cmd_error"
    if end_reason == "truncated_by_live_cap":
        return "truncated_by_live_cap"
    if stars == 3 or destruction >= 100:
        return "success_3star"
    if not th_destroyed:
        return "core_no_th" if destruction >= 60 else "no_core"
    # TH was destroyed (stars == 2) but failed to reach 100%
    if end_reason == "natural_timeout" and (alive_allies_at_end is None or alive_allies_at_end > 0):
        return "time_fail"
    if end_reason == "natural_wipe" or (alive_allies_at_end is not None and alive_allies_at_end == 0):
        return "post_th_wipe"
    return "unknown"
