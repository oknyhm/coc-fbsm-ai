"""Unit tests for P4.5-1 (BattleClockReport & end_reason) and P4.5-2 (per-command receipt/effect audit)."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.sim.robustness_eval import compute_robustness_score
from src.sim.sim_audit import (
    classify_battle_clock,
    extract_first_cmd_and_deploy_ticks,
    parse_command_receipts,
    summarize_command_audit,
)


class TestP45Audit(unittest.TestCase):
    def test_battle_clock_early_3star_and_remaining_time(self) -> None:
        # Early 3-star at tick 10476 with first_deploy_tick=456 -> deadline = 11706 -> remaining = 1230 ticks (19.68s)
        res = {
            "stars": 3,
            "destruction": 100,
            "endTick": 11250,
            "finalTick": 10476,
            "contextFinished": True,
            "scoreFinalized": True,
            "pendingCommands": 0,
        }
        clk = classify_battle_clock(
            res,
            mode="replay_repro",
            first_cmd_tick=456,
            first_deploy_tick=456,
            requested_end_tick=11250,
            first_100_tick_range=(10476, 10476),
        )
        self.assertEqual(clk.end_reason, "natural_3star")
        self.assertTrue(clk.is_valid_label)
        self.assertEqual(clk.battle_deadline_tick, 456 + 11250)
        self.assertEqual(clk.remaining_ticks, 1230)
        self.assertAlmostEqual(clk.remaining_s, 19.68, places=2)
        self.assertEqual(clk.remaining_tick_precision, "exact")

    def test_battle_clock_timeout_truncation_unfinalized_and_error(self) -> None:
        # 1. Natural timeout at first_deploy + 11250 + 1
        clk_to = classify_battle_clock(
            {"stars": 2, "destruction": 96, "endTick": 11676, "finalTick": 11676, "contextFinished": True, "scoreFinalized": True},
            mode="replay_repro", first_cmd_tick=425, first_deploy_tick=425, requested_end_tick=11676,
        )
        self.assertEqual(clk_to.end_reason, "natural_timeout")
        self.assertTrue(clk_to.is_valid_label)

        # 2. Truncated by live_step 11250 cap when first_deploy=425 (deadline=11675):
        # P4.9-1 STRICT RULE: truncated runs are NEVER final scores and NEVER eligible for training!
        clk_tr = classify_battle_clock(
            {"stars": 2, "destruction": 93, "endTick": 11250, "finalTick": 11250, "contextFinished": False, "scoreFinalized": False},
            mode="replay_repro", first_cmd_tick=425, first_deploy_tick=425, requested_end_tick=11250,
        )
        self.assertEqual(clk_tr.end_reason, "truncated_by_live_cap")
        self.assertFalse(clk_tr.is_final_score)
        self.assertFalse(clk_tr.eligible_for_training)
        self.assertFalse(clk_tr.is_valid_label)

        # 2b. Late first drop + noise shift + buzzer-beater (deadline + 1) + natural wipe!
        clk_late = classify_battle_clock(
            {"stars": 2, "destruction": 96, "endTick": 12450, "finalTick": 12376, "contextFinished": True, "scoreFinalized": True, "pendingCommands": 0},
            mode="unified_180s",
            first_cmd_tick=1125,
            first_deploy_tick=1125,
            requested_end_tick=12450,
            planned_first_deploy_tick=1120,
            scheduled_first_deploy_tick=1123,
            effective_first_deploy_tick=1125,
        )
        self.assertEqual(clk_late.end_reason, "natural_timeout")
        self.assertEqual(clk_late.battle_deadline_tick, 1125 + 11250)
        self.assertEqual(clk_late.planned_first_deploy_tick, 1120)
        self.assertEqual(clk_late.scheduled_first_deploy_tick, 1123)
        self.assertEqual(clk_late.effective_first_deploy_tick, 1125)
        self.assertTrue(clk_late.is_final_score)
        self.assertTrue(clk_late.eligible_for_training)

        clk_wipe = classify_battle_clock(
            {"stars": 2, "destruction": 78, "endTick": 11400, "finalTick": 7800, "contextFinished": True, "scoreFinalized": True, "pendingCommands": 0},
            mode="unified_180s", first_cmd_tick=62, first_deploy_tick=62, requested_end_tick=11400,
        )
        self.assertEqual(clk_wipe.end_reason, "natural_wipe")
        self.assertTrue(clk_wipe.is_final_score)
        self.assertTrue(clk_wipe.eligible_for_training)

        # 3. Unfinalized (stopped early without contextFinished/scoreFinalized)
        clk_un = classify_battle_clock(
            {"stars": 2, "destruction": 89, "endTick": 11675, "finalTick": 10893, "contextFinished": False, "scoreFinalized": False},
            mode="replay_repro", first_cmd_tick=425, first_deploy_tick=425, requested_end_tick=11675,
        )
        self.assertEqual(clk_un.end_reason, "unfinalized")
        self.assertFalse(clk_un.is_valid_label)

        # 4. Runtime error
        clk_er = classify_battle_clock(
            {"stars": 0, "destruction": 0, "endTick": 11250, "finalTick": 5000},
            mode="replay_repro", first_cmd_tick=219, first_deploy_tick=219, requested_end_tick=11250,
            runtime_error="SimulationError: status 5",
        )
        self.assertEqual(clk_er.end_reason, "runtime_error")
        self.assertFalse(clk_er.is_valid_label)

    def test_command_receipts_tristate_mixed_mismatch_and_cc_evidence(self) -> None:
        # 1. Single [False] MUST be flagged rejected (not swallowed as truthy list!)
        cmd_ice = {"ct": 7495, "c": {"base": {"t": 7404}, "d": 26000109, "x": 16000, "y": 12000}}
        recs_rej = parse_command_receipts([cmd_ice], [False], batch_index=1, start_cmd_id=1, tick=7404, donated_flags=[True], spell_zones_seen=set())
        self.assertEqual(recs_rej[0].receipt, "false")
        self.assertEqual(recs_rej[0].effect_status, "rejected")

        # 2. Donated CC spell with 'dl' returns receipt=false in standalone_replay.c, but physical spell_zone_seen confirms it!
        cmd_ice_dl = {"ct": 7495, "c": {"base": {"t": 7404}, "d": 26000109, "x": 16000, "y": 12000, "dl": 4}}
        recs_ok = parse_command_receipts([cmd_ice_dl], [False], batch_index=2, start_cmd_id=2, tick=7404, donated_flags=[True], spell_zones_seen={26000109})
        self.assertEqual(recs_ok[0].receipt, "false")
        self.assertEqual(recs_ok[0].effect_status, "spell_zone_seen")

        # 3. Mixed batch [True, False, None]
        cmds_mix = [
            {"ct": 7962, "c": {"base": {"t": 100}, "d": 4000001, "x": 512, "y": 512}},
            {"ct": 7495, "c": {"base": {"t": 100}, "d": 26000010, "x": 5000, "y": 5000}},
            {"ct": 7060, "c": {"base": {"t": 100}, "d": 28000002}},
        ]
        recs_mix = parse_command_receipts(cmds_mix, [True, False, None], batch_index=3, start_cmd_id=3, tick=100)
        self.assertEqual([r.receipt for r in recs_mix], ["true", "false", "null"])
        self.assertEqual([r.effect_status for r in recs_mix], ["receipt_true", "rejected", "unverified"])

        # 4. Length mismatch & missing & batch_error
        recs_mm = parse_command_receipts(cmds_mix, [True], batch_index=4, start_cmd_id=6, tick=100)
        self.assertTrue(all(r.receipt == "length_mismatch" for r in recs_mm))
        recs_ms = parse_command_receipts([cmd_ice], None, batch_index=5, start_cmd_id=9, tick=100)
        self.assertEqual(recs_ms[0].receipt, "missing")
        recs_er = parse_command_receipts([cmd_ice], None, batch_index=6, start_cmd_id=10, tick=100, batch_error="status 5")
        self.assertEqual(recs_er[0].receipt, "batch_error")
        self.assertEqual(recs_er[0].effect_status, "batch_error")

        summ = summarize_command_audit(recs_rej + recs_ok + recs_mix + recs_er)
        self.assertEqual(summ["total_dispatched"], 6)
        self.assertGreaterEqual(summ["anomaly_count"], 3)

    def test_robustness_score_preserves_errors_in_denominator(self) -> None:
        runs = [
            {"stars": 3, "destruction": 100, "remaining_ticks": 1250, "end_reason": "natural_3star", "is_final_score": True, "eligible_for_training": True, "is_valid_label": True},
            {"stars": 0, "destruction": 0, "remaining_ticks": 0, "end_reason": "runtime_error", "is_final_score": False, "eligible_for_training": False, "is_valid_label": False},
        ]
        s = compute_robustness_score(runs)
        self.assertEqual(s["n"], 2)
        self.assertEqual(s["valid_runs"], 1)
        self.assertEqual(s["error_runs"], 1)
        self.assertEqual(s["three_stars"], 1)
        self.assertEqual(s["p3"], 0.5)
        self.assertEqual(s["p3_lower_bound"], 0.5)
        self.assertEqual(s["valid_p3"], 1.0)
        self.assertTrue(s["insufficient_evidence"])
        self.assertAlmostEqual(s["mean_rem_s_on_3star"], 20.0, places=2)

        # Truncated runs must NEVER be counted as valid or eligible for training, nor inflate p3_lower_bound!
        trunc_runs = [
            {"stars": 2, "destruction": 93, "remaining_ticks": 0, "end_reason": "truncated_by_live_cap", "is_final_score": False, "eligible_for_training": False, "is_valid_label": False},
            {"stars": 3, "destruction": 100, "remaining_ticks": 600, "end_reason": "natural_3star", "is_final_score": True, "eligible_for_training": True, "is_valid_label": True},
            {"stars": 2, "destruction": 88, "remaining_ticks": 0, "end_reason": "natural_timeout", "is_final_score": True, "eligible_for_training": True, "is_valid_label": True},
            {"stars": 2, "destruction": 84, "remaining_ticks": 0, "end_reason": "natural_wipe", "is_final_score": True, "eligible_for_training": True, "is_valid_label": True},
        ]
        st = compute_robustness_score(trunc_runs)
        self.assertEqual(st["valid_runs"], 3)
        self.assertEqual(st["truncated_runs"], 1)
        self.assertEqual(st["eligible_for_training_runs"], 3)
        self.assertFalse(st["insufficient_evidence"])  # 3/4 = 0.75 meets threshold
        self.assertEqual(st["p3_lower_bound"], 0.25)
        self.assertAlmostEqual(st["valid_p3"], 1 / 3, places=3)


if __name__ == "__main__":
    unittest.main()
