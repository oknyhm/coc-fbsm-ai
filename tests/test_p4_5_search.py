"""Unit tests for P4.5-4 & P4.5-5: round-robin 8-target sampling, compiled dedup, no-enemy-Invis, failure taxonomy."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.planning.macro_plan import INVIS_SPELL_ID, analyze_base, compile_macro_plan
from src.planning.macro_search import generate_initial_macro_plans
from src.sim.sim_audit import classify_failure_mode


class TestP45Search(unittest.TestCase):
    def test_round_robin_covers_all_feasible_fireball_targets(self) -> None:
        doc = json.loads((ROOT / "datasets/replays/unstable/replay6_ts1798185911_sim.json").read_text(encoding="utf-8"))
        base = analyze_base(doc["level"])
        self.assertGreaterEqual(len(base.fb_candidates), 6)
        plans, diag = generate_initial_macro_plans(doc, base_analysis=base, max_candidates=40, return_diagnostics=True)
        # Every available Fireball target MUST receive candidates (zero 16/16/8/0 starvation!)
        self.assertEqual(diag["covered_fb_targets"], diag["available_fb_targets"])
        counts = list(diag["per_target_counts"].values())
        self.assertGreaterEqual(min(counts), 3)
        self.assertLessEqual(max(counts) - min(counts), 3)
        self.assertEqual(len(plans), diag["unique_compiled_plans"])

    def test_compiler_never_cloaks_enemy_th_with_leftover_invis(self) -> None:
        doc = json.loads((ROOT / "datasets/replays/unstable/replay7_ts1798198123_sim.json").read_text(encoding="utf-8"))
        base = analyze_base(doc["level"])
        plans = generate_initial_macro_plans(doc, base_analysis=base, max_candidates=8)
        for pl in plans[:4]:
            cdoc = compile_macro_plan(pl, doc, base_analysis=base)
            # Find GW Fireball ability tick; NO Invisibility spell should be compiled AFTER Fireball!
            fb_tick = next(e["c"]["base"]["t"] for e in cdoc["cmd"] if e.get("ct") == 7060 and e["c"].get("d") == 28000002)
            post_fb_invis = [
                e for e in cdoc["cmd"]
                if e.get("ct") == 7495 and e["c"].get("d") == INVIS_SPELL_ID and e["c"]["base"]["t"] > fb_tick
            ]
            self.assertEqual(len(post_fb_invis), 0, f"Found post-Fireball enemy-cloaking Invis in {pl.tag}")

    def test_failure_taxonomy_6_categories(self) -> None:
        self.assertEqual(classify_failure_mode(stars=3, destruction=100, end_reason="natural_3star", th_destroyed=True), "success_3star")
        self.assertEqual(classify_failure_mode(stars=1, destruction=82, end_reason="natural_timeout", th_destroyed=False), "core_no_th")
        self.assertEqual(classify_failure_mode(stars=1, destruction=48, end_reason="natural_wipe", th_destroyed=False), "no_core")
        self.assertEqual(classify_failure_mode(stars=2, destruction=92, end_reason="natural_timeout", th_destroyed=True, alive_allies_at_end=6), "time_fail")
        self.assertEqual(classify_failure_mode(stars=2, destruction=84, end_reason="natural_wipe", th_destroyed=True, alive_allies_at_end=0), "post_th_wipe")
        self.assertEqual(classify_failure_mode(stars=0, destruction=0, end_reason="runtime_error", th_destroyed=False), "cmd_error")


if __name__ == "__main__":
    unittest.main()
