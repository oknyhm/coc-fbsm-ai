import json
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks.p4_10_night import attempt_path, finished
from benchmarks.p4_10_report import atomic, read
from src.planning import anytime_search as search
from src.sim.base_loader import BATCH1_DIR, load_th19_layout_as_legend1_doc
from src.sim.closed_loop_sim import run_closed_loop_sim, ClosedLoopConfig
from src.sim.sim_audit import classify_battle_clock


class StubPool:
    def __init__(self, receipt, finish=11601):
        self.receipt = receipt
        self.finish = finish
        self.sent = []

    @contextmanager
    def session(self, doc):
        self.limit = doc["end_tick"]
        yield self

    def live_step(self, tick, cmds, **kw):
        times = [cmd["c"]["base"]["t"] for cmd in cmds]
        self.sent.extend(times)
        done = tick >= self.finish
        return dict(stars=2 if done else 0, destruction=80 if done else 0,
                    finalTick=min(tick, self.finish), endTick=self.limit,
                    scoreFinalized=done, contextFinished=done, ended=done,
                    commandApplied=[self.receipt(t) for t in times], pendingCommands=0)


def clock_run(pool, times):
    doc = dict(level={"buildings": []}, cmd=[
        {"ct": 7962, "c": {"base": {"t": t}, "d": 4000001, "x": 123, "y": 456}} for t in times])
    cfg = replace(ClosedLoopConfig.open_loop(), enable_hero_guard=True)
    return run_closed_loop_sim(pool, doc, cfg=cfg)


class ClockTests(unittest.TestCase):
    def test_rejected_first_then_boundary_and_late(self):
        pool = StubPool(lambda t: t != 62)
        result = clock_run(pool, [62, 350, 11599, 11600, 11601, 11620])
        self.assertEqual(pool.sent, [62, 350, 11599, 11600])
        self.assertEqual(result["battle_clock"]["confirmed_first_deploy_tick"], 350)
        self.assertEqual(result["battle_clock"]["battle_deadline_tick"], 11600)
        self.assertGreaterEqual(pool.limit, 11664)
        self.assertEqual(result["command_audit"]["skipped_after_deadline"], 2)
        self.assertTrue(result["eligible_for_training"])

    def test_unknown_first_batch_is_not_a_training_label(self):
        pool = StubPool(lambda t: None if t == 62 else True)
        result = clock_run(pool, [62, 62, 350])
        self.assertEqual(result["battle_clock"]["clock_start_evidence"], "earlier_drop_unverified")
        self.assertFalse(result["eligible_for_training"])

    def test_unknown_only(self):
        result = clock_run(StubPool(lambda _: None), [62])
        self.assertIsNone(result["battle_clock"]["confirmed_first_deploy_tick"])
        self.assertFalse(result["eligible_for_training"])

    def test_single_completion_flag_is_not_enough(self):
        for ctx in (True, False):
            clk = classify_battle_clock(dict(contextFinished=ctx, scoreFinalized=not ctx,
                stars=3, destruction=100), mode="unified_180s", first_cmd_tick=50,
                first_deploy_tick=50, requested_end_tick=11364)
            self.assertFalse(clk.is_final_score)


class Serial:
    map = staticmethod(map)


class SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = load_th19_layout_as_legend1_doc(BATCH1_DIR / "th19-atrasis-09.json")

    def fake_search(self, budgets, failed=False):
        snapshots = {}
        t = 0
        seeds = set()

        def roll(pool, doc, *, cfg, noise_seed, noise_profile):
            nonlocal t
            t += 1
            seeds.add(noise_seed)
            return dict(stars=2, destruction=85, remaining_ticks=0, is_final_score=not failed,
                        is_valid_label=not failed, eligible_for_training=not failed, th_destroyed=True,
                        step_calls=10, end_reason="unfinalized" if failed else "natural_timeout")

        search.run_search(None, Serial(), self.doc, budgets, snapshots.__setitem__,
                          clock=lambda: t, simulate=roll)
        self.assertFalse(seeds.intersection(search.VERIFY))
        return snapshots

    def test_complete_prefix_only(self):
        snap = self.fake_search([4, 12, 75, 207])
        self.assertEqual(snap[4]["selection_status"], "no_result")
        self.assertEqual(snap[12]["counters"]["screen"], 8)
        self.assertEqual(snap[12]["selection_status"], "exact_only")
        self.assertEqual(snap[75]["selection_status"], "paired")
        self.assertGreater(snap[207]["counters"]["screen"], 40)
        self.assertGreater(snap[207]["counters"]["duel"], 0)
        for b, s in snap.items():
            self.assertLessEqual(s["last_completed_s"], b)
        self.assertEqual(snap[75], self.fake_search([4, 12, 75])[75])
        bad = json.loads(json.dumps(snap[75]))
        bad["winner"]["provenance"]["compiled_cmd_sha"] = "not-the-winner"
        with self.assertRaises(ValueError):
            search.verify_winner(None, Serial(), self.doc, bad)

    def test_invalid_cannot_win(self):
        snap = self.fake_search([90], failed=True)[90]
        self.assertIsNone(snap["winner"])

    def test_dedup_and_exhaustion(self):
        plan = search.generate_initial_macro_plans(self.doc, max_candidates=1)[0]
        with patch.object(search, "generate_initial_macro_plans", return_value=([plan,plan], {})), \
             patch.object(search, "mutate_macro_plan", return_value=plan), \
             patch.object(search, "compile_macro_plan", return_value={"cmd": []}):
            snap = self.fake_search([400])[400]
        self.assertEqual(snap["counters"]["screen"], 1)
        self.assertGreater(snap["counters"]["duplicates"], 0)
        self.assertEqual(snap["stop_reason"], "no_new_valid_candidates")

    def test_resume_isolation(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            cases = [{"case_id": "sample"}]
            root = out / "cases/sample"
            a, b = attempt_path(root), attempt_path(root)
            self.assertNotEqual(a, b)
            atomic(b / "locked.json", {"budgets": [25]})
            self.assertEqual(b, attempt_path(root))
            self.assertFalse(finished(out, cases))
            atomic(root / "done.json", {"rows": []})
            self.assertIn("sample", finished(out, cases))
