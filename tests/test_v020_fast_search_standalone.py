"""Standalone offline tests for v0.2.0 `src.planning.fast_search` (zero native engine or benchmarks deps)."""
from __future__ import annotations

import ast
import csv
import hashlib
import unittest

from src.paths import ROOT
from src.planning.fast_search import (
    _compact_selection_run,
    _load_search_doc,
    _summarize_selection_runs,
    build_selection_cells,
    run_fixed_budget_screen,
    search_25s_early_evo,
    select_from_finalists,
    select_stratified_finalists,
)
from src.planning.macro_plan import analyze_base
from src.sim.base_loader import load_th19_layout_as_legend1_doc
from src.sim.closed_loop_sim import ClosedLoopConfig


def _stub_eval(_pool, compiled_doc, *, castle: str, cfg, noise_seed: int | None) -> dict:
    """Deterministic stub evaluator driven purely by compiled command stream, castle, and seed."""
    cmds = compiled_doc.get("cmd") or []
    key = f"{len(cmds)}|{castle}|{noise_seed}|{cmds[0].get('c', {}).get('x', 0) if cmds else 0}".encode()
    h = int(hashlib.md5(key).hexdigest()[:8], 16)
    dest = 72 + (h % 29)
    stars = 3 if dest == 100 else (2 if dest >= 78 else 1)
    return {
        "stars": stars,
        "destruction": dest,
        "th_destroyed": stars >= 2,
        "remaining_ticks": 300 if stars == 3 else 0,
        "is_valid_label": True,
        "is_final_score": True,
        "executed_commands": [],
    }


class TestFastSearchStandaloneV020(unittest.TestCase):
    def test_fast_search_has_zero_benchmarks_imports(self) -> None:
        src_path = ROOT / "src/planning/fast_search.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    self.assertFalse(a.name.startswith("benchmarks"), f"Forbidden import: {a.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertFalse(node.module.startswith("benchmarks"), f"Forbidden import: {node.module}")

    def test_compact_preserves_is_final_score_false_as_invalid(self) -> None:
        bad = {
            "stars": 3,
            "destruction": 100,
            "th_destroyed": True,
            "is_valid_label": True,
            "is_final_score": False,
            "executed_commands": [],
        }
        row = _compact_selection_run(bad, castle="ice4", seed=101)
        self.assertFalse(row["is_final_score"])
        summary = _summarize_selection_runs([row])
        self.assertEqual(summary["valid_count"], 0)
        self.assertEqual(summary["invalid_count"], 1)
        self.assertEqual(summary["p_3star"], 0.0)

    def test_load_search_doc_supports_all_200_night2_splits_including_replays(self) -> None:
        splits_csv = ROOT / "datasets/night2_splits.csv"
        if not splits_csv.exists():
            self.skipTest("datasets/night2_splits.csv is only present in release repository")
        with splits_csv.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 200)
        replay_checked = 0
        for row in rows:
            doc = _load_search_doc(row)
            self.assertEqual(doc["battleModifier"], 92000001)
            combat_cmds = [c for c in (doc.get("cmd") or []) if int(c.get("ct", 0)) not in (7130, 8040)]
            self.assertEqual(combat_cmds, [])
            self.assertIn("buildings", doc["level"])
            if row["case_id"] in ("BaseA_r4", "BaseC_r7"):
                replay_checked += 1
        self.assertEqual(replay_checked, 2)

    def test_fault_injection_all_invalid_partial_invalid_and_zero_eval_budget(self) -> None:
        case = {"case_id": "th19-atrasis-08", "path": "layouts/th19-batch1/th19-atrasis-08.json"}
        cfg = ClosedLoopConfig()

        # 1. All evaluations invalid -> skip noisy selection, emit precompiled fallback with evaluated=False
        def _all_invalid(_pool, _cdoc, *, castle, cfg, noise_seed):
            return {
                "stars": 3, "destruction": 100, "th_destroyed": True,
                "is_valid_label": False, "is_final_score": True, "executed_commands": [],
            }

        m_inv, _, _, _ = search_25s_early_evo(
            None, None, case, cfg=cfg, init_quota=8, budget_s=25.0, safe_deliver_s=22.8,
            workers=4, rng_seed=11, eval_fn=_all_invalid,
        )
        self.assertFalse(m_inv["evaluated"])
        self.assertTrue(m_inv["fallback_compiled"])
        self.assertEqual(m_inv["fallback_reason"], "all_screen_invalid")
        self.assertEqual(m_inv["selection_stage"], "invalid_screen_fallback")
        self.assertEqual(m_inv["winner_op"], "fallback")
        self.assertEqual(m_inv["valid_screen_count"], 0)
        self.assertEqual(m_inv["select_sims"], 0)

        # 2. Valid screen, but all dev-selection sims invalid -> fall back to valid screened finalist
        def _sel_invalid(pool, cdoc, *, castle, cfg, noise_seed):
            if noise_seed is None:
                return _stub_eval(pool, cdoc, castle=castle, cfg=cfg, noise_seed=None)
            return {
                "stars": 3, "destruction": 100, "th_destroyed": True,
                "is_valid_label": False, "is_final_score": False, "executed_commands": [],
            }

        m_sel, _, _, _ = search_25s_early_evo(
            None, None, case, cfg=cfg, init_quota=8, budget_s=25.0, safe_deliver_s=22.8,
            dev_seeds=(101, 102, 103), runoff_seeds=(201, 202, 203),
            workers=4, rng_seed=11, eval_fn=_sel_invalid,
        )
        self.assertTrue(m_sel["evaluated"])
        self.assertEqual(m_sel["selection_stage"], "valid_screen_fallback")
        self.assertEqual(m_sel["fallback_reason"], "all_selection_invalid")
        self.assertEqual(m_sel["valid_select_sims"], 0)

        # 3. Valid dev selection, but all runoff sims invalid -> retain dev winner
        def _runoff_invalid(pool, cdoc, *, castle, cfg, noise_seed):
            if noise_seed in (201, 202, 203):
                return {
                    "stars": 3, "destruction": 100, "th_destroyed": True,
                    "is_valid_label": False, "is_final_score": True, "executed_commands": [],
                }
            return _stub_eval(pool, cdoc, castle=castle, cfg=cfg, noise_seed=noise_seed)

        m_ro, _, _, _ = search_25s_early_evo(
            None, None, case, cfg=cfg, init_quota=8, budget_s=25.0, safe_deliver_s=22.8,
            dev_seeds=(101, 102, 103), runoff_seeds=(201, 202, 203),
            workers=4, rng_seed=11, eval_fn=_runoff_invalid,
        )
        self.assertTrue(m_ro["evaluated"])
        self.assertEqual(m_ro["selection_stage"], "dev_3s2c_runoff_fallback")
        self.assertEqual(m_ro["fallback_reason"], "all_runoff_invalid")

        # 4. Ultra-short 1s budget (0 evaluations) -> screen_count == 0, fallback_compiled == True
        m_zero, _, _, _ = search_25s_early_evo(
            None, None, case, cfg=cfg, init_quota=8, budget_s=1.0, safe_deliver_s=0.8,
            workers=4, rng_seed=11, eval_fn=_stub_eval,
        )
        self.assertFalse(m_zero["evaluated"])
        self.assertTrue(m_zero["fallback_compiled"])
        self.assertEqual(m_zero["screen_count"], 0)
        self.assertEqual(m_zero["valid_screen_count"], 0)
        self.assertEqual(m_zero["fallback_reason"], "budget_exhausted_before_screen")
        self.assertEqual(m_zero["selection_stage"], "precompiled_fallback")

    def test_end_to_end_screen_select_and_25s_search_on_public_layout(self) -> None:
        layout = ROOT / "layouts/th19-batch1/th19-atrasis-08.json"
        doc = load_th19_layout_as_legend1_doc(layout)
        ba = analyze_base(doc["level"])
        cfg = ClosedLoopConfig()

        scr_a = run_fixed_budget_screen(
            None, None, doc, ba, cfg=cfg,
            exact_budget=10, init_quota=6, wave_size=4, rng_seed=12345, eval_fn=_stub_eval,
        )
        scr_b = run_fixed_budget_screen(
            None, None, doc, ba, cfg=cfg,
            exact_budget=10, init_quota=6, wave_size=4, rng_seed=12345,
            eval_fn=_stub_eval, candidate_scorer=None,
        )
        self.assertEqual(scr_a["screen_count"], 10)
        self.assertGreater(scr_a["op_counts"].get("crossover", 0) + scr_a["op_counts"].get("mutate", 0), 0)
        self.assertEqual([x[2] for x in scr_a["screen_pool"]], [x[2] for x in scr_b["screen_pool"]])

        finalists = select_stratified_finalists(scr_a["screen_pool"], 3)
        self.assertEqual(len(finalists), 3)
        for mode in ("1s6c", "3s2c"):
            self.assertEqual(len(build_selection_cells(mode, (101, 102, 103))), 6)
            sel = select_from_finalists(
                None, None, finalists, scr_a["compiled_cache"],
                cfg=cfg, selection_mode=mode, dev_seeds=(101, 102, 103), eval_fn=_stub_eval,
            )
            self.assertEqual(sel["sims"], 18)
            self.assertFalse(sel["all_invalid"])
            self.assertIn(sel["winner_sig"], scr_a["compiled_cache"])

        meta, win_pl, win_cdoc, win_sig = search_25s_early_evo(
            None, None, {"case_id": "th19-atrasis-08", "path": "layouts/th19-batch1/th19-atrasis-08.json"},
            cfg=cfg, init_quota=8, selection_mode="3s2c", budget_s=25.0, safe_deliver_s=22.8,
            dev_seeds=(201, 202, 203), runoff_seeds=(301, 302, 303), workers=4,
            rng_seed=999, eval_fn=_stub_eval, candidate_scorer=None,
        )
        self.assertTrue(meta["delivered_in_budget"])
        self.assertTrue(meta["evaluated"])
        self.assertIsNone(meta["fallback_reason"])
        self.assertGreater(meta["screen_count"], 0)
        self.assertGreater(meta["select_sims"], 0)
        self.assertGreater(meta["payload_bytes"], 50)
        self.assertIn("runoff_3s2c", meta["selection_stage"])
        self.assertEqual(meta["winner_sig"], win_sig)
        self.assertGreater(len(win_cdoc.get("cmd") or []), 20)
        self.assertIsNotNone(win_pl.tag)


if __name__ == "__main__":
    unittest.main()
