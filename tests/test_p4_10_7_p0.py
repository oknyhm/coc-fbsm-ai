"""Unit tests for P4.10.7 P0-1 (true 25s noisy search) and P0-2 (boundary recheck, incumbent, replay loader)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]

from benchmarks.p4_10_6_night2 import load_case_doc
from src.planning.live_25s_search import run_live_25s_search
from src.planning.selection import choose_stage2
from src.sim.base_loader import BATCH1_DIR, load_th19_layout_as_legend1_doc


def _mk_run(stars: int, dest: int, *, th: bool | None = None) -> dict:
    return {
        "stars": stars,
        "destruction": dest,
        "th_destroyed": (stars >= 2) if th is None else th,
        "end_reason": "natural_3star" if stars == 3 else "natural_timeout",
        "remaining_ticks": 1000 if stars == 3 else 0,
        "is_valid_label": True,
        "is_final_score": True,
    }


class TestP4107P0(unittest.TestCase):
    def test_1_boundary_1_of_8_recheck_catches_high_1star_candidate(self) -> None:
        # Candidate 0 (next-28 deep-search style): 2/8 3* and 1/8 1* (exactly 12.5% risk_cap boundary!),
        #   but on the 8 extra boundary seeds it collapses with 4/8 1*!
        # Candidate 1 (safe incumbent): 0/8 3* and 0/8 1*, stays 0/8 1* on boundary seeds!
        c0_init = [_mk_run(3, 100), _mk_run(3, 100), _mk_run(1, 88), _mk_run(2, 92)]
        c1_init = [_mk_run(2, 90), _mk_run(2, 91), _mk_run(2, 89), _mk_run(2, 90)]

        calls: list[tuple[list[int], tuple[int, ...]]] = []

        def _recheck(ids: list[int], seeds: tuple[int, ...]) -> list[list[dict]]:
            calls.append((list(ids), tuple(seeds)))
            out = []
            for cid in ids:
                if seeds[0] == 105:
                    # Runoff (4 seeds): c0 stays clean -> total 2/8 3*, 1/8 1* (boundary 12.5%!)
                    out.append([_mk_run(2, 94) for _ in seeds] if cid == 0 else [_mk_run(2, 90) for _ in seeds])
                else:
                    # Boundary recheck (8 seeds): c0 exposes real 1* risk (4/8 1* -> 5/16 = 31.25% > 12.5%!)
                    if cid == 0:
                        out.append([_mk_run(1, 85), _mk_run(1, 86), _mk_run(1, 87), _mk_run(1, 84),
                                    _mk_run(2, 92), _mk_run(2, 93), _mk_run(3, 100), _mk_run(2, 91)][:len(seeds)])
                    else:
                        out.append([_mk_run(2, 91) for _ in seeds])
            return out

        dec_no_b = choose_stage2([c0_init, c1_init], (101, 102, 103, 104), recheck=_recheck, boundary_recheck=False)
        self.assertEqual(dec_no_b["winner"], 0, "Without boundary_recheck, 1/8 boundary passes 12.5% cap")

        calls.clear()
        dec_with_b = choose_stage2(
            [c0_init, c1_init],
            (101, 102, 103, 104),
            recheck=_recheck,
            boundary_recheck=True,
            incumbent_index=1,
        )
        self.assertEqual(dec_with_b["boundary_recheck_status"], "completed")
        self.assertEqual(len(calls), 2, "Expected initial runoff + boundary recheck")
        self.assertEqual(dec_with_b["winner"], 1, "Boundary recheck MUST catch hidden 31% 1* risk and keep safe incumbent!")

    def test_2_incumbent_preserved_on_exact_tie(self) -> None:
        r_same = [_mk_run(2, 92) for _ in range(4)]
        dec = choose_stage2([r_same, r_same], (101, 102, 103, 104), incumbent_index=1)
        self.assertEqual(dec["winner"], 1)

    def test_3_night2_replay_source_loader_handles_basea_r4_and_basec_r7(self) -> None:
        for cid, rel in [
            ("BaseA_r4", "datasets/replays/unstable/replay4_ts1798120058_sim.json"),
            ("BaseC_r7", "datasets/replays/unstable/replay7_ts1798198123_sim.json"),
        ]:
            p = ROOT / rel
            if p.exists():
                doc = load_case_doc({"case_id": cid, "source": "replay", "path": rel})
                self.assertEqual(doc["battleModifier"], 92000001)
                self.assertIn("level", doc)
                self.assertTrue(all(int(c["ct"]) in (7130, 8040) for c in doc["cmd"]))

    def test_4_live_25s_search_respects_deadline_and_runs_paired_noisy_selection(self) -> None:
        doc = load_th19_layout_as_legend1_doc(BATCH1_DIR / "th19-atrasis-87.json")
        # Fake monotonic clock advancing 1.5s per parallel batch (so 25s fits ~10 screen batches + ~4 noisy waves!)
        t_now = [0.0]

        def _fake_clock() -> float:
            return t_now[0]

        trap_sig: list[str] = []

        def _fake_sim(_pool, cd, *, cfg=None, noise_profile=None, noise_seed=0):
            # Advance clock only once per wave proportionally (0.2s per sim in 4-worker wave ≈ 0.8s/wave)
            t_now[0] += 0.20
            sig = str(cd["cmd"][:12])
            if not trap_sig:
                trap_sig.append(sig)
            is_trap = (sig == trap_sig[0])
            if noise_profile is None:
                return _mk_run(3, 100) if is_trap else _mk_run(2, 95)
            # Noisy runs: trap exact-3* collapses to 1*, while non-trap finalists score safe 2*/3*!
            if is_trap:
                return _mk_run(1, 82)
            return _mk_run(3, 100) if (noise_seed % 2 == 1) else _mk_run(2, 94)

        with ThreadPoolExecutor(max_workers=4) as ex:
            t_now[0] = 0.0
            res_a = run_live_25s_search(
                None, ex, doc, mode="exact_only", budget_s=25.0, workers=4,
                clock=_fake_clock, simulate=_fake_sim, seed=7,
            )
            self.assertTrue(res_a["delivered_in_budget"], f"Plan A exceeded 25s: {res_a['timing_s']}")
            self.assertEqual(res_a["noisy_sims"], 0)
            self.assertGreater(res_a["screen_evaluated"], 0)

            t_now[0] = 0.0
            res_b = run_live_25s_search(
                None, ex, doc, mode="noisy_select", budget_s=25.0, reserve_select_s=9.0, workers=4,
                max_screen_cands=24, select_top_k=4, clock=_fake_clock, simulate=_fake_sim, seed=7,
            )
            self.assertTrue(res_b["delivered_in_budget"], f"Plan B exceeded 25s: {res_b['timing_s']}")
            self.assertGreater(res_b["noisy_sims"], 0)
            self.assertGreaterEqual(len(res_b["finalist_seeds"]), 4)
            # Noisy selection MUST reject the noisy-1* exact top1 and choose a safe winner!
            self.assertLessEqual(res_b["winner_dev_summary"]["p_le1"], 0.125)


if __name__ == "__main__":
    unittest.main()
