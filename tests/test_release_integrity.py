"""Release data-integrity and reproducible-table checks (runs in pure Python CI)."""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path
import unittest

from benchmarks.results.reproduce_tables import compute_all

ROOT = Path(__file__).resolve().parents[1]


class TestReleaseIntegrity(unittest.TestCase):
    def test_night2_splits_release_sha256_all_200_match(self) -> None:
        csv_path = ROOT / "datasets/night2_splits.csv"
        with csv_path.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 200)
        self.assertEqual(len({r["d4_family"] for r in rows}), 200)
        for r in rows:
            target = ROOT / r["path"]
            self.assertTrue(target.exists(), f"Missing dataset file: {r['path']}")
            actual = hashlib.sha256(target.read_bytes()).hexdigest()
            self.assertEqual(
                actual,
                r["release_sha256"],
                f"release_sha256 mismatch for {r['case_id']} ({r['path']})",
            )

    def test_reproduce_tables_matches_published_v010_and_v020_metrics(self) -> None:
        res = compute_all()
        q1, q2, q3, l25 = res["q1"], res["q2"], res["q3"], res["live25"]
        # v0.1.0 published assertions (preserved bit-for-bit)
        self.assertEqual((q1["lane_v2_3star"], q1["gm_v3_3star"], q1["runs"]), (2, 41, 192))
        self.assertEqual((q2["n_3star"], q2["runs"], q2["ge1"], q2["ge2"], q2["full16"]), (675, 3168, 111, 91, 4))
        self.assertEqual((q3["ge1"], q3["ge2"], q3["full16"], q3["deep_bases"]), (143, 121, 7, 110))
        self.assertEqual((l25["all16_plan_a_delivered"], l25["all16_plan_b_delivered"]), (16, 16))
        self.assertEqual((l25["all16_plan_a_p50"], l25["all16_plan_b_p50"]), (23.48, 21.45))
        self.assertEqual((l25["all16_plan_a_p95"], l25["all16_plan_b_p95"]), (24.27, 23.35))
        self.assertEqual((l25["dev12_plan_a_1star"], l25["dev12_plan_b_1star"]), (53, 23))
        self.assertEqual((l25["dev12_plan_a_3star"], l25["dev12_plan_b_3star"]), (19, 14))

        # v0.2.0 published assertions (6-garrison TH19 evaluation, extra == 0)
        n4, l25v2, fn, wiz = res["night4"], res["live25_v2"], res["funnel"], res["wizard_p0"]
        self.assertEqual((n4["bases"], n4["runs"], n4["extra_total"]), (200, 4800, 0))
        self.assertEqual((n4["old_3star"], n4["new_3star"]), (1285, 1394))
        self.assertEqual((n4["old_low"], n4["new_low"]), (340, 216))
        self.assertEqual((n4["smasher_bases"], n4["smasher_old_3star"], n4["smasher_new_3star"]), (53, 232, 300))

        self.assertEqual((l25v2["bases"], l25v2["runs"], l25v2["extra_total"]), (33, 792, 0))
        self.assertEqual((l25v2["delivered_1s6c"], l25v2["delivered_3s2c"]), (33, 33))
        self.assertEqual((l25v2["three_star_1s6c"], l25v2["three_star_3s2c"]), (183, 177))
        self.assertEqual((l25v2["low_star_1s6c"], l25v2["low_star_3s2c"]), (133, 109))
        self.assertEqual(l25v2["changed_winner"], 11)

        self.assertEqual((fn["bases"], fn["runs"], fn["extra_total"]), (32, 768, 0))
        self.assertEqual(
            (fn["pool_best_3star"], fn["finalist_best_3star"], fn["winner_1s6c_3star"], fn["winner_3s2c_3star"], fn["winner_3s2c_inc_3star"]),
            (229, 197, 158, 181, 220),
        )
        self.assertEqual(fn["elim_beat_fin_bases"], 12)

        self.assertEqual((wiz["bases"], wiz["runs_per_arm"]), (20, 480))
        self.assertEqual((wiz["A_3star"], wiz["B_3star"], wiz["S_3star"], wiz["G_3star"], wiz["H_3star"]), (248, 260, 260, 283, 260))
        self.assertEqual((wiz["G_seen"], wiz["G_casts"]), (751, 751))

    def test_night2_per_base_stage_counts_and_nonzero_deep_destruction(self) -> None:
        csv_path = ROOT / "benchmarks/results/night2_per_base.csv"
        with csv_path.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 198)
        self.assertEqual(sum(r["stage"] == "A" for r in rows), 16)
        self.assertEqual(sum(r["stage"] == "B" for r in rows), 182)
        deep_rows = [r for r in rows if r["stage_c_deep_run"] == "1"]
        self.assertEqual(len(deep_rows), 110)
        deep_dests = [float(r["deep_mean_dest"]) for r in deep_rows]
        self.assertGreater(min(deep_dests), 50.0, "Stage C deep_mean_dest must never silently export as 0.0")
        self.assertLessEqual(max(deep_dests), 100.0)
        self.assertAlmostEqual(sum(deep_dests) / len(deep_dests), 91.57, places=2)


if __name__ == "__main__":
    unittest.main()
