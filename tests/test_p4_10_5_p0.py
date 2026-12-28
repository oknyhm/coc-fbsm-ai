"""Fast checks that require no simulator sessions."""
import tempfile
import unittest
from src.planning.selection import choose_stage2
from src.sim.closed_loop_sim import _available_invisibility
from src.sim.replay_evidence import check_score, new_run, viewer_doc


def outcomes(*stars):
    return [dict(stars=s, destruction=100 if s==3 else 85, is_final_score=True,
                 is_valid_label=True, th_destroyed=s>=2) for s in stars]


class SelectionTests(unittest.TestCase):
    seeds = (101,102,103,104)

    def test_warden_consumes_the_only_spare_cloak(self):
        self.assertEqual(_available_invisibility(3, 2, 0, 0), 1)
        self.assertEqual(_available_invisibility(3, 2, 0, 1), 0)
        self.assertEqual(_available_invisibility(3, 2, 1, 1), 1)
        self.assertEqual(_available_invisibility(3, 2, 1, 2), 0)

    def test_one_star_risk_can_outweigh_a_triple(self):
        rows = [outcomes(3,1,3,3),outcomes(2,2,2,2)]
        def more(ids, seeds):
            self.assertEqual(set(ids), {0,1})
            self.assertEqual(seeds, (105,106,107,108))
            return [outcomes(3,2,1,2) if i==0 else outcomes(2,2,2,2) for i in ids]
        result = choose_stage2(rows, self.seeds, recheck=more)
        self.assertEqual(result["winner"], 1)
        self.assertEqual(result["attack"], 0)
        self.assertEqual(result["safe"], 1)
        self.assertEqual(result["reasons"], ["over_risk_cap","selected"])
        self.assertEqual(result["scores"][0]["n"],8)
        self.assertEqual(choose_stage2(rows,self.seeds,recheck=more,risk_cap=.25)["winner"],0)

    def test_new_evidence_and_exact_boundary(self):
        rows = [outcomes(3,1,2,3),outcomes(2,2,2,2)]
        picked = choose_stage2(rows, self.seeds, recheck=lambda ids, seeds: [outcomes(2,2,2,2) for _ in ids])
        self.assertEqual(picked["winner"],0)
        self.assertEqual(picked["scores"][0]["p_le1"],.125)

    def test_selection_disallows_invalid_or_mixed_seed_sets(self):
        rows = [outcomes(3,3,3,3),outcomes(2,2,2,2)]
        rows[0][2]["is_valid_label"] = False
        self.assertEqual(choose_stage2(rows,self.seeds)["winner"],1)
        self.assertIsNone(choose_stage2(rows[:1],self.seeds)["winner"])
        for seeds in ((0,2,3,4),(1,1,2,3),(1,2)):
            with self.assertRaises(ValueError):
                choose_stage2(rows,seeds)
        with self.assertRaises(ValueError):
            choose_stage2(rows,self.seeds,excluded_seeds=(101,))

    def test_no_mixed_plan_no_extra_jobs(self):
        result=choose_stage2([outcomes(3,3,2,3),outcomes(2,2,2,2)],self.seeds,
                             recheck=lambda *_:self.fail("extra jobs"))
        self.assertEqual(result["winner"],0)
        self.assertEqual(result["extra_seeds"],[])

    def test_all_above_cap_preserves_lower_risk(self):
        result=choose_stage2([outcomes(3,3,1,1),outcomes(2,2,2,1)],self.seeds)
        self.assertEqual(result["winner"],1)
        self.assertEqual(result["reasons"][1],"minimum_risk_fallback")

    def test_attempt_output_is_non_destructive(self):
        with tempfile.TemporaryDirectory() as tmp:
            one=new_run(tmp)
            (one/"marker").touch()
            self.assertNotEqual(new_run(tmp),one)
            self.assertTrue((one/"marker").exists())
        base=dict(level=dict(buildings=[]),cmd=[],_phase_meta={})
        row=dict(executed_commands=[{"ct":7855,"c":{"t":11287}}],battle_clock=dict(final_tick=11300))
        self.assertEqual(viewer_doc(base,row)["cmd"],row["executed_commands"])
        self.assertEqual(base["cmd"],[])
        with self.assertRaises(ValueError):
            viewer_doc(base,row,end_tick=11250)
        with self.assertRaises(ValueError):
            check_score(dict(stars=3,destruction=100),dict(stars=2,destruction=97))


if __name__ == "__main__":
    unittest.main()
