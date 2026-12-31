import unittest
from collections import Counter
from src.planning.paired_runoff import balanced_panel, paired_choice


class TestPair(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(castle=c, seed=s, extra=0, is_valid_label=True, is_final_score=True)
                     for c,s in balanced_panel("abcdef", range(9))]

    def test_design(self):
        jobs = balanced_panel("abcdef", range(15))
        self.assertEqual(Counter(c for c,s in jobs), dict.fromkeys("abcdef",5))
        self.assertEqual(len({frozenset((a[0],b[0])) for a,b in zip(jobs[::2],jobs[1::2])}),15)
        self.assertEqual(Counter(s for c,s in jobs),dict.fromkeys(range(15),2))
        for bad in ([],[0,1],[1,1,2]):
            with self.assertRaises(ValueError):
                balanced_panel("abcdef",bad)

    def test_cap(self):
        def score(rows):
            return dict(evaluated=True,p3=.5 if rows is self.rows else .4,
                        p_le1=2/18 if rows is self.rows else 0,
                        score_S=1,mean_dest_pct=90,th_destroyed_rate=1)
        pair=[self.rows,self.rows[::-1]]
        self.assertEqual(paired_choice(pair,score),0)
        self.assertEqual(paired_choice(pair,score,mode="strict"),1)
        self.assertEqual(paired_choice([self.rows]*2,score),0)

    def test_validation(self):
        for change in [dict(extra=1),dict(is_valid_label=False),dict(is_final_score=False),dict(seed=100)]:
            with self.assertRaises(ValueError):
                paired_choice([self.rows,[dict(self.rows[0],**change)]+self.rows[1:]],None)
        for bad in [[],self.rows[1:],self.rows[:-1]+self.rows[:1]]:
            with self.assertRaises(ValueError):
                paired_choice([bad,self.rows],None)
