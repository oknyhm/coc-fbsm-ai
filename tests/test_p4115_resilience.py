import unittest
from types import SimpleNamespace
from src.planning.macro_plan import VisibleBuilding
from src.sim.closed_loop_sim import ClosedLoopConfig
from src.skills.push_resilience import arrow_point,transfer_due,wound,PROBES,local_step


class Resilience(unittest.TestCase):
    def setUp(self):
        self.grid=[[True]*50 for _ in range(50)]
        self.hall=VisibleBuilding(1000001,"Town Hall",25.,30.,2.,uid=1)
        self.anchor=VisibleBuilding(1000023,"Drill",25.,6.,1.5,uid=2)
        self.live=[self.anchor,self.hall]

    def test_defaults(self):
        cfg=ClosedLoopConfig()
        self.assertFalse(cfg.robust_arrow or cfg.flank_recall or cfg.finish_hall)
        self.assertTrue(cfg.arrow_repair_only)
        self.assertEqual(ClosedLoopConfig(finish_hall=True).benchmark_arrow_finish_limit,0)
        self.assertEqual(len(set(PROBES)),9)

    def test_transfer(self):
        gw=SimpleNamespace(tile_x=3,tile_y=4,alive=True)
        def due(now=1800,fired=1200,corner=(48,48),invis=False):
            return transfer_due(now,fired,3200,(47,36),corner,gw,invis)
        self.assertTrue(due())
        self.assertFalse(due(invis=True))
        self.assertFalse(due(fired=None))
        self.assertFalse(due(now=3000))
        self.assertFalse(due(fired=1500))
        self.assertFalse(due(corner=(2,2)))
        gw.alive=False
        self.assertFalse(due())

    def test_aim(self):
        def solve(**opts):
            return arrow_point((25.45,1.5),self.grid,self.live,[self.hall],None,{1:2100},[],
                               **opts)
        self.assertIsNone(solve(robust=False,finish=False))
        change=solve(robust=True,finish=False)
        self.assertIsNotNone(change)
        self.assertEqual(change[1],"arrow_margin")
        self.assertLess(change[0][0],25.45)
        self.assertGreater(change[4],change[3])
        self.grid=[[False]*50 for _ in range(50)]
        self.assertIsNone(solve(robust=True,finish=True))

    def test_wounded_hall(self):
        for hp in ({},{1:0},{1:3201}):
            self.assertIsNone(wound(self.live,hp))
        self.assertIs(wound(self.live,{1:3200}),self.hall)
        self.assertIsNone(arrow_point((27.,1.5),self.grid,self.live,[],None,{1:3200},
                                      [(28000000,25,4,0)],robust=False,finish=True))
        hit=arrow_point((27.,1.5),self.grid,self.live,[],None,{1:3200},[],
                        robust=False,finish=True)
        self.assertEqual(hit[1],"arrow_finish")
        self.assertEqual(hit[2],2)

    def test_single_shot(self):
        def solve(hp):
            return arrow_point((27.,1.5),self.grid,self.live,[],None,{1:hp},[],
                               robust=False,finish=True,damage_limit=1499)
        self.assertIsNone(solve(1500))
        self.assertIsNone(solve(2769))
        self.assertEqual(solve(511)[1],"arrow_finish")

    def test_step_and_repair(self):
        self.assertIsNone(local_step((25.99,1.5),(18,0),self.grid,self.live))
        self.assertIsNone(local_step((25.5,1.5),(60,0),self.grid,self.live))
        self.assertEqual(local_step((25.5,1.5),(18,0),self.grid,self.live),(25.5+18/512,1.5))
        self.assertIsNone(arrow_point((25,1.5),self.grid,self.live,[self.hall],None,{1:3000},[],
                                      robust=True,finish=False,repair_only=True))
