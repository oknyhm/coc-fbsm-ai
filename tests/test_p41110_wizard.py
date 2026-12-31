"""Regression cases for P4.11.10 isolated wizard observations and replay end ticks."""
from dataclasses import replace
import unittest

from src.planning.macro_plan import BaseAnalysis, VisibleBuilding
from src.sim.battle_state import LatencyModel
from src.sim.closed_loop_sim import ClosedLoopConfig
from src.sim.replay_evidence import viewer_doc
from src.sim.wizard_steps import WizardSteps, gate_open
from src.skills.wizard_cleanup import classify_and_pick_wizard_cleanup


def sample(cx=6.5, cy=6.5, legal=True):
    v = VisibleBuilding(1000005, "Elixir Storage", cx, cy, 1.5, uid=201)
    grid = [[legal and (x<5 or y<5) for x in range(50)] for y in range(50)]
    return BaseAnalysis((), (v,), (25,25), (25,25), (25,25), grid, ())


class Recorder:
    def __init__(self):
        self.calls=[]
        self.now=5100

    def live_step(self, target, commands, **flags):
        assert target>self.now
        self.calls.append((self.now,target,commands))
        self.now=target
        return dict(finalTick=target,commandApplied=[True]*len(commands),
                    frame=dict(buildings=[dict(id=201,hp=3500)]),
                    actorFrame=[target,[]],actorVisualFrame=[target,[]],stars=2,destruction=80)


class WizardRegression(unittest.TestCase):
    def pick(self, base, second):
        return classify_and_pick_wizard_cleanup(
            now_tick=round(62.5*second), first_dep_tick=0, wizards_left=2,
            base=base,live_all_bldg_hp={201:3500},alive_defenses=(),alive_walls=(),
            live_heroes={}, live_enemies=(),safe_grid=True)

    def test_skip_interior(self):
        self.assertIsNone(self.pick(sample(25.5,25.5),100))

    def test_skip_unfinishable_storage(self):
        self.assertIsNone(self.pick(sample(),176))

    def test_legal_centers_only(self):
        self.assertIsNone(self.pick(sample(legal=False),100))
        base=sample()
        x,y=self.pick(base,100).drop_xy
        self.assertTrue(base.deployable[int(y)][int(x)])
        self.assertEqual((x%1,y%1),(.5,.5))

    def test_gate_timing(self):
        self.assertFalse(gate_open("hall",175,False))
        self.assertFalse(gate_open("hall_or_110",109.9,False))
        self.assertTrue(gate_open("hall_or_110",110,False))
        self.assertTrue(gate_open("hall_or_110",85,True))
        with self.assertRaises(ValueError):
            gate_open("typo",100,True)

    def test_private_ticks_and_batch_receipts(self):
        cfg=replace(ClosedLoopConfig(),latency=LatencyModel.zero())
        for shadow in (False,True):
            with self.subTest(shadow=shadow):
                w=WizardSteps(2,replace(cfg,wizard_shadow=shadow),None,11,[])
                sess=Recorder()
                batch=[dict(ct=7962),dict(ct=7731)]
                args=(dict(actors=True,actor_visuals=True,buildings=False,spells=False),
                      0,sample(),lambda f,rev:(),set())
                r,receipts=w.advance(sess,5100,5210,batch,*args)
                self.assertEqual(r["commandApplied"],[True,True])
                self.assertEqual(r["finalTick"],5210)
                self.assertEqual(len(receipts),int(not shadow))
                self.assertEqual(sess.calls[0][2],batch)
                r,receipts=w.advance(sess,5210,5400,[],*args)
                self.assertEqual(r["finalTick"],5400)
                self.assertEqual(len(receipts),int(not shadow))
                self.assertGreaterEqual(w.events[1]["tick"]-w.events[0]["tick"],96)
                self.assertEqual(w.left,0)

    def test_exact_end_on_wipe_and_timeout(self):
        base={"level":{"buildings":[]}}
        for t in (10395,11315):
            r={"battle_clock":{"final_tick":t},"executed_commands":[]}
            self.assertEqual(viewer_doc(base,r)["end_tick"],t)
        self.assertEqual(viewer_doc(base,{"executed_commands":[]})["end_tick"],11250)
