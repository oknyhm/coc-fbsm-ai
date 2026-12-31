import unittest
from types import SimpleNamespace as NS
from math import dist

from src.skills import tactical_support as ts


def unit(x,y,hp=1):
    return NS(tile_x=x,tile_y=y,hp_ratio=hp,alive=True)


def base(*buildings):
    return NS(visible_buildings=buildings,cc_xy=(45,45),
              deployable=[[True]*50 for _ in range(50)])


class TestTacticalSupport(unittest.TestCase):
    def test_retarget_and_advance(self):
        b = NS(cx=26,cy=0,hp=1,hidden=False)
        units = [(4000169,28,0,44),(4000069,27,0,33)]
        self.assertEqual(ts.mobile_threats((0,0),[b],units,()),[4000069,4000169])
        self.assertFalse(ts.mobile_threats((0,0),[],units,()))

    def test_exposed_hall_is_not_safe(self):
        hall = NS(uid=1,cx=4,cy=4,data_id=1000001)
        choice=ts.fallback_ff(base(hall),(.5,.5),[],[],(),None,None)
        self.assertIsNotNone(choice)
        self.assertGreaterEqual(dist(choice,(4,4)),14)

    def test_break_real_lock_only(self):
        tower = NS(data_id=1000027,uid=11,attack_mode=False,cx=18,cy=10)
        other = NS(data_id=1000027,uid=12,attack_mode=True,cx=17,cy=10)
        w=ts.Locks(base(tower,other))
        w.observe([(0,[[11,22],[12,22]]),(190,[[12,22],[11,23]])])
        def rescue(t,skip=()):
            return w.rescue(t,{1:unit(10,10)},{1:23},skip,{},[])
        self.assertFalse(rescue(190))
        self.assertNotIn((12,22),w.links)
        w.observe([(200,[]),(230,[[11,23]]),(400,[[11,23]])])
        self.assertFalse(rescue(400))
        w.observe([(420,[[11,23]])])
        self.assertFalse(rescue(420,{1}))
        self.assertEqual(rescue(420),(1,11,(10,10),190))
        self.assertFalse(rescue(450))

    def test_pull_gates(self):
        def pull(hp=1,ff=(1,49),helpers=((48,26),),threats=(),defenses=()):
            return ts.pull_point(base(),unit(45,22,hp),[1,2,3],defenses,threats,ff,helpers)
        self.assertLessEqual(dist(pull(),(45,45)),11.5)
        self.assertIsNone(pull(.65))
        self.assertIsNone(pull(helpers=[]))
        self.assertIsNone(pull(ff=(44,44)))
        self.assertIsNone(pull(threats=[(4000082,45,22,10)]))
        self.assertIsNone(pull(defenses=[NS(cx=46,cy=22,data_id=1000027,hp=1,hidden=False)]))

    def test_flank_duplicate(self):
        b=NS(uid=1,cx=4,cy=24,data_id=1000000)
        def choose(bs):
            return ts.flank(base(),{1:unit(7,11)},[1],{1:[(1,7,8)]},{},bs,
                            (15.5,1.5),(15.5,1.5))
        self.assertIsNone(choose([]))
        _,pt,uid=choose([b])
        self.assertEqual(uid,1)
        self.assertEqual(pt[0],.5)
        self.assertGreater(pt[1],18)
