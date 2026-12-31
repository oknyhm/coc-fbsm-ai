import math
import unittest
from types import SimpleNamespace

from src.planning.macro_plan import VisibleBuilding, _firespitter_hits_point
from src.planning.route_value import Protection, route_factor
from src.skills.review_tactics import SMASHER, decide_smasher_counterplay, offset_warden_cloak


class RouteTests(unittest.TestCase):
    def test_monolith_cover_and_entry(self):
        b = VisibleBuilding(1000077, 'Monolith', 10, 26, 1.5)
        light = Protection(.35,0,0,0,0)
        covered = Protection(.35,1,3,2,3)
        def weight(prof, pt):
            return route_factor(b,prof,pt,(25,25),_firespitter_hits_point)
        self.assertLess(weight(light,(1,25)),weight(light,(49,25)))
        self.assertGreater(weight(covered,(1,25)),weight(light,(49,25)))
        self.assertGreater(Protection(.8,0,0,0,3).factor(),Protection(.8,0,0,0,0).factor())

    def test_firespitter_approach(self):
        def scale(angle):
            b=VisibleBuilding(1000089,'Firespitter',30,25,1.5,aim_angle=angle)
            return route_factor(b,Protection(.8,0,1,0,0),(1,25),(25,25),_firespitter_hits_point)
        self.assertLess(scale(0),scale(180))
        self.assertEqual(scale(None),scale(180))

    def test_offset_invis(self):
        gw = SimpleNamespace(tile_x=20,tile_y=20)
        enemy = (28000000,22,20,1)
        pt = offset_warden_cloak(gw,(20,20),[enemy])
        self.assertLess(math.dist(pt,(20,20)),3.3)
        self.assertGreater(math.dist(pt,(22,20)),4.5)
        self.assertEqual(offset_warden_cloak(gw,(20,20),[]),(20,20))

    def test_smasher_precontact(self):
        heroes={28000001:SimpleNamespace(tile_x=12,tile_y=10,alive=True,hp_ratio=.9)}
        def choose(x):
            return decide_smasher_counterplay(heroes,[(SMASHER,x,10,0)],False,
                poison_left=0,totem_left=1,freeze_left=0,early_decoy=True)
        self.assertIsNone(choose(24))
        _,pt,tag=choose(16)
        self.assertLess(math.dist(pt,(16,10)),1)
        self.assertEqual(tag,'smasher_precontact_totem')
