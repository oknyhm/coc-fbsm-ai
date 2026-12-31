import unittest
from pathlib import Path

from src.sim.base_loader import training_castle, load_th19_layout_as_legend1_doc
from src.sim.garrison import CASTLES, RANK_WEIGHTS, GUARDIANS, configure_defense, castle_units
from src.sim.battle_state import UnitSnapshot, GRAND_WARDEN_ID
from src.skills.warden_intercept import WardenIntercept, OVEN, HUNTER
from src.skills.support_spells import FREEZE_SPELL_ID, POISON_SPELL_ID


class GarrisonTests(unittest.TestCase):
    def test_six_castles_and_seed(self):
        costs={4000058:15,4000082:6,4000150:18,4000001:1,4000013:30}
        self.assertEqual(len(CASTLES),6)
        for name in CASTLES:
            self.assertEqual(sum(costs[t["id"]]*t["cnt"] for t in castle_units(name)),60)
        self.assertTrue(all(a>b for a,b in zip(RANK_WEIGHTS,RANK_WEIGHTS[1:])))
        doc=dict(defender=dict(alliance_units=[]))
        self.assertEqual(training_castle(doc,seed=31),training_castle(doc,seed=31))
        self.assertEqual(training_castle(doc,seed=31,weights=[0,1,0,0,0,0])["defender"]["alliance_units"],
                         castle_units("ice4"))

    def test_defense_axes_independent(self):
        doc=load_th19_layout_as_legend1_doc(Path("layouts/th19-batch1/th19-atrasis-08.json"))
        other=configure_defense(doc,castle="hunters_furnace",guardian="longshot",variant="wizard")
        self.assertEqual(doc["defender"]["alliance_units"],castle_units("ice4"))
        self.assertEqual(other["attacker"],doc["attacker"])
        self.assertEqual(other["timestamp"],doc["timestamp"])
        b={x["data"]:x for x in other["level"]["buildings"]}
        self.assertEqual(b[1000105]["m_currentGuardians_0"],GUARDIANS["longshot"])
        self.assertEqual(set(b[1000001]["building_variant"].values()), {119000000})
        self.assertNotIn("m_currentGuardians_0",b[1000001])


class InterceptTests(unittest.TestCase):
    def setUp(self):
        self.w=UnitSnapshot(GRAND_WARDEN_ID,20,20,.82,True,(0,2))
        self.policy=WardenIntercept()

    def choose(self,rows,poison=True,freeze=True,t=80):
        self.policy.observe(t,self.w,42,rows)
        return self.policy.decide(t,self.w,poison,freeze)

    def test_target_and_approach(self):
        self.assertIsNone(self.choose([(1,HUNTER,24,20,41),(2,HUNTER,31,20,42)]))
        d=self.choose([(2,HUNTER,26,20,42)],t=100)
        self.assertEqual(d.spell_id,POISON_SPELL_ID)
        self.assertEqual(d.cast_tile_xy,(23.1,20))
        self.assertIsNone(self.policy.decide(112,self.w,True,True))

    def test_no_oven_hold_without_poison_and_no_premature_freeze(self):
        self.assertIsNone(self.choose([(1,OVEN,26,20,-1)],False))
        self.assertLess(self.policy.hold_until,80)
        self.policy.add_zone(POISON_SPELL_ID,10,(23,20))
        self.assertIsNone(self.choose([(1,HUNTER,23,20,42)],False,t=500))
        self.assertEqual(self.choose([(1,HUNTER,23,20,42)],False,t=950).spell_id,FREEZE_SPELL_ID)

    def test_freeze_near_or_attacking(self):
        h=[(1,HUNTER,23,20,42)]
        self.assertEqual(self.choose(h,False).spell_id,FREEZE_SPELL_ID)
        self.assertIsNone(self.choose(h,False,False))
        self.policy.add_zone(POISON_SPELL_ID,10,(23,20))
        self.assertIsNone(self.choose(h,False))
        self.assertEqual(self.choose([(1,HUNTER,17,20,42)],False).spell_id,FREEZE_SPELL_ID)

    def test_oven_body_not_spawn_or_decoy(self):
        self.assertIsNone(self.choose([(1,4000152,21,20,42),(2,4000001,20,20,42),(3,4000150,20,20,42)]))
        oven=(1,OVEN,26,20,-1)
        self.assertEqual(self.choose([oven,(2,HUNTER,24,20,42)]).cast_tile_xy,(26,20))
        self.assertIsNone(self.choose([oven],False))
        self.assertEqual(self.choose([oven,(3,HUNTER,16,20,42)]).reason,"gw_poison_hunters")

    def test_no_target_on_departing_or_absent_warden(self):
        self.assertIsNone(self.choose([(1,HUNTER,29,20,42)]))
        self.assertIsNone(self.choose([(1,HUNTER,29.4,20,42)],t=90))
        self.policy.observe(91,None,42,[(2,OVEN,23,20,-1)])
        self.assertIsNone(self.policy.decide(91,None,True,True))
