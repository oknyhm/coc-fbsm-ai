import copy
import unittest
from contextlib import contextmanager
from types import SimpleNamespace as Obj
from src.skills import garrison_budget as g
from src.sim.closed_loop_sim import ClosedLoopConfig, run_closed_loop_sim


class _FakeSession:
    """Minimal scripted fake native session for closed-loop FF/Furnace gating tests."""

    def __init__(self, enemy_schedule):
        self.enemy_schedule = enemy_schedule
        self.tick = 0
        self.cmds = []

    def live_step(self, until, commands=None, buildings=False, actors=False,
                  actor_visuals=False, spells=False):
        if commands:
            self.cmds.extend(copy.deepcopy(commands))
        self.tick = until
        enemies = self.enemy_schedule(until)
        af_rows = []
        avf_rows = []
        for aid, did, tx, ty, hp, team, target in enemies:
            af_rows.append([aid, did, int(round(tx * 512)), int(round(ty * 512)), hp, max(hp, 1000)])
            avf_rows.append([aid, team, 0, 0, 0, target])
        return {
            "tick": until,
            "stars": 0,
            "destruction": 0,
            "endTick": until,
            "ended": until >= 4000,
            "commandApplied": [True] * len(commands or ()),
            "actorFrame": [until, af_rows] if actors else None,
            "actorVisualFrame": [until, avf_rows] if actors else None,
            "spellFrames": [],
        }

    def close(self):
        pass


class _FakePool:
    def __init__(self, enemy_schedule):
        self.enemy_schedule = enemy_schedule
        self.last_session = None

    @contextmanager
    def session(self, doc):
        self.last_session = _FakeSession(self.enemy_schedule)
        yield self.last_session


def _minimal_doc(ff_tick=400, poison_cnt=1):
    return {
        "level": {"buildings": []},
        "attacker": {
            "units": [{"id": g.FLINGER, "cnt": 1}],
            "spells": [{"id": g.POISON_SPELL_ID, "cnt": poison_cnt}] if poison_cnt else [],
        },
        "defender": {},
        "cmd": [
            {"ct": 7962, "c": {"base": {"t": ff_tick}, "d": g.FLINGER, "x": 10 * 512, "y": 10 * 512}},
        ],
        "end_tick": 4000,
    }


class GarrisonBudgetTest(unittest.TestCase):
    def test_flying_fireball_is_not_a_blanket_cooldown(self):
        self.assertTrue(g.wait_for_impact(505,470,1,0))
        self.assertFalse(g.wait_for_impact(590,470,1,0))
        self.assertFalse(g.wait_for_impact(505,470,.48,.29))
        self.assertFalse(g.wait_for_impact(186,None,1,0))

    def test_light_survivors_and_heavy_wave(self):
        gw=Obj(hp_ratio=.99)
        tracks=[(g.HUNTER,4,4,7,.04)]*2
        self.assertEqual(g.allocate(700,gw,0,470,tracks,-1),"light_wave")
        self.assertIsNone(g.allocate(700,gw,0,470,tracks*2,-1))
        self.assertIsNone(g.allocate(700,gw,.3,470,tracks,-1))
        self.assertIsNone(g.allocate(700,gw,0,470,tracks+[(g.OVEN,6,1,5,0)],-1))

    def test_landing_only_when_clear(self):
        base=Obj(hero_flag_xys=[],th_xy=(25,25),defenses=[])
        self.assertTrue(g.safe_landing((.5,25),base,[]))
        self.assertFalse(g.safe_landing((.5,25),base,[(g.HUNTER,7,25,-1)]))
        base.defenses=[Obj(hidden=False,data_id=1000027,cx=9,cy=25)]
        self.assertFalse(g.safe_landing((.5,25),base,[]))

    def test_screen_hides_warden_only(self):
        from math import dist
        w=(28,49.5)
        hunters=[(28,42),(26,41),(26,42)]
        oven=(24.5,48.5)
        center,pt=g.screen_geometry(w,hunters,[oven],[(31.5,48.5),(24.5,48.5)])
        self.assertLess(dist(w,center),4)
        for xy in [pt,oven,*hunters]:
            self.assertGreater(dist(center,xy),4)
        self.assertIsNone(g.screen_geometry(w,hunters,[w],[(31.5,48.5)]))

    def test_map_wide_furnace_and_spirit_detection(self):
        # Friendly furnace (4000150) & friendly spirit (4000149) do NOT block FF
        self.assertFalse(g.has_enemy_furnace_or_spirits([(g.FURNACE, 40, 40, -1), (4000149, 41, 41, -1)]))
        # Defending furnace (4000151) or enemy firemite (4000152) ANYWHERE on the map blocks FF
        self.assertTrue(g.has_enemy_furnace_or_spirits([(g.OVEN, 48, 48, -1)]))
        self.assertTrue(g.has_enemy_furnace_or_spirits([(g.SPIRIT, 49, 49, 101)]))

    def test_poison_furnace_before_flinger_targets_uncovered_body_only(self):
        # Only spirits or friendly furnace -> no poison target
        self.assertIsNone(g.poison_furnace_before_flinger([(g.SPIRIT, 13, 14, 101), (g.FURNACE, 12, 12, -1)]))
        # Uncovered defending furnace anywhere on map -> poison directly on body
        dec = g.poison_furnace_before_flinger([(g.OVEN, 42, 40, -1), (g.SPIRIT, 13, 14, 101)], ref_xy=(10, 10))
        self.assertIsNotNone(dec)
        self.assertEqual(dec.spell_id, g.POISON_SPELL_ID)
        self.assertEqual(dec.cast_tile_xy, (42, 40))
        self.assertEqual(dec.reason, "gw_poison_flinger_furnace")
        # Already covered by an active Poison zone -> do NOT double-poison
        cover = [(1200, (42, 40), 3.75)]
        self.assertIsNone(g.poison_furnace_before_flinger([(g.OVEN, 42, 40, -1)], cover=cover, now=200))

    def test_closed_loop_holds_ff_until_oven_and_spirits_clear_and_poisons_oven(self):
        # Enemy Furnace alive t in [200, 600); enemy Firemites alive t in [260, 820) even far from FF (40, 40)!
        def schedule(t):
            rows = []
            if 200 <= t < 600:
                rows.append((9001, g.OVEN, 40.0, 40.0, 150000.0, 1, -1))
            if 260 <= t < 820:
                rows.append((9002, g.SPIRIT, 38.0, 38.0, 30000.0, 1, -1))
            return rows

        pool = _FakePool(schedule)
        cfg = ClosedLoopConfig(
            enable_fireball=False,
            enable_recall=False,
            enable_revive=False,
            enable_support_spells=True,
            enable_ff_gate=False,
            enable_jit_aq_reaim=False,
            enable_gw_protection=False,
            enable_garrison_intercept=True,
            avoid_flinger_spirits=True,
        )
        res = run_closed_loop_sim(pool, _minimal_doc(ff_tick=400, poison_cnt=1), cfg=cfg)
        events = res["closed_loop_events"]
        cmds = pool.last_session.cmds

        # 1. Poison was cast proactively on the enemy Furnace at (40, 40) before FF deployed
        poison_cmds = [c for c in cmds if c["ct"] == 7495 and c["c"].get("d") == g.POISON_SPELL_ID]
        self.assertEqual(len(poison_cmds), 1)
        self.assertAlmostEqual(poison_cmds[0]["c"]["x"] / 512.0, 40.0, delta=0.1)
        self.assertAlmostEqual(poison_cmds[0]["c"]["y"] / 512.0, 40.0, delta=0.1)

        # 2. FF was HELD at t=400 and ONLY deployed once BOTH OVEN (<600) AND SPIRIT (<820) cleared!
        ff_cmds = [c for c in cmds if c["ct"] == 7962 and c["c"].get("d") == g.FLINGER]
        self.assertEqual(len(ff_cmds), 1)
        self.assertGreaterEqual(ff_cmds[0]["c"]["base"]["t"], 820)
        ev_names = [e["event"] for e in events]
        self.assertIn("ff_hold_furnace_spirits", ev_names)
        self.assertIn("ff_release_furnace_clear", ev_names)

    def test_closed_loop_does_not_waste_poison_after_ff_already_deployed(self):
        # FF deploys cleanly at t=100 while map is clear; enemy Furnace & Firemites only appear AFTER at t=300 locking FF!
        def schedule(t):
            rows = []
            if t >= 100:
                rows.append((5001, g.FLINGER, 10.0, 10.0, 200000.0, 0, -1))
            if 300 <= t < 900:
                rows.append((9001, g.OVEN, 18.0, 10.0, 150000.0, 1, -1))
                rows.append((9002, g.SPIRIT, 12.0, 10.0, 30000.0, 1, 5001))
            return rows

        pool = _FakePool(schedule)
        cfg = ClosedLoopConfig(
            enable_fireball=False,
            enable_recall=False,
            enable_revive=False,
            enable_support_spells=True,
            enable_ff_gate=False,
            enable_jit_aq_reaim=False,
            enable_gw_protection=False,
            enable_garrison_intercept=True,
            avoid_flinger_spirits=True,
        )
        res = run_closed_loop_sim(pool, _minimal_doc(ff_tick=100, poison_cnt=1), cfg=cfg)
        cmds = pool.last_session.cmds
        poison_cmds = [c for c in cmds if c["ct"] == 7495 and c["c"].get("d") == g.POISON_SPELL_ID]
        self.assertEqual(len(poison_cmds), 0, "Must NOT waste Poison once FF is already deployed and locked by Firemites!")
        ff_cmds = [c for c in cmds if c["ct"] == 7962 and c["c"].get("d") == g.FLINGER]
        self.assertEqual(len(ff_cmds), 1)
        self.assertEqual(ff_cmds[0]["c"]["base"]["t"], 100)

    def test_closed_loop_waits_for_imminent_fireball_before_pre_ff_poison(self):
        # Furnace appears at t=360, FF planned at t=400, Fireball planned at t=470 ->
        # Fireball clears Furnace by t=540 so pre-FF Poison is NOT wasted before Fireball!
        def schedule(t):
            rows = []
            if 360 <= t < 540:
                rows.append((9001, g.OVEN, 25.0, 25.0, 150000.0, 1, -1))
            return rows

        doc = _minimal_doc(ff_tick=400, poison_cnt=1)
        doc["cmd"].append({"ct": 7060, "c": {"base": {"t": 470}, "d": 28000002}})
        doc["cmd"].sort(key=lambda e: e["c"]["base"]["t"])

        pool = _FakePool(schedule)
        cfg = ClosedLoopConfig(
            enable_fireball=True,
            enable_recall=False,
            enable_revive=False,
            enable_support_spells=True,
            enable_ff_gate=False,
            enable_jit_aq_reaim=False,
            enable_gw_protection=False,
            enable_garrison_intercept=True,
            avoid_flinger_spirits=True,
        )
        res = run_closed_loop_sim(pool, doc, cfg=cfg)
        cmds = pool.last_session.cmds
        poison_cmds = [c for c in cmds if c["ct"] == 7495 and c["c"].get("d") == g.POISON_SPELL_ID]
        self.assertEqual(len(poison_cmds), 0, "Must NOT steal Poison right before an imminent Fireball!")
        ff_cmds = [c for c in cmds if c["ct"] == 7962 and c["c"].get("d") == g.FLINGER]
        self.assertEqual(len(ff_cmds), 1)
        self.assertGreaterEqual(ff_cmds[0]["c"]["base"]["t"], 540)
