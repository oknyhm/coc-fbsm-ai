import unittest
from src.sim.noise_model import guard_action_ticks
from src.sim.base_loader import training_castle
from src.sim.battle_state import UnitSnapshot
from src.sim.fireball_solver import DefenseBuilding
from src.skills.revive import decide_revive_cast, revive_priority_for_remaining_ticks
from src.skills.support_spells import warden_can_survive_poison
from src.planning.macro_plan import (
    DEFENSE_VALUE_WEIGHTS,
    SNIPE_TARGET_WEIGHTS,
    HIGH_THREAT_BASE_IDS,
    BaseAnalysis,
    push_balloon_targets,
    _safe_furnace_tiles,
)


def cmds(*items):
    return [{"ct": ct, "c": {"d": d}} for ct, d in items]


class TestLaneSupport(unittest.TestCase):
    def test_all_heroes_and_independent_actions(self):
        for h in (28000000, 28000001, 28000002, 28000007):
            plan = cmds((7731, h), (7060, h), (7962, 4000053))
            self.assertEqual(guard_action_ticks(plan, [469, 468, 467]), [469, 479, 467])

    def test_precasts_dash_recall(self):
        plan = cmds(
            (7495, 26000035),
            (7731, 28000002),
            (7060, 28000002),
            (7731, 28000007),
            (7060, 28000007),
            (7495, 26000010),
            (7495, 26000010),
            (7495, 26000053),
            (7760, None),
        )
        self.assertEqual(
            guard_action_ticks(plan, [140, 100, 101, 200, 180, 191, 190, 300, 310]),
            [140, 100, 141, 200, 210, 211, 212, 300, 358],
        )

    def test_duke_boundary(self):
        self.assertEqual(revive_priority_for_remaining_ticks(1875, duke_hp_ratio=0.1499), (28000007,))
        self.assertIn(28000001, revive_priority_for_remaining_ticks(1875, duke_hp_ratio=0.15))
        self.assertIsNone(
            decide_revive_cast(
                10000, down_heroes={28000001: (20, (1, 1))}, revives_remaining=1, duke_hp_ratio=0.13
            )
        )

    def test_castle_training_only(self):
        d = {"defender": {"alliance_units": []}}
        costs = {4000058: 15, 4000013: 30, 4000082: 6, 4000150: 18}
        for scenario in ("ice4", "ice2_golem", "hunters_furnace"):
            troops = training_castle(d, seed=4, scenario=scenario)["defender"]["alliance_units"]
            self.assertEqual(sum(costs[r["id"]] * r["cnt"] for r in troops), 60)
        self.assertEqual(d["defender"]["alliance_units"], [])

    def test_oven_and_air_priority(self):
        grid = [[True] * 50 for _ in range(50)]
        cannon = DefenseBuilding(1, 1000085, "cannon", 4, 4, 3, 3)
        air = DefenseBuilding(2, 1000012, "air", 9, 5, 3, 3)
        base = BaseAnalysis(
            (air, cannon), (), (25, 25), (25, 25), (25, 25), grid, (), ((44, 44),), ((2.5, 5.5), (10.5, 1.5))
        )
        pts = _safe_furnace_tiles(base)
        self.assertNotIn((5.5, 5.5), pts)
        self.assertNotIn((48.5, 48.5), pts)
        self.assertIn((1.5, 47.5), pts)
        self.assertEqual(push_balloon_targets(base, base.defenses, (10, 7), (10, 7)), [(10.5, 1.5)])
        self.assertFalse(push_balloon_targets(base, [cannon], (10, 7), (10, 7)))

    def test_balloon_priority(self):
        from src.skills.lane_support import LaneSupport

        base = BaseAnalysis((), (), (25, 25), (25, 25), (25, 25), [], (), (), ((1.5, 1.5),))
        lane = LaneSupport(dict(center=(10, 1), blast=(20, 10)), base, {}, [], set())
        lane.balloons = 3
        air = DefenseBuilding(1, 1000012, "air", 10, 0, 3, 3)
        cannon = DefenseBuilding(2, 1000085, "cannon", 4, 0, 3, 3)
        mono = DefenseBuilding(3, 1000077, "mono", 12, 0, 3, 3)
        front = DefenseBuilding(4, 1000084, "archer", 6, 0, 3, 3)

        def choose(defenses, duke=True):
            return lane.pick_wave(defenses, {}, [(10, 5)], (10, 5), duke, allow_secondary=True)

        self.assertIsNone(choose([air, cannon]))
        self.assertIsNone(choose([air], False))
        self.assertEqual(choose([air])[2:], (2, "air_pair"))
        self.assertEqual(choose([mono, front])[2:], (1, "monolith_lure"))
        self.assertEqual(choose([mono])[3], "monolith_direct")
        self.assertIsNone(choose([front]))
        lane.walls = [(99, (8.75, 3.25))]
        lane.wall_cache.clear()
        self.assertEqual(choose([front])[3], "behind_wall")
        self.assertIsNone(lane.pick_wave([front], {99: 0}, [(10, 5)], (10, 5), True, allow_secondary=True))

    def test_no_air_wave_when_duke_cannot_return(self):
        from types import SimpleNamespace
        from src.skills.lane_support import LaneSupport

        base = BaseAnalysis((), (), (25,25), (25,25), (25,25), [], (), (), ((1.5,1.5),))
        lane = LaneSupport(dict(center=(10,1), blast=(20,10)), base,
                           {"units":[{"id":4000057,"cnt":4}]}, [], set())
        state = SimpleNamespace(hero_deploy_ticks={}, defenses=[DefenseBuilding(11,1000012,"air",10,0,3,3)])
        heroes = {28000001:UnitSnapshot(28000001,10,5,.95,True)}
        shots, events = [], []

        def schedule(t, command, *args, **kwargs):
            shots.append(command)

        lane.update(400,state,heroes,[],{},300,schedule,events,revives_left=0)
        self.assertFalse(shots)
        lane.update(600,state,heroes,[],{},300,schedule,events,revives_left=1)
        self.assertEqual(len(shots),2)
        self.assertEqual(events[0]["role"], "air_pair")
        self.assertFalse(events[0]["duke_alive"])
        lane.update(900,state,heroes,[],{},300,schedule,events,revives_left=1)
        self.assertEqual(len(shots),2)

    def test_station_and_poison(self):
        for w in (SNIPE_TARGET_WEIGHTS, DEFENSE_VALUE_WEIGHTS):
            self.assertEqual(w[1000097], w[1000089])
        self.assertIn(1000097, HIGH_THREAT_BASE_IDS)
        gw = UnitSnapshot(28000002, 10, 10, 0.8, True)
        self.assertTrue(warden_can_survive_poison(gw, [], 0.02))
        self.assertFalse(warden_can_survive_poison(gw, [], 0.25))
        self.assertFalse(
            warden_can_survive_poison(gw, [DefenseBuilding(3, 1000077, "mono", 10, 10, 3, 3)], 0)
        )
