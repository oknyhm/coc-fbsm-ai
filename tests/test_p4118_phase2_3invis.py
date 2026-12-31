"""Unit tests for P4.11.8 Phase 2: 3-Invis Ultra-Deep Fireball, Human Long-Walk, and Smasher Counterplay."""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import unittest

from src.planning.macro_plan import (
    INVIS_SPELL_ID,
    analyze_base,
    compile_macro_plan,
)
from src.planning.macro_search import generate_initial_macro_plans, mutate_macro_plan
from src.sim.battle_state import ARCHER_QUEEN_ID, BARBARIAN_KING_ID, GRAND_WARDEN_ID, UnitSnapshot
from src.sim.closed_loop_sim import ClosedLoopConfig
from src.sim.fireball_solver import INVIS_RADIUS, DefenseBuilding, solve_invisibility_for_target
from src.sim.garrison import CASTLES, CASTLE_WEIGHTS, GUARDIANS, LEGACY_CASTLE_WEIGHTS, RANK_WEIGHTS, configure_defense, detect_guardian
from src.skills.review_tactics import SMASHER, decide_smasher_counterplay
from src.skills.support_spells import FREEZE_SPELL_ID, POISON_SPELL_ID, TOTEM_SPELL_ID


def _bldg(uid: int, did: int, name: str, cx: float, cy: float, w: int = 3) -> DefenseBuilding:
    return DefenseBuilding(
        uid=uid,
        data_id=did,
        name=name,
        x=cx - 0.5 * w,
        y=cy - 0.5 * w,
        width=w,
        height=w,
        hp=2000,
        max_hp=2000,
    )


class TestThreeInvisSolver(unittest.TestCase):
    def test_three_invis_unlocks_deep_core_infeasible_with_two(self) -> None:
        """A 3-cluster blocker ring spread > 2*INVIS_RADIUS apart fails max_spells=2 and succeeds with max_spells=3."""
        gw_xy = (10.0, 10.0)
        target = _bldg(100, 1000077, "Monolith", 26.0, 26.0)
        # 3 separated blocker clusters all closer to GW (10,10) than Monolith (dist=22.63t),
        # spaced > 8.5 tiles apart so no 2 circles of radius 4.0t can cover all 3 without hitting Monolith!
        blockers = [
            _bldg(1, 1000009, "Archer Tower", 12.0, 23.5),
            _bldg(2, 1000009, "Archer Tower", 14.0, 22.5),
            _bldg(3, 1000008, "Cannon", 23.5, 12.0),
            _bldg(4, 1000008, "Cannon", 22.5, 14.0),
            _bldg(5, 1000012, "Air Defense", 18.5, 18.5),
        ]
        defs = [target, *blockers]
        sol2 = solve_invisibility_for_target(gw_xy, target, defs, max_spells=2)
        sol3 = solve_invisibility_for_target(gw_xy, target, defs, max_spells=3)
        self.assertFalse(sol2.feasible, f"Expected 2-Invis infeasible, got {sol2}")
        self.assertTrue(sol3.feasible, f"Expected 3-Invis feasible, got {sol3}")
        self.assertEqual(sol3.num_spells, 3)
        self.assertEqual(len(sol3.centers), 3)
        self.assertGreater(sol3.bottleneck_margin, 0.20)
        # Verify every blocker is strictly inside at least one Invis circle and target is strictly outside ALL 3!
        for b in blockers:
            self.assertLess(min(math.hypot(b.cx - cx, b.cy - cy) for cx, cy in sol3.centers), INVIS_RADIUS)
        for cx, cy in sol3.centers:
            self.assertGreater(math.hypot(target.cx - cx, target.cy - cy), INVIS_RADIUS)


class TestThreeInvisAndLongWalkSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        p = Path("datasets/replays/unstable/replay6_ts1798185911_sim.json")
        cls.doc = json.loads(p.read_text(encoding="utf-8"))
        cls.base = analyze_base(cls.doc["level"])

    def test_search_generates_3invis_and_long_walk_candidates(self) -> None:
        plans = generate_initial_macro_plans(
            self.doc, base_analysis=self.base, max_candidates=64, support_policy="gm_v3"
        )
        self.assertGreater(len(plans), 10)
        self.assertTrue(any(p.fb_invis_budget == 3 for p in plans), "Expected >=1 fb_invis_budget=3 candidate!")
        self.assertTrue(any(p.gw_walk_s >= 44.0 for p in plans), "Expected >=1 human-mined long-walk (>=44s) candidate!")

        # Compile a 3-Invis plan and verify <= 3 Invis total and clean pre-FB staggering
        p3_list = [p for p in plans if p.fb_invis_budget == 3]
        max_invis_compiled = 0
        for p3 in p3_list:
            cdoc = compile_macro_plan(p3, self.doc, base_analysis=self.base)
            invis_cmds = [e for e in cdoc["cmd"] if e["ct"] == 7495 and e["c"].get("d") == INVIS_SPELL_ID]
            fb_cmd = next(e for e in cdoc["cmd"] if e["ct"] == 7060 and e["c"].get("d") == GRAND_WARDEN_ID)
            self.assertLessEqual(len(invis_cmds), 3, f"Exceeded 3 Invis cap: {len(invis_cmds)}")
            for ic in invis_cmds:
                self.assertLess(int(ic["c"]["base"]["t"]), int(fb_cmd["c"]["base"]["t"]))
            max_invis_compiled = max(max_invis_compiled, len(invis_cmds))
        self.assertGreaterEqual(max_invis_compiled, 1)

    def test_mutation_supports_3invis_and_60s_walk(self) -> None:
        rng = random.Random(42)
        plans = generate_initial_macro_plans(
            self.doc, base_analysis=self.base, max_candidates=16, support_policy="gm_v3"
        )
        seen_3 = False
        max_walk = 0.0
        for idx in range(120):
            m = mutate_macro_plan(plans[0], self.base, rng, idx)
            if m.fb_invis_budget == 3:
                seen_3 = True
            max_walk = max(max_walk, m.gw_walk_s)
        self.assertTrue(seen_3, "Mutation never reached fb_invis_budget=3")
        self.assertLessEqual(max_walk, 60.0)


class TestSmasherCounterplay(unittest.TestCase):
    def _hero(self, hid: int, x: float, y: float, hp_ratio: float = 0.85) -> UnitSnapshot:
        return UnitSnapshot(
            data_id=hid,
            tile_x=x,
            tile_y=y,
            hp_ratio=hp_ratio,
            alive=True,
        )

    def test_post_th_enraged_smasher_uses_lateral_totem_then_poison_then_freeze(self) -> None:
        heroes = {
            ARCHER_QUEEN_ID: self._hero(ARCHER_QUEEN_ID, 25.0, 25.0, 0.80),
            BARBARIAN_KING_ID: self._hero(BARBARIAN_KING_ID, 24.0, 25.5, 0.85),
        }
        enemies = [(SMASHER, 22.0, 25.0, 12345)]

        # 1. Enraged post-TH with Totem available -> lateral Totem decoy first!
        d1 = decide_smasher_counterplay(
            heroes, enemies, th_destroyed=True, poison_left=1, totem_left=1, freeze_left=1
        )
        self.assertIsNotNone(d1)
        assert d1 is not None
        self.assertEqual(d1[0], TOTEM_SPELL_ID)
        self.assertEqual(d1[2], "smasher_enraged_totem")
        # Verify lateral offset (not directly on top of AQ at (25, 25))
        self.assertGreater(math.hypot(d1[1][0] - 25.0, d1[1][1] - 25.0), 1.0)

        # 2. Totem spent, Poison available -> Poison Smasher!
        d2 = decide_smasher_counterplay(
            heroes, enemies, th_destroyed=True, poison_left=1, totem_left=0, freeze_left=1
        )
        self.assertIsNotNone(d2)
        assert d2 is not None
        self.assertEqual(d2[0], POISON_SPELL_ID)
        self.assertEqual(d2[2], "smasher_enraged_poison")

        # 3. Totem & Poison spent, hero still healthy (0.80) -> save Freeze!
        d3_healthy = decide_smasher_counterplay(
            heroes,
            enemies,
            th_destroyed=True,
            poison_left=0,
            totem_left=0,
            freeze_left=1,
            smasher_already_poisoned=True,
        )
        self.assertIsNone(d3_healthy)

        # 4. Totem & Poison spent, hero drops to 0.65 HP right next to enraged Smasher -> emergency Freeze!
        heroes_low = {ARCHER_QUEEN_ID: self._hero(ARCHER_QUEEN_ID, 25.0, 25.0, 0.65)}
        d4_freeze = decide_smasher_counterplay(
            heroes_low,
            enemies,
            th_destroyed=True,
            poison_left=0,
            totem_left=0,
            freeze_left=1,
            smasher_already_poisoned=True,
        )
        self.assertIsNotNone(d4_freeze)
        assert d4_freeze is not None
        self.assertEqual(d4_freeze[0], FREEZE_SPELL_ID)
        self.assertEqual(d4_freeze[2], "smasher_enraged_freeze")

    def test_pre_th_smasher_poisons_close_engagement_and_ignores_distant(self) -> None:
        heroes = {ARCHER_QUEEN_ID: self._hero(ARCHER_QUEEN_ID, 25.0, 25.0, 0.90)}
        # Distant idle Smasher -> None
        self.assertIsNone(
            decide_smasher_counterplay(
                heroes, [(SMASHER, 40.0, 40.0, 0)], th_destroyed=False, poison_left=1, totem_left=1, freeze_left=1
            )
        )
        # Close pre-TH Smasher -> Poison (saves Totem for post-TH enrage!)
        d = decide_smasher_counterplay(
            heroes, [(SMASHER, 21.0, 25.0, 99)], th_destroyed=False, poison_left=1, totem_left=1, freeze_left=1
        )
        self.assertIsNotNone(d)
        assert d is not None
        self.assertEqual(d[0], POISON_SPELL_ID)
        self.assertEqual(d[2], "smasher_push_poison")


class TestGuardianGating(unittest.TestCase):
    def test_detect_guardian_reads_altar_from_level_and_doc(self) -> None:
        base_doc = {
            "level": {"buildings": [{"data": 1000105, "m_currentGuardians_0": GUARDIANS["logger"]}]},
            "defender": {"alliance_units": []},
        }
        self.assertEqual(detect_guardian(base_doc), "logger")
        self.assertEqual(detect_guardian(base_doc["level"]), "logger")

        sm_doc = configure_defense(base_doc, guardian="smasher")
        self.assertEqual(detect_guardian(sm_doc), "smasher")
        ls_doc = configure_defense(base_doc, guardian="longshot")
        self.assertEqual(detect_guardian(ls_doc), "longshot")
        self.assertEqual(detect_guardian({"buildings": []}), "unknown")

    def test_castle_priority_order_places_ice2_golem_third(self) -> None:
        self.assertEqual(
            list(CASTLES.keys()),
            [
                "ice2_hunters5",
                "ice4",
                "ice2_golem",
                "hunters6_archers6_furnace",
                "furnace_ice2_hunters2",
                "hunters_furnace",
            ],
        )
        self.assertEqual(RANK_WEIGHTS, (6, 5, 4, 3, 2, 1))
        self.assertEqual(dict(zip(CASTLES.keys(), RANK_WEIGHTS))["ice2_golem"], 4)
        self.assertEqual(CASTLE_WEIGHTS["ice2_golem"], 4)
        self.assertEqual(LEGACY_CASTLE_WEIGHTS["ice2_golem"], 1)
        self.assertEqual(set(CASTLE_WEIGHTS.keys()), set(LEGACY_CASTLE_WEIGHTS.keys()))

    def test_gate_aq_wb_by_guardian_defaults_false_for_backward_compat(self) -> None:
        cfg = ClosedLoopConfig()
        self.assertFalse(cfg.gate_aq_wb_by_guardian)
        self.assertFalse(cfg.enable_aq_wall_breakers)
        self.assertFalse(cfg.enable_smasher_counterplay)


if __name__ == "__main__":
    unittest.main()
