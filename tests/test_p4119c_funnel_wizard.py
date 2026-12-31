"""Unit tests for P4.11.9c: Incumbent-Protected Finalist Seat + Dynamic Wizard Cleanup Skill."""
from __future__ import annotations

import math
import unittest

from src.planning.fast_search import inject_incumbent_finalist
from src.planning.macro_plan import BaseAnalysis, VisibleBuilding
from src.sim.battle_state import ARCHER_QUEEN_ID, GRAND_WARDEN_ID, UnitSnapshot
from src.sim.fireball_solver import DefenseBuilding
from src.skills.wizard_cleanup import classify_and_pick_wizard_cleanup


def _dummy_base(vis_buildings, defenses) -> BaseAnalysis:
    grid = [[(x <= 2 or x >= 47 or y <= 2 or y >= 47) for x in range(50)] for y in range(50)]
    return BaseAnalysis(
        defenses=tuple(defenses),
        visible_buildings=tuple(vis_buildings),
        th_xy=(25.0, 25.0),
        cc_xy=(25.0, 25.0),
        village_center_xy=(25.0, 25.0),
        deployable=tuple(tuple(r) for r in grid),
        fb_candidates=(),
    )


class TestIncumbentProtection(unittest.TestCase):
    def test_replaces_last_seat_without_expanding_budget(self) -> None:
        fins = [("p0", {}, "sig0", {}), ("p1", {}, "sig1", {}), ("p2", {}, "sig2", {})]
        inc = ("inc", {}, "sig_inc", {"op": "incumbent"})
        out = inject_incumbent_finalist(fins, inc, k_finalists=3)
        self.assertEqual(len(out), 3)
        self.assertEqual([x[2] for x in out], ["sig0", "sig1", "sig_inc"])

    def test_keeps_existing_incumbent_without_duplication(self) -> None:
        fins = [("p0", {}, "sig0", {}), ("inc", {}, "sig_inc", {}), ("p2", {}, "sig2", {})]
        inc = ("inc", {}, "sig_inc", {"op": "incumbent"})
        out = inject_incumbent_finalist(fins, inc, k_finalists=3)
        self.assertEqual([x[2] for x in out], ["sig0", "sig_inc", "sig2"])


class TestDynamicWizardCleanup(unittest.TestCase):
    def test_picks_cat1_outer_undefended_and_skips_protected_or_hero_close(self) -> None:
        # b1: outer undefended Elixir Storage at (6, 6), far from heroes & defenses -> MUST pick!
        # b2: outer Gold Storage at (44, 6), guarded by live Mortar at (38, 6) (range 11t) -> MUST reject!
        # b3: outer Army Camp at (6, 44), right next to live AQ at (8, 42) -> MUST reject!
        b1 = VisibleBuilding(1000005, "Elixir Storage", 6.5, 6.5, 1.5, uid=101)
        b2 = VisibleBuilding(1000003, "Gold Storage", 44.5, 6.5, 1.5, uid=102)
        b3 = VisibleBuilding(1000000, "Army Camp", 6.5, 44.5, 2.0, uid=103)
        mortar = DefenseBuilding(uid=201, data_id=1000013, name="Mortar", x=37.0, y=5.0, width=3, height=3, hp=2000, max_hp=2000)
        base = _dummy_base([b1, b2, b3], [mortar])
        hp_map = {101: 3500, 102: 3500, 103: 1000, 201: 2000}
        heroes = {
            ARCHER_QUEEN_ID: UnitSnapshot(ARCHER_QUEEN_ID, 8.0, 42.0, 0.9, True),
            GRAND_WARDEN_ID: UnitSnapshot(GRAND_WARDEN_ID, 25.0, 25.0, 0.9, True),
        }

        # Too early (< 82s) -> None
        early = classify_and_pick_wizard_cleanup(
            now_tick=62 + 3000, first_dep_tick=62, wizards_left=2, base=base,
            live_all_bldg_hp=hp_map, alive_defenses=[mortar], alive_walls=[],
            live_heroes=heroes, live_enemies=[],
        )
        self.assertIsNone(early)

        # At 105s -> MUST pick b1 (Elixir Storage at 6.5, 6.5)!
        d1 = classify_and_pick_wizard_cleanup(
            now_tick=62 + int(105 * 62.5), first_dep_tick=62, wizards_left=2, base=base,
            live_all_bldg_hp=hp_map, alive_defenses=[mortar], alive_walls=[],
            live_heroes=heroes, live_enemies=[],
        )
        self.assertIsNotNone(d1)
        assert d1 is not None
        self.assertEqual(d1.target_uid, 101)
        self.assertEqual(d1.reason, "wiz_indep_cat1")
        self.assertLess(math.hypot(d1.drop_xy[0] - 6.5, d1.drop_xy[1] - 6.5), 4.5)

        # Wizard #2 when b1 still has 3500 HP (>=2200) and no other safe Cat1 exists -> doubles up cleanly!
        d2 = classify_and_pick_wizard_cleanup(
            now_tick=62 + int(108 * 62.5), first_dep_tick=62, wizards_left=1, base=base,
            live_all_bldg_hp=hp_map, alive_defenses=[mortar], alive_walls=[],
            live_heroes=heroes, live_enemies=[],
            prior_wizard_targets=[(101, (6.5, 6.5))],
        )
        self.assertIsNotNone(d2)
        assert d2 is not None
        self.assertEqual(d2.target_uid, 101)
        self.assertEqual(d2.reason, "wiz_double_high_hp")

        # Wizard #2 when b1 HP dropped to 1200 (<2200) and no other safe Cat1 exists -> HOLDS (no forced unsafe split!)
        hp_low = dict(hp_map)
        hp_low[101] = 1200
        d2_hold = classify_and_pick_wizard_cleanup(
            now_tick=62 + int(112 * 62.5), first_dep_tick=62, wizards_left=1, base=base,
            live_all_bldg_hp=hp_low, alive_defenses=[mortar], alive_walls=[],
            live_heroes=heroes, live_enemies=[],
            prior_wizard_targets=[(101, (6.5, 6.5))],
        )
        self.assertIsNone(d2_hold)


if __name__ == "__main__":
    unittest.main()
