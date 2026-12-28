"""Unit tests for all 9 tactical fixes requested after Clash Playground replay inspection."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.planning.macro_plan import (
    CLAN_CASTLE_ID,
    MAP_CENTER_XY,
    ROCKET_BALLOON_ID,
    VisibleBuilding,
    aim_giant_arrow_for_target,
    aim_rocket_backpack_for_target,
    analyze_base,
    compile_macro_plan,
    predict_dd_landing_xy,
    rank_flame_flinger_corners,
    solve_snipe_combos,
)
from src.planning.macro_search import generate_initial_macro_plans
from src.sim.battle_state import (
    ARCHER_QUEEN_ID,
    BARBARIAN_KING_ID,
    DRAGON_DUKE_ID,
    GRAND_WARDEN_ID,
    BattleState,
    UnitSnapshot,
)
from src.sim.fireball_solver import DefenseBuilding
from src.skills.fireball import decide_max_margin_invis
from src.skills.recall import decide_emergency_recall
from src.skills.support_spells import (
    TOTEM_SPELL_ID,
    decide_freeze_cast,
    decide_poison_cast,
    decide_totem_cast,
)


class TestP46TacticalFixes(unittest.TestCase):
    def setUp(self) -> None:
        self.doc_r4 = json.loads(
            (ROOT / "datasets/replays/unstable/replay4_ts1798120058_sim.json").read_text(encoding="utf-8")
        )
        self.base_r4 = analyze_base(self.doc_r4["level"])

    def test_1_lured_cc_priority_drops_sharply(self) -> None:
        from src.planning.macro_plan import _is_high_threat_snipe, _snipe_weight

        cc = VisibleBuilding(CLAN_CASTLE_ID, "Clan Castle", 25.0, 25.0, 2.0)
        self.assertEqual(_snipe_weight(cc, cc_lured=False), 13.0)
        self.assertTrue(_is_high_threat_snipe(cc, cc_lured=False))
        # Once lured, CC drops from 13.0 -> 1.0 and is NOT a high-threat target!
        self.assertEqual(_snipe_weight(cc, cc_lured=True), 1.0)
        self.assertFalse(_is_high_threat_snipe(cc, cc_lured=True))

    def test_2_poison_never_casts_early_only_on_hero_engagement(self) -> None:
        heroes = {
            ARCHER_QUEEN_ID: UnitSnapshot(ARCHER_QUEEN_ID, 25.0, 45.0, 1.0, True),
            DRAGON_DUKE_ID: UnitSnapshot(DRAGON_DUKE_ID, 24.0, 24.0, 1.0, True),
        }
        # Enemy Longshot (4000169) at (25, 25) — 20 tiles from AQ; DD is mid-dash (ignored)!
        far_enemies = [(4000169, 25.0, 25.0, 0), (28000001, 25.0, 30.0, 0)]
        self.assertIsNone(
            decide_poison_cast(
                heroes,
                far_enemies,
                friendly_hero_actor_ids={501000010},
                ignored_hero_ids={DRAGON_DUKE_ID},
            )
        )
        # Defending CC Ice Golem (4000069) even at 1 tile -> STILL ignored!
        self.assertIsNone(
            decide_poison_cast(
                heroes,
                [(4000069, 25.0, 44.0, 501000010)],
                friendly_hero_actor_ids={501000010},
            )
        )
        # Once Longshot (4000169) actively attacks AQ (target_id matches AQ actor id) -> CASTS Poison!
        dec = decide_poison_cast(
            heroes,
            [(4000169, 25.0, 39.0, 501000010)],
            friendly_hero_actor_ids={501000010},
            ignored_hero_ids={DRAGON_DUKE_ID},
        )
        self.assertIsNotNone(dec)
        assert dec is not None
        self.assertIn("poison_guardian_4000169", dec.reason)

    def test_3_aimed_giant_arrow_and_mapcenter_rocket_backpack_and_3hero_coadvance(self) -> None:
        mon = next(b for b in self.base_r4.visible_buildings if b.data_id == 1000077)
        # Giant Arrow aimed rays MUST have B_anchor strictly nearest and ray passing through Monolith!
        aq_cands = aim_giant_arrow_for_target((mon.cx, mon.cy), self.base_r4.visible_buildings, self.base_r4.deployable)
        self.assertGreater(len(aq_cands), 0)
        aq_pt, udir, anc = aq_cands[0]
        self.assertTrue(self.base_r4.deployable[int(aq_pt[1])][int(aq_pt[0])])
        # Perpendicular distance from Monolith center to Giant Arrow ray must be ~0!
        vx, vy = mon.cx - aq_pt[0], mon.cy - aq_pt[1]
        perp = abs(vx * udir[1] - vy * udir[0])
        self.assertLess(perp, 0.25)

        # Rocket Backpack ray MUST pass through MapCenter (25, 25) AND Monolith!
        dd_cands = aim_rocket_backpack_for_target((mon.cx, mon.cy), self.base_r4.deployable)
        self.assertGreater(len(dd_cands), 0)
        dd_pt, ddir = dd_cands[0]
        self.assertTrue(self.base_r4.deployable[int(dd_pt[1])][int(dd_pt[0])])
        mvx, mvy = mon.cx - dd_pt[0], mon.cy - dd_pt[1]
        self.assertLess(abs(mvx * ddir[1] - mvy * ddir[0]), 0.6)
        cvx, cvy = MAP_CENTER_XY[0] - dd_pt[0], MAP_CENTER_XY[1] - dd_pt[1]
        self.assertLess(abs(cvx * ddir[1] - cvy * ddir[0]), 0.1)

        # Solve snipe combos: DD's Rocket Backpack LANDING position MUST be right beside AQ (<= 9.0 tiles)
        # so DD, AQ, and BK all advance together on the SAME side!
        fb = self.base_r4.fb_candidates[0]
        ff = rank_flame_flinger_corners(self.base_r4, fb.gw_entry_xy, (fb.target_cx, fb.target_cy))[0]
        combos = solve_snipe_combos(self.base_r4, (fb.target_cx, fb.target_cy), fb.gw_entry_xy, ff.ff_xy, top_k=3)
        self.assertGreater(len(combos), 0)
        for sn in combos:
            dd_land = predict_dd_landing_xy(sn.dd_xy)
            d_land_aq = math.hypot(sn.aq_xy[0] - dd_land[0], sn.aq_xy[1] - dd_land[1])
            self.assertLessEqual(d_land_aq, 9.01, f"DD landing {dd_land} too far from AQ {sn.aq_xy}: {d_land_aq:.1f}t")

    def test_4_rocket_balloons_deploy_on_redline_not_far_border(self) -> None:
        plans = generate_initial_macro_plans(self.doc_r4, base_analysis=self.base_r4, max_candidates=6)
        cdoc = compile_macro_plan(plans[0], self.doc_r4, base_analysis=self.base_r4)
        rl_cmds = [e for e in cdoc["cmd"] if e.get("ct") == 7962 and e.get("c", {}).get("d") == ROCKET_BALLOON_ID]
        self.assertGreater(len(rl_cmds), 0)
        for e in rl_cmds:
            tx = e["c"]["x"] / 512.0
            ty = e["c"]["y"] / 512.0
            min_d = min(math.hypot(b.cx - tx, b.cy - ty) for b in self.base_r4.defenses)
            self.assertLessEqual(min_d, 10.5, f"Rocket Balloon dropped too far ({min_d:.1f}t) from nearest defense at ({tx:.1f},{ty:.1f})")

    def test_lane_policy_is_opt_in(self):
        opts = dict(base_analysis=self.base_r4, max_candidates=1)
        legacy = generate_initial_macro_plans(self.doc_r4, **opts)[0]
        lane = generate_initial_macro_plans(self.doc_r4, support_policy="lane_v2", **opts)[0]
        self.assertNotIn("_lane_support", compile_macro_plan(legacy, self.doc_r4, base_analysis=self.base_r4))
        doc = compile_macro_plan(lane, self.doc_r4, base_analysis=self.base_r4)
        self.assertIn("_lane_support", doc)
        self.assertEqual(lane.to_dict()["support_policy"],"lane_v2")

    def test_5_freeze_never_on_empty_ground(self) -> None:
        heroes = {ARCHER_QUEEN_ID: UnitSnapshot(ARCHER_QUEEN_ID, 20.0, 20.0, 0.65, True)}
        # Two alive defenses 5.5t apart (centroid at (22, 22) has NO defense within 2.75t!)
        defs = [
            DefenseBuilding(1, 1000077, "Monolith", 18.0, 18.0, 3, 3, hp=5000, max_hp=5000),  # (19.5, 19.5)
            DefenseBuilding(2, 1000086, "Revenge Tower", 23.0, 23.0, 3, 3, hp=5000, max_hp=5000),  # (24.5, 24.5)
            DefenseBuilding(3, 1000014, "Clan Castle", 19.0, 19.0, 4, 4, hp=5000, max_hp=5000),  # CC ignored!
        ]
        dec = decide_freeze_cast(heroes, defs)
        self.assertIsNotNone(dec)
        assert dec is not None
        # Cast point MUST strictly cover at least 1 alive non-CC defense within <= 3.15 tiles!
        cx, cy = dec.cast_tile_xy
        d_live = min(math.hypot(b.cx - cx, b.cy - cy) for b in defs[:2])
        self.assertLessEqual(d_live, 3.15)
        # All dead -> MUST return None!
        dead_defs = [DefenseBuilding(1, 1000077, "Monolith", 18.0, 18.0, 3, 3, hp=0, max_hp=5000)]
        self.assertIsNone(decide_freeze_cast(heroes, dead_defs))

    def test_6_invis_cancels_unused_slots_when_zero_blockers_remain(self) -> None:
        # Target is already the closest alive defense (outer blocker already died!) -> 0 Invis needed!
        target = DefenseBuilding(10, 1000077, "Monolith", 15.0, 15.0, 3, 3, hp=5000, max_hp=5000)
        dead_outer = DefenseBuilding(11, 1000008, "Cannon", 10.0, 10.0, 3, 3, hp=0, max_hp=2000)
        dec = decide_max_margin_invis(
            (8.0, 8.0),
            (0.0, 0.0),
            target,
            [target, dead_outer],
            [(11.5, 11.5), (12.0, 9.0)],
        )
        self.assertTrue(dec.applied)
        self.assertEqual(len(dec.centers), 0)
        self.assertEqual(len(dec.matched_indices), 0)

    def test_7_healer_low_total_hp_triggers_joint_gw_and_healer_recall(self) -> None:
        # GW is still healthy (85% HP!), Fireball is done, but 3 of 5 Healers died -> total HP ratio = 0.40 <= 0.52!
        st = BattleState(
            tick=4500,
            gw=UnitSnapshot(GRAND_WARDEN_ID, 20.0, 20.0, 0.85, True),
            gw_seen_alive=True,
            healers=((22.0, 18.0), (22.5, 18.5)),
            healer_hp_ratios=(1.0, 1.0),
            max_healers_seen=5,
        )
        self.assertAlmostEqual(st.healer_total_hp_ratio, 0.40, places=3)
        # Before Fireball -> guarded (None)
        self.assertIsNone(decide_emergency_recall(st, fireball_done=False))
        # After Fireball -> IMMEDIATELY recalls BOTH GW and Healers together (healer_only=False)!
        dec = decide_emergency_recall(st, fireball_done=True)
        self.assertIsNotNone(dec)
        assert dec is not None
        self.assertEqual(dec.reason, "healers_low_total_hp")
        self.assertFalse(dec.healer_only)

    def test_8_totem_spell_tanks_in_front_of_live_threat_defenses(self) -> None:
        heroes = {ARCHER_QUEEN_ID: UnitSnapshot(ARCHER_QUEEN_ID, 20.0, 28.0, 0.72, True)}
        defs = [
            DefenseBuilding(1, 1000077, "Monolith", 18.5, 20.5, 3, 3, hp=5000, max_hp=5000),  # (20, 22)
            DefenseBuilding(2, 1000086, "Revenge Tower", 21.5, 20.5, 3, 3, hp=5000, max_hp=5000),  # (23, 22)
        ]
        dec = decide_totem_cast(heroes, defs)
        self.assertIsNotNone(dec)
        assert dec is not None
        self.assertEqual(dec.spell_id, TOTEM_SPELL_ID)
        # Cast point MUST sit between the Monolith (20, 22) and AQ (20, 28) within 4.6t stun radius!
        cx, cy = dec.cast_tile_xy
        self.assertGreater(cy, 22.0)
        self.assertLess(cy, 28.0)
        self.assertLessEqual(math.hypot(cx - 20.0, cy - 22.0), 4.6)
        # Full-HP hero -> holds Totem Spell!
        full_h = {ARCHER_QUEEN_ID: UnitSnapshot(ARCHER_QUEEN_ID, 20.0, 28.0, 1.0, True)}
        self.assertIsNone(decide_totem_cast(full_h, defs))


if __name__ == "__main__":
    unittest.main()
