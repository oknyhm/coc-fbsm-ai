"""Unit tests for P4.5-3: unified skills, remaining-time + Phoenix Revive, sim-vs-live parity, single-point noise."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.sim.battle_state import (
    ARCHER_QUEEN_ID,
    BARBARIAN_KING_ID,
    DRAGON_DUKE_ID,
    GRAND_WARDEN_ID,
    BattleState,
    UnitSnapshot,
)
from src.sim.noise_model import NOISE_PROFILES, ExecutionNoiseInjector
from src.skills import (
    DEFAULT_GW_EMERGENCY_HP_RATIO,
    FINAL_WINDOW_REMAINING_TICKS,
    SKILL_PARITY_MATRIX,
    decide_emergency_recall,
    decide_redeploy_xy,
    decide_revive_cast,
)


class TestP45SkillsAndNoise(unittest.TestCase):
    def test_revive_exact_30s_boundary_before_and_after_one_tick(self) -> None:
        # first_deploy_tick=400 -> battle_deadline_tick = 11650
        # 30.000s remaining = 1875 ticks -> boundary tick = 11650 - 1875 = 9775!
        deadline = 400 + 11250
        t_boundary = deadline - FINAL_WINDOW_REMAINING_TICKS  # exact 30.000s remaining
        down_aq_only = {ARCHER_QUEEN_ID: (9000, (20.0, 20.0))}

        # 1 tick BEFORE boundary (remaining = 1876 ticks = 30.016s > 30s): AQ MUST NOT be revived!
        self.assertIsNone(
            decide_revive_cast(
                t_boundary - 1,
                battle_deadline_tick=deadline,
                down_heroes=down_aq_only,
                revives_remaining=1,
            )
        )
        # At EXACT boundary (remaining = 1875 ticks = 30.000s <= 30s): AQ MUST be revived!
        dec_at = decide_revive_cast(
            t_boundary,
            battle_deadline_tick=deadline,
            down_heroes=down_aq_only,
            revives_remaining=1,
        )
        self.assertIsNotNone(dec_at)
        assert dec_at is not None
        self.assertEqual(dec_at.hero_id, ARCHER_QUEEN_ID)
        self.assertAlmostEqual(dec_at.remaining_s, 30.0, places=3)

        # 1 tick AFTER boundary (remaining = 1874 ticks = 29.984s): AQ revived too!
        dec_after = decide_revive_cast(
            t_boundary + 1,
            battle_deadline_tick=deadline,
            down_heroes=down_aq_only,
            revives_remaining=1,
        )
        self.assertIsNotNone(dec_after)
        assert dec_after is not None
        self.assertEqual(dec_after.hero_id, ARCHER_QUEEN_ID)

    def test_revive_phoenix_active_and_multi_hero_ko_priority(self) -> None:
        deadline = 11250
        # Before final 30s (t=6000, remaining=84s): DD down, but Phoenix active -> MUST WAIT!
        down_dd = {DRAGON_DUKE_ID: (5900, (25.0, 25.0)), ARCHER_QUEEN_ID: (5800, (15.0, 15.0))}
        self.assertIsNone(
            decide_revive_cast(
                6000,
                battle_deadline_tick=deadline,
                down_heroes=down_dd,
                revives_remaining=1,
                phoenix_active_heroes={DRAGON_DUKE_ID},
            )
        )
        # Once Phoenix ends: DD immediately revived!
        dec_dd = decide_revive_cast(
            6000,
            battle_deadline_tick=deadline,
            down_heroes=down_dd,
            revives_remaining=1,
            phoenix_active_heroes=frozenset(),
        )
        self.assertIsNotNone(dec_dd)
        assert dec_dd is not None
        self.assertEqual(dec_dd.hero_id, DRAGON_DUKE_ID)

        # Inside final 30s (t=10000, remaining=20s): multi-hero KO -> strictly DD > AQ > BK > GW!
        all_down = {
            GRAND_WARDEN_ID: (9500, (5.0, 5.0)),
            BARBARIAN_KING_ID: (9600, (10.0, 10.0)),
            ARCHER_QUEEN_ID: (9700, (15.0, 15.0)),
            DRAGON_DUKE_ID: (9800, (20.0, 20.0)),
        }
        # While Phoenix is active reserve the spell even in the last 30s.
        dec_aq = decide_revive_cast(
            10000,
            battle_deadline_tick=deadline,
            down_heroes=all_down,
            revives_remaining=1,
            phoenix_active_heroes={DRAGON_DUKE_ID},
        )
        self.assertIsNone(dec_aq)

        # Remove DD & AQ -> BK beats GW
        bk_gw = {GRAND_WARDEN_ID: (9500, (5.0, 5.0)), BARBARIAN_KING_ID: (9600, (10.0, 10.0))}
        dec_bk = decide_revive_cast(10000, battle_deadline_tick=deadline, down_heroes=bk_gw, revives_remaining=1)
        assert dec_bk is not None
        self.assertEqual(dec_bk.hero_id, BARBARIAN_KING_ID)

    def test_unified_recall_pre_fireball_guard_and_safe_corner_redeploy(self) -> None:
        # GW at 11% HP (<= unified 12% threshold) BEFORE Fireball -> MUST NOT emergency-recall!
        st_pre_fb = BattleState(
            tick=1000,
            gw=UnitSnapshot(GRAND_WARDEN_ID, 40.0, 10.0, 0.11, True),
            gw_seen_alive=True,
            last_healer_centroid_tiles=(43.0, 8.0),
        )
        self.assertIsNone(
            decide_emergency_recall(st_pre_fb, gw_emergency_hp_ratio=DEFAULT_GW_EMERGENCY_HP_RATIO, fireball_done=False)
        )
        # Same snapshot AFTER Fireball -> MUST emergency-recall GW + Healers (healer_only=False)!
        dec_post_fb = decide_emergency_recall(
            st_pre_fb, gw_emergency_hp_ratio=DEFAULT_GW_EMERGENCY_HP_RATIO, fireball_done=True
        )
        self.assertIsNotNone(dec_post_fb)
        assert dec_post_fb is not None
        self.assertEqual(dec_post_fb.reason, "gw_low_hp")
        self.assertFalse(dec_post_fb.healer_only)

        # Redeploy when GW survived MUST go to safe corner (planned_redeploy), NOT live AQ!
        st_with_aq = BattleState(
            tick=5000,
            gw_seen_alive=True,
            aq=UnitSnapshot(ARCHER_QUEEN_ID, 25.0, 5.0, 0.9, True),
        )
        rd_gw = decide_redeploy_xy(st_with_aq, healer_only=False, planned_redeploy_tile_xy=(1.5, 48.5), prefer_live_aq=False)
        assert rd_gw is not None
        self.assertEqual(rd_gw.mode, "planned_redeploy")
        self.assertEqual(rd_gw.redeploy_tile_xy, (1.5, 48.5))

        # Parity matrix explicitly tracks all 5 skill groups
        self.assertIn("recall_emergency_and_anchor", SKILL_PARITY_MATRIX)
        self.assertTrue(SKILL_PARITY_MATRIX["recall_emergency_and_anchor"]["closed_loop_sim"])
        self.assertTrue(SKILL_PARITY_MATRIX["recall_emergency_and_anchor"]["live_deployer"])

    def test_single_point_execution_noise_injector(self) -> None:
        inj = ExecutionNoiseInjector(NOISE_PROFILES["empirical"], seed=42)
        cmd = {"ct": 7495, "c": {"base": {"t": 5000}, "d": 26000035, "x": 15000, "y": 10000}}
        meta = inj.perturb_xy_in_place(cmd, 5000)
        self.assertEqual(meta["planned_xy_st"], [15000, 10000])
        self.assertEqual(meta["final_xy_st"], [cmd["c"]["x"], cmd["c"]["y"]])
        self.assertNotEqual(meta["dxy_st"], [0, 0])

        # Exact profile MUST apply zero perturbation
        inj_ex = ExecutionNoiseInjector(NOISE_PROFILES["exact"], seed=42)
        cmd2 = {"ct": 7495, "c": {"base": {"t": 5000}, "d": 26000035, "x": 15000, "y": 10000}}
        meta2 = inj_ex.perturb_xy_in_place(cmd2, 5000)
        self.assertEqual(meta2["dxy_st"], [0, 0])
        self.assertEqual(inj_ex.sample_tick_offset(), 0)


if __name__ == "__main__":
    unittest.main()
