"""Unit tests verifying all 7 P4.8 live-video tactical fixes."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

from src.planning.macro_plan import (
    analyze_base,
    rank_flame_flinger_corners,
    solve_snipe_combos,
)
from src.sim.battle_state import (
    ARCHER_QUEEN_ID,
    GRAND_WARDEN_ID,
    BattleState,
    UnitSnapshot,
)
from src.sim.fireball_solver import DefenseBuilding
from src.skills.gw_protection import (
    HEADHUNTER_ID,
    ROCKET_LOON_ID,
    SUPER_MINION_ID,
    decide_gw_protection,
)
from src.skills.recall import (
    DEFAULT_GW_EMERGENCY_HP_RATIO,
    decide_emergency_recall,
    decide_redeploy_xy,
)
from src.skills.revive import (
    FINAL_WINDOW_REMAINING_TICKS,
    decide_revive_cast,
    revive_priority_for_remaining_ticks,
)

ROOT = Path(__file__).resolve().parents[1]


class TestP48LiveFixes(unittest.TestCase):
    def test_1_gw_recall_threshold_and_dps_overload_trigger(self) -> None:
        self.assertGreaterEqual(DEFAULT_GW_EMERGENCY_HP_RATIO, 0.30)
        # 30% HP triggers immediate emergency Recall post-Fireball
        st_low = BattleState(
            tick=4000,
            gw=UnitSnapshot(GRAND_WARDEN_ID, 20.0, 10.0, 0.30, True),
            gw_seen_alive=True,
            healers=((18.0, 8.0), (18.5, 8.5)),
            max_healers_seen=5,
        )
        dec = decide_emergency_recall(st_low, fireball_done=True)
        self.assertIsNotNone(dec)
        assert dec is not None
        self.assertEqual(dec.reason, "gw_low_hp")
        self.assertFalse(dec.healer_only)

        # 48% HP with rapid 25% burst drop triggers gw_dps_overload!
        st_burst = BattleState(
            tick=4000,
            gw=UnitSnapshot(GRAND_WARDEN_ID, 20.0, 10.0, 0.48, True),
            gw_seen_alive=True,
            healers=((18.0, 8.0), (18.5, 8.5)),
            max_healers_seen=5,
        )
        dec_b = decide_emergency_recall(st_burst, fireball_done=True, gw_recent_hp_drop=0.25)
        self.assertIsNotNone(dec_b)
        assert dec_b is not None
        self.assertEqual(dec_b.reason, "gw_dps_overload")

    def test_2_healer_only_never_drops_in_empty_safe_corner(self) -> None:
        st = BattleState(
            tick=4200,
            gw=UnitSnapshot(GRAND_WARDEN_ID, 20.0, 10.0, 0.0, False),
            gw_seen_alive=True,
            aq=None,
            healers=((18.0, 8.0),),
        )
        rd = decide_redeploy_xy(
            st,
            healer_only=True,
            planned_redeploy_tile_xy=(1.5, 48.5),
            has_planned_aq=True,
            prefer_live_aq=False,
        )
        self.assertIsNotNone(rd)
        assert rd is not None
        self.assertEqual(rd.mode, "hold_for_aq")

    def test_3_never_revive_gw(self) -> None:
        prio_0h = revive_priority_for_remaining_ticks(FINAL_WINDOW_REMAINING_TICKS - 10, alive_healers=0)
        self.assertNotIn(GRAND_WARDEN_ID, prio_0h)
        prio_3h = revive_priority_for_remaining_ticks(FINAL_WINDOW_REMAINING_TICKS - 10, alive_healers=3)
        self.assertNotIn(GRAND_WARDEN_ID, prio_3h)

        dec = decide_revive_cast(
            tick=9500,
            first_deploy_tick=100,
            down_heroes={GRAND_WARDEN_ID: (5000, (12.0, 12.0))},
            revives_remaining=1,
            alive_healers=5,
        )
        self.assertIsNone(dec)

    def test_4_gw_protection_headhunter_invis_rloon_sminion(self) -> None:
        gw = UnitSnapshot(GRAND_WARDEN_ID, 10.0, 8.0, 0.65, True)
        redline = ((8.0, 4.0), (12.0, 4.0), (6.0, 8.0))
        fb_t = DefenseBuilding(999, 1000072, "Spell Tower", 16, 16, 2, 2, hp=3000, max_hp=3000)
        outer_inf = DefenseBuilding(101, 1000027, "Inferno Tower", 10, 10, 2, 2, hp=4000, max_hp=4000)

        # 1. Defending hero near GW -> Headhunter!
        act_hh = decide_gw_protection(
            gw=gw,
            gw_recent_hp_drop=0.10,
            alive_defenses=(outer_inf, fb_t),
            defending_heroes=[(28000000, 12.0, 9.0, 10000)],
            redline_tiles=redline,
            fb_target=fb_t,
            fireball_done=False,
            headhunters_left=2,
            rloons_left=4,
            sminions_left=2,
            spare_invis_left=1,
        )
        self.assertIsNotNone(act_hh)
        assert act_hh is not None
        self.assertEqual(act_hh.data_id, HEADHUNTER_ID)

        # 2. Critical GW HP (40%) with spare Invis -> Invis on GW (without cloaking fb_target!)
        gw_crit = UnitSnapshot(GRAND_WARDEN_ID, 10.0, 8.0, 0.40, True)
        act_inv = decide_gw_protection(
            gw=gw_crit,
            gw_recent_hp_drop=0.22,
            alive_defenses=(outer_inf, fb_t),
            defending_heroes=[],
            redline_tiles=redline,
            fb_target=fb_t,
            fireball_done=False,
            headhunters_left=0,
            rloons_left=4,
            sminions_left=2,
            spare_invis_left=1,
        )
        self.assertIsNotNone(act_inv)
        assert act_inv is not None
        self.assertEqual(act_inv.kind, "invis")

        # 3. High-DPS outer Inferno overwhelming Healers (GW 65% HP, no spare Invis) -> 2x Rocket Loons!
        act_rl = decide_gw_protection(
            gw=gw,
            gw_recent_hp_drop=0.18,
            alive_defenses=(outer_inf, fb_t),
            defending_heroes=[],
            redline_tiles=redline,
            fb_target=fb_t,
            fireball_done=True,
            headhunters_left=0,
            rloons_left=4,
            sminions_left=2,
            spare_invis_left=0,
        )
        self.assertIsNotNone(act_rl)
        assert act_rl is not None
        self.assertEqual(act_rl.data_id, ROCKET_LOON_ID)
        self.assertEqual(act_rl.count, 2)

        # 4. No Rocket Loons left -> fallback to Super Minion!
        act_sm = decide_gw_protection(
            gw=gw,
            gw_recent_hp_drop=0.18,
            alive_defenses=(outer_inf, fb_t),
            defending_heroes=[],
            redline_tiles=redline,
            fb_target=fb_t,
            fireball_done=True,
            headhunters_left=0,
            rloons_left=0,
            sminions_left=2,
            spare_invis_left=0,
        )
        self.assertIsNotNone(act_sm)
        assert act_sm is not None
        self.assertEqual(act_sm.data_id, SUPER_MINION_ID)

    def test_5_flame_flinger_avoids_wizard_tower_on_base01(self) -> None:
        from src.sim.base_loader import BATCH1_DIR, load_th19_layout_as_legend1_doc

        doc = load_th19_layout_as_legend1_doc(BATCH1_DIR / "th19-atrasis-01.json")
        base = analyze_base(doc["level"])
        # On th19-atrasis-01, E_mid (49.55, 25.0) sits right in front of a Wizard Tower (4.5t away)!
        ranked = rank_flame_flinger_corners(base, (10.0, 0.5), (19.0, 15.0))
        self.assertTrue(len(ranked) > 0)
        # Top-ranked corner must NOT be an unsniped Wizard Tower death trap at E_mid
        best = ranked[0]
        if best.corner_name == "E_mid":
            self.assertGreater(best.recommended_rl_count, 0)

    def test_6_snipe_combo_hits_high_threat_on_base04(self) -> None:
        from src.sim.base_loader import BATCH1_DIR, load_th19_layout_as_legend1_doc

        doc = load_th19_layout_as_legend1_doc(BATCH1_DIR / "th19-atrasis-04.json")
        base = analyze_base(doc["level"])
        combos = solve_snipe_combos(base, (10.0, 10.0), (0.6, 0.5), (48.5, 1.5), top_k=3)
        self.assertTrue(len(combos) > 0)
        high_names = {"Monolith", "Clan Castle", "Revenge Tower", "Spell Tower", "Firespitter", "Firecracker Tower"}
        self.assertTrue(
            any(n in high_names for n in combos[0].triple_hit_names),
            f"Expected high-threat snipe target on base04, got {combos[0].triple_hit_names}",
        )

    def test_7_instant_fb_deploys_immediate_healers_and_penalizes_hero_death_traps(self) -> None:
        from src.planning.macro_plan import (
            GRAND_WARDEN_ID,
            HEALER_UNIT_ID,
            MacroPlan,
            _gw_landing_danger,
            compile_macro_plan,
        )
        from src.sim.base_loader import BATCH1_DIR, load_th19_layout_as_legend1_doc

        doc = load_th19_layout_as_legend1_doc(BATCH1_DIR / "th19-atrasis-10.json")
        base = analyze_base(doc["level"])
        self.assertTrue(len(base.fb_candidates) > 0)
        cand = base.fb_candidates[0]

        # 1. Instant-FB must drop Healers immediately (<= 0.6s after Fireball, NEVER +3.5s!)
        plan = MacroPlan(
            fb_target_xy=(cand.target_cx, cand.target_cy),
            gw_entry_xy=cand.gw_entry_xy,
            gw_walk_s=1.5,
            fb_invis_budget=max(1, len(cand.invis_centers)),
            fb_eq_count=2,
            fb_eq_xy=cand.eq_center_xy,
            ff_xy=(0.5, 49.5),
            ff_snipe_xy=(0.5, 49.5),
            ff_delay_s=14.0,
            rl_snipe_count=0,
            push_edge="N",
            push_center_pos=25.0,
            push_spread=5.5,
            push_start_s=50.0,
            dd_flank_sign=1,
            aq_ability_delay_s=0.4,
            dd_pincer=True,
            aq_xy=(25.0, 0.5),
            dd_xy=(30.0, 0.5),
            core_eq_xy=base.th_xy,
            recall_plan_s=62.0,
            redeploy_mode="safe_corner",
            recall_redeploy_xy=(49.5, 0.5),
            freeze_xy=base.th_xy,
            ice_block_xy=base.th_xy,
            extra_invis_s=60.0,
            tag="test_instant_fb_safe",
        )
        compiled = compile_macro_plan(plan, doc, base_analysis=base)
        cmds = compiled["cmd"]
        fb_ticks = [int(c["c"]["base"]["t"]) for c in cmds if int(c["ct"]) == 7060 and int(c["c"]["d"]) == GRAND_WARDEN_ID]
        healer_ticks = [int(c["c"]["base"]["t"]) for c in cmds if int(c["ct"]) == 7962 and int(c["c"]["d"]) == HEALER_UNIT_ID]
        self.assertEqual(len(fb_ticks), 1)
        self.assertEqual(len(healer_ticks), 5)
        dt_healer_s = (min(healer_ticks) - fb_ticks[0]) / 62.5
        self.assertLessEqual(dt_healer_s, 0.60, f"Healers deployed too late after instant FB: +{dt_healer_s:.2f}s")

        # 2. Landing directly beside 2 surviving defending heroes must be flagged lethal
        far_t = DefenseBuilding(1000015, "Inferno Tower", 25.0, 25.0, 1.0, False, 1)
        pen, lethal = _gw_landing_danger(
            (4.0, 46.0),
            far_t,
            base.defenses,
            [(8.0, 42.0), (10.0, 44.0)],
            (25.0, 25.0),
        )
        self.assertGreaterEqual(lethal, 2)
        self.assertGreaterEqual(pen, 9.0)

        # 3. Pre-Ice Golem + Pre-Invis landing guard (`gw_landing_guard="both"`)
        from dataclasses import replace as dc_replace
        from src.planning.macro_plan import ICE_GOLEM_ID, INVIS_SPELL_ID

        plan_guarded = dc_replace(plan, gw_landing_guard="both")
        compiled_g = compile_macro_plan(plan_guarded, doc, base_analysis=base)
        cmds_g = compiled_g["cmd"]
        fb_t = [int(c["c"]["base"]["t"]) for c in cmds_g if int(c["ct"]) == 7060 and int(c["c"]["d"]) == GRAND_WARDEN_ID][0]
        gw_dep_c = [c for c in cmds_g if int(c["ct"]) == 7731 and int(c["c"]["d"]) == GRAND_WARDEN_ID][0]
        gw_t = int(gw_dep_c["c"]["base"]["t"])
        gx_t = float(gw_dep_c["c"]["x"]) / 512.0
        gy_t = float(gw_dep_c["c"]["y"]) / 512.0
        pre_igs = [c for c in cmds_g if int(c["ct"]) == 7962 and int(c["c"]["d"]) == ICE_GOLEM_ID and int(c["c"]["base"]["t"]) < gw_t]
        self.assertEqual(len(pre_igs), 1, "Expected 1x Ice Golem pre-deployed before GW on landing")
        # Total Ice Golems across whole battle must never exceed inventory (2)
        all_igs = [c for c in cmds_g if int(c["ct"]) == 7962 and int(c["c"]["d"]) == ICE_GOLEM_ID]
        self.assertLessEqual(len(all_igs), 2)
        # Pre-Invis must land right on GW's tile before Fireball (when spare Invis available & >5.1t from target)
        gw_invis = [
            c for c in cmds_g
            if int(c["ct"]) == 7495 and int(c["c"]["d"]) == INVIS_SPELL_ID
            and int(c["c"]["base"]["t"]) < fb_t
            and ((float(c["c"]["x"]) / 512.0 - gx_t) ** 2 + (float(c["c"]["y"]) / 512.0 - gy_t) ** 2) ** 0.5 <= 1.5
        ]
        self.assertEqual(len(gw_invis), 1, "Expected 1x protective Invis cast on GW's landing tile before Fireball")

        # 4. Recalled GW with planned_redeploy_tile_xy=None must NEVER stay trapped in Recall card!
        st_trapped = BattleState(
            tick=4000,
            gw=UnitSnapshot(GRAND_WARDEN_ID, 2.0, 28.0, 0.45, True),
            aq=UnitSnapshot(ARCHER_QUEEN_ID, 47.0, 45.0, 0.90, True),
        )
        rd_fb = decide_redeploy_xy(st_trapped, healer_only=False, planned_redeploy_tile_xy=None)
        self.assertIsNotNone(rd_fb)
        assert rd_fb is not None
        self.assertEqual(rd_fb.mode, "fallback_safe_corner")


if __name__ == "__main__":
    unittest.main()
