"""Unit tests for P1 shared skills (fireball, recall, hero_ability), BattleState, and P2 robustness_eval."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.sim.battle_state import (
    ARCHER_QUEEN_ID,
    DRAGON_DUKE_ID,
    GRAND_WARDEN_ID,
    BattleState,
    LatencyModel,
    UnitSnapshot,
)
from src.sim.fireball_solver import DefenseBuilding, extract_defenses_from_level
from src.sim.robustness_eval import NOISE_PROFILES, apply_noise_profile, compute_robustness_score, wilson_ci_95
from src.skills.fireball import (
    decide_fireball_gate,
    decide_max_margin_invis,
    find_alive_outer_blockers,
    infer_intended_fireball_target,
)
from src.skills.hero_ability import decide_hero_ability_tick
from src.skills.recall import decide_emergency_recall, decide_redeploy_xy, decide_scheduled_recall_anchor


class TestSharedSkills(unittest.TestCase):
    def test_fireball_skill_replay6_and_outer_air_defense(self) -> None:
        doc = json.loads((ROOT / "datasets/replays/unstable/replay6_ts1798185911_sim.json").read_text(encoding="utf-8"))
        defs = extract_defenses_from_level(doc["level"])
        gw_xy = (42.46, 5.98)
        planned_invis = [(36.92, 17.52), (27.44, 9.13)]
        eq_tiles = [(31.60, 17.22), (31.66, 16.98)]

        target, _, _ = infer_intended_fireball_target(
            gw_xy, defs, planned_invis, pre_fb_eq_tiles=eq_tiles, walked_before_fb=True
        )
        self.assertIsNotNone(target)
        assert target is not None
        self.assertEqual(target.name, "Inferno Tower")

        # When Air Defense (34.5, 9.5) is still alive, find_alive_outer_blockers MUST catch it!
        outer = find_alive_outer_blockers(gw_xy, target, defs, planned_invis)
        self.assertTrue(any(b.name == "Air Defense" and abs(b.cx - 34.5) < 0.2 for b in outer))

        # Even if Air Defense stays alive (X-Bow & Mortar cleared), solver auto-shifts Invis#2 to cloak it too!
        defs_ad_alive = [
            DefenseBuilding(b.uid, b.data_id, b.name, b.x, b.y, b.width, b.height,
                            hp=(0 if b.name in ("X-Bow", "Mortar") and b.dist_to_point(*gw_xy) < 9.0 else 3000),
                            max_hp=3000, hidden=b.hidden)
            for b in defs
        ]
        dec = decide_max_margin_invis(gw_xy, (0.0, 0.0), target, defs_ad_alive, planned_invis)
        self.assertTrue(dec.applied)
        self.assertGreater(dec.solver_bottleneck_tiles, 0.15)

        # Gate confirms Fireball locks strictly onto Inferno Tower once Invis deployed >= 50 ticks ago
        st = BattleState(
            tick=2810,
            gw=UnitSnapshot(GRAND_WARDEN_ID, gw_xy[0], gw_xy[1], 1.0, True),
            defenses=tuple(defs_ad_alive),
            deployed_invis=tuple((cx, cy, 2600) for cx, cy in dec.centers),
        )
        gate = decide_fireball_gate(st, target)
        self.assertTrue(gate.can_fire)
        self.assertEqual(gate.now_target, "Inferno Tower")

        # Gate MUST block if Invisibility is still inside its 50-tick deploy delay!
        st_early = BattleState(
            tick=2620,
            gw=UnitSnapshot(GRAND_WARDEN_ID, gw_xy[0], gw_xy[1], 1.0, True),
            defenses=tuple(defs_ad_alive),
            deployed_invis=tuple((cx, cy, 2600) for cx, cy in dec.centers),
        )
        gate_early = decide_fireball_gate(st_early, target)
        self.assertFalse(gate_early.can_fire)
        self.assertEqual(gate_early.pending_invis, 2)

    def test_recall_skill_emergency_and_healer_rescue(self) -> None:
        # Low-HP GW triggers immediate GW-anchored Recall
        st_low = BattleState(
            tick=5000,
            gw=UnitSnapshot(GRAND_WARDEN_ID, 30.0, 20.0, 0.09, True),
            gw_seen_alive=True,
            healers=((32.0, 20.0), (32.0, 21.0)),
        )
        em = decide_emergency_recall(st_low, gw_emergency_hp_ratio=0.15)
        self.assertIsNotNone(em)
        assert em is not None
        self.assertEqual(em.reason, "gw_low_hp")
        self.assertFalse(em.healer_only)
        self.assertLessEqual(abs(em.cast_tile_xy[0] - 30.0), 0.70)

        # Dead GW triggers Healer-centroid rescue + redeploy onto live AQ perimeter
        st_dead = BattleState(
            tick=5200,
            gw=UnitSnapshot(GRAND_WARDEN_ID, 30.0, 20.0, 0.0, False),
            gw_seen_alive=True,
            aq=UnitSnapshot(ARCHER_QUEEN_ID, 12.0, 44.0, 0.9, True),
            healers=((32.0, 18.0), (34.0, 20.0)),
        )
        em2 = decide_emergency_recall(st_dead)
        self.assertIsNotNone(em2)
        assert em2 is not None
        self.assertTrue(em2.healer_only)
        self.assertEqual(em2.cast_tile_xy, (33.0, 19.0))
        rd = decide_redeploy_xy(st_dead, healer_only=True, planned_redeploy_tile_xy=(25.0, 49.5))
        self.assertIsNotNone(rd)
        assert rd is not None
        self.assertEqual(rd.mode, "live_aq_perimeter")
        self.assertEqual(rd.redeploy_tile_xy, (12.0, 49.5))

        # Scheduled recall anchor keeps Recall centered near live GW
        sc = decide_scheduled_recall_anchor(st_low, (40.0, 40.0), gw_bias_tiles=0.85)
        self.assertEqual(sc.reason, "scheduled_gw_anchor")

    def test_hero_ability_guard_dragon_duke(self) -> None:
        # Dragon Duke deployed at 6211, planned ability at 6214 with lead_ticks=3 -> MUST delay to 6221!
        dec = decide_hero_ability_tick(DRAGON_DUKE_ID, 6214, {DRAGON_DUKE_ID: 6211}, lead_ticks=3, min_post_deploy_ticks=10)
        self.assertTrue(dec.delayed_by_guard)
        self.assertEqual(dec.safe_tick, 6221)

    def test_robustness_eval_and_noise_profiles(self) -> None:
        lo, hi = wilson_ci_95(6, 8)
        self.assertGreater(lo, 0.40)
        self.assertLess(lo, 0.43)
        self.assertGreater(hi, 0.92)

        s = compute_robustness_score([
            {"stars": 3, "destruction": 100, "remaining_ticks": 1875, "step_calls": 40},
            {"stars": 2, "destruction": 90, "remaining_ticks": 0, "step_calls": 50},
            {"stars": 1, "destruction": 70, "remaining_ticks": 0, "step_calls": 60},
            {"stars": 3, "destruction": 100, "remaining_ticks": 1875, "step_calls": 40},
        ])
        self.assertEqual(s["three_stars"], 2)
        self.assertEqual(s["min_dest_pct"], 70)
        self.assertGreater(s["score_S"], 0.4)

        doc = json.loads((ROOT / "datasets/replays/unstable/replay6_ts1798185911_sim.json").read_text(encoding="utf-8"))
        for pname, prof in NOISE_PROFILES.items():
            p1 = apply_noise_profile(doc, prof, seed=42)
            p2 = apply_noise_profile(doc, prof, seed=42)
            self.assertEqual(p1["cmd"], p2["cmd"], f"non-deterministic profile {pname}")
        self.assertEqual(LatencyModel.empirical_1280x960().total_reaction_ticks, 10)


if __name__ == "__main__":
    unittest.main()
