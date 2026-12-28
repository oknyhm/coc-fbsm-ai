"""Unit tests for P4.10.5 gm_v3 human-mined choreography, FF Multi-Archer/Mortar safety, and 4-gene crossover."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import math
from pathlib import Path
import random
import unittest

ROOT = Path(__file__).resolve().parents[1]

from src.planning.macro_plan import (
    ARCHER_QUEEN_ID,
    BARBARIAN_KING_ID,
    BARCHER_SQUAD_ID,
    DRAGON_DUKE_ID,
    EQ_SPELL_ID,
    FLAME_FLINGER_ID,
    FURNACE_ID,
    GRAND_WARDEN_ID,
    GROUND_RANGES,
    MORTAR_ID,
    ROCKET_BALLOON_ID,
    SUBTILE_SCALE,
    WALL_BREAKER_ID,
    YETI_ID,
    analyze_base,
    compile_macro_plan,
    rank_flame_flinger_corners,
    solve_snipe_combos,
)
from src.planning.macro_search import (
    crossover_macro_plans,
    generate_initial_macro_plans,
    mutate_macro_plan,
)
from src.sim.base_loader import BATCH1_DIR, load_th19_layout_as_legend1_doc
from src.sim.closed_loop_sim import ClosedLoopConfig, run_closed_loop_sim
from src.sim.fireball_solver import DefenseBuilding
from src.skills.flame_flinger import assess_ff_corner_threats, pick_undefended_ff_trash_drop


class _AqEqStubPool:
    def __init__(self, frame_fn):
        self.frame_fn = frame_fn
        self.sent = []

    @contextmanager
    def session(self, doc):
        self.limit = doc["end_tick"]
        yield self

    def live_step(self, tick, cmds, **kw):
        for c in cmds:
            self.sent.append((int(c["c"]["base"]["t"]), c))
        done = tick >= 5000
        out = {
            "stars": 2 if done else 0,
            "destruction": 80 if done else 10,
            "finalTick": min(tick, 5000),
            "endTick": self.limit,
            "scoreFinalized": done,
            "contextFinished": done,
            "ended": done,
            "commandApplied": [True for _ in cmds],
            "pendingCommands": 0,
        }
        if kw.get("buildings"):
            out["frame"] = self.frame_fn(tick)
        return out


class TestP4105GmV3(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.doc_87 = load_th19_layout_as_legend1_doc(BATCH1_DIR / "th19-atrasis-87.json")
        cls.base_87 = analyze_base(cls.doc_87["level"])

    def test_1_ff_105_range_multi_archer_standoff_safe_and_trash_snipe(self) -> None:
        # 1a. Multi-Archer Tower (10.0t) ONLY threatens FF if FF is deployed DIRECTLY inside 10.55t!
        mat_close = DefenseBuilding(1, 1000084, "Multi-Archer Tower", 7.0, 5.0, 3, 3, hp=4000, max_hp=4000)  # (8.5,6.5) -> 9.7t
        rep_close = assess_ff_corner_threats((0.7, 0.7), (mat_close,), GROUND_RANGES)
        self.assertEqual(len(rep_close.immediate_killers), 1)
        # At 12.0t away, FF stops at 10.5t standoff -> Multi-Archer (10.0t) CANNOT hit FF!
        mat_far = DefenseBuilding(2, 1000084, "Multi-Archer Tower", 9.0, 8.0, 3, 3, hp=4000, max_hp=4000)  # (10.5,9.5) -> 13.2t
        rep_far = assess_ff_corner_threats((0.7, 0.7), (mat_far,), GROUND_RANGES)
        self.assertEqual(len(rep_far.immediate_killers), 0)

        # 1b. Mortar (11.0t > 10.5t FF range!) DOES threaten FF at standoff/step2!
        cannon = DefenseBuilding(3, 1000008, "Cannon", 10.0, 10.0, 3, 3, hp=2000, max_hp=2000)
        mortar = DefenseBuilding(4, MORTAR_ID, "Mortar", 10.5, 10.5, 3, 3, hp=2500, max_hp=2500)
        rep_m = assess_ff_corner_threats((0.7, 0.7), (cannon, mortar), GROUND_RANGES)
        self.assertIn(MORTAR_ID, [b.data_id for b in rep_m.immediate_killers])

        # 1c. pick_undefended_ff_trash_drop picks undefended trash on FF side, skipping covered trash!
        from src.planning.macro_plan import VisibleBuilding
        trash_free = VisibleBuilding(1000002, "Gold Mine", 5.5, 5.5, 1.5, uid=701)
        trash_cov = VisibleBuilding(1000002, "Elixir Collector", 40.5, 40.5, 1.5, uid=702)
        live_def_cov = DefenseBuilding(703, 1000084, "Multi-Archer Tower", 37.0, 37.0, 3, 3, hp=4000, max_hp=4000)
        pick = pick_undefended_ff_trash_drop((0.7, 0.7), (trash_free, trash_cov), (live_def_cov,), self.base_87, is_air=False)
        self.assertIsNotNone(pick)
        assert pick is not None
        self.assertEqual(pick[1].uid, 701)

    def test_2_gm_v3_never_drops_barcher_near_gw_or_yeti_before_aq(self) -> None:
        plans = generate_initial_macro_plans(
            self.doc_87, base_analysis=self.base_87, max_candidates=16, support_policy="gm_v3"
        )
        self.assertGreaterEqual(len(plans), 10)
        # Multi-entry + both instant & deep-walk + delayed BK + before_dd EQ must all exist!
        self.assertTrue(any(p.gw_walk_s > 10.0 and p.gw_wb_probe for p in plans))
        self.assertTrue(any(p.eq_order == "before_dd" for p in plans))
        self.assertTrue(any(p.bk_mode == "delayed_flank" for p in plans))
        self.assertTrue(any(p.bk_mode == "delayed_follow" for p in plans))

        for pl in plans[:6]:
            cdoc = compile_macro_plan(pl, self.doc_87, base_analysis=self.base_87)
            roles = cdoc["_phase_meta"]["roles"]
            # ZERO gw_flank_barcher!
            self.assertNotIn("gw_flank_barcher", roles.values())
            cmds = cdoc["cmd"]
            aq_t = next(e["c"]["base"]["t"] for e in cmds if e["ct"] == 7731 and e["c"].get("d") == ARCHER_QUEEN_ID)
            aq_ab_t = next(e["c"]["base"]["t"] for e in cmds if e["ct"] == 7060 and e["c"].get("d") == ARCHER_QUEEN_ID)
            dd_t = next(e["c"]["base"]["t"] for e in cmds if e["ct"] == 7731 and e["c"].get("d") == DRAGON_DUKE_ID)
            post_eq_ts = [e["c"]["base"]["t"] for e in cmds if e["ct"] == 7495 and e["c"].get("d") == EQ_SPELL_ID and e["c"]["base"]["t"] > dd_t - 400]
            # User rule: 3x Core EQ strictly BEFORE DD, and AQ pops Giant Arrow IMMEDIATELY (+0.17..0.22s)!
            self.assertTrue(post_eq_ts and max(post_eq_ts) < dd_t)
            self.assertLessEqual((aq_ab_t - aq_t) / 62.5, 0.22)
            bk_t = next(e["c"]["base"]["t"] for e in cmds if e["ct"] == 7731 and e["c"].get("d") == BARBARIAN_KING_ID)
            yeti_ts = [e["c"]["base"]["t"] for e in cmds if e["ct"] == 7962 and e["c"].get("d") == YETI_ID]
            barch_ts = [e["c"]["base"]["t"] for e in cmds if e["ct"] == 7962 and e["c"].get("d") == BARCHER_SQUAD_ID]
            # Yeti & ALL Barcher Squads MUST deploy strictly AFTER AQ!
            for yt in yeti_ts:
                self.assertGreater(yt, aq_t)
            for bt in barch_ts:
                self.assertGreater(bt, aq_t)
            # BK MUST be delayed at least +13s after DD!
            self.assertGreaterEqual((bk_t - dd_t) / 62.5, 13.0)
            # If gw_wb_probe=True, 1 WB must deploy BEFORE Fireball!
            if pl.gw_wb_probe and pl.gw_walk_s > 3.0:
                fb_t = next(e["c"]["base"]["t"] for e in cmds if e["ct"] == 7060 and e["c"].get("d") == GRAND_WARDEN_ID)
                wb_ts = [e["c"]["base"]["t"] for e in cmds if e["ct"] == 7962 and e["c"].get("d") == WALL_BREAKER_ID]
                self.assertTrue(any(wt < fb_t for wt in wb_ts))

    def test_3_multi_edge_snipe_coverage_and_4gene_crossover_mutation(self) -> None:
        fb = self.base_87.fb_candidates[0]
        ff = rank_flame_flinger_corners(self.base_87, fb.gw_entry_xy, (fb.target_cx, fb.target_cy))[0]
        combos = solve_snipe_combos(self.base_87, (fb.target_cx, fb.target_cy), fb.gw_entry_xy, ff.ff_xy, top_k=6)
        edges = {c.aq_edge for c in combos}
        self.assertGreaterEqual(len(edges), 2, f"Expected >=2 distinct push edges covered, got {edges}")

        plans = generate_initial_macro_plans(
            self.doc_87, base_analysis=self.base_87, max_candidates=12, support_policy="gm_v3"
        )
        rng = random.Random(42)
        child = crossover_macro_plans(plans[0], plans[-1], self.base_87, rng, 0)
        self.assertEqual(child.fb_target_xy, plans[0].fb_target_xy)
        self.assertEqual(child.core_eq_xy, plans[-1].core_eq_xy)
        self.assertGreaterEqual(
            math.hypot(child.ff_xy[0] - child.gw_entry_xy[0], child.ff_xy[1] - child.gw_entry_xy[1]), 22.0
        )
        mut_tf = mutate_macro_plan(plans[0], self.base_87, rng, 1, failure_mode="time_fail")
        self.assertLessEqual(mut_tf.push_start_s, plans[0].push_start_s)

    def test_4_aq_jit_reaim_checks_cur_eq_target_not_random_far_building(self) -> None:
        # Construct a base where planned anchor (25.5, 38.5) died -> current nearest building (15.5, 41.5)
        # happens to point at an UN-EQ'd Firespitter at (8.5, 22.5), MISSING the EQ'd Monolith at (25.5, 25.5)!
        # aq_jit_reaim MUST STILL FIRE and re-aim AQ through backup anchor (29.5, 38.5) -> EQ'd Monolith!
        synth_level = {
            "buildings": [
                {"id": 1, "data": 1000001, "x": 23, "y": 14, "lvl": 18},
                {"id": 2, "data": 1000077, "x": 24, "y": 24, "lvl": 4},   # Monolith (25.5, 25.5) INSIDE cur_eq!
                {"id": 3, "data": 1000089, "x": 7, "y": 21, "lvl": 2},    # Un-EQ'd Firespitter (8.5, 22.5) FAR from EQ!
                {"id": 4, "data": 1000002, "x": 14, "y": 40, "lvl": 15},  # Distractor anchor (15.5, 41.5) aiming at Firespitter!
                {"id": 5, "data": 1000002, "x": 28, "y": 37, "lvl": 15},  # Surviving anchor (29.5, 38.5) aiming at Monolith!
            ],
            "heroFlags": [],
            "obstacles": [],
        }

        def _frame(tick):
            return {
                "tick": tick,
                "buildings": [
                    {"id": 1, "dataId": 1000001, "hp": 10000, "maxHp": 10000},
                    {"id": 2, "dataId": 1000077, "hp": 3000, "maxHp": 5000},
                    {"id": 3, "dataId": 1000089, "hp": 5000, "maxHp": 5000},
                    {"id": 4, "dataId": 1000002, "hp": 1000, "maxHp": 1000},
                    {"id": 5, "dataId": 1000002, "hp": 1000, "maxHp": 1000},
                ],
            }

        # AQ at (18.5, 48.5) -> nearest is id=4 (15.5, 41.5), ray passes near Firespitter (8.5, 22.5), misses Monolith!
        doc = {
            "level": synth_level,
            "attacker": self.doc_87["attacker"],
            "end_tick": 6000,
            "cmd": [
                {"ct": 7495, "c": {"base": {"t": 900}, "d": EQ_SPELL_ID, "x": int(25.5 * 512), "y": int(25.5 * 512)}},
                {"ct": 7731, "c": {"base": {"t": 1000}, "d": ARCHER_QUEEN_ID, "x": int(18.5 * 512), "y": int(48.5 * 512)}},
                {"ct": 7060, "c": {"base": {"t": 1016}, "d": ARCHER_QUEEN_ID}},
            ],
        }
        pool = _AqEqStubPool(_frame)
        cfg = replace(ClosedLoopConfig.open_loop(), enable_jit_aq_reaim=True)
        res = run_closed_loop_sim(pool, doc, cfg=cfg)
        jit_evs = [e for e in res["closed_loop_events"] if e.get("event") == "aq_jit_reaim"]
        self.assertEqual(len(jit_evs), 1)
        self.assertIn("Monolith", jit_evs[0]["targets"])

    def test_5_ff_avoids_th_guardian_and_xbow_reroute_and_public07_keeps_cc(self) -> None:
        from src.skills.flame_flinger import decide_flame_flinger_gate
        from src.sim.base_loader import load_th19_layout_as_legend1_doc

        # 5a. next-28 S_mid sits 13.6t from Town Hall -> TH Guardian kills FF! Must NOT be ranked #1!
        p28 = ROOT / "layouts/th19-next200/captures/th19-next-28.json"
        if p28.exists():
            d28 = load_th19_layout_as_legend1_doc(p28)
            b28 = analyze_base(d28["level"], include_fireball_candidates=False)
            ranked28 = rank_flame_flinger_corners(b28, (0.5, 0.5), (12.0, 12.0))
            s_mid = next((c for c in ranked28 if c.corner_name == "S_mid"), None)
            self.assertIsNotNone(s_mid)
            assert s_mid is not None
            self.assertTrue(s_mid.th_threat)
            self.assertNotEqual(ranked28[0].corner_name, "S_mid")

        # 5b. public-07 GW=(0.5, 0.5) + FB=(13.5, 12.6): CC=(21.5, 21.5) is NOT lured -> combos target CC!
        p07 = ROOT / "layouts/th19-public200/captures/th19-public-07.json"
        if p07.exists():
            d07 = load_th19_layout_as_legend1_doc(p07)
            b07 = analyze_base(d07["level"], include_fireball_candidates=False)
            combos07 = solve_snipe_combos(b07, (13.5, 12.6), (0.5, 0.5), (49.3, 0.7), top_k=6)
            self.assertTrue(any("Clan Castle" in c.triple_hit_names for c in combos07))

        # 5c. decide_flame_flinger_gate NEVER reroutes into an unsniped X-Bow!
        xb_nmid = DefenseBuilding(1, 1000021, "X-Bow", 24.0, 8.0, 3, 3, hp=4000, max_hp=4000)
        xb_nw = DefenseBuilding(2, 1000021, "X-Bow", 5.0, 5.0, 3, 3, hp=4000, max_hp=4000)
        xb_ne = DefenseBuilding(3, 1000021, "X-Bow", 42.0, 5.0, 3, 3, hp=4000, max_hp=4000)
        xb_sw = DefenseBuilding(4, 1000021, "X-Bow", 5.0, 42.0, 3, 3, hp=4000, max_hp=4000)
        xb_se = DefenseBuilding(5, 1000021, "X-Bow", 42.0, 42.0, 3, 3, hp=4000, max_hp=4000)
        xb_w = DefenseBuilding(6, 1000021, "X-Bow", 8.0, 24.0, 3, 3, hp=4000, max_hp=4000)
        xb_e = DefenseBuilding(7, 1000021, "X-Bow", 39.0, 24.0, 3, 3, hp=4000, max_hp=4000)
        xb_s = DefenseBuilding(8, 1000021, "X-Bow", 24.0, 39.0, 3, 3, hp=4000, max_hp=4000)
        dec_no_jump = decide_flame_flinger_gate(
            (25.0, 0.45),
            (xb_nmid, xb_nw, xb_ne, xb_sw, xb_se, xb_w, xb_e, xb_s),
            self.base_87,
            gw_xy=(25.0, 49.5),
            spare_rloons=0,
            already_delayed=True,
        )
        self.assertNotEqual(dec_no_jump.action, "reroute")

    def test_6_gw_locking_hero_1hh_and_bk_coadvance_majority(self) -> None:
        from src.sim.battle_state import UnitSnapshot
        from src.skills.gw_protection import HEADHUNTER_ID, decide_gw_protection

        # Enemy hero actively locking onto full-HP GW -> triggers 1 Headhunter immediately!
        gw_full = UnitSnapshot(GRAND_WARDEN_ID, 40.0, 10.0, 0.98, True)
        act = decide_gw_protection(
            gw=gw_full,
            gw_recent_hp_drop=0.0,
            alive_defenses=(),
            defending_heroes=[(28000001, 42.0, 16.0, 1, True)],  # locking_gw=True!
            redline_tiles=((48.5, 12.0),),
            fb_target=None,
            fireball_done=True,
            headhunters_left=2,
            rloons_left=0,
            sminions_left=0,
            spare_invis_left=1,
        )
        self.assertIsNotNone(act)
        assert act is not None
        self.assertEqual(act.data_id, HEADHUNTER_ID)
        self.assertEqual(act.count, 1)

        # Majority of gm_v3 initial plans must use delayed_follow (co-advancing BK with AQ+DD)!
        plans = generate_initial_macro_plans(
            self.doc_87, base_analysis=self.base_87, max_candidates=24, support_policy="gm_v3"
        )
        follow_cnt = sum(1 for p in plans if p.bk_mode == "delayed_follow")
        self.assertGreater(follow_cnt, len(plans) * 0.55)

    def test_7_atrasis06_and_87_tactical_fixes(self) -> None:
        from src.sim.battle_state import BattleState, UnitSnapshot
        from src.skills.flame_flinger import decide_flame_flinger_gate
        from src.skills.gw_protection import decide_gw_protection
        from src.skills.recall import decide_emergency_recall
        from src.skills.support_spells import decide_poison_cast, is_poison_priority_defender

        # 7a. Poison NEVER targets defending Dragon Duke (28000007), DOES target BK/AQ/RC/MP!
        self.assertFalse(is_poison_priority_defender(DRAGON_DUKE_ID))
        self.assertTrue(is_poison_priority_defender(BARBARIAN_KING_ID))
        self.assertTrue(is_poison_priority_defender(ARCHER_QUEEN_ID))
        gw_u = UnitSnapshot(GRAND_WARDEN_ID, 45.0, 5.0, 0.90, True)
        self.assertIsNone(
            decide_poison_cast({GRAND_WARDEN_ID: gw_u}, [(DRAGON_DUKE_ID, 44.0, 6.0, 10)], friendly_hero_actor_ids={10})
        )
        self.assertIsNotNone(
            decide_poison_cast({GRAND_WARDEN_ID: gw_u}, [(BARBARIAN_KING_ID, 44.0, 6.0, 10)], friendly_hero_actor_ids={10})
        )

        # 7b. Invis-Recall mutex: active protective Invis suppresses non-fatal Emergency Recall!
        st_inv = BattleState(tick=2190, gw=UnitSnapshot(GRAND_WARDEN_ID, 47.0, 8.0, 0.30, True), gw_seen_alive=True)
        self.assertIsNone(decide_emergency_recall(st_inv, fireball_done=True, gw_invis_active=True))
        self.assertIsNotNone(decide_emergency_recall(st_inv, fireball_done=True, gw_invis_active=False))

        # 7c. Headhunter drops at closest deployable tile to GW (NOT enemy hero across the base!)
        gw_pos = UnitSnapshot(GRAND_WARDEN_ID, 47.0, 6.0, 0.85, True)
        act_hh = decide_gw_protection(
            gw=gw_pos,
            gw_recent_hp_drop=0.05,
            alive_defenses=(),
            defending_heroes=[(BARBARIAN_KING_ID, 40.0, 14.0, 1000, True)],
            redline_tiles=[(48.5, 6.5), (38.5, 16.5)],
            fb_target=None,
            fireball_done=True,
            headhunters_left=1,
            rloons_left=0,
            sminions_left=0,
            spare_invis_left=0,
        )
        self.assertIsNotNone(act_hh)
        assert act_hh is not None
        self.assertEqual(act_hh.cast_tile_xy, (48.5, 6.5))

        # 7d. atrasis-87 safe sniped N_mid (25.0, 0.45) with GW walked to (46.5, 3.0) (d=21.6t)
        # MUST NOT false-trigger gw_collision and reroute into NW's unsniped X-Bow!
        defs_no_mat = tuple(
            b for b in self.base_87.defenses if not (b.data_id == 1000084 and abs(b.cx - 25.5) < 2.0)
        )
        dec_87 = decide_flame_flinger_gate(
            (25.0, 0.45),
            defs_no_mat,
            self.base_87,
            gw_xy=(46.5, 3.0),
            spare_rloons=3,
            already_delayed=False,
        )
        self.assertEqual(dec_87.action, "deploy")
        self.assertEqual(dec_87.target_xy, (25.0, 0.45))

        # 7e. atrasis-06 solve_snipe_combos surfaces Revenge Tower in top 2 and Monolith in top 4
        # (and NEVER lets a non-triple-hit Multi Archer Tower outrank them!)
        doc_06 = load_th19_layout_as_legend1_doc(BATCH1_DIR / "th19-atrasis-06.json")
        base_06 = analyze_base(doc_06["level"])
        fb0_06 = base_06.fb_candidates[0]
        combos_06 = solve_snipe_combos(
            base_06, (fb0_06.target_cx, fb0_06.target_cy), fb0_06.gw_entry_xy, (49.3, 49.3), top_k=4
        )
        top2_names = {nm for c in combos_06[:2] for nm in c.triple_hit_names}
        top4_names = {nm for c in combos_06[:4] for nm in c.triple_hit_names}
        self.assertIn("Revenge Tower", top2_names, f"Expected Revenge Tower in top-2, got {[c.triple_hit_names for c in combos_06]}")
        self.assertIn("Monolith", top4_names, f"Expected Monolith in top-4, got {[c.triple_hit_names for c in combos_06]}")
        self.assertNotIn("Multi Archer Tower", top4_names)


if __name__ == "__main__":
    unittest.main()
