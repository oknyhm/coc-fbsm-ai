"""Unit tests for P4.10.4 phase-coupling ("left-right brain unification") fixes."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import json
import math
from pathlib import Path
import unittest

from src.planning.macro_plan import (
    ARCHER_QUEEN_ID,
    BARCHER_SQUAD_ID,
    DRAGON_DUKE_ID,
    FLAME_FLINGER_ID,
    GRAND_WARDEN_ID,
    HIDDEN_TESLA_ID,
    MORTAR_ID,
    RECALL_SPELL_ID,
    ROCKET_BALLOON_ID,
    SUBTILE_SCALE,
    SUPER_MINION_ID,
    XBOW_ID,
    MacroPlan,
    VisibleBuilding,
    _funnel_sides,
    analyze_base,
    compile_macro_plan,
    rank_flame_flinger_corners,
)
from src.planning.macro_search import generate_initial_macro_plans
from src.sim.base_loader import BATCH1_DIR, load_th19_layout_as_legend1_doc
from src.sim.closed_loop_sim import ClosedLoopConfig, run_closed_loop_sim
from src.sim.fireball_solver import DefenseBuilding
from src.skills.fireball import compute_single_blocker_invis_xy, reselect_live_fireball_target
from src.skills.flame_flinger import assess_ff_corner_threats, decide_flame_flinger_gate

ROOT = Path(__file__).resolve().parents[1]


class _PhaseStubPool:
    """Deterministic stub pool for testing closed-loop phase-coupling hooks without WSL2."""

    def __init__(self, frame_fn, actor_fn=None, finish_tick=11400):
        self.frame_fn = frame_fn
        self.actor_fn = actor_fn
        self.finish_tick = finish_tick
        self.sent: list[tuple[int, dict]] = []

    @contextmanager
    def session(self, doc):
        self.session_doc = doc
        yield self

    def live_step(self, tick, cmds, **kw):
        for c in cmds:
            self.sent.append((int(c["c"]["base"]["t"]), c))
        done = tick >= self.finish_tick
        out = {
            "stars": 2 if done else 0,
            "destruction": 80 if done else 10,
            "finalTick": min(tick, self.finish_tick),
            "endTick": self.session_doc["end_tick"],
            "scoreFinalized": done,
            "contextFinished": done,
            "ended": done,
            "commandApplied": [True for _ in cmds],
            "pendingCommands": 0,
        }
        if kw.get("buildings") and self.frame_fn is not None:
            out["frame"] = self.frame_fn(tick)
        if kw.get("actors") and self.actor_fn is not None:
            af, avf = self.actor_fn(tick)
            out["actorFrame"] = af
            out["actorVisualFrame"] = avf
        return out


class TestP4104PhaseCoupling(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.doc_06 = load_th19_layout_as_legend1_doc(BATCH1_DIR / "th19-atrasis-06.json")
        cls.base_06 = analyze_base(cls.doc_06["level"], include_fireball_candidates=False)

    def test_1_ff_never_drops_into_ground_xbow_just_to_snipe_mortar(self) -> None:
        # Reproduce exact atrasis-06 NW geometry: Mortar at (7.5, 4.5) + Ground X-Bow at (9.5, 10.5) (13.2t <= 14.0t!)
        ranked = rank_flame_flinger_corners(self.base_06, (11.1, 49.5), (15.0, 35.0))
        self.assertGreater(len(ranked), 0)
        nw = next((c for c in ranked if c.corner_name == "NW"), None)
        self.assertIsNotNone(nw)
        assert nw is not None
        # NW has BOTH a Mortar and a Ground X-Bow hitting (0.7, 0.7): MUST NOT be ranked #1, and MUST NOT
        # waste 2 Rocket Balloons sniping only the Mortar while leaving the Ground X-Bow alive!
        self.assertEqual(nw.recommended_rl_count, 0)
        self.assertNotEqual(ranked[0].corner_name, "NW")
        # Top-ranked corner should have zero unsniped immediate X-Bows!
        vis_by_uid = {b.uid: b for b in self.base_06.visible_buildings}
        from src.planning.macro_plan import GROUND_RANGES, _firespitter_hits_point
        rep_top = assess_ff_corner_threats(
            ranked[0].ff_xy, self.base_06.defenses, GROUND_RANGES,
            vis_by_uid=vis_by_uid, firespitter_hits_fn=_firespitter_hits_point,
        )
        # Either 0 immediate killers, or exactly 1 snipeable killer that IS covered by recommended_rl_count > 0
        if rep_top.immediate_killers:
            self.assertEqual(len(rep_top.immediate_killers), 1)
            self.assertGreater(ranked[0].recommended_rl_count, 0)

    def test_2_compile_macro_plan_hard_enforces_gw_ff_separation_and_walk_parity(self) -> None:
        plans = generate_initial_macro_plans(self.doc_06, max_candidates=4, support_policy="lane_v2")
        self.assertGreater(len(plans), 0)
        # Force a colliding GW + FF corner (exact next-28 bug!) and a 12.0s non-instant walk
        bad = replace(
            plans[0],
            gw_entry_xy=(1.5, 1.5),
            ff_xy=(0.7, 0.7),
            gw_walk_s=12.0,
        )
        cdoc = compile_macro_plan(bad, self.doc_06, base_analysis=self.base_06)
        gw_cmd = next(e for e in cdoc["cmd"] if e["ct"] == 7731 and e["c"].get("d") == GRAND_WARDEN_ID)
        fb_cmd = next(e for e in cdoc["cmd"] if e["ct"] == 7060 and e["c"].get("d") == GRAND_WARDEN_ID)
        ff_cmd = next(e for e in cdoc["cmd"] if e["ct"] == 7962 and e["c"].get("d") == FLAME_FLINGER_ID)
        gx, gy = gw_cmd["c"]["x"] / SUBTILE_SCALE, gw_cmd["c"]["y"] / SUBTILE_SCALE
        fx, fy = ff_cmd["c"]["x"] / SUBTILE_SCALE, ff_cmd["c"]["y"] / SUBTILE_SCALE
        self.assertGreaterEqual(math.hypot(fx - gx, fy - gy), 22.0)
        # Exact walk-time parity: t_fb - t_gw == 12.0s (750 ticks, NO hidden +3.0s offset!)
        dt_walk_s = (fb_cmd["c"]["base"]["t"] - gw_cmd["c"]["base"]["t"]) / 62.5
        self.assertAlmostEqual(dt_walk_s, 12.0, delta=0.1)
        self.assertIn("_phase_meta", cdoc)
        self.assertIn("roles", cdoc["_phase_meta"])

    def test_3_ff_live_gate_finishes_low_hp_xbow_and_reroutes_when_blocked(self) -> None:
        # Case A: Single surviving 25%-HP X-Bow at NW corner -> finish with 1 RL and delay +220t!
        xbow_low = DefenseBuilding(901, XBOW_ID, "X-Bow", 6.0, 5.0, 3, 3, hp=1000, max_hp=4000)
        dec_finish = decide_flame_flinger_gate(
            (0.7, 0.7),
            (xbow_low,),
            self.base_06,
            gw_xy=(48.0, 48.0),
            spare_rloons=4,
            already_delayed=False,
        )
        self.assertEqual(dec_finish.action, "finish_and_delay")
        self.assertEqual(dec_finish.finish_rl_count, 1)
        self.assertEqual(dec_finish.delay_ticks, 220)
        self.assertIsNotNone(dec_finish.finish_rl_xy)

        # Case B: Already delayed once and X-Bow is STILL alive (while SW has a truly safe Cannon
        # with zero TH-Guardian/CC/Hero threats!) -> reroute away from NW to SW!
        safe_cannon = DefenseBuilding(902, 1000008, "Cannon", 8.0, 38.0, 3, 3, hp=2000, max_hp=2000)
        dec_reroute = decide_flame_flinger_gate(
            (0.7, 0.7),
            (xbow_low, safe_cannon),
            self.base_06,
            gw_xy=(48.0, 48.0),
            spare_rloons=3,
            already_delayed=True,
        )
        self.assertEqual(dec_reroute.action, "reroute")
        self.assertGreaterEqual(math.hypot(dec_reroute.target_xy[0] - 0.7, dec_reroute.target_xy[1] - 0.7), 15.0)
        self.assertGreaterEqual(math.hypot(dec_reroute.target_xy[0] - 48.0, dec_reroute.target_xy[1] - 48.0), 22.0)

        # Case C: GW collision at NW corner even if no immediate killers -> reroute >= 22t from GW!
        dec_gw_col = decide_flame_flinger_gate(
            (0.7, 0.7),
            (),
            self.base_06,
            gw_xy=(1.5, 1.5),
            spare_rloons=4,
            already_delayed=False,
        )
        self.assertEqual(dec_gw_col.action, "reroute")
        self.assertGreaterEqual(math.hypot(dec_gw_col.target_xy[0] - 1.5, dec_gw_col.target_xy[1] - 1.5), 22.0)

    def test_4_recalled_gw_redirects_flank_escorts_away_from_empty_corner(self) -> None:
        # Build minimal doc with GW at (1.5, 1.5), Recall at t=500, gw_flank SM & Barcher at t=900, AQ push at t=3000
        doc = {
            "level": self.doc_06["level"],
            "attacker": self.doc_06["attacker"],
            "end_tick": 11400,
            "cmd": [
                {"ct": 7731, "c": {"base": {"t": 100}, "d": GRAND_WARDEN_ID, "x": int(1.5 * 512), "y": int(1.5 * 512)}},
                {"ct": 7060, "c": {"base": {"t": 200}, "d": GRAND_WARDEN_ID}},
                {"ct": 7495, "c": {"base": {"t": 500}, "d": RECALL_SPELL_ID, "x": int(1.5 * 512), "y": int(1.5 * 512)}},
                {"ct": 7962, "c": {"base": {"t": 900}, "d": SUPER_MINION_ID, "x": int(2.5 * 512), "y": int(2.5 * 512)}},
                {"ct": 7962, "c": {"base": {"t": 920}, "d": BARCHER_SQUAD_ID, "x": int(2.5 * 512), "y": int(2.5 * 512)}},
                {"ct": 7731, "c": {"base": {"t": 3000}, "d": DRAGON_DUKE_ID, "x": int(48.5 * 512), "y": int(48.5 * 512)}},
                {"ct": 7731, "c": {"base": {"t": 3150}, "d": ARCHER_QUEEN_ID, "x": int(48.5 * 512), "y": int(48.5 * 512)}},
            ],
            "_phase_meta": {
                "roles": {3: "gw_flank_sm", 4: "gw_flank_barcher"},
                "push_center_xy": [48.5, 48.5],
                "t_push_tick": 3000,
                "t_aq_tick": 3150,
            },
        }
        all_bldgs = [{"id": b["id"], "dataId": b["data"], "hp": 3000, "maxHp": 3000} for b in self.doc_06["level"]["buildings"]]
        pool = _PhaseStubPool(frame_fn=lambda t: {"tick": t, "buildings": all_bldgs})
        cfg = replace(
            ClosedLoopConfig.open_loop(),
            enable_recall=True,
            enable_gw_escort_binding=True,
        )
        res = run_closed_loop_sim(pool, doc, cfg=cfg)
        sm_drops = [(t, c["c"]["x"] / 512.0, c["c"]["y"] / 512.0) for t, c in pool.sent if c["ct"] == 7962 and c["c"].get("d") == SUPER_MINION_ID]
        ba_drops = [(t, c["c"]["x"] / 512.0, c["c"]["y"] / 512.0) for t, c in pool.sent if c["ct"] == 7962 and c["c"].get("d") == BARCHER_SQUAD_ID]
        self.assertEqual(len(sm_drops), 1)
        self.assertEqual(len(ba_drops), 1)
        # MUST NOT drop at old abandoned GW corner (2.5, 2.5) at t=900! Must defer past AQ push & move to (48.5, 48.5)!
        self.assertGreaterEqual(sm_drops[0][0], 3190)
        self.assertGreater(math.hypot(sm_drops[0][1] - 2.5, sm_drops[0][2] - 2.5), 30.0)
        self.assertGreaterEqual(ba_drops[0][0], 3190)
        self.assertGreater(math.hypot(ba_drops[0][1] - 2.5, ba_drops[0][2] - 2.5), 30.0)
        ev_names = [e.get("event") for e in res["closed_loop_events"]]
        self.assertIn("gw_escort_redirected", ev_names)

    def test_5_funnel_avoids_aq_anchor_and_jit_reaim_handles_destroyed_anchor_and_tesla(self) -> None:
        # 5a. _funnel_sides must exclude buildings near avoid_anchor_xy
        sides_all = _funnel_sides(self.base_06, (25.0, 49.0), (5.0, 5.0))
        if sides_all:
            blocked_pt = sides_all[0]
            sides_guarded = _funnel_sides(self.base_06, (25.0, 49.0), (5.0, 5.0), avoid_anchor_xy=blocked_pt)
            for pt in sides_guarded:
                self.assertGreaterEqual(math.dist(pt, blocked_pt), 5.0)

        # 5b. JIT AQ re-aim right at aq_dep_idx when a Hidden Tesla pops in front of AQ OR planned anchor dies!
        # Construct minimal synthetic base with Monolith at (25, 25), outer trash anchor at (25, 38),
        # backup anchor at (28, 38), and a Hidden Tesla at (25, 43) that pops before AQ deploys!
        synth_level = {
            "buildings": [
                {"id": 1, "data": 1000001, "x": 23, "y": 14, "lvl": 18},  # TH
                {"id": 2, "data": 1000077, "x": 24, "y": 24, "lvl": 4},   # Monolith at (25.5, 25.5)
                {"id": 3, "data": 1000002, "x": 24, "y": 37, "lvl": 15},  # Planned anchor (25.5, 38.5) -> DESTROYED!
                {"id": 4, "data": 1000002, "x": 28, "y": 37, "lvl": 15},  # Surviving backup anchor (29.5, 38.5)
                {"id": 5, "data": HIDDEN_TESLA_ID, "x": 24, "y": 43, "lvl": 17},  # Hidden Tesla at (25.0, 44.0)
                {"id": 6, "data": 1000002, "x": 14, "y": 40, "lvl": 15},  # Off-line trash (15.5, 41.5)
            ],
            "heroFlags": [],
            "obstacles": [],
        }
        # Planned AQ at (25.5, 48.5) aimed through id=3 -> Monolith; at runtime id=3 is DEAD (hp=0),
        # and Hidden Tesla id=5 popped (hp=500 < maxHp=1500) at (25.0, 44.0) slightly off-axis, OR id=6 steals lock!
        def _frame(tick):
            return {
                "tick": tick,
                "buildings": [
                    {"id": 1, "dataId": 1000001, "hp": 10000, "maxHp": 10000},
                    {"id": 2, "dataId": 1000077, "hp": 5000, "maxHp": 5000},
                    {"id": 3, "dataId": 1000002, "hp": 0, "maxHp": 1000},        # Destroyed!
                    {"id": 4, "dataId": 1000002, "hp": 1000, "maxHp": 1000},     # Alive backup anchor!
                    {"id": 5, "dataId": HIDDEN_TESLA_ID, "hp": 500, "maxHp": 1500},  # Revealed Tesla!
                    {"id": 6, "dataId": 1000002, "hp": 1000, "maxHp": 1000},
                ],
            }

        doc = {
            "level": synth_level,
            "attacker": self.doc_06["attacker"],
            "end_tick": 11400,
            "cmd": [
                # AQ planned at (20.5, 48.5) -> nearest surviving is id=6 (15.5, 41.5), which MISSES Monolith (25.5, 25.5)!
                {"ct": 7731, "c": {"base": {"t": 1000}, "d": ARCHER_QUEEN_ID, "x": int(20.5 * 512), "y": int(48.5 * 512)}},
                {"ct": 7060, "c": {"base": {"t": 1030}, "d": ARCHER_QUEEN_ID}},
            ],
        }
        pool = _PhaseStubPool(frame_fn=_frame)
        cfg = replace(ClosedLoopConfig.open_loop(), enable_jit_aq_reaim=True)
        res = run_closed_loop_sim(pool, doc, cfg=cfg)
        jit_evs = [e for e in res["closed_loop_events"] if e.get("event") == "aq_jit_reaim"]
        self.assertEqual(len(jit_evs), 1)
        self.assertEqual(jit_evs[0]["revealed_teslas"], 1)
        # Re-aimed AQ MUST stay on the same south flank (within 10.5t of 20.5, 48.5) and aim at Monolith!
        new_x, new_y = jit_evs[0]["new_xy"]
        self.assertLessEqual(math.hypot(new_x - 20.5, new_y - 48.5), 10.5)
        self.assertIn("Monolith", jit_evs[0]["targets"])

    def test_6_fireball_live_retarget_and_emergency_blocker_invis(self) -> None:
        # Target Monolith at (20, 20) surrounded by 5 widely spread closer blockers (infeasible in 1 Invis),
        # while a Revenge Tower + Firespitter cluster at (10, 18) is cleanly lockable with 0-1 Invis!
        live_defs = [
            DefenseBuilding(1, 1000077, "Monolith", 20, 20, 3, 3, hp=5000, max_hp=5000),
            DefenseBuilding(2, 1000086, "Revenge Tower", 9, 17, 3, 3, hp=5000, max_hp=5000),
            DefenseBuilding(3, 1000089, "Firespitter", 11, 19, 3, 3, hp=5000, max_hp=5000),
            DefenseBuilding(4, 1000008, "Cannon", 3, 10, 3, 3, hp=2000, max_hp=2000),
        ]
        rt = reselect_live_fireball_target((2.0, 16.0), (0.0, 0.0), live_defs, max_spells=1)
        self.assertIsNotNone(rt)
        assert rt is not None
        new_t, centers, bot, sval = rt
        self.assertIn(new_t.name, ("Revenge Tower", "Firespitter"))
        self.assertGreaterEqual(sval, 10.0)
        self.assertGreaterEqual(bot, 0.20)

        # Single-blocker emergency Invis MUST cover blocker (<= 3.75t) and NEVER cloak target (>= 4.35t)!
        blk = DefenseBuilding(10, 1000012, "Air Defense", 10, 10, 3, 3, hp=2000, max_hp=2000)
        tgt = DefenseBuilding(11, 1000077, "Monolith", 15, 10, 3, 3, hp=5000, max_hp=5000)
        cxy = compute_single_blocker_invis_xy(blk, tgt)
        self.assertIsNotNone(cxy)
        assert cxy is not None
        self.assertLessEqual(math.hypot(cxy[0] - blk.cx, cxy[1] - blk.cy), 3.75)
        self.assertGreaterEqual(math.hypot(cxy[0] - tgt.cx, cxy[1] - tgt.cy), 4.35)


if __name__ == "__main__":
    unittest.main()
