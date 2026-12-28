"""Unit tests for P4.10.6 Night 2 pre-flight fixes (Furnace reserve, Recall reschedule, Healer micro-gene dedup)."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import unittest

from src.planning.macro_plan import (
    FURNACE_ID,
    GRAND_WARDEN_ID,
    HEALER_UNIT_ID,
    RECALL_SPELL_ID,
    SUPER_MINION_ID,
    analyze_base,
    compile_macro_plan,
)
from src.planning.macro_search import _compiled_action_signature, generate_initial_macro_plans
from src.sim.base_loader import BATCH1_DIR, load_th19_layout_as_legend1_doc
from src.sim.closed_loop_sim import ClosedLoopConfig, run_closed_loop_sim
from src.skills.lane_support import LaneSupport


class _RecallSupportStubPool:
    """Stub pool simulating an early low-HP GW emergency Recall to test recall_furnace / recall_sm rescheduling."""

    def __init__(self, *, gw_emergency_tick: int = 1800, trigger_gw_sm_borrow: bool = False):
        self.gw_emergency_tick = gw_emergency_tick
        self.trigger_gw_sm_borrow = trigger_gw_sm_borrow
        self.sent: list[tuple[int, dict]] = []

    @contextmanager
    def session(self, doc):
        self.session_doc = doc
        yield self

    def live_step(self, tick, cmds, **kw):
        for c in cmds:
            self.sent.append((int(c["c"]["base"]["t"]), c))
        done = tick >= 9000
        out = {
            "stars": 2 if done else 0,
            "destruction": 80 if done else 20,
            "finalTick": min(tick, 9000),
            "endTick": self.session_doc["end_tick"],
            "scoreFinalized": done,
            "contextFinished": done,
            "ended": done,
            "commandApplied": [True for _ in cmds],
            "pendingCommands": 0,
        }
        if kw.get("buildings"):
            # Expose an outer defense near GW when trigger_gw_sm_borrow=True so gw_protection borrows SM!
            bldgs = []
            for b in self.session_doc["level"]["buildings"]:
                bldgs.append({"id": b["id"], "dataId": b["data"], "hp": 3000, "maxHp": 3000})
            out["frame"] = {"tick": tick, "buildings": bldgs}
        if kw.get("actors"):
            # GW alive at (45, 5), drops to 0.70 early if borrowing SM, then 0.25 at gw_emergency_tick!
            if tick < 450:
                af, avf = [tick, []], [tick, []]
            else:
                if tick >= self.gw_emergency_tick and tick < self.gw_emergency_tick + 70:
                    hp = 250.0
                elif self.trigger_gw_sm_borrow and 900 <= tick < 1400:
                    hp = 680.0
                else:
                    hp = 950.0
                af = [tick, [[101, GRAND_WARDEN_ID, int(45.0 * 512), int(5.0 * 512), hp, 1000.0]]]
                avf = [tick, [[101, 0, 0, 0, 0, 0]]]
            out["actorFrame"] = af
            out["actorVisualFrame"] = avf
        return out


class TestP4106Night2Preflight(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.doc_06 = load_th19_layout_as_legend1_doc(BATCH1_DIR / "th19-atrasis-06.json")
        cls.base_06 = analyze_base(cls.doc_06["level"])
        cls.plan_06 = generate_initial_macro_plans(
            cls.doc_06, base_analysis=cls.base_06, max_candidates=4, support_policy="gm_v3"
        )[0]

    def test_1_healer_offset_micro_gene_not_collapsed_by_dedup(self) -> None:
        p0 = replace(self.plan_06, healer_offset_ticks=0)
        p2 = replace(self.plan_06, healer_offset_ticks=-2)
        c0 = compile_macro_plan(p0, self.doc_06, base_analysis=self.base_06)
        c2 = compile_macro_plan(p2, self.doc_06, base_analysis=self.base_06)
        h0 = [e["c"]["base"]["t"] for e in c0["cmd"] if e["ct"] == 7962 and e["c"].get("d") == HEALER_UNIT_ID]
        h2 = [e["c"]["base"]["t"] for e in c2["cmd"] if e["ct"] == 7962 and e["c"].get("d") == HEALER_UNIT_ID]
        self.assertEqual(len(h0), 5)
        self.assertEqual(len(h2), 5)
        self.assertEqual([a - b for a, b in zip(h0, h2)], [2, 2, 2, 2, 2])
        self.assertNotEqual(_compiled_action_signature(c0), _compiled_action_signature(c2))

    def test_2_lane_support_preserves_recall_furnace_when_no_opening_furnace(self) -> None:
        # Simulate a plan where opening Furnace #1 had no safe tile so ONLY recall_furnace exists in plan_cmds!
        plan_cmds = [
            {"ct": 7962, "c": {"base": {"t": 5000}, "d": FURNACE_ID, "x": 1000, "y": 24000}},
        ]
        cancelled: set[int] = set()
        lane = {
            "push": 3200,
            "center": (25.0, 2.0),
            "blast": (37.0, 14.0),
            "reserve_recall_oven": True,
            "roles": {0: "recall_furnace"},
            "walls": [],
        }
        ls = LaneSupport(lane, self.base_06, self.doc_06["attacker"], plan_cmds, cancelled)
        self.assertNotIn(0, cancelled, "recall_furnace must NOT be cancelled when opening Furnace #1 is absent!")
        self.assertEqual(ls.ovens, 1, "Remaining dynamic ovens should be cap(2) - reserved(1) = 1")

    def test_3_early_recall_reschedules_recall_furnace_and_sm_without_double_deploy(self) -> None:
        # Planned Recall is at ~72s (4500t), Recall Furnace at 4700t, Recall SM at 4875t.
        # Early Emergency Recall fires at ~1800t -> Redeploy ~1865t -> recall_furnace & recall_sm MUST move to ~2015t / ~2175t!
        cdoc = compile_macro_plan(
            replace(self.plan_06, gw_walk_s=1.5, recall_plan_s=72.0),
            self.doc_06,
            base_analysis=self.base_06,
        )
        # Ensure we test the single-furnace recall_furnace case too
        pool = _RecallSupportStubPool(gw_emergency_tick=1800, trigger_gw_sm_borrow=False)
        cfg = ClosedLoopConfig(
            enable_fireball=False,
            enable_recall=True,
            enable_gw_protection=False,
            enable_gw_escort_binding=True,
            enable_ff_gate=False,
            enable_jit_aq_reaim=False,
            enable_snipe_reaim=False,
            enable_support_spells=False,
            enable_revive=False,
        )
        res = run_closed_loop_sim(pool, cdoc, cfg=cfg)
        evs = res["closed_loop_events"]
        resched_oven = [e for e in evs if e.get("event") == "rescheduled_recall_furnace"]
        resched_sm = [e for e in evs if e.get("event") == "rescheduled_recall_sm"]
        self.assertEqual(len(resched_oven), 1, f"Expected rescheduled_recall_furnace, got {evs}")
        self.assertEqual(len(resched_sm), 1, f"Expected rescheduled_recall_sm, got {evs}")
        self.assertLess(resched_oven[0]["to_tick"], 2600, "recall_furnace should reschedule right after early redeploy!")
        self.assertLess(resched_sm[0]["to_tick"], 2800, "recall_sm should reschedule right after early redeploy!")

        # Verify unit caps are strictly respected (no double-deployment of Furnace or Super Minion!)
        executed = res["executed_commands"]
        cap = {int(u["id"]): int(u["cnt"]) for u in self.doc_06["attacker"]["units"]}
        ovens_sent = sum(1 for c in executed if c["ct"] == 7962 and c["c"].get("d") == FURNACE_ID)
        sms_sent = sum(1 for c in executed if c["ct"] == 7962 and c["c"].get("d") == SUPER_MINION_ID)
        self.assertGreaterEqual(ovens_sent, 1)
        self.assertLessEqual(ovens_sent, cap[FURNACE_ID])
        self.assertLessEqual(sms_sent, cap[SUPER_MINION_ID])

    def test_4_borrowed_recall_sm_is_not_double_deployed_on_reschedule(self) -> None:
        # When gw_protection borrows the queued recall_sm before Recall, rescheduling MUST NOT re-emit it!
        cdoc = compile_macro_plan(
            replace(self.plan_06, gw_walk_s=1.5, recall_plan_s=72.0),
            self.doc_06,
            base_analysis=self.base_06,
        )
        pool = _RecallSupportStubPool(gw_emergency_tick=1800, trigger_gw_sm_borrow=True)
        cfg = ClosedLoopConfig(
            enable_fireball=False,
            enable_recall=True,
            enable_gw_protection=True,
            enable_gw_escort_binding=True,
            enable_ff_gate=False,
            enable_jit_aq_reaim=False,
            enable_snipe_reaim=False,
            enable_support_spells=False,
            enable_revive=False,
        )
        res = run_closed_loop_sim(pool, cdoc, cfg=cfg)
        executed = res["executed_commands"]
        cap = {int(u["id"]): int(u["cnt"]) for u in self.doc_06["attacker"]["units"]}
        sms_sent = sum(1 for c in executed if c["ct"] == 7962 and c["c"].get("d") == SUPER_MINION_ID)
        ovens_sent = sum(1 for c in executed if c["ct"] == 7962 and c["c"].get("d") == FURNACE_ID)
        self.assertLessEqual(sms_sent, cap[SUPER_MINION_ID])
        self.assertLessEqual(ovens_sent, cap[FURNACE_ID])


if __name__ == "__main__":
    unittest.main()
