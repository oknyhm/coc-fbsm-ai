"""Unit tests for P4: base_loader D4 splits, deployable grid, MacroPlan compiler, and Revive skill."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.sim.base_loader import BATCH1_DIR, build_batch1_splits, load_th19_layout_as_legend1_doc
from src.sim.battle_state import DRAGON_DUKE_ID, ARCHER_QUEEN_ID, UnitSnapshot
from src.sim.fireball_solver import DefenseBuilding
from src.planning.macro_plan import analyze_base, compile_macro_plan
from src.planning.macro_search import generate_initial_macro_plans
from src.skills.revive import decide_revive_cast
from src.skills.support_spells import decide_freeze_cast, decide_ice_block_cast, decide_poison_cast


class TestP4Macro(unittest.TestCase):
    def test_d4_splits_and_batch1_loader(self) -> None:
        # Never overwrite formal datasets/th19_splits.json during unit tests!
        splits = build_batch1_splits(save=False)
        self.assertGreaterEqual(splits["total_layouts"], 95)
        self.assertEqual(splits["counts"]["debug"], 10)
        self.assertEqual(splits["counts"]["val"], 15)
        self.assertEqual(splits["counts"]["test"], 15)
        # Zero overlap across splits
        sets = [set(splits[k]) for k in ("debug", "train", "val", "test")]
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                self.assertEqual(len(sets[i] & sets[j]), 0)

        p0 = BATCH1_DIR / f"{splits['debug'][0]}.json"
        doc = load_th19_layout_as_legend1_doc(p0)
        self.assertEqual(doc["battleModifier"], 92000001)
        self.assertGreater(len(doc["level"]["buildings"]), 300)

    def test_macro_compiler_legal_tiles_and_inventory(self) -> None:
        doc = json.loads((ROOT / "datasets/replays/unstable/replay6_ts1798185911_sim.json").read_text(encoding="utf-8"))
        base = analyze_base(doc["level"])
        self.assertGreaterEqual(len(base.fb_candidates), 3)
        plans = generate_initial_macro_plans(doc, base_analysis=base, max_candidates=12)
        self.assertGreaterEqual(len(plans), 6)

        atk = doc["attacker"]
        u_cap = {int(r["id"]): int(r["cnt"]) for r in atk["units"]}
        for r in atk["sieges"]:
            u_cap[int(r["id"])] = int(r["cnt"])
        s_cap = {int(r["id"]): int(r["cnt"]) for r in atk["spells"]}
        for r in atk["alliance_units"]:
            if 26000000 <= int(r["id"]) < 27000000:
                s_cap[int(r["id"])] = s_cap.get(int(r["id"]), 0) + int(r["cnt"])

        for pl in plans[:4]:
            cdoc = compile_macro_plan(pl, doc, base_analysis=base)
            u_cnt = Counter()
            s_cnt = Counter()
            for e in cdoc["cmd"]:
                ct = int(e["ct"])
                c = e["c"]
                if ct == 7962:
                    u_cnt[int(c["d"])] += 1
                    ix = max(0, min(49, int(c["x"] / 512.0)))
                    iy = max(0, min(49, int(c["y"] / 512.0)))
                    self.assertTrue(base.deployable[iy][ix], f"Illegal deploy tile ({ix},{iy}) for {c['d']}")
                elif ct == 7495:
                    s_cnt[int(c["d"])] += 1
            for did, cnt in u_cnt.items():
                self.assertLessEqual(cnt, u_cap.get(did, 0), f"Exceeded unit {did}: {cnt} > {u_cap.get(did, 0)}")
            for sid, cnt in s_cnt.items():
                self.assertLessEqual(cnt, s_cap.get(sid, 0), f"Exceeded spell {sid}: {cnt} > {s_cap.get(sid, 0)}")

    def test_revive_priority(self) -> None:
        # Before 145s: AQ down should NOT consume Revive; Dragon Duke down SHOULD!
        down = {ARCHER_QUEEN_ID: (5000, (20.0, 20.0))}
        self.assertIsNone(decide_revive_cast(5200, first_deploy_tick=200, down_heroes=down, revives_remaining=1))
        down[DRAGON_DUKE_ID] = (5050, (25.0, 30.0))
        dec = decide_revive_cast(5200, first_deploy_tick=200, down_heroes=down, revives_remaining=1)
        self.assertIsNotNone(dec)
        assert dec is not None
        self.assertEqual(dec.hero_id, DRAGON_DUKE_ID)
        # After 145s (t=9600): AQ down CAN be revived!
        dec_late = decide_revive_cast(9600, first_deploy_tick=200, down_heroes={ARCHER_QUEEN_ID: (9400, (20.0, 20.0))}, revives_remaining=1)
        self.assertIsNotNone(dec_late)
        assert dec_late is not None
        self.assertEqual(dec_late.hero_id, ARCHER_QUEEN_ID)

    def test_closed_loop_support_spells(self) -> None:
        aq_low = UnitSnapshot(ARCHER_QUEEN_ID, 22.0, 18.0, 0.42, True)
        heroes = {ARCHER_QUEEN_ID: aq_low}
        ib = decide_ice_block_cast(heroes)
        self.assertIsNotNone(ib)
        assert ib is not None
        self.assertEqual(ib.cast_tile_xy, (22.0, 18.0))

        # Ice Golems alone MUST NOT trigger Poison (4x Ice Golem CC rule)!
        only_ice_golems = [(4000034, 24.0, 19.0), (4000035, 24.5, 19.5), (4000058, 25.0, 19.2)]
        self.assertIsNone(decide_poison_cast(heroes, only_ice_golems))

        # TH Guardian Logger (滚木手 = 4000183) MUST trigger Poison with top priority!
        with_guardian = only_ice_golems + [(4000183, 26.0, 19.0), (28000001, 20.0, 21.0)]
        po = decide_poison_cast(heroes, with_guardian)
        self.assertIsNotNone(po)
        assert po is not None
        self.assertIn("poison_guardian_4000183", po.reason)

        defs = [
            DefenseBuilding(1, 1000077, "Monolith", 24, 20, 3, 3, hp=5000, max_hp=5000),
            DefenseBuilding(2, 1000027, "Inferno Tower", 26, 20, 2, 2, hp=4000, max_hp=4000),
        ]
        fr = decide_freeze_cast(heroes, defs)
        self.assertIsNotNone(fr)


if __name__ == "__main__":
    unittest.main()
