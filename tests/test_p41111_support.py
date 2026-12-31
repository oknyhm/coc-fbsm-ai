"""Unit tests for P4.11.11 opt-in tactical helpers (pure Python, zero engine required)."""
from __future__ import annotations

from types import SimpleNamespace as NS
import unittest

from src.skills.p41111_support import (
    ARCHER,
    WB,
    cover_ok,
    next_bait,
    reschedule_squad,
    safe_to_reserve,
)


def _unit(x: float, y: float, hp: float = 1.0, alive: bool = True):
    return NS(tile_x=x, tile_y=y, hp_ratio=hp, alive=alive)


def _cmd(d: int) -> dict:
    return {"ct": 7962, "c": {"d": d, "x": 512, "y": 512}}


class TestP41111Support(unittest.TestCase):
    def test_next_bait_respects_wb_reserve_and_cancellation(self) -> None:
        queue = [
            [100, 1, _cmd(ARCHER), "a1"],
            [110, 2, _cmd(ARCHER), "a2"],
            [120, 3, _cmd(WB), "w1"],
            [130, 4, _cmd(WB), "w2"],
            [140, 5, _cmd(WB), "w3"],
        ]
        roles = {1: "ff_trash_snipe", 2: "ff_trash_snipe", 3: "bk_wb", 4: "bk_wb", 5: "bk_wb"}
        # Step 0 prefers archer
        self.assertEqual(next_bait(queue, roles, set(), mixed=True, step=0), (1, ARCHER))
        # Step 1 mixed with >2 WBs borrows tail WB (idx=5)
        self.assertEqual(next_bait(queue, roles, set(), mixed=True, step=1), (5, WB))
        # Once 1 WB is cancelled, only 2 WBs remain -> must NOT borrow WB, falls back to archer
        self.assertEqual(next_bait(queue, roles, {5}, mixed=True, step=1), (1, ARCHER))
        # Non-mixed mode never borrows WBs even when archers are exhausted
        self.assertIsNone(next_bait(queue, roles, {1, 2}, mixed=False, step=0))

    def test_cover_ok_gates_on_hp_healers_locks_and_heavy_fire(self) -> None:
        gw = _unit(20.0, 20.0, hp=0.85)
        helpers = [(25.0, 20.0)]
        self.assertTrue(cover_ok(gw, [1, 2, 3], helpers, [], [], False))
        # Fails on low HP, too few healers, active inferno lock, or no helper within 15t
        self.assertFalse(cover_ok(_unit(20.0, 20.0, hp=0.70), [1, 2, 3], helpers, [], [], False))
        self.assertFalse(cover_ok(gw, [1, 2], helpers, [], [], False))
        self.assertFalse(cover_ok(gw, [1, 2, 3], helpers, [], [], True))
        self.assertFalse(cover_ok(gw, [1, 2, 3], [(40.0, 40.0)], [], [], False))
        # Fails if enemy hero/headhunter/firemite is within 10t
        self.assertFalse(cover_ok(gw, [1, 2, 3], helpers, [(4000082, 25.0, 20.0, 0)], [], False))
        # Fails if covered by heavy defense (Inferno 1000027) or >2 ground defenses
        heavy = NS(cx=24.0, cy=20.0, data_id=1000027, hp=1000, hidden=False)
        self.assertFalse(cover_ok(gw, [1, 2, 3], helpers, [], [heavy], False))

    def test_reschedule_squad_shifts_and_clamps_non_negative_sorted(self) -> None:
        queue = [
            [100, 1, _cmd(ARCHER), "other"],
            [150, 2, _cmd(4000195), "barch"],
            [200, 3, _cmd(ARCHER), "other2"],
        ]
        roles = {1: "ff_trash_snipe", 2: "late_cleanup_barcher", 3: "ff_trash_snipe"}
        reschedule_squad(queue, roles, -188)
        self.assertEqual([q[1] for q in queue], [2, 1, 3])
        self.assertEqual(queue[0][0], 0)
        reschedule_squad(queue, roles, +188)
        self.assertEqual([q[1] for q in queue], [1, 2, 3])
        self.assertEqual(queue[1][0], 188)

    def test_safe_to_reserve_checks_drop_hp_healers_and_tower_distance(self) -> None:
        gw = _unit(20.0, 20.0, hp=0.80)
        towers = {11: NS(cx=30.0, cy=20.0)}
        self.assertTrue(safe_to_reserve(gw, towers, {11: 3000}, drop=0.05, healers=[1, 2, 3, 4]))
        self.assertFalse(safe_to_reserve(gw, towers, {11: 3000}, drop=0.20, healers=[1, 2, 3, 4]))
        self.assertFalse(safe_to_reserve(gw, towers, {11: 3000}, drop=0.05, healers=[1, 2, 3]))
        self.assertFalse(safe_to_reserve(gw, towers, {11: 0}, drop=0.05, healers=[1, 2, 3, 4]))
        self.assertFalse(safe_to_reserve(gw, {11: NS(cx=45.0, cy=20.0)}, {11: 3000}, drop=0.05, healers=[1, 2, 3, 4]))


if __name__ == "__main__":
    unittest.main()
