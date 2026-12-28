import unittest
from src.sim.noise_model import (NOISE_PROFILES, ExecutionNoiseInjector, apply_noise_profile,
                                 guard_action_ticks, _residuals)


def cmd(t, d, x=3000, ct=7962):
    return {"ct": ct, "c": {"d": d, "x": x, "y": 10000, "base": {"t": t}}}


class TestLiveNoise(unittest.TestCase):
    def test_repeatable_and_no_double_jitter(self):
        profile = NOISE_PROFILES["calibrated"]
        doc = {"timestamp": 100, "cmd": [cmd(30, 1), cmd(31, 2, 24000), cmd(100, 3, 24000)]}
        out = apply_noise_profile(doc, profile, seed=13)
        self.assertEqual(out, apply_noise_profile(doc, profile, seed=13))
        self.assertEqual(out["timestamp"], 100)
        self.assertEqual(doc["cmd"][1]["c"]["base"]["t"], 31)
        inj = ExecutionNoiseInjector(profile, seed=13)
        for orig, changed in zip(doc["cmd"], out["cmd"]):
            c = changed["c"]
            dt = c["base"]["t"]
            self.assertEqual([c[k]-orig["c"][k] for k in ("x","y")],
                             list(inj.sample_xy_offset(dt)))
        self.assertGreaterEqual(out["cmd"][1]["c"]["base"]["t"], out["cmd"][0]["c"]["base"]["t"]+44)

    def test_guard_uses_slack(self):
        plan = [cmd(20, 1), cmd(21, 2), cmd(22, 3), cmd(200, 3)]
        self.assertEqual(guard_action_ticks(plan, [20,21,22,200], serial=True), [20,24,28,200])
        self.assertEqual(guard_action_ticks(plan, [20,21,22,200]), [20,21,22,200])
        plan = [cmd(20,26000053,ct=7495), cmd(21,0,ct=7760)]
        self.assertEqual(guard_action_ticks(plan, [20,21], serial=True), [20,84])

    def test_zoom_boundary_and_rng_streams(self):
        inj = ExecutionNoiseInjector(NOISE_PROFILES["calibrated"], seed=5)
        data = _residuals()
        other = ExecutionNoiseInjector(inj.profile, seed=5)
        for zoom, group in ((.35,"wide"),(.36,"mid"),(.55,"close")):
            self.assertEqual(inj.zoom_group(0, zoom), group)
            for t in range(50):
                self.assertIn(list(inj.sample_xy_offset(t, zoom=zoom)), data["xy"][group])
                self.assertEqual(inj.sample_tick_offset(), other.sample_tick_offset())
