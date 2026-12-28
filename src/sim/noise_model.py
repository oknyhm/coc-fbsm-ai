"""Unified single-point execution noise model (P2 + P4.5-3).

Supports both:
  1. ``ExecutionNoiseInjector``: used inside ``closed_loop_sim.py`` to apply execution noise
     EXACTLY ONCE at the final action boundary for BOTH pre-planned commands AND dynamically
     generated / rewritten closed-loop commands (Invis solver, Recall anchor, Freeze, Poison, Revive).
  2. ``apply_noise_profile``: open-loop whole-document perturbation using the exact same noise laws.
"""
from __future__ import annotations

import copy
import json
from functools import lru_cache
from pathlib import Path
from dataclasses import dataclass, replace
import random
from typing import Any, Mapping

SKIP_JITTER_CTS = frozenset({7130, 7871, 8040})


@dataclass(frozen=True)
class NoiseProfile:
    name: str
    tick_jitter_lo: int
    tick_jitter_hi: int
    pos_sigma_st: float          # 2D radial per-tap noise (sub-tiles)
    corr_camera_sigma_st: float  # Correlated drift shared within a camera-pan segment
    corr_segment_ticks: int      # Approximate window over which camera offset correlates
    spike_prob: float = 0.0      # Probability of a pan/lag tick spike
    spike_extra_ticks: int = 0
    uniform_box_st: float | None = None  # If set, use legacy independent uniform [-box, +box]


NOISE_PROFILES: dict[str, NoiseProfile] = {
    "exact": NoiseProfile("exact", 0, 0, 0.0, 0.0, 0),
    "tier_b": NoiseProfile("tier_b", -2, 2, 0.0, 0.0, 0, uniform_box_st=16.0),
    "empirical": NoiseProfile(
        name="empirical",
        tick_jitter_lo=-2,
        tick_jitter_hi=3,
        pos_sigma_st=11.0,         # Calibrated to 1280x960 actual 8.2-16.8 st median radial error
        corr_camera_sigma_st=8.0,  # Correlated camera-pan bias across commands in same 2.5s window
        corr_segment_ticks=156,
        spike_prob=0.05,
        spike_extra_ticks=8,
    ),
    "stress": NoiseProfile(
        name="stress",
        tick_jitter_lo=-3,
        tick_jitter_hi=6,
        pos_sigma_st=20.0,
        corr_camera_sigma_st=16.0,
        corr_segment_ticks=180,
        spike_prob=0.12,
        spike_extra_ticks=18,
    ),
}


# Optional sensitivity check for zoom < 0.36. Three replay captures, 74
# stationary-plan taps, radial RMS 30.92 st. Preserve the historical timing law.
NOISE_PROFILES["empirical_wide"] = replace(
    NOISE_PROFILES["empirical"], name="empirical_wide", pos_sigma_st=30.0,
)

# Opt-in. Residuals include pixel quantization and drift, never add a second Gaussian.
NOISE_PROFILES["calibrated"] = NoiseProfile("calibrated", -3, 5, 0, 0, 156)


@lru_cache(maxsize=1)
def _residuals():
    data = json.loads(Path(__file__).with_name("live_residuals.json").read_bytes())
    data["groups"] = tuple(k for k, points in data["xy"].items() for _ in points)
    return data


class ExecutionNoiseInjector:
    """Stateful deterministic single-point execution noise injector (separates timing & tap jitter)."""

    def __init__(self, profile: NoiseProfile, *, seed: int) -> None:
        self.profile = profile
        self.seed = int(seed)
        self.enabled = profile.name != "exact"
        self._t_rng = random.Random(self.seed * 1009 + 17)
        self._xy_rng = random.Random(self.seed * 1009 + 97)
        self._seg_bias: dict[int, tuple[float, float]] = {}
        self._cum_lag = 0

    def zoom_group(self, tick, zoom=None):
        if zoom is not None:
            return "wide" if zoom < .36 else "mid" if zoom < .55 else "close"
        # No camera in the native worker. Share zoom within a segment, independent
        # of call order and the number of dynamic decisions taken on this branch.
        segment = int(tick) // max(1, self.profile.corr_segment_ticks)
        return random.Random(self.seed * 1009 + segment * 7919 + 47).choice(_residuals()["groups"])

    def sample_tick_offset(self) -> int:
        if not self.enabled:
            return 0
        p = self.profile
        if p.name == "calibrated":
            return self._t_rng.choice(_residuals()["dt"])
        dt = self._t_rng.randint(p.tick_jitter_lo, p.tick_jitter_hi)
        if p.spike_prob > 0.0 and self._t_rng.random() < p.spike_prob:
            dt += self._t_rng.randint(3, max(3, p.spike_extra_ticks))
        if p.name == "stress" and dt > p.tick_jitter_hi:
            self._cum_lag = min(20, self._cum_lag + 2)
        return dt + self._cum_lag

    def sample_xy_offset(self, tick: int, *, zoom: float | None = None) -> tuple[int, int]:
        if not self.enabled:
            return (0, 0)
        p = self.profile
        if p.name == "calibrated":
            group = self.zoom_group(tick, zoom)
            return tuple(self._xy_rng.choice(_residuals()["xy"][group]))
        if p.uniform_box_st is not None:
            box = int(round(p.uniform_box_st))
            return (self._xy_rng.randint(-box, box), self._xy_rng.randint(-box, box))
        t_key = (int(tick) // max(1, p.corr_segment_ticks)) if p.corr_segment_ticks > 0 else 0
        if t_key not in self._seg_bias:
            self._seg_bias[t_key] = (
                self._xy_rng.gauss(0.0, p.corr_camera_sigma_st * 0.707),
                self._xy_rng.gauss(0.0, p.corr_camera_sigma_st * 0.707),
            )
        bx, by = self._seg_bias[t_key]
        dx = int(round(bx + self._xy_rng.gauss(0.0, p.pos_sigma_st * 0.707)))
        dy = int(round(by + self._xy_rng.gauss(0.0, p.pos_sigma_st * 0.707)))
        return (dx, dy)

    def perturb_xy_in_place(self, cmd: dict[str, Any], tick: int, *, zoom=None) -> dict[str, Any]:
        """Apply single-point tap + camera-drift coordinate jitter once at final emission."""
        c = cmd.get("c")
        if not isinstance(c, dict) or "x" not in c or "y" not in c:
            return {}
        px, py = int(c["x"]), int(c["y"])
        if not self.enabled or int(cmd.get("ct", 0)) in SKIP_JITTER_CTS:
            return {"planned_xy_st": [px, py], "final_xy_st": [px, py], "dxy_st": [0, 0]}
        dx, dy = self.sample_xy_offset(tick, zoom=zoom)
        fx = max(0, min(25599, px + dx))
        fy = max(0, min(25599, py + dy))
        c["x"] = fx
        c["y"] = fy
        result = {"planned_xy_st": [px, py], "final_xy_st": [fx, fy], "dxy_st": [fx - px, fy - py]}
        if self.profile.name == "calibrated":
            result["zoom_group"] = self.zoom_group(tick, zoom)
        return result


def _service_ticks(prev, entry):
    """Approximate 1280x960 service time. Only charge work not absorbed by idle time."""
    a, b = prev["c"], entry["c"]
    # Median prep 15 ms same card, 62 ms switched. Exclude simultaneous
    # multi-touch from any selection charge.
    cost = 1 if prev["ct"] == entry["ct"] and a.get("d") == b.get("d") else 4
    if all(k in c for c in (a, b) for k in ("x", "y")):
        dx, dy = a["x"] - b["x"], a["y"] - b["y"]
        # Cross-map moves can include a pinch. These are provisional proxies
        # for visibility, not a full camera simulation.
        d2 = dx*dx + dy*dy
        if d2 >= (40 * 512)**2:
            cost += 40
        elif d2 >= (25 * 512)**2:
            cost += 16
    return cost


def guard_action_ticks(commands, ticks, *, serial=False):
    """Preserve dependencies under jitter. Independent troop drops and pre-casts stay free."""
    deploy, ability, spells = {}, {}, {}
    result = list(ticks)
    prev = None
    for i, entry in enumerate(commands):
        ct, did = entry["ct"], entry["c"].get("d")
        if serial and ct not in SKIP_JITTER_CTS:
            if prev is not None:
                cost = _service_ticks(commands[prev], entry)
                if cost == 1 and commands[prev]["c"].get("base", {}).get("t") == entry["c"].get("base", {}).get("t"):
                    cost = 0
                result[i] = max(result[i], result[prev] + cost)
            prev = i

        def after(idx, gap=1):
            if idx is not None:
                result[i] = max(result[i], result[idx] + gap)

        if ct == 7731:
            deploy[did] = i
        elif ct == 7060:
            after(deploy.get(did), 10)
            after(ability.get(did))
            if did == 28000002:
                for sid in (26000035, 26000010):
                    after(spells.get(sid))
            ability[did] = i
        elif ct == 7495:
            after(spells.get(did))
            if did == 26000053:
                after(deploy.get(28000002))
                after(ability.get(28000002))
            elif did == 26000010:
                after(ability.get(28000007))
                after(ability.get(28000002))
            spells[did] = i
        elif ct == 7760:
            after(spells.get(26000053), 64 if serial else 58)
    return result


def apply_noise_profile(doc: Mapping[str, Any], profile: NoiseProfile, *, seed: int) -> dict[str, Any]:
    """Generate a deterministically perturbed copy of ``doc`` under ``profile`` (open-loop helper)."""
    out = copy.deepcopy(dict(doc))
    cmds = [e for e in (out.get("cmd") or []) if int(e.get("ct", 0)) != 7871]
    if profile.name == "exact":
        out["cmd"] = cmds
        return out

    inj = ExecutionNoiseInjector(profile, seed=seed)
    calibrated = profile.name == "calibrated"
    if calibrated:
        cmds.sort(key=lambda e: (e.get("c", {}).get("base") or {}).get("t", -1))
    for e in cmds:
        ct = int(e.get("ct", 0))
        if ct in SKIP_JITTER_CTS:
            continue
        c = e.get("c")
        if not isinstance(c, dict):
            continue
        base = c.get("base")
        t_eff = 1
        if isinstance(base, dict) and "t" in base:
            t0 = int(base["t"])
            t_eff = max(1, t0 + inj.sample_tick_offset())
            base["t"] = t_eff
        if not calibrated:
            inj.perturb_xy_in_place(e, t_eff)

    def _sort_key(entry: dict[str, Any]) -> int:
        b = entry.get("c", {}).get("base")
        return int(b["t"]) if isinstance(b, dict) and "t" in b else -1

    timed = [e for e in cmds if _sort_key(e) >= 0]
    for e, t in zip(timed, guard_action_ticks(timed, list(map(_sort_key, timed)), serial=calibrated)):
        e["c"]["base"]["t"] = t
        if calibrated:
            inj.perturb_xy_in_place(e, t)
    cmds.sort(key=_sort_key)
    out["cmd"] = cmds
    return out
