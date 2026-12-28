# CoC-FBSM-AI (`coc-fbsm-ai`) · `v0.1.0 — Research Preview`

[![Offline Unit Tests](https://github.com/oknyhm/coc-fbsm-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/oknyhm/coc-fbsm-ai/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/oknyhm/coc-fbsm-ai)](https://github.com/oknyhm/coc-fbsm-ai/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Pure Python Core](https://img.shields.io/badge/Core-Zero%20External%20Deps-brightgreen.svg)](pyproject.toml)

> **A simulation-based hierarchical tactical planning, geometric optimization, and closed-loop control framework for Clash of Clans (TH19 · Legend I · Fireball Super Minion).**  
> [中文主文档](README.md) · [Dataset & Licensing](DATASET.md) · [Sim-to-Real Study](docs/sim-to-real.md) · [Full Benchmarks](docs/benchmarks.md) · [Contributing](CONTRIBUTING.md)

Given a structured TH19 village layout JSON, `coc-fbsm-ai` solves Fireball + Invisibility geometry, 3-Earthquake + Dragon Duke + Archer Queen snipe trajectories, Flame Flinger range/threat clearance, and delayed multi-hero routing, then evaluates candidate plans under explicit observation/execution latency and empirical touch-error noise. **Currently uses heuristic planning + 4-gene evolutionary search (no neural networks trained yet).**

| Item | Current Status (`v0.1.0`) |
|---|---|
| Target Setting | TH19 · Legend I (`battleModifier=92000001`, 4× Ice Golem defending CC) |
| Core Techniques | Hierarchical Planning · Computational Geometry · Closed-Loop Skills · Robust Anytime Search · Sim-to-Real Alignment |
| Open-Sourced Benchmark Set | 200 D4-unique TH19 layouts (+ full 100-base `th19-batch1`, 237 layout JSONs + 2 anonymized replay templates) |
| Historical Offline Sims | `87,764` total simulation calls (screening, noisy selection, held-out verification) |
| Closed-Loop Skills | 8 pure-Python decision modules (`src/skills/`) |
| Real-Time Search Benchmark | `25 s` wall-clock budget (warm 8-worker pool, `9 s` reserved for noisy selection) |
| Dependencies | **Pure Python stdlib** for static planning, table reproduction & unit tests; **upstream native engine required** for battle simulation |

### Visual Demos (Offline Sandbox · 4:3 Double-Row Deployment Bar)

| Opening: Dual-Invis Geometry + Warden Fireball + 2 EQ | Mid-Game: 3 EQ → Dragon Duke Dash → Instant Giant Arrow |
| :---: | :---: |
| ![Opening Fireball](docs/media/fbsm2.gif) | ![Snipe Combo](docs/media/fbsm3.gif) |

### Static Planner Blueprint (Pure Python: `python -m examples.visualize_plan`)

![Static Tactical Plan Blueprint](docs/media/tactical_plan_demo.svg)

---

## Quick Start (Pure Python, Zero External Dependencies)

```bash
git clone https://github.com/oknyhm/coc-fbsm-ai.git
cd coc-fbsm-ai

# 1. Static planning demo on an included TH19 layout (no native engine required)
python -m examples.quickstart

# 2. Reproduce every benchmark table in this README directly from committed CSVs
python benchmarks/results/reproduce_tables.py

# 3. Run the full offline test suite (includes 200/200 SHA-256 dataset verification)
python -m unittest discover -s tests -p "test_*.py" -v
```

---

## Key Verified Results (Held-Out Empirical Noise Seeds)

All metrics below are reproducible in <1 s via `python benchmarks/results/reproduce_tables.py` from [benchmarks/results/](benchmarks/results/). Note that 16 held-out empirical noise seeds per base measure execution robustness on those bases, not zero-shot generalization across 192 distinct unseen bases.

1. **Equal-Budget Planner A/B (12 dev bases × 16 held-out empirical seeds = 192 runs/arm, 116 selection sims/base)**:
   - Baseline `lane_v2`: **`2/192` (`1.0%`)** 3★, `20/192` (`10.4%`) `<=1★`, `89.6%` TH, `83.45%` mean destruction.
   - 4-gene closed-loop `gm_v3`: **`41/192` (`21.4%`)** 3★, **`5/192` (`2.6%`)** `<=1★`, **`97.4%`** TH, **`89.87%`** mean destruction.
2. **Preselected Single-Run Performance (Stage A `16/16` + Stage B `182/184` = 198 D4-unique bases × 16 seeds = 3,168 runs)**:
   - Single-run noisy 3★ rate: **`675/3168` (`21.31%`)**, `<=1★` `6.1%`, `94.0%` TH, `90.96%` mean destruction.
   - Bases with `>=1/16` 3★: `111/198` (`56.1%`); `>=2/16`: `91/198` (`46.0%`); `16/16` on this seed batch: **`4/198`**.
3. **Post-Hoc Multi-Round Coverage (Stage A+B + 110 Stage C deep-searched bases, 198 bases)**:
   - Taking `max(A+B, Stage C)` per base on `620801..620816`: **`143/198` (`72.2%`)** `>=1/16`, **`121/198` (`61.1%`)** `>=2/16`, **`7/198`** `16/16`. *(Post-hoc search-space coverage only; NOT a preselected single-shot win rate.)*
4. **25 s Wall-Clock Search Trade-Off (timing across all 16 bases; outcomes on 12 dev bases = 192 runs/arm, `budget_s=25.0`, `reserve_select_s=9.0`, warm 8-worker pool)**:

| Strategy | On-Time (all 16) | P50 / P95 / Max (all 16) | `<=1★` (dev12) | `3★` (dev12) | TH Rate (dev12) | Mean Dest (dev12) |
|---|---:|---:|---:|---:|---:|---:|
| **Plan A (`exact_only`)** | `16/16` | `23.48s / 24.27s / 24.30s` | `53/192` (`27.6%`) | **`19/192` (`9.9%`)** | `72.4%` | `87.95%` |
| **Plan B (`noisy_select`, `9s` reserve)** | `16/16` | `21.45s / 23.35s / 24.18s` | **`23/192` (`12.0%`)** | `14/192` (`7.3%`) | **`88.0%`** | `86.83%` |

---

## Native Battle Simulation (Mandatory Upstream Dependency)

While static planning, table reproduction, and unit tests run in pure Python, **executing battle simulations, search benchmarks, and replay playback requires the MIT-licensed upstream engine [NathanNT/clash-battle-engine](https://github.com/NathanNT/clash-battle-engine)** on x86_64 Linux / WSL2 with `bubblewrap`:

1. Follow upstream [Resident Simulation Library](https://github.com/NathanNT/clash-battle-engine/blob/main/tools/clash-replay/README.md#first-combat) and [Linux/WSL2 Userland Guide](https://github.com/NathanNT/clash-battle-engine/blob/main/tools/village-viewer/README.md#linux-x86-64-or-wsl2) until `verify_reference.py` passes (`3 stars, 100%, tick 1316`).
2. Point `coc-fbsm-ai` to your local checkout and run any benchmark:
   ```bash
   export COC_ENGINE_DIR=/path/to/clash-battle-engine
   export COC_ANDROID_ARCHIVE=/path/to/android-api34-x86_64.tar
   python3 benchmarks/p4_10_7_25s_bench.py
   ```
3. Inspect generated replays (including [examples/replays/](examples/replays/)) in upstream [Village Viewer / Clash Playground](https://github.com/NathanNT/clash-battle-engine/blob/main/tools/village-viewer/README.md).

---

## Acknowledgements & Disclaimer

- **[NathanNT/clash-battle-engine](https://github.com/NathanNT/clash-battle-engine)** (MIT License) — offline native battle simulation & replay viewer foundation.
- **[oknyhm/coc_link_converter](https://github.com/oknyhm/coc_link_converter)** — layout share-link & structured layout companion reference.
- **[Jason-XII/daybreak-cr](https://github.com/Jason-XII/daybreak-cr)** — inspiration in game AI & real-time strategy engineering.
- **[ClashKingInc/ClashKingAssets](https://github.com/ClashKingInc/ClashKingAssets)** — sprite assets for offline replay visualization.

Code is released under the [MIT License](LICENSE); dataset/media scope is documented in [DATASET.md](DATASET.md). This is an unofficial offline AI research project not affiliated with Supercell; it contains **no game binaries (`.apk`/`.so`), no game art assets, no memory readers, and no live-game automation/bot scripts**.
