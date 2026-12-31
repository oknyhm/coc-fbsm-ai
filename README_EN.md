# CoC-FBSM-AI (`coc-fbsm-ai`) · `v0.2.0`

[![Offline Unit Tests](https://github.com/oknyhm/coc-fbsm-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/oknyhm/coc-fbsm-ai/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/oknyhm/coc-fbsm-ai)](https://github.com/oknyhm/coc-fbsm-ai/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Pure Python Core](https://img.shields.io/badge/Core-Zero%20External%20Deps-brightgreen.svg)](pyproject.toml)

> **Offline hierarchical tactical planning, computational geometry, and closed-loop control for Clash of Clans (TH19 · Legend I · Fireball Super Minion).**  
> [中文文档](README.md) · [Changelog](CHANGELOG.md) · [Benchmarks](docs/benchmarks.md) · [Architecture](docs/architecture.md) · [Dataset](DATASET.md) · [Contributing](CONTRIBUTING.md)

Given a structured TH19 layout JSON, `coc-fbsm-ai` solves 1/2/3-Invisibility Fireball geometry, 3-EQ + Dragon Duke + Archer Queen snipes, Flame Flinger clearance, and event-driven closed-loop combat across all 6 competitive TH19 defending Clan Castle compositions. **Currently heuristic planning + evolutionary search (no neural networks yet; P6 lightweight re-ranker is next).**

| Item | Status (`v0.2.0`) |
|---|---|
| Target Setting | TH19 · Legend I (`battleModifier=92000001`, **all 6 competitive defending CCs** + 3 Guardians) |
| Closed-Loop Skills | 15 pure-Python modules (`src/skills/`, including Guardian/Smasher counterplay, Fog-of-War CC budget & opt-in dynamic Wizard cleanup) |
| Reproducibility Tiers | ① **CSV reproduction** (all 6 tables offline); ② **Public 200-layout static planning & v2 search dry-run**; ③ **Private research-panel re-runs** (`v0.2.0` CSV base IDs are disjoint from `layouts/`, see [DATASET.md](DATASET.md)) |
| Dependencies | **Pure Python stdlib** for static planning, table reproduction & 27 test suites; **upstream native engine** for battle simulation |

### Demos & Static Blueprint

| Opening: Dual-Invis + Warden Fireball + 2 EQ | Mid-Game: 3 EQ → Dragon Duke Dash → Instant Giant Arrow |
| :---: | :---: |
| ![Opening Fireball](docs/media/fbsm2.gif) | ![Snipe Combo](docs/media/fbsm3.gif) |

![Static Tactical Plan Blueprint](docs/media/tactical_plan_demo.svg)

---

## Quick Start (Pure Python, Zero Dependencies)

```bash
git clone https://github.com/oknyhm/coc-fbsm-ai.git
cd coc-fbsm-ai

python -m examples.quickstart                 # Static planner demo (12 Fireball sites / 16 plans)
python benchmarks/results/reproduce_tables.py # Reproduce every v0.1.0 & v0.2.0 summary table
python -m unittest discover -s tests -p "test_*.py" -v
```

---

## Key Verified Benchmarks (Reproducible via `reproduce_tables.py`)

All primary results use held-out `empirical` execution noise (`extra == 0`). Full tables, 10k-bootstrap 95% CIs, opt-in presets, and caveats are in **[docs/benchmarks.md](docs/benchmarks.md)**:

| Benchmark | Split & Conditions | Key Outcome | Scope Notes |
|---|---|---|---|
| **Night 2 Equal-Budget A/B** (`v0.1.0`) | 12 dev bases × 16 seeds (4 Ice Golems) | `lane_v2` `1.0%` → **`gm_v3` `21.4%`** 3★; `<=1★` `10.4% → 2.6%` | 116 selection sims/base |
| **Night 2 Survey** (`v0.1.0`) | 198 bases × 16 seeds (4 Ice Golems) | Preselected **`21.31%`** 3★ (`<=1★ 6.1%`); post-hoc coverage `72.2%` | Preselected vs post-hoc kept separate |
| **Night 4 Combined Package** (`v0.2.0`) | 200 bases × 4 seeds × 6 CCs (4,800/arm) | **`<2★` `7.08% → 4.50%`** (`-2.58 pp`, CI `[-4.88, -0.35]`); 3★ `26.77% → 29.04%` (CI `[-0.94, +5.48]`) | Combined Guardian + Smasher + 3-Invis; Smasher 53 bases `18.24% → 23.58%` |
| **25s Alternating Wall-Clock** (`v0.2.0`) | 33 `reserve` bases × 4 seeds × 6 CCs (792/arm) | **`33/33` (100%) ≤25s**; `1s6c` `23.11%` / `<2★ 16.79%`, `3s2c` `22.35%` / **`<2★ 13.76%`** | Observed P95 `23.76s → 22.40s`; trades `-0.76 pp` 3★ for `-3.03 pp` `<2★` |
| **Loss Funnel & Incumbent** (`v0.2.0`) | 32 `paired_dev` bases × 24 conditions (8 cands/base) | `pool_best` `29.82%` → `finalist_best` `25.65%` → `3s2c` `23.57%` → **seat-#3 incumbent `28.65%`** (`<2★ 8.59%`) | `4.17 pp` is in-sample post-hoc; incumbent uses offline history on known bases |
| **Opt-In Dynamic Wizard P0** (`v0.2.0`) | 10 stable + 10 timeout bases × 24 conditions (9 arms) | Shadow `S` `54.17%` → **safe-grid `G` `58.96%`** (`S→G +4.79 pp`, `751/751` observed spawns, `1★ 1→7`) | All 6 new `1★` from `b4-228/882102`; default stays 9 RL (`G` needs `wizard_gate="open"`) |

---

## Native Battle Simulation & Acknowledgements

Full battle simulation, search benchmarks, and replay playback require the MIT-licensed upstream engine **[NathanNT/clash-battle-engine](https://github.com/NathanNT/clash-battle-engine)** on x86_64 Linux / WSL2 with `bubblewrap` (setup details in [docs/architecture.md](docs/architecture.md#四必要上游依赖原生仿真引擎对接nathanntclash-battle-engine)).

Acknowledgements: [NathanNT/clash-battle-engine](https://github.com/NathanNT/clash-battle-engine) (MIT) · [oknyhm/coc_link_converter](https://github.com/oknyhm/coc_link_converter) · [Jason-XII/daybreak-cr](https://github.com/Jason-XII/daybreak-cr) · [ClashKingInc/ClashKingAssets](https://github.com/ClashKingInc/ClashKingAssets).

Code is [MIT Licensed](LICENSE); dataset/media scope is in [DATASET.md](DATASET.md). Unofficial offline AI research project unaffiliated with Supercell — **no game binaries (`.apk`/`.so`), game art assets, memory readers, or live automation scripts**.
