# Changelog

All notable changes to `coc-fbsm-ai` are documented in this file.

## [0.2.0] - 2027-01-01

### Added
- **Full 6-Garrison Multi-CC Defense Modeling** (`src/sim/garrison.py`, `src/skills/garrison_budget.py`): Expanded evaluation and Fog-of-War zero-cheat CC tracking from single `4× Ice Golem` (`v0.1.0`) to all 6 TH19 competitive CC configurations (`ice2_hunters5`, `ice4`, `ice2_golem`, `hunters6_archers6_furnace`, `furnace_ice2_hunters2`, `hunters_furnace`).
- **Guardian-Aware Gating, Smasher Counterplay & 3-Invis Deep Fireball** (`src/skills/push_resilience.py`, `src/skills/warden_intercept.py`, `src/planning/macro_plan.py`):
  - Combined package verified on 200 TH19 bases × 4 independent execution seeds × 6 CCs (`4,800` conditions/arm, `extra == 0`): `<2★ 7.08% → 4.50%` (`-2.58 pp`, paired 10k-bootstrap 95% CI `[-4.88, -0.35]`), `3★ 26.77% → 29.04%` (`+2.27 pp`, CI `[-0.94, +5.48]`), mean destruction `90.72% → 91.82%`.
  - On 53 Smasher bases: `3★ 18.24% → 23.58%`, `<2★ 8.81% → 4.32%`.
- **Standalone Next-Gen 25s Search Engine & Historical Incumbent Replacement** (`src/planning/fast_search.py`, `src/planning/paired_runoff.py`, `src/planning/route_value.py`):
  - Self-contained `src/planning/fast_search.py` with zero `benchmarks/` dependencies, unified `candidate_scorer` hook, explicit degraded-fallback metadata (`evaluated`, `fallback_compiled`, `fallback_reason`, `valid_screen_count`), full `200/200` `datasets/night2_splits.csv` layout & replay loading, `is_final_score` compaction parity, and standalone offline regression suite (`tests/test_v020_fast_search_standalone.py`).
  - Alternating 25s wall-clock comparison (`1s6c` vs `3s2c`) on 33 `reserve` bases × 4 execution seeds × 6 CCs (`792` conditions/arm, `extra == 0`): `33/33` (100%) on-time delivery; `3s2c` traded `3★ 23.11% → 22.35%` (`-0.76 pp`, CI `[-4.55, +3.03]`) for `<2★ 16.79% → 13.76%` (`-3.03 pp`, CI `[-7.83, +0.76]`) with observed P95 `23.76s → 22.40s`.
  - 32-base candidate loss funnel audit (8 sampled candidates/base): in-sample post-hoc `pool_best` (`29.82%`) vs `finalist_best` (`25.65%`) showed a `4.17 pp` gap (12/32 bases had a sampled eliminated candidate outscore Top-3 finalists); `1s6c` selected `20.57%` (`<2★ 9.24%`), `3s2c` selected `23.57%` (`<2★ 8.20%`); replacing seat #3 with an offline historical incumbent on known bases reached `28.65%` 3★ (`<2★ 8.59%`).
- **Opt-In Closed-Loop Experimental Skills (Default Off)**:
  - Dynamic closed-loop Wizard endgame cleanup with private step isolation (`src/skills/wizard_cleanup.py`, `src/sim/wizard_steps.py`): 20-base balanced 9-arm ablation (10 stable + 10 timeout bases, `4,320` sims) confirmed `751/751` observed deployments and `S → G` `+4.79 pp` (`260 → 283/480`, `1★ 1 → 7` with all 6 new 1★ from one repeated seed `b4-228/882102`); reproducing `G` requires explicit `wizard_gate="open"` preset alongside 8 RL + 2 Wizards (default stays 9 RL).
  - Opt-in tactical support helpers for Flame Flinger mobile-threat waiting, dynamic 2nd Barcher flanking, and single-target Inferno lock tracking (`src/skills/tactical_support.py`, `src/skills/p41111_support.py`, `src/skills/review_tactics.py`).
- **Reproducible `v0.2.0` Benchmark CSVs & Expanded Pure-Python CI**:
  - Added 4 per-base reproducible CSVs under `benchmarks/results/` (`night4_200base_per_base.csv`, `live25s_v2_3s2c_33reserve.csv`, `funnel_32dev_p4119c.csv`, `wizard_p0_20base_ablation.csv`, documented in `DATASET.md`) verified by `benchmarks/results/reproduce_tables.py` and `tests/test_release_integrity.py`.
  - Expanded pure-Python zero-dependency test suite from 16 test files (`v0.1.0`) to 27 test files (`145` tests).

### Fixed
- **Closed-Loop `aq_wb` `ice_drops` Tracking Bug** (`src/sim/closed_loop_sim.py`): Recorded Ice Golem drop positions whenever `aq_wb_active` is enabled (not only when `"wall"` review tags are present).
- **Emergency `recall_cast` Out-of-Bounds Coordinate Clamp** (`src/sim/closed_loop_sim.py`): Clamped spell and recall coordinates to `[0.1, 49.9]` tiles, eliminating all `status 5` out-of-bounds command rejections observed in Night 4.
- **Exact Replay End-Tick Scoring Fidelity** (`src/sim/replay_evidence.py`): Preserved actual `final_tick` for native score verification instead of truncating verification labels to display length.

## [0.1.0] - 2026-12-27

### Added
- Initial public Research Preview release of `coc-fbsm-ai`: TH19 Legend I Fireball Super Minion hierarchical tactical planner (`MacroPlan` + 4-gene `gm_v3` evolutionary search), 8 pure-Python closed-loop skills, empirical touch/latency noise model, 200 D4-unique TH19 layouts, Night 2 & 25s v1 reproducible CSVs, and pure-Python CI.
