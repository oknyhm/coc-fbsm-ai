# CoC-FBSM-AI (`coc-fbsm-ai`) · `v0.2.0`

[![Offline Unit Tests](https://github.com/oknyhm/coc-fbsm-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/oknyhm/coc-fbsm-ai/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/oknyhm/coc-fbsm-ai)](https://github.com/oknyhm/coc-fbsm-ai/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Pure Python Core](https://img.shields.io/badge/Core-Zero%20External%20Deps-brightgreen.svg)](pyproject.toml)

> **《部落冲突》19 本传奇一「火球超亡（Fireball Super Minion）」离线战术规划与闭环控制 AI。**  
> [English](README_EN.md) · [更新日志](CHANGELOG.md) · [实验报告](docs/benchmarks.md) · [系统架构](docs/architecture.md) · [战术知识库](docs/tactical-playbook.md) · [数据集边界](DATASET.md) · [参与贡献](CONTRIBUTING.md)

给 AI 一张结构化 19 本阵型 JSON，它基于**分层战术规划 + 计算几何求解 + 事件驱动闭环控制 + 有限时间抗噪搜索**自主决定火球与 1/2/3 隐身落点、三震+龙爵+女王斩杀路线、投石车排雷清边与残局控场。**当前版本为启发式规划 + 进化搜索，尚未引入神经网络（P6 轻量排序模型为下一里程碑）。**

| 维度 | 当前状态（`v0.2.0`） |
|---|---|
| 目标环境 | TH19 · Legend I（`battleModifier=92000001`，**全 6 种主流防守援军** + 三大本守卫） |
| 核心闭环库 | 15 个纯 Python 决策/辅助模块（`src/skills/`，含守卫门控、粉碎手反制、迷雾援军预算与 Opt-in 动态法师） |
| 开源数据与复算 | 200 张 D4 唯一 TH19 布局 + **6 份可一键复算逐阵 CSV**（全部由 `test_release_integrity.py` CI 守护） |
| 三级复现边界 | ① **CSV 复算**（纯 Python 覆全 6 表）；② **公开 200 阵静态规划与 v2 搜索试跑**；③ **私有新研究阵重跑**（`v0.2.0` 4 份新表阵型 ID 独立于旧 `layouts/`，见 [DATASET.md](DATASET.md)） |
| 依赖边界 | **纯 Python 零外部依赖**运行静态规划、数据复算与 27 组离线单测；**完整战斗仿真与回放**需上游原生引擎 |

### 演示与静态蓝图

| 前戏：双隐身控圆 + 永王火球 + 2 地震 | 中段：先 3 震 → 龙爵火箭背包 → 女王瞬箭 |
| :---: | :---: |
| ![隐身精准火球前戏](docs/media/fbsm2.gif) | ![三震龙爵女王组合技](docs/media/fbsm3.gif) |

![静态战术规划可视化示例](docs/media/tactical_plan_demo.svg)

---

## 快速开始（纯 Python，零依赖）

```bash
git clone https://github.com/oknyhm/coc-fbsm-ai.git
cd coc-fbsm-ai

python -m examples.quickstart                 # 静态规划最小示例（输出 12 火球落点 / 16 方案）
python -m examples.visualize_plan             # 生成 SVG 静态战术蓝图
python benchmarks/results/reproduce_tables.py # 一键复算全部 v0.1.0 / v0.2.0 实验表格
python -m unittest discover -s tests -p "test_*.py" -v
```

---

## 核心已验证结果（均可用 `reproduce_tables.py` 一键复算）

所有主实验均在独立留出 `empirical` 噪声条件下评估（`extra == 0`）。完整分项表、按阵 10,000 次重采样 95% 区间、Opt-in 配置预设与实验局限请见 **[docs/benchmarks.md](docs/benchmarks.md)**：

| 基准 | 样本与条件 | 核心结果 | 口径要点 |
|---|---|---|---|
| **Night 2 等预算 A/B** (`v0.1.0`) | 12 阵 × 16 种子（4 冰人） | `lane_v2` `1.0%` → **`gm_v3` `21.4%`** 3★；`<=1★` `10.4% → 2.6%` | 同预算 116 选案仿真/阵 |
| **Night 2 大普查** (`v0.1.0`) | 198 阵 × 16 种子（4 冰人） | 事前单案 **`21.31%`** 3★（`<=1★ 6.1%`）；多轮事后覆盖 `72.2%` | 区分事前单局与事后覆盖 |
| **Night 4 组合升级** (`v0.2.0`) | 200 阵 × 4 种子 × 6 援军（4,800 条件/臂） | **`<2★` `7.08% → 4.50%`**（`-2.58pp`，CI `[-4.88, -0.35]`）；3★ `26.77% → 29.04%`（CI `[-0.94, +5.48]`） | 守卫门控 + 粉碎手反制 + 3 隐身组合；粉碎手 53 阵 3★ `18.24% → 23.58%` |
| **25 秒交替墙钟对照** (`v0.2.0`) | 33 `reserve` 阵 × 4 种子 × 6 援军（792 条件/臂） | 两臂 **`33/33`（100%）≤25s**；`1s6c` `23.11%` / `<2★ 16.79%`，`3s2c` `22.35%` / **`<2★ 13.76%`** | 观察 P95 `23.76s → 22.40s`；以少量高波动 3★ 换低星风控 |
| **候选漏斗与替补保底** (`v0.2.0`) | 32 `paired_dev` 阵 × 24 条件（抽查 8 候选/阵） | `pool_best` `29.82%` → `finalist_best` `25.65%` → `3s2c` `23.57%` → **替补冠军 `28.65%`**（`<2★ 8.59%`） | `4.17pp` 为同批事后差值；冠军保底依赖已知阵离线历史解 |
| **动态闭环法师消融** (`v0.2.0` Opt-in) | 10 稳定 + 10 超时阵 × 24 条件（9 臂 4,320 局） | 影子 `S` `54.17%` → **安全格 `G` `58.96%`**（`S→G +4.79pp`，确认部署 `751/751`，`1★ 1→7`） | 新增 6 局 1★ 全来自 `b4-228/882102`；默认仍为 9 球，复现 `G` 需显式 `wizard_gate="open"` |

---

## 接入原生离线引擎（战斗仿真与回放播放）

完整仿真、搜索与可视化回放依赖 MIT 开源上游 **[NathanNT/clash-battle-engine](https://github.com/NathanNT/clash-battle-engine)**（x86_64 Linux / WSL2 + `bubblewrap`）：

1. 按上游 [Resident Simulation Library](https://github.com/NathanNT/clash-battle-engine/blob/main/tools/clash-replay/README.md#first-combat) 与 [Linux/WSL2 Userland 指南](https://github.com/NathanNT/clash-battle-engine/blob/main/tools/village-viewer/README.md#linux-x86-64-or-wsl2) 准备运行时，确认 `verify_reference.py` 输出 `3 stars, 100%, final tick 1316`；
2. 配置环境变量并运行基准或搜索：
   ```bash
   export COC_ENGINE_DIR=/path/to/clash-battle-engine
   export COC_ANDROID_ARCHIVE=/path/to/android-api34-x86_64.tar
   python3 benchmarks/p4_10_7_25s_bench.py
   ```
3. 将 [examples/replays/](examples/replays/) 导入上游 [Village Viewer](https://github.com/NathanNT/clash-battle-engine/blob/main/tools/village-viewer/README.md)（配合 [ClashKingAssets](https://github.com/ClashKingInc/ClashKingAssets) 本地贴图）即可可视化回放。

---

## 仓库结构与文档导航

```text
coc-fbsm-ai/
├── src/planning/   # MacroPlan、几何组合技、四基因搜索、v1/v2 25s 搜索引擎、风控选优
├── src/skills/     # 15 个纯 Python 闭环技能与 Opt-in 战术模块（火球/召回/守卫/援军/法师等）
├── src/sim/        # 闭环仿真器、6 援军装配、BattleState、实测噪声模型、D4 加载与漂移对齐
├── layouts/        # 200 张 D4 唯一 TH19 公开布局（共 237 份去敏 JSON）
├── datasets/       # D4 切分、双 SHA-256 清单、3 份匿名仿真模板
├── benchmarks/     # 基准脚本 + results/ 6 份逐阵可复算 CSV 与 reproduce_tables.py
├── tests/          # 27 个纯 Python 离线测试文件（含 200/200 哈希与复算一致性校验）
└── docs/           # 完整技术与实验文档（见下）
```

- [docs/benchmarks.md](docs/benchmarks.md)：`v0.1.0` / `v0.2.0` 完整实验表、置信区间、Opt-in 预设与口径边界
- [docs/architecture.md](docs/architecture.md)：分层软件架构、事件驱动自适应步进与 15 个技能模块索引
- [docs/tactical-playbook.md](docs/tactical-playbook.md)：19 本火球超亡战术硬约束（含 3 隐身、6 援军与粉碎手反制）
- [docs/sim-to-real.md](docs/sim-to-real.md)：Sim-to-Real 三类确定性漂移对齐、四段延迟与实测误差分布
- [docs/system-engineering-guide.md](docs/system-engineering-guide.md)：全链路系统工程原理笔记（纯架构原理，不含敏感脚本）
- [docs/roadmap.md](docs/roadmap.md) · [DATASET.md](DATASET.md) · [CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.md](CONTRIBUTING.md)

---

## 致谢与免责声明

感谢核心开源参考：[NathanNT/clash-battle-engine](https://github.com/NathanNT/clash-battle-engine)（MIT）、[oknyhm/coc_link_converter](https://github.com/oknyhm/coc_link_converter)、[Jason-XII/daybreak-cr](https://github.com/Jason-XII/daybreak-cr)、[ClashKingInc/ClashKingAssets](https://github.com/ClashKingInc/ClashKingAssets)。  
感谢 Bunoゝ / 浅夏灬晴天 / 虺HT / FACAI__ / Amoo / Synthé 等在火球拆阵领域深耕的玩家与创作者。

> 源码采用 [MIT License](LICENSE)，数据与素材使用边界见 [DATASET.md](DATASET.md)。本项目仅用于离线游戏 AI 研究，与 Supercell 无关，**不包含**任何游戏二进制（`.apk`/`.so`）、官方贴图、内存读写或实机自动脚本。
