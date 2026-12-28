# CoC-FBSM-AI (`coc-fbsm-ai`) · `v0.1.0 — Research Preview`

[![Offline Unit Tests](https://github.com/oknyhm/coc-fbsm-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/oknyhm/coc-fbsm-ai/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/oknyhm/coc-fbsm-ai)](https://github.com/oknyhm/coc-fbsm-ai/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Pure Python Core](https://img.shields.io/badge/Core-Zero%20External%20Deps-brightgreen.svg)](pyproject.toml)

> **A simulation-based tactical planning & closed-loop AI for Clash of Clans (TH19 · Legend I · Fireball Super Minion).**  
> [English README](README_EN.md) · [数据集说明](DATASET.md) · [Sim-to-Real 一致性研究](docs/sim-to-real.md) · [实验报告](docs/benchmarks.md) · [参与贡献](CONTRIBUTING.md)

**给 AI 一张十九本阵型，让它自己决定火球炸哪里、英雄从哪边进攻、投石车放在哪个角落，以及如何用有限的兵力争取三星。**

在工程实现上，这是一个基于**分层战术规划（Hierarchical Tactical Planning）**、**精确计算几何求解（Geometric Optimization）**、**事件驱动闭环控制（Closed-Loop Control）**、**有限时间预算抗噪搜索（Robust Anytime Search）**与 **Sim-to-Real 误差建模** 的《部落冲突》19 本传奇一「火球超亡」离线战术 AI。**项目当前采用启发式规划 + 四基因进化搜索，尚未引入神经网络。**

| 项目 | 当前进展（`v0.1.0`） |
|---|---|
| 目标环境 | TH19 · Legend I（`battleModifier=92000001`，默认 4 冰人防守援军） |
| 主攻流派 | Fireball Super Minion（火球超亡） |
| 开源基准阵型 | 200 张 D4 唯一阵型（含完整 `th19-batch1` 共 237 份布局 JSON + 2 份匿名回放） |
| 累计离线仿真调用 | `87,764` 次（含筛选、带噪决选与留出验证） |
| 共享闭环技能 | 8 个纯 Python 决策模块 |
| 限时搜索基准预算 | `25` 秒（已预热 8-worker 离线搜索，预留 `9` 秒带噪决选） |
| 运行依赖边界 | **纯 Python 即可运行静态规划、数据复算与全部单测**；**战斗仿真、搜索与回放播放**需额外配置上游原生引擎 |

### 战术效果演示（本地离线测试环境 · 4:3 双排部署栏）

| 前戏：双隐身控圆 + 永王火球 + 2 地震 | 中段：先 3 震 → 龙爵火箭背包 → 女王瞬箭协同推进 |
| :---: | :---: |
| ![隐身精准火球前戏](docs/media/fbsm2.gif) | ![三震龙爵女王组合技](docs/media/fbsm3.gif) |

### 静态规划器几何输出示例（纯 Python 直接运行 `python -m examples.visualize_plan` 生成）

![静态战术规划可视化示例](docs/media/tactical_plan_demo.svg)

---

## 这个 AI 在战场上具体怎么做决策？

高本火球超亡的难点在于前戏、斩杀、清边和救场彼此强耦合——差 1 格可能火球偏靶，晚 1 秒永王可能暴毙。我们把顶尖玩家的战术规律翻译成了可组合的几何约束与闭环触发条件：

- **基于几何约束的火球目标与隐身求解**：以隐身半径 `4.0` 格覆盖建筑中心点为硬约束，最大化遮挡余量并排除目标建筑；发球前结合永王速度向量做前瞻闸门判断，防遮挡与电塔截胡；
- **三王斩杀组合技求解**：严格按 **先 3 地震 → 后龙爵火箭背包（直穿 `(25, 25)` 地图中心）→ 再女王落地瞬箭**，优先覆盖巨石碑、未引援城堡、复仇塔与狂暴塔；女王下场前实时验锚，原锚点被毁时沿同侧重瞄；
- **投石车部署与外围威胁消除**：精确建模 `10.5` 格射程，评估连弩、迫击炮、大本守卫（15 格）与城堡引援（14 格）威胁，按需配 3 只贴红线火箭气球排雷、前置弓箭手探电塔，清掉防御后补弓箭/亡灵偷垃圾压缩路线；
- **战中事件驱动闭环技能（`src/skills/`）**：
  - 监测永王血量、掉血速率与 **5 只天使总血量**，触发联合召回换独立安全角，并与永王保护隐身做双向互斥，避免两瓶法术重叠浪费；
  - 若永王已阵亡仅救出天使，等待女王存活时部署至离女王最近的可部署点；
  - 毒药过滤 4 冰人与低伤害敌方龙爵，仅在敌方大本守卫或高伤英雄交火时施放；英雄猎手按单只节制策略从距永王最近红线切入；
- **真实操作误差建模与带噪风控**：基于实测操作残差分布（含不同镜头缩放档位与连续指令相关性）在有限时间预算内淘汰“无噪三星、稍有偏移即一星”的脆弱方案。

```mermaid
flowchart LR
    Base["结构化 TH19 阵型 JSON"] --> Analyzer["威胁分析 & 合法红线网格"]
    Analyzer --> Search["四基因进化搜索 / 25s 真限时引擎"]
    Search --> Compiler["MacroPlan 编译 (兵种/法术守恒)"]
    Compiler --> Sim["事件驱动闭环仿真 + 显式延迟/噪声"]
    Sim <--> Skills["8 个纯决策闭环技能<br/>(火球/召回/护永王/投石车/英雄/法术)"]
    Sim --> Select["带噪风控决选 (risk_cap + 边界复核)"]
    Select --> Plan["输出候选进攻方案"]
```

---

## 快速开始（纯 Python 零依赖体验）

从仓库根目录直接运行（无需游戏客户端、模拟器或任何第三方 Python 包）：

```bash
git clone https://github.com/oknyhm/coc-fbsm-ai.git
cd coc-fbsm-ai

# 1. 运行静态规划最小示例
python -m examples.quickstart

# 2. 一键从仓库内逐阵 CSV 复算本页全部实验表格
python benchmarks/results/reproduce_tables.py

# 3. 运行全量离线单元测试（含 200 阵 release_sha256 校验与复算一致性守护）
python -m unittest discover -s tests -p "test_*.py" -v
```

`python -m examples.quickstart` 在 `th19-atrasis-08.json` 上的实测输出：

```text
找到 12 个火球落点，生成 16 套候选方案，首套含 61 条指令（静态生成，尚未经过仿真评分）
```

> 自动化测试已配置 Linux + Windows、Python `3.10 / 3.11 / 3.12` 的 [GitHub Actions 工作流](.github/workflows/ci.yml)。

---

## 实验结果（全部可用 `reproduce_tables.py` 一键复算）

所有主实验均使用**未参与搜索决策的独立留出 `empirical` 噪声种子**验证，实验条件为 TH19 满级防御/陷阱、`battleModifier=92000001`、默认 4 冰人援军、WSL2 8-worker 离线仿真。注意：**同阵 16 种子重复采样与全新陌生阵型属于不同维度，下表按三个独立问题严格拆分**（逐阵明细见 [benchmarks/results/](benchmarks/results/) 与 [docs/benchmarks.md](docs/benchmarks.md)）。

### 1. 同预算下新规划器是否显著进步？（12 张开发阵 × 16 留出种子 = 每臂 `192` 局）
| 规划策略（每阵均 `116` 次选案仿真） | 带噪三星 (`3★`) | 至多一星 (`<=1★`) | 拿本率 (`TH`) | 平均摧毁率 | 至少 `1/16` 三星阵数 |
|---|---:|---:|---:|---:|---:|
| `lane_v2`（基线） | `2/192` (`1.0%`) | `20/192` (`10.4%`) | `89.6%` | `83.45%` | `1/12` |
| **`gm_v3`（四基因闭环）** | **`41/192` (`21.4%`)** | **`5/192` (`2.6%`)** | **`97.4%`** | **`89.87%`** | **`8/12`** |

### 2. 基础方案单局表现 vs 多轮深搜事后覆盖率（198 张 D4 唯一阵型）
| 要回答的问题 | 范围与口径 | 可核验结果 | 重要限制 |
|---|---|---|---|
| **事前预选基础方案的单局表现如何？** | Stage A+B 预选单个 `winner`（198 阵 × 16 种子 = `3,168` 局） | 单局三星 **`675/3168`（`21.31%`）**；`<=1★` `6.1%`；拿本 `94.0%`；均摧毁 `90.96%`；`>=1/16` 覆盖 `111/198` (`56.1%`)；`>=2/16` `91/198` (`46.0%`)；`16/16` 满分 **`4/198`** | Stage A 完成 `16/16` 阵（`84` 精确候选），Stage B 完成 `182/184` 阵（目标 `176` 精确候选，2 条回放输入在历史运行中加载失败，当前版已修复），合计 `198/200` 有效阵 |
| **多轮搜索曾覆盖过多少张阵型？** | 在 A+B 基础上对 `110` 阵追加 Stage C 深搜（目标 `320` 精确候选），逐阵取两轮较高验证次数 | `>=1/16` **`143/198`（`72.2%`）**；`>=2/16` **`121/198`（`61.1%`）**；该批 16 种子满分 **`7/198`** | **`72.2%` 是多轮事后覆盖率**（合并时已查看验证结果），**不可当作事前单局三星概率** |

### 3. 25 秒墙钟限时基准：同时展示风控收益与三星代价
实际配置：`budget_s = 25.0`、`reserve_select_s = 9.0`、`max_screen_cands = 48`、`workers = 8`，输入为已结构化阵型，使用已预热的 8-worker 进程池（计时不含进程池一次性启动与搜后验证，非实机对战总耗时）。下表**耗时取全部 16 阵，战果仅取 12 张开发阵（每臂 `192` 局，不混入 4 张回归阵）**：

| 策略 | 按时返回（全 16 阵） | P50 / P95 / Max 耗时（全 16 阵） | 至多一星 `<=1★`（12 阵） | 三星 `3★`（12 阵） | 拿本率（12 阵） | 均摧毁（12 阵） |
|---|---:|---:|---:|---:|---:|---:|
| **Plan A（无噪初筛）** | `16/16` | `23.48s / 24.27s / 24.30s` | `53/192` (`27.6%`) | **`19/192` (`9.9%`)** | `72.4%` | `87.95%` |
| **Plan B（预留 `9s` 带噪决选）** | `16/16` | `21.45s / 23.35s / 24.18s` | **`23/192` (`12.0%`)** | `14/192` (`7.3%`) | **`88.0%`** | `86.83%` |

> **关键权衡**：在 25 秒硬约束下，预留 `9s` 做带噪决选把一星翻车率从 `27.6%` 砍到 `12.0%`、拿本率提升 `+15.6 pp`，但也因初筛候选数减少（`67.3 → 40.0`）导致三星局数少了 `5` 局。这正是下一阶段引入 ValueNet 候选预排序的直接动机。

---

## 接入原生离线引擎（运行完整仿真、搜索与可视化回放）

> **必要上游说明**：纯 Python 静态规划、复算与单测无需引擎即可运行；但所有**战斗仿真、25 秒搜索、抗噪消融与可视化回放**均**必须依赖核心上游项目 [NathanNT/clash-battle-engine](https://github.com/NathanNT/clash-battle-engine)（MIT License）**。本仓库不包含任何游戏安装包、`.so` 或贴图资源。

**复现步骤（x86_64 Linux / Windows WSL2）**：

1. 安装沙盒工具并克隆上游引擎：
   ```bash
   sudo apt update && sudo apt install -y bubblewrap
   git clone https://github.com/NathanNT/clash-battle-engine.git
   ```
2. 按上游文档准备 `19.32.4` 运行时（Python 3.11+、Android NDK r30、本地匹配版本资产及 `android-api34-x86_64.tar`，详见 [Linux/WSL2 Userland 导出说明](https://github.com/NathanNT/clash-battle-engine/blob/main/tools/village-viewer/README.md#linux-x86-64-or-wsl2) 与 [Resident Simulation Library 快速上手](https://github.com/NathanNT/clash-battle-engine/blob/main/tools/clash-replay/README.md#first-combat)）：
   ```bash
   cd clash-battle-engine
   python3 -B tools/clash-replay/verify_reference.py \
     --apk /path/to/Clash_19.32.4.apk \
     --ndk /path/to/android-ndk-r30 \
     --resident-runtime /path/to/android-api34-x86_64.tar
   ```
   确认基准战例连续 3 次输出 **`3 stars, 100% destruction, final tick 1316`**。
3. 通过环境变量对接 `coc-fbsm-ai` 运行基准实验：
   ```bash
   cd ../coc-fbsm-ai
   export COC_ENGINE_DIR=/path/to/clash-battle-engine
   export COC_ANDROID_ARCHIVE=/path/to/android-api34-x86_64.tar   # 如放在 .tools/game-runtime/ 下可省略

   python3 benchmarks/p0_throughput_bench.py       # 对齐零回归与单机吞吐
   python3 benchmarks/p3_closed_loop_ablation.py   # 32 种子开环 vs 闭环消融
   python3 benchmarks/p4_10_7_25s_bench.py         # 16 阵真实 25 秒限时搜索基准
   ```
4. 可视化观看回放：将 [examples/replays/](examples/replays/) 或搜索导出的回放 JSON 加载至上游 [Village Viewer / Clash Playground](https://github.com/NathanNT/clash-battle-engine/blob/main/tools/village-viewer/README.md)（配合 [ClashKingAssets](https://github.com/ClashKingInc/ClashKingAssets) 本地贴图）。更多上游资料：[Catalog Replay 教程](https://github.com/NathanNT/clash-battle-engine/blob/main/docs/catalog-replay.md) · [上游性能基准](https://github.com/NathanNT/clash-battle-engine/blob/main/docs/performance.md)。

---

## 项目现状、局限与接下来的计划

### 当前已知局限
1. **25 秒搜索预算内存在“稳二星 vs 冲三星”的明显权衡**：目前初筛候选数仍受限于无模型启发式顺序，限时三星率离深搜覆盖率有明显差距；
2. **高摧毁超时局（`92%–99% 2★`）偏多**：部分对局核心已打穿，但后期边角收尾慢 3~5 秒；
3. **约 28% 的困难阵（双隐身塔、孤岛回字阵等）仍未覆盖三星解**；且当前基准固定为 4 冰人防守援军，尚未在全新未见阵型家族上做大规模零样本泛化测试；
4. **仿真与实机之间仍存在残余鸿沟**：详见 [docs/sim-to-real.md](docs/sim-to-real.md)。

### 接下来的计划（Roadmap）
- **P6（最优先）— 轻量级 ValueNet 候选排序**：利用 Night 2 积累的约 7.2 万条仿真标签训练轻量排序模型，直接接入 [src/planning/live_25s_search.py](src/planning/live_25s_search.py) 预留的 `candidate_scorer` 接口，在维持低一星率的前提下把 25 秒三星率拉起来；
- **同步优化 — 收尾防超时 & 困难阵扩展**：改进早召回窗口与收尾杂兵调度，扩展困难阵的火球与组合技候选空间；
- **P7 — 多模态 PolicyNet 候选生成 + 全新未知阵型盲测**：结合人类回放与高稳搜索解生成多样化起手策略，扩充至 300~500 张严格 D4 隔离的新阵型家族；
- **P8 — 战中动态分支与强化学习（RL）**：当 AI 需要在战斗中途根据火球偏靶或英雄意外阵亡切换宏观分支时，再引入序列决策 RL。

> 欢迎参与贡献！详情见 **[CONTRIBUTING.md](CONTRIBUTING.md)** 与 [docs/roadmap.md](docs/roadmap.md)（包含无需原生引擎即可直接上手的任务，以及基于 `candidate_scorer` 钩子的 ValueNet 排序任务）。

---

## 仓库结构与文档导航

```text
coc-fbsm-ai/
├── src/
│   ├── planning/      # MacroPlan、斩杀几何求解、四基因进化搜索、25s真限时引擎、统一风控选优
│   ├── skills/        # 8 个纯决策闭环技能（火球/召回/护永王/投石车/英雄技能/法术/复苏）
│   └── sim/           # BattleState、显式延迟与实测噪声模型、闭环仿真器、D4 加载器、漂移对齐
├── layouts/           # 200 阵 Night 2 完整基准阵型库（共 237 份去敏 TH19 JSON）
├── datasets/          # D4 切分表、带 source/release 双 SHA-256 的 200 阵清单、3 份匿名模板
├── examples/          # quickstart.py 最小示例 + 3 份原生验证三星匿名回放样例
├── benchmarks/        # 7 个基准脚本 + results/ 逐阵统计表与一键复算脚本 reproduce_tables.py
├── tests/             # 16 个纯 Python 测试文件（含双哈希与复算一致性校验）
└── docs/              # 6 篇完整文档（见下方）
```

- **[DATASET.md](DATASET.md)**：200 阵数据来源、JSON 格式、D4 去重、双哈希校验链与分项许可边界。
- **[docs/sim-to-real.md](docs/sim-to-real.md)**：仿真与真实战斗一致性研究（三类漂移对齐、四段延迟、不同缩放误差分布与开放问题）。
- **[docs/benchmarks.md](docs/benchmarks.md)**：P0–P3 消融、Night 2（198 阵三问题拆分）与 25 秒基准完整实验分析。
- **[docs/tactical-playbook.md](docs/tactical-playbook.md)**：十九本火球超亡大师战术知识库（几何与物理约束）。
- **[docs/architecture.md](docs/architecture.md)**：分层代码架构、事件驱动步进与上游引擎对接说明。
- **[docs/system-engineering-guide.md](docs/system-engineering-guide.md)**：全链路工程原理笔记（阵型/回放/状态/仿真器/触控与部署栏遮挡数学解法；纯架构原理，不含敏感脚本与客户端偏移）。
- **[docs/roadmap.md](docs/roadmap.md)**：P0–P8 路线图与贡献指南。

---

## 致谢与许可声明

感谢以下开源项目给予本项目的核心支持与灵感：

- **[NathanNT/clash-battle-engine](https://github.com/NathanNT/clash-battle-engine)**（MIT License）：提供离线原生战斗回放与仿真引擎基础框架；
- **[oknyhm/coc_link_converter](https://github.com/oknyhm/coc_link_converter)**：阵型分享链接转换与离线结构化原理配套参考项目；
- **[Jason-XII/daybreak-cr](https://github.com/Jason-XII/daybreak-cr)**：游戏 AI / 实时策略研究与工程实践启发；
- **[ClashKingInc/ClashKingAssets](https://github.com/ClashKingInc/ClashKingAssets)**：离线可视化回放器的建筑/兵种/英雄贴图资源支持。

感谢Bunoゝ /浅夏灬晴天 /虺HT /FACAI__ /Amoo /Synthé 等在火球拆阵领域深耕的人

> **许可与免责声明**：本仓库源码采用 [MIT License](LICENSE)，数据、录屏与上游依赖的分项使用边界见 [DATASET.md](DATASET.md)。本项目仅用于离线游戏 AI 算法研究与学习分享，与 Supercell 无关；仓库内**不包含**任何游戏专有文件（`.apk`/`.so`/贴图）、内存读写脚本或实机自动打鱼工具。
