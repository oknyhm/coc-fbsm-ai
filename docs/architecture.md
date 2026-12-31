# 系统架构与核心模块说明

本文档说明 `coc-fbsm-ai` 的分层软件架构、事件驱动闭环执行管线、显式延迟与噪声模型，以及原生引擎可选接入方式。

---

## 一、总体分层架构

```text
[层 1] 阵型解析与无泄漏切分 (src/sim/base_loader.py)
        └─ D4 旋转/镜像对称族去重 + 满级传奇一 (battleModifier=92000001) 规范化装配
                │
[层 2] 宏观规划、几何求解与进化搜索 (src/planning/)
        ├─ macro_plan.py       : 威胁分析、合法红线网格、1/2/3 隐身火球、3震+龙爵+女王、投石车编译
        ├─ macro_search.py     : 四基因杂交搜索 (gm_v3) + 精确 tick 去重 + 天使微基因
        ├─ live_25s_search.py  : v1 25 秒墙钟引擎（支持批量 candidate_scorer 钩子）
        ├─ fast_search.py      : v2 独立 25 秒引擎（早进化 + 1s6c/3s2c 决选 + 降级兜底 + 逐方案 candidate_scorer）
        ├─ paired_runoff.py    : 6 援军 × 3 种子拉丁方平衡配对（balanced_panel）
        ├─ route_value.py      : 路线价值评估与长走步限额辅助
        └─ selection.py        : 统一抗噪风控选优（risk_cap + 边界 1/8 复核 + 守擂保护）
                │
[层 3] 事件驱动闭环仿真、6 援军装配与真实噪声模型 (src/sim/)
        ├─ garrison.py         : TH19 全 6 种主流防守援军与三守卫配置装配（零作弊）
        ├─ battle_state.py     : 统一战斗状态 + LatencyModel（观测/决策/选卡/生效四段延时）
        ├─ noise_model.py      : 4 档测试剖面（Exact / Tier B / Empirical / Stress，含相关漂移）
        ├─ closed_loop_sim.py  : 自适应步进（关键窗口 2~8t、常规推进 20~40t、终局直跑结算）
        ├─ wizard_steps.py     : Opt-in 私有步进控制器（与主控制器零观测/零 RNG 串扰）
        └─ sim_audit.py        : 统一战斗时钟（first_deploy + 11250t）与训练标签准入守门
                │
[层 4] 纯决策闭环技能库 (src/skills/ — 共 15 个纯 Python 模块)
        ├─ fireball.py         : 实时火球防歪闸门 + 动态 1/2/3 隐身求解 + 取消多余空隐身
        ├─ recall.py           : 永王/天使联合召回（+54t 生效延迟）+ 安全角重下 + 永王阵亡救天使
        ├─ gw_protection.py    : 永王集火检测、近永王红线猎手、隐身-召回双向互斥保护
        ├─ flame_flinger.py    : 10.5 格射程与连弩/大本守卫/隐藏电塔闭环排雷与救车
        ├─ hero_ability.py     : 龙爵/女王/蛮王技能时机与即时验锚保护
        ├─ lane_support.py     : 熔炉/雪怪/蛮弓/超亡与召回换边后的动态重定向
        ├─ support_spells.py   : 毒药（排除敌方龙爵与纯冰人）、冰冻（严禁空地）、图腾
        ├─ revive.py           : 英雄复苏（当前阶段显式禁用永王复苏）
        ├─ garrison_budget.py  : 战争迷雾下 6 援军实时显露追踪与投车前锅炉/火豆清场门控
        ├─ push_resilience.py  : 三守卫感知门控、粉碎手狂暴反制（图腾/毒药/冰冻/开墙）
        ├─ warden_intercept.py : 永王截击与反制辅助
        ├─ wizard_cleanup.py   : Opt-in 动态闭环法师收尾（外围 1 类无火力安全格选点）
        └─ tactical_support.py / p41111_support.py / review_tactics.py : Opt-in 投车等待、侧翼蛮弓、单头断锁实验模块
```

---

## 二、为什么采用“事件驱动自适应步进 + 显式延迟建模”？

1. **避免固定高频步进的通信瓶颈**：
   - 一局完整 180 秒战斗约 `11,250` tick（`16 ms/tick`）。若每 `10` tick 往返一次完整状态，单局交互将超过 `1,100` 次，吞吐暴跌。
   - [closed_loop_sim.py](../src/sim/closed_loop_sim.py) 按战术阶段动态调整步长：
     - 等待下一计划动作：直接跳至事件窗口前；
     - 隐身/火球/女王瞬箭关键窗口：`2–5` tick；
     - 英雄危险掉血窗口：`4–8` tick；
     - 常规推进阶段：`20–40` tick；
     - 全部操作下完：直接推进至终局结算。
2. **区分“发生时间 / 观测时间 / 决策时间 / 生效时间”**：
   - [battle_state.py](../src/sim/battle_state.py) 显式建模观测采样延迟、决策耗时、选卡切换与指令生效延迟（例如召回法术实测从落点到单位消失为 `+54 tick ≈ 864 ms`），防止仿真器训出依赖“零延迟超人反应”的过拟合策略。
3. **单点相关性噪声注入**：
   - [noise_model.py](../src/sim/noise_model.py) 与 [robustness_eval.py](../src/sim/robustness_eval.py) 除支持标准 `tier_B`（`±2 tick, ±16 st`）外，还实现了经实测误差分布拟合的 `empirical` 与 `stress` 剖面（含连续操作间的时间/坐标相关漂移、偶发抖动与镜头边界约束），所有候选在同一批固定随机种子（Common Random Numbers）下公平对比。

---

## 三、核心模块源码索引

| 模块 | 文件 | 核心职责 |
|---|---|---|
| 几何隐身/火球 | [src/sim/fireball_solver.py](../src/sim/fireball_solver.py) | 隐身 `4.0` 格中心点最大化覆盖余量求解、火球 `6.0` 格防歪前瞻验证、内置 `building_specs.json` 离线回退 |
| 阵型与切分 | [src/sim/base_loader.py](../src/sim/base_loader.py) | D4 旋转/镜像不变哈希去重、满级传奇一文档装配、训练专用随机城堡援军 |
| 宏观规划 | [src/planning/macro_plan.py](../src/planning/macro_plan.py) | `analyze_base()`、3 震+龙爵+女王斩杀求解器、投石车落角评分、`MacroPlan` 合法红线编译 |
| 四基因进化搜索 | [src/planning/macro_search.py](../src/planning/macro_search.py) | 4 基因交叉/变异、天使微基因、精确 tick 动作签名去重 |
| v1/v2 25 秒搜索引擎 | [src/planning/live_25s_search.py](../src/planning/live_25s_search.py) · [src/planning/fast_search.py](../src/planning/fast_search.py) | 25 秒墙钟预算管理、早进化与 `1s6c/3s2c` 决选、故障降级兜底与 `candidate_scorer` 预排序接口 |
| 6 援军与守卫装配 | [src/sim/garrison.py](../src/sim/garrison.py) · [src/sim/wizard_steps.py](../src/sim/wizard_steps.py) | TH19 全 6 种防守援军/三守卫统一装配、Opt-in 动态法师私有步进隔离 |
| 统一风控选优 | [src/planning/selection.py](../src/planning/selection.py) | 双路输出（冲三星 `attack_winner` / 保底 `safe_winner`）、`risk_cap` 约束、边界 `1/8` 一星险象复核 |
| 漂移对齐 | [src/sim/replay_alignment.py](../src/sim/replay_alignment.py) | 修复英雄巡逻相位（Gold mod 8）、`WardenGroupRefreshInterval=1800` 等三类仿真漂移 |

---

## 四、必要上游依赖：原生仿真引擎对接（`NathanNT/clash-battle-engine`）

本仓库的纯 Python 规划/技能核心和全部 27 组离线单元测试**无需任何外部二进制文件即可运行**；但所有实际战斗仿真、搜索评估、抗噪基准与可视化回放，均**必须依赖** MIT 开源的上游项目 **[NathanNT/clash-battle-engine](https://github.com/NathanNT/clash-battle-engine)**。

对接步骤（x86_64 Linux / Windows WSL2）：
1. 安装 `bubblewrap`（`sudo apt install bubblewrap`），并按上游 [Resident Simulation Library 快速上手文档](https://github.com/NathanNT/clash-battle-engine/blob/main/tools/clash-replay/README.md#first-combat) 与 [Linux/WSL2 Userland 导出说明](https://github.com/NathanNT/clash-battle-engine/blob/main/tools/village-viewer/README.md#linux-x86-64-or-wsl2) 准备 `19.32.4` 本地运行时与 `android-api34-x86_64.tar`，确认上游 `verify_reference.py` 自检通过；
2. 通过环境变量指定上游引擎与归档路径：
   ```bash
   export COC_ENGINE_DIR=/path/to/clash-battle-engine
   export COC_ANDROID_ARCHIVE=/path/to/android-api34-x86_64.tar   # 如已放在 .tools/game-runtime/ 下可省略
   ```
3. [src/sim/offline_pool.py](../src/sim/offline_pool.py) 中的 `AlignedReplayPool` 会在每个离线工作进程内自动应用 `bubblewrap` 只读无网络沙盒与三类漂移对齐配置，不修改上游目录中的任何原始文件；可视化观看回放可参考上游 [Village Viewer 文档](https://github.com/NathanNT/clash-battle-engine/blob/main/tools/village-viewer/README.md)。
