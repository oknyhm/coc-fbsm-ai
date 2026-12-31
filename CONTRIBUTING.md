# 参与贡献指南（Contributing to `coc-fbsm-ai`）

欢迎任何对游戏 AI、分层规划、计算几何、闭环控制、抗噪搜索或 Sim-to-Real 感兴趣的开发者和《部落冲突》玩家一起折腾这个项目！

---

## 一、推荐入门贡献方向

### A. 无需原生仿真引擎即可直接参与（纯 Python，开箱即跑）
1. **火球与多隐身几何优化（`src/sim/fireball_solver.py`）**：
   - 改进 2/3-隐身圆心联合求解的速度与覆盖余量，或增加对突发隐藏电塔的鲁棒性分析；
2. **困难阵候选空间扩展（`src/planning/macro_plan.py`、`src/planning/macro_search.py`）**：
   - 针对双隐身塔、孤岛回字核心阵等目前无解阵型，扩展更多合法火球落点、组合技角度与开墙/主推变体；
3. **静态规划可视化增强（`examples/visualize_plan.py`）**：
   - 增强 SVG 战术图例，支持批量导出多候选对比图或叠加防空/连弩射程圈；
4. **单元测试补齐（`tests/`）**：
   - 为边界几何场景、兵种法术守恒或闭环状态机补充更多回归用例。

### B. 需要部署上游引擎 `NathanNT/clash-battle-engine` 后参与
1. **P6 轻量级 ValueNet / GBDT 候选排序**：
   - 训练轻量排序模型，对接 `src/planning/fast_search.py`（逐方案 `candidate_scorer(plan, base_analysis) -> float`）或 `src/planning/live_25s_search.py`（批量 `candidate_scorer`），在 25 秒基准上提交按阵型家族隔离的对照结果；
2. **高摧毁超时局（`92%–99% 2★`）收尾专项优化**：
   - 优化早召回窗口与残局收尾杂兵调度，并附带独立留出种子（Held-out Empirical Seeds）消融数据；
3. **全新未见阵型家族基准与算法对比榜**：
   - 严格按 `src/sim/base_loader.py` 的 D4 对称群隔离去重规则扩充全新独立测试阵，探索新的搜索/选优算法。

---

## 二、提交 PR 前的本地检查清单

在仓库根目录执行以下三条命令，确保零外部依赖（`-S`）下全部通过：

```bash
python -B -S -m examples.quickstart
python -B -S benchmarks/results/reproduce_tables.py
python -B -S -m unittest discover -s tests -p "test_*.py" -v
```

如果修改了 `benchmarks/results/` 或 `datasets/`，请确保 `tests/test_release_integrity.py` 中的 `release_sha256` 与统计一致性检查同步通过。

---

## 三、红线规范（严禁提交）

为维护项目的离线学术与算法研究定位，本仓库**拒收**任何包含以下内容的 PR：
- 游戏专有二进制文件（`.apk`、`.so`、`.dex`）或官方美术贴图资源；
- 任何进程内存读写探针、Hook 脚本、正式服内存偏移表或实机自动打鱼/触控外挂代码；
- 未脱敏的个人游戏账号信息、部落信息或本机绝对路径硬编码。
