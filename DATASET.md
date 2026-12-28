# 数据集说明与许可边界（`DATASET.md`）

本文档说明 `coc-fbsm-ai` 仓库中随附的阵型布局、划分清单、匿名仿真模板、示例回放与实验结果摘要的数据结构、处理方式、校验链及使用范围。

---

## 一、仓库内包含的数据清单

| 路径 | 数量 / 规模 | 说明 |
|---|---:|---|
| `layouts/th19-batch1/` | 100 份布局 + `manifest.json` | 首批 TH19 阵型库，对应 [datasets/th19_splits.json](datasets/th19_splits.json) 的 D4 去重 `debug/train/val/test` 切分 |
| `layouts/th19-next200/captures/` | 94 份布局 | Night 2 基准清单中来自 `next` 池的 D4 唯一阵型 |
| `layouts/th19-public200/captures/` | 42 份布局 | Night 2 基准清单中来自 `public` 池的 D4 唯一阵型 |
| `datasets/night2_splits.csv` | 200 行 | Night 2 完整 200 阵实验分组清单（含 `d4_family`、`source_sha256`、`release_sha256`） |
| `datasets/replays/unstable/` | 3 份匿名 JSON | 规范化仿真模板（`replay4/6/7`，用于单测、满级建筑/陷阱原型提取与 P0/P3 基准） |
| `examples/replays/` | 3 份匿名 JSON | Night 2 原生引擎验证通过的 AI 三星回放样例（含 `th19-atrasis-08` 16/16 样例） |
| `benchmarks/results/` | 4 份数据 + 1 份复算脚本 | Night 2（198 阵）与 25 秒基准（16 阵）的逐阵统计表与一键复算脚本 |

---

## 二、结构化阵型格式与统一战斗装配规则

### 1. 布局 JSON 格式（`village-layout 0.2-static-draft`）
每份布局 JSON 的核心载荷位于 `village.layout.objects[]`，每条记录包含：
- `kind`：`building` / `trap` / `hero_flag`；
- `data.global_id` 与 `data.name`：建筑/陷阱类型标识；
- `(x, y)`：50×50 逻辑网格坐标；
- `state`：防御模式标志（如连弩空地模式、地狱塔单多头、吹风机/喷火器朝向、法术塔模式等）。

### 2. 等级缺失与传奇一满级装配（[src/sim/base_loader.py](src/sim/base_loader.py)）
- 公开布局批次中的单个建筑与陷阱 `level` 字段为 `null`；
- 在调用 `load_th19_layout_as_legend1_doc()` 加载为仿真文档时，程序统一按 canonical 满级原型装配为 **TH19 满级防御 + 满级陷阱 + 传奇一难度词条（`battleModifier = 92000001`）+ 默认 4 戈仑冰人防守援军**，确保所有跨阵型实验在完全一致的防御强度口径下对比。

---

## 三、去重、切分与暴露审计

1. **D4 对称群 + 平移不变去重**：
   - 公开阵型网站中存在大量旋转 `90°/180°/270°`、水平/垂直镜像或整体平移的重复阵型。
   - [src/sim/base_loader.py](src/sim/base_loader.py) 中的 `layout_symmetry_family()` 对每张阵型所有可见建筑计算 8 种 D4 姿态并归零外接框原点后生成 SHA-256 家族哈希 `d4_family`。
   - `datasets/night2_splits.csv` 中的 **200 条记录全部对应 200 个互异的 `d4_family`**，零对称重复。
2. **数据暴露说明（已知偏差）**：
   - `datasets/th19_splits.json` 与 `datasets/exposure_registry.json` 明确记录了早期探索阶段对部分 `batch1` 阵型的历史暴露审计；
   - 因此，本仓库的 Night 2 与 25 秒基准结果严格定位为**开发集评估与相对策略对照**；后续若评估跨阵型零样本泛化，须引入全新的独立阵型家族。

---

## 四、脱敏处理与双哈希校验链

发布前对原始数据做了以下标准化与脱敏处理：
1. **布局 JSON（198+ 份）**：仅移除了 `provenance.apk_sha256` / `apk_path` 字段并压缩为无换行紧凑 JSON；保留了公开分享标识字段（`input.raw` / `TH19:HV:...`）以便与原始公开阵型源溯源对照。
2. **回放与模板 JSON（6 份）**：统一将 `attacker.name` / `defender.name` 替换为 `"Attacker"` / `"Defender"`，清空 `alliance_name`，移除个人账号标识。
3. **双哈希完整校验链**：
   - `datasets/night2_splits.csv` 同时保留 **`source_sha256`**（脱敏前原始文件 SHA-256，用于与主研发日志对照）与 **`release_sha256`**（本公开仓库中脱敏后文件的真实字节 SHA-256）；
   - 单元测试 [tests/test_release_integrity.py](tests/test_release_integrity.py) 在每次 CI 中都会逐一校验 200/200 条 `release_sha256` 完整匹配，确保数据无篡改、跨平台零换行差异。

---

## 五、分项许可与使用范围说明

- **本仓库源码（`src/`、`benchmarks/`、`tests/`、`examples/*.py`）**：采用 [MIT License](LICENSE) 开源；
- **结构化坐标数据（`layouts/`、`datasets/`、`examples/replays/`）**：仅限非商业学术与算法研究用途（数据结构化整理自公开社区分享的阵型坐标，不构成游戏官方资产分发，亦不附带任何游戏专有美术或二进制文件）；
- **演示动图（`docs/media/*.gif`）**：为本人在离线测试环境中录制的战术研究演示素材，仅用于说明算法行为；
- **上游第三方依赖**：离线仿真引擎依赖 [NathanNT/clash-battle-engine](https://github.com/NathanNT/clash-battle-engine)（MIT），贴图依赖 [ClashKingInc/ClashKingAssets](https://github.com/ClashKingInc/ClashKingAssets)，请各自遵守对应上游仓库协议。
