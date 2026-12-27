# 方案冻结清单（第 7 天晚里程碑 · A 主笔数据侧并记录团队口径 · **已三方确认生效 2026-12-27**）

> 项目：PTB-XL ECG 多标签分类（`ZhangLiehan9/PTB-XL_ECG-`）。本清单为第 7 天晚「冻结模型、阈值策略和实验方案」关键节点的冻结件。
> **状态（2026-12-27 更新）：已三方确认，冻结生效。**
> - 2026-12-26 草案：A 数据侧核对与草案完成，待三方群里确认。
> - 2026-12-27：A 数据侧核对与指纹/统计终核通过（§10.1、§10.4）；**B 逐项确认 6 项全部「一致」**（§10.5，13:24 群内同步）；**C 已确认**。
> - **确认时间：2026-12-27（B 13:24 群内确认；A 上午核对通过；C 确认时刻待补记）→ 本清单生效，§5 test 解冻条件满足，进入一次性最终评估。**
- **2026-12-27 16:10 闭环**：B `zlh@3551bca`、C `wlf@28954db` 均已推送 Day8；A 独立复算 `E01_test.npz`（B `E01_for_C.zip` 解压）与 B `test.json`、C `test_review.json`（110 字段）**全精度差 0**、混淆矩阵一致；C 六例错误案例 6/6 吻合，E12 与双种子贡献图核对通过（证据 `metrics/test_final_A_check.json`、`tables/test_final_A_check.md`）。

## 1. 数据管线（冻结）

- `prepare_data.py`（mrj@`acca96c`，MD5 `c0de85e8fa48973b5a6cea1b7355bf81`）。
- 标签顺序固定 **NORM、MI、STTC、CD、HYP**；仅 `diagnostic=1` 的 SCP 代码映射，无置信度门槛；剔除全零标签 411 条，有效记录 21,388。
- 划分（官方 strat_fold）：train 17,084 / val 2,146 / test 2,158，患者两两无交集。
- 标准化：逐导联 Z-score，参数仅训练集拟合（ddof=0），`stats.npz`（MD5 `b51fd1e3ded39e4a8f32669017041c78`，不入库、可由 prepare_data.py 重建）。
- **声明**：数据与预处理自 mrj@`acca96c`（第 5 天）起无任何变更；第 6、7 天提交仅新增分析产物与预测存档，不触碰数据管线。

## 2. 主模型（冻结）

- **主模型 = E01 第 12 轮**（1D-ResNet + 普通 BCE，种子 42）：验证集五类 Macro-AP 0.822485 选模（实施方案 5.3 预定口径，四组损失中最高）。
- 训练配置以 zlh `docs/E01/config.yaml` 为准（batch 64、AdamW lr 0.001 / wd 1e-4、dropout 0.3、≤30 轮、val Macro-AP 早停 patience 5）。
- E04（Sqrt 加权）仅保留为**固定阈值 0.5 口径下的长尾优化对照**，不参与主结论。
- 模型权重不入库；重训流程见 zlh 分支 README 与团队技术方案。

## 3. 阈值策略（冻结）

- **冻结源 = C**（wlf `results/thresholds/E01_val_thresholds.npy`）：NORM 0.52 / MI 0.25 / STTC 0.39 / CD 0.51 / HYP 0.19。
- A 交叉核对：与 A 第 3 天独立重搜（`thresholds/E01_thresholds.json`，网格 0.05–0.95 步长 0.01，同分取最接近 0.5 再取较小）**逐项一致**。
- 对照实验：E04 阈值 [0.47 / 0.37 / 0.50 / 0.68 / 0.46]（C 复算，A 按同规则重搜闭环，独立阈值 Macro-F1 0.7560）；E02/E03 阈值冻结源同 wlf（A 第 4 天验收记录 `E02_E03_acceptance.md` 为准）。阈值逐模型独立，绝不跨模型混用。
- **test 评估只加载冻结阈值，禁止重新搜索。**

## 4. 消融协议（冻结）

- 五组标签屏蔽（STTC/HYP/MI/CD/NORM）：从头初始化、种子 42、E01 普通 BCE、损失分母 batch×4、共同保留四类验证 Macro-AP 选轮（patience 5、同分取早）。
- **主结果 = 口径①（复用 E01 第 12 轮作完整对照），单种子 42，探索性**；依据：五方向共同四类重选轮均为 ep12（A 预验 + B 逐轮模拟 + A 正式复算三重确认）。
- **多种子验证 = 口径②（每个新种子配套重训完整对照）**：B 第 7–8 天复跑 STTC↔HYP 双向 + CD→HYP 负方向，数据划分/超参/选轮口径不变；A 按同款流程验收。**两种口径的贡献值分开报告，不可混比。**

## 5. 测试集解冻条件

- test.npz（2,158 条）自始冻结；第 8 天三方确认本清单后做**一次性**最终评估；解冻后不得再调参或修改方案。

## 6. 导联顺序（供 C 导联遮挡 E12）

- I、II、III、aVR、aVL、aVF、V1–V6（来源 `prepare_data.py`，与波形对齐已校验）。
- 遮挡置零在**标准化后的张量**上进行；12×5 热力图行序以上述顺序为准。

## 7. 措辞纪律（报告/PPT/答辩统一）

- 单种子结果一律标「探索性 / 本次实验中」；不宣称统计显著性；统计关联与迁移收益均不解释为医学因果。
- 固定阈值 0.5 与独立阈值口径分开标注，不可混比；口径①与口径②贡献值分开报告。

## 8. 未决项（不阻塞冻结，记录在案）

| 事项 | 负责 | 状态 |
|---|---|---|
| 三方群里确认本冻结清单（主模型/阈值/消融口径/test 解冻条件） | A 发起、三方 | **已完成（2026-12-27）**：A 核对通过、B 逐项一致（§10.5）、C 已确认；冻结生效 |
| 多种子消融复跑（STTC↔HYP 双向 + CD→HYP，口径②）与 A 验收 | B → A | **已完成（2026-12-27）**：B 种子43 六组（zlh@`91face7`）；A 段一纸面 + **段二 npz 验收通过**（AP 差 0、选轮一致、best.pt 指纹一致），npz 存档 `results/predictions/seed43/` |
| 导联遮挡实验 E12（Grad-CAM 可选） | C | **已补交（wlf@`28954db`）**：12 导联 ΔAP 表/热力图 + 双种子贡献热力图 + 六例错误案例；A 核对基线 0.822485 与 E01 val 一致、前 6 名及三方向双种子数值一致 |
| test 最终评估 + 错误案例分析（素材：`hyp_maskSTTC_flips.csv`、`norm_conflict_val_predictions.csv`、`hyp_subgroup_ecg_ids.csv`） | C 主责、A/B 配合 | **已完成闭环（2026-12-27）**：B 回执+一次推理 → C 独立复核 110 字段差 0 + 六例错误案例 → A 独立复算差 0（§10.7）；B `zlh@3551bca`、C `wlf@28954db` 已推送 |
| main 分支整合 | 三人 | 第 9 天（约定不变） |

## 9. 变更管理

冻结后任何方案变更（数据、模型、阈值、口径）须经三方重新确认并更新本清单，注明变更原因与影响范围。

## 10. 冻结指纹核验与 test 解冻交付记录（第 8 天新增）

### 10.1 B freeze.json（zlh@`17bae7c`）vs A 实测（2026-12-27）

| 文件 | SHA-256（freeze.json） | A 核验状态 |
|---|---|---|
| ToB联调包/npz/train.npz | `0f629fa00a4a11da734e1d19a99a3959d919b8ce7b282a265aed34bbb6f94f0c` | ✅ 与 A `data/processed/train.npz` 一致 |
| ToB联调包/npz/val.npz | `1cf4d224a3b93b4c73737159e34504dc71bc482bf91871711f1fbf72a3cc7114` | ✅ 一致 |
| ToB联调包/npz/stats.npz | `283367588c85b991f81c0d91753695479a567ad302178ac4b15023036bc0e1b9` | ✅ 一致（data/processed、mrj metrics、results/metrics 三处同） |
| results/predictions/E01_val.npz | `23a1162b6bbc47371778149b9692fc277b04de15f5d459f81cfd50afc5570f98` | ✅ 与 mrj predictions/ 一致 |
| models/resnet1d.py | `b1f7db150054629d721c5c12205858b66924e924d9332f7f8569d35878e3afc5` | ✅ **已解释并复核一致（14:25）**：B 本机第 44 行 CRLF、其余 LF；A 按此混合行尾重建后逐字节等于 freeze 值（见 §10.6） |
| train.py | `24475faad9a585c4b35f69354fe35d39bac4a7df95cdcf0342602f12bdc61b31` | ✅ 全部 CRLF（B 本机），A 重建后一致（仓库存 LF） |
| configs/baseline.yaml | `3f3e0bc0fe4e9fe2e6af3a67e54b22efd574f3baeec565a68eb730e8df0e5d2d` | ✅ **已解释并复核一致（14:25）**：B 本机第 11、12 行 CRLF、其余 LF；A 按此混合行尾重建后逐字节等于 freeze 值（见 §10.6） |
| checkpoints/E01/best.pt | `f67b31d67cfc27016c9208680ff5020844a10f6aaf1316b7fab489439da041c6` | ✅ 一致（A 实测仓库版 `checkpoints/E01/best.pt`，91face7） |

另：`prepare_data.py` MD5 `c0de85e8fa48973b5a6cea1b7355bf81` 与 §1 一致（✅）。
**换行符警示（B 已提醒）**：文本文件跨机 git autocrlf 可能改写换行符致哈希不一致，先统一换行符再比；npz/npy/pt 二进制不受影响。

### 10.2 test.npz 解冻指纹（A 实测；B/C 从未持有）

- SHA-256：`34996411a96889e45957f87233e8d4b1b446e7375af899867c2e300b8a9a10ae`
- 103,662,674 B；2,158 条；keys = x (2158,12,1000) float32 / y (2158,5) / ecg_id / patient_id；x 已用 train 拟合参数标准化（ddof=0）。
- 交付时接收方须回执核对同一指纹；重建（prepare_data.py）后亦须核对。

### 10.3 交付记录（三方确认后填写）

| 项 | 记录 |
|---|---|
| 三方确认时间 | **2026-12-27**（A 上午核对通过；B 13:24 群内逐项确认；C 已确认，时刻待补记） |
| test.npz 2026-12-27 / QQ | **2026-12-27 下午**：A 已私下发出随附 `A_day8/test_ids_A.csv`（`row_index/ecg_id/patient_id`，SHA-256 `77ca9183…6ef2c`）与确认单 `A_day8/test_unfreeze_confirm_A.md` |
| 接收人 B / 回执指纹 | **已回执（2026-12-27 14:20）**：SHA-256 `34996411a96889e45957f87233e8d4b1b446e7375af899867c2e300b8a9a10ae`（103,662,674 B）；四字段指纹与 A 一致；逐行核对 2,158 条 / 1,877 患者，与 train/val 记录及患者均无交集（原始回执 `BtoA第八天回执与训练方法-README.md`） |
| 接收人 C / 回执指纹 | **已回执（C Day8 文档表 1，2026-12-27）**：test.npz SHA-256 `34996411…a10ae`；`test_ids_A.csv` 逐行一致（row_index 0–2157）；仅用于错误案例波形展示 |
| B 最终推理产出（E01_test.npz）2026-12-27 | **已完成一次推理**：`E01_test.npz` SHA-256 `69161c44cbcf7ccbce6e15b15530e36fd5381efbd3b406060bb3006bd071eb97`；`E01_for_C.zip` SHA-256 `5070a410985f05363a494ca4e1f06d4a95dbdd48193387f2a698a27bedb62cbe`（B 报告，A 待独立复核，见 §10.7） |
| C 最终评价完成时间 | **2026-12-27 15:58（wlf@`28954db` 推送）**：`test_review.json` 110 字段差 0，`all_passed=true`；六例错误案例 + E12 + 双种子热力图同批交付 |

### 10.4 统计结果终核（第 8 天 P0-4，证据：`metrics/final_crosscheck_day8.json`、`metrics/regression_day8.json`）

- **全量回归**：label_analysis / longtail_comparison / ablation_analysis（accept+cooccurrence）重跑，44 个既有产物**逐字节不变**。
- **阈值终核**：E01 `[0.52,0.25,0.39,0.51,0.19]`、E04 `[0.47,0.37,0.50,0.68,0.46]`，wlf npy 与 A 重搜逐项一致；E02/E03 以第 4 天全精度验收记录为准（本轮回归确认 A 侧未变）。
- **指标终核**：E01/E04 A 复算 vs wlf 全精度差 **0**（注意 wlf metrics json 的 P/R/F1 为**独立阈值口径**，非固定 0.5；AP/AUROC 与阈值无关）。
- **贡献矩阵**：accept 重跑 vs B matrix.csv / C JSON 差 ≤1e-7 断言通过。
- **种子43 纸面核对**：ΔAP42 vs A 验收矩阵最大差 5.4e-17；内部自洽/均值/SD/同号复算一致（`seed43_check.json`）。
- **种子43 段二 npz 验收（2026-12-27 午后，B push zlh@`91face7` 后 A 逐文件下载）**：六组 val 预测 npz 对齐 2,146 条 ✅、目标类 AP vs `detail.csv` 差 **0.0** ✅、history 重算选轮 5/10·8/13·11/16·8/13·5/10·17/22 全一致 ✅、两 HYP 目标 full 预测逐值一致 ✅、`best.pt` SHA-256 一致 ✅；六组 npz 存档 `results/predictions/seed43/`（无波形，B 命名）；证据 `metrics/seed43_check.json`（`zip_acceptance`）。**代码三件指纹 14:25 全部闭合**（B 说明混合行尾；A 重建后 yaml/resnet1d/train 均与 freeze.json 一致，见 §10.6）。

### 10.6 zlh@91face7 交付核对与代码指纹复核（14:25 已闭合）

- B 于 2026-12-27 13:32–13:36（GMT+8）推送 `f5cd6a3`（README 记录 B 确认）、`d26e8e8`（种子43 六组 config/history/selection）、`91face7`（主权重 `checkpoints/E01/best.pt`、种子42 五组消融权重+预测、种子43 六组权重+日志+预测、`results/day7/day7.zip`、`results/day7/E01_for_C.zip`）。
- **A 段二取件**：六组 npz / 六份 history / best.pt / 代码三件，逐文件下载至 `A_day8/day7_zip/`，`manifest.json` 映射 full↔control、mask↔mask<source>；`ablation_analysis.py --stage seed43 --zip A_day8/day7_zip` 全断言通过。
- 代码指纹（**2026-12-27 14:25 全部闭合**）：best.pt ✅。B 说明 freeze.json 记录的是其工作区原始字节，行尾为**混合 LF/CRLF**：`configs/baseline.yaml` 第 11、12 行 CRLF 其余 LF，`models/resnet1d.py` 第 44 行 CRLF 其余 LF，`train.py` 全 CRLF；三份文件转 LF 后与 91face7 Git blob 逐字节相同。**A 按该规则由仓库 LF 版重建后，三份 SHA-256 均与 freeze.json 精确一致**（`train.py` `24475faa…`、`baseline.yaml` `3f3e0bc0…`、`resnet1d.py` `b1f7db15…`）→ 指纹疑点关闭，非版本差异；后续跨机核验文本文件需先统一行尾约定。
- ⚠️ **纪律提示（已达成处理共识，待第 9 天落实）**：B 将权重（含 10 份 `best.pt`）与 `day7.zip`/`E01_for_C.zip` 推至公开仓库 `zlh`，与「权重/zip 原件不入库」约定不符；B 于 14:20 回应：**同意第 9 天合并 main 前统一处理**（由仓库管理员协调访问权限、历史清理及受限交付；仅取消跟踪不能删除历史版本）。`zlh@3551bca` 已改 `.gitignore`，但历史中 12 个 `best.pt` 与两个 Day7 ZIP 仍留存；A 侧不改他人分支，第 9 天整合时复核处理结果。

### 10.7 test 最终评估回执（B → A，2026-12-27 14:20；原始件 `BtoA第八天回执与训练方法-README.md`）

**B 接收回执**：B 在 zlh@`91face7` 工作区使用 `ToB联调包/npz` 完整集；test.npz 103,662,674 B、SHA-256 `34996411…a10ae`，四字段指纹与 A 一致，逐行核对 2,158 条 / 1,877 患者，与 train/val 无交集 → §10.3 B 回执完成。
**一次性推理**：B 已完成一次 test 推理，后续只复用 `results/day8/test/E01_test.npz`，**禁止重选模型或阈值**；C 从 `results/day8/E01_for_C.zip` 读取 ecg_id、y、prob 与冻结阈值独立评价。
- `E01_test.npz` SHA-256：`69161c44cbcf7ccbce6e15b15530e36fd5381efbd3b406060bb3006bd071eb97`
- `E01_for_C.zip` SHA-256：`5070a410985f05363a494ca4e1f06d4a95dbdd48193387f2a698a27bedb62cbe`

**B 报告结果（16:10 已由 C 与 A 双双独立复核，三方全精度差 0）**：

| 口径 | Macro-AUROC | Macro-AP | Macro-Precision | Macro-Recall | Macro-F1 | Micro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| 固定 0.5 | 0.9269 | 0.8217 | 0.7876 | 0.6964 | 0.7283 | 0.7760 |
| 冻结逐类阈值 | 0.9269 | 0.8217 | 0.7113 | 0.7956 | 0.7491 | 0.7785 |

- 阈值顺序 NORM/MI/STTC/CD/HYP = `[0.52, 0.25, 0.39, 0.51, 0.19]`；`>=` 判阳。逐类阈值下 HYP Recall 0.3969→0.6794、Precision 0.7704→0.5477。
- **复核完成（2026-12-27 16:10）**：
  - C `wlf@28954db` `results/day8/test_review.json`：`pred_sha256` `69161c44…71eb97`、2,158 条、行序与 A `test_ids_A.csv` 一致、110 个指标/混淆字段最大差 **0**、不一致 0 项。
  - A 从 B `E01_for_C.zip` 解压 `E01_test.npz`，与 `data/processed/test.npz` 逐值核对 `ecg_id`/`y`，复算两口径逐类/Macro/Micro AUROC·AP·P·R·F1 与五张混淆矩阵，与 B `test.json` 最大差 **0**；字段 SHA-256：ecg_id `6d301c8a…`、y `b0545de7…`、prob `a21b86da…`；存档 `metrics/test_final_A_check.json`、`tables/test_final_A_check.md`、`predictions/E01_test.npz`（104,324 B，无波形）。
  - C 六例错误案例（ecg_id 1186/10766/9543/16748/1013/1745，行号 152/1179/1057/1746/127/212）真实/预测标签与冻结阈值判定 6/6 吻合；E12 未遮挡基线 Macro-AP 0.822485 与 A E01 val 一致、前 6 名（V5 +0.050528 / HYP +0.176131 等）一致；双种子三方向与 A `seed43_pairs_A.md` 一致。
  - 两口径核心差异：冻结逐类阈值相对固定 0.5 使 Macro-Recall 0.6964→0.7956、Macro-F1 0.7283→0.7491，HYP Recall 0.3969→0.6794 / Precision 0.7704→0.5477 / F1 0.5239→0.6065，总 FP 538→815、FN 681→493；**两套口径分开报告，严禁混比**。
- **训练方法摘录**：ResNet1D 四阶段各 2 残差块，通道 64/128/256/512，GAP + Dropout 0.3 → 5 logits；E01 plain BCE（无加权）、AdamW lr 1e-3 / wd 1e-4、batch 64、seed 42、≤30 轮、val Macro-AP 选模、patience 5；第 17 轮停止、第 12 轮最佳（val Macro-AP 0.8225）；复现命令 `train.py --experiment E01 --data "ToB联调包/npz" --output results/reproduce`（输出隔离正式权重）。

### 10.5 B 组确认回执（2026-12-27 13:24 群内同步，A 转录）

| 确认事项 | B 组核验结果 |
|---|---|
| 主模型 E01 第 12 轮 | ✅ 一致 |
| 模型训练参数 | ✅ 一致 |
| 五类分类阈值 | ✅ 一致 |
| 标签消融实验口径 | ✅ 一致 |
| 多种子重复实验 | ✅ 已完成 |
| 测试集解冻条件 | ✅ 尚未使用测试集 |

- B 备注：种子 43 三个关键方向配对复跑已完成，结果已推送至 zlh 分支（当日 13:36 推送 `91face7` 交付六组 npz/history/权重；段二验收通过，见 §10.6）。14:20 B 另发回执：test.npz 回执一致、完成一次 test 推理（§10.7），并同意权重/zip 公开暴露问题于第 9 天合并前统一处理。
- C 组确认口径：C 为阈值冻结源（wlf `results/thresholds/E01_val_thresholds.npy`）与最终评价主责，A 已逐项核对一致（§3、§10.4）。
