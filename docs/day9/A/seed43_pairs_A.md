# 种子43 配对复跑：Lift–两种子 ΔAP 对照与 A 验收（成员 A，第 8 天）

> **状态：段二 npz 正式验收通过（2026-12-27 午后）** —— 源 zlh@`91face7`（六组 val 预测 npz + history + 主权重 best.pt，A 逐文件下载至 `A_day8/day7_zip/` 并以 manifest 组织）；`ablation_analysis.py --stage seed43 --zip A_day8/day7_zip` 全部断言通过；六组 npz 已存档 `results/predictions/seed43/`（无波形）。
> 来源：zlh@`91face7` `docs/day7/`（summary/detail/freeze/report；参考副本 `A_day8/reference/zlh/day7/`）；种子42 数字 = A Day6 验收 `ablation_check.json`（本日回归逐字节不变）。
> **口径纪律**：种子42 = 口径①（复用 E01 ep12）；种子43 = 口径②（配对重训完整对照）。**只比方向/符号，幅度不可混比**；均值/标准差为 B 附表探索性统计（混口径），不用于主结论；两种子仍不足以谈显著性。

## 1. 三方向两种子对照表

| 方向 | 共现 | Lift | ΔAP42（口径①） | ΔAP43（口径②） | 均值* | 样本SD* | 同号 | 结论 |
|---|---:|---:|---:|---:|---:|---:|---|---|
| STTC->HYP | 1222 | 2.354 | +0.012475 | +0.037397 | +0.024936 | 0.017623 | 是 | 两种子同号正：稳健正收益（探索性） |
| HYP->STTC | 1222 | 2.354 | +0.016386 | -0.009753 | +0.003317 | 0.018482 | **否** | 种子43 反号，未复现：仅种子42 成立，方向不确定（种子依赖） |
| CD->HYP | 625 | 1.290 | -0.006011 | -0.013008 | -0.009509 | 0.004948 | 是 | 两种子同号负：稳健负向，任务冲突候选加强（探索性） |

*均值/SD 混口径，仅探索性附表（B summary.csv 口径），严禁当主结论。Lift/共现由 A train.npz 重算。

## 2. 段一核对记录（全部通过）

- ΔAP42 vs A 验收矩阵：最大绝对差 **8.33e-17**（容差 1e-7）。
- detail.csv 种子42 full/masked AP vs A 复算：逐项差 <1e-7（见 seed43_check.json checks）。
- 种子43 内部自洽（full−masked=delta）与 summary/detail 一致性：差 <1e-12。
- mean / sample_sd(ddof=1) / same_sign 复算：与 B summary.csv 逐项一致。
- **确定性观察**：种子43 两个 HYP 目标 full 模型（STTC 对/CD 对，均 ep5）AP 逐位一致（0.6689428258233536），与同种子同配置确定性训练预期相符；**段二已逐值核验：两组 full 预测 npz 逐值相同（determinism_probs_identical=True）**。
- Lift：STTC↔HYP 2.354（共现 1222）、CD↔HYP 1.290；两方向共现强度相同，监督收益的方向稳定性却不同。

## 3. B 报告选轮（段二 history.csv 复核通过）

| 屏蔽项 | full 最佳/停止 | mask 最佳/停止 | full 共同四类 AP | mask 共同四类 AP |
|---|---|---|---:|---:|
| STTC | 5/10 | 8/13 | 0.813787 | 0.810805 |
| HYP | 11/16 | 8/13 | 0.853225 | 0.855022 |
| CD | 5/10 | 17/22 | 0.797875 | 0.806221 |

六组共 84 轮（B 报告）；停止轮均 = 最佳轮 + 5（patience 5）。mask HYP 的共同四类 AP 高于 full（0.855022 > 0.853225），其 STTC 目标 AP 亦更高，故 ΔAP 为负——选轮口径与目标口径须分开看。**段二复核**：六组 history.csv 重算选轮（最佳/停止）逐组与 B 报告一致（上表 6 格全部一致），共同四类 Macro-AP 与 B 报告最大差 2.2e-16。

## 4. 结论措辞（供报告 3.8 增补 / C 热力图标注）

1. **STTC→HYP**：两种子同号正（+0.012475 / +0.037397），稳健正收益（探索性）。
2. **HYP→STTC**：种子43 反号（−0.009753），**未复现**；第 7 天「全场最大正方向」降级为「种子42 依赖、方向不确定」。四象限归类相应更新（强共现+正贡献 → 方向不确定备注）。
3. **CD→HYP**：两种子同号负（−0.006011 / −0.013008），任务冲突候选加强。
4. 共现强度（Lift 对称）不能预测监督收益的方向稳定性；方向性结论必须多种子检验。
5. C 热力图标注建议（B 已提）：仅 3 方向有双种子结果，其余 17 方向标单种子。

## 5. 段二 npz 验收（2026-12-27 午后，全部通过）

| 项 | 结果 |
|---|---|
| 六组 npz 对齐 val 2,146 条（ecg_id / y 逐值一致；prob 2146×5，[0,1] 合法） | ✅ |
| 目标类 AP 复算 vs B `detail.csv`（六组） | ✅ 逐项差 **0.0** |
| 选轮复核（history.csv 重算最佳/停止，六组） | ✅ 5/10、8/13、11/16、8/13、5/10、17/22 与 B `selection.csv` 一致 |
| history 列 vs B 报告共同四类 AP | ✅ 最大差 2.2e-16 |
| 两个 HYP 目标 full 预测逐值一致（确定性） | ✅ `determinism_probs_identical=True` |
| `checkpoints/E01/best.pt` SHA-256 `f67b31d6…041c6` vs freeze.json | ✅ 一致 |
| npz 存档 `results/predictions/seed43/`（6 份，无波形，B 命名） | ✅ |

执行：`python preprocessing/ablation_analysis.py --stage seed43 --zip A_day8/day7_zip`（manifest：`A_day8/day7_zip/manifest.json`，full↔control、mask↔mask<source>）。证据：`metrics/seed43_check.json`（`stage` / `zip_acceptance` / `code_fingerprint_check`）。

### 5.1 代码文件指纹（2026-12-27 14:25 全部闭合）

| 文件 | freeze.json SHA-256 | A 复核方式与结果 | 结论 |
|---|---|---|---|
| `checkpoints/E01/best.pt` | `f67b31d6…` | 二进制直接比对 | ✅ 一致 |
| `train.py` | `24475fa0…` | B 本机全 CRLF；由仓库 LF 版重建 CRLF 后一致 | ✅ 一致 |
| `configs/baseline.yaml` | `3f3e0bc0…` | B 本机**第 11、12 行 CRLF、其余 LF**；A 按此混合行尾由仓库 LF 版重建，SHA-256 精确一致 | ✅ 一致 |
| `models/resnet1d.py` | `b1f7db15…` | B 本机**第 44 行 CRLF、其余 LF**；A 按此混合行尾重建，SHA-256 精确一致 | ✅ 一致 |

- B 说明（`BtoA第八天回执与训练方法-README.md`）：freeze.json 记录 B 工作区**原始字节**，三份文件为混合 LF/CRLF；转 LF 后与 git blob 逐字节相同。
- A 已用 `A_day8/day7_zip/code/` 的仓库 LF 版重建验证：三份 SHA-256 与 freeze.json **逐位一致**，疑点关闭（非版本差异）。后续跨机比对文本文件需先统一行尾约定。

---
单种子/两种子均探索性；口径①②不可混比；统计关联 ≠ 医学因果 ≠ 迁移收益。