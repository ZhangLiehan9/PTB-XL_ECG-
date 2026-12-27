# PTB-XL ECG 多标签分类 · 数据工程与数据分析（A / mrj 分支）

基于 PTB-XL v1.0.3 的十二导联心电图五标签（NORM、MI、STTC、CD、HYP）多标签分类课程项目。本分支为成员 A（数据工程与多标签分析）产物；B（模型训练）在 `zlh` 分支，C（评价与标签贡献）在 `wlf` 分支，`main` 待团队约定后整合。

## 目录（本分支扁平约定）

| 路径 | 内容 |
|---|---|
| `prepare_data.py` | 数据读取、SCP 标签映射、官方 fold 划分、患者隔离检查、按导联 Z-score（仅训练集拟合）；含波形形状校验与排除清单 |
| `label_analysis.py` | 多标签分布 / 长尾权重 / 共现·条件概率·Lift / 高频组合 UpSet / NORM 冲突核查 |
| `longtail_comparison.py` | E01–E04 长尾对比数据侧归因：交接核验、权重-召回归因（E04 用 sqrt 权重口径 corr）、子集分析、HYP 共现分组、NORM 冲突预测导出、HYP 子组清单、E01 共同四类选轮表（第 5 天） |
| `ablation_analysis.py` | 五组标签消融数据侧验收（对齐/选轮复核/贡献矩阵三方对照/HYP 亚组归因，第 6 天）与共现-贡献四象限关系分析（20 方向 Lift–ΔAP、相关性、象限散点图，第 7 天） |
| `evaluate.py` | 指标与阈值搜索（A 第 3 天代做；C 的正式版在 wlf 分支 `evaluation/`，以 C 版为准） |
| `tables/` | 统计表：标签分布、长尾、共现、NORM 冲突、长尾对比（四组）、子集分析（四组）、消融候选与落地记录、消融贡献矩阵（A 复算）、HYP 子组清单与 mask_STTC 亚组/翻转清单、E01 共同四类选轮表、共现-贡献对照（A 版）、**方案冻结清单（第 7 天晚，2026-12-27 三方确认生效）** |
| `figures/` | 全部结果图（分布、频次、热力图、UpSet、PR 曲线、权重归因、HYP 分组、E01–E04 频次图、Lift–ΔAP 四象限散点） |
| `metrics/` | E01 指标、标签分析数值、类别权重、标准化参数、E02/E03 与 E04 验收记录、长尾对比数值（四组）、**五组消融验收与数值、共现-贡献数值** |
| `thresholds/` | E01 逐类最优阈值（与 wlf 冻结版一致；E02/E03/E04 阈值见 wlf 分支，逐模型独立、不可混用） |
| `predictions/` | E01/E02/E03/E04 及 **E01_mask_STTC/HYP/MI/CD/NORM** 验证集预测（ecg_id/y/prob，2146×5，**无波形**） |
| `实验报告_第1-3章初稿.md` | 报告第 1–3 章（第 1 章研究背景；3.6 四组对比与主模型决定；3.7 研究问题与方案冻结声明；3.8 共现与监督贡献关系） |
| `技术方案_v1.0.md` | 团队技术方案 |

## 环境与数据

- Python 3.12，`pip install -r requirements.txt`（版本为本机实测）。
- **数据不随仓库分发**：从 [PhysioNet](https://physionet.org/content/ptb-xl/1.0.3/) 下载 PTB-XL v1.0.3（records100 + ptbxl_database.csv + scp_statements.csv），解压到本地 `PTB_XL数据/` 后运行 `prepare_data.py`，生成 `data/processed/{train,val,test}.npz`（约 1GB，不入库）。

## 复现命令

```bash
python prepare_data.py            # 数据构建（--mode smoke 可只出联调小样本）
python label_analysis.py          # 第 3 天：分布/长尾/共现/UpSet/NORM 核查
python longtail_comparison.py     # 第 5 天：需 predictions/E01-E04_val.npz
python ablation_analysis.py --stage accept        # 第 6 天：五组消融验收，需 5 份 mask npz 与参考件
python ablation_analysis.py --stage cooccurrence  # 第 7 天：共现-贡献四象限分析
python evaluate.py --tag E01 --pred predictions/E01_val.npz
```

## 口径与纪律

- 标签顺序固定 **NORM、MI、STTC、CD、HYP**；AP 统一 `sklearn.average_precision_score`；Macro 为五类算术平均。
- 主统计集合 = 训练集（17,084）；val（2,146）用于选模/阈值/分析对照；**test（2,158）冻结至方案确定后最终评估**。
- 固定 0.5 阈值与逐类独立阈值的结果分开标注，不混比；阈值逐模型独立搜索，不跨模型沿用。
- 单种子结果为探索性；统计关联不解释为医学因果。
- 原始 ECG 数据与波形 npz 不入库（见 `.gitignore`）。

## 当前进度（第 8 天，冻结生效 / test 一次性最终评估三方一致闭环）

E01 BCE / E02 Weighted BCE / E03 Focal / E04 Sqrt 加权全部完成并验收（Macro-AP 0.8225 / 0.8165 / 0.8070 / 0.8178）。**主模型定案 = E01 第 12 轮**（val Macro-AP 选模）。

**第 6 天（A 补做验收）**：五组标签屏蔽消融完成（B 训练 zlh、C 独立验收 wlf、A 数据侧复算三方一致——B 自检 + C 独立 + A 第三方 = 三重验证闭环）。20 方向 14 正 6 负，行均值 NORM > HYP > MI > STTC > CD；HYP→STTC +0.016386 全场最大；CD↔HYP 双向负迁移（Lift 1.29 却互相干扰）；NORM→STTC/CD 近互斥却大正（两处预期反转）。完整对照为口径①复用 E01 ep12，单种子 42 探索性。验收与复算见 `metrics/ablation_acceptance.md`、`tables/ablation_matrix_A.md`、`tables/hyp_mask_subgroup.md`。

**第 7 天**：共现–贡献四象限分析（全部 20 方向 Pearson r=+0.185；剔除 NORM 后异常类 12 方向 r=+0.748），图 `figures/lift_vs_contribution_quadrants.png`、表 `tables/cooccurrence_vs_contribution_A.md`；**方案冻结草案已完成**（`tables/freeze_checklist.md`：主模型 E01 ep12、阈值冻结源 wlf（A 逐项核对一致）、消融口径①主结果 + 口径②多种子验证、test 第 8 天三方确认后一次性解冻评估），**待第 7 天晚三方群里确认后生效**。报告第 1–3 章初稿更新至 3.8。

**第 8 天（数据侧核对与 PPT）**：全量回归（`label_analysis.py` / `longtail_comparison.py` / `ablation_analysis.py --stage all` 重跑，44 个既有产物逐字节不变）；冻结前统计终核——E01/E04 阈值与 wlf npy 逐项一致，逐类指标与 wlf metrics json 全精度差 0（独立阈值口径），贡献矩阵三方一致，证据 `metrics/final_crosscheck_day8.json`、`metrics/regression_day8.json`；关键文件 SHA-256 核验与 B `freeze.json` 逐项一致，`tables/freeze_checklist.md` 新增 §10 指纹核验与 test 解冻交付记录模板。种子 43 段一纸面核对（依 B 公开 summary/detail.csv）：STTC→HYP +0.0374 与种子 42 同号稳健、HYP→STTC 反号未复现、CD→HYP 同号负；**段二 npz 验收已通过**（B 于 zlh@`91face7` 推送六组预测/history/主权重）：六组对齐 2,146 条、AP 复算差 0、选轮一致、两 HYP 目标 full 预测逐值一致、`best.pt` 指纹一致；npz 存档 `predictions/seed43/`（`ablation_analysis.py --stage seed43`、`tables/seed43_pairs_A.md`、`figures/seed43_delta_comparison.png`、`metrics/seed43_check.json`）。数据部分 PPT 页 1–4 初稿（`ppt/A_数据部分_v0.pptx` + 讲稿，本地不入库），波形示例图 `figures/ecg_example.png`（val 样本 ecg_id=39，MI+STTC）。

**第 8 天午后（冻结生效）**：**三方确认完成（2026-12-27）**——A 数据侧核对通过、B 逐项确认六项一致（主模型 E01 ep12 / 训练参数 / 五类阈值 / 消融口径 / 种子43 已完成 / 未使用测试集，回执见 `tables/freeze_checklist.md` §10.5）、C 已确认；`tables/freeze_checklist.md` 抬头改为「已三方确认生效」，§10.3 交付记录开始登记。**test.npz 已解冻**：待 A 私下交付 B/C（指纹 `34996411…a10ae`）→ B 推理 `E01_test.npz` → C 一次性最终评价（冻结阈值 + 固定 0.5 双口径，禁止重搜）。（当日 14:20 后续：test.npz 已交付、B 已回执并完成一次推理，见下一段。）**同日 13:36 B 推送 zlh@`91face7`**（主权重 `checkpoints/E01/best.pt`、种子42/43 权重与预测、`day7.zip`、`E01_for_C.zip`）：A 已下载完成种子43 段二 npz 验收（全部通过，见上），`best.pt` 指纹一致；`train.py` 需按 CRLF 规范化后一致，`configs/baseline.yaml`/`models/resnet1d.py` 仓库版与 freeze.json 相符性当时待 B 解释（14:25 已闭合：B 工作区混合行尾，重建后三份指纹精确一致）；**B 将权重与 zip 直接入库，与「权重不入库」约定不符，已在冻结清单 §10.6 记录（B 同意第 9 天合并前统一处理）**。

**第 8 天 14:25 更新（B 回执与 test 推理）**：B 回执确认 test.npz 指纹一致（`34996411…a10ae`，103,662,674 B，2,158 条 / 1,877 患者，四字段指纹一致、无交集）；**已完成一次 test 推理**（仅复用 `results/day8/test/E01_test.npz`，SHA-256 `69161c44…71eb97`；`E01_for_C.zip` SHA-256 `5070a410…2cbe`），B 报告固定 0.5 口径 Macro-AP 0.8217 / Macro-F1 0.7283、冻结逐类阈值 Macro-F1 0.7491（16:10 A 解压 `E01_for_C.zip` 独立复核、C `wlf@28954db` 110 字段复核，**三方全精度差 0**，见下）。**代码指纹疑点闭合**：B 说明 freeze.json 记录工作区混合行尾（yaml 11–12 行、resnet1d 第 44 行、train.py 全 CRLF），A 按规则重建后三份 SHA-256 与 freeze.json 精确一致。**权重/zip 公开暴露**：B 同意第 9 天合并 main 前统一处理（权限/历史清理/受限交付）；冻结清单新增 §10.7（B 回执、推理指纹与待复核指标）并更新 §10.1/§10.6。

**第 8 天 16:10（test 最终评估闭环）**：B 推送 `zlh@3551bca`（Day8 回执与训练方法、阈值 npy、复现代码），C 推送 `wlf@28954db`（测试集独立复核、六例错误案例、E12 单导联遮挡、双种子贡献热力图）。A 解压 B 的 `E01_for_C.zip`（`5070a410…2cbe`）取出 `E01_test.npz`（`69161c44…71eb97`），与 `data/processed/test.npz` 核对 ecg_id/y 逐值一致，独立复算固定 0.5 与冻结逐类阈值两口径全部指标与混淆矩阵，与 B `test.json`、C `test_review.json`（110 字段）**全精度差 0**；C 六例错误案例、E12 前 6 名导联 ΔAP、三方向双种子贡献均与 A 侧核对一致。证据 `metrics/test_final_A_check.json`、`tables/test_final_A_check.md`；test 预测存档 `predictions/E01_test.npz`（无波形）。**结论：test 仅做一次性最终评估，冻结模型 E01 ep12 正式结果定案**；权重/zip 公开仓历史遗留由 B 共识第 9 天合并 main 前统一处理。
