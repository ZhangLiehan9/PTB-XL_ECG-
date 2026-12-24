# PTB-XL ECG 多标签分类 · 数据工程与数据分析（A / mrj 分支）

基于 PTB-XL v1.0.3 的十二导联心电图五标签（NORM、MI、STTC、CD、HYP）多标签分类课程项目。本分支为成员 A（数据工程与多标签分析）产物；B（模型训练）在 `zlh` 分支，C（评价与标签贡献）在 `wlf` 分支，`main` 待团队约定后整合。

## 目录（本分支扁平约定）

| 路径 | 内容 |
|---|---|
| `prepare_data.py` | 数据读取、SCP 标签映射、官方 fold 划分、患者隔离检查、按导联 Z-score（仅训练集拟合）；含波形形状校验与排除清单 |
| `label_analysis.py` | 多标签分布 / 长尾权重 / 共现·条件概率·Lift / 高频组合 UpSet / NORM 冲突核查 |
| `longtail_comparison.py` | E01–E04 长尾对比数据侧归因：交接核验、权重-召回归因（E04 用 sqrt 权重口径 corr）、子集分析、HYP 共现分组、NORM 冲突预测导出、HYP 子组清单、E01 共同四类选轮表（第 5 天） |
| `evaluate.py` | 指标与阈值搜索（A 第 3 天代做；C 的正式版在 wlf 分支 `evaluation/`，以 C 版为准） |
| `tables/` | 统计表：标签分布、长尾、共现、NORM 冲突、长尾对比（四组）、子集分析（四组）、消融候选、HYP 子组 ecg_id 清单、E01 共同四类选轮表 |
| `figures/` | 全部结果图（分布、频次、热力图、UpSet、PR 曲线、权重归因、HYP 分组；含 E01–E04 频次图） |
| `metrics/` | E01 指标、标签分析数值、类别权重、标准化参数、E02/E03 与 E04 验收记录、长尾对比数值（四组） |
| `thresholds/` | E01 逐类最优阈值（E02/E03/E04 阈值见 wlf 分支与 B 的 day5 classes.csv，逐模型独立、不可混用） |
| `predictions/` | E01/E02/E03/E04 验证集预测（ecg_id/y/prob，2146×5，**无波形**） |
| `实验报告_第1-3章初稿.md` | 报告第 1–3 章（第 1 章研究背景；3.6 四组对比与主模型决定；3.7 研究问题） |
| `技术方案_v1.0.md` | 团队技术方案 |

## 环境与数据

- Python 3.12，`pip install -r requirements.txt`（版本为本机实测）。
- **数据不随仓库分发**：从 [PhysioNet](https://physionet.org/content/ptb-xl/1.0.3/) 下载 PTB-XL v1.0.3（records100 + ptbxl_database.csv + scp_statements.csv），解压到本地 `PTB_XL数据/` 后运行 `prepare_data.py`，生成 `data/processed/{train,val,test}.npz`（约 1GB，不入库）。

## 复现命令

```bash
python prepare_data.py            # 数据构建（--mode smoke 可只出联调小样本）
python label_analysis.py          # 第 3 天：分布/长尾/共现/UpSet/NORM 核查
python longtail_comparison.py     # 第 5 天：需 predictions/E01-E04_val.npz
python evaluate.py --tag E01 --pred predictions/E01_val.npz
```

## 口径与纪律

- 标签顺序固定 **NORM、MI、STTC、CD、HYP**；AP 统一 `sklearn.average_precision_score`；Macro 为五类算术平均。
- 主统计集合 = 训练集（17,084）；val（2,146）用于选模/阈值/分析对照；**test（2,158）冻结至方案确定后最终评估**。
- 固定 0.5 阈值与逐类独立阈值的结果分开标注，不混比；阈值逐模型独立搜索，不跨模型沿用。
- 单种子结果为探索性；统计关联不解释为医学因果。
- 原始 ECG 数据与波形 npz 不入库（见 `.gitignore`）。

## 当前进度（第 5 天）

E01 BCE / E02 Weighted BCE / E03 Focal / E04 Sqrt 加权全部完成并验收（Macro-AP 0.8225 / 0.8165 / 0.8070 / 0.8178，全精度复算与 B 的 summary.csv 一致）。**主模型定案 = E01 第 12 轮**（val Macro-AP 选模）；E04 固定阈值 Macro-F1 0.7428 为四组最高，但 AP 仍低于基线，保留作固定阈值长尾对照。数据侧结论：加权召回改善与类别权重成正比（E02 corr=0.985）；平方根平滑缓解精确率牺牲（HYP Precision 0.493→0.611）但召回回落、AP 未改善；HYP 可检出性依赖 STTC 共现——详见 `tables/longtail_comparison.md`。消融数据侧支持就绪：B 的标签屏蔽训练 smoke 验收通过，`tables/ablation_candidates.md`（含两种对照口径警示）、`tables/hyp_subgroup_ecg_ids.csv`、`tables/e01_common4_rerank.md` 已供 C。报告第 1–3 章初稿完成。