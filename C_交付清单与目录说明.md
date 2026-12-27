# PTB-XL ECG 多标签分类 · 成员 C 产出文件夹

> 成员 C（评价与创新）的工作目录。对应小组仓库 `https://github.com/ZhangLiehan9/PTB-XL_ECG-` 的 `wlf` 分支。
> 标签顺序固定为 **NORM、MI、STTC、CD、HYP**（多热编码）；Python 一律使用 `D:/softwareown/python/python.exe`（numpy 2.5.5 / sklearn 1.10.0 / scipy / matplotlib 3.11.2）。

## 目录结构

```
PTB-XL_ECG-/
├── C_交付清单与目录说明.md                  本说明：文件清单、命名规范、运行命令
├── .gitignore                             排除原始数据、缓存、模型权重
├── C_Day1_指标与实验表_确定版.md            第 1 天：指标体系、实验表 E01–E14、三方接口
├── C_Day3_E01验证集结果整理.docx            第 3 天：E01 指标表、PR 曲线、阈值对照
├── C_Day4_固定与独立阈值对比.docx            第 4 天：三组损失固定/独立阈值对比与长尾对比初版
├── C_Day4_报告素材_实验发现与结论.docx       第 4 天：可直接并入 01_实验报告.docx 的成稿素材
├── C_Day5_E04复核与消融接口.docx            第 5 天：E04 复核、四组对比更新、消融接口约定
├── C_Day6_标签消融独立验收与贡献分析.docx   第 6 天：五组消融独立验收、贡献矩阵、共现—贡献对照
├── C_Day8_测试集复核与错误案例分析.docx     第 8 天：测试集独立复核、六类错误案例、E12 导联遮挡与双种子热力图
├── evaluation/                             C 的全部可复现代码
│   ├── metrics.py                          五项指标、Macro/Micro、五张二元混淆矩阵
│   ├── threshold.py                        逐类阈值搜索（0.05~0.95 步长 0.01）与固定 0.5 对照
│   ├── evaluate.py                         联调与评估入口（核对、阈值保存/加载、指标 JSON）
│   ├── pr_curve.py                         五类 PR 曲线 + Macro 平均曲线
│   ├── compare_thresholds.py               E01–E04 固定 vs 独立阈值对比表生成
│   ├── plot_threshold_comparison.py        四组逐类 F1 对比柱状图绘制
│   ├── plot_loss_comparison.py             四组 Macro PR 曲线与宏观指标对比图绘制
│   ├── ablation.py                         标签消融贡献计算、贡献矩阵/热力图、剩余四类选轮接口
│   ├── compare_cooccurrence_contribution.py 共现 Lift—ΔAP 关联对照表与散点图
│   ├── day8_review.py                      第 8 天：测试集独立复核（两套口径逐字段对照 test.json）
│   ├── error_analysis.py                   第 8 天：六类错误案例筛选、波形图与 FP/FN 统计
│   ├── explain.py                          第 7 天补交：E12 单导联遮挡与 ΔAP 热力图
│   └── plot_dual_seed_contribution.py      第 7 天补交：种子 42 主色 + 三方向双种子标注热力图
└── results/
    ├── predictions/                        B 交接的验证集预测（ecg_id / y / prob，均 2146 条）
    │   ├── E01..E04_val.npz                四种损失函数（共 4 个）
    │   └── E01_mask_*_val.npz              五组标签损失屏蔽消融（共 5 个）
    ├── metrics/
    │   ├── E01..E04_val_metrics.json       各实验独立阈值下完整指标与混淆矩阵（共 4 个）
    │   ├── threshold_comparison.csv        20 行（四组 × 五类）固定/独立阈值对比
    │   └── loss_comparison.csv             四种损失函数宏观汇总
    ├── thresholds/
    │   └── E01..E04_val_thresholds.npy     各实验验证集最优阈值，互不覆盖（共 4 个）
    ├── ablation/
    │   ├── contribution_matrix.csv         C 独立复算贡献矩阵（行=屏蔽，列=目标，对角线留空）
    │   ├── contribution_heatmap.png        贡献矩阵热力图
    │   ├── ablation_contributions.json     五组消融逐标签 AP、ΔAP 与选轮明细
    │   ├── cooccurrence_contribution.csv   20 个跨标签方向的 Lift—ΔAP 对照表
    │   ├── contribution_heatmap_dual_seed.png 三方向双种子标注热力图（绿框同号、紫框反号）
    │   ├── dual_seed_contributions.csv     20 方向双种子/单种子标注表
    │   ├── reference/                      B 的第 6 天 8 张汇总 CSV 与第 7 天双种子明细/汇总
    │   └── logs/                           五组消融的 config.yaml 与 history.csv（选轮复现）
    ├── day8/                               测试集独立复核与错误分析（均不含原始波形）
    │   ├── test_review.json                哈希/ID/110 字段对照证据
    │   ├── test_review_summary.csv         两套口径逐类与 Macro/Micro 指标表
    │   ├── test_metrics_fixed.json         固定 0.5 指标与五张混淆矩阵
    │   ├── test_metrics_frozen.json        冻结逐类阈值指标与五张混淆矩阵
    │   ├── error_cases.csv                 六例错误案例明细（概率/阈值/原因/改进）
    │   ├── error_analysis.json             六例筛选依据与错误统计
    │   └── error_breakdown.csv             两套口径逐类 TP/FP/FN/TN
    ├── explain/                            E12 单导联遮挡（12×5 ΔAP）
    │   ├── lead_ablation_ap.csv            12 导联 × 5 类 ΔAP 与 Macro-ΔAP
    │   ├── lead_importance_ranking.csv     按 Macro-ΔAP 的导联重要性排序
    │   ├── lead_ablation_metrics.json      哈希、未遮挡对齐误差、基线与遮挡 AP
    │   └── lead_ablation_heatmap.png       12×5 ΔAP 热力图
    └── figures/
        ├── E01..E04_val_pr_curve.png       各实验 PR 曲线（共 4 张）
        ├── E01-E03_threshold_comparison.png 第 4 天三组对比图（保留供历史文档引用）
        ├── E01-E04_threshold_comparison.png 四组逐类固定/独立阈值 F1 对比图
        ├── E01-E04_loss_comparison.png     四组 Macro PR 曲线与宏观指标对比图
        ├── cooccurrence_vs_contribution.png 共现 Lift 与监督贡献散点图
        ├── error_case1..6_*.png            六类错误案例 12 导联波形 + 概率阈值图
        └── error_cases_overview.png        六例概率与阈值总览
```

## 命名规范

统一为 `<实验名>_<用途>.<后缀>`，例如 `E04_val_metrics.json`、`E01_mask_HYP_val.npz`。`evaluate.py` 与 `pr_curve.py` 自动按输入文件名输出；各模型阈值独立保存，绝不跨模型混用。

## 常用命令（在项目根目录执行）

```bash
# 验证集：核对 + 搜阈值 + 出指标
"D:/softwareown/python/python.exe" evaluation/evaluate.py --pred results/predictions/E04_val.npz --mode val

# 绘制 PR 曲线
"D:/softwareown/python/python.exe" evaluation/pr_curve.py --pred results/predictions/E04_val.npz

# 四组固定 vs 独立阈值对比与绘图
"D:/softwareown/python/python.exe" evaluation/compare_thresholds.py
"D:/softwareown/python/python.exe" evaluation/plot_threshold_comparison.py
"D:/softwareown/python/python.exe" evaluation/plot_loss_comparison.py

# 标签消融：自测 / 选轮核对 / 五组真实贡献复算
"D:/softwareown/python/python.exe" evaluation/ablation.py --self-test
"D:/softwareown/python/python.exe" evaluation/ablation.py --history results/ablation/logs/E01_mask_HYP_history.csv --mask-label HYP
"D:/softwareown/python/python.exe" evaluation/ablation.py \
    --full results/predictions/E01_val.npz \
    --ablated \
      results/predictions/E01_mask_STTC_val.npz STTC \
      results/predictions/E01_mask_HYP_val.npz HYP \
      results/predictions/E01_mask_MI_val.npz MI \
      results/predictions/E01_mask_CD_val.npz CD \
      results/predictions/E01_mask_NORM_val.npz NORM \
    --out-dir results/ablation

# 共现 Lift 与监督贡献关联对照
"D:/softwareown/python/python.exe" evaluation/compare_cooccurrence_contribution.py

# 测试集：必须加载已冻结的验证集阈值，不重搜
"D:/softwareown/python/python.exe" evaluation/evaluate.py --pred results/predictions/<exp>_test.npz --mode test --thresholds results/thresholds/<exp>_val_thresholds.npy

# 第 8 天：测试集独立复核（输入为队友私发文件，不入库）
"D:/softwareown/python/python.exe" evaluation/day8_review.py \
    --pred <E01_test.npz> --thresholds <E01_val_thresholds.npy> \
    --reference <test.json> --ids <test_ids_A.csv>

# 第 8 天：六类错误案例分析（test.npz 仅本地读取，不入库）
"D:/softwareown/python/python.exe" evaluation/error_analysis.py \
    --pred <E01_test.npz> --data <test.npz> \
    --thresholds <E01_val_thresholds.npy> --ids <test_ids_A.csv>

# 第 7 天补交：E12 单导联遮挡（需 torch；本机使用 Python 3.13 环境）
python evaluation/explain.py --weights <best.pt> --model <resnet1d.py> --val <val.npz> \
    --ref results/predictions/E01_val.npz --thresholds results/thresholds/E01_val_thresholds.npy

# 第 7 天补交：双种子标签贡献热力图
"D:/softwareown/python/python.exe" evaluation/plot_dual_seed_contribution.py
```

## 入库边界

- **要传**：`evaluation/*.py`、`results/` 各子目录、七份 C 的文档、`.gitignore`、本说明文件。
- **不要传**：原始 ECG 数据（`data/`、`records100/`、`*.dat`、`*.hea`、`ptbxl_database.csv`、`scp_statements.csv`、`test.npz`、`val.npz`）、模型权重（`best.pt`）、`__pycache__`、聊天截图、B 交接的原始压缩包、`.miora` 临时文件。`.gitignore` 已默认排除原始数据与权重。
- **口径提醒**：
  - B 的 `summary.csv` / `classes.csv` 中 Macro-F1 为固定 0.5 口径；独立阈值下的 F1 见 `results/metrics/*_val_metrics.json`，二者不可混比。
  - 贡献矩阵对角线留空（不评价自监督差值），与 B 的 `matrix.csv` 一致；自监督 AP 差值另存于 `ablation_contributions.json` 的 `target_delta_ap`。
  - 第 6 天消融与共现—贡献对照为单种子（42）探索性结果；第 7 天双种子只复核 STTC→HYP（同号正）、CD→HYP（同号负）、HYP→STTC（反号未复现）三方向，不可作统计显著性或医学因果结论。
  - 第 8 天测试正式结果以冻结 E01 种子 42 第 12 轮与逐类阈值 `[0.52, 0.25, 0.39, 0.51, 0.19]` 为准，另报固定 0.5；C 独立复核两套口径共 110 个字段最大绝对差 0.0，未重训、未重推理、未重搜阈值。
  - E12 导联遮挡以未遮挡 AP − 单导联置零 AP 定义 ΔAP，未遮挡推理已对齐 `E01_val.npz`（最大误差 1.192e-07）；结果仅描述本冻结模型与验证集。
- **主模型**：按 Macro-AP 选定 E01 第 12 轮（0.8225）；E04 仅作固定阈值下长尾优化对照。
