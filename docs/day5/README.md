# 第五天 · 平滑权重与主模型选择

**选用 E01 第 12 轮作为主模型。** 按第 9 折五类 Macro-AP 选模，同分取编号靠前者。保留 E04 作为固定阈值下的长尾优化对照。

| 实验 | 最佳轮 / 总轮 | Macro-AP | Macro-AUROC | Macro-F1 固定 | Macro-F1 逐类 |
|---|---:|---:|---:|---:|---:|
| E01 普通 BCE | 12 / 17 | **0.8225** | **0.9325** | 0.7366 | **0.7592** |
| E02 加权 BCE | 12 / 17 | 0.8165 | 0.9300 | 0.7312 | 0.7570 |
| E03 Focal | 8 / 13 | 0.8070 | 0.9263 | 0.7356 | 0.7487 |
| E04 平方根加权 BCE | 12 / 17 | 0.8178 | 0.9298 | **0.7428** | 0.7560 |

四组使用相同的 1D-ResNet、种子 42、批量 64 和第 1–8 折训练数据。E04 将训练集各类负正样本比取平方根作为正例权重，HYP 权重从 7.0623 降至 2.6575。训练约 32.2 分钟。[配置](../E04/config.yaml) · [日志](../E04/history.csv) · [权重](weights.csv)

## 平滑后减少了多少误报？

第 9 折 2146 条记录中有 268 条 HYP 阳性。固定阈值 0.5，概率达到阈值即判阳性。

| 实验 | 检出 | 误报 | 漏检 | Precision | Recall | F1 | AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| E01 | 114 | 32 | 154 | 78.08% | 42.54% | 0.5507 | 0.6729 |
| E02 | 199 | 205 | 69 | 49.26% | 74.25% | 0.5923 | 0.6672 |
| E03 | 145 | 74 | 123 | 66.21% | 54.10% | 0.5955 | 0.6535 |
| E04 | 160 | 102 | 108 | 61.07% | 59.70% | 0.6038 | 0.6607 |

E04 比 E02 少 103 条误报，同时少检出 39 条。与 E01 相比，E04 多检出 46 条、增加 70 条误报。新增检出净数在伴 STTC、仅 HYP、其他组合三组分别为 25、11、10 条。HYP AP 仍低于 E01，固定阈值 F1 的改善不能说明排序能力提高。

## 阈值与复核

B 按 C 的规则在 0.05 至 0.95 之间每隔 0.01 最大化各类 F1，同分优先接近 0.5，再选较小值。E04 的 HYP 阈值为 0.46，F1 为 0.6101。阈值搜索和评价共用验证集，仅供探索。每组仅一个种子，未使用第 10 折。

[总体结果](summary.csv) · [逐类指标及阈值](classes.csv) · [HYP 分组](hyp_groups.csv) · [A 对接](A.md) · [C 对接](C.md)

在项目根目录运行下列命令。需要本地 results/predictions 下 E01 至 E04 的验证预测。脚本核对编号、标签、最佳轮 AP 并重建四张表，生成 results/day5 下的 A_day5.zip 和 C_day5.zip。含记录级数据的压缩包仅供组内传递。

~~~powershell
.\.venv\Scripts\python.exe evaluation/day5.py
~~~

## A 第五天回传核验

A 的 [E04 验收](https://github.com/ZhangLiehan9/PTB-XL_ECG-/blob/acca96c/metrics/E04_acceptance.md)已完成。B 核对了 A 存档与本地 E04_val.npz 的 Git 对象号，二者一致。组内可从 mrj 提交 acca96c 的 predictions/E04_val.npz 取用。

[A 回传的四组子集表](https://github.com/ZhangLiehan9/PTB-XL_ECG-/blob/acca96c/tables/multilabel_subset.md)已覆盖交接第 3 项。E04 在仅 HYP 的 64 条阳性中检出 34 条，在多标签 HYP 的 204 条阳性中检出 126 条。两类子集的阳性率不同，避免直接横比 AP。B 核对了 268 条 HYP 阳性的编号、五列标签和分组，均一致。

E01 第 12 轮定案。A、B 均得到 E04 的 HYP 阈值 0.46 和逐类阈值 Macro-F1 0.7560，C 独立复核通过。第 10 折保持冻结。[消融准备](ablation.md)

## 第五天三方验收

A 的 acca96c、B 本地和 C 的 3cb6e57 四组验证预测逐字节一致。B 逐项复核了 C 的 [20 行逐类指标](https://github.com/ZhangLiehan9/PTB-XL_ECG-/blob/3cb6e57/results/metrics/threshold_comparison.csv)和[四组宏平均](https://github.com/ZhangLiehan9/PTB-XL_ECG-/blob/3cb6e57/results/metrics/loss_comparison.csv)，均在六位小数舍入容差内一致。按 NORM、MI、STTC、CD、HYP 顺序，E04 阈值为 0.47、0.37、0.50、0.68、0.46。该组阈值仅适用于 E04。

[损失对比](https://github.com/ZhangLiehan9/PTB-XL_ECG-/blob/3cb6e57/results/figures/E01-E04_loss_comparison.png) · [阈值对比](https://github.com/ZhangLiehan9/PTB-XL_ECG-/blob/3cb6e57/results/figures/E01-E04_threshold_comparison.png) · [E04 PR 曲线](https://github.com/ZhangLiehan9/PTB-XL_ECG-/blob/3cb6e57/results/figures/E04_val_pr_curve.png)

在项目根目录执行 python evaluation/verify_day5.py 复查。需 A、C 对应 Git 提交、本地四组验证预测和 ablation_test.py 生成的两对小样本产物。该脚本从固定提交提取并运行 C 的评价代码。A.md 与 C.md 保留为原交接清单，验收状态以本页为准。
