# 第 7 天 B 组 · 关键实验复跑与方案冻结

本地分支快照 main c135425、mrj 1835d69、wlf f5e05c8、zlh 720cfd3。种子 43 六组训练及 report 复核已完成。见[正式报告与交接](report.md)。

## B 组冻结确认

B 组已核对并同意 [A 起草的第七天冻结清单](https://github.com/ZhangLiehan9/PTB-XL_ECG-/blob/1835d693c3c8bbf0a52a7dd181d4f04f043ec55f/tables/freeze_checklist.md) 中的主模型、训练参数、逐类阈值、消融口径和测试集解冻条件。

种子 43 的 STTC → HYP、HYP → STTC、CD → HYP 三个方向均已完成配对复跑，结果已随 zlh 分支提交 17bae7c 推送。见[逐组结果](detail.csv)和[实验报告](report.md)。

B 组同意在 A、B、C 三方确认后，按冻结方案开展第八天一次性正式测试。仅加载冻结阈值，不根据测试结果调参。本记录仅代表 B 组。

## 冻结依据

[四组验证结果](../day5/summary.csv)中 E01 的 Macro-AP 最高，为 0.822485。固定 [基线配置](../../configs/baseline.yaml) 和 checkpoints/E01/best.pt 第 12 轮。ResNet1D，100 Hz，普通 BCE，AdamW，批量 64，学习率 0.001，权重衰减 0.0001，dropout 0.3。训练用第 1 至 8 折，验证用第 9 折，第 10 折留给第 8 天。复跑只检验贡献方向，不替换主模型。

A、B、C 的阈值已核对一致。NORM、MI、STTC、CD、HYP 按顺序使用 0.52、0.25、0.39、0.51、0.19，概率大于等于阈值判阳性。沿用验证集逐类最大 F1 策略，另报固定 0.5。[冻结清单](freeze.json)记录权重、数据、标准化参数、预测和代码的 SHA-256。校验要求文件逐字节一致，换机时注意换行符。

## 复跑方案

按[第六天结果](../day6/detail.csv)选择三个方向。表中为种子 42 完整监督 AP 减屏蔽监督 AP。

|屏蔽监督|评价目标|ΔAP|
|---|---|---:|
|STTC|HYP|+0.012475|
|HYP|STTC|+0.016386|
|CD|HYP|−0.006011|

B 追加种子 43。每个方向从头训练完整和屏蔽两组，初始化和洗牌种子相同。保留所有样本，仅屏蔽组移除对应损失项。两组均用共同四类验证 Macro-AP 严格提升选轮，连续 5 轮无提升停止，最多 30 轮。汇总两种子的差值、均值、样本标准差和是否同号。两次结果仅供探索。

## PowerShell 训练步骤

在项目根目录逐条执行。pip check 提示系统共享环境存在依赖冲突，本次 check、smoke、train 和 report 均已通过。训练脚本如报错请先停止。使用已有 Python 3.13 虚拟环境和本地联调包。check 还需保留 A 的 acca96c 和 C 的 3cb6e57 提交和第六天本地预测、配置与日志。

~~~powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pip check
& $py evaluation/day7.py check
& $py -u evaluation/day7.py smoke
& $py -u evaluation/day7.py train
& $py evaluation/day7.py report
~~~

smoke 使用联调包小样本，每组一轮，写入 results/day7/smoke。train 依次运行六组，写入 results/day7/seed43。每完成一对查看 progress.csv。中断后重跑 train，已保存预测的组会校验并跳过，其余组从头训练。若已有预测校验失败，先检查对应配置和日志。避免同时启动多个进程。report 仅复核和汇总，全部通过后生成 docs/day7/summary.csv。

## 交接

- A 的 train、val、stats、HYP 分组和阈值已具备。共现与贡献分析已提交，待验收种子 43 配对结果。
- C 的阈值及消融评价代码已具备。五组独立复核与贡献热力图已提交，待补导联遮挡结果。C 可使用本地冻结权重与标准化验证集进行遮挡。
- [A 下载配对复核包](../../results/day7/day7.zip) · [C 下载 E01 模型包](../../results/day7/E01_for_C.zip) · [直接下载主权重](../../checkpoints/E01/best.pt)。解压至独立目录并保留相对路径。

## 种子 43 复跑原始日志

[六组选轮记录](seed43/selection.csv)列出最佳轮、停止轮、共同四类 Macro-AP 和目标类别 AP。[各组目录](seed43/)按 run 命名，每组包含 config.yaml 和 history.csv。按最佳轮读取目标类别的 AP 列，用 control 减 mask 即可复核[三组差值](detail.csv)。

## 逐组下载

- [种子 42 主模型](../../checkpoints/E01/)及[验证预测](../../results/predictions/E01_val.npz)
- [种子 42 五组消融权重与日志](../../results/day6/checkpoints/)及[验证预测](../../results/day6/results/predictions/)
- [种子 43 六组权重与日志](../../results/day7/seed43/checkpoints/)及[验证预测](../../results/day7/seed43/results/predictions/)

每组 best.pt 可单独下载。day7.zip 仅含主模型权重和三个方向复核所需的预测与日志。各预测文件包含 ecg_id、y、prob，标签顺序为 NORM、MI、STTC、CD、HYP。原始波形和测试数据不在交接包中。
