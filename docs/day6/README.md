# 第 6 天 B 组标签消融

本地分支快照为 main c135425、mrj acca96c、wlf 3cb6e57、zlh 3b6f2e6。正式五组已完成，使用 results/day6。见[实验报告与交接](report.md)。旧 results/ablation 为早期试跑。

## 在仓库根目录用 PowerShell 执行

使用已有 .venv 和 ToB联调包/npz。检查依赖、训练集共现、A 的 268 条 HYP 验证分组及 E01 对照。每步成功再执行下一步。

~~~powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pip check
& $py evaluation/day6.py --check
& $py -u evaluation/day6.py --train
& $py evaluation/day6.py
& $py evaluation/verify_day6.py
~~~

若迁移到新机器，先用 Python 3.13 创建虚拟环境并安装 requirements.txt，取回联调包的 train.npz、val.npz、checkpoints/E01 的 config.yaml 和 history.csv、results/predictions/E01_val.npz，保留 A 提交 acca96c 的 Git 历史。仅有 Git 源码无法重建本地输入。

训练依次屏蔽 STTC、HYP、MI、CD、NORM。每组从头初始化，种子 42，E01 普通 BCE，仅四列计入损失，批量 64，最多 30 轮，按共同四类验证 Macro-AP 选轮，连续 5 轮无改善停止。只用训练和验证集。中断后重新执行 --train，已生成预测的组会复核并跳过，未完成组从第一轮重训并覆盖该组中间文件。不要同时启动两份。

## 已核对的完整监督对照

按 E01 历史逐轮模拟共同四类早停，五组均选第 12 轮，第 17 轮停止，可复用同一验证预测。

|排除标签|共同四类 Macro-AP|
|---|---:|
|NORM|0.794523|
|MI|0.819148|
|STTC|0.827006|
|CD|0.811877|
|HYP|0.859870|

训练集 17084 条中 STTC 与 HYP 共现 1222 条，Lift 为 2.354。共现不能证明监督收益。详见 pairs.csv 和 combinations.csv。

## 交付给 C

每组复核后查看 progress.csv。全部完成后将 results/day6/day6.zip 发给 C，包含配置、日志、验证预测与汇总图表。请 C 用 wlf 的 evaluation/ablation.py 独立复算。matrix.csv 行为屏蔽的监督，列为评价目标，数值为完整 AP 减屏蔽 AP，对角线不评价。ranking.csv 按行均值排序。hyp.csv 仅统计屏蔽 STTC 前后 HYP 阳性在固定阈值 0.5 下的召回。单种子结果需第七天复跑确认。

