# 第二天 · 数据与模型接口验收

本页在第四天后补记。B 使用新版 ToB联调包/npz，smoke 子目录的 128 条训练和 64 条验证记录仅用于联调。[小样本运行记录](../../README.md)与正式结果分开报告。

| 数据 | 折 | ECG 记录 | 患者 |
|---|---|---:|---:|
| 训练 | 1–8 | 17084 | 14823 |
| 验证 | 9 | 2146 | 1917 |

A 按训练集统计量标准化各导联。B 接收 float32 波形 [N,12,1000] 和多热标签 [N,5]，顺序为 NORM、MI、STTC、CD、HYP。训练入口检查输入形状、有限值和标签。两组 ECG 编号、患者编号的交集均为零。第 10 折不参与核验。

## 复核依据

- A [类别权重](https://github.com/ZhangLiehan9/PTB-XL_ECG-/blob/81f6230/metrics/class_weights.json)及[验收记录](https://github.com/ZhangLiehan9/PTB-XL_ECG-/blob/81f6230/metrics/E02_E03_acceptance.md)。
- B [训练入口](../../train.py)、[逐类结果](../day4/classes.csv)和三组训练日志。
- C [阈值规则](https://github.com/ZhangLiehan9/PTB-XL_ECG-/blob/84bd3f9/evaluation/threshold.py)及[评价结果](https://github.com/ZhangLiehan9/PTB-XL_ECG-/blob/84bd3f9/results/metrics/threshold_comparison.csv)。

在仓库根目录运行，需本地联调包、results/predictions 下 E01 至 E03 的验证预测，以及 A、C 两个提交的 Git 对象。若未抓取协作分支，先执行 git fetch origin。

~~~powershell
.\.venv\Scripts\python.exe evaluation/verify_data_alignment.py
~~~

[核验脚本](../../evaluation/verify_data_alignment.py)检查训练与验证标签、编号、两种类别权重、三方预测文件、最佳轮 AP、逐类指标及阈值。通过后重建第三天 baseline.csv 和第四天 thresholds.csv、hyp_groups.csv。结果表只含汇总值。

本次三组预测与 A、C 存档逐字节一致。A 的提交号标识分析材料版本，原联调包未记录对应的预处理提交号。本次未重新从原始波形生成数据，不能据此断言不同版本的预处理输出逐点一致。
