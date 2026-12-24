# 第五天 · 标签损失屏蔽与小样本验收

完整模型和屏蔽模型都用 E01 普通 BCE、种子 42、同一数据划分。保留全部样本、五列标签和五个输出。屏蔽组先选取四个保留列再求 BCE 均值，分母为批量大小乘 4。完整对照仍对五列求均值。两组均按共同四类的验证 AP 均值选轮，连续五轮未改善停止，同分保留早轮。两组训练损失涉及的列不同，不直接横比。

## 已运行的检查

在项目根目录执行以下命令复现。测试写入 results/ablation_smoke，同名小样本结果会覆盖。正式 E01 至 E04 文件不变。

~~~powershell
.\.venv\Scripts\python.exe ablation_test.py
~~~

五个标签逐一通过梯度检查。翻转被屏蔽标签不改变损失，该列对 logits 的梯度为零，其余四列按有效元素数量归一化。使用联调包 smoke 的 128 条训练和 64 条验证记录，四次独立训练各两轮，均选中第二轮。已核对保存后重载的预测、编号、标签、共同四类 AP 和最佳轮次。

| 排除出选轮指标的标签 | 关注目标 | 完整监督 | 屏蔽监督 |
|---|---|---:|---:|
| STTC | HYP | 0.57963 | 0.56207 |
| HYP | STTC | 0.53091 | 0.54862 |

表内是小样本共同四类 Macro-AP，仅供流程验收。不能用这些数值估计正式标签贡献。

## 正式实验准备

按[完整 E01 日志](../E01/history.csv)的 17 轮逐类 AP 重新排序，去掉 STTC 后最高值为 0.827006，去掉 HYP 后为 0.859870，均在第 12 轮。现有 E01 第 12 轮预测可作为这两个方向在已记录轮次中的完整监督对照。如果需要从头按四类执行早停，使用下方配对对照模式。

以下为正式训练示例，本次未执行。每次从头初始化，输出目录按模式及标签隔离。将 STTC 换成 HYP 即可切换方向。

~~~powershell
.\.venv\Scripts\python.exe train.py --experiment E01 --mask-label STTC --data "ToB联调包/npz" --output results/ablation
.\.venv\Scripts\python.exe train.py --experiment E01 --control-for STTC --data "ToB联调包/npz" --output results/ablation
~~~

输出根目录下 checkpoints/E01_mask_STTC 保存配置、日志和最佳权重，results/predictions/E01_mask_STTC_val.npz 保留 ecg_id、y、prob 三个字段。对照组名称为 E01_control_STTC。日志中 val_common_macro_ap 用于选轮。五列 AP 均保留便于核验，被屏蔽列不参与贡献计算。正式数据交接后，再由 C 计算共同目标的 AP 差值并开展联合核验。
