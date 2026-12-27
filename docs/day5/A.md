# A · 长尾与共现分析

请将 results/predictions/E04_val.npz 与前三组按 ecg_id 和 y 对齐，按第 9 折原顺序读取 prob。标签为 NORM、MI、STTC、CD、HYP。仅组内使用。

1. 用 weights.csv 核对训练集权重。比较 E04 与 E02 的误报、E04 与 E01 的漏检及 AP。
2. 在固定阈值 0.5 下复核 hyp_groups.csv。伴 STTC 组优先归类，其次仅 HYP，剩余为不含 STTC 的其他多标签记录。
3. 请回传单标签与多标签子集的逐类阳性数、AP 和共现分组召回率。不同子集阳性率不同，避免跨子集直接比较 Macro-AP。
