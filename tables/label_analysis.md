# 标签分析汇总（成员 A 第三天）

数据：train 17084 / val 2146 / test 2158；标签顺序 NORM, MI, STTC, CD, HYP。主统计集合 = train，val/test 只做分布对照。

## 1. 多标签特征（train）

- 阳性标签数分布 c=1..5：12957 / 3274 / 730 / 123 / 0
- 标签基数 LC = 1.2987；标签密度 LD = 0.2597；单标签 75.84%，多标签 24.16%

## 2. 长尾特征（train）

- IR = 3.5847；低频标签 = HYP（n=2119，阳性率 12.40%，IR_j=7.06）
- 权重（pos_weight / sqrt）：NORM 1.25/1.12；MI 2.90/1.70；STTC 3.08/1.76；CD 3.37/1.84；HYP 7.06/2.66

## 3. 共现与关联（train）

- 最强正关联：STTC↔HYP Lift=2.35（共现 1222）；次强：CD↔MI Lift=1.43（共现 1434）
- 条件概率不对称、Lift 对称；NORM 与异常共现 353 条（NORM&CD 332），已回查原始 scp_codes

## 4. 高频标签组合（train，Top 8）

| 组合 | 条数 | 占比 |
|---|---:|---:|
| NORM | 7243 | 42.40% |
| MI | 2043 | 11.96% |
| STTC | 1903 | 11.14% |
| CD | 1353 | 7.92% |
| MI+CD | 1035 | 6.06% |
| STTC+HYP | 650 | 3.80% |
| MI+STTC | 474 | 2.77% |
| HYP | 415 | 2.43% |

## 5. 产出文件

- 表：`label_cardinality.md`、`long_tail.md`、`cooccurrence.md`、`norm_conflict.md`、`norm_conflict_ecg_ids.csv`
- 图：`label_cardinality.png`、`single_multi_ratio.png`、`label_frequency.png`、`imbalance_ratio.png`、`frequency_vs_ap.png`、`cooccurrence_heatmap.png`、`lift_heatmap.png`、`upset_combinations.png`
- 给 B 的权重：`results/metrics/class_weights.json` / `.npz`
