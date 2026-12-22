# C 第一天交付：指标体系与实验表（确定版）

> 用途：三人确认后，第 2 天起按此口径实现与联调。依据任务书、实施方案、`技术方案_v1.0.md`。

## 一、指标体系（已确定）

### 1.1 五项基础指标

| 指标 | 定义 | sklearn 实现 | 呈现范围 |
|---|---|---|---|
| AUROC | 正负样本排序区分能力 | `roc_auc_score(y, prob)` | 每类 / Macro / Micro |
| AUPRC | PR 曲线下面积，统一 **Average Precision** 口径 | `average_precision_score(y, prob)` | 每类 / Macro / Micro |
| Precision | TP/(TP+FP) | `precision_score(y, pred, zero_division=0)` | 每类 / Macro / Micro |
| Recall | TP/(TP+FN) | `recall_score(y, pred, zero_division=0)` | 每类 / Macro / Micro |
| F1 | Precision 与 Recall 调和平均 | `f1_score(y, pred, zero_division=0)` | 每类 / Macro / Micro |

- **Macro**：五个标签等权算术平均，重点关注低频类。
- **Micro**：把 N×5 的标签矩阵展开后统一计算，反映总体性能。
- AUPRC 必须注明用 `average_precision_score`，不要用梯形积分的 `auc`。

### 1.2 主指标与辅助指标

| 用途 | 指标 |
|---|---|
| 模型选择、早停（验证集） | **Macro-AUPRC**（严谨提升时保存权重） |
| 辅助观察 | Macro-F1、低频类 Recall、低频类 Precision |
| 最终报告（测试集） | 每类 + Macro + Micro 的全部五项指标 |

### 1.3 阈值规则

1. 固定阈值 0.5 作为对照。
2. 独立阈值：验证集逐类在 `[0.05, 0.95]` 上以 0.01 步长搜索，最大化该类 F1。
3. 同分规则：先取最接近 0.5 的阈值，仍并列取较小值。
4. 判定：概率 `>= 阈值` 为阳性。
5. 阈值在验证集选定后冻结，测试集不再调整。
6. AUROC / AUPRC 用连续概率计算，**不受分类阈值影响**；阈值只改变 Precision / Recall / F1。

### 1.4 硬性检查项

- 验证集若某类**缺正例或缺负例**，停止选模并核查划分，不强行计算指标。
- 报告需给出**五张二元混淆矩阵**（每类一张）。
- 错误案例至少 5 条，建议覆盖：正常误判异常、异常漏检、多标签只出部分、低频类漏检、共现标签同时误判、高置信度错误。

## 二、实验表（已确定）

| 编号 | 实验内容 | 训练次数 | 主责 | 优先级 | 输出 |
|---|---|---:|---|---|---|
| E01 | 1D-ResNet + BCE 基线 | 1 | B | **必做** | `E01_val.npz`、`best.pt` |
| E02 | Weighted BCE | 1 | B | **必做** | `E02_val.npz` |
| E03 | Focal Loss（α=0.5, γ=2） | 1 | B | 条件做 | `E03_val.npz` |
| E04 | Sqrt-Weighted BCE | 1 | B | 条件做 | `E04_val.npz` |
| E05 | 独立标签阈值优化 | 0 | C | **必做** | `thresholds.npy`、固定/独立阈值对比表 |
| E06–E10 | 逐标签监督消融 ×5 | 5 | C 运行 / B 支持 | 至少 1 对双向 | 消融预测、标签贡献矩阵 |
| E11 | 标签共现与贡献对照分析 | 0 | C | **必做** | 共现/Lift 热力图、贡献热力图 |
| E12 | 十二导联遮挡 | 0 | C | 条件做 | 12×5 导联贡献热力图 |
| E13 | Grad-CAM | 0 | C | 可选（建议放弃） | — |
| E14 | 1D-CNN 结构对比 | 1 | B | 可选（建议放弃） | — |

**算力降级方案**（第 3 天实测 E01 一轮耗时 T 后决定）：

| 档位 | 实验清单 | 训练次数 |
|---|---|---:|
| 保底档 | E01 + E02 + 共现最强标签对的双向消融 | 4 |
| 完整档 | E01–E04 + 5 组逐标签消融 | 9 |

降级时须在报告中写明实际完成范围，不虚构未做的实验。

## 三、三方接口约定（第 2 天联调）

| 环节 | 格式约定 |
|---|---|
| A → B/C 数据 | `data/processed/{train,val,test}.npz`：`x` float32 `[N,12,1000]`、`y` float32 `[N,5]`、`ecg_id` int64 `[N]`、`patient_id` int64 `[N]` |
| 标签顺序 | 固定为 NORM、MI、STTC、CD、HYP，多热编码 |
| B → C 预测 | `results/predictions/{E01..}_val.npz`：`ecg_id`、`y`、`prob` float32 `[N,5]`，且为 **best 轮**预测 |
| C → 全组 | `thresholds.npy [5]`、`results/metrics/*.csv`、`results/figures/*.png` |

联调验收：C 用验证预测核对编号与标签，生成五类指标和阈值文件。

## 四、第 2 天 C 的实现清单

- `metrics.py`：`compute_all(y_true, y_prob, y_pred)` 返回每类 + Macro + Micro 的五项指标。
- `threshold.py`：`find_thresholds(y_true, y_prob)` 按上述规则搜索并返回 `[5]` 阈值，含同分规则。
- 用模拟数据自测（N=128、5 类均有正有负），不依赖 A 的真实数据。
