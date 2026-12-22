"""多标签独立阈值搜索与固定阈值对照。

规则（验证集上搜索，冻结后用于测试）：
    - 逐类在 [0.05, 0.95] 上以 0.01 为步长搜索，最大化该类 F1。
    - 同分先取最接近 0.5 的阈值；仍并列则取较小值。
    - 返回按 NORM、MI、STTC、CD、HYP 顺序排列的 (5,) 阈值数组。
    - 判定：prob >= threshold 为阳性。
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score

LABELS = ("NORM", "MI", "STTC", "CD", "HYP")
N_LABELS = len(LABELS)
DEFAULT_FIXED = 0.5


def find_thresholds(y_true, prob, low: float = 0.05, high: float = 0.95,
                    step: float = 0.01):
    """逐类搜索最大化 F1 的阈值，返回 (5,) 数组。

    同分规则：先取最接近 0.5 的阈值，仍并列取较小值。
    """
    y_true = np.asarray(y_true).astype(np.int64)
    prob = np.asarray(prob, dtype=np.float64)
    if y_true.shape != prob.shape or y_true.shape[1] != N_LABELS:
        raise ValueError(f"输入形状应为 (N, {N_LABELS})，实际为 {y_true.shape} / {prob.shape}")

    candidates = np.round(np.arange(low, high + step / 2, step), 2)
    thresholds = []
    for i, name in enumerate(LABELS):
        best_f1, best_t = -1.0, DEFAULT_FIXED
        for t in candidates:
            pred_t = (prob[:, i] >= t).astype(np.int64)
            score = f1_score(y_true[:, i], pred_t, zero_division=0)
            closer_to_half = abs(t - DEFAULT_FIXED) < abs(best_t - DEFAULT_FIXED)
            if score > best_f1 or (score == best_f1 and closer_to_half):
                best_f1, best_t = score, float(t)
        thresholds.append(best_t)
    return np.asarray(thresholds, dtype=np.float32)


def apply_thresholds(prob, thresholds) -> np.ndarray:
    """按每个标签的阈值把概率转为 0/1 预测，返回 (N, 5)。"""
    prob = np.asarray(prob, dtype=np.float64)
    thresholds = np.asarray(thresholds, dtype=np.float64)
    if thresholds.shape != (N_LABELS,):
        raise ValueError(f"thresholds 形状应为 ({N_LABELS},)，实际为 {thresholds.shape}")
    return (prob >= thresholds).astype(np.int64)


def fixed_pred(prob, threshold: float = DEFAULT_FIXED) -> np.ndarray:
    """统一固定阈值的预测，用作对照。"""
    return (np.asarray(prob) >= threshold).astype(np.int64)


def compare(y_true, prob, thresholds) -> str:
    """返回固定 0.5 与独立阈值的每类 F1 对照表文本。"""
    y_true = np.asarray(y_true).astype(np.int64)
    thresholds = np.asarray(thresholds)
    pred_fixed = fixed_pred(prob)
    pred_tuned = apply_thresholds(prob, thresholds)

    lines = [f"{'标签':<8}{'固定阈值':>10}{'最优阈值':>10}{'F1_固定':>10}{'F1_独立':>10}{'ΔF1':>9}"]
    for i, name in enumerate(LABELS):
        f1_fixed = f1_score(y_true[:, i], pred_fixed[:, i], zero_division=0)
        f1_tuned = f1_score(y_true[:, i], pred_tuned[:, i], zero_division=0)
        lines.append(
            f"{name:<8}{DEFAULT_FIXED:>10.2f}{thresholds[i]:>10.2f}"
            f"{f1_fixed:>10.4f}{f1_tuned:>10.4f}{f1_tuned - f1_fixed:>+9.4f}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    n = 200
    y_true = rng.integers(0, 2, size=(n, N_LABELS)).astype(np.int64)
    prob = np.clip(0.1 * rng.standard_normal((n, N_LABELS)) + y_true * 0.5, 0, 1)

    th = find_thresholds(y_true, prob)
    print("各标签最优阈值:", dict(zip(LABELS, th.round(2))))
    print()
    print(compare(y_true, prob, th))
