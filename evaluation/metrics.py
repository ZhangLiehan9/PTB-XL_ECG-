"""多标签分类评价指标计算。

标签顺序固定为 NORM、MI、STTC、CD、HYP。
指标口径：
    - AUROC / AUPRC 使用连续概率 prob 计算，不受阈值影响。
    - AUPRC 统一采用 sklearn 的 average_precision_score。
    - Precision / Recall / F1 使用阈值化后的 0/1 预测 pred 计算。
    - Macro 为五个标签的算术平均；Micro 为展开所有标签后计算。

用法：
    from metrics import evaluate

    result = evaluate(y_true, prob, pred)        # pred 为 (N,5) 的 0/1 数组
    print(result["macro"]["auprc"])
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

LABELS = ("NORM", "MI", "STTC", "CD", "HYP")
N_LABELS = len(LABELS)


def _check(y_true: np.ndarray, prob: np.ndarray, pred: np.ndarray) -> None:
    """输入形状、类型与标签有效性检查。验证集缺类时直接报错，停止选模。"""
    if y_true.shape != prob.shape or y_true.shape != pred.shape:
        raise ValueError(
            f"y_true/prob/pred 形状必须一致，实际为 "
            f"{y_true.shape} / {prob.shape} / {pred.shape}"
        )
    if y_true.ndim != 2 or y_true.shape[1] != N_LABELS:
        raise ValueError(f"输入应为 (N, {N_LABELS})，实际为 {y_true.shape}")
    if not np.all(np.isin(y_true, (0, 1))):
        raise ValueError("y_true 必须为 0/1 多热标签")
    if not np.all(np.isin(pred, (0, 1))):
        raise ValueError("pred 必须为 0/1 多热标签")
    for i, name in enumerate(LABELS):
        n_pos = int(y_true[:, i].sum())
        n_neg = int(len(y_true) - n_pos)
        if n_pos == 0 or n_neg == 0:
            raise ValueError(
                f"标签 {name} 在验证集缺少正例或负例（pos={n_pos}, neg={n_neg}），"
                "无法计算 AUROC/AUPRC，请核查划分"
            )


def _binary_metrics(y_true: np.ndarray, prob: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    return {
        "auroc": float(roc_auc_score(y_true, prob)),
        "auprc": float(average_precision_score(y_true, prob)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
    }


def evaluate(y_true, prob, pred) -> dict:
    """计算每类、Macro、Micro 指标及五张二元混淆矩阵。

    参数
    ----
    y_true : array-like, shape (N, 5)   真实多热标签
    prob   : array-like, shape (N, 5)   连续预测概率
    pred   : array-like, shape (N, 5)   阈值化后的 0/1 预测

    返回
    ----
    dict，结构：
        {
          "per_label": {label: {auroc, auprc, precision, recall, f1}, ...},
          "macro":     {auroc, auprc, precision, recall, f1},
          "micro":     {auroc, auprc, precision, recall, f1},
          "confusion": {label: [[TN, FP], [FN, TP]], ...},
        }
    """
    y_true = np.asarray(y_true).astype(np.int64)
    prob = np.asarray(prob, dtype=np.float64)
    pred = np.asarray(pred).astype(np.int64)
    _check(y_true, prob, pred)

    per_label = {}
    confusion = {}
    for i, name in enumerate(LABELS):
        per_label[name] = _binary_metrics(y_true[:, i], prob[:, i], pred[:, i])
        confusion[name] = confusion_matrix(
            y_true[:, i], pred[:, i], labels=[0, 1]
        ).tolist()

    # Macro：五个标签算术平均
    keys = ("auroc", "auprc", "precision", "recall", "f1")
    macro = {k: float(np.mean([per_label[n][k] for n in LABELS])) for k in keys}

    # Micro：展开所有标签后统一计算
    micro = _binary_metrics(y_true.ravel(), prob.ravel(), pred.ravel())

    return {
        "per_label": per_label,
        "macro": macro,
        "micro": micro,
        "confusion": confusion,
    }


def format_table(result: dict, digits: int = 4) -> str:
    """把 evaluate 的结果格式化为可直接贴进报告的文本表格。"""
    header = f"{'标签':<8}{'AUROC':>10}{'AUPRC':>10}{'Precision':>12}{'Recall':>10}{'F1':>10}"
    lines = [header]
    scopes = [(n, result["per_label"][n]) for n in LABELS]
    scopes += [("Macro", result["macro"]), ("Micro", result["micro"])]
    for name, m in scopes:
        lines.append(
            f"{name:<8}{m['auroc']:>10.{digits}f}{m['auprc']:>10.{digits}f}"
            f"{m['precision']:>12.{digits}f}{m['recall']:>10.{digits}f}{m['f1']:>10.{digits}f}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    # 模拟数据自测，不依赖 A 的真实数据
    rng = np.random.default_rng(42)
    n = 200
    y_true = rng.integers(0, 2, size=(n, N_LABELS)).astype(np.int64)
    prob = np.clip(0.1 * rng.standard_normal((n, N_LABELS)) + y_true * 0.6, 0, 1)
    pred = (prob >= 0.5).astype(np.int64)

    res = evaluate(y_true, prob, pred)
    print(format_table(res))
    print("\nNORM 混淆矩阵 [[TN, FP], [FN, TP]]:", res["confusion"]["NORM"])
