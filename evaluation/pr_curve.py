"""绘制多标签 PR 曲线（第 3 天任务）。

用法：
    D:/softwareown/python/python.exe evaluation/pr_curve.py --pred E01_val.npz

输出：results/figures/<name>_pr_curve.png
    五类各自的 Precision-Recall 曲线（图例标注 AP）与一条 Macro 平均曲线。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

from metrics import LABELS

ROOT = Path(__file__).resolve().parent.parent
COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd"]


def plot_pr(y, prob, name: str = "E01", out_path: Path | None = None) -> None:
    y = np.asarray(y).astype(np.int64)
    prob = np.asarray(prob, dtype=np.float64)
    if y.shape != prob.shape or y.shape[1] != len(LABELS):
        raise ValueError(f"输入形状应为 (N, {len(LABELS)})，实际为 {y.shape} / {prob.shape}")

    recall_grid = np.linspace(0, 1, 101)
    interp_precisions = []

    fig, ax = plt.subplots(figsize=(7.2, 5.6), dpi=160)
    for i, label in enumerate(LABELS):
        precision, recall, _ = precision_recall_curve(y[:, i], prob[:, i])
        ap = average_precision_score(y[:, i], prob[:, i])
        # precision_recall_curve 返回的 recall 递减，翻转后在 [0,1] 上插值
        p_inc, r_inc = precision[::-1], recall[::-1]
        interp_precisions.append(np.interp(recall_grid, r_inc, p_inc))
        ax.plot(recall, precision, color=COLORS[i], lw=1.8,
                label=f"{label} (AP={ap:.3f})")

    macro_precision = np.mean(interp_precisions, axis=0)
    macro_ap = float(np.mean([average_precision_score(y[:, i], prob[:, i])
                              for i in range(len(LABELS))]))
    ax.plot(recall_grid, macro_precision, color="black", lw=2.2, ls="--",
            label=f"Macro average (AP={macro_ap:.3f})")

    ax.set_xlabel("Recall", fontsize=11)
    ax.set_ylabel("Precision", fontsize=11)
    ax.set_title(f"PR Curves — {name} (Validation)", fontsize=13)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=9, framealpha=0.9)
    fig.tight_layout()

    if out_path is None:
        out_path = ROOT / "results" / "figures" / f"{name}_pr_curve.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[PR 曲线已保存] {out_path}  (Macro-AP={macro_ap:.4f})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="预测 npz 路径")
    ap.add_argument("--name", default=None, help="图名/实验编号，默认取文件名")
    ap.add_argument("--out", default=None, help="输出 png 路径")
    args = ap.parse_args()

    with np.load(Path(args.pred)) as d:
        name = args.name or Path(args.pred).stem
        out = Path(args.out) if args.out else None
        plot_pr(d["y"], d["prob"], name=name, out_path=out)


if __name__ == "__main__":
    main()
