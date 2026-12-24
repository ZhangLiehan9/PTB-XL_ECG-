"""绘制四种损失函数的宏观 PR 曲线与 Macro 指标对比图。

输入：results/predictions/E01..E04_val.npz、results/metrics/loss_comparison.csv
输出：results/figures/E01-E04_loss_comparison.png
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

ROOT = Path(__file__).resolve().parents[1]
EXPS = [
    ("E01", "BCE", "#2563eb"),
    ("E02", "Weighted BCE", "#f59e0b"),
    ("E03", "Focal Loss", "#10b981"),
    ("E04", "Sqrt-Weighted BCE", "#ef4444"),
]

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

summary = {}
with open(ROOT / "results" / "metrics" / "loss_comparison.csv", encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        summary[r["实验"]] = r

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))

# 左：Macro 平均 PR 曲线（逐类 AP 的宏观平均曲线，以 5 类平均 precision 对共同 recall 网格插值）
recall_grid = np.linspace(0, 1, 101)
for exp, loss, color in EXPS:
    with np.load(ROOT / "results" / "predictions" / f"{exp}_val.npz") as d:
        y, prob = d["y"], d["prob"]
    precisions = []
    for i in range(y.shape[1]):
        p, r, _ = precision_recall_curve(y[:, i], prob[:, i])
        # precision 随 recall 单调不增，取每个 recall 网格的最大可达 precision
        order = np.argsort(r)
        p, r = p[order], r[order]
        precisions.append(np.interp(recall_grid, r, p, left=p[0], right=0.0))
    macro_p = np.mean(precisions, axis=0)
    ap = float(summary[exp]["Macro_AP"])
    ax1.plot(recall_grid, macro_p, color=color, lw=2, label=f"{exp} {loss} (Macro-AP={ap:.4f})")

ax1.set_xlabel("Recall（Macro 平均）")
ax1.set_ylabel("Precision（Macro 平均）")
ax1.set_title("四组损失函数 Macro PR 曲线（验证集）")
ax1.set_xlim(0, 1)
ax1.set_ylim(0, 1.02)
ax1.grid(alpha=0.25, linestyle="--")
ax1.legend(loc="lower left", fontsize=8)

# 右：Macro-AP / Macro-F1（固定 0.5） / Macro-F1（独立阈值）
x = np.arange(len(EXPS))
w = 0.26
ap = [float(summary[e]["Macro_AP"]) for e, _, _ in EXPS]
f1_fixed = [float(summary[e]["Macro_F1_固定"]) for e, _, _ in EXPS]
f1_tuned = [float(summary[e]["Macro_F1_独立"]) for e, _, _ in EXPS]
b1 = ax2.bar(x - w, ap, w, label="Macro-AP", color="#2563eb")
b2 = ax2.bar(x, f1_fixed, w, label="Macro-F1（固定 0.5）", color="#94a3b8")
b3 = ax2.bar(x + w, f1_tuned, w, label="Macro-F1（独立阈值）", color="#10b981")
for bars in (b1, b2, b3):
    for b in bars:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.008,
                 f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=7)
ax2.set_xticks(x, [f"{e}\n{loss}" for e, loss, _ in EXPS], fontsize=8)
ax2.set_ylim(0, 1.05)
ax2.set_title("四组损失函数 Macro 指标对比")
ax2.grid(axis="y", alpha=0.25, linestyle="--")
ax2.set_axisbelow(True)
ax2.legend(loc="lower right", fontsize=8)

fig.tight_layout()
out = ROOT / "results" / "figures" / "E01-E04_loss_comparison.png"
fig.savefig(out, dpi=160)
print(f"[已保存] {out}")
