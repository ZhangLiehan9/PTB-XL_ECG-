"""绘制 E01/E02/E03/E04 固定 0.5 与独立阈值的 F1 对比图。

输入：results/metrics/threshold_comparison.csv
输出：results/figures/E01-E04_threshold_comparison.png
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["NORM", "MI", "STTC", "CD", "HYP"]
EXPS = [
    ("E01", "BCE"),
    ("E02", "Weighted BCE"),
    ("E03", "Focal Loss"),
    ("E04", "Sqrt-Weighted BCE"),
]

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

rows = {}
with open(ROOT / "results" / "metrics" / "threshold_comparison.csv", encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        rows[(r["实验"], r["类别"])] = r

fig, axes = plt.subplots(1, 4, figsize=(19, 4.6), sharey=True)
x = np.arange(len(LABELS))
w = 0.36

for ax, (exp, loss) in zip(axes, EXPS):
    f1_fixed = [float(rows[(exp, l)]["F1_固定"]) for l in LABELS]
    f1_tuned = [float(rows[(exp, l)]["F1_独立"]) for l in LABELS]
    thrs = [float(rows[(exp, l)]["独立阈值"]) for l in LABELS]
    b1 = ax.bar(x - w / 2, f1_fixed, w, label="固定 0.5", color="#94a3b8")
    b2 = ax.bar(x + w / 2, f1_tuned, w, label="独立阈值", color="#2563eb")
    for i, (b, t) in enumerate(zip(b2, thrs)):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015,
                f"{t:.2f}", ha="center", va="bottom", fontsize=8, color="#1d4ed8")
    ax.set_title(f"{exp} · {loss}", fontsize=11)
    ax.set_xticks(x, LABELS)
    ax.set_ylim(0, 1.02)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)

axes[0].set_ylabel("F1 分数")
axes[0].legend(loc="upper right", fontsize=9)
fig.suptitle("固定 0.5 与验证集独立阈值的 F1 对比（柱顶数字为各标签最优阈值）", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.93])

out = ROOT / "results" / "figures" / "E01-E04_threshold_comparison.png"
fig.savefig(out, dpi=160)
print(f"[已保存] {out}")
