"""第 7 天补交 · 双种子标签贡献热力图（C 组）。

以第 6 天 5×5 完整贡献矩阵（种子 42）为主色，在第 7 天 B 的两个种子复跑的三个方向上，
同时标注种子 42 / 43 数值与同号稳健性；其余 17 个方向标注「单种子」。
不把不同种子的幅度混用在同一统计量中，只比较方向。

用法：
    python evaluation/plot_dual_seed_contribution.py \
        --matrix results/ablation/contribution_matrix.csv \
        --detail results/ablation/reference/day7_detail.csv \
        --summary results/ablation/reference/day7_summary.csv

输出：
    results/ablation/dual_seed_contributions.csv
    results/ablation/contribution_heatmap_dual_seed.png
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

from metrics import LABELS

ROOT = Path(__file__).resolve().parent.parent
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", default=str(ROOT / "results" / "ablation" / "contribution_matrix.csv"))
    ap.add_argument("--detail", default=str(ROOT / "results" / "ablation" / "reference" / "day7_detail.csv"))
    ap.add_argument("--summary", default=str(ROOT / "results" / "ablation" / "reference" / "day7_summary.csv"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "ablation"))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)

    with open(args.matrix, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    mat = np.full((5, 5), np.nan, dtype=np.float64)
    for row in rows[1:]:
        src = row[0].split("\\")[-1].strip()
        for k, lab in enumerate(LABELS):
            if row[k + 1].strip():
                mat[LABELS.index(src), k] = float(row[k + 1])

    with open(args.detail, newline="", encoding="utf-8-sig") as f:
        detail = list(csv.DictReader(f))
    with open(args.summary, newline="", encoding="utf-8-sig") as f:
        summary = {(r["source"], r["target"]): r for r in csv.DictReader(f)}
    pair_map = {}
    for r in detail:
        pair_map.setdefault((r["source"], r["target"]), {})[int(r["seed"])] = float(r["delta_ap"])

    out_rows = []
    for i, src in enumerate(LABELS):
        for k, tgt in enumerate(LABELS):
            if i == k:
                continue
            d42 = float(mat[i, k])
            d43 = pair_map.get((src, tgt), {}).get(43)
            s = summary.get((src, tgt))
            out_rows.append({
                "屏蔽监督": src, "评价类别": tgt, "ΔAP_种子42": round(d42, 6),
                "ΔAP_种子43": "" if d43 is None else round(d43, 6),
                "种子数": 1 if d43 is None else 2,
                "双种子均值": "" if s is None else round(float(s["mean"]), 6),
                "同号": "" if s is None else s["same_sign"],
                "标注": "单种子" if s is None else ("双种子同号" if s["same_sign"] == "True" else "双种子反号"),
            })
    with open(out_dir / "dual_seed_contributions.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    # 主色为种子 42 矩阵，保证与第 6 天热力图可比
    fig, ax = plt.subplots(figsize=(9.6, 7.2))
    fig.subplots_adjust(left=0.14, right=0.95, top=0.86, bottom=0.13)
    vmax = float(np.nanmax(np.abs(mat)))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(5), LABELS, fontsize=10.5)
    ax.set_yticks(range(5), LABELS, fontsize=10.5)
    for i, src in enumerate(LABELS):
        for k, tgt in enumerate(LABELS):
            if i == k:
                ax.text(k, i, "—", ha="center", va="center", fontsize=12, color="#777777")
                continue
            key = (src, tgt)
            s = summary.get(key)
            d42 = mat[i, k]
            if s is None:
                txt = f"{d42:+.3f}\n单种子"
                color = "#212121" if abs(d42) < vmax * 0.55 else "white"
                edge = None
            else:
                d43 = pair_map[key][43]
                same = s["same_sign"] == "True"
                txt = f"42:{d42:+.3f}\n43:{d43:+.3f}\n{'同号' if same else '反号'}"
                edge = "#2e7d32" if same else "#8e24aa"
                ax.add_patch(plt.Rectangle((k - 0.47, i - 0.47), 0.94, 0.94, fill=False,
                                           edgecolor=edge, linewidth=2.6))
            effect = [pe.withStroke(linewidth=1.5, foreground="#111111")] if s is not None else None
            ax.text(k, i, txt, ha="center", va="center", fontsize=8.3,
                    fontweight="bold" if s is not None else "normal",
                    color="white" if s is not None else color, path_effects=effect)
    ax.set_title("标签贡献矩阵（种子 42 主色，三方向双种子标注）\n"
                 "绿框=双种子同号稳健，紫框=双种子反号未复现；对角线留空",
                 fontsize=11.5, fontweight="bold", pad=12)
    ax.set_xlabel("评价类别", fontsize=10)
    ax.set_ylabel("屏蔽监督", fontsize=10)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("ΔAP（种子 42）", fontsize=9.5)
    fig.savefig(out_dir / "contribution_heatmap_dual_seed.png", dpi=160)
    plt.close(fig)

    print("=== 双种子三方向 ===")
    for r in out_rows:
        if r["种子数"] == 2:
            print(f"  {r['屏蔽监督']}→{r['评价类别']}: "
                  f"42={r['ΔAP_种子42']:+.6f}, 43={r['ΔAP_种子43']:+.6f}, "
                  f"均值={r['双种子均值']:+.6f}, {r['标注']}")
    print(f"\n[结果已保存] {out_dir}")


if __name__ == "__main__":
    main()
