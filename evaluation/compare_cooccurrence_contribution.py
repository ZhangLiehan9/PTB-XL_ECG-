"""第 6 天：标签共现强度（训练集 Lift）与消融监督贡献（ΔAP）关联对照（成员 C）。

输入：
    results/ablation/ablation_contributions.json   C 独立复算的五组消融贡献
    results/ablation/reference/pairs.csv           B/A 的训练集共现与 Lift（无序对，双向对称）
输出：
    results/ablation/cooccurrence_contribution.csv  20 个有序方向的 Lift—ΔAP 对照表
    results/figures/cooccurrence_vs_contribution.png 散点图与相关系数

口径：Lift 只在训练集（17084 条）计算；ΔAP = 完整 E01 验证 AP − 屏蔽监督后 AP，
仅在非对角线（20 个跨标签方向）评价；对角线不参与，单种子结果仅作探索性分析。
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
ABL = ROOT / "results" / "ablation"
LABELS = ["NORM", "MI", "STTC", "CD", "HYP"]


def load_lift() -> dict[tuple[str, str], tuple[int, float]]:
    """把无序对共现表展开成有向映射，Lift 双向相同。"""
    out: dict[tuple[str, str], tuple[int, float]] = {}
    with open(ABL / "reference" / "pairs.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            a, b = r["A"], r["B"]
            cnt, lift = int(r["count"]), float(r["lift"])
            out[(a, b)] = (cnt, lift)
            out[(b, a)] = (cnt, lift)
    return out


def main() -> None:
    results = json.load(open(ABL / "ablation_contributions.json", encoding="utf-8"))
    lift_map = load_lift()

    rows = []
    for res in results:
        src = res["masked_label"]
        for tgt in LABELS:
            if src == tgt:
                continue
            cnt, lift = lift_map[(src, tgt)]
            d = res["per_label"][tgt]
            rows.append({
                "source": src,
                "target": tgt,
                "train_cooccurrence": cnt,
                "lift": lift,
                "full_ap": d["ap_full"],
                "masked_ap": d["ap_ablated"],
                "delta_ap": d["delta_ap"],
                "involves_norm": "是" if "NORM" in (src, tgt) else "否",
            })

    out_csv = ABL / "cooccurrence_contribution.csv"
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})

    lifts = np.array([r["lift"] for r in rows])
    deltas = np.array([r["delta_ap"] for r in rows])
    pr, pp = pearsonr(lifts, deltas)
    sr, sp = spearmanr(lifts, deltas)
    mask_non_norm = np.array([r["involves_norm"] == "否" for r in rows])
    pr2, pp2 = pearsonr(lifts[mask_non_norm], deltas[mask_non_norm])
    sr2, sp2 = spearmanr(lifts[mask_non_norm], deltas[mask_non_norm])

    print(f"[已保存] {out_csv}（{len(rows)} 个跨标签方向）")
    print(f"全部 20 方向：Pearson r={pr:+.3f} (p={pp:.3f})，Spearman rho={sr:+.3f} (p={sp:.3f})")
    print(f"仅异常类 12 方向：Pearson r={pr2:+.3f} (p={pp2:.3f})，Spearman rho={sr2:+.3f} (p={sp2:.3f})")
    print(f"正贡献 {int((deltas > 0).sum())} / 负贡献 {int((deltas < 0).sum())}")

    # 散点图
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    c_norm = np.array(["#D62728" if r["involves_norm"] == "是" else "#1F77B4" for r in rows])
    ax.axhline(0, color="gray", lw=0.9, ls="--")
    ax.scatter(lifts[~mask_non_norm], deltas[~mask_non_norm], c="#D62728", s=62,
               label="涉及 NORM（与异常类近似互斥）", edgecolor="white", linewidth=0.7, zorder=3)
    ax.scatter(lifts[mask_non_norm], deltas[mask_non_norm], c="#1F77B4", s=62,
               label="异常类之间", edgecolor="white", linewidth=0.7, zorder=3)

    annotate = {
        ("HYP", "STTC"): "HYP→STTC (+0.0164)",
        ("STTC", "HYP"): "STTC→HYP (+0.0125)",
        ("CD", "HYP"): "CD→HYP (−0.0060)",
        ("NORM", "STTC"): "NORM→STTC (+0.0127)",
    }
    offsets = {
        ("HYP", "STTC"): (-1.25, -0.0010),
        ("STTC", "HYP"): (-0.60, -0.0028),
        ("CD", "HYP"): (-0.35, 0.0018),
        ("NORM", "STTC"): (0.05, 0.0014),
    }
    for r in rows:
        key = (r["source"], r["target"])
        if key in annotate:
            dx, dy = offsets[key]
            ax.annotate(annotate[key], (r["lift"], r["delta_ap"]),
                        xytext=(r["lift"] + dx, r["delta_ap"] + dy), fontsize=8.3)

    ax.set_xlabel("训练集标签共现 Lift（对数轴）")
    ax.set_ylabel("监督贡献 ΔAP = 完整 AP − 屏蔽监督后 AP")
    ax.set_title("标签共现强度与监督贡献对照（20 个跨标签方向 · 单种子探索）")
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_xlim(-0.015, 2.85)
    ax.set_ylim(-0.011, 0.0195)
    ax.set_xticks([0, 0.01, 0.1, 1, 2.5])
    ax.set_xticklabels(["0", "0.01", "0.1", "1", "2.5"])
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.25)
    fig.text(0.99, 0.01,
             f"Pearson r / Spearman rho：全部 {pr:+.2f} / {sr:+.2f}；仅异常类 {pr2:+.2f} / {sr2:+.2f}",
             ha="right", fontsize=8.5, color="dimgray")
    fig.tight_layout(rect=[0, 0.035, 1, 1])
    png = ROOT / "results" / "figures" / "cooccurrence_vs_contribution.png"
    fig.savefig(png, dpi=160)
    plt.close(fig)
    print(f"[已保存] {png}")


if __name__ == "__main__":
    main()
