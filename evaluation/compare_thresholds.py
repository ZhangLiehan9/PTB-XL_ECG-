"""固定 0.5 与验证集独立阈值的跨实验对比（E01/E02/E03/E04）。

输入：results/predictions/<EXP>_val.npz、results/thresholds/<EXP>_val_thresholds.npy
可选核对：C_day4/classes.csv、C_day5/docs/day5/classes.csv（B 的统计）
输出：
    results/metrics/threshold_comparison.csv   逐实验逐标签的固定/独立阈值对比
    results/metrics/loss_comparison.csv        四种损失函数的长尾对比汇总
"""

import csv
from pathlib import Path

import numpy as np

from metrics import evaluate
from threshold import apply_thresholds, fixed_pred

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["NORM", "MI", "STTC", "CD", "HYP"]
EXPS = [
    ("E01", "BCE"),
    ("E02", "Weighted BCE"),
    ("E03", "Focal Loss"),
    ("E04", "Sqrt-Weighted BCE"),
]


def main():
    rows = []
    summary = []
    for exp, loss in EXPS:
        with np.load(ROOT / "results" / "predictions" / f"{exp}_val.npz") as d:
            y, prob = d["y"], d["prob"]
        thr = np.load(ROOT / "results" / "thresholds" / f"{exp}_val_thresholds.npy")

        fixed = evaluate(y, prob, fixed_pred(prob))
        tuned = evaluate(y, prob, apply_thresholds(prob, thr))
        for i, lab in enumerate(LABELS):
            f1_f = fixed["per_label"][lab]["f1"]
            f1_t = tuned["per_label"][lab]["f1"]
            rows.append({
                "实验": exp, "损失函数": loss, "类别": lab,
                "阳性数": int(y[:, i].sum()),
                "固定阈值": 0.5, "独立阈值": round(float(thr[i]), 2),
                "AP": tuned["per_label"][lab]["auprc"],
                "AUROC": tuned["per_label"][lab]["auroc"],
                "Precision_固定": fixed["per_label"][lab]["precision"],
                "Recall_固定": fixed["per_label"][lab]["recall"],
                "F1_固定": f1_f,
                "Precision_独立": tuned["per_label"][lab]["precision"],
                "Recall_独立": tuned["per_label"][lab]["recall"],
                "F1_独立": f1_t,
                "Delta_F1": f1_t - f1_f,
            })
        summary.append({
            "实验": exp, "损失函数": loss,
            "Macro_AP": tuned["macro"]["auprc"],
            "Macro_AUROC": tuned["macro"]["auroc"],
            "Macro_F1_固定": fixed["macro"]["f1"],
            "Macro_F1_独立": tuned["macro"]["f1"],
            "Delta_Macro_F1": tuned["macro"]["f1"] - fixed["macro"]["f1"],
            "HYP_AP": tuned["per_label"]["HYP"]["auprc"],
            "HYP_F1_固定": fixed["per_label"]["HYP"]["f1"],
            "HYP_F1_独立": tuned["per_label"]["HYP"]["f1"],
        })

    out_dir = ROOT / "results" / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, data in [("threshold_comparison.csv", rows), ("loss_comparison.csv", summary)]:
        with open(out_dir / fname, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            w.writeheader()
            for r in data:
                w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
        print(f"[已保存] {out_dir / fname}")

    print("\n[长尾对比初版]")
    for s in summary:
        print(f"  {s['实验']} {s['损失函数']:13s} Macro-AP={s['Macro_AP']:.4f} "
              f"Macro-AUROC={s['Macro_AUROC']:.4f} "
              f"Macro-F1 固定={s['Macro_F1_固定']:.4f} 独立={s['Macro_F1_独立']:.4f} "
              f"(Δ={s['Delta_Macro_F1']:+.4f})  HYP-AP={s['HYP_AP']:.4f}")


if __name__ == "__main__":
    main()
