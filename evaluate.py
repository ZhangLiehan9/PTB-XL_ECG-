"""
PTB-XL 验证集评估：指标计算、PR 曲线、逐类阈值搜索。

对应 技术方案_v1.0 第 3 节、实施方案第 8/11 节：
  - AUROC 用 roc_auc_score；AUPRC 统一用 sklearn 的 average_precision_score(AP 口径)。
  - Macro = 五类算术平均；Micro = 全部标签展开后计算。
  - 阈值在验证集逐类搜索 [0.05, 0.95]，步长 0.01，最大化该类 F1；
    同分取最接近 0.5 的值，再并列取较小值；概率 >= 阈值判阳性。
  - 另报统一 0.5 的对照，方便说明阈值优化的收益。

用法（本机 Python 3.12 已装 numpy/sklearn/matplotlib）：
  python evaluation/evaluate.py --tag E01 --pred results/predictions/E01_val.npz

输出：
  results/metrics/<tag>_val_metrics.json   完整数值
  results/metrics/<tag>_val_metrics.md     可直接贴进报告的表格
  results/thresholds/<tag>_thresholds.npz  ecg_id 顺序固定为 NORM MI STTC CD HYP
  results/thresholds/<tag>_thresholds.json 阈值明细（含 F1 变化）
  results/figures/<tag>_val_pr_curves.png  五类 PR 曲线（标注 AP）
  results/figures/<tag>_val_pr_micro.png   五类 + Micro 汇总 PR 曲线
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

LABELS = ["NORM", "MI", "STTC", "CD", "HYP"]
ROOT = Path(__file__).resolve().parent.parent
VAL_DEFAULT = ROOT / "data" / "processed" / "val.npz"
PRED_DEFAULT = ROOT / "results" / "predictions" / "E01_val.npz"
OUT = ROOT / "results"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def log(msg):
    print(msg, flush=True)


def load_pred(path):
    z = np.load(path)
    missing = {"ecg_id", "y", "prob"} - set(z.files)
    if missing:
        raise ValueError(f"预测文件缺少字段: {sorted(missing)}")
    y = z["y"].astype(np.float32)
    prob = z["prob"].astype(np.float32)
    if y.ndim != 2 or y.shape[1] != 5 or prob.shape != y.shape:
        raise ValueError(f"y/prob 形状异常: y={y.shape}, prob={prob.shape}，应为 (N,5)")
    if not np.isfinite(prob).all():
        raise ValueError("prob 含 NaN/Inf")
    if prob.min() < 0.0 or prob.max() > 1.0:
        raise ValueError(f"prob 超出 [0,1]: ({prob.min():.6g}, {prob.max():.6g})")
    return z["ecg_id"], y, prob


def check_alignment(ecg_id, y, val_path):
    """核对预测与 A 交付的验证集逐行对齐，防止错行导致指标失真。"""
    v = np.load(val_path)
    ok_id = np.array_equal(ecg_id, v["ecg_id"])
    ok_y = np.array_equal(y, v["y"])
    log(f"  对齐检查: ecg_id 同序={ok_id}, y 一致={ok_y}, N={len(ecg_id)}")
    if not (ok_id and ok_y):
        raise ValueError("预测与验证集未对齐，请先核查 ecg_id / 标签顺序")
    return v


def search_thresholds(y_true, y_prob, lo=0.05, hi=0.95, step=0.01):
    """逐类最大化 F1；同分取最接近 0.5，再并列取较小值。"""
    cand = np.round(np.arange(lo, hi + step / 2, step), 2)
    out = []
    for j in range(y_true.shape[1]):
        best_t, best_f1 = 0.5, -1.0
        for t in cand:
            pred = (y_prob[:, j] >= t).astype(np.int32)
            f1 = f1_score(y_true[:, j], pred, zero_division=0)
            better = f1 > best_f1 + 1e-12
            tie = abs(f1 - best_f1) <= 1e-12
            closer = abs(t - 0.5) < abs(best_t - 0.5) - 1e-12
            equally_close = abs(abs(t - 0.5) - abs(best_t - 0.5)) <= 1e-12
            if better or (tie and (closer or (equally_close and t < best_t))):
                best_t, best_f1 = float(t), float(f1)
        out.append((best_t, best_f1))
    return out


def summarize(y_true, y_prob, pred_fixed, pred_tuned, thresholds):
    rows = []
    for j, name in enumerate(LABELS):
        yt, yp = y_true[:, j], y_prob[:, j]
        rows.append({
            "label": name,
            "positive": int(yt.sum()),
            "prevalence": float(yt.mean()),
            "auroc": float(roc_auc_score(yt, yp)),
            "ap": float(average_precision_score(yt, yp)),
            "threshold": thresholds[j][0],
            "precision@0.5": float(precision_score(yt, pred_fixed[:, j], zero_division=0)),
            "recall@0.5": float(recall_score(yt, pred_fixed[:, j], zero_division=0)),
            "f1@0.5": float(f1_score(yt, pred_fixed[:, j], zero_division=0)),
            "precision@tuned": float(precision_score(yt, pred_tuned[:, j], zero_division=0)),
            "recall@tuned": float(recall_score(yt, pred_tuned[:, j], zero_division=0)),
            "f1@tuned": float(f1_score(yt, pred_tuned[:, j], zero_division=0)),
        })
    macro = {k: float(np.mean([r[k] for r in rows]))
             for k in ("auroc", "ap", "precision@0.5", "recall@0.5", "f1@0.5",
                       "precision@tuned", "recall@tuned", "f1@tuned")}
    micro = {
        "auroc": float(roc_auc_score(y_true.ravel(), y_prob.ravel())),
        "ap": float(average_precision_score(y_true.ravel(), y_prob.ravel())),
        "precision@0.5": float(precision_score(y_true.ravel(), pred_fixed.ravel(), zero_division=0)),
        "recall@0.5": float(recall_score(y_true.ravel(), pred_fixed.ravel(), zero_division=0)),
        "f1@0.5": float(f1_score(y_true.ravel(), pred_fixed.ravel(), zero_division=0)),
        "precision@tuned": float(precision_score(y_true.ravel(), pred_tuned.ravel(), zero_division=0)),
        "recall@tuned": float(recall_score(y_true.ravel(), pred_tuned.ravel(), zero_division=0)),
        "f1@tuned": float(f1_score(y_true.ravel(), pred_tuned.ravel(), zero_division=0)),
    }
    return rows, macro, micro


def plot_pr(y_true, y_prob, rows, tag, fig_dir):
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for j, ax in enumerate(axes.ravel()[:5]):
        p, r, _ = precision_recall_curve(y_true[:, j], y_prob[:, j])
        base = rows[j]["prevalence"]
        ax.plot(r, p, color="#d62728", lw=2, label=f"AP={rows[j]['ap']:.4f}")
        ax.axhline(base, ls="--", lw=1, color="gray", label=f"基线={base:.3f}")
        ax.set_title(f"{LABELS[j]}  (n+={rows[j]['positive']})")
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.legend(loc="lower left", fontsize=8)
        ax.grid(alpha=0.25)
    axes.ravel()[5].axis("off")
    fig.suptitle(f"{tag} 验证集 PR 曲线（逐类，AP = Average Precision）", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p1 = fig_dir / f"{tag}_val_pr_curves.png"
    fig.savefig(p1, dpi=160); plt.close(fig)
    log(f"  已保存 {p1}")

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd"]
    for j, name in enumerate(LABELS):
        p, r, _ = precision_recall_curve(y_true[:, j], y_prob[:, j])
        ax.plot(r, p, lw=1.6, color=colors[j], alpha=0.8, label=f"{name} AP={rows[j]['ap']:.3f}")
    p, r, _ = precision_recall_curve(y_true.ravel(), y_prob.ravel())
    ap_micro = average_precision_score(y_true.ravel(), y_prob.ravel())
    ax.plot(r, p, lw=2.6, color="black", ls="--", label=f"Micro AP={ap_micro:.3f}")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title(f"{tag} 验证集 PR 曲线汇总")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    p2 = fig_dir / f"{tag}_val_pr_micro.png"
    fig.savefig(p2, dpi=160); plt.close(fig)
    log(f"  已保存 {p2}")


def write_reports(rows, macro, micro, thresholds, tag, pred_path, n_samples):
    mdir = OUT / "metrics"; tdir = OUT / "thresholds"
    mdir.mkdir(parents=True, exist_ok=True); tdir.mkdir(parents=True, exist_ok=True)
    try:
        pred_rel = str(pred_path.relative_to(ROOT))
    except ValueError:
        pred_rel = str(pred_path)  # 预测文件位于工作区之外时退回绝对路径
    payload = {
        "experiment": tag, "prediction_file": pred_rel,
        "label_order": LABELS, "n_samples": int(n_samples),
        "per_label": rows, "macro": macro, "micro": micro,
        "threshold_rule": "argmax F1 over 0.05..0.95 step 0.01; tie -> closest to 0.5 -> smaller",
    }
    with open(mdir / f"{tag}_val_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    thr = np.array([t for t, _ in thresholds], dtype=np.float32)
    np.savez(tdir / f"{tag}_thresholds.npz", thresholds=thr,
             labels=np.array(LABELS), f1_at_threshold=np.array([f for _, f in thresholds]))
    with open(tdir / f"{tag}_thresholds.json", "w", encoding="utf-8") as f:
        json.dump({LABELS[j]: {"threshold": thresholds[j][0], "f1": thresholds[j][1]}
                   for j in range(5)}, f, ensure_ascii=False, indent=2)

    header = ("| 标签 | 阳性数 | AUROC | AP | P@0.5 | R@0.5 | F1@0.5 | 最优阈值 | P@阈值 | R@阈值 | F1@阈值 | ΔF1 |\n"
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    lines = [f"# {tag} 验证集指标（Macro-AP = {macro['ap']:.4f}）", "", header]
    for r in rows:
        lines.append(
            f"| {r['label']} | {r['positive']} | {r['auroc']:.4f} | {r['ap']:.4f} | "
            f"{r['precision@0.5']:.4f} | {r['recall@0.5']:.4f} | {r['f1@0.5']:.4f} | "
            f"{r['threshold']:.2f} | {r['precision@tuned']:.4f} | {r['recall@tuned']:.4f} | "
            f"{r['f1@tuned']:.4f} | {r['f1@tuned'] - r['f1@0.5']:+.4f} |")
    lines.append(f"| **Macro** | — | {macro['auroc']:.4f} | {macro['ap']:.4f} | "
                 f"{macro['precision@0.5']:.4f} | {macro['recall@0.5']:.4f} | {macro['f1@0.5']:.4f} | — | "
                 f"{macro['precision@tuned']:.4f} | {macro['recall@tuned']:.4f} | {macro['f1@tuned']:.4f} | "
                 f"{macro['f1@tuned'] - macro['f1@0.5']:+.4f} |")
    lines.append(f"| **Micro** | — | {micro['auroc']:.4f} | {micro['ap']:.4f} | "
                 f"{micro['precision@0.5']:.4f} | {micro['recall@0.5']:.4f} | {micro['f1@0.5']:.4f} | — | "
                 f"{micro['precision@tuned']:.4f} | {micro['recall@tuned']:.4f} | {micro['f1@tuned']:.4f} | "
                 f"{micro['f1@tuned'] - micro['f1@0.5']:+.4f} |")
    lines += ["", "口径：AP 采用 sklearn.average_precision_score；Macro 为五类算术平均；"
                   "Micro 为全部标签展开后计算；阈值仅在验证集搜索，测试集冻结后使用。", ""]
    with open(mdir / f"{tag}_val_metrics.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    log(f"  指标已写入 {mdir / (tag + '_val_metrics.md')}")
    log(f"  阈值已写入 {tdir / (tag + '_thresholds.npz')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="E01")
    ap.add_argument("--pred", default=str(PRED_DEFAULT))
    ap.add_argument("--val", default=str(VAL_DEFAULT))
    args = ap.parse_args()

    pred_path = Path(args.pred).resolve()
    log(f"=== 读取预测 {pred_path.name} ===")
    ecg_id, y, prob = load_pred(pred_path)
    check_alignment(ecg_id, y, Path(args.val))

    log("=== 逐类阈值搜索（0.05~0.95, step 0.01）===")
    thresholds = search_thresholds(y, prob)
    thr = np.array([t for t, _ in thresholds], dtype=np.float32)
    pred_fixed = (prob >= 0.5).astype(np.int32)
    pred_tuned = (prob >= thr).astype(np.int32)

    log("=== 计算指标 ===")
    rows, macro, micro = summarize(y, prob, pred_fixed, pred_tuned, thresholds)
    log(f"  Macro-AP={macro['ap']:.4f}  Macro-F1@0.5={macro['f1@0.5']:.4f}  "
        f"Macro-F1@tuned={macro['f1@tuned']:.4f}")
    log(f"  Micro-AP={micro['ap']:.4f}  Micro-F1@tuned={micro['f1@tuned']:.4f}")

    log("=== 绘制 PR 曲线 ===")
    plot_pr(y, prob, rows, args.tag, OUT / "figures")
    write_reports(rows, macro, micro, thresholds, args.tag, pred_path, len(y))
    log("=== 完成 ===")


if __name__ == "__main__":
    main()
