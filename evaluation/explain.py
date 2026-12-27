"""第 7 天补交 · E12 导联遮挡可解释性实验（C 组）。

在冻结主模型 E01（种子 42、第 12 轮）与 A 的标准化验证集 val.npz 上，
按 12 导联顺序分别把单个导联置零后推理，计算 12×5 的 ΔAP 矩阵：

    ΔAP(lead, label) = AP(未遮挡) - AP(遮挡该导联)

正值表示遮挡导致该类的 Average Precision 下降，即该导联对该类判决更重要。
先校验权重/数据/基准预测哈希，并以未遮挡推理逐项对齐 E01_val.npz 后才开展遮挡。

用法（在仓库根目录执行，仅推理，无需 GPU）：
    python evaluation/explain.py \
        --weights "D:/.../checkpoints/E01/best.pt" \
        --model "D:/.../models/resnet1d.py" \
        --val "D:/.../val.npz" \
        --ref "results/predictions/E01_val.npz" \
        --thresholds "results/thresholds/E01_val_thresholds.npy"

输出：
    results/explain/lead_ablation_ap.csv
    results/explain/lead_importance_ranking.csv
    results/explain/lead_ablation_metrics.json
    results/explain/lead_ablation_heatmap.png
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from metrics import LABELS

ROOT = Path(__file__).resolve().parent.parent
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
SHA_EXPECTED = {
    "weights": "f67b31d67cfc27016c9208680ff5020844a10f6aaf1316b7fab489439da041c6",
    "val": "1cf4d224a3b93b4c73737159e34504dc71bc482bf91871711f1fbf72a3cc7114",
    "ref": "23a1162b6bbc47371778149b9692fc277b04de15f5d459f81cfd50afc5570f98",
}
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model_class(model_file: Path):
    spec = importlib.util.spec_from_file_location("c_explain_resnet1d", model_file)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.ResNet1D


@torch.no_grad()
def infer(model: torch.nn.Module, x: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    model.eval()
    out = []
    for start in range(0, len(x), batch_size):
        batch = torch.from_numpy(x[start:start + batch_size]).to(device)
        logits = model(batch)
        out.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="B 冻结权重 best.pt")
    ap.add_argument("--model", required=True, help="ResNet1D 定义 resnet1d.py")
    ap.add_argument("--val", required=True, help="A 标准化验证波形 val.npz")
    ap.add_argument("--ref", default=str(ROOT / "results" / "predictions" / "E01_val.npz"))
    ap.add_argument("--thresholds", default=str(ROOT / "results" / "thresholds" / "E01_val_thresholds.npy"))
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "explain"))
    ap.add_argument("--skip-hash-check", action="store_true")
    args = ap.parse_args()

    w_path, m_path, v_path = Path(args.weights), Path(args.model), Path(args.val)
    r_path, th_path, out_dir = Path(args.ref), Path(args.thresholds), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    hashes = {k: sha256(p) for k, p in (("weights", w_path), ("val", v_path), ("ref", r_path))}
    if not args.skip_hash_check:
        for k, expected in SHA_EXPECTED.items():
            if hashes[k] != expected:
                raise ValueError(f"冻结哈希不一致：{k} 实际 {hashes[k]}，期望 {expected}")

    checkpoint = torch.load(w_path, map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    if (cfg["seed"] != 42 or cfg["experiment"] != "E01" or list(cfg["labels"]) != list(LABELS)
            or checkpoint["epoch"] != 12 or cfg["dropout"] != 0.3):
        raise ValueError(f"冻结配置不匹配：epoch={checkpoint['epoch']} cfg={cfg}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model_class(m_path)(dropout=cfg["dropout"]).to(device)
    model.load_state_dict(checkpoint["model"])

    with np.load(v_path) as d:
        x, y, ids = d["x"].astype(np.float32), d["y"].astype(np.int64), d["ecg_id"].astype(np.int64)
    with np.load(r_path) as d:
        ref_ids, ref_y, ref_prob = d["ecg_id"], d["y"], d["prob"].astype(np.float64)
    if len(x) != 2146 or x.shape[1:] != (12, 1000):
        raise ValueError(f"验证波形形状异常 {x.shape}")
    if not (np.array_equal(ids, ref_ids) and np.array_equal(y, ref_y)):
        raise ValueError("val.npz 与 E01_val.npz 的 ecg_id/y 不一致")

    prob_base = infer(model, x, device, args.batch_size)
    max_err = float(np.abs(prob_base - ref_prob).max())
    if max_err > 1e-4:
        raise ValueError(f"未遮挡推理未对齐 E01_val.npz：最大误差 {max_err:.3e}")
    print(f"[校验通过] device={device}, n={len(x)}, 未遮挡推理最大误差 {max_err:.3e}")

    ap_base = np.array([average_precision_score(y[:, k], prob_base[:, k]) for k in range(5)])
    auroc_base = np.array([roc_auc_score(y[:, k], prob_base[:, k]) for k in range(5)])
    delta = np.zeros((12, 5), dtype=np.float64)
    ap_masked = np.zeros((12, 5), dtype=np.float64)
    auroc_masked = np.zeros((12, 5), dtype=np.float64)
    thresholds = np.load(th_path).astype(np.float32) if th_path.exists() else None

    for j, lead in enumerate(LEADS):
        xm = x.copy()
        xm[:, j, :] = 0.0  # 在标准化后的张量上置零
        pm = infer(model, xm, device, args.batch_size)
        for k in range(5):
            ap_masked[j, k] = average_precision_score(y[:, k], pm[:, k])
            auroc_masked[j, k] = roc_auc_score(y[:, k], pm[:, k])
            delta[j, k] = ap_base[k] - ap_masked[j, k]
        print(f"  遮挡 {lead:<4s}: Macro-ΔAP={delta[j].mean():+.5f}  " +
              "  ".join(f"{LABELS[k]}={delta[j, k]:+.4f}" for k in range(5)))

    # 明细表
    with open(out_dir / "lead_ablation_ap.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["导联"] + [f"ΔAP_{lab}" for lab in LABELS] + ["Macro_ΔAP", "Macro_AP_遮挡后"])
        for j, lead in enumerate(LEADS):
            w.writerow([lead] + [f"{delta[j, k]:.6f}" for k in range(5)] +
                       [f"{delta[j].mean():.6f}", f"{ap_masked[j].mean():.6f}"])
        w.writerow(["未遮挡基线"] + [f"{ap_base[k]:.6f}" for k in range(5)] +
                   [f"{ap_base.mean():.6f}", f"{ap_base.mean():.6f}"])

    # 导联重要性排序
    ranking = []
    for j, lead in enumerate(LEADS):
        ranking.append({
            "导联": lead, "Macro_ΔAP": round(float(delta[j].mean()), 6),
            "最重要类别": LABELS[int(np.argmax(delta[j]))],
            "最大类_ΔAP": round(float(delta[j].max()), 6),
            "负影响类数": int((delta[j] < 0).sum()),
        })
    ranking.sort(key=lambda r: -r["Macro_ΔAP"])
    for rank, r in enumerate(ranking, 1):
        r["排名"] = rank
    with open(out_dir / "lead_importance_ranking.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["排名", "导联", "Macro_ΔAP", "最重要类别", "最大类_ΔAP", "负影响类数"])
        w.writeheader()
        w.writerows(ranking)

    metrics = {
        "experiment": "E12_lead_ablation", "model": "E01 seed42 epoch12",
        "split": "val", "n": int(len(y)), "device": str(device),
        "sha256": hashes, "baseline_alignment_max_err": max_err,
        "thresholds": [float(v) for v in thresholds] if thresholds is not None else None,
        "labels": list(LABELS), "leads": list(LEADS),
        "baseline_ap": {lab: float(ap_base[k]) for k, lab in enumerate(LABELS)},
        "baseline_auroc": {lab: float(auroc_base[k]) for k, lab in enumerate(LABELS)},
        "delta_ap": {lead: {lab: float(delta[j, k]) for k, lab in enumerate(LABELS)}
                     for j, lead in enumerate(LEADS)},
        "masked_ap": {lead: {lab: float(ap_masked[j, k]) for k, lab in enumerate(LABELS)}
                      for j, lead in enumerate(LEADS)},
        "macro_delta_ap_ranking": ranking,
    }
    (out_dir / "lead_ablation_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    # 12×5 热力图
    fig, ax = plt.subplots(figsize=(9.4, 6.8))
    fig.subplots_adjust(left=0.12, right=0.94, top=0.86, bottom=0.14)
    vmax = max(abs(delta.min()), abs(delta.max()), 0.01)
    im = ax.imshow(delta, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(5), LABELS, fontsize=10)
    ax.set_yticks(range(12), LEADS, fontsize=10)
    for j in range(12):
        for k in range(5):
            val = delta[j, k]
            ax.text(k, j, f"{val:+.3f}", ha="center", va="center", fontsize=8.2,
                    color="white" if abs(val) > vmax * 0.55 else "#212121")
    ax.set_title("E12 单导联遮挡 ΔAP 热力图（未遮挡 AP − 遮挡 AP；正值=该导联重要）",
                 fontsize=11.5, fontweight="bold", pad=12)
    ax.set_xlabel("标签（固定五类顺序）", fontsize=10)
    ax.set_ylabel("被置零的导联（标准化后）", fontsize=10)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("ΔAP", fontsize=9.5)
    fig.savefig(out_dir / "lead_ablation_heatmap.png", dpi=160)
    plt.close(fig)

    print("\n=== 导联重要性排序（按 Macro-ΔAP）===")
    for r in ranking:
        print(f"  #{r['排名']:<2d} {r['导联']:<4s} Macro-ΔAP={r['Macro_ΔAP']:+.5f} "
              f"最重要={r['最重要类别']} ({r['最大类_ΔAP']:+.4f})")
    print(f"\n[结果已保存] {out_dir}")


if __name__ == "__main__":
    main()
