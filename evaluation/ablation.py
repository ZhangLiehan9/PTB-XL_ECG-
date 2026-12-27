"""标签监督消融评价与贡献计算（成员 C · 第 5 天）。

接口约定（与 B 训练侧对齐，详见 C_day5/docs/day5/C.md）：
    - 完整基线：E01 第 12 轮在验证集上的预测（results/predictions/E01_val.npz）。
    - 消融实验：保留全部样本与五个输出头，仅屏蔽某一个标签的损失监督；
      双向消融 = 分别屏蔽 STTC（索引 2）与 HYP（索引 4）各训一次，共 2 次训练。
    - 选轮规则：按各轮「剩余四类 Macro-AP」选最佳轮（同分取较早轮）；
      完整模型也按相同四类规则核对选轮，保证对比公平。
    - 贡献定义：目标类 AP 差值 = 完整模型 AP − 屏蔽该标签监督后的 AP；
      同时记录其余四类 AP 差值以观察连带影响（溢出效应）。
    - 预测文件需含 ecg_id / y / prob，行序与完整基线一致。

用法：
    # 单次消融贡献
    python evaluation/ablation.py --full results/predictions/E01_val.npz \
        --ablated results/predictions/Ablation_mask_HYP_val.npz --mask-label HYP

    # 汇总多次消融生成贡献矩阵与热力图
    python evaluation/ablation.py --full results/predictions/E01_val.npz \
        --ablated results/predictions/Ablation_mask_STTC_val.npz mask_STTC \
                  results/predictions/Ablation_mask_HYP_val.npz mask_HYP

    # 按剩余四类 Macro-AP 核对选轮（history.csv 来自 B）
    python evaluation/ablation.py --history C_day5/docs/E04/history.csv --mask-label HYP

    # 模拟数据自测（不写真实结果文件）
    python evaluation/ablation.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from metrics import LABELS, N_LABELS
from threshold import find_thresholds

ROOT = Path(__file__).resolve().parents[1]


def load_prediction(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """读取预测 npz，核对必需字段与基本形状。"""
    with np.load(path) as d:
        missing = {"ecg_id", "y", "prob"} - set(d.files)
        if missing:
            raise ValueError(f"{path} 缺少字段: {sorted(missing)}")
        ecg_id = d["ecg_id"]
        y = d["y"].astype(np.int64)
        prob = d["prob"].astype(np.float64)
    if y.shape != prob.shape or y.ndim != 2 or y.shape[1] != N_LABELS:
        raise ValueError(f"{path} 的 y/prob 形状不符，应为 (N, {N_LABELS})")
    return ecg_id, y, prob


def check_pair(full: tuple, ablated: tuple, mask_idx: int) -> None:
    """核对完整模型与消融模型的编号、标签、五输出头一致。"""
    eid_f, y_f, p_f = full
    eid_a, y_a, p_a = ablated
    if len(eid_f) != len(eid_a) or not np.array_equal(eid_f, eid_a):
        raise ValueError("完整与消融预测的 ecg_id 或行序不一致，无法计算贡献")
    if not np.array_equal(y_f, y_a):
        raise ValueError("完整与消融预测的 y 不一致，请核查验证集划分")
    if p_f.shape != p_a.shape:
        raise ValueError("完整与消融预测的 prob 形状不一致")
    if not 0 <= mask_idx < N_LABELS:
        raise ValueError(f"mask_idx 越界: {mask_idx}")


def pair_contribution(full: tuple, ablated: tuple, mask_idx: int) -> dict:
    """计算单次消融的贡献：完整模型 AP − 屏蔽后 AP（含全部五类）。"""
    check_pair(full, ablated, mask_idx)
    _, y, p_full = full
    _, _, p_abl = ablated

    ap_full = average_precision_score(y, p_full, average=None)
    ap_abl = average_precision_score(y, p_abl, average=None)
    auc_full = roc_auc_score(y, p_full, average=None)
    auc_abl = roc_auc_score(y, p_abl, average=None)

    thr_full = find_thresholds(y, p_full)
    thr_abl = find_thresholds(y, p_abl)
    f1_fixed_full = f1_score(y, (p_full >= 0.5).astype(int), average=None, zero_division=0)
    f1_fixed_abl = f1_score(y, (p_abl >= 0.5).astype(int), average=None, zero_division=0)
    f1_tuned_full = f1_score(y, (p_full >= thr_full).astype(int), average=None, zero_division=0)
    f1_tuned_abl = f1_score(y, (p_abl >= thr_abl).astype(int), average=None, zero_division=0)

    remaining = [i for i in range(N_LABELS) if i != mask_idx]
    return {
        "masked_label": LABELS[mask_idx],
        "target_label": LABELS[mask_idx],
        "per_label": {
            lab: {
                "ap_full": float(ap_full[i]),
                "ap_ablated": float(ap_abl[i]),
                "delta_ap": float(ap_full[i] - ap_abl[i]),  # 正=有监督贡献
                "auroc_full": float(auc_full[i]),
                "auroc_ablated": float(auc_abl[i]),
                "delta_auroc": float(auc_full[i] - auc_abl[i]),
                "f1_fixed_full": float(f1_fixed_full[i]),
                "f1_fixed_ablated": float(f1_fixed_abl[i]),
                "f1_tuned_full": float(f1_tuned_full[i]),
                "f1_tuned_ablated": float(f1_tuned_abl[i]),
            }
            for i, lab in enumerate(LABELS)
        },
        "target_delta_ap": float(ap_full[mask_idx] - ap_abl[mask_idx]),
        "remaining_4_macro_ap_full": float(ap_full[remaining].mean()),
        "remaining_4_macro_ap_ablated": float(ap_abl[remaining].mean()),
        "delta_remaining_4_macro_ap": float(ap_full[remaining].mean() - ap_abl[remaining].mean()),
        "thresholds_full": {LABELS[i]: round(float(thr_full[i]), 2) for i in range(N_LABELS)},
        "thresholds_ablated": {LABELS[i]: round(float(thr_abl[i]), 2) for i in range(N_LABELS)},
    }


def select_epoch_by_remaining_macro_ap(history_csv: Path, mask_label: str | None) -> dict:
    """按各轮剩余类别的 Macro-AP 选轮；mask_label=None 时按全部五类。"""
    if mask_label is not None and mask_label not in LABELS:
        raise ValueError(f"未知标签: {mask_label}，应为 {LABELS}")
    excluded = {mask_label} if mask_label else set()
    used = [f"AP_{lab}" for lab in LABELS if lab not in excluded]

    rows = []
    with open(history_csv, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if not r.get("epoch"):
                continue
            rows.append({
                "epoch": int(r["epoch"]),
                "macro_ap": float(np.mean([float(r[c]) for c in used])),
                "full_5_macro_ap": float(np.mean([float(r[f"AP_{lab}"]) for lab in LABELS])),
            })
    if not rows:
        raise ValueError(f"{history_csv} 未读到有效轮次")
    best = max(rows, key=lambda r: (r["macro_ap"], -r["epoch"]))
    return {
        "history": str(history_csv),
        "mask_label": mask_label,
        "used_columns": used,
        "best_epoch": best["epoch"],
        "best_macro_ap": best["macro_ap"],
        "best_epoch_full_5_macro_ap": best["full_5_macro_ap"],
        "all_epochs": rows,
    }


def contribution_matrix(results: list[dict]) -> np.ndarray:
    """生成贡献矩阵：行=被屏蔽监督的标签，列=被评价的标签，值=完整 AP − 消融 AP。

    对角线不评价（屏蔽某标签后该标签自身打分直接失去监督，差值不代表跨标签贡献），
    与 B 的 matrix.csv 口径一致；自监督差值另存于 JSON 的 target_delta_ap 字段。
    """
    mat = np.full((N_LABELS, N_LABELS), np.nan)
    for res in results:
        i = LABELS.index(res["masked_label"])
        for j, lab in enumerate(LABELS):
            if i != j:
                mat[i, j] = res["per_label"][lab]["delta_ap"]
    return mat


def save_matrix(mat: np.ndarray, results: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "contribution_matrix.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["屏蔽监督\\评价类别"] + list(LABELS))
        for i, lab in enumerate(LABELS):
            w.writerow([lab] + ["" if np.isnan(v) else round(v, 6) for v in mat[i]])

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    finite = mat[np.isfinite(mat)]
    vmax = float(np.max(np.abs(finite))) if finite.size else 1.0
    vmax = max(vmax, 1e-3)
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(N_LABELS), LABELS)
    ax.set_yticks(range(N_LABELS), LABELS)
    ax.set_xlabel("被评价标签")
    ax.set_ylabel("被屏蔽监督的标签")
    ax.set_title("标签监督贡献矩阵（完整 AP − 消融 AP）")
    for i in range(N_LABELS):
        for j in range(N_LABELS):
            v = mat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=9,
                        color="white" if abs(v) > vmax * 0.55 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    png_path = out_dir / "contribution_heatmap.png"
    fig.savefig(png_path, dpi=160)
    plt.close(fig)

    with open(out_dir / "ablation_contributions.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[已保存] {csv_path}")
    print(f"[已保存] {png_path}")
    print(f"[已保存] {out_dir / 'ablation_contributions.json'}")
    for res in results:
        print(f"  屏蔽 {res['masked_label']} → 目标 AP 差值 {res['target_delta_ap']:+.4f} "
              f"（剩余四类 Macro-AP 差值 {res['delta_remaining_4_macro_ap']:+.4f}）")


def self_test() -> None:
    """模拟消融数据自测，验证核对与贡献计算逻辑；不写真实结果文件。"""
    rng = np.random.default_rng(2026)
    n = 400
    y = rng.integers(0, 2, size=(n, N_LABELS)).astype(np.int64)
    eid = np.arange(n, dtype=np.int64)
    p_full = np.clip(0.12 * rng.standard_normal((n, N_LABELS)) + y * 0.65, 0, 1)
    # 模拟：屏蔽 HYP 监督后 HYP 打分变差，其余类基本不变
    p_abl = p_full.copy()
    p_abl[:, LABELS.index("HYP")] = np.clip(
        p_abl[:, LABELS.index("HYP")] - 0.12 * rng.standard_normal(n), 0, 1
    )
    res = pair_contribution((eid, y, p_full), (eid, y, p_abl), LABELS.index("HYP"))
    print("[模拟自测 · 非真实结果] 屏蔽 HYP 的目标 AP 差值:", round(res["target_delta_ap"], 4))
    mat = contribution_matrix([res])
    assert np.isnan(mat[LABELS.index("HYP"), LABELS.index("HYP")])
    assert np.isfinite(mat[LABELS.index("HYP"), LABELS.index("STTC")])
    # 异常路径核对：ecg_id 不一致应报错
    try:
        check_pair((eid, y, p_full), (eid[::-1], y, p_abl), LABELS.index("HYP"))
    except ValueError as e:
        print("[核对自测通过]", e)
    else:
        raise AssertionError("ecg_id 不一致未触发报错")
    print("[自测通过] 模拟数据仅验证代码逻辑，真实消融须等 B 提供屏蔽模型预测。")


def main() -> None:
    ap = argparse.ArgumentParser(description="标签监督消融评价与贡献计算")
    ap.add_argument("--full", help="完整模型验证预测 npz（如 E01_val.npz）")
    ap.add_argument("--ablated", nargs="+", help="消融预测 npz，可跟标签名：path mask_STTC ...")
    ap.add_argument("--mask-label", help="单次消融屏蔽的标签名（NORM/MI/STTC/CD/HYP）")
    ap.add_argument("--history", help="训练逐轮日志 history.csv，按剩余四类 Macro-AP 核对选轮")
    ap.add_argument("--out-dir", default="results/ablation", help="贡献矩阵输出目录")
    ap.add_argument("--self-test", action="store_true", help="用模拟数据自测代码逻辑")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    if args.history:
        sel = select_epoch_by_remaining_macro_ap(Path(args.history), args.mask_label)
        print(f"[选轮核对] 屏蔽={sel['mask_label'] or '无(全五类)'} "
              f"依据={','.join(sel['used_columns'])} 最佳轮={sel['best_epoch']} "
              f"Macro-AP={sel['best_macro_ap']:.4f}（该轮全五类 AP={sel['best_epoch_full_5_macro_ap']:.4f}）")
        if not args.full:
            return

    if not args.full or not args.ablated:
        ap.error("计算贡献需同时提供 --full 与 --ablated（或使用 --self-test）")

    full = load_prediction(Path(args.full))
    items = args.ablated
    if len(items) == 1 and args.mask_label:
        items = [items[0], args.mask_label]
    if len(items) % 2 != 0:
        ap.error("--ablated 需成对提供：预测路径 标签名（或 mask_标签名）")

    results = []
    for i in range(0, len(items), 2):
        path = Path(items[i])
        tag = items[i + 1].replace("mask_", "").upper()
        if tag not in LABELS:
            raise ValueError(f"未知消融标签: {tag}，应为 {LABELS}")
        res = pair_contribution(full, load_prediction(path), LABELS.index(tag))
        results.append(res)
        print(f"[{tag}] 目标 AP: {res['per_label'][tag]['ap_full']:.4f} → "
              f"{res['per_label'][tag]['ap_ablated']:.4f}，贡献 {res['target_delta_ap']:+.4f}")
    save_matrix(contribution_matrix(results), results, ROOT / args.out_dir)


if __name__ == "__main__":
    main()
