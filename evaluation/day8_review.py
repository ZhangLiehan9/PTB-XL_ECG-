"""第 8 天 C 组 · 测试集独立复核（不重训、不重推理、不重搜阈值）。

输入为 B 私发的冻结预测 E01_test.npz、冻结阈值、B 的 test.json 与 A 的 test_ids_A.csv。
用 C 自己的 metrics.evaluate 独立复算两套口径（固定 0.5 / 冻结逐类阈值），
逐字段对照 test.json 并输出复核证据。

用法（在仓库根目录执行）：
    python evaluation/day8_review.py \
        --pred "D:/.../E01_test.npz" \
        --thresholds "D:/.../E01_val_thresholds.npy" \
        --reference "D:/.../test.json" \
        --ids "D:/.../test_ids_A.csv"

输出：
    results/day8/test_metrics_fixed.json
    results/day8/test_metrics_frozen.json
    results/day8/test_review.json
    results/day8/test_review_summary.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from metrics import LABELS, evaluate, format_table

ROOT = Path(__file__).resolve().parent.parent
PRED_SHA256 = "69161c44cbcf7ccbce6e15b15530e36fd5381efbd3b406060bb3006bd071eb97"
EXPECTED_THRESHOLDS = np.array([0.52, 0.25, 0.39, 0.51, 0.19], dtype=np.float32)
EXPECTED_POS = [963, 550, 521, 496, 262]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compare_nested(left, right, prefix="") -> list[dict]:
    """递归比较两份指标字典，返回逐字段差异明细。"""
    diffs: list[dict] = []
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(set(left) | set(right)):
            if key not in left or key not in right:
                diffs.append({"field": f"{prefix}{key}", "left": left.get(key), "right": right.get(key),
                              "abs_diff": None, "status": "MISSING"})
            else:
                diffs.extend(compare_nested(left[key], right[key], f"{prefix}{key}."))
    elif isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            diffs.append({"field": prefix.rstrip("."), "left": len(left), "right": len(right),
                          "abs_diff": None, "status": "SHAPE"})
        else:
            for i, (a, b) in enumerate(zip(left, right)):
                diffs.extend(compare_nested(a, b, f"{prefix}{i}."))
    else:
        try:
            d = abs(float(left) - float(right))
            ok = d <= 1e-10
            diffs.append({"field": prefix.rstrip("."), "left": float(left), "right": float(right),
                          "abs_diff": d, "status": "OK" if ok else "MISMATCH"})
        except (TypeError, ValueError):
            diffs.append({"field": prefix.rstrip("."), "left": left, "right": right,
                          "abs_diff": None, "status": "OK" if left == right else "MISMATCH"})
    return diffs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="B 私发的 E01_test.npz")
    ap.add_argument("--thresholds", required=True, help="冻结逐类阈值 npy")
    ap.add_argument("--reference", required=True, help="B 的 test.json")
    ap.add_argument("--ids", required=True, help="A 的 test_ids_A.csv")
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "day8"))
    args = ap.parse_args()

    pred_path, th_path = Path(args.pred), Path(args.thresholds)
    ref_path, ids_path, out_dir = Path(args.reference), Path(args.ids), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_sha = sha256(pred_path)
    with np.load(pred_path) as data:
        ecg_id = data["ecg_id"].astype(np.int64)
        y = data["y"].astype(np.float32)
        prob = data["prob"].astype(np.float32)
    thresholds = np.load(th_path).astype(np.float32)
    ref = json.loads(ref_path.read_text(encoding="utf-8"))

    with open(ids_path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    ids_a = np.array([int(r["ecg_id"]) for r in rows], dtype=np.int64)
    idx_a = np.array([int(r["row_index"]) for r in rows], dtype=np.int64)

    checks = {
        "pred_sha256": pred_sha,
        "pred_sha256_match": pred_sha == PRED_SHA256,
        "n_records": int(len(y)),
        "n_records_match": int(len(y)) == int(ref["n"]) == 2158,
        "ids_row_order_match": bool(np.array_equal(idx_a, np.arange(len(y)))),
        "ids_match_A": bool(np.array_equal(ecg_id, ids_a)),
        "y_binary": bool(set(np.unique(y)).issubset({0, 1})),
        "y_positives": [int(v) for v in y.sum(axis=0)],
        "y_positives_match": [int(v) for v in y.sum(axis=0)] == EXPECTED_POS,
        "prob_finite_and_in_range": bool(np.all(np.isfinite(prob)) and prob.min() >= 0 and prob.max() <= 1),
        "thresholds": [float(v) for v in thresholds],
        "thresholds_match": bool(np.allclose(thresholds, EXPECTED_THRESHOLDS, atol=1e-9)),
        "labels_match": list(ref["labels"]) == list(LABELS),
        "ref_data_sha256": ref.get("data_sha256"),
    }

    metrics_fixed = evaluate(y, prob, (prob >= 0.5).astype(np.int64))
    metrics_frozen = evaluate(y, prob, (prob >= thresholds).astype(np.int64))
    (out_dir / "test_metrics_fixed.json").write_text(
        json.dumps(metrics_fixed, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "test_metrics_frozen.json").write_text(
        json.dumps(metrics_frozen, ensure_ascii=False, indent=2), encoding="utf-8")

    diffs = []
    for name, ours in (("fixed", metrics_fixed), ("frozen", metrics_frozen)):
        diffs.extend(compare_nested(ours, ref[name], f"{name}."))
    bad = [d for d in diffs if d["status"] != "OK"]
    checks["metric_fields_compared"] = len(diffs)
    checks["metric_fields_mismatch"] = len(bad)
    checks["max_abs_diff"] = max((d["abs_diff"] for d in diffs if d["abs_diff"] is not None), default=0.0)
    checks["all_passed"] = all([
        checks["pred_sha256_match"], checks["n_records_match"], checks["ids_row_order_match"],
        checks["ids_match_A"], checks["y_binary"], checks["y_positives_match"],
        checks["prob_finite_and_in_range"], checks["thresholds_match"], checks["labels_match"],
        checks["metric_fields_mismatch"] == 0,
    ])

    review = {
        "split": "test",
        "source": {"pred": str(pred_path), "thresholds": str(th_path),
                   "reference": str(ref_path), "ids": str(ids_path)},
        "checks": checks,
        "mismatches": bad,
        "metric_diffs": diffs,
    }
    (out_dir / "test_review.json").write_text(
        json.dumps(review, ensure_ascii=False, indent=2), encoding="utf-8")

    with open(out_dir / "test_review_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["口径", "范围", "AUROC", "AUPRC", "Precision", "Recall", "F1"])
        for name, res in (("固定0.5", metrics_fixed), ("冻结逐类", metrics_frozen)):
            for scope in list(LABELS) + ["macro", "micro"]:
                m = res["per_label"][scope] if scope in res["per_label"] else res[scope]
                w.writerow([name, scope, m["auroc"], m["auprc"], m["precision"], m["recall"], m["f1"]])

    print("=== 输入核对 ===")
    for k, v in checks.items():
        print(f"  {k}: {v}")
    print("\n=== 固定 0.5 ===")
    print(format_table(metrics_fixed))
    print("\n=== 冻结逐类阈值 ===")
    print(format_table(metrics_frozen))
    print(f"\n[复核结论] {'全部通过' if checks['all_passed'] else '存在不一致'}；"
          f"对照 {checks['metric_fields_compared']} 个数值字段，"
          f"最大绝对差 {checks['max_abs_diff']:.3e}，不一致 {checks['metric_fields_mismatch']} 项")
    if bad:
        print("不一致明细:", bad[:10])


if __name__ == "__main__":
    main()
