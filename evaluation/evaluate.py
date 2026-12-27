"""联调与评估入口：把 metrics.py 与 threshold.py 串起来。

用法（在项目根目录执行）：
    # 验证集模式：搜索阈值 + 计算指标 + 保存阈值
    D:/softwareown/python/python.exe evaluation/evaluate.py --pred E01_val.npz --mode val

    # 测试集模式：加载冻结阈值 + 计算指标（测试集不调阈值）
    D:/softwareown/python/python.exe evaluation/evaluate.py --pred E01_test.npz --mode test \
        --thresholds results/thresholds.npy

输出：
    results/thresholds/<name>_thresholds.npy   验证集搜出的阈值（按实验编号命名）
    results/metrics/<name>_metrics.json        每类/Macro/Micro 指标与混淆矩阵
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from metrics import LABELS, evaluate, format_table
from threshold import apply_thresholds, compare, find_thresholds

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def load_prediction(path: Path):
    """读取预测 npz，返回 ecg_id, y, prob。"""
    with np.load(path) as data:
        missing = {"ecg_id", "y", "prob"} - set(data.files)
        if missing:
            raise KeyError(f"预测文件缺少字段：{sorted(missing)}")
        return (
            data["ecg_id"].astype(np.int64),
            data["y"].astype(np.float32),
            data["prob"].astype(np.float32),
        )


def check_prediction(ecg_id, y, prob, ref_ids=None) -> None:
    """联调核对：字段、形状、dtype、标签、每类正负样本、患者编号对齐。"""
    n = len(y)
    assert ecg_id.shape == (n,), f"ecg_id 形状错误: {ecg_id.shape}"
    assert y.shape == (n, 5), f"y 形状错误: {y.shape}"
    assert prob.shape == (n, 5), f"prob 形状错误: {prob.shape}"
    assert np.unique(ecg_id).size == n, "ecg_id 存在重复"
    assert set(np.unique(y)).issubset({0, 1}), "y 不是 0/1 多热标签"
    assert np.all(np.isfinite(prob)), "prob 含 NaN/Inf"
    assert prob.min() >= 0 and prob.max() <= 1, f"prob 越界: [{prob.min()}, {prob.max()}]"
    for i, name in enumerate(LABELS):
        pos, neg = int(y[:, i].sum()), int(n - y[:, i].sum())
        if pos == 0 or neg == 0:
            raise ValueError(f"标签 {name} 缺正例或负例（pos={pos}, neg={neg}）")
    if ref_ids is not None:
        ref_ids = np.asarray(ref_ids)
        if ref_ids.shape != ecg_id.shape or not np.array_equal(ref_ids, ecg_id):
            raise ValueError("ecg_id 与 A 的验证集不一致，禁止用于评价")
    print(f"[核对通过] {n} 条样本；每类阳性数: "
          f"{dict(zip(LABELS, y.sum(axis=0).astype(int)))}")
    print(f"[概率范围] min={prob.min():.4f} max={prob.max():.4f} "
          f"（正常训练后应明显跨越 0.5）")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="预测 npz 路径")
    ap.add_argument("--mode", choices=["val", "test"], default="val")
    ap.add_argument("--thresholds", help="test 模式加载的冻结阈值 npy，如 results/thresholds/E01_val_thresholds.npy")
    ap.add_argument("--ref-ids", help="可选的 A 验证集 ecg_id npy，用于对齐核对")
    args = ap.parse_args()

    for sub in ("metrics", "thresholds"):
        (RESULTS / sub).mkdir(parents=True, exist_ok=True)

    ecg_id, y, prob = load_prediction(Path(args.pred))
    ref = np.load(args.ref_ids) if args.ref_ids else None
    check_prediction(ecg_id, y, prob, ref)

    name = Path(args.pred).stem
    if args.mode == "val":
        thresholds = find_thresholds(y, prob)
        th_path = RESULTS / "thresholds" / f"{name}_thresholds.npy"
        np.save(th_path, thresholds)
        print("\n[阈值] " + ", ".join(f"{n}={t:.2f}" for n, t in zip(LABELS, thresholds)))
        print(f"（已保存 {th_path.relative_to(ROOT)}）")
    else:
        if not args.thresholds:
            raise ValueError("test 模式必须提供 --thresholds")
        thresholds = np.load(args.thresholds)
        print(f"\n[阈值] 加载冻结阈值: {thresholds}")

    pred = apply_thresholds(prob, thresholds)
    result = evaluate(y, prob, pred)

    print("\n[最终指标]")
    print(format_table(result))
    if args.mode == "val":
        print("\n[固定 0.5 对照]")
        print(compare(y, prob, thresholds))

    out = RESULTS / "metrics" / f"{name}_metrics.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[结果已保存] {out}")


if __name__ == "__main__":
    main()
