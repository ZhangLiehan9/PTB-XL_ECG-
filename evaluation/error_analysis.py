"""第 8 天 C 组 · 测试集错误案例分析（按实施方案 §11.3 六类模板）。

只使用 B 冻结的 E01_test.npz 预测与 A 的 test.npz 波形，不重新推理、不重搜阈值。

用法：
    python evaluation/error_analysis.py \
        --pred "D:/.../E01_test.npz" \
        --data "D:/.../test.npz" \
        --thresholds "D:/.../E01_val_thresholds.npy" \
        --ids "D:/.../test_ids_A.csv"

输出：
    results/day8/error_cases.csv            六例结构化明细（含五概率/阈值/原因/改进）
    results/day8/error_summary.json         错误类型统计与筛选依据
    results/day8/error_breakdown.csv        两套口径逐类 FP/FN 统计
    results/figures/error_case_1..6_*.png   每例 12 导联波形 + 概率阈值图
    results/figures/error_cases_overview.png 六例概率阈值总览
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

from metrics import LABELS

ROOT = Path(__file__).resolve().parent.parent
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

CASE_META = [
    ("Case1", "正常样本被误判为异常", "NORM_FP",
     "纯 NORM 样本在冻结逐类阈值下至少有一个异常标签被判阳性（假阳性）。",
     "正常与异常心电形态存在重叠；逐类阈值下调（尤其 MI=0.25、HYP=0.19）提高异常召回的同时放大误报。",
     "结合临床先验与标签共现约束（如 NORM 与异常类互斥倾向）做后处理，或增加难负样本训练。"),
    ("Case2", "异常样本被漏检", "ABNORMAL_MISSED",
     "真实为非 NORM 的异常样本，所有真实阳性标签均未达到对应冻结阈值（全部漏检）。",
     "异常波形幅度或形态不典型，模型对该患者的特征响应弱；标准化后个体差异被进一步压缩。",
     "补充少数/非典型异常样本，或引入患者级聚类加权与多尺度时序特征。"),
    ("Case3", "多标签样本只预测出部分标签", "PARTIAL_MULTILABEL",
     "真实具有 3 个及以上标签，仅检出其中部分标签（部分漏检、无额外误报）。",
     "多标签共现时模型倾向于只输出主导诊断，弱共现标签的概率被主标签竞争抑制。",
     "引入标签相关性建模（如共现注意力或分类器链），并对共现子组单独评估召回。"),
    ("Case4", "低频标签漏检", "LOWFREQ_FN",
     "HYP（测试集 262/2158，最低频）为真但预测概率低于冻结阈值 0.19 而漏检。",
     "类别不平衡使低频标签梯度占比小，决策边界偏保守；HYP 的固定 0.5 召回仅 0.3969。",
     "采用平滑类别权重或 Focal Loss 改善少数类表征，并保留逐类阈值以提升召回。"),
    ("Case5", "多个共现标签发生误判", "COOCCURRENCE_ERROR",
     "多个异常标签共现（重点考察 STTC 与 HYP，Lift=2.354），至少两类同时判错。",
     "共现标签的病理表现相互叠加或掩盖，单标签独立 Sigmoid 难以分离交叉特征。",
     "在损失或后处理中显式加入标签共现先验，针对高频共现对做配对误差分析。"),
    ("Case6", "模型高置信度错误预测", "HIGH_CONFIDENCE_ERROR",
     "对至少一个标签给出极高或极低概率，却与真实标签相反（最大 |prob - y|）。",
     "可能存在标签噪声、非典型表现或训练集中相似样本极少，导致模型过度自信。",
     "引入标签噪声鲁棒损失、置信度校准（温度缩放）与不确定度阈值，避免高风险误判。"),
]


def label_str(vec: np.ndarray) -> str:
    return "+".join(LABELS[i] for i, v in enumerate(vec) if v) or "NONE"


def pick_cases(y: np.ndarray, prob: np.ndarray, pred: np.ndarray):
    """按六类模板贪心筛选互不重复的典型案例，返回 (索引, 排序分数, 附加信息)。"""
    used: set[int] = set()
    picked = []
    n = len(y)
    normal = (y[:, 0] == 1) & (y[:, 1:].sum(axis=1) == 0)
    tp_count = (y * pred).sum(axis=1)
    abn_err = (y[:, 1:] != pred[:, 1:]).sum(axis=1)
    conf_err = np.abs(prob - y).max(axis=1)
    idx_all = np.arange(n)

    rules = []
    # Case 1: 纯 NORM 被误判为异常
    s1 = np.where(normal & (pred[:, 1:].sum(axis=1) >= 1))[0]
    score1 = pred[:, 1:].sum(axis=1) + prob[:, 1:].max(axis=1) * 0.1
    rules.append((s1, score1[s1]))

    # Case 2: 异常样本无任何真实阳性被检出
    s2 = np.where((y[:, 0] == 0) & (tp_count == 0))[0]
    score2 = y.sum(axis=1) + prob[:, 0] * 0.1
    rules.append((s2, score2[s2]))

    # Case 3: 多标签部分检出且不引入额外异常误报
    s3 = np.where((y.sum(axis=1) >= 3) & (tp_count >= 1) &
                  (tp_count < y.sum(axis=1)) &
                  (pred[:, 1:].sum(axis=1) <= y[:, 1:].sum(axis=1)))[0]
    score3 = (y.sum(axis=1) - tp_count) + (1 - conf_err) * 0.01
    rules.append((s3, score3[s3]))

    # Case 4: HYP 漏检，优先最接近阈值者（体现阈值决策边界）
    s4 = np.where((y[:, 4] == 1) & (pred[:, 4] == 0))[0]
    score4 = prob[s4, 4].copy()
    rules.append((s4, score4))

    # Case 5: 共现多标签误判，优先 STTC&HYP 共现且错误数多
    s5 = np.where((y[:, 1:].sum(axis=1) >= 2) & (abn_err >= 2))[0]
    sttc_hyp = (y[:, 2] == 1) & (y[:, 4] == 1)
    score5 = abn_err[s5] + sttc_hyp[s5].astype(float) * 2.0 + conf_err[s5] * 0.1
    rules.append((s5, score5))

    # Case 6: 高置信度错误预测
    s6 = np.where((abn_err + (y[:, 0] != pred[:, 0]) >= 1) & (conf_err >= 0.75))[0]
    score6 = conf_err[s6]
    rules.append((s6, score6))

    for (code, title, key, desc, cause, improve), (cand, score) in zip(CASE_META, rules):
        avail = [i for i in cand if i not in used]
        if not avail:
            raise RuntimeError(f"{code} ({key}) 未找到符合条件的未重复案例")
        order = sorted(avail, key=lambda i: (-float(score[np.where(cand == i)[0][0]]), int(i)))
        chosen = order[0]
        used.add(chosen)
        picked.append({
            "case": code, "title": title, "key": key, "index": int(chosen),
            "score": float(score[np.where(cand == chosen)[0][0]]),
            "candidates": len(cand), "description": desc,
            "cause": cause, "improvement": improve,
        })
    return picked


def plot_case(case: dict, ids: np.ndarray, x: np.ndarray, y: np.ndarray, prob: np.ndarray,
              thresholds: np.ndarray, pred: np.ndarray, out: Path) -> None:
    i = case["index"]
    fig = plt.figure(figsize=(15.5, 9.6))
    fig.subplots_adjust(top=0.86, bottom=0.08, left=0.04, right=0.98, hspace=0.42, wspace=0.22)
    gs = fig.add_gridspec(2, 12, height_ratios=[2.1, 1.0], hspace=0.42, wspace=0.22)

    fig.suptitle(
        f"{case['case']} · {case['title']}   |   ecg_id={ids[i]}（A 对照行 {i}）\n"
        f"真实: {label_str(y[i])}   →   冻结阈值预测: {label_str(pred[i])}"
        f"   |   固定 0.5 预测: {label_str((prob[i] >= 0.5).astype(int))}",
        fontsize=12.5, fontweight="bold", y=0.965)

    # 12 导联标准化波形
    for j, lead in enumerate(LEADS):
        ax = fig.add_subplot(gs[0, j % 12])
        ax.plot(x[i, j], color="#1f4e79", linewidth=0.75)
        ax.set_title(lead, fontsize=9, fontweight="bold", pad=2)
        ax.set_xlim(0, x.shape[2] - 1)
        ax.set_xticks([0, 500, 999])
        ax.set_xticklabels(["0", "5s", "10s"], fontsize=6.5)
        ax.set_yticks([])
        ax.grid(axis="x", color="#dddddd", linewidth=0.5)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color("#bbbbbb")

    # 概率 vs 阈值
    ax = fig.add_subplot(gs[1, :])
    ys = np.arange(len(LABELS))
    colors = []
    for k in range(len(LABELS)):
        yt, yp = int(y[i, k]), int(pred[i, k])
        colors.append("#d95f02" if (yp == 1 and yt == 0) else
                      "#c62828" if (yt == 1 and yp == 0) else
                      "#2e7d32" if yt == 1 else "#90a4ae")
    bars = ax.barh(ys, prob[i], color=colors, height=0.58)
    for k, (bar, th) in enumerate(zip(bars, thresholds)):
        p = float(prob[i, k])
        status = "TP" if y[i, k] and pred[i, k] else "FN" if y[i, k] else "FP" if pred[i, k] else "TN"
        ax.plot([th, th], [k - 0.36, k + 0.36], color="#37474f", linestyle="--", linewidth=1.1)
        ax.text(p + 0.015, k, f"{p:.3f} / 阈值 {th:.2f}  [{status}]",
                va="center", fontsize=8.5, color="#263238")
    ax.set_yticks(ys)
    ax.set_yticklabels(LABELS, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.28)
    ax.set_xlabel("预测概率（条形色：绿=正确阳性，灰=正确阴性，红=漏检 FN，橙=误报 FP；竖虚线=冻结逐类阈值）",
                  fontsize=9)
    ax.grid(axis="x", color="#e0e0e0", linewidth=0.6)
    ax.set_title("五类预测概率与冻结阈值对照", fontsize=10, loc="left", pad=4)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=145)
    plt.close(fig)


def plot_overview(picked: list[dict], ids: np.ndarray, y: np.ndarray, prob: np.ndarray,
                  thresholds: np.ndarray, pred: np.ndarray, out: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6))
    fig.subplots_adjust(top=0.90, bottom=0.06, left=0.07, right=0.97, hspace=0.48, wspace=0.25)
    for ax, c in zip(axes.ravel(), picked):
        i = c["index"]
        ys = np.arange(len(LABELS))
        colors = ["#d95f02" if (pred[i, k] and not y[i, k]) else
                  "#c62828" if (y[i, k] and not pred[i, k]) else
                  "#2e7d32" if y[i, k] else "#90a4ae" for k in range(len(LABELS))]
        ax.barh(ys, prob[i], color=colors, height=0.6)
        for k, th in enumerate(thresholds):
            ax.plot([th, th], [k - 0.35, k + 0.35], color="#263238", linestyle="--", linewidth=1.0)
        ax.set_yticks(ys)
        ax.set_yticklabels(LABELS, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.02)
        ax.set_title(f"{c['case']} {c['title']} (ecg_id={ids[i]})\n"
                     f"真值 {label_str(y[i])} → 预测 {label_str(pred[i])}", fontsize=9)
        ax.grid(axis="x", color="#eeeeee", linewidth=0.5)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=145)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--thresholds", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "day8"))
    ap.add_argument("--fig-dir", default=str(ROOT / "results" / "figures"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    fig_dir = Path(args.fig_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    with np.load(args.pred) as d:
        ids, y, prob = d["ecg_id"].astype(np.int64), d["y"].astype(np.int64), d["prob"].astype(np.float32)
    with np.load(args.data) as d:
        x, x_ids = d["x"].astype(np.float32), d["ecg_id"].astype(np.int64)
    thresholds = np.load(args.thresholds).astype(np.float32)
    with open(args.ids, newline="", encoding="utf-8-sig") as f:
        ids_a = np.array([int(r["ecg_id"]) for r in csv.DictReader(f)], dtype=np.int64)
    assert np.array_equal(ids, ids_a) and np.array_equal(ids, x_ids), "预测/A ID 表/波形 ecg_id 不一致"
    assert x.shape[1:] == (12, 1000), f"波形形状异常 {x.shape}"

    pred_f = (prob >= thresholds).astype(np.int64)
    pred_05 = (prob >= 0.5).astype(np.int64)
    picked = pick_cases(y, prob, pred_f)

    # 两套口径逐类 FP/FN 统计
    breakdown = []
    for name, p in (("固定0.5", pred_05), ("冻结逐类", pred_f)):
        for k, lab in enumerate(LABELS):
            tp = int(((y[:, k] == 1) & (p[:, k] == 1)).sum())
            fp = int(((y[:, k] == 0) & (p[:, k] == 1)).sum())
            fn = int(((y[:, k] == 1) & (p[:, k] == 0)).sum())
            tn = int(((y[:, k] == 0) & (p[:, k] == 0)).sum())
            breakdown.append({"口径": name, "标签": lab, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                              "Recall": round(tp / (tp + fn), 6), "Precision": round(tp / (tp + fp), 6)})
    with open(out_dir / "error_breakdown.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(breakdown[0].keys()))
        w.writeheader()
        w.writerows(breakdown)

    rows = []
    for c in picked:
        i = c["index"]
        plot_case(c, ids, x, y, prob, thresholds, pred_f,
                  fig_dir / f"error_{c['case'].lower()}_{c['key'].lower()}.png")
        row = {
            "案例": c["case"], "重点方向": c["title"], "ecg_id": int(ids[i]), "A对照行": i,
            "真实标签": label_str(y[i]), "预测标签(冻结阈值)": label_str(pred_f[i]),
            "预测标签(固定0.5)": label_str(pred_05[i]),
            "错误类型": c["description"], "可能原因": c["cause"], "改进方向": c["improvement"],
            "候选数": c["candidates"],
        }
        for k, lab in enumerate(LABELS):
            row[f"prob_{lab}"] = round(float(prob[i, k]), 6)
            row[f"阈值_{lab}"] = round(float(thresholds[k]), 2)
            row[f"判定_{lab}"] = "TP" if y[i, k] and pred_f[i, k] else "FN" if y[i, k] else "FP" if pred_f[i, k] else "TN"
        rows.append(row)
    plot_overview(picked, ids, y, prob, thresholds, pred_f, fig_dir / "error_cases_overview.png")

    with open(out_dir / "error_cases.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {
        "n": int(len(y)),
        "frozen_thresholds": [float(v) for v in thresholds],
        "cases": [{k: v for k, v in c.items() if k != "description"} | {"ecg_id": int(ids[c["index"]])}
                  for c in picked],
        "breakdown": breakdown,
        "total_errors": {
            "固定0.5": {"FP": sum(r["FP"] for r in breakdown if r["口径"] == "固定0.5"),
                      "FN": sum(r["FN"] for r in breakdown if r["口径"] == "固定0.5")},
            "冻结逐类": {"FP": sum(r["FP"] for r in breakdown if r["口径"] == "冻结逐类"),
                       "FN": sum(r["FN"] for r in breakdown if r["口径"] == "冻结逐类")},
        },
    }
    (out_dir / "error_analysis.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== 六类错误案例 ===")
    for r in rows:
        print(f"{r['案例']} {r['重点方向']}: ecg_id={r['ecg_id']}  真值={r['真实标签']} → 预测={r['预测标签(冻结阈值)']}")
    print("\n=== 两套口径错误总数 ===")
    print(summary["total_errors"])
    print("\n=== 逐类 FP/FN ===")
    for r in breakdown:
        print(f"{r['口径']:<8} {r['标签']:<6} FP={r['FP']:<4} FN={r['FN']:<4} Recall={r['Recall']:.4f}")


if __name__ == "__main__":
    main()
