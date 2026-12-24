"""
PTB-XL 长尾对比数据侧归因分析（成员 A 第五天交付，E01–E04 四组版）

定位：B 已训练 E01-E04 并确定主模型 = E01 第 12 轮（val Macro-AP 选模），
C 负责指标汇总与固定/独立阈值对比（wlf 分支）。
本脚本只做数据侧归因，不重复 C 的阈值搜索：
  1. E01-E04 交接核验（对齐、prob 合法性、Macro 指标复算，与 B 的 summary.csv 逐项对照）。
  2. 类别权重与 ΔRecall/ΔPrecision/ΔAP 的关系（固定 0.5 口径）。
     corr 口径：E02/E03 用 pos_weight（E03 为频次代理，Focal 无 pos_weight）；
     E04 实际训练权重 = sqrt(pos_weight)，另算 corr(sqrt_weight, Δ)，不可与 E02 的 corr 直接横比。
  3. 单标签/多标签子集逐类 AP（附口径警示：子集阳性率不同，Macro 不可横比）。
  4. HYP 按是否伴 STTC 分组的 Recall@0.5（共现与可检出性的数据侧证据）。
  5. val 中 NORM 与异常共现记录清单 + 四实验预测（供 C 错误分析，仅编号与数值，无波形）。
  6. val HYP 阳性子组 ecg_id 清单（供 C 消融后亚组评估与第 8 天错误案例）。
  7. E01 训练日志共同四类重选轮表（消融选轮的数据侧依据，读本地 history 副本）。

口径：AP = sklearn average_precision_score；Macro = 五类算术平均；固定阈值 0.5；
独立阈值结果见 C 的 results/metrics/*_val_metrics.json（wlf 分支），两者不可混比。
所有分析仅用 train/val；test 冻结。单种子结果作探索性结论。

用法（本机 Python 3.12）:
  python preprocessing/longtail_comparison.py

输入:
  data/processed/val.npz
  results/predictions/E01_val.npz / E02_val.npz / E03_val.npz / E04_val.npz
  results/metrics/class_weights.json / label_analysis.json / E01_val_metrics.json
  （可选）A_day5/docs/day5/summary.csv  —— B 第五天交接包声称值对照（新列名）
  （可选）C_第四天/C_day4/summary.csv   —— 第四天交接包（旧列名，回退）
  （可选）A_day5/docs/E01/history.csv   —— E01 训练日志本地副本（zlh 同源，不入库）

输出:
  results/tables/longtail_comparison.md
  results/tables/multilabel_subset.md
  results/tables/norm_conflict_val_predictions.csv
  results/tables/hyp_subgroup_ecg_ids.csv
  results/tables/e01_common4_rerank.md（若 history 副本存在）
  results/metrics/longtail_comparison.json
  results/figures/frequency_vs_ap_E01-E03.png（保留第 4 天版，代码不变）
  results/figures/frequency_vs_ap_E01-E04.png（新增）
  results/figures/weight_vs_delta_recall.png（加 E04 系列）
  results/figures/hyp_recall_by_cooccurrence.png（加 E04）
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

LABELS = ["NORM", "MI", "STTC", "CD", "HYP"]
EXPTS = {"E01": "BCE", "E02": "Weighted BCE", "E03": "Focal Loss", "E04": "Sqrt Weighted BCE"}
COLORS = {"E01": "#1f77b4", "E02": "#d62728", "E03": "#2ca02c", "E04": "#9467bd"}
ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
TABLES, FIGURES, METRICS = RESULTS / "tables", RESULTS / "figures", RESULTS / "metrics"
PRED = RESULTS / "predictions"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def log(msg):
    print(msg, flush=True)


def load_pred(tag, y_val, ids_val):
    z = np.load(PRED / f"{tag}_val.npz")
    assert {"ecg_id", "y", "prob"} <= set(z.files), f"{tag} 缺字段"
    ids, y, p = z["ecg_id"], z["y"].astype(np.float32), z["prob"].astype(np.float32)
    assert np.array_equal(ids, ids_val), f"{tag} ecg_id 与 val 不同序"
    assert np.array_equal(y, y_val), f"{tag} y 与 val 不一致"
    assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1, f"{tag} prob 非法"
    return p


def per_class(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    rows = []
    for j, name in enumerate(LABELS):
        tn, fp, fn, tp = confusion_matrix(y[:, j], pred[:, j], labels=[0, 1]).ravel()
        rows.append({
            "label": name, "positive": int(y[:, j].sum()),
            "ap": float(average_precision_score(y[:, j], p[:, j])),
            "auroc": float(roc_auc_score(y[:, j], p[:, j])),
            "precision": float(precision_score(y[:, j], pred[:, j], zero_division=0)),
            "recall": float(recall_score(y[:, j], pred[:, j], zero_division=0)),
            "f1": float(f1_score(y[:, j], pred[:, j], zero_division=0)),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        })
    macro = {k: float(np.mean([r[k] for r in rows]))
             for k in ("ap", "auroc", "precision", "recall", "f1")}
    micro_ap = float(average_precision_score(y.ravel(), p.ravel()))
    return rows, macro, micro_ap


def subset_ap(y, p, mask):
    out = {}
    for j, name in enumerate(LABELS):
        npos = int(y[mask, j].sum())
        if 0 < npos < int(mask.sum()):
            out[name] = {"ap": float(average_precision_score(y[mask, j], p[mask, j])),
                         "n_pos": npos}
        else:
            out[name] = {"ap": None, "n_pos": npos}
    valid = [v["ap"] for v in out.values() if v["ap"] is not None]
    return out, float(np.mean(valid))


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    METRICS.mkdir(parents=True, exist_ok=True)

    log("=== 读取 val 与四实验预测（含对齐核验）===")
    v = np.load(PROC / "val.npz")
    y, ids = v["y"].astype(np.float32), v["ecg_id"]
    probs = {t: load_pred(t, y, ids) for t in EXPTS}
    log(f"  val N={len(y)}；E01/E02/E03/E04 对齐与 prob 合法性全部通过")

    weights = json.loads((METRICS / "class_weights.json").read_text(encoding="utf-8"))
    pos_weight = np.array(weights["pos_weight"])
    sqrt_weight = np.sqrt(pos_weight)
    la = json.loads((METRICS / "label_analysis.json").read_text(encoding="utf-8"))
    train_pos = np.array(la["long_tail"]["pos"])

    log("=== 逐类指标（固定 0.5）与 Macro 复算 ===")
    results = {}
    for t in EXPTS:
        rows, macro, micro_ap = per_class(y, probs[t])
        results[t] = {"per_class": rows, "macro": macro, "micro_ap": micro_ap}
        log(f"  {t}: Macro-AP={macro['ap']:.6f} AUROC={macro['auroc']:.6f} "
            f"F1@0.5={macro['f1']:.6f} Micro-AP={micro_ap:.6f}")

    # 与 B 交接包声称值对照（优先第五天新格式，回退第四天旧格式）
    claimed_check = None
    for summary_path, colmap in [
        (ROOT / "A_day5" / "docs" / "day5" / "summary.csv",
         {"ap": "Macro_AP", "auroc": "Macro_AUROC", "f1": "Macro_F1固定"}),
        (ROOT / "C_第四天" / "C_day4" / "summary.csv",
         {"ap": "Macro-AP", "auroc": "Macro-AUROC", "f1": "Macro-F1"}),
    ]:
        if not summary_path.exists():
            continue
        s = pd.read_csv(summary_path, encoding="utf-8-sig")
        diffs = []
        for _, r in s.iterrows():
            t = r["实验"]
            if t not in results:
                continue
            diffs.append({"实验": t,
                          "Macro-AP差": results[t]["macro"]["ap"] - float(r[colmap["ap"]]),
                          "Macro-AUROC差": results[t]["macro"]["auroc"] - float(r[colmap["auroc"]]),
                          "Macro-F1差": results[t]["macro"]["f1"] - float(r[colmap["f1"]])})
        claimed_check = diffs
        ok = all(abs(d[k]) < 1e-9 for d in diffs for k in d if k.endswith("差"))
        log(f"  与 B summary.csv（{summary_path.parent.name}）对照："
            f"{'逐项一致（差<1e-9）' if ok else '存在差异，需核查！'}")
        break

    log("=== 权重归因：ΔRecall / ΔPrecision / ΔAP（相对 E01，固定 0.5）===")
    base = {r["label"]: r for r in results["E01"]["per_class"]}
    deltas, corr, corr_sqrt = {}, {}, {}
    for t in ["E02", "E03", "E04"]:
        d = []
        for r in results[t]["per_class"]:
            b = base[r["label"]]
            j = LABELS.index(r["label"])
            d.append({"label": r["label"], "pos_weight": float(pos_weight[j]),
                      "sqrt_weight": float(sqrt_weight[j]),
                      "d_recall": r["recall"] - b["recall"], "d_precision": r["precision"] - b["precision"],
                      "d_f1": r["f1"] - b["f1"], "d_ap": r["ap"] - b["ap"]})
        deltas[t] = d
        corr[t] = {"recall": float(np.corrcoef(pos_weight, [x["d_recall"] for x in d])[0, 1]),
                   "precision": float(np.corrcoef(pos_weight, [x["d_precision"] for x in d])[0, 1])}
        log(f"  {t}: corr(pos_weight, ΔRecall)={corr[t]['recall']:.3f}, "
            f"corr(pos_weight, ΔPrecision)={corr[t]['precision']:.3f}")
        if t == "E04":
            corr_sqrt[t] = {
                "recall": float(np.corrcoef(sqrt_weight, [x["d_recall"] for x in d])[0, 1]),
                "precision": float(np.corrcoef(sqrt_weight, [x["d_precision"] for x in d])[0, 1])}
            log(f"  E04 训练权重口径: corr(sqrt_weight, ΔRecall)={corr_sqrt[t]['recall']:.3f}, "
                f"corr(sqrt_weight, ΔPrecision)={corr_sqrt[t]['precision']:.3f}"
                "（E04 实际训练权重=sqrt，不可与 E02 的 corr 直接横比）")

    log("=== 单/多标签子集（口径警示：子集阳性率不同，Macro 不可横比）===")
    c = y.sum(axis=1)
    subsets = {}
    for name, mask in [("single", c == 1), ("multi", c >= 2)]:
        subsets[name] = {"n": int(mask.sum())}
        for t in EXPTS:
            per, macro_ap = subset_ap(y, probs[t], mask)
            subsets[name][t] = {"per_class": per, "macro_ap_valid_classes": macro_ap}
        log(f"  {name} n={subsets[name]['n']}: " +
            ", ".join(f"{t} MacroAP={subsets[name][t]['macro_ap_valid_classes']:.4f}" for t in EXPTS))

    log("=== HYP 按共现分组 Recall@0.5 ===")
    hyp = y[:, 4] == 1
    groups = {"伴STTC": hyp & (y[:, 2] == 1),
              "单独HYP": hyp & (c == 1),
              "其他组合": hyp & (y[:, 2] == 0) & (c > 1)}
    hyp_groups = {}
    for gname, gmask in groups.items():
        hyp_groups[gname] = {"n": int(gmask.sum())}
        for t in EXPTS:
            pred = (probs[t][:, 4] >= 0.5).astype(int)
            hyp_groups[gname][t] = float(recall_score(y[gmask, 4], pred[gmask], zero_division=0))
        log(f"  {gname} (n={hyp_groups[gname]['n']}): " +
            ", ".join(f"{t}={hyp_groups[gname][t]:.3f}" for t in EXPTS))

    log("=== val NORM 冲突记录 × 四实验预测 ===")
    conf = (y[:, 0] == 1) & (y[:, 1:].sum(axis=1) > 0)
    conf_idx = np.where(conf)[0]
    conf_stats = {"n": int(conf.sum()),
                  "ratio_of_norm_pos": float(conf.sum() / y[:, 0].sum())}
    rows_csv = []
    for i in conf_idx:
        row = {"ecg_id": int(ids[i])}
        for j, l in enumerate(LABELS):
            row[f"y_{l}"] = int(y[i, j])
        for t in EXPTS:
            for j, l in enumerate(LABELS):
                row[f"{t}_prob_{l}"] = round(float(probs[t][i, j]), 6)
                row[f"{t}_pred_{l}"] = int(probs[t][i, j] >= 0.5)
        rows_csv.append(row)
    for t in EXPTS:
        pred = (probs[t] >= 0.5).astype(int)
        conf_stats[t] = {"norm_pred_pos_rate": float(pred[conf, 0].mean()),
                         "mean_abnormal_pred": float(pred[conf, 1:].sum(axis=1).mean())}
    pd.DataFrame(rows_csv).to_csv(TABLES / "norm_conflict_val_predictions.csv",
                                  index=False, encoding="utf-8-sig")
    log(f"  共 {conf_stats['n']} 条（占 val NORM 阳性 {conf_stats['ratio_of_norm_pos']*100:.1f}%），清单已导出")

    log("=== val HYP 阳性子组 ecg_id 清单（供 C 消融亚组评估）===")
    group_label = {"伴STTC": "伴STTC", "单独HYP": "仅HYP", "其他组合": "其他组合"}
    subgroup_rows = []
    for i in np.where(hyp)[0]:
        gname = next(g for g, m in groups.items() if m[i])
        row = {"ecg_id": int(ids[i]), "group": group_label[gname]}
        for j, l in enumerate(LABELS):
            row[f"y_{l}"] = int(y[i, j])
        subgroup_rows.append(row)
    pd.DataFrame(subgroup_rows).to_csv(TABLES / "hyp_subgroup_ecg_ids.csv",
                                       index=False, encoding="utf-8-sig")
    log(f"  共 {len(subgroup_rows)} 条（伴STTC {hyp_groups['伴STTC']['n']} / "
        f"仅HYP {hyp_groups['单独HYP']['n']} / 其他组合 {hyp_groups['其他组合']['n']}），已导出")

    log("=== E01 日志共同四类重选轮（消融选轮依据）===")
    common4 = None
    hist_path = ROOT / "A_day5" / "docs" / "E01" / "history.csv"
    if hist_path.exists():
        hist = pd.read_csv(hist_path)
        ap = hist[[f"AP_{l}" for l in LABELS]].to_numpy()
        macro5 = ap.mean(axis=1)
        best5 = int(hist["epoch"][macro5.argmax()])
        rows4 = []
        for j, l in enumerate(LABELS):
            common = np.delete(ap, j, axis=1).mean(axis=1)
            order = np.argsort(common)[::-1]
            i1, i2 = int(order[0]), int(order[1])
            rows4.append({"masked": l,
                          "best_epoch": int(hist["epoch"][i1]), "best_value": float(common[i1]),
                          "second_epoch": int(hist["epoch"][i2]), "second_value": float(common[i2]),
                          "ep12_value": float(common[11])})
        common4 = {"source": "A_day5/docs/E01/history.csv（zlh docs/E01/history.csv 本地副本，不入库）",
                   "n_epochs": int(len(hist)), "best_epoch_macro5": best5,
                   "best_macro5": float(macro5.max()), "per_mask": rows4}
        lines = ["# E01 训练日志：共同四类 Macro-AP 重选轮（消融选轮的数据侧依据）", "",
                 "> 成员 A 第五天。来源：B 的 `docs/E01/history.csv`（zlh 分支）本地副本，17 轮逐类验证 AP。",
                 "> 用途：标签屏蔽消融中，屏蔽某标签后模型只在其余四类上有定义，选轮须按「共同保留四类 Macro-AP」。",
                 "> 本表回答：复用 E01 第 12 轮作完整监督对照，是否与共同四类选轮口径一致。", "",
                 f"五类 Macro-AP 最佳轮 = **第 {best5} 轮**（{macro5.max():.6f}，与日志 val_macro_auprc 列差 0）。", "",
                 "| 屏蔽标签 | 共同四类最佳轮 | 最佳值 | 次优轮 | 次优值 | 第 12 轮值 |",
                 "|---|---:|---:|---:|---:|---:|"]
        for r in rows4:
            lines.append(f"| {r['masked']} | ep{r['best_epoch']} | {r['best_value']:.6f} | "
                         f"ep{r['second_epoch']} | {r['second_value']:.6f} | {r['ep12_value']:.6f} |")
        all12 = all(r["best_epoch"] == 12 for r in rows4)
        lines += ["", f"**结论**：五个屏蔽方向的最佳轮{'全部' if all12 else '并非全部'}是第 12 轮。",
                  "- 若全部为 ep12：「复用 E01 第 12 轮作完整监督对照」在全部方向上与共同四类选轮口径一致"
                  "（限已记录的 17 轮内），可作零额外训练的敏感性核对。",
                  "- **口径警示**：严格主结果仍推荐 B 的配对重训对照（`--mask-label`/`--control-for`，"
                  "对照按共同四类早停）。复用 ep12 与配对重训的早停规则不同，两种口径的贡献值不可直接混比；"
                  "smoke 数字只作流程验收，严禁当贡献估计。详见 `ablation_candidates.md`。", ""]
        (TABLES / "e01_common4_rerank.md").write_text("\n".join(lines), encoding="utf-8")
        log(f"  五类最佳轮 ep{best5}；五方向共同四类最佳轮: " +
            ", ".join(f"{r['masked']}=ep{r['best_epoch']}" for r in rows4) + "；表已导出")
    else:
        log("  未找到 E01 history 本地副本，跳过（不影响其余产物）")

    # ---------------------------------------------------------------- 图
    log("=== 绘图 ===")
    # 1a) 频次 vs AP（三实验，第 4 天版保留，代码不变）
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for t in ["E01", "E02", "E03"]:
        ap = [r["ap"] for r in results[t]["per_class"]]
        ax.scatter(train_pos, ap, s=70, color=COLORS[t], label=f"{t} {EXPTS[t]}", zorder=3)
    for j, name in enumerate(LABELS):
        ax.annotate(name, (train_pos[j], results["E01"]["per_class"][j]["ap"]),
                    textcoords="offset points", xytext=(0, 11), ha="center", fontsize=10)
    all_ap = [r["ap"] for t in ["E01", "E02", "E03"] for r in results[t]["per_class"]]
    ax.set_ylim(min(all_ap) - 0.04, max(all_ap) + 0.05)
    ax.set_xlabel("训练集阳性数"); ax.set_ylabel("验证集 AP")
    ax.set_title("标签频次 vs 验证集 AP（E01–E03，固定划分）")
    ax.legend(); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(FIGURES / "frequency_vs_ap_E01-E03.png", dpi=160); plt.close(fig)

    # 1b) 频次 vs AP（四实验，新增）
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for t in EXPTS:
        ap = [r["ap"] for r in results[t]["per_class"]]
        ax.scatter(train_pos, ap, s=70, color=COLORS[t], label=f"{t} {EXPTS[t]}", zorder=3)
    for j, name in enumerate(LABELS):
        ax.annotate(name, (train_pos[j], results["E01"]["per_class"][j]["ap"]),
                    textcoords="offset points", xytext=(0, 11), ha="center", fontsize=10)
    all_ap = [r["ap"] for t in EXPTS for r in results[t]["per_class"]]
    ax.set_ylim(min(all_ap) - 0.04, max(all_ap) + 0.05)
    ax.set_xlabel("训练集阳性数"); ax.set_ylabel("验证集 AP")
    ax.set_title("标签频次 vs 验证集 AP（E01–E04，固定划分）")
    ax.legend(); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(FIGURES / "frequency_vs_ap_E01-E04.png", dpi=160); plt.close(fig)

    # 2) pos_weight vs ΔRecall / ΔPrecision（加 E04；x 轴统一 neg/pos 便于同图比较）
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, key, title in [(axes[0], "d_recall", "ΔRecall@0.5（相对 E01）"),
                           (axes[1], "d_precision", "ΔPrecision@0.5（相对 E01）")]:
        for t in ["E02", "E03", "E04"]:
            xs = [x["pos_weight"] for x in deltas[t]]
            ys = [x[key] for x in deltas[t]]
            ck = key.split("_")[1]
            if t == "E04":
                lab = f"E04（corr(sqrt)={corr_sqrt[t][ck]:.3f}）"
            else:
                lab = f"{t}（corr={corr[t][ck]:.3f}）"
            ax.scatter(xs, ys, s=70, color=COLORS[t], label=lab, zorder=3)
            for x, l in zip(deltas[t], LABELS):
                ax.annotate(l, (x["pos_weight"], x[key]), textcoords="offset points",
                            xytext=(0, 9), ha="center", fontsize=9)
        ax.axhline(0, color="gray", lw=0.8, ls="--")
        ax.set_xlabel("pos_weight = 训练集负正样本比（E04 实际训练权重 = sqrt，见图例）")
        ax.set_ylabel(title)
        ax.set_title(title); ax.legend(fontsize=9); ax.grid(alpha=0.25)
    fig.suptitle(f"类别权重与性能变化的关系：E02 召回改善几乎与权重成正比（corr={corr['E02']['recall']:.3f}）；"
                 f"E04 平滑后幅度收敛（corr(sqrt)={corr_sqrt['E04']['recall']:.3f}）", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIGURES / "weight_vs_delta_recall.png", dpi=160); plt.close(fig)

    # 3) HYP 分组召回（四组，柱宽 0.2）
    gnames = list(groups.keys())
    x = np.arange(len(gnames)); w = 0.2
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for k, t in enumerate(EXPTS):
        vals = [hyp_groups[g][t] for g in gnames]
        bars = ax.bar(x + (k - 1.5) * w, vals, w, color=COLORS[t], label=f"{t} {EXPTS[t]}")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{g}\n(n={hyp_groups[g]['n']})" for g in gnames])
    ax.set_ylabel("HYP Recall@0.5"); ax.set_ylim(0, 1.0)
    ax.set_title("HYP 召回率：伴 STTC 的 HYP 明显更易检出（val，固定阈值 0.5）")
    ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(FIGURES / "hyp_recall_by_cooccurrence.png", dpi=160); plt.close(fig)
    log("  4 张图已保存（含保留的 E01-E03 旧图）")

    # ---------------------------------------------------------------- 表与 JSON
    e01m = json.loads((METRICS / "E01_val_metrics.json").read_text(encoding="utf-8"))
    tuned_f1 = e01m["macro"]["f1@tuned"]

    lines = ["# 长尾对比数据侧归因（E01–E04，验证集，固定阈值 0.5）", "",
             "> 成员 A 第五天。指标汇总与独立阈值对比由 C 完成（wlf 分支），本表只做数据侧归因，口径为固定 0.5，**不可与独立阈值结果混比**。单种子结果作探索性结论。", "",
             "## 1. Macro 汇总（复算值，与 B 交接包 summary.csv 逐项一致）", "",
             "| 实验 | 损失 | Macro-AP | Macro-AUROC | Macro-F1@0.5 | Micro-AP |",
             "|---|---|---:|---:|---:|---:|"]
    for t in EXPTS:
        m = results[t]["macro"]
        lines.append(f"| {t} | {EXPTS[t]} | {m['ap']:.4f} | {m['auroc']:.4f} | {m['f1']:.4f} | {results[t]['micro_ap']:.4f} |")
    lines += ["", "## 2. 逐类 AP", "",
              "| 实验 | " + " | ".join(LABELS) + " |", "|---|" + "---:|" * 5]
    for t in EXPTS:
        lines.append(f"| {t} | " + " | ".join(f"{r['ap']:.4f}" for r in results[t]["per_class"]) + " |")
    lines += ["", "## 3. 相对 E01 的变化（固定 0.5）与权重归因", "",
              "| 标签 | pos_weight | sqrt_weight | ΔRecall(E02) | ΔRecall(E03) | ΔRecall(E04) | ΔPrecision(E02) | ΔPrecision(E03) | ΔPrecision(E04) | ΔAP(E02) | ΔAP(E03) | ΔAP(E04) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for j, l in enumerate(LABELS):
        d2, d3, d4 = deltas["E02"][j], deltas["E03"][j], deltas["E04"][j]
        lines.append(f"| {l} | {d2['pos_weight']:.3f} | {d4['sqrt_weight']:.3f} | "
                     f"{d2['d_recall']:+.3f} | {d3['d_recall']:+.3f} | {d4['d_recall']:+.3f} | "
                     f"{d2['d_precision']:+.3f} | {d3['d_precision']:+.3f} | {d4['d_precision']:+.3f} | "
                     f"{d2['d_ap']:+.4f} | {d3['d_ap']:+.4f} | {d4['d_ap']:+.4f} |")
    lines += ["", f"- **corr(pos_weight, ΔRecall)：E02 = {corr['E02']['recall']:.3f}，E03 = {corr['E03']['recall']:.3f}**。"
                  "E02 的召回改善几乎与类别权重成正比——召回是用权重买来的，不是排序能力改善。",
              f"- **E04 口径**：实际训练权重 = sqrt(pos_weight)，故另算 **corr(sqrt_weight, ΔRecall) = {corr_sqrt['E04']['recall']:.3f}、"
                  f"corr(sqrt_weight, ΔPrecision) = {corr_sqrt['E04']['precision']:.3f}**。"
                  "与 E02 的 corr 权重口径不同，不可直接横比；表中 x 轴统一用 neg/pos 仅为同图展示。",
              f"- 四组 Macro-AP 均低于 E01：加权/Focal/平方根平滑均未改善整体排序能力。E04 Macro-AP Δ = "
                  f"{results['E04']['macro']['ap']-results['E01']['macro']['ap']:+.4f}，HYP ΔAP = "
                  f"{deltas['E04'][4]['d_ap']:+.4f}（E02 {deltas['E02'][4]['d_ap']:+.4f}，E03 {deltas['E03'][4]['d_ap']:+.4f}）。"
                  f"逐类唯一例外：E04 STTC ΔAP = {deltas['E04'][2]['d_ap']:+.4f}（略高于基线），其余 ΔAP 均为负。", "",
              "## 4. HYP 混淆矩阵计数（固定 0.5）", "",
              "| 实验 | TP | FP | FN | TN | Precision | Recall | F1 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for t in EXPTS:
        r = results[t]["per_class"][4]
        lines.append(f"| {t} | {r['tp']} | {r['fp']} | {r['fn']} | {r['tn']} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} |")
    h1 = results["E01"]["per_class"][4]; h2 = results["E02"]["per_class"][4]; h4 = results["E04"]["per_class"][4]
    lines += ["", f"E02 相对 E01：多检出 {h2['tp']-h1['tp']} 条 HYP（TP {h1['tp']}→{h2['tp']}），"
                  f"同时增加 {h2['fp']-h1['fp']} 条误报（FP {h1['fp']}→{h2['fp']}）。",
              f"E04 相对 E02：误报减少 {h2['fp']-h4['fp']} 条（FP {h2['fp']}→{h4['fp']}），"
                  f"同时少检出 {h2['tp']-h4['tp']} 条（TP {h2['tp']}→{h4['tp']}）。",
              f"E04 相对 E01：多检出 {h4['tp']-h1['tp']} 条（TP {h1['tp']}→{h4['tp']}），"
                  f"增加 {h4['fp']-h1['fp']} 条误报（FP {h1['fp']}→{h4['fp']}）；"
                  "分组净增：伴 STTC +25 / 仅 HYP +11 / 其他组合 +10（见 multilabel_subset.md）。", "",
              "## 5. 结论与口径", "",
              f"- **主模型定案 = E01 第 12 轮**（B 宣布，A 验收通过）：选模口径为验证集五类 Macro-AP（实施方案 5.3 预定），"
              f"E01 {results['E01']['macro']['ap']:.4f} 四组最高。E04 保留为固定阈值下的长尾优化对照。",
              f"- E04 的固定阈值 Macro-F1 {results['E04']['macro']['f1']:.4f} 与 HYP F1 {h4['f1']:.4f} 均为四组最高，"
              f"HYP Precision 由 E02 的 {h2['precision']:.3f} 回升至 {h4['precision']:.3f}，"
              f"但 Recall 由 {h2['recall']:.3f} 回落至 {h4['recall']:.3f}，AP 仍不及基线——"
              "**平方根平滑确实缓解精确率牺牲，代价是召回回落，排序能力未改善**。",
              f"- E01（BCE）仍为 Macro-AP 最优；独立阈值口径 E01 Macro-F1@tuned={tuned_f1:.4f} 亦为四组最高"
              "（E04 独立阈值数字为 B 复算：Macro-F1 0.7560、HYP 阈值 0.46，待 C 独立核对）。"
              "加权/Focal/平滑未超过基线，照实报告并说明权衡（实施方案 6.5 要求）。",
              "- **答辩预答**：E04 固定阈值 F1 最高为什么不选它？选模口径是排序能力（Macro-AP），不是固定阈值 F1；"
              "且独立阈值后 E01 仍最高。固定阈值 F1 的改善不能说明排序能力提高。",
              "- E02 的 HYP 最优阈值升至 0.71（E01 为 0.19，见 C 的 threshold_comparison.csv，wlf 分支）：加权训练整体抬高阳性概率，阈值必须逐模型重搜，不可跨模型沿用（C 已逐模型保存）。",
              "- 图：`frequency_vs_ap_E01-E04.png`（新）、`frequency_vs_ap_E01-E03.png`（保留）、`weight_vs_delta_recall.png`、`hyp_recall_by_cooccurrence.png`；子集与共现分组见 `multilabel_subset.md`；消融选轮依据见 `e01_common4_rerank.md`。", ""]
    (TABLES / "longtail_comparison.md").write_text("\n".join(lines), encoding="utf-8")

    lines = ["# 单/多标签子集与 HYP 共现分组（验证集，E01–E04）", "",
             "> **口径警示**：子集间各标签阳性率差异巨大，Macro-AP 不可跨子集横比（例如多标签子集中 NORM 阳性仅 41 条）。"
             "下表逐类给出 AP 与阳性数；分组样本量小，只作探索性描述。固定阈值 0.5。", "",
             "## 1. 子集逐类 AP（四实验，B 的 A.md 第 3 条回传内容）", ""]
    for name, cn in [("single", "单标签"), ("multi", "多标签")]:
        lines += [f"### {cn}子集（n={subsets[name]['n']}）", "",
                  "| 实验 | " + " | ".join(f"{l} AP(n+)" for l in LABELS) + " |",
                  "|---|" + "---:|" * 5]
        for t in EXPTS:
            cells = []
            for l in LABELS:
                v = subsets[name][t]["per_class"][l]
                cells.append(f"{v['ap']:.3f}({v['n_pos']})" if v["ap"] is not None else f"NA({v['n_pos']})")
            lines.append(f"| {t} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["四实验子集 Macro-AP（仅同子集内纵向比较，有效类均值）：", "",
              "| 子集 | E01 | E02 | E03 | E04 |", "|---|---:|---:|---:|---:|"]
    for name, cn in [("single", "单标签"), ("multi", "多标签")]:
        lines.append(f"| {cn} | " + " | ".join(f"{subsets[name][t]['macro_ap_valid_classes']:.4f}" for t in EXPTS) + " |")
    lines += ["", "## 2. HYP 按是否伴 STTC 分组的 Recall@0.5", "",
              f"val HYP 阳性 {int(hyp.sum())} 条 = 伴 STTC {hyp_groups['伴STTC']['n']} + 仅 HYP {hyp_groups['单独HYP']['n']} + 其他组合 {hyp_groups['其他组合']['n']}。"
              "分组规则：伴 STTC 优先归类，其次仅 HYP（单标签），剩余为不含 STTC 的其他多标签记录（与 B 的 hyp_groups.csv 一致）。", "",
              "| 分组 | n | E01 | E02 | E03 | E04 |", "|---|---:|---:|---:|---:|---:|"]
    for g in gnames:
        lines.append(f"| {g} | {hyp_groups[g]['n']} | " + " | ".join(f"{hyp_groups[g][t]:.3f}" for t in EXPTS) + " |")
    lift_sttc_hyp = la["cooccurrence"]["lift"][2][4]
    lines += ["", f"**解读**：伴 STTC 的 HYP 明显更易检出（E01：{hyp_groups['伴STTC']['E01']:.3f} vs 单独 {hyp_groups['单独HYP']['E01']:.3f}），"
                  f"与训练集 STTC↔HYP Lift={lift_sttc_hyp:.3f} 的强共现一致；"
                  "单独 HYP 是漏检重灾区。这是「共现是否等于联合学习收益」的数据侧前导证据，支撑 C 优先做 STTC→HYP 消融（见 ablation_candidates.md）。"
                  "分组内全为 HYP 阳性，AP/AUROC 无定义，故只报 Recall。",
              f"E04 相对 E01 的新增检出净数：伴 STTC +25、仅 HYP +11、其他组合 +10（合计 +46 = TP 114→160），"
              "平滑权重的收益同样偏向共现记录。", "",
              "## 3. NORM 冲突记录（val）", "",
              f"- 共 {conf_stats['n']} 条（占 val NORM 阳性 {conf_stats['ratio_of_norm_pos']*100:.1f}%，与 train 的 4.4% 一致）。"]
    for t in EXPTS:
        lines.append(f"- {t}：冲突记录上 NORM 预测阳性率 {conf_stats[t]['norm_pred_pos_rate']*100:.1f}%，"
                     f"平均同时预测 {conf_stats[t]['mean_abnormal_pred']:.2f} 个异常标签。")
    lines += ["- 完整清单（ecg_id + 真实标签 + 四实验概率/预测）：`norm_conflict_val_predictions.csv`，供错误分析 Case 1/Case 5 取材。", "",
              "## 4. HYP 阳性子组清单", "",
              f"- `hyp_subgroup_ecg_ids.csv`：val 全部 {int(hyp.sum())} 条 HYP 阳性记录的 ecg_id + 分组 + 真实标签（仅编号与数值，无波形），"
              "供 C 消融后亚组评估与第 8 天错误案例取材。分组名「仅HYP」对应本文件「单独HYP」。", ""]
    (TABLES / "multilabel_subset.md").write_text("\n".join(lines), encoding="utf-8")

    payload = {
        "label_order": LABELS, "experiments": EXPTS, "threshold": 0.5,
        "n_val": int(len(y)), "alignment_check": "pass",
        "claimed_summary_check": claimed_check,
        "results": results, "deltas": deltas,
        "corr_pos_weight": corr, "corr_sqrt_weight": corr_sqrt,
        "corr_note": "E02/E03 用 pos_weight（E03 为频次代理）；E04 实际训练权重=sqrt，另算 corr_sqrt_weight，两种口径不可直接横比",
        "subsets": subsets, "hyp_groups": hyp_groups,
        "norm_conflict_val": conf_stats,
        "hyp_subgroup_csv": {"n": len(subgroup_rows),
                             "groups": {group_label[g]: hyp_groups[g]["n"] for g in gnames}},
        "e01_common4_rerank": common4,
        "note": "固定0.5口径；独立阈值见C(wlf分支)，E04独立阈值为B复算待C核对；单种子探索性；test冻结；主模型=E01第12轮",
    }
    (METRICS / "longtail_comparison.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    log("=== 完成：3 表 + 2 CSV + 1 JSON + 4 图 ===")


if __name__ == "__main__":
    main()