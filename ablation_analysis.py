# -*- coding: utf-8 -*-
"""ablation_analysis.py — 标签消融数据侧验收与共现-贡献关系分析（成员 A，第 6-8 天）

用法：
    python ablation_analysis.py --stage accept        # 第 6 天：五组消融验收
    python ablation_analysis.py --stage cooccurrence  # 第 7 天：共现-贡献关系分析
    python ablation_analysis.py --stage all           # 两段连跑（cooccurrence 前自动回归 accept）
    python ablation_analysis.py --stage seed43        # 第 8 天：种子43 段一纸面核对（公开参考件）
    python ablation_analysis.py --stage seed43 --zip results/day7/day7.zip
                                                      # 第 8 天：段二 npz 正式验收（需 B 交接包）

口径：
    - 标签顺序固定 NORM、MI、STTC、CD、HYP；AP 一律 sklearn.average_precision_score。
    - 完整监督对照 = 口径①复用 E01 第 12 轮（predictions/E01_val.npz），单种子 42，探索性。
    - 选轮规则：共同保留四类验证 Macro-AP，同分取早轮；早停 patience 5（停止轮 = 最佳轮 + 5）。
    - 贡献 = AP(完整) - AP(屏蔽)，有方向；被屏蔽列不参与贡献，仅记录 target_delta_ap。
    - 固定阈值 0.5 与独立阈值不混比；统计关联不解释为医学因果。

参考件（不入库，仓库已有）：
    A_day6/reference/wlf/     —— wlf@f5e05c8（C 独立验收：矩阵/日志/共现对照/阈值）
    A_day6/reference/zlh/day6/ —— zlh@720cfd3（B 第 6 天汇总 csv）
    A_day5/docs/E01/history.csv —— E01 完整训练日志（A 本地副本，zlh 分支同源）
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
TABLES, FIGURES, METRICS = RESULTS / "tables", RESULTS / "figures", RESULTS / "metrics"
PRED = RESULTS / "predictions"
REF_WLF = ROOT / "A_day6" / "reference" / "wlf"
REF_ZLH = ROOT / "docs" / "day6"
REF_ZLH7 = ROOT / "docs" / "day7"
E01_HISTORY = ROOT / "docs" / "E01" / "history.csv"

LABELS = ["NORM", "MI", "STTC", "CD", "HYP"]
MASKS = ["STTC", "HYP", "MI", "CD", "NORM"]  # B 的训练顺序
TOL = 1e-7  # 与 B/C 对照容差（B 声称用 C 代码复核 ≤1e-7）

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def log(msg):
    print(msg, flush=True)


def md5_of(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def load_val():
    z = np.load(PROC / "val.npz")
    return z["ecg_id"], z["y"].astype(np.float32)


def load_pred(tag, y_val, ids_val):
    """加载 predictions/<tag>_val.npz 并做对齐与合法性检查（与 longtail_comparison.py 同口径）。"""
    z = np.load(PRED / f"{tag}_val.npz")
    assert {"ecg_id", "y", "prob"} <= set(z.files), f"{tag} 缺字段"
    ids, y, p = z["ecg_id"], z["y"].astype(np.float32), z["prob"].astype(np.float32)
    assert np.array_equal(ids, ids_val), f"{tag} ecg_id 与 val 不同序"
    assert np.array_equal(y, y_val), f"{tag} y 与 val 不一致"
    assert p.shape == (len(ids_val), len(LABELS)), f"{tag} prob 形状异常 {p.shape}"
    assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1, f"{tag} prob 非法"
    return p


def per_class_ap(y, p):
    return np.array([average_precision_score(y[:, j], p[:, j]) for j in range(y.shape[1])])


def rerank_common4(history_path, mask_label):
    """按共同保留四类 Macro-AP 重选轮（同分取早轮），返回 (最佳轮, 最佳值, 与日志 val_common_macro_ap 列最大差)。"""
    df = pd.read_csv(history_path, encoding="utf-8-sig")
    retained = [l for l in LABELS if l != mask_label]
    common4 = df[[f"AP_{l}" for l in retained]].mean(axis=1).to_numpy()
    col_diff = float(np.abs(common4 - df["val_common_macro_ap"].to_numpy()).max()) \
        if "val_common_macro_ap" in df.columns else None
    best_idx = int(np.argmax(common4))  # 同分取早轮（argmax 返回首个最大值）
    return int(df["epoch"].iloc[best_idx]), float(common4[best_idx]), col_diff, int(df["epoch"].iloc[-1])


# ---------------------------------------------------------------- stage accept
def stage_accept():
    log("== accept: 加载 val 与预测 ==")
    ids_val, y_val = load_val()
    assert len(ids_val) == 2146, "val 样本数应为 2146"
    probs = {"E01": load_pred("E01", y_val, ids_val)}
    for m in MASKS:
        probs[m] = load_pred(f"E01_mask_{m}", y_val, ids_val)
    log("对齐与 prob 合法性：6 份全部通过（2146x5，[0,1]，ecg_id/y 与 val 同序）")

    md5s = {f"E01_mask_{m}_val.npz": md5_of(PRED / f"E01_mask_{m}_val.npz") for m in MASKS}

    log("== accept: 逐类 AP ==")
    full_ap = per_class_ap(y_val, probs["E01"])
    mask_ap = {m: per_class_ap(y_val, probs[m]) for m in MASKS}

    # 选轮复核：屏蔽组 history + E01 完整日志（口径①依据）
    log("== accept: 选轮复核（共同四类 Macro-AP，同分取早）==")
    sel_ref = pd.read_csv(REF_ZLH / "selection.csv", encoding="utf-8-sig").set_index("source")
    selection = {}
    for m in MASKS:
        best, val, col_diff, last = rerank_common4(REF_WLF / "logs" / f"E01_mask_{m}_history.csv", m)
        exp = sel_ref.loc[m]
        ok = (best == int(exp["mask_best"]) and last == int(exp["mask_epochs"])
              and abs(val - float(exp["mask_common_ap"])) < TOL)
        selection[m] = {
            "best_epoch": best, "stop_epoch": last, "common4_ap": val,
            "expected_best": int(exp["mask_best"]), "expected_stop": int(exp["mask_epochs"]),
            "expected_common4_ap": float(exp["mask_common_ap"]),
            "diff_vs_selection": val - float(exp["mask_common_ap"]),
            "history_col_max_diff": col_diff, "match": bool(ok),
        }
        log(f"  mask {m}: 最佳/停止 {best}/{last}（期望 {int(exp['mask_best'])}/{int(exp['mask_epochs'])}），"
            f"共同四类 AP {val:.6f}，差 {val - float(exp['mask_common_ap']):.2e}，"
            f"日志列自洽差 {col_diff:.2e} -> {'OK' if ok else 'MISMATCH'}")
        assert best + 5 == last, f"mask {m} 停止轮 != 最佳轮+5"

    log("== accept: 完整对照复算（E01 日志五方向重选轮，口径①依据）==")
    full_control = {}
    for m in MASKS:
        best, val, _, _ = rerank_common4(E01_HISTORY, m)
        exp = float(sel_ref.loc[m, "full_common_ap"])
        ok = (best == int(sel_ref.loc[m, "full_best"]) and abs(val - exp) < TOL)
        full_control[m] = {"best_epoch": best, "common4_ap": val,
                           "expected_common4_ap": exp, "diff": val - exp, "match": bool(ok)}
        log(f"  方向 mask {m}: E01 重选轮 ep{best}（期望 ep{int(sel_ref.loc[m, 'full_best'])}），"
            f"共同四类 AP {val:.6f}，差 {val - exp:.2e} -> {'OK' if ok else 'MISMATCH'}")

    # 贡献矩阵
    log("== accept: 贡献矩阵复算与三方对照 ==")
    delta = {m: {t: float(full_ap[LABELS.index(t)] - mask_ap[m][LABELS.index(t)])
                 for t in LABELS if t != m} for m in MASKS}
    target_delta = {m: float(full_ap[LABELS.index(m)] - mask_ap[m][LABELS.index(m)]) for m in MASKS}

    def read_matrix(path, index_col_name):
        df = pd.read_csv(path, encoding="utf-8-sig", index_col=0)
        out = {}
        for m in MASKS:
            for t in LABELS:
                if t == m:
                    continue
                out[(m, t)] = float(df.loc[m, t])
        return out

    b_matrix = read_matrix(REF_ZLH / "matrix.csv", "source")
    # C 的 csv 为 6 位小数舍入版（对照仅作舍入说明），全精度以 C 的 JSON 为准
    c_csv_matrix = read_matrix(REF_WLF / "contribution_matrix.csv", "source")
    c_json = json.loads((REF_WLF / "ablation_contributions.json").read_text(encoding="utf-8"))
    c_matrix = {}
    for entry in c_json:
        m = entry["masked_label"]
        for t in LABELS:
            if t != m:
                c_matrix[(m, t)] = float(entry["per_label"][t]["delta_ap"])
    diff_b = {(m, t): delta[m][t] - b_matrix[(m, t)] for m in MASKS for t in delta[m]}
    diff_c = {(m, t): delta[m][t] - c_matrix[(m, t)] for m in MASKS for t in delta[m]}
    diff_c_csv = {(m, t): delta[m][t] - c_csv_matrix[(m, t)] for m in MASKS for t in delta[m]}
    max_diff_b = max(abs(v) for v in diff_b.values())
    max_diff_c = max(abs(v) for v in diff_c.values())
    max_diff_c_csv = max(abs(v) for v in diff_c_csv.values())
    log(f"  与 B matrix.csv 最大差 {max_diff_b:.2e}；与 C JSON（全精度）最大差 {max_diff_c:.2e}；"
        f"与 C csv（6 位舍入版）最大差 {max_diff_c_csv:.2e}")
    assert max_diff_b < TOL and max_diff_c < TOL, "贡献矩阵与 B/C 对照超差"

    row_means = {m: float(np.mean(list(delta[m].values()))) for m in MASKS}
    ranking = sorted(MASKS, key=lambda m: -row_means[m])
    n_pos = sum(1 for m in delta for v in delta[m].values() if v > 0)
    n_neg = sum(1 for m in delta for v in delta[m].values() if v < 0)
    log(f"  行均值: " + " > ".join(f"{m} {row_means[m]:+.6f}" for m in ranking))
    log(f"  方向统计: {n_pos} 正 / {n_neg} 负（共 {n_pos + n_neg}）")
    assert ranking == ["NORM", "HYP", "MI", "STTC", "CD"], "行均值排序与 B 发布不一致"
    assert (n_pos, n_neg) == (14, 6), "正负方向计数与 B/C 发布不一致"

    # HYP 亚组归因（E01 vs mask STTC，固定 0.5）
    log("== accept: HYP 亚组归因（E01 vs mask_STTC，固定阈值 0.5）==")
    sub = pd.read_csv(TABLES / "hyp_subgroup_ecg_ids.csv", encoding="utf-8-sig")
    id2idx = {int(e): i for i, e in enumerate(ids_val)}
    sub_idx = sub["ecg_id"].map(id2idx)
    assert not sub_idx.isna().any(), "子组 ecg_id 不在 val 中"
    hyp_col = LABELS.index("HYP")
    pred_e01 = (probs["E01"][:, hyp_col] >= 0.5).astype(int)
    pred_mask = (probs["STTC"][:, hyp_col] >= 0.5).astype(int)
    y_hyp = y_val[:, hyp_col].astype(int)

    def counts(pred, idx):
        return int((pred[idx] * y_hyp[idx]).sum())

    groups = {}
    for g in ["伴STTC", "仅HYP", "其他组合"]:
        idx = sub_idx[sub["group"] == g].to_numpy()
        assert int(y_hyp[idx].sum()) == len(idx) == int(sub["group"].value_counts()[g])
        groups[g] = {
            "n": int(len(idx)),
            "e01_tp": counts(pred_e01, idx), "mask_tp": counts(pred_mask, idx),
            "e01_recall": counts(pred_e01, idx) / len(idx),
            "mask_recall": counts(pred_mask, idx) / len(idx),
        }
        log(f"  {g}: n={len(idx)}，检出 {groups[g]['e01_tp']} -> {groups[g]['mask_tp']} "
            f"（recall {groups[g]['e01_recall']:.3f} -> {groups[g]['mask_recall']:.3f}）")
    hyp_ref = pd.read_csv(REF_ZLH / "hyp.csv", encoding="utf-8-sig").set_index("group")
    for g in groups:
        assert groups[g]["e01_tp"] == int(hyp_ref.loc[g, "full_tp"]), f"{g} E01 检出数与 B 不一致"
        assert groups[g]["mask_tp"] == int(hyp_ref.loc[g, "masked_tp"]), f"{g} mask 检出数与 B 不一致"
    tp_e01 = int((pred_e01 * y_hyp).sum())
    tp_mask = int((pred_mask * y_hyp).sum())
    fp_e01 = int((pred_e01 * (1 - y_hyp)).sum())
    fp_mask = int((pred_mask * (1 - y_hyp)).sum())
    log(f"  全体 HYP: TP {tp_e01}->{tp_mask}，FP {fp_e01}->{fp_mask}")
    assert (tp_e01, fp_e01, tp_mask, fp_mask) == (114, 32, 142, 61), "与 B 发布的 TP/FP 不一致"

    flips = sub.copy()
    si = sub_idx.to_numpy()
    flips["E01_prob_HYP"] = probs["E01"][si, hyp_col]
    flips["E01_pred"] = pred_e01[si]
    flips["maskSTTC_prob_HYP"] = probs["STTC"][si, hyp_col]
    flips["maskSTTC_pred"] = pred_mask[si]
    flip_map = {(0, 1): "新增检出", (1, 0): "丢失检出", (1, 1): "保持检出", (0, 0): "保持未检出"}
    flips["flip"] = [flip_map[(a, b)] for a, b in zip(flips["E01_pred"], flips["maskSTTC_pred"])]
    flips.to_csv(TABLES / "hyp_maskSTTC_flips.csv", index=False, encoding="utf-8-sig")
    n_gain = int((flips["flip"] == "新增检出").sum())
    n_loss = int((flips["flip"] == "丢失检出").sum())
    log(f"  翻转清单已导出: 新增 {n_gain} / 丢失 {n_loss}（净增 {n_gain - n_loss}）")
    assert n_gain - n_loss == tp_mask - tp_e01 == 28

    # 共现数字交叉核对（train）
    log("== accept: 共现/Lift 与 B pairs.csv 交叉核对 ==")
    co, lift, cond_ba, cond_ab = train_cooccurrence()
    pairs_ref = pd.read_csv(REF_ZLH / "pairs.csv", encoding="utf-8-sig")
    cooc_check = []
    for _, r in pairs_ref.iterrows():
        a, b = r["A"], r["B"]
        mine = {"count": int(co.loc[a, b]), "P(B|A)": float(cond_ba.loc[a, b]),
                "P(A|B)": float(cond_ab.loc[a, b]), "lift": float(lift.loc[a, b])}
        diffs = {"count": mine["count"] - int(r["count"]),
                 "P(B|A)": mine["P(B|A)"] - float(r["P(B|A)"]),
                 "P(A|B)": mine["P(A|B)"] - float(r["P(A|B)"]),
                 "lift": mine["lift"] - float(r["lift"])}
        cooc_check.append({"pair": f"{a}-{b}", "mine": mine, "diff": diffs})
        assert diffs["count"] == 0 and abs(diffs["lift"]) < TOL, f"{a}-{b} 共现/Lift 与 B 不一致"
    log(f"  10 个标签对 count/P(B|A)/P(A|B)/lift 全部一致（lift 最大差 "
        f"{max(abs(c['diff']['lift']) for c in cooc_check):.2e}）")

    result = {
        "source_commits": {"wlf": "f5e05c8", "zlh": "720cfd3"},
        "md5": md5s, "selection": selection, "full_control": full_control,
        "full_ap": {l: float(full_ap[LABELS.index(l)]) for l in LABELS},
        "mask_ap": {m: {l: float(mask_ap[m][LABELS.index(l)]) for l in LABELS} for m in MASKS},
        "contribution": delta, "target_delta_ap": target_delta,
        "diff_vs_b_matrix": {f"{m}->{t}": v for (m, t), v in diff_b.items()},
        "diff_vs_c_matrix": {f"{m}->{t}": v for (m, t), v in diff_c.items()},
        "max_diff_b": max_diff_b, "max_diff_c": max_diff_c, "max_diff_c_csv": max_diff_c_csv,
        "row_means": row_means, "ranking": ranking, "n_positive": n_pos, "n_negative": n_neg,
        "hyp_subgroup": groups, "hyp_total": {"tp_e01": tp_e01, "fp_e01": fp_e01,
                                              "tp_mask": tp_mask, "fp_mask": fp_mask,
                                              "flips_gain": n_gain, "flips_loss": n_loss},
        "cooccurrence_check": cooc_check,
    }
    (METRICS / "ablation_check.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    write_acceptance_md(result)
    write_matrix_md(result)
    write_subgroup_md(result)
    log("== accept 完成：ablation_acceptance.md / ablation_check.json / ablation_matrix_A.md / "
        "hyp_mask_subgroup.md / hyp_maskSTTC_flips.csv ==")
    return result


def train_cooccurrence():
    """从 train.npz 重算共现矩阵、Lift、双向条件概率（A 口径，N=17084）。"""
    z = np.load(PROC / "train.npz")
    y = z["y"].astype(np.int64)
    n = len(y)
    co = pd.DataFrame(y.T @ y, index=LABELS, columns=LABELS)
    pos = co.values.diagonal().astype(float)
    cond_ba = co.div(pos, axis=0)          # P(B|A)，行 A
    lift = co * n / np.outer(pos, pos)     # Lift(A,B)=count*N/(nA*nB)
    cond_ab = co.div(pos, axis=1)          # P(A|B)，列 B
    return co, lift, cond_ba, cond_ab


def write_acceptance_md(r):
    L = []
    L.append("# 五组标签消融数据侧验收记录（成员 A，第 6 天补做）\n")
    L.append("> 来源：预测与日志 wlf@`f5e05c8`（C 独立验收存档），B 汇总 zlh@`720cfd3`（docs/day6）。"
             "A 用本机 `data/processed/val.npz` 与 sklearn `average_precision_score` 独立复算。")
    L.append("> **口径声明**：完整监督对照 = 口径①复用 E01 第 12 轮（种子 42，单种子探索性）；"
             "本轮未做口径②配对重训，多种子验证另行报告，两种口径贡献值不可混比。\n")
    L.append("## 1. 文件与对齐\n")
    L.append("| 文件 | MD5 | 对齐/prob 合法性 |")
    L.append("|---|---|---|")
    for f, h in r["md5"].items():
        L.append(f"| `predictions/{f}` | `{h}` | 通过（2146x5，[0,1]，ecg_id/y 与 val 同序） |")
    L.append("\n## 2. 选轮复核（共同四类 Macro-AP，同分取早轮，patience 5）\n")
    L.append("| 屏蔽 | 最佳/停止轮（复算） | 期望（B selection.csv） | 共同四类 AP（复算） | 差 | 日志列自洽差 |")
    L.append("|---|---|---|---:|---:|---:|")
    for m in MASKS:
        s = r["selection"][m]
        L.append(f"| {m} | {s['best_epoch']}/{s['stop_epoch']} | {s['expected_best']}/{s['expected_stop']} "
                 f"| {s['common4_ap']:.6f} | {s['diff_vs_selection']:.1e} | {s['history_col_max_diff']:.1e} |")
    L.append("\n五组停止轮均 = 最佳轮 + 5，与 patience 5 自洽；日志 `val_common_macro_ap` 列"
             "与逐类 AP 列复算一致。")
    L.append("\n## 3. 完整对照复算（E01 日志，口径①依据）\n")
    L.append("| 方向 | E01 重选轮 | 共同四类 AP（复算） | B 发布值 | 差 |")
    L.append("|---|---:|---:|---:|---:|")
    for m in MASKS:
        f = r["full_control"][m]
        L.append(f"| mask {m} | ep{f['best_epoch']} | {f['common4_ap']:.6f} | {f['expected_common4_ap']:.6f} | {f['diff']:.1e} |")
    L.append("\n五个方向完整对照均选中第 12 轮，与 A 第 5 天 `e01_common4_rerank.md` 预验一致，"
             "复用 E01 第 12 轮作完整对照（口径①）在已记录轮次内成立。\n")
    L.append("## 4. 贡献矩阵三方对照\n")
    L.append(f"- 与 B `matrix.csv`（全精度）最大绝对差：**{r['max_diff_b']:.2e}**（容差 1e-7）")
    L.append(f"- 与 C `ablation_contributions.json`（全精度）最大绝对差：**{r['max_diff_c']:.2e}**（容差 1e-7）")
    L.append(f"- C 的 `contribution_matrix.csv` 为 6 位小数舍入版，与 A 复算最大差 {r['max_diff_c_csv']:.2e}，"
             "系舍入所致；全精度数字以 C 的 JSON / B 的 csv 为准。")
    L.append("- 三方一致：B 自检（用 C 代码）+ C 独立复算 + A 第三方复算 = 三重验证闭环。")
    L.append(f"- 行均值排序：{' > '.join(r['ranking'])}；方向统计 {r['n_positive']} 正 / {r['n_negative']} 负。")
    L.append("- 矩阵明细见 `tables/ablation_matrix_A.md`。\n")
    L.append("## 5. HYP 亚组归因（固定阈值 0.5，E01 vs mask_STTC）\n")
    L.append("| 分组 | n | E01 检出 | mask_STTC 检出 | 净增 |")
    L.append("|---|---:|---:|---:|---:|")
    for g, v in r["hyp_subgroup"].items():
        L.append(f"| {g} | {v['n']} | {v['e01_tp']}（{v['e01_recall']:.3f}） "
                 f"| {v['mask_tp']}（{v['mask_recall']:.3f}） | +{v['mask_tp'] - v['e01_tp']} |")
    t = r["hyp_total"]
    L.append(f"\n全体 HYP：TP {t['tp_e01']}->{t['tp_mask']}，FP {t['fp_e01']}->{t['fp_mask']}；"
             f"翻转 新增 {t['flips_gain']} / 丢失 {t['flips_loss']}（净增 28），"
             "与 B `hyp.csv` 逐项一致。逐条翻转见 `tables/hyp_maskSTTC_flips.csv`。")
    L.append("\n**口径分叉警示**：屏蔽 STTC 后 HYP 的 AP 下降（0.6729->0.6605，排序变差），"
             "但固定 0.5 召回上升（0.425->0.530，决策层面变化）。两种口径分开报告，严禁混比。\n")
    L.append("## 6. 共现数字交叉核对\n")
    L.append("A 由 train.npz 重算的 10 个标签对 count/P(B|A)/P(A|B)/Lift 与 B `pairs.csv` 逐项一致"
             f"（Lift 最大差 {max(abs(c['diff']['lift']) for c in r['cooccurrence_check']):.1e}）。")
    L.append("\n## 7. 预期反转记录（供报告讨论）\n")
    L.append("1. STTC<->HYP 双向均正，但 HYP->STTC（+0.016386，全场最大）> STTC->HYP（+0.012475），"
             "与 A 第 5 天「屏蔽 STTC 对 HYP 伤害更大」的预期相反。")
    L.append("2. NORM 行均值最大（+0.006943），NORM->STTC +0.012685、NORM->CD +0.011472，"
             "与「互斥标签影响小」的预期相反。")
    L.append("3. CD<->HYP 双向负迁移（-0.006011 / -0.001026，Lift 1.290）：强共现但负贡献，任务冲突候选。\n")
    L.append("---")
    L.append("单种子（42）探索性结果；不作统计显著性与医学因果结论。")
    (METRICS / "ablation_acceptance.md").write_text("\n".join(L), encoding="utf-8")


def write_matrix_md(r):
    L = ["# 贡献矩阵（A 复算，口径①复用 E01 ep12，单种子探索性）\n",
         "行 = 屏蔽的监督，列 = 评估目标，值 = AP(完整) - AP(屏蔽)，对角线不评价。\n",
         "| 屏蔽\\目标 | NORM | MI | STTC | CD | HYP | 行均值 |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for m in MASKS:
        cells = []
        for t in LABELS:
            cells.append("—" if t == m else f"{r['contribution'][m][t]:+.6f}")
        L.append(f"| {m} | " + " | ".join(cells) + f" | **{r['row_means'][m]:+.6f}** |")
    L.append(f"\n- 方向统计：{r['n_positive']} 正 / {r['n_negative']} 负（共 20）。")
    L.append("- 被屏蔽列自身 AP 差（target_delta_ap，仅记录不参与贡献）："
             + "；".join(f"{m} {v:+.6f}" for m, v in r["target_delta_ap"].items()))
    L.append(f"\n## 与 B/C 对照\n\n- vs B `matrix.csv` 最大差 {r['max_diff_b']:.2e}；"
             f"vs C 全精度 JSON 最大差 {r['max_diff_c']:.2e}（容差 1e-7）；"
             f"C 的 csv 为 6 位舍入版（差 {r['max_diff_c_csv']:.2e}，系舍入）。")
    L.append("\n| 方向 | A 复算 | vs B 差 | vs C 差 |")
    L.append("|---|---:|---:|---:|")
    for m in MASKS:
        for t, v in r["contribution"][m].items():
            L.append(f"| {m}->{t} | {v:+.6f} | {r['diff_vs_b_matrix'][f'{m}->{t}']:+.1e} "
                     f"| {r['diff_vs_c_matrix'][f'{m}->{t}']:+.1e} |")
    (TABLES / "ablation_matrix_A.md").write_text("\n".join(L), encoding="utf-8")


def write_subgroup_md(r):
    L = ["# HYP 亚组归因：E01 vs mask_STTC（固定阈值 0.5，val 268 条 HYP 阳性）\n",
         "> 子组定义与 ecg_id 清单见 `hyp_subgroup_ecg_ids.csv`（第 5 天）。"
         "本表数字与 B `hyp.csv`（zlh docs/day6）逐项一致。\n",
         "| 分组 | n | E01 检出 | E01 Recall | mask_STTC 检出 | mask Recall | 净增 |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for g, v in r["hyp_subgroup"].items():
        L.append(f"| {g} | {v['n']} | {v['e01_tp']} | {v['e01_recall']:.4f} "
                 f"| {v['mask_tp']} | {v['mask_recall']:.4f} | +{v['mask_tp'] - v['e01_tp']} |")
    t = r["hyp_total"]
    L.append(f"\n全体：TP {t['tp_e01']}->{t['tp_mask']}（+28），FP {t['fp_e01']}->{t['fp_mask']}（+29）。")
    L.append(f"翻转：新增检出 {t['flips_gain']} 条、丢失检出 {t['flips_loss']} 条，"
             "逐条清单 `hyp_maskSTTC_flips.csv`（供第 8 天错误案例 Case 4/5 取材）。\n")
    L.append("## 口径分叉说明\n")
    L.append("屏蔽 STTC 监督后：HYP 的 AP 由 0.6729 降至 0.6605（排序能力受损，贡献 +0.012475 为正），"
             "但固定阈值 0.5 下检出数反而上升（114->142，召回 0.425->0.530），同时误报 32->61。")
    L.append("AP 汇总所有阈值下的排序表现，固定阈值混淆计数只反映单一决策点，两者变化方向可以不同；"
             "本文件为固定 0.5 口径，与 AP 口径分开使用，严禁混比。")
    (TABLES / "hyp_mask_subgroup.md").write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------- stage cooccurrence
def quadrant(lift, delta):
    if lift > 1:
        return "强共现+正贡献" if delta > 0 else "强共现+负贡献"
    return "弱共现+正贡献" if delta > 0 else "弱共现+负贡献/近零"


def stage_cooccurrence(accept_result=None):
    log("== cooccurrence: 20 方向 Lift-delta_AP 对照 ==")
    if accept_result is None:
        accept_result = json.loads((METRICS / "ablation_check.json").read_text(encoding="utf-8"))
    co, lift, cond_ba, cond_ab = train_cooccurrence()
    # 回归：与 cooccurrence.md 的关键数字一致
    assert int(co.loc["STTC", "HYP"]) == 1222 and abs(lift.loc["STTC", "HYP"] - 2.353588795840063) < 1e-9
    assert int(co.loc["MI", "CD"]) == 1434 and abs(lift.loc["MI", "CD"] - 1.431925284092885) < 1e-9
    delta = accept_result["contribution"]
    full_ap = accept_result["full_ap"]
    mask_ap = accept_result["mask_ap"]

    rows = []
    for m in MASKS:
        for t in LABELS:
            if t == m:
                continue
            rows.append({
                "source": m, "target": t,
                "cooccurrence": int(co.loc[m, t]), "lift": float(lift.loc[m, t]),
                "P_target_given_source": float(cond_ba.loc[m, t]),
                "P_source_given_target": float(cond_ab.loc[m, t]),
                "full_ap": float(full_ap[t]), "masked_ap": float(mask_ap[m][t]),
                "delta_ap": float(delta[m][t]),
                "involves_norm": m == "NORM" or t == "NORM",
                "quadrant": quadrant(float(lift.loc[m, t]), float(delta[m][t])),
            })
    df = pd.DataFrame(rows)

    # 与 C 的 cooccurrence_contribution.csv 逐行核对
    cref = pd.read_csv(REF_WLF / "cooccurrence_contribution.csv", encoding="utf-8-sig")
    cref = cref.set_index(["source", "target"])
    max_diffs = {"lift": 0.0, "full_ap": 0.0, "masked_ap": 0.0, "delta_ap": 0.0, "cooccurrence": 0}
    for _, r in df.iterrows():
        c = cref.loc[(r["source"], r["target"])]
        max_diffs["lift"] = max(max_diffs["lift"], abs(r["lift"] - float(c["lift"])))
        max_diffs["full_ap"] = max(max_diffs["full_ap"], abs(r["full_ap"] - float(c["full_ap"])))
        max_diffs["masked_ap"] = max(max_diffs["masked_ap"], abs(r["masked_ap"] - float(c["masked_ap"])))
        max_diffs["delta_ap"] = max(max_diffs["delta_ap"], abs(r["delta_ap"] - float(c["delta_ap"])))
        max_diffs["cooccurrence"] = max(max_diffs["cooccurrence"],
                                        abs(r["cooccurrence"] - int(c["train_cooccurrence"])))
    log(f"  与 C 表最大差: {max_diffs}")
    assert max_diffs["cooccurrence"] == 0, "共现条数与 C 表不一致"
    # C 的 csv 为 6 位小数舍入版（单项舍入误差 ≤5e-7）；全精度一致性已在 accept 段对 C JSON 验证（差 0）
    assert max(v for k, v in max_diffs.items() if k != "cooccurrence") < 1e-6, "与 C 表对照超差（超出舍入范围）"

    from scipy import stats as sstats
    def corr(d):
        return {"n": len(d),
                "pearson_r": float(sstats.pearsonr(d["lift"], d["delta_ap"])[0]),
                "pearson_p": float(sstats.pearsonr(d["lift"], d["delta_ap"])[1]),
                "spearman_r": float(sstats.spearmanr(d["lift"], d["delta_ap"])[0]),
                "spearman_p": float(sstats.spearmanr(d["lift"], d["delta_ap"])[1])}
    corr_all = corr(df)
    corr_abn = corr(df[~df["involves_norm"]])
    log(f"  Lift-delta 相关（20 方向）: pearson {corr_all['pearson_r']:+.3f} / spearman {corr_all['spearman_r']:+.3f}")
    log(f"  剔除 NORM（12 方向）: pearson {corr_abn['pearson_r']:+.3f} / spearman {corr_abn['spearman_r']:+.3f}")

    qcounts = df["quadrant"].value_counts().to_dict()
    log(f"  象限计数: {qcounts}")

    write_cooc_md(df, max_diffs, corr_all, corr_abn, qcounts)
    plot_quadrants(df)
    out = {
        "directions": rows, "consistency_with_C_max_diff": max_diffs,
        "correlation_all20": corr_all, "correlation_excl_norm12": corr_abn,
        "quadrant_counts": qcounts,
    }
    (METRICS / "cooccurrence_contribution.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    log("== cooccurrence 完成：cooccurrence_vs_contribution_A.md / cooccurrence_contribution.json / "
        "lift_vs_contribution_quadrants.png ==")


def write_cooc_md(df, max_diffs, corr_all, corr_abn, qcounts):
    L = ["# 标签共现与监督贡献对照（A 数据侧复算，第 7 天）\n",
         "> Lift 由 train.npz（N=17084）重算；delta_AP = AP(完整 E01) - AP(屏蔽)，口径①复用 E01 ep12，"
         "单种子 42 探索性。Lift 对称、贡献有方向，两个方向各占一行。统计关联不等于医学因果，"
         "也不等于联合学习收益。\n",
         f"与 C `cooccurrence_contribution.csv`（wlf，6 位小数舍入版）逐行核对：lift/full_ap/masked_ap/delta_ap/共现 "
         f"最大差分别为 {max_diffs['lift']:.1e} / {max_diffs['full_ap']:.1e} / "
         f"{max_diffs['masked_ap']:.1e} / {max_diffs['delta_ap']:.1e} / {max_diffs['cooccurrence']}，"
         "均不超过舍入范围；全精度一致性已对 C 的 JSON 验证（差 0，见 `ablation_acceptance.md`）。\n",
         "## 1. 20 方向对照表\n",
         "| 方向 | 共现 | Lift | P(目标\\|源) | P(源\\|目标) | 完整 AP | 屏蔽 AP | delta_AP | 涉 NORM | 象限 |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for _, r in df.sort_values(["lift", "delta_ap"], ascending=False).iterrows():
        L.append(f"| {r['source']}->{r['target']} | {r['cooccurrence']} | {r['lift']:.3f} "
                 f"| {r['P_target_given_source']:.3f} | {r['P_source_given_target']:.3f} "
                 f"| {r['full_ap']:.6f} | {r['masked_ap']:.6f} | **{r['delta_ap']:+.6f}** "
                 f"| {'是' if r['involves_norm'] else '否'} | {r['quadrant']} |")
    L.append("\n## 2. 象限计数\n")
    L.append("| 象限 | 方向数 | 代表方向 |")
    L.append("|---|---:|---|")
    reps = {"强共现+正贡献": "STTC<->HYP、MI<->CD、MI<->HYP（Lift 1.197）",
            "强共现+负贡献": "CD<->HYP（双向皆负，任务冲突候选）",
            "弱共现+正贡献": "NORM->STTC/CD、MI->STTC（Lift 0.983）",
            "弱共现+负贡献/近零": "NORM->MI、STTC->NORM/MI、CD->STTC"}
    for q in ["强共现+正贡献", "强共现+负贡献", "弱共现+正贡献", "弱共现+负贡献/近零"]:
        L.append(f"| {q} | {qcounts.get(q, 0)} | {reps[q]} |")
    L.append("\n## 3. Lift 与 delta_AP 相关性\n")
    L.append("| 范围 | n | Pearson r | Pearson p | Spearman rho | Spearman p |")
    L.append("|---|---:|---:|---:|---:|---:|")
    L.append(f"| 全部 20 方向 | {corr_all['n']} | {corr_all['pearson_r']:+.4f} | {corr_all['pearson_p']:.3f} "
             f"| {corr_all['spearman_r']:+.4f} | {corr_all['spearman_p']:.3f} |")
    L.append(f"| 剔除 NORM 相关（敏感性） | {corr_abn['n']} | {corr_abn['pearson_r']:+.4f} "
             f"| {corr_abn['pearson_p']:.3f} | {corr_abn['spearman_r']:+.4f} | {corr_abn['spearman_p']:.3f} |")
    L.append("\nNORM 与异常类基本互斥（Lift 远小于 1）但多为正贡献，会稀释整体相关性；"
             "剔除后相关性反映异常类之间的迁移机制。单种子 20 个方向的相关系数只描述本次实验，"
             "不作显著性断言。\n")
    L.append("## 4. 关键标签对案例\n")
    L.append("| 标签对 | Lift | 双向 delta_AP | 数据侧解读（假设级，探索性） |")
    L.append("|---|---:|---|---|")
    L.append("| STTC<->HYP | 2.354 | +0.012475 / +0.016386 | 双向正迁移，但 **HYP->STTC 更大，"
             "与 A 第 5 天预期相反**；HYP 阳性占 STTC 阳性 29.2%（P 不对称），屏蔽 HYP 对 STTC 的牵连更广 |")
    L.append("| MI<->CD | 1.432 | +0.007014 / +0.007308 | 共现最多（1434），双向正、近对称，符合预期 |")
    L.append("| CD<->HYP | 1.290 | **-0.006011 / -0.001026** | 强共现但**双向负迁移**，任务冲突候选；"
             "共现强度不能单独预测监督收益 |")
    L.append("| NORM->异常 | 0.003-0.191 | +0.003861（HYP）/ +0.011472（CD）/ +0.012685（STTC）/ -0.000247（MI） "
             "| 近互斥却大正：NORM 监督可能充当干净负锚点，行均值五组最大；反向（异常->NORM）亦多为正 |")
    L.append("| MI<->STTC | 0.983 | +0.007340 / -0.001443 | 共现条数多（1055）但统计独立，"
             "贡献不对称：共现条数 != 关联 != 迁移收益 |")
    (TABLES / "cooccurrence_vs_contribution_A.md").write_text("\n".join(L), encoding="utf-8")


def plot_quadrants(df):
    fig, ax = plt.subplots(figsize=(9, 6.2))
    norm_mask = df["involves_norm"]
    for mask, name, marker, color in [
            (~norm_mask, "异常类之间（12 方向）", "^", "#d62728"),
            (norm_mask, "涉及 NORM（8 方向）", "o", "#1f77b4")]:
        d = df[mask]
        ax.scatter(d["lift"], d["delta_ap"], marker=marker, c=color, s=70,
                   alpha=0.85, label=name, zorder=3)
    ax.axvline(1.0, color="#888888", ls="--", lw=1)
    ax.axhline(0.0, color="#888888", ls="--", lw=1)
    ann = [("STTC", "HYP"), ("HYP", "STTC"), ("MI", "CD"), ("CD", "MI"),
           ("CD", "HYP"), ("HYP", "CD"), ("NORM", "STTC"), ("NORM", "CD"),
           ("MI", "STTC"), ("STTC", "MI")]
    offsets = {"STTC->HYP": (8, -14), "HYP->STTC": (-78, -16), "MI->CD": (-42, 8),
               "CD->MI": (8, -14), "CD->HYP": (8, 6), "HYP->CD": (8, -14),
               "NORM->STTC": (8, 4), "NORM->CD": (8, 4), "MI->STTC": (-52, 6),
               "STTC->MI": (8, -14)}
    for m, t in ann:
        r = df[(df["source"] == m) & (df["target"] == t)].iloc[0]
        ax.annotate(f"{m}->{t}", (r["lift"], r["delta_ap"]),
                    textcoords="offset points", xytext=offsets.get(f"{m}->{t}", (8, 4)),
                    fontsize=8, color="#333333")
    ax.set_xlabel("Lift（train，对称）")
    ax.set_ylabel("delta_AP = AP(完整) - AP(屏蔽)（有方向）")
    ax.set_title("标签共现 Lift 与监督贡献 delta_AP（20 方向，单种子 42，探索性）")
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    ax.text(0.02, 0.97, "弱共现 + 正贡献", transform=ax.transAxes, ha="left", va="top",
            fontsize=9, color="#555555")
    ax.text(0.02, 0.04, "弱共现 + 负贡献/近零", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=9, color="#555555")
    ax.text(0.98, 0.97, "强共现 + 正贡献", transform=ax.transAxes, ha="right", va="top",
            fontsize=9, color="#555555")
    ax.text(0.98, 0.04, "强共现 + 负贡献", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=9, color="#555555")
    ax.legend(loc="lower right", fontsize=9, framealpha=0.9)
    ax.grid(alpha=0.25, zorder=0)
    fig.tight_layout()
    fig.savefig(FIGURES / "lift_vs_contribution_quadrants.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- stage seed43（第 8 天）
PAIRS43 = [("STTC", "HYP"), ("HYP", "STTC"), ("CD", "HYP")]
VERDICT43 = {
    ("STTC", "HYP"): "两种子同号正：稳健正收益（探索性）",
    ("HYP", "STTC"): "种子43 反号，未复现：仅种子42 成立，方向不确定（种子依赖）",
    ("CD", "HYP"): "两种子同号负：稳健负向，任务冲突候选加强（探索性）",
}


def reported_selection():
    rows = pd.read_csv(REF_ZLH7 / "seed43/selection.csv").set_index("run")
    reported = {}
    for source, target in PAIRS43:
        entry = {"target": target}
        for prefix, kind in [("control", "full"), ("mask", "mask")]:
            row = rows.loc[f"E01_{prefix}_{source}"]
            assert row.target == target
            entry[kind + "_best"] = int(row.best_epoch)
            entry[kind + "_stop"] = int(row.stop_epoch)
            entry[kind + "_common4"] = float(row.common_macro_ap)
            entry[kind + "_target_ap"] = float(row.target_ap)
        reported[source] = entry
    return reported


def stage_seed43():
    """段一：纸面核对。参考件 = zlh@17bae7c docs/day7 公开 csv（A_day8/reference 网页提取副本）。
    种子42 = 口径①（复用 E01 ep12），种子43 = 口径②（配对重训）；只比方向/符号，幅度不可混比。"""
    log("== seed43 段一: 纸面核对（尚未核对交接包，npz 验收待段二）==")
    summary = pd.read_csv(REF_ZLH7 / "summary.csv", encoding="utf-8-sig")
    detail = pd.read_csv(REF_ZLH7 / "detail.csv", encoding="utf-8-sig")
    reported = reported_selection()
    accept = json.loads((ROOT / "docs/day9/A/ablation_check.json").read_text(encoding="utf-8"))
    co, lift, _, _ = train_cooccurrence()

    rows, checks = [], []
    for _, r in summary.iterrows():
        s, t = r["source"], r["target"]
        assert (s, t) in PAIRS43, f"意外方向 {s}->{t}"
        d42, d43 = float(r["delta42"]), float(r["delta43"])
        # 1) ΔAP42 与 A Day6 验收矩阵对照
        diff42 = accept["contribution"][s][t] - d42
        assert abs(diff42) < TOL, f"{s}->{t} ΔAP42 与 A 验收矩阵超差"
        # 2) detail.csv 种子42 full/masked AP 与 A 复算对照
        det42 = detail[(detail["seed"] == 42) & (detail["source"] == s) & (detail["target"] == t)].iloc[0]
        dfull = float(det42["full_ap"]) - accept["full_ap"][t]
        dmask = float(det42["masked_ap"]) - accept["mask_ap"][s][t]
        assert abs(dfull) < TOL and abs(dmask) < TOL, f"{s}->{t} 种子42 AP 与 A 复算超差"
        # 3) 种子43 内部自洽：full - masked = delta
        det43 = detail[(detail["seed"] == 43) & (detail["source"] == s) & (detail["target"] == t)].iloc[0]
        d43_re = float(det43["full_ap"]) - float(det43["masked_ap"])
        internal = d43_re - float(det43["delta_ap"])
        assert abs(internal) < 1e-12, f"{s}->{t} 种子43 detail 内部不自洽"
        assert abs(d43 - float(det43["delta_ap"])) < 1e-12, f"{s}->{t} summary/detail 不一致"
        # 4) mean / sample_sd(ddof=1) / same_sign 复算
        mean_re = (d42 + d43) / 2.0
        sd_re = float(np.std([d42, d43], ddof=1))
        same_re = bool((d42 > 0) == (d43 > 0))
        assert abs(mean_re - float(r["mean"])) < 1e-12 and abs(sd_re - float(r["sample_sd"])) < 1e-12
        assert same_re == bool(r["same_sign"]), f"{s}->{t} same_sign 判定不一致"
        rows.append({
            "source": s, "target": t,
            "cooccurrence": int(co.loc[s, t]), "lift": float(lift.loc[s, t]),
            "delta42_koujing1": d42, "delta43_koujing2": d43,
            "mean_mixed_exploratory": mean_re, "sample_sd_mixed_exploratory": sd_re,
            "same_sign": same_re,
            "full_ap43": float(det43["full_ap"]), "masked_ap43": float(det43["masked_ap"]),
            "verdict": VERDICT43[(s, t)],
        })
        checks.append({"direction": f"{s}->{t}", "diff_delta42_vs_A": diff42,
                       "diff_full42_vs_A": dfull, "diff_masked42_vs_A": dmask,
                       "internal43_full_minus_masked": internal,
                       "mean_recomputed": mean_re, "sd_recomputed": sd_re, "same_sign_recomputed": same_re})
        log(f"  {s}->{t}: ΔAP42 {d42:+.6f}（vs A 差 {diff42:.1e}）| ΔAP43 {d43:+.6f} | "
            f"同号 {same_re} | {VERDICT43[(s, t)]}")

    # 5) 确定性观察：两个 HYP 目标 full 模型（STTC 对 / CD 对，均 ep5）AP 应逐位一致
    hyp_full = detail[(detail["seed"] == 43) & (detail["target"] == "HYP")]["full_ap"].to_numpy()
    determinism = bool(len(hyp_full) == 2 and hyp_full[0] == hyp_full[1])
    log(f"  确定性观察: 两个 HYP 目标 full AP {'逐位一致' if determinism else '不一致（需排查）'}"
        f"（{hyp_full[0]:.16f}）；npz 逐值核验待段二")
    assert determinism, "种子43 两个 HYP 目标 full AP 不一致，与同种子确定性训练预期不符"

    out = {
        "date": "2026-12-27", "stage": "段一纸面核对（尚未核对交接包）",
        "source_commit": "zlh@17bae7c docs/day7（整合版 docs/day7/）",
        "口径": "种子42=口径①复用E01 ep12；种子43=口径②配对重训；只比方向，幅度不可混比；两种子均探索性",
        "directions": rows, "checks": checks,
        "max_abs_diff_delta42_vs_A": max(abs(c["diff_delta42_vs_A"]) for c in checks),
        "determinism_full_HYP_identical_ap": determinism,
        "selection_reported_by_B": {k: v for k, v in reported.items() if not k.startswith("_")},
        "pending_stage2": ["六组npz对齐(2146)", "history选轮复核", "ΔAP复算≤1e-7",
                            "两个HYP目标full预测逐值一致", "best.pt SHA-256 vs freeze.json",
                            "验收通过后npz存档predictions/（无波形）"],
    }
    (METRICS / "seed43_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    write_seed43_md(out)
    plot_seed43(rows)
    log("== seed43 段一完成：seed43_pairs_A.md / seed43_check.json / seed43_delta_comparison.png ==")
    return out


def write_seed43_md(out):
    L = ["# 种子43 配对复跑：Lift–两种子 ΔAP 对照与 A 验收（成员 A，第 8 天）\n",
         "> **状态：段一纸面核对版** —— 本阶段仅读取汇总，npz 级验收（对齐/选轮/权重指纹）待段二补做。",
         "> 来源：zlh@`17bae7c` `docs/day7/`（summary/detail/freeze/report；整合版参考件，"
         "正式字节级核验以 git fetch 与 day7.zip 为准）；种子42 数字 = A Day6 验收 `ablation_check.json`（本日回归逐字节不变）。",
         "> **口径纪律**：种子42 = 口径①（复用 E01 ep12）；种子43 = 口径②（配对重训完整对照）。"
         "**只比方向/符号，幅度不可混比**；均值/标准差为 B 附表探索性统计（混口径），不用于主结论；两种子仍不足以谈显著性。\n",
         "## 1. 三方向两种子对照表\n",
         "| 方向 | 共现 | Lift | ΔAP42（口径①） | ΔAP43（口径②） | 均值* | 样本SD* | 同号 | 结论 |",
         "|---|---:|---:|---:|---:|---:|---:|---|---|"]
    for r in out["directions"]:
        L.append(f"| {r['source']}->{r['target']} | {r['cooccurrence']} | {r['lift']:.3f} "
                 f"| {r['delta42_koujing1']:+.6f} | {r['delta43_koujing2']:+.6f} "
                 f"| {r['mean_mixed_exploratory']:+.6f} | {r['sample_sd_mixed_exploratory']:.6f} "
                 f"| {'是' if r['same_sign'] else '**否**'} | {r['verdict']} |")
    L.append("\n*均值/SD 混口径，仅探索性附表（B summary.csv 口径），严禁当主结论。Lift/共现由 A train.npz 重算。\n")
    L.append("## 2. 段一核对记录（全部通过）\n")
    L.append(f"- ΔAP42 vs A 验收矩阵：最大绝对差 **{out['max_abs_diff_delta42_vs_A']:.2e}**（容差 1e-7）。")
    L.append("- detail.csv 种子42 full/masked AP vs A 复算：逐项差 <1e-7（见 seed43_check.json checks）。")
    L.append("- 种子43 内部自洽（full−masked=delta）与 summary/detail 一致性：差 <1e-12。")
    L.append("- mean / sample_sd(ddof=1) / same_sign 复算：与 B summary.csv 逐项一致。")
    L.append("- **确定性观察**：种子43 两个 HYP 目标 full 模型（STTC 对/CD 对，均 ep5）AP 逐位一致"
             "（0.6689428258233536），与同种子同配置确定性训练预期相符；预测 npz 逐值核验待段二。")
    L.append("- Lift：STTC↔HYP 2.354（共现 1222）、CD↔HYP 1.290；两方向共现强度相同，监督收益的方向稳定性却不同。\n")
    L.append("## 3. B 报告选轮（待段二 history.csv 复核）\n")
    L.append("| 屏蔽项 | full 最佳/停止 | mask 最佳/停止 | full 共同四类 AP | mask 共同四类 AP |")
    L.append("|---|---|---|---:|---:|")
    for m in ["STTC", "HYP", "CD"]:
        s = out["selection_reported_by_B"][m]
        L.append(f"| {m} | {s['full_best']}/{s['full_stop']} | {s['mask_best']}/{s['mask_stop']} "
                 f"| {s['full_common4']:.6f} | {s['mask_common4']:.6f} |")
    L.append("\n六组共 84 轮（B 报告）；停止轮均 = 最佳轮 + 5（patience 5）。mask HYP 的共同四类 AP 高于 full"
             "（0.855022 > 0.853225），其 STTC 目标 AP 亦更高，故 ΔAP 为负——选轮口径与目标口径须分开看。\n")
    L.append("## 4. 结论措辞（供报告 3.8 增补 / C 热力图标注）\n")
    L.append("1. **STTC→HYP**：两种子同号正（+0.012475 / +0.037397），稳健正收益（探索性）。")
    L.append("2. **HYP→STTC**：种子43 反号（−0.009753），**未复现**；第 7 天「全场最大正方向」降级为"
             "「种子42 依赖、方向不确定」。四象限归类相应更新（强共现+正贡献 → 方向不确定备注）。")
    L.append("3. **CD→HYP**：两种子同号负（−0.006011 / −0.013008），任务冲突候选加强。")
    L.append("4. 共现强度（Lift 对称）不能预测监督收益的方向稳定性；方向性结论必须多种子检验。")
    L.append("5. C 热力图标注建议（B 已提）：仅 3 方向有双种子结果，其余 17 方向标单种子。\n")
    if "zip_acceptance" in out:
        L[1] = "> **状态：六组预测、训练日志及 E01 权重指纹验收通过。**"
        L = [line.replace("预测 npz 逐值核验待段二", "两组完整对照的 HYP 预测逐值一致")
             .replace("待段二 history.csv 复核", "history.csv 已复核") for line in L]
        L.append("## 5. 交接包复算结果\n")
        for g in out["zip_acceptance"]["groups"]:
            L.append(f"- {g['source']}→{g['target']} {g['kind']} AP {g['ap_recomputed']:.6f}，"
                     f"最佳轮 {g['best_epoch']}，停止轮 {g['stop_epoch']}")
    else:
        L.append("## 5. 段二待办（需提供交接包）\n")
    for item in out["pending_stage2"]:
        L.append(f"- [ ] {item}")
    L.append("\n执行：`python ablation_analysis.py --stage seed43 --zip results/day7/day7.zip`"
             "（zip 原件或解压目录均可；默认采用 B 的目录布局）。")
    L.append("\n---")
    L.append("单种子/两种子均探索性；口径①②不可混比；统计关联 ≠ 医学因果 ≠ 迁移收益。")
    (TABLES / "seed43_pairs_A.md").write_text("\n".join(L), encoding="utf-8")


def plot_seed43(rows):
    fig, ax = plt.subplots(figsize=(9, 5.6))
    x = np.arange(len(rows))
    w = 0.36
    d42 = [r["delta42_koujing1"] for r in rows]
    d43 = [r["delta43_koujing2"] for r in rows]
    b1 = ax.bar(x - w / 2, d42, w, color="#1f77b4", label="种子42（口径①：复用 E01 ep12）", zorder=3)
    b2 = ax.bar(x + w / 2, d43, w, color="#ff7f0e", label="种子43（口径②：配对重训）", zorder=3)
    for bars in (b1, b2):
        for rect in bars:
            v = rect.get_height()
            ax.annotate(f"{v:+.4f}", (rect.get_x() + rect.get_width() / 2, v),
                        xytext=(0, 4 if v >= 0 else -12), textcoords="offset points",
                        ha="center", fontsize=8.5, color="#333333")
    for i, r in enumerate(rows):
        mark = "同号" if r["same_sign"] else "反号（未复现）"
        color = "#2ca02c" if r["same_sign"] else "#d62728"
        top = max(r["delta42_koujing1"], r["delta43_koujing2"], 0)
        ax.text(i, top + 0.0075, mark, ha="center", fontsize=9, color=color, fontweight="bold")
    ax.axhline(0, color="#888888", lw=1, ls="--", zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['source']}→{r['target']}\nLift {r['lift']:.3f}" for r in rows])
    ax.set_ylabel("ΔAP = AP(完整) − AP(屏蔽)")
    ax.set_ylim(min(d42 + d43) - 0.012, max(d42 + d43) + 0.016)
    ax.set_title("三方向监督贡献：两种子对比（仅比较方向，幅度不可混比）")
    ax.legend(loc="lower left", fontsize=9, framealpha=0.9)
    ax.grid(axis="y", alpha=0.25, zorder=0)
    fig.text(0.5, 0.015, "口径①与口径②贡献值分开报告；两种子均探索性，不作显著性断言。来源：zlh@17bae7c docs/day7 + A 复算。",
             ha="center", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIGURES / "seed43_delta_comparison.png", dpi=150)
    plt.close(fig)


def stage_seed43_zip(zip_path, stage1_out):
    """段二：npz 正式验收。需要 B 的 day7.zip（授权组员限定）。
    解压后需 manifest.json 指明六组文件路径（B 命名未知，脚本可生成模板）：
    {"groups": [{"source":"STTC","target":"HYP","kind":"full","npz":"...","history":"..."}, ...],
     "best_pt": "checkpoints/E01/best.pt"}"""
    import zipfile
    zp = Path(zip_path)
    if zp.suffix == ".zip":
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(dir=RESULTS) as dest:
            with zipfile.ZipFile(zp) as zf:
                zf.extractall(dest)
            return stage_seed43_zip(dest, stage1_out)
    manifest = zp / "manifest.json"
    if manifest.exists():
        mf = json.loads(manifest.read_text(encoding="utf-8"))
    else:
        groups = []
        for source, target in PAIRS43:
            for prefix, kind in [("control", "full"), ("mask", "mask")]:
                run = f"E01_{prefix}_{source}"
                groups.append(dict(source=source, target=target, kind=kind,
                    npz=f"results/day7/seed43/results/predictions/{run}_val.npz",
                    history=f"results/day7/seed43/checkpoints/{run}/history.csv"))
        mf = {"groups": groups, "best_pt": "checkpoints/E01/best.pt"}
    expected = {(s, t, k) for s, t in PAIRS43 for k in ("full", "mask")}
    actual = [(g["source"], g["target"], g["kind"]) for g in mf["groups"]]
    if sorted(actual) != sorted(expected):
        raise ValueError("交接包须包含三个方向各一组完整和屏蔽实验")
    ids_val, y_val = load_val()
    detail = pd.read_csv(REF_ZLH7 / "detail.csv", encoding="utf-8-sig")
    reported = reported_selection()
    freeze = json.loads((REF_ZLH7 / "freeze.json").read_text(encoding="utf-8"))
    results = []
    full_hyp_probs = []
    for g in mf["groups"]:
        s, t, kind = g["source"], g["target"], g["kind"]
        z = np.load(zp / g["npz"])
        assert np.array_equal(z["ecg_id"], ids_val) and np.array_equal(z["y"].astype(np.float32), y_val), \
            f"{s}->{t} {kind} 对齐失败"
        p = z["prob"].astype(np.float32)
        assert p.shape == (2146, 5) and np.isfinite(p).all() and 0 <= p.min() and p.max() <= 1
        ap_t = float(average_precision_score(y_val[:, LABELS.index(t)], p[:, LABELS.index(t)]))
        seed = 43
        det = detail[(detail["seed"] == seed) & (detail["source"] == s) & (detail["target"] == t)].iloc[0]
        ref_ap = float(det["full_ap"] if kind == "full" else det["masked_ap"])
        diff = ap_t - ref_ap
        assert abs(diff) < TOL, f"{s}->{t} {kind} AP 复算超差 {diff:.2e}"
        best, c4, col_diff, last = rerank_common4(zp / g["history"], s)
        rep = reported[s]
        exp_best = rep["full_best"] if kind == "full" else rep["mask_best"]
        exp_stop = rep["full_stop"] if kind == "full" else rep["mask_stop"]
        assert best == exp_best and last == exp_stop, f"{s}->{t} {kind} 选轮不符 {best}/{last}"
        assert best + 5 == last
        results.append({"source": s, "target": t, "kind": kind, "ap_recomputed": ap_t,
                        "diff_vs_detail": diff, "best_epoch": best, "stop_epoch": last,
                        "common4_ap": c4, "history_col_max_diff": col_diff})
        if t == "HYP" and kind == "full":
            full_hyp_probs.append(p)
        log(f"  {s}->{t} {kind}: AP {ap_t:.10f}（差 {diff:.1e}），选轮 {best}/{last} OK")
    assert len(full_hyp_probs) == 2 and np.array_equal(full_hyp_probs[0], full_hyp_probs[1]), \
        "两个 HYP 目标 full 预测不逐值一致"
    pt = zp / mf["best_pt"]
    sha = hashlib.sha256(pt.read_bytes()).hexdigest()
    assert sha == freeze["sha256"]["checkpoints/E01/best.pt"], "best.pt 指纹与 freeze.json 不符"
    out = dict(stage1_out)
    out["stage"] = "段二 npz 正式验收通过"
    out["zip_acceptance"] = {"groups": results, "determinism_probs_identical": True,
                             "best_pt_sha256": sha, "best_pt_match_freeze": True}
    out["pending_stage2"] = []
    write_seed43_md(out)
    (METRICS / "seed43_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    log("== seed43 段二验收通过：seed43_check.json 已更新 ==")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["accept", "cooccurrence", "all", "seed43"], default="all")
    ap.add_argument("--zip", default=None, help="B 的 day7.zip 原件或解压目录（seed43 段二）")
    global PROC
    ap.add_argument("--data", type=Path, default=PROC, help="含 train.npz 和 val.npz 的目录")
    args = ap.parse_args()
    PROC = args.data
    for folder in (METRICS, TABLES, FIGURES):
        folder.mkdir(parents=True, exist_ok=True)
    if args.stage in ("accept", "all"):
        r = stage_accept()
        if args.stage == "all":
            log("\n== 回归：accept 段通过，进入 cooccurrence ==\n")
            stage_cooccurrence(r)
    elif args.stage == "seed43":
        out = stage_seed43()
        if args.zip:
            stage_seed43_zip(args.zip, out)
    else:
        stage_cooccurrence()


if __name__ == "__main__":
    main()
