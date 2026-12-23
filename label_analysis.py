"""
PTB-XL 标签分析（成员 A 第三天交付）
对应实施方案 4.1 多标签特征、4.2 长尾效应、4.3 标签共现与关联。

口径（已与 prepare_data.py / data_check.md 核对）:
  - 主统计集合 = train (N=17084)；val/test 只做分布对照，不用于调参。
  - 标签顺序固定 NORM, MI, STTC, CD, HYP。
  - LC = mean_i sum_j y_ij；LD = LC / 5；多标签比例 = mean_i(c_i >= 2)。
  - IR_j = (N - n_j) / n_j = neg/pos（即 BCE 的 pos_weight）；IR = max(n_j)/min(n_j)。
  - 共现 C = YᵀY（对角线=各类阳性数）；条件概率 P(B|A)=C[A,B]/C[A,A]（不对称）；
    Lift = P(B|A)/P(B)（对称，以 1 为无关联）。
  - NORM 与异常共现的记录回查 ptbxl_database.csv 的原始 scp_codes。

用法（本机 Python 3.12）:
  python preprocessing/label_analysis.py
"""
import ast
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

LABELS = ["NORM", "MI", "STTC", "CD", "HYP"]
ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
RAW = ROOT / "PTB_XL数据"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
METRICS = RESULTS / "metrics"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def log(msg):
    print(msg, flush=True)


def load_split(name):
    z = np.load(PROC / f"{name}.npz")
    return z["y"].astype(np.float64), z["ecg_id"].astype(np.int64)


# ---------------------------------------------------------------- 统计
def cardinality_stats(y):
    c = y.sum(axis=1)
    n = len(y)
    return {
        "n": int(n),
        "dist": [int((c == k).sum()) for k in range(1, 6)],
        "dist_ratio": [float((c == k).mean()) for k in range(1, 6)],
        "LC": float(c.mean()),
        "LD": float(c.mean() / y.shape[1]),
        "single_ratio": float((c == 1).mean()),
        "multi_ratio": float((c >= 2).mean()),
    }


def long_tail_stats(y):
    pos = y.sum(axis=0).astype(int)
    n = len(y)
    neg = n - pos
    ratio = neg / pos
    order = np.argsort(-pos)
    return {
        "n": int(n),
        "pos": pos.tolist(),
        "neg": neg.tolist(),
        "pos_rate": (pos / n).tolist(),
        "neg_pos_ratio": ratio.tolist(),
        "sqrt_ratio": np.sqrt(ratio).tolist(),
        "IR": float(pos.max() / pos.min()),
        "lowest_freq_label": LABELS[int(np.argmin(pos))],
        "lowest_freq_pos": int(pos.min()),
        "order_desc": [LABELS[i] for i in order],
    }


def cooccurrence_stats(y):
    C = (y.T @ y).astype(np.int64)
    diag = np.diag(C)
    P = C / diag[:, None]
    prev = y.mean(axis=0)
    lift = P / prev[None, :]
    return C, P, lift


def label_combinations(y, topn=15):
    cnt = Counter()
    for row in y.astype(int):
        key = "+".join(LABELS[j] for j in range(len(LABELS)) if row[j] == 1)
        cnt[key] += 1
    return [{"combo": k, "count": int(v), "ratio": v / len(y)}
            for k, v in cnt.most_common(topn)]


def norm_conflict_check(y, ecg_ids):
    """NORM 与异常标签共现的记录，回查原始 scp_codes 看是否为真实多标签。"""
    mask = (y[:, 0] == 1) & (y[:, 1:].sum(axis=1) > 0)
    idx = np.where(mask)[0]
    by_abn = defaultdict(int)
    for i in idx:
        for j in range(1, 5):
            if y[i, j] == 1:
                by_abn[LABELS[j]] += 1

    df = pd.read_csv(RAW / "ptbxl_database.csv", index_col="ecg_id")
    scp = pd.read_csv(RAW / "scp_statements.csv", index_col=0)
    mapping = scp.loc[scp["diagnostic"] == 1, "diagnostic_class"].to_dict()

    rows, code_cnt, combo_cnt = [], Counter(), Counter()
    n_true_conflict = 0
    for i in idx:
        eid = int(ecg_ids[i])
        codes = ast.literal_eval(df.at[eid, "scp_codes"])  # {code: likelihood}
        d_codes = {c: mapping[c] for c in codes if c in mapping}
        classes = set(d_codes.values())
        is_conflict = ("NORM" in classes) and any(c != "NORM" for c in classes)
        n_true_conflict += int(is_conflict)
        abn = "+".join(LABELS[j] for j in range(1, 5) if y[i, j] == 1)
        diag_str = "+".join(sorted(d_codes))
        rows.append({
            "ecg_id": eid,
            "abnormal_labels": abn,
            "diagnostic_codes": diag_str,
            "diagnostic_classes": "+".join(sorted(classes)),
            "is_true_conflict": int(is_conflict),
            "all_scp_codes": " ".join(sorted(codes)),
        })
        for c in d_codes:
            code_cnt[c] += 1
        combo_cnt[diag_str] += 1

    return {
        "total": int(len(idx)),
        "by_abnormal_label": dict(by_abn),
        "n_true_conflict": int(n_true_conflict),
        "top_diagnostic_codes": code_cnt.most_common(10),
        "top_code_combos": combo_cnt.most_common(10),
        "examples": rows[:5],
        "rows": rows,
    }


# ---------------------------------------------------------------- 绘图
def plot_cardinality(cards, path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(1, 6)
    w = 0.26
    for k, name in enumerate(["train", "val", "test"]):
        vals = [v * 100 for v in cards[name]["dist_ratio"]]
        ax.bar(x + (k - 1) * w, vals, w, label=f"{name} (n={cards[name]['n']})")
    ax.set_xticks(x)
    ax.set_xlabel("每条记录阳性标签数")
    ax.set_ylabel("占比 (%)")
    ax.set_title("阳性标签数分布（主口径 train）")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_single_multi(cards, path):
    fig, ax = plt.subplots(figsize=(8, 3.2))
    names = ["train", "val", "test"]
    single = [cards[n]["single_ratio"] * 100 for n in names]
    multi = [cards[n]["multi_ratio"] * 100 for n in names]
    yy = np.arange(len(names))
    ax.barh(yy, single, color="#4c78a8", label="单标签")
    ax.barh(yy, multi, left=single, color="#f58518", label="多标签")
    for i in range(len(names)):
        ax.text(single[i] / 2, i, f"{single[i]:.1f}%", ha="center", va="center", color="white", fontsize=9)
        ax.text(single[i] + multi[i] / 2, i, f"{multi[i]:.1f}%", ha="center", va="center", color="white", fontsize=9)
    ax.set_yticks(yy)
    ax.set_yticklabels(names)
    ax.set_xlim(0, 100)
    ax.set_xlabel("占比 (%)")
    ax.set_title("单标签 vs 多标签比例")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_label_frequency(lt, path):
    pos = np.array(lt["pos"])
    order = np.argsort(-pos)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar([LABELS[i] for i in order], pos[order], color="#4c78a8")
    for b, v in zip(bars, pos[order]):
        ax.text(b.get_x() + b.get_width() / 2, v, str(v), ha="center", va="bottom")
    ax.set_ylabel("训练集阳性数")
    ax.set_title("训练集标签频次（降序）")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_imbalance(lt, path):
    ratio = np.array(lt["neg_pos_ratio"])
    order = np.argsort(-ratio)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar([LABELS[i] for i in order], ratio[order], color="#e45756")
    for b, v in zip(bars, ratio[order]):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom")
    ax.set_ylabel("负正样本比 (N−n)/n")
    ax.set_title(f"各类别不平衡系数 IR_j（IR = max/min = {lt['IR']:.2f}）")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_frequency_vs_ap(lt, path):
    mpath = METRICS / "E01_val_metrics.json"
    if not mpath.exists():
        log("  跳过 frequency_vs_ap：缺少 E01_val_metrics.json")
        return
    m = json.loads(mpath.read_text(encoding="utf-8"))
    ap = {r["label"]: r["ap"] for r in m["per_label"]}
    pos = np.array(lt["pos"])
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for j, name in enumerate(LABELS):
        ax.scatter(pos[j], ap[name], s=80, zorder=3)
        ax.annotate(f"{name}\nAP={ap[name]:.3f}", (pos[j], ap[name]),
                    textcoords="offset points", xytext=(0, 12), ha="center", fontsize=9)
    ax.set_xlabel("训练集阳性数")
    ax.set_ylabel("验证集 AP（E01 基线）")
    ax.set_title("标签频次 vs 验证集 AP")
    ax.set_ylim(min(ap.values()) - 0.04, max(ap.values()) + 0.055)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_cooccurrence(C, path):
    Cm = C.astype(float).copy()
    np.fill_diagonal(Cm, np.nan)
    vmax = np.nanmax(Cm)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.set_facecolor("#f0f0f0")
    im = ax.imshow(Cm, cmap="YlOrRd", vmin=0, vmax=vmax)
    ax.set_xticks(range(5))
    ax.set_xticklabels(LABELS)
    ax.set_yticks(range(5))
    ax.set_yticklabels(LABELS)
    for i in range(5):
        for j in range(5):
            if i == j:
                ax.text(j, i, f"{C[i, j]}\n阳性数", ha="center", va="center", color="#333333", fontsize=9)
            else:
                v = C[i, j]
                ax.text(j, i, str(v), ha="center", va="center",
                        color="white" if v > vmax * 0.55 else "black", fontsize=10)
    ax.set_title("训练集标签共现矩阵 C = Y^T Y（对角线为各类阳性数）")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="共现条数（非对角）")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_lift(lift, path):
    Lm = lift.astype(float).copy()
    np.fill_diagonal(Lm, np.nan)
    lo, hi = float(np.nanmin(Lm)), float(np.nanmax(Lm))
    norm = TwoSlopeNorm(vmin=lo, vcenter=1.0, vmax=hi)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.set_facecolor("#f0f0f0")
    im = ax.imshow(Lm, cmap="RdBu_r", norm=norm)
    ax.set_xticks(range(5))
    ax.set_xticklabels(LABELS)
    ax.set_yticks(range(5))
    ax.set_yticklabels(LABELS)
    for i in range(5):
        for j in range(5):
            if i == j:
                ax.text(j, i, "—", ha="center", va="center", color="#666666")
            else:
                ax.text(j, i, f"{lift[i, j]:.2f}", ha="center", va="center", fontsize=10)
    ax.set_title("训练集 Lift = P(B|A)/P(B)（对角线不评估；Lift>1 正关联）")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Lift")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_upset(y, path, topk=15):
    """手工绘制 UpSet 图：上方为组合频数柱状图，下方为标签成员点阵。"""
    cnt = Counter()
    for row in y.astype(int):
        cnt[tuple(LABELS[j] for j in range(5) if row[j] == 1)] += 1
    top = cnt.most_common(topk)
    n = len(top)
    x = np.arange(n)
    counts = [v for _, v in top]

    fig = plt.figure(figsize=(12, 7))
    gs = fig.add_gridspec(2, 1, height_ratios=[2.2, 1.4])
    ax_bar = fig.add_subplot(gs[0])
    ax_mat = fig.add_subplot(gs[1], sharex=ax_bar)

    ax_bar.bar(x, counts, color="#4c78a8")
    for i, v in enumerate(counts):
        ax_bar.text(i, v, str(v), ha="center", va="bottom", fontsize=8)
    ax_bar.set_ylabel("条数")
    ax_bar.set_title("训练集高频标签组合 UpSet 图（按频次降序）", fontsize=13)
    ax_bar.grid(axis="y", alpha=0.25)
    ax_bar.tick_params(axis="x", labelbottom=False)

    for i, (combo, _) in enumerate(top):
        ys_pos = [LABELS.index(l) for l in combo]
        ax_mat.plot([i, i], [min(ys_pos), max(ys_pos)], color="#4c78a8", lw=1.0, zorder=1)
        for j in range(5):
            on = LABELS[j] in combo
            ax_mat.scatter(i, j, s=55 if on else 16,
                           color="#2c5f8a" if on else "#d5d5d5", zorder=3)
    ax_mat.set_yticks(range(5))
    ax_mat.set_yticklabels(LABELS, fontsize=9)
    ax_mat.set_ylim(4.7, -0.7)
    ax_mat.set_xticks(x)
    ax_mat.set_xticklabels(["+".join(c) for c, _ in top], rotation=55, ha="right", fontsize=7.5)
    ax_mat.set_xlabel("标签组合")
    ax_mat.set_xlim(-0.7, n - 0.3)
    for sp in ("top", "right"):
        ax_mat.spines[sp].set_visible(False)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.92, bottom=0.24, hspace=0.06)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return True


# ---------------------------------------------------------------- 写表
def fmt_pct(v):
    return f"{v * 100:.2f}%"


def write_tables(cards, lt, C, P, lift, combos, ncc):
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    METRICS.mkdir(parents=True, exist_ok=True)

    # 动态找出最强/次强正关联标签对（避免硬编码数字随数据失效）
    off = lift.copy()
    np.fill_diagonal(off, -np.inf)
    i1, j1 = np.unravel_index(int(np.argmax(off)), off.shape)
    rest = np.ones_like(off, dtype=bool)
    rest[i1, j1] = rest[j1, i1] = False
    np.fill_diagonal(rest, False)
    off2 = np.where(rest, lift, -np.inf)
    i2, j2 = np.unravel_index(int(np.argmax(off2)), off2.shape)

    # 1. label_cardinality.md
    lines = ["# 多标签分布统计（train 为主口径，val/test 仅对照）", "",
             "| 集合 | N | c=1 | c=2 | c=3 | c=4 | c=5 | LC | LD | 单标签比例 | 多标签比例 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in ["train", "val", "test"]:
        c = cards[name]
        lines.append(
            f"| {name} | {c['n']} | " + " | ".join(str(x) for x in c["dist"]) +
            f" | {c['LC']:.4f} | {c['LD']:.4f} | {fmt_pct(c['single_ratio'])} | {fmt_pct(c['multi_ratio'])} |")
    lines += ["", "说明：c 为每条记录阳性标签数（1~5）；LC 为标签基数；LD = LC/5 为标签密度。", ""]
    (TABLES / "label_cardinality.md").write_text("\n".join(lines), encoding="utf-8")

    # 2. long_tail.md
    lines = ["# 长尾效应分析（训练集 N=17084）", "",
             "| 标签 | 阳性 n | 阴性 N−n | 阳性率 | 负正样本比 IR_j | sqrt(IR_j) |", "|---|---:|---:|---:|---:|---:|"]
    for j, name in enumerate(LABELS):
        lines.append(f"| {name} | {lt['pos'][j]} | {lt['neg'][j]} | {fmt_pct(lt['pos_rate'][j])} | "
                     f"{lt['neg_pos_ratio'][j]:.4f} | {lt['sqrt_ratio'][j]:.4f} |")
    lines += ["", f"- 不平衡比 IR = max(n)/min(n) = {lt['IR']:.4f}",
              f"- 低频标签（训练集阳性数最少）：**{lt['lowest_freq_label']}**（n={lt['lowest_freq_pos']}）",
              "- 用途：`neg/pos` 作为 Weighted BCE（E02）的 pos_weight；`sqrt` 作为 Sqrt-Weighted BCE（E04）的权重。", ""]
    (TABLES / "long_tail.md").write_text("\n".join(lines), encoding="utf-8")

    # 3. cooccurrence.md
    lines = ["# 标签共现与关联（训练集）", "", "## 共现矩阵 C = YᵀY（对角线=阳性数）", "",
             "|  | " + " | ".join(LABELS) + " |", "|---|" + "---:|" * 5]
    for i in range(5):
        lines.append(f"| {LABELS[i]} | " + " | ".join(str(int(C[i, j])) for j in range(5)) + " |")
    lines += ["", "## 条件概率 P(B|A)（行=A，列=B；不对称）", "",
              "|  | " + " | ".join(LABELS) + " |", "|---|" + "---:|" * 5]
    for i in range(5):
        lines.append(f"| {LABELS[i]} | " + " | ".join(f"{P[i, j]:.3f}" for j in range(5)) + " |")
    lines += ["", "## Lift = P(B|A)/P(B)（对称；>1 正关联，=1 独立，<1 负关联）", "",
              "|  | " + " | ".join(LABELS) + " |", "|---|" + "---:|" * 5]
    for i in range(5):
        lines.append(f"| {LABELS[i]} | " + " | ".join("—" if i == j else f"{lift[i, j]:.3f}" for j in range(5)) + " |")
    lines += ["", f"重点：{LABELS[i1]}↔{LABELS[j1]} Lift={lift[i1, j1]:.3f}（共现 {int(C[i1, j1])}），"
                  f"{LABELS[i2]}↔{LABELS[j2]} Lift={lift[i2, j2]:.3f}（共现 {int(C[i2, j2])}）；"
                  f"NORM 与异常标签基本互斥（Lift 最大 {lift[0, 1:].max():.3f}）。"
                  f"注意 P({LABELS[j1]}|{LABELS[i1]})={P[i1, j1]:.3f} 与 "
                  f"P({LABELS[i1]}|{LABELS[j1]})={P[j1, i1]:.3f} 方向不同；统计关联不能解释为医学因果。", ""]
    (TABLES / "cooccurrence.md").write_text("\n".join(lines), encoding="utf-8")

    # 4. norm_conflict.md
    lines = ["# NORM 与异常标签共现核查（训练集）", "",
             f"- 共现记录总数：{ncc['total']}",
             "- 按异常标签分类：" + "，".join(f"{k} {v}" for k, v in ncc["by_abnormal_label"].items()),
             f"- 回查原始 scp_codes：同时含 NORM 类与其他类诊断码的记录 {ncc['n_true_conflict']} 条"
             f"（占共现记录 {ncc['n_true_conflict'] / max(1, ncc['total']) * 100:.1f}%）",
             "", "## 最常见的诊断代码（回查后）", ""]
    for code, cnt in ncc["top_diagnostic_codes"]:
        lines.append(f"- {code}: {cnt}")
    lines += ["", "## 最常见的诊断代码组合", ""]
    for combo, cnt in ncc["top_code_combos"]:
        lines.append(f"- {combo}: {cnt}")
    lines += ["", "## 示例（前 5 条）", "",
              "| ecg_id | 异常标签 | 诊断代码 | 全部 scp_codes |", "|---:|---|---|---|"]
    for r in ncc["examples"]:
        lines.append(f"| {r['ecg_id']} | {r['abnormal_labels']} | {r['diagnostic_codes']} | {r['all_scp_codes']} |")
    lines += ["", "完整清单见 `norm_conflict_ecg_ids.csv`。结论：这些是 PTB-XL 原始 scp_codes 中 NORM 与异常诊断码同时出现造成的"
                  "标签重叠，不是映射错误；报告按标签噪声/诊断重叠讨论，不下医学因果结论。", ""]
    (TABLES / "norm_conflict.md").write_text("\n".join(lines), encoding="utf-8")
    pd.DataFrame(ncc["rows"]).to_csv(TABLES / "norm_conflict_ecg_ids.csv", index=False, encoding="utf-8-sig")

    # 5. 汇总表 label_analysis.md
    c = cards["train"]
    lines = ["# 标签分析汇总（成员 A 第三天）", "",
             f"数据：train {cards['train']['n']} / val {cards['val']['n']} / test {cards['test']['n']}；"
             "标签顺序 NORM, MI, STTC, CD, HYP。主统计集合 = train，val/test 只做分布对照。", "",
             "## 1. 多标签特征（train）", "",
             f"- 阳性标签数分布 c=1..5：" + " / ".join(str(x) for x in c["dist"]),
             f"- 标签基数 LC = {c['LC']:.4f}；标签密度 LD = {c['LD']:.4f}；"
             f"单标签 {fmt_pct(c['single_ratio'])}，多标签 {fmt_pct(c['multi_ratio'])}",
             "", "## 2. 长尾特征（train）", "",
             f"- IR = {lt['IR']:.4f}；低频标签 = {lt['lowest_freq_label']}（n={lt['lowest_freq_pos']}，"
             f"阳性率 {fmt_pct(lt['pos_rate'][int(np.argmin(lt['pos']))])}，IR_j={max(lt['neg_pos_ratio']):.2f}）",
             "- 权重（pos_weight / sqrt）：" + "；".join(
                 f"{LABELS[j]} {lt['neg_pos_ratio'][j]:.2f}/{lt['sqrt_ratio'][j]:.2f}" for j in range(5)),
             "", "## 3. 共现与关联（train）", "",
             f"- 最强正关联：{LABELS[i1]}↔{LABELS[j1]} Lift={lift[i1, j1]:.2f}（共现 {int(C[i1, j1])}）；"
             f"次强：{LABELS[i2]}↔{LABELS[j2]} Lift={lift[i2, j2]:.2f}（共现 {int(C[i2, j2])}）",
             "- 条件概率不对称、Lift 对称；NORM 与异常共现 "
             f"{ncc['total']} 条（NORM&CD {ncc['by_abnormal_label'].get('CD', 0)}），已回查原始 scp_codes",
             "", "## 4. 高频标签组合（train，Top 8）", "",
             "| 组合 | 条数 | 占比 |", "|---|---:|---:|"]
    for x in combos[:8]:
        lines.append(f"| {x['combo']} | {x['count']} | {fmt_pct(x['ratio'])} |")
    lines += ["", "## 5. 产出文件", "",
              "- 表：`label_cardinality.md`、`long_tail.md`、`cooccurrence.md`、`norm_conflict.md`、`norm_conflict_ecg_ids.csv`",
              "- 图：`label_cardinality.png`、`single_multi_ratio.png`、`label_frequency.png`、`imbalance_ratio.png`、"
              "`frequency_vs_ap.png`、`cooccurrence_heatmap.png`、`lift_heatmap.png`、`upset_combinations.png`",
              "- 给 B 的权重：`results/metrics/class_weights.json` / `.npz`", ""]
    (TABLES / "label_analysis.md").write_text("\n".join(lines), encoding="utf-8")

    # 6. JSON + 权重文件
    payload = {
        "label_order": LABELS,
        "main_set": "train",
        "cardinality": cards,
        "long_tail": lt,
        "cooccurrence": {"matrix": C.tolist(), "conditional_prob": np.round(P, 6).tolist(),
                         "lift": np.round(lift, 6).tolist()},
        "top_combinations": combos,
        "norm_conflict": {k: v for k, v in ncc.items() if k not in ("rows", "examples")},
    }
    (METRICS / "label_analysis.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(METRICS / "class_weights.json", "w", encoding="utf-8") as f:
        json.dump({"labels": LABELS, "source": "train N=17084",
                   "pos_weight": [round(x, 6) for x in lt["neg_pos_ratio"]],
                   "sqrt_pos_weight": [round(x, 6) for x in lt["sqrt_ratio"]]}, f,
                  ensure_ascii=False, indent=2)
    np.savez(METRICS / "class_weights.npz", labels=np.array(LABELS),
             pos_weight=np.array(lt["neg_pos_ratio"], dtype=np.float32),
             sqrt_pos_weight=np.array(lt["sqrt_ratio"], dtype=np.float32))
    log(f"  表与权重已写入 {TABLES} / {METRICS}")


def main():
    log("=== 读取 train / val / test 标签 ===")
    ys, ids = {}, {}
    for name in ["train", "val", "test"]:
        ys[name], ids[name] = load_split(name)
        log(f"  {name}: {ys[name].shape}")

    log("=== 多标签分布 ===")
    cards = {name: cardinality_stats(ys[name]) for name in ["train", "val", "test"]}
    for name in ["train", "val", "test"]:
        c = cards[name]
        log(f"  {name}: LC={c['LC']:.4f} LD={c['LD']:.4f} 多标签={c['multi_ratio']:.4f} dist={c['dist']}")

    log("=== 长尾效应（train）===")
    lt = long_tail_stats(ys["train"])
    log(f"  IR={lt['IR']:.4f} 低频={lt['lowest_freq_label']} 权重={[round(x,3) for x in lt['neg_pos_ratio']]}")

    log("=== 共现与关联（train）===")
    C, P, lift = cooccurrence_stats(ys["train"])
    log(f"  C 对角线={np.diag(C).tolist()}  Lift 对称误差={np.abs(lift - lift.T).max():.2e}")

    log("=== 高频组合 ===")
    combos = label_combinations(ys["train"], 15)
    log("  " + ", ".join(f"{x['combo']}:{x['count']}" for x in combos[:5]))

    log("=== NORM 与异常共现核查（回查原始 scp_codes）===")
    ncc = norm_conflict_check(ys["train"], ids["train"])
    log(f"  共现 {ncc['total']} 条；回查真实重叠 {ncc['n_true_conflict']} 条；"
        f"top 代码 {ncc['top_diagnostic_codes'][:5]}")

    log("=== 绘图 ===")
    plot_cardinality(cards, FIGURES / "label_cardinality.png")
    plot_single_multi(cards, FIGURES / "single_multi_ratio.png")
    plot_label_frequency(lt, FIGURES / "label_frequency.png")
    plot_imbalance(lt, FIGURES / "imbalance_ratio.png")
    plot_frequency_vs_ap(lt, FIGURES / "frequency_vs_ap.png")
    plot_cooccurrence(C, FIGURES / "cooccurrence_heatmap.png")
    plot_lift(lift, FIGURES / "lift_heatmap.png")
    ok = plot_upset(ys["train"], FIGURES / "upset_combinations.png")
    log(f"  图已保存，UpSet={'OK' if ok else '跳过'}")

    write_tables(cards, lt, C, P, lift, combos, ncc)
    log("=== 完成 ===")


if __name__ == "__main__":
    main()
