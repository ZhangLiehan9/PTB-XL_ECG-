"""
PTB-XL 五标签 ECG 数据预处理（成员 A 交付）
对应技术方案 v1.0 第 1 节与第 4 节、实施方案 3.1-3.4。

输出：
  data/processed/{train,val,test}.npz   完整数据
  data/processed/stats.npz              训练集标准化参数
  data/processed/smoke/{train,val}.npz  联调小样本（128/64）
  data/processed/reports/*              检查报告

每个 npz 字段：
  x          float32 (N,12,1000)
  y          float32 (N,5)   多热，顺序 NORM MI STTC CD HYP
  ecg_id     int64   (N,)
  patient_id int64   (N,)

用法：
  python prepare_data.py --mode smoke   # 先算训练集统计量，再出联调小样本
  python prepare_data.py --mode full    # 完整三集合
  python prepare_data.py --mode all     # 两者都做
"""
import argparse
import ast
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

warnings.filterwarnings("ignore")

LABELS = ["NORM", "MI", "STTC", "CD", "HYP"]
LEADS = ["I", "II", "III", "AVR", "AVL", "AVF",
         "V1", "V2", "V3", "V4", "V5", "V6"]
SEED = 42
EPS = 1e-8

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "PTB_XL数据"
OUT_ROOT = ROOT / "data" / "processed"
SMOKE_ROOT = OUT_ROOT / "smoke"
REPORT_ROOT = OUT_ROOT / "reports"


def log(msg):
    print(msg, flush=True)


def build_labels():
    df = pd.read_csv(DATA_ROOT / "ptbxl_database.csv", index_col="ecg_id")
    scp = pd.read_csv(DATA_ROOT / "scp_statements.csv", index_col=0)
    scp = scp[scp["diagnostic"] == 1]
    mapping = scp["diagnostic_class"].to_dict()

    def encode(codes):
        codes = ast.literal_eval(codes)
        classes = {mapping[c] for c in codes if c in mapping}
        return np.array([int(l in classes) for l in LABELS], dtype=np.float32)

    Y = np.stack(df["scp_codes"].apply(encode))
    keep = Y.sum(axis=1) > 0
    n_drop = int((~keep).sum())
    df = df.loc[keep].copy()
    Y = Y[keep]
    assert df["patient_id"].notna().all(), "存在空 patient_id"
    assert df.index.is_unique, "ecg_id 不唯一"
    return df, Y, n_drop


def make_split(df):
    tr = df["strat_fold"].between(1, 8).to_numpy()
    va = df["strat_fold"].eq(9).to_numpy()
    te = df["strat_fold"].eq(10).to_numpy()
    assert (tr | va | te).all(), "存在未划分记录"
    patient_sets = [set(df.loc[m, "patient_id"].astype(np.int64)) for m in (tr, va, te)]
    assert not (patient_sets[0] & patient_sets[1]), "train/val 患者交叉"
    assert not (patient_sets[0] & patient_sets[2]), "train/test 患者交叉"
    assert not (patient_sets[1] & patient_sets[2]), "val/test 患者交叉"
    return tr, va, te, patient_sets


def read_signal(rel_path):
    rec = wfdb.rdrecord(str(DATA_ROOT / rel_path), physical=True)
    if rec.fs != 100:
        raise ValueError(f"采样率非 100Hz: {rec.fs}")
    if [s.upper() for s in rec.sig_name] != LEADS:
        raise ValueError(f"导联顺序异常: {rec.sig_name}")
    sig = np.asarray(rec.p_signal, dtype=np.float64).T  # (12,1000)
    if sig.shape != (12, 1000):
        raise ValueError(f"波形形状异常: {sig.shape}，应为 (12, 1000)")
    if not np.isfinite(sig).all():
        raise ValueError("波形含非有限值")
    return sig


def compute_stats(df, tr):
    """仅用训练集、跨记录跨时间、按导联计算均值与总体标准差。"""
    total = np.zeros(12, dtype=np.float64)
    total_sq = np.zeros(12, dtype=np.float64)
    n = 0
    excluded = []
    fn_col = df["filename_lr"].to_numpy()
    idx = np.where(tr)[0]
    t0 = time.time()
    for j, k in enumerate(idx):
        try:
            sig = read_signal(fn_col[k])
        except Exception as e:
            excluded.append({"ecg_id": int(df.index[k]), "reason": str(e)})
            continue
        total += sig.sum(axis=1)
        total_sq += (sig * sig).sum(axis=1)
        n += 1
        if (j + 1) % 3000 == 0:
            log(f"  统计量进度 {j+1}/{len(idx)}  用时 {time.time()-t0:.0f}s")
    n_samples = n * 1000  # total 累加的是每条导联 1000 个采样点之和，须按总采样点数归一
    mean = total / n_samples
    std = np.sqrt(np.maximum(total_sq / n_samples - mean * mean, 0.0))
    std = np.maximum(std, EPS)
    log(f"  统计量完成：有效 {n} 条（{n_samples} 采样点），排除 {len(excluded)} 条，用时 {time.time()-t0:.0f}s")
    return mean.astype(np.float32), std.astype(np.float32), n, excluded


def standardize(sig, mean, std):
    return ((sig - mean[:, None]) / std[:, None]).astype(np.float32)


def save_npz(path, xs, ys, ecg_ids, patient_ids):
    x = np.asarray(xs, dtype=np.float32)
    y = np.asarray(ys, dtype=np.float32)
    eid = np.asarray(ecg_ids, dtype=np.int64)
    pid = np.asarray(patient_ids, dtype=np.int64)
    assert x.shape == (len(y), 12, 1000)
    assert y.shape == (len(y), 5)
    assert eid.shape == (len(y),) and pid.shape == (len(y),)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, x=x, y=y, ecg_id=eid, patient_id=pid)
    log(f"  已保存 {path}  shape={x.shape}")


def pick_balanced(df, Y, mask, n, rng):
    """从集合内分层抽样，保证每类都有阳性；患者不重复。"""
    idx_all = np.where(mask)[0]
    yy = Y[idx_all]
    pid = df["patient_id"].to_numpy()[idx_all]
    L = yy.shape[1]
    rate = yy.mean(axis=0)
    quota = np.maximum(6, np.floor(n * rate * 0.5).astype(int))
    chosen = set()
    used_patients = set()

    for j in np.argsort(yy.sum(axis=0)):  # 稀有类优先
        cand = np.where(yy[:, j] == 1)[0]
        cand = [i for i in cand if i not in chosen and pid[i] not in used_patients]
        rng.shuffle(cand)
        for i in cand[: quota[j]]:
            chosen.add(i)
            used_patients.add(pid[i])

    rest = [i for i in range(len(idx_all)) if i not in chosen and pid[i] not in used_patients]
    rng.shuffle(rest)
    need = n - len(chosen)
    if need > 0:
        for i in rest[:need]:
            chosen.add(i)
            used_patients.add(pid[i])
    elif need < 0:
        chosen = set(sorted(chosen)[:n])

    sel_local = sorted(chosen)
    return idx_all[sel_local]


def build_full_split(df, Y, mask, mean, std, name):
    """逐条读取波形并标准化；读取失败的记录排除并记录，保持波形/标签/编号对齐。"""
    fn_col = df["filename_lr"].to_numpy()
    eid = df.index.to_numpy()
    pid = df["patient_id"].to_numpy().astype(np.int64)
    xs, keep, excluded = [], [], []
    idx = np.where(mask)[0]
    for j, k in enumerate(idx):
        try:
            sig = read_signal(fn_col[k])
        except Exception as e:
            excluded.append({"ecg_id": int(eid[k]), "reason": str(e)})
            log(f"  {name} 排除 ecg_id={eid[k]}: {e}")
            continue
        xs.append(standardize(sig, mean, std))
        keep.append(k)
        if (j + 1) % 4000 == 0:
            log(f"  {name} {j+1}/{len(idx)}")
    keep = np.asarray(keep, dtype=int)
    return xs, Y[keep], eid[keep], pid[keep], excluded


def pos_neg_table(Y, name):
    pos = Y.sum(axis=0).astype(int)
    neg = len(Y) - pos
    return {"集合": name, "样本数": len(Y),
            **{l: {"阳性": int(pos[i]), "阴性": int(neg[i])} for i, l in enumerate(LABELS)}}


def write_report(stats_info, check_info, smoke_tables, full_tables, full_excluded=None):
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    payload = {
        "标签顺序": LABELS,
        "导联顺序": LEADS,
        "采样率_Hz": 100,
        "单样本形状": [12, 1000],
        "statistics": stats_info,
        "split_check": check_info,
        "smoke_tables": smoke_tables,
        "full_tables": full_tables,
        "full_excluded": full_excluded or {},
    }
    with open(REPORT_ROOT / "data_check.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    lines = ["# PTB-XL 数据预处理检查报告", ""]
    lines.append("## 1. 过滤与划分")
    lines.append(f"- 原始记录：{check_info['原始记录数']}，无有效标签剔除：{check_info['无有效标签数']}，过滤后：{check_info['过滤后记录数']}")
    lines.append(f"- 划分：train(fold 1-8) {check_info['train样本数']}，val(fold 9) {check_info['val样本数']}，test(fold 10) {check_info['test样本数']}")
    lines.append(f"- 患者数：train {check_info['train患者数']}，val {check_info['val患者数']}，test {check_info['test患者数']}")
    lines.append(f"- 患者交集：train∩val={check_info['患者交集_train_val']}，train∩test={check_info['患者交集_train_test']}，val∩test={check_info['患者交集_val_test']}")
    lines.append(f"- 波形缺失/异常排除（统计量阶段）：train {len(stats_info['排除清单'])} 条")
    if full_excluded:
        lines.append("- 波形缺失/异常排除（数据集构建阶段）：" +
                     "，".join(f"{k} {len(v)} 条" for k, v in full_excluded.items()))
    lines.append("")
    lines.append("## 2. 标准化（仅用训练集统计量）")
    lines.append(f"- 有效训练记录：{stats_info['参与统计记录数']}")
    lines.append("- mean = [" + ", ".join(f"{v:.4f}" for v in stats_info["mean"]) + "]")
    lines.append("- std  = [" + ", ".join(f"{v:.4f}" for v in stats_info["std"]) + "]")
    lines.append("- 公式：x' = (x - mean) / max(std, 1e-8)")
    lines.append("")
    for title, tables in [("3. 完整集合各类阳性/阴性", full_tables),
                          ("4. 联调小样本各类阳性/阴性", smoke_tables)]:
        lines.append(f"## {title}")
        lines.append("")
        lines.append("| 集合 | 样本数 | " + " | ".join(f"{l}(阳/阴)" for l in LABELS) + " |")
        lines.append("|---|---:|" + "---:|" * len(LABELS))
        for t in tables:
            cells = [f"{t[l]['阳性']}/{t[l]['阴性']}" for l in LABELS]
            lines.append(f"| {t['集合']} | {t['样本数']} | " + " | ".join(cells) + " |")
        lines.append("")
    if stats_info["排除清单"]:
        lines.append("## 5. 排除清单（前 20 条）")
        lines.append("")
        for e in stats_info["排除清单"][:20]:
            lines.append(f"- ecg_id={e['ecg_id']}: {e['reason']}")
        lines.append("")
    with open(REPORT_ROOT / "data_check.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    log(f"  报告已写入 {REPORT_ROOT}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "full", "all"], default="all")
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)

    log("=== 读取元数据与标签映射 ===")
    df, Y, n_drop = build_labels()
    tr, va, te, psets = make_split(df)
    log(f"  过滤后 {len(df)} 条；train {tr.sum()} / val {va.sum()} / test {te.sum()}")
    log("  患者无交叉检查通过")

    check_info = {
        "原始记录数": int(len(df) + n_drop),
        "无有效标签数": n_drop,
        "过滤后记录数": int(len(df)),
        "train样本数": int(tr.sum()),
        "val样本数": int(va.sum()),
        "test样本数": int(te.sum()),
        "train患者数": len(psets[0]),
        "val患者数": len(psets[1]),
        "test患者数": len(psets[2]),
        "患者交集_train_val": len(psets[0] & psets[1]),
        "患者交集_train_test": len(psets[0] & psets[2]),
        "患者交集_val_test": len(psets[1] & psets[2]),
    }

    prev_report = {}
    prev_path = REPORT_ROOT / "data_check.json"
    if prev_path.exists():
        try:
            prev_report = json.loads(prev_path.read_text(encoding="utf-8"))
        except Exception:
            prev_report = {}

    stats_path = OUT_ROOT / "stats.npz"
    if stats_path.exists():
        log("=== 复用已有 stats.npz ===")
        z = np.load(stats_path)
        mean, std = z["mean"], z["std"]
        stats_info = {
            "参与统计记录数": int(z["n"]) if "n" in z else int(tr.sum()),
            "mean": mean.tolist(), "std": std.tolist(),
            "排除清单": prev_report.get("statistics", {}).get("排除清单", []),
        }
    else:
        log("=== 计算训练集统计量（only train） ===")
        mean, std, n_valid, excluded = compute_stats(df, tr)
        np.savez(stats_path, mean=mean, std=std, n=np.array(n_valid))
        stats_info = {
            "参与统计记录数": n_valid,
            "mean": mean.tolist(), "std": std.tolist(), "排除清单": excluded,
        }

    full_tables = []
    smoke_tables = []
    full_excluded = {}

    if args.mode in ("full", "all"):
        log("=== 生成完整数据集 ===")
        full_excluded = {}
        for name, mask in [("train", tr), ("val", va), ("test", te)]:
            xs, Yk, eidk, pidk, excluded = build_full_split(df, Y, mask, mean, std, name)
            save_npz(OUT_ROOT / f"{name}.npz", xs, Yk, eidk, pidk)
            full_tables.append(pos_neg_table(Yk, name))
            full_excluded[name] = excluded
        log("SMOKE_READY")  # 标记：完整数据已产出，小样本可立即联调

    if args.mode in ("smoke", "all"):
        log("=== 生成联调小样本（128 训练 / 64 验证） ===")
        rng = np.random.default_rng(SEED)
        fn_col = df["filename_lr"].to_numpy()
        eid = df.index.to_numpy()
        pid = df["patient_id"].to_numpy().astype(np.int64)
        sel_tr = pick_balanced(df, Y, tr, 128, rng)
        sel_va = pick_balanced(df, Y, va, 64, rng)
        p_tr = set(pid[sel_tr]); p_va = set(pid[sel_va])
        assert not (p_tr & p_va), "小样本患者重叠"
        for name, sel in [("train", sel_tr), ("val", sel_va)]:
            xs = [standardize(read_signal(fn_col[k]), mean, std) for k in sel]
            save_npz(SMOKE_ROOT / f"{name}.npz", xs, Y[sel], eid[sel], pid[sel])
            smoke_tables.append(pos_neg_table(Y[sel], name))
        log(f"  小样本患者无交叉检查通过：train {len(p_tr)} 人 / val {len(p_va)} 人")
        for t in smoke_tables:
            log(f"  {t['集合']}: 每类阳性 " +
                ", ".join(f"{l}={t[l]['阳性']}" for l in LABELS))

    # 单独跑 smoke 时保留上次全量运行的表格与排除记录，避免报告被空表覆盖
    if args.mode == "smoke" and prev_report:
        if not full_tables:
            full_tables = prev_report.get("full_tables", [])
        if not full_excluded:
            full_excluded = prev_report.get("full_excluded", {})

    write_report(stats_info, check_info, smoke_tables, full_tables, full_excluded)
    log("=== 全部完成 ===")


if __name__ == "__main__":
    main()
