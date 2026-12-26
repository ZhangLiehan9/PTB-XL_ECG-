"""From the repository root: python evaluation/day6.py"""
import csv
import argparse
import subprocess
import sys
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from sklearn.metrics import average_precision_score

from verify_day5 import blob, rows


DATA = Path("ToB联调包/npz")
ROOT = Path("results/day6")
OUT = Path("docs/day6")
BASE = yaml.safe_load(Path("configs/baseline.yaml").read_text())
LABELS = BASE["labels"]


def save(name, header, records):
    with (OUT / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(records)


def association():
    with np.load(DATA / "train.npz") as data:
        y = data["y"].astype(int)
    np.testing.assert_equal(y.shape, (17084, 5))
    counts = y.T @ y
    n = counts.diagonal()
    lift = len(y) * counts / np.outer(n, n)
    save("pairs", ["A", "B", "count", "P(B|A)", "P(A|B)", "lift"],
         ([LABELS[i], LABELS[j], counts[i,j], counts[i,j]/n[i], counts[i,j]/n[j], lift[i,j]]
          for i, j in combinations(range(5), 2)))
    patterns, freq = np.unique(y, axis=0, return_counts=True)
    save("combinations", ["labels", "count", "fraction"],
         (["+".join(np.array(LABELS)[patterns[k].astype(bool)]), freq[k], freq[k]/len(y)]
          for k in np.argsort(-freq)))
    return lift


def verify(source, masked, ids, y, *, paired_root=None, base=BASE):
    run = "E01_mask_" + source if masked else "E01"
    root = ROOT if masked else Path(".")
    if paired_root is not None:
        root = paired_root
        if not masked:
            run = "E01_control_" + source
    folder = root / "checkpoints" / run
    keep = [s for s in LABELS if s != source]
    cfg = dict(base, experiment="E01")
    if masked or paired_root is not None:
        cfg.update(run=run, monitor="val_common_macro_ap", monitor_labels=keep,
                   mask_label=source if masked else None, excluded_from_monitor=source)
    if yaml.safe_load((folder / "config.yaml").read_text()) != cfg:
        raise ValueError(run + " configuration mismatch")
    history = rows((folder / "history.csv").read_bytes())
    best = -1
    for epoch, row in enumerate(history, 1):
        np.testing.assert_equal(int(row["epoch"]), epoch)
        score = np.mean([float(row["AP_"+s]) for s in keep])
        if masked or paired_root is not None:
            np.testing.assert_allclose(score, float(row[cfg["monitor"]]))
        if score > best:
            best, selected = score, epoch
        if epoch - selected == cfg["patience"]:
            break
    if not history or len(history) > cfg["epochs"] or epoch != len(history) or (epoch < cfg["epochs"] and epoch-selected != cfg["patience"]):
        raise ValueError(run + " incomplete or inconsistent early stopping")
    path = root / "results/predictions" / (run + "_val.npz")
    with np.load(path) as data:
        np.testing.assert_array_equal(ids, data["ecg_id"])
        np.testing.assert_array_equal(y, data["y"])
        p = data["prob"]
    if p.shape != y.shape or not ((p >= 0) & (p <= 1)).all():
        raise ValueError(run + " invalid probabilities")
    ap = average_precision_score(y, p, average=None)
    np.testing.assert_allclose(ap, [float(history[selected-1]["AP_"+s]) for s in LABELS],
                               atol=1e-6, rtol=0)
    print(run, source, selected, epoch, best)
    return ap, p, selected, epoch, best


def plot(matrix):
    fig, ax = plt.subplots(figsize=(7, 5.6), layout="constrained")
    limit = max(abs(matrix[np.isfinite(matrix)]).max(), 1e-6)
    im = ax.imshow(matrix, cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.set(xticks=range(5), yticks=range(5), xticklabels=LABELS, yticklabels=LABELS,
           xlabel="Evaluation target", ylabel="Masked supervision",
           title="Validation AP difference (full minus masked) | seed 42")
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, "—" if i == j else f"{value:+.4f}", ha="center", va="center",
                color="white" if abs(value) > .6*limit else "black")
    fig.colorbar(im, ax=ax, label="ΔAP")
    fig.savefig(OUT / "contribution.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    lift = association()
    with np.load(DATA / "val.npz") as data:
        ids, y = data["ecg_id"], data["y"]
    np.testing.assert_equal(y.shape, (2146, 5))
    np.testing.assert_equal(len(np.unique(ids)), len(y))
    groups = np.where(y[:, 2], "伴STTC", np.where(y.sum(1)==1, "仅HYP", "其他组合"))
    positive = y[:, 4] == 1
    ref = rows(blob("tables/hyp_subgroup_ecg_ids.csv", "acca96c"))
    np.testing.assert_equal(len(ref), int(positive.sum()))
    np.testing.assert_equal({int(r["ecg_id"]): r["group"] for r in ref},
                            dict(zip(ids[positive].tolist(), groups[positive].tolist())))
    matrix = np.full((5,5), np.nan)
    detail, selection, subgroup = [], [], []
    controls = {s: verify(s, False, ids, y) for s in LABELS}
    if args.check:
        return
    for source in ["STTC", "HYP", "MI", "CD", "NORM"]:
        i = LABELS.index(source)
        run = "E01_mask_" + source
        if not (ROOT / "results/predictions" / (run + "_val.npz")).exists():
            if not args.train:
                raise SystemExit(f"Missing {run}. Run python evaluation/day6.py --train")
            subprocess.run([sys.executable, "train.py", "--experiment", "E01",
                            "--mask-label", source, "--data", str(DATA),
                            "--output", str(ROOT)], check=True)
        full, p, *control = controls[source]
        masked, q, *ablation = verify(source, True, ids, y)
        selection.append([source, *control, *ablation])
        for j, target in enumerate(LABELS):
            if i != j:
                matrix[i,j] = full[j] - masked[j]
                detail.append([source, target, full[j], masked[j], matrix[i,j], lift[i,j]])
        save("progress", ["source","target","full_ap","masked_ap","delta_ap","lift"], detail)
        if source == "STTC":
            for group in np.unique(groups[positive]):
                idx = positive & (groups == group)
                a, b = p[idx,4] >= .5, q[idx,4] >= .5
                subgroup.append([group, idx.sum(), a.sum(), b.sum(), a.mean(), b.mean(),
                                 (a & ~b).sum(), (b & ~a).sum()])
    save("hyp", ["group","n","full_tp","masked_tp","full_recall","masked_recall",
                 "full_only","masked_only"], subgroup)
    save("selection", ["source","full_best","full_epochs","full_common_ap",
                       "mask_best","mask_epochs","mask_common_ap"], selection)
    save("detail", ["source","target","full_ap","masked_ap","delta_ap","lift"], detail)
    means = np.nanmean(matrix, axis=1)
    save("ranking", ["source","mean_delta_ap"], ([LABELS[i],means[i]] for i in np.argsort(-means)))
    save("matrix", ["source", *LABELS], ([s, *["" if np.isnan(v) else v for v in row]]
                                        for s,row in zip(LABELS,matrix)))
    plot(matrix)
    with ZipFile(ROOT / "day6.zip", "w", ZIP_DEFLATED) as z:
        for source in [None, *LABELS]:
            run = "E01_mask_"+source if source else "E01"
            root = ROOT if source else Path(".")
            for path in ["checkpoints/"+run+"/config.yaml", "checkpoints/"+run+"/history.csv",
                         "results/predictions/"+run+"_val.npz"]:
                z.write(root/path, path)
        for file in [*OUT.glob("*.csv"), OUT/"contribution.png"]:
            z.write(file)


if __name__ == "__main__":
    main()
