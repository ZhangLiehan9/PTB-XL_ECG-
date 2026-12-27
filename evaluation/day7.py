"""Run from repository root. Never load fold 10."""
import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from day6 import BASE, DATA, LABELS, verify
from verify_day5 import blob

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import fit

PAIRS = {"STTC": "HYP", "HYP": "STTC", "CD": "HYP"}
OUT = Path("docs/day7")
ROOT = Path("results/day7")
CFG = dict(BASE, seed=43)


def freeze(y, ids):
    path = Path("checkpoints/E01/best.pt")
    saved = torch.load(path, weights_only=True, map_location="cpu")
    np.testing.assert_equal(saved["epoch"], 12)
    np.testing.assert_equal(saved["config"], dict(BASE, experiment="E01"))
    a = json.loads(blob("thresholds/E01_thresholds.json", "acca96c"))
    thresholds = [a[s]["threshold"] for s in LABELS]
    c = np.load(io.BytesIO(blob("results/thresholds/E01_val_thresholds.npy")))
    np.testing.assert_allclose(c, thresholds, atol=1e-7)
    ap, p, *_ = verify("STTC", False, ids, y)
    np.testing.assert_allclose(f1_score(y, p >= thresholds, average=None),
                               [a[s]["f1"] for s in LABELS])
    paths = [path, DATA/"stats.npz", DATA/"train.npz", DATA/"val.npz",
             Path("results/predictions/E01_val.npz"), Path("models/resnet1d.py"),
             Path("train.py"), Path("configs/baseline.yaml")]
    hashes = {}
    for item in paths:
        with item.open("rb") as f:
            hashes[item.as_posix()] = hashlib.file_digest(f, "sha256").hexdigest()
    manifest = dict(experiment="E01", seed=BASE["seed"], labels=LABELS, epoch=12,
                    thresholds=thresholds, comparison=">=", fixed=0.5,
                    repeat_seed=CFG["seed"], pairs=PAIRS, sha256=hashes)
    if json.loads((OUT/"freeze.json").read_text(encoding="utf8")) != manifest:
        raise ValueError("Frozen experiment changed")
    print("E01 validation Macro-AP", ap.mean())

def write(path, header, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["check", "smoke", "train", "report"])
    mode = parser.parse_args().mode
    smoke = mode == "smoke"
    data = DATA/"smoke" if smoke else DATA
    root = ROOT/("smoke" if smoke else "seed43")
    cfg = dict(CFG, epochs=1) if smoke else CFG
    with np.load(data/"val.npz") as val:
        y, ids = val["y"], val["ecg_id"]
    baseline = {}
    if not smoke:
        np.testing.assert_equal(y.shape, (2146, 5))
        freeze(y, ids)
        for source, target in PAIRS.items():
            j = LABELS.index(target)
            baseline[source] = [verify(source, m, ids, y)[0][j] for m in (False, True)]
        print("Freeze and seed 42 verified")
        if mode == "check":
            return
    root.mkdir(exist_ok=True, parents=True)
    records, summary = [], []
    for source, target in PAIRS.items():
        scores = []
        for masked in (False, True):
            run = "E01_" + ("mask_" if masked else "control_") + source
            pred = root/"results/predictions"/(run+"_val.npz")
            if not pred.exists() and mode in ("smoke", "train"):
                key = "mask_label" if masked else "control_for"
                fit(cfg, "E01", data, root, **{key: source})
            ap, *_ = verify(source, masked, ids, y, paired_root=root, base=cfg)
            scores.append(ap[LABELS.index(target)])
        deltas = []
        runs = [(43, scores)]
        if not smoke:
            runs.insert(0, (42, baseline[source]))
        for seed, (full, mask) in runs:
            records.append([seed, source, target, full, mask, full-mask])
            deltas.append(full-mask)
        write(root/"progress.csv", ["seed","source","target","full_ap","masked_ap","delta_ap"], records)
        if not smoke:
            summary.append([source, target, *deltas, np.mean(deltas), np.std(deltas, ddof=1),
                            deltas[0]*deltas[1] > 0])
    if not smoke:
        write(OUT/"summary.csv", ["source","target","delta42","delta43","mean","sample_sd","same_sign"], summary)
    print(mode, "complete")


if __name__ == "__main__":
    main()
