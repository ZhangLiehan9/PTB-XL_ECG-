"""Batch prediction and optional evaluation for PTB-XL compatible NPZ inputs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from evaluation.metrics import LABELS, evaluate, format_table
from models.resnet1d import ResNet1D


def read_input(path, stats):
    with np.load(path, allow_pickle=False) as data:
        x = data["x"]
        if x.ndim != 3 or not len(x):
            raise ValueError("Expected nonempty 3D x")
        if x.shape[1:] == (1000, 12):
            x = x.transpose(0, 2, 1)
        if x.shape[1:] != (12, 1000) or x.dtype.kind not in "iuf":
            raise ValueError("Expected numeric [N,12,1000] or [N,1000,12]")
        ids = data["ecg_id"] if "ecg_id" in data else np.arange(len(x))
        y = data["y"] if "y" in data else None
    if ids.shape != (len(x),) or ids.dtype.kind not in "iuU" or len(np.unique(ids)) != len(x):
        raise ValueError("Expected unique integer or Unicode ecg_id per row")
    if y is not None and (y.shape != (len(x), 5) or not np.isin(y, [0, 1]).all()):
        raise ValueError("Expected binary y [N,5]")
    if stats:
        with np.load(stats) as z:
            mean, std = z["mean"], z["std"]
        if any(v.shape != (12,) or not np.isfinite(v).all() for v in (mean, std)) or (std <= 0).any():
            raise ValueError("Invalid training statistics")
        x = (x - mean[:, None]) / std[:, None]
    x = np.ascontiguousarray(x, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite input")
    return ids, torch.from_numpy(x), y


@torch.inference_mode()
def predict(x, weights, batch_size):
    model = ResNet1D().eval()
    outputs = []
    for path in weights:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if tuple(ckpt["config"]["labels"]) != LABELS or ckpt["config"].get("mask_label"):
            raise ValueError(f"Incompatible labels or masked model: {path}")
        model.load_state_dict(ckpt["model"])
        outputs.append(torch.cat([model(b).sigmoid() for b in x.split(batch_size)]).numpy())
    prob = np.mean(outputs, axis=0)
    if not np.isfinite(prob).all():
        raise ValueError("Nonfinite probability")
    return prob


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--weights", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True, help="New directory")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--thresholds", type=Path, help="Five validation thresholds (.npy)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--standardized", action="store_true")
    mode.add_argument("--stats", type=Path, help="Training stats.npz for raw mV inputs")
    args = parser.parse_args()
    if args.batch_size < 1 or args.out.exists():
        parser.error("Use a positive batch size and a new output directory")
    t = np.load(args.thresholds) if args.thresholds else np.full(5, 0.5)
    if t.shape != (5,) or not ((t >= 0) & (t <= 1)).all():
        parser.error("Expected five thresholds in [0,1]")
    ids, x, y = read_input(args.input, args.stats)
    prob = predict(x, args.weights, args.batch_size)
    pred = (prob >= t).astype(int)
    args.out.mkdir(parents=True, exist_ok=False)
    for filename, values in [("probabilities.csv", prob), ("predictions.csv", pred)]:
        with (args.out / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["ecg_id", *LABELS])
            writer.writerows([key, *row] for key, row in zip(ids, values))
    print(len(ids), "records written to", args.out)
    if y is not None:
        if np.any(y.min(0) == y.max(0)):
            print("Metrics skipped: at least one label lacks positives or negatives.")
            return
        result = evaluate(y, prob, pred)
        result["thresholds"] = t.tolist()
        (args.out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(format_table(result))


if __name__ == "__main__":
    main()
