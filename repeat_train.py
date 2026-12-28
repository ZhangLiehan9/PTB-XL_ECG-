"""Run independent training repetitions without modifying the frozen baseline."""
import argparse
import csv
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import yaml
from sklearn.metrics import average_precision_score
from train import fit, LOSSES

PAIRS = {"STTC": "HYP", "HYP": "STTC", "CD": "HYP"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--epochs", type=int)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--models", nargs="+", choices=LOSSES)
    mode.add_argument("--pairs", nargs="+", choices=PAIRS)
    args = parser.parse_args()
    plan = args.models or args.pairs
    if len(set(plan)) != len(plan) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Choose distinct seeds and experiments")
    cfg = yaml.safe_load(Path("configs/baseline.yaml").read_text(encoding="utf-8"))
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    parent = Path("results/repeats")
    parent.mkdir(parents=True, exist_ok=True)
    root = Path(mkdtemp(prefix="run-", dir=parent))
    print("Output:", root.resolve(), flush=True)
    with np.load(args.data / "val.npz") as val:
        ids, y = val["ecg_id"], val["y"]

    with (root / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seed", "experiment", "target", "AP", "reference_AP", "delta_AP"])
        for seed in args.seeds:
            folder = root / f"seed{seed}"

            def run(group, name, **kwargs):
                fit(dict(cfg, seed=seed), group, args.data, folder, **kwargs)
                with np.load(folder / "results/predictions" / f"{name}_val.npz") as z:
                    np.testing.assert_array_equal(ids, z["ecg_id"])
                    np.testing.assert_array_equal(y, z["y"])
                    return z["prob"]

            if args.models:
                preds = {name: run(name, name) for name in plan}
                if len(plan) > 1:
                    preds["mean_probability"] = np.mean(list(preds.values()), axis=0)
                for name, prob in preds.items():
                    scores = average_precision_score(y, prob, average=None)
                    for target, score in zip(cfg["labels"] + ["Macro"], [*scores, scores.mean()]):
                        writer.writerow([seed, name, target, score, "", ""])
                    stream.flush()
            else:
                for source in plan:
                    target = PAIRS[source]
                    j = cfg["labels"].index(target)
                    full = run("E01", "E01_control_" + source, control_for=source)
                    mask = run("E01", "E01_mask_" + source, mask_label=source)
                    a, b = [average_precision_score(y[:, j], p[:, j]) for p in (full, mask)]
                    writer.writerow([seed, source, target, a, b, a - b])
                    stream.flush()


if __name__ == "__main__":
    main()
