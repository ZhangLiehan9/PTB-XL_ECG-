"""Run from repository root with python -m evaluation.day8."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch.utils.data import DataLoader

from evaluation.metrics import LABELS, evaluate, format_table
from train import ResNet1D, load_split, validate

DATA = Path("ToB联调包/npz")
OUT = Path("results/day8")
THRESHOLDS = Path("docs/day8/E01_val_thresholds.npy")


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def infer(split, model, device, batch):
    dataset, ids, patients = load_split(DATA / f"{split}.npz")
    if len(ids) != {"val": 2146, "test": 2158}[split]:
        raise ValueError(f"Unexpected {split} size")
    for other in (["train", "val"] if split == "test" else ["train"]):
        with np.load(DATA / f"{other}.npz") as prior:
            if (np.intersect1d(ids, prior["ecg_id"]).size or
                    np.intersect1d(patients, prior["patient_id"]).size):
                raise ValueError(f"Data leakage: {other}/{split}")
    _, prob = validate(model, DataLoader(dataset, batch), torch.nn.BCEWithLogitsLoss(), device)
    if not np.isfinite(prob).all():
        raise ValueError("Invalid probabilities")
    return ids, dataset.tensors[1].numpy(), prob


def report(split, y, prob, thresholds, freeze):
    result = {"split": split, "n": len(y), "labels": LABELS, "freeze": freeze,
              "data_sha256": digest(DATA / f"{split}.npz")}
    for name, cutoff in [("fixed", freeze["fixed"]), ("frozen", thresholds)]:
        metrics = evaluate(y, prob, (prob >= cutoff).astype(int))
        result[name] = metrics
        print(split, name, format_table(metrics), sep="\n")
    (OUT / f"{split}.json").write_text(json.dumps(result, indent=2, allow_nan=False),
                                       encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirmed-test", action="store_true",
                        help="Only after A/B/C approval and if no test has been run")
    args = parser.parse_args()
    target = OUT / "test"
    if args.confirmed_test and (target.exists() or Path("results/predictions/E01_test.npz").exists()):
        parser.error("Existing test run. Reuse its predictions.")
    freeze = json.loads(Path("docs/day7/freeze.json").read_text(encoding="utf-8"))
    for path, expected in freeze["sha256"].items():
        if digest(path) != expected:
            raise ValueError(f"Freeze mismatch: {path}")
    thresholds = np.load(THRESHOLDS)
    np.testing.assert_array_equal(thresholds, np.array(freeze["thresholds"], dtype=np.float32))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load("checkpoints/E01/best.pt", map_location=device, weights_only=True)
    cfg = ckpt["config"]
    for key in ("seed", "experiment", "labels"):
        if cfg[key] != freeze[key]:
            raise ValueError(key)
    if (ckpt["epoch"] != freeze["epoch"] or tuple(cfg["labels"]) != LABELS
            or freeze["comparison"] != ">=" or freeze["fixed"] != 0.5):
        raise ValueError("Invalid frozen settings")
    model = ResNet1D(cfg["dropout"]).to(device)
    model.load_state_dict(ckpt["model"])
    ids, y, prob = infer("val", model, device, cfg["batch_size"])
    with np.load("results/predictions/E01_val.npz") as ref:
        np.testing.assert_array_equal(ids, ref["ecg_id"])
        np.testing.assert_array_equal(y, ref["y"])
        np.testing.assert_allclose(prob, ref["prob"], atol=1e-6, rtol=1e-5)
        print(device, "max validation error", np.abs(prob - ref["prob"]).max())
    OUT.mkdir(parents=True, exist_ok=True)
    report("val", y, prob, thresholds, freeze)
    if not args.confirmed_test:
        return
    target.mkdir()  # Exclusive reservation before opening fold 10.
    ids, y, prob = infer("test", model, device, cfg["batch_size"])
    pred = target / "E01_test.npz"
    np.savez(pred, ecg_id=ids, y=y, prob=prob)
    report("test", y, prob, thresholds, freeze)
    with ZipFile(OUT / "E01_for_C.zip", "x") as archive:
        for path in (pred, THRESHOLDS, OUT / "test.json", Path("docs/day7/freeze.json")):
            archive.write(path, path.name)


if __name__ == "__main__":
    main()
