"""Verify loss masking and paired selection with the local day-2 smoke data."""
import csv
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import average_precision_score

from train import fit, masked_bce


def main():
    torch.set_num_threads(2)
    data = Path("ToB联调包/npz/smoke")
    root = Path("results/ablation_smoke")
    cfg = yaml.safe_load(Path("configs/baseline.yaml").read_text())
    cfg["epochs"] = 2
    torch.manual_seed(42)
    x = torch.randn(8, 5, requires_grad=True)
    y = torch.randint(2, x.shape).float()
    for i in range(5):
        loss = masked_bce(x, y, i)
        grad, = torch.autograd.grad(loss, x)
        expected = (x.sigmoid() - y) / (4 * len(y))
        expected[:, i] = 0
        torch.testing.assert_close(grad, expected)
        assert not grad[:, i].count_nonzero()
        flipped = y.clone()
        flipped[:, i] = 1 - y[:, i]
        torch.testing.assert_close(loss, masked_bce(x, flipped, i))
    with np.load(data / "val.npz") as val:
        ids, labels = val["ecg_id"], val["y"]
    for label in ["STTC", "HYP"]:
        for mode in ["control", "mask"]:
            run = f"E01_{mode}_{label}"
            options = {"control_for" if mode == "control" else "mask_label": label}
            fit(cfg, "E01", data, root, **options)
            folder = root / "checkpoints" / run
            with (folder / "history.csv").open() as f:
                rows = list(csv.DictReader(f))
            saved = torch.load(folder / "best.pt", weights_only=True, map_location="cpu")
            kept = [s for s in cfg["labels"] if s != label]
            assert saved["config"]["monitor_labels"] == kept
            assert saved["config"]["mask_label"] == options.get("mask_label")
            scores = [np.mean([float(r["AP_"+s]) for s in kept]) for r in rows]
            assert len(scores) == 2 and saved["epoch"] == np.argmax(scores) + 1
            with np.load(root / "results/predictions" / f"{run}_val.npz") as d:
                np.testing.assert_array_equal(ids, d["ecg_id"])
                np.testing.assert_array_equal(labels, d["y"])
                p = d["prob"]
            assert p.shape == labels.shape and ((p >= 0) & (p <= 1)).all()
            ap = average_precision_score(labels, p, average=None)
            np.testing.assert_allclose(np.delete(ap, cfg["labels"].index(label)).mean(), max(scores))
            np.testing.assert_allclose(saved["val_common_macro_ap"], max(scores))
    print("PASS: 5 gradients, 2 pairs, checkpoint selection and prediction alignment")


if __name__ == "__main__":
    main()
