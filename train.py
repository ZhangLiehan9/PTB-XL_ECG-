import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from models.resnet1d import ResNet1D

LOSSES = dict(E01="BCEWithLogitsLoss", E02="weighted_bce",
              E03="focal", E04="sqrt_weighted_bce")


def load_split(path):
    with np.load(path) as data:
        x, y, ids, patients = (data[k] for k in ("x", "y", "ecg_id", "patient_id"))
    n = len(x)
    if (x.shape != (n, 12, 1000) or y.shape != (n, 5)
            or x.dtype != np.float32 or y.dtype != np.float32
            or not np.isfinite(x).all() or not np.isin(y, [0, 1]).all()
            or not y.any(axis=1).all()):
        raise ValueError(f"{path}: invalid ECG or labels")
    if (any(a.shape != (n,) or a.dtype != np.int64 for a in (ids, patients))
            or len(np.unique(ids)) != n):
        raise ValueError(f"{path}: invalid IDs")
    counts = y.sum(0)
    if np.any((counts == 0) | (counts == n)):
        raise ValueError(f"{path}: each class needs positives and negatives")
    return TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), ids, patients


def focal(logits, targets):
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    return (0.5 * (-torch.expm1(-bce)).square() * bce).mean()


def criterion_for(group, targets):
    if group == "E01":
        return nn.BCEWithLogitsLoss()
    if group == "E03":
        return focal
    positive = targets.sum(0)
    weight = (len(targets) - positive) / positive
    return nn.BCEWithLogitsLoss(pos_weight=weight.sqrt() if group == "E04" else weight)


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total, probs = 0., []
    for x, y in loader:
        logits = model(x.to(device))
        total += criterion(logits, y.to(device)).item() * len(x)
        probs.append(logits.sigmoid().cpu())
    return total / len(loader.dataset), torch.cat(probs).numpy()


def fit(cfg, group, data, root):
    if (cfg["labels"] != ["NORM", "MI", "STTC", "CD", "HYP"]
            or cfg["optimizer"] != "AdamW" or cfg["monitor"] != "val_macro_auprc"
            or cfg["loss"] != LOSSES["E01"] or cfg["sample_rate"] != 100
            or min(cfg["epochs"], cfg["patience"], cfg["batch_size"]) < 1):
        raise ValueError("Invalid baseline configuration")
    cfg = dict(cfg, experiment=group, loss=LOSSES[group])
    train, tids, tp = load_split(data / "train.npz")
    val, ids, vp = load_split(data / "val.npz")
    if np.intersect1d(tp, vp).size or np.intersect1d(tids, ids).size:
        raise ValueError("Training and validation IDs overlap")
    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNet1D(cfg["dropout"]).to(device)
    criterion = criterion_for(group, train.tensors[1].to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    batches = DataLoader(train, cfg["batch_size"], shuffle=True,
                         generator=torch.Generator().manual_seed(cfg["seed"]))
    validation = DataLoader(val, cfg["batch_size"])
    labels = val.tensors[1].numpy()
    folder = root / "checkpoints" / group
    predictions = root / "results" / "predictions"
    folder.mkdir(parents=True, exist_ok=True)
    predictions.mkdir(parents=True, exist_ok=True)
    (folder / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf8")
    best, best_epoch = -1., 0
    with (folder / "history.csv").open("w", newline="") as log:
        writer = csv.writer(log)
        writer.writerow(["epoch", "train_loss", "val_loss", cfg["monitor"],
                         *["AP_" + s for s in cfg["labels"]], "seconds"])
        for epoch in range(1, cfg["epochs"] + 1):
            start = perf_counter()
            model.train()
            total = 0.
            for x, y in batches:
                opt.zero_grad(set_to_none=True)
                loss = criterion(model(x.to(device)), y.to(device))
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                loss.backward()
                opt.step()
                total += loss.item() * len(x)
            val_loss, prob = validate(model, validation, criterion, device)
            ap = average_precision_score(labels, prob, average=None)
            score = float(ap.mean())
            if score > best:
                best, best_epoch, best_prob = score, epoch, prob
                torch.save(dict(model=model.state_dict(), config=cfg, epoch=epoch,
                                val_macro_auprc=score), folder / "best.pt")
            seconds = perf_counter() - start
            writer.writerow([epoch, total / len(train), val_loss, score, *ap, seconds])
            log.flush()
            print(f"{group} epoch={epoch} AP={score:.5f} best_epoch={best_epoch} {seconds:.2f}s", flush=True)
            if epoch - best_epoch >= cfg["patience"]:
                break

    saved = torch.load(folder / "best.pt", weights_only=True, map_location=device)
    restored = ResNet1D(cfg["dropout"]).to(device)
    restored.load_state_dict(saved["model"])
    _, prob = validate(restored, validation, criterion, device)
    np.testing.assert_allclose(prob, best_prob, atol=1e-6, rtol=1e-5)
    np.savez(predictions / f"{group}_val.npz", ecg_id=ids, y=labels, prob=prob)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=LOSSES, default="E01")
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, default=Path("."))
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()
    config = yaml.safe_load(Path("configs/baseline.yaml").read_text())
    if args.epochs is not None:
        config["epochs"] = args.epochs
    fit(config, args.experiment, args.data, args.output)
