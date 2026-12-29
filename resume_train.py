"""Resume training from the last committed epoch."""
import argparse
import csv
from pathlib import Path
import hashlib, json, os
from time import perf_counter
import torch
from torch.utils.data import DataLoader

import numpy as np
import yaml
from sklearn.metrics import average_precision_score
from train import LOSSES, ResNet1D, load_split, criterion_for, masked_bce, validate

PAIRS = {"STTC": "HYP", "HYP": "STTC", "CD": "HYP"}


def atomic(path, write):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as stream:
        write(stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def history(folder, cfg, rows):
    import io
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(["epoch", "train_loss", "val_loss", cfg["monitor"],
                     *["AP_" + s for s in cfg["labels"]], "seconds"])
    writer.writerows(rows)
    atomic(folder / "history.csv", lambda f: f.write(buf.getvalue().encode()))


def fit(cfg, group, data, root, *, mask_label=None, control_for=None):
    if (cfg["labels"] != ["NORM", "MI", "STTC", "CD", "HYP"]
            or cfg["optimizer"] != "AdamW" or cfg["monitor"] != "val_macro_auprc"
            or cfg["loss"] != LOSSES["E01"] or cfg["sample_rate"] != 100
            or min(cfg["epochs"], cfg["patience"], cfg["batch_size"]) < 1):
        raise ValueError("Invalid baseline configuration")
    cfg = dict(cfg, experiment=group, loss=LOSSES[group])
    run = group
    excluded = None
    if mask_label is not None or control_for is not None:
        if group != "E01" or (mask_label is not None and control_for is not None):
            raise ValueError("Choose one E01 ablation or paired control")
        label = mask_label if mask_label is not None else control_for
        excluded = cfg["labels"].index(label)
        run = f"E01_{'mask' if mask_label else 'control'}_{label}"
        cfg.update(run=run, mask_label=mask_label, excluded_from_monitor=label,
                   monitor="val_common_macro_ap",
                   monitor_labels=[s for s in cfg["labels"] if s != label])
    train, tids, tp = load_split(data / "train.npz")
    val, ids, vp = load_split(data / "val.npz")
    if np.intersect1d(tp, vp).size or np.intersect1d(tids, ids).size:
        raise ValueError("Training and validation IDs overlap")
    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNet1D(cfg["dropout"]).to(device)
    criterion = criterion_for(group, train.tensors[1].to(device))
    if mask_label:
        from functools import partial
        criterion = partial(masked_bce, excluded=excluded)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    batches = DataLoader(train, cfg["batch_size"], shuffle=True,
                         generator=torch.Generator().manual_seed(cfg["seed"]))
    validation = DataLoader(val, cfg["batch_size"])
    labels = val.tensors[1].numpy()
    folder = root / "checkpoints" / run
    predictions = root / "results" / "predictions"
    folder.mkdir(parents=True, exist_ok=True)
    predictions.mkdir(parents=True, exist_ok=True)
    (folder / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf8")
    last = folder / "last.pt"
    rows = []
    best, best_epoch = -1., 0
    if last.exists():
        state = torch.load(last, weights_only=True, map_location="cpu")
        if state["config"] != cfg:
            raise ValueError("Checkpoint configuration mismatch")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        batches.generator.set_state(state["shuffle"])
        torch.set_rng_state(state["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda"])
        rows = state["rows"]
        best, best_epoch = state["best"], state["best_epoch"]
        best_model, best_prob = state["best_model"], state["best_prob"]
        del state
        history(folder, cfg, rows)
        print(run, "restored epoch", len(rows), flush=True)

    for epoch in range(len(rows)+1, cfg["epochs"]+1):
        if len(rows) - best_epoch >= cfg["patience"]:
            break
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
        score = float(ap.mean() if excluded is None else np.delete(ap, excluded).mean())
        improved = score > best
        if improved:
            best, best_epoch = score, epoch
            best_prob = torch.from_numpy(prob.copy())
            best_model = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}
        rows.append([epoch, total / len(train), float(val_loss), score,
                     *map(float, ap), perf_counter()-start])
        # Commit all state in one replacement, including the previous best.
        state = dict(config=cfg, model=model.state_dict(), optimizer=opt.state_dict(),
                     rows=rows, epoch=epoch, best=best, best_epoch=best_epoch,
                     best_model=best_model, best_prob=best_prob, rng=torch.get_rng_state(),
                     shuffle=batches.generator.get_state(),
                     cuda=torch.cuda.get_rng_state_all() if device.type=="cuda" else [])
        atomic(last, lambda f: torch.save(state, f))
        del state
        history(folder, cfg, rows)
        print(f"{run} saved epoch={epoch} AP={score:.5f} best_epoch={best_epoch}", flush=True)

    model.load_state_dict(best_model)
    _, prob = validate(model, validation, criterion, device)
    np.testing.assert_allclose(prob, best_prob.numpy(), atol=1e-6, rtol=1e-5)
    saved = dict(model=best_model, config=cfg, epoch=best_epoch, **{cfg["monitor"]:best})
    atomic(folder / "best.pt", lambda f: torch.save(saved, f))
    pred = predictions / f"{run}_val.npz"
    atomic(pred, lambda f: np.savez(f, ecg_id=ids, y=labels, prob=prob))
    marker = json.dumps(dict(epoch=best_epoch, prediction=digest(pred), weights=digest(folder/"best.pt")))
    atomic(folder/"completed.json", lambda f: f.write(marker.encode()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--epochs", type=int)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--models", nargs="+", choices=LOSSES)
    mode.add_argument("--pairs", nargs="+", choices=PAIRS)
    parser.add_argument("--run", required=True, help="Unique job name; reuse to resume")
    args = parser.parse_args()
    if not args.run.isascii() or not args.run.replace("-", "").replace("_", "").isalnum():
        parser.error("Use letters, digits, hyphens or underscores for --run")
    plan = args.models or args.pairs
    if len(set(plan)) != len(plan) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Choose distinct seeds and experiments")
    cfg = yaml.safe_load(Path("configs/baseline.yaml").read_text(encoding="utf-8"))
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    root = Path("results/resume") / args.run
    root.mkdir(parents=True, exist_ok=True)
    # OS lock is released automatically if the process exits.
    lock = (root / "job.lock").open("a+b")
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    print("Output:", root.resolve(), flush=True)
    manifest = root / "plan.json"
    job = dict(config=cfg, seeds=args.seeds, models=args.models, pairs=args.pairs,
               torch=str(torch.__version__), cuda=torch.cuda.device_count(),
               data=[digest(args.data / name) for name in ("train.npz","val.npz")])
    if manifest.exists():
        if json.loads(manifest.read_text()) != job:
            parser.error("Plan, data or environment changed. Restore it or choose a new --run.")
    else:
        atomic(manifest, lambda f: f.write(json.dumps(job).encode()))
    with np.load(args.data / "val.npz") as val:
        ids, y = val["ecg_id"], val["y"]

    with (root / "summary.tmp").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seed", "experiment", "target", "AP", "reference_AP", "delta_AP"])
        for seed in args.seeds:
            folder = root / f"seed{seed}"

            def run(group, name, **kwargs):
                ck = folder / "checkpoints" / name
                marker = ck / "completed.json"
                pred = folder / "results/predictions" / f"{name}_val.npz"
                print(seed, name, flush=True)
                if marker.exists():
                    done = json.loads(marker.read_text())
                    if digest(pred) != done["prediction"] or digest(ck/"best.pt") != done["weights"]:
                        raise ValueError("Completed artifacts changed")
                    print("Skipping completed", name, flush=True)
                else:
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


    os.replace(root/"summary.tmp", root/"summary.csv")
    lock.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped. Re-run the same command to resume the last saved epoch.")
        raise SystemExit(130)
