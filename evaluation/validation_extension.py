"""Validation only. Run at repository root with the archived predictions."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

OUT = Path("docs/final")
LABELS = ["NORM", "MI", "STTC", "CD", "HYP"]
with np.load("ToB联调包/npz/val.npz") as val:
    y, ids, patients = val["y"], val["ecg_id"], val["patient_id"]


def load(root, run):
    with np.load(Path(root) / "results/predictions" / (run + "_val.npz")) as z:
        np.testing.assert_array_equal(z["ecg_id"], ids)
        np.testing.assert_array_equal(z["y"], y)
        p = z["prob"]
        assert p.shape == y.shape and np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
        return p


# Resample patients together, using identical weights for every paired comparison.
unique, group = np.unique(patients, return_inverse=True)
rng = np.random.default_rng(20261227)
weights = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)), 2000)[:, group]
weights = np.vstack([np.ones(len(ids)), weights])


def ap(pred, j):
    # AP at distinct thresholds, including all tied scores in the same step.
    order = np.argsort(-pred[:, j])
    end = np.r_[np.flatnonzero(np.diff(pred[order, j])), len(order)-1]
    truth = y[order, j]
    scores = []
    for w in np.array_split(weights, 25):
        n = w[:, order]
        tp = (n * truth).cumsum(axis=1)[:, end]
        den = n.cumsum(axis=1)[:, end]
        precision = np.divide(tp, den, out=np.zeros_like(tp), where=den > 0)
        scores.extend((np.diff(tp, prepend=0, axis=1)*precision).sum(axis=1)/tp[:, -1])
    np.testing.assert_allclose(scores[0], average_precision_score(y[:, j], pred[:, j]), atol=1e-12)
    return np.array(scores)


def summary(name, delta):
    low, high = np.quantile(delta[1:], [.025, .975])
    return [name, delta[0], low, high]


models = [load(".", f"E0{i}") for i in range(1, 5)]
base = np.stack([ap(models[0], j) for j in range(5)])
rows = []
for name, pred in [("E01", models[0]), ("E01–E04 等权", np.mean(models, axis=0))]:
    scores = np.stack([ap(pred, j) for j in range(5)])
    for label, x, ref in zip(LABELS + ["Macro"], [*scores, scores.mean(0)], [*base, base.mean(0)]):
        rows.append([name, x[0], *summary(label, x-ref)])
pd.DataFrame(rows, columns=["model","AP","label","delta","low","high"]).to_csv(OUT/"ensemble.csv",index=False)
print(rows[-2:], flush=True)
rows = []
matrix = pd.read_csv("docs/day6/matrix.csv", index_col=0)
for source in LABELS:
    mask = load("results/day6", "E01_mask_"+source)
    for j, target in enumerate(LABELS):
        if source != target:
            delta = base[j]-ap(mask, j)
            np.testing.assert_allclose(delta[0], matrix.loc[source, target], atol=1e-7)
            rows.append([42, *summary(source+"→"+target, delta)])
for r in pd.read_csv("docs/day7/detail.csv").query("seed == 43").itertuples():
    j = LABELS.index(r.target)
    full, mask = [load("results/day7/seed43", "E01_"+k+"_"+r.source) for k in ("control","mask")]
    delta = ap(full,j)-ap(mask,j)
    np.testing.assert_allclose(delta[0], r.delta_ap, atol=1e-7)
    rows.append([43, *summary(r.source+"→"+r.target, delta)])
pd.DataFrame(rows,columns=["seed","direction","delta","low","high"]).to_csv(OUT/"bootstrap.csv",index=False)
