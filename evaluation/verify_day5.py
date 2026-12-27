"""Day 5 cross-check. Run from the project root with the local smoke predictions."""
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score


def blob(path, ref="3cb6e57"):
    return subprocess.check_output(["git", "show", f"{ref}:{path}"])


def rows(data):
    return list(csv.DictReader(data.decode("utf-8-sig").splitlines()))


def check(left, right):
    np.testing.assert_allclose(float(left), float(right), atol=5.1e-7, rtol=0)


def compare_tables(name, remote, keys, fields):
    local = rows(Path("docs/day5", name+".csv").read_bytes())
    other = rows(blob("results/metrics/"+remote+".csv"))
    def index(records):
        return {tuple(r[k] for k in keys): r for r in records}
    b, c = index(local), index(other)
    assert len(b) == len(local) == len(other) == (20 if name == "classes" else 4)
    assert b.keys() == c.keys()
    for key, r in b.items():
        for field, column in fields.items():
            check(r[field], c[key][column])
    print(name, len(b), "PASS")


def smoke(a):
    root = Path("results/ablation_smoke")
    for label, target in [("STTC", "HYP"), ("HYP", "STTC")]:
        pair = []
        for mode in ["control", "mask"]:
            run = f"E01_{mode}_{label}"
            pair.append(a.load_prediction(root/"results/predictions"/(run+"_val.npz")))
            history = root/"checkpoints"/run/"history.csv"
            selection = a.select_epoch_by_remaining_macro_ap(history, label)
            assert selection["best_epoch"] == 2
            check(selection["best_macro_ap"], rows(history.read_bytes())[1]["val_common_macro_ap"])
        result = a.pair_contribution(*pair, a.LABELS.index(label))
        for j, t in enumerate(a.LABELS):
            if t == label:
                continue
            full, masked = [average_precision_score(y[:, j], p[:, j]) for _, y, p in pair]
            check(result["per_label"][t]["delta_ap"], full - masked)
        print(label, target, result["per_label"][target]["delta_ap"])


if __name__ == "__main__":
    fields = {k: k for k in ["AP", "AUROC", "独立阈值"]}
    for k in ["Precision", "Recall", "F1"]:
        fields[k] = k+"_固定"
        fields[k+"独立"] = k+"_独立"
    compare_tables("classes", "threshold_comparison", ["实验", "类别"], fields)
    compare_tables("summary", "loss_comparison", ["实验"],
                   {k: k.replace("F1", "F1_") for k in
                    ["Macro_AP", "Macro_AUROC", "Macro_F1固定", "Macro_F1独立"]})
    for i in range(1, 5):
        f = Path("results/predictions")/f"E0{i}_val.npz"
        assert f.read_bytes() == blob(f.as_posix()) == blob("predictions/"+f.name, "acca96c")
    print("ABC predictions PASS")
    with tempfile.TemporaryDirectory() as tmp:
        for module in ["ablation", "metrics", "threshold"]:
            Path(tmp, module+".py").write_bytes(blob("evaluation/"+module+".py"))
        sys.path.insert(0, tmp)
        import ablation
        smoke(ablation)
