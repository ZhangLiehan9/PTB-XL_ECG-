"""Cross-check the Day 6 handoff against C's 3cb6e57 implementation."""
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from verify_day5 import blob, rows


def main():
    with tempfile.TemporaryDirectory() as tmp, ZipFile("results/day6/day6.zip") as archive:
        for module in ("ablation", "metrics", "threshold"):
            Path(tmp, module+".py").write_bytes(blob("evaluation/"+module+".py"))
        sys.path.insert(0, tmp)
        import ablation as c

        def prediction(run):
            name = "results/predictions/"+run+"_val.npz"
            path = Path(tmp, run+".npz")
            path.write_bytes(archive.read(name))
            return c.load_prediction(path)

        full = prediction("E01")
        table = rows(archive.read("docs/day6/detail.csv"))
        if len(table) != 20:
            raise ValueError("Expected 20 directions")
        for i, source in enumerate(c.LABELS):
            masked = prediction("E01_mask_"+source)
            result = c.pair_contribution(full, masked, i)["per_label"]
            for target in c.LABELS:
                if target == source:
                    continue
                row, = [r for r in table if (r["source"], r["target"]) == (source, target)]
                np.testing.assert_allclose(
                    [float(row[k]) for k in ("full_ap", "masked_ap", "delta_ap")],
                    [result[target][k] for k in ("ap_full", "ap_ablated", "delta_ap")],
                    atol=1e-7, rtol=0)
            if source == "STTC":
                for _, y, p in (full, masked):
                    pred = p[:, 4] >= .5
                    print("HYP TP, FP:", int(y[pred, 4].sum()), int((1-y[pred, 4]).sum()))
        for name in archive.namelist():
            local = Path("results/day6", name) if "E01_mask_" in name else Path(name)
            if archive.read(name) != local.read_bytes():
                raise ValueError(name)
        print("Verified 20 directions and", len(archive.namelist()), "archive entries")


if __name__ == "__main__":
    main()
