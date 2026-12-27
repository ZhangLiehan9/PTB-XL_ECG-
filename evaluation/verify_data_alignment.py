"""从项目根目录执行。只读训练和验证数据，核验成功后输出汇总表。"""
import csv
import json
import subprocess
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

A = "81f6230b20ab33e1270ac09bd7f1991c5e0f8367"
C = "84bd3f9036d8e348a9f957c45fbfc0dca3faba46"
labels = ["NORM", "MI", "STTC", "CD", "HYP"]


def read(ref, path):
    return subprocess.check_output(["git", "show", f"{ref}:{path}"])


def rows(data):
    return list(csv.DictReader(data.decode("utf-8-sig").splitlines()))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def compare(actual, expected, context):
    np.testing.assert_allclose(actual, np.asarray(expected, float), atol=5.1e-7,
                               rtol=0, err_msg=context)


def export(path, header, data):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(data)


def scores(y, pred):
    tp = int((y & pred).sum())
    n, k = int(y.sum()), int(pred.sum())
    return tp / max(k, 1), tp / n, 2 * tp / (n + k)


def main():
    data = Path("ToB联调包/npz")
    with np.load(data/"train.npz") as tr, np.load(data/"val.npz") as val:
        for key in ["patient_id", "ecg_id"]:
            check(not np.intersect1d(tr[key], val[key]).size, key)
        train, y, ids = tr["y"], val["y"], val["ecg_id"]
        for split, n in [(tr, 17084), (val, 2146)]:
            check(split["y"].shape == (n, 5) and np.isin(split["y"], [0, 1]).all()
                  and len(np.unique(split["ecg_id"])) == n, "标签或编号异常")
            print(n, "patients", len(np.unique(split["patient_id"])))
    pos = train.sum(0, dtype=float)
    weight = (len(train) - pos) / pos
    a = json.loads(read(A, "metrics/class_weights.json"))
    check(labels == a["labels"], "A 标签顺序")
    compare(weight, a["pos_weight"], "E02")
    compare(np.sqrt(weight), a["sqrt_pos_weight"], "平方根权重")
    check((train[:, 2] * train[:, 4]).sum() == 1222, "训练集 STTC/HYP")
    c = {(r["实验"], r["类别"]): r for r in rows(read(C, "results/metrics/threshold_comparison.csv"))}
    b = {(r["实验"], r["类别"]): r for r in rows(Path("docs/day4/classes.csv").read_bytes())}
    macro = {r["实验"]: r for r in rows(read(C, "results/metrics/loss_comparison.csv"))}
    details, groups, baseline = [], [], []
    for g in ["E01", "E02", "E03"]:
        folder = Path("docs") / g
        cfg = yaml.safe_load((folder/"config.yaml").read_text(encoding="utf8"))
        check(cfg["labels"] == labels and cfg["experiment"] == g, g)
        name = g + "_val.npz"
        path = Path("results/predictions") / name
        check(path.read_bytes() == read(A, "predictions/"+name)
              == read(C, path.as_posix()), g + " 三方文件不同")
        with np.load(path) as d:
            np.testing.assert_array_equal(d["ecg_id"], ids)
            np.testing.assert_array_equal(d["y"], y)
            p = d["prob"].astype(float)
        check(p.shape == y.shape and ((p >= 0) & (p <= 1)).all(), g)
        ap = average_precision_score(y, p, average=None)
        auc = roc_auc_score(y, p, average=None)
        hist = rows((folder/"history.csv").read_bytes())
        best = max(hist, key=lambda r: float(r["val_macro_auprc"]))
        compare(ap.mean(), best["val_macro_auprc"], g)
        compare(ap, [best["AP_"+s] for s in labels], g)
        f, tuned = [], []
        for j, label in enumerate(labels):
            r, local = c[g, label], b[g, label]
            target, prob = y[:, j].astype(bool), p[:, j]
            fixed = scores(target, prob >= .5)
            k = max(range(5, 96), key=lambda i: (scores(target, prob >= i/100)[2], -abs(i-50)))
            opt = scores(target, prob >= k/100)
            fields = ["Precision", "Recall", "F1"]
            compare([ap[j], auc[j], *fixed], [local[s] for s in ["AP","AUROC"]+fields], g+label)
            compare([target.sum(), ap[j], auc[j], .5, k/100, *fixed, *opt],
                    [r[s] for s in ["阳性数","AP","AUROC","固定阈值","独立阈值"] +
                     [s+"_"+mode for mode in ["固定","独立"] for s in fields]], g+label)
            f.append(fixed[2])
            tuned.append(opt[2])
            details.append([g,label,int(target.sum()),*np.round([ap[j],auc[j],*fixed,k/100,*opt],6)])
            if g == "E01":
                baseline.append([label,int(pos[j]),int(len(train)-pos[j]),
                                 *np.round([pos[j]/len(train),weight[j],ap[j],*fixed],6)])
        compare([ap.mean(),auc.mean(),np.mean(f),np.mean(tuned)],
                [macro[g][s] for s in ["Macro_AP","Macro_AUROC","Macro_F1_固定","Macro_F1_独立"]],g)
        for name, mask in [("伴STTC",y[:,2]==1),("仅HYP",y.sum(1)==1),
                           ("其他组合",(y[:,2]==0)&(y.sum(1)>1))]:
            hit = p[(y[:,4]==1)&mask,4] >= .5
            groups.append([g,name,len(hit),int(hit.sum()),round(hit.mean(),6)])
        print(g, best["epoch"], ap.mean(), np.mean(tuned))
    Path("docs/day3").mkdir(exist_ok=True)
    export("docs/day3/baseline.csv","类别 训练阳性 训练阴性 阳性率 E02权重 AP Precision Recall F1",baseline)
    export("docs/day4/thresholds.csv","实验 类别 验证阳性 AP AUROC Precision固定 Recall固定 F1固定 阈值 Precision独立 Recall独立 F1独立",details)
    export("docs/day4/hyp_groups.csv","实验 分组 阳性数 检出数 Recall",groups)


if __name__ == "__main__":
    main()
