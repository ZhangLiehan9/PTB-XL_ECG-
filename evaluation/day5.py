"""Run from project root with the four local validation predictions."""
import csv
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

out = Path("docs/day5")
out.mkdir(exist_ok=True)
pred = Path("results/predictions")
labels = ["NORM", "MI", "STTC", "CD", "HYP"]


def table(name, columns, data):
    with (out/name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(columns.split())
        w.writerows(data)


def metrics(t, p, cutoff):
    positive = p >= cutoff
    tp = int((t & positive).sum())
    fp = int(positive.sum()) - tp
    fn = int(t.sum()) - tp
    return [tp, fp, fn, len(t)-tp-fp-fn, tp/max(tp+fp,1),
            tp/(tp+fn), 2*tp/(2*tp+fp+fn)]


summary, classes, groups = [], [], []
for g in ["E01", "E02", "E03", "E04"]:
    folder = Path("docs") / g
    cfg = yaml.safe_load((folder/"config.yaml").read_text(encoding="utf8"))
    assert cfg["labels"] == labels and cfg["experiment"] == g
    with np.load(pred/f"{g}_val.npz") as d:
        if g == "E01":
            ids, y = d["ecg_id"], d["y"]
            assert len(np.unique(ids)) == len(ids) == 2146
            assert y.shape == (2146,5) and np.isin(y,[0,1]).all()
        np.testing.assert_array_equal(d["ecg_id"], ids)
        np.testing.assert_array_equal(d["y"], y)
        p = d["prob"].astype(float)
        assert p.shape == y.shape and ((p >= 0) & (p <= 1)).all()
    with (folder/"history.csv").open(encoding="utf-8-sig") as f:
        history = list(csv.DictReader(f))
    best = max(history, key=lambda r: float(r["val_macro_auprc"]))
    ap = average_precision_score(y,p,average=None)
    auc = roc_auc_score(y,p,average=None)
    np.testing.assert_allclose(ap,[float(best["AP_"+s]) for s in labels])
    np.testing.assert_allclose(ap.mean(),float(best["val_macro_auprc"]))
    fixed, tuned = [], []
    for j,s in enumerate(labels):
        t, q = y[:,j].astype(bool), p[:,j]
        m = metrics(t,q,.5)
        k = max(range(5,96),key=lambda i:(metrics(t,q,i/100)[-1],-abs(i-50)))
        opt = metrics(t,q,k/100)
        fixed.append(m[-1])
        tuned.append(opt[-1])
        classes.append([g,s,ap[j],auc[j],*m,k/100,*opt[-3:]])
    summary.append([g,cfg["loss"],best["epoch"],len(history),
                    round(sum(float(r["seconds"]) for r in history),2),
                    ap.mean(),auc.mean(),np.mean(fixed),np.mean(tuned)])
    for name,mask in [("伴STTC",y[:,2]==1),("仅HYP",y.sum(1)==1),
                      ("其他组合",(y[:,2]==0)&(y.sum(1)>1))]:
        hits = p[(y[:,4]==1)&mask,4] >= .5
        groups.append([g,name,len(hits),hits.sum(),hits.mean()])

table("summary.csv","实验 损失 最佳轮 总轮数 秒 Macro_AP Macro_AUROC Macro_F1固定 Macro_F1独立",summary)
table("classes.csv","实验 类别 AP AUROC TP FP FN TN Precision Recall F1 独立阈值 Precision独立 Recall独立 F1独立",classes)
table("hyp_groups.csv","实验 分组 阳性数 检出数 Recall",groups)
with Path("docs/day3/baseline.csv").open(encoding="utf-8-sig") as f:
    weights = []
    for r in csv.DictReader(f):
        a,b = int(r["训练阳性"]), int(r["训练阴性"])
        weights.append([r["类别"],a,b,b/a,np.sqrt(b/a)])
table("weights.csv","类别 训练阳性 训练阴性 E02权重 E04权重",weights)
print(*summary,sep="\n")
print(classes[-1],groups[-3:])
delivery = Path("results/day5")
delivery.mkdir(exist_ok=True)
for role in ["A","C"]:
    target = delivery/f"{role}_day5.zip"
    files = [out/n for n in ("summary.csv","classes.csv","hyp_groups.csv","weights.csv","README.md")]
    files += [out/f"{role}.md",pred/"E04_val.npz",Path("docs/E04/config.yaml"),Path("docs/E04/history.csv")]
    if role == "C":
        files += [pred/"E01_val.npz",Path("docs/E01/config.yaml"),Path("models/resnet1d.py")]
    with ZipFile(target,"w",ZIP_DEFLATED) as z:
        for path in files:
            z.write(path,path.as_posix())
    with ZipFile(target) as z:
        assert z.testzip() is None
        for path in files:
            assert z.read(path.as_posix()) == path.read_bytes()
