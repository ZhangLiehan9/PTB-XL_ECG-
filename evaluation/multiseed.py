"""Validation only. Run at repository root with the archived predictions."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

OUT = Path("docs/multiseed")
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



import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT.mkdir(exist_ok=True)
assert len(ids)==2146 and len(unique)==1917
runs = []
pairs = {"STTC":"HYP", "HYP":"STTC", "CD":"HYP"}
models = ["E01","E02","E03","E04"]


def read(root, seed, name):
    ck = root / "checkpoints" / name
    cfg = yaml.safe_load((ck / "config.yaml").read_text(encoding="utf8"))
    h = pd.read_csv(ck / "history.csv")
    assert cfg["seed"] == seed and cfg["epochs"] == 30 and cfg["labels"] == LABELS
    assert (ck / "best.pt").stat().st_size > 0
    np.testing.assert_array_equal(h.epoch, np.arange(1,len(h)+1))
    row = h.loc[h[cfg["monitor"]].idxmax()]
    assert len(h)==min(cfg["epochs"], int(row.epoch)+cfg["patience"])
    p = load(root, name)
    scores = average_precision_score(y,p,average=None)
    kept = [v for i,v in enumerate(scores) if LABELS[i]!=cfg.get("excluded_from_monitor")]
    np.testing.assert_allclose(np.mean(kept), row[cfg["monitor"]], atol=1e-7)
    runs.append([seed,name,root.as_posix(),int(row.epoch),len(h),h.seconds.sum(),cfg["monitor"],
                 row[cfg["monitor"]],*[v if LABELS[i]!=cfg.get("mask_label") else None
                                     for i,v in enumerate(scores)]])
    return p


def repeat_root(seed,name):
    paths = Path("results/repeats").glob(f"*/seed{seed}/checkpoints/{name}")
    root, = [p.parents[1] for p in paths if
             (p.parents[1]/"results/predictions"/f"{name}_val.npz").exists()
             and yaml.safe_load((p/"config.yaml").read_text())["epochs"]==30]
    return root


fusion = []
for seed in [42,44,45,46]:
    ps = [read(Path(".") if seed==42 else repeat_root(seed,n),seed,n) for n in models]
    base, avg = [average_precision_score(y,p,average=None) for p in (ps[0],np.mean(ps,axis=0))]
    for label,b,a in zip(LABELS+["Macro"],[*base,base.mean()],[*avg,avg.mean()]):
        fusion.append([seed,label,b,a,a-b])
for source in LABELS:
    read(Path("results/day6"),42,"E01_mask_"+source)

rows = []
for source,target in pairs.items():
    deltas = []
    for seed in [43,44,45,46]:
        root = Path("results/day7/seed43" if seed==43 else f"results/resume/ablation-44-46/seed{seed}")
        a,b = [ap(read(root,seed,f"E01_{kind}_{source}"),LABELS.index(target))
               for kind in ("control","mask")]
        delta = a-b
        deltas.append(delta)
        rows.append([seed,source,target,a[0],b[0],delta[0],*np.quantile(delta[1:],[.025,.975])])
    # Each bootstrap replicate uses the same patients across seeds.
    means = np.mean(deltas,axis=0)
    rows.append(["mean",source,target,None,None,means[0],*np.quantile(means[1:],[.025,.975])])

assert len(runs)==45
training = pd.DataFrame(runs,columns=["seed","run","root","best_epoch","stop_epoch","seconds","monitor","best_score",*LABELS])
fusion = pd.DataFrame(fusion,columns=["seed","label","E01","ensemble","delta"])
intervals = pd.DataFrame(rows,columns=["seed","source","target","control_AP","masked_AP","delta","low","high"])
for table,name in [(training,"training"),(fusion,"fusion"),(intervals,"paired")]:
    table.to_csv(OUT/(name+".csv"),index=False,encoding="utf-8-sig")
print(intervals.to_string(index=False),flush=True)
plt.rcParams.update({"font.sans-serif":["Microsoft YaHei"],"axes.unicode_minus":False,
                     "font.size":11,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False,"axes.spines.bottom":False})
navy, teal, orange = "#183854","#007D75","#B94B22"


def canvas(n,title,note):
    fig,axes = plt.subplots(1,n,figsize=(14,5.6))
    fig.subplots_adjust(left=.07,right=.97,top=.75,bottom=.18,wspace=.27)
    fig.text(.035,.905,title,fontsize=19,color=navy,weight="bold")
    fig.text(.035,.836,note,color="#476175")
    for ax in axes:
        ax.tick_params(length=0,pad=6,colors=navy)
        ax.grid(axis="x",color="#e0e9ee")
        ax.set_axisbelow(True)
    return fig,axes


fig,axes=canvas(2,"四个种子下，等权融合的两项验证 AP 均高于 E01",
                "灰点为 E01，绿色点为四模型融合。右侧数字为同种子 AP 增量。两幅图的横轴范围不同。")
for ax,label,lo,hi in zip(axes,["Macro","HYP"],[.810,.636],[.832,.689]):
    subset=fusion[fusion.label==label]
    print(label,subset.mean(numeric_only=True))
    for k,r in enumerate(subset.itertuples()):
        ax.plot([r.E01,r.ensemble],[k,k],lw=3,color="#93cbc3")
        ax.scatter([r.E01,r.ensemble],[k,k],s=75,c=["#697c90",teal],zorder=3)
        ax.text(hi,k,f"+{r.delta:.4f}",ha="right",va="center",color=teal,weight="bold")
    ax.set(yticks=range(4),yticklabels=["种子 "+str(i) for i in subset.seed],ylim=(3.55,-.55),xlim=(lo,hi))
    ax.set_title(label+" AP",color=navy,weight="bold")
fig.text(.035,.04,"第 9 折验证集  /  2,146 条记录  /  E01–E04 概率等权平均",color=navy)
fig.savefig(OUT/"fusion.png",dpi=160)
plt.close(fig)

fig,axes=canvas(3,"三个监督方向的平均贡献区间均跨过零",
                "横轴为完整监督 AP 减去屏蔽监督 AP。线段表示患者级 95% 区间，菱形表示四个种子的平均差值。")
for ax,(source,target) in zip(axes,pairs.items()):
    ax.axvline(0,color=navy,lw=1,ls="--")
    for k,r in enumerate(intervals[intervals.source==source].itertuples()):
        color=navy if k==4 else teal if r.delta>0 else orange
        ax.plot([r.low,r.high],[k,k],lw=2.3,color=color)
        ax.scatter(r.delta,k,marker="D" if k==4 else "o",s=58,color=color,zorder=3)
        ax.text(r.delta,k-.22,f"{r.delta:+.4f}",ha="center",color=color,fontsize=10)
    ax.set(yticks=range(5),yticklabels=["43","44","45","46","均值"],ylim=(4.5,-.7),
           xlim=(-.05,.075),xticks=[-.04,-.02,0,.02,.04,.06])
    ax.set_title(source+" → "+target,color=navy,weight="bold")
fig.text(.035,.04,"验证集  /  1,917 位患者  /  2,000 次配对 Bootstrap  /  各种子共用同一组重采样权重",color=navy)
fig.savefig(OUT/"paired.png",dpi=160)
plt.close(fig)
