from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_fscore_support
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
out = root / "docs/day4"
out.mkdir(exist_ok=True, parents=True)
pred = root / "results/predictions"
names = ["BCE", "Weighted BCE", "Focal Loss"]
labels = ["NORM","MI","STTC","CD","HYP"]
groups = ["E01","E02","E03"]
summary, details = [], []
with np.load(root/"ToB联调包/npz/val.npz") as ref:
    ids, y = ref["ecg_id"], ref["y"]
assert y.shape == (2146,5) and len(np.unique(ids)) == len(y)
for g, name in zip(groups,names):
    with np.load(pred/f"{g}_val.npz") as a:
        np.testing.assert_array_equal(ids,a["ecg_id"])
        np.testing.assert_array_equal(y,a["y"])
        p = a["prob"]
    assert p.shape == y.shape and ((p>=0)&(p<=1)).all()
    h = pd.read_csv(root/f"checkpoints/{g}/history.csv")
    b = h.loc[h.val_macro_auprc.idxmax()]
    ap = average_precision_score(y,p,average=None)
    np.testing.assert_allclose(ap,b[["AP_"+l for l in labels]],atol=1e-6)
    au = roc_auc_score(y,p,average=None)
    hit = p>=.5
    pr,re,f,_ = precision_recall_fscore_support(y,hit,average=None,zero_division=0)
    summary.append([g,name,int(b.epoch),len(h),round(h.seconds.sum()),ap.mean(),au.mean(),f.mean()])
    for j,l in enumerate(labels):
        t,r = y[:,j]==1, hit[:,j]
        details.append([g,l,ap[j],au[j],pr[j],re[j],f[j],sum(t&r),sum(~t&r),sum(t&~r),sum(~t&~r)])
s = pd.DataFrame(summary,columns="实验 损失函数 最佳轮 总轮数 耗时秒 Macro-AP Macro-AUROC Macro-F1".split())
d = pd.DataFrame(details,columns="实验 类别 AP AUROC Precision Recall F1 TP FP FN TN".split())
for table,file in [(s,"summary"),(d,"classes")]:
    table.to_csv(out/(file+".csv"),index=False,encoding="utf-8-sig")
hyp = d[d["类别"]=="HYP"].reset_index(drop=True)
# The written interpretation below describes this specific run.
if not (np.allclose(s.iloc[:,5:].values, [[.8225,.9325,.7366],[.8165,.9300,.7312],[.8070,.9263,.7356]], atol=.00005)
        and hyp[["TP","FP","FN"]].values.tolist()==[[114,32,154],[199,205,69],[145,74,123]]):
    raise ValueError("Predictions changed. Update day 4 interpretation before publishing.")
plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"font.size":12,"text.color":"#17314a","ytick.color":"#17314a","xtick.color":"#52667a"})
colors = ["#245787","#078276","#bc592e"]
def chart(data, title, subtitle, file, low):
    fig,ax = plt.subplots(figsize=(11,5.6))
    fig.subplots_adjust(left=.18,right=.92,top=.71,bottom=.13)
    fig.text(.05,.898,title,fontsize=21,weight="bold")
    fig.text(.05,.815,subtitle,fontsize=12)
    for k,(g,name,c) in enumerate(zip(groups,names,colors)):
        v = data.iloc[k].to_numpy()
        yy = -np.arange(len(v)) + (.23-k*.23)
        ax.scatter(v,yy,color=c,s=55,label=g+"  "+name)
        for x,z in zip(v,yy):
            ax.annotate(f"{x:.4f}",(x,z),xytext=(9,0),textcoords="offset points",va="center",color=c,fontsize=11)
    ax.set_yticks(-np.arange(len(v)),data.columns)
    ax.set_xlim(low,1.04 if low else 1)
    ax.set_ylim(-len(v)+.5,.5)
    ax.legend(loc="lower left",bbox_to_anchor=(0,1),ncol=3,frameon=False)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=8)
    ax.grid(axis="x",color="#dae3eb")
    ax.set_axisbelow(True)
    fig.savefig(out/file,dpi=180)
    plt.close(fig)
chart(s.iloc[:,5:],"普通 BCE 的三项宏平均指标均最高","验证集 2,146 条记录    /    F1 使用固定阈值 0.5    /    横轴从 0.70 开始","overall.png",.7)
chart(hyp[["Precision","Recall","F1"]],"HYP 召回率以加权 BCE 最高，F1 以 Focal Loss 最高","验证集 268 条 HYP 阳性记录    /    固定阈值 0.5","hyp.png",0)
def md(df):
    def row(items):
        return "| "+" | ".join(f"{x:.4f}" if isinstance(x,float) else str(x) for x in items)+" |"
    return "\n".join([row(df.columns),row(["---"]*len(df.columns))]+[row(r) for r in df.itertuples(index=False,name=None)])
report = f"""# 第四天 · PTB-XL 长尾分类实验

在第 9 折验证集上，普通 BCE 的 Macro-AP 最高。固定阈值 0.5 时，Weighted BCE 比普通 BCE 多检出 85 条 HYP 阳性记录，同时增加 173 条误报。

## 实验设置

三组均使用 1D-ResNet，折 1–8 训练，折 9 验证。每组独立初始化，随机种子 42，AdamW 学习率 0.001，批大小 64，最多 30 轮。按五类平均 AP 选模，连续 5 轮未提升即早停。E02 按训练集各类阴性数与阳性数之比加权，E03 使用 α=0.5、γ=2。

{md(s)}

![三组宏平均指标](overall.png)

## 各类别平均精确率 AP

{md(d.pivot(index="实验",columns="类别",values="AP")[labels].reset_index())}

E01 在五类 AP 上均领先。E02 和 E03 的 HYP AP 均低于 E01，固定阈值下的召回率提升不能直接解释为排序能力改善。

## HYP 在固定阈值下的表现

{md(hyp.drop(columns=["类别","AP","AUROC"]))}

![HYP 精确率、召回率与 F1](hyp.png)

E02 将漏检从 154 条降至 69 条，精确率从 78.08% 降至 49.26%。E03 的 HYP F1 比 E02 高约 0.0032。这里只比较单次训练，无法据此判断小幅差异是否稳定。

## 后续评价

保留 E01 作为 Macro-AP 基线。C 已完成三组逐类阈值搜索，B 已复核。详见[权重、阈值与共现分组联合分析](analysis.md)。阈值确定后再使用第 10 折进行最终评价。本次未使用测试集。

[整体指标](summary.csv) · [各类别指标与混淆矩阵计数](classes.csv) · [复算脚本](../../evaluation/day4.py)
"""
(out/"README.md").write_text(report,encoding="utf8")
note = """# PTB-XL 第四天验证集交接

E01 为 BCE，E02 为 Weighted BCE，E03 为 Focal Loss。三个 npz 均为最佳轮次在第 9 折上的输出，行序一致。

ecg_id 为 2146 条记录的编号。y 和 prob 均为 2146 × 5，列序为 NORM、MI、STTC、CD、HYP。y 为多热标签，prob 已做 sigmoid，可直接按 prob >= 0.5 复核 classes.csv。

请逐类在验证集选择阈值，记录选择规则并与固定阈值比较。测试集留待方案确定后评价。包内含记录编号和标签，请仅在项目授权范围内使用。
"""
with zipfile.ZipFile(out/"C_day4.zip","w",zipfile.ZIP_DEFLATED) as z:
    z.writestr("README.md",note)
    for path in [pred/f"{g}_val.npz" for g in groups]+[out/"summary.csv",out/"classes.csv"]:
        z.write(path,path.name)
with zipfile.ZipFile(out/"C_day4.zip") as z:
    assert z.testzip() is None
print(s.to_string(index=False),hyp.to_string(index=False))
