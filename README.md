# PTB-XL 多标签分类 · 模型训练与长尾实验

[第一天 · 技术方案](技术方案_v1.0.md) → [第二天 · 联调验收](docs/day2/README.md) → [第三天 · BCE 基线](docs/day3/README.md) → [第四天 · 损失函数对比](docs/day4/README.md) · [三方联合分析](docs/day4/analysis.md)

B 使用 A 交付的标准化波形和标签独立训练。以下补充分析使用已保存的预测与 A、C 的第四天提交复核，未改变原模型、训练数据或选模规则。

## 环境

在本文档所在目录打开 PowerShell，直接运行 `.\.venv\Scripts\python.exe smoke_test.py`。已有环境使用 Python 3.13.3，复用系统安装的 PyTorch 2.9.0 CPU 等库，新增依赖位于 .venv。requirements.txt 记录直接依赖。换机时在项目根目录执行以下命令重建独立环境。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe smoke_test.py
```

## 模型与数据接口

按实施方案第 5 节实现一维残差网络。输入 float32 张量 [B,12,1000]，每条记录为 100 Hz、10 秒。若读取结果为 [1000,12]，先转置。目标为 float32 多热向量 [B,5]，顺序固定为 NORM、MI、STTC、CD、HYP。

入口使用核宽 7、步长 2 的卷积和最大池化。四阶段各含两个双卷积残差块，卷积核宽 3。后三阶段首块用步长 2 下采样，捷径用 1×1 卷积匹配形状。各阶段输出通道数和时间长度依次为 64×250、128×125、256×63、512×32。全局平均池化后接 Dropout 和线性层，共 3,851,397 个可训练参数。

训练时将原始 logits 送入 BCEWithLogitsLoss。推理时调用 model.eval() 并对输出逐项 sigmoid。configs/baseline.yaml 记录训练计划，折 1–8 训练，折 9 按 Macro-AUPRC 选模及调阈值，折 10 留待最终评估。

## 训练与联调

将 train.npz 和 val.npz 放入 data/processed。每份含 x（float32，N×12×1000）、y（float32，N×5）、ecg_id 和 patient_id（int64，长度 N）。使用训练集统计量标准化。训练入口检查两组记录和患者是否重叠，不读取测试集。

在项目根目录运行以下命令。前两项使用模拟数据，分别检查一次参数更新和四组训练流程。第三项用真实数据计时一轮，输出单独存放。第四项执行正式基线。

```powershell
.\.venv\Scripts\python.exe smoke_test.py
.\.venv\Scripts\python.exe training_test.py
.\.venv\Scripts\python.exe train.py --epochs 1 --output results/trial
.\.venv\Scripts\python.exe train.py --experiment E01
```

E01 使用普通 BCE，E02 使用训练集负正样本数比作为正例权重，E03 使用 Focal Loss（α=0.5，γ=2），E04 使用 E02 权重的平方根。每轮按完整验证集五类 AP 均值选模，同分保留较早轮次，连续 5 轮未提高时停止。

checkpoints/E01 下保存 config.yaml、history.csv 和 best.pt（权重键 model）。重新加载最佳权重并核对验证概率后，按原顺序写入 results/predictions/E01_val.npz，字段为 ecg_id、y、prob。同组重跑会覆盖输出，可用 --output 指定新目录。

## 第三天 E01 全量 BCE 基线

1D-ResNet 使用普通 BCE 训练，第 12 轮验证集 **Macro-AP 达到 0.8225**，随后连续 5 轮未提升，第 17 轮早停。已核对新版全量数据的标准化与患者划分，重载最佳权重后，验证预测与导出文件一致。未使用测试集。

[实验配置](docs/E01/config.yaml) · [逐轮日志](docs/E01/history.csv)

| 验证指标 | NORM | MI | STTC | CD | HYP | Macro |
|---|---:|---:|---:|---:|---:|---:|
| AP | 0.9343 | 0.8358 | 0.8044 | 0.8649 | 0.6729 | 0.8225 |

验证集 Macro-AUROC 为 0.9325，统一阈值 0.5 时 Macro-F1 为 0.7366。HYP 的 AP 最低，后续将对比不同损失函数下的 HYP AP 和整体 Macro-AP。

![训练和验证 BCE 损失及验证 Macro-AP，虚线标记第 12 轮](docs/E01/curves.png)

### 复现与交接

将新版全量 train.npz（17,084 条）和 val.npz（2,146 条）放入 `ToB联调包/npz`。下列命令使用独立输出目录，避免覆盖原始 E01 结果。

```powershell
.\.venv\Scripts\python.exe train.py --data ToB联调包/npz --experiment E01 --output results/reproduce
```

原始运行的最佳权重位于本地 `checkpoints/E01/best.pt`，评价文件为 `results/predictions/E01_val.npz`。其中 prob 为 2146 × 5 的概率矩阵，列顺序同上表。复现时这两个路径均相对于指定输出目录。

### CPU 预算

Intel Core i5-1340P，PyTorch 2.9.0+cpu，模型参数 3,851,397 个。日志累计 48 分 42 秒（含每轮验证），平均每轮约 172 秒。按相同早停轮数和速度串行估算，E02 至 E04 共需约 2 小时 26 分钟。若按后期每轮约 220 秒且每组跑满 30 轮估算，三组共需约 5 小时 30 分钟。

## 第二天真实小样本联调记录

新版 ToB联调包/npz 存放全量数据，小样本位于其 smoke 子目录。全量训练集 17084 条，逐导联均值接近 0、标准差接近 1，与验证集 2146 条记录无患者或 ECG 编号重叠。小样本与对应全量记录逐项一致。

```powershell
$env:OMP_NUM_THREADS = '4'
.\.venv\Scripts\python.exe train.py --data ToB联调包/npz/smoke --epochs 1 --output results/v2_one
.\.venv\Scripts\python.exe train.py --data ToB联调包/npz/smoke --output results/v2_smoke
```

128 条训练记录、64 条验证记录，三次验证的编号和标签一致。固定阈值为 0.5。

| 数据及轮次 | Macro-AP | Macro-AUROC | Macro-F1 |
|---|---|---|---|
| 旧版第 1 轮 | 0.4174 | 0.5740 | 0 |
| 新版第 1 轮 | 0.4761 | 0.6853 | 0.1428 |
| 新版第 21 轮 | 0.7235 | 0.8312 | 0.6209 |

新版第 26 轮早停，重载第 21 轮权重后预测一致。评价联调使用本地 `results/v2_smoke/results/predictions/E01_val.npz`。仅用于小样本联调，正式实验需重新训练和选择阈值。

## 第四天 · Weighted BCE 与 Focal Loss

在同一验证集上，E01、E02、E03 的 Macro-AP 分别为 0.8225、0.8165、0.8070。固定阈值 0.5 时，E02 比 E01 多检出 85 条 HYP 阳性记录，同时增加 173 条误报。E03 的 HYP F1 最高，为 0.5955。

[实验报告与图表](docs/day4/README.md) · [整体指标](docs/day4/summary.csv) · [逐类指标](docs/day4/classes.csv)

在项目根目录执行 ` .\.venv\Scripts\python.exe evaluation/day4.py ` 可用本次训练日志和验证集预测重新生成材料。本地生成的 `docs/day4/C_day4.zip` 含记录编号和标签，仅供项目授权成员使用。

[第五天 · 平滑权重、四组指标与 A/C 交接](docs/day5/README.md)

[第五天标签屏蔽与双向小样本验收](docs/day5/ablation.md)

[第六天 · 五组标签消融、贡献矩阵及 A/C 交接](docs/day6/report.md)

[第七天 · 关键实验复跑、训练步骤与冻结清单](docs/day7/README.md)
