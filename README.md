# PTB-XL 十二导联心电图多标签分类

[代码复现指南](代码复现指南.md) · 环境安装、预处理、训练、预测、指标复核和答辩材料索引

使用 100 Hz、10 秒心电图预测 NORM、MI、STTC、CD、HYP。A 负责预处理和共现分析，B 负责 ResNet1D 训练与消融，C 负责评价、阈值与错误分析。项目用于课程实验。

## 多种子验证与创新点摘要

[45 次训练清单](docs/multiseed/training.csv) · [融合对比图](docs/multiseed/fusion.png) · [融合明细](docs/multiseed/fusion.csv) · [消融区间图](docs/multiseed/paired.png) · [配对明细](docs/multiseed/paired.csv)

训练清单覆盖 16 次损失函数对比、种子 42 的 5 次屏蔽实验和 24 次配对训练。每行对应一个完整训练，排除中断、小样本与重复运行。best_score 按 monitor 所示的五类或共同四类 AP 计算，屏蔽列留空。所有新增比较均使用第 9 折的 2,146 条记录，正式测试仍采用冻结的 E01。

**不同损失函数的概率融合。** 每个种子内按记录和标签平均 E01–E04 概率，再对比同种子 E01。种子 42、44、45、46 中四次均观察到提升。四个种子平均 Macro-AP 从 0.8162 升至 0.8247，HYP AP 从 0.6549 升至 0.6685。HYP 增量介于 0.0021 与 0.0259，改善幅度随种子变化。四次共用验证集，尚无外部验证。

**有向监督贡献与稳定性。** 比较完整与屏蔽源标签后的目标 AP，两个模型均按共同四类选轮。种子 43–46 采用相同配对设计。种子 42 复用 E01，只列入早期探索。

|源 → 目标|平均 ΔAP|种子间样本标准差|正 / 负次数|均值的患者级 95% 区间|
|---|---:|---:|---:|---:|
|STTC → HYP|+0.01088|0.01852|3 / 1|[−0.00096, 0.02359]|
|HYP → STTC|+0.00058|0.01002|2 / 2|[−0.01016, 0.01259]|
|CD → HYP|−0.00485|0.01600|1 / 3|[−0.02265, 0.01172]|

三条方向均发生过反号，平均差值区间均跨零。共现强度不足以判断监督收益是否稳定。以 1,917 位患者为抽样单位，有放回重采样 2,000 次（随机种子 20261227），保留每位患者全部记录。每次对所有种子和模型采用相同患者权重，先计算配对差值再跨种子平均，最后取 2.5% 和 97.5% 分位数。区间反映固定模型下的患者抽样波动，未涵盖重新训练和选模的不确定性，也未校正多重比较。

有授权归档时，在根目录执行 python evaluation/multiseed.py 可重建上述五份文件。需提供 ToB联调包/npz/val.npz 以及训练清单 root 列各目录下的 checkpoints 和 results/predictions。种子 44–46 的主实验从 results/repeats 自动匹配唯一完成的 30 轮上限配置，消融从 results/resume/ablation-44-46 读取。归档、权重及逐条预测不随包分发。

## 课程报告与交付材料

[原始波形预处理、多种子复训与独立验证操作手册](docs/day9/retraining.md)

[离线完整报告](docs/final/report.html)（下载后用浏览器打开，可打印） · [在线阅读](docs/final/report.md) · [复现记录](docs/day9/README.md)

- A 的数据探索包括[全量标签分布](docs/final/label_counts.csv)、[标签基数](docs/final/label_cardinality.md)、[共现矩阵](docs/final/cooccurrence.md)、[UpSet 图](docs/final/upset_combinations.png)和[种子 42 四象限分析](docs/final/cooccurrence_vs_contribution_A.md)。
- C 的结果包括[六例去标识化对照](docs/final/cases.csv)、[五类混淆矩阵](docs/final/confusion.png)、[导联排序](docs/final/lead_importance_ranking.csv)与[导联遮挡明细](docs/final/lead_ablation_ap.csv)。
- [四模型等权融合](docs/final/ensemble.csv)和[消融差值区间](docs/final/bootstrap.csv)是验证集补充分析。具备本地授权归档时，运行 python evaluation/validation_extension.py 可重建这两份表，会覆盖同名文件。需要 ToB联调包/npz/val.npz、results/predictions 下的 E01–E04 验证预测、results/day6 和 results/day7/seed43 各自 results/predictions 下的五组和六组验证预测。无需测试集。

## 最终结果

第 1–8 折训练（17,084 条），第 9 折验证（2,146 条），第 10 折测试（2,158 条）。普通 BCE 的 E01 在第 12 轮取得最佳验证 Macro-AP 0.8225，第 17 轮早停。下表为冻结后的测试结果，AUPRC 按 Average Precision 计算。

|判定规则|Macro-AUROC|Macro-AP|Macro-P|Macro-R|Macro-F1|Micro-F1|
|---|---:|---:|---:|---:|---:|---:|
|统一 0.5|0.9269|0.8217|0.7876|0.6964|0.7283|0.7760|
|验证集逐类阈值|0.9269|0.8217|0.7113|0.7956|0.7491|0.7785|

按上述标签顺序，sigmoid 概率达到 0.52、0.25、0.39、0.51、0.19 即判阳性。HYP 召回率从 0.3969 升至 0.6794，精确率从 0.7704 降至 0.5477。

[逐类与总体指标](docs/day9/test_review_summary.csv) · [第九天验收与整合说明](docs/day9/README.md) · [冻结记录](docs/day7/freeze.json) · [模型与训练方法](docs/day8/README.md)

### 早期三方确认与双种子结果

2026-12-27 三方确认冻结方案。A 的第八天记录（mrj@7740719）与 B、C 的正式结果一致。第 10 折只做了一次模型推理，后续核对均复用预测。

下表为完整监督与屏蔽源标签后，目标标签验证 AP 的差值。种子 42 复用 E01 第 12 轮，种子 43 配对重训完整对照。两种口径仅比较方向。

|源标签 → 目标标签|种子 42|种子 43|观察|
|---|---:|---:|---|
|STTC → HYP|+0.012475|+0.037397|两次均为正|
|HYP → STTC|+0.016386|−0.009753|方向未复现|
|CD → HYP|−0.006011|−0.013008|两次均为负|

其余 17 个方向只有单种子结果。[A 的配对验收表](docs/day9/A/seed43_pairs_A.md) · [对照图](docs/day9/A/seed43_delta_comparison.png)

## 在 Windows PowerShell 复现

在仓库根目录使用 Python 3.13，建议新建独立环境。下面三个测试使用模拟数据，无需下载波形。

~~~powershell
py -3.13 -m venv .venv-repro
$p = ".\.venv-repro\Scripts\python.exe"
& $p -m pip install -r requirements.txt
& $p -m pip check
$env:OMP_NUM_THREADS = "4"
& $p smoke_test.py
& $p training_test.py
& $p ablation_test.py
~~~

### 五维标签构建

[prepare_data.py](prepare_data.py) 的 build_labels 解析 ptbxl_database.csv 中的 scp_codes 字典，以代码键匹配 scp_statements.csv，仅保留 diagnostic=1 的代码并读取 diagnostic_class。按 NORM、MI、STTC、CD、HYP 固定顺序，出现该大类记 1，否则记 0。同类多次命中只计一次，代码置信度不作额外筛选。例如 MI 与 STTC 同时出现时为 [0,1,1,0,0]。训练数据构建时排除五类均未命中的 411 条，21,799 条中保留 21,388 条。无标签推理保留所有输入行。

### 准备数据并训练

在三方整合版中，将获准使用的 PTB-XL 1.0.3 解压到 PTB_XL数据，目录下直接包含 ptbxl_database.csv、scp_statements.csv 和 records100。运行下列预处理命令会写入 data/processed，请使用空输出目录。已有 A 的联调包可跳过预处理，将下方 $data 改为 "ToB联调包/npz"。

~~~powershell
& $p prepare_data.py --mode all
$data = "data/processed"
~~~

train.npz 和 val.npz 分别包含 x（float32，N×12×1000）、y（float32，N×5）、ecg_id 和 patient_id（int64）。仅用训练集统计量标准化。先用 smoke 子目录跑一轮，再按需全量训练。

~~~powershell
$run = "results/repro-" + (Get-Date -Format yyyyMMdd-HHmmss)
& $p train.py --data "$data/smoke" --epochs 1 --output "$run/trial"
& $p train.py --data $data --experiment E01 --output "$run/full"
~~~

在 $run/full 下查看 checkpoints/E01 的 config.yaml、history.csv、best.pt 和 results/predictions/E01_val.npz。训练只使用训练和验证折，按五类平均 AP 选轮。复现实验不会替换正式结果。E02 为加权 BCE，E03 为 Focal Loss，E04 为平方根权重 BCE，可分别替换实验编号。

### 教师评测与无标签预测

[predict.py](predict.py) 在 CPU 上运行。使用上文环境中的 $p。公开仓库不含权重，可使用上一步训练生成的 best.pt，或由项目组单独提供匹配的权重与训练集统计量。只加载可信权重。输入为 NPZ，字段如下。

|字段|要求|
|---|---|
|x（必需）|任意正数 N 条，形状 N×12×1000 或 N×1000×12，100 Hz、10 秒，按 I、II、III、aVR、aVL、aVF、V1 至 V6 排列。调用前自行确认采样率、单位和顺序。|
|ecg_id|可选的一维唯一整数或 Unicode 字符串，缺省使用从 0 开始的行号|
|y|可选，N×5 的 0/1 真实标签，顺序见上文。无需 patient_id。|

以下第一条使用重训权重和带标签的标准化验证集进行端到端检查。第二条用于独立的未标准化毫伏波形，替换输入路径即可。两种预处理参数必须且只能选一个，已标准化的数据切勿再传 --stats。

~~~powershell
$weights = "$run/full/checkpoints/E01/best.pt"
& $p predict.py --input "$data/val.npz" --standardized --weights $weights --out "$run/validation"
& $p predict.py --input "internal.npz" --stats "$data/stats.npz" --weights $weights --out "$run/internal"
~~~

已有正式 E01 权重和 A 的联调包时，可直接复核完整验证集。四模型示例要求本地备齐四个完整监督模型，按样本逐类平均 sigmoid 概率。

~~~powershell
$p = ".\.venv-repro\Scripts\python.exe"
$dest = "results/predict-" + (Get-Date -Format yyyyMMdd-HHmmss)
& $p predict.py --input "ToB联调包/npz/val.npz" --standardized --weights checkpoints/E01/best.pt --thresholds docs/day8/E01_val_thresholds.npy --out "$dest/E01"
& $p predict.py --input "internal.npz" --standardized --weights checkpoints/E01/best.pt checkpoints/E02/best.pt checkpoints/E03/best.pt checkpoints/E04/best.pt --out "$dest/fusion"
~~~

输出目录必须是新目录。probabilities.csv 保存连续概率，predictions.csv 保存二值结果，列顺序均为 ecg_id,NORM,MI,STTC,CD,HYP，保留输入行序。排名若使用 AUROC 或 AP，请提交连续概率。默认阈值为 0.5，概率达到阈值判阳性。可用 --thresholds 传入对应模型在验证集确定的五元素 NPY，原 E01 阈值只适用于冻结 E01。若有真值且每列均有正负例，会打印逐类、Macro、Micro 指标并生成带混淆矩阵的 metrics.json。缺类时保留预测并提示跳过指标。请勿在内部评测集上搜索阈值或再次使用已评估的第 10 折筛选模型。

### 复核种子 43 配对实验

使用上面的 $data 指向完整训练集与验证集。持有 B 第七天交接包的成员可执行下列命令。省略 --zip 时只核对汇总表。结果写入 results 下的 metrics、tables、figures，正式验收记录保存在 docs/day9/A。

~~~powershell
& $p ablation_analysis.py --stage seed43 --data $data --zip results/day7/day7.zip
~~~

### 复核正式结果

仅使用已授权的第八天预测、参考指标和 A 的编号表。整合版中执行下列命令，检查输出 test_review.json 的 checks.all_passed。无需加载测试波形或重新选择阈值。

~~~powershell
& $p evaluation/day8_review.py --pred results/day8/test/E01_test.npz --thresholds docs/day8/E01_val_thresholds.npy --reference results/day8/test.json --ids test_ids_A.csv --out-dir results/day9/check
~~~

原始波形、逐条预测、权重与交接压缩包不随代码发布。没有受限文件时可阅读[汇总复核记录](docs/day9/test_review.json)。请勿再次运行带 --confirmed-test 的推理。

## 实验记录

[技术方案](技术方案_v1.0.md) · [数据联调](docs/day2/README.md) · [基线](docs/day3/README.md) · [损失对比](docs/day4/README.md) · [平滑权重](docs/day5/README.md) · [标签消融](docs/day6/report.md) · [双种子复跑](docs/day7/README.md)
