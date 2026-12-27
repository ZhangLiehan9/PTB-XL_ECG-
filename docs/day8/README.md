# 第 8 天 B 组回执与训练方法

## 冻结清单 §10.3 回执（供 A 补录）

B 在 zlh 91face7 工作区使用 ToB联调包/npz 完整集。test.npz 共 103,662,674 字节，SHA-256 为 34996411a96889e45957f87233e8d4b1b446e7375af899867c2e300b8a9a10ae。四字段指纹与 A 一致，逐行核对 2,158 条记录、1,877 位患者，记录和患者与训练、验证集均无交集。

已完成一次测试推理。后续只复用 results/day8/test/E01_test.npz，禁止重选模型或阈值。C 从 results/day8/E01_for_C.zip 读取 ecg_id、y、prob 和冻结阈值，按原顺序独立评价。包内预测和本地原件逐字节一致，重新计算两套指标及混淆矩阵与 test.json 一致。

- E01_test.npz SHA-256 为 69161c44cbcf7ccbce6e15b15530e36fd5381efbd3b406060bb3006bd071eb97
- E01_for_C.zip SHA-256 为 5070a410985f05363a494ca4e1f06d4a95dbdd48193387f2a698a27bedb62cbe

## 训练与复现

第 1–8 折训练（17,084 条），第 9 折验证（2,146 条），第 10 折测试。仅用训练集统计量逐导联标准化。100 Hz 十二导联输入为 12×1000。ResNet1D 四阶段各含两个残差块，通道数依次为 64、128、256、512。全局平均池化和 Dropout 0.3 后输出五个 logits。E01 使用无加权 BCEWithLogitsLoss、AdamW、学习率 0.001、权重衰减 0.0001、批量 64、种子 42。最多训练 30 轮，按验证集五类平均 AP 选轮，连续 5 轮无提升停止。原训练第 17 轮停止，第 12 轮最佳，验证 Macro-AP 0.8225。本次直接加载冻结权重。

复现实验可在仓库根目录执行以下命令，输出与正式权重隔离。

    .\.venv\Scripts\python.exe train.py --experiment E01 --data "ToB联调包/npz" --output results/reproduce

## 正式结果

概率经 sigmoid 得到。按 NORM、MI、STTC、CD、HYP 顺序，逐类阈值为 0.52、0.25、0.39、0.51、0.19，概率达到阈值即判阳性。

|口径|Macro-AUROC|Macro-AP|Macro-Precision|Macro-Recall|Macro-F1|Micro-F1|
|---|---:|---:|---:|---:|---:|---:|
|固定 0.5|0.9269|0.8217|0.7876|0.6964|0.7283|0.7760|
|冻结逐类|0.9269|0.8217|0.7113|0.7956|0.7491|0.7785|

逐类阈值下 HYP 召回率从 0.3969 升至 0.6794，精确率从 0.7704 降至 0.5477。结果仅描述本次冻结模型。

## 代码指纹复核

freeze.json 记录 B 工作区原始字节。按 1 起算，baseline.yaml 第 11、12 行和 resnet1d.py 第 44 行使用 CRLF，其余行 LF。train.py 全部 CRLF。将本机 CRLF 转为 LF 后，三份文件逐字节等于 91face7 的 Git blob。原始哈希如下。

- configs/baseline.yaml 3f3e0bc0fe4e9fe2e6af3a67e54b22efd574f3baeec565a68eb730e8df0e5d2d
- models/resnet1d.py b1f7db150054629d721c5c12205858b66924e924d9332f7f8569d35878e3afc5
- train.py 24475faad9a585c4b35f69354fe35d39bac4a7df95cdcf0342602f12bdc61b31

当前分支跟踪 12 个 best.pt 和两个第七天 ZIP。合并前由仓库管理员协调访问权限、历史清理及受限交付。仅取消跟踪不能删除历史版本。
