# PTB-XL 复训与独立验证操作手册

在项目根目录用 PowerShell 执行。以下步骤用于新增实验。第 10 折已用于冻结 E01 正式评估，不用来筛选融合、阈值或种子。

## 1. 环境

在仓库根目录首次运行时创建独立环境。已有环境可直接指定 $p。

~~~powershell
py -3.13 -m venv .venv-repro
$p = '.\.venv-repro\Scripts\python.exe'
& $p -m pip install -r requirements.txt
$env:OMP_NUM_THREADS = '4'
$env:PYTHONUTF8 = '1'
& $p -m pip check
$data = 'ToB联调包/npz'
~~~

已取得完整联调包的成员可直接复训跳至第 3 节。只做独立验证跳至第 5 节。

## 2. 从原始波形重新预处理

准备获授权的 PTB-XL 1.0.3 原始数据。在根目录的 PTB_XL数据 下直接放入 ptbxl_database.csv、scp_statements.csv、records100/（保留子目录、.hea 和 .dat 文件）。不需要 records500。脚本会复用已存在的 stats.npz，下面先检查输出为空，避免复用旧统计或覆盖旧结果。

~~~powershell
foreach ($item in 'ptbxl_database.csv','scp_statements.csv','records100') {
    if (!(Test-Path "PTB_XL数据/$item")) { throw "缺少 $item" }
}
if ((Test-Path data/processed) -and (Get-ChildItem data/processed -Force)) {
    throw '请在新的项目副本中执行预处理，保留原输出'
}
& $p prepare_data.py --mode all
if ($LASTEXITCODE) { throw '预处理失败' }
Get-Content data/processed/reports/data_check.md -Encoding utf8
$data = 'data/processed'
~~~

检查五类映射、100 Hz、导联顺序、每条 12×1000 和数值有限性。仅用第 1–8 折拟合逐导联标准化参数。预期训练、验证、测试分别为 17084、2146、2158 条，三对患者交集均为 0。输出包含 stats.npz、train.npz、val.npz、test.npz 和 smoke 子集。生成测试文件不会调用模型。不要替换已冻结交接包。

## 3. 训练

~~~powershell
# 先走通 128/64 条小样本
& $p repeat_train.py --data "$data/smoke" --seeds 44 --models E01 --epochs 1
if ($LASTEXITCODE) { throw '小样本训练失败' }
# 全量四组复训（若只需要基线，保留 E01 即可）
& $p repeat_train.py --data $data --seeds 42 --models E01 E02 E03 E04
~~~

正式复训不要加 --epochs 1。默认最多 30 轮，耐心 5 轮，按验证 Macro-AP 选模。全量是指用完整训练折训练，不合并验证或测试折。程序打印 results/repeats/run-随机串。其内 summary.csv 含每类和 Macro AP。每个 seed 子目录包含 checkpoints/实验名 下的 best.pt、config.yaml、history.csv 以及 results/predictions 下的验证预测。多模型模式对所列模型逐条逐类平均 sigmoid 概率，无可训练融合参数。四组历史时间合计约 2 小时 28 分，实际耗时依设备与早停轮数变化。

## 4. 选做多种子稳定性检查

~~~powershell
# 方案 A：检验四模型融合提升，3×4=12 次训练
& $p repeat_train.py --data $data --seeds 44 45 46 --models E01 E02 E03 E04
# 方案 B：检验消融方向，3×3×2=18 次训练
& $p repeat_train.py --data $data --seeds 44 45 46 --pairs STTC HYP CD
~~~

可分别执行。方案 A 对每个种子计算 mean_probability 减同种子 E01 的 Macro-AP 和 HYP AP，汇报所有差值、均值、样本标准差、正值次数。方案 B 的 source 依次对应 STTC→HYP、HYP→STTC、CD→HYP。每个方向完整和屏蔽模型使用相同种子，排除源标签后按共同四类 AP 选轮。summary.csv 的 AP 是完整对照目标 AP，reference_AP 是屏蔽目标 AP，delta_AP 为前者减后者。种子 43 的原配对结果可作参照，种子 42 原消融复用 E01，勿直接混算。重复训练可能改变结论，不回写原正式指标。

## 5. 验证融合是否泛化

1. 预先登记固定 E01–E04 权重、标签顺序、等权公式、主指标 Macro-AP 和 HYP AP。另存四份 best.pt 的 SHA-256。只评估 AP 无须阈值。
2. 准备独立的带标签队列，核对患者无重叠、来源、导联顺序、单位、采样率与五类标注定义；未标注的类别不能直接当阴性。用原训练 stats.npz 处理输入。若没有独立队列，只能报告内部验证。
3. 四个模型均使用 eval 模式和无梯度推理，在同一队列按相同记录顺序分别输出 sigmoid 概率。按元素平均，不能直接平均四个 AP。保留 E01 为配对对照。
4. 比较两项 AP 差值，按患者配对重采样给出区间。若比较 F1，仅用开发集给融合另选阈值并预先冻结。不要在新队列调整权重或阈值。
5. 若需改进 HYP，先在开发数据内部按患者分折，在相同召回率下比较精确率和误报数。可先验证对 HYP 使用单独融合权重，再试只给 HYP 加温和正例权重。前者可复用预测，后者需改损失并重训。筛选后锁定一个方案再到独立队列验证。
