# 第九天 B 验收与合并说明

## 数据与指标

远端 main 为 c135425，A 的 mrj 为 7740719（第八天），B 的 zlh 起点为 3551bca，C 的 wlf 为 28954db。A 的 tables/freeze_checklist.md 第 10 节记录三方确认、指纹核对和最终评价，本地确认单及编号表用于辅助核对。测试数据及预测的 SHA-256 与[第八天记录](../day8/README.md)一致。

本地 C 第八天 Word 与 wlf 原件字节一致。表 2 两套口径共 14 行的五项指标与[复算结果](test_review_summary.csv)逐行匹配到四位小数，CSV 与 C 远端数据一致。使用 C 的 day8_review.py 对照 B 的 test.json，编号及行序通过，含混淆矩阵的 110 个数值字段最大绝对差为 0，见[核对明细](test_review.json)。错误案例和 E12 导联遮挡属于扩展分析，本次未重跑。

## A 第八天增量核验

- 对比 mrj 的 1835d69 与 7740719，唯一变更的 Python 文件为 ablation_analysis.py。五个根目录脚本的项目路径已统一为脚本所在目录。种子 43 验收直接读取 docs/day7 的汇总、明细、选轮表和冻结清单，种子 42 参考 [A 的消融复算](A/ablation_check.json)。无需额外安装依赖。
- A 的 predictions/E01_test.npz 与 B 的正式预测逐字节一致。A 的 predictions/seed43 下六份验证预测与 B 的同名原件也逐字节一致。七份文件、病例编号及单条波形图均不收录到候选分支。
- 使用 B 的 day7.zip 和完整联调包复跑六组，均对齐 2,146 条验证记录，目标 AP 与明细差为 0，最佳轮、停止轮与选轮表一致。两组以 HYP 为目标的完整对照预测相同，E01 权重指纹通过。[A 的验收明细](A/seed43_check.json)及[结论](A/seed43_pairs_A.md)来自 7740719。报告第 3.8 节应保留 HYP→STTC 在种子 43 反号的说明。
- A 的 README 提及 metrics/test_final_A_check.json 与 tables/test_final_A_check.md，当前提交未包含这两个文件。三方结果依据 A 的冻结清单、B 的正式预测和 C 的 110 字段核对记录确认。

## 运行检查

- Windows、Python 3.13.3、torch 2.9.0+cpu，四线程。按三方 Python 导入整理八项依赖，删除未使用的 seaborn 和 UpSetPlot。采用 B 实测版本，A 原环境为 Python 3.12。八项导入及 pip install --no-index --dry-run -r requirements.txt 通过。
- 本机 .venv 继承系统包，pip check 报告 JupyterLab 缺 ipykernel、scipy-stubs 缺 optype、pyOpenSSL 与 cryptography 版本冲突。这些包未由项目直接使用。后续已另建独立环境验证。
- smoke_test.py、training_test.py、ablation_test.py 通过。A 的 128/64 条真实小样本训练一轮，验证 Macro-AP 0.47615。运行 python -m evaluation.day8（无参数）通过冻结指纹校验，2,146 条验证预测最大绝对误差 0。该命令依赖原始工作区字节和受限文件，会写入 val.json。未重跑原始预处理、全量训练或测试推理。

## 交付前独立环境检查

在 Windows x64 使用 Python 3.13.3 新建 results/day9/isolated，确认 include-system-site-packages=false。按根目录 requirements.txt 联网安装，pip check 无冲突，八项直接依赖导入成功，PyTorch 2.9.0+cpu。保留[完整依赖快照](../final/requirements-windows.txt)，可在新环境中使用 python -m pip install -r docs/final/requirements-windows.txt。

- smoke_test.py、training_test.py、ablation_test.py 均通过。首次并行执行期间出现 SciPy 子模块导入错误，同一虚拟环境中串行重跑通过，未修改依赖。建议按 README 顺序逐条运行。
- 四线程小样本 E01 一轮验证 AP 0.47615。day8_review.py 复核已有测试预测，110 个字段最大差 0。validation_extension.py 重建的 ensemble.csv 和 bootstrap.csv 与原环境 SHA-256 分别一致。
- 检查使用本机授权的预处理数据和预测，未从原始波形重新生成全部数据，未全量重训、重选阈值或再次推理测试集。

[课程报告](../final/report.md)集中展示三方汇总、去标识化错误案例、导联遮挡结果以及仅用于验证集的补充实验。原始个案与预测文件仍由项目成员保管。

## main 候选交接

以 origin/main 为整合起点，选取 A 的根目录脚本、B 代码与实验记录、C 的 evaluation 脚本。两方 evaluation/metrics.py 的 Git 对象相同。统一使用根目录 README、requirements 和忽略规则。A 的 evaluate.py 与 C 的 evaluation/evaluate.py 按各自路径调用。报告草稿、逐条案例和原始交接材料由各负责人保管。

B 取消跟踪 12 个 best.pt、2 个 ZIP 和 12 个验证预测 NPZ，原件保留本机。请以 day9-main 候选分支向 main 提交评审，避免合入包含旧制品的分支历史。发布前再次 fetch 并确认 main 未前移。旧分支和已有克隆仍可能保留文件，需仓库管理员协调权限及历史清理。其他成员同步取消跟踪的提交前应先备份本地制品。
