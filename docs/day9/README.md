# 第九天 B 验收与合并说明

## 数据与指标

远端 main 为 c135425，A 的 mrj 为 1835d69（第七天），B 的 zlh 起点为 3551bca，C 的 wlf 为 28954db。A 第八天依据为本地 test_unfreeze_confirm_A.md 和 test_ids_A.csv。测试数据及预测的 SHA-256 与[第八天记录](../day8/README.md)一致。

本地 C 第八天 Word 与 wlf 原件字节一致。表 2 两套口径共 14 行的五项指标与[复算结果](test_review_summary.csv)逐行匹配到四位小数，CSV 与 C 远端数据一致。使用 C 的 day8_review.py 对照 B 的 test.json，编号及行序通过，含混淆矩阵的 110 个数值字段最大绝对差为 0，见[核对明细](test_review.json)。错误案例和 E12 导联遮挡属于扩展分析，本次未重跑。

## 运行检查

- Windows、Python 3.13.3、torch 2.9.0+cpu，四线程。按三方 Python 导入整理八项依赖，删除未使用的 seaborn 和 UpSetPlot。采用 B 实测版本，A 原环境为 Python 3.12。八项导入及 pip install --no-index --dry-run -r requirements.txt 通过。
- 本机 .venv 继承系统包，pip check 报告 JupyterLab 缺 ipykernel、scipy-stubs 缺 optype、pyOpenSSL 与 cryptography 版本冲突。这些包未由项目直接使用。未做全新环境联网安装。
- smoke_test.py、training_test.py、ablation_test.py 通过。A 的 128/64 条真实小样本训练一轮，验证 Macro-AP 0.47615。运行 python -m evaluation.day8（无参数）通过冻结指纹校验，2,146 条验证预测最大绝对误差 0。该命令依赖原始工作区字节和受限文件，会写入 val.json。未重跑原始预处理、全量训练或测试推理。

## main 候选交接

以 origin/main 为父提交，选取 A 的根目录脚本、B 代码与实验记录、C 的 evaluation 脚本。两方 evaluation/metrics.py 的 Git 对象相同。统一使用根目录 README、requirements 和忽略规则。A 的 evaluate.py 与 C 的 evaluation/evaluate.py 按各自路径调用。报告草稿、逐条案例和原始交接材料由各负责人保管。

B 取消跟踪 12 个 best.pt、2 个 ZIP 和 12 个验证预测 NPZ，原件保留本机。请以 day9-main 候选分支向 main 提交评审，避免合入包含旧制品的分支历史。发布前再次 fetch 并确认 main 未前移。旧分支和已有克隆仍可能保留文件，需仓库管理员协调权限及历史清理。其他成员同步取消跟踪的提交前应先备份本地制品。
