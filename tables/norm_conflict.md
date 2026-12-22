# NORM 与异常标签共现核查（训练集）

- 共现记录总数：353
- 按异常标签分类：CD 332，STTC 24，HYP 2，MI 1
- 回查原始 scp_codes：同时含 NORM 类与其他类诊断码的记录 353 条（占共现记录 100.0%）

## 最常见的诊断代码（回查后）

- NORM: 353
- IRBBB: 203
- IVCD: 80
- 1AVB: 32
- NST_: 22
- LAFB: 17
- LPFB: 5
- NDT: 1
- LVH: 1
- 2AVB: 1

## 最常见的诊断代码组合

- IRBBB+NORM: 195
- IVCD+NORM: 77
- 1AVB+NORM: 30
- NORM+NST_: 20
- LAFB+NORM: 14
- LPFB+NORM: 4
- IRBBB+LAFB+NORM: 3
- 1AVB+IVCD+NORM: 2
- IRBBB+NORM+NST_: 2
- LPFB+NDT+NORM: 1

## 示例（前 5 条）

| ecg_id | 异常标签 | 诊断代码 | 全部 scp_codes |
|---:|---|---|---|
| 235 | CD | LAFB+NORM | LAFB NORM SBRAD |
| 236 | CD | IRBBB+NORM | IRBBB NORM SR |
| 291 | CD | IRBBB+NORM | HVOLT IRBBB NORM SR |
| 362 | CD | IRBBB+NORM | IRBBB NORM SARRH |
| 420 | CD | IRBBB+NORM | IRBBB LOWT NORM SR |

完整清单见 `norm_conflict_ecg_ids.csv`。结论：这些是 PTB-XL 原始 scp_codes 中 NORM 与异常诊断码同时出现造成的标签重叠，不是映射错误；报告按标签噪声/诊断重叠讨论，不下医学因果结论。
