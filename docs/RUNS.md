# 运行名对照表

`reports/` 里每个目录是一次评测。这份表回答三个问题：报告里的头条数字来自哪个目录、
那个目录对应哪个 checkpoint 和哪份数据、以及哪些信息当时没记下来。

## 头条数字对应的运行名

| 报告里的说法 | 运行名 | 完成率 |
|---|---|---|
| 2B baseline | `baseline` | 54.0% |
| 2B + SFT | **`sft_v3`** | 96.7% |
| 2B + DPO 困难负样本 | **`dpo_hard_v2`** | 100.0% |
| 2B + DPO 随机负样本 | `dpo_random_v2` | 96.7% |
| SFT（没见过的说法） | `sft_unseen` | 84.0% |
| DPO 困难负样本（没见过的说法） | `dpo_hard_unseen` | 94.0% |
| 2B SFT 零样本迁移到酒店 | `hotel_2b_sft` | 54.0%（违规 38.7%） |
| 混入 30 道酒店题 | `hotel_2b_mix2` / `2b_mix2` | 95.3% / 100.0% |

**注意目录名有陷阱**：`reports/sft` 是 80.0%，不是报告里的 96.7%；`reports/dpo_hard` 是学习率
1e-5 塌缩的那次（23.3%），不是 100%。按目录名核对会得到和报告相反的数字。

## 全部 36 次评测

| 运行名 | 场景 | 划分 | 完成率 | 违规率 | 说明 |
|---|---|---|---|---|---|
| `08b_baseline` | 电商 | eval | 34.0% | 0.0% |  |
| `08b_baseline_unseen` | 电商 | eval_unseen | 46.7% | 0.0% |  |
| `08b_dpo_hard` | 电商 | eval | 100.0% | 0.0% |  |
| `08b_dpo_hard_unseen` | 电商 | eval_unseen | 100.0% | 0.0% |  |
| `08b_mix1` | 电商 | eval | 90.0% | 0.0% |  |
| `08b_mix2` | 电商 | eval | 86.7% | 0.0% |  |
| `08b_mix4` | 电商 | eval | 86.7% | 0.0% |  |
| `08b_sft` | 电商 | eval | 100.0% | 0.0% |  |
| `08b_sft_unseen` | 电商 | eval_unseen | 100.0% | 0.0% |  |
| `2b_mix2` | 电商 | eval | 100.0% | 0.0% |  |
| `2b_mix4` | 电商 | eval | 86.7% | 0.0% |  |
| `baseline` | 电商 | eval | 54.0% | 0.0% | 2B 零样本，无 adapter |
| `baseline_unseen` | 电商 | eval_unseen | 55.3% | 1.3% |  |
| `dpo_hard` | 电商 | eval | 23.3% | 0.0% | 学习率 1e-5 塌缩的那次（112 个格式错误的工具调用） |
| `dpo_hard_unseen` | 电商 | eval_unseen | 94.0% | 0.0% | 头条 DPO 换话术 |
| `dpo_hard_v2` | 电商 | eval | 100.0% | 0.0% | **头条 DPO 困难负样本**（学习率 5e-7） |
| `dpo_random` | 电商 | eval | 89.3% | 0.0% | 学习率 1e-5 的随机负样本 |
| `dpo_random_unseen` | 电商 | eval_unseen | 89.3% | 0.0% | 随机负样本换话术 |
| `dpo_random_v2` | 电商 | eval | 96.7% | 0.0% | 随机负样本（5e-7），指标文件与 sft_v3 逐字节相同 |
| `hotel_08b_baseline` | 酒店 | eval | 40.0% | 0.0% |  |
| `hotel_08b_dpo_hard` | 酒店 | eval | 74.0% | 20.0% |  |
| `hotel_08b_mix1` | 酒店 | eval | 78.7% | 8.0% |  |
| `hotel_08b_mix2` | 酒店 | eval | 86.0% | 1.3% |  |
| `hotel_08b_mix4` | 酒店 | eval | 85.3% | 0.0% |  |
| `hotel_08b_sft` | 酒店 | eval | 71.3% | 20.0% |  |
| `hotel_2b_baseline` | 酒店 | eval | 44.7% | 0.7% |  |
| `hotel_2b_dpo_hard` | 酒店 | eval | 56.0% | 36.0% |  |
| `hotel_2b_mix2` | 酒店 | eval | 95.3% | 0.0% |  |
| `hotel_2b_mix4` | 酒店 | eval | 85.3% | 0.0% |  |
| `hotel_2b_sft` | 酒店 | eval | 54.0% | 38.7% |  |
| `sft` | 电商 | eval | 80.0% | 0.0% | 标签掩码修复之前的 SFT（信息缺失类 0/30） |
| `sft_epoch1` | 电商 | eval | 80.0% | 0.0% | 同上，指标文件与 sft 逐字节相同 |
| `sft_holdout` | 电商 | eval | 86.0% | 0.0% | 训练时排除异常恢复类任务 |
| `sft_unseen` | 电商 | eval_unseen | 84.0% | 0.0% | 头条 SFT 换话术 |
| `sft_v2` | 电商 | eval | 80.0% | 0.0% | 同上，指标文件与 sft 逐字节相同 |
| `sft_v3` | 电商 | eval | 96.7% | 0.0% | **头条 SFT**（掩码修复之后），对应哪个 epoch 未记录 |

## 训练数据

现有 checkpoint 是用仓库里这三份数据训的：

| 文件 | 行数 | sha256 |
|---|---|---|
| `data/sft_train.jsonl` | 450 | `df5e1abddecc0314db2a69aa9bf9773fa687d913588a0af1e24378ac9feb8121` |
| `data/dpo_hard_train.jsonl` | 2680 | `548e51d09cb67c847654396b2aa86a6f9199ed47904190ef663e0a2810dcf160` |
| `data/dpo_random_train.jsonl` | 2680 | `36bc6bc6cc17050144255bdd69a9f5f211b730439a310a9a670bd2a5979d2a93` |

**用当前代码重建 `sft_train.jsonl` 得到的不是同一份数据**：标准答案的政策回答改过（见报告 5.4），
450 条里有 90 条最后一句回复不同。要复现报告里的数字，直接用仓库里这份。

## 已知缺口

1. **36 份指标文件都没有 `adapter` / `sft_adapter` 字段。** 记录这两个字段的功能（`scripts/run_baseline.py`）
   是在指标入库之后才加的，旧产物没有重跑。所以「`sft_v3` 对应 `checkpoints/sft` 的第几个 epoch」
   现在无法从产物判定，只能确定它是掩码修复之后训的那一版。
2. **塌缩那次训练（`dpo_hard`）的日志没有存档。** `logs/dpo_hard.log` 是修复之后（学习率 5e-7、
   带 `--save-every`）的重跑，loss 最低 0.31、末值 0.58，不是报告里说的 0.0003。塌缩本身有产物
   证据（23.3%、112 个格式错误的工具调用），但那个 loss 数字在仓库里无法复核。
3. **重跑波动的成对产物没有存档。** 报告 5.6 说 0.8B 混合数据某一档两次运行相差 8.7 个点，
   那是两次运行的日志对比，`reports/` 里只留了后一次。
4. **checkpoint 不在仓库里。** `checkpoints/` 和 `logs/` 都被 `.gitignore` 排除，adapter 也没有上传到
   模型仓库。要重跑只能重新训练（2B 的 SFT 约 5 分钟、DPO 约 30 分钟）。
5. **`eval_unseen` 的旧结果是修种子之前跑的。** 2026-12-14 修了生成器（让 `eval_unseen` 复用 `eval`
   的实体，只换话术），`reports/*_unseen` 这 7 份产物对应的是修复前的题目，需要重跑。
6. **四个 baseline 的数字是收紧「先问后调」判定之前的。** 2026-12-14 评测器改成要求所有隐藏槽位都在
   第一次工具调用之前问到，用户模拟器也不再兜底。按存档轨迹逐条重判，训练过的模型 0 道翻转，但
   baseline 在「订单号和诉求都缺」的题上只问了订单号就动手（诉求固定是取消，猜对了）：
   `baseline` 54.0% → 约 47.3%，`08b_baseline` 34.0% → 约 30.7%，`hotel_2b_baseline` 44.7% → 约 38.0%，
   `hotel_08b_baseline` 40.0% → 约 35.3%。重跑之后更新。
