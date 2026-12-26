# 运行名对照表

`reports/` 里每个目录是一次评测。这份表回答三个问题：报告里的头条数字来自哪个目录、
那个目录对应哪个 checkpoint 和哪份数据、以及哪些信息当时没记下来。

## 先确认评估版本

| 数据 | 可以核验的内容 | 使用限制 |
|---|---|---|
| `reports/*/metrics.json` | 原始运行的分组和总分 | 不含逐题消息，不能重新判题 |
| 12 月 23 日快照 | `evidence/reports_rejudged/` 保留原有 78 份汇总 | `g_a_eval` 为 51.3%，`g_b_eval` 为 60.0% |
| V2 汇总和训练日志 | 运行 `python scripts/audit_v2.py` 复核分组、题数、更新记录 | 不能恢复未记录批次的奖励或逐题交集 |
| 封板评估器 | `evidence/turn-scoped-v1/` 下 98 份重判结果 | 沿用历史任务日期。新生成任务标记 `task_version=2` |

以 `c6030c3` 为维护前快照。109 份本地运行中，4 份为多次采样，7 份旧 unseen 题面不符。98 份运行共 18,690 条轨迹通过保真检查。对照 12 月 23 日快照，5 份未训练基线共多通过 7 题。两版结果都有独立路径，原始指标未改动。

## 头条数字对应的运行名

主表采用封板重判口径。C 至 F 和 test D 均为三个训练种子的均值 ± 总体标准差（ddof=0）。下文按运行名列出的历史原始记录独立保留。

| 报告里的说法 | 运行名 | 完成率 |
|---|---|---|
| 2B baseline | `g_a_eval` | 52.0% |
| 2B 少示例提示（3 条） | `g_b_eval` | 60.7% |
| 2B + SFT（3 个种子） | `g_c_s{0,1,2}_eval` | 86.7% ± 4.7% |
| 2B + 只用正例继续 SFT（3 个种子） | `g_d_s{0,1,2}_eval` | 97.8% ± 3.1% |
| 2B + DPO 随机负样本（3 个种子） | `g_e_s{0,1,2}_eval` | 91.1% ± 5.7% |
| 2B + DPO 困难负样本（3 个种子） | `g_f_s{0,1,2}_eval` | 94.4% ± 1.6% |
| 最终配置上独立测试集（电商） | `test_d_s{0,1,2}` | 96.9% ± 3.0% |
| 最终配置上独立测试集（酒店） | `test_hotel_d_s{0,1,2}` | 51.8% ± 2.8% |

报告 4.2~4.5 的表用的是更早的存档单次运行（旧评测器），对应关系是下面这张：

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

**注意目录名有陷阱**：`reports/sft` 是 80.0%，不是存档里的 96.7%；`reports/dpo_hard` 是学习率
1e-5 塌缩的那次（23.3%），不是 100%。按目录名核对会得到和报告相反的数字。

## 评测集上的 36 次评测（eval / eval_unseen）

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
| `dpo_hard_unseen` | 电商 | eval_unseen | 94.0% | 0.0% | 早期 DPO 换话术 |
| `dpo_hard_v2` | 电商 | eval | 100.0% | 0.0% | **早期 DPO 困难负样本**（学习率 5e-7） |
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
| `sft_unseen` | 电商 | eval_unseen | 84.0% | 0.0% | 早期 SFT 换话术 |
| `sft_v2` | 电商 | eval | 80.0% | 0.0% | 同上，指标文件与 sft 逐字节相同 |
| `sft_v3` | 电商 | eval | 96.7% | 0.0% | **早期 SFT**（掩码修复之后），2026-12-17 认出是 `checkpoints/sft/epoch3` |

## 独立测试集的 19 次评测（test 划分）

本节列 `reports/` 的原始值。表 20 采用封板重判值，2B 零示例电商 46.8%、酒店 36.8%。每场景 340 题，含 20 对配对题。指标记录了
`adapter` / `sft_adapter` / `few_shot` 三个字段，所以对应关系是确定的。

| 运行名 | 场景 | 完成率 | 违规率 | 端到端 | adapter | sft_adapter |
|---|---|---|---|---|---|---|
| `test_ecommerce_2b_baseline` | 电商 | 36.5% | 4.4% | 36.5% | 无 | 无 |
| `test_ecommerce_2b_sft` | 电商 | 85.3% | 0.0% | 85.3% | `sft/epoch3` | 无 |
| `test_ecommerce_2b_dpo_hard` | 电商 | 96.8% | 0.0% | 96.8% | `dpo_hard/epoch1` | `sft/epoch3` |
| `test_ecommerce_08b_baseline` | 电商 | 31.8% | 0.0% | 31.8% | 无 | 无 |
| `test_ecommerce_08b_sft` | 电商 | 95.3% | 0.0% | 95.3% | `sft_08b/epoch3` | 无 |
| `test_ecommerce_08b_dpo_hard` | 电商 | 95.3% | 0.0% | 95.3% | `dpo_hard_08b/epoch1` | `sft_08b/epoch3` |
| `test_hotel_2b_baseline` | 酒店 | 36.5% | 0.0% | 36.5% | 无 | 无 |
| `test_hotel_2b_sft` | 酒店 | 52.1% | 26.5% | 52.1% | `sft/epoch3` | 无 |
| `test_hotel_2b_dpo_hard` | 酒店 | 53.2% | 26.2% | 53.2% | `dpo_hard/epoch1` | `sft/epoch3` |
| `test_hotel_2b_mix2` | 酒店 | 90.0% | 0.0% | 90.0% | `sft_mix2/epoch3` | 无 |
| `test_hotel_08b_baseline` | 酒店 | 39.1% | 0.0% | 39.1% | 无 | 无 |
| `test_hotel_08b_sft` | 酒店 | 65.0% | 16.5% | 65.0% | `sft_08b/epoch3` | 无 |
| `test_hotel_08b_dpo_hard` | 酒店 | 61.2% | 17.1% | 61.2% | `dpo_hard_08b/epoch1` | `sft_08b/epoch3` |

0.8B 的 SFT adapter 用的也是 `epoch3`，但这一条没能像 2B 那样认出来——0.8B 在电商上三个 epoch
都是 100.0%，分不出来。

**最终配置的 6 次（2026-12-19）**：六组对照选出的 D 组（只用正例继续 SFT）在 test 划分上跑了
D 在 eval 和 eval_unseen 上选出，随后用 3 个种子评测 test。各场景独立统计。


| 运行名 | 场景 | 种子 | 完成率 | 违规率 | adapter | sft_adapter |
|---|---|---|---|---|---|---|
| `test_d_s0` | 电商 | 0 | 92.6% | 0.0% | `chosen_seed0/epoch1` | `sft_seed0/epoch3` |
| `test_d_s1` | 电商 | 1 | 99.4% | 0.0% | `chosen_seed1/epoch1` | `sft_seed1/epoch3` |
| `test_d_s2` | 电商 | 2 | 98.5% | 0.0% | `chosen_seed2/epoch1` | `sft_seed2/epoch3` |
| `test_hotel_d_s0` | 酒店 | 0 | 47.9% | 22.1% | `chosen_seed0/epoch1` | `sft_seed0/epoch3` |
| `test_hotel_d_s1` | 酒店 | 1 | 52.6% | 34.1% | `chosen_seed1/epoch1` | `sft_seed1/epoch3` |
| `test_hotel_d_s2` | 酒店 | 2 | 54.7% | 35.9% | `chosen_seed2/epoch1` | `sft_seed2/epoch3` |

## 六组对照的 30 次评测（2026-12-18，原始指标）

C~F 每组 3 个种子，D、E、F 共用同一种子的 C 权重（`checkpoints/sft_seed<N>/epoch3`）；A、B 不训练。
训练数据是重新生成的 `data_stage3/`，不是仓库里存档的那份。原始 D 与 DPO 各 2,680 条记录，正例动作监督次数分别为 5,444 和 2,680。新增的末动作对照未重训，见报告 4.7。

按脚本默认值，C、D 学习率为 1e-4，E、F 为 5e-7，相差 200 倍。日志未保存所有启动参数，不能将默认值当作每次实测值。

| 运行名 | 组 | 种子 | 划分 | 完成率 | adapter | sft_adapter |
|---|---|---|---|---|---|---|
| `g_a_eval` | A 零示例 | — | eval | 46.7% | 无 | 无 |
| `g_a_hotel` | A 零示例 | — | hotel | 38.0% | 无 | 无 |
| `g_a_unseen` | A 零示例 | — | eval_unseen | 51.3% | 无 | 无 |
| `g_b_eval` | B 少示例 | — | eval | 55.3% | 无 | 无 |
| `g_b_hotel` | B 少示例 | — | hotel | 55.3% | 无 | 无 |
| `g_b_unseen` | B 少示例 | — | eval_unseen | 56.7% | 无 | 无 |
| `g_c_s0_eval` | C 标准 SFT | 0 | eval | 90.0% | `checkpoints/sft_seed0/epoch3` | 无 |
| `g_c_s0_unseen` | C 标准 SFT | 0 | eval_unseen | 90.7% | `checkpoints/sft_seed0/epoch3` | 无 |
| `g_c_s1_eval` | C 标准 SFT | 1 | eval | 90.0% | `checkpoints/sft_seed1/epoch3` | 无 |
| `g_c_s1_unseen` | C 标准 SFT | 1 | eval_unseen | 89.3% | `checkpoints/sft_seed1/epoch3` | 无 |
| `g_c_s2_eval` | C 标准 SFT | 2 | eval | 80.0% | `checkpoints/sft_seed2/epoch3` | 无 |
| `g_c_s2_unseen` | C 标准 SFT | 2 | eval_unseen | 77.3% | `checkpoints/sft_seed2/epoch3` | 无 |
| `g_d_s0_eval` | D 只用正例继续 SFT | 0 | eval | 93.3% | `checkpoints/chosen_seed0/epoch1` | `checkpoints/sft_seed0/epoch3` |
| `g_d_s0_unseen` | D 只用正例继续 SFT | 0 | eval_unseen | 92.7% | `checkpoints/chosen_seed0/epoch1` | `checkpoints/sft_seed0/epoch3` |
| `g_d_s1_eval` | D 只用正例继续 SFT | 1 | eval | 100.0% | `checkpoints/chosen_seed1/epoch1` | `checkpoints/sft_seed1/epoch3` |
| `g_d_s1_unseen` | D 只用正例继续 SFT | 1 | eval_unseen | 98.0% | `checkpoints/chosen_seed1/epoch1` | `checkpoints/sft_seed1/epoch3` |
| `g_d_s2_eval` | D 只用正例继续 SFT | 2 | eval | 100.0% | `checkpoints/chosen_seed2/epoch1` | `checkpoints/sft_seed2/epoch3` |
| `g_d_s2_unseen` | D 只用正例继续 SFT | 2 | eval_unseen | 98.0% | `checkpoints/chosen_seed2/epoch1` | `checkpoints/sft_seed2/epoch3` |
| `g_e_s0_eval` | E 随机负样本 DPO | 0 | eval | 96.7% | `checkpoints/dpo_random_seed0/epoch1` | `checkpoints/sft_seed0/epoch3` |
| `g_e_s0_unseen` | E 随机负样本 DPO | 0 | eval_unseen | 94.7% | `checkpoints/dpo_random_seed0/epoch1` | `checkpoints/sft_seed0/epoch3` |
| `g_e_s1_eval` | E 随机负样本 DPO | 1 | eval | 93.3% | `checkpoints/dpo_random_seed1/epoch1` | `checkpoints/sft_seed1/epoch3` |
| `g_e_s1_unseen` | E 随机负样本 DPO | 1 | eval_unseen | 93.3% | `checkpoints/dpo_random_seed1/epoch1` | `checkpoints/sft_seed1/epoch3` |
| `g_e_s2_eval` | E 随机负样本 DPO | 2 | eval | 83.3% | `checkpoints/dpo_random_seed2/epoch1` | `checkpoints/sft_seed2/epoch3` |
| `g_e_s2_unseen` | E 随机负样本 DPO | 2 | eval_unseen | 77.3% | `checkpoints/dpo_random_seed2/epoch1` | `checkpoints/sft_seed2/epoch3` |
| `g_f_s0_eval` | F 困难负样本 DPO | 0 | eval | 96.7% | `checkpoints/dpo_hard_seed0/epoch1` | `checkpoints/sft_seed0/epoch3` |
| `g_f_s0_unseen` | F 困难负样本 DPO | 0 | eval_unseen | 94.0% | `checkpoints/dpo_hard_seed0/epoch1` | `checkpoints/sft_seed0/epoch3` |
| `g_f_s1_eval` | F 困难负样本 DPO | 1 | eval | 93.3% | `checkpoints/dpo_hard_seed1/epoch1` | `checkpoints/sft_seed1/epoch3` |
| `g_f_s1_unseen` | F 困难负样本 DPO | 1 | eval_unseen | 89.3% | `checkpoints/dpo_hard_seed1/epoch1` | `checkpoints/sft_seed1/epoch3` |
| `g_f_s2_eval` | F 困难负样本 DPO | 2 | eval | 93.3% | `checkpoints/dpo_hard_seed2/epoch1` | `checkpoints/sft_seed2/epoch3` |
| `g_f_s2_unseen` | F 困难负样本 DPO | 2 | eval_unseen | 82.0% | `checkpoints/dpo_hard_seed2/epoch1` | `checkpoints/sft_seed2/epoch3` |

## V2 扩展的运行（2026-12-25）

V2 只研究酒店场景的负迁移怎么修，报告见 4.8。指标都在 `reports/v2_*/metrics.json`。
起点都是最终配置：`--sft-adapter checkpoints/sft_seed0/epoch3 checkpoints/chosen_seed0/epoch1`。

| 运行名 | 是什么 | checkpoint | 结果 |
|---|---|---|---|
| `v2_feasibility` | 零示范可行性：酒店 train 60 题 × 4 条，温度 0.8 | 最终配置 | 平均奖励 50.0%，3 题有差异 |
| `v2_g2_hotel` / `v2_g2_ecom` | 15 道酒店示范后的两个场景评测 | `checkpoints/v2_g2_s0/epoch3` | 酒店 90.7% / 违规 6.0%，电商 100.0% |
| `v2_g2_feasibility` | 同上，酒店 train 序号 1~3 共 45 题 × 4 条，温度 0.8 | 同上 | 5 题有差异 |
| `v2_g2_feasibility_t12` | 同上，温度 1.2 | 同上 | 11 题有差异 |
| `v2_g3_hotel` / `v2_g3_ecom` | 30 道酒店示范后的两个场景评测 | `checkpoints/v2_g3_s0/epoch3` | 酒店 95.3% / 违规 0.0%，电商 100.0% |
| `v2_g3_feasibility` | 同上，序号 2~3 共 30 题 × 4 条，温度 0.8 | 同上 | 3 题有差异 |
| `reports/v2_grpo_sanity.jsonl` | GRPO 自检，5 批、每批 4 组 | 最终配置 + `v2_g2_s0/epoch3` + 新 LoRA（未保存） | 记录 4 步共 44 条轨迹，更新前重算比值约为 1 |
| `v2_g1_hotel` / `v2_g1_ecom` | 基线复测（贪心解码，两个场景） | 最终配置 | 4.8 的对照行 |
| `v2_g5_hotel` / `v2_g5_ecom` | 正式对照（学习率 1e-5）：在线 GRPO | `checkpoints/v2_g5_s0` | 酒店 90.7% / 违规 6.0%，电商 100.0%；工具调用序列和起点逐题相同 |
| `v2_g6_hotel` / `v2_g6_ecom` | 正式对照（1e-5）：筛选成功轨迹 SFT | `checkpoints/v2_g6_s0` | 酒店 91.3% / 违规 6.0%，电商 100.0% |
| `v2_g5lr4_s0_hotel` / `v2_g5lr4_s0_ecom` | 正式对照（1e-4）：在线 GRPO，种子 0 | `checkpoints/v2_g5lr4_s0` | 酒店 91.3% / 违规 8.7%，电商 97.3% / 违规 1.3% |
| `v2_g6lr4_s0_hotel` / `v2_g6lr4_s0_ecom` | 正式对照（1e-4）：筛选成功轨迹 SFT，种子 0 | `checkpoints/v2_g6lr4_s0` | 酒店 93.3% / 违规 5.3%，电商 98.7% / 违规 0.0% |
| `v2_g5lr4_s1_hotel` / `v2_g5lr4_s1_ecom` | 同上，种子 1（起点相同，改变在线阶段的题目实例和采样种子） | `checkpoints/v2_g5lr4_s1` | 酒店 78.7% / 违规 3.3%，电商 100.0% |
| `v2_g6lr4_s1_hotel` / `v2_g6lr4_s1_ecom` | 同上，种子 1 | `checkpoints/v2_g6lr4_s1` | 酒店 96.7% / 违规 2.0%，电商 99.3% |
| `reports/v2_g5_train.jsonl`、`v2_g6_train.jsonl` | 1e-5 两臂每次更新的自检记录 | — | 跑在补 `reward_mean` 之前，没有这个字段 |
| `reports/v2_g5lr4_train_s{0,1}.jsonl`、`v2_g6lr4_train_s{0,1}.jsonl` | 1e-4 两臂两个种子每次更新的自检记录 | — | 有 `reward_mean`；云端那份脚本没有 `mixed_groups` 字段 |

| `v2_test2_g3_hotel` / `v2_test2_g3_ecom` | 第二套独立测试集（test2，340 题）上的 30 道示范模型 | `checkpoints/v2_g3_s0/epoch3` | 酒店 95.6% / 违规 0.0%，电商 99.7% / 违规 0.0%，配对题两个场景都是 20 对全对 |

自检默认学习率 1e-6，实际值未落盘。正式学习率按实验记录分档。G5 采用简化在线更新，无概率比裁剪或 KL，轨迹内取 token 均值，批内累加轨迹梯度。酒店逐题差值、区间及退款判定见 `python scripts/audit_pairs.py`。

云端的四份日志（`v2_compare.log`、`v2_lr4_s0.log`、`v2_lr4_s1.log`、`v2_test2b.log`）没有入库。公开日志可以核对以下统计。

| 在线方法（1e-4） | 优化步数 | 未记录批号 | 使用组数 | 使用轨迹 | 酒店精确金额子集通过 |
|---|---|---|---|---|---|
| G5 种子 0 | 5 | 5 | 27 | 108 | 19/27 |
| G5 种子 1 | 4 | 5、6 | 19 | 76 | 0/27 |
| G6 种子 0 | 6 | 无 | 106 | 106 | 22/27 |
| G6 种子 1 | 6 | 无 | 113 | 113 | 25/27 |

G2 在该子集通过 25/27。每臂每种子计划采样 6 × 20 × 4 条，G5 有效组数由 `used_trajectories` 除以 4 得出。G6 每组取一条成功轨迹，有效组数等于使用轨迹数。新脚本会给空批记录 `did_step=false`，旧脚本没有写这些行。

训练数据 `data/v2_mix1`（450 电商 + 15 酒店）和 `data/v2_mix2`（450 + 30）不在仓库里，
用 `python -m datagen.build --per-combo 30 --hotel-per-combo 1 --ecommerce-sft work/data/sft_train.jsonl --out work/mix15`
可以按相同比例生成新数据。先生成电商示范，完整命令见报告附录 A。
`checkpoints/v2_*` 同样只在云端。

## 训练数据

仓库里有三份训练数据，其中**一份是旧版**，不是训练现有 checkpoint 用的：

| 文件 | 行数 | sha256 | 谁用它训过 |
|---|---|---|---|
| `data/sft_train.jsonl` | 450 | `df5e1abddecc0314db2a69aa9bf9773fa687d913588a0af1e24378ac9feb8121` | 只有 `sft`、`sft_epoch1` |
| `data/dpo_hard_train.jsonl` | 2680 | `548e51d09cb67c847654396b2aa86a6f9199ed47904190ef663e0a2810dcf160` | 全部 DPO 困难负样本运行 |
| `data/dpo_random_train.jsonl` | 2680 | `36bc6bc6cc17050144255bdd69a9f5f211b730439a310a9a670bd2a5979d2a93` | 全部 DPO 随机负样本运行 |

**`sft_train.jsonl` 是旧版。** 标准答案的政策回答改过（见报告 5.4），按当时的生成代码重建的文件里 450 条有 90 条最后一句回复不同。其余 checkpoint（`sft_v2`、`sft_v3`、`sft_holdout`、`sft_unseen`、全部 DPO、全部混合数据、全部 0.8B）用的是重新生成的那份——这是靠模型在评测里输出的政策文本反查出来的（政策回答是逐字学过去的，36 份轨迹里只有 `sft` 和 `sft_epoch1` 输出旧版文本）。维护版生成器另修正了日期，当前重建数据不能视为历史文件的逐字节副本。

另外两份重新生成后：`dpo_hard_train.jsonl` 和存档逐条相同；`dpo_random_train.jsonl` 2680 条全部不同——2026-12-14 把随机负例的订单号改到了 ORD-90000 以上的区间，所以随机负样本那三组（`dpo_random`、`dpo_random_v2`、`dpo_random_unseen`）用当前代码复现不出来。

## 已知缺口

1. **前 36 份指标文件都没有 `adapter` / `sft_adapter` 字段。** 记录这两个字段的功能（`scripts/run_baseline.py`）
   是在指标入库之后才加的，旧产物没有重跑。`sft_v3` 用的是哪个 epoch，2026-12-17 在云端把三个 epoch
   各跑了一遍常规评测才认出来：**epoch3**（96.7%、信息缺失类 83.3%，和存档逐项对得上）；DPO 困难
   负样本和混入 30 道酒店题那两组也都是从 epoch3 出发。test 划分的 13 份指标是新脚本写的，带了
   `adapter` 字段。
2. **塌缩那次训练（`dpo_hard`）的日志没有存档。** `logs/dpo_hard.log` 是修复之后（学习率 5e-7、
   带 `--save-every`）的重跑，loss 最低 0.31、末值 0.58，不是报告里说的 0.0003。塌缩本身有产物
   证据（23.3%、112 个格式错误的工具调用），但那个 loss 数字在仓库里无法复核。
3. **重跑波动的成对产物没有存档。** 报告 5.6 说 0.8B 混合数据某一档两次运行相差 8.7 个点，
   那是两次运行的日志对比，`reports/` 里只留了后一次。
4. **权重未入库。** 本仓库提供代码、分组指标与精简配对记录。未核验云端 adapter 当前的可用性。

5. **`eval_unseen` 的旧结果是修种子之前跑的。** 2026-12-14 修了生成器（让 `eval_unseen` 复用 `eval`
   的实体，只换话术），`reports/*_unseen` 这 7 份产物对应的是修复前的题目，需要重跑。
6. **四个 baseline 的旧数字已经过时。** 2026-12-14 收紧了「先问后调」，2026-12-23 又把边界改成
   「第一次动手」并给难度 3 的不可退变体加了等价路径（见报告 3.3）。用 `scripts/rejudge.py` 离线
   重判后，`evidence/turn-scoped-v1/` 里这四份是 `baseline` 52.0%、`08b_baseline` 35.3%、
   `hotel_2b_baseline` 38.0%、`hotel_08b_baseline` 39.3%；`reports/` 里仍是旧口径的原始指标。
   训练过的模型 0 道翻转。
7. **早期混合数据实验的尾批梯度处理有误。** `train/sft.py` 每 8 个小批量更新一次，凑不满
   8 条的尾巴既不更新也不清零，会带进下一轮（2026-12-15 已修，每轮末尾更新并清零）。混合数据三档
   每轮分别剩 2 / 0 / 6 条（450 / 480 / 510 条），尾批处理不一致，所以 `hotel_2b_mix4` 比
   `hotel_2b_mix2` 差的那 15 道题里有多少是数据量、有多少是这个细节，现有证据分不开；重训才能消除。
8. **追问判定的两个漏洞已修，但旧产物是带着漏洞跑的。** 触发词里的裸「订单」和「请求式句子不算
   提问」两处 2026-12-15 已修；按新判定重判 29 份 eval 划分的存档，0 道题翻转。`08b_baseline` 有
   7 道题是旧模拟器误伤（模型真的问了，旧模拟器不认），重跑时可能变成成功。
9. **独立测试集上每个配置只跑了一次。** 340 题、单种子；实体、话术、配对题是新的，但生成器和
   任务结构与评测集相同。
