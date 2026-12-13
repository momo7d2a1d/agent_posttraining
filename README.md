# 面向多步任务的 Agent 后训练与行为优化

在一个自建的客服沙盒环境里，用 SFT 和 DPO 训练 Qwen3.5-2B / 0.8B，回答四个问题：
SFT 能不能提升多步任务完成能力、困难负样本能不能减少错误调用、DPO 能不能改善决策质量、
这些提升能不能迁移到没见过的任务。

完整的方法、实验和分析见 [docs/REPORT.md](docs/REPORT.md)，这里只放结论和复现步骤。

## 研究问题

| # | 问题 | 怎么测 |
|---|---|---|
| 1 | SFT 能否提升多步任务完成能力？ | 电商售后场景 150 道题（5 类任务 × 3 档难度） |
| 2 | 困难负样本能否减少错误调用和过度调用？ | DPO 用「看起来合理但错」的负样本，对照组用随机负样本 |
| 3 | DPO 能否进一步改善决策质量？ | 换一批训练时没见过的用户说法再测一遍 |
| 4 | 这些提升能否迁移到没见过的任务？ | 留出一类任务不训练；零样本评测第二个场景（酒店预订），工具名、参数字段、业务规则全都不同 |

## 主要结果

任务完成率，括号里是策略违规率（越高越糟）：

| 模型 | 电商（见过的说法） | 电商（没见过的说法） | 酒店（零样本迁移） |
|---|---|---|---|
| 2B baseline | 54.0% | 55.3% | 44.7%（0.7%） |
| 2B + SFT | 96.7% | 84.0% | 54.0%（**38.7%**） |
| 2B + DPO 困难负样本 | **100.0%** | **94.0%** | 56.0%（36.0%） |
| 2B + DPO 随机负样本 | 96.7% | 89.3% | — |
| 0.8B baseline | 34.0% | 46.7% | 40.0%（0.0%） |
| 0.8B + SFT | 100.0% | 100.0% | 71.3%（20.0%） |
| 0.8B + DPO 困难负样本 | 100.0% | 100.0% | 74.0%（20.0%） |

![电商场景主结果](docs/figures/main_results.png)

![零样本迁移到酒店场景](docs/figures/hotel_transfer.png)

## 四条结论

1. **SFT 效果显著。** 2B 从 54.0% 提到 96.7%，0.8B 从 34.0% 提到 100.0%。0.8B 在这个场景里
   已经饱和，说明任务难度对 0.8B 不够——这也是后来引入「没见过的说法」和第二个场景的原因。
2. **困难负样本比随机负样本更有效。** 2B 上 SFT 剩下的 5 个失败被困难负样本全部修掉（96.7% → 100%，
   都在信息缺失类任务上），随机负样本只到 96.7%。困难负样本也更吃超参：学习率 1e-5 时它直接塌缩
   （23.3%，模型输出 112 个格式错误的工具调用），随机负样本只是变差（89.3%）。
3. **DPO 改善的是决策质量，不是分数。** 换成没见过的说法，SFT 掉 12.7 个点，DPO 困难负样本只掉
   6.0 个点。掉分几乎全部来自同一个行为——「该问不问」：信息缺失类任务从 83.3% 掉到 23.3%，
   模型把「缺订单号的请求」当成政策问题，直接背一段政策模板，既不追问也不调工具。
   它是模型最难稳住的行为，后面换场景、混数据，最先坏掉的也是它。
4. **通用行为能迁移，业务规则不能。** 只在电商上训练的模型到酒店场景，工具名和参数名迁移得很干净——
   每次评测的两百多次调用里没有一次 `UNKNOWN_TOOL` 或 `INVALID_ARGUMENT`。但它按电商的习惯办事：
   2B 的策略违规率从 0.7% 涨到 38.7%，最典型的是「没先查能否取消就直接取消」和「给还没入住的预订退款」。
   混入 30 道酒店题（占训练数据 6%）能把违规率清零、酒店完成率提到 95.3%；加到 60 道反而两个场景
   一起变差。

![混入酒店题的剂量反应](docs/figures/mixing_dose.png)

## 环境

两个场景共用同一套接口（`tool_schemas` / `execute` / `reset`），所以执行循环、调用指标和批量运行器
一行代码都没改就能跑第二个场景。

| | 电商售后 | 酒店预订 |
|---|---|---|
| 工具 | `get_order` `get_shipping` `check_return` `cancel_order` `apply_refund` | `get_booking` `get_room_status` `check_cancel` `cancel_booking` `apply_refund` |
| 政策 | 7 条（未发货直接取消、退款前先查资格、金额等于实付……） | 7 条（取消和退款前都要先查能否免费取消、未入住不能退款……） |
| 任务 | 5 类 × 3 档难度 = 15 种组合，每个划分各 150 道 | 结构完全相同，实体和日期与电商错开 |

评估指标：任务完成率、工具选择准确率、参数准确率、无关调用率、重复调用率、策略违规率、
异常恢复成功率。「成功」要求五个条件同时满足：正常结束、终态正确、必需调用都成功执行过、
没有禁止调用、需要先问的任务确实先问了。

## 复现

本地开发只需要 `pip install -r requirements.txt`（pydantic、pytest），训练和推理需要
`pip install -r requirements-model.txt`（torch、transformers、peft）。训练要在 GPU 上跑。

```bash
MODEL=/path/to/Qwen3.5-2B          # 模型从 ModelScope 下载：Qwen/Qwen3.5-2B

# 1. 构建训练数据：SFT 450 条 + 两份 DPO 偏好对
python -m datagen.build --per-combo 30 --out data

# 2. SFT
python train/sft.py --model-path $MODEL --output checkpoints/sft

# 3. DPO（困难负样本）；随机负样本把 --data 换成 data/dpo_random_train.jsonl
python train/dpo.py --model-path $MODEL --sft-adapter checkpoints/sft/epoch3 \
  --data data/dpo_hard_train.jsonl --output checkpoints/dpo_hard \
  --learning-rate 5e-7 --save-every 50

# 4. 评测：三种口径
python scripts/run_baseline.py --model-path $MODEL --adapter checkpoints/sft/epoch3 \
  --device cuda --dtype bfloat16 --out reports/sft
python scripts/run_baseline.py --model-path $MODEL --adapter checkpoints/sft/epoch3 \
  --device cuda --dtype bfloat16 --split eval_unseen --out reports/sft_unseen
python scripts/run_baseline.py --model-path $MODEL --adapter checkpoints/sft/epoch3 \
  --device cuda --dtype bfloat16 --scenario hotel --out reports/hotel_sft

# 5. 混合数据实验：电商部分复用现成文件，只加酒店题
python -m datagen.build --per-combo 30 --hotel-per-combo 2 \
  --ecommerce-sft data/sft_train.jsonl --out data/mix30
python train/sft.py --model-path $MODEL --data data/mix30/sft_mixed_train.jsonl \
  --output checkpoints/sft_mix30

# 6. 重新生成报告里的三张图
python scripts/make_figures.py
```

`reports/` 里是每次评测的指标（进版本库）和完整轨迹（每份几 MB，不进版本库）。

## 目录结构

| 目录 | 内容 |
|---|---|
| `sandbox/` | 电商售后环境：状态、5 个工具、故障注入、多轮执行循环 |
| `tasks/` | 题目定义、生成器、用户模拟器、系统提示词、标准答案 |
| `hotel/` | 酒店预订场景，接口和电商刻意一致 |
| `eval/` | 评估器、与场景无关的调用指标、批量运行器 |
| `datagen/` | 训练数据构建：SFT 轨迹 + 8 类困难负样本 / 随机负样本 |
| `train/` | LoRA SFT、DPO、数据加载与标签掩码 |
| `model/` | Qwen3.5 适配器和工具调用解析 |
| `scripts/` | 评测入口、画图脚本 |
| `tests/` | 237 个测试 |
| `reports/` | 每次评测的指标和轨迹 |
| `docs/` | 实验报告和图表 |

## 测试

```bash
python -m pytest        # 237 个测试，约 12 秒
```

训练相关的两个测试文件（`test_train_dataset.py`、`test_train_dpo.py`）依赖 torch 和 peft，
没装时会被自动跳过，其余 220 个测试只需要 pydantic 和 pytest。

本机如果 torch 和 numpy 抢 OpenMP 运行库（报 `OMP: Error #15`），命令前面加
`KMP_DUPLICATE_LIB_OK=TRUE`——这是环境问题，和项目代码无关。

有两类测试值得单独说：

- **题目自洽性**：15 种（类型 × 难度）组合生成的每道题，按标准答案重放一遍，必须通过评估器的
  全部检查。生成器造出「标准答案跑不通」的题目时，后面训练出来的模型会学到错误行为，而且很难发现。
- **标签掩码**：只对模型自己生成的 token 算 loss。掩码算错不会让训练报错，只会让模型学到错的
  东西，所以用假分词器脱离真实模型单独验证。

## 已知局限

- 每个配置只跑了一次。GPU 上的训练和贪心解码都有细微的非确定性，同一配置重跑会有几个点的波动
  （实测 0.8B 混合数据某一档两次运行相差 8.7 个点）。趋势可信，单个数字不要过度解读。
- 评测集只有 150 道题，0.8B 在电商场景已经饱和，区分度靠「没见过的说法」和酒店场景补上。
- 酒店场景只做了零样本迁移和混入少量数据的修复实验，没有做「只在酒店上训练」的对照，
  所以「6% 的数据就够」这个结论只在 2B 上成立，0.8B 上混入数据的代价出现得更早。
