# 面向多步任务的 Agent 后训练与行为优化

在一个自建的客服沙盒环境里，用 SFT 和 DPO 训练 Qwen3.5-2B / 0.8B，回答四个问题：SFT 能不能提升多步任务完成能力、困难负样本能不能减少错误调用、DPO 能不能改善决策质量、这些提升能不能迁移到没见过的任务。

完整的方法、实验和分析见 [docs/REPORT.md](docs/REPORT.md)，这里只放结论和复现步骤。

## 研究问题

| # | 问题 | 怎么测 |
|---|---|---|
| 1 | SFT 能否提升多步任务完成能力？ | 电商售后场景 150 道题（5 类任务 × 3 档难度） |
| 2 | 困难负样本能否减少错误调用和过度调用？ | DPO 用「看起来合理但错」的负样本，对照组用随机负样本 |
| 3 | DPO 能否进一步改善决策质量？ | 换一批训练时没见过的用户说法再测一遍 |
| 4 | 这些提升能否迁移到没见过的任务？ | 留出一类任务不训练；零样本评测第二个场景（酒店预订），工具名和参数字段大部分不同、业务规则完全不同 |

## 主要结果

结构化执行约束通过率，括号里是策略违规率（越高越糟）。这个指标检查工具调用、终态和流程是否正确，**不检查最终回复的语义**，所以它不是「客服回答正确率」。

六组对照（2B；C~F 各 3 个种子，A、B 不训练所以没有波动）：

| 组 | 配置 | 电商（见过的说法） | 电商（没见过的说法） |
|---|---|---|---|
| A | 原始模型，零示例 | 51.3% | 56.0% |
| B | 原始模型，3 条完整示例 | 60.0% | 61.3% |
| C | 标准示范 SFT | 86.7% ± 4.7% | 85.8% ± 6.0% |
| D | 只用偏好对里的正例继续 SFT | **97.8% ± 3.1%** | **96.2% ± 2.5%** |
| E | 随机负样本 DPO | 91.1% ± 5.7% | 88.4% ± 7.9% |
| F | 困难负样本 DPO | 94.4% ± 1.6% | 88.4% ± 4.9% |

0.8B 没有重跑，存档的单次结果是：baseline 35.3% / 46.7%（没见过说法那一份是修种子之前跑的，题面复现不出来，没有重判），SFT 100.0% / 100.0%，DPO 困难负样本 100.0% / 100.0%（见过的说法 / 没见过的说法）。

![六组对照主结果](docs/figures/main_results.png)

下面两张图用的是存档的单次运行（六组对照没有重跑酒店迁移和混合数据这两组）：

![零样本迁移到酒店场景](docs/figures/hotel_transfer.png)

**独立测试集（340 题，实体和话术全新，含 20 对配对题）**：2B 电商 46.5% → SFT 85.3% → DPO 困难负样本 96.8%（p < 0.0001），配对题 20 对全对；2B 酒店零样本 52.1%（违规 26.5%），混入 30 道酒店题后 90.0%（违规 0%）。0.8B 电商 41.8% → 95.3%，酒店 39.1% → 65.0%（违规 16.5%）。**最终配置（只用正例继续 SFT，3 个种子）**：电商 96.9% ± 3.0%，信息缺失类 100.0%，配对题 3 个种子都是 20 对全对；酒店 51.8%、违规 30.7%——多训练一轮电商的正确动作修不了负迁移。完整结果和按说法、任务结构、工具组合、政策四个维度的分组见报告 4.6；六组对照（3 个种子）见报告 4.7。

## 四条结论

1. **SFT 效果显著。** 2B 从 51.3% 提到 86.7% ± 4.7%（3 个种子），比少示例提示基线（60.0%）高 26.7 个点。0.8B 没有重跑，存档单次是 35.3% → 100.0%，在这个场景里已经饱和，说明任务难度对 0.8B 不够——这也是后来引入「没见过的说法」和第二个场景的原因。
2. **负样本本身没有带来收益。** 六组对照（3 个种子）：只用偏好对里的正例继续 SFT 最好（见过 97.8%、没见过 96.2%，信息缺失类 100.0%），随机和困难负样本的 DPO 都不如它，两者之间也没有稳定差别——收益来自多训练一轮正确动作。原来的单次运行说「困难负样本把信息缺失类从 23.3% 拉回 73.3%」，那个归因是错的。
3. **单次运行不足以支撑行为层面的结论。** 「该问不问」在种子之间波动极大：标准 SFT 三个种子的问到位比例是 50.0% / 62.5% / 0.0%，信息缺失类完成率是 50.0% / 50.0% / 0.0%。报告里凡是单次运行的数字都只能当线索看。
4. **提升能迁移，但只迁移一部分行为。** 只在电商上训练的模型到酒店场景，工具接口的使用和「失败后重试」迁移过去了（异常恢复 0% → 23.3%），业务规则没有：2B 的策略违规率从 0.7% 涨到 38.7%。信息缺失类的整题通过率从 33.3% 掉到 3.3%，但拆开看是 30 道题全部问齐了信息、28 道在写操作前漏查资格——掉的是业务规则，提问行为本身还在。混入 30 道酒店题（30/480）能把违规率清零、酒店完成率提到 95.3%；加到 60 道时违规率仍是 0，完成率却掉到 85.3%——那一档同时修好了 5 道题、新坏了 20 道（模型不再先问，直接查训练池里排在最前面的 id）。这是 2B 单次实验的观察。

![混入酒店题的剂量反应](docs/figures/mixing_dose.png)

## 环境

两个场景共用同一套接口（`tool_schemas` / `execute` / `reset`），所以执行循环、调用指标和批量运行器一行代码都没改就能跑第二个场景。

| | 电商售后 | 酒店预订 |
|---|---|---|
| 工具 | `get_order` `get_shipping` `check_return` `cancel_order` `apply_refund` | `get_booking` `get_room_status` `check_cancel` `cancel_booking` `apply_refund` |
| 政策 | 7 条（未发货直接取消、退款前先查资格、金额等于实付……） | 7 条（取消和退款前都要先查能否免费取消、未入住不能退款……） |
| 任务 | 5 类 × 3 档难度 = 15 种组合，每个划分各 150 道 | 结构完全相同，实体和日期与电商错开 |

评估指标：任务完成率、工具选择准确率、参数准确率、无关调用率、重复调用率、策略违规率、异常恢复成功率。「成功」要求五个条件同时满足：正常结束、终态正确、必需调用都成功执行过、没有禁止调用、需要先问的任务确实先问了。

## 复现

本地开发只需要 `pip install -r requirements.txt`（pydantic、pytest），训练和推理需要 `pip install -r requirements-model.txt`（torch、transformers、peft）。训练要在 GPU 上跑。

**先看 [docs/RUNS.md](docs/RUNS.md)**：它列出 `reports/` 里每个运行名对应的 checkpoint、数据和超参。报告里的头条数字来自 `sft_v3`、`dpo_hard_v2`、`dpo_random_v2`，不是目录名最像的 `sft` 和 `dpo_hard`——那两个是早期的 run（`dpo_hard` 是学习率 1e-5 塌缩的那次，23.3%）。

```bash
MODEL=/path/to/Qwen3.5-2B          # 模型从 ModelScope 下载：Qwen/Qwen3.5-2B

# 1. 训练数据。用当前代码重新生成——这份才是训练现有 checkpoint 用的数据。
#    仓库里存档的 data/sft_train.jsonl 是旧版（标准答案的政策回答改过之前），只有 sft 和 sft_epoch1
#    那两次用的是它；重新生成的 dpo_random_train.jsonl 也会和存档不同（订单号区间改过）。见报告 5.4。
python -m datagen.build --per-combo 30 --out data

# 2. SFT
python train/sft.py --model-path $MODEL --output checkpoints/sft

# 3. DPO（困难负样本）；随机负样本把 --data 换成 data/dpo_random_train.jsonl
python train/dpo.py --model-path $MODEL --sft-adapter checkpoints/sft/epoch3 \
  --data data/dpo_hard_train.jsonl --output checkpoints/dpo_hard \
  --learning-rate 5e-7 --save-every 50

# 4. 评测：三种口径。--out 用 RUNS.md 里的运行名，指标文件里会记下 adapter 路径
python scripts/run_baseline.py --model-path $MODEL --adapter checkpoints/sft/epoch3 \
  --device cuda --dtype bfloat16 --out reports/sft_v3
python scripts/run_baseline.py --model-path $MODEL --adapter checkpoints/sft/epoch3 \
  --device cuda --dtype bfloat16 --split eval_unseen --out reports/sft_unseen
python scripts/run_baseline.py --model-path $MODEL --adapter checkpoints/sft/epoch3 \
  --device cuda --dtype bfloat16 --scenario hotel --out reports/hotel_sft

# 5. 独立测试集：test 划分的实体和话术都是全新的，每种组合 20 道（两个场景各 340 题，含 20 对配对题）
python scripts/run_baseline.py --model-path $MODEL --adapter checkpoints/sft/epoch3 \
  --device cuda --dtype bfloat16 --split test --per-combo 20 --out reports/test_sft
python scripts/run_baseline.py --model-path $MODEL --adapter checkpoints/sft/epoch3 \
  --device cuda --dtype bfloat16 --scenario hotel --split test --per-combo 20 --out reports/test_hotel_sft

# 6. 混合数据实验：电商部分复用现成文件，只加酒店题
python -m datagen.build --per-combo 30 --hotel-per-combo 2 \
  --ecommerce-sft data/sft_train.jsonl --out data/mix30
python train/sft.py --model-path $MODEL --data data/mix30/sft_mixed_train.jsonl \
  --output checkpoints/sft_mix30

# 7. 重新生成报告里的三张图和 Word 版报告
python scripts/make_figures.py
python scripts/make_report_docx.py
```

`reports/` 里是每次评测的指标（进版本库）和完整轨迹（每份几 MB，不进版本库）。

## 目录结构

| 目录 | 内容 |
|---|---|
| `sandbox/` | 电商售后环境：状态、5 个工具、故障注入、多轮执行循环 |
| `tasks/` | 题目定义、生成器、用户模拟器、系统提示词、标准答案 |
| `hotel/` | 酒店预订场景，接口和电商刻意一致 |
| `eval/` | 评估器、与场景无关的调用指标、答复一致性检查、分组元数据、批量运行器 |
| `datagen/` | 训练数据构建：SFT 轨迹 + 8 类困难负样本 / 随机负样本 |
| `train/` | LoRA SFT、DPO、数据加载与标签掩码 |
| `model/` | Qwen3.5 适配器和工具调用解析 |
| `scripts/` | 评测入口、画图脚本、Word 报告生成脚本、盲审材料生成和比对、离线重判、可行性试验 |
| `tests/` | 336 个测试 |
| `reports/` | 每次评测的指标和轨迹 |
| `docs/` | 实验报告、图表、简历描述、运行名对照表 |

## 测试

```bash
python -m pytest        # 336 个测试，十几秒到四十秒（取决于机器）
```

训练相关的两个测试文件共 17 个测试依赖 torch（其中 `test_train_dpo.py` 的 7 个还要 peft），没装时对应的文件会被整个跳过，其余 319 个只需要 pydantic 和 pytest。本机没装 peft，所以本机跑的是 329 个。

本机如果 torch 和 numpy 抢 OpenMP 运行库（报 `OMP: Error #15`），命令前面加 `KMP_DUPLICATE_LIB_OK=TRUE`——这是环境问题，和项目代码无关。

有两类测试值得单独说：

- **题目自洽性**：15 种（类型 × 难度）组合生成的每道题，按标准答案重放一遍，必须通过评估器的全部检查。生成器造出「标准答案跑不通」的题目时，后面训练出来的模型会学到错误行为，而且很难发现。
- **标签掩码**：只对模型自己生成的 token 算 loss。掩码算错不会让训练报错，只会让模型学到错的东西，所以用假分词器脱离真实模型单独验证。

## 已知局限

- 六组对照的四个训练配置各跑了 3 个种子；更早的实验（酒店迁移、混合数据剂量、0.8B）每个配置只跑了一次。GPU 上的训练和贪心解码都有细微的非确定性，同一配置重跑会有几个点的波动（实测 0.8B 混合数据某一档两次运行相差 8.7 个点；两次运行的成对产物没存档，只留了后一次，这个数无法复核）。趋势可信，单个数字不要过度解读。
- 评测集只有 150 道题，0.8B 在电商场景已经饱和，区分度靠「没见过的说法」和酒店场景补上。
- 酒店场景只做了零样本迁移和混入少量数据的修复实验，没有做「只在酒店上训练」的对照，所以「30 道酒店题就够」这个结论只在 2B 的单次实验里成立，0.8B 上混入数据的代价出现得更早。
- 指标不检查最终回复的语义，所以「任务完成率」衡量的是结构化执行约束，不是客服回答的正确性。末句回复的事实一致性另有「答复事实一致率」和「端到端成功率」两个指标（2026-12-15 加，见报告 3.3），但它们也只查三条规则，同样不等于客服回答的正确性。
- 现有 checkpoint 是用尾批梯度有 bug 的脚本训的：`train/sft.py` 每 8 个小批量更新一次，凑不满 8 条的尾巴既不更新也不清零，会带进下一轮（2026-12-15 已修，每轮末尾更新并清零）。混合数据三档（450 / 480 / 510 条）每轮分别剩 2 / 0 / 6 条，尾批处理不一致，所以「60 道比 30 道差」里有多少是数据量、有多少是这个细节，现有证据分不开；重训才能消除。
- 独立测试集上每个配置也只跑了一次：340 题、单种子；实体、话术、配对题是新的，但生成器和任务结构与评测集相同。
- 没有外部基准。全部结论都建立在自己设计、自己生成、自己评测的题目上，「提升不是过拟合到自建环境」这个问题目前无法回答。
