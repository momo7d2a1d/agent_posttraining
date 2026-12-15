"""数据构建：把任务和标准答案变成能喂给训练的三份数据。

| 数据 | 内容 | 回答哪个研究问题 |
|---|---|---|
| SFT | 每个任务一条完整的标准答案轨迹 | 问题 1：SFT 能否提升多步任务完成能力 |
| DPO 困难负样本 | 逐轮偏好对，rejected 是 8 类最小扰动之一 | 问题 2：困难负样本能否减少错误调用 |
| DPO 随机负样本 | 逐轮偏好对，rejected 是随机工具 + 随机参数 | 对照组，用来隔离「难度」这个因素 |
| 只用正例的 SFT | 偏好对里的正例，样本数和 DPO 一样 | 对照组，把「多训练一轮正确示范」和「引入负例」分开 |

用法：

    python -m datagen.build --per-combo 30 --out data

    # 额外混入少量酒店题，生成跨场景迁移实验用的混合 SFT 数据
    python -m datagen.build --per-combo 30 --hotel-per-combo 2 --out data

    # 混合数据的电商部分复用现成文件：各组之间只差酒店题数量
    python -m datagen.build --per-combo 30 --hotel-per-combo 2 \
        --ecommerce-sft data/sft_train.jsonl --out data/mix30

**SFT 记录自带工具说明**：混合场景的数据里电商和酒店样本在同一个文件，
工具说明必须跟着样本走，训练脚本不能再从全局取一份。纯电商数据里它是冗余的，
但格式统一更好处理。DPO 数据仍然不带工具说明（负样本算子目前只覆盖电商场景），
由 ``tools.json`` 提供。
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from eval import TaskResult, evaluate
from hotel import HotelSandbox, HotelTaskSpec, build_hotel_oracle_trajectory, generate_hotel_tasks
from sandbox import ModelOutput, Sandbox, ToolCall, Trajectory, run_episode
from tasks import TaskSpec, TaskType, build_system_prompt, generate_tasks, make_user_simulator
from tasks.generators.common import SPLITS
from tasks.oracle import build_oracle_outputs, build_oracle_trajectory

from .negatives import HARD_NEGATIVES, extract_turns, random_negative


def _action_to_output(action: dict) -> ModelOutput:
    """把一条 assistant 消息转回 ModelOutput。"""
    calls = action.get("tool_calls")
    if calls:
        return ModelOutput(
            content=action.get("content"),
            tool_calls=[
                ToolCall(
                    id=call["id"],
                    name=call["function"]["name"],
                    arguments=json.loads(call["function"]["arguments"]),
                )
                for call in calls
            ],
        )
    return ModelOutput(content=action.get("content"))


def simulate_with_action(task: TaskSpec, ordinal: int, action: dict) -> tuple[TaskResult, Trajectory]:
    """在第 ordinal 轮把动作换成 action，后面用标准答案的剩余动作接着做。

    这是验证负样本的关键手段：模型做错一步，但之后仍然按正确方式做，
    评估结果应该因此变差——任务失败，或者调用更浪费、违反了政策。
    注意「变差」不等于「失败」：重复调用只是浪费，任务照样能完成，但重复调用数会变多。

    Args:
        task: 任务。
        ordinal: 替换第几轮模型输出（从 0 开始）。
        action: 换上去的 assistant 消息。

    Returns:
        (评估结果, 轨迹)。
    """
    steps = build_oracle_outputs(task)
    steps[ordinal] = _action_to_output(action)
    if ordinal == len(steps) - 1 and action.get("tool_calls"):
        # 最后一轮原本是回复，换成工具调用之后环境会返回结果，
        # 还需要一句回复收尾，否则脚本化输出会用完。
        steps.append(ModelOutput(content="已处理完成。"))

    def model(messages: list[dict], tools: list[dict]) -> ModelOutput:
        """按顺序弹出预设输出，充当一次模型调用。"""
        return steps.pop(0)

    env = Sandbox(task.db, task.policy, faults=task.faults)
    simulator = make_user_simulator(task) if task.hidden_info else None
    trajectory = run_episode(
        env,
        model,
        build_system_prompt(task.policy),
        task.user_message,
        max_turns=task.max_turns,
        user_simulator=simulator,
    )
    return evaluate(task, trajectory, env.db), trajectory


def build_sft(tasks: list[TaskSpec | HotelTaskSpec]) -> list[dict]:
    """SFT 数据：每个任务一条完整的标准答案轨迹。

    每条记录自带一份工具说明：混合场景的数据里电商和酒店样本在同一个文件，
    工具说明必须跟着样本走，训练脚本不能再从全局取一份。

    Args:
        tasks: 任务列表，电商和酒店可以混在一起。

    Returns:
        每条记录含 ``task_id``、``tools`` 和完整的 ``messages``。
    """
    records = []
    for task in tasks:
        if isinstance(task, HotelTaskSpec):
            trajectory, _ = build_hotel_oracle_trajectory(task)
            tools = HotelSandbox(task.db, task.policy).tool_schemas()
        else:
            trajectory, _ = build_oracle_trajectory(task)
            tools = Sandbox(task.db, task.policy).tool_schemas()
        records.append({"task_id": task.task_id, "tools": tools, "messages": trajectory.messages})
    return records


def build_dpo(tasks: list[TaskSpec], kind: str = "hard", seed: int = 0) -> list[dict]:
    """逐轮偏好对。

    每个决策点生成若干偏好对：``prompt`` 是这一轮之前的全部消息（含工具返回结果），
    ``chosen`` 是正确动作，``rejected`` 是错误动作。两者只差这一轮的动作。

    **两种负样本的数量刻意保持一致**：随机负样本在每个决策点生成的个数，等于困难负样本
    在这个决策点适用的个数。否则训练时一个数据集大、一个数据集小，
    「困难负样本更好」就可能只是因为数据更多，而不是因为负样本更难。

    Args:
        tasks: 任务列表。
        kind: ``hard`` 用 8 类困难负样本，``random`` 用随机负样本（对照组）。
        seed: 随机负样本的随机种子。

    Returns:
        偏好对列表。``negative_type`` 记录这个负样本属于哪一类。
    """
    rng = random.Random(f"dpo|{kind}|{seed}")
    records = []
    for task in tasks:
        trajectory, _ = build_oracle_trajectory(task)
        for turn in extract_turns(trajectory.messages):
            hard_candidates = []
            for name, operator in HARD_NEGATIVES.items():
                rejected = operator(task, turn)
                if rejected is not None and rejected != turn.action:
                    hard_candidates.append((name, rejected))

            if kind == "hard":
                candidates = hard_candidates
            else:
                candidates = [("random", random_negative(task, turn, rng)) for _ in range(len(hard_candidates))]

            for negative_type, rejected in candidates:
                records.append(
                    {
                        "task_id": task.task_id,
                        "turn": turn.ordinal,
                        "negative_type": negative_type,
                        "prompt": turn.prompt,
                        "chosen": [turn.action],
                        "rejected": [rejected],
                    }
                )
    return records


def build_chosen_sft(dpo_records: list[dict], tools: list[dict]) -> list[dict]:
    """只用偏好对里的正例继续 SFT 的数据（对照组 D）。

    每条记录是「这个决策点之前的全部消息 + 正确动作」，和 DPO 用的是同一个决策点、同一个正例。
    样本数和 DPO 偏好对一样，所以更新次数和正例曝光量都和 DPO 对齐——这样「多训练了
    一轮正确示范」和「引入了负例」两个因素才能分开。

    Args:
        dpo_records: 偏好对列表，取其中的 ``prompt`` 和 ``chosen``。
        tools: 工具说明，SFT 记录要自带一份。

    Returns:
        SFT 记录列表，``task_id`` 带 ``#turn`` 后缀，一个决策点一条。
    """
    return [
        {
            "task_id": f"{record['task_id']}#turn{record['turn']}",
            "tools": tools,
            "messages": record["prompt"] + record["chosen"],
        }
        for record in dpo_records
    ]


def build_mixed_sft(ecommerce_records: list[dict], hotel_tasks: list[HotelTaskSpec]) -> list[dict]:
    """混合 SFT 数据：电商记录 + 酒店记录。

    电商记录由调用方决定是重新生成还是复用现成的文件。复用时它们和现有 checkpoint
    的训练数据逐字节相同，混合数据里唯一的新东西就是酒店题——剂量反应实验要求
    各组之间只差「酒店题数量」这一个变量。

    Args:
        ecommerce_records: 电商 SFT 记录。
        hotel_tasks: 酒店任务。

    Returns:
        混合记录列表，前面是电商部分，后面是酒店部分。
    """
    return list(ecommerce_records) + build_sft(hotel_tasks)


def main() -> None:
    """命令行入口：生成三份数据并写出 jsonl。"""
    parser = argparse.ArgumentParser(description="构建 SFT 和 DPO 训练数据")
    parser.add_argument("--split", default="train", choices=SPLITS, help="用哪个划分的任务")
    parser.add_argument("--per-combo", type=int, default=30, help="每种（类型 × 难度）组合几道题，默认 30 即 450 道")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument("--out", default="data", help="输出目录")
    parser.add_argument(
        "--exclude-type",
        default=None,
        choices=[task_type.value for task_type in TaskType],
        help="排除某一类任务，「留出一类任务」泛化实验用",
    )
    parser.add_argument(
        "--hotel-per-combo",
        type=int,
        default=0,
        help="额外混入多少酒店题（每种组合几道），0 表示不混；混合 SFT 数据用于跨场景迁移实验",
    )
    parser.add_argument(
        "--ecommerce-sft",
        default=None,
        help="混合数据的电商部分直接读这个文件，不重新生成；默认重新生成。"
             "现有 checkpoint 是用 data/sft_train.jsonl 训的，剂量反应实验要复用同一份",
    )
    args = parser.parse_args()

    tasks = generate_tasks(args.split, per_combo=args.per_combo, seed=args.seed)
    if args.exclude_type is not None:
        tasks = [task for task in tasks if task.task_type.value != args.exclude_type]
    # 排除某类时文件名带上后缀，免得覆盖完整数据集。
    name_suffix = args.split if args.exclude_type is None else f"{args.split}_no_{args.exclude_type}"
    print(f"任务数：{len(tasks)}（{args.split} 划分" + (f"，排除 {args.exclude_type}" if args.exclude_type else "") + "）")

    tools = Sandbox(tasks[0].db, tasks[0].policy).tool_schemas()
    dpo_hard = build_dpo(tasks, "hard", args.seed)
    datasets = {
        "sft": build_sft(tasks),
        "dpo_hard": dpo_hard,
        "dpo_random": build_dpo(tasks, "random", args.seed),
        "sft_chosen": build_chosen_sft(dpo_hard, tools),
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, records in datasets.items():
        path = out_dir / f"{name}_{name_suffix}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"  {path}  {len(records)} 条")

    # 混合 SFT 数据：电商题 + 少量酒店题。酒店题来自同一个划分，实体和评测集不重叠。
    if args.hotel_per_combo > 0:
        hotel_tasks = generate_hotel_tasks(args.split, per_combo=args.hotel_per_combo, seed=args.seed)
        if args.ecommerce_sft:
            # 复用现成的电商数据：重新生成会换掉 90 条政策回答（M5 改过标准答案），
            # 和现有 checkpoint 的训练数据就不是同一份了。
            lines = Path(args.ecommerce_sft).read_text(encoding="utf-8").splitlines()
            ecommerce_records = [json.loads(line) for line in lines if line.strip()]
        else:
            ecommerce_records = datasets["sft"]
        mixed = build_mixed_sft(ecommerce_records, hotel_tasks)
        path = out_dir / f"sft_mixed_{name_suffix}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for record in mixed:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"  {path}  {len(mixed)} 条（电商 {len(ecommerce_records)} + 酒店 {len(hotel_tasks)}）")

    # 工具说明单独存一份，训练脚本从这里取。
    (out_dir / "tools.json").write_text(json.dumps(tools, ensure_ascii=False, indent=2), encoding="utf-8")

    print()
    print("困难负样本的类别分布：")
    for negative_type, count in Counter(record["negative_type"] for record in datasets["dpo_hard"]).most_common():
        print(f"  {negative_type:20} {count}")


if __name__ == "__main__":
    main()
