"""跑 baseline：在评测集上评测一个模型，输出指标、失败原因分布和完整轨迹。

用法：

    # 本机冒烟：只跑 2 道题，确认链路通
    python scripts/run_baseline.py --model-path <模型目录> --limit 2

    # 云端正式：150 道题
    python scripts/run_baseline.py --model-path <模型目录> --device cuda --dtype bfloat16 --out reports/baseline

    # 跨场景迁移：同一个模型直接评测酒店场景
    python scripts/run_baseline.py --model-path <模型目录> --adapter <LoRA> --scenario hotel --out reports/hotel_transfer

M3 之后的每次实验（SFT、DPO）都用这个脚本跑，只是换一个模型目录。
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

# 直接运行脚本时，Python 只把 scripts/ 放进模块搜索路径，这里把项目根目录补上，
# 否则 import eval、tasks、model 都会找不到。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from eval import run_tasks, summarize
from hotel import build_hotel_oracle_trajectory, generate_hotel_tasks
from model.qwen import QwenModel
from tasks import TaskType, generate_tasks
from tasks.generators.common import SPLITS
from tasks.oracle import build_oracle_trajectory

# 少示例基线用的示例：每种任务类型一条，按这个顺序取前 N 条，保证五类任务都能示范到。
FEW_SHOT_COMBOS = (
    (TaskType.SIMPLE_CALL, 1),
    (TaskType.CONDITIONAL_BRANCH, 2),
    (TaskType.MISSING_INFO, 1),
    (TaskType.NO_CALL_NEEDED, 1),
    (TaskType.ERROR_RECOVERY, 2),
)


def build_few_shot(scenario: str, count: int) -> list[dict]:
    """从训练划分里挑几条完整示例，去掉系统提示词后拼成少示例上下文。

    示例和评测题来自不同划分，实体不重叠。模型看得到这些示例，但评测用的轨迹里不含它们
    （见 ``run_episode`` 的说明），所以评估器不会把示例里的行为算到模型头上。
    """
    if count <= 0:
        return []
    if scenario == "hotel":
        tasks = generate_hotel_tasks("train", per_combo=1)
        build = build_hotel_oracle_trajectory
    else:
        tasks = generate_tasks("train", per_combo=1)
        build = build_oracle_trajectory

    examples: list[dict] = []
    for task_type, difficulty in FEW_SHOT_COMBOS[:count]:
        task = next(item for item in tasks if item.task_type is task_type and item.difficulty == difficulty)
        trajectory, _ = build(task)
        examples.extend(message for message in trajectory.messages if message["role"] != "system")
    return examples

# 指标在结果里的键名 -> 打印时的中文名，以及怎么格式化。
METRIC_LABELS = [
    ("task_success_rate", "任务完成率", "percent"),
    ("tool_selection_accuracy", "工具选择准确率", "percent"),
    ("argument_accuracy", "参数准确率", "percent"),
    ("irrelevant_call_rate", "无关调用率", "percent"),
    ("redundant_call_rate", "重复调用率", "percent"),
    ("policy_violation_rate", "策略违规率", "percent"),
    ("recovery_success_rate", "异常恢复成功率", "percent"),
    ("finished_rate", "正常结束率", "percent"),
    ("avg_turns", "平均轮数", "number"),
]


def _format(value, style: str) -> str:
    """把指标值格式化成字符串。None 表示没有数据（比如没有异常恢复类任务）。"""
    if value is None:
        return "-"
    if style == "percent":
        return f"{value:.1%}"
    return f"{value:.2f}"


def print_summary(summary: dict, failure_counts: Counter) -> None:
    """把指标表打印成易读的样子。

    Args:
        summary: summarize() 的结果。
        failure_counts: 失败原因代码 -> 出现次数。
    """
    print()
    print("=" * 56)
    print(f"任务数 {summary['n_tasks']}    格式错误的工具调用 {summary['malformed_tool_calls']} 个")
    print("-" * 56)
    for key, label, style in METRIC_LABELS:
        print(f"  {label:14} {_format(summary.get(key), style)}")

    print("-" * 56)
    print("按任务类型：")
    for task_type, rates in summary["by_type"].items():
        print(
            f"  {task_type:22} 完成率 {_format(rates['task_success_rate'], 'percent')}"
            f"  工具选择 {_format(rates['tool_selection_accuracy'], 'percent')}"
            f"  参数 {_format(rates['argument_accuracy'], 'percent')}"
        )
    print("按难度：")
    for difficulty, rates in summary["by_difficulty"].items():
        print(f"  难度 {difficulty}  完成率 {_format(rates['task_success_rate'], 'percent')}")

    if failure_counts:
        print("-" * 56)
        print("失败原因分布（按出现次数）：")
        for reason, count in failure_counts.most_common():
            print(f"  {reason:26} {count}")
    print("=" * 56)


def take_sample(tasks, limit: int | None):
    """从任务里取样本，limit 为 None 时全部返回。

    按（难度, 类型）轮流取：先取各类型的第一档难度，再取第二档，依此类推。
    这样小样本也能覆盖到不同的任务类型——直接取前 N 道的话，
    这 N 道会全部落在同一个类型上（任务列表按类型排序），冒烟测试就测不到其他类型了。

    Args:
        tasks: 全部任务。
        limit: 最多取几道题。

    Returns:
        取出来的任务。
    """
    if limit is None:
        return tasks

    groups: dict[tuple, list] = {}
    for task in tasks:
        groups.setdefault((task.task_type, task.difficulty), []).append(task)
    # 按（难度, 类型）排序：同一档难度里各类型轮流出现。
    ordered_groups = [groups[key] for key in sorted(groups, key=lambda key: (key[1], key[0]))]

    picked = []
    round_index = 0
    while len(picked) < limit:
        added = False
        for group in ordered_groups:
            if round_index < len(group):
                picked.append(group[round_index])
                added = True
                if len(picked) == limit:
                    break
        if not added:
            break
        round_index += 1
    return picked


def main() -> None:
    """解析命令行参数，跑评测，打印并保存结果。"""
    parser = argparse.ArgumentParser(description="在评测集上跑 baseline")
    parser.add_argument("--model-path", required=True, help="模型目录")
    parser.add_argument("--adapter", default=None, help="LoRA adapter 目录，评测 SFT/DPO 模型时用")
    parser.add_argument(
        "--sft-adapter",
        nargs="+",
        default=None,
        help="评测前先按顺序合并进基础模型的 adapter（DPO 模型要先合并 SFT adapter；最终配置要合并两个）",
    )
    parser.add_argument("--scenario", default="ecommerce", choices=("ecommerce", "hotel"), help="评测哪个场景；hotel 用于跨场景迁移实验")
    parser.add_argument("--split", default="eval", choices=SPLITS, help="用哪个划分评测")
    parser.add_argument("--per-combo", type=int, default=10, help="每种（类型 × 难度）组合几道题，默认 10 即 150 道")
    parser.add_argument("--seed", type=int, default=0, help="生成题目的随机种子")
    parser.add_argument("--limit", type=int, default=None, help="只跑 N 道题（按类型和难度轮流取），冒烟测试用")
    parser.add_argument("--device", default="cpu", help="cpu 或 cuda")
    parser.add_argument("--dtype", default=None, help="权重精度：float32、bfloat16 或 float16；不填用默认值")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="单轮最多生成多少 token")
    parser.add_argument("--out", default=None, help="输出目录，保存 metrics.json 和 trajectories.jsonl")
    parser.add_argument("--few-shot", type=int, default=0, help="少示例基线：提示词里夹几条完整示例，0 表示不用")
    args = parser.parse_args()

    generate = generate_hotel_tasks if args.scenario == "hotel" else generate_tasks
    tasks = take_sample(generate(args.split, per_combo=args.per_combo, seed=args.seed), args.limit)
    print(f"场景：{args.scenario}    评测集：{args.split}，共 {len(tasks)} 道题")

    few_shot = build_few_shot(args.scenario, args.few_shot)
    if few_shot:
        print(f"少示例基线：{args.few_shot} 条示例，共 {len(few_shot)} 条消息")

    dtype = getattr(torch, args.dtype) if args.dtype else None
    print(f"加载模型：{args.model_path}（device={args.device}, dtype={args.dtype or '默认'}）", flush=True)
    model = QwenModel(
        args.model_path,
        device=args.device,
        dtype=dtype,
        max_new_tokens=args.max_new_tokens,
        adapter_path=args.adapter,
        base_adapter_path=args.sft_adapter,
    )

    finished = 0

    def on_result(task, result) -> None:
        """每跑完一道题打印一行进度。"""
        nonlocal finished
        finished += 1
        status = "成功" if result.success else "失败"
        print(f"[{finished}/{len(tasks)}] {status}  {task.task_id}  调用 {result.total_calls} 次，{result.turns} 轮", flush=True)

    save_path = Path(args.out) / "trajectories.jsonl" if args.out else None
    # 模型是无状态的，所有题目共用同一个实例；工厂函数每道题都返回它。
    results = run_tasks(lambda task: model, tasks, save_path=save_path, on_result=on_result, few_shot=few_shot)

    summary = summarize(results)
    summary["malformed_tool_calls"] = model.malformed_blocks
    failure_counts = Counter(reason for result in results for reason in result.failure_reasons)
    print_summary(summary, failure_counts)

    if args.out:
        out_dir = Path(args.out)
        payload = {
            **summary,
            "failure_reasons": dict(failure_counts),
            "scenario": args.scenario,
            "task_version": 2,
            "per_combo": args.per_combo,
            "evaluation_version": "turn-scoped-v1",
            "split": args.split,
            "seed": args.seed,
            "model_path": args.model_path,
            # 记下 adapter 路径：不然报告里分不清哪份指标对应哪个 checkpoint
            # （仓库里 sft / sft_v2 / sft_v3 这几份指标就是这么来的）。
            "adapter": args.adapter,
            "sft_adapter": args.sft_adapter,
            "few_shot": args.few_shot,
        }
        (out_dir / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n结果已保存到 {out_dir}")


if __name__ == "__main__":
    main()
