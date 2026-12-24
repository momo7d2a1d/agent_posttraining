"""扩展计划第一段：可行性试验。同一道题采样多次，看成败差异决定要不要花算力训练。

全对或全错的题在组内相对奖励下无法区分，只有「有成功也有失败」的题才提供训练信号。
先数这样的题有多少（门槛见 ``eval.feasibility.decide``），再决定要不要训练。

    # 云端：恢复 V1 的最终配置（先合并 SFT adapter，再挂「只用正例继续 SFT」的 adapter）
    python scripts/feasibility.py --model-path $MODEL \
      --sft-adapter checkpoints/sft_seed0/epoch3 --adapter checkpoints/chosen_seed0/epoch1 \
      --device cuda --dtype bfloat16 --out reports/v2_feasibility

    # 冒烟：只跑 2 道题、每题 2 条，确认链路通
    python scripts/feasibility.py --model-path $MODEL --limit 2 --samples 2 --dtype bfloat16

每道题每条轨迹都用全新的环境和用户模拟器，只改采样种子，所以同题差异只来自采样。
"""

import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

# 直接运行脚本时，Python 只把 scripts/ 放进模块搜索路径，这里把项目根目录补上。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from eval import run_task
from eval.feasibility import binary_reward, decide, group_stats, select_task_ids, task_index
from hotel import generate_hotel_tasks
from model.qwen import QwenModel
from scripts.run_baseline import take_sample
from tasks import generate_tasks

DECISIONS = {
    "go": "启动无示范 GRPO 小试，同时保留成功轨迹做 SFT 对照。",
    "warmup": "先查解析、截断和规则判定，再用 15 道示范热身，换一批同规模的训练题复测一次。",
    "stop": "暂停扩训：报告已饱和或探索不足的证据，保留少量示范 SFT 作为可用方案。",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="同题多次采样，看成败差异决定要不要训练")
    parser.add_argument("--model-path", required=True, help="模型目录")
    parser.add_argument("--sft-adapter", nargs="+", default=None, help="先按顺序合并进基础模型的 adapter")
    parser.add_argument("--adapter", default=None, help="再挂上去的 adapter（只用正例继续 SFT 那一版）")
    parser.add_argument("--scenario", default="hotel", choices=("ecommerce", "hotel"))
    parser.add_argument("--split", default="train", help="只用训练集采样，不碰评测集")
    parser.add_argument("--per-combo", type=int, default=4, help="每种（类型 × 难度）组合几道题，默认 4 即 60 道")
    parser.add_argument("--samples", type=int, default=4, help="每道题采样几条轨迹")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tasks-from", default=None, help="从哪次试验的 metrics.json 里挑题复测")
    parser.add_argument(
        "--select",
        default="all",
        choices=("all", "all_correct", "all_wrong", "mixed"),
        help="配合 --tasks-from：挑全对 / 全错 / 有差异 / 全部的题",
    )
    parser.add_argument("--only-check", action="store_true", help="只保留需要先查资格的题")
    parser.add_argument(
        "--index-range",
        nargs=2,
        type=int,
        default=None,
        metavar=("LOW", "HIGH"),
        help="只取每种组合里序号在 [LOW, HIGH] 的题；复测时避开训练示范用的第 0 道",
    )
    parser.add_argument("--limit", type=int, default=None, help="只跑 N 道题，冒烟测试用")
    parser.add_argument("--device", default="cpu", help="cpu 或 cuda")
    parser.add_argument("--dtype", default=None, help="float32、bfloat16 或 float16；不填用默认值")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--out", default=None, help="输出目录，保存 metrics.json 和 trajectories.jsonl")
    args = parser.parse_args()

    generate = generate_hotel_tasks if args.scenario == "hotel" else generate_tasks
    tasks = take_sample(generate(args.split, per_combo=args.per_combo, seed=args.seed), args.limit)
    if args.tasks_from:
        previous = json.loads(Path(args.tasks_from).read_text(encoding="utf-8"))["by_task"]
        wanted = select_task_ids(previous, args.select)
        tasks = [task for task in tasks if task.task_id in wanted]
    if args.only_check:
        tasks = [task for task in tasks if any(spec.tool.startswith("check_") for spec in task.required_calls)]
    if args.index_range:
        low, high = args.index_range
        tasks = [task for task in tasks if low <= task_index(task.task_id) <= high]
    needs_check = [any(spec.tool.startswith("check_") for spec in task.required_calls) for task in tasks]
    print(
        f"场景：{args.scenario}    划分：{args.split}    {len(tasks)} 道题 × {args.samples} 条轨迹"
        f"    温度 {args.temperature}    其中需要先查资格的 {sum(needs_check)} 道",
        flush=True,
    )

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

    started = time.perf_counter()
    saved: list[dict] = []
    rewards: list[list[int]] = []
    for task_index, task in enumerate(tasks):
        attempts: list[int] = []
        for attempt in range(args.samples):
            seed = args.seed * 1_000_000 + task_index * 1_000 + attempt
            model.use_sampling(args.temperature, seed)
            tokens_before = model.generated_tokens
            attempt_started = time.perf_counter()
            result, trajectory = run_task(model, task)
            elapsed = time.perf_counter() - attempt_started
            reward = binary_reward(result)
            attempts.append(reward)
            saved.append(
                {
                    "task_id": task.task_id,
                    "attempt": attempt,
                    "seed": seed,
                    "reward": reward,
                    "elapsed": elapsed,
                    "generated_tokens": model.generated_tokens - tokens_before,
                    "result": result.model_dump(mode="json"),
                    "messages": trajectory.messages,
                }
            )
            print(
                f"[{task_index + 1}/{len(tasks)}] 第 {attempt + 1}/{args.samples} 条  奖励 {reward}  "
                f"{task.task_id}  {result.turns} 轮  {elapsed:.1f} 秒",
                flush=True,
            )
        rewards.append(attempts)

    stats = group_stats(rewards, needs_check)
    decision = decide(stats)
    total_elapsed = time.perf_counter() - started

    print("=" * 60)
    print(f"平均奖励 {stats.reward_mean:.1%}    有差异的题 {stats.mixed_groups}/{stats.tasks}")
    print(f"需要先查资格的题 {stats.check_tasks} 道：全对 {stats.check_all_correct}、全错 {stats.check_all_wrong}、有差异 {stats.mixed_check_groups}")
    print(f"耗时 {total_elapsed / 60:.1f} 分钟    生成 {model.generated_tokens} token    格式错误的工具调用 {model.malformed_blocks}")
    print(f"决策：{decision} —— {DECISIONS[decision]}")
    print("=" * 60)

    if args.out:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "trajectories.jsonl").open("w", encoding="utf-8") as handle:
            for item in saved:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        payload = {
            **asdict(stats),
            "decision": decision,
            "by_task": {task.task_id: attempts for task, attempts in zip(tasks, rewards)},
            "failure_reasons": dict(Counter(reason for item in saved for reason in item["result"]["failure_reasons"])),
            "policy_violations": dict(Counter(code for item in saved for code in item["result"]["policy_violations"])),
            "elapsed_seconds": total_elapsed,
            "generated_tokens": model.generated_tokens,
            "malformed_tool_calls": model.malformed_blocks,
            "scenario": args.scenario,
            "split": args.split,
            "per_combo": args.per_combo,
            "samples": args.samples,
            "temperature": args.temperature,
            "seed": args.seed,
            "tasks_from": args.tasks_from,
            "select": args.select,
            "only_check": args.only_check,
            "model_path": args.model_path,
            "adapter": args.adapter,
            "sft_adapter": args.sft_adapter,
        }
        (out_dir / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"结果已保存到 {out_dir}")


if __name__ == "__main__":
    main()
