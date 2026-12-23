"""离线重判：评估口径改了之后，用存档轨迹重新算一遍指标，不重跑模型。

模型的行为没变，存档的 messages 就是它当时的完整行为。把工具调用按顺序重放进全新的沙盒，
就能重建调用记录和终态，再交给评估器判定——所以改口径不需要花算力。

重放必须保真，所以每次都会核对两件事，任何一条对不上就不写这份运行的指标：

1. 重放出来的工具结果和存档里的 tool 消息逐条一致（环境行为没变）；
2. 口径改动碰不到的字段和存档一致——策略违规、答复违规、调用次数、轮数，
   以及「没跑完 / 终态不对 / 调了禁止的工具」这三类失败原因。

    python scripts/rejudge.py --verify
    python scripts/rejudge.py --out reports_rejudged

新指标写到 ``--out`` 指定的目录，``reports/`` 下的原文件不动。
题目用当前代码重新生成；题面和存档对不上的运行（修种子之前跑的）跳过，不重判。
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

# 直接运行脚本时，Python 只把 scripts/ 放进模块搜索路径，这里把项目根目录补上。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.hotel_metrics import evaluate_hotel
from eval.metrics import aggregate, evaluate
from hotel import HotelSandbox, HotelTaskSpec, generate_hotel_tasks
from sandbox import Sandbox, ToolCallRecord, Trajectory
from tasks import generate_tasks

REPORTS = Path("reports")

# 重放保真性必须对得上的字段。存档里没有的字段（早期运行还没加）不比对。
FIDELITY_FIELDS = (
    "policy_violations",
    "reply_violations",
    "total_calls",
    "irrelevant_calls",
    "redundant_calls",
    "stopped_reason",
    "turns",
    "hidden_slots",
    "phrasing",
    "tool_set",
    "policy_tags",
)
# 这三种失败原因只取决于终态、轮数和禁止调用，口径改动碰不到。
SCENARIO_REASONS = {"not_finished", "final_state_mismatch", "forbidden_call"}

_task_cache: dict = {}


def infer_per_combo(split: str, n_tasks: int) -> int | None:
    """从题数反推每种组合几道题：test 划分多带一倍配对题。"""
    combos = 17 if split == "test" else 15
    return n_tasks // combos if n_tasks % combos == 0 else None


def load_tasks(scenario: str, split: str, per_combo: int, seed: int) -> dict:
    key = (scenario, split, per_combo, seed)
    if key not in _task_cache:
        generate = generate_hotel_tasks if scenario == "hotel" else generate_tasks
        _task_cache[key] = {task.task_id: task for task in generate(split, per_combo=per_combo, seed=seed)}
    return _task_cache[key]


def replay(task, messages: list[dict], stored: dict) -> tuple[Sandbox | HotelSandbox, Trajectory]:
    """把存档消息里的工具调用重放进新沙盒，重建调用记录和终态。"""
    env = (
        HotelSandbox(task.db, task.policy, faults=task.faults)
        if isinstance(task, HotelTaskSpec)
        else Sandbox(task.db, task.policy, faults=task.faults)
    )
    records: list[ToolCallRecord] = []
    turn = 0
    for message in messages:
        if message["role"] != "assistant":
            continue
        turn += 1
        for call in message.get("tool_calls") or []:
            name = call["function"]["name"]
            arguments = json.loads(call["function"]["arguments"])
            records.append(ToolCallRecord(turn=turn, name=name, arguments=arguments, result=env.execute(name, arguments)))

    final_reply = None
    if stored["stopped_reason"] == "final_reply":
        final_reply = next(
            (
                message.get("content")
                for message in reversed(messages)
                if message["role"] == "assistant" and not message.get("tool_calls")
            ),
            None,
        )
    trajectory = Trajectory(
        messages=messages,
        tool_calls=records,
        final_reply=final_reply,
        stopped_reason=stored["stopped_reason"],
        turns=stored["turns"],
    )
    return env, trajectory


def rejudge_run(directory: Path) -> tuple[list, int, list[dict], dict, str]:
    """重判一份运行。返回 (新结果列表, 成功翻转数, 保真性问题, 原指标, 跳过原因)。"""
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    scenario = metrics.get("scenario", "ecommerce")
    split = metrics.get("split", "eval")
    per_combo = infer_per_combo(split, metrics["n_tasks"])
    if per_combo is None:
        return [], 0, [], metrics, f"题数 {metrics['n_tasks']} 推不出每组题数"
    tasks = load_tasks(scenario, split, per_combo, metrics.get("seed", 0))

    results = []
    flipped = 0
    problems: list[dict] = []
    missing = 0
    for line in (directory / "trajectories.jsonl").open(encoding="utf-8"):
        record = json.loads(line)
        stored = record["result"]
        task = tasks.get(record["task_id"])
        archived_user = next((m.get("content") for m in record["messages"] if m["role"] == "user"), None)
        if task is None or archived_user != task.user_message:
            missing += 1
            continue

        env, trajectory = replay(task, record["messages"], stored)
        scorer = evaluate_hotel if isinstance(task, HotelTaskSpec) else evaluate
        result = scorer(task, trajectory, env.db)
        results.append(result)
        if result.success and not stored["success"]:
            flipped += 1

        new = result.model_dump(mode="json")
        bad = {
            key: (stored[key], new[key])
            for key in FIDELITY_FIELDS
            if key in stored and stored[key] != new[key]
        }
        old_scenario = {reason for reason in stored.get("failure_reasons", []) if reason in SCENARIO_REASONS}
        new_scenario = {reason for reason in new["failure_reasons"] if reason in SCENARIO_REASONS}
        if old_scenario != new_scenario:
            bad["scenario_reasons"] = (sorted(old_scenario), sorted(new_scenario))
        archived_tools = [message["content"] for message in record["messages"] if message["role"] == "tool"]
        replayed_tools = [call.result.to_message_content() for call in trajectory.tool_calls]
        if archived_tools != replayed_tools:
            bad["tool_results"] = (f"{len(archived_tools)} 条存档", f"{len(replayed_tools)} 条重放")
        if bad:
            problems.append({"task_id": record["task_id"], "fields": bad})

    return results, flipped, problems, metrics, f"{missing} 道题对不上" if missing else ""


def main() -> None:
    parser = argparse.ArgumentParser(description="用存档轨迹离线重判")
    parser.add_argument("--verify", action="store_true", help="只核对，不写文件")
    parser.add_argument("--out", default=None, help="新指标写到哪个目录（不覆盖 reports/）")
    args = parser.parse_args()

    totals = Counter()
    skipped = []
    for metrics_path in sorted(REPORTS.glob("*/metrics.json")):
        directory = metrics_path.parent
        if not (directory / "trajectories.jsonl").exists():
            continue
        results, flipped, problems, metrics, skipped_reason = rejudge_run(directory)
        if skipped_reason:
            skipped.append((directory.name, skipped_reason))
            print(f"{directory.name:28s} 跳过：{skipped_reason}")
            continue

        old_rate = metrics["task_success_rate"]
        new_rate = sum(item.success for item in results) / len(results)
        totals["runs"] += 1
        totals["tasks"] += len(results)
        totals["flipped"] += flipped
        totals["problems"] += len(problems)
        verdict = "保真" if not problems else f"不可信（{len(problems)} 道题对不上）"
        print(
            f"{directory.name:28s} n={len(results):3d} {old_rate * 100:5.1f}% → {new_rate * 100:5.1f}% "
            f"翻转 {flipped:2d}  {verdict}"
        )
        for problem in problems[:2]:
            print(f"    {problem['task_id']} {problem['fields']}")

        if args.out and not problems:
            payload = {
                # 原指标里的元信息（模型、adapter、格式错误计数……）原样带过来，
                # 新算的指标覆盖同名旧值。
                **metrics,
                **aggregate(results),
                "failure_reasons": dict(Counter(reason for item in results for reason in item.failure_reasons)),
                "rejudged": True,
            }
            out_dir = Path(args.out) / directory.name
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print()
    print(
        f"重判 {totals['runs']} 份运行、{totals['tasks']} 道题，成功翻转 {totals['flipped']} 道；"
        f"保真性对不上的题 {totals['problems']} 道"
    )
    if skipped:
        print("跳过的运行：", "；".join(f"{name}（{reason}）" for name, reason in skipped))


if __name__ == "__main__":
    main()
