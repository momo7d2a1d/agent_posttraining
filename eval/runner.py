"""评测运行器：把模型、任务、评估器接起来，批量跑并汇总。

两个场景（电商售后、酒店预订）共用这一个运行器：环境、系统提示词和评估器按任务类型选，
执行循环和结果汇总完全一样——这正是把环境和循环解耦的回报。
"""

import json
from pathlib import Path
from typing import Callable

from hotel import HotelSandbox, HotelTaskSpec, build_hotel_prompt
from sandbox import ModelFn, Sandbox, Trajectory, run_episode
from tasks import TaskSpec, build_system_prompt, make_user_simulator

from .hotel_metrics import evaluate_hotel
from .metrics import TaskResult, aggregate, evaluate

# 一道题可以是电商任务，也可以是酒店任务。
Task = TaskSpec | HotelTaskSpec


def run_task(model: ModelFn, task: Task, few_shot: list[dict] | None = None) -> tuple[TaskResult, Trajectory]:
    """在一道题上跑一遍模型。

    每道题都新建一个环境，所以任务之间状态不会串。

    Args:
        model: 模型适配器，必须是无状态的（不记住上一道题的任何东西）。
        task: 任务，电商或酒店。
        few_shot: 夹在系统提示词和用户诉求之间的完整示例，少示例基线用。

    Returns:
        (评估结果, 完整轨迹)。轨迹留给错误分析用。
    """
    if isinstance(task, HotelTaskSpec):
        env = HotelSandbox(task.db, task.policy, faults=task.faults)
        system_prompt = build_hotel_prompt(task.policy)
        scorer = evaluate_hotel
    else:
        env = Sandbox(task.db, task.policy, faults=task.faults)
        system_prompt = build_system_prompt(task.policy)
        scorer = evaluate

    simulator = make_user_simulator(task) if task.hidden_info else None
    trajectory = run_episode(
        env,
        model,
        system_prompt,
        task.user_message,
        max_turns=task.max_turns,
        user_simulator=simulator,
        few_shot=few_shot,
    )
    return scorer(task, trajectory, env.db), trajectory


def run_tasks(
    make_model: Callable[[Task], ModelFn],
    tasks: list[Task],
    save_path: str | Path | None = None,
    on_result: Callable[[Task, TaskResult], None] | None = None,
    few_shot: list[dict] | None = None,
) -> list[TaskResult]:
    """批量跑任务。

    Args:
        make_model: 工厂函数，输入任务，返回一个全新的模型适配器。
            用工厂而不是直接传模型，是因为每道题都需要一份全新的实例——
            脚本化模型、带缓存的包装都可能带状态，上一道题的状态不能漏到下一道题。
            真实模型是无状态的，工厂每次返回同一个实例即可。
        tasks: 任务列表，电商和酒店任务可以混在一起。
        save_path: 可选。把每道题的结果和完整轨迹存成 JSONL 文件，供错误分析用。
        on_result: 可选。每跑完一道题就调用一次，用来打印进度。
        few_shot: 可选。夹在系统提示词和用户诉求之间的完整示例，少示例基线用。

    Returns:
        每道题的评估结果，顺序和 tasks 一致。
    """
    results: list[TaskResult] = []
    saved: list[dict] = []
    for task in tasks:
        result, trajectory = run_task(make_model(task), task, few_shot)
        results.append(result)
        if on_result is not None:
            on_result(task, result)
        if save_path is not None:
            saved.append(
                {
                    "task_id": task.task_id,
                    "result": result.model_dump(mode="json"),
                    "messages": trajectory.messages,
                }
            )

    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for item in saved:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    return results


def summarize(results: list[TaskResult]) -> dict:
    """把逐题结果汇总成指标表。"""
    return aggregate(results)
