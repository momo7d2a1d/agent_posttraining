"""评测运行器：把模型、任务、评估器接起来，批量跑并汇总。"""

import json
from pathlib import Path
from typing import Callable

from sandbox import ModelFn, Sandbox, Trajectory, run_episode
from tasks import TaskSpec, build_system_prompt, make_user_simulator

from .metrics import TaskResult, aggregate, evaluate


def run_task(model: ModelFn, task: TaskSpec) -> tuple[TaskResult, Trajectory]:
    """在一道题上跑一遍模型。

    每道题都新建一个 Sandbox，所以任务之间状态不会串。

    Args:
        model: 模型适配器，必须是无状态的（不记住上一道题的任何东西）。
        task: 任务。

    Returns:
        (评估结果, 完整轨迹)。轨迹留给错误分析用。
    """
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


def run_tasks(
    make_model: Callable[[TaskSpec], ModelFn],
    tasks: list[TaskSpec],
    save_path: str | Path | None = None,
    on_result: Callable[[TaskSpec, TaskResult], None] | None = None,
) -> list[TaskResult]:
    """批量跑任务。

    Args:
        make_model: 工厂函数，输入任务，返回一个全新的模型适配器。
            用工厂而不是直接传模型，是因为每道题都需要一份全新的实例——
            脚本化模型、带缓存的包装都可能带状态，上一道题的状态不能漏到下一道题。
            真实模型是无状态的，工厂每次返回同一个实例即可。
        tasks: 任务列表。
        save_path: 可选。把每道题的结果和完整轨迹存成 JSONL 文件，供错误分析用。
        on_result: 可选。每跑完一道题就调用一次，用来打印进度。

    Returns:
        每道题的评估结果，顺序和 tasks 一致。
    """
    results: list[TaskResult] = []
    saved: list[dict] = []
    for task in tasks:
        result, trajectory = run_task(make_model(task), task)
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
