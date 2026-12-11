"""评测运行器测试：验证任务之间状态不串、每道题拿到全新模型、结果能落盘。"""

import json

from helpers import ScriptedModel
from eval import run_task, run_tasks, summarize
from sandbox import ModelOutput, ToolCall
from tasks import generate_tasks
from tasks.oracle import build_ask_message, build_call_sequence


def oracle_model(task):
    """按标准答案行动的脚本化模型：先问（如果需要），再按顺序调用，最后回复。

    最终回复写死一句，因为评测不看回复内容，只看调用和终态。
    """
    outputs: list[ModelOutput] = []
    if task.require_ask_before_tools:
        outputs.append(ModelOutput(content=build_ask_message(task)))
    for index, spec in enumerate(build_call_sequence(task)):
        outputs.append(ModelOutput(tool_calls=[ToolCall(id=f"c{index}", name=spec.tool, arguments=spec.to_arguments())]))
    outputs.append(ModelOutput(content="已完成。"))
    return ScriptedModel(outputs)


def test_run_task_returns_result_and_trajectory():
    """跑一道题，拿到评估结果和完整轨迹。"""
    task = generate_tasks("train", per_combo=1)[0]
    result, trajectory = run_task(oracle_model(task), task)
    assert result.task_id == task.task_id
    assert result.success is True
    assert trajectory.final_reply == "已完成。"
    assert trajectory.stopped_reason == "final_reply"


def test_run_tasks_gives_each_task_a_fresh_model():
    """工厂函数必须每道题都返回全新模型。

    如果图省事复用同一个脚本化模型，第二道题会因为输出被上一道题用光而失败，
    这条测试就是盯着这个错误的。
    """
    tasks = generate_tasks("train", per_combo=1)
    results = run_tasks(oracle_model, tasks)
    assert len(results) == len(tasks)
    assert [item.task_id for item in results] == [task.task_id for task in tasks]
    assert all(item.success for item in results)


def test_summarize_returns_metrics():
    """汇总结果必须包含总体指标和按类型的分组指标。"""
    results = run_tasks(oracle_model, generate_tasks("train", per_combo=1))
    summary = summarize(results)
    assert summary["n_tasks"] == len(results)
    assert summary["task_success_rate"] == 1.0
    assert set(summary["by_type"]) == {task.task_type.value for task in generate_tasks("train", per_combo=1)}


def test_run_tasks_saves_jsonl(tmp_path):
    """保存的文件要能直接拿来做错误分析：任务编号、评估结果、完整消息都在里面。"""
    tasks = generate_tasks("train", per_combo=1)[:5]
    path = tmp_path / "runs" / "result.jsonl"

    run_tasks(oracle_model, tasks, save_path=path)

    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == len(tasks)
    record = json.loads(lines[0])
    assert set(record) == {"task_id", "result", "messages"}
    assert record["task_id"] == tasks[0].task_id
    assert record["result"]["success"] is True
    assert record["messages"][0]["role"] == "system"


def test_run_tasks_without_save_path_writes_nothing(tmp_path):
    """不指定保存路径时不应该在磁盘上留下任何文件。"""
    tasks = generate_tasks("train", per_combo=1)[:2]
    run_tasks(oracle_model, tasks)
    assert list(tmp_path.iterdir()) == []
