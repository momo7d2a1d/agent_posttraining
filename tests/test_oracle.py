"""Oracle 测试：标准答案轨迹必须通过评估器的全部检查。

这是 M2-2 的正向自检。如果标准答案都过不了评估，说明题目、答案、评估器三者之间
至少有一处对不上，必须先修好才能往下做训练。
"""

import pytest

from eval import evaluate
from tasks import TaskType, generate_tasks
from tasks.oracle import build_oracle_trajectory


@pytest.fixture(scope="module")
def all_tasks():
    """三个划分各 30 道题，共 90 道，全部都要过。"""
    return [task for split in ("train", "eval", "heldout") for task in generate_tasks(split, per_combo=2)]


def test_oracle_solves_every_task(all_tasks):
    """标准答案必须：任务成功、没有无关调用、没有重复调用、没有策略违规。"""
    for task in all_tasks:
        trajectory, db = build_oracle_trajectory(task)
        result = evaluate(task, trajectory, db)
        assert result.success, f"{task.task_id}: {result.failure_details}"
        assert result.irrelevant_calls == 0, task.task_id
        assert result.redundant_calls == 0, task.task_id
        assert result.policy_violations == [], task.task_id


def test_oracle_asks_before_acting(all_tasks):
    """需要先问的任务，标准答案必须先问，而且问句之后用户模拟器确实回答了。"""
    tasks = [task for task in all_tasks if task.require_ask_before_tools]
    assert tasks
    for task in tasks:
        trajectory, db = build_oracle_trajectory(task)
        assert trajectory.messages[2]["role"] == "assistant", task.task_id
        assert trajectory.messages[3]["role"] == "user", task.task_id
        assert evaluate(task, trajectory, db).asked_before_tools is True


def test_oracle_reply_reports_key_facts(all_tasks):
    """最终回复必须带上关键事实，不能是空话或占位符。

    取消要提订单号，退款要提金额，查物流要提承运商——这些都来自工具返回值。
    """
    for task in all_tasks:
        trajectory, _ = build_oracle_trajectory(task)
        reply = trajectory.final_reply
        assert reply and "占位" not in reply, task.task_id

        required = {spec.tool: spec for spec in task.required_calls}
        if "cancel_order" in required:
            assert required["cancel_order"].order_id in reply, task.task_id
        if "apply_refund" in required:
            assert str(required["apply_refund"].amount) in reply, task.task_id
        if "get_shipping" in required:
            order_id = required["get_shipping"].order_id
            assert task.db.shipping[order_id].carrier in reply, task.task_id


def test_oracle_is_reproducible(all_tasks):
    """同一个种子必须生成完全相同的轨迹，否则训练数据无法复现。"""
    for task in all_tasks[:10]:
        assert build_oracle_trajectory(task) == build_oracle_trajectory(task)


def test_oracle_reply_variants_differ():
    """不同种子应该挑到不同的说法，否则「多套模板」形同虚设。"""
    task = next(t for t in generate_tasks("train", per_combo=2) if t.task_type is TaskType.SIMPLE_CALL)
    replies = {build_oracle_trajectory(task, seed=seed)[0].final_reply for seed in range(10)}
    assert len(replies) > 1
