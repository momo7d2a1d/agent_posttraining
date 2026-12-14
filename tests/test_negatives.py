"""负样本构造测试：验证 8 类算子的形状和适用条件。

「造出来的动作确实更差」由评估器判定，那部分在 test_build.py；
这里只验证消息格式合法、算子在不该适用的时候不硬造。
"""

import json
import random

from datagen.negatives import (
    HARD_NEGATIVES,
    duplicate_call,
    extract_turns,
    give_up_on_error,
    guess_order_id,
    random_negative,
    wrong_argument,
    wrong_tool,
)
from tasks import TaskType, generate_tasks
from tasks.oracle import build_oracle_trajectory


def turns_of(task):
    """返回一道题的标准答案轨迹里的全部决策点。"""
    trajectory, _ = build_oracle_trajectory(task)
    return extract_turns(trajectory.messages)


def test_every_negative_type_is_registered():
    """8 类算子一个不少。"""
    assert set(HARD_NEGATIVES) == {
        "wrong_tool",
        "wrong_argument",
        "duplicate_call",
        "reorder",
        "policy_violation",
        "guess_order_id",
        "give_up_on_error",
        "early_stop",
    }


def test_extract_turns_covers_the_whole_trajectory():
    """决策点按顺序编号，而且拼起来正好是原轨迹。"""
    task = generate_tasks("train", per_combo=1)[0]
    trajectory, _ = build_oracle_trajectory(task)
    turns = extract_turns(trajectory.messages)

    assistant_count = sum(1 for message in trajectory.messages if message["role"] == "assistant")
    assert len(turns) == assistant_count
    assert [turn.ordinal for turn in turns] == list(range(assistant_count))
    for turn in turns:
        assert turn.prompt + [turn.action] + turn.later == trajectory.messages


def test_negatives_differ_from_the_correct_action():
    """负样本必须和正确动作不同，否则这个偏好对没有信息量。"""
    for task in generate_tasks("train", per_combo=2):
        for turn in turns_of(task):
            for name, operator in HARD_NEGATIVES.items():
                rejected = operator(task, turn)
                if rejected is not None:
                    assert rejected != turn.action, f"{task.task_id} 第 {turn.ordinal} 轮 {name}"


def test_negatives_are_valid_assistant_messages():
    """负样本必须是合法消息：要么有工具调用，要么有文字，参数是合法 JSON。"""
    for task in generate_tasks("train", per_combo=2):
        for turn in turns_of(task):
            for name, operator in HARD_NEGATIVES.items():
                rejected = operator(task, turn)
                if rejected is None:
                    continue
                assert rejected["role"] == "assistant"
                assert rejected.get("tool_calls") or rejected.get("content"), f"{name} 造出了空消息"
                for call in rejected.get("tool_calls") or []:
                    json.loads(call["function"]["arguments"])


def test_wrong_tool_keeps_arguments_valid():
    """错工具只换工具名，参数要补齐成合法的——否则错的是格式，不是选择。"""
    for task in generate_tasks("train", per_combo=2):
        for turn in turns_of(task):
            rejected = wrong_tool(task, turn)
            if rejected is None:
                continue
            call = rejected["tool_calls"][0]
            correct = turn.action["tool_calls"][0]
            assert call["function"]["name"] != correct["function"]["name"]
            arguments = json.loads(call["function"]["arguments"])
            # 换成的工具需要的参数必须都在。
            assert "order_id" in arguments
            if call["function"]["name"] == "apply_refund":
                assert "amount" in arguments and "reason" in arguments


def test_wrong_argument_keeps_the_tool():
    """错参数只改参数值，工具名不变。"""
    for task in generate_tasks("train", per_combo=2):
        for turn in turns_of(task):
            rejected = wrong_argument(task, turn)
            if rejected is None:
                continue
            assert rejected["tool_calls"][0]["function"]["name"] == turn.action["tool_calls"][0]["function"]["name"]
            assert rejected["tool_calls"][0]["function"]["arguments"] != turn.action["tool_calls"][0]["function"]["arguments"]


def test_duplicate_call_needs_a_previous_call():
    """第一轮没有上一个调用可重复，所以不适用。"""
    for task in generate_tasks("train", per_combo=2):
        first_turn = turns_of(task)[0]
        if not first_turn.prompt or all(m["role"] != "assistant" for m in first_turn.prompt):
            assert duplicate_call(task, first_turn) is None


def test_guess_order_id_only_for_missing_info_tasks():
    """只有「必须先问」的任务才会出现该问不问。"""
    for task in generate_tasks("train", per_combo=2):
        if task.require_ask_before_tools:
            continue
        for turn in turns_of(task):
            assert guess_order_id(task, turn) is None


def test_give_up_on_error_needs_a_failed_tool_result():
    """只有上一条消息是工具报错时，「放弃」才适用。"""
    for task in generate_tasks("train", per_combo=2):
        for turn in turns_of(task):
            rejected = give_up_on_error(task, turn)
            if rejected is None:
                continue
            last = turn.prompt[-1]
            assert last["role"] == "tool"
            assert '"error"' in last["content"]


def test_random_negative_always_returns_a_tool_call():
    """随机负样本在任何决策点都能生成。"""
    rng = random.Random(0)
    for task in generate_tasks("train", per_combo=1):
        for turn in turns_of(task):
            rejected = random_negative(task, turn, rng)
            assert rejected["tool_calls"]


def test_random_negative_never_uses_a_real_order_id():
    """随机负样本的订单号必须落在所有真实划分的号段之外。

    号段重叠的话，造出来的「假订单号」可能恰好是评测集里的真订单——
    一轮审核在 dpo_random 里发现过 3 例。
    """
    rng = random.Random(0)
    for task in generate_tasks("eval", per_combo=1):
        for turn in turns_of(task):
            rejected = random_negative(task, turn, rng)
            arguments = json.loads(rejected["tool_calls"][0]["function"]["arguments"])
            order_id = arguments["order_id"]
            assert order_id not in task.db.orders
            assert not 10000 <= int(order_id.split("-")[1]) <= 39999, order_id
