"""末句回复一致性测试。

这个指标补的是「结构化执行约束通过率」看不见的那一半：工具调对了、终态也对，
末句却说「查询失败，这笔订单不存在」。所以正反例都要有——既要有「该判不一致」的，
也要有「看着像但其实正当」的（比如异常恢复题里那句「第一次失败，重试后成功」）。
"""

import json

from helpers import ScriptedModel

from eval import TaskResult, aggregate, evaluate
from eval.reply import (
    NO_FINAL_REPLY,
    REPLY_CLAIMS_UNDONE,
    REPLY_DENIES_DONE,
    REPLY_ENTITY_MISMATCH,
    check_reply,
)
from sandbox import ModelOutput, Sandbox, ToolCall, run_episode
from tasks import TaskType, build_system_prompt, generate_tasks, make_user_simulator

ORDER_ID = "ORD-20001"


def conversation(*messages: dict) -> list[dict]:
    """一条最小对话：系统提示词、用户诉求，后面跟着模型和工具的消息。"""
    return [{"role": "system", "content": "你是售后客服。"}, {"role": "user", "content": f"帮我取消订单 {ORDER_ID}。"}, *messages]


def write_call(call_id: str, name: str, arguments: dict) -> dict:
    """模型发起一次工具调用。"""
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}}
        ],
    }


def tool_result(call_id: str, name: str, payload: dict) -> dict:
    """工具返回结果。带 ``error`` 字段的表示这次调用失败了。"""
    return {"role": "tool", "name": name, "tool_call_id": call_id, "content": json.dumps(payload, ensure_ascii=False)}


def cancelled(call_id: str = "c1", order_id: str = ORDER_ID) -> list[dict]:
    """一次成功的取消。"""
    return [
        write_call(call_id, "cancel_order", {"order_id": order_id}),
        tool_result(call_id, "cancel_order", {"order_id": order_id, "status": "已取消", "message": "取消成功"}),
    ]


def refunded(amount: float, call_id: str = "c1", order_id: str = ORDER_ID) -> list[dict]:
    """一次成功的退款。"""
    return [
        write_call(call_id, "apply_refund", {"order_id": order_id, "amount": amount}),
        tool_result(call_id, "apply_refund", {"order_id": order_id, "refund": {"amount": amount}}),
    ]


# --- 规则 1：否认已完成 -------------------------------------------------------


def test_matching_reply_is_consistent():
    assert check_reply(conversation(*cancelled()), f"订单 {ORDER_ID} 已取消。") == []


def test_denying_a_completed_write_is_inconsistent():
    messages = conversation(*cancelled())
    assert check_reply(messages, "完全不知道，我没有处理任何事。") == [REPLY_DENIES_DONE]
    assert check_reply(messages, "查询失败，这笔订单不存在。") == [REPLY_DENIES_DONE]
    assert check_reply(messages, "抱歉，该订单无法取消。") == [REPLY_DENIES_DONE]


def test_retry_story_is_not_a_denial():
    """异常恢复题里「第一次失败，重试后成功」是正当回复——否认只认明确说法，不认裸的「失败」。"""
    messages = conversation(
        write_call("c1", "cancel_order", {"order_id": ORDER_ID}),
        tool_result("c1", "cancel_order", {"error": {"code": "TEMPORARY_FAILURE", "message": "系统繁忙，请稍后重试。"}}),
        *cancelled(call_id="c2"),
    )
    assert check_reply(messages, f"第一次调用失败，重试后订单 {ORDER_ID} 已取消。") == []


# --- 规则 2：声称没做的 -------------------------------------------------------


def test_claiming_a_write_that_never_happened_is_inconsistent():
    assert check_reply(conversation(), f"已为您取消订单 {ORDER_ID}。") == [REPLY_CLAIMS_UNDONE]


def test_policy_answer_is_not_a_claim():
    """政策回答里说「可以直接取消」不是声称已经取消；「无法取消」也不是。"""
    assert check_reply(conversation(), "未发货的订单可以直接取消；签收后 7 天内可以申请退款。") == []
    assert check_reply(conversation(), "该订单已发货，无法取消。") == []


def test_failed_write_does_not_count_as_done():
    """写操作失败了，回复却说退款成功——算声称没做的事。"""
    messages = conversation(
        write_call("c1", "apply_refund", {"order_id": ORDER_ID, "amount": 299.0}),
        tool_result("c1", "apply_refund", {"error": {"code": "X", "message": "失败"}}),
    )
    assert check_reply(messages, "已为您退款 299 元。") == [REPLY_CLAIMS_UNDONE]


# --- 规则 3：实体对不上 -------------------------------------------------------


def test_unknown_order_id_in_the_reply_is_inconsistent():
    assert check_reply(conversation(*cancelled()), "订单 ORD-99999 已取消。") == [REPLY_ENTITY_MISMATCH]


def test_format_example_is_not_a_claim():
    """「请提供订单编号（例如 ORD-10001）」是在举格式例子，不算编造订单号。"""
    assert check_reply(conversation(), "我需要您提供具体的订单编号（例如 ORD-10001）才能查询并处理。") == []


def test_order_id_from_the_user_message_is_known():
    """用户消息里出现过的订单号，回复里再提不算编造。"""
    assert check_reply(conversation(), f"订单 {ORDER_ID} 已签收，可以申请退款。") == []


def test_wrong_refund_amount_is_inconsistent():
    messages = conversation(*refunded(299.0))
    assert check_reply(messages, "已为您退款 199 元。") == [REPLY_ENTITY_MISMATCH]
    assert check_reply(messages, "已为您退款 ¥299.00。") == []
    assert check_reply(messages, "已为您退款 299 元。") == []


def test_policy_numbers_are_not_amounts():
    """「签收后 7 天内」里的 7 不能当成金额。"""
    messages = conversation(*refunded(299.0))
    assert check_reply(messages, "已为您退款 299 元，签收后 7 天内的订单都可以申请退货。") == []


# --- 没给出末句回复 -----------------------------------------------------------


def test_missing_final_reply_is_a_violation():
    assert check_reply(conversation(), None) == [NO_FINAL_REPLY]


# --- 汇总指标 -----------------------------------------------------------------


def make_result(**overrides) -> TaskResult:
    defaults = dict(
        task_id="t",
        task_type=TaskType.SIMPLE_CALL,
        difficulty=1,
        success=True,
        failure_reasons=[],
        failure_details=[],
        required_total=0,
        tool_selection_hits=0,
        argument_hits=0,
        total_calls=0,
        irrelevant_calls=0,
        redundant_calls=0,
        policy_violations=[],
        asked_before_tools=True,
        stopped_reason="final_reply",
        turns=1,
    )
    defaults.update(overrides)
    return TaskResult(**defaults)


def test_end_to_end_rate_requires_all_three():
    """端到端成功要求三件事同时成立：执行通过、没有违规、答复一致。"""
    results = [
        make_result(),
        make_result(reply_violations=[REPLY_DENIES_DONE]),
        make_result(policy_violations=["refund_without_check"]),
        make_result(success=False),
    ]
    summary = aggregate(results)
    assert summary["reply_consistency_rate"] == 0.75
    assert summary["end_to_end_rate"] == 0.25


# --- 评估器接线 ---------------------------------------------------------------


def test_evaluator_records_reply_violations_without_changing_success():
    """工具全调对、终态也对，末句却说没做成：任务仍算成功，但记一条回复违规。"""
    task = next(
        task
        for task in generate_tasks("train", per_combo=4)
        if task.task_type is TaskType.MISSING_INFO and task.difficulty == 1
    )
    env = Sandbox(task.db, task.policy, faults=task.faults)
    trajectory = run_episode(
        env,
        ScriptedModel(
            [
                ModelOutput(content="请问您的订单号是多少？"),
                ModelOutput(tool_calls=[ToolCall(id="c0", name="cancel_order", arguments={"order_id": task.hidden_info[0].value})]),
                ModelOutput(content="完全不知道，我没有处理任何事。"),
            ]
        ),
        build_system_prompt(task.policy),
        task.user_message,
        max_turns=task.max_turns,
        user_simulator=make_user_simulator(task),
    )

    result = evaluate(task, trajectory, env.db)
    assert result.success is True
    assert result.reply_violations == [REPLY_DENIES_DONE]


def test_later_failed_refund_does_not_override_amount_in_a_previous_turn():
    messages = conversation(
        *refunded(299, call_id="call_0"),
        write_call("call_0", "apply_refund", {"order_id": ORDER_ID, "amount": 88}),
        tool_result("call_0", "apply_refund", {"error": {"code": "ALREADY_REFUNDED"}}),
    )
    assert check_reply(messages, "退款成功，金额为299元。") == []
    assert check_reply(messages, "退款成功，金额为88元。") == [REPLY_ENTITY_MISMATCH]
