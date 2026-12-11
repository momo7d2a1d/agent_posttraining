"""任务定义测试：验证 TaskSpec 的默认值、字段校验、序列化，以及 CallSpec 的参数还原。"""

import pytest
from pydantic import ValidationError

from sandbox import OrderStatus
from tasks import CallSpec, TaskSpec, generate_tasks
from tasks.spec import DEFAULT_REFUND_REASON


@pytest.fixture
def task() -> TaskSpec:
    """随便取一道生成好的题作为测试对象。"""
    return generate_tasks("train", per_combo=1)[0]


def test_optional_fields_have_defaults(task):
    """没写的字段必须有合理的默认值，否则每造一道题都要填一堆用不上的字段。"""
    assert task.policy.return_window_days == 7
    assert task.faults == []
    assert task.hidden_info == []
    assert task.require_ask_before_tools is False
    assert task.optional_calls == []
    assert task.forbidden_calls == []
    assert task.expected_failed_calls == []
    assert task.expected_orders == {}
    assert task.expected_refunds == {}
    assert task.max_turns == 8


def test_difficulty_is_limited_to_1_to_3(task):
    """难度只能是 1、2、3。写错会在造题时就报错，而不是等到评测才暴露。"""
    data = task.model_dump()
    for bad_difficulty in (0, 4):
        data["difficulty"] = bad_difficulty
        with pytest.raises(ValidationError):
            TaskSpec.model_validate(data)


def test_json_round_trip(task):
    """任务必须能完整地存成 JSON 再读回来，题目才能落盘、才能复现。"""
    restored = TaskSpec.model_validate_json(task.model_dump_json())
    assert restored == task


def test_call_spec_to_arguments_with_order_id():
    """只指定订单号时，还原出来的参数就只有订单号。"""
    spec = CallSpec(tool="get_order", order_id="ORD-10001")
    assert spec.to_arguments() == {"order_id": "ORD-10001"}


def test_call_spec_to_arguments_with_amount():
    """指定了金额说明这是退款调用，reason 用占位值填充（评估不检查它）。"""
    spec = CallSpec(tool="apply_refund", order_id="ORD-10001", amount=299.0)
    assert spec.to_arguments() == {
        "order_id": "ORD-10001",
        "amount": 299.0,
        "reason": DEFAULT_REFUND_REASON,
    }


def test_call_spec_without_constraints():
    """订单号和金额都留空，表示「这个工具的任何调用都算」——用于无须调用类任务的禁令。"""
    spec = CallSpec(tool="cancel_order")
    assert spec.to_arguments() == {}


def test_expected_orders_use_order_status():
    """期望终态里的状态必须是 OrderStatus 枚举，不能是随便一个字符串。"""
    tasks = generate_tasks("train", per_combo=2)
    tasks_with_expectations = [task for task in tasks if task.expected_orders]
    assert tasks_with_expectations
    for task in tasks_with_expectations:
        for status in task.expected_orders.values():
            assert isinstance(status, OrderStatus)
