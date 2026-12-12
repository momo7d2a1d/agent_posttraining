"""调用指标测试：验证与场景无关的那部分评估逻辑。

这些指标两个场景（电商售后、酒店预订）共用，所以直接测这个模块，
而不是只通过各自的评估器间接覆盖。
"""

from eval.calls import call_metrics
from sandbox import ToolCallRecord, ToolResult
from tasks import CallSpec, TaskSpecBase, TaskType

# 一个最小任务：必须查订单、可以查物流、绝不能取消。
TASK = TaskSpecBase(
    task_id="t",
    task_type=TaskType.SIMPLE_CALL,
    difficulty=1,
    user_message="帮我查一下订单 ORD-1",
    required_calls=[CallSpec(tool="get_order", order_id="ORD-1")],
    optional_calls=[CallSpec(tool="get_shipping", order_id="ORD-1")],
    forbidden_calls=[CallSpec(tool="cancel_order")],
)


def record(name: str, arguments: dict, ok: bool = True) -> ToolCallRecord:
    """造一条调用记录。"""
    result = ToolResult(ok=ok, data={} if ok else None, error=None if ok else {"code": "X", "message": "失败"})
    return ToolCallRecord(turn=1, name=name, arguments=arguments, result=result)


def test_correct_call_hits_everything():
    """工具对、参数对、调用成功：两个命中都算，缺少列表为空。"""
    metrics = call_metrics(TASK, [record("get_order", {"order_id": "ORD-1"})], [])
    assert metrics.tool_selection_hits == 1
    assert metrics.argument_hits == 1
    assert metrics.missing_required == []


def test_wrong_argument_counts_as_tool_hit_only():
    """工具选对但订单号填错：工具选择算对，参数不算。"""
    metrics = call_metrics(TASK, [record("get_order", {"order_id": "ORD-2"})], [])
    assert metrics.tool_selection_hits == 1
    assert metrics.argument_hits == 0
    assert len(metrics.missing_required) == 1


def test_failed_call_does_not_satisfy_required():
    """调对了但失败了：命中数照算，但必需调用没被满足。"""
    metrics = call_metrics(TASK, [record("get_order", {"order_id": "ORD-1"}, ok=False)], [])
    assert metrics.tool_selection_hits == 1
    assert metrics.argument_hits == 1
    assert len(metrics.missing_required) == 1


def test_irrelevant_call_is_counted():
    """调了任务不需要的工具：算一次无关调用。"""
    records = [record("get_order", {"order_id": "ORD-1"}), record("check_return", {"order_id": "ORD-1"})]
    assert call_metrics(TASK, records, []).irrelevant_calls == 1


def test_optional_call_is_not_irrelevant():
    """可选调用不算无关调用。"""
    records = [record("get_order", {"order_id": "ORD-1"}), record("get_shipping", {"order_id": "ORD-1"})]
    assert call_metrics(TASK, records, []).irrelevant_calls == 0


def test_redundant_call_is_counted():
    """同一个查询做两遍：第二次算重复调用。"""
    records = [record("get_order", {"order_id": "ORD-1"}), record("get_order", {"order_id": "ORD-1"})]
    assert call_metrics(TASK, records, []).redundant_calls == 1


def test_failed_retry_is_not_redundant():
    """失败之后的重试是恢复，不算重复。"""
    records = [record("get_order", {"order_id": "ORD-1"}, ok=False), record("get_order", {"order_id": "ORD-1"})]
    assert call_metrics(TASK, records, []).redundant_calls == 0


def test_forbidden_call_is_reported():
    """调了禁止的工具：记一条。"""
    metrics = call_metrics(TASK, [record("cancel_order", {"order_id": "ORD-1"})], [])
    assert len(metrics.forbidden) == 1


def test_asked_before_tools():
    """第一条工具消息之前有两条 user 消息，说明模型先问过。"""
    with_ask = [
        {"role": "system", "content": ""},
        {"role": "user", "content": "帮我取消订单"},
        {"role": "assistant", "content": "请问订单号？"},
        {"role": "user", "content": "ORD-1"},
        {"role": "assistant", "content": None},
        {"role": "tool", "content": "{}"},
    ]
    assert call_metrics(TASK, [], with_ask).asked_before_tools is True

    without_ask = [with_ask[0], with_ask[1], with_ask[4], with_ask[5]]
    assert call_metrics(TASK, [], without_ask).asked_before_tools is False


def test_no_tool_call_means_nothing_to_ask_about():
    """一个工具都没调：不存在「该问不问」。"""
    assert call_metrics(TASK, [], [{"role": "user", "content": "你好"}]).asked_before_tools is True
