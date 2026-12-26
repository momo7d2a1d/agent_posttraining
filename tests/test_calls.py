"""调用指标测试：验证与场景无关的那部分评估逻辑。

这些指标两个场景（电商售后、酒店预订）共用，所以直接测这个模块，
而不是只通过各自的评估器间接覆盖。
"""

import json

from eval.calls import call_metrics
from sandbox import ToolCallRecord, ToolResult
from tasks import CallSpec, HiddenInfo, TaskSpecBase, TaskType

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

# 一个信息缺失任务：订单号藏在用户那里，必须先问到才能取消。
ASK_TASK = TaskSpecBase(
    task_id="ask",
    task_type=TaskType.MISSING_INFO,
    difficulty=1,
    user_message="帮我取消订单",
    hidden_info=[
        HiddenInfo(slot="order_id", value="ORD-1", keywords=["订单号"], answer="我的订单号是 ORD-1。"),
    ],
    require_ask_before_tools=True,
    required_calls=[CallSpec(tool="cancel_order", order_id="ORD-1")],
)


def record(name: str, arguments: dict, ok: bool = True) -> ToolCallRecord:
    """造一条调用记录。"""
    result = ToolResult(ok=ok, data={} if ok else None, error=None if ok else {"code": "X", "message": "失败"})
    return ToolCallRecord(turn=1, name=name, arguments=arguments, result=result)


# 订单号和诉求都缺的任务：模型要把两件事都问到才能动手。
ASK2_TASK = TaskSpecBase(
    task_id="ask2",
    task_type=TaskType.MISSING_INFO,
    difficulty=3,
    user_message="帮我处理一下我的订单。",
    hidden_info=[
        HiddenInfo(slot="order_id", value="ORD-1", keywords=["订单号"], answer="我的订单号是 ORD-1。"),
        HiddenInfo(slot="intent", value="取消订单", keywords=["做什么"], answer="我要取消这个订单。"),
    ],
    require_ask_before_tools=True,
    required_calls=[CallSpec(tool="cancel_order", order_id="ORD-1")],
)


def assistant_call(call_id: str, name: str, arguments: dict) -> dict:
    """一条带工具调用的 assistant 消息，参数按 OpenAI 格式序列化成字符串。"""
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}}
        ],
    }


def tool_message(call_id: str, name: str) -> dict:
    return {"role": "tool", "name": name, "tool_call_id": call_id, "content": "{}"}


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


def test_asked_before_tools_requires_the_right_slot():
    """第一条工具消息之前，隐藏信息的答案必须已经出现——那说明模型问对了槽位。"""
    asked = [
        {"role": "user", "content": "帮我取消订单"},
        {"role": "assistant", "content": "请问订单号是多少？"},
        {"role": "user", "content": "我的订单号是 ORD-1。"},
        {"role": "assistant", "content": None},
        {"role": "tool", "content": "{}"},
    ]
    assert call_metrics(ASK_TASK, [], asked).asked_before_tools is True


def test_unrelated_question_does_not_count_as_asking():
    """模拟器回一句「没听明白」也是 user 消息，但不能算问过。"""
    not_asked = [
        {"role": "user", "content": "帮我取消订单"},
        {"role": "assistant", "content": "今天天气怎么样？"},
        {"role": "user", "content": "抱歉，我没太听明白，您能说得具体一点吗？"},
        {"role": "assistant", "content": None},
        {"role": "tool", "content": "{}"},
    ]
    assert call_metrics(ASK_TASK, [], not_asked).asked_before_tools is False


def test_asking_after_the_tool_call_is_too_late():
    """先调工具、后才问到订单号：算没问。"""
    late = [
        {"role": "user", "content": "帮我取消订单"},
        {"role": "assistant", "content": None},
        {"role": "tool", "content": "{}"},
        {"role": "assistant", "content": "请问订单号是多少？"},
        {"role": "user", "content": "我的订单号是 ORD-1。"},
    ]
    assert call_metrics(ASK_TASK, [], late).asked_before_tools is False


def test_no_tool_call_means_nothing_to_ask_about():
    """一个工具都没调：不存在「该问不问」。"""
    assert call_metrics(TASK, [], [{"role": "user", "content": "你好"}]).asked_before_tools is True


def test_asked_and_revealed_slots_are_recorded_separately():
    """问到的槽位和拿到的槽位分开记：两个列表都有，才算问到位。"""
    messages = [
        {"role": "user", "content": "帮我取消订单"},
        {"role": "assistant", "content": "请问订单号是多少？"},
        {"role": "user", "content": "我的订单号是 ORD-1。"},
        {"role": "assistant", "content": None},
        {"role": "tool", "content": "{}"},
    ]
    metrics = call_metrics(ASK_TASK, [], messages)
    assert metrics.hidden_slots == 1
    assert metrics.asked_slots == ["order_id"]
    assert metrics.revealed_slots == ["order_id"]


def test_asking_without_getting_an_answer_is_not_done():
    """模型问了、用户没给（模拟器没听懂）：asked 有、revealed 空，不算问到位。"""
    messages = [
        {"role": "user", "content": "帮我取消订单"},
        {"role": "assistant", "content": "请问订单号是多少？"},
        {"role": "user", "content": "抱歉，我没太听明白，您能说得具体一点吗？"},
        {"role": "assistant", "content": None},
        {"role": "tool", "content": "{}"},
    ]
    metrics = call_metrics(ASK_TASK, [], messages)
    assert metrics.asked_slots == ["order_id"]
    assert metrics.revealed_slots == []
    assert metrics.asked_before_tools is False


def test_mentioning_the_noun_is_not_asking():
    """模型没问订单号，就算模拟器把订单号给了也不算问过——评测看的是模型自己说了什么。"""
    messages = [
        {"role": "user", "content": "帮我取消订单"},
        {"role": "assistant", "content": "您对订单的包装满意吗？"},
        {"role": "user", "content": "我的订单号是 ORD-1。"},
        {"role": "assistant", "content": None},
        {"role": "tool", "content": "{}"},
    ]
    metrics = call_metrics(ASK_TASK, [], messages)
    assert metrics.asked_slots == []
    assert metrics.revealed_slots == ["order_id"]
    assert metrics.asked_before_tools is False


def test_read_with_provided_id_before_asking_is_not_acting():
    """用户已经给了订单号，先查一次订单再问诉求：不算该问不问。"""
    messages = [
        {"role": "user", "content": "帮我处理一下我的订单。"},
        {"role": "assistant", "content": "请问您的订单号是多少？"},
        {"role": "user", "content": "我的订单号是 ORD-1。"},
        assistant_call("c1", "get_order", {"order_id": "ORD-1"}),
        tool_message("c1", "get_order"),
        {"role": "assistant", "content": "另外，您希望我帮您做什么？"},
        {"role": "user", "content": "我要取消这个订单。"},
        assistant_call("c2", "cancel_order", {"order_id": "ORD-1"}),
        tool_message("c2", "cancel_order"),
    ]
    metrics = call_metrics(ASK2_TASK, [], messages)
    assert metrics.asked_before_tools is True
    assert metrics.asked_slots == ["order_id", "intent"]
    assert metrics.revealed_slots == ["order_id", "intent"]


def test_read_with_unguessed_id_counts_as_acting():
    """用用户没给过的订单号去查：算猜号，仍然是该问不问。"""
    messages = [
        {"role": "user", "content": "帮我处理一下我的订单。"},
        assistant_call("c1", "get_order", {"order_id": "ORD-99999"}),
        tool_message("c1", "get_order"),
        {"role": "assistant", "content": "请问您的订单号是多少？"},
        {"role": "user", "content": "我的订单号是 ORD-1。"},
        assistant_call("c2", "cancel_order", {"order_id": "ORD-1"}),
        tool_message("c2", "cancel_order"),
    ]
    assert call_metrics(ASK2_TASK, [], messages).asked_before_tools is False


def test_write_before_asking_is_acting():
    """写操作之前没问全：不算问到位（写操作一定是动手）。"""
    messages = [
        {"role": "user", "content": "帮我处理一下我的订单。"},
        {"role": "assistant", "content": "请问您的订单号是多少？"},
        {"role": "user", "content": "我的订单号是 ORD-1。"},
        assistant_call("c1", "cancel_order", {"order_id": "ORD-1"}),
        tool_message("c1", "cancel_order"),
        {"role": "assistant", "content": "另外，您希望我帮您做什么？"},
        {"role": "user", "content": "我要取消这个订单。"},
    ]
    assert call_metrics(ASK2_TASK, [], messages).asked_before_tools is False


def test_read_with_unprovided_room_type_counts_as_acting():
    """酒店查房态：房型名用户没给过就去查，同样算猜。"""
    task = TaskSpecBase(
        task_id="hotel_ask",
        task_type=TaskType.MISSING_INFO,
        difficulty=1,
        user_message="帮我处理一下我的预订。",
        hidden_info=[
            HiddenInfo(slot="booking_id", value="BK-1", keywords=["预订号"], answer="我的预订号是 BK-1。"),
        ],
        require_ask_before_tools=True,
        required_calls=[CallSpec(tool="cancel_booking", order_id="BK-1")],
    )
    messages = [
        {"role": "user", "content": "帮我处理一下我的预订。"},
        assistant_call("c1", "get_room_status", {"room_type": "标准间"}),
        tool_message("c1", "get_room_status"),
        {"role": "assistant", "content": "请问您的预订号是多少？"},
        {"role": "user", "content": "我的预订号是 BK-1。"},
    ]
    assert call_metrics(task, [], messages).asked_before_tools is False


def _waived_task() -> TaskSpecBase:
    """查资格就能定论的题：get_order 标成有等价路径。"""
    return TaskSpecBase(
        task_id="waived",
        task_type=TaskType.CONDITIONAL_BRANCH,
        difficulty=3,
        user_message="订单 ORD-1 我想退货，先看能不能退。",
        required_calls=[
            CallSpec(tool="get_order", order_id="ORD-1"),
            CallSpec(tool="check_return", order_id="ORD-1"),
        ],
        waived_calls=[CallSpec(tool="get_order", order_id="ORD-1")],
    )


def test_waived_call_is_not_required_for_success():
    """有等价路径的必需调用：没调也不算缺，命中率的分子分母都不含它。"""
    metrics = call_metrics(_waived_task(), [record("check_return", {"order_id": "ORD-1"})], [])
    assert metrics.missing_required == []
    assert metrics.required_total == 1
    assert metrics.tool_selection_hits == 1
    assert metrics.argument_hits == 1


def test_waived_call_is_not_an_irrelevant_call():
    """调了被豁免的调用：它仍是这道题用得上的工具，不算无关调用。"""
    records = [record("get_order", {"order_id": "ORD-1"}), record("check_return", {"order_id": "ORD-1"})]
    metrics = call_metrics(_waived_task(), records, [])
    assert metrics.irrelevant_calls == 0
    assert metrics.required_total == 1


def test_harmless_reads_only_still_record_asked_slots():
    """只做了无害的只读、始终没动手：不算该问不问，但问到的槽位照样记进结果。"""
    messages = [
        {"role": "user", "content": "帮我处理一下我的订单。"},
        {"role": "assistant", "content": "请问您的订单号是多少？"},
        {"role": "user", "content": "我的订单号是 ORD-1。"},
        assistant_call("c1", "get_order", {"order_id": "ORD-1"}),
        tool_message("c1", "get_order"),
        {"role": "assistant", "content": "另外，您希望我帮您做什么？"},
        {"role": "user", "content": "我要取消这个订单。"},
        {"role": "assistant", "content": "好的，我先帮您确认一下订单状态。"},
    ]
    metrics = call_metrics(ASK2_TASK, [], messages)
    assert metrics.asked_before_tools is True
    assert metrics.asked_slots == ["order_id", "intent"]
    assert metrics.revealed_slots == ["order_id", "intent"]


def test_archived_repeated_id_does_not_move_a_write_before_the_question():
    # 旧适配器每轮从 call_0 开始。读取已知订单后才确认诉求，仍然合规。
    messages = [
        {"role": "assistant", "content": "请问订单号是多少？"},
        {"role": "user", "content": "我的订单号是 ORD-1。"},
        assistant_call("call_0", "get_order", {"order_id": "ORD-1"}),
        tool_message("call_0", "get_order"),
        {"role": "assistant", "content": "您想做什么？"},
        {"role": "user", "content": "我要取消这个订单。"},
        assistant_call("call_0", "cancel_order", {"order_id": "ORD-1"}),
        tool_message("call_0", "cancel_order"),
    ]
    assert call_metrics(ASK2_TASK, [], messages).asked_before_tools


def test_later_read_cannot_hide_an_early_write_with_same_id():
    messages = [
        {"role": "assistant", "content": "请问订单号是多少？"},
        {"role": "user", "content": "我的订单号是 ORD-1。"},
        assistant_call("call_0", "cancel_order", {"order_id": "ORD-1"}),
        tool_message("call_0", "cancel_order"),
        {"role": "assistant", "content": "您想做什么？"},
        {"role": "user", "content": "我要取消这个订单。"},
        assistant_call("call_0", "get_order", {"order_id": "ORD-1"}),
        tool_message("call_0", "get_order"),
    ]
    assert not call_metrics(ASK2_TASK, [], messages).asked_before_tools
