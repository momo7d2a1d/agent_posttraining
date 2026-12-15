"""分组元数据测试：说法骨架、工具组合、政策标签，以及汇总里的六张分组表。

独立测试集要按说法、任务结构、工具组合、政策四个维度报告，所以这四张表都得有、
而且分出来的组不能错——政策标签是从标注推出来的，推错了分组就误导人。
"""

from eval import TaskResult, aggregate
from eval.groups import phrasing_skeleton, policy_tags, tool_set
from sandbox import ErrorCode, Fault
from tasks import CallSpec, TaskSpecBase, TaskType, generate_tasks


def make_task(**overrides) -> TaskSpecBase:
    defaults = dict(
        task_id="t",
        task_type=TaskType.SIMPLE_CALL,
        difficulty=1,
        user_message="帮我查一下订单 ORD-20001 的状态。",
    )
    defaults.update(overrides)
    return TaskSpecBase(**defaults)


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


# --- 说法骨架 -----------------------------------------------------------------


def test_phrasing_skeleton_replaces_ids():
    assert phrasing_skeleton("帮我查一下订单 ORD-20001 的状态。") == "帮我查一下订单 <编号> 的状态。"
    assert phrasing_skeleton("帮我取消预订 BK-20001。") == "帮我取消预订 <编号>。"
    assert phrasing_skeleton("七天无理由退货是什么意思？") == "七天无理由退货是什么意思？"


# --- 工具组合 -----------------------------------------------------------------


def test_tool_set_lists_every_annotated_tool():
    """必需、可选、禁止、预期失败四类都算，按名字排序。"""
    task = make_task(
        required_calls=[CallSpec(tool="get_order", order_id="ORD-1")],
        optional_calls=[CallSpec(tool="get_shipping", order_id="ORD-1")],
        forbidden_calls=[CallSpec(tool="cancel_order", order_id="ORD-1")],
        expected_failed_calls=[CallSpec(tool="get_order", order_id="ORD-1")],
    )
    assert tool_set(task) == "cancel_order+get_order+get_shipping"


def test_tool_set_without_annotations():
    assert tool_set(make_task(required_calls=[])) == "无"


# --- 政策标签 -----------------------------------------------------------------


def test_policy_tags_come_from_the_annotations():
    task = make_task(
        require_ask_before_tools=True,
        faults=[Fault(tool="apply_refund", call_index=1, code=ErrorCode.TEMPORARY_FAILURE, message="系统繁忙")],
        required_calls=[
            CallSpec(tool="check_return", order_id="ORD-1"),
            CallSpec(tool="apply_refund", order_id="ORD-1", amount=99.0),
        ],
        forbidden_calls=[CallSpec(tool="cancel_order", order_id="ORD-1")],
    )
    assert policy_tags(task) == [
        "ask_before_tools",
        "retry_after_failure",
        "forbidden_action",
        "check_before_write",
        "exact_amount",
    ]


def test_blanket_ban_is_not_a_forbidden_action():
    """无须调用类任务把五个工具全禁了，但那不是「某个实体上禁止某个动作」，不该算 forbidden_action。"""
    task = make_task(
        required_calls=[],
        forbidden_calls=[CallSpec(tool=tool) for tool in ("get_order", "cancel_order", "apply_refund")],
    )
    assert policy_tags(task) == ["no_tool_for_policy"]


def test_query_only_task_has_no_policy_tags():
    """只查不写的任务不考任何政策规则。"""
    assert policy_tags(make_task(required_calls=[CallSpec(tool="get_order", order_id="ORD-1")])) == []


def test_real_tasks_cover_every_policy_tag():
    """真实生成的评测题里六种标签都要出现，否则按政策分组会缺一格。"""
    tags = {tag for task in generate_tasks("eval", per_combo=3) for tag in policy_tags(task)}
    assert tags == {
        "ask_before_tools",
        "retry_after_failure",
        "no_tool_for_policy",
        "forbidden_action",
        "check_before_write",
        "exact_amount",
    }


# --- 汇总的分组表 -------------------------------------------------------------


def test_aggregate_groups_by_four_dimensions():
    results = [
        make_result(phrasing="说法 A", tool_set="get_order", policy_tags=["ask_before_tools"]),
        make_result(
            phrasing="说法 B",
            tool_set="get_order",
            policy_tags=["retry_after_failure"],
            success=False,
            task_type=TaskType.ERROR_RECOVERY,
        ),
    ]
    summary = aggregate(results)

    assert set(summary["by_structure"]) == {"simple_call_d1", "error_recovery_d1"}
    assert set(summary["by_phrasing"]) == {"说法 A", "说法 B"}
    assert set(summary["by_tool_set"]) == {"get_order"}
    assert set(summary["by_policy"]) == {"ask_before_tools", "retry_after_failure"}

    assert summary["by_phrasing"]["说法 A"]["task_success_rate"] == 1.0
    assert summary["by_phrasing"]["说法 B"]["task_success_rate"] == 0.0
    assert summary["by_structure"]["error_recovery_d1"]["n_tasks"] == 1
    # 按政策分组时各组重叠：一道题可以考好几条规则。
    assert summary["by_policy"]["ask_before_tools"]["n_tasks"] == 1
