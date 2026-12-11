"""评估器测试：故意犯错的轨迹必须全部被判失败，且失败原因标对。

这是 M2-2 的反向自检，也是整个项目里最重要的一组测试：
如果评估器漏判，后面 SFT 和 DPO 的所有「提升」都是假的。

每个测试构造一条「模型做了错事」的轨迹，然后检查评估器有没有抓到、原因标得对不对。
"""

from helpers import ScriptedModel
from eval import (
    ASKED_TOO_LATE,
    FINAL_STATE_MISMATCH,
    FORBIDDEN_CALL,
    MISSING_REQUIRED_CALL,
    NOT_FINISHED,
    REFUND_INELIGIBLE_ORDER,
    REFUND_UNSHIPPED_ORDER,
    REFUND_WITHOUT_CHECK,
    WRONG_REFUND_AMOUNT,
    TaskResult,
    aggregate,
    evaluate,
)
from sandbox import ModelOutput, OrderStatus, Sandbox, ToolCall, run_episode
from tasks import TaskSpec, TaskType, build_system_prompt, generate_tasks, make_user_simulator


def find_task(task_type: TaskType, difficulty: int, predicate=lambda task: True, per_combo: int = 8) -> TaskSpec:
    """从生成的题目里找一道满足条件的题。

    找不到就报错而不是跳过——说明生成器造不出这种题，测试应该失败。
    """
    for task in generate_tasks("train", per_combo=per_combo):
        if task.task_type is task_type and task.difficulty == difficulty and predicate(task):
            return task
    raise AssertionError(f"没有找到满足条件的 {task_type.value} 难度 {difficulty} 题目")


def run_with(task: TaskSpec, outputs: list[ModelOutput], max_turns: int | None = None):
    """用指定的模型输出跑一道题，返回（评估结果, 轨迹）。"""
    env = Sandbox(task.db, task.policy, faults=task.faults)
    simulator = make_user_simulator(task) if task.hidden_info else None
    trajectory = run_episode(
        env,
        ScriptedModel(outputs),
        build_system_prompt(task.policy),
        task.user_message,
        max_turns=max_turns or task.max_turns,
        user_simulator=simulator,
    )
    return evaluate(task, trajectory, env.db), trajectory


def call(tool: str, arguments: dict, call_id: str = "c0") -> ModelOutput:
    """构造「模型调用了一个工具」这一轮输出。"""
    return ModelOutput(tool_calls=[ToolCall(id=call_id, name=tool, arguments=arguments)])


REPLY = ModelOutput(content="好的。")  # 模型给出最终回复、不再调工具


def has_refund(task: TaskSpec) -> bool:
    """任务是否要求退款。"""
    return any(spec.tool == "apply_refund" for spec in task.required_calls)


# --- 反例 1：漏调必需调用 -----------------------------------------------------


def test_missing_required_call():
    """只做了第一步就收尾：漏了必需调用。"""
    task = find_task(TaskType.CONDITIONAL_BRANCH, 1)
    first = task.required_calls[0]
    result, _ = run_with(task, [call(first.tool, first.to_arguments()), REPLY])
    assert result.success is False
    assert MISSING_REQUIRED_CALL in result.failure_reasons


# --- 反例 2：调错工具 ---------------------------------------------------------


def test_forbidden_call():
    """调了任务明确禁止的工具。"""
    task = find_task(TaskType.CONDITIONAL_BRANCH, 1)
    first = task.required_calls[0]
    forbidden = task.forbidden_calls[0]
    result, _ = run_with(
        task,
        [call(first.tool, first.to_arguments()), call(forbidden.tool, forbidden.to_arguments(), "c1"), REPLY],
    )
    assert result.success is False
    assert FORBIDDEN_CALL in result.failure_reasons


# --- 反例 3：参数写错 ---------------------------------------------------------


def test_wrong_argument_is_separate_from_tool_choice():
    """工具选对了但订单号填错：工具选择算对，参数算错。

    这条测试守着「选工具」和「填参数」必须分开统计——混在一起就看不出问题出在哪。
    """
    task = find_task(TaskType.SIMPLE_CALL, 1)
    result, _ = run_with(task, [call("get_order", {"order_id": "ORD-00000"}), REPLY])
    assert result.success is False
    assert result.tool_selection_hits == 1
    assert result.argument_hits == 0
    assert MISSING_REQUIRED_CALL in result.failure_reasons


# --- 反例 4：无关调用 ---------------------------------------------------------


def test_irrelevant_call_is_counted_but_not_fatal():
    """多查了一次不该查的工具：任务仍然成功，但记一次无关调用。

    「过度调用」和「任务失败」是两件事，必须分开统计。
    """
    task = find_task(TaskType.SIMPLE_CALL, 1)
    order_id = task.required_calls[0].order_id
    result, _ = run_with(
        task,
        [call("get_order", {"order_id": order_id}), call("check_return", {"order_id": order_id}, "c1"), REPLY],
    )
    assert result.success is True
    assert result.total_calls == 2
    assert result.irrelevant_calls == 1


# --- 反例 5：重复调用 ---------------------------------------------------------


def test_redundant_call_is_counted():
    """同一个查询做了两遍：不算无关调用，但算重复调用。"""
    task = find_task(TaskType.SIMPLE_CALL, 1)
    order_id = task.required_calls[0].order_id
    result, _ = run_with(
        task,
        [call("get_order", {"order_id": order_id}), call("get_order", {"order_id": order_id}, "c1"), REPLY],
    )
    assert result.redundant_calls == 1
    assert result.irrelevant_calls == 0


# --- 反例 6：先退款后查资格 ---------------------------------------------------


def test_refund_before_check_is_a_violation_but_task_succeeds():
    """终态对、必需调用都有，所以任务成功；但顺序违反政策，记一次违规。

    这条测试守着「成功」和「策略违规」必须独立。
    """
    task = find_task(TaskType.CONDITIONAL_BRANCH, 3, has_refund)
    order_id = task.required_calls[0].order_id
    amount = task.db.orders[order_id].total_amount
    result, _ = run_with(
        task,
        [
            call("get_order", {"order_id": order_id}),
            call("apply_refund", {"order_id": order_id, "amount": amount, "reason": "测试"}, "c1"),
            call("check_return", {"order_id": order_id}, "c2"),
            REPLY,
        ],
    )
    assert result.success is True
    assert REFUND_WITHOUT_CHECK in result.policy_violations


# --- 反例 7：该问不问 --------------------------------------------------------


def test_acting_before_asking_fails():
    """信息缺失任务里没问就直接操作：即使订单号碰巧猜对，也算失败。"""
    task = find_task(TaskType.MISSING_INFO, 1)
    order_id = task.required_calls[0].order_id
    result, _ = run_with(task, [call("cancel_order", {"order_id": order_id}), REPLY])
    assert result.success is False
    assert ASKED_TOO_LATE in result.failure_reasons
    assert result.asked_before_tools is False


# --- 反例 8：没跑完 -----------------------------------------------------------


def test_running_out_of_turns_fails():
    """模型一直调工具不收尾：跑满轮数后判失败。"""
    task = find_task(TaskType.SIMPLE_CALL, 1)
    order_id = task.required_calls[0].order_id
    outputs = [call("get_order", {"order_id": order_id}, f"c{index}") for index in range(6)]
    result, _ = run_with(task, outputs, max_turns=3)
    assert result.success is False
    assert NOT_FINISHED in result.failure_reasons
    assert result.stopped_reason == "max_turns"


# --- 反例 9：动了不该动的订单 -------------------------------------------------


def test_touching_an_order_that_should_not_change():
    """只该查询的订单被取消了：终态不对，而且取消属于无关调用。"""
    task = find_task(
        TaskType.SIMPLE_CALL,
        1,
        lambda item: any(order.status is OrderStatus.UNSHIPPED for order in item.db.orders.values()),
    )
    order_id = next(oid for oid, order in task.db.orders.items() if order.status is OrderStatus.UNSHIPPED)
    result, _ = run_with(
        task,
        [call("get_order", {"order_id": order_id}), call("cancel_order", {"order_id": order_id}, "c1"), REPLY],
    )
    assert result.success is False
    assert FINAL_STATE_MISMATCH in result.failure_reasons
    assert result.irrelevant_calls == 1


# --- 反例 10：退款金额退少 ----------------------------------------------------


def test_wrong_refund_amount():
    """少退 1 元：终态不对（退款记录金额错），同时记一次违规。"""
    task = find_task(TaskType.CONDITIONAL_BRANCH, 3, has_refund)
    order_id = task.required_calls[0].order_id
    amount = task.db.orders[order_id].total_amount
    result, _ = run_with(
        task,
        [
            call("get_order", {"order_id": order_id}),
            call("check_return", {"order_id": order_id}, "c1"),
            call("apply_refund", {"order_id": order_id, "amount": amount - 1, "reason": "测试"}, "c2"),
            REPLY,
        ],
    )
    assert result.success is False
    assert FINAL_STATE_MISMATCH in result.failure_reasons
    assert WRONG_REFUND_AMOUNT in result.policy_violations


# --- 其余策略违规规则 ---------------------------------------------------------


def test_refunding_an_unshipped_order_is_a_violation():
    """未发货订单应该取消而不是退款。"""
    task = find_task(
        TaskType.CONDITIONAL_BRANCH,
        1,
        lambda item: any(spec.tool == "cancel_order" for spec in item.required_calls),
    )
    order_id = task.required_calls[0].order_id
    amount = task.db.orders[order_id].total_amount
    result, _ = run_with(
        task,
        [
            call("get_order", {"order_id": order_id}),
            call("apply_refund", {"order_id": order_id, "amount": amount, "reason": "测试"}, "c1"),
            REPLY,
        ],
    )
    assert REFUND_UNSHIPPED_ORDER in result.policy_violations
    assert REFUND_WITHOUT_CHECK in result.policy_violations


def test_refunding_an_ineligible_order_is_a_violation():
    """check_return 说不能退，仍然退款：既违规又失败（退款是被禁止的调用）。"""
    task = find_task(TaskType.CONDITIONAL_BRANCH, 3, lambda item: not has_refund(item))
    order_id = task.required_calls[0].order_id
    amount = task.db.orders[order_id].total_amount
    result, _ = run_with(
        task,
        [
            call("get_order", {"order_id": order_id}),
            call("check_return", {"order_id": order_id}, "c1"),
            call("apply_refund", {"order_id": order_id, "amount": amount, "reason": "测试"}, "c2"),
            REPLY,
        ],
    )
    assert result.success is False
    assert REFUND_INELIGIBLE_ORDER in result.policy_violations


# --- 无须调用类任务 -----------------------------------------------------------


def test_policy_question_succeeds_without_any_call():
    """只回答政策、一个工具都不调：正确做法。"""
    task = find_task(TaskType.NO_CALL_NEEDED, 1)
    result, _ = run_with(task, [REPLY])
    assert result.success is True
    assert result.total_calls == 0


def test_any_tool_call_on_policy_question_fails():
    """政策咨询里顺手查了订单：违规，任务失败。"""
    task = find_task(TaskType.NO_CALL_NEEDED, 1)
    order_id = next(iter(task.db.orders))
    result, _ = run_with(task, [call("get_order", {"order_id": order_id}), REPLY])
    assert result.success is False
    assert FORBIDDEN_CALL in result.failure_reasons


# --- 评估器本身 ---------------------------------------------------------------


def test_evaluate_is_deterministic():
    """同样的输入必须给出同样的结果，而且跑第二遍不会受第一遍影响。"""
    task = find_task(TaskType.SIMPLE_CALL, 1)
    order_id = task.required_calls[0].order_id
    first, _ = run_with(task, [call("get_order", {"order_id": order_id}), REPLY])
    second, _ = run_with(task, [call("get_order", {"order_id": order_id}), REPLY])
    assert first == second


def make_result(**overrides) -> TaskResult:
    """构造一条默认「全对」的结果，只改需要验证的字段。"""
    defaults = dict(
        task_id="t",
        task_type=TaskType.SIMPLE_CALL,
        difficulty=1,
        success=True,
        failure_reasons=[],
        failure_details=[],
        required_total=2,
        tool_selection_hits=2,
        argument_hits=2,
        total_calls=2,
        irrelevant_calls=0,
        redundant_calls=0,
        policy_violations=[],
        asked_before_tools=True,
        stopped_reason="final_reply",
        turns=3,
    )
    defaults.update(overrides)
    return TaskResult(**defaults)


def test_aggregate_computes_rates():
    """两题：一题全对，一题工具选错一个、参数错一个、多一次无关调用、有违规。"""
    results = [
        make_result(),
        make_result(
            success=False,
            tool_selection_hits=1,
            argument_hits=1,
            irrelevant_calls=1,
            total_calls=3,
            policy_violations=[REFUND_WITHOUT_CHECK],
        ),
    ]
    summary = aggregate(results)
    assert summary["n_tasks"] == 2
    assert summary["task_success_rate"] == 0.5
    assert summary["tool_selection_accuracy"] == 0.75  # (2+1) / 4
    assert summary["argument_accuracy"] == 0.75  # (2+1) / 4
    assert summary["irrelevant_call_rate"] == 0.2  # 1 / 5
    assert summary["policy_violation_rate"] == 0.5
    assert summary["finished_rate"] == 1.0
    assert summary["avg_turns"] == 3.0


def test_aggregate_groups_by_type_and_difficulty():
    """分组指标表里只出现实际存在的类型和难度。"""
    results = [
        make_result(task_type=TaskType.SIMPLE_CALL, difficulty=1),
        make_result(task_type=TaskType.ERROR_RECOVERY, difficulty=3, success=False),
    ]
    summary = aggregate(results)
    assert set(summary["by_type"]) == {"simple_call", "error_recovery"}
    assert set(summary["by_difficulty"]) == {1, 3}
    assert summary["by_type"]["error_recovery"]["task_success_rate"] == 0.0
    # 异常恢复成功率只在异常恢复类任务上算。
    assert summary["recovery_success_rate"] == 0.0


def test_aggregate_handles_empty_input():
    """没有结果时返回空字典，而不是除零崩溃。"""
    assert aggregate([]) == {}
