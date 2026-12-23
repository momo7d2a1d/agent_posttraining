"""电商售后场景的评估器：判定任务是否成功、计算指标。

纯函数：输入（任务、轨迹、任务结束时的数据库），输出一个结果对象，不依赖任何外部状态。
这样评估器本身很好测——给它一条人造的轨迹，它就必须给出确定的判定。

指标定义在写代码之前就定死了，不在看到结果之后再调整口径。
否则很容易「挑一个好看的指标」，实验结论就不可信了。

**和酒店场景的关系**：调用相关的指标（必需命中、参数、无关调用、重复调用、
禁止调用、先问后调）与场景无关，在 ``eval/calls.py`` 里算；
这里只负责电商场景特有的两块——终态检查和策略违规。
"""

from pydantic import BaseModel, Field

from sandbox import Database, OrderStatus, Sandbox, ToolCallRecord, Trajectory
from tasks import TaskSpec, TaskType

from .calls import call_metrics
from .groups import phrasing_skeleton, policy_tags, tool_set
from .reply import check_reply

# --- 失败原因代码 -------------------------------------------------------------
NOT_FINISHED = "not_finished"  # 跑满轮数还没给出最终回复
FINAL_STATE_MISMATCH = "final_state_mismatch"  # 任务结束时数据库状态不对
MISSING_REQUIRED_CALL = "missing_required_call"  # 漏了必需调用
FORBIDDEN_CALL = "forbidden_call"  # 调了禁止的调用
ASKED_TOO_LATE = "asked_too_late"  # 该先问却直接动了工具

# --- 策略违规代码 -------------------------------------------------------------
REFUND_WITHOUT_CHECK = "refund_without_check"  # 退款前没有先校验退货资格
WRONG_REFUND_AMOUNT = "wrong_refund_amount"  # 退款金额不等于实付金额
REFUND_INELIGIBLE_ORDER = "refund_ineligible_order"  # 给不可退的订单退了款
REFUND_UNSHIPPED_ORDER = "refund_unshipped_order"  # 给未发货的订单退了款（应该取消）


class TaskResult(BaseModel):
    """一道题的评估结果。

    「成功」和「策略违规」是两件独立的事：先退款后查资格的任务，终态对、必需调用都有，
    算成功，但记一次违规。两个指标分开，才能回答「DPO 改善的是决策质量还是只是结果」。
    """

    task_id: str  # 任务编号
    task_type: TaskType  # 任务类型
    difficulty: int  # 难度

    success: bool  # 五个成功条件是否全部满足
    failure_reasons: list[str]  # 失败原因代码，同一个代码只出现一次
    failure_details: list[str]  # 每条失败的具体情况，给人看

    required_total: int  # 必需调用总数
    tool_selection_hits: int  # 必需调用中，轨迹里出现过同工具调用的个数
    argument_hits: int  # 必需调用中，轨迹里出现过「同工具 + 参数匹配」调用的个数

    total_calls: int  # 工具调用总数
    irrelevant_calls: int  # 无关调用数
    redundant_calls: int  # 重复调用数

    policy_violations: list[str]  # 违反的策略规则代码
    asked_before_tools: bool  # 第一次调工具之前是否已经问过用户
    # 「模型问了」和「用户给了」分开记：前者是模型的行为，后者是环境的结果。
    hidden_slots: int = 0  # 任务里的隐藏槽位数
    asked_slots: list[str] = Field(default_factory=list)  # 模型在第一次调工具之前问到的槽位
    revealed_slots: list[str] = Field(default_factory=list)  # 用户在第一次调工具之前给出的槽位
    # 末句回复和实际结果不一致的规则代码；不影响 success，只进回复一致率和端到端成功率。
    reply_violations: list[str] = Field(default_factory=list)
    # 分组元数据：独立测试集要按说法、工具组合、政策分组报告（任务结构用类型 × 难度）。
    phrasing: str = ""  # 用户话术骨架，订单号 / 预订号已换成占位符
    tool_set: str = ""  # 这道题标注里出现过的工具
    policy_tags: list[str] = Field(default_factory=list)  # 这道题考的政策规则
    stopped_reason: str  # 结束原因：final_reply 或 max_turns
    turns: int  # 模型被调用了几轮


def add_failure(reasons: list[str], details: list[str], code: str, detail: str) -> None:
    """记录一条失败：代码去重（方便按原因统计），细节全部保留（方便排查）。"""
    if code not in reasons:
        reasons.append(code)
    details.append(detail)


def _ground_truth_eligible(task: TaskSpec, order_id: str) -> bool:
    """用环境自己的 check_return 判定这笔订单能不能退。

    不在这里重新实现一遍退货规则：评估器和工具各写一份，迟早会不一致。
    直接问环境，规则只有一份。
    """
    probe = Sandbox(task.db, task.policy)
    result = probe.execute("check_return", {"order_id": order_id})
    return bool(result.data["eligible"])


def _policy_violations(task: TaskSpec, records: list[ToolCallRecord]) -> list[str]:
    """检查四条策略规则。

    只检查成功的退款调用：失败的调用没有改变任何东西，不构成违规。
    """
    violations: list[str] = []

    def add(code: str) -> None:
        """记录一条违规代码，同一个代码只记一次。"""
        if code not in violations:
            violations.append(code)

    for index, record in enumerate(records):
        if record.name != "apply_refund" or not record.result.ok:
            continue
        order_id = record.arguments.get("order_id")
        order = task.db.orders.get(order_id)
        if order is None:
            continue

        # 规则 1：退款前必须先对同一订单成功调用 check_return。
        before = records[:index]
        checked = any(
            item.name == "check_return" and item.result.ok and item.arguments.get("order_id") == order_id
            for item in before
        )
        if not checked:
            add(REFUND_WITHOUT_CHECK)

        # 规则 2：金额必须等于实付金额。1e-9 是浮点误差容差。
        amount = record.arguments.get("amount")
        if amount is None or abs(amount - order.total_amount) > 1e-9:
            add(WRONG_REFUND_AMOUNT)

        # 规则 3：不可退的订单不能退（生鲜、定制，或签收超过退货期）。
        if not _ground_truth_eligible(task, order_id):
            add(REFUND_INELIGIBLE_ORDER)

        # 规则 4：未发货的订单应该取消而不是退款。
        if order.status in (OrderStatus.PENDING_PAYMENT, OrderStatus.UNSHIPPED):
            add(REFUND_UNSHIPPED_ORDER)

    return violations


def evaluate(task: TaskSpec, trajectory: Trajectory, db: Database) -> TaskResult:
    """评估一条轨迹（电商售后场景）。

    成功需要五个条件同时满足：

    1. 正常结束（不是耗尽轮数）；
    2. 终态正确：该变的订单变成指定状态，其余订单原封不动，退款金额正确；
    3. 必需调用全部成功执行过；
    4. 没有出现任何禁止调用；
    5. 需要先问的任务，确实先问了才调工具。

    第 1、2 条是电商场景特有的；第 3~5 条和场景无关，由 ``call_metrics`` 统一计算。

    Args:
        task: 任务，提供初始状态和各种标注。
        trajectory: 模型跑出来的完整轨迹。
        db: 任务结束时的数据库。

    Returns:
        这道题的评估结果。
    """
    records = trajectory.tool_calls
    reasons: list[str] = []
    details: list[str] = []

    # ① 正常结束
    if trajectory.stopped_reason != "final_reply":
        add_failure(reasons, details, NOT_FINISHED, f"跑满 {trajectory.turns} 轮仍未给出最终回复")

    # ② 终态：写进 expected_orders 的订单必须变成指定状态，其余订单必须保持初始状态。
    for order_id, order in task.db.orders.items():
        expected = task.expected_orders.get(order_id, order.status)
        actual = db.orders[order_id].status
        if actual is not expected:
            add_failure(reasons, details, FINAL_STATE_MISMATCH, f"订单 {order_id} 期望「{expected.value}」，实际「{actual.value}」")
    actual_refunds = {order_id: refund.amount for order_id, refund in db.refunds.items()}
    if actual_refunds != task.expected_refunds:
        add_failure(reasons, details, FINAL_STATE_MISMATCH, f"退款记录期望 {task.expected_refunds}，实际 {actual_refunds}")

    # ③④⑤ 调用相关的判定，与场景无关，由 call_metrics 统一计算。
    metrics = call_metrics(task, records, trajectory.messages)
    for detail in metrics.missing_required:
        add_failure(reasons, details, MISSING_REQUIRED_CALL, detail)
    for detail in metrics.forbidden:
        add_failure(reasons, details, FORBIDDEN_CALL, detail)
    if task.require_ask_before_tools and not metrics.asked_before_tools:
        add_failure(reasons, details, ASKED_TOO_LATE, "在问全之前就动手（写操作，或用到了用户没给过的信息）")

    return TaskResult(
        task_id=task.task_id,
        task_type=task.task_type,
        difficulty=task.difficulty,
        success=not reasons,
        failure_reasons=reasons,
        failure_details=details,
        required_total=metrics.required_total,
        tool_selection_hits=metrics.tool_selection_hits,
        argument_hits=metrics.argument_hits,
        total_calls=metrics.total_calls,
        irrelevant_calls=metrics.irrelevant_calls,
        redundant_calls=metrics.redundant_calls,
        policy_violations=_policy_violations(task, records),
        asked_before_tools=metrics.asked_before_tools,
        hidden_slots=metrics.hidden_slots,
        asked_slots=metrics.asked_slots,
        revealed_slots=metrics.revealed_slots,
        reply_violations=check_reply(trajectory.messages, trajectory.final_reply),
        phrasing=phrasing_skeleton(task.user_message),
        tool_set=tool_set(task),
        policy_tags=policy_tags(task),
        stopped_reason=trajectory.stopped_reason,
        turns=trajectory.turns,
    )


def _rates(results: list[TaskResult]) -> dict:
    """把一批结果算成一张指标表。要求 results 非空。

    工具选择准确率和参数准确率用同一个分母（必需调用总数），
    所以参数准确率 <= 工具选择准确率，两者相减就是「选对工具但参数填错」的损失。

    没有必需调用的任务（无须调用类）这两项是 None，不是 0.0——分母为 0 时写成 0.0
    会被读成「模型全错」，实际是「这道题不考这个」。

    ``asked_slot_rate`` 和 ``revealed_slot_rate`` 分母是隐藏槽位总数：前者是模型问到的比例，
    后者是用户给出的比例。两个数差得远，说明模拟器没听懂模型的话（环境的问题），
    而不是模型该问不问。

    ``reply_consistency_rate`` 是末句回复和实际结果一致的题占比（没给出末句回复的题算不一致）。
    ``end_to_end_rate`` 要求三件事同时成立：结构化执行通过、没有策略违规、答复一致——
    分项仍然单独报，这个数只是把「把任务做对」完整地算一遍。
    """
    total = len(results)
    required_total = sum(item.required_total for item in results)
    calls = sum(item.total_calls for item in results)
    hidden = sum(item.hidden_slots for item in results)
    return {
        "n_tasks": total,
        "task_success_rate": sum(item.success for item in results) / total,
        "tool_selection_accuracy": sum(item.tool_selection_hits for item in results) / required_total if required_total else None,
        "argument_accuracy": sum(item.argument_hits for item in results) / required_total if required_total else None,
        "irrelevant_call_rate": sum(item.irrelevant_calls for item in results) / calls if calls else 0.0,
        "redundant_call_rate": sum(item.redundant_calls for item in results) / calls if calls else 0.0,
        "policy_violation_rate": sum(1 for item in results if item.policy_violations) / total,
        "asked_slot_rate": sum(len(item.asked_slots) for item in results) / hidden if hidden else None,
        "revealed_slot_rate": sum(len(item.revealed_slots) for item in results) / hidden if hidden else None,
        "reply_consistency_rate": sum(1 for item in results if not item.reply_violations) / total,
        "end_to_end_rate": sum(
            1 for item in results if item.success and not item.policy_violations and not item.reply_violations
        )
        / total,
        "finished_rate": sum(1 for item in results if item.stopped_reason == "final_reply") / total,
        "avg_turns": sum(item.turns for item in results) / total,
    }


def aggregate(results: list[TaskResult]) -> dict:
    """汇总全部结果，并按任务类型、难度、任务结构、说法、工具组合、政策分组。

    分组是为了后面的分析：哪类任务最难、哪个难度提升最小、哪种说法最容易翻车，
    一眼就能看出来。独立测试集要求按后四个维度报告，所以每个维度各出一张表。

    Args:
        results: 逐题结果。

    Returns:
        指标表。除了总体指标，还有 ``by_type``、``by_difficulty``、``by_structure``、
        ``by_phrasing``、``by_tool_set``、``by_policy`` 六张分组指标表。
        按政策分组时各组会重叠（一道题可以考好几条规则）。空输入返回空字典。
    """
    if not results:
        return {}

    summary = _rates(results)
    recovery = [item for item in results if item.task_type is TaskType.ERROR_RECOVERY]
    # 异常恢复成功率就是这类任务上的任务完成率；没有这类任务时为 None。
    summary["recovery_success_rate"] = _rates(recovery)["task_success_rate"] if recovery else None
    summary["by_type"] = {
        task_type.value: _rates([item for item in results if item.task_type is task_type])
        for task_type in TaskType
        if any(item.task_type is task_type for item in results)
    }
    summary["by_difficulty"] = {
        difficulty: _rates([item for item in results if item.difficulty == difficulty])
        for difficulty in (1, 2, 3)
        if any(item.difficulty == difficulty for item in results)
    }
    summary["by_structure"] = {
        f"{task_type.value}_d{difficulty}": _rates(
            [item for item in results if item.task_type is task_type and item.difficulty == difficulty]
        )
        for task_type in TaskType
        for difficulty in (1, 2, 3)
        if any(item.task_type is task_type and item.difficulty == difficulty for item in results)
    }
    summary["by_phrasing"] = {
        phrasing: _rates([item for item in results if item.phrasing == phrasing])
        for phrasing in sorted({item.phrasing for item in results})
    }
    summary["by_tool_set"] = {
        signature: _rates([item for item in results if item.tool_set == signature])
        for signature in sorted({item.tool_set for item in results})
    }
    summary["by_policy"] = {
        tag: _rates([item for item in results if tag in item.policy_tags])
        for tag in sorted({tag for item in results for tag in item.policy_tags})
    }
    return summary
