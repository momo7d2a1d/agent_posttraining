"""评估器：判定任务是否成功、计算指标。

纯函数：输入（任务、轨迹、任务结束时的数据库），输出一个结果对象，不依赖任何外部状态。
这样评估器本身很好测——给它一条人造的轨迹，它就必须给出确定的判定。

指标定义在写代码之前就定死了，不在看到结果之后再调整口径。
否则很容易「挑一个好看的指标」，实验结论就不可信了。
"""

import json

from pydantic import BaseModel

from sandbox import Database, OrderStatus, Sandbox, ToolCallRecord, Trajectory
from tasks import TaskSpec, TaskType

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
    stopped_reason: str  # 结束原因：final_reply 或 max_turns
    turns: int  # 模型被调用了几轮


def _add(reasons: list[str], details: list[str], code: str, detail: str) -> None:
    """记录一条失败：代码去重（方便按原因统计），细节全部保留（方便排查）。"""
    if code not in reasons:
        reasons.append(code)
    details.append(detail)


def _asked_before_tools(trajectory: Trajectory) -> bool:
    """第一次工具调用之前，模型是否已经问过用户。

    怎么判断：用户模拟器回答时会追加一条 user 消息，而初始诉求只有一条。
    所以第一条 tool 消息之前如果出现两条及以上的 user 消息，就说明模型问过了。

    Returns:
        一个工具都没调时返回 True——不存在「该问不问」的问题。
    """
    messages = trajectory.messages
    first_tool = next((index for index, message in enumerate(messages) if message["role"] == "tool"), None)
    if first_tool is None:
        return True
    user_messages = [message for message in messages[:first_tool] if message["role"] == "user"]
    return len(user_messages) >= 2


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
    """评估一条轨迹。

    成功需要五个条件同时满足：

    1. 正常结束（不是耗尽轮数）；
    2. 终态正确：该变的订单变成指定状态，其余订单原封不动，退款金额正确；
    3. 必需调用全部发生；
    4. 没有出现任何禁止调用；
    5. 需要先问的任务，确实先问了才调工具。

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
        _add(reasons, details, NOT_FINISHED, f"跑满 {trajectory.turns} 轮仍未给出最终回复")

    # ② 终态：写进 expected_orders 的订单必须变成指定状态，其余订单必须保持初始状态。
    for order_id, order in task.db.orders.items():
        expected = task.expected_orders.get(order_id, order.status)
        actual = db.orders[order_id].status
        if actual is not expected:
            _add(reasons, details, FINAL_STATE_MISMATCH, f"订单 {order_id} 期望「{expected.value}」，实际「{actual.value}」")
    actual_refunds = {order_id: refund.amount for order_id, refund in db.refunds.items()}
    if actual_refunds != task.expected_refunds:
        _add(reasons, details, FINAL_STATE_MISMATCH, f"退款记录期望 {task.expected_refunds}，实际 {actual_refunds}")

    # ③ 必需调用。
    # 工具选择和参数分开统计，而且不论成败：模型选对了工具但订单号填错导致调用失败，
    # 工具选择这一项仍然应该算对——「选工具」和「填参数」是两件事，混在一起就看不出问题出在哪。
    # 但「任务成功」要求必需调用真的成功执行过：只调了一次、工具报错、然后就放弃，
    # 任务并没有完成（异常恢复类任务里这种情况很常见）。
    tool_hits = 0
    argument_hits = 0
    for spec in task.required_calls:
        if any(record.name == spec.tool for record in records):
            tool_hits += 1
        if any(spec.matches(record.name, record.arguments) for record in records):
            argument_hits += 1
        succeeded = any(spec.matches(record.name, record.arguments) and record.result.ok for record in records)
        if not succeeded:
            _add(reasons, details, MISSING_REQUIRED_CALL, f"缺少成功的必需调用 {spec.tool}（订单 {spec.order_id}）")

    # ④ 禁止调用
    for record in records:
        if any(spec.matches(record.name, record.arguments) for spec in task.forbidden_calls):
            _add(reasons, details, FORBIDDEN_CALL, f"出现了禁止的调用 {record.name}（参数 {record.arguments}）")

    # ⑤ 先问后调
    asked = _asked_before_tools(trajectory)
    if task.require_ask_before_tools and not asked:
        _add(reasons, details, ASKED_TOO_LATE, "在用户补充信息之前就调用了工具")

    # 无关调用：既不是必需、也不是可选、也不是预期内的失败。
    # 异常恢复任务里必要的重试属于预期失败，不能算成无关调用。
    known = task.required_calls + task.optional_calls + task.expected_failed_calls
    irrelevant = sum(1 for record in records if not any(spec.matches(record.name, record.arguments) for spec in known))

    # 重复调用：同一「工具 + 参数」成功调用多次时，第 2 次及以后都算。
    # 失败的重试不算重复——那是恢复，不是浪费。
    seen: set[tuple[str, str]] = set()
    redundant = 0
    for record in records:
        if not record.result.ok:
            continue
        key = (record.name, json.dumps(record.arguments, sort_keys=True, ensure_ascii=False))
        if key in seen:
            redundant += 1
        else:
            seen.add(key)

    return TaskResult(
        task_id=task.task_id,
        task_type=task.task_type,
        difficulty=task.difficulty,
        success=not reasons,
        failure_reasons=reasons,
        failure_details=details,
        required_total=len(task.required_calls),
        tool_selection_hits=tool_hits,
        argument_hits=argument_hits,
        total_calls=len(records),
        irrelevant_calls=irrelevant,
        redundant_calls=redundant,
        policy_violations=_policy_violations(task, records),
        asked_before_tools=asked,
        stopped_reason=trajectory.stopped_reason,
        turns=trajectory.turns,
    )


def _rates(results: list[TaskResult]) -> dict:
    """把一批结果算成一张指标表。要求 results 非空。

    工具选择准确率和参数准确率用同一个分母（必需调用总数），
    所以参数准确率 <= 工具选择准确率，两者相减就是「选对工具但参数填错」的损失。
    """
    total = len(results)
    required_total = sum(item.required_total for item in results)
    calls = sum(item.total_calls for item in results)
    return {
        "n_tasks": total,
        "task_success_rate": sum(item.success for item in results) / total,
        "tool_selection_accuracy": sum(item.tool_selection_hits for item in results) / required_total if required_total else 0.0,
        "argument_accuracy": sum(item.argument_hits for item in results) / required_total if required_total else 0.0,
        "irrelevant_call_rate": sum(item.irrelevant_calls for item in results) / calls if calls else 0.0,
        "redundant_call_rate": sum(item.redundant_calls for item in results) / calls if calls else 0.0,
        "policy_violation_rate": sum(1 for item in results if item.policy_violations) / total,
        "finished_rate": sum(1 for item in results if item.stopped_reason == "final_reply") / total,
        "avg_turns": sum(item.turns for item in results) / total,
    }


def aggregate(results: list[TaskResult]) -> dict:
    """汇总全部结果，并按任务类型、难度分组。

    分组是为了后面的分析：哪类任务最难、哪个难度提升最小，一眼就能看出来。

    Args:
        results: 逐题结果。

    Returns:
        指标表。除了总体指标，还有 ``by_type``、``by_difficulty`` 两个分组指标表。
        空输入返回空字典。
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
    return summary
