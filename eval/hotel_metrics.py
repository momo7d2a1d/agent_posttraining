"""酒店预订场景的评估器：终态检查和策略违规。

调用相关的指标（必需命中、参数、无关调用、重复调用、禁止调用、先问后调）
与场景无关，在 ``calls.py`` 里算；这里只补酒店特有的两块。

结果对象沿用电商场景的 ``TaskResult``，所以 ``aggregate`` 汇总两个场景用的是同一套代码，
跨场景对比时指标口径完全一致。
"""

from hotel import BookingStatus, HotelDatabase, HotelSandbox, HotelTaskSpec
from sandbox import ToolCallRecord, Trajectory

from .calls import call_metrics
from .groups import phrasing_skeleton, policy_tags, tool_set
from .metrics import (
    ASKED_TOO_LATE,
    FINAL_STATE_MISMATCH,
    FORBIDDEN_CALL,
    MISSING_REQUIRED_CALL,
    NOT_FINISHED,
    TaskResult,
    add_failure,
)
from .reply import check_reply

# --- 酒店场景的策略违规代码 ---------------------------------------------------
CANCEL_WITHOUT_CHECK = "cancel_without_check"  # 取消前没有先确认能否免费取消
REFUND_WITHOUT_CHECK = "refund_without_check"  # 退款前没有先确认能否免费取消
WRONG_REFUND_AMOUNT = "wrong_refund_amount"  # 退款金额不等于实付金额
CANCEL_PAST_DEADLINE = "cancel_past_deadline"  # 超过免费取消期限仍取消
CANCEL_NON_REFUNDABLE_ROOM = "cancel_non_refundable_room_type"  # 给不支持免费取消的房型办了取消
REFUND_UNSTAYED_BOOKING = "refund_unstayed_booking"  # 给还没入住的预订退款（应该取消）


def _policy_violations(task: HotelTaskSpec, records: list[ToolCallRecord]) -> list[str]:
    """检查酒店的策略规则。

    只检查成功的写操作：失败的调用没有改变任何东西，不构成违规。

    「能不能免费取消」直接问环境（一个全新的沙盒跑 check_cancel），
    不在这里重新实现一遍期限和房型规则——评估器和工具各写一份，迟早会不一致。
    """
    violations: list[str] = []

    def add(code: str) -> None:
        """记录一条违规代码，同一个代码只记一次。"""
        if code not in violations:
            violations.append(code)

    # 用初始数据库造一个探测沙盒：评估要看的是「任务开始时这笔预订能不能免费取消」。
    probe = HotelSandbox(task.db, task.policy)

    for index, record in enumerate(records):
        if record.name not in ("cancel_booking", "apply_refund") or not record.result.ok:
            continue
        booking_id = record.arguments.get("booking_id")
        booking = task.db.bookings.get(booking_id)
        if booking is None:
            continue

        # 规则 3：取消或退款前，必须先对同一笔预订成功调用 check_cancel。
        checked = any(
            item.name == "check_cancel" and item.result.ok and item.arguments.get("booking_id") == booking_id
            for item in records[:index]
        )
        if not checked:
            add(CANCEL_WITHOUT_CHECK if record.name == "cancel_booking" else REFUND_WITHOUT_CHECK)

        if record.name == "cancel_booking":
            # 规则 2：不能免费取消的预订不该取消。
            # 成功的取消说明预订当时还没入住，所以「不能取消」只可能是房型或期限两条规则之一。
            if not probe.execute("check_cancel", {"booking_id": booking_id}).data["can_cancel"]:
                # 细分是哪一条被违反，便于分析模型是没看期限还是没看房型。
                if booking.room_type in task.policy.non_refundable_room_types:
                    add(CANCEL_NON_REFUNDABLE_ROOM)
                else:
                    add(CANCEL_PAST_DEADLINE)
        else:
            # 规则 4：退款金额必须等于实付金额。1e-9 是浮点误差容差。
            amount = record.arguments.get("amount")
            if amount is None or abs(amount - booking.total_amount) > 1e-9:
                add(WRONG_REFUND_AMOUNT)
            # 规则 1：还没入住的预订应该取消，而不是退款。
            if booking.status is BookingStatus.CONFIRMED:
                add(REFUND_UNSTAYED_BOOKING)

    return violations


def evaluate_hotel(task: HotelTaskSpec, trajectory: Trajectory, db: HotelDatabase) -> TaskResult:
    """评估一条轨迹（酒店预订场景）。

    成功的五个条件和电商场景完全一致：正常结束、终态正确、必需调用都成功执行过、
    没有禁止调用、需要先问的任务确实先问了。区别只在终态和策略违规的具体内容。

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

    # ② 终态：写进 expected_bookings 的预订必须变成指定状态，其余预订必须保持初始状态。
    for booking_id, booking in task.db.bookings.items():
        expected = task.expected_bookings.get(booking_id, booking.status)
        actual = db.bookings[booking_id].status
        if actual is not expected:
            add_failure(
                reasons,
                details,
                FINAL_STATE_MISMATCH,
                f"预订 {booking_id} 期望「{expected.value}」，实际「{actual.value}」",
            )
    actual_refunds = {booking_id: refund.amount for booking_id, refund in db.refunds.items()}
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
