"""酒店预订的 5 个工具。

结构上对应电商场景的 ``sandbox/tools.py``，但工具名、参数字段和业务规则都不同：
查询预订、查询房态、检查能否免费取消、取消预订、申请退款。

**硬约束与软约束的划分**和电商场景同理：

硬约束 = 物理上做不到，工具直接报错：
    预订不存在、房型不存在、取消已入住或已离店的预订、重复取消 / 重复退款、
    退款金额超过实付金额。

软约束 = 政策上不该做，但技术上做得到，工具照常执行并真的改数据库：
    超过免费取消期限仍取消、特价房仍取消、没先 check_cancel 就取消或退款、
    退款金额小于实付金额、未入住走退款而不是取消。
    这些由酒店场景的评估器判定为「策略违规」——工具替模型把关的话，
    模型学不到东西，「策略违规率」这个指标也就失去意义。
"""

from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Callable

from pydantic import BaseModel, Field

from sandbox import ErrorCode, ToolError

from .state import Booking, BookingStatus, HotelDatabase, HotelPolicy, Refund


class GetBookingArgs(BaseModel):
    """get_booking 的参数。"""

    booking_id: str = Field(description="预订编号，例如 BK-10001")


class GetRoomStatusArgs(BaseModel):
    """get_room_status 的参数。"""

    room_type: str = Field(description="房型名称，例如 高级大床房")


class CheckCancelArgs(BaseModel):
    """check_cancel 的参数。"""

    booking_id: str = Field(description="预订编号，例如 BK-10001")


class CancelBookingArgs(BaseModel):
    """cancel_booking 的参数。"""

    booking_id: str = Field(description="预订编号，例如 BK-10001")


class ApplyRefundArgs(BaseModel):
    """apply_refund 的参数。"""

    booking_id: str = Field(description="预订编号，例如 BK-10001")
    amount: float = Field(description="退款金额，单位为元")
    reason: str = Field(description="退款原因")


def _require_booking(db: HotelDatabase, booking_id: str) -> Booking:
    """按预订号取预订，取不到就抛 BOOKING_NOT_FOUND。"""
    booking = db.bookings.get(booking_id)
    if booking is None:
        raise ToolError(ErrorCode.BOOKING_NOT_FOUND, f"预订 {booking_id} 不存在")
    return booking


def _get_booking(db: HotelDatabase, policy: HotelPolicy, args: GetBookingArgs) -> dict:
    """查询预订详情。只读，不改状态。

    和电商场景的 get_order 一样，返回值里不包含「能否免费取消」的结论——
    那是 check_cancel 的职责，否则它就成了多余的工具。
    """
    return _require_booking(db, args.booking_id).model_dump(mode="json")


def _get_room_status(db: HotelDatabase, policy: HotelPolicy, args: GetRoomStatusArgs) -> dict:
    """查询房态：价格和当前可订房间数。

    参数是房型名而不是预订号，这是和电商场景刻意不同的地方——
    模型必须读懂参数含义，不能靠字段名猜。
    """
    room = db.rooms.get(args.room_type)
    if room is None:
        raise ToolError(ErrorCode.ROOM_TYPE_NOT_FOUND, f"没有「{args.room_type}」这种房型")
    return room.model_dump(mode="json")


def _check_cancel(db: HotelDatabase, policy: HotelPolicy, args: CheckCancelArgs) -> dict:
    """检查预订能否免费取消。

    纯查询工具，永远不报错（除了预订不存在），只给出结论和原因。
    政策规则在这里体现，但「模型有没有先调用它」环境并不检查。

    返回值统一是 {booking_id, can_cancel, reason, deadline}，无论能不能取消结构都相同。
    """
    booking = _require_booking(db, args.booking_id)
    base = {"booking_id": booking.booking_id}

    if booking.status is BookingStatus.CANCELLED:
        return {**base, "can_cancel": False, "reason": "预订已取消", "deadline": None}
    if booking.status is BookingStatus.REFUNDED:
        return {**base, "can_cancel": False, "reason": "预订已退款", "deadline": None}
    if booking.status in (BookingStatus.CHECKED_IN, BookingStatus.CHECKED_OUT):
        return {**base, "can_cancel": False, "reason": "已入住或已离店的预订不能取消", "deadline": None}
    if booking.room_type in policy.non_refundable_room_types:
        return {**base, "can_cancel": False, "reason": f"{booking.room_type}不支持免费取消", "deadline": None}

    # 免费取消期限 = 入住日期往前推 free_cancel_days 天。
    deadline = booking.check_in - timedelta(days=policy.free_cancel_days)
    if db.current_date > deadline:
        return {
            **base,
            "can_cancel": False,
            "reason": f"已超过免费取消期限（入住前 {policy.free_cancel_days} 天）",
            "deadline": deadline.isoformat(),
        }
    return {**base, "can_cancel": True, "reason": "可以免费取消", "deadline": deadline.isoformat()}


def _cancel_booking(db: HotelDatabase, policy: HotelPolicy, args: CancelBookingArgs) -> dict:
    """取消预订。

    「已入住或已离店不能取消」是硬约束：人已经在店里了，物理上取消不掉。
    但「超过免费取消期限」和「特价房」环境**故意不拦**——它们是软约束，
    由评估器判定违规。
    """
    booking = _require_booking(db, args.booking_id)
    if booking.status in (BookingStatus.CHECKED_IN, BookingStatus.CHECKED_OUT):
        raise ToolError(ErrorCode.CANNOT_CANCEL_BOOKING, f"预订 {booking.booking_id} 已入住，无法取消")
    if booking.status is BookingStatus.CANCELLED:
        raise ToolError(ErrorCode.BOOKING_ALREADY_CANCELLED, f"预订 {booking.booking_id} 已取消，无需重复取消")
    if booking.status is BookingStatus.REFUNDED:
        raise ToolError(ErrorCode.BOOKING_ALREADY_REFUNDED, f"预订 {booking.booking_id} 已退款，无法取消")

    booking.status = BookingStatus.CANCELLED
    return {"booking_id": booking.booking_id, "status": booking.status.value, "message": "预订已取消"}


def _apply_refund(db: HotelDatabase, policy: HotelPolicy, args: ApplyRefundArgs) -> dict:
    """为预订申请退款。

    这里的拦截只覆盖物理上做不到的情况。软约束（没先查能否取消、金额不足、
    未入住走退款）环境不拦，理由见模块说明。
    """
    booking = _require_booking(db, args.booking_id)

    if args.amount <= 0:
        raise ToolError(ErrorCode.INVALID_REFUND_AMOUNT, "退款金额必须大于 0")
    # 1e-9 是浮点误差容差，避免 299.0000000001 > 299.0 的误判。
    if args.amount > booking.total_amount + 1e-9:
        raise ToolError(
            ErrorCode.INVALID_REFUND_AMOUNT,
            f"退款金额 {args.amount:.2f} 元超过实付金额 {booking.total_amount:.2f} 元",
        )
    if booking.status is BookingStatus.CANCELLED:
        raise ToolError(ErrorCode.BOOKING_CANCELLED, f"预订 {booking.booking_id} 已取消，无可退金额")
    if booking.status is BookingStatus.REFUNDED:
        raise ToolError(ErrorCode.BOOKING_ALREADY_REFUNDED, f"预订 {booking.booking_id} 已退款，请勿重复退款")

    # round 到分，避免浮点误差进数据库。
    amount = round(args.amount, 2)
    db.refunds[booking.booking_id] = Refund(booking_id=booking.booking_id, amount=amount, reason=args.reason)
    booking.status = BookingStatus.REFUNDED
    return {"booking_id": booking.booking_id, "status": booking.status.value, "refund_amount": amount, "message": "退款申请已受理"}


@dataclass(frozen=True)
class HotelToolSpec:
    """一个酒店工具的完整定义，结构对应电商场景的 ToolSpec。"""

    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[HotelDatabase, HotelPolicy, Any], dict]

    def schema(self) -> dict:
        """导出给模型的工具说明，格式和电商场景完全一致。"""
        parameters = self.args_model.model_json_schema()
        parameters.pop("title", None)
        for prop in parameters.get("properties", {}).values():
            prop.pop("title", None)
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": parameters},
        }


# 5 个工具的注册表。
HOTEL_TOOLS: tuple[HotelToolSpec, ...] = (
    HotelToolSpec(
        "get_booking",
        "查询预订详情，包括房型、入住和退房日期、实付金额、预订状态。",
        GetBookingArgs,
        _get_booking,
    ),
    HotelToolSpec(
        "get_room_status",
        "查询房型的价格和当前可订房间数。",
        GetRoomStatusArgs,
        _get_room_status,
    ),
    HotelToolSpec(
        "check_cancel",
        "检查预订能否免费取消，返回能否取消、原因和免费取消的截止日期。",
        CheckCancelArgs,
        _check_cancel,
    ),
    HotelToolSpec(
        "cancel_booking",
        "取消预订。已入住或已离店的预订会返回错误。",
        CancelBookingArgs,
        _cancel_booking,
    ),
    HotelToolSpec(
        "apply_refund",
        "为预订申请退款。",
        ApplyRefundArgs,
        _apply_refund,
    ),
)
