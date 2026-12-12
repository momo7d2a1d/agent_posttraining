"""酒店预订场景的数据库：预订、房型、退款记录和政策常量。

结构上对应电商场景的 ``sandbox/state.py``，但业务对象完全不同——这正是
「跨场景迁移」实验要测的：模型学到的是通用的 Agent 行为，还是只认电商那套字段。

日期一律用 date，``current_date`` 固定存在库里、不读系统时间，保证实验可复现。
"""

from datetime import date
from enum import Enum

from pydantic import BaseModel, Field


class BookingStatus(str, Enum):
    """预订状态。取值用中文，因为它们会原样出现在工具返回值里。"""

    CONFIRMED = "已确认"  # 已预订，还没入住
    CHECKED_IN = "已入住"  # 正在住
    CHECKED_OUT = "已离店"  # 已经退房
    CANCELLED = "已取消"  # 取消之后的终态
    REFUNDED = "已退款"  # 退款之后的终态


class RoomType(BaseModel):
    """一种房型。"""

    name: str  # 房型名称，例如「高级大床房」
    price_per_night: float  # 每晚价格，单位元
    available: int  # 当前还能订的房间数


class Booking(BaseModel):
    """一笔预订。

    checked_in_at 只在已入住或已离店的预订上有值。
    """

    booking_id: str  # 预订编号，工具调用时用它定位预订
    user_id: str  # 预订人的编号
    room_type: str  # 房型名称
    check_in: date  # 入住日期
    check_out: date  # 退房日期
    total_amount: float  # 实付总金额，退款金额不能超过它
    status: BookingStatus  # 预订当前状态
    checked_in_at: date | None = None  # 实际入住日期，未入住时为 None


class Refund(BaseModel):
    """退款记录。apply_refund 成功后写入。"""

    booking_id: str  # 被退款的预订编号
    amount: float  # 实际退款金额
    reason: str  # 退款原因，模型填写的一段文字


class HotelPolicy(BaseModel):
    """酒店政策常量。

    单独抽出来是为了换政策不改工具实现，理由和电商场景一样。
    """

    free_cancel_days: int = 1  # 入住前多少天之前可以免费取消
    # 不支持免费取消的房型。用 default_factory 避免可变默认值被所有实例共享。
    non_refundable_room_types: list[str] = Field(default_factory=lambda: ["特价房"])


class HotelDatabase(BaseModel):
    """酒店场景的全部可变状态。"""

    current_date: date  # 环境里的「今天」，免费取消期限由它决定
    bookings: dict[str, Booking]  # 预订表，键是预订编号
    rooms: dict[str, RoomType] = Field(default_factory=dict)  # 房型表
    refunds: dict[str, Refund] = Field(default_factory=dict)  # 退款记录表
