"""酒店预订场景的任务定义。

``HotelTaskSpec`` 继承 ``TaskSpecBase``——题面、调用标注、隐藏信息这些与场景无关的字段
两边共用；这里只补酒店特有的三样：数据库、政策、期望终态。

``HotelCallSpec`` 和电商的 ``CallSpec`` 接口一致（``matches``、``to_arguments``、``target``），
只是把「订单号」换成「预订号」，并多一个房型参数。这样 ``eval/calls.py`` 里的
调用指标两个场景都能用。
"""

from pydantic import Field

from tasks.spec import DEFAULT_REFUND_REASON, CallSpec, TaskSpecBase

from .state import BookingStatus, HotelDatabase, HotelPolicy


class HotelCallSpec(CallSpec):
    """一次酒店工具调用的规格。

    继承电商的 CallSpec，但 ``order_id`` 在这里表示预订号——
    保留字段名是为了让共用的调用指标代码不用改，``target`` 属性负责给出正确的描述。

    ``room_type`` 是电商场景没有的：get_room_status 指向的是房型，不是某一笔预订。
    """

    room_type: str | None = None  # 房型名称，只有 get_room_status 用得上

    @property
    def target(self) -> str | None:
        """这次调用指向的对象：预订编号或房型名称。"""
        return self.order_id or self.room_type

    def to_arguments(self) -> dict:
        """把规格还原成工具参数，生成标准轨迹时使用。

        和电商版本的区别：酒店工具的参数名是 booking_id，另外多一个 room_type。
        """
        arguments: dict = {}
        if self.order_id is not None:
            arguments["booking_id"] = self.order_id
        if self.room_type is not None:
            arguments["room_type"] = self.room_type
        if self.amount is not None:
            arguments["amount"] = self.amount
            arguments["reason"] = DEFAULT_REFUND_REASON
        return arguments

    def matches(self, tool: str, arguments: dict) -> bool:
        """判断一次真实调用是否符合这个规格。

        和电商版本的区别：比对的是 booking_id 和 room_type，而不是 order_id。
        """
        if tool != self.tool:
            return False
        if self.order_id is not None and arguments.get("booking_id") != self.order_id:
            return False
        if self.room_type is not None and arguments.get("room_type") != self.room_type:
            return False
        if self.amount is not None and arguments.get("amount") != self.amount:
            return False
        return True


class HotelTaskSpec(TaskSpecBase):
    """一道完整的酒店预订题目。"""

    db: HotelDatabase  # 初始数据库状态
    policy: HotelPolicy = Field(default_factory=HotelPolicy)  # 政策；系统提示词由它生成

    # 四类调用标注收窄成酒店版本。基类里声明的是 list[CallSpec]，
    # 覆盖之后这几个字段的类型就是 HotelCallSpec，从字典构造任务时房型参数才不会被丢掉。
    required_calls: list[HotelCallSpec]
    optional_calls: list[HotelCallSpec] = Field(default_factory=list)
    forbidden_calls: list[HotelCallSpec] = Field(default_factory=list)
    expected_failed_calls: list[HotelCallSpec] = Field(default_factory=list)

    # 期望终态：只有期望被改动的预订才写在这里，没写的必须保持初始状态。
    expected_bookings: dict[str, BookingStatus] = Field(default_factory=dict)
    # 期望产生的退款记录：预订编号 -> 退款金额。没写的预订不应该出现退款记录。
    expected_refunds: dict[str, float] = Field(default_factory=dict)
