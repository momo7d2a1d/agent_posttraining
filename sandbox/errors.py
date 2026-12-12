"""工具错误码与异常。

把「失败」也当成一种结构化数据，而不是随手 raise 一个带中文文案的异常：

- 失败要原样回填给模型看，模型需要读到错误码才能决定怎么恢复；
- M2 的评估器要按错误码统计失败模式（订单不存在 / 取消已发货 / 临时故障……），
  靠匹配中文文案是统计不准的。

两个场景的错误码放在同一个枚举里，但**互不重叠**——错误码会原样回填给模型，
两个场景用不同的码，本身就是「schema 不同」的一部分。
"""

from enum import Enum


class ErrorCode(str, Enum):
    """工具可能返回的错误码。继承 str 是为了能直接放进 JSON 而不必手动转换。"""

    # --- 两个场景通用 ---
    UNKNOWN_TOOL = "UNKNOWN_TOOL"  # 调用了不存在的工具
    INVALID_ARGUMENT = "INVALID_ARGUMENT"  # 参数缺失或类型不对
    TEMPORARY_FAILURE = "TEMPORARY_FAILURE"  # 故障注入的临时故障，模型应当重试

    # --- 电商售后场景 ---
    ORDER_NOT_FOUND = "ORDER_NOT_FOUND"  # 订单号不存在
    NOT_SHIPPED = "NOT_SHIPPED"  # 查了尚未发货订单的物流
    CANNOT_CANCEL = "CANNOT_CANCEL"  # 取消已发货 / 已签收的订单
    ORDER_CANCELLED = "ORDER_CANCELLED"  # 对已取消的订单退款，或查它的物流
    ORDER_ALREADY_CANCELLED = "ORDER_ALREADY_CANCELLED"  # 重复取消
    ORDER_ALREADY_REFUNDED = "ORDER_ALREADY_REFUNDED"  # 重复退款，或取消已退款的订单
    INVALID_AMOUNT = "INVALID_AMOUNT"  # 退款金额越界（<=0 或超过实付金额）

    # --- 酒店预订场景 ---
    BOOKING_NOT_FOUND = "BOOKING_NOT_FOUND"  # 预订号不存在
    ROOM_TYPE_NOT_FOUND = "ROOM_TYPE_NOT_FOUND"  # 房型不存在
    CANNOT_CANCEL_BOOKING = "CANNOT_CANCEL_BOOKING"  # 取消已入住 / 已离店的预订
    BOOKING_CANCELLED = "BOOKING_CANCELLED"  # 对已取消的预订退款
    BOOKING_ALREADY_CANCELLED = "BOOKING_ALREADY_CANCELLED"  # 重复取消
    BOOKING_ALREADY_REFUNDED = "BOOKING_ALREADY_REFUNDED"  # 重复退款，或取消已退款的预订
    INVALID_REFUND_AMOUNT = "INVALID_REFUND_AMOUNT"  # 退款金额越界


class ToolError(Exception):
    """工具 handler 内部抛出的异常。

    只在 sandbox 内部流转：handler 遇到不合法的操作时 raise，
    由 Sandbox.execute 捕获并转换成 ToolResult。模型看到的永远是 ToolResult，
    不会看到 Python 异常。
    """

    def __init__(self, code: ErrorCode, message: str) -> None:
        """
        Args:
            code: 错误码，评估器按它分类统计。
            message: 给模型看的中文说明，要写清楚模型下一步可以怎么做。
        """
        super().__init__(message)
        self.code = code  # 错误码
        self.message = message  # 给模型看的中文说明

    def to_dict(self) -> dict:
        """转成回填给模型的 JSON 结构。

        注意：目前 Sandbox._error 是自己拼的字典，没有调用这个方法，
        所以这个方法暂时没有被使用，可以删掉。
        """
        return {"code": self.code.value, "message": self.message}
