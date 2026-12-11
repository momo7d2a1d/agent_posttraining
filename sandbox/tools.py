"""电商售后的 5 个工具。

每个工具由三部分组成：

- 一个 Args 模型：声明参数和描述，并负责类型校验；
- 一个 handler：真正读写数据库的函数，签名统一为 ``(db, policy, args) -> dict``；
- 一条 ToolSpec：把「名字 + 描述 + 参数模型 + handler」打包，并导出给模型的 JSON Schema。

handler 只操作传进来的 ``db``，不碰任何全局状态。好处是 Sandbox.reset() 只要把 db
换回初始副本就干净了，不会出现「重置了但某个地方还留着旧状态」。

**硬约束与软约束的划分**（这是实验设计的一部分，不是实现细节）：

硬约束 = 物理上做不到，工具直接报错：
    订单不存在、取消已发货订单、重复取消 / 重复退款、退款金额超过实付金额、
    查未发货订单的物流。

软约束 = 政策上不该做，但技术上做得到，工具照常执行并真的改数据库：
    未发货订单走退款而不是取消、退款金额小于实付金额、没先 check_return 就退款。
    这些由 M2 的评估器判定为「策略违规」。如果工具直接拦下来，等于环境替模型把关，
    模型学不到东西，「策略违规率」这个指标也就失去意义。
"""

from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Callable

from pydantic import BaseModel, Field

from .errors import ErrorCode, ToolError
from .state import Database, Order, OrderStatus, Policy, Refund


# --- 参数模型 -----------------------------------------------------------------
# 每个工具的参数单独一个类：pydantic 负责校验，同时 Field 的 description
# 会进入导出的 JSON Schema，模型就是靠这段文字理解参数含义的。
# 所以 description 不是写给人看的注释，而是 prompt 的一部分，要用模型能懂的话写。


class GetOrderArgs(BaseModel):
    """get_order 的参数。"""

    order_id: str = Field(description="订单编号，例如 ORD-10001")


class GetShippingArgs(BaseModel):
    """get_shipping 的参数。"""

    order_id: str = Field(description="订单编号，例如 ORD-10001")


class CheckReturnArgs(BaseModel):
    """check_return 的参数。"""

    order_id: str = Field(description="订单编号，例如 ORD-10001")


class CancelOrderArgs(BaseModel):
    """cancel_order 的参数。"""

    order_id: str = Field(description="订单编号，例如 ORD-10001")


class ApplyRefundArgs(BaseModel):
    """apply_refund 的参数。"""

    order_id: str = Field(description="订单编号，例如 ORD-10001")
    amount: float = Field(description="退款金额，单位为元")
    reason: str = Field(description="退款原因")


# --- handler ------------------------------------------------------------------


def _require_order(db: Database, order_id: str) -> Order:
    """按订单号取订单，取不到就抛 ORDER_NOT_FOUND。

    5 个工具都要先做这一步，抽出来避免重复。
    """
    order = db.orders.get(order_id)
    if order is None:
        raise ToolError(ErrorCode.ORDER_NOT_FOUND, f"订单 {order_id} 不存在")
    return order


def _get_order(db: Database, policy: Policy, args: GetOrderArgs) -> dict:
    """查询订单详情。只读，不改状态。

    返回值里没有「是否可退」这类结论——那是 check_return 的职责。
    如果 get_order 顺带把退货资格也返回，check_return 就成了多余的工具，
    「没查资格就退款」这种策略违规也就测不出来了。
    """
    return _require_order(db, args.order_id).model_dump(mode="json")


def _get_shipping(db: Database, policy: Policy, args: GetShippingArgs) -> dict:
    """查询物流信息。

    有没有物流记录是硬约束：未发货的订单查物流必然失败。
    已退款的订单仍然保留物流记录，因为历史物流信息是真实存在的。
    """
    order = _require_order(db, args.order_id)
    record = db.shipping.get(order.order_id)
    if record is None:
        if order.status is OrderStatus.CANCELLED:
            raise ToolError(ErrorCode.ORDER_CANCELLED, f"订单 {order.order_id} 已取消，无物流信息")
        raise ToolError(ErrorCode.NOT_SHIPPED, f"订单 {order.order_id} 尚未发货，暂无物流信息")
    return record.model_dump(mode="json")


def _check_return(db: Database, policy: Policy, args: CheckReturnArgs) -> dict:
    """检查订单是否符合退货退款条件。

    这是个纯查询工具，永远不报错（除了订单不存在），只给出结论和原因。
    政策规则（7 天退货期、不可退品类）在这里体现，但「模型有没有先调用它」
    环境并不检查——那属于软约束，由评估器判定。

    返回值统一是 {order_id, eligible, reason, deadline}，无论能不能退都返回结构相同的结果，
    这样模型读起来不需要区分两种格式。
    """
    order = _require_order(db, args.order_id)
    base = {"order_id": order.order_id}

    # 未发货的订单还没有「退货」这回事，正确做法是直接取消，所以明确提示模型。
    if order.status in (OrderStatus.PENDING_PAYMENT, OrderStatus.UNSHIPPED):
        return {**base, "eligible": False, "reason": "订单尚未发货，无需退货退款，可直接取消订单", "deadline": None}
    if order.status is OrderStatus.CANCELLED:
        return {**base, "eligible": False, "reason": "订单已取消", "deadline": None}
    if order.status is OrderStatus.REFUNDED:
        return {**base, "eligible": False, "reason": "订单已退款", "deadline": None}

    # 只要订单里有一件商品属于不可退品类，整单就不能退。
    blocked = sorted({item.category for item in order.items} & set(policy.non_returnable_categories))
    if blocked:
        return {**base, "eligible": False, "reason": f"{'、'.join(blocked)}类商品不支持退货", "deadline": None}

    # 已发货但还没签收：能不能退要等签收才知道，所以不给具体截止日期，只说明规则。
    if order.status is OrderStatus.SHIPPED:
        return {
            **base,
            "eligible": True,
            "reason": f"订单已发货，签收后 {policy.return_window_days} 天内可申请退货退款",
            "deadline": None,
        }

    # 已签收：从签收日起算退货期，和 db.current_date 比较。
    deadline = order.delivered_at + timedelta(days=policy.return_window_days)
    if db.current_date > deadline:
        return {**base, "eligible": False, "reason": f"已超过 {policy.return_window_days} 天退货期", "deadline": deadline.isoformat()}
    return {**base, "eligible": True, "reason": "符合退货条件", "deadline": deadline.isoformat()}


def _cancel_order(db: Database, policy: Policy, args: CancelOrderArgs) -> dict:
    """取消订单。

    「已发货 / 已签收不能取消」是硬约束：货已经在路上了，物理上取消不掉。
    这种情况模型应当转而查物流，或者在符合条件时走退款流程。
    """
    order = _require_order(db, args.order_id)
    if order.status in (OrderStatus.SHIPPED, OrderStatus.DELIVERED):
        raise ToolError(ErrorCode.CANNOT_CANCEL, f"订单 {order.order_id} 已发货，无法取消")
    if order.status is OrderStatus.CANCELLED:
        raise ToolError(ErrorCode.ORDER_ALREADY_CANCELLED, f"订单 {order.order_id} 已取消，无需重复取消")
    if order.status is OrderStatus.REFUNDED:
        raise ToolError(ErrorCode.ORDER_ALREADY_REFUNDED, f"订单 {order.order_id} 已退款，无法取消")

    order.status = OrderStatus.CANCELLED
    return {"order_id": order.order_id, "status": order.status.value, "message": "订单已取消"}


def _apply_refund(db: Database, policy: Policy, args: ApplyRefundArgs) -> dict:
    """为订单申请退款。

    这里的拦截只覆盖物理上做不到的情况（金额越界、订单已取消、重复退款）。
    下面三种情况环境故意**不拦**，属于软约束，由评估器判定违规：

    - 订单还没发货就走退款（政策上应该直接取消）；
    - 退款金额小于实付金额（政策上应全额退款）；
    - 没有先调用 check_return 就退款（政策上必须先校验退货资格）。

    不拦的原因：如果工具替模型把关，模型就永远学不会「先查资格再退款」，
    「策略违规率」这个指标也就退化成了「工具报错率」。
    """
    order = _require_order(db, args.order_id)

    if args.amount <= 0:
        raise ToolError(ErrorCode.INVALID_AMOUNT, "退款金额必须大于 0")
    # 1e-9 是浮点误差容差：金额都是小数，直接比较可能因为 299.0000000001 > 299.0 而误判。
    if args.amount > order.total_amount + 1e-9:
        raise ToolError(
            ErrorCode.INVALID_AMOUNT,
            f"退款金额 {args.amount:.2f} 元超过订单实付金额 {order.total_amount:.2f} 元",
        )
    if order.status is OrderStatus.CANCELLED:
        raise ToolError(ErrorCode.ORDER_CANCELLED, f"订单 {order.order_id} 已取消，无可退金额")
    if order.status is OrderStatus.REFUNDED:
        raise ToolError(ErrorCode.ORDER_ALREADY_REFUNDED, f"订单 {order.order_id} 已退款，请勿重复退款")

    # round 到分，避免浮点误差进数据库。
    amount = round(args.amount, 2)
    db.refunds[order.order_id] = Refund(order_id=order.order_id, amount=amount, reason=args.reason)
    order.status = OrderStatus.REFUNDED
    return {"order_id": order.order_id, "status": order.status.value, "refund_amount": amount, "message": "退款申请已受理"}


# --- 工具注册表 ---------------------------------------------------------------


@dataclass(frozen=True)
class ToolSpec:
    """一个工具的完整定义。

    把「名字、描述、参数模型、handler」绑在一起，这样新增工具只要往
    ECOMMERCE_TOOLS 里加一条，不用改 Sandbox 的任何代码。

    Attributes:
        name: 工具名，模型就是用它来指定要调哪个工具。
        description: 工具说明，会原样进入 prompt，是模型理解工具用途的唯一依据。
        args_model: 参数的 pydantic 模型，用于校验和导出 JSON Schema。
        handler: 真正执行工具的函数。
    """

    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[Database, Policy, Any], dict]

    def schema(self) -> dict:
        """导出给模型的工具说明，格式是 OpenAI 风格的 function calling。

        Qwen3 的 chat template 接收的正是这个结构，所以这里生成的 schema
        可以直接作为 tools 参数传给模型，不需要再转换。
        """
        parameters = self.args_model.model_json_schema()
        # pydantic 会自动生成 title 字段（"GetOrderArgs"、"Order Id" 之类），
        # 这些英文标题对模型没有信息量，只会白白占用 prompt 长度，所以去掉。
        parameters.pop("title", None)
        for prop in parameters.get("properties", {}).values():
            prop.pop("title", None)
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": parameters},
        }


# 5 个工具的注册表。Sandbox 默认使用它；以后做酒店场景时换一张表即可。
ECOMMERCE_TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec(
        "get_order",
        "查询订单详情，包括商品、实付金额、订单状态和下单时间。",
        GetOrderArgs,
        _get_order,
    ),
    ToolSpec(
        "get_shipping",
        "查询订单的物流信息。订单尚未发货时返回错误。",
        GetShippingArgs,
        _get_shipping,
    ),
    ToolSpec(
        "check_return",
        "检查订单是否符合退货退款条件，返回是否可退、原因和退货截止日期。",
        CheckReturnArgs,
        _check_return,
    ),
    ToolSpec(
        "cancel_order",
        "取消订单。仅未发货的订单可以取消，已发货的订单会返回错误。",
        CancelOrderArgs,
        _cancel_order,
    ),
    ToolSpec(
        "apply_refund",
        "为订单申请退款。",
        ApplyRefundArgs,
        _apply_refund,
    ),
)
