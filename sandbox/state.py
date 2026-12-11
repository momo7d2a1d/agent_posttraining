"""沙盒的数据库：订单、物流、退款记录和政策常量。

这个文件只有数据结构，没有业务逻辑。这么拆的原因：

- 环境要支持「快照」和「还原」，所以全部状态必须能整体深拷贝；
- M2 的任务生成器要批量造数据，需要把一份状态直接导出成 JSON；
- 评估器要比对终态，也需要一份可比较的结构化数据。

用 pydantic 就是为了拿到深拷贝、JSON 导出、字段校验这三件事。

日期一律用 date 而不是 datetime：任务只需要精确到天。更重要的是 ``current_date``
固定存在库里、不读系统时间——同一个任务今天跑和一个月后跑，「是否超过 7 天退货期」
的结论必须完全一致，否则实验不可复现。
"""

from datetime import date
from enum import Enum

from pydantic import BaseModel, Field


class OrderStatus(str, Enum):
    """订单状态。

    取值用中文，是因为这些值会原样出现在工具返回值里，模型读到的是中文，
    任务描述也是中文，保持一致可以减少模型的额外理解负担。
    """

    PENDING_PAYMENT = "待付款"  # 买家还没付款
    UNSHIPPED = "待发货"  # 已付款，仓库还没发货，此时可以取消
    SHIPPED = "已发货"  # 货在路上，不能再取消
    DELIVERED = "已签收"  # 买家已收到，从这天起算退货期
    CANCELLED = "已取消"  # 取消订单之后的终态
    REFUNDED = "已退款"  # 退款之后的终态


class Item(BaseModel):
    """订单里的一件商品。category 决定它是否属于不可退品类（生鲜、定制）。"""

    name: str  # 商品名称
    quantity: int  # 购买数量
    unit_price: float  # 单价，单位元
    category: str  # 商品品类，check_return 用它判断是否不可退


class Order(BaseModel):
    """一笔订单。

    delivered_at 只在已签收的订单上有值，它是计算 7 天退货期的起点。
    """

    order_id: str  # 订单编号，工具调用时用它定位订单
    user_id: str  # 下单用户的编号
    items: list[Item]  # 商品清单
    total_amount: float  # 实付总金额，退款金额不能超过它
    status: OrderStatus  # 订单当前状态，决定它能取消还是能退款
    created_at: date  # 下单日期
    delivered_at: date | None = None  # 签收日期，未签收时为 None


class Shipping(BaseModel):
    """物流记录。

    只有已经发货过的订单才有；未发货的订单在 db.shipping 里根本没有条目，
    get_shipping 就是靠「有没有条目」来判断该不该报错的。
    """

    order_id: str  # 关联的订单编号
    carrier: str  # 承运商，例如顺丰、京东
    tracking_no: str  # 物流单号
    status: str  # 物流状态：运输中 / 派送中 / 已签收
    eta: date | None = None  # 预计送达日期，还不确定时为 None


class Refund(BaseModel):
    """退款记录。apply_refund 成功后写入，评估器用它核对退款金额和原因。"""

    order_id: str  # 被退款的订单编号
    amount: float  # 实际退款金额，评估器据此判断是否退对
    reason: str  # 退款原因，模型填写的一段文字


class Policy(BaseModel):
    """政策常量。

    单独抽成一个类而不是写死在工具代码里，是为了换政策时不用改工具实现：
    测试里把 return_window_days 改成 30，check_return 的结论立刻跟着变。
    """

    return_window_days: int = 7  # 签收后多少天内可以退货
    # 不可退的品类。用 default_factory 而不是直接写 []，是因为可变默认值会被所有实例共享。
    non_returnable_categories: list[str] = Field(default_factory=lambda: ["生鲜", "定制"])


class Database(BaseModel):
    """沙盒的全部可变状态。

    orders / shipping 以 order_id 为键，方便工具直接按 id 取；
    refunds 记录每一笔实际发生的退款。
    """

    current_date: date  # 环境里的「今天」，退货期是否超期由它决定
    orders: dict[str, Order]  # 订单表，键是订单编号
    # 物流表，只有发过货的订单才有条目
    shipping: dict[str, Shipping] = Field(default_factory=dict)
    # 退款记录表，apply_refund 成功后写入
    refunds: dict[str, Refund] = Field(default_factory=dict)
