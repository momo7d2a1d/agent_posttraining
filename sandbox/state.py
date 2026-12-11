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

    PENDING_PAYMENT = "待付款"
    UNSHIPPED = "待发货"
    SHIPPED = "已发货"
    DELIVERED = "已签收"
    CANCELLED = "已取消"
    REFUNDED = "已退款"


class Item(BaseModel):
    """订单里的一件商品。category 决定它是否属于不可退品类（生鲜、定制）。"""

    name: str
    quantity: int
    unit_price: float
    category: str


class Order(BaseModel):
    """一笔订单。

    delivered_at 只在已签收的订单上有值，它是计算 7 天退货期的起点。
    """

    order_id: str
    user_id: str
    items: list[Item]
    total_amount: float
    status: OrderStatus
    created_at: date
    delivered_at: date | None = None


class Shipping(BaseModel):
    """物流记录。

    只有已经发货过的订单才有；未发货的订单在 db.shipping 里根本没有条目，
    get_shipping 就是靠「有没有条目」来判断该不该报错的。
    """

    order_id: str
    carrier: str
    tracking_no: str
    status: str
    eta: date | None = None


class Refund(BaseModel):
    """退款记录。apply_refund 成功后写入，评估器用它核对退款金额和原因。"""

    order_id: str
    amount: float
    reason: str


class Policy(BaseModel):
    """政策常量。

    单独抽成一个类而不是写死在工具代码里，是为了换政策时不用改工具实现：
    测试里把 return_window_days 改成 30，check_return 的结论立刻跟着变。
    """

    return_window_days: int = 7
    non_returnable_categories: list[str] = Field(default_factory=lambda: ["生鲜", "定制"])


class Database(BaseModel):
    """沙盒的全部可变状态。

    orders / shipping 以 order_id 为键，方便工具直接按 id 取；
    refunds 记录每一笔实际发生的退款。
    """

    current_date: date
    orders: dict[str, Order]
    shipping: dict[str, Shipping] = Field(default_factory=dict)
    refunds: dict[str, Refund] = Field(default_factory=dict)
