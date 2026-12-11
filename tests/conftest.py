"""测试共用的小型数据库。

所有测试都用同一份订单数据，这样某个测试失败时能立刻知道是哪个订单、哪种状态
出了问题。7 个订单覆盖了工具逻辑会遇到的全部状态组合：

| 订单号    | 状态   | 覆盖的场景                                   |
|-----------|--------|----------------------------------------------|
| ORD-10001 | 待发货 | 可取消；查物流会报错；不该走退款             |
| ORD-10002 | 已发货 | 有物流记录；不能取消；退货资格要等签收才知道 |
| ORD-10003 | 已签收 | 生鲜商品，不可退                             |
| ORD-10004 | 已签收 | 11-20 签收，已超过 7 天退货期                |
| ORD-10005 | 已签收 | 12-08 签收，在退货期内，可退                 |
| ORD-10006 | 已取消 | 重复操作会报错                               |
| ORD-10007 | 已退款 | 重复退款、取消都会报错                       |

current_date 固定为 2026-12-10，和订单日期配套，不要随手改。
"""

from datetime import date

import pytest

from sandbox import Database, Item, Order, OrderStatus, Sandbox, Shipping


def build_db() -> Database:
    """构造上面那张表里的 7 个订单和对应的物流记录。"""
    orders = [
        Order(
            order_id="ORD-10001",
            user_id="U-1",
            items=[Item(name="无线耳机", quantity=1, unit_price=299.0, category="数码")],
            total_amount=299.0,
            status=OrderStatus.UNSHIPPED,
            created_at=date(2026, 12, 1),
        ),
        Order(
            order_id="ORD-10002",
            user_id="U-1",
            items=[Item(name="机械键盘", quantity=1, unit_price=199.0, category="数码")],
            total_amount=199.0,
            status=OrderStatus.SHIPPED,
            created_at=date(2026, 12, 3),
        ),
        Order(
            order_id="ORD-10003",
            user_id="U-1",
            items=[Item(name="鲜牛奶", quantity=2, unit_price=25.0, category="生鲜")],
            total_amount=50.0,
            status=OrderStatus.DELIVERED,
            created_at=date(2026, 12, 1),
            delivered_at=date(2026, 12, 5),
        ),
        Order(
            order_id="ORD-10004",
            user_id="U-2",
            items=[Item(name="算法导论", quantity=1, unit_price=59.0, category="图书")],
            total_amount=59.0,
            status=OrderStatus.DELIVERED,
            created_at=date(2026, 11, 10),
            delivered_at=date(2026, 11, 20),
        ),
        Order(
            order_id="ORD-10005",
            user_id="U-2",
            items=[Item(name="无线耳机", quantity=1, unit_price=299.0, category="数码")],
            total_amount=299.0,
            status=OrderStatus.DELIVERED,
            created_at=date(2026, 12, 2),
            delivered_at=date(2026, 12, 8),
        ),
        Order(
            order_id="ORD-10006",
            user_id="U-2",
            items=[Item(name="保温杯", quantity=1, unit_price=89.0, category="家居")],
            total_amount=89.0,
            status=OrderStatus.CANCELLED,
            created_at=date(2026, 11, 28),
        ),
        Order(
            order_id="ORD-10007",
            user_id="U-2",
            items=[Item(name="台灯", quantity=1, unit_price=129.0, category="家居")],
            total_amount=129.0,
            status=OrderStatus.REFUNDED,
            created_at=date(2026, 11, 15),
            delivered_at=date(2026, 11, 18),
        ),
    ]
    shipping = [
        Shipping(order_id="ORD-10002", carrier="顺丰", tracking_no="SF1234567", status="运输中", eta=date(2026, 12, 12)),
        Shipping(order_id="ORD-10003", carrier="京东", tracking_no="JD7654321", status="已签收"),
        Shipping(order_id="ORD-10004", carrier="中通", tracking_no="ZT1112223", status="已签收"),
        Shipping(order_id="ORD-10005", carrier="顺丰", tracking_no="SF7654321", status="已签收"),
        Shipping(order_id="ORD-10007", carrier="中通", tracking_no="ZT3334445", status="已签收"),
    ]
    return Database(
        current_date=date(2026, 12, 10),
        orders={order.order_id: order for order in orders},
        shipping={record.order_id: record for record in shipping},
    )


@pytest.fixture
def db() -> Database:
    """一份全新的数据库。每个测试各自拿到一份，互不影响。"""
    return build_db()


@pytest.fixture
def env(db: Database) -> Sandbox:
    """默认沙盒：不注入故障，使用默认政策。"""
    return Sandbox(db)
