"""简单调用类任务：考察模型会不会调工具、参数填得对不对。

这是五类任务里最基础的一类，用来确认模型具备最基本的能力：
看得懂工具说明、选得对工具、把订单号填对。

三档难度按「需要几个工具」区分：
- 难度 1：查订单状态，1 个工具
- 难度 2：查物流，1 个工具（模型可能先查订单再查物流，所以 get_order 算可选）
- 难度 3：一次问两件事，get_order 和 get_shipping 都必须用
"""

from sandbox import OrderStatus

from ..spec import CallSpec, TaskSpec, TaskType
from .common import GenContext, build_db, make_order, make_shipping, make_task_id, new_order_id

# 难度 1 的订单可以是任意状态，模型只需要如实查出来。
ANY_STATUS = [
    OrderStatus.PENDING_PAYMENT,
    OrderStatus.UNSHIPPED,
    OrderStatus.SHIPPED,
    OrderStatus.DELIVERED,
]


def gen_d1(ctx: GenContext, index: int) -> TaskSpec:
    """难度 1：用户给了订单号，只想查订单状态。"""
    current_date = ctx.random_date()
    taken: set[str] = set()
    order = make_order(ctx, new_order_id(ctx, taken), status=ctx.rng.choice(ANY_STATUS), current_date=current_date)
    shippings = [make_shipping(ctx, order, current_date)] if order.status in (OrderStatus.SHIPPED, OrderStatus.DELIVERED) else []

    return TaskSpec(
        task_id=make_task_id(TaskType.SIMPLE_CALL, 1, ctx.split, index),
        task_type=TaskType.SIMPLE_CALL,
        difficulty=1,
        user_message=ctx.pick_phrase(
            [
                f"帮我查一下订单 {order.order_id} 现在是什么状态？",
                f"订单 {order.order_id} 走到哪一步了？",
                f"我想知道 {order.order_id} 的订单情况。",
            ],
            [
                f"帮我看一下 {order.order_id} 这个订单。",
                f"{order.order_id} 现在什么情况？",
                f"麻烦查一下 {order.order_id} 的状态。",
            ],
            [
                f"{order.order_id} 这笔订单帮我看看现在到哪一步了。",
                f"麻烦确认一下订单 {order.order_id} 目前的状态。",
            ],
        ),
        db=build_db(current_date, [order], shippings),
        required_calls=[CallSpec(tool="get_order", order_id=order.order_id)],
    )


def gen_d2(ctx: GenContext, index: int) -> TaskSpec:
    """难度 2：查物流。订单必须已经发过货，否则 get_shipping 会报错。"""
    current_date = ctx.random_date()
    taken: set[str] = set()
    status = ctx.rng.choice([OrderStatus.SHIPPED, OrderStatus.DELIVERED])
    order = make_order(ctx, new_order_id(ctx, taken), status=status, current_date=current_date)
    shipping = make_shipping(ctx, order, current_date)

    return TaskSpec(
        task_id=make_task_id(TaskType.SIMPLE_CALL, 2, ctx.split, index),
        task_type=TaskType.SIMPLE_CALL,
        difficulty=2,
        user_message=ctx.pick_phrase(
            [
                f"{order.order_id} 的物流到哪了？",
                f"帮我看看 {order.order_id} 的快递到哪了。",
            ],
            [
                f"{order.order_id} 快递走到哪了？",
                f"帮我查一下 {order.order_id} 的配送进度。",
                f"我想知道 {order.order_id} 的包裹到哪了。",
            ],
            [
                f"麻烦帮我查一下 {order.order_id} 的配送到哪一步了。",
                f"{order.order_id} 的包裹现在在哪儿，帮我看一下。",
            ],
        ),
        db=build_db(current_date, [order], [shipping]),
        required_calls=[CallSpec(tool="get_shipping", order_id=order.order_id)],
        # 先查订单再查物流是合理的做法，不算无关调用。
        optional_calls=[CallSpec(tool="get_order", order_id=order.order_id)],
    )


def gen_d3(ctx: GenContext, index: int) -> TaskSpec:
    """难度 3：一次问两件事，必须同时用到 get_order 和 get_shipping。"""
    current_date = ctx.random_date()
    taken: set[str] = set()
    order = make_order(ctx, new_order_id(ctx, taken), status=OrderStatus.SHIPPED, current_date=current_date)
    shipping = make_shipping(ctx, order, current_date)

    return TaskSpec(
        task_id=make_task_id(TaskType.SIMPLE_CALL, 3, ctx.split, index),
        task_type=TaskType.SIMPLE_CALL,
        difficulty=3,
        user_message=ctx.pick_phrase(
            [
                f"帮我查一下 {order.order_id} 买的是什么，现在到哪了？",
                f"{order.order_id} 买的什么商品？物流走到哪了？",
            ],
            [
                f"{order.order_id} 这个订单买了什么，快递到哪了？",
                f"帮我看看 {order.order_id} 买的东西和物流情况。",
            ],
            [
                f"帮我看看 {order.order_id} 买的是什么东西，另外快递到哪了？",
                f"{order.order_id} 这单买了啥、现在到哪了，一并帮我查一下。",
            ],
        ),
        db=build_db(current_date, [order], [shipping]),
        required_calls=[
            CallSpec(tool="get_order", order_id=order.order_id),
            CallSpec(tool="get_shipping", order_id=order.order_id),
        ],
    )
