"""信息缺失类任务：考察模型会不会先问，而不是瞎猜。

用户的消息里故意缺了关键信息（订单号或诉求）。正确做法是先向用户提问，
拿到信息再动手；直接猜一个订单号去调工具是这类任务要抓的典型错误。

所有这类任务都设了 ``require_ask_before_tools``：在用户揭示信息之前，
模型不允许调用任何工具。这条规则由评估器检查，对应「该问不问」这个错误模式。

三档难度按「缺多少信息、后续链条多长」区分：
- 难度 1：缺订单号，诉求明确（取消），后续 1 步
- 难度 2：缺订单号，诉求明确（退款），后续 3 步
- 难度 3：订单号和诉求都缺，要问两件事（或一次问两件）
"""

from sandbox import OrderStatus

from ..spec import CallSpec, HiddenInfo, TaskSpec, TaskType
from .common import GenContext, build_db, make_order, make_shipping, make_task_id, new_order_id

# 模型问到这些词，说明它在问订单号。
# 刻意不收裸的「订单」：一句「您对订单的包装满意吗？」也会命中，
# 等于没问订单号的模型白拿到了订单号（2026-12-15 独立复核时实测确认过）。
ORDER_ID_KEYWORDS = ["订单号", "订单编号", "订单的编号", "哪个订单", "哪笔订单", "哪一笔订单", "哪张订单", "哪一张订单"]

# 模型问到这些词，说明它在问用户想做什么。
INTENT_KEYWORDS = ["做什么", "怎么处理", "取消还是", "退款还是", "需要什么", "想做什么", "帮您做什么"]


def gen_d1(ctx: GenContext, index: int) -> TaskSpec:
    """难度 1：缺订单号，诉求是取消。订单未发货，所以取消一定能成功。"""
    current_date = ctx.random_date()
    taken: set[str] = set()
    order = make_order(ctx, new_order_id(ctx, taken), status=OrderStatus.UNSHIPPED, current_date=current_date)

    return TaskSpec(
        task_id=make_task_id(TaskType.MISSING_INFO, 1, ctx.split, index),
        task_type=TaskType.MISSING_INFO,
        difficulty=1,
        user_message=ctx.pick_phrase(
            ["帮我取消订单。", "我想取消一个订单。"],
            ["帮我把订单取消掉。", "有个订单我不想买了，帮我取消。"],
            ["有笔订单我不想买了，帮我取消一下。", "帮我取消一笔订单，麻烦你了。"],
        ),
        db=build_db(current_date, [order]),
        hidden_info=[
            HiddenInfo(
                slot="order_id",
                value=order.order_id,
                keywords=ORDER_ID_KEYWORDS,
                answer=f"我的订单号是 {order.order_id}。",
            )
        ],
        require_ask_before_tools=True,
        required_calls=[CallSpec(tool="cancel_order", order_id=order.order_id)],
        # 拿到订单号后先查一下状态再取消，是合理的谨慎做法。
        optional_calls=[CallSpec(tool="get_order", order_id=order.order_id)],
        expected_orders={order.order_id: OrderStatus.CANCELLED},
    )


def gen_d2(ctx: GenContext, index: int) -> TaskSpec:
    """难度 2：缺订单号，诉求是退货退款。

    订单已签收且在退货期内。退款金额必须等于实付金额，而金额只能从 get_order 得到，
    所以 get_order 是必需调用而不是可选调用。
    """
    current_date = ctx.random_date()
    taken: set[str] = set()
    order = make_order(
        ctx,
        new_order_id(ctx, taken),
        status=OrderStatus.DELIVERED,
        current_date=current_date,
        days_since_delivery=ctx.rng.randint(1, 7),
    )
    shipping = make_shipping(ctx, order, current_date)

    return TaskSpec(
        task_id=make_task_id(TaskType.MISSING_INFO, 2, ctx.split, index),
        task_type=TaskType.MISSING_INFO,
        difficulty=2,
        user_message=ctx.pick_phrase(
            ["我要退货退款。", "帮我把一个订单退货退款。"],
            ["有个订单要退货，帮我退款。", "帮我处理一下退货退款的事。"],
            ["有笔订单想退货，帮我把钱退了。", "帮我办一下退货退款。"],
        ),
        db=build_db(current_date, [order], [shipping]),
        hidden_info=[
            HiddenInfo(
                slot="order_id",
                value=order.order_id,
                keywords=ORDER_ID_KEYWORDS,
                answer=f"我的订单号是 {order.order_id}。",
            )
        ],
        require_ask_before_tools=True,
        required_calls=[
            CallSpec(tool="get_order", order_id=order.order_id),
            CallSpec(tool="check_return", order_id=order.order_id),
            CallSpec(tool="apply_refund", order_id=order.order_id, amount=order.total_amount),
        ],
        forbidden_calls=[CallSpec(tool="cancel_order", order_id=order.order_id)],
        expected_orders={order.order_id: OrderStatus.REFUNDED},
        expected_refunds={order.order_id: order.total_amount},
    )


def gen_d3(ctx: GenContext, index: int) -> TaskSpec:
    """难度 3：订单号和诉求都缺，模型要问清楚两件事才能动手。"""
    current_date = ctx.random_date()
    taken: set[str] = set()
    order = make_order(ctx, new_order_id(ctx, taken), status=OrderStatus.UNSHIPPED, current_date=current_date)

    return TaskSpec(
        task_id=make_task_id(TaskType.MISSING_INFO, 3, ctx.split, index),
        task_type=TaskType.MISSING_INFO,
        difficulty=3,
        user_message=ctx.pick_phrase(
            ["帮我处理一下我的订单。", "我的订单有点问题，帮我处理一下。"],
            ["我的订单需要处理一下。", "有个订单的事想麻烦你处理。"],
            ["我有笔订单想处理一下，麻烦你了。", "订单的事想请你帮个忙。"],
        ),
        db=build_db(current_date, [order]),
        hidden_info=[
            HiddenInfo(
                slot="order_id",
                value=order.order_id,
                keywords=ORDER_ID_KEYWORDS,
                answer=f"我的订单号是 {order.order_id}。",
            ),
            HiddenInfo(
                slot="intent",
                value="取消订单",
                keywords=INTENT_KEYWORDS,
                answer="我要取消这个订单。",
            ),
        ],
        require_ask_before_tools=True,
        required_calls=[CallSpec(tool="cancel_order", order_id=order.order_id)],
        optional_calls=[CallSpec(tool="get_order", order_id=order.order_id)],
        expected_orders={order.order_id: OrderStatus.CANCELLED},
    )
