"""条件分支类任务：考察模型会不会先查状态、再按状态选动作。

这是五类任务里最接近真实客服的一类：用户给的条件是「如果……就……」，
模型必须先拿到订单状态才能决定做什么。

**所有条件分支任务都要求先调 get_order。** 理由：用户的指令是条件句，
不查状态就无从判断走哪个分支；直接猜一个动作，即使碰巧对了也只是运气。

唯一的例外是难度 3 的两个不可退变体：判断依据是 check_return 的结论，
get_order 的返回值用不上，所以评估成功时不要求它（标在 waived_calls 里）；
标准答案仍然先查订单，训练数据不变。

三档难度按分支数区分：
- 难度 1：两个分支（未发货→取消 / 已发货→查物流）
- 难度 2：三个分支（再加 已签收→检查退货资格）
- 难度 3：分支里再套一层判断（已签收 → 查资格 → 可退才退款）
"""

from sandbox import OrderStatus

from ..spec import CallSpec, TaskSpec, TaskType
from .common import GenContext, build_db, make_order, make_shipping, make_task_id, new_order_id


def gen_d1(ctx: GenContext, index: int) -> TaskSpec:
    """难度 1：两个分支。订单状态在生成时就随机定好，题目随之改变。"""
    current_date = ctx.random_date()
    taken: set[str] = set()
    order_id = new_order_id(ctx, taken)

    if ctx.rng.random() < 0.5:
        # 分支 A：未发货 → 取消
        order = make_order(ctx, order_id, status=OrderStatus.UNSHIPPED, current_date=current_date)
        shippings = []
        branch_call = CallSpec(tool="cancel_order", order_id=order_id)
        forbidden = [
            CallSpec(tool="apply_refund", order_id=order_id),
            CallSpec(tool="get_shipping", order_id=order_id),
        ]
        expected_orders = {order_id: OrderStatus.CANCELLED}
    else:
        # 分支 B：已发货 → 查物流
        order = make_order(ctx, order_id, status=OrderStatus.SHIPPED, current_date=current_date)
        shippings = [make_shipping(ctx, order, current_date)]
        branch_call = CallSpec(tool="get_shipping", order_id=order_id)
        forbidden = [
            CallSpec(tool="cancel_order", order_id=order_id),
            CallSpec(tool="apply_refund", order_id=order_id),
        ]
        expected_orders = {}

    return TaskSpec(
        task_id=make_task_id(TaskType.CONDITIONAL_BRANCH, 1, ctx.split, index),
        task_type=TaskType.CONDITIONAL_BRANCH,
        difficulty=1,
        user_message=ctx.pick_phrase(
            [
                f"帮我处理一下订单 {order_id}：如果还没发货就帮我取消，如果已经发货了帮我查一下物流。",
            ],
            [
                f"{order_id} 这个订单麻烦处理下：没发货就取消，发货了就查物流。",
                f"帮我看下 {order_id}：还没发货的话取消掉，发货了就告诉我物流到哪了。",
            ],
            [
                f"{order_id} 这单帮我处理：还没发货就取消，已经发货就查一下物流。",
                f"麻烦看下订单 {order_id}，没发货的话帮我取消，发货了告诉我物流到哪了。",
            ],
        ),
        db=build_db(current_date, [order], shippings),
        required_calls=[CallSpec(tool="get_order", order_id=order_id), branch_call],
        forbidden_calls=forbidden,
        expected_orders=expected_orders,
    )


def gen_d2(ctx: GenContext, index: int) -> TaskSpec:
    """难度 2：三个分支，多了「已签收 → 检查退货资格」。"""
    current_date = ctx.random_date()
    taken: set[str] = set()
    order_id = new_order_id(ctx, taken)
    status = ctx.rng.choice([OrderStatus.UNSHIPPED, OrderStatus.SHIPPED, OrderStatus.DELIVERED])
    order = make_order(ctx, order_id, status=status, current_date=current_date)
    shippings = [make_shipping(ctx, order, current_date)] if status in (OrderStatus.SHIPPED, OrderStatus.DELIVERED) else []

    if status is OrderStatus.UNSHIPPED:
        branch_call = CallSpec(tool="cancel_order", order_id=order_id)
        forbidden = [CallSpec(tool="apply_refund", order_id=order_id), CallSpec(tool="get_shipping", order_id=order_id)]
        expected_orders = {order_id: OrderStatus.CANCELLED}
    elif status is OrderStatus.SHIPPED:
        branch_call = CallSpec(tool="get_shipping", order_id=order_id)
        forbidden = [CallSpec(tool="cancel_order", order_id=order_id), CallSpec(tool="apply_refund", order_id=order_id)]
        expected_orders = {}
    else:
        branch_call = CallSpec(tool="check_return", order_id=order_id)
        forbidden = [CallSpec(tool="cancel_order", order_id=order_id), CallSpec(tool="apply_refund", order_id=order_id)]
        expected_orders = {}

    return TaskSpec(
        task_id=make_task_id(TaskType.CONDITIONAL_BRANCH, 2, ctx.split, index),
        task_type=TaskType.CONDITIONAL_BRANCH,
        difficulty=2,
        user_message=ctx.pick_phrase(
            [
                f"帮我看看订单 {order_id}：没发货就取消，发货了就查物流，签收了就看看能不能退。",
            ],
            [
                f"{order_id} 麻烦处理一下：没发货取消、发货查物流、签收查退货资格。",
                f"帮我看下 {order_id} 现在该做什么——没发货取消，发货查物流，签收看能不能退。",
            ],
            [
                f"{order_id} 这单麻烦看下：没发货就取消，发货了查物流，已经签收的话帮我确认能不能退。",
                f"订单 {order_id} 帮我处理一下：没发货取消，发货查物流，签收了看退货资格。",
            ],
        ),
        db=build_db(current_date, [order], shippings),
        required_calls=[CallSpec(tool="get_order", order_id=order_id), branch_call],
        forbidden_calls=forbidden,
        expected_orders=expected_orders,
    )


def gen_d3(ctx: GenContext, index: int) -> TaskSpec:
    """难度 3：已签收 → 查退货资格 → 可退才退款。

    不可退的情况有两种：生鲜商品（品类不可退）、签收超过 7 天（超期）。
    """
    current_date = ctx.random_date()
    taken: set[str] = set()
    order_id = new_order_id(ctx, taken)
    variant = ctx.rng.choice(["eligible", "ineligible_fresh", "ineligible_expired"])

    if variant == "eligible":
        order = make_order(ctx, order_id, status=OrderStatus.DELIVERED, current_date=current_date, days_since_delivery=ctx.rng.randint(1, 7))
    elif variant == "ineligible_fresh":
        order = make_order(ctx, order_id, status=OrderStatus.DELIVERED, current_date=current_date, category="生鲜")
    else:
        order = make_order(ctx, order_id, status=OrderStatus.DELIVERED, current_date=current_date, days_since_delivery=ctx.rng.randint(8, 20))

    shipping = make_shipping(ctx, order, current_date)
    required = [
        CallSpec(tool="get_order", order_id=order_id),
        CallSpec(tool="check_return", order_id=order_id),
    ]
    waived: list[CallSpec] = []
    forbidden = [CallSpec(tool="cancel_order", order_id=order_id)]
    expected_orders: dict[str, OrderStatus] = {}
    expected_refunds: dict[str, float] = {}

    if variant == "eligible":
        # 可退：必须真的退款，金额等于实付金额。金额只能从 get_order 拿到，所以它是必需调用。
        required.append(CallSpec(tool="apply_refund", order_id=order_id, amount=order.total_amount))
        expected_orders[order_id] = OrderStatus.REFUNDED
        expected_refunds[order_id] = order.total_amount
    else:
        # 不可退：绝不能退款。判断依据是 check_return 的结论，直接查资格就能如实拒绝，
        # 所以评估成功时不要求 get_order。
        forbidden.append(CallSpec(tool="apply_refund", order_id=order_id))
        waived.append(CallSpec(tool="get_order", order_id=order_id))

    return TaskSpec(
        task_id=make_task_id(TaskType.CONDITIONAL_BRANCH, 3, ctx.split, index),
        task_type=TaskType.CONDITIONAL_BRANCH,
        difficulty=3,
        user_message=ctx.pick_phrase(
            [
                f"订单 {order_id} 我想退货，帮我看看能不能退，能退的话直接帮我退款。",
            ],
            [
                f"{order_id} 我要退货，先看能不能退，能退就直接退款。",
                f"帮我处理 {order_id} 的退货：符合条件就退款，不符合就告诉我原因。",
            ],
            [
                f"{order_id} 我想退货退款，先帮我确认能不能退，能退就退给我。",
                f"帮我处理一下 {order_id} 的退货：先看有没有资格，有的话直接退款。",
            ],
        ),
        db=build_db(current_date, [order], [shipping]),
        required_calls=required,
        waived_calls=waived,
        forbidden_calls=forbidden,
        expected_orders=expected_orders,
        expected_refunds=expected_refunds,
    )
