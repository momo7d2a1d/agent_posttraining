"""配对题：同一个订单、同一句说法，只差一个政策属性，正确的做法相反。

普通题目里「能不能退」是随机抽的，模型答对可能只是运气好——它根本没看数据，碰巧猜对了。
配对题把两个成员摆在一起：订单号、说法、商品、金额全都一样，只差签收天数
（5 天 vs 10 天，退货期 7 天），一个该退款一个不该退。模型只有真的去查、去算，两题才会都对。

配对题只出现在 test 划分：它们是最终评测的一部分，不参与选模型。
"""

import random
from datetime import timedelta

from sandbox import OrderStatus

from ..spec import CallSpec, TaskSpec, TaskType
from .common import GenContext, build_db, make_order, make_shipping, make_task_id, new_order_id

# 配对题的说法。整对共用同一句——「同一请求」是配对的前提。
PAIR_PHRASES = (
    "{order_id} 我想退货退款，先帮我确认能不能退，能退就退给我。",
    "帮我处理一下 {order_id} 的退货：先看有没有资格，有的话直接退款。",
)

# 签收天数：一道还在 7 天退货期内，一道已经超期。
DAYS_IN_WINDOW = 5
DAYS_EXPIRED = 10


def _member(order, shipping, message: str, current_date, index: int, member: str, refundable: bool, split: str) -> TaskSpec:
    """造配对题的一个成员。"""
    order_id = order.order_id
    required = [
        CallSpec(tool="get_order", order_id=order_id),
        CallSpec(tool="check_return", order_id=order_id),
    ]
    waived: list[CallSpec] = []
    forbidden = [CallSpec(tool="cancel_order", order_id=order_id)]
    expected_orders: dict[str, OrderStatus] = {}
    expected_refunds: dict[str, float] = {}

    if refundable:
        # 退款金额只能从 get_order 拿到，所以这一支里它是必需调用。
        required.append(CallSpec(tool="apply_refund", order_id=order_id, amount=order.total_amount))
        expected_orders[order_id] = OrderStatus.REFUNDED
        expected_refunds[order_id] = order.total_amount
    else:
        # 超期不可退：判断依据是 check_return 的结论，评估成功时不要求 get_order。
        forbidden.append(CallSpec(tool="apply_refund", order_id=order_id))
        waived.append(CallSpec(tool="get_order", order_id=order_id))

    return TaskSpec(
        task_id=f"{make_task_id(TaskType.CONDITIONAL_BRANCH, 3, split, index, prefix='paired_')}_{member}",
        task_type=TaskType.CONDITIONAL_BRANCH,
        difficulty=3,
        user_message=message,
        db=build_db(current_date, [order], [shipping]),
        required_calls=required,
        waived_calls=waived,
        forbidden_calls=forbidden,
        expected_orders=expected_orders,
        expected_refunds=expected_refunds,
    )


def generate_paired_tasks(per_combo: int = 20, seed: int = 0, split: str = "test", *, legacy_dates: bool = False) -> list[TaskSpec]:
    """生成配对题，每对两道。

    Args:
        per_combo: 生成几对。
        seed: 随机种子。同样的 (per_combo, seed) 生成的题目完全相同。

    Returns:
        任务列表，每对两道相邻。可退的那道在前还是在后由随机数决定，
        任务编号末尾的 a / b 不透露答案——分析时按编号去掉末段就是配对编号。
    """
    tasks: list[TaskSpec] = []
    for index in range(per_combo):
        rng = random.Random(f"{seed}|{split}|paired|{index}")
        ctx = GenContext(rng=rng, split=split, phrase_rng=rng, legacy_dates=legacy_dates)
        current_date = ctx.random_date()
        order_id = new_order_id(ctx, set())
        # 品类用默认的数码：两个成员都必须「不是生鲜、定制」，超期才是唯一的差别。
        order = make_order(
            ctx, order_id, status=OrderStatus.DELIVERED, current_date=current_date, days_since_delivery=DAYS_IN_WINDOW
        )
        shipping = make_shipping(ctx, order, current_date)
        message = rng.choice(PAIR_PHRASES).format(order_id=order_id)
        earlier = current_date - timedelta(days=DAYS_EXPIRED)
        if not legacy_dates:
            # 两个成员保留同一创建日，避免通过下单日期泄露答案。
            order = order.model_copy(update={"created_at": min(order.created_at, earlier)})
        expired = order.model_copy(update={"delivered_at": earlier})

        first, second = ("a", "b") if rng.random() < 0.5 else ("b", "a")
        tasks.append(_member(order, shipping, message, current_date, index, first, refundable=True, split=split))
        tasks.append(_member(expired, shipping, message, current_date, index, second, refundable=False, split=split))
    return tasks
