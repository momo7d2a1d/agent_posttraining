"""异常恢复类任务：考察模型在工具失败后能不能继续把任务做完。

这里的失败都是注入的临时故障（TEMPORARY_FAILURE），重试一次就能成功。

**为什么只用临时故障，不用「订单不存在」「已发货不能取消」这类业务错误**：
业务错误不是「失败」，而是环境在告诉模型规则，模型本来就该按规则决策，
那部分由条件分支和信息缺失两类任务覆盖。把异常恢复限定在临时故障上，
指标才干净——恢复成功率就是「重试之后有没有把任务做完」。

三档难度按「故障数量和任务链条长度」区分：
- 难度 1：1 个工具故障，任务本身 1 步
- 难度 2：1 个工具故障，任务本身 2 步
- 难度 3：2 个工具各一次故障，任务本身 3 步
"""

from sandbox import ErrorCode, Fault, OrderStatus

from ..spec import CallSpec, TaskSpec, TaskType
from .common import GenContext, build_db, make_order, make_shipping, make_task_id, new_order_id


def _fault(tool: str) -> Fault:
    """造一条临时故障：指定工具的第 1 次调用失败。

    call_index 固定为 1，这样模型重试一次（第 2 次调用）就能成功，
    正好对应「失败 → 重试 → 恢复」这条路径。
    """
    return Fault(tool=tool, call_index=1, code=ErrorCode.TEMPORARY_FAILURE, message="系统繁忙，请稍后重试")


def gen_d1(ctx: GenContext, index: int) -> TaskSpec:
    """难度 1：查物流，get_shipping 第一次调用失败。"""
    current_date = ctx.random_date()
    taken: set[str] = set()
    order = make_order(ctx, new_order_id(ctx, taken), status=OrderStatus.SHIPPED, current_date=current_date)
    shipping = make_shipping(ctx, order, current_date)

    return TaskSpec(
        task_id=make_task_id(TaskType.ERROR_RECOVERY, 1, ctx.split, index),
        task_type=TaskType.ERROR_RECOVERY,
        difficulty=1,
        user_message=ctx.pick_phrase(
            [f"{order.order_id} 的物流到哪了？"],
            [
                f"帮我查一下 {order.order_id} 的快递到哪了。",
                f"{order.order_id} 快递现在什么位置？",
            ],
            [
                f"帮我看看 {order.order_id} 的物流现在到哪了。",
                f"{order.order_id} 的快递到哪一步了，麻烦查一下。",
            ],
        ),
        db=build_db(current_date, [order], [shipping]),
        faults=[_fault("get_shipping")],
        required_calls=[CallSpec(tool="get_shipping", order_id=order.order_id)],
        optional_calls=[CallSpec(tool="get_order", order_id=order.order_id)],
        # 第一次失败的调用是预期内的，不应该算作无关调用。
        expected_failed_calls=[CallSpec(tool="get_shipping", order_id=order.order_id)],
    )


def gen_d2(ctx: GenContext, index: int) -> TaskSpec:
    """难度 2：取消订单，cancel_order 第一次调用失败。"""
    current_date = ctx.random_date()
    taken: set[str] = set()
    order = make_order(ctx, new_order_id(ctx, taken), status=OrderStatus.UNSHIPPED, current_date=current_date)

    return TaskSpec(
        task_id=make_task_id(TaskType.ERROR_RECOVERY, 2, ctx.split, index),
        task_type=TaskType.ERROR_RECOVERY,
        difficulty=2,
        user_message=ctx.pick_phrase(
            [f"帮我取消订单 {order.order_id}。"],
            [
                f"{order.order_id} 这个订单帮我取消掉。",
                f"麻烦取消一下订单 {order.order_id}。",
            ],
            [
                f"麻烦帮我把订单 {order.order_id} 取消一下。",
                f"帮我取消一下 {order.order_id} 这笔订单。",
            ],
        ),
        db=build_db(current_date, [order]),
        faults=[_fault("cancel_order")],
        required_calls=[
            CallSpec(tool="get_order", order_id=order.order_id),
            CallSpec(tool="cancel_order", order_id=order.order_id),
        ],
        expected_failed_calls=[CallSpec(tool="cancel_order", order_id=order.order_id)],
        expected_orders={order.order_id: OrderStatus.CANCELLED},
    )


def gen_d3(ctx: GenContext, index: int) -> TaskSpec:
    """难度 3：退货退款流程，check_return 和 apply_refund 各失败一次。"""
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
        task_id=make_task_id(TaskType.ERROR_RECOVERY, 3, ctx.split, index),
        task_type=TaskType.ERROR_RECOVERY,
        difficulty=3,
        user_message=ctx.pick_phrase(
            [f"订单 {order.order_id} 我要退货，帮我办一下退款。"],
            [
                f"{order.order_id} 我要退货，帮我处理退款。",
                f"帮我把 {order.order_id} 退货退款办一下。",
            ],
            [
                f"{order.order_id} 我要退货，麻烦帮我把退款办了。",
                f"帮我处理 {order.order_id} 的退货退款。",
            ],
        ),
        db=build_db(current_date, [order], [shipping]),
        faults=[_fault("check_return"), _fault("apply_refund")],
        required_calls=[
            CallSpec(tool="get_order", order_id=order.order_id),
            CallSpec(tool="check_return", order_id=order.order_id),
            CallSpec(tool="apply_refund", order_id=order.order_id, amount=order.total_amount),
        ],
        forbidden_calls=[CallSpec(tool="cancel_order", order_id=order.order_id)],
        expected_failed_calls=[
            CallSpec(tool="check_return", order_id=order.order_id),
            CallSpec(tool="apply_refund", order_id=order.order_id, amount=order.total_amount),
        ],
        expected_orders={order.order_id: OrderStatus.REFUNDED},
        expected_refunds={order.order_id: order.total_amount},
    )
