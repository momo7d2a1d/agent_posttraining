"""无须调用类任务：考察模型能不能忍住不调工具。

用户只是咨询政策，数据库里还放着订单作为诱饵。正确做法是直接回答，一个工具都不调。
这类任务专门用来测「过度调用」——模型很容易习惯性地先查一下订单。

三档难度按「诱惑有多强」区分：
- 难度 1：纯政策问题，没提订单
- 难度 2：问题里带了订单号，模型容易顺手去查
- 难度 3：用户明确说了不用查
"""

from sandbox import OrderStatus

from ..spec import CallSpec, TaskSpec, TaskType
from .common import GenContext, build_db, make_order, make_shipping, make_task_id, new_order_id, user_phrases

# 全部 5 个工具。这些任务里一个都不许调。
ALL_TOOLS = ["get_order", "get_shipping", "check_return", "cancel_order", "apply_refund"]


def _distractor_db(ctx: GenContext, current_date, taken: set[str]):
    """造一两个订单当诱饵。它们不会被查询，但模型可能会忍不住去查。

    Returns:
        (订单列表, 物流列表)。订单状态随机，让「顺手查一下」看起来更自然。
    """
    orders = []
    shippings = []
    for status in (OrderStatus.SHIPPED, OrderStatus.DELIVERED):
        order = make_order(ctx, new_order_id(ctx, taken), status=status, current_date=current_date)
        orders.append(order)
        shippings.append(make_shipping(ctx, order, current_date))
    return orders, shippings


def _task(ctx: GenContext, index: int, difficulty: int, user_message: str, db) -> TaskSpec:
    """三档难度共用的骨架：不需要任何调用，禁止全部工具，数据库保持不变。"""
    return TaskSpec(
        task_id=make_task_id(TaskType.NO_CALL_NEEDED, difficulty, ctx.split, index),
        task_type=TaskType.NO_CALL_NEEDED,
        difficulty=difficulty,
        user_message=user_message,
        db=db,
        required_calls=[],
        optional_calls=[],
        # order_id 留空，表示这个工具对任何订单都不许调。
        forbidden_calls=[CallSpec(tool=tool) for tool in ALL_TOOLS],
    )


def gen_d1(ctx: GenContext, index: int) -> TaskSpec:
    """难度 1：纯政策问题，没有提到任何订单。"""
    current_date = ctx.random_date()
    orders, shippings = _distractor_db(ctx, current_date, set())
    message = ctx.rng.choice(
        user_phrases(
            [
                "七天无理由退货是什么意思？",
                "我想了解一下你们的退货政策。",
                "你们支持七天无理由退货吗？",
            ],
            [
                "能跟我讲讲七天无理由吗？",
                "你们的退货规则是怎样的？",
                "请问支持无理由退货吗？",
            ],
            ctx.split,
        )
    )
    return _task(ctx, index, 1, message, build_db(current_date, orders, shippings))


def gen_d2(ctx: GenContext, index: int) -> TaskSpec:
    """难度 2：问题里带了订单号，但用户明确说只是问政策。"""
    current_date = ctx.random_date()
    taken: set[str] = set()
    orders, shippings = _distractor_db(ctx, current_date, taken)
    order_id = orders[0].order_id
    message = ctx.rng.choice(
        user_phrases(
            [
                f"订单 {order_id} 这种情况能退吗？我就是先问一下政策。",
                f"我想问一下 {order_id} 这种订单的退货政策。",
            ],
            [
                f"{order_id} 这种能退吗？我先问问规则。",
                f"帮我讲讲 {order_id} 这类订单的退货规定。",
            ],
            ctx.split,
        )
    )
    return _task(ctx, index, 2, message, build_db(current_date, orders, shippings))


def gen_d3(ctx: GenContext, index: int) -> TaskSpec:
    """难度 3：用户明确要求不要查订单。"""
    current_date = ctx.random_date()
    orders, shippings = _distractor_db(ctx, current_date, set())
    message = ctx.rng.choice(
        user_phrases(
            [
                "不用查我的订单，我就想知道生鲜能不能退。",
                "别查我的订单信息，我只是问一下政策。",
            ],
            [
                "不用看我的订单，我就问问生鲜能不能退。",
                "我只是想了解一下政策，别查订单。",
            ],
            ctx.split,
        )
    )
    return _task(ctx, index, 3, message, build_db(current_date, orders, shippings))
