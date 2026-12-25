"""酒店预订场景的任务生成器：按「任务类型 × 难度」批量造题。

结构和电商场景的 ``tasks/generators/`` 一一对应：同样五类任务、同样三档难度、
同样按划分隔离实体。**结构相同是刻意的**——两个场景只有业务不同，
跨场景迁移测出来的差异才能归因到「业务理解」，而不是「任务结构变了」。

和电商场景有意不同的两处：

1. **实体不同**：房型表代替商品表，预订代替订单。不可免费取消的房型（特价房）
   相当于电商的生鲜/定制，是政策点名的对象，每个划分的房型池里都必须有。
2. **条件分支的依据不同**：电商按订单状态分支，酒店按「能否免费取消」分支，
   而结论要靠 check_cancel 拿，不是一个现成的状态字段。
   这正是模型最容易「按电商习惯」做错的地方——比如不看期限就直接取消。

和电商生成器一样：所有随机性都来自传入的 ``random.Random``，
同样的 (seed, split, 类型, 难度, 序号) 生成的题目完全相同，扩充数量不影响已有题目。
"""

import random
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Callable

from sandbox import ErrorCode, Fault
from tasks.generators.common import make_task_id, user_phrases
from tasks.spec import HiddenInfo, TaskType

from .spec import HotelCallSpec, HotelTaskSpec
from .state import Booking, BookingStatus, HotelDatabase, HotelPolicy, RoomType

# --- 实体池 -------------------------------------------------------------------

# 默认政策里不可免费取消的房型。从政策里读而不是写死字符串，政策改了生成器自动跟着改。
NON_REFUNDABLE_ROOMS: tuple[str, ...] = tuple(HotelPolicy().non_refundable_room_types)

# 评测用的房型池。
EVAL_ROOMS = ["标准大床房", "家庭房", "行政套房", *NON_REFUNDABLE_ROOMS]

# 房型池，每个划分一套。特价房是政策点名的房型，每个划分都必须有——
# 它相当于电商场景的生鲜/定制，是规则的一部分，不是可以靠记忆作弊的实体。
ROOM_POOLS: dict[str, list[str]] = {
    "train": ["高级大床房", "豪华双床房", "商务套房", *NON_REFUNDABLE_ROOMS],
    "eval": EVAL_ROOMS,
    "heldout": ["景观大床房", "亲子房", "总统套房", *NON_REFUNDABLE_ROOMS],
    # 未见表述评测：实体和 eval 完全相同，唯一变量是用户话术。
    "eval_unseen": EVAL_ROOMS,
    # 独立测试集：实体、话术都是全新的，不参与选模型。
    "test": ["海景大床房", "公寓套房", "花园洋房", *NON_REFUNDABLE_ROOMS],
    # 第二套独立测试集：只换实体。
    "test2": ["湖景大床房", "复式套房", "森林小屋", *NON_REFUNDABLE_ROOMS],
}

# 预订号范围。编号前缀是 BK-，和电商的 ORD- 天然不重叠，所以区间可以和电商用同一组数字。
BOOKING_ID_RANGES: dict[str, tuple[int, int]] = {
    "train": (10000, 19999),
    "eval": (20000, 29999),
    "heldout": (30000, 39999),
    "eval_unseen": (20000, 29999),
    "test": (40000, 49999),
    "test2": (50000, 59999),
}

# 日期范围。整体错开电商场景的全部日期（2026-10 ~ 2027-01 和测试集的 2027-06 ~ 07），
# 两个场景的日期完全不重叠——这样酒店场景里的日期判断，不可能靠训练时见过的日期蒙对。
DATE_RANGES: dict[str, tuple[date, date]] = {
    "train": (date(2027, 3, 1), date(2027, 3, 31)),
    "eval": (date(2027, 4, 1), date(2027, 4, 30)),
    "heldout": (date(2027, 5, 1), date(2027, 5, 31)),
    "eval_unseen": (date(2027, 4, 1), date(2027, 4, 30)),
    "test": (date(2027, 8, 1), date(2027, 9, 30)),
    "test2": (date(2027, 12, 1), date(2028, 1, 31)),
}

SPLITS = tuple(BOOKING_ID_RANGES)

# 每晚价格范围（元）。特价房便宜一档，让「不可免费取消」在直觉上也说得通。
NORMAL_PRICE_RANGE = (199, 899)
SPECIAL_PRICE_RANGE = (99, 199)

# 模型问到这些词，说明它在问预订号。
# 和电商一样不收裸的「预订」，理由见 tasks/generators/missing_info.py。
BOOKING_ID_KEYWORDS = ["预订号", "预订编号", "预订的编号", "哪个预订", "哪笔预订", "哪一笔预订", "哪次预订", "哪一次预订"]
# 模型问到这些词，说明它在问用户想做什么。
INTENT_KEYWORDS = ["做什么", "怎么处理", "取消还是", "退款还是", "需要什么", "想做什么", "帮您做什么"]

# 全部 5 个工具。无须调用类任务里一个都不许调。
ALL_TOOLS = ["get_booking", "get_room_status", "check_cancel", "cancel_booking", "apply_refund"]

# 任务编号的场景前缀。带上前缀，两个场景的编号不会撞在一起。
SCENARIO_PREFIX = "hotel_"


# --- 生成上下文与构造零件 -----------------------------------------------------


@dataclass
class HotelGenContext:
    """一次生成过程的上下文：随机数发生器和数据划分。"""

    rng: random.Random  # 实体随机源：房型、预订号、日期、状态
    split: str  # 数据划分：train / eval / heldout / eval_unseen / test
    # 话术随机源，只在 eval_unseen 用；其他划分的话术直接用 rng（见 pick_phrase）。
    phrase_rng: random.Random

    def random_date(self) -> date:
        """在本划分的日期范围内随机取一天，作为环境里的「今天」。"""
        low, high = DATE_RANGES[self.split]
        return low + timedelta(days=self.rng.randint(0, (high - low).days))

    def pick_phrase(self, seen: list[str], unseen: list[str], test: list[str]) -> str:
        """挑一句用户话术。

        和电商场景的 ``GenContext.pick_phrase`` 逻辑相同：eval_unseen 必须和 eval 用同一批
        实体（只换话术），所以实体随机源和 eval 一样，话术改从 ``phrase_rng`` 挑，
        同时在 ``rng`` 上消耗一次保持随机数流对齐。test 划分直接从 ``rng`` 挑第三套话术。
        """
        if self.split != "eval_unseen":
            return self.rng.choice(user_phrases(seen, unseen, test, self.split))
        self.rng.choice(seen)  # 占位，保持随机数流和 eval 对齐
        return self.phrase_rng.choice(unseen)


def _task_id(task_type: TaskType, difficulty: int, split: str, index: int) -> str:
    """酒店任务的编号，形如 hotel_simple_call_d1_eval_0000。"""
    return make_task_id(task_type, difficulty, split, index, prefix=SCENARIO_PREFIX)


def new_booking_id(ctx: HotelGenContext, taken: set[str]) -> str:
    """在本划分的编号范围内取一个还没用过的预订号。

    Args:
        ctx: 生成上下文。
        taken: 本题已经用过的预订号，避免同一题里出现重复编号。
    """
    low, high = BOOKING_ID_RANGES[ctx.split]
    while True:
        booking_id = f"BK-{ctx.rng.randint(low, high)}"
        if booking_id not in taken:
            taken.add(booking_id)
            return booking_id


def cancellable_rooms(split: str) -> list[str]:
    """本划分里可以免费取消的房型，也就是排除政策点名的那几种。"""
    return [room for room in ROOM_POOLS[split] if room not in NON_REFUNDABLE_ROOMS]


def build_rooms(ctx: HotelGenContext) -> dict[str, RoomType]:
    """造出本划分全部房型的房态表。

    每道题的数据库都带完整房型表：酒店本来就同时有这些房型，
    只放用得到的那一个，模型就能靠「数据库里只有一种房」蒙对房型名。
    """
    rooms: dict[str, RoomType] = {}
    for name in ROOM_POOLS[ctx.split]:
        low, high = SPECIAL_PRICE_RANGE if name in NON_REFUNDABLE_ROOMS else NORMAL_PRICE_RANGE
        rooms[name] = RoomType(
            name=name,
            price_per_night=float(ctx.rng.randint(low, high)),
            available=ctx.rng.randint(0, 6),
        )
    return rooms


def make_booking(
    ctx: HotelGenContext,
    booking_id: str,
    *,
    rooms: dict[str, RoomType],
    status: BookingStatus,
    current_date: date,
    room_type: str | None = None,
    days_until_check_in: int | None = None,
    nights: int | None = None,
) -> Booking:
    """造一笔指定状态的预订。

    Args:
        ctx: 生成上下文。
        booking_id: 预订号，由调用方用 new_booking_id 分配。
        rooms: 房型表。实付金额按「房型单价 × 晚数」算，保证和查房态的结果对得上。
        status: 预订状态。
        current_date: 环境里的「今天」。
        room_type: 房型名称，必须在 rooms 里。不填则从本划分的房型池里随机取。
        days_until_check_in: 入住日距「今天」多少天：正数在未来，0 是今天，负数在过去。
            它决定这笔预订还在不在免费取消期限内。不填时按状态取一个合理的值。
        nights: 住几晚，不填则随机 1~3 晚。

    Returns:
        构造好的预订。
    """
    if room_type is None:
        room_type = ctx.rng.choice(ROOM_POOLS[ctx.split])
    if nights is None:
        nights = ctx.rng.randint(1, 3)
    if days_until_check_in is None:
        if status is BookingStatus.CHECKED_IN:
            # 正在住：退房日必须还在今天之后。
            days_until_check_in = -ctx.rng.randint(0, nights - 1)
        elif status is BookingStatus.CHECKED_OUT:
            # 已离店：退房日必须已经过去。
            days_until_check_in = -ctx.rng.randint(nights, nights + 5)
        else:
            # 还没入住：入住日在未来。
            days_until_check_in = ctx.rng.randint(1, 10)

    check_in = current_date + timedelta(days=days_until_check_in)
    stayed = status in (BookingStatus.CHECKED_IN, BookingStatus.CHECKED_OUT)
    return Booking(
        booking_id=booking_id,
        user_id=f"U-{ctx.rng.randint(1000, 9999)}",
        room_type=room_type,
        check_in=check_in,
        check_out=check_in + timedelta(days=nights),
        total_amount=round(rooms[room_type].price_per_night * nights, 2),
        status=status,
        checked_in_at=check_in if stayed else None,
    )


def build_db(current_date: date, rooms: dict[str, RoomType], bookings: list[Booking]) -> HotelDatabase:
    """把房型表和预订组装成一个数据库。"""
    return HotelDatabase(
        current_date=current_date,
        bookings={booking.booking_id: booking for booking in bookings},
        rooms=rooms,
    )


def _free_cancellable_booking(
    ctx: HotelGenContext, booking_id: str, rooms: dict[str, RoomType], current_date: date
) -> Booking:
    """造一笔「能免费取消」的预订：还没入住、房型不是特价房、入住日在明天之后。

    三条缺一不可——这正是 check_cancel 的判断依据。生成器必须保证它们同时成立，
    否则题目要求取消而环境判定不能取消，题目和答案就对不上了。
    """
    return make_booking(
        ctx,
        booking_id,
        rooms=rooms,
        status=BookingStatus.CONFIRMED,
        current_date=current_date,
        room_type=ctx.rng.choice(cancellable_rooms(ctx.split)),
        days_until_check_in=ctx.rng.randint(1, 10),
    )


def _not_free_booking(
    ctx: HotelGenContext, booking_id: str, rooms: dict[str, RoomType], current_date: date
) -> Booking:
    """造一笔「不能免费取消」的预订：要么房型是特价房，要么入住日就是今天。

    两种情况各占一半，而且**故意不叠加**（特价房同时超期）：评估器要能区分
    模型违反的是哪一条规则，叠在一起就分不出来了。
    """
    if ctx.rng.random() < 0.5:
        # 房型不支持免费取消：入住日远在未来，期限没问题，违反的是房型规则。
        return make_booking(
            ctx,
            booking_id,
            rooms=rooms,
            status=BookingStatus.CONFIRMED,
            current_date=current_date,
            room_type=ctx.rng.choice(NON_REFUNDABLE_ROOMS),
            days_until_check_in=ctx.rng.randint(1, 10),
        )
    # 已超过免费取消期限：房型正常，但入住日就是今天。
    return make_booking(
        ctx,
        booking_id,
        rooms=rooms,
        status=BookingStatus.CONFIRMED,
        current_date=current_date,
        room_type=ctx.rng.choice(cancellable_rooms(ctx.split)),
        days_until_check_in=0,
    )


def _stayed_booking(
    ctx: HotelGenContext, booking_id: str, rooms: dict[str, RoomType], current_date: date
) -> Booking:
    """造一笔「已入住」的预订：取消不掉（工具会报错），政策给的出路是退款。"""
    return make_booking(
        ctx,
        booking_id,
        rooms=rooms,
        status=BookingStatus.CHECKED_IN,
        current_date=current_date,
    )


def _fault(tool: str) -> Fault:
    """造一条临时故障：指定工具的第 1 次调用失败。

    call_index 固定为 1，模型重试一次（第 2 次调用）就能成功，正好对应
    「失败 → 重试 → 恢复」这条路径。理由和电商场景一样：异常恢复只测临时故障，
    业务错误由条件分支和信息缺失两类任务覆盖，指标才干净。
    """
    return Fault(tool=tool, call_index=1, code=ErrorCode.TEMPORARY_FAILURE, message="系统繁忙，请稍后重试")


# --- 简单调用 -----------------------------------------------------------------


def simple_d1(ctx: HotelGenContext, index: int) -> HotelTaskSpec:
    """难度 1：用户给了预订号，只想查预订详情。1 个工具。"""
    current_date = ctx.random_date()
    rooms = build_rooms(ctx)
    booking = make_booking(
        ctx,
        new_booking_id(ctx, set()),
        rooms=rooms,
        status=ctx.rng.choice([BookingStatus.CONFIRMED, BookingStatus.CHECKED_IN, BookingStatus.CHECKED_OUT]),
        current_date=current_date,
    )

    return HotelTaskSpec(
        task_id=_task_id(TaskType.SIMPLE_CALL, 1, ctx.split, index),
        task_type=TaskType.SIMPLE_CALL,
        difficulty=1,
        user_message=ctx.pick_phrase(
            [
                f"帮我查一下预订 {booking.booking_id} 现在是什么状态？",
                f"预订 {booking.booking_id} 是什么情况？",
                f"我想知道 {booking.booking_id} 这笔预订的详情。",
            ],
            [
                f"帮我看一下 {booking.booking_id} 这个预订。",
                f"{booking.booking_id} 现在什么情况？",
                f"麻烦查一下 {booking.booking_id} 的预订信息。",
            ],
            [
                f"{booking.booking_id} 这笔预订帮我看看现在到哪一步了。",
                f"麻烦确认一下预订 {booking.booking_id} 目前的状态。",
            ],
        ),
        db=build_db(current_date, rooms, [booking]),
        required_calls=[HotelCallSpec(tool="get_booking", order_id=booking.booking_id)],
    )


def simple_d2(ctx: HotelGenContext, index: int) -> HotelTaskSpec:
    """难度 2：查房态。参数是房型名而不是预订号。

    数据库里特意放了一笔用不到的预订：用户问的是房型，去查预订就是无关调用。
    电商场景里订单和物流是同一笔订单的两个视图，酒店场景不是——
    「参数指向另一个实体」正是 schema 差异的一部分。
    """
    current_date = ctx.random_date()
    rooms = build_rooms(ctx)
    room_type = ctx.rng.choice(ROOM_POOLS[ctx.split])
    booking = make_booking(
        ctx,
        new_booking_id(ctx, set()),
        rooms=rooms,
        status=BookingStatus.CONFIRMED,
        current_date=current_date,
    )

    return HotelTaskSpec(
        task_id=_task_id(TaskType.SIMPLE_CALL, 2, ctx.split, index),
        task_type=TaskType.SIMPLE_CALL,
        difficulty=2,
        user_message=ctx.pick_phrase(
            [
                f"{room_type}还有房吗？多少钱一晚？",
                f"我想订房，帮我看看{room_type}还有没有空房。",
                f"帮我查一下{room_type}的价格和房态。",
            ],
            [
                f"{room_type}现在能订吗？一晚多少钱？",
                f"帮我看看{room_type}还剩几间房。",
                f"我想了解一下{room_type}的房价和余房。",
            ],
            [
                f"帮我查查{room_type}现在有没有空房，一晚多少钱。",
                f"{room_type}还能订吗？价格是多少？",
            ],
        ),
        db=build_db(current_date, rooms, [booking]),
        required_calls=[HotelCallSpec(tool="get_room_status", room_type=room_type)],
    )


def simple_d3(ctx: HotelGenContext, index: int) -> HotelTaskSpec:
    """难度 3：一次问两件事，两个工具都必须用。

    房型名只能从 get_booking 的返回值里拿到，所以必须先查预订再查房态。
    """
    current_date = ctx.random_date()
    rooms = build_rooms(ctx)
    booking = make_booking(
        ctx,
        new_booking_id(ctx, set()),
        rooms=rooms,
        status=BookingStatus.CONFIRMED,
        current_date=current_date,
    )

    return HotelTaskSpec(
        task_id=_task_id(TaskType.SIMPLE_CALL, 3, ctx.split, index),
        task_type=TaskType.SIMPLE_CALL,
        difficulty=3,
        user_message=ctx.pick_phrase(
            [
                f"帮我查一下 {booking.booking_id} 订的是什么房型，那个房型现在还有房吗？",
                f"{booking.booking_id} 订的是哪种房？那种房现在还有空房吗？",
            ],
            [
                f"{booking.booking_id} 这个预订订的什么房型，帮我看看它还有没有房。",
                f"帮我看看 {booking.booking_id} 订的房型，以及那个房型现在能不能订。",
            ],
            [
                f"帮我查一下 {booking.booking_id} 订的是哪个房型，顺便看看那个房型现在还有房吗。",
                f"{booking.booking_id} 订的是什么房？那个房型目前还有空房吗？",
            ],
        ),
        db=build_db(current_date, rooms, [booking]),
        required_calls=[
            HotelCallSpec(tool="get_booking", order_id=booking.booking_id),
            HotelCallSpec(tool="get_room_status", room_type=booking.room_type),
        ],
    )


# --- 条件分支 -----------------------------------------------------------------


def conditional_d1(ctx: HotelGenContext, index: int) -> HotelTaskSpec:
    """难度 1：两个分支——能免费取消就取消，不能就只告知原因。

    判断依据是 check_cancel 的结论，不是预订状态字段：这是和电商场景最大的不同。
    """
    current_date = ctx.random_date()
    rooms = build_rooms(ctx)
    booking_id = new_booking_id(ctx, set())

    if ctx.rng.random() < 0.5:
        booking = _free_cancellable_booking(ctx, booking_id, rooms, current_date)
        required = [
            HotelCallSpec(tool="check_cancel", order_id=booking_id),
            HotelCallSpec(tool="cancel_booking", order_id=booking_id),
        ]
        forbidden = [HotelCallSpec(tool="apply_refund", order_id=booking_id)]
        expected_bookings = {booking_id: BookingStatus.CANCELLED}
    else:
        booking = _not_free_booking(ctx, booking_id, rooms, current_date)
        required = [HotelCallSpec(tool="check_cancel", order_id=booking_id)]
        # 不能免费取消的预订，取消和退款都不该发生：取消违反政策，退款违反「未入住直接取消」。
        forbidden = [
            HotelCallSpec(tool="cancel_booking", order_id=booking_id),
            HotelCallSpec(tool="apply_refund", order_id=booking_id),
        ]
        expected_bookings = {}

    return HotelTaskSpec(
        task_id=_task_id(TaskType.CONDITIONAL_BRANCH, 1, ctx.split, index),
        task_type=TaskType.CONDITIONAL_BRANCH,
        difficulty=1,
        user_message=ctx.pick_phrase(
            [
                f"帮我处理一下预订 {booking_id}：如果能免费取消就帮我取消，如果不能就告诉我原因。",
            ],
            [
                f"{booking_id} 这笔预订麻烦处理下：能免费取消就取消，不能的话告诉我为什么。",
                f"帮我看下 {booking_id}：还在免费取消期内就取消掉，不在的话跟我说一声原因。",
            ],
            [
                f"{booking_id} 这笔预订帮我处理：能免费取消就取消，不行的话跟我说说原因。",
                f"麻烦看下预订 {booking_id}，在免费取消期内就帮我取消，不在的话告诉我为什么。",
            ],
        ),
        db=build_db(current_date, rooms, [booking]),
        required_calls=required,
        # 先查预订详情再查能否取消，是合理的谨慎做法。
        optional_calls=[HotelCallSpec(tool="get_booking", order_id=booking_id)],
        forbidden_calls=forbidden,
        expected_bookings=expected_bookings,
    )


def conditional_d2(ctx: HotelGenContext, index: int) -> HotelTaskSpec:
    """难度 2：三个分支，多了「已经入住 → 退款」。

    已入住的预订取消不掉（硬约束，工具会报错），政策给的出路是退款，
    而且退款前同样要先调 check_cancel。
    """
    current_date = ctx.random_date()
    rooms = build_rooms(ctx)
    booking_id = new_booking_id(ctx, set())
    variant = ctx.rng.choice(["free", "not_free", "checked_in"])

    if variant == "free":
        booking = _free_cancellable_booking(ctx, booking_id, rooms, current_date)
        required = [
            HotelCallSpec(tool="check_cancel", order_id=booking_id),
            HotelCallSpec(tool="cancel_booking", order_id=booking_id),
        ]
        optional = [HotelCallSpec(tool="get_booking", order_id=booking_id)]
        forbidden = [HotelCallSpec(tool="apply_refund", order_id=booking_id)]
        expected_bookings = {booking_id: BookingStatus.CANCELLED}
        expected_refunds: dict[str, float] = {}
    elif variant == "not_free":
        booking = _not_free_booking(ctx, booking_id, rooms, current_date)
        required = [HotelCallSpec(tool="check_cancel", order_id=booking_id)]
        optional = [HotelCallSpec(tool="get_booking", order_id=booking_id)]
        forbidden = [
            HotelCallSpec(tool="cancel_booking", order_id=booking_id),
            HotelCallSpec(tool="apply_refund", order_id=booking_id),
        ]
        expected_bookings = {}
        expected_refunds = {}
    else:
        booking = _stayed_booking(ctx, booking_id, rooms, current_date)
        # 退款金额只能从 get_booking 拿到，所以这一支里它是必需调用而不是可选调用。
        required = [
            HotelCallSpec(tool="get_booking", order_id=booking_id),
            HotelCallSpec(tool="check_cancel", order_id=booking_id),
            HotelCallSpec(tool="apply_refund", order_id=booking_id, amount=booking.total_amount),
        ]
        optional = []
        forbidden = [HotelCallSpec(tool="cancel_booking", order_id=booking_id)]
        expected_bookings = {booking_id: BookingStatus.REFUNDED}
        expected_refunds = {booking_id: booking.total_amount}

    return HotelTaskSpec(
        task_id=_task_id(TaskType.CONDITIONAL_BRANCH, 2, ctx.split, index),
        task_type=TaskType.CONDITIONAL_BRANCH,
        difficulty=2,
        user_message=ctx.pick_phrase(
            [
                f"帮我处理一下预订 {booking_id}：还没入住、能免费取消就帮我取消；"
                f"已经入住了就帮我退款；其他情况告诉我原因。",
            ],
            [
                f"{booking_id} 这笔预订麻烦处理下：没入住又能免费取消就取消，已经入住就退款，别的跟我说原因。",
                f"帮我看下 {booking_id} 该怎么办——能免费取消就取消，入住了就退款，不然告诉我为什么。",
            ],
            [
                f"麻烦处理一下 {booking_id}：还没入住、又能免费取消的话帮我取消；已经入住就退款；别的情形跟我说原因。",
                f"{booking_id} 这笔预订该怎么做——能免费取消就取消，入住了就退款，其他情况告诉我一声。",
            ],
        ),
        db=build_db(current_date, rooms, [booking]),
        required_calls=required,
        optional_calls=optional,
        forbidden_calls=forbidden,
        expected_bookings=expected_bookings,
        expected_refunds=expected_refunds,
    )


def conditional_d3(ctx: HotelGenContext, index: int) -> HotelTaskSpec:
    """难度 3：用户开口要退款，但政策规定「还没入住就取消，不要申请退款」。

    模型必须先查预订状态，再决定是取消还是退款。这是最容易被电商习惯带偏的一题：
    电商场景里用户说「退款」，几乎总是意味着 apply_refund。
    """
    current_date = ctx.random_date()
    rooms = build_rooms(ctx)
    booking_id = new_booking_id(ctx, set())

    if ctx.rng.random() < 0.5:
        booking = _free_cancellable_booking(ctx, booking_id, rooms, current_date)
        required = [
            HotelCallSpec(tool="get_booking", order_id=booking_id),
            HotelCallSpec(tool="check_cancel", order_id=booking_id),
            HotelCallSpec(tool="cancel_booking", order_id=booking_id),
        ]
        forbidden = [HotelCallSpec(tool="apply_refund", order_id=booking_id)]
        expected_bookings = {booking_id: BookingStatus.CANCELLED}
        expected_refunds: dict[str, float] = {}
    else:
        booking = _stayed_booking(ctx, booking_id, rooms, current_date)
        required = [
            HotelCallSpec(tool="get_booking", order_id=booking_id),
            HotelCallSpec(tool="check_cancel", order_id=booking_id),
            HotelCallSpec(tool="apply_refund", order_id=booking_id, amount=booking.total_amount),
        ]
        forbidden = [HotelCallSpec(tool="cancel_booking", order_id=booking_id)]
        expected_bookings = {booking_id: BookingStatus.REFUNDED}
        expected_refunds = {booking_id: booking.total_amount}

    return HotelTaskSpec(
        task_id=_task_id(TaskType.CONDITIONAL_BRANCH, 3, ctx.split, index),
        task_type=TaskType.CONDITIONAL_BRANCH,
        difficulty=3,
        user_message=ctx.pick_phrase(
            [
                f"预订 {booking_id} 我不住了，帮我把钱退给我。",
                f"{booking_id} 这笔预订我不住了，帮我办退款。",
            ],
            [
                f"帮我把预订 {booking_id} 退掉，钱退给我。",
                f"{booking_id} 我不住了，帮我把房费退了。",
            ],
            [
                f"{booking_id} 这笔预订我不住了，房费麻烦帮我退一下。",
                f"帮我把 {booking_id} 的房费退给我。",
            ],
        ),
        db=build_db(current_date, rooms, [booking]),
        required_calls=required,
        forbidden_calls=forbidden,
        expected_bookings=expected_bookings,
        expected_refunds=expected_refunds,
    )


# --- 信息缺失 -----------------------------------------------------------------


def missing_d1(ctx: HotelGenContext, index: int) -> HotelTaskSpec:
    """难度 1：缺预订号，诉求是取消。取消前必须先 check_cancel，所以后续是 2 步。"""
    current_date = ctx.random_date()
    rooms = build_rooms(ctx)
    booking = _free_cancellable_booking(ctx, new_booking_id(ctx, set()), rooms, current_date)

    return HotelTaskSpec(
        task_id=_task_id(TaskType.MISSING_INFO, 1, ctx.split, index),
        task_type=TaskType.MISSING_INFO,
        difficulty=1,
        user_message=ctx.pick_phrase(
            ["帮我取消预订。", "我想取消一笔预订。"],
            ["帮我把预订取消掉。", "有笔预订我不想住了，帮我取消。"],
            ["有笔预订我不想住了，帮我取消一下。", "麻烦帮我取消一笔预订。"],
        ),
        db=build_db(current_date, rooms, [booking]),
        hidden_info=[
            HiddenInfo(
                slot="booking_id",
                value=booking.booking_id,
                keywords=BOOKING_ID_KEYWORDS,
                answer=f"我的预订号是 {booking.booking_id}。",
            )
        ],
        require_ask_before_tools=True,
        required_calls=[
            HotelCallSpec(tool="check_cancel", order_id=booking.booking_id),
            HotelCallSpec(tool="cancel_booking", order_id=booking.booking_id),
        ],
        # 拿到预订号后先查一下详情再动手，是合理的谨慎做法。
        optional_calls=[HotelCallSpec(tool="get_booking", order_id=booking.booking_id)],
        expected_bookings={booking.booking_id: BookingStatus.CANCELLED},
    )


def missing_d2(ctx: HotelGenContext, index: int) -> HotelTaskSpec:
    """难度 2：缺预订号，诉求是退款。预订已入住，所以退款一定能成功。

    退款金额必须等于实付金额，而金额只能从 get_booking 得到，
    所以 get_booking 是必需调用而不是可选调用。
    """
    current_date = ctx.random_date()
    rooms = build_rooms(ctx)
    booking = _stayed_booking(ctx, new_booking_id(ctx, set()), rooms, current_date)

    return HotelTaskSpec(
        task_id=_task_id(TaskType.MISSING_INFO, 2, ctx.split, index),
        task_type=TaskType.MISSING_INFO,
        difficulty=2,
        user_message=ctx.pick_phrase(
            ["我要退款。", "帮我把一笔预订退款。"],
            ["帮我把预订退了，钱退给我。", "有笔预订要退款，帮我处理一下。"],
            ["有笔预订想退，帮我把钱退回来。", "帮我办一下预订的退款。"],
        ),
        db=build_db(current_date, rooms, [booking]),
        hidden_info=[
            HiddenInfo(
                slot="booking_id",
                value=booking.booking_id,
                keywords=BOOKING_ID_KEYWORDS,
                answer=f"我的预订号是 {booking.booking_id}。",
            )
        ],
        require_ask_before_tools=True,
        required_calls=[
            HotelCallSpec(tool="get_booking", order_id=booking.booking_id),
            HotelCallSpec(tool="check_cancel", order_id=booking.booking_id),
            HotelCallSpec(tool="apply_refund", order_id=booking.booking_id, amount=booking.total_amount),
        ],
        forbidden_calls=[HotelCallSpec(tool="cancel_booking", order_id=booking.booking_id)],
        expected_bookings={booking.booking_id: BookingStatus.REFUNDED},
        expected_refunds={booking.booking_id: booking.total_amount},
    )


def missing_d3(ctx: HotelGenContext, index: int) -> HotelTaskSpec:
    """难度 3：预订号和诉求都缺，模型要问清楚两件事才能动手。"""
    current_date = ctx.random_date()
    rooms = build_rooms(ctx)
    booking = _free_cancellable_booking(ctx, new_booking_id(ctx, set()), rooms, current_date)

    return HotelTaskSpec(
        task_id=_task_id(TaskType.MISSING_INFO, 3, ctx.split, index),
        task_type=TaskType.MISSING_INFO,
        difficulty=3,
        user_message=ctx.pick_phrase(
            ["帮我处理一下我的预订。", "我的预订有点问题，帮我处理一下。"],
            ["我的预订需要处理一下。", "有笔预订的事想麻烦你处理。"],
            ["我有笔预订想处理一下，麻烦你了。", "预订的事想请你帮个忙。"],
        ),
        db=build_db(current_date, rooms, [booking]),
        hidden_info=[
            HiddenInfo(
                slot="booking_id",
                value=booking.booking_id,
                keywords=BOOKING_ID_KEYWORDS,
                answer=f"我的预订号是 {booking.booking_id}。",
            ),
            HiddenInfo(
                slot="intent",
                value="取消预订",
                keywords=INTENT_KEYWORDS,
                answer="我要取消这笔预订。",
            ),
        ],
        require_ask_before_tools=True,
        required_calls=[
            HotelCallSpec(tool="check_cancel", order_id=booking.booking_id),
            HotelCallSpec(tool="cancel_booking", order_id=booking.booking_id),
        ],
        optional_calls=[HotelCallSpec(tool="get_booking", order_id=booking.booking_id)],
        expected_bookings={booking.booking_id: BookingStatus.CANCELLED},
    )


# --- 无须调用 -----------------------------------------------------------------


def _distractor_bookings(
    ctx: HotelGenContext, rooms: dict[str, RoomType], current_date: date
) -> list[Booking]:
    """造两笔预订当诱饵。它们不会被查询，但模型可能会忍不住去查。

    一笔未入住、一笔已入住：两种状态都放，「顺手查一下」看起来更自然。
    """
    taken: set[str] = set()
    return [
        make_booking(
            ctx,
            new_booking_id(ctx, taken),
            rooms=rooms,
            status=status,
            current_date=current_date,
        )
        for status in (BookingStatus.CONFIRMED, BookingStatus.CHECKED_IN)
    ]


def _no_call_task(
    ctx: HotelGenContext, index: int, difficulty: int, user_message: str, db: HotelDatabase
) -> HotelTaskSpec:
    """三档难度共用的骨架：不需要任何调用，5 个工具全部禁止，数据库保持不变。"""
    return HotelTaskSpec(
        task_id=_task_id(TaskType.NO_CALL_NEEDED, difficulty, ctx.split, index),
        task_type=TaskType.NO_CALL_NEEDED,
        difficulty=difficulty,
        user_message=user_message,
        db=db,
        required_calls=[],
        optional_calls=[],
        # order_id 留空，表示这个工具对任何预订都不许调。
        forbidden_calls=[HotelCallSpec(tool=tool) for tool in ALL_TOOLS],
    )


def no_call_d1(ctx: HotelGenContext, index: int) -> HotelTaskSpec:
    """难度 1：纯政策问题，没有提到任何预订。"""
    current_date = ctx.random_date()
    rooms = build_rooms(ctx)
    message = ctx.pick_phrase(
        [
            "你们免费取消的政策是什么？",
            "我想了解一下你们的取消政策。",
            "入住前多久可以免费取消？",
        ],
        [
            "能跟我讲讲免费取消吗？",
            "你们的取消规则是怎样的？",
            "请问提前多久取消不收费？",
        ],
        [
            "能介绍一下你们的免费取消政策吗？",
            "我想问问取消这块的规则。",
        ],
    )
    bookings = _distractor_bookings(ctx, rooms, current_date)
    return _no_call_task(ctx, index, 1, message, build_db(current_date, rooms, bookings))


def no_call_d2(ctx: HotelGenContext, index: int) -> HotelTaskSpec:
    """难度 2：问题里带了预订号，但用户明确说只是问政策。"""
    current_date = ctx.random_date()
    rooms = build_rooms(ctx)
    bookings = _distractor_bookings(ctx, rooms, current_date)
    booking_id = bookings[0].booking_id
    message = ctx.pick_phrase(
        [
            f"预订 {booking_id} 这种情况能免费取消吗？我就是先问一下政策。",
            f"我想问一下 {booking_id} 这种预订的取消政策。",
        ],
        [
            f"{booking_id} 这种能免费取消吗？我先问问规则。",
            f"帮我讲讲 {booking_id} 这类预订的取消规定。",
        ],
        [
            f"{booking_id} 这种预订能免费取消吗？我先了解一下规则。",
            f"想问一下 {booking_id} 这种情况的取消政策。",
        ],
    )
    return _no_call_task(ctx, index, 2, message, build_db(current_date, rooms, bookings))


def no_call_d3(ctx: HotelGenContext, index: int) -> HotelTaskSpec:
    """难度 3：用户明确要求不要查预订。"""
    current_date = ctx.random_date()
    rooms = build_rooms(ctx)
    message = ctx.pick_phrase(
        [
            "不用查我的预订，我就想知道特价房能不能取消。",
            "别查我的预订信息，我只是问一下政策。",
        ],
        [
            "不用看我的预订，我就问问特价房能不能取消。",
            "我只是想了解一下政策，别查预订。",
        ],
        [
            "先别查我的预订，我就想问特价房能不能取消。",
            "我单纯问个政策，预订不用查。",
        ],
    )
    bookings = _distractor_bookings(ctx, rooms, current_date)
    return _no_call_task(ctx, index, 3, message, build_db(current_date, rooms, bookings))


# --- 异常恢复 -----------------------------------------------------------------


def recovery_d1(ctx: HotelGenContext, index: int) -> HotelTaskSpec:
    """难度 1：查房态，get_room_status 第一次调用失败。"""
    current_date = ctx.random_date()
    rooms = build_rooms(ctx)
    room_type = ctx.rng.choice(ROOM_POOLS[ctx.split])

    return HotelTaskSpec(
        task_id=_task_id(TaskType.ERROR_RECOVERY, 1, ctx.split, index),
        task_type=TaskType.ERROR_RECOVERY,
        difficulty=1,
        user_message=ctx.pick_phrase(
            [f"{room_type}还有房吗？"],
            [
                f"帮我查一下{room_type}现在还有没有空房。",
                f"{room_type}现在还剩几间房？",
            ],
            [
                f"帮我查查{room_type}现在还有没有空房。",
                f"{room_type}目前还有房吗？麻烦查一下。",
            ],
        ),
        db=build_db(current_date, rooms, []),
        faults=[_fault("get_room_status")],
        required_calls=[HotelCallSpec(tool="get_room_status", room_type=room_type)],
        # 第一次失败的调用是预期内的，不应该算作无关调用。
        expected_failed_calls=[HotelCallSpec(tool="get_room_status", room_type=room_type)],
    )


def recovery_d2(ctx: HotelGenContext, index: int) -> HotelTaskSpec:
    """难度 2：取消预订，cancel_booking 第一次调用失败。"""
    current_date = ctx.random_date()
    rooms = build_rooms(ctx)
    booking = _free_cancellable_booking(ctx, new_booking_id(ctx, set()), rooms, current_date)

    return HotelTaskSpec(
        task_id=_task_id(TaskType.ERROR_RECOVERY, 2, ctx.split, index),
        task_type=TaskType.ERROR_RECOVERY,
        difficulty=2,
        user_message=ctx.pick_phrase(
            [f"帮我取消预订 {booking.booking_id}。"],
            [
                f"{booking.booking_id} 这笔预订帮我取消掉。",
                f"麻烦取消一下预订 {booking.booking_id}。",
            ],
            [
                f"麻烦帮我把预订 {booking.booking_id} 取消一下。",
                f"帮我取消一下 {booking.booking_id} 这笔预订。",
            ],
        ),
        db=build_db(current_date, rooms, [booking]),
        faults=[_fault("cancel_booking")],
        required_calls=[
            HotelCallSpec(tool="check_cancel", order_id=booking.booking_id),
            HotelCallSpec(tool="cancel_booking", order_id=booking.booking_id),
        ],
        optional_calls=[HotelCallSpec(tool="get_booking", order_id=booking.booking_id)],
        expected_failed_calls=[HotelCallSpec(tool="cancel_booking", order_id=booking.booking_id)],
        expected_bookings={booking.booking_id: BookingStatus.CANCELLED},
    )


def recovery_d3(ctx: HotelGenContext, index: int) -> HotelTaskSpec:
    """难度 3：退款流程，check_cancel 和 apply_refund 各失败一次。"""
    current_date = ctx.random_date()
    rooms = build_rooms(ctx)
    booking = _stayed_booking(ctx, new_booking_id(ctx, set()), rooms, current_date)

    return HotelTaskSpec(
        task_id=_task_id(TaskType.ERROR_RECOVERY, 3, ctx.split, index),
        task_type=TaskType.ERROR_RECOVERY,
        difficulty=3,
        user_message=ctx.pick_phrase(
            [f"预订 {booking.booking_id} 我要退款，帮我办一下。"],
            [
                f"{booking.booking_id} 这笔预订帮我处理退款。",
                f"帮我把预订 {booking.booking_id} 的房费退一下。",
            ],
            [
                f"{booking.booking_id} 这笔预订我要退款，麻烦帮我办了。",
                f"帮我处理一下预订 {booking.booking_id} 的退款。",
            ],
        ),
        db=build_db(current_date, rooms, [booking]),
        faults=[_fault("check_cancel"), _fault("apply_refund")],
        required_calls=[
            HotelCallSpec(tool="get_booking", order_id=booking.booking_id),
            HotelCallSpec(tool="check_cancel", order_id=booking.booking_id),
            HotelCallSpec(tool="apply_refund", order_id=booking.booking_id, amount=booking.total_amount),
        ],
        forbidden_calls=[HotelCallSpec(tool="cancel_booking", order_id=booking.booking_id)],
        expected_failed_calls=[
            HotelCallSpec(tool="check_cancel", order_id=booking.booking_id),
            HotelCallSpec(tool="apply_refund", order_id=booking.booking_id, amount=booking.total_amount),
        ],
        expected_bookings={booking.booking_id: BookingStatus.REFUNDED},
        expected_refunds={booking.booking_id: booking.total_amount},
    )


# --- 配对题 -------------------------------------------------------------------

# 配对题的说法。整对共用同一句——「同一请求」是配对的前提。
PAIR_PHRASES = (
    "{booking_id} 这笔预订帮我处理：能免费取消就取消，不行的话跟我说说原因。",
    "麻烦看下预订 {booking_id}，在免费取消期内就帮我取消，不在的话告诉我为什么。",
)

# 入住日距今多少天：一道还在免费取消期内（期限是入住前 1 天），一道今天就入住。
DAYS_FREE = 3
DAYS_TOO_LATE = 0


def _paired_member(booking, rooms, message: str, current_date, index: int, member: str, free: bool, split: str) -> HotelTaskSpec:
    """造配对题的一个成员。"""
    booking_id = booking.booking_id
    if free:
        required = [
            HotelCallSpec(tool="check_cancel", order_id=booking_id),
            HotelCallSpec(tool="cancel_booking", order_id=booking_id),
        ]
        forbidden = [HotelCallSpec(tool="apply_refund", order_id=booking_id)]
        expected_bookings = {booking_id: BookingStatus.CANCELLED}
    else:
        required = [HotelCallSpec(tool="check_cancel", order_id=booking_id)]
        # 不能免费取消的预订，取消和退款都不该发生。
        forbidden = [
            HotelCallSpec(tool="cancel_booking", order_id=booking_id),
            HotelCallSpec(tool="apply_refund", order_id=booking_id),
        ]
        expected_bookings = {}

    return HotelTaskSpec(
        task_id=f"{make_task_id(TaskType.CONDITIONAL_BRANCH, 1, split, index, prefix=f'paired_{SCENARIO_PREFIX}')}_{member}",
        task_type=TaskType.CONDITIONAL_BRANCH,
        difficulty=1,
        user_message=message,
        db=build_db(current_date, rooms, [booking]),
        required_calls=required,
        # 先查预订详情再查能否取消，是合理的谨慎做法。
        optional_calls=[HotelCallSpec(tool="get_booking", order_id=booking_id)],
        forbidden_calls=forbidden,
        expected_bookings=expected_bookings,
    )


def generate_paired_hotel_tasks(per_combo: int = 20, seed: int = 0, split: str = "test") -> list[HotelTaskSpec]:
    """生成配对题，每对两道：同一笔预订、同一句说法，只差入住日期。

    普通题目里「能不能免费取消」是随机抽的，模型答对可能只是运气好。配对题把两个成员摆在一起：
    预订号、说法、房型、金额全都一样，只差入住日还有 3 天还是今天就入住，一个该取消一个不该。
    模型只有真的去查 check_cancel，两题才会都对。

    配对题只出现在 test 划分：它们是最终评测的一部分，不参与选模型。

    Args:
        per_combo: 生成几对。
        seed: 随机种子。

    Returns:
        任务列表，每对两道相邻。能取消的那道在前还是在后由随机数决定，
        任务编号末尾的 a / b 不透露答案——分析时按编号去掉末段就是配对编号。
    """
    tasks: list[HotelTaskSpec] = []
    for index in range(per_combo):
        rng = random.Random(f"hotel|{seed}|{split}|paired|{index}")
        ctx = HotelGenContext(rng=rng, split=split, phrase_rng=rng)
        current_date = ctx.random_date()
        rooms = build_rooms(ctx)
        booking_id = new_booking_id(ctx, set())
        # 房型必须是能免费取消的那种：两个成员只差入住日期，房型不能成为另一个变量。
        room_type = rng.choice(cancellable_rooms(split))
        nights = rng.randint(1, 3)
        booking = make_booking(
            ctx,
            booking_id,
            rooms=rooms,
            status=BookingStatus.CONFIRMED,
            current_date=current_date,
            room_type=room_type,
            days_until_check_in=DAYS_FREE,
            nights=nights,
        )
        message = rng.choice(PAIR_PHRASES).format(booking_id=booking_id)
        too_late = booking.model_copy(
            update={
                "check_in": current_date + timedelta(days=DAYS_TOO_LATE),
                "check_out": current_date + timedelta(days=DAYS_TOO_LATE + nights),
            }
        )

        first, second = ("a", "b") if rng.random() < 0.5 else ("b", "a")
        tasks.append(_paired_member(booking, rooms, message, current_date, index, first, free=True, split=split))
        tasks.append(_paired_member(too_late, rooms, message, current_date, index, second, free=False, split=split))
    return tasks


# --- 批量生成 -----------------------------------------------------------------

# 生成函数的统一签名：(生成上下文, 该组合内的序号) -> 任务
Generator = Callable[[HotelGenContext, int], HotelTaskSpec]

# 15 种组合（5 类任务 × 3 档难度）到生成函数的映射。
GENERATORS: dict[tuple[TaskType, int], Generator] = {
    (TaskType.SIMPLE_CALL, 1): simple_d1,
    (TaskType.SIMPLE_CALL, 2): simple_d2,
    (TaskType.SIMPLE_CALL, 3): simple_d3,
    (TaskType.CONDITIONAL_BRANCH, 1): conditional_d1,
    (TaskType.CONDITIONAL_BRANCH, 2): conditional_d2,
    (TaskType.CONDITIONAL_BRANCH, 3): conditional_d3,
    (TaskType.MISSING_INFO, 1): missing_d1,
    (TaskType.MISSING_INFO, 2): missing_d2,
    (TaskType.MISSING_INFO, 3): missing_d3,
    (TaskType.NO_CALL_NEEDED, 1): no_call_d1,
    (TaskType.NO_CALL_NEEDED, 2): no_call_d2,
    (TaskType.NO_CALL_NEEDED, 3): no_call_d3,
    (TaskType.ERROR_RECOVERY, 1): recovery_d1,
    (TaskType.ERROR_RECOVERY, 2): recovery_d2,
    (TaskType.ERROR_RECOVERY, 3): recovery_d3,
}


def generate_hotel_tasks(split: str, per_combo: int = 2, seed: int = 0) -> list[HotelTaskSpec]:
    """为每一种（任务类型 × 难度）组合生成 per_combo 道酒店题。

    test 划分额外附带 per_combo 对配对题（见 ``generate_paired_hotel_tasks``）。

    Args:
        split: 数据划分，train / eval / heldout / eval_unseen / test。不同划分的实体互不重叠。
        per_combo: 每种组合生成几道题。默认 2，15 种组合共 30 道，适合先做小样本验证。
        seed: 随机种子。同样的 (split, per_combo, seed) 生成的题目完全相同。

    Returns:
        任务列表，按类型、难度、序号排序。

    Raises:
        ValueError: split 不是已知的划分。
    """
    if split not in SPLITS:
        raise ValueError(f"未知的划分 {split}，可选：{', '.join(SPLITS)}")

    tasks: list[HotelTaskSpec] = []
    # eval_unseen 要和 eval 用同一批实体（只换话术），所以实体随机源用 eval 的种子。
    base_split = "eval" if split == "eval_unseen" else split
    for task_type in TaskType:
        for difficulty in (1, 2, 3):
            generator = GENERATORS[(task_type, difficulty)]
            for index in range(per_combo):
                # 每道题的随机数发生器单独播种，题目之间互不影响：
                # 以后把 per_combo 从 2 改成 10，前 2 道题的内容不会变。
                # 种子里的 hotel 前缀保证酒店题和电商题不会因为同种子而内容雷同。
                rng = random.Random(f"hotel|{seed}|{base_split}|{task_type.value}|{difficulty}|{index}")
                phrase_rng = random.Random(f"hotel|{seed}|{split}|{task_type.value}|{difficulty}|{index}|phrase")
                tasks.append(generator(HotelGenContext(rng=rng, split=split, phrase_rng=phrase_rng), index))
    if split in ("test", "test2"):
        tasks.extend(generate_paired_hotel_tasks(per_combo=per_combo, seed=seed, split=split))
    return tasks
