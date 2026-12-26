"""生成器共用的零件：实体池，以及订单、物流、数据库的构造。

两条设计原则：

**可复现**：所有随机性都来自传入的 ``random.Random``。同一个 seed 生成的题目完全相同——
实验要能重跑，题目就必须能重新生成出一模一样的。

**不重叠**：train / eval / heldout / test 用互不重叠的商品、订单号和日期范围。
这样评测时模型面对的是没见过的实体，测出来的才是行为，而不是背下来的答案。
"""

import random
from dataclasses import dataclass
from datetime import date, timedelta

from sandbox import Database, Item, Order, OrderStatus, Shipping

# --- 实体池 -------------------------------------------------------------------

# 训练用的商品池。每个品类 3 个，品类决定能否退货（生鲜、定制不可退）。
TRAIN_PRODUCTS: dict[str, list[str]] = {
    "数码": ["无线耳机", "机械键盘", "移动电源"],
    "服饰": ["纯棉T恤", "牛仔裤", "羽绒服"],
    "家居": ["保温杯", "台灯", "收纳箱"],
    "图书": ["算法导论", "百年孤独", "人类简史"],
    "生鲜": ["鲜牛奶", "有机蔬菜", "土鸡蛋"],
    "定制": ["刻字钢笔", "定制相册", "刺绣抱枕"],
}

# 评测用的商品池。和训练池完全不重叠，模型在评测时遇到的商品一个都没见过。
EVAL_PRODUCTS: dict[str, list[str]] = {
    "数码": ["蓝牙音箱", "游戏鼠标", "手机支架"],
    "服饰": ["运动鞋", "羊毛围巾", "休闲衬衫"],
    "家居": ["四件套", "香薰蜡烛", "折叠椅"],
    "图书": ["深入理解计算机系统", "三体", "活着"],
    "生鲜": ["冰鲜三文鱼", "进口车厘子", "手抓饼"],
    "定制": ["定制马克杯", "刻字手表", "手工皮具"],
}

# 留出集用的商品池。留出集是按「任务类型」留出的（训练时故意不出现某类任务），
# 实体同样要和训练、评测都不重叠，避免把「没见过任务类型」和「见过商品」混在一起。
HELD_OUT_PRODUCTS: dict[str, list[str]] = {
    "数码": ["降噪耳机", "固态硬盘", "摄像头"],
    "服饰": ["风衣", "针织衫", "帆布包"],
    "家居": ["落地灯", "收纳架", "地毯"],
    "图书": ["代码大全", "白夜行", "围城"],
    "生鲜": ["冷鲜牛肉", "有机草莓", "鲜虾"],
    "定制": ["定制项链", "刻字木盒", "手绘肖像"],
}

# 独立测试集用的商品池。测试集是最终评测，不参与选模型，实体和话术都要是全新的。
TEST_PRODUCTS: dict[str, list[str]] = {
    "数码": ["投影仪", "机械手柄", "扩展坞"],
    "服饰": ["冲锋衣", "真丝围巾", "工装裤"],
    "家居": ["懒人沙发", "加湿器", "鞋柜"],
    "图书": ["设计模式", "追风筝的人", "万历十五年"],
    "生鲜": ["冷鲜三文鱼", "有机蓝莓", "鲜切水果"],
    "定制": ["定制袖扣", "刻字保温杯", "手绘瓷盘"],
}

# 第二套独立测试集用的商品池。test 已经给最终配置出过一次数，再出一套新题时实体必须全新，
# 否则「换个测试集再测一遍」测的还是同一批商品。
TEST2_PRODUCTS: dict[str, list[str]] = {
    "数码": ["智能手表", "无线路由器", "显示器"],
    "服饰": ["毛衣", "运动外套", "遮阳帽"],
    "家居": ["书架", "桌布", "挂钟"],
    "图书": ["编译原理", "平凡的世界", "边城"],
    "生鲜": ["冷鲜鸡胸肉", "有机菠菜", "鲜切菠萝"],
    "定制": ["定制笔记本", "刻字U盘", "手绘T恤"],
}

# 划分名 -> 商品池。
PRODUCT_POOLS = {
    "train": TRAIN_PRODUCTS,
    "eval": EVAL_PRODUCTS,
    "heldout": HELD_OUT_PRODUCTS,
    "eval_unseen": EVAL_PRODUCTS,
    "test": TEST_PRODUCTS,
    "test2": TEST2_PRODUCTS,
}

# 各品类的单价范围（元）。
PRICE_RANGES: dict[str, tuple[int, int]] = {
    "数码": (99, 1999),
    "服饰": (59, 899),
    "家居": (39, 599),
    "图书": (29, 129),
    "生鲜": (19, 199),
    "定制": (99, 999),
}

# 承运商。物流信息不影响任何决策，所以训练和评测共用。
CARRIERS = ["顺丰", "京东", "中通", "圆通", "韵达"]

# 各划分的订单号范围，互不重叠。
ORDER_ID_RANGES: dict[str, tuple[int, int]] = {
    "train": (10000, 19999),
    "eval": (20000, 29999),
    "heldout": (30000, 39999),
    # 未见表述评测：实体范围和 eval 完全相同，唯一变量是用户话术。
    # 这样两组对比时，差异只来自话术，不来自商品和订单号。
    "eval_unseen": (20000, 29999),
    # 独立测试集：实体、话术都是全新的，不参与选模型。
    "test": (40000, 49999),
    # 第二套独立测试集：test 已经给最终配置出过一次数，这套只换实体。
    "test2": (50000, 59999),
}

# 各划分的日期范围，互不重叠。退货期是相对天数，模型必须学会算差值而不是记住具体日期。
DATE_RANGES: dict[str, tuple[date, date]] = {
    "train": (date(2026, 10, 1), date(2026, 11, 30)),
    "eval": (date(2026, 12, 1), date(2026, 12, 31)),
    "heldout": (date(2027, 1, 1), date(2027, 1, 31)),
    "eval_unseen": (date(2026, 12, 1), date(2026, 12, 31)),
    "test": (date(2027, 6, 1), date(2027, 7, 31)),
    "test2": (date(2027, 10, 1), date(2027, 11, 30)),
}

SPLITS = tuple(ORDER_ID_RANGES)


def user_phrases(seen: list[str], unseen: list[str], test: list[str], split: str) -> list[str]:
    """挑出该划分可用的用户话术。

    「未见表述」实验的关键：eval_unseen 划分只用 unseen 里的说法，模型训练时从没见过。
    测的是模型学到的是「理解任务意图」还是「记住模板」——M5 的评测集已经接近饱和，
    训练和评测共用同一批话术是重要原因。

    test 划分用第三套说法：独立测试集要求实体和话术都没参与过选模型，
    所以它不能复用 seen，也不能复用 unseen。

    Args:
        seen: 训练和常规评测用的话术。
        unseen: 只在 eval_unseen 划分用的话术。
        test: 只在 test 划分用的话术。
        split: 数据划分。

    Returns:
        该划分可用的话术列表。
    """
    if split == "eval_unseen":
        return unseen
    if split in ("test", "test2"):
        # test2 复用 test 的话术、只换实体：它要解决的是「test 已经出过一次数」，
        # 话术不是变量，实体才是。
        return test
    return seen


# --- 生成上下文 ---------------------------------------------------------------


@dataclass
class GenContext:
    """一次生成过程的上下文：随机数发生器和数据划分。"""

    rng: random.Random  # 实体随机源：商品、订单号、日期、状态
    split: str  # 数据划分：train / eval / heldout / eval_unseen / test
    # 话术随机源，只在 eval_unseen 用；其他划分的话术直接用 rng（见 pick_phrase）。
    phrase_rng: random.Random
    legacy_dates: bool = False  # 只在回放旧存档时保留当时的下单时间。

    def random_date(self) -> date:
        """在本划分的日期范围内随机取一天，作为环境里的「今天」。"""
        lo, hi = DATE_RANGES[self.split]
        return lo + timedelta(days=self.rng.randint(0, (hi - lo).days))

    def pick_phrase(self, seen: list[str], unseen: list[str], test: list[str]) -> str:
        """挑一句用户话术。

        eval_unseen 的要求和别的划分不同：它必须和 eval 用**同一批实体**（只换话术），
        这样两组对比时差异才能归因到话术。所以它的实体随机源和 eval 完全相同，话术改从
        ``phrase_rng`` 挑；同时在 ``rng`` 上照样消耗一次，否则话术之后还要抽的实体
        （例如无须调用类任务的诱饵订单）会和 eval 错位。

        test 划分没有这个约束（它的实体本来就是另一批），所以直接从 ``rng`` 挑第三套话术。

        Args:
            seen: 训练和常规评测用的话术。
            unseen: 只在 eval_unseen 划分用的话术。
            test: 只在 test 划分用的话术。

        Returns:
            挑出来的那句话。
        """
        if self.split != "eval_unseen":
            return self.rng.choice(user_phrases(seen, unseen, test, self.split))
        self.rng.choice(seen)  # 占位，保持随机数流和 eval 对齐
        return self.phrase_rng.choice(unseen)


# --- 构造零件 -----------------------------------------------------------------


def new_order_id(ctx: GenContext, taken: set[str]) -> str:
    """在本划分的编号范围内取一个还没用过的订单号。

    Args:
        ctx: 生成上下文。
        taken: 本题已经用过的订单号，避免同一题里出现重复编号。
    """
    lo, hi = ORDER_ID_RANGES[ctx.split]
    while True:
        order_id = f"ORD-{ctx.rng.randint(lo, hi)}"
        if order_id not in taken:
            taken.add(order_id)
            return order_id


def random_product(ctx: GenContext, category: str) -> tuple[str, float]:
    """从本划分的商品池里取一个该品类的商品，返回（名称，单价）。"""
    pool = PRODUCT_POOLS[ctx.split][category]
    lo, hi = PRICE_RANGES[category]
    return ctx.rng.choice(pool), float(ctx.rng.randint(lo, hi))


def make_order(
    ctx: GenContext,
    order_id: str,
    *,
    status: OrderStatus,
    current_date: date,
    category: str = "数码",
    quantity: int = 1,
    days_since_delivery: int | None = None,
) -> Order:
    """造一个指定状态的订单。

    Args:
        ctx: 生成上下文。
        order_id: 订单号，由调用方用 new_order_id 分配。
        status: 订单状态。
        current_date: 环境里的「今天」。
        category: 商品品类，决定能否退货（生鲜、定制不可退）。
        quantity: 购买数量。
        days_since_delivery: 已签收订单距今多少天。决定是否还在 7 天退货期内
            （<=7 天可退，>=8 天超期）。不指定时随机取 1~20 天，两种情况都可能出现。

    Returns:
        构造好的订单。
    """
    name, unit_price = random_product(ctx, category)
    created_at = current_date - timedelta(days=ctx.rng.randint(3, 25))
    delivered_at = None
    if status is OrderStatus.DELIVERED:
        days = ctx.rng.randint(1, 20) if days_since_delivery is None else days_since_delivery
        delivered_at = current_date - timedelta(days=days)
        if not ctx.legacy_dates:
            # 保持随机数用量不变，避免其它实体和话术跟着漂移。
            created_at = min(created_at, delivered_at)
    return Order(
        order_id=order_id,
        user_id=f"U-{ctx.rng.randint(1000, 9999)}",
        items=[Item(name=name, quantity=quantity, unit_price=unit_price, category=category)],
        total_amount=round(unit_price * quantity, 2),
        status=status,
        created_at=created_at,
        delivered_at=delivered_at,
    )


def make_shipping(ctx: GenContext, order: Order, current_date: date) -> Shipping:
    """给已发货或已签收的订单造一条物流记录。

    未发货的订单没有物流记录，调用方不应该为它们调用这个函数。
    """
    if order.status is OrderStatus.DELIVERED:
        status, eta = "已签收", None
    else:
        status = ctx.rng.choice(["运输中", "派送中"])
        eta = current_date + timedelta(days=ctx.rng.randint(1, 5))
    return Shipping(
        order_id=order.order_id,
        carrier=ctx.rng.choice(CARRIERS),
        tracking_no=str(ctx.rng.randint(1000000000, 9999999999)),
        status=status,
        eta=eta,
    )


def build_db(current_date: date, orders: list[Order], shippings: list[Shipping] | None = None) -> Database:
    """把订单和物流记录组装成一个数据库。"""
    return Database(
        current_date=current_date,
        orders={order.order_id: order for order in orders},
        shipping={record.order_id: record for record in (shippings or [])},
    )


def make_task_id(task_type, difficulty: int, split: str, index: int, prefix: str = "") -> str:
    """任务编号：类型_难度_划分_序号，例如 simple_call_d1_train_0000。

    Args:
        task_type: 任务类型。
        difficulty: 难度。
        split: 数据划分。
        index: 该（类型 × 难度）组合内的序号。
        prefix: 场景前缀。酒店场景传 ``hotel_``，两个场景的编号就不会撞在一起——
            否则两个场景的第 0 道题会同名，合并结果时互相覆盖。
    """
    return f"{prefix}{task_type.value}_d{difficulty}_{split}_{index:04d}"
