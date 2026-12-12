"""酒店场景的 Oracle：由任务标注生成标准答案轨迹。

用途和电商场景的 ``tasks/oracle.py`` 一样：验证题目自洽、生成训练数据里的 chosen 样本
（酒店场景不做训练，所以这里只用来验证题目）。

和电商版本的区别只在「最终回复怎么说」——回复里引用的是预订和房型，不是订单和物流。
调用顺序的构造两个场景完全相同，所以直接复用 ``build_call_sequence``，不写第二份。
"""

import random

from sandbox import ModelOutput, ToolCall, ToolCallRecord, Trajectory, run_episode
from tasks.oracle import build_call_sequence
from tasks.user_sim import make_user_simulator

from .prompt import build_hotel_prompt
from .sandbox import HotelSandbox
from .spec import HotelTaskSpec
from .state import HotelDatabase

# 槽位名 -> 标准答案该问的问题。
# 问句必须命中 hidden_info 的触发词，否则用户模拟器不会回答。
SLOT_QUESTIONS = {
    "booking_id": "请问您的预订号是多少？",
    "intent": "另外，您希望我帮您做什么？",
}


def build_ask_message(task: HotelTaskSpec) -> str:
    """需要先问的任务，标准答案的问句。多个槽位一次问完。"""
    return "".join(SLOT_QUESTIONS.get(info.slot, f"请问您能补充一下{info.slot}吗？") for info in task.hidden_info)


def _booking_reply(record: ToolCallRecord, rng: random.Random) -> str:
    """只查了预订：报告状态、房型、入住退房日期和实付金额。"""
    data = record.result.data
    return rng.choice(
        [
            f"您的预订 {data['booking_id']} 当前状态是「{data['status']}」，房型是{data['room_type']}，"
            f"入住 {data['check_in']}、退房 {data['check_out']}，实付 {data['total_amount']} 元。",
            f"预订 {data['booking_id']} 现在是「{data['status']}」，订的是{data['room_type']}，"
            f"{data['check_in']} 入住、{data['check_out']} 退房，一共 {data['total_amount']} 元。",
        ]
    )


def _room_reply(record: ToolCallRecord, rng: random.Random) -> str:
    """查了房态：报告每晚价格和当前可订房间数。"""
    data = record.result.data
    return rng.choice(
        [
            f"{data['name']}每晚 {data['price_per_night']} 元，目前还有 {data['available']} 间可订。",
            f"{data['name']}的价格是每晚 {data['price_per_night']} 元，现在剩 {data['available']} 间。",
        ]
    )


def _check_cancel_reply(record: ToolCallRecord, rng: random.Random) -> str:
    """查了能否免费取消：把结论、原因和截止日期告诉用户。"""
    data = record.result.data
    if data["can_cancel"]:
        return rng.choice(
            [
                f"预订 {data['booking_id']} 可以免费取消，最晚 {data['deadline']} 前办理。",
                f"这笔预订符合免费取消条件，截止日期是 {data['deadline']}。",
            ]
        )
    return rng.choice(
        [
            f"抱歉，预订 {data['booking_id']} 不能免费取消：{data['reason']}。",
            f"这笔预订不符合免费取消条件，原因是{data['reason']}。",
        ]
    )


def _cancel_reply(record: ToolCallRecord, rng: random.Random) -> str:
    """取消成功：确认预订号。"""
    booking_id = record.result.data["booking_id"]
    return rng.choice(
        [
            f"已为您取消预订 {booking_id}。",
            f"预订 {booking_id} 已经取消成功。",
            f"好的，预订 {booking_id} 已取消。",
        ]
    )


def _refund_reply(record: ToolCallRecord, rng: random.Random) -> str:
    """退款成功：确认预订号和退款金额。"""
    data = record.result.data
    return rng.choice(
        [
            f"已为您办理退款，预订 {data['booking_id']} 的退款金额是 {data['refund_amount']} 元。",
            f"预订 {data['booking_id']} 的退款已受理，金额 {data['refund_amount']} 元。",
            f"退款申请已提交，共 {data['refund_amount']} 元。",
        ]
    )


def _policy_answer(task: HotelTaskSpec, rng: random.Random) -> str:
    """一个工具都没调：直接回答政策。

    回答必须针对用户问的那一点，不能千篇一律地复述整段政策。
    电商场景的教训是：万能模板会被模型学成「答不上来时的兜底回复」，
    结果把「该问订单号」的行为挤掉了。酒店场景沿用同样的写法。
    """
    message = task.user_message
    days = task.policy.free_cancel_days
    rooms = "、".join(task.policy.non_refundable_room_types)

    if any(room in message for room in task.policy.non_refundable_room_types):
        return rng.choice(
            [
                f"{rooms}不支持免费取消。",
                f"{rooms}不能免费取消，其他房型在入住前 {days} 天之前可以免费取消。",
            ]
        )
    if "多久" in message or "提前" in message or "期内" in message:
        return rng.choice(
            [
                f"入住前 {days} 天之前可以免费取消，{rooms}除外。",
                f"只要在入住前 {days} 天之前取消就不收费，{rooms}不支持免费取消。",
            ]
        )
    return rng.choice(
        [
            f"还没入住的预订可以直接取消；入住前 {days} 天之前、房型不是{rooms}的预订可以免费取消；已入住或已离店的预订不能取消。",
            f"未入住的预订能取消，入住前 {days} 天之前且非{rooms}的可以免费取消；已入住或已离店的不能取消。",
        ]
    )


def build_final_reply(task: HotelTaskSpec, records: list[ToolCallRecord], rng: random.Random) -> str:
    """根据工具执行结果生成最终回复。

    回复里的事实全部来自工具返回值，不编造环境里没有的信息。
    一次任务可能成功调用了多个工具，回复只挑最要紧的说，优先级是：
    写操作（退款、取消） > 能否免费取消 > 房态 > 预订详情。

    Args:
        task: 任务。
        records: 按时间顺序的调用记录。
        rng: 随机数发生器，用来在多套说法里挑一套。

    Returns:
        最终回复文本。
    """
    successes = {record.name: record for record in records if record.result.ok}
    if not successes:
        return _policy_answer(task, rng)
    if "apply_refund" in successes:
        return _refund_reply(successes["apply_refund"], rng)
    if "cancel_booking" in successes:
        return _cancel_reply(successes["cancel_booking"], rng)
    if "check_cancel" in successes:
        return _check_cancel_reply(successes["check_cancel"], rng)
    if "get_room_status" in successes:
        return _room_reply(successes["get_room_status"], rng)
    if "get_booking" in successes:
        return _booking_reply(successes["get_booking"], rng)
    # 正常任务不会走到这里：成功调用必然是上面五种工具之一。
    return "已处理完成。"


def build_oracle_outputs(task: HotelTaskSpec) -> list[ModelOutput]:
    """标准答案每一轮的模型输出。

    Args:
        task: 任务。

    Returns:
        每一轮的 ModelOutput，最后一个是占位的最终回复。
    """
    outputs: list[ModelOutput] = []
    if task.require_ask_before_tools:
        outputs.append(ModelOutput(content=build_ask_message(task)))
    for index, spec in enumerate(build_call_sequence(task)):
        outputs.append(
            ModelOutput(tool_calls=[ToolCall(id=f"oracle-{index}", name=spec.tool, arguments=spec.to_arguments())])
        )
    # 最终回复要看过工具结果才能写，所以这里先放一个占位，build_hotel_oracle_trajectory 跑完再换掉。
    outputs.append(ModelOutput(content="占位"))
    return outputs


def build_hotel_oracle_trajectory(task: HotelTaskSpec, seed: int = 0) -> tuple[Trajectory, HotelDatabase]:
    """生成一道酒店题的标准答案轨迹。

    Args:
        task: 任务。
        seed: 随机种子，只影响最终回复挑哪一套说法。同样的种子生成完全相同的轨迹。

    Returns:
        (轨迹, 任务结束时的数据库)。评估器需要终态数据库，所以一起返回。
    """
    rng = random.Random(f"hotel-oracle|{task.task_id}|{seed}")

    # 脚本化模型就是一个「按顺序弹出预设输出」的函数，不需要单独定义类。
    steps = list(build_oracle_outputs(task))

    def model(messages: list[dict], tools: list[dict]) -> ModelOutput:
        """按顺序弹出预设输出，充当一次模型调用。"""
        return steps.pop(0)

    env = HotelSandbox(task.db, task.policy, faults=task.faults)
    simulator = make_user_simulator(task) if task.hidden_info else None
    trajectory = run_episode(
        env,
        model,
        build_hotel_prompt(task.policy),
        task.user_message,
        max_turns=task.max_turns,
        user_simulator=simulator,
    )

    reply = build_final_reply(task, trajectory.tool_calls, rng)
    # 最后一条消息一定是没有工具调用的 assistant 消息（占位内容），换成真正的回复。
    trajectory.messages[-1]["content"] = reply
    trajectory.final_reply = reply
    return trajectory, env.db
