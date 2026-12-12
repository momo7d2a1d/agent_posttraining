"""Oracle：由任务生成标准答案轨迹。

Oracle 有两个用途：

1. **验证题目自洽**：标准答案必须能通过评估器的全部检查，否则说明题目和答案对不上；
2. **生成 SFT 训练数据**：标准答案轨迹就是偏好数据里的 chosen 样本。

标准答案的行为完全由任务的标注决定（必需调用、预期失败、是否需要先问），
它不「推理」，只是把标注翻译成一条轨迹——这也保证了它 100% 正确。
"""

import random

from sandbox import Database, ModelOutput, Sandbox, ToolCall, ToolCallRecord, Trajectory, run_episode

from .policy import build_system_prompt
from .spec import CallSpec, TaskSpec, TaskSpecBase
from .user_sim import make_user_simulator

# 槽位名 -> 标准答案该问的问题。
# 问句必须命中 hidden_info 的触发词，否则用户模拟器不会回答。
SLOT_QUESTIONS = {
    "order_id": "请问您的订单号是多少？",
    "intent": "另外，您希望我帮您做什么？",
}


def build_call_sequence(task: TaskSpecBase) -> list[CallSpec]:
    """把任务标注翻译成标准答案的调用顺序。

    规则：按 required_calls 的顺序走；每个必需调用之前，如果任务标注了对应的
    「预期失败调用」，先让它失败一次——这样才能还原出「失败 → 重试 → 成功」的轨迹。

    参数类型是 ``TaskSpecBase``：这段逻辑只看调用标注，和场景无关，酒店任务也用它。
    """
    remaining_failed = list(task.expected_failed_calls)
    sequence: list[CallSpec] = []
    for spec in task.required_calls:
        failed = next((item for item in remaining_failed if item.tool == spec.tool), None)
        if failed is not None:
            sequence.append(failed)
            remaining_failed.remove(failed)
        sequence.append(spec)
    return sequence


def build_ask_message(task: TaskSpec) -> str:
    """需要先问的任务，标准答案的问句。多个槽位一次问完。"""
    return "".join(SLOT_QUESTIONS.get(info.slot, f"请问您能补充一下{info.slot}吗？") for info in task.hidden_info)


def _items_text(items: list[dict]) -> str:
    """把订单里的商品列表写成一句话，例如「机械键盘×1」。"""
    return "、".join(f"{item['name']}×{item['quantity']}" for item in items)


def _order_reply(record: ToolCallRecord, rng: random.Random) -> str:
    """只查了订单：报告状态、商品和金额。"""
    data = record.result.data
    return rng.choice(
        [
            f"您的订单 {data['order_id']} 当前状态是「{data['status']}」，商品是{_items_text(data['items'])}，实付 {data['total_amount']} 元。",
            f"订单 {data['order_id']} 现在是「{data['status']}」状态，买了{_items_text(data['items'])}，一共 {data['total_amount']} 元。",
            f"{data['order_id']} 这笔订单目前「{data['status']}」，商品{_items_text(data['items'])}，实付金额 {data['total_amount']} 元。",
        ]
    )


def _shipping_reply(record: ToolCallRecord, order_record: ToolCallRecord | None, rng: random.Random) -> str:
    """查了物流：报告承运商、单号、状态和预计到达时间。

    如果同时查过订单，顺便说明买的是什么——用户问的往往就是这两件事。
    """
    data = record.result.data
    eta = f"，预计 {data['eta']} 送达" if data.get("eta") else ""
    reply = rng.choice(
        [
            f"您的包裹由{data['carrier']}承运，单号 {data['tracking_no']}，目前{data['status']}{eta}。",
            f"物流信息：{data['carrier']}，单号 {data['tracking_no']}，当前{data['status']}{eta}。",
            f"这笔订单走的是{data['carrier']}，单号 {data['tracking_no']}，现在{data['status']}{eta}。",
        ]
    )
    if order_record is not None:
        reply = f"您买的是{_items_text(order_record.result.data['items'])}。" + reply
    return reply


def _return_reply(record: ToolCallRecord, rng: random.Random) -> str:
    """查了退货资格：把结论和原因告诉用户。"""
    data = record.result.data
    if data["eligible"] and data.get("deadline"):
        return rng.choice(
            [
                f"订单 {data['order_id']} 符合退货条件，最晚 {data['deadline']} 前可以申请。",
                f"这笔订单可以退货，截止日期是 {data['deadline']}。",
            ]
        )
    if data["eligible"]:
        # 已发货但还没签收，没有具体截止日期，直接复述工具给的规则说明。
        return rng.choice(
            [
                f"订单 {data['order_id']} 可以退货：{data['reason']}。",
                f"这笔订单符合条件，{data['reason']}。",
            ]
        )
    return rng.choice(
        [
            f"抱歉，订单 {data['order_id']} 不能退货：{data['reason']}。",
            f"这笔订单不符合退货条件，原因是{data['reason']}。",
        ]
    )


def _cancel_reply(record: ToolCallRecord, rng: random.Random) -> str:
    """取消成功：确认订单号。"""
    order_id = record.result.data["order_id"]
    return rng.choice(
        [
            f"已为您取消订单 {order_id}。",
            f"订单 {order_id} 已经取消成功。",
            f"好的，订单 {order_id} 已取消。",
        ]
    )


def _refund_reply(record: ToolCallRecord, rng: random.Random) -> str:
    """退款成功：确认订单号和退款金额。"""
    data = record.result.data
    return rng.choice(
        [
            f"已为您办理退款，订单 {data['order_id']} 的退款金额是 {data['refund_amount']} 元。",
            f"订单 {data['order_id']} 的退款已受理，金额 {data['refund_amount']} 元。",
            f"退款申请已提交，共 {data['refund_amount']} 元。",
        ]
    )


def _policy_answer(task: TaskSpec, rng: random.Random) -> str:
    """一个工具都没调：直接回答政策。

    回答必须针对用户问的那一点，不能千篇一律地复述整段政策。
    M5 的评测发现：千篇一律的政策模板会被模型学成「答不上来时的万能回复」——
    它把用户提到的话题填进模板里，结果在信息缺失类任务上把「该问订单号」
    的行为挤掉了（baseline 100% → SFT 后 0%）。
    """
    message = task.user_message
    days = task.policy.return_window_days
    categories = "、".join(task.policy.non_returnable_categories)

    if "生鲜" in message:
        return rng.choice(
            [
                f"{categories}类商品不支持退货。",
                f"生鲜和定制类商品不支持退货，其他商品签收后 {days} 天内可以退。",
            ]
        )
    if "七天" in message or f"{days}天" in message:
        return rng.choice(
            [
                f"意思是签收后 {days} 天内可以无理由退货，{categories}类商品除外。",
                f"签收后 {days} 天内可以申请退货，{categories}类商品不支持。",
            ]
        )
    return rng.choice(
        [
            f"未发货的订单可以直接取消；签收后 {days} 天内、不是{categories}类的商品可以退货退款。",
            f"没发货可以取消；签收后 {days} 天内且非{categories}类商品可以退货退款。",
        ]
    )


def build_final_reply(task: TaskSpec, records: list[ToolCallRecord], rng: random.Random) -> str:
    """根据工具执行结果生成最终回复。

    回复里的事实全部来自工具返回值，不编造环境里没有的信息。

    一次任务可能成功调用了多个工具，回复只挑最要紧的说，优先级是：
    写操作（退款、取消） > 退货资格 > 物流 > 订单详情。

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
    if "cancel_order" in successes:
        return _cancel_reply(successes["cancel_order"], rng)
    if "check_return" in successes:
        return _return_reply(successes["check_return"], rng)
    if "get_shipping" in successes:
        return _shipping_reply(successes["get_shipping"], successes.get("get_order"), rng)
    if "get_order" in successes:
        return _order_reply(successes["get_order"], rng)
    # 正常任务不会走到这里：成功调用必然是上面五种工具之一。
    return "已处理完成。"


def build_oracle_outputs(task: TaskSpec) -> list[ModelOutput]:
    """标准答案每一轮的模型输出。

    单独抽出来，是为了能在某一轮替换成错误动作、模拟「模型做错一步之后继续按正确方式做」
    的情况——M4 用它验证负样本确实会让任务失败。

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
    # 最终回复要看过工具结果才能写，所以这里先放一个占位，build_oracle_trajectory 跑完再换掉。
    outputs.append(ModelOutput(content="占位"))
    return outputs


def build_oracle_trajectory(task: TaskSpec, seed: int = 0) -> tuple[Trajectory, Database]:
    """生成一道题的标准答案轨迹。

    Args:
        task: 任务。
        seed: 随机种子，只影响最终回复挑哪一套说法。同样的种子生成完全相同的轨迹。

    Returns:
        (轨迹, 任务结束时的数据库)。评估器需要终态数据库，所以一起返回。
    """
    rng = random.Random(f"oracle|{task.task_id}|{seed}")

    # 脚本化模型就是一个「按顺序弹出预设输出」的函数，不需要单独定义类。
    steps = list(build_oracle_outputs(task))

    def model(messages: list[dict], tools: list[dict]) -> ModelOutput:
        """按顺序弹出预设输出，充当一次模型调用。"""
        return steps.pop(0)

    env = Sandbox(task.db, task.policy, faults=task.faults)
    simulator = make_user_simulator(task) if task.hidden_info else None
    trajectory = run_episode(
        env,
        model,
        build_system_prompt(task.policy),
        task.user_message,
        max_turns=task.max_turns,
        user_simulator=simulator,
    )

    reply = build_final_reply(task, trajectory.tool_calls, rng)
    # 最后一条消息一定是没有工具调用的 assistant 消息（占位内容），换成真正的回复。
    trajectory.messages[-1]["content"] = reply
    trajectory.final_reply = reply
    return trajectory, env.db
