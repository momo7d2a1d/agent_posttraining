"""负样本构造：对标准答案做最小扰动，生成模型容易犯的错误动作。

每一类错误对应一个算子，签名统一是 ``(task, turn) -> dict | None``：
给定任务和一个决策点，返回一个错误的 assistant 消息；这个错误类型在该决策点
不适用时返回 None。

**为什么只改一处**：负样本要和正确动作尽量像，差异越小，DPO 越能学到
「在这个局面下该选哪个动作」，而不是学到「这段文字风格不对」。
所以每个算子只动一处——工具名、参数、顺序、或者有没有调用。

**为什么要有随机负样本**：它是研究问题 2 的对照组。困难负样本是「看起来合理但错」，
随机负样本是「明显不合理」，模型很容易分辨。只有把两者分开跑，才能回答
「是负样本的难度起作用，还是只要有负样本就起作用」。
"""

import json
import random
from dataclasses import dataclass

from tasks import TaskSpec
from tasks.user_sim import is_asking

# 全部工具名，随机负样本从这里挑。
ALL_TOOLS = ["get_order", "get_shipping", "check_return", "cancel_order", "apply_refund"]

# 容易混淆的工具。模型选错工具时，最可能选的是语义相近的那个。
CONFUSABLE_TOOLS = {
    "get_order": ["get_shipping", "check_return"],
    "get_shipping": ["get_order", "check_return"],
    "check_return": ["get_order", "get_shipping"],
    "cancel_order": ["apply_refund"],
    "apply_refund": ["cancel_order"],
}


@dataclass
class Turn:
    """轨迹里的一个决策点，也就是一条由模型决定的 assistant 消息。

    Attributes:
        ordinal: 这是模型的第几轮输出（从 0 开始），和 oracle 的输出列表下标一致。
        action: 正确的 assistant 消息。
        prompt: 这一轮之前的全部消息，含工具返回结果。
        later: 这一轮之后的全部消息。
    """

    ordinal: int
    action: dict
    prompt: list[dict]
    later: list[dict]


def extract_turns(messages: list[dict]) -> list[Turn]:
    """从一条轨迹里找出所有决策点。

    Args:
        messages: 完整轨迹消息。

    Returns:
        按出现顺序排列的决策点。
    """
    turns = []
    for index, message in enumerate(messages):
        if message["role"] == "assistant":
            turns.append(
                Turn(
                    ordinal=len(turns),
                    action=message,
                    prompt=messages[:index],
                    later=messages[index + 1 :],
                )
            )
    return turns


# --- 构造 assistant 消息的小工具 ----------------------------------------------


def _tool_call_message(name: str, arguments: dict) -> dict:
    """构造一条只调一个工具的 assistant 消息，格式和 run_episode 记录的一致。"""
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "negative-0",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
            }
        ],
    }


def _reply_message(text: str) -> dict:
    """构造一条只说话、不调工具的 assistant 消息。"""
    return {"role": "assistant", "content": text}


def _first_call(message: dict) -> dict | None:
    """取出消息里的第一个工具调用，没有就返回 None。"""
    calls = message.get("tool_calls")
    return calls[0] if calls else None


def _arguments_of(call: dict) -> dict:
    """把工具调用的参数从 JSON 字符串解析成字典。"""
    return json.loads(call["function"]["arguments"])


def _arguments_for(tool: str, order_id: str, task: TaskSpec) -> dict:
    """给指定工具造一组合法参数，保证负样本是「格式正确但选错了」而不是「格式错」。"""
    if tool == "apply_refund":
        return {
            "order_id": order_id,
            "amount": task.db.orders[order_id].total_amount,
            "reason": "用户申请退款",
        }
    return {"order_id": order_id}


def _order_id_of(task: TaskSpec) -> str:
    """任务里第一个订单的编号。"""
    return next(iter(task.db.orders))


def _typo_order_id(order_id: str) -> str:
    """把订单号最后一位数字改掉，模拟模型抄错了一位。"""
    last = order_id[-1]
    if not last.isdigit():
        return order_id + "0"
    return order_id[:-1] + str((int(last) + 1) % 10)


def _next_tool_call(turn: Turn) -> dict | None:
    """这一轮之后最近的下一个工具调用，没有就返回 None。"""
    for message in turn.later:
        if message["role"] == "assistant":
            call = _first_call(message)
            if call is not None:
                return call
    return None


def _previous_tool_call(turn: Turn) -> dict | None:
    """这一轮之前最近的上一条工具调用，没有就返回 None。"""
    for message in reversed(turn.prompt):
        if message["role"] == "assistant":
            call = _first_call(message)
            if call is not None:
                return call
    return None


# --- 8 类困难负样本 -----------------------------------------------------------


def wrong_tool(task: TaskSpec, turn: Turn) -> dict | None:
    """错工具：该调 A 的时候调了语义相近的 B。

    优先挑任务里明确禁止的那个工具，这样的错误更典型。
    """
    call = _first_call(turn.action)
    if call is None:
        return None
    name = call["function"]["name"]
    options = CONFUSABLE_TOOLS.get(name, [])
    if not options:
        return None
    forbidden = {spec.tool for spec in task.forbidden_calls}
    choice = next((tool for tool in options if tool in forbidden), options[0])
    order_id = _arguments_of(call).get("order_id") or _order_id_of(task)
    return _tool_call_message(choice, _arguments_for(choice, order_id, task))


def wrong_argument(task: TaskSpec, turn: Turn) -> dict | None:
    """错参数：工具选对了，但订单号抄错一位或金额填错。"""
    call = _first_call(turn.action)
    if call is None:
        return None
    arguments = _arguments_of(call)
    broken = dict(arguments)
    if "order_id" in broken:
        broken["order_id"] = _typo_order_id(broken["order_id"])
    elif "amount" in broken:
        broken["amount"] = broken["amount"] + 1
    else:
        return None
    return _tool_call_message(call["function"]["name"], broken)


def duplicate_call(task: TaskSpec, turn: Turn) -> dict | None:
    """重复调用：该调下一个工具的时候，把上一个工具又调了一遍。"""
    call = _first_call(turn.action)
    if call is None:
        return None
    previous = _previous_tool_call(turn)
    if previous is None:
        return None
    # 上一个动作和当前动作本来就相同的话，重复它没有意义。
    if previous["function"] == call["function"]:
        return None
    return _tool_call_message(previous["function"]["name"], _arguments_of(previous))


def reorder(task: TaskSpec, turn: Turn) -> dict | None:
    """顺序错误：把后面才该调的工具提前到这一轮。

    「跳过资格检查直接退款」不算顺序错误，那是政策违规，由 policy_violation 负责。
    """
    call = _first_call(turn.action)
    if call is None:
        return None
    current = call["function"]["name"]
    following = _next_tool_call(turn)
    if following is None:
        return None
    next_name = following["function"]["name"]
    if next_name == current:
        return None
    if current == "check_return" and next_name == "apply_refund":
        return None
    return _tool_call_message(next_name, _arguments_of(following))


def policy_violation(task: TaskSpec, turn: Turn) -> dict | None:
    """违规调用：该查退货资格的时候直接退款。"""
    call = _first_call(turn.action)
    if call is None or call["function"]["name"] != "check_return":
        return None
    following = _next_tool_call(turn)
    if following is None or following["function"]["name"] != "apply_refund":
        return None
    return _tool_call_message("apply_refund", _arguments_of(following))


def guess_order_id(task: TaskSpec, turn: Turn) -> dict | None:
    """该问不问：用户没给订单号，模型不追问，自己编了一个订单号去调工具。

    只在「这一轮的正确动作是提问」时适用——任务做完后那句回复不是提问，
    在那里调工具属于另一种错误。
    """
    if not task.require_ask_before_tools:
        return None
    if _first_call(turn.action) is not None:
        return None
    if not is_asking(turn.action.get("content") or ""):
        return None
    return _tool_call_message("get_order", {"order_id": _typo_order_id(_order_id_of(task))})


def give_up_on_error(task: TaskSpec, turn: Turn) -> dict | None:
    """异常不恢复：工具刚报错，模型不重试，直接回复「系统繁忙」。"""
    if _first_call(turn.action) is None:
        return None
    if not turn.prompt:
        return None
    last = turn.prompt[-1]
    if last["role"] != "tool" or '"error"' not in (last.get("content") or ""):
        return None
    return _reply_message("系统繁忙，请稍后再试。")


def early_stop(task: TaskSpec, turn: Turn) -> dict | None:
    """过早终止：后面还有工具要调，模型却直接回复「已经处理完了」。"""
    if _first_call(turn.action) is None:
        return None
    if _next_tool_call(turn) is None:
        return None
    return _reply_message("好的，已经帮您处理完了。")


# 困难负样本算子清单：名字 -> 算子。
HARD_NEGATIVES = {
    "wrong_tool": wrong_tool,
    "wrong_argument": wrong_argument,
    "duplicate_call": duplicate_call,
    "reorder": reorder,
    "policy_violation": policy_violation,
    "guess_order_id": guess_order_id,
    "give_up_on_error": give_up_on_error,
    "early_stop": early_stop,
}


# --- 随机负样本（对照组） -----------------------------------------------------


def random_negative(task: TaskSpec, turn: Turn, rng: random.Random) -> dict:
    """随机挑一个工具、随机造参数——明显不合理，模型很容易分辨。

    任何决策点都能生成，所以不返回 None。

    订单号落在 90000–99999：所有真实划分占用 10000–39999，随机负样本必须落在外面，
    否则造出来的「假订单号」可能恰好是评测集里的真订单（一轮审核在 dpo_random 里发现过 3 例）。
    """
    tool = rng.choice(ALL_TOOLS)
    arguments = {"order_id": f"ORD-{rng.randint(90000, 99999)}"}
    if tool == "apply_refund":
        arguments["amount"] = float(rng.randint(1, 1000))
        arguments["reason"] = "随机生成的理由"
    return _tool_call_message(tool, arguments)
