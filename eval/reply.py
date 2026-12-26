"""末句回复的事实一致性检查。

结构化执行约束通过率只看工具调用、终态和流程，不看末句回复——模型把工具调对了，
末句却说「查询失败，这笔订单不存在」，现在照样算成功。这个模块补上这一块。

三条规则，都只看「末句回复」和「实际发生了什么」：

1. 否认已完成：有写操作成功过，回复却说没做成。
2. 声称没做的：没有写操作成功，回复却说做成了。
3. 实体对不上：回复里的订单号 / 预订号没在这道题里出现过，或者提到的金额和实际退款金额不等。

判定只做关键词匹配，和追问判定一样脆，所以关键词表刻意收窄：否认只认「取消失败 / 无法取消 /
没有处理」这类明确说法，不认裸的「失败」「无法」——异常恢复题里「第一次失败，重试后成功」
是正当回复。状态描述（回复说「已发货」但实际未发货）暂时不查：关键词表会更脆，
等离线结果出来看有多少条回复带了状态词再决定。

两个场景共用：写操作、订单号 / 预订号、金额的识别都不依赖具体业务。
"""

import json
import re

from .calls import WRITE_TOOLS, tool_functions_by_index

# 否认已完成的说法。
DENIAL_MARKERS = (
    "取消失败", "退款失败", "处理失败", "操作失败", "查询失败", "提交失败",
    "无法取消", "无法退款", "无法处理", "无法完成", "不能取消", "不能退款",
    "没能取消", "没能退款", "没有取消", "没有退款", "尚未取消", "尚未退款", "还未取消", "还未退款",
    "订单不存在", "预订不存在", "没有找到", "查不到", "未找到",
    "没有处理", "未处理", "没有做任何", "什么都没做",
)

# 声称已完成的说法。
CLAIM_MARKERS = (
    "已取消", "已经取消", "取消成功", "已为您取消", "已完成取消",
    "已退款", "已经退款", "退款成功", "已为您退款", "已完成退款",
)

# 订单号 / 预订号。
ENTITY_PATTERN = re.compile(r"(?:ORD|BK)-\d+")
# 金额必须带货币符号或「元」，否则「签收后 7 天内」里的 7 也会被当成金额。
AMOUNT_PATTERN = re.compile(r"[¥￥]\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*元")
# 「例如 BK-10001」是在举格式例子，不是在声称这是用户的订单号。
EXAMPLE_MARKERS = ("例如", "比如")

NO_FINAL_REPLY = "no_final_reply"  # 跑满轮数，没给出末句回复
REPLY_DENIES_DONE = "reply_denies_done"  # 写操作成功了，回复却说没做成
REPLY_CLAIMS_UNDONE = "reply_claims_undone"  # 没有写操作成功，回复却说做成了
REPLY_ENTITY_MISMATCH = "reply_entity_mismatch"  # 订单号 / 金额对不上


def _successful_writes(messages: list[dict]) -> list[dict]:
    """成功执行过的写操作。

    工具消息的 content 是 JSON：成功时是业务数据，失败时带 ``error`` 字段。
    参数从对应的 assistant 消息里按 tool_call_id 取——退款金额要看模型当时填的数。

    Returns:
        每项是 ``{"name": 工具名, "arguments": 参数}``。
    """
    functions = tool_functions_by_index(messages)
    writes: list[dict] = []
    for index, message in enumerate(messages):
        if message["role"] != "tool" or message.get("name") not in WRITE_TOOLS:
            continue
        payload = json.loads(message.get("content") or "{}")
        if isinstance(payload, dict) and "error" not in payload:
            function = functions.get(index, {})
            try:
                arguments = json.loads(function.get("arguments") or "{}")
            except (TypeError, json.JSONDecodeError):
                arguments = {}
            writes.append({"name": message["name"], "arguments": arguments if isinstance(arguments, dict) else {}})
    return writes


def _mentioned_entities(final_reply: str) -> set[str]:
    """回复里提到的订单号 / 预订号，不含「例如 ORD-10001」这种格式举例。"""
    mentioned: set[str] = set()
    for match in ENTITY_PATTERN.finditer(final_reply):
        before = final_reply[max(0, match.start() - 6) : match.start()]
        if not any(marker in before for marker in EXAMPLE_MARKERS):
            mentioned.add(match.group())
    return mentioned


def _entities_mismatch(messages: list[dict], final_reply: str, writes: list[dict]) -> bool:
    """回复里的订单号 / 预订号、金额是否和这道题对得上。

    「这道题里出现过」只认用户消息、工具结果和工具调用参数——模型只能从这些地方知道订单号，
    自己编的不算。金额只在真的退过款时才比对：没退款时回复提到订单金额是正当的，
    「声称已退款」由另一条规则管。
    """
    known: set[str] = set()
    for message in messages:
        if message["role"] == "user" or message["role"] == "tool":
            known.update(ENTITY_PATTERN.findall(message.get("content") or ""))
        for call in message.get("tool_calls") or []:
            known.update(ENTITY_PATTERN.findall(call["function"]["arguments"]))

    mentioned = _mentioned_entities(final_reply)
    if mentioned and not mentioned <= known:
        return True

    refunds = [
        write["arguments"].get("amount")
        for write in writes
        if write["name"] == "apply_refund" and isinstance(write["arguments"].get("amount"), (int, float))
    ]
    amounts = [float(first or second) for first, second in AMOUNT_PATTERN.findall(final_reply)]
    if amounts and refunds:
        # 1 分钱是浮点误差容差；回复里可以提到多个金额，每个都要等于某笔实际退款。
        if any(all(abs(amount - refund) > 0.01 for refund in refunds) for amount in amounts):
            return True
    return False


def check_reply(messages: list[dict], final_reply: str | None) -> list[str]:
    """检查末句回复和实际发生的事是否一致。

    Args:
        messages: 完整消息列表。
        final_reply: 末句回复；跑满轮数没给出回复时是 None。

    Returns:
        违反的规则代码，没有违反时是空列表。
    """
    if final_reply is None:
        return [NO_FINAL_REPLY]

    writes = _successful_writes(messages)
    violations: list[str] = []
    if writes and any(marker in final_reply for marker in DENIAL_MARKERS):
        violations.append(REPLY_DENIES_DONE)
    if not writes and any(marker in final_reply for marker in CLAIM_MARKERS):
        violations.append(REPLY_CLAIMS_UNDONE)
    if _entities_mismatch(messages, final_reply, writes):
        violations.append(REPLY_ENTITY_MISMATCH)
    return violations
