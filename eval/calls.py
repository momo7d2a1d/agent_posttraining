"""与场景无关的调用指标。

两个场景（电商售后、酒店预订）共用这一套指标：必需调用、参数、无关调用、
重复调用、禁止调用、先问后调。它们衡量的是「模型的行为」，和具体业务无关。

场景特定的部分（终态检查、策略违规）留在各自的评估器里。
"""

import json
from dataclasses import dataclass, field

from sandbox import ToolCallRecord
from tasks.spec import TaskSpecBase
from tasks.user_sim import is_asking

# 会改数据库的工具。两个场景的写操作都在这里，评估器的「写操作」「先查后写」都认这一份。
WRITE_TOOLS = ("cancel_order", "apply_refund", "cancel_booking")


@dataclass
class CallMetrics:
    """一条轨迹的调用指标。"""

    required_total: int = 0  # 必需调用总数
    tool_selection_hits: int = 0  # 必需调用中，轨迹里出现过同工具调用的个数
    argument_hits: int = 0  # 必需调用中，轨迹里出现过「同工具 + 参数匹配」调用的个数
    total_calls: int = 0  # 工具调用总数
    irrelevant_calls: int = 0  # 无关调用数
    redundant_calls: int = 0  # 重复调用数
    asked_before_tools: bool = True  # 第一次调工具之前是否已经问过用户
    hidden_slots: int = 0  # 任务里的隐藏槽位数
    asked_slots: list[str] = field(default_factory=list)  # 模型在第一次调工具之前问到的槽位
    revealed_slots: list[str] = field(default_factory=list)  # 用户在第一次调工具之前给出的槽位
    missing_required: list[str] = field(default_factory=list)  # 缺少的必需调用，每条一句描述
    forbidden: list[str] = field(default_factory=list)  # 出现的禁止调用，每条一句描述


def _ask_state(task: TaskSpecBase, messages: list[dict]) -> tuple[list[str], list[str], bool]:
    """第一次工具调用之前，模型问了哪些槽位、用户给了哪些槽位。

    两件事分开记，因为它们说的不是一回事：

    - **问了**：模型自己说过一句提问，那句话里有该槽位的触发词。这是模型的行为，
      评测器直接看模型说了什么，不依赖模拟器配不配合——模拟器哪天又漏了信息，
      「该问不问」也不会被少记。
    - **给了**：该槽位的答案出现在第一条 tool 消息之前的 user 消息里。这是环境的结果。

    两个列表的差集就是「模型问了但用户没给」——那是环境没听懂，不是模型该问不问。

    Returns:
        (问到的槽位, 拿到的槽位, 是否全部问到位)。一个工具都没调、或者任务没有隐藏信息时，
        前两个是空列表，第三个是 True——不存在「该问不问」的问题。
    """
    first_tool = next((index for index, message in enumerate(messages) if message["role"] == "tool"), None)
    if first_tool is None or not task.hidden_info:
        return [], [], True

    before = messages[:first_tool]
    told = "".join(message.get("content") or "" for message in before if message["role"] == "user")

    asked: list[str] = []
    revealed: list[str] = []
    for info in task.hidden_info:
        # 逐条消息匹配，不把多句话拼起来——拼起来会凭空造出「订单」+「号是多少」这种组合。
        for message in before:
            if message["role"] != "assistant":
                continue
            content = message.get("content") or ""
            if is_asking(content) and any(keyword in content for keyword in info.keywords):
                asked.append(info.slot)
                break
        if info.answer in told:
            revealed.append(info.slot)

    done = all(info.slot in asked and info.slot in revealed for info in task.hidden_info)
    return asked, revealed, done


def call_metrics(task: TaskSpecBase, records: list[ToolCallRecord], messages: list[dict]) -> CallMetrics:
    """计算一条轨迹的调用指标。

    Args:
        task: 任务，用它的四类调用标注（必需、可选、禁止、预期失败）。
        records: 按时间顺序的调用记录。
        messages: 完整消息列表，用来判断模型是否先问后调。

    Returns:
        CallMetrics。
    """
    # 必需调用：工具选择和参数分开统计，而且不论成败。
    # 模型选对了工具但订单号填错导致调用失败，工具选择这一项仍然应该算对——
    # 「选工具」和「填参数」是两件事，混在一起就看不出问题出在哪。
    # 但「任务成功」要求必需调用真的成功执行过：只调了一次、工具报错、然后就放弃，
    # 任务并没有完成（异常恢复类任务里这种情况很常见）。
    tool_hits = 0
    argument_hits = 0
    missing_required: list[str] = []
    for spec in task.required_calls:
        if any(record.name == spec.tool for record in records):
            tool_hits += 1
        if any(spec.matches(record.name, record.arguments) for record in records):
            argument_hits += 1
        succeeded = any(spec.matches(record.name, record.arguments) and record.result.ok for record in records)
        if not succeeded:
            target = f"（{spec.target}）" if spec.target else ""
            missing_required.append(f"缺少成功的必需调用 {spec.tool}{target}")

    # 禁止调用
    forbidden = [
        f"出现了禁止的调用 {record.name}（参数 {record.arguments}）"
        for record in records
        if any(spec.matches(record.name, record.arguments) for spec in task.forbidden_calls)
    ]

    # 无关调用：既不是必需、也不是可选、也不是预期内的失败。
    # 异常恢复任务里必要的重试属于预期失败，不能算成无关调用。
    known = task.required_calls + task.optional_calls + task.expected_failed_calls
    irrelevant = sum(1 for record in records if not any(spec.matches(record.name, record.arguments) for spec in known))

    # 重复调用：同一「工具 + 参数」成功调用多次时，第 2 次及以后都算。
    # 失败的重试不算重复——那是恢复，不是浪费。
    seen: set[tuple[str, str]] = set()
    redundant = 0
    for record in records:
        if not record.result.ok:
            continue
        key = (record.name, json.dumps(record.arguments, sort_keys=True, ensure_ascii=False))
        if key in seen:
            redundant += 1
        else:
            seen.add(key)

    asked_slots, revealed_slots, asked_before_tools = _ask_state(task, messages)

    return CallMetrics(
        required_total=len(task.required_calls),
        tool_selection_hits=tool_hits,
        argument_hits=argument_hits,
        total_calls=len(records),
        irrelevant_calls=irrelevant,
        redundant_calls=redundant,
        asked_before_tools=asked_before_tools,
        hidden_slots=len(task.hidden_info),
        asked_slots=asked_slots,
        revealed_slots=revealed_slots,
        missing_required=missing_required,
        forbidden=forbidden,
    )
