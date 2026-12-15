"""分组元数据：每道题属于哪个说法、哪种工具组合、考哪几条政策。

独立测试集要求按四个维度分组报告——说法、任务结构、工具组合、政策。任务结构（类型 × 难度）
结果里本来就有；这里补另外三个：说法和工具组合从题面和标注里取，政策标签从标注里推。

政策标签是推出来的，不手写：生成器改了标注，标签自动跟着变，不会和题目对不上。
"""

import re

from tasks.spec import TaskSpecBase

from .calls import WRITE_TOOLS

# 订单号 / 预订号。
ID_PATTERN = re.compile(r"(?:ORD|BK)-\d+")


def phrasing_skeleton(message: str) -> str:
    """话术骨架：把订单号 / 预订号换成占位符。

    不能按原话分组：每道题的订单号都不一样，150 道题会分成 150 组。
    """
    return ID_PATTERN.sub("<编号>", message)


def tool_set(task: TaskSpecBase) -> str:
    """这道题标注里出现过的工具，按名字排序后拼起来。

    必需、可选、禁止、预期失败四类都算——「这道题涉及哪些工具」比「标准答案用了哪些」
    更能区分任务，比如无须调用类任务的标注是五个工具全禁。
    """
    specs = task.required_calls + task.optional_calls + task.forbidden_calls + task.expected_failed_calls
    names = sorted({spec.tool for spec in specs})
    return "+".join(names) or "无"


def policy_tags(task: TaskSpecBase) -> list[str]:
    """这道题考的是哪几条政策规则。

    从标注里推出来：

    - ``ask_before_tools``：要求先问再动手（政策：没给订单号先问）。
    - ``retry_after_failure``：注入了故障（政策：工具失败要重试）。
    - ``no_tool_for_policy``：没有任何必需或可选调用（政策：只问政策不调工具）。
    - ``forbidden_action``：某个具体实体上禁止某个动作（政策：不该取消的别取消、不该退款的别退款）。
    - ``check_before_write``：先查资格再写（政策：写操作前必须先查）。
    - ``exact_amount``：退款金额写明了（政策：退款金额等于实付）。

    一道题可以有好几个标签，所以按政策分组时各组会重叠。
    """
    solution = task.required_calls + task.optional_calls
    tags: list[str] = []
    if task.require_ask_before_tools:
        tags.append("ask_before_tools")
    if task.faults:
        tags.append("retry_after_failure")
    if not solution:
        tags.append("no_tool_for_policy")
    if any(spec.order_id is not None for spec in task.forbidden_calls):
        tags.append("forbidden_action")
    if any(spec.tool.startswith("check_") for spec in solution) and any(
        spec.tool in WRITE_TOOLS for spec in task.required_calls
    ):
        tags.append("check_before_write")
    if any(spec.tool == "apply_refund" and spec.amount is not None for spec in task.required_calls):
        tags.append("exact_amount")
    return tags
