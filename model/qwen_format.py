"""Qwen3 工具调用格式的解析。

模型输出的工具调用长这样（格式由 chat template 里的说明决定）：

    <tool_call>
    {"name": "get_order", "arguments": {"order_id": "ORD-10001"}}
    </tool_call>

这个文件只做「模型生成的文本 → ModelOutput」的转换，不依赖 transformers，
所以解析逻辑可以脱离模型单独测试——而解析恰恰是整条链路里最容易出错的一环。

**为什么解析要这么小心**：1.7B 的小模型很可能输出格式不规范的调用
（JSON 写错、缺字段、标签没闭合）。解析器必须做到两件事：
不因为格式错误而崩溃；把「格式错误」这件事如实记下来，而不是悄悄丢掉——
因为「输出格式不对」本身就是 SFT 要修的问题之一。
"""

import json
import re

from sandbox import ModelOutput, ToolCall

# 匹配一个 <tool_call> 块。用非贪婪匹配，保证多个块能分开。
TOOL_CALL_PATTERN = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)

# 即使关掉了思考模式，模型有时仍然会输出 <think> 块，解析前先剥掉。
THINK_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL)


def _parse_block(block: str) -> tuple[str, dict] | None:
    """解析一个 <tool_call> 块里的 JSON。

    Args:
        block: 标签之间的原始文本。

    Returns:
        (工具名, 参数字典)；格式不对时返回 None。
    """
    try:
        payload = json.loads(block)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None

    name = payload.get("name")
    arguments = payload.get("arguments")
    if not isinstance(name, str) or not name:
        return None

    # 有些模型会把 arguments 写成 JSON 字符串而不是对象，容错解析一次。
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return None
    if not isinstance(arguments, dict):
        return None

    return name, arguments


def parse_model_output(text: str, id_prefix: str = "call") -> tuple[ModelOutput, list[str]]:
    """把模型生成的文本解析成 ModelOutput。

    Args:
        text: 模型生成的文本，已经去掉了特殊 token。
        id_prefix: 生成工具调用编号的前缀。

    Returns:
        (解析结果, 解析失败的块原文)。第二个返回值用来统计「模型输出了格式错误的工具调用」，
        解析失败时不会让程序崩溃，只是这次调用不被当成工具调用。
    """
    cleaned = THINK_PATTERN.sub("", text)
    blocks = TOOL_CALL_PATTERN.findall(cleaned)

    calls: list[ToolCall] = []
    malformed: list[str] = []
    for index, block in enumerate(blocks):
        parsed = _parse_block(block)
        if parsed is None:
            malformed.append(block)
            continue
        name, arguments = parsed
        calls.append(ToolCall(id=f"{id_prefix}_{index}", name=name, arguments=arguments))

    # 去掉工具调用块之后剩下的文字就是模型对用户说的话。
    content = TOOL_CALL_PATTERN.sub("", cleaned).strip()
    return ModelOutput(content=content or None, tool_calls=calls), malformed
