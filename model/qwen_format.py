"""Qwen3.5 工具调用格式的解析。

模型输出的工具调用长这样（格式由 chat template 里的说明决定）：

    <tool_call>
    <function=get_order>
    <parameter=order_id>
    ORD-10001
    </parameter>
    </function>
    </tool_call>

注意这和 Qwen3 的 JSON 格式完全不同——Qwen3 是 ``{"name": ..., "arguments": {...}}``。
换模型时解析器必须跟着换，否则模型明明调对了工具，我们却认不出来。

这个文件只做「模型生成的文本 → ModelOutput」的转换，不依赖 transformers，
所以解析逻辑可以脱离模型单独测试——而解析恰恰是整条链路里最容易出错的一环。

**参数类型从哪来**：模板把参数值渲染成纯文本（数字变成 ``299.0``，字符串原样输出），
文本里已经没有类型信息了。所以解析时要对照工具的参数说明把值转回正确的类型，
否则 ``amount`` 会是字符串 ``"299.0"``，评估器拿它和 ``299.0`` 比对就会误判成参数填错。
"""

import json
import re

from sandbox import ModelOutput, ToolCall

# 一个 <tool_call> 块。用非贪婪匹配，保证多个块能分开。
TOOL_CALL_PATTERN = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
# 块里的函数名和函数体。
FUNCTION_PATTERN = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL)
# 函数体里的一个参数。
PARAMETER_PATTERN = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL)
# 只匹配开标签，用来发现「漏写 <tool_call> 包裹」或「标签没闭合」的函数块。
FUNCTION_OPEN_PATTERN = re.compile(r"<function=([^>\s]+)>")
# 即使关掉了思考模式，模型有时仍然会输出 <think> 块，解析前先剥掉。
THINK_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL)


def _parameter_schemas(tools: list[dict]) -> dict[str, dict]:
    """从工具说明里取出「工具名 -> {参数名: 该参数的 JSON Schema}」。

    Args:
        tools: OpenAI 格式的工具说明列表。

    Returns:
        工具名到参数说明的映射。
    """
    schemas: dict[str, dict] = {}
    for tool in tools:
        function = tool.get("function", tool)
        name = function.get("name")
        if name:
            schemas[name] = function.get("parameters", {}).get("properties", {})
    return schemas


def _coerce(raw: str, schema: dict | None):
    """把文本形式的参数值转回正确的 Python 类型。

    Args:
        raw: 标签之间的原始文本。
        schema: 这个参数的 JSON Schema；没有时用「能解析成 JSON 就解析」的启发式。

    Returns:
        转换后的值。转换失败时原样返回字符串——宁可类型不对，也不能把调用丢掉。
    """
    expected = (schema or {}).get("type")
    if expected == "string":
        # 明确是字符串就直接返回。否则 "12345" 这种订单号会被启发式解析成整数。
        return raw
    if expected in ("number", "integer"):
        try:
            return int(raw) if expected == "integer" else float(raw)
        except ValueError:
            return raw
    if expected == "boolean":
        return raw.strip().lower() in ("true", "1", "yes")
    if expected in ("object", "array"):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def _parse_block(block: str, schemas: dict[str, dict]) -> tuple[str, dict] | None:
    """解析一个 <tool_call> 块。

    Args:
        block: 标签之间的原始文本。
        schemas: 工具名到参数说明的映射。

    Returns:
        (工具名, 参数字典)；块里找不到完整的 <function=...>...</function> 时返回 None。
    """
    match = FUNCTION_PATTERN.search(block)
    if match is None:
        return None
    name, body = match.group(1), match.group(2)
    properties = schemas.get(name, {})
    arguments = {
        param_name: _coerce(raw_value, properties.get(param_name))
        for param_name, raw_value in PARAMETER_PATTERN.findall(body)
    }
    return name, arguments


def to_template_messages(messages: list[dict]) -> list[dict]:
    """把消息转成 Qwen3.5 的 chat template 期望的形式。

    Qwen3.5 的模板用 ``tool_call.arguments | items`` 遍历参数，要求 arguments 是字典；
    而我们记录的消息里它是 OpenAI 格式的 JSON 字符串。不转换的话渲染会直接报错
    （实测报 ``TypeError: Can only get item pairs from a mapping``）。

    放在这个文件而不是适配器里，是因为它不依赖 transformers，可以脱离模型测试。

    Args:
        messages: run_episode 记录的消息列表。

    Returns:
        转换后的消息列表，原列表不变。
    """
    converted = []
    for message in messages:
        tool_calls = message.get("tool_calls")
        if not tool_calls:
            converted.append(message)
            continue
        new_calls = []
        for call in tool_calls:
            function = dict(call.get("function", {}))
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    function["arguments"] = json.loads(arguments)
                except json.JSONDecodeError:
                    # 参数写坏了就当空参数，至少让模板能渲染。
                    function["arguments"] = {}
            new_calls.append({**call, "function": function})
        converted.append({**message, "tool_calls": new_calls})
    return converted


def parse_model_output(text: str, tools: list[dict], id_prefix: str = "call") -> tuple[ModelOutput, list[str]]:
    """把模型生成的文本解析成 ModelOutput。

    Args:
        text: 模型生成的文本，已经去掉了特殊 token。
        tools: 工具说明（OpenAI 格式），用来确定每个参数的类型。
        id_prefix: 生成工具调用编号的前缀。

    Returns:
        (解析结果, 解析失败的块原文)。第二个返回值用来统计「模型输出了格式错误的工具调用」，
        解析失败不会让程序崩溃，只是这次调用不被当成工具调用。
    """
    cleaned = THINK_PATTERN.sub("", text)
    blocks = TOOL_CALL_PATTERN.findall(cleaned)
    schemas = _parameter_schemas(tools)

    calls: list[ToolCall] = []
    malformed: list[str] = []
    for index, block in enumerate(blocks):
        parsed = _parse_block(block, schemas)
        if parsed is None:
            malformed.append(block)
            continue
        name, arguments = parsed
        calls.append(ToolCall(id=f"{id_prefix}_{index}", name=name, arguments=arguments))

    # 模型漏写 <tool_call> 包裹、或者标签没闭合时，函数块会落在上面的匹配之外。
    # 这种情况不能当成「模型没调工具」，要单独记为格式错误，否则失败原因会标错。
    outside = TOOL_CALL_PATTERN.sub("", cleaned)
    malformed.extend(f"<function={name}>（缺少 <tool_call> 包裹或标签未闭合）" for name in FUNCTION_OPEN_PATTERN.findall(outside))

    # 去掉工具调用块之后剩下的文字就是模型对用户说的话。
    content = outside.strip()
    return ModelOutput(content=content or None, tool_calls=calls), malformed
