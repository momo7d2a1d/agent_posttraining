"""Qwen3.5 工具调用解析测试。

解析器是模型和评测之间唯一的接口，它出错的后果很隐蔽：
格式写错的调用被悄悄当成「模型没调工具」，任务被判失败，但原因标的是「漏调」，
而不是真实的「格式错误」。所以每种输入形态都要有测试。
"""

from model.qwen_format import parse_model_output, to_template_messages

# 测试用的工具说明：覆盖字符串、数字、整数、布尔、对象、数组几种参数类型。
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_refund",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "amount": {"type": "number"},
                    "reason": {"type": "string"},
                },
                "required": ["order_id", "amount", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "configure",
            "parameters": {
                "type": "object",
                "properties": {
                    "enabled": {"type": "boolean"},
                    "options": {"type": "object"},
                    "tags": {"type": "array"},
                    "count": {"type": "integer"},
                },
            },
        },
    },
]


def parse(text):
    """解析并只返回结果，测试里大多数情况不关心失败块。"""
    output, _ = parse_model_output(text, TOOLS)
    return output


def call_block(name, *parameters):
    """按 Qwen3.5 的格式拼一个工具调用块。

    Args:
        name: 函数名。
        *parameters: (参数名, 参数值文本) 元组。
    """
    body = "".join(f"<parameter={key}>\n{value}\n</parameter>\n" for key, value in parameters)
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


# --- 正常解析 -----------------------------------------------------------------


def test_parses_single_tool_call():
    """标准格式：一个块、一个参数。"""
    output = parse(call_block("get_order", ("order_id", "ORD-10001")))
    assert len(output.tool_calls) == 1
    assert output.tool_calls[0].name == "get_order"
    assert output.tool_calls[0].arguments == {"order_id": "ORD-10001"}
    assert output.content is None


def test_parses_multiple_tool_calls():
    """模型一轮里并行调多个工具。"""
    text = call_block("get_order", ("order_id", "ORD-10001")) + "\n" + call_block("get_order", ("order_id", "ORD-10002"))
    output = parse(text)
    assert [call.arguments["order_id"] for call in output.tool_calls] == ["ORD-10001", "ORD-10002"]
    assert output.tool_calls[0].id != output.tool_calls[1].id


def test_parses_call_without_parameters():
    """没有参数的函数：参数字典为空，但调用本身要认出来。"""
    output = parse(call_block("get_order"))
    assert output.tool_calls[0].name == "get_order"
    assert output.tool_calls[0].arguments == {}


def test_plain_text_becomes_content():
    """没有工具调用时，整段文字就是模型对用户说的话。"""
    output = parse("您的订单已取消。")
    assert output.tool_calls == []
    assert output.content == "您的订单已取消。"


def test_keeps_text_before_tool_call():
    """模板允许模型在调用前先说一句话，这句话要保留为 content。"""
    output = parse("好的，我帮您查一下。\n" + call_block("get_order", ("order_id", "ORD-10001")))
    assert output.content == "好的，我帮您查一下。"
    assert len(output.tool_calls) == 1


def test_strips_think_block():
    """即使关掉了思考模式，模型有时还是会输出 <think> 块，解析前要剥掉。"""
    output = parse("<think>\n我需要先查订单\n</think>\n好的，我帮您查。")
    assert output.content == "好的，我帮您查。"


def test_multiline_parameter_value():
    """参数值可以跨多行。"""
    output = parse(call_block("apply_refund", ("order_id", "ORD-10001"), ("amount", "299.0"), ("reason", "第一行\n第二行")))
    assert output.tool_calls[0].arguments["reason"] == "第一行\n第二行"


# --- 参数类型转换 -------------------------------------------------------------


def test_parameter_types_follow_schema():
    """文本里的值没有类型信息，要对照工具说明转回正确的类型。"""
    output = parse(
        call_block(
            "configure",
            ("enabled", "true"),
            ("options", '{"mode": "fast"}'),
            ("tags", '["a", "b"]'),
            ("count", "3"),
        )
    )
    arguments = output.tool_calls[0].arguments
    assert arguments["enabled"] is True
    assert arguments["options"] == {"mode": "fast"}
    assert arguments["tags"] == ["a", "b"]
    assert arguments["count"] == 3


def test_number_parameter_becomes_float():
    """金额必须转成数字，否则评估器拿它和 299.0 比对会误判成参数填错。"""
    output = parse(call_block("apply_refund", ("order_id", "ORD-10001"), ("amount", "299.0"), ("reason", "测试")))
    assert output.tool_calls[0].arguments["amount"] == 299.0
    assert isinstance(output.tool_calls[0].arguments["amount"], float)


def test_numeric_looking_string_stays_string():
    """长得像数字的字符串参数不能被转成数字。

    这是「按 schema 转换」相对「能解析成 JSON 就解析」的关键区别：
    订单号如果是 "12345"，启发式会把它变成整数，评估就全错了。
    """
    output = parse(call_block("get_order", ("order_id", "12345")))
    assert output.tool_calls[0].arguments["order_id"] == "12345"
    assert isinstance(output.tool_calls[0].arguments["order_id"], str)


def test_unknown_tool_falls_back_to_heuristic():
    """工具说明里没有的工具，参数类型只能靠启发式：能解析成 JSON 就解析。"""
    output = parse(call_block("unknown_tool", ("count", "3"), ("name", "abc")))
    assert output.tool_calls[0].arguments == {"count": 3, "name": "abc"}


# --- 格式错误 -----------------------------------------------------------------


def test_missing_wrapper_is_reported():
    """漏写 <tool_call> 包裹：不能当成「模型没调工具」，要记为格式错误。"""
    text = "<function=get_order>\n<parameter=order_id>\nORD-10001\n</parameter>\n</function>"
    output, malformed = parse_model_output(text, TOOLS)
    assert output.tool_calls == []
    assert len(malformed) == 1


def test_unclosed_tool_call_tag_is_reported():
    """<tool_call> 没闭合：函数块落在匹配之外，同样记为格式错误。"""
    text = "<tool_call>\n<function=get_order>\n<parameter=order_id>\nORD-10001\n</parameter>\n</function>"
    output, malformed = parse_model_output(text, TOOLS)
    assert output.tool_calls == []
    assert len(malformed) == 1


def test_block_without_function_is_reported():
    """<tool_call> 块里没有完整的 <function=...>...</function>。"""
    output, malformed = parse_model_output("<tool_call>\n这里没有函数\n</tool_call>", TOOLS)
    assert output.tool_calls == []
    assert len(malformed) == 1


def test_one_bad_block_does_not_lose_the_good_ones():
    """多个块里有一个写错时，其余正常的仍要解析出来。"""
    text = call_block("get_order", ("order_id", "ORD-10001")) + "\n<tool_call>\n坏的\n</tool_call>"
    output, malformed = parse_model_output(text, TOOLS)
    assert len(output.tool_calls) == 1
    assert output.tool_calls[0].arguments == {"order_id": "ORD-10001"}
    assert len(malformed) == 1


def test_empty_output():
    """模型什么都没生成。"""
    output, malformed = parse_model_output("", TOOLS)
    assert output.content is None
    assert output.tool_calls == []
    assert malformed == []


def test_whitespace_only_output():
    """只有空白：content 为 None，而不是一个空字符串。"""
    output = parse("   \n  ")
    assert output.content is None


# --- 消息格式转换 -------------------------------------------------------------


def test_arguments_string_becomes_dict():
    """模板要求 arguments 是字典，我们记录的是 JSON 字符串，必须转换。

    不转换的话渲染会直接报 TypeError（实测确认过）。
    """
    messages = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_order", "arguments": '{"order_id": "ORD-10001"}'}}
            ],
        }
    ]
    converted = to_template_messages(messages)
    assert converted[0]["tool_calls"][0]["function"]["arguments"] == {"order_id": "ORD-10001"}


def test_messages_without_tool_calls_are_unchanged():
    """没有工具调用的消息原样返回。"""
    messages = [{"role": "user", "content": "你好"}]
    assert to_template_messages(messages) == messages


def test_original_messages_are_not_modified():
    """转换不能改原列表，否则轨迹记录会被污染。"""
    original = '{"order_id": "ORD-10001"}'
    messages = [
        {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "get_order", "arguments": original}}]}
    ]
    to_template_messages(messages)
    assert messages[0]["tool_calls"][0]["function"]["arguments"] == original


def test_broken_arguments_become_empty_dict():
    """参数 JSON 写坏了就当空参数，至少让模板能渲染。"""
    messages = [
        {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "get_order", "arguments": "{不是 JSON}"}}]}
    ]
    converted = to_template_messages(messages)
    assert converted[0]["tool_calls"][0]["function"]["arguments"] == {}
