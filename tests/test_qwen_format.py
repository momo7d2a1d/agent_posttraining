"""Qwen3 工具调用解析测试。

解析器是模型和评测之间唯一的接口，它出错的后果很隐蔽：
格式写错的调用被悄悄当成「模型没调工具」，任务被判失败，但原因标的是「漏调」，
而不是真实的「格式错误」。所以每种输入形态都要有测试。
"""

from model.qwen_format import parse_model_output


def parse(text):
    """解析并只返回结果，测试里大多数情况不关心失败块。"""
    output, _ = parse_model_output(text)
    return output


def test_parses_single_tool_call():
    """标准格式：一个块，参数是对象。"""
    output = parse('<tool_call>\n{"name": "get_order", "arguments": {"order_id": "ORD-10001"}}\n</tool_call>')
    assert len(output.tool_calls) == 1
    assert output.tool_calls[0].name == "get_order"
    assert output.tool_calls[0].arguments == {"order_id": "ORD-10001"}
    assert output.content is None


def test_parses_multiple_tool_calls():
    """模型一轮里并行调多个工具。"""
    text = (
        '<tool_call>\n{"name": "get_order", "arguments": {"order_id": "ORD-10001"}}\n</tool_call>\n'
        '<tool_call>\n{"name": "get_shipping", "arguments": {"order_id": "ORD-10002"}}\n</tool_call>'
    )
    output = parse(text)
    assert [call.name for call in output.tool_calls] == ["get_order", "get_shipping"]
    assert output.tool_calls[0].id != output.tool_calls[1].id


def test_plain_text_becomes_content():
    """没有工具调用时，整段文字就是模型对用户说的话。"""
    output = parse("您的订单已取消。")
    assert output.tool_calls == []
    assert output.content == "您的订单已取消。"


def test_keeps_text_around_tool_call():
    """工具调用前后的文字要保留为 content。"""
    text = '好的，我帮您查一下。\n<tool_call>\n{"name": "get_order", "arguments": {}}\n</tool_call>'
    output = parse(text)
    assert output.content == "好的，我帮您查一下。"
    assert len(output.tool_calls) == 1


def test_strips_think_block():
    """即使关掉了思考模式，模型有时还是会输出 <think> 块，解析前要剥掉。"""
    text = '<think>\n我需要先查订单\n</think>\n好的，我帮您查。'
    output = parse(text)
    assert output.content == "好的，我帮您查。"


def test_arguments_as_json_string():
    """有些模型把 arguments 写成 JSON 字符串而不是对象，要容错解析一次。"""
    text = '<tool_call>\n{"name": "get_order", "arguments": "{\\"order_id\\": \\"ORD-10001\\"}"}\n</tool_call>'
    output = parse(text)
    assert output.tool_calls[0].arguments == {"order_id": "ORD-10001"}


def test_malformed_json_is_reported_not_crashed():
    """JSON 写错：不能崩溃，记入失败块，不产生工具调用。"""
    output, malformed = parse_model_output('<tool_call>\n{"name": "get_order", "arguments": \n</tool_call>')
    assert output.tool_calls == []
    assert len(malformed) == 1


def test_missing_name_is_reported():
    """缺 name 字段：同样记为失败块。"""
    output, malformed = parse_model_output('<tool_call>\n{"arguments": {}}\n</tool_call>')
    assert output.tool_calls == []
    assert len(malformed) == 1


def test_arguments_not_object_is_reported():
    """arguments 不是对象也不是 JSON 字符串：记为失败块。"""
    output, malformed = parse_model_output('<tool_call>\n{"name": "get_order", "arguments": 123}\n</tool_call>')
    assert output.tool_calls == []
    assert len(malformed) == 1


def test_one_bad_block_does_not_lose_the_good_ones():
    """多个块里有一个写错时，其余正常的仍要解析出来。"""
    text = (
        '<tool_call>\n{"name": "get_order", "arguments": {"order_id": "ORD-10001"}}\n</tool_call>\n'
        '<tool_call>\n{这不是 JSON}\n</tool_call>'
    )
    output, malformed = parse_model_output(text)
    assert len(output.tool_calls) == 1
    assert output.tool_calls[0].name == "get_order"
    assert len(malformed) == 1


def test_unclosed_tag_is_ignored():
    """标签没闭合：匹配不到，不产生工具调用，也不算失败块。"""
    output, malformed = parse_model_output('<tool_call>\n{"name": "get_order", "arguments": {}}')
    assert output.tool_calls == []
    assert malformed == []


def test_empty_output():
    """模型什么都没生成。"""
    output, malformed = parse_model_output("")
    assert output.content is None
    assert output.tool_calls == []
    assert malformed == []


def test_whitespace_only_output():
    """只有空白：content 为 None，而不是一个空字符串。"""
    output = parse("   \n  ")
    assert output.content is None
