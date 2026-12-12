"""测试共用的小工具。

放在这里而不是各测试文件里，是为了让「脚本化模型」和「假分词器」只有一份定义——
M1 的循环测试、M2 的任务测试、M5/M6 的训练测试都要用它们。
"""

import json

from sandbox import ModelOutput


class ScriptedModel:
    """脚本化模型：按预先排好的顺序逐轮返回 ModelOutput。

    它满足 ModelFn 的签名 ``(messages, tools) -> ModelOutput``，所以可以直接传给
    run_episode。真实模型接入时只要也满足这个签名，循环代码不用改。

    seen_tools 记录模型最后一次看到的工具说明，用来验证循环确实把 schema 传给了模型。
    """

    def __init__(self, outputs):
        """
        Args:
            outputs: 预先排好的 ModelOutput 列表，每次调用按顺序弹出一个。
        """
        self.outputs = list(outputs)
        self.seen_tools = None

    def __call__(self, messages, tools):
        """满足 ModelFn 的签名：输入消息和工具说明，返回下一个 ModelOutput。"""
        self.seen_tools = tools
        return self.outputs.pop(0)


class FakeTokenizer:
    """极简分词器：一个字符一个 token，对话渲染成固定格式。

    用来在不加载真实模型的情况下测试「标签掩码」和「logp 计算」这类纯逻辑——
    它们算错不会让训练报错，只会让模型学到错误的东西，所以必须能单独验证。

    渲染规则模仿 Qwen3.5 模板的结构，其中最关键的一条是：
    **最后一条 user 消息之后的 assistant 轮次会带一个空的思考块，之前的轮次不带。**
    早期版本的掩码 bug 正是踩在这条规则上（用渲染前缀推算偏移量会错位），
    所以假分词器必须把它复现出来，测试才抓得到。
    """

    ASSISTANT_HEADER = "<|im_start|>assistant\n"
    THINK_BLOCK = "<think>\n\n</think>\n\n"
    IM_END = "<|im_end|>"

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, enable_thinking=False):
        """把消息渲染成文本。"""
        parts = []
        if tools:
            parts.append("<|im_start|>system\n" + json.dumps(tools, ensure_ascii=False) + self.IM_END + "\n")
        last_query = max((index for index, message in enumerate(messages) if message["role"] == "user"), default=-1)
        for index, message in enumerate(messages):
            role = message["role"]
            if role == "system":
                parts.append(message["content"] + self.IM_END + "\n")
            elif role == "user":
                parts.append("<|im_start|>user\n" + message["content"] + self.IM_END + "\n")
            elif role == "assistant":
                body = self._assistant_body(message)
                if index > last_query:
                    body = self.THINK_BLOCK + body
                parts.append(self.ASSISTANT_HEADER + body + self.IM_END + "\n")
            elif role == "tool":
                parts.append("<|im_start|>user\n<tool_response>\n" + message["content"] + "\n</tool_response>" + self.IM_END + "\n")
        if add_generation_prompt:
            parts.append(self.ASSISTANT_HEADER + (self.THINK_BLOCK if not enable_thinking else "<think>\n"))
        return "".join(parts)

    @staticmethod
    def _assistant_body(message: dict) -> str:
        """assistant 消息的正文：有工具调用就渲染工具名，否则渲染文字。"""
        calls = message.get("tool_calls")
        if calls:
            return "CALL:" + calls[0]["function"]["name"]
        return message.get("content") or ""

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        """一个字符一个 token，偏移量就是字符位置。"""
        result = {"input_ids": [ord(char) for char in text]}
        if return_offsets_mapping:
            result["offset_mapping"] = [(index, index + 1) for index in range(len(text))]
        return result
