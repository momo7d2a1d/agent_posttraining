"""SFT 数据加载测试：重点验证标签掩码。

掩码算错不会让训练报错，只会让模型学到错误的东西（比如学着预测工具返回结果），
所以必须能脱离真实模型单独验证。这里用一个极简的假分词器：
一个字符一个 token，对话渲染成固定格式，结构模仿真实的 chat template。
"""

import json

import torch

from train.dataset import IGNORE_INDEX, SFTDataset, collate, encode_with_mask

TOOLS = [
    {
        "type": "function",
        "function": {"name": "get_order", "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}}},
    }
]

MESSAGES = [
    {"role": "system", "content": "你是客服。"},
    {"role": "user", "content": "帮我查订单"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_order", "arguments": '{"order_id": "ORD-10001"}'}}],
    },
    {"role": "tool", "name": "get_order", "tool_call_id": "c1", "content": '{"status": "待发货"}'},
    {"role": "assistant", "content": "您的订单待发货。"},
]


class FakeTokenizer:
    """极简分词器：一个字符一个 token，对话渲染成固定格式。

    渲染规则模仿真实模板的结构：每条 assistant 消息以 ``<|im_start|>assistant\\n`` 开头、
    以 ``<|im_end|>\\n`` 结尾；生成提示只追加 ``<|im_start|>assistant\\n``。
    """

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, enable_thinking=False):
        """把消息渲染成文本。"""
        parts = []
        if tools:
            parts.append("<|im_start|>system\n" + json.dumps(tools, ensure_ascii=False) + "<|im_end|>\n")
        for message in messages:
            role = message["role"]
            if role == "system":
                parts.append(message["content"] + "<|im_end|>\n")
            elif role == "user":
                parts.append("<|im_start|>user\n" + message["content"] + "<|im_end|>\n")
            elif role == "assistant":
                parts.append("<|im_start|>assistant\n" + self._assistant_body(message) + "<|im_end|>\n")
            elif role == "tool":
                parts.append("<|im_start|>user\n<tool_response>\n" + message["content"] + "\n</tool_response><|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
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


def trained_text(encoded: dict) -> str:
    """把没有被掩码的 token 还原成文本。"""
    return "".join(chr(token) for token, label in zip(encoded["input_ids"], encoded["labels"]) if label != IGNORE_INDEX)


def test_mask_covers_exactly_the_assistant_outputs():
    """掩码只放开模型自己生成的部分：每条 assistant 消息的内容 + 结束符。"""
    encoded = encode_with_mask(FakeTokenizer(), MESSAGES, TOOLS)
    assert trained_text(encoded) == "CALL:get_order<|im_end|>您的订单待发货。<|im_end|>"


def test_environment_messages_are_masked_out():
    """system、user、tool 的内容一个 token 都不该算 loss。"""
    text = trained_text(encode_with_mask(FakeTokenizer(), MESSAGES, TOOLS))
    assert "你是客服" not in text  # system
    assert "帮我查订单" not in text  # user
    assert '"status"' not in text  # tool 返回结果


def test_every_assistant_turn_is_trained():
    """两轮 assistant 都要被覆盖，不能漏掉任何一轮。"""
    encoded = encode_with_mask(FakeTokenizer(), MESSAGES, TOOLS)
    assert trained_text(encoded).count("<|im_end|>") == 2


def test_labels_align_with_input_ids():
    """labels 和 input_ids 等长，被放开的位置标签值等于对应的 token。"""
    encoded = encode_with_mask(FakeTokenizer(), MESSAGES, TOOLS)
    assert len(encoded["labels"]) == len(encoded["input_ids"])
    for token, label in zip(encoded["input_ids"], encoded["labels"]):
        assert label in (IGNORE_INDEX, token)


def test_dataset_truncates_to_max_length(tmp_path):
    """超长序列被截断，labels 同步截断。"""
    path = tmp_path / "sft.jsonl"
    path.write_text(json.dumps({"messages": MESSAGES}, ensure_ascii=False) + "\n", encoding="utf-8")
    dataset = SFTDataset(path, FakeTokenizer(), TOOLS, max_length=20)
    item = dataset[0]
    assert len(item["input_ids"]) == 20
    assert len(item["labels"]) == 20


def test_collate_pads_to_the_same_length():
    """补齐后长度一致，补齐位置不算 loss、也不参与注意力。"""
    batch = [
        {"input_ids": torch.tensor([1, 2, 3]), "labels": torch.tensor([1, 2, IGNORE_INDEX])},
        {"input_ids": torch.tensor([4, 5]), "labels": torch.tensor([4, IGNORE_INDEX])},
    ]
    padded = collate(batch, pad_token_id=0)
    assert padded["input_ids"].tolist() == [[1, 2, 3], [4, 5, 0]]
    assert padded["labels"].tolist() == [[1, 2, IGNORE_INDEX], [4, IGNORE_INDEX, IGNORE_INDEX]]
    assert padded["attention_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]
