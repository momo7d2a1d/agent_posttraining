"""SFT 数据加载测试：重点验证标签掩码。

掩码算错不会让训练报错，只会让模型学到错误的东西（比如学着预测工具返回结果），
所以必须能脱离真实模型单独验证。这里用 helpers 里的假分词器：
一个字符一个 token，对话渲染成固定格式，结构模仿真实的 chat template。
"""

import json

import torch
from helpers import FakeTokenizer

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

# 有两条 user 消息的对话：用户初始诉求 + 用户模拟器补上的订单号。
# 信息缺失类任务是唯一有这种结构的类型。
MULTI_USER_MESSAGES = [
    {"role": "system", "content": "你是客服。"},
    {"role": "user", "content": "我想取消一个订单。"},
    {"role": "assistant", "content": "请问您的订单号是多少？"},
    {"role": "user", "content": "我的订单号是 ORD-10001。"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "cancel_order", "arguments": '{"order_id": "ORD-10001"}'}}],
    },
    {"role": "tool", "name": "cancel_order", "tool_call_id": "c2", "content": '{"status": "已取消"}'},
    {"role": "assistant", "content": "已为您取消订单 ORD-10001。"},
]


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


def test_dataset_prefers_tools_from_the_record(tmp_path):
    """记录自带的工具说明优先于数据集级别的默认说明。

    混合场景的数据里电商和酒店样本在同一个文件，工具说明必须跟着样本走，
    否则酒店样本会带着电商的工具说明去训练。
    """
    record_tools = [
        {"type": "function", "function": {"name": "get_booking", "parameters": {"type": "object", "properties": {}}}}
    ]
    path = tmp_path / "sft.jsonl"
    record = {"tools": record_tools, "messages": MESSAGES}
    path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")

    dataset = SFTDataset(path, FakeTokenizer(), TOOLS)
    text = "".join(chr(token) for token in dataset[0]["input_ids"])
    # 假分词器把工具说明渲染成第一段 system 内容，在第一条 user 消息之前。
    system_part = text.split("<|im_start|>user")[0]
    assert "get_booking" in system_part
    assert "get_order" not in system_part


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


def test_mask_covers_the_ask_in_multi_user_conversations():
    """有两条 user 消息的对话，「该提问」那一轮必须参与 loss。

    这是 M5 踩过的坑：模板里思考块加不加取决于整段对话里最后一条 user 消息的位置，
    用「渲染前缀」推算偏移量会在这种对话上错位——提问那一轮被完全排除在 loss 之外，
    模型因此永远学不会提问，信息缺失类任务从 100% 掉到 0%。
    """
    text = trained_text(encode_with_mask(FakeTokenizer(), MULTI_USER_MESSAGES, TOOLS))
    assert text == "请问您的订单号是多少？<|im_end|>CALL:cancel_order<|im_end|>已为您取消订单 ORD-10001。<|im_end|>"


def test_mask_never_includes_role_markers():
    """任何情况下掩码都不该覆盖角色标记——模型不该学着生成「<|im_start|>user」这种东西。"""
    for messages in (MESSAGES, MULTI_USER_MESSAGES):
        text = trained_text(encode_with_mask(FakeTokenizer(), messages, TOOLS))
        assert "<|im_start|>" not in text
        assert "<|im_end|>" in text


def test_mask_never_includes_the_think_block():
    """思考块在推理时属于提示词的一部分，模型不生成它，不该算 loss。"""
    for messages in (MESSAGES, MULTI_USER_MESSAGES):
        text = trained_text(encode_with_mask(FakeTokenizer(), messages, TOOLS))
        assert "<think>" not in text


def test_last_action_supervision_matches_dpo_chosen(tmp_path):
    import pytest

    from train.dataset import encode_dpo_pair

    tokenizer = FakeTokenizer()
    for messages in (MESSAGES, MULTI_USER_MESSAGES, MULTI_USER_MESSAGES[:-2]):
        pair = {"prompt": messages[:-1], "chosen": messages[-1:], "rejected": MESSAGES[-1:]}
        chosen = encode_dpo_pair(tokenizer, pair, TOOLS)["chosen"]
        assert encode_with_mask(tokenizer, messages, TOOLS, last_action_only=True) == chosen
        assert trained_text(chosen).count("<|im_end|>") == 1

    path = tmp_path / "positive.jsonl"
    path.write_text(json.dumps({"messages": MESSAGES}), encoding="utf-8")
    assert trained_text(SFTDataset(path, tokenizer, TOOLS, last_action_only=True)[0]) == "您的订单待发货。<|im_end|>"
    with pytest.raises(ValueError, match="截断"):
        SFTDataset(path, tokenizer, TOOLS, max_length=2, last_action_only=True)[0]
    with pytest.raises(ValueError, match="assistant"):
        encode_with_mask(tokenizer, MESSAGES[:-1], TOOLS, last_action_only=True)
