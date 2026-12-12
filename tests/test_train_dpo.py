"""DPO 训练测试：偏好对的编码、logp 计算和损失。

logp 算错不会让训练报错，只会让模型静默地学反（把 rejected 当成更好的），
所以这几个纯逻辑的函数必须能脱离模型单独验证。
"""

import math

import torch
from helpers import FakeTokenizer

from train.dataset import IGNORE_INDEX, encode_dpo_pair
from train.dpo import collate_pairs, dpo_loss, sequence_logps

TOOLS = [
    {
        "type": "function",
        "function": {"name": "cancel_order", "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}}},
    }
]

RECORD = {
    "task_id": "t",
    "turn": 0,
    "negative_type": "wrong_tool",
    "prompt": [
        {"role": "system", "content": "你是客服。"},
        {"role": "user", "content": "帮我取消订单 ORD-10001"},
    ],
    "chosen": [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "cancel_order", "arguments": '{"order_id": "ORD-10001"}'}}],
        }
    ],
    "rejected": [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "n0", "type": "function", "function": {"name": "apply_refund", "arguments": '{"order_id": "ORD-10001", "amount": 1.0, "reason": "x"}'}}],
        }
    ],
}


def trained_text(encoded: dict) -> str:
    """把没有被掩码的 token 还原成文本。"""
    return "".join(chr(token) for token, label in zip(encoded["input_ids"], encoded["labels"]) if label != IGNORE_INDEX)


def test_pair_masks_cover_only_the_actions():
    """chosen 和 rejected 的掩码都只放开各自的动作。"""
    encoded = encode_dpo_pair(FakeTokenizer(), RECORD, TOOLS)
    assert trained_text(encoded["chosen"]) == "CALL:cancel_order<|im_end|>"
    assert trained_text(encoded["rejected"]) == "CALL:apply_refund<|im_end|>"


def test_pair_shares_the_same_prompt():
    """两个动作的 prompt 部分必须完全相同，只有动作不同。"""
    encoded = encode_dpo_pair(FakeTokenizer(), RECORD, TOOLS)
    chosen_prompt = [t for t, l in zip(encoded["chosen"]["input_ids"], encoded["chosen"]["labels"]) if l == IGNORE_INDEX]
    rejected_prompt = [t for t, l in zip(encoded["rejected"]["input_ids"], encoded["rejected"]["labels"]) if l == IGNORE_INDEX]
    assert chosen_prompt == rejected_prompt


def test_sequence_logps_matches_manual_computation():
    """手算一遍 logp，确认错位和掩码都对。"""
    # 词表 3 个 token，序列 3 个位置
    logits = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]])
    labels = torch.tensor([[IGNORE_INDEX, IGNORE_INDEX, 1]])
    # 错位后只有位置 1 的 logits 参与：它预测 labels[2] = 1
    # log_softmax([1, 0, 0])[1] = 0 - log(e + 2)
    expected = -math.log(math.e + 2)
    assert abs(sequence_logps(logits, labels).item() - expected) < 1e-5


def test_sequence_logps_ignores_masked_positions():
    """全部被掩码时 logp 为 0。"""
    logits = torch.zeros(1, 3, 4)
    labels = torch.full((1, 3), IGNORE_INDEX)
    assert sequence_logps(logits, labels).item() == 0.0


def test_dpo_loss_prefers_chosen():
    """策略模型偏好 chosen 时损失小，偏好 rejected 时损失大。"""
    reference = torch.tensor([0.0])
    good = dpo_loss(torch.tensor([1.0]), torch.tensor([-1.0]), reference, reference, beta=0.1)
    bad = dpo_loss(torch.tensor([-1.0]), torch.tensor([1.0]), reference, reference, beta=0.1)
    assert good < bad


def test_dpo_loss_is_log2_when_indifferent():
    """策略和参考完全一样时，损失是 log 2。"""
    zeros = torch.tensor([0.0])
    assert abs(dpo_loss(zeros, zeros, zeros, zeros, beta=0.1).item() - math.log(2)) < 1e-5


def test_collate_pairs_splits_chosen_and_rejected():
    """补齐之后按奇偶位置拆回 chosen 和 rejected。"""
    batch = [
        {
            "chosen": {"input_ids": torch.tensor([1, 2]), "labels": torch.tensor([1, 2])},
            "rejected": {"input_ids": torch.tensor([3]), "labels": torch.tensor([3])},
        }
    ]
    chosen, rejected = collate_pairs(batch, pad_token_id=0)
    assert chosen["input_ids"].tolist() == [[1, 2]]
    assert rejected["input_ids"].tolist() == [[3, 0]]
