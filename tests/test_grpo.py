"""GRPO 的纯数学部分：组内优势、逐 token 对数概率、损失方向。

这一层不依赖模型和 peft，本机就能测；真正的采样和更新在云端跑。
"""

import torch

from train.grpo import compute_advantages, grpo_loss, ratio_stats, token_logprobs


class FakeOutput:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class FakeModel(torch.nn.Module):
    """logits 由一张固定的查表给出，方便手算期望值。"""

    def __init__(self, vocab: int = 7) -> None:
        super().__init__()
        self.table = torch.nn.Embedding(vocab, vocab)
        with torch.no_grad():
            self.table.weight.copy_(torch.arange(vocab * vocab, dtype=torch.float32).reshape(vocab, vocab) / 10)

    def forward(self, input_ids=None, **kwargs):
        return FakeOutput(self.table(input_ids))


def test_advantages_are_group_normalised():
    """一组 1、0、0、0：成功的那条优势为正，其余为负；均值 0、标准差 1。"""
    advantages = compute_advantages([1, 0, 0, 0])
    assert advantages is not None
    assert advantages[0] > 0
    assert all(value < 0 for value in advantages[1:])
    assert abs(sum(advantages) / 4) < 1e-9
    variance = sum(value ** 2 for value in advantages) / 4
    assert abs(variance - 1) < 1e-9


def test_no_advantage_when_the_group_has_no_variance():
    """全对或全错的组没有组内差异，跳过。"""
    assert compute_advantages([1, 1, 1, 1]) is None
    assert compute_advantages([0, 0, 0, 0]) is None
    assert compute_advantages([1]) is None


def test_token_logprobs_reads_the_generated_positions():
    """预测第 t 个 token 用第 t-1 个位置的 logits：从 prompt 最后一个位置开始取。"""
    model = FakeModel()
    prompt_ids, generated_ids = [1, 2], [3, 4]
    got = token_logprobs(model, prompt_ids, generated_ids, torch.device("cpu"))

    table = model.table.weight
    expected = torch.stack(
        [
            torch.log_softmax(table[2], dim=-1)[3],
            torch.log_softmax(table[3], dim=-1)[4],
        ]
    )
    assert torch.allclose(got, expected)


def test_loss_equals_minus_advantage_when_policy_unchanged():
    """更新前新旧概率一样，比值是 1，损失就是 -优势（按 token 平均）。"""
    model = FakeModel()
    turns = []
    for prompt_ids, generated_ids in (([1, 2], [3, 4]), ([2], [5, 6])):
        logprobs = token_logprobs(model, prompt_ids, generated_ids, torch.device("cpu"))
        turns.append({"prompt_ids": prompt_ids, "generated_ids": generated_ids, "logprobs": logprobs.tolist()})

    loss = grpo_loss(model, turns, advantage=0.5, device=torch.device("cpu"))
    assert abs(float(loss.detach()) + 0.5) < 1e-6


def test_ratio_stats_are_one_before_any_update():
    """自检用：策略没变时，更新前后的概率比应该正好是 1。"""
    model = FakeModel()
    prompt_ids, generated_ids = [1, 2], [3, 4]
    logprobs = token_logprobs(model, prompt_ids, generated_ids, torch.device("cpu"))
    turns = [{"prompt_ids": prompt_ids, "generated_ids": generated_ids, "logprobs": logprobs.tolist()}]
    stats = ratio_stats(model, turns, torch.device("cpu"))
    assert stats["tokens"] == 2
    assert abs(stats["mean"] - 1.0) < 1e-6
    assert abs(stats["min"] - 1.0) < 1e-6
    assert abs(stats["max"] - 1.0) < 1e-6
