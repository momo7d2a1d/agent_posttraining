"""GRPO 的纯数学部分：组内优势、逐 token 对数概率、损失方向。

这一层不依赖模型和 peft，本机就能测；真正的采样和更新在云端跑。
"""

import torch

from train.grpo import compute_advantages, ratio_stats, token_count, token_logprobs, turn_loss, turn_nll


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


def _turn(model, prompt_ids, generated_ids):
    logprobs = token_logprobs(model, prompt_ids, generated_ids, torch.device("cpu"))
    return {"prompt_ids": prompt_ids, "generated_ids": generated_ids, "logprobs": logprobs.tolist()}


def test_turn_loss_is_minus_advantage_times_token_count():
    """更新前新旧概率一样，比值是 1，一轮的损失就是 -优势 × 这一轮的 token 数。"""
    model = FakeModel()
    turn = _turn(model, [1, 2], [3, 4])
    loss = turn_loss(model, turn, advantage=0.5, device=torch.device("cpu"))
    assert abs(float(loss.detach()) + 0.5 * 2) < 1e-6


def test_trajectory_mean_loss_is_minus_advantage():
    """按 token 归一化之后，整条轨迹的损失就是 -优势。"""
    model = FakeModel()
    turns = [_turn(model, [1, 2], [3, 4]), _turn(model, [2], [5, 6])]
    total = sum(turn_loss(model, turn, 0.5, torch.device("cpu")) for turn in turns) / token_count(turns)
    assert abs(float(total.detach()) + 0.5) < 1e-6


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


def test_turn_nll_is_minus_the_sum_of_reference_logprobs():
    """筛选 SFT 那一臂的损失：策略没变时，一轮的对数似然就是参考概率之和的相反数。"""
    model = FakeModel()
    turn = _turn(model, [1, 2], [3, 4])
    nll = turn_nll(model, turn, torch.device("cpu"))
    assert abs(float(nll.detach()) + sum(turn["logprobs"])) < 1e-6


def test_policy_temperature_matches_sampling_but_nll_is_unscaled():
    from train.grpo import reference_logprobs

    model = FakeModel()
    turn = {"prompt_ids": [1, 2], "generated_ids": [3], "temperature": 1.2}
    turn["logprobs"] = reference_logprobs(model, turn, "cpu")
    expected = torch.log_softmax(model.table.weight[2] / 1.2, dim=-1)[3]
    assert torch.allclose(torch.tensor(turn["logprobs"][0]), expected)
    assert ratio_stats(model, [turn], "cpu")["mean"] == 1
    assert torch.allclose(turn_loss(model, turn, 1.0, "cpu"), torch.tensor(-1.0))
    assert torch.allclose(turn_nll(model, turn, "cpu"), -torch.log_softmax(model.table.weight[2], dim=-1)[3])
