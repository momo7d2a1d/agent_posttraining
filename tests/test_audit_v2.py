"""训练日志的缺批、空批及历史结果核验。"""

import json
from pathlib import Path

import pytest

from scripts.audit_v2 import audit, audit_supervision, train_summary


def test_public_v2_and_missing_batches(capsys):
    root = Path(__file__).resolve().parents[1] / "reports"
    audit(root)
    assert "g5lr4_s1" in capsys.readouterr().out
    assert train_summary(root / "v2_g5lr4_train_s0.jsonl", 20, 4, 6, True) == (5, 27, 108, [5])
    assert train_summary(root / "v2_g5lr4_train_s1.jsonl", 20, 4, 6, True) == (4, 19, 76, [5, 6])
    assert train_summary(root / "v2_g6lr4_train_s1.jsonl", 20, 4, 6, False) == (6, 113, 113, [])


def test_empty_batch_is_recorded_but_not_counted_as_an_update(tmp_path):
    path = tmp_path / "train.jsonl"
    rows = [
        dict(update=1, groups=2, used_trajectories=0, mixed_groups=0, did_step=False, optimizer_step=0),
        dict(update=2, groups=2, used_trajectories=4, mixed_groups=1, did_step=True, optimizer_step=1),
    ]
    path.write_text("\n".join(map(json.dumps, rows)))
    assert train_summary(path, 2, 4, 2, True) == (1, 1, 4, [])
    path.write_text("\n".join(map(json.dumps, rows + rows)))
    with pytest.raises(ValueError, match="编号"):
        train_summary(path, 2, 4, 2, True)


def test_positive_exposure_is_counted_with_history(tmp_path):
    ask = {"role": "assistant", "content": "订单号？"}
    action = {"role": "assistant", "tool_calls": [{"id": "a"}]}
    prompt = [ask, {"role": "user", "content": "ORD-1"}]
    pair = dict(task_id="t", turn=2, prompt=prompt, chosen=[action])
    positive = dict(task_id="t#turn2", messages=prompt + [action])
    (tmp_path / "dpo_hard_train.jsonl").write_text(json.dumps(pair))
    chosen = tmp_path / "sft_chosen_train.jsonl"
    chosen.write_text(json.dumps(positive))
    assert audit_supervision(tmp_path) == (1, 1, 2, 1, 0)
    positive["messages"] = [action]
    chosen.write_text(json.dumps(positive))
    with pytest.raises(ValueError, match="上下文"):
        audit_supervision(tmp_path)
