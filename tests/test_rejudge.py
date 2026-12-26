"""旧版任务重建、逐题重放和输出隔离。"""

import json
import sys

import pytest

from eval.metrics import evaluate
from scripts.rejudge import infer_per_combo, load_tasks, main, rejudge_run
from tasks import build_oracle_trajectory, generate_tasks


def test_order_chronology_and_legacy_dates():
    current = generate_tasks("test2", per_combo=20)
    legacy = generate_tasks("test2", per_combo=20, legacy_dates=True)
    assert len(current) == len(legacy) == 340
    changed = 0
    for task, old in zip(current, legacy):
        assert (task.task_id, task.user_message) == (old.task_id, old.user_message)
        for key, order in task.db.orders.items():
            previous = old.db.orders[key]
            assert order.delivered_at == previous.delivered_at
            assert order.created_at <= (order.delivered_at or task.db.current_date)
            changed += order.created_at != previous.created_at
    assert changed > 0
    for i in range(300, 340, 2):
        a, b = current[i : i + 2]
        assert a.user_message == b.user_message
        assert {k: o.created_at for k, o in a.db.orders.items()} == {k: o.created_at for k, o in b.db.orders.items()}


def test_replay_versions_and_counts(tmp_path):
    assert infer_per_combo("test2", 340) == 20
    assert infer_per_combo("test", 340) == 20
    assert infer_per_combo("eval", 150) == 10
    assert infer_per_combo("eval", 13) is None
    assert len(load_tasks("hotel", "test2", 1, 0, 2)) == 17
    for version in (1, 2):
        tasks = generate_tasks("test2", per_combo=1, legacy_dates=version == 1)
        meta = {"split": "test2", "n_tasks": len(tasks), "task_success_rate": 1}
        if version == 2:
            meta["task_version"] = 2
        (tmp_path / "metrics.json").write_text(json.dumps(meta))
        records = []
        for task in tasks:
            trajectory, db = build_oracle_trajectory(task)
            result = evaluate(task, trajectory, db)
            records.append({"task_id": task.task_id, "messages": trajectory.messages, "result": result.model_dump(mode="json")})
        path = tmp_path / "trajectories.jsonl"

        def write(items):
            path.write_text("".join(json.dumps(item) + "\n" for item in items))

        write(records)
        results, flipped, problems, _, reason = rejudge_run(tmp_path)
        assert len(results) == 17 and not (flipped or problems or reason)
        write(records[:-1])
        assert "数量" in rejudge_run(tmp_path)[-1]
        write(records[:-1] + records[:1])
        assert "重复" in rejudge_run(tmp_path)[-1]
        records[0]["messages"][1]["content"] = "错误的用户请求"
        write(records)
        assert "对不上" in rejudge_run(tmp_path)[-1]


def test_rejudge_output_isolation(tmp_path, monkeypatch):
    for argv in [["--out", str(tmp_path)], ["--verify"]]:
        monkeypatch.setattr(sys, "argv", ["rejudge", "--reports", str(tmp_path), *argv])
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code != 0
    (tmp_path / "metrics.json").write_text('{"tasks": 60, "samples": 4}')
    assert "多次采样" in rejudge_run(tmp_path)[-1]
