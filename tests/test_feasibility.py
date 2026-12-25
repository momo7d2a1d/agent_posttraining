"""可行性试验判定的测试：二元奖励、同题成败差异、门槛决策。

这组逻辑决定要不要花算力训练，所以单独测，不依赖模型。
"""

from types import SimpleNamespace

from eval.feasibility import binary_reward, decide, group_stats


def result(success: bool, violations: list[str] | None = None) -> SimpleNamespace:
    return SimpleNamespace(success=success, policy_violations=violations or [])


def test_reward_needs_execution_and_no_violation():
    """执行通过且零违规才给 1；终态对了但有违规仍然是 0。"""
    assert binary_reward(result(True)) == 1
    assert binary_reward(result(True, ["cancel_without_check"])) == 0
    assert binary_reward(result(False)) == 0


def test_group_stats_counts_mixed_groups():
    """全对和全错的题都算不出组内差异，只有有成功也有失败的题才算。"""
    rewards = [[1, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0], [1, 1, 0, 0]]
    needs_check = [True, True, False, False]
    stats = group_stats(rewards, needs_check)
    assert stats.tasks == 4
    assert stats.samples == 4
    assert stats.mixed_groups == 2
    assert stats.mixed_check_groups == 1
    assert stats.check_tasks == 2
    assert stats.check_all_correct == 1
    assert stats.check_all_wrong == 0
    assert stats.reward_mean == 7 / 16


def test_go_when_enough_mixed_groups():
    """有差异的题够多、其中涉及资格检查的也够多：启动训练小试。"""
    rewards = [[1, 1, 0, 0]] * 6 + [[1, 0, 0, 0]] * 6 + [[1, 1, 1, 1]] * 8
    needs_check = [True] * 5 + [False] * 7 + [False] * 8
    stats = group_stats(rewards, needs_check)
    assert stats.mixed_groups == 12
    assert stats.mixed_check_groups == 5
    assert decide(stats) == "go"


def test_warmup_when_check_tasks_are_mostly_all_wrong():
    """差异不足，而且需要先查资格的题多数全错：先热身再复测。"""
    rewards = [[1, 1, 0, 0]] * 3 + [[0, 0, 0, 0]] * 10 + [[1, 1, 1, 1]] * 2
    needs_check = [False] * 3 + [True] * 10 + [True] * 2
    stats = group_stats(rewards, needs_check)
    assert stats.mixed_groups == 3
    assert decide(stats) == "warmup"


def test_stop_when_check_tasks_are_mostly_all_correct():
    """差异不足，而且需要先查资格的题多数全对：已经饱和，暂停扩训。"""
    rewards = [[1, 1, 0, 0]] * 3 + [[1, 1, 1, 1]] * 10 + [[0, 0, 0, 0]] * 2
    needs_check = [False] * 3 + [True] * 10 + [True] * 2
    stats = group_stats(rewards, needs_check)
    assert stats.mixed_groups == 3
    assert decide(stats) == "stop"


def test_thresholds_are_the_documented_defaults():
    """门槛默认是 12 组有差异、其中 5 组涉及资格检查。"""
    rewards = [[1, 1, 0, 0]] * 11 + [[1, 0, 0, 0]] * 5
    needs_check = [False] * 11 + [True] * 5
    stats = group_stats(rewards, needs_check)
    assert stats.mixed_groups == 16
    assert stats.mixed_check_groups == 5
    # 有差异的题够多，但涉及资格检查的只有 4 组：不到门槛。
    stats.mixed_check_groups = 4
    assert decide(stats) != "go"


def test_select_task_ids_picks_by_outcome():
    """复测时按上次的结果挑题：全对 / 全错 / 有差异。"""
    from eval.feasibility import select_task_ids

    by_task = {"a": [1, 1, 1, 1], "b": [0, 0, 0, 0], "c": [1, 0, 0, 0]}
    assert select_task_ids(by_task, "all") == {"a", "b", "c"}
    assert select_task_ids(by_task, "all_correct") == {"a"}
    assert select_task_ids(by_task, "all_wrong") == {"b"}
    assert select_task_ids(by_task, "mixed") == {"c"}


def test_task_index_reads_the_trailing_number():
    """复测按序号挑题：任务编号末尾的四位数就是这道题在组合里的序号。"""
    from eval.feasibility import task_index

    assert task_index("hotel_simple_call_d1_train_0002") == 2
    assert task_index("missing_info_d3_eval_unseen_0011") == 11


def test_filter_tasks_applies_all_conditions():
    """筛题：题号集合、是否需要先查资格、序号区间，三个条件可以叠加。"""
    from types import SimpleNamespace

    from eval.feasibility import filter_tasks

    def task(task_id, tools):
        return SimpleNamespace(task_id=task_id, required_calls=[SimpleNamespace(tool=tool) for tool in tools])

    tasks = [
        task("hotel_a_d1_train_0000", ["check_cancel", "cancel_booking"]),
        task("hotel_a_d1_train_0001", ["check_cancel"]),
        task("hotel_a_d1_train_0002", ["get_booking"]),
        task("hotel_b_d1_train_0003", ["check_cancel"]),
    ]
    ids = lambda picked: [item.task_id for item in picked]  # noqa: E731
    assert ids(filter_tasks(tasks)) == [item.task_id for item in tasks]
    assert ids(filter_tasks(tasks, wanted_ids={"hotel_a_d1_train_0001", "hotel_b_d1_train_0003"})) == [
        "hotel_a_d1_train_0001",
        "hotel_b_d1_train_0003",
    ]
    assert ids(filter_tasks(tasks, only_check=True)) == [
        "hotel_a_d1_train_0000",
        "hotel_a_d1_train_0001",
        "hotel_b_d1_train_0003",
    ]
    assert ids(filter_tasks(tasks, index_range=(1, 2))) == ["hotel_a_d1_train_0001", "hotel_a_d1_train_0002"]
    assert ids(filter_tasks(tasks, only_check=True, index_range=(1, 3))) == [
        "hotel_a_d1_train_0001",
        "hotel_b_d1_train_0003",
    ]
