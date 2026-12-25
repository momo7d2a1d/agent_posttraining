"""可行性试验的判定：二元奖励、同题成败差异、要不要投入训练算力。

扩展计划的第一段先用 60 道酒店训练题、每题采样 4 条轨迹，看同一道题的成败差异。
全对或全错的题在组内相对奖励下无法区分，只有「有成功也有失败」的题才提供训练信号，
所以先数这样的题有多少，再决定要不要花算力训练。
"""

from dataclasses import dataclass


def binary_reward(result) -> int:
    """完整轨迹同时满足执行通过、零策略违规时奖励为 1，其余为 0。

    参数是评估结果，或任何带 ``success`` 和 ``policy_violations`` 的对象。
    """
    return int(result.success and not result.policy_violations)


@dataclass
class GroupStats:
    """按题汇总的成败差异。"""

    tasks: int  # 题数
    samples: int  # 每题采样几条
    mixed_groups: int  # 有成功也有失败的题数：只有这些题能提供组内相对奖励
    mixed_check_groups: int  # 其中需要先查资格的题数
    check_tasks: int  # 需要先查资格的题总数
    check_all_correct: int  # 需要先查资格、而且每次都成功的题数
    check_all_wrong: int  # 需要先查资格、而且每次都失败的题数
    reward_mean: float  # 全部轨迹的平均奖励


def group_stats(rewards: list[list[int]], needs_check: list[bool]) -> GroupStats:
    """把每题的奖励列表汇总成 ``GroupStats``。

    Args:
        rewards: 每题一条记录，元素是这道题各次尝试的奖励（0 或 1）。
        needs_check: 与 ``rewards`` 等长，这道题是否需要先查资格（必需调用里有 check_cancel）。
    """
    mixed = mixed_check = check_all_correct = check_all_wrong = 0
    total = 0
    for attempts, needs in zip(rewards, needs_check):
        successes = sum(attempts)
        total += successes
        is_mixed = 0 < successes < len(attempts)
        mixed += is_mixed
        if needs:
            mixed_check += is_mixed
            check_all_correct += successes == len(attempts)
            check_all_wrong += successes == 0
    flat = [reward for attempts in rewards for reward in attempts]
    return GroupStats(
        tasks=len(rewards),
        samples=len(rewards[0]) if rewards else 0,
        mixed_groups=mixed,
        mixed_check_groups=mixed_check,
        check_tasks=sum(needs_check),
        check_all_correct=check_all_correct,
        check_all_wrong=check_all_wrong,
        reward_mean=sum(flat) / len(flat) if flat else 0.0,
    )


def task_index(task_id: str) -> int:
    """任务编号末尾的序号：``hotel_simple_call_d1_train_0002`` -> 2。

    复测要换一批同规模的训练题：训练示范用的是每种组合的第 0 道，复测就取后面的。
    """
    return int(task_id.rsplit("_", 1)[-1])


def filter_tasks(tasks, *, wanted_ids: set[str] | None = None, only_check: bool = False, index_range: tuple[int, int] | None = None) -> list:
    """按条件筛题：题号集合、是否需要先查资格、序号区间。

    Args:
        tasks: 任务对象列表，每个要有 ``task_id`` 和 ``required_calls``。
        wanted_ids: 只留这些题号；None 表示不按题号筛。
        only_check: 只留必需调用里带 ``check_`` 开头工具的题（需要先查资格）。
        index_range: 只留序号在 ``[low, high]`` 里的题；None 表示不按序号筛。
    """
    picked = list(tasks)
    if wanted_ids is not None:
        picked = [task for task in picked if task.task_id in wanted_ids]
    if only_check:
        picked = [task for task in picked if any(spec.tool.startswith("check_") for spec in task.required_calls)]
    if index_range is not None:
        low, high = index_range
        picked = [task for task in picked if low <= task_index(task.task_id) <= high]
    return picked


def select_task_ids(by_task: dict[str, list[int]], select: str = "all") -> set[str]:
    """从一次试验的 ``by_task`` 里挑题，供复测用。

    Args:
        by_task: 任务编号 -> 这道题各次尝试的奖励列表。
        select: ``"all"`` 全部、``"all_correct"`` 每次都成功、``"all_wrong"`` 每次都失败、
            ``"mixed"`` 有成功也有失败。
    """
    picked = set()
    for task_id, attempts in by_task.items():
        successes = sum(attempts)
        if select == "all":
            keep = True
        elif select == "all_correct":
            keep = successes == len(attempts)
        elif select == "all_wrong":
            keep = successes == 0
        else:
            keep = 0 < successes < len(attempts)
        if keep:
            picked.add(task_id)
    return picked


def decide(stats: GroupStats, min_mixed: int = 12, min_check: int = 5) -> str:
    """按首轮观察给出决策。

    Returns:
        ``"go"``：有差异的题够多，启动无示范 GRPO 小试，同时保留成功轨迹做 SFT 对照。
        ``"warmup"``：差异不足，而且需要先查资格的题多数全错——先查解析、截断和规则判定，
        再用 15 道示范热身，换一批同规模的训练题复测一次。
        ``"stop"``：差异不足，而且需要先查资格的题多数全对——已经饱和或探索不足，暂停扩训。

    门槛只决定要不要投入算力。计划里「差异不足」之后的两支没有给数字，
    这里按「全错的题不少于全对的题就算探索不足」来分。
    """
    if stats.mixed_groups >= min_mixed and stats.mixed_check_groups >= min_check:
        return "go"
    if stats.check_all_wrong >= stats.check_all_correct:
        return "warmup"
    return "stop"
