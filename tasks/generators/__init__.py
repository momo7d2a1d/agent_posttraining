"""任务生成器：按「任务类型 × 难度」批量造题。

每种组合对应一个生成函数，登记在 GENERATORS 里。
新增题目类型只要写函数、加登记，这个文件的其他部分不用改。

生成是确定性的：题目内容只取决于 (seed, split, 类型, 难度, 序号)，
所以多造几道题不会改变已经生成好的题目——这对数据集扩充很重要。
"""

import random
from typing import Callable

from ..spec import TaskSpec, TaskType
from . import conditional, error_recovery, missing_info, no_call, simple_call
from .common import SPLITS, GenContext
from .paired import generate_paired_tasks

# 生成函数的统一签名：(生成上下文, 该组合内的序号) -> 任务
Generator = Callable[[GenContext, int], TaskSpec]

# 15 种组合（5 类任务 × 3 档难度）到生成函数的映射。
GENERATORS: dict[tuple[TaskType, int], Generator] = {
    (TaskType.SIMPLE_CALL, 1): simple_call.gen_d1,
    (TaskType.SIMPLE_CALL, 2): simple_call.gen_d2,
    (TaskType.SIMPLE_CALL, 3): simple_call.gen_d3,
    (TaskType.CONDITIONAL_BRANCH, 1): conditional.gen_d1,
    (TaskType.CONDITIONAL_BRANCH, 2): conditional.gen_d2,
    (TaskType.CONDITIONAL_BRANCH, 3): conditional.gen_d3,
    (TaskType.MISSING_INFO, 1): missing_info.gen_d1,
    (TaskType.MISSING_INFO, 2): missing_info.gen_d2,
    (TaskType.MISSING_INFO, 3): missing_info.gen_d3,
    (TaskType.NO_CALL_NEEDED, 1): no_call.gen_d1,
    (TaskType.NO_CALL_NEEDED, 2): no_call.gen_d2,
    (TaskType.NO_CALL_NEEDED, 3): no_call.gen_d3,
    (TaskType.ERROR_RECOVERY, 1): error_recovery.gen_d1,
    (TaskType.ERROR_RECOVERY, 2): error_recovery.gen_d2,
    (TaskType.ERROR_RECOVERY, 3): error_recovery.gen_d3,
}


def generate_tasks(split: str, per_combo: int = 2, seed: int = 0, *, legacy_dates: bool = False) -> list[TaskSpec]:
    """为每一种（任务类型 × 难度）组合生成 per_combo 道题。

    test 划分额外附带 per_combo 对配对题（见 ``paired.py``）：同一个订单、同一句说法，
    只差一个政策属性，正确的做法相反。

    Args:
        split: 数据划分，train / eval / heldout。不同划分的实体互不重叠。
        per_combo: 每种组合生成几道题。默认 2，15 种组合共 30 道，适合先做小样本验证。
        seed: 随机种子。
        legacy_dates: 旧存档可能先签收后创建。仅为还原原始工具输出时启用。

    Returns:
        任务列表，按类型、难度、序号排序。

    Raises:
        ValueError: split 不是已知的划分。
    """
    if split not in SPLITS:
        raise ValueError(f"未知的划分 {split}，可选：{', '.join(SPLITS)}")

    tasks: list[TaskSpec] = []
    # eval_unseen 要和 eval 用同一批实体（只换话术），所以实体随机源用 eval 的种子。
    base_split = "eval" if split == "eval_unseen" else split
    for task_type in TaskType:
        for difficulty in (1, 2, 3):
            generator = GENERATORS[(task_type, difficulty)]
            for index in range(per_combo):
                # 每道题的随机数发生器单独播种，这样题目之间互不影响，
                # 以后把 per_combo 从 2 改成 10，前 2 道题的内容不会变。
                rng = random.Random(f"{seed}|{base_split}|{task_type.value}|{difficulty}|{index}")
                phrase_rng = random.Random(f"{seed}|{split}|{task_type.value}|{difficulty}|{index}|phrase")
                ctx = GenContext(rng=rng, split=split, phrase_rng=phrase_rng, legacy_dates=legacy_dates)
                tasks.append(generator(ctx, index))
    if split in ("test", "test2"):
        tasks.extend(generate_paired_tasks(per_combo=per_combo, seed=seed, split=split, legacy_dates=legacy_dates))
    return tasks
