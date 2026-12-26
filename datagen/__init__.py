"""数据构建：把任务和标准答案变成训练数据。

M4 的产出都在这个包里：8 类负样本的构造算子在 ``negatives``，
三份数据集的构建在 ``build``。
"""

from .negatives import HARD_NEGATIVES, Turn, extract_turns, random_negative

__all__ = [
    "HARD_NEGATIVES",
    "Turn",
    "build_chosen_sft",
    "build_dpo",
    "build_mixed_sft",
    "build_sft",
    "extract_turns",
    "random_negative",
    "simulate_with_action",
]


def __getattr__(name):
    """延迟导入构建入口，避免 python -m datagen.build 重复加载同一模块。"""
    if name in {"build_chosen_sft", "build_dpo", "build_mixed_sft", "build_sft", "simulate_with_action"}:
        from . import build

        return getattr(build, name)
    raise AttributeError(name)
