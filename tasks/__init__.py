"""任务集：题目定义、生成器、用户模拟器和系统提示词。

M2 的产出都在这个包里，训练和评测都从这里取任务。
"""

from .generators import generate_tasks
from .oracle import build_oracle_trajectory
from .policy import build_system_prompt
from .spec import CallSpec, HiddenInfo, TaskSpec, TaskSpecBase, TaskType
from .user_sim import is_asking, make_user_simulator

__all__ = [
    "CallSpec",
    "HiddenInfo",
    "TaskSpec",
    "TaskSpecBase",
    "TaskType",
    "build_oracle_trajectory",
    "build_system_prompt",
    "generate_tasks",
    "is_asking",
    "make_user_simulator",
]
