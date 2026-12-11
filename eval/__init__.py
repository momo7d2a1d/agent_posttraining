"""评测：评估器、指标和运行器。

M2-2 的产出都在这个包里。M3 之后的每个实验都通过 run_tasks 跑、用 summarize 出指标。
"""

from .metrics import (
    ASKED_TOO_LATE,
    FINAL_STATE_MISMATCH,
    FORBIDDEN_CALL,
    MISSING_REQUIRED_CALL,
    NOT_FINISHED,
    REFUND_INELIGIBLE_ORDER,
    REFUND_UNSHIPPED_ORDER,
    REFUND_WITHOUT_CHECK,
    WRONG_REFUND_AMOUNT,
    TaskResult,
    aggregate,
    evaluate,
)
from .runner import run_task, run_tasks, summarize

__all__ = [
    "ASKED_TOO_LATE",
    "FINAL_STATE_MISMATCH",
    "FORBIDDEN_CALL",
    "MISSING_REQUIRED_CALL",
    "NOT_FINISHED",
    "REFUND_INELIGIBLE_ORDER",
    "REFUND_UNSHIPPED_ORDER",
    "REFUND_WITHOUT_CHECK",
    "WRONG_REFUND_AMOUNT",
    "TaskResult",
    "aggregate",
    "evaluate",
    "run_task",
    "run_tasks",
    "summarize",
]
