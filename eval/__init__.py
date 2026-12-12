"""评测：评估器、指标和运行器。

M2-2 的产出都在这个包里。M3 之后的每个实验都通过 run_tasks 跑、用 summarize 出指标。
M7-3 加了酒店场景的评估器 ``evaluate_hotel``：调用指标两个场景共用，
只有终态检查和策略违规各写一份。

酒店场景的策略违规代码**没有**从这里导出：``refund_without_check`` 和
``wrong_refund_amount`` 两个代码电商和酒店都有，从这里导出就会分不清是哪个场景的。
需要时直接从 ``eval.hotel_metrics`` 导入。
"""

from .hotel_metrics import evaluate_hotel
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
    "evaluate_hotel",
    "run_task",
    "run_tasks",
    "summarize",
]
