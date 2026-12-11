"""故障注入：人为制造工具调用失败，用来测模型的异常恢复能力。

如果环境永远不报错，模型就不需要「恢复」这项能力，异常恢复这个指标也无从谈起。
所以每个任务可以附带若干 Fault，指定「某个工具的第 N 次调用」返回指定错误。

确定性是刻意的：故障由任务定义写死，不随机。这样同一个任务每次跑，
模型面对的困难完全一样，实验结果可复现。
"""

from pydantic import BaseModel, Field

from .errors import ErrorCode


class Fault(BaseModel):
    """一条故障注入规则。

    Attributes:
        tool: 触发故障的工具名。
        call_index: 该工具的第几次调用时触发，从 1 开始计数。
        code: 返回给模型的错误码。
        message: 返回给模型的中文错误说明。

    故障只在这个序号上触发一次，所以模型重试时下一次调用就会成功——
    这正是「异常恢复」要测的东西。
    """

    tool: str = Field(description="触发故障的工具名")  # 例如 "get_shipping"
    call_index: int = Field(description="该工具的第几次调用时触发，从 1 开始")  # 1 表示第一次调用就失败
    code: ErrorCode  # 注入的错误码，通常用 TEMPORARY_FAILURE
    message: str  # 注入的中文错误说明，模型会读到它
