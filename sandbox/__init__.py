"""沙盒环境包。

对外只暴露这些名字，外部代码（测试、M2 的任务与评估器）从这里导入，
不直接 import 子模块，这样以后调整内部文件结构不影响外部代码。
"""

from .env import Sandbox, ToolResult
from .errors import ErrorCode, ToolError
from .faults import Fault
from .loop import ModelFn, ModelOutput, ToolCall, ToolCallRecord, Trajectory, UserSimulator, run_episode
from .state import Database, Item, Order, OrderStatus, Policy, Refund, Shipping
from .tools import ECOMMERCE_TOOLS, ToolSpec

__all__ = [
    "Database",
    "ECOMMERCE_TOOLS",
    "ErrorCode",
    "Fault",
    "Item",
    "ModelFn",
    "ModelOutput",
    "Order",
    "OrderStatus",
    "Policy",
    "Refund",
    "Sandbox",
    "Shipping",
    "ToolCall",
    "ToolCallRecord",
    "ToolError",
    "ToolResult",
    "ToolSpec",
    "Trajectory",
    "UserSimulator",
    "run_episode",
]
