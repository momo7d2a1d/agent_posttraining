"""酒店预订环境：模型和酒店数据库之间的唯一入口。

接口和电商场景的 ``Sandbox`` 完全一致（``tool_schemas``、``execute``、``reset``），
所以 ``sandbox/loop.py`` 的执行循环不用改一行就能跑酒店场景——
这正是当初把循环设计成「不知道模型是谁、也不知道场景是什么」的回报。
"""

import json
from collections import Counter

from pydantic import ValidationError

from sandbox import ErrorCode, Fault, ToolError, ToolResult

from .state import HotelDatabase, HotelPolicy
from .tools import HOTEL_TOOLS, HotelToolSpec


class HotelSandbox:
    """一个可重置的酒店预订环境。"""

    def __init__(
        self,
        db: HotelDatabase,
        policy: HotelPolicy | None = None,
        tools: tuple[HotelToolSpec, ...] = HOTEL_TOOLS,
        faults: list[Fault] | None = None,
    ) -> None:
        """
        Args:
            db: 初始数据库状态。每次 reset() 都会回到这份状态。
            policy: 政策常量，不传则用默认值。
            tools: 工具注册表，默认是酒店预订的 5 个工具。
            faults: 故障注入规则，默认不注入。
        """
        self._initial_db = db.model_copy(deep=True)
        self._initial_faults = [fault.model_copy(deep=True) for fault in (faults or [])]
        self.policy = policy or HotelPolicy()
        self.tools = {spec.name: spec for spec in tools}
        self.reset()

    def reset(self) -> None:
        """恢复到初始状态：数据库回到构造时的样子，调用计数清零。"""
        self.db = self._initial_db.model_copy(deep=True)
        self.faults = list(self._initial_faults)
        self._call_counts: Counter[str] = Counter()

    def tool_schemas(self) -> list[dict]:
        """返回给模型的工具说明列表。"""
        return [spec.schema() for spec in self.tools.values()]

    def execute(self, name: str, arguments: dict) -> ToolResult:
        """执行一次工具调用，永远返回 ToolResult，不抛异常。

        执行顺序和电商场景一致：查工具名 → 校验参数 → 调用计数 → 故障注入 → 执行。
        参数校验排在计数之前，否则一次手误就会消耗掉「第 N 次调用」的名额。
        """
        spec = self.tools.get(name)
        if spec is None:
            return self._error(ErrorCode.UNKNOWN_TOOL, f"未知工具 {name}")

        try:
            parsed = spec.args_model.model_validate(arguments)
        except ValidationError as exc:
            return self._error(ErrorCode.INVALID_ARGUMENT, f"参数校验失败：{exc.errors()[0]['msg']}")

        self._call_counts[name] += 1
        fault = next(
            (f for f in self.faults if f.tool == name and f.call_index == self._call_counts[name]),
            None,
        )
        if fault is not None:
            return self._error(fault.code, fault.message)

        try:
            data = spec.handler(self.db, self.policy, parsed)
        except ToolError as exc:
            return self._error(exc.code, exc.message)
        return ToolResult(ok=True, data=data)

    def snapshot(self) -> dict:
        """当前数据库的 JSON 快照，评估器用它比对终态。"""
        return self.db.model_dump(mode="json")

    @staticmethod
    def _error(code, message: str) -> ToolResult:
        """构造一个失败的 ToolResult。"""
        return ToolResult(ok=False, error={"code": code.value, "message": message})
