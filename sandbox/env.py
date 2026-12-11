"""沙盒环境：模型和数据库之间的唯一入口。

Sandbox 负责四件事：

1. 对外暴露工具说明（tool_schemas），供模型决定调用什么；
2. 执行工具调用（execute），并保证永远返回一个 ToolResult；
3. 维护状态（db）和调用计数，支持 reset() 回到初始状态；
4. 按任务设定注入故障（Fault），用来测模型的异常恢复能力。

**execute 永远不抛异常，这是刻意的**：模型会犯各种错（调不存在的工具、漏参数、
类型不对）。如果环境因为模型犯错就崩掉，整条轨迹就丢了，评测也没法继续。
所以所有失败都被包装成 ``ToolResult(ok=False)``，和成功一样回填给模型。
"""

import json
from collections import Counter

from pydantic import BaseModel, ValidationError

from .errors import ErrorCode, ToolError
from .faults import Fault
from .state import Database, Policy
from .tools import ECOMMERCE_TOOLS, ToolSpec


class ToolResult(BaseModel):
    """一次工具调用的结果。

    成功时 ok=True、data 有值；失败时 ok=False、error 有值。
    两种情况互斥，不存在「既成功又失败」的状态。
    """

    ok: bool  # 本次调用是否成功
    data: dict | None = None  # 成功时返回给模型的数据
    error: dict | None = None  # 失败时的错误信息，形如 {"code": ..., "message": ...}

    def to_message_content(self) -> str:
        """转成 tool 消息里的 content 字符串。

        成功时只放 data，失败时包一层 {"error": {...}}——模型靠有没有 error 这个键
        就能判断调用是否成功，不需要额外的说明文字。
        """
        payload = self.data if self.ok else {"error": self.error}
        return json.dumps(payload, ensure_ascii=False)


class Sandbox:
    """一个可重置的电商售后环境。

    构造时把初始数据库和故障列表深拷贝一份存起来，reset() 时再拷贝回来。
    这样同一个 Sandbox 实例可以被反复用于多个任务，状态不会串。
    """

    def __init__(
        self,
        db: Database,
        policy: Policy | None = None,
        tools: tuple[ToolSpec, ...] = ECOMMERCE_TOOLS,
        faults: list[Fault] | None = None,
    ) -> None:
        """
        Args:
            db: 初始数据库状态。每次 reset() 都会回到这份状态。
            policy: 政策常量，不传则用默认值（7 天退货期、生鲜和定制不可退）。
            tools: 工具注册表，默认是电商售后的 5 个工具。
            faults: 故障注入规则，默认不注入任何故障。
        """
        self._initial_db = db.model_copy(deep=True)
        self._initial_faults = [fault.model_copy(deep=True) for fault in (faults or [])]
        self.policy = policy or Policy()
        self.tools = {spec.name: spec for spec in tools}
        self.reset()

    def reset(self) -> None:
        """恢复到初始状态：数据库回到构造时的样子，调用计数清零。

        调用计数必须清零，否则同一个 Sandbox 跑第二个任务时，
        故障注入的「第 N 次调用」会从上一个任务的次数接着数。
        """
        self.db = self._initial_db.model_copy(deep=True)
        self.faults = list(self._initial_faults)
        self._call_counts: Counter[str] = Counter()

    def tool_schemas(self) -> list[dict]:
        """返回给模型的工具说明列表。每一轮都会传给模型。"""
        return [spec.schema() for spec in self.tools.values()]

    def execute(self, name: str, arguments: dict) -> ToolResult:
        """执行一次工具调用，永远返回 ToolResult，不抛异常。

        执行顺序是有讲究的：

        1. 工具名不存在 → UNKNOWN_TOOL；
        2. 参数校验 → INVALID_ARGUMENT。这一步必须在调用计数**之前**，
           参数写错不应该消耗「第 N 次调用」的名额，否则故障注入会被误触发；
        3. 调用计数 +1，然后检查有没有匹配的故障；
        4. 真正执行 handler，捕获 ToolError 转成失败的 ToolResult。

        Args:
            name: 工具名。
            arguments: 参数字典。模型输出的 JSON 字符串由调用方（loop 或模型适配器）
                先解析成字典再传进来，这里不负责解析。
        """
        spec = self.tools.get(name)
        if spec is None:
            return self._error(ErrorCode.UNKNOWN_TOOL, f"未知工具 {name}")

        try:
            parsed = spec.args_model.model_validate(arguments)
        except ValidationError as exc:
            # 只取第一条错误信息就够了，模型需要的是「哪里不对」，不是完整的校验报告。
            return self._error(ErrorCode.INVALID_ARGUMENT, f"参数校验失败：{exc.errors()[0]['msg']}")

        self._call_counts[name] += 1
        # 故障按「该工具的第几次调用」匹配。同一个序号只会匹配一次，
        # 所以模型重试时下一次调用就会成功。
        fault = next(
            (f for f in self.faults if f.tool == name and f.call_index == self._call_counts[name]),
            None,
        )
        if fault is not None:
            # 故障返回的错误不会改变数据库状态，模型重试时看到的是真实状态。
            return self._error(fault.code, fault.message)

        try:
            data = spec.handler(self.db, self.policy, parsed)
        except ToolError as exc:
            return self._error(exc.code, exc.message)
        return ToolResult(ok=True, data=data)

    def snapshot(self) -> dict:
        """当前数据库的 JSON 快照。

        M2 的评估器用它比对「任务结束时数据库是否处于期望状态」。
        """
        return self.db.model_dump(mode="json")

    @staticmethod
    def _error(code: ErrorCode, message: str) -> ToolResult:
        """构造一个失败的 ToolResult。集中一处，保证所有错误的结构一致。"""
        return ToolResult(ok=False, error={"code": code.value, "message": message})
