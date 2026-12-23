"""任务定义：一道题长什么样、怎样才算做对。

M1 的沙盒只提供「环境」，这里定义「题目」。一个 TaskSpec 包含三部分：

1. **题面**：用户说的话、初始数据库、要注入的故障、用户藏着没说但被问到会说的信息；
2. **标准答案的结构化描述**：必须发生哪些调用、允许哪些调用、绝不能发生哪些调用、
   哪些失败是预期内的；
3. **期望终态**：任务结束时数据库应该是什么样。

设计原则：凡是写进 TaskSpec 的字段，都必须能被一段确定性的代码检查。
评估器（M2-2）只读这些字段判定对错，不做任何推测。
"""

from enum import Enum

from pydantic import BaseModel, Field

from sandbox import Database, Fault, OrderStatus, Policy

# apply_refund 的 reason 是自由文本，没有唯一正确答案，所以评估不检查它。
# 生成标准轨迹时用这个占位值填充。
DEFAULT_REFUND_REASON = "用户申请退款"


class TaskType(str, Enum):
    """五类任务，每类考察一种不同的行为。"""

    SIMPLE_CALL = "simple_call"  # 简单调用：会不会调工具、参数填得对不对
    CONDITIONAL_BRANCH = "conditional_branch"  # 条件分支：会不会先查状态再决策
    MISSING_INFO = "missing_info"  # 信息缺失：会不会先问，而不是瞎猜
    NO_CALL_NEEDED = "no_call_needed"  # 无须调用：能不能忍住不调工具
    ERROR_RECOVERY = "error_recovery"  # 异常恢复：工具失败后能不能把任务做完


class CallSpec(BaseModel):
    """一次工具调用的规格，用于 required / optional / forbidden / expected_failed 四类标注。

    只标注可判定的部分：工具名、订单号、金额。退款原因这类自由文本不标注，
    因为「原因写得对不对」没有确定性答案，强行判定只会引入噪声。

    order_id 和 amount 为 None 表示「不限制这一项」。
    """

    tool: str  # 工具名
    order_id: str | None = None  # 目标订单；None 表示不限制订单号
    amount: float | None = None  # 退款金额；None 表示不限制金额

    @property
    def target(self) -> str | None:
        """这次调用指向的实体编号，只用来生成给人看的描述。

        酒店场景的调用规格会覆盖这个属性（它指向的是预订号而不是订单号）。
        """
        return self.order_id

    def to_arguments(self) -> dict:
        """把规格还原成工具参数，生成标准轨迹时使用。

        自由文本参数（退款原因）填占位值，因为评估不检查它。
        """
        arguments: dict = {}
        if self.order_id is not None:
            arguments["order_id"] = self.order_id
        if self.amount is not None:
            arguments["amount"] = self.amount
            arguments["reason"] = DEFAULT_REFUND_REASON
        return arguments

    def matches(self, tool: str, arguments: dict) -> bool:
        """判断一次真实调用是否符合这个规格。评估器用它判断「调用算不算数」。

        Args:
            tool: 实际调用的工具名。
            arguments: 实际调用的参数。

        Returns:
            工具名相同，且规格里写明的订单号、金额都对得上。
        """
        if tool != self.tool:
            return False
        if self.order_id is not None and arguments.get("order_id") != self.order_id:
            return False
        if self.amount is not None and arguments.get("amount") != self.amount:
            return False
        return True


class HiddenInfo(BaseModel):
    """用户知道、但一开始没说的信息。

    模型问到时才给。keywords 是触发词：模型的问题里出现其中任意一个词，
    就认为它在问这个槽位，用户模拟器会给出 answer。
    """

    slot: str  # 槽位名，例如 order_id、intent
    value: str  # 用户知道的内容
    keywords: list[str]  # 模型问到哪些词时该揭示这个槽位
    answer: str  # 揭示时用户说的话


class TaskSpecBase(BaseModel):
    """任务定义的场景无关部分：题面、调用标注、隐藏信息。

    电商售后和酒店预订两个场景共用这一套字段——「该调哪些工具、参数是什么、
    该不该先问」这些行为要求与具体业务无关。场景特定的部分（数据库、政策、期望终态）
    由各自的子类补充。

    **难度**按可量化的东西定义，而不是凭感觉：
    难度 1 = 1~2 步、无分支；难度 2 = 2~3 步、1 个分支；难度 3 = 3~5 步、1~2 个分支。

    **required_calls 的列表顺序就是标准答案的调用顺序。**
    评估时不看顺序（允许模型走等价路径），但生成标准轨迹时按这个顺序执行。
    """

    task_id: str  # 任务编号，形如 simple_call_d1_train_0000
    task_type: TaskType  # 任务类型
    difficulty: int = Field(ge=1, le=3)  # 难度：1 简单、2 中等、3 困难
    user_message: str  # 用户的初始诉求
    faults: list[Fault] = Field(default_factory=list)  # 要注入的故障
    hidden_info: list[HiddenInfo] = Field(default_factory=list)  # 用户藏着的信息
    # 是否要求「先问再动手」：为 True 时，模型在问全隐藏信息之前不允许动手
    # （写操作，或用到用户还没给过的信息的调用，见 eval/calls.py）
    require_ask_before_tools: bool = False

    required_calls: list[CallSpec]  # 必须发生的调用（列表顺序即标准答案顺序）
    optional_calls: list[CallSpec] = Field(default_factory=list)  # 允许但不要求的调用
    # 标注为必需、但存在等价路径的调用：评估成功和工具 / 参数准确率时不要求它。
    # 标准答案轨迹仍按 required_calls 生成，所以训练数据不受影响。
    waived_calls: list[CallSpec] = Field(default_factory=list)
    forbidden_calls: list[CallSpec] = Field(default_factory=list)  # 绝不能发生的调用
    # 预期会失败的调用。只在异常恢复类任务里非空，用来把「必要的重试」和「无关调用」区分开。
    expected_failed_calls: list[CallSpec] = Field(default_factory=list)

    max_turns: int = 8  # 模型最多能调用几轮


class TaskSpec(TaskSpecBase):
    """一道完整的电商售后题目。

    设计原则：凡是写进 TaskSpec 的字段，都必须能被一段确定性的代码检查。
    评估器只读这些字段判定对错，不做任何推测。
    """

    db: Database  # 初始数据库状态
    policy: Policy = Field(default_factory=Policy)  # 政策；系统提示词由它生成

    # 期望终态：只有期望被改动的订单才写在这里，
    # 没写的订单必须保持初始状态不变。
    expected_orders: dict[str, OrderStatus] = Field(default_factory=dict)
    # 期望产生的退款记录：订单编号 -> 退款金额。
    # 没写的订单不应该出现退款记录。
    expected_refunds: dict[str, float] = Field(default_factory=dict)
