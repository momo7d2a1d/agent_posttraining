"""多轮执行循环：把「模型」和「环境」接在一起，跑完一个完整任务。

职责边界很重要：这个文件只管三件事——模型说要调什么就调什么、把结果回填成消息、
判断什么时候该停。它**不知道模型是谁**，模型只是一个
``(消息列表, 工具列表) -> ModelOutput`` 的函数。

这样拆的好处是：M1 用脚本化的假模型就能测通整条链路；M3 换成真实的 Qwen 时，
只需要写一个适配函数把模型输出解析成 ModelOutput，这个文件一行都不用改。

消息格式采用 OpenAI 风格（system / user / assistant / tool 四种角色，
工具调用放在 assistant 消息的 tool_calls 里），因为 Qwen3 的 chat template
认识的就是这个格式，SFT 数据可以直接复用这些消息。
"""

import json
from dataclasses import dataclass, field
from typing import Callable

from .env import Sandbox, ToolResult


@dataclass
class ToolCall:
    """模型提出的一次工具调用。

    Attributes:
        id: 本次调用的编号，用来把 tool 消息和发起它的那次调用对应起来。
        name: 工具名。
        arguments: 已经解析成字典的参数。
    """

    id: str
    name: str
    arguments: dict


@dataclass
class ModelOutput:
    """模型一轮的输出。

    content 和 tool_calls 可以同时有值（模型一边说话一边调工具），
    也可以只有其中一个。两者都为空时，这一轮什么也没做，循环会直接结束。
    """

    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)


# 模型适配器要满足的函数签名：输入消息和工具说明，输出 ModelOutput。
ModelFn = Callable[[list[dict], list[dict]], ModelOutput]
# 用户模拟器要满足的函数签名：输入当前全部消息，返回用户的一句回复；
# 返回 None 表示对话到此结束。M1 只留这个钩子，真实规则在 M2 和任务定义一起做。
UserSimulator = Callable[[list[dict]], str | None]


@dataclass
class ToolCallRecord:
    """一次工具调用的执行记录，供评估器统计指标用。

    Attributes:
        turn: 这是模型的第几轮输出（从 1 开始）。
        name: 工具名。
        arguments: 参数字典。
        result: 执行结果，成功或失败都在里面。
    """

    turn: int
    name: str
    arguments: dict
    result: ToolResult


@dataclass
class Trajectory:
    """一个任务的完整执行轨迹。

    messages 是可以直接喂给模型的消息序列（也是 SFT 训练数据的来源）；
    tool_calls 是结构化的调用记录（评估器算指标用）；两者内容一致但用途不同。

    Attributes:
        messages: 完整消息列表。
        tool_calls: 按时间顺序的调用记录。
        final_reply: 模型最后给用户的回复。达到轮数上限时为 None。
        stopped_reason: 结束原因，``final_reply`` 或 ``max_turns``。
        turns: 模型一共被调用了几轮。
    """

    messages: list[dict]
    tool_calls: list[ToolCallRecord]
    final_reply: str | None
    stopped_reason: str
    turns: int


def run_episode(
    env: Sandbox,
    model: ModelFn,
    system_prompt: str,
    user_message: str,
    max_turns: int = 8,
    user_simulator: UserSimulator | None = None,
    few_shot: list[dict] | None = None,
) -> Trajectory:
    """跑完一个任务，返回完整轨迹。

    每一轮做三件事：

    1. 把当前消息和工具说明交给模型，拿到 ModelOutput；
    2. 如果有工具调用，逐个交给环境执行，把结果回填成 tool 消息；
    3. 如果没有工具调用，说明模型在跟用户说话。这时问用户模拟器要不要继续：
       模拟器返回回复就把它当作新的 user 消息进入下一轮，返回 None 就结束。

    Args:
        env: 沙盒环境。不会被 reset，调用方负责在任务之间重置。
        model: 模型适配器。
        system_prompt: 系统提示词，也就是客服政策说明。
        user_message: 用户的初始诉求。
        max_turns: 模型最多被调用几轮。8 够覆盖「查订单 → 判断 → 操作 → 回复」这类任务。
        user_simulator: 用户模拟器，不传则模型一开口说话就算结束。
        few_shot: 夹在系统提示词和用户诉求之间的完整示例，少示例基线用。
            模型看得到它们，但返回的轨迹里不含——评估器扫消息列表时会把示例里的追问和
            写操作当成模型自己的行为，判出来的结果就错了。

    Returns:
        Trajectory，结束原因记录在 stopped_reason 里。
    """
    prefix = [
        {"role": "system", "content": system_prompt},
        *(few_shot or []),
        {"role": "user", "content": user_message},
    ]
    # 模型看到的上下文带着少示例；记下来的轨迹不带（见 run_episode 的说明）。
    context = list(prefix)
    # 适配器可在每次生成时从 call_0 重新编号，示例中也可能已经有同名调用。
    used_ids = {c["id"] for m in prefix for c in (m.get("tool_calls") or [])}
    records: list[ToolCallRecord] = []
    final_reply: str | None = None
    stopped_reason = "max_turns"
    turns = 0

    for turns in range(1, max_turns + 1):
        output = model(context, env.tool_schemas())

        # 把模型输出转成 assistant 消息。工具调用的参数要序列化成 JSON 字符串，
        # 这是 OpenAI 消息格式的要求，Qwen3 的 chat template 也按这个格式解析。
        assistant_message: dict = {"role": "assistant", "content": output.content}
        if output.tool_calls:
            ids = []
            for call in output.tool_calls:
                call_id = call.id
                suffix = 0
                while not call_id or call_id in used_ids:
                    suffix += 1
                    call_id = f"{call.id or 'call'}_{suffix}"
                used_ids.add(call_id)
                ids.append(call_id)
            assistant_message["tool_calls"] = [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(call.arguments, ensure_ascii=False),
                    },
                }
                for call, call_id in zip(output.tool_calls, ids)
            ]
        context.append(assistant_message)

        if not output.tool_calls:
            # 模型没有调工具，说明它在跟用户说话。交给用户模拟器决定要不要继续。
            reply = user_simulator(context) if user_simulator is not None else None
            if reply is None:
                stopped_reason = "final_reply"
                final_reply = output.content
                break
            context.append({"role": "user", "content": reply})
            continue

        # 模型可能在一轮里提出多个工具调用，逐个执行并回填。
        for call, call_id in zip(output.tool_calls, ids):
            result = env.execute(call.name, call.arguments)
            records.append(ToolCallRecord(turn=turns, name=call.name, arguments=call.arguments, result=result))
            context.append(
                {
                    "role": "tool",
                    "name": call.name,
                    "tool_call_id": call_id,
                    "content": result.to_message_content(),
                }
            )

    # 循环正常走完说明用完了轮数，stopped_reason 保持 max_turns，final_reply 保持 None。
    return Trajectory(
        messages=[prefix[0], prefix[-1]] + context[len(prefix) :],
        tool_calls=records,
        final_reply=final_reply,
        stopped_reason=stopped_reason,
        turns=turns,
    )
