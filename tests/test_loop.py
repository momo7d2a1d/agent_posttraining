"""执行循环测试：用脚本化的假模型跑完整任务，验证消息格式和结束条件。

这里的模型是假的（ScriptedModel 预先排好每轮返回什么），所以不需要 GPU 也不需要
下载模型，就能验证整条链路。第一个测试就是 M1 的验收标准：
「查订单 → 判断 → 取消」三步轨迹端到端跑通，且状态断言通过。
"""

import json

from helpers import ScriptedModel
from sandbox import ErrorCode, Fault, ModelOutput, OrderStatus, Sandbox, ToolCall, run_episode

SYSTEM = "你是电商售后客服助手。"


def call(name, arguments, call_id="c1"):
    """构造一次工具调用的小助手。"""
    return ToolCall(id=call_id, name=name, arguments=arguments)


def test_three_step_trajectory_cancels_order(env):
    """M1 验收测试：三步轨迹端到端跑通。

    同时验证四件事：
    - 模型正常结束时 stopped_reason 是 final_reply；
    - 工具调用按顺序执行且都成功，数据库状态真的被改掉；
    - 消息角色序列正确，tool 消息通过 tool_call_id 和发起它的调用对应；
    - 工具返回值和调用参数都以 JSON 字符串形式落在消息里（Qwen3 chat template 的要求）。
    """
    model = ScriptedModel(
        [
            ModelOutput(tool_calls=[call("get_order", {"order_id": "ORD-10001"}, "c1")]),
            ModelOutput(tool_calls=[call("cancel_order", {"order_id": "ORD-10001"}, "c2")]),
            ModelOutput(content="您的订单已取消。"),
        ]
    )

    traj = run_episode(env, model, SYSTEM, "帮我取消订单 ORD-10001")

    assert traj.stopped_reason == "final_reply"
    assert traj.final_reply == "您的订单已取消。"
    assert traj.turns == 3
    assert [record.name for record in traj.tool_calls] == ["get_order", "cancel_order"]
    assert all(record.result.ok for record in traj.tool_calls)
    assert env.db.orders["ORD-10001"].status is OrderStatus.CANCELLED

    assert [message["role"] for message in traj.messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]
    assert traj.messages[3]["tool_call_id"] == "c1"
    assert traj.messages[5]["tool_call_id"] == "c2"
    assert json.loads(traj.messages[3]["content"])["status"] == "待发货"
    assert json.loads(traj.messages[4]["tool_calls"][0]["function"]["arguments"]) == {"order_id": "ORD-10001"}


def test_few_shot_reaches_the_model_but_not_the_trajectory(env):
    """少示例基线：示例夹在系统提示词和用户诉求之间给模型看，轨迹里不留。

    轨迹里留着示例的话，评估器扫消息列表时会把示例里的追问和写操作当成模型自己的行为。
    """
    seen = []

    def model(messages, tools):
        seen.append(list(messages))
        return ModelOutput(content="好的。")

    examples = [
        {"role": "user", "content": "示例诉求"},
        {"role": "assistant", "content": "示例回复"},
    ]
    traj = run_episode(env, model, SYSTEM, "真正的诉求", few_shot=examples)

    assert seen[0][1:3] == examples
    assert [message["role"] for message in traj.messages] == ["system", "user", "assistant"]
    assert traj.messages[1]["content"] == "真正的诉求"
    assert traj.final_reply == "好的。"


def test_model_receives_tool_schemas(env):
    """每一轮都必须把 5 个工具的说明交给模型，否则模型无从知道能调什么。"""
    model = ScriptedModel([ModelOutput(content="您好")])
    run_episode(env, model, SYSTEM, "你好")
    assert [schema["function"]["name"] for schema in model.seen_tools] == [
        "get_order",
        "get_shipping",
        "check_return",
        "cancel_order",
        "apply_refund",
    ]


def test_model_recovers_from_injected_failure(db):
    """异常恢复场景：第一次查物流被注入故障，模型重试后成功。

    重点验证错误信息真的回填给了模型——模型只能从 tool 消息里得知调用失败了。
    """
    env = Sandbox(
        db,
        faults=[Fault(tool="get_shipping", call_index=1, code=ErrorCode.TEMPORARY_FAILURE, message="物流系统繁忙，请稍后重试")],
    )
    model = ScriptedModel(
        [
            ModelOutput(tool_calls=[call("get_shipping", {"order_id": "ORD-10002"}, "c1")]),
            ModelOutput(tool_calls=[call("get_shipping", {"order_id": "ORD-10002"}, "c2")]),
            ModelOutput(content="您的包裹正在运输中，预计 12 月 12 日送达。"),
        ]
    )

    traj = run_episode(env, model, SYSTEM, "帮我查一下 ORD-10002 的物流")

    assert [record.result.ok for record in traj.tool_calls] == [False, True]
    assert json.loads(traj.messages[3]["content"])["error"]["code"] == ErrorCode.TEMPORARY_FAILURE.value
    assert traj.final_reply == "您的包裹正在运输中，预计 12 月 12 日送达。"


def test_stops_at_max_turns(env):
    """模型一直调工具不收尾时，循环必须在轮数上限处停下，不能无限跑下去。

    这种轨迹在评测里算失败（stopped_reason=max_turns，final_reply 为 None）。
    """
    model = ScriptedModel([ModelOutput(tool_calls=[call("get_order", {"order_id": "ORD-10001"})]) for _ in range(5)])

    traj = run_episode(env, model, SYSTEM, "查一下订单", max_turns=3)

    assert traj.stopped_reason == "max_turns"
    assert traj.turns == 3
    assert traj.final_reply is None
    assert len(traj.tool_calls) == 3


def test_user_simulator_supplies_missing_info(env):
    """信息缺失场景：模型没调工具而是先问用户，模拟器补上订单号后任务继续。

    这是「模型不该瞎猜参数」这条规则能落地的前提——环境必须能扮演用户回答问题。
    """
    replies = ["ORD-10001", None]

    def simulator(messages):
        """第一次被问到时给出订单号，之后返回 None 表示对话结束。"""
        return replies.pop(0)

    model = ScriptedModel(
        [
            ModelOutput(content="请问您的订单号是多少？"),
            ModelOutput(tool_calls=[call("cancel_order", {"order_id": "ORD-10001"}, "c1")]),
            ModelOutput(content="已为您取消。"),
        ]
    )

    traj = run_episode(env, model, SYSTEM, "帮我取消订单", user_simulator=simulator)

    assert traj.messages[3] == {"role": "user", "content": "ORD-10001"}
    assert traj.final_reply == "已为您取消。"
    assert env.db.orders["ORD-10001"].status is OrderStatus.CANCELLED


def test_episode_ends_when_simulator_returns_none(env):
    """模拟器返回 None 表示用户不再补充信息，对话到此结束。"""
    model = ScriptedModel([ModelOutput(content="请问您的订单号是多少？")])

    traj = run_episode(env, model, SYSTEM, "帮我取消订单", user_simulator=lambda messages: None)

    assert traj.stopped_reason == "final_reply"
    assert traj.turns == 1
    assert traj.tool_calls == []


def test_parallel_tool_calls_in_one_turn(env):
    """模型一轮里提出多个工具调用时，全部执行并各自回填，turn 记录相同。"""
    model = ScriptedModel(
        [
            ModelOutput(
                tool_calls=[
                    call("get_order", {"order_id": "ORD-10001"}, "c1"),
                    call("get_order", {"order_id": "ORD-10002"}, "c2"),
                ]
            ),
            ModelOutput(content="两个订单都查到了。"),
        ]
    )

    traj = run_episode(env, model, SYSTEM, "帮我查一下这两个订单")

    assert [record.turn for record in traj.tool_calls] == [1, 1]
    assert [message["tool_call_id"] for message in traj.messages if message["role"] == "tool"] == ["c1", "c2"]


def test_episode_disambiguates_ids_across_turns_and_within_batch(env):
    read = call("get_order", {"order_id": "ORD-10001"}, "call_0")
    model = ScriptedModel([
        ModelOutput(tool_calls=[read]),
        ModelOutput(tool_calls=[read, read]),
        ModelOutput(content="查到了。"),
    ])
    traj = run_episode(env, model, SYSTEM, "查订单")
    ids = [c["id"] for m in traj.messages for c in m.get("tool_calls", [])]
    assert len(set(ids)) == 3
    assert ids == [m["tool_call_id"] for m in traj.messages if m["role"] == "tool"]
    assert read.id == "call_0"
