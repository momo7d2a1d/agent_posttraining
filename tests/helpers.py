"""测试共用的小工具。

放在这里而不是各测试文件里，是为了让「脚本化模型」只有一份定义——
M1 的循环测试和 M2 的任务测试都要用它。
"""

from sandbox import ModelOutput


class ScriptedModel:
    """脚本化模型：按预先排好的顺序逐轮返回 ModelOutput。

    它满足 ModelFn 的签名 ``(messages, tools) -> ModelOutput``，所以可以直接传给
    run_episode。真实模型接入时只要也满足这个签名，循环代码不用改。

    seen_tools 记录模型最后一次看到的工具说明，用来验证循环确实把 schema 传给了模型。
    """

    def __init__(self, outputs):
        """
        Args:
            outputs: 预先排好的 ModelOutput 列表，每次调用按顺序弹出一个。
        """
        self.outputs = list(outputs)
        self.seen_tools = None

    def __call__(self, messages, tools):
        """满足 ModelFn 的签名：输入消息和工具说明，返回下一个 ModelOutput。"""
        self.seen_tools = tools
        return self.outputs.pop(0)
