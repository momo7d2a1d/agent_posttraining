"""用户模拟器：在「信息缺失」类任务里扮演用户，回答模型的问题。

为什么需要它：信息缺失类任务要考察模型「会不会先问」，而模型问完之后
对话必须能继续下去，所以环境里得有一个「用户」来回答。

规则化、确定性的，不用任何模型，理由和故障注入一样：
同一个任务每次跑，模型面对的用户完全一样，实验结果才可复现。
"""

from sandbox import UserSimulator

from .spec import HiddenInfo, TaskSpecBase

# 判断「模型是不是在提问」的标志词。命中任意一个就算在提问。
# 问号是最可靠的信号；疑问词是为了兜住「请问您的订单号是多少」这种没打问号的句子。
QUESTION_MARKERS = ("？", "?", "吗", "呢", "请问", "哪个", "哪笔", "哪件", "什么", "多少", "是否")
# 请求式句子也算提问：「请提供您的订单号。」既没有问号也没有疑问词，但它确实是在要信息。
# 只收带「请 / 麻烦」的请求动词，不收裸的「提供」——「我无法提供订单号」也会命中裸的「提供」。
REQUEST_MARKERS = ("请提供", "请告诉", "请告知", "请发", "麻烦提供", "麻烦告诉", "麻烦告知", "提供一下", "告知一下", "发给我")


def is_asking(message: str) -> bool:
    """判断模型这句话是不是在向用户提问。"""
    return any(marker in message for marker in QUESTION_MARKERS + REQUEST_MARKERS)


def make_user_simulator(task: TaskSpecBase) -> UserSimulator:
    """为一个任务创建用户模拟器。

    模拟器是有状态的：每个任务一份，记录哪些槽位还没揭示。
    同一个任务跑多次必须重新调用这个函数，否则上一轮的揭示会漏到下一轮。

    **只有问对了才给信息。** 模型的问题必须命中槽位的触发词，模拟器才会揭示那个槽位；
    确实在提问、但一个槽位都没命中时，只回一句「没听明白」，不揭示任何信息。
    早期版本在这里兜底揭示第一个槽位，结果「今天天气怎么样」也能拿到订单号——
    那会让「该问不问」的测量虚高（一轮审核实测确认过）。

    参数类型是 ``TaskSpecBase`` 而不是电商的 ``TaskSpec``：模拟器只用 hidden_info，
    这部分两个场景共用，所以酒店任务也能直接用。

    Args:
        task: 任务；它的 hidden_info 决定用户知道哪些信息。

    Returns:
        符合 UserSimulator 签名的函数。模型没在提问、或者信息已经全部揭示过时返回 None，
        表示对话结束。
    """
    pending: list[HiddenInfo] = list(task.hidden_info)

    def simulator(messages: list[dict]) -> str | None:
        """模型对用户说话时调用：判断它是否在提问、该揭示哪些信息。

        Args:
            messages: 当前全部消息，最后一条是模型刚说的话。

        Returns:
            用户的一句回复；不需要回答时返回 None，表示对话结束。
        """
        # run_episode 只在模型没有调用工具时才找模拟器，所以最后一条一定是模型对用户说的话。
        last_message = messages[-1].get("content") or ""
        if not is_asking(last_message):
            return None
        if not pending:
            return None

        # 模型可能一句话里问了多件事（订单号 + 要做什么），所以把所有被问到的槽位都揭示。
        matched = [info for info in pending if any(keyword in last_message for keyword in info.keywords)]
        if not matched:
            # 在提问，但没问到任何槽位：只说没听明白，不给信息。
            return "抱歉，我没太听明白，您能说得具体一点吗？"

        for info in matched:
            pending.remove(info)
        return "".join(info.answer for info in matched)

    return simulator
