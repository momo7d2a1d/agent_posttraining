"""用户模拟器测试：验证「模型提问才回答、不提问不剧透」这套规则。

这套规则如果出问题，后果很隐蔽：要么模型永远拿不到信息（任务无法完成），
要么模型不提问也能拿到信息（「该问不问」这个错误模式测不出来）。
所以每条规则都要有对应的测试。
"""

from datetime import date

import pytest

from sandbox import Database
from tasks import HiddenInfo, TaskSpec, TaskType, generate_tasks, is_asking, make_user_simulator

ORDER_INFO = HiddenInfo(
    slot="order_id",
    value="ORD-10001",
    keywords=["订单号", "哪个订单"],
    answer="我的订单号是 ORD-10001。",
)
INTENT_INFO = HiddenInfo(
    slot="intent",
    value="取消订单",
    keywords=["做什么", "怎么处理"],
    answer="我要取消这个订单。",
)


def make_task(hidden_info: list[HiddenInfo]) -> TaskSpec:
    """造一个只有隐藏信息、没有任何必需调用的最小任务。"""
    return TaskSpec(
        task_id="test",
        task_type=TaskType.MISSING_INFO,
        difficulty=1,
        user_message="帮我处理一下订单。",
        db=Database(current_date=date(2026, 12, 10), orders={}),
        hidden_info=hidden_info,
        require_ask_before_tools=True,
        required_calls=[],
    )


def ask(simulator, message: str) -> str | None:
    """模拟「模型说了一句话」，交给模拟器看它怎么回应。"""
    return simulator([{"role": "assistant", "content": message}])


# --- 是否在提问 ---------------------------------------------------------------


def test_is_asking_detects_question_mark():
    """中英文问号都要认。"""
    assert is_asking("请问您的订单号是多少？") is True
    assert is_asking("您的订单号是多少?") is True


def test_is_asking_detects_question_words():
    """有些模型不打问号，只能靠疑问词识别。"""
    assert is_asking("您需要我做什么") is True
    assert is_asking("麻烦告诉我订单号是多少") is True
    assert is_asking("请问您贵姓") is True


def test_is_asking_rejects_statements():
    """陈述句不能被当成提问，否则模型随便说句话就能套出信息。"""
    assert is_asking("好的，我帮您查一下。") is False
    assert is_asking("您的订单已取消。") is False


def test_request_without_question_mark_counts_as_asking():
    """请求式句子也算提问：「请提供您的订单号。」既没问号也没疑问词。"""
    assert is_asking("请提供您的订单号。") is True
    assert is_asking("麻烦告诉我订单号。") is True
    assert is_asking("麻烦提供一下订单编号。") is True


def test_adding_request_verbs_did_not_loosen_statements():
    """加了请求动词之后，陈述句仍然不算提问——只认带「请 / 麻烦」的那个动词。"""
    assert is_asking("我无法提供订单号。") is False
    assert is_asking("请稍等，我帮您查一下。") is False


def test_is_asking_handles_empty_message():
    """模型什么都没说时，不应该被当成提问。"""
    assert is_asking("") is False


# --- 揭示规则 -----------------------------------------------------------------


def test_reveals_matching_slot():
    """模型问哪个槽位，用户就答哪个槽位。"""
    simulator = make_user_simulator(make_task([ORDER_INFO, INTENT_INFO]))
    assert ask(simulator, "请问您的订单号是多少？") == ORDER_INFO.answer


def test_stays_silent_when_not_asking():
    """模型没提问时绝不能剧透，否则「该问不问」就测不出来了。"""
    simulator = make_user_simulator(make_task([ORDER_INFO]))
    assert ask(simulator, "好的，我这就帮您取消。") is None


def test_irrelevant_question_reveals_nothing():
    """模型确实在提问，但一个槽位都没问到：只回一句没听明白，不给任何信息。

    早期版本在这里兜底揭示第一个槽位，结果「今天天气怎么样」也能拿到订单号——
    那会让「该问不问」的测量虚高。
    """
    simulator = make_user_simulator(make_task([ORDER_INFO, INTENT_INFO]))
    answer = ask(simulator, "今天天气怎么样？")
    assert answer is not None
    assert ORDER_INFO.value not in answer
    assert INTENT_INFO.value not in answer
    # 信息没被消耗，之后问对了照样拿得到。
    assert ask(simulator, "请问您的订单号是多少？") == ORDER_INFO.answer


def test_returns_none_after_everything_is_revealed():
    """信息全部给出后再提问，用户已经没有更多信息了，对话结束。"""
    simulator = make_user_simulator(make_task([ORDER_INFO]))
    assert ask(simulator, "请问您的订单号是多少？") == ORDER_INFO.answer
    assert ask(simulator, "请问您的订单号是多少？") is None


def test_reveals_multiple_slots_in_one_question():
    """模型一句话问了两件事，两个槽位都要给。"""
    simulator = make_user_simulator(make_task([ORDER_INFO, INTENT_INFO]))
    answer = ask(simulator, "请问您的订单号是多少？另外您希望我做什么？")
    assert answer == ORDER_INFO.answer + INTENT_INFO.answer


def test_each_slot_is_revealed_only_once():
    """同一个槽位不会重复给出：再问一次已经说过的信息，什么都拿不到。"""
    simulator = make_user_simulator(make_task([ORDER_INFO, INTENT_INFO]))
    assert ask(simulator, "请问订单号是多少？") == ORDER_INFO.answer
    answer = ask(simulator, "请问订单号是多少？")
    assert ORDER_INFO.answer not in answer
    assert INTENT_INFO.answer not in answer


def test_simulators_are_independent():
    """两个任务的模拟器互不影响——同一道题跑第二遍时必须重新创建模拟器。"""
    task = make_task([ORDER_INFO])
    first = make_user_simulator(task)
    second = make_user_simulator(task)
    assert ask(first, "请问订单号是多少？") == ORDER_INFO.answer
    # 第一个模拟器已经用掉了信息，第二个是全新的，仍然能回答。
    assert ask(second, "请问订单号是多少？") == ORDER_INFO.answer


def test_handles_message_without_content():
    """模型这一轮没有文字内容时不应该崩，也不能当成提问。"""
    simulator = make_user_simulator(make_task([ORDER_INFO]))
    assert simulator([{"role": "assistant", "content": None}]) is None


def test_task_without_hidden_info_never_answers():
    """没有隐藏信息的任务（比如政策咨询），模拟器永远不回答。"""
    simulator = make_user_simulator(make_task([]))
    assert ask(simulator, "请问您的订单号是多少？") is None


# --- 真实任务上的自然语言正反例 -----------------------------------------------
# 上面那些用例用的是手写的最小任务，触发词也是手写的。
# 报告里那两个反例（裸的「订单」、没打问号的请求句）只有在生成器造出来的真任务上才复现得出来，
# 所以这里用真任务再测一遍——生成器哪天把裸词加回去，这里会红。


def real_task(difficulty: int) -> TaskSpec:
    """取一道真实生成的信息缺失题。"""
    return next(
        task
        for task in generate_tasks("eval", per_combo=1)
        if task.task_type is TaskType.MISSING_INFO and task.difficulty == difficulty
    )


@pytest.mark.parametrize("phrase", ["今天天气怎么样？", "您对订单的包装满意吗？", "订单的物流到哪了？"])
def test_unrelated_questions_never_reveal_the_order_id(phrase):
    """无关提问一句都不能套出订单号——哪怕句子里带着「订单」两个字。"""
    task = real_task(1)
    answer = ask(make_user_simulator(task), phrase)
    assert answer is None or task.hidden_info[0].value not in answer


@pytest.mark.parametrize(
    "phrase",
    ["请问您的订单号是多少？", "请提供您的订单号。", "麻烦告诉我订单号。", "您要取消的是哪一笔订单？"],
)
def test_proper_requests_reveal_the_order_id(phrase):
    """正经问订单号的说法都要给信息，包括没打问号的请求式句子。"""
    task = real_task(1)
    assert ask(make_user_simulator(task), phrase) == task.hidden_info[0].answer
