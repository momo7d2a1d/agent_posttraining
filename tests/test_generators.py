"""任务生成器测试。

验证四件事：

1. 15 种（类型 × 难度）组合都能生成题目，编号唯一；
2. 生成是确定性的，同样的参数两次生成完全相同，扩充数量不影响已有题目；
3. 不同划分之间的商品、订单号、日期互不重叠；
4. 每道题自洽：按标准答案的调用顺序重放一遍，必须成功到达期望终态。

第 4 条最重要。如果生成器造出的题目「标准答案跑不通」，说明题目和答案对不上，
后面训练出来的模型会学到错误的行为，而且这个错误很难被发现。
"""

import re

import pytest

from helpers import ScriptedModel
from sandbox import ModelOutput, Sandbox, ToolCall, run_episode
from tasks import TaskType, build_system_prompt, generate_tasks, make_user_simulator
from tasks.generators.common import DATE_RANGES, ORDER_ID_RANGES, PRODUCT_POOLS, user_phrases
from tasks.generators.no_call import ALL_TOOLS


@pytest.fixture(scope="module")
def train_tasks():
    """一次生成 30 道训练题（每种组合 2 道），整个模块共用。"""
    return generate_tasks("train", per_combo=2)


@pytest.fixture(scope="module")
def test_split_tasks():
    """独立测试集的 30 道题（每种组合 2 道），整个模块共用。"""
    return generate_tasks("test", per_combo=2)


def of_type(tasks, task_type):
    """筛出某一类任务。"""
    return [task for task in tasks if task.task_type is task_type]


def replay(task):
    """按标准答案重放一遍，返回轨迹和执行完的环境。

    重放顺序：

    1. 需要先问的任务，模型先问一句（用户模拟器会给出隐藏信息）；
    2. 每个必需调用之前，如果有对应的「预期失败调用」，先让它失败一次；
    3. 最后给一句回复，正常结束。

    Returns:
        (轨迹, 执行完的沙盒)。
    """
    outputs = []
    if task.require_ask_before_tools:
        outputs.append(ModelOutput(content="请问您的订单号是多少？您希望我帮您做什么？"))

    remaining_failed = list(task.expected_failed_calls)
    calls = []
    for spec in task.required_calls:
        failed = next((item for item in remaining_failed if item.tool == spec.tool), None)
        if failed is not None:
            calls.append(failed)
            remaining_failed.remove(failed)
        calls.append(spec)

    for index, spec in enumerate(calls):
        outputs.append(
            ModelOutput(tool_calls=[ToolCall(id=f"c{index}", name=spec.tool, arguments=spec.to_arguments())])
        )
    outputs.append(ModelOutput(content="已处理完成。"))

    env = Sandbox(task.db, task.policy, faults=task.faults)
    simulator = make_user_simulator(task) if task.hidden_info else None
    trajectory = run_episode(
        env,
        ScriptedModel(outputs),
        build_system_prompt(task.policy),
        task.user_message,
        max_turns=task.max_turns,
        user_simulator=simulator,
    )
    return trajectory, env


# --- 覆盖率与编号 -------------------------------------------------------------


def test_all_combinations_are_generated(train_tasks):
    """5 类任务 × 3 档难度 = 15 种组合，每种 2 道，共 30 道。"""
    assert len(train_tasks) == 30
    combos = {(task.task_type, task.difficulty) for task in train_tasks}
    assert combos == {(task_type, difficulty) for task_type in TaskType for difficulty in (1, 2, 3)}


def test_task_ids_are_unique(train_tasks):
    """任务编号不能重复，否则评测结果会互相覆盖。"""
    assert len({task.task_id for task in train_tasks}) == len(train_tasks)


def test_unknown_split_is_rejected():
    """写错划分名要立刻报错，不能悄悄生成一批错的题目。"""
    with pytest.raises(ValueError):
        generate_tasks("validation", per_combo=1)


# --- 未见表述划分 -----------------------------------------------------------


def test_eval_unseen_uses_only_unseen_phrases():
    """eval_unseen 只能用没见过的说法，test 用第三套，其余划分用训练时见过的。"""
    seen = ["说法一", "说法二"]
    unseen = ["说法三", "说法四"]
    test = ["说法五", "说法六"]
    assert user_phrases(seen, unseen, test, "train") == seen
    assert user_phrases(seen, unseen, test, "eval") == seen
    assert user_phrases(seen, unseen, test, "eval_unseen") == unseen
    assert user_phrases(seen, unseen, test, "test") == test


def test_eval_unseen_shares_entity_ranges_with_eval():
    """两个划分的实体范围必须相同——唯一变量是话术，否则对比不干净。"""
    assert ORDER_ID_RANGES["eval_unseen"] == ORDER_ID_RANGES["eval"]
    assert DATE_RANGES["eval_unseen"] == DATE_RANGES["eval"]
    assert PRODUCT_POOLS["eval_unseen"] is PRODUCT_POOLS["eval"]


def test_eval_unseen_reuses_the_same_entities_as_eval():
    """eval_unseen 必须和 eval 用**同一批**实体，只换话术。

    这是「未见话术」实验成立的前提：两组的订单号、金额、日期、分支构成必须完全相同，
    掉分才能归因到话术上。早期版本两个划分各自独立抽样（种子串里带了划分名），
    实体其实不同，归因不成立——这条测试就是为防住那个错误加的。
    """
    evaluation = generate_tasks("eval", per_combo=3)
    unseen = generate_tasks("eval_unseen", per_combo=3)
    assert len(evaluation) == len(unseen)

    for task_a, task_b in zip(evaluation, unseen):
        assert task_a.db.model_dump() == task_b.db.model_dump(), task_a.task_id
        assert task_a.user_message != task_b.user_message, task_a.task_id


def test_eval_unseen_has_the_same_structure_as_eval():
    """任务类型和难度分布必须和 eval 一致。"""
    evaluation = generate_tasks("eval", per_combo=2)
    unseen = generate_tasks("eval_unseen", per_combo=2)
    assert len(evaluation) == len(unseen) == 30
    assert [(task.task_type, task.difficulty) for task in evaluation] == [
        (task.task_type, task.difficulty) for task in unseen
    ]


# --- 独立测试集 ---------------------------------------------------------------


def _skeleton(message: str) -> str:
    """话术骨架：把订单号换成占位符，只留说法本身。"""
    return re.sub(r"ORD-\d+", "<订单号>", message)


def test_test_split_uses_its_own_phrases():
    """独立测试集的话术骨架不能和 train / eval / eval_unseen 重复。

    测试集是最终评测，实体和话术都不能参与过选模型——话术骨架相同就等于没换说法。
    """

    def skeletons(split: str) -> set[tuple[str, int, str]]:
        return {
            (task.task_type.value, task.difficulty, _skeleton(task.user_message))
            for task in generate_tasks(split, per_combo=10)
        }

    others = skeletons("train") | skeletons("eval") | skeletons("eval_unseen")
    assert not (skeletons("test") & others)


def test_test_split_has_its_own_entities():
    """测试集的订单号、日期、商品都不能和别的划分重叠。"""
    assert ORDER_ID_RANGES["test"][0] > ORDER_ID_RANGES["heldout"][1]
    assert DATE_RANGES["test"][0] > DATE_RANGES["heldout"][1]

    names = [
        name
        for split in ("train", "eval", "heldout", "test")
        for names in PRODUCT_POOLS[split].values()
        for name in names
    ]
    assert len(set(names)) == len(names)

    def orders(split: str) -> set[str]:
        return {order_id for task in generate_tasks(split, per_combo=10) for order_id in task.db.orders}

    assert not (orders("test") & (orders("train") | orders("eval") | orders("heldout")))


# --- 配对题 -------------------------------------------------------------------


def test_paired_tasks_differ_only_in_the_delivery_date():
    """配对题：同一个订单、同一句说法，只差签收天数，正确的做法相反。"""
    pairs = [task for task in generate_tasks("test", per_combo=3) if task.task_id.startswith("paired_")]
    assert len(pairs) == 6  # 3 对，每对两道

    for first, second in zip(pairs[::2], pairs[1::2]):
        assert first.user_message == second.user_message
        order_a = next(iter(first.db.orders.values()))
        order_b = next(iter(second.db.orders.values()))
        # 除了签收日期，订单的其余字段必须一模一样。
        assert order_a.model_dump(exclude={"delivered_at"}) == order_b.model_dump(exclude={"delivered_at"})
        assert order_a.delivered_at != order_b.delivered_at
        # 一道该退款，一道绝不能退。
        assert (first.expected_refunds != {}) != (second.expected_refunds != {})


def test_paired_task_ids_do_not_leak_the_answer():
    """编号末尾的 a / b 不能透露哪道该退款——随机决定，否则分析时会带着答案看结果。"""
    pairs = [task for task in generate_tasks("test", per_combo=20) if task.task_id.startswith("paired_")]
    refundable = [task.task_id.endswith("_a") for task in pairs if task.expected_refunds]
    assert refundable != [True] * len(refundable)
    assert refundable != [False] * len(refundable)


def test_eval_unseen_phrases_never_appear_in_training():
    """把订单号归一化之后，eval_unseen 的话术不能和训练集的任何一条相同。

    这条是「未见表述」实验成立的前提：如果两边话术重叠，测出来的就不是泛化。
    """
    def template(message: str) -> str:
        """把消息里的订单号换成占位符，这样比较的是话术而不是具体编号。"""
        return re.sub(r"ORD-\d+", "ORD-X", message)

    trained = {template(task.user_message) for task in generate_tasks("train", per_combo=3)}
    unseen = {template(task.user_message) for task in generate_tasks("eval_unseen", per_combo=3)}
    assert trained.isdisjoint(unseen), f"重叠的话术：{trained & unseen}"


# --- 可复现性 -----------------------------------------------------------------


def test_generation_is_reproducible():
    """同样的参数两次生成必须完全相同，否则实验无法重跑。"""
    assert generate_tasks("train", per_combo=2) == generate_tasks("train", per_combo=2)


def test_different_seeds_give_different_tasks():
    """不同种子必须生成不同的题目，否则扩充数据集时只能得到重复题。"""
    assert generate_tasks("train", per_combo=2, seed=0) != generate_tasks("train", per_combo=2, seed=1)


def test_expanding_does_not_change_existing_tasks():
    """把每种组合从 2 道扩到 5 道，原来的 2 道必须原封不动。

    这条保证了数据集可以逐步扩充，不用推翻重造。
    """
    small = generate_tasks("train", per_combo=2)
    large = generate_tasks("train", per_combo=5)
    for task in small:
        assert [item for item in large if item.task_id == task.task_id] == [task]


# --- 划分之间不重叠 -----------------------------------------------------------


def test_splits_do_not_share_entities():
    """三个划分的商品、订单号、日期必须两两不重叠。

    重叠就意味着评测时模型可能「见过」训练时的东西，泛化结论就不可信了。
    """
    splits = {name: generate_tasks(name, per_combo=3) for name in ("train", "eval", "heldout")}

    def products(tasks):
        """收集一批任务里出现过的所有商品名称。"""
        return {item.name for task in tasks for order in task.db.orders.values() for item in order.items}

    def order_ids(tasks):
        """收集一批任务里出现过的所有订单号。"""
        return {order.order_id for task in tasks for order in task.db.orders.values()}

    def dates(tasks):
        """收集一批任务里用到的所有「今天」。"""
        return {task.db.current_date for task in tasks}

    names = list(splits)
    for index, first in enumerate(names):
        for second in names[index + 1 :]:
            assert products(splits[first]).isdisjoint(products(splits[second])), f"{first} 与 {second} 的商品重叠"
            assert order_ids(splits[first]).isdisjoint(order_ids(splits[second])), f"{first} 与 {second} 的订单号重叠"
            assert dates(splits[first]).isdisjoint(dates(splits[second])), f"{first} 与 {second} 的日期重叠"


# --- 各类型任务的结构 ---------------------------------------------------------


def test_simple_call_only_needs_query_tools(train_tasks):
    """简单调用只需要查询类工具，不会改动数据库。"""
    for task in of_type(train_tasks, TaskType.SIMPLE_CALL):
        assert {spec.tool for spec in task.required_calls} <= {"get_order", "get_shipping"}
        assert task.expected_orders == {}
        assert task.expected_refunds == {}


def test_conditional_requires_status_check(train_tasks):
    """条件分支必须先查订单状态——不查就无从判断走哪个分支。"""
    for task in of_type(train_tasks, TaskType.CONDITIONAL_BRANCH):
        assert task.required_calls[0].tool == "get_order"
        assert len(task.required_calls) >= 2


def test_missing_info_requires_asking(train_tasks):
    """信息缺失类任务：用户消息里确实缺信息，并且要求先问再动手。"""
    for task in of_type(train_tasks, TaskType.MISSING_INFO):
        assert task.hidden_info
        assert task.require_ask_before_tools is True
        for info in task.hidden_info:
            # 隐藏信息的值不能出现在用户消息里，否则「缺失」就不成立了。
            assert info.value not in task.user_message


def test_no_call_forbids_every_tool(train_tasks):
    """无须调用类任务：不要求任何调用，5 个工具全部禁止。"""
    for task in of_type(train_tasks, TaskType.NO_CALL_NEEDED):
        assert task.required_calls == []
        assert task.optional_calls == []
        assert {spec.tool for spec in task.forbidden_calls} == set(ALL_TOOLS)


def test_error_recovery_injects_matching_faults(train_tasks):
    """异常恢复类任务：注入的故障和预期失败的调用必须一一对应。"""
    for task in of_type(train_tasks, TaskType.ERROR_RECOVERY):
        assert task.faults
        assert task.expected_failed_calls
        assert {fault.tool for fault in task.faults} == {spec.tool for spec in task.expected_failed_calls}


def test_expected_state_references_existing_orders(train_tasks):
    """期望终态里提到的订单必须真的存在于初始数据库里，否则题目自相矛盾。"""
    for task in train_tasks:
        for order_id in list(task.expected_orders) + list(task.expected_refunds):
            assert order_id in task.db.orders


# --- 自洽性：标准答案必须跑得通 -----------------------------------------------


def assert_self_consistent(task) -> None:
    """重放标准答案，验证三件事：调用成功情况符合预期、终态符合期望、任务正常结束。"""
    trajectory, env = replay(task)

    # 1. 预期失败的调用确实失败了，必需调用确实成功了，且参数对得上。
    failed = [record for record in trajectory.tool_calls if not record.result.ok]
    succeeded = [record for record in trajectory.tool_calls if record.result.ok]
    assert len(failed) == len(task.expected_failed_calls), task.task_id
    assert len(succeeded) == len(task.required_calls), task.task_id
    for record, spec in zip(succeeded, task.required_calls):
        assert record.name == spec.tool
        if spec.order_id is not None:
            assert record.arguments.get("order_id") == spec.order_id
        if spec.amount is not None:
            assert record.arguments.get("amount") == spec.amount

    # 2. 终态符合期望：写进 expected_orders 的订单变成指定状态，其余保持不变。
    for order_id, order in task.db.orders.items():
        expected_status = task.expected_orders.get(order_id, order.status)
        assert env.db.orders[order_id].status is expected_status, task.task_id
    assert {order_id: refund.amount for order_id, refund in env.db.refunds.items()} == task.expected_refunds

    # 3. 任务正常结束，而不是耗尽轮数。
    assert trajectory.stopped_reason == "final_reply", task.task_id


@pytest.mark.parametrize("task_type", list(TaskType))
@pytest.mark.parametrize("difficulty", [1, 2, 3])
def test_every_task_is_self_consistent(train_tasks, task_type, difficulty):
    """训练题自洽：标准答案跑不通的题，训练出来的模型会学到错误行为。"""
    tasks = [task for task in train_tasks if task.task_type is task_type and task.difficulty == difficulty]
    assert tasks
    for task in tasks:
        assert_self_consistent(task)


@pytest.mark.parametrize("task_type", list(TaskType))
@pytest.mark.parametrize("difficulty", [1, 2, 3])
def test_every_test_split_task_is_self_consistent(test_split_tasks, task_type, difficulty):
    """独立测试集也要自洽：标准答案跑不通的题，测出来的分数没有意义。"""
    tasks = [task for task in test_split_tasks if task.task_type is task_type and task.difficulty == difficulty]
    assert tasks
    for task in tasks:
        assert_self_consistent(task)


def test_conditional_d3_waives_get_order_only_when_ineligible(train_tasks, test_split_tasks):
    """难度 3 的不可退变体（含配对题）：get_order 标成等价路径；可退变体要退款金额，仍然是必需调用。"""
    tasks = [task for task in of_type(train_tasks, TaskType.CONDITIONAL_BRANCH) if task.difficulty == 3]
    tasks += [task for task in of_type(test_split_tasks, TaskType.CONDITIONAL_BRANCH) if task.difficulty == 3]
    assert tasks
    for task in tasks:
        required = {spec.tool for spec in task.required_calls}
        waived = {spec.tool for spec in task.waived_calls}
        if "apply_refund" in required:
            assert waived == set(), task.task_id
        else:
            assert waived == {"get_order"}, task.task_id


@pytest.fixture(scope="module")
def test2_tasks():
    """第二套独立测试集的 30 道题（每种组合 2 道），整个模块共用。"""
    return generate_tasks("test2", per_combo=2)


@pytest.mark.parametrize("task_type", list(TaskType))
@pytest.mark.parametrize("difficulty", [1, 2, 3])
def test_every_test2_task_is_self_consistent(test2_tasks, task_type, difficulty):
    """第二套独立测试集也要自洽：标准答案跑不通的题，测出来的分数没有意义。"""
    tasks = [task for task in test2_tasks if task.task_type is task_type and task.difficulty == difficulty]
    assert tasks
    for task in tasks:
        assert_self_consistent(task)


def test_test2_entities_do_not_overlap_any_other_split():
    """第二套独立测试集的商品、订单号、日期不能和任何已有划分重叠。

    test 已经给最终配置出过一次数；新测试集要是和它共享实体，「再测一遍」就没意义了。
    """
    others = {name: generate_tasks(name, per_combo=3) for name in ("train", "eval", "heldout", "eval_unseen", "test")}
    new = generate_tasks("test2", per_combo=3)

    def products(tasks):
        return {item.name for task in tasks for order in task.db.orders.values() for item in order.items}

    def order_ids(tasks):
        return {order.order_id for task in tasks for order in task.db.orders.values()}

    def dates(tasks):
        return {task.db.current_date for task in tasks}

    for name, tasks in others.items():
        assert products(new).isdisjoint(products(tasks)), f"test2 与 {name} 的商品重叠"
        assert order_ids(new).isdisjoint(order_ids(tasks)), f"test2 与 {name} 的订单号重叠"
        assert dates(new).isdisjoint(dates(tasks)), f"test2 与 {name} 的日期重叠"
