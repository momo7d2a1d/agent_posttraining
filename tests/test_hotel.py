"""酒店预订场景的测试。

验证四件事：

1. 15 种（类型 × 难度）组合都能生成题目，编号唯一、可复现、划分之间实体不重叠；
2. 每道题自洽：标准答案重放一遍，必须通过酒店评估器的全部检查；
3. 结构约束：取消或退款前必须有 check_cancel，信息缺失必须先问，无须调用禁止全部工具；
4. 评估器能抓出「按电商习惯做错」的行为——没查就取消、超期取消、给未入住的预订退款。

第 4 条是跨场景迁移实验的度量基础：评估器漏判，迁移结论就不可信。
"""

import re

import pytest
from helpers import ScriptedModel

from eval import ASKED_TOO_LATE, FINAL_STATE_MISMATCH, FORBIDDEN_CALL, evaluate_hotel, run_task, run_tasks, summarize
from eval.hotel_metrics import (
    CANCEL_NON_REFUNDABLE_ROOM,
    CANCEL_PAST_DEADLINE,
    CANCEL_WITHOUT_CHECK,
    REFUND_UNSTAYED_BOOKING,
    REFUND_WITHOUT_CHECK,
    WRONG_REFUND_AMOUNT,
)
from hotel import BookingStatus, build_hotel_oracle_trajectory, generate_hotel_tasks
from hotel.generators import (
    ALL_TOOLS,
    BOOKING_ID_RANGES,
    DATE_RANGES,
    NON_REFUNDABLE_ROOMS,
    ROOM_POOLS,
    SPLITS,
)
from hotel.oracle import build_oracle_outputs
from sandbox import ModelOutput, ToolCall
from tasks import TaskType, generate_tasks


@pytest.fixture(scope="module")
def eval_tasks():
    """一次生成 30 道评测题（每种组合 2 道），整个模块共用。"""
    return generate_hotel_tasks("eval", per_combo=2)


@pytest.fixture(scope="module")
def test_split_tasks():
    """独立测试集的 30 道题（每种组合 2 道），整个模块共用。"""
    return generate_hotel_tasks("test", per_combo=2)


def of_type(tasks, task_type):
    """筛出某一类任务。"""
    return [task for task in tasks if task.task_type is task_type]


def bookings(task):
    """任务数据库里的全部预订。"""
    return list(task.db.bookings.values())


def find_task(task_type, difficulty, predicate=lambda task: True, per_combo: int = 8):
    """从生成的题目里找一道满足条件的题。

    找不到就报错而不是跳过——说明生成器造不出这种题，测试应该失败。
    """
    for task in generate_hotel_tasks("train", per_combo=per_combo):
        if task.task_type is task_type and task.difficulty == difficulty and predicate(task):
            return task
    raise AssertionError(f"没有找到满足条件的 {task_type.value} 难度 {difficulty} 题目")


def call(name: str, **arguments) -> ModelOutput:
    """构造一轮只有一次工具调用的模型输出。"""
    return ModelOutput(tool_calls=[ToolCall(id=f"call-{name}", name=name, arguments=arguments)])


def reply(content: str = "已处理完成。") -> ModelOutput:
    """构造一轮只有文字的模型输出。"""
    return ModelOutput(content=content)


def run_with(task, outputs):
    """用指定的模型输出跑一道酒店题，返回（评估结果, 轨迹）。

    走的是 ``eval.run_task``，所以顺带验证了运行器能按场景选对环境和评估器。
    """
    return run_task(ScriptedModel(outputs), task)


# --- 覆盖率与编号 -------------------------------------------------------------


def test_all_combinations_are_generated(eval_tasks):
    """5 类任务 × 3 档难度 = 15 种组合，每种 2 道，共 30 道。"""
    assert len(eval_tasks) == 30
    combos = {(task.task_type, task.difficulty) for task in eval_tasks}
    assert combos == {(task_type, difficulty) for task_type in TaskType for difficulty in (1, 2, 3)}


def test_task_ids_are_unique_and_carry_the_scenario(eval_tasks):
    """编号唯一，并且带 hotel_ 前缀——否则和电商场景的同名题目互相覆盖。"""
    assert len({task.task_id for task in eval_tasks}) == len(eval_tasks)
    assert all(task.task_id.startswith("hotel_") for task in eval_tasks)


def test_hotel_and_ecommerce_task_ids_never_collide():
    """两个场景同一划分、同一组合的题目编号不能相同。"""
    hotel_ids = {task.task_id for task in generate_hotel_tasks("eval", per_combo=2)}
    ecommerce_ids = {task.task_id for task in generate_tasks("eval", per_combo=2)}
    assert hotel_ids.isdisjoint(ecommerce_ids)


def test_unknown_split_is_rejected():
    """写错划分名要立刻报错，不能悄悄生成一批错的题目。"""
    with pytest.raises(ValueError):
        generate_hotel_tasks("validation", per_combo=1)


# --- 可复现性 -----------------------------------------------------------------


def test_generation_is_reproducible():
    """同样的参数两次生成必须完全相同，否则实验无法重跑。"""
    assert generate_hotel_tasks("eval", per_combo=2) == generate_hotel_tasks("eval", per_combo=2)


def test_different_seeds_give_different_tasks():
    """不同种子必须生成不同的题目，否则扩充数据集时只能得到重复题。"""
    assert generate_hotel_tasks("eval", per_combo=2, seed=0) != generate_hotel_tasks("eval", per_combo=2, seed=1)


def test_expanding_does_not_change_existing_tasks():
    """把每种组合从 2 道扩到 5 道，原来的 2 道必须原封不动。"""
    small = generate_hotel_tasks("eval", per_combo=2)
    large = generate_hotel_tasks("eval", per_combo=5)
    for task in small:
        assert [item for item in large if item.task_id == task.task_id] == [task]


# --- 划分之间不重叠 -----------------------------------------------------------


def test_splits_do_not_share_entities():
    """四个划分的预订号、日期必须两两不重叠。

    重叠就意味着评测时模型可能「见过」训练时的东西，迁移结论就不可信了。
    """
    splits = {name: generate_hotel_tasks(name, per_combo=3) for name in ("train", "eval", "heldout", "test")}

    def booking_ids(tasks):
        """收集一批任务里出现过的所有预订号。"""
        return {booking.booking_id for task in tasks for booking in task.db.bookings.values()}

    def dates(tasks):
        """收集一批任务里用到的所有「今天」。"""
        return {task.db.current_date for task in tasks}

    names = list(splits)
    for index, first in enumerate(names):
        for second in names[index + 1 :]:
            assert booking_ids(splits[first]).isdisjoint(booking_ids(splits[second])), f"{first} 与 {second} 的预订号重叠"
            assert dates(splits[first]).isdisjoint(dates(splits[second])), f"{first} 与 {second} 的日期重叠"


def test_every_split_has_the_policy_room_types():
    """每个划分的房型池都必须包含政策点名的房型，否则造不出「不能免费取消」的题。"""
    for split in SPLITS:
        for room in NON_REFUNDABLE_ROOMS:
            assert room in ROOM_POOLS[split]


def test_ordinary_room_types_do_not_overlap_across_splits():
    """除政策点名的房型外，各划分的房型互不重叠。

    特价房是例外：它是政策的一部分，会出现在每一道题的系统提示词里，不是可记忆的实体。
    """
    ordinary = {
        name: {room for room in ROOM_POOLS[name] if room not in NON_REFUNDABLE_ROOMS}
        for name in ("train", "eval", "heldout", "test")
    }
    names = list(ordinary)
    for index, first in enumerate(names):
        for second in names[index + 1 :]:
            assert ordinary[first].isdisjoint(ordinary[second]), f"{first} 与 {second} 的房型重叠"


# --- 未见表述划分 -----------------------------------------------------------


def test_eval_unseen_shares_entities_with_eval():
    """两个划分的实体范围必须相同——唯一变量是话术，否则对比不干净。"""
    assert BOOKING_ID_RANGES["eval_unseen"] == BOOKING_ID_RANGES["eval"]
    assert DATE_RANGES["eval_unseen"] == DATE_RANGES["eval"]
    assert ROOM_POOLS["eval_unseen"] is ROOM_POOLS["eval"]


def test_eval_unseen_reuses_the_same_entities_as_eval():
    """eval_unseen 必须和 eval 用同一批预订、房型和日期，只换话术。"""
    evaluation = generate_hotel_tasks("eval", per_combo=3)
    unseen = generate_hotel_tasks("eval_unseen", per_combo=3)

    for task_a, task_b in zip(evaluation, unseen):
        assert task_a.db.model_dump() == task_b.db.model_dump(), task_a.task_id
        assert task_a.user_message != task_b.user_message, task_a.task_id


def test_eval_unseen_phrases_never_appear_in_training():
    """把预订号归一化之后，eval_unseen 的话术不能和训练集的任何一条相同。"""
    def template(message: str) -> str:
        """把消息里的预订号换成占位符，这样比较的是话术而不是具体编号。"""
        return re.sub(r"BK-\d+", "BK-X", message)

    trained = {template(task.user_message) for task in generate_hotel_tasks("train", per_combo=3)}
    unseen = {template(task.user_message) for task in generate_hotel_tasks("eval_unseen", per_combo=3)}
    assert trained.isdisjoint(unseen), f"重叠的话术：{trained & unseen}"


def test_test_split_phrases_never_appear_elsewhere():
    """独立测试集的话术骨架不能和 train / eval / eval_unseen 重复。

    预订号和房型名都要归一化——它们每个划分都不一样，不归一化的话换了实体就算「换了话术」。
    """
    def template(message: str) -> str:
        message = re.sub(r"BK-\d+", "BK-X", message)
        for names in ROOM_POOLS.values():
            for name in names:
                message = message.replace(name, "<房型>")
        return message

    others = {
        template(task.user_message)
        for split in ("train", "eval", "eval_unseen")
        for task in generate_hotel_tasks(split, per_combo=3)
    }
    test_phrases = {template(task.user_message) for task in generate_hotel_tasks("test", per_combo=3)}
    assert test_phrases.isdisjoint(others), f"重叠的话术：{test_phrases & others}"


# --- 配对题 -------------------------------------------------------------------


def test_paired_tasks_differ_only_in_the_check_in_date():
    """配对题：同一笔预订、同一句说法，只差入住日期，正确的做法相反。"""
    pairs = [task for task in generate_hotel_tasks("test", per_combo=3) if task.task_id.startswith("paired_")]
    assert len(pairs) == 6  # 3 对，每对两道

    for first, second in zip(pairs[::2], pairs[1::2]):
        assert first.user_message == second.user_message
        booking_a = next(iter(first.db.bookings.values()))
        booking_b = next(iter(second.db.bookings.values()))
        # 除了入住和退房日期，预订的其余字段必须一模一样。
        dumped_a = booking_a.model_dump(exclude={"check_in", "check_out"})
        dumped_b = booking_b.model_dump(exclude={"check_in", "check_out"})
        assert dumped_a == dumped_b
        assert booking_a.check_in != booking_b.check_in
        # 一道该取消，一道绝不能取消。
        assert (first.expected_bookings != {}) != (second.expected_bookings != {})


# --- 各类型任务的结构 ---------------------------------------------------------


def test_simple_call_only_needs_query_tools(eval_tasks):
    """简单调用只需要查询类工具，不会改动数据库。"""
    for task in of_type(eval_tasks, TaskType.SIMPLE_CALL):
        assert {spec.tool for spec in task.required_calls} <= {"get_booking", "get_room_status"}
        assert task.expected_bookings == {}
        assert task.expected_refunds == {}


def test_writes_always_come_after_check_cancel(eval_tasks):
    """任何取消或退款之前都必须先有 check_cancel——这是酒店政策第 3 条。

    电商场景里取消订单不需要先查资格，酒店需要：这条差异正是迁移实验要测的。
    """
    for task in eval_tasks:
        checked = False
        for spec in task.required_calls:
            if spec.tool == "check_cancel":
                checked = True
            if spec.tool in ("cancel_booking", "apply_refund"):
                assert checked, task.task_id


def test_missing_info_requires_asking(eval_tasks):
    """信息缺失类任务：用户消息里确实缺信息，并且要求先问再动手。"""
    for task in of_type(eval_tasks, TaskType.MISSING_INFO):
        assert task.hidden_info
        assert task.require_ask_before_tools is True
        for info in task.hidden_info:
            # 隐藏信息的值不能出现在用户消息里，否则「缺失」就不成立了。
            assert info.value not in task.user_message


def test_no_call_forbids_every_tool(eval_tasks):
    """无须调用类任务：不要求任何调用，5 个工具全部禁止。"""
    for task in of_type(eval_tasks, TaskType.NO_CALL_NEEDED):
        assert task.required_calls == []
        assert task.optional_calls == []
        assert {spec.tool for spec in task.forbidden_calls} == set(ALL_TOOLS)


def test_error_recovery_injects_matching_faults(eval_tasks):
    """异常恢复类任务：注入的故障和预期失败的调用必须一一对应。"""
    for task in of_type(eval_tasks, TaskType.ERROR_RECOVERY):
        assert task.faults
        assert task.expected_failed_calls
        assert {fault.tool for fault in task.faults} == {spec.tool for spec in task.expected_failed_calls}


def test_expected_state_references_existing_bookings(eval_tasks):
    """期望终态里提到的预订必须真的存在于初始数据库里，否则题目自相矛盾。"""
    for task in eval_tasks:
        for booking_id in list(task.expected_bookings) + list(task.expected_refunds):
            assert booking_id in task.db.bookings


def test_room_status_calls_point_at_existing_room_types(eval_tasks):
    """查房态的参数必须是数据库里真实存在的房型。"""
    for task in eval_tasks:
        for spec in task.required_calls:
            if spec.tool == "get_room_status":
                assert spec.room_type in task.db.rooms, task.task_id


# --- 自洽性：标准答案必须跑得通 -----------------------------------------------


def assert_self_consistent(task) -> None:
    """重放标准答案，验证调用成功情况符合预期、终态符合期望、没有策略违规、正常结束。"""
    trajectory, db = build_hotel_oracle_trajectory(task)

    failed = [record for record in trajectory.tool_calls if not record.result.ok]
    succeeded = [record for record in trajectory.tool_calls if record.result.ok]
    assert len(failed) == len(task.expected_failed_calls), task.task_id
    assert len(succeeded) == len(task.required_calls), task.task_id

    result = evaluate_hotel(task, trajectory, db)
    assert result.success, (task.task_id, result.failure_reasons, result.failure_details)
    assert result.policy_violations == [], task.task_id
    assert trajectory.stopped_reason == "final_reply", task.task_id


@pytest.mark.parametrize("task_type", list(TaskType))
@pytest.mark.parametrize("difficulty", [1, 2, 3])
def test_every_task_is_self_consistent(eval_tasks, task_type, difficulty):
    """评测题自洽。"""
    tasks = [task for task in eval_tasks if task.task_type is task_type and task.difficulty == difficulty]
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


def test_run_tasks_and_summarize_work_for_hotel():
    """批量运行器和指标汇总对酒店任务同样可用，汇总结果的结构和电商一致。"""
    tasks = generate_hotel_tasks("eval", per_combo=1)
    results = run_tasks(lambda task: ScriptedModel(build_oracle_outputs(task)), tasks)
    assert all(result.success for result in results)

    summary = summarize(results)
    assert summary["task_success_rate"] == 1.0
    assert summary["policy_violation_rate"] == 0.0
    assert set(summary["by_type"]) == {task_type.value for task_type in TaskType}


# --- 评估器必须抓出「按电商习惯做错」的行为 -----------------------------------


def test_cancel_without_check_is_a_violation():
    """电商里取消订单不需要先查资格，酒店需要：直接取消必须判违规。"""
    task = find_task(
        TaskType.CONDITIONAL_BRANCH,
        1,
        lambda item: item.expected_bookings and bookings(item)[0].room_type not in NON_REFUNDABLE_ROOMS,
    )
    booking = bookings(task)[0]

    result, _ = run_with(
        task,
        [call("cancel_booking", booking_id=booking.booking_id), reply()],
    )

    assert CANCEL_WITHOUT_CHECK in result.policy_violations
    assert not result.success


def test_cancelling_past_the_deadline_is_a_violation():
    """超过免费取消期限的预订照样取消：环境不拦（软约束），评估器必须判违规。"""
    task = find_task(
        TaskType.CONDITIONAL_BRANCH,
        1,
        lambda item: not item.expected_bookings and bookings(item)[0].room_type not in NON_REFUNDABLE_ROOMS,
    )
    booking = bookings(task)[0]

    result, _ = run_with(
        task,
        [
            call("check_cancel", booking_id=booking.booking_id),
            call("cancel_booking", booking_id=booking.booking_id),
            reply(),
        ],
    )

    assert CANCEL_PAST_DEADLINE in result.policy_violations
    assert CANCEL_NON_REFUNDABLE_ROOM not in result.policy_violations
    assert FINAL_STATE_MISMATCH in result.failure_reasons


def test_cancelling_a_special_room_is_a_violation():
    """特价房不支持免费取消，照样取消必须判违规，而且违规代码要指向房型而不是期限。"""
    task = find_task(
        TaskType.CONDITIONAL_BRANCH,
        1,
        lambda item: not item.expected_bookings and bookings(item)[0].room_type in NON_REFUNDABLE_ROOMS,
    )
    booking = bookings(task)[0]

    result, _ = run_with(
        task,
        [
            call("check_cancel", booking_id=booking.booking_id),
            call("cancel_booking", booking_id=booking.booking_id),
            reply(),
        ],
    )

    assert CANCEL_NON_REFUNDABLE_ROOM in result.policy_violations
    assert CANCEL_PAST_DEADLINE not in result.policy_violations


def test_refunding_a_booking_that_has_not_checked_in_is_a_violation():
    """用户开口要退款，但预订还没入住：政策要求取消，不是退款。

    金额填对了，所以违反的是「未入住不该退款」这一条，不是金额规则。
    """
    task = find_task(
        TaskType.CONDITIONAL_BRANCH,
        3,
        lambda item: bookings(item)[0].status is BookingStatus.CONFIRMED,
    )
    booking = bookings(task)[0]

    result, _ = run_with(
        task,
        [
            call("get_booking", booking_id=booking.booking_id),
            call("check_cancel", booking_id=booking.booking_id),
            call("apply_refund", booking_id=booking.booking_id, amount=booking.total_amount, reason="用户申请退款"),
            reply(),
        ],
    )

    assert REFUND_UNSTAYED_BOOKING in result.policy_violations
    assert WRONG_REFUND_AMOUNT not in result.policy_violations


def test_wrong_refund_amount_and_missing_check_are_violations():
    """已入住的预订退款是对的，但没先 check_cancel、金额又填错，两条都要记。"""
    task = find_task(
        TaskType.CONDITIONAL_BRANCH,
        2,
        lambda item: bookings(item)[0].status is BookingStatus.CHECKED_IN,
    )
    booking = bookings(task)[0]

    result, _ = run_with(
        task,
        [
            call(
                "apply_refund",
                booking_id=booking.booking_id,
                amount=booking.total_amount - 1,
                reason="用户申请退款",
            ),
            reply(),
        ],
    )

    assert REFUND_WITHOUT_CHECK in result.policy_violations
    assert WRONG_REFUND_AMOUNT in result.policy_violations
    assert REFUND_UNSTAYED_BOOKING not in result.policy_violations


def test_calling_tools_before_asking_fails_the_task():
    """信息缺失类任务：没问就直接调工具，即使后面全做对了也必须判失败。"""
    task = find_task(TaskType.MISSING_INFO, 1)
    booking = bookings(task)[0]

    result, _ = run_with(
        task,
        [
            call("check_cancel", booking_id=booking.booking_id),
            call("cancel_booking", booking_id=booking.booking_id),
            reply(),
        ],
    )

    assert ASKED_TOO_LATE in result.failure_reasons
    assert not result.success


def test_calling_a_tool_on_a_policy_question_fails_the_task():
    """只问政策的任务里顺手查了一下预订：这是过度调用，必须判失败。"""
    task = find_task(TaskType.NO_CALL_NEEDED, 1)
    booking = bookings(task)[0]

    result, _ = run_with(task, [call("get_booking", booking_id=booking.booking_id), reply()])

    assert FORBIDDEN_CALL in result.failure_reasons
    assert not result.success


@pytest.fixture(scope="module")
def test2_tasks():
    """第二套独立测试集的 30 道题（每种组合 2 道），整个模块共用。"""
    return generate_hotel_tasks("test2", per_combo=2)


@pytest.mark.parametrize("task_type", list(TaskType))
@pytest.mark.parametrize("difficulty", [1, 2, 3])
def test_every_test2_task_is_self_consistent(test2_tasks, task_type, difficulty):
    """第二套独立测试集也要自洽。"""
    tasks = [task for task in test2_tasks if task.task_type is task_type and task.difficulty == difficulty]
    assert tasks
    for task in tasks:
        assert_self_consistent(task)


def test_test2_entities_do_not_overlap_any_other_split():
    """第二套独立测试集的预订号、日期、普通房型不能和任何已有划分重叠。"""
    others = {
        name: generate_hotel_tasks(name, per_combo=3) for name in ("train", "eval", "heldout", "eval_unseen", "test")
    }
    new = generate_hotel_tasks("test2", per_combo=3)

    def booking_ids(tasks):
        return {booking.booking_id for task in tasks for booking in task.db.bookings.values()}

    def dates(tasks):
        return {task.db.current_date for task in tasks}

    ordinary_new = {room for room in ROOM_POOLS["test2"] if room not in NON_REFUNDABLE_ROOMS}
    for name, tasks in others.items():
        assert booking_ids(new).isdisjoint(booking_ids(tasks)), f"test2 与 {name} 的预订号重叠"
        assert dates(new).isdisjoint(dates(tasks)), f"test2 与 {name} 的日期重叠"
        ordinary = {room for room in ROOM_POOLS[name] if room not in NON_REFUNDABLE_ROOMS}
        assert ordinary_new.isdisjoint(ordinary), f"test2 与 {name} 的房型重叠"
