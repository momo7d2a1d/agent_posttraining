"""数据构建测试：验证三份数据的正确性。

最关键的两条：

1. SFT 的每条轨迹必须成功——训练数据里不能有错误示范；
2. DPO 的每个偏好对里，chosen 是成功轨迹上的动作，rejected 换上去之后评估结果必须更差。

第 2 条用「模拟」来验证：把某一轮换成错误动作，后面继续按标准答案做，
然后看评估结果。注意「更差」不等于「失败」——重复调用只是浪费，任务照样能完成，
但重复调用数会变多。
"""

import json

import pytest

from datagen import build_chosen_sft, build_dpo, build_mixed_sft, build_sft, simulate_with_action
from datagen.negatives import HARD_NEGATIVES
from eval import TaskResult, evaluate, evaluate_hotel
from hotel import HOTEL_TOOLS, build_hotel_oracle_trajectory, generate_hotel_tasks
from sandbox import ECOMMERCE_TOOLS, Sandbox
from tasks import generate_tasks
from tasks.oracle import build_oracle_trajectory


@pytest.fixture(scope="module")
def tasks():
    """30 道训练题（每种组合 2 道），整个模块共用。"""
    return generate_tasks("train", per_combo=2)


@pytest.fixture(scope="module")
def hotel_tasks():
    """15 道酒店训练题（每种组合 1 道），整个模块共用。"""
    return generate_hotel_tasks("train", per_combo=1)


def _is_worse(rejected: TaskResult, chosen: TaskResult) -> bool:
    """负样本的评估结果是否比正确动作差。

    更差指三种情况之一：任务失败了、调用更浪费了、违反政策了。
    """
    if chosen.success and not rejected.success:
        return True
    return (
        rejected.irrelevant_calls > chosen.irrelevant_calls
        or rejected.redundant_calls > chosen.redundant_calls
        or len(rejected.policy_violations) > len(chosen.policy_violations)
    )


def _task_of(tasks, task_id):
    """按编号找任务。"""
    return next(task for task in tasks if task.task_id == task_id)


def test_sft_trajectories_all_succeed(tasks):
    """SFT 数据的每条轨迹，用评估器跑一遍必须成功。"""
    for record in build_sft(tasks):
        task = _task_of(tasks, record["task_id"])
        trajectory, db = build_oracle_trajectory(task)
        result = evaluate(task, trajectory, db)
        assert result.success, f"{task.task_id}: {result.failure_details}"


def test_hotel_sft_trajectories_all_succeed(hotel_tasks):
    """酒店 SFT 数据的每条轨迹，用酒店评估器跑一遍必须成功且没有策略违规。"""
    for record in build_sft(hotel_tasks):
        task = _task_of(hotel_tasks, record["task_id"])
        trajectory, db = build_hotel_oracle_trajectory(task)
        result = evaluate_hotel(task, trajectory, db)
        assert result.success, f"{task.task_id}: {result.failure_details}"
        assert result.policy_violations == [], task.task_id


def test_mixed_sft_records_carry_their_own_tools(tasks, hotel_tasks):
    """混合数据里电商样本带电商工具、酒店样本带酒店工具。

    训练脚本不能再从全局取一份工具说明，否则酒店样本会带着电商的工具去训练。
    """
    hotel_names = {spec.name for spec in HOTEL_TOOLS}
    ecommerce_names = {spec.name for spec in ECOMMERCE_TOOLS}
    for record in build_sft(tasks + hotel_tasks):
        is_hotel = record["task_id"].startswith("hotel_")
        names = {tool["function"]["name"] for tool in record["tools"]}
        assert names == (hotel_names if is_hotel else ecommerce_names), record["task_id"]
        assert record["messages"][0]["content"].startswith("你是酒店" if is_hotel else "你是电商")


def test_mixed_sft_keeps_reused_records_untouched(hotel_tasks):
    """复用现成的电商数据时，它在混合数据里必须原封不动，后面只多出酒店样本。

    剂量反应实验要求各组之间只差「酒店题数量」这一个变量，电商部分一旦被重新生成，
    模型变好变坏就说不清是酒店题的作用还是电商数据换了。
    """
    ecommerce = [{"task_id": "simple_call_d1_train_0000", "messages": [{"role": "user", "content": "旧数据"}]}]

    mixed = build_mixed_sft(ecommerce, hotel_tasks)

    assert mixed[: len(ecommerce)] == ecommerce
    assert [record["task_id"] for record in mixed[len(ecommerce) :]] == [task.task_id for task in hotel_tasks]


def test_hard_negatives_make_the_result_worse(tasks):
    """每个困难负样本换上去之后，评估结果必须比正确动作差。"""
    pairs = build_dpo(tasks, "hard")
    assert pairs
    for pair in pairs:
        task = _task_of(tasks, pair["task_id"])
        chosen_trajectory, chosen_db = build_oracle_trajectory(task)
        chosen_result = evaluate(task, chosen_trajectory, chosen_db)
        rejected_result, _ = simulate_with_action(task, pair["turn"], pair["rejected"][0])
        assert _is_worse(rejected_result, chosen_result), (
            f"{pair['task_id']} 第 {pair['turn']} 轮 {pair['negative_type']} 没有让结果变差：{rejected_result}"
        )


def test_random_negatives_make_the_result_worse(tasks):
    """随机负样本同理。"""
    pairs = build_dpo(tasks, "random")
    assert pairs
    for pair in pairs:
        task = _task_of(tasks, pair["task_id"])
        chosen_trajectory, chosen_db = build_oracle_trajectory(task)
        chosen_result = evaluate(task, chosen_trajectory, chosen_db)
        rejected_result, _ = simulate_with_action(task, pair["turn"], pair["rejected"][0])
        assert _is_worse(rejected_result, chosen_result), f"{pair['task_id']} 第 {pair['turn']} 轮"


def test_every_negative_type_appears(tasks):
    """8 类负样本都要有样本，否则某一类错误就没被覆盖到。"""
    types = {pair["negative_type"] for pair in build_dpo(tasks, "hard")}
    assert types == set(HARD_NEGATIVES)


def test_pairs_share_the_same_prompt(tasks):
    """偏好对的两个动作必须对应同一个局面。"""
    for pair in build_dpo(tasks, "hard"):
        assert pair["prompt"][-1]["role"] in ("user", "tool")
        assert pair["chosen"][0]["role"] == "assistant"
        assert pair["rejected"][0]["role"] == "assistant"
        assert pair["chosen"][0] != pair["rejected"][0]


def test_build_is_deterministic(tasks):
    """同样的参数两次构建必须完全相同，否则训练数据无法复现。"""
    assert build_dpo(tasks, "random", seed=0) == build_dpo(tasks, "random", seed=0)
    assert build_sft(tasks) == build_sft(tasks)


def test_records_survive_json_round_trip(tasks):
    """数据要能存成 JSON 再读回来。"""
    for record in build_sft(tasks)[:3] + build_dpo(tasks, "hard")[:3]:
        assert json.loads(json.dumps(record, ensure_ascii=False)) == record


def test_chosen_sft_matches_the_dpo_decision_points(tasks):
    """只用正例的 SFT 数据：样本数和 DPO 偏好对一样，每条是「之前的消息 + 正确动作」。

    样本数一样，更新次数和正例曝光量才和 DPO 对齐，「多训练」和「引入负例」才能分开。
    """
    pairs = build_dpo(tasks, "hard")
    tools = Sandbox(tasks[0].db, tasks[0].policy).tool_schemas()
    records = build_chosen_sft(pairs, tools)

    assert len(records) == len(pairs)
    for record, pair in zip(records, pairs):
        assert record["messages"] == pair["prompt"] + pair["chosen"]
        assert record["tools"] == tools
    # 一个决策点一条：编号带轮次，同一题的不同轮次不会撞在一起。
    assert len({record["task_id"] for record in records}) == len({f"{p['task_id']}#turn{p['turn']}" for p in pairs})
