"""从公开汇总和训练日志复核报告 4.8，不加载模型，也不推测缺失批次的奖励。"""

import argparse
import json
from collections import Counter
from math import isclose
from pathlib import Path

SUCCESS = "task_success_rate"
VIOLATION = "policy_violation_rate"


def count(metrics, key=SUCCESS):
    raw = metrics["n_tasks"] * metrics[key]
    value = round(raw)
    if not isclose(raw, value, abs_tol=1e-7) or not 0 <= value <= metrics["n_tasks"]:
        raise ValueError(f"{key} 不能还原为题数，得到 {raw}")
    return value


def evaluate_file(path, scenario, split):
    metrics = json.loads(path.read_text(encoding="utf-8"))
    size = 340 if split == "test2" else 150
    if (metrics["scenario"], metrics["split"], metrics["n_tasks"], metrics["seed"]) != (scenario, split, size, 0):
        raise ValueError(f"{path} 场景、划分、题数或评测种子不符")
    for axis in ("by_type", "by_difficulty"):
        groups = metrics[axis].values()
        if sum(g["n_tasks"] for g in groups) != size:
            raise ValueError(f"{path} {axis} 题数不符")
        for key in (SUCCESS, VIOLATION):
            if sum(count(g, key) for g in groups) != count(metrics, key):
                raise ValueError(f"{path} {axis} 的 {key} 加总不符")
    return metrics


def train_summary(path, group_size, samples, batches, grpo):
    """旧日志只写已更新批次，缺号只标记未记录。新日志区分空批与实际更新。"""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    indices = [row["update"] for row in rows]
    if not rows or indices != sorted(set(indices)) or indices[0] < 1 or indices[-1] > batches:
        raise ValueError(f"{path} 批次编号异常")
    steps = groups = trajectories = 0
    for row in rows:
        used = row["used_trajectories"]
        active, remainder = divmod(used, samples if grpo else 1)
        if row["groups"] != group_size or remainder or not 0 <= active <= group_size:
            raise ValueError(f"{path} 使用组数不符")
        if grpo and row.get("mixed_groups", active) != active:
            raise ValueError(f"{path} 混合组数不符")
        if row.get("did_step", True) != (used > 0):
            raise ValueError(f"{path} 优化器记录不符")
        steps += int(used > 0)
        groups += active
        trajectories += used
        if row.get("optimizer_step", steps) != steps:
            raise ValueError(f"{path} 累积步数不符")
    missing = sorted(set(range(1, batches + 1)) - set(indices))
    return steps, groups, trajectories, missing


def audit_supervision(root):
    """逐行验证正例与偏好对的一致性，计算监督的动作次数，不假设分词器。"""
    points = set()
    rows = actions = text_actions = chosen_text = 0
    with (root / "dpo_hard_train.jsonl").open(encoding="utf-8") as pairs, (
        root / "sft_chosen_train.jsonl"
    ).open(encoding="utf-8") as examples:
        for left, right in zip(pairs, examples, strict=True):
            pair, example = json.loads(left), json.loads(right)
            rows += 1
            key = f"{pair['task_id']}#turn{pair['turn']}"
            chosen = pair["chosen"]
            if len(chosen) != 1 or chosen[0]["role"] != "assistant":
                raise ValueError(f"第 {rows} 行正例不是单个动作")
            if example["task_id"] != key or pair["prompt"] + chosen != example["messages"]:
                raise ValueError(f"第 {rows} 行决策点或上下文不匹配")
            points.add(key)
            chosen_text += int(not chosen[0].get("tool_calls"))
            for message in example["messages"]:
                if message["role"] == "assistant":
                    actions += 1
                    text_actions += int(not message.get("tool_calls"))
    if not rows:
        raise ValueError("训练记录为空")
    print(f"决策点 {len(points)}，记录 {rows}，全轮/末动作 {actions}/{rows}，"
          f"其中无工具调用的回复 {text_actions}/{chosen_text}")
    return len(points), rows, actions, text_actions, chosen_text


def audit(root):
    for name in ("feasibility", "g2_feasibility", "g2_feasibility_t12", "g3_feasibility"):
        data = json.loads((root / f"v2_{name}/metrics.json").read_text(encoding="utf-8"))
        rewards = list(data["by_task"].values())
        if len(rewards) != data["tasks"] or any(len(r) != 4 or set(r) - {0, 1} for r in rewards):
            raise ValueError(f"{name} 组大小或奖励异常")
        hist = Counter(map(sum, rewards))
        mixed = len(rewards) - hist[0] - hist[4]
        if mixed != data["mixed_groups"] or not isclose(sum(map(sum, rewards)) / (4 * len(rewards)), data["reward_mean"]):
            raise ValueError(f"{name} 奖励统计不符")
        print(name, "组内成功 0~4 次", [hist[i] for i in range(5)], f"混合 {mixed}/{len(rewards)}", data["decision"])

    print("运行              酒店通过  酒店违规  精确金额  其余酒店  电商通过  电商违规")
    for name in ("g1", "g2", "g3", "g5", "g6", "g5lr4_s0", "g5lr4_s1", "g6lr4_s0", "g6lr4_s1", "test2_g3"):
        split = "test2" if name.startswith("test2") else "eval"
        hotel = evaluate_file(root / f"v2_{name}_hotel/metrics.json", "hotel", split)
        ecom = evaluate_file(root / f"v2_{name}_ecom/metrics.json", "ecommerce", split)
        n = hotel["n_tasks"]
        exact = hotel["by_policy"]["exact_amount"]
        k = exact["n_tasks"]
        other = count(hotel) - count(exact)
        if not 0 <= other <= n - k:
            raise ValueError(f"{name} 金额子组无法与总数对齐")
        print(f"{name:16} {count(hotel):3}/{n}   {count(hotel, VIOLATION):3}/{n}   "
              f"{count(exact):2}/{k}    {other:3}/{n-k}   {count(ecom):3}/{n}   {count(ecom, VIOLATION):3}/{n}")

    print("训练日志                实际步数  有效组数  使用轨迹  未记录的批次")
    for name in ("grpo_sanity", "g5_train", "g6_train", "g5lr4_train_s0", "g5lr4_train_s1", "g6lr4_train_s0", "g6lr4_train_s1"):
        sanity = name == "grpo_sanity"
        result = train_summary(root / f"v2_{name}.jsonl", 4 if sanity else 20, 4, 5 if sanity else 6, not name.startswith("g6"))
        print(f"{name:23} {result[0]:4} {result[1]:9} {result[2]:9}   {result[3]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--data", type=Path, help="可选，复核重新生成的偏好对与正例 SFT 数据")
    args = parser.parse_args()
    audit(args.reports)
    if args.data:
        audit_supervision(args.data)
