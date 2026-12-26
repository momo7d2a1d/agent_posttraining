"""在线多轮 GRPO：同一道题采多条轨迹，用组内相对奖励做一次策略更新。

这是扩展计划第三段的「低成本验证」：先跑几次更新，确认四件事——

1. 更新前新旧概率比接近 1（策略还没变）；
2. 优势方向正确（奖励高的轨迹被推高）；
3. 梯度有限；
4. 更新后比值朝优势方向移动。

确认无误再谈扩训。全对或全错的组没有组内差异，跳过并计数。

    python train/grpo.py --model-path $MODEL \
      --sft-adapter checkpoints/sft_seed0/epoch3 checkpoints/chosen_seed0/epoch1 checkpoints/v2_g2_s0/epoch3 \
      --tasks-from reports/v2_g2_feasibility_t12/metrics.json --select mixed \
      --temperature 1.2 --samples 4 --updates 5 --groups-per-update 4 \
      --device cuda --dtype bfloat16

``--sft-adapter`` 给的是起点策略：按顺序合并进基础模型，再挂一个新的 LoRA 来更新。

``--mode`` 选更新规则：``grpo`` 用组内相对优势做策略更新，``filtered`` 每组随机挑一条成功轨迹做 SFT。
两臂共用计划采样预算，实际更新数与可用组数可能不同。每批都写一条记录，包括跳过的批次。
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

# 直接运行脚本时，Python 只把 train/ 放进模块搜索路径，这里把项目根目录补上。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from eval.feasibility import binary_reward, filter_tasks, select_task_ids


def compute_advantages(rewards: list[int]) -> list[float] | None:
    """组内相对优势：减去均值、再除以标准差。

    Returns:
        每条轨迹的优势；全对或全错（没有组内差异）时返回 None，这一组要跳过。
    """
    if len(rewards) < 2 or len(set(rewards)) == 1:
        return None
    mean = sum(rewards) / len(rewards)
    variance = sum((reward - mean) ** 2 for reward in rewards) / len(rewards)
    std = variance ** 0.5
    return [(reward - mean) / std for reward in rewards]


def token_logprobs(model, prompt_ids: list[int], generated_ids: list[int], device, temperature: float = 1.0) -> torch.Tensor:
    """当前策略给 ``generated_ids`` 里每个 token 的对数概率。

    预测第 t 个 token 用的是第 t-1 个位置的 logits，所以从 prompt 的最后一个位置开始取。
    """
    if not temperature > 0:
        raise ValueError("温度必须大于零")
    ids = torch.tensor([prompt_ids + generated_ids], device=device)
    logits = model(input_ids=ids).logits
    start = len(prompt_ids) - 1
    window = logits[0, start : start + len(generated_ids), :].float()
    targets = torch.tensor(generated_ids, device=device).unsqueeze(1)
    return torch.log_softmax(window / temperature, dim=-1).gather(1, targets).squeeze(1)


def policy_logprobs(model, turn: dict, device) -> torch.Tensor:
    """新旧策略都按采样温度计算。筛选 SFT 的 NLL 始终使用原始 logits。"""
    return token_logprobs(model, turn["prompt_ids"], turn["generated_ids"], device, turn.get("temperature", 1.0))


def turn_loss(model, turn: dict, advantage: float, device) -> torch.Tensor:
    """一轮生成的损失：优势乘以「更新后概率 / 采样时概率」，对这一轮的 token 求和。

    调用方必须**算完一轮就立刻反向传播**。一条轨迹的几轮不能先加起来再反向传播——
    那样几轮的计算图会同时留在显存里，单轮就要 25 GB 左右，叠起来第一次实测就 OOM。

    没做裁剪也没加 KL——先验证最小版本能跑通，裁剪和 KL 是扩训前再定的事。
    """
    new = policy_logprobs(model, turn, device)
    old = torch.tensor(turn["logprobs"], dtype=new.dtype, device=device)
    return (-advantage * torch.exp(new - old)).sum()


@torch.no_grad()
def reference_logprobs(model, turn: dict, device) -> list[float]:
    """用和更新时同一条前向路径，重算采样那一刻每个生成 token 的对数概率。

    采样时 ``generate`` 用 KV 缓存算 logits，和「整段重新前向」在 bf16 下有细微差别；
    分布又很尖，单个 token 的概率实测能差 20% 以上。直接拿它当重要性比值的分母，
    比值会被数值噪声主导——自检里更新前的比值均值是 1，但单个 token 在 0.78~1.27 之间。
    """
    return policy_logprobs(model, turn, device).tolist()


def turn_nll(model, turn: dict, device) -> torch.Tensor:
    """一轮生成的对数似然（按 token 求和，取负号就是 SFT 的损失）。

    「筛选成功轨迹做 SFT」那一臂用它：只学模型自己生成的 token，
    和 ``turn_loss`` 一样必须逐轮反向传播，否则几轮的计算图会同时留在显存里。
    """
    return -token_logprobs(model, turn["prompt_ids"], turn["generated_ids"], device).sum()


def token_count(turns: list[dict]) -> int:
    """一条轨迹里模型自己生成的 token 总数，用来把损失归一化。"""
    return sum(len(turn["generated_ids"]) for turn in turns)


@torch.no_grad()
def ratio_stats(model, turns: list[dict], device) -> dict:
    """更新前后概率比的统计，用来自检：策略没变时应该正好是 1。

    纯诊断，必须关掉梯度：否则每次前向都会留下一份计算图，几十条轨迹的图堆在显存里，
    第一次实测就把 31 GB 的卡撑爆了。
    """
    ratios = []
    for turn in turns:
        new = policy_logprobs(model, turn, device)
        old = torch.tensor(turn["logprobs"], dtype=new.dtype, device=device)
        ratios.append(torch.exp(new - old))
    if not ratios:
        return {"tokens": 0, "mean": 1.0, "min": 1.0, "max": 1.0}
    flat = torch.cat(ratios).detach()
    return {
        "tokens": int(flat.numel()),
        "mean": float(flat.mean()),
        "min": float(flat.min()),
        "max": float(flat.max()),
    }


def set_training(model, flag: bool) -> None:
    """逐模块设置 training 标志。

    和 ``train/sft.py`` 一样不调 ``model.train()``：transformers 5.27 的 ``train()`` 会去
    HuggingFace 下载激活算子，云端连不上时会报错或挂住。
    """
    for module in model.modules():
        module.training = flag


class RecordingModel:
    """包一层策略模型：每次调用记下真实输入 token、生成 token 和采样时的对数概率。"""

    def __init__(self, policy) -> None:
        self.policy = policy
        self.turns: list[dict] = []

    def __call__(self, messages: list[dict], tools: list[dict]):
        from model.qwen_format import parse_model_output

        prompt = self.policy.render_prompt(messages, tools)
        text, info = self.policy.sample_with_logprobs(prompt)
        output, malformed = parse_model_output(text, tools)
        self.policy.malformed_blocks += len(malformed)
        self.turns.append(info)
        return output


def main() -> None:
    parser = argparse.ArgumentParser(description="GRPO 小试：采样、算优势、更新、自检")
    parser.add_argument("--model-path", required=True, help="基础模型目录")
    parser.add_argument("--sft-adapter", nargs="+", default=None, help="起点策略：按顺序合并这些 adapter")
    parser.add_argument("--tasks-from", default=None, help="从哪次可行性试验的 metrics.json 里挑题")
    parser.add_argument("--select", default="mixed", choices=("all", "all_correct", "all_wrong", "mixed"))
    parser.add_argument("--only-check", action="store_true")
    parser.add_argument("--index-range", nargs=2, type=int, default=None, metavar=("LOW", "HIGH"))
    parser.add_argument("--scenario", default="hotel", choices=("ecommerce", "hotel"))
    parser.add_argument("--split", default="train")
    parser.add_argument("--per-combo", type=int, default=4)
    parser.add_argument("--samples", type=int, default=4, help="每道题采几条轨迹")
    parser.add_argument("--temperature", type=float, default=1.2)
    parser.add_argument("--updates", type=int, default=5, help="计划采样批次数，空批不执行优化器更新")
    parser.add_argument("--groups-per-update", type=int, default=4, help="每次更新用几道题")
    parser.add_argument("--learning-rate", type=float, default=1e-6, help="在线更新对学习率很敏感，默认给很小")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument(
        "--lora-dropout",
        type=float,
        default=0.0,
        help="在线更新的步子很小，dropout 只会给概率比加噪声，默认关掉",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument(
        "--mode",
        default="grpo",
        choices=("grpo", "filtered"),
        help="grpo：组内相对优势的策略更新；filtered：每组随机挑一条成功轨迹做 SFT",
    )
    parser.add_argument("--output", default=None, help="训练完把新的 LoRA adapter 存到这里")
    parser.add_argument(
        "--diagnostics",
        default="first",
        choices=("all", "first", "none"),
        help="更新前后的概率比什么时候算：第一次、每次、还是不算（正式跑建议 first）",
    )
    parser.add_argument("--out", default=None, help="把每次更新的自检数字写成 jsonl")
    args = parser.parse_args()
    if min(args.samples, args.updates, args.groups_per_update) < 1 or not args.temperature > 0:
        parser.error("样本数、批次数、每批组数和温度必须为正")
    if args.mode == "grpo" and args.samples < 2:
        parser.error("GRPO 每组至少需要两条轨迹")

    from peft import LoraConfig, PeftModel, get_peft_model

    from eval import run_task
    from hotel import generate_hotel_tasks
    from model.qwen import QwenModel
    from tasks import generate_tasks
    from train.sft import find_lora_targets

    generate = generate_hotel_tasks if args.scenario == "hotel" else generate_tasks
    tasks = generate(args.split, per_combo=args.per_combo, seed=args.seed)
    wanted = None
    if args.tasks_from:
        previous = json.loads(Path(args.tasks_from).read_text(encoding="utf-8"))["by_task"]
        wanted = select_task_ids(previous, args.select)
    tasks = filter_tasks(
        tasks,
        wanted_ids=wanted,
        only_check=args.only_check,
        index_range=tuple(args.index_range) if args.index_range else None,
    )
    print(f"用 {len(tasks)} 道题做在线更新，每题 {args.samples} 条，温度 {args.temperature}", flush=True)
    if not tasks:
        print("没有符合条件的题，退出。")
        return

    dtype = getattr(torch, args.dtype) if args.dtype else None
    policy = QwenModel(
        args.model_path,
        device=args.device,
        dtype=dtype,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        seed=args.seed,
    )
    for adapter in args.sft_adapter or []:
        policy.model = PeftModel.from_pretrained(policy.model, adapter).merge_and_unload()
    policy.model.to(args.device)
    targets = find_lora_targets(policy.model)
    print(f"LoRA 挂载 {len(targets)} 个线性层", flush=True)
    torch.manual_seed(args.seed)
    policy.model = get_peft_model(
        policy.model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=targets,
            task_type="CAUSAL_LM",
        ),
    )
    policy.model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        [param for param in policy.model.parameters() if param.requires_grad], lr=args.learning_rate
    )
    records: list[dict] = []
    skipped = 0
    used = 0
    cursor = 0
    optimizer_step = 0
    for update in range(1, args.updates + 1):
        started = time.perf_counter()
        # 顺序遍历并在末尾绕回，最后一批不丢题、不缩减计划采样数。
        batch = [tasks[(cursor + i) % len(tasks)] for i in range(args.groups_per_update)]
        cursor = (cursor + len(batch)) % len(tasks)
        groups = []
        set_training(policy.model, False)
        # 采样要 KV 缓存才快；更新时关掉省显存。两步是串行的，不会同时占。
        policy.model.config.use_cache = True
        for offset, task in enumerate(batch):
            attempts = []
            for attempt in range(args.samples):
                policy.use_sampling(args.temperature, args.seed * 1_000_000 + update * 10_000 + offset * 100 + attempt)
                recorder = RecordingModel(policy)
                result, _ = run_task(recorder, task)
                attempts.append({"turns": recorder.turns, "reward": binary_reward(result)})
            groups.append(attempts)

        # 采样完立刻用更新时的前向路径重算参考概率（见 reference_logprobs）。筛选 SFT 不用比值，跳过。
        sampling_gap_max = None
        if args.mode == "grpo":
            for attempts in groups:
                for item in attempts:
                    for turn in item["turns"]:
                        reference = reference_logprobs(policy.model, turn, args.device)
                        # 更新前两次整段重算的比值无法反映采样路径的偏差，另记两者最大绝对差。
                        for sampled, recomputed in zip(turn["logprobs"], reference, strict=True):
                            sampling_gap_max = max(sampling_gap_max or 0.0, abs(sampled - recomputed))
                        turn["logprobs"] = reference
        if args.device == "cuda":
            torch.cuda.empty_cache()
        # 更新前：策略还没变，新旧概率比应该正好是 1。这一步必须关着 dropout 算，
        # 否则比值会被 dropout 的噪声带偏，自检就失去意义。
        want_diagnostics = args.diagnostics == "all" or (args.diagnostics == "first" and optimizer_step == 0)
        ratios_before = (
            [ratio_stats(policy.model, item["turns"], args.device) for attempts in groups for item in attempts]
            if want_diagnostics and args.mode == "grpo"
            else []
        )

        set_training(policy.model, True)
        policy.model.config.use_cache = False
        optimizer.zero_grad()
        losses = []
        positive_advantage = 0
        if args.mode == "grpo":
            for attempts in groups:
                advantages = compute_advantages([item["reward"] for item in attempts])
                if advantages is None:
                    skipped += 1
                    continue
                for item, advantage in zip(attempts, advantages):
                    if advantage > 0:
                        positive_advantage += 1
                    total_tokens = max(token_count(item["turns"]), 1)
                    trajectory_loss = 0.0
                    for turn in item["turns"]:
                        # 每轮算完立刻反向传播，显存里只留一轮的计算图。
                        loss = turn_loss(policy.model, turn, advantage, args.device) / total_tokens
                        loss.backward()
                        trajectory_loss += float(loss.detach())
                    losses.append(trajectory_loss)
                    used += 1
        else:
            # 筛选成功轨迹做 SFT：每组随机挑一条成功的学；一组都没成功就跳过这一组。
            chooser = random.Random(f"{args.seed}|{update}")
            for attempts in groups:
                successes = [item for item in attempts if item["reward"] == 1]
                if not successes:
                    skipped += 1
                    continue
                item = chooser.choice(successes)
                total_tokens = max(token_count(item["turns"]), 1)
                trajectory_loss = 0.0
                for turn in item["turns"]:
                    loss = turn_nll(policy.model, turn, args.device) / total_tokens
                    loss.backward()
                    trajectory_loss += float(loss.detach())
                losses.append(trajectory_loss)
                used += 1
        grad_norm = None
        if losses:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(
                [param for param in policy.model.parameters() if param.requires_grad],
                1.0, error_if_nonfinite=True,
            ))
            optimizer.step()
            optimizer_step += 1
            if args.device == "cuda":
                torch.cuda.empty_cache()

        set_training(policy.model, False)
        ratios_after = (
            [ratio_stats(policy.model, item["turns"], args.device) for attempts in groups for item in attempts]
            if losses and want_diagnostics and args.mode == "grpo"
            else []
        )

        def _mean(items, key):
            return sum(item[key] for item in items) / len(items) if items else None

        all_rewards = [item["reward"] for attempts in groups for item in attempts]
        record = {
            "update": update,  # 保留原批次编号，空批也写日志
            "did_step": bool(losses),
            "optimizer_step": optimizer_step,
            "sampled_trajectories": len(all_rewards),
            "task_ids": [task.task_id for task in batch],
            "seed": args.seed,
            "temperature": args.temperature,
            "learning_rate": args.learning_rate,
            "task_version": 2,
            "evaluation_version": "turn-scoped-v1",
            "mode": args.mode,
            "groups": len(groups),
            # 不同批次的题目难度可能不同，平均奖励不等于固定评测集成绩。
            "reward_mean": sum(all_rewards) / len(all_rewards) if all_rewards else None,
            "mixed_groups": len(groups) - sum(
                1 for attempts in groups if compute_advantages([item["reward"] for item in attempts]) is None
            ),
            "used_trajectories": len(losses),
            "positive_advantage": positive_advantage,
            "loss_mean": sum(losses) / len(losses) if losses else None,
            "grad_norm": grad_norm,
            "sampling_logprob_gap_max": sampling_gap_max,
            "ratio_before_mean": _mean(ratios_before, "mean"),
            "ratio_before_min": min((item["min"] for item in ratios_before), default=None),
            "ratio_before_max": max((item["max"] for item in ratios_before), default=None),
            "ratio_after_mean": _mean(ratios_after, "mean"),
            "ratio_after_min": min((item["min"] for item in ratios_after), default=None),
            "ratio_after_max": max((item["max"] for item in ratios_after), default=None),
            "seconds": time.perf_counter() - started,
        }
        records.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)

    print(f"共 {args.updates} 批，实际更新 {optimizer_step} 步，跳过 {skipped} 组，使用 {used} 条轨迹", flush=True)
    if args.output:
        out_dir = Path(args.output)
        out_dir.mkdir(parents=True, exist_ok=True)
        policy.model.save_pretrained(out_dir)
        print(f"adapter 已保存到 {out_dir}", flush=True)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"自检记录已保存到 {path}")


if __name__ == "__main__":
    main()
