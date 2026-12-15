"""DPO 偏好优化：从 SFT 的 adapter 出发，用偏好对训练一个新的 LoRA。

用法：

    # 先跑 2 步确认显存够、logp 算得出来
    python train/dpo.py --model-path <模型目录> --sft-adapter checkpoints/sft/epoch3 \
        --data data/dpo_hard_train.jsonl --output checkpoints/dpo_hard --max-steps 2

    # 完整训练
    python train/dpo.py --model-path <模型目录> --sft-adapter checkpoints/sft/epoch3 \
        --data data/dpo_hard_train.jsonl --output checkpoints/dpo_hard

**参考模型就是 SFT 模型**：把 SFT 的 adapter 合并进基础模型，合并后的模型当作参考模型；
在它上面再挂一个新的 LoRA 作为策略模型。算参考模型的 logp 时把 LoRA 关掉即可，
这样只需要一份模型，省一半显存。
"""

import argparse
import random
import sys
import time
from pathlib import Path

# 直接运行脚本时，Python 只把 train/ 放进模块搜索路径，这里把项目根目录补上。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader
from transformers import AutoModelForImageTextToText, AutoTokenizer, get_cosine_schedule_with_warmup

from train.dataset import IGNORE_INDEX, DPODataset, collate, load_tools
from train.sft import enable_training_mode, find_lora_targets


def _chunk_logps(chunk_logits: torch.Tensor, chunk_labels: torch.Tensor) -> torch.Tensor:
    """一块的逐位置 logp。

    Args:
        chunk_logits: 一块的 logits，形状 [batch, 块长, 词表大小]。
        chunk_labels: 一块的目标 token，形状 [batch, 块长]。

    Returns:
        每个位置的 logp，形状 [batch, 块长]。
    """
    log_probs = torch.log_softmax(chunk_logits.float(), dim=-1)
    return log_probs.gather(-1, chunk_labels.unsqueeze(-1)).squeeze(-1)


def sequence_logps(logits: torch.Tensor, labels: torch.Tensor, chunk_size: int = 256) -> torch.Tensor:
    """对 labels 里非忽略的位置累加 log 概率。

    因果语言模型里，位置 t 的 logits 预测的是 t+1 的 token，所以要先错开一位。

    **为什么分块**：词表有 24 万，完整序列的 log_softmax（fp32）和它的梯度要占好几 GB，
    而 DPO 要同时保留 chosen 和 rejected 两张计算图，不分块会显存溢出。
    分块再套上 checkpoint，这些中间张量不保存、反向时重算，代价是慢三成左右。

    Args:
        logits: 模型输出的 logits，形状 [batch, 序列长度, 词表大小]。
        labels: 标签，形状 [batch, 序列长度]，忽略的位置是 ``IGNORE_INDEX``。
        chunk_size: 每块处理多少个位置。

    Returns:
        每条样本的 logp 之和，形状 [batch]。
    """
    logits = logits[:, :-1, :]
    labels = labels[:, 1:]
    mask = labels != IGNORE_INDEX
    # gather 不能拿 -100 当索引，先把忽略位置换成 0，取完再乘掩码清零。
    safe_labels = labels.masked_fill(~mask, 0)

    total = torch.zeros(logits.shape[0], device=logits.device, dtype=torch.float32)
    for start in range(0, logits.shape[1], chunk_size):
        stop = start + chunk_size
        token_logps = checkpoint(
            _chunk_logps,
            logits[:, start:stop, :],
            safe_labels[:, start:stop],
            use_reentrant=False,
        )
        total = total + (token_logps * mask[:, start:stop]).sum(dim=-1)
    return total


def dpo_loss(
    policy_chosen: torch.Tensor,
    policy_rejected: torch.Tensor,
    ref_chosen: torch.Tensor,
    ref_rejected: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    """DPO 损失。

    直观理解：让策略模型相对参考模型更偏好 chosen、更不偏好 rejected。
    两者相减再过 logsigmoid，差值越大损失越小。

    Args:
        policy_chosen: 策略模型在 chosen 上的 logp。
        policy_rejected: 策略模型在 rejected 上的 logp。
        ref_chosen: 参考模型在 chosen 上的 logp。
        ref_rejected: 参考模型在 rejected 上的 logp。
        beta: 控制偏离参考模型程度的系数。

    Returns:
        标量损失。
    """
    chosen_reward = policy_chosen - ref_chosen
    rejected_reward = policy_rejected - ref_rejected
    return -F.logsigmoid(beta * (chosen_reward - rejected_reward)).mean()


def collate_pairs(batch: list[dict], pad_token_id: int) -> tuple[dict, dict]:
    """把一批偏好对补齐，拆成 chosen 和 rejected 两组张量。

    Args:
        batch: ``DPODataset`` 返回的一批样本。
        pad_token_id: 补齐用的 token id。

    Returns:
        (chosen 张量组, rejected 张量组)，每组含 ``input_ids``、``labels``、``attention_mask``。
    """
    flat = []
    for item in batch:
        flat.append(item["chosen"])
        flat.append(item["rejected"])
    padded = collate(flat, pad_token_id)
    return (
        {key: value[0::2] for key, value in padded.items()},
        {key: value[1::2] for key, value in padded.items()},
    )


def main() -> None:
    """解析参数、训练、保存 adapter。"""
    parser = argparse.ArgumentParser(description="DPO 偏好优化")
    parser.add_argument("--model-path", required=True, help="基础模型目录")
    parser.add_argument("--sft-adapter", required=True, help="SFT 的 adapter 目录，作为参考模型")
    parser.add_argument("--data", default="data/dpo_hard_train.jsonl", help="偏好对数据")
    parser.add_argument("--tools", default="data/tools.json", help="工具说明")
    parser.add_argument("--output", default="checkpoints/dpo", help="adapter 保存目录")
    parser.add_argument("--epochs", type=int, default=1, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=1, help="每步的偏好对数")
    parser.add_argument("--grad-accum", type=int, default=8, help="梯度累积步数")
    parser.add_argument("--learning-rate", type=float, default=5e-7, help="学习率；1e-5 会让困难负样本塌缩")
    parser.add_argument("--beta", type=float, default=0.1, help="DPO 的 beta")
    parser.add_argument("--max-length", type=int, default=2048, help="超过这个长度的序列会被截断")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA 的秩")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA 的缩放系数")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA 的 dropout")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument("--max-steps", type=int, default=None, help="只训练这么多步就停，验证环境用")
    parser.add_argument("--save-every", type=int, default=None, help="每这么多步存一份 adapter，便于回头挑")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    tools = load_tools(args.tools)
    dataset = DPODataset(args.data, tokenizer, tools, max_length=args.max_length)
    print(f"偏好对：{len(dataset)} 个", flush=True)

    # 把 SFT 的 adapter 合并进基础模型：合并后的模型就是参考模型，
    # 在它上面再挂一个新的 LoRA 作为策略模型。
    base = AutoModelForImageTextToText.from_pretrained(args.model_path, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, args.sft_adapter).merge_and_unload()
    model.to("cuda")
    # 训练时用不到 KV 缓存，关掉省显存。
    model.config.use_cache = False

    targets = find_lora_targets(model)
    print(f"LoRA 挂载 {len(targets)} 个线性层", flush=True)
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=targets,
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_pairs(batch, tokenizer.pad_token_id),
    )
    # 每轮末尾凑不满 grad_accum 的那几批会单独更新一次（见下面），所以每轮的更新次数向上取整。
    # 现在的 2680 对正好整除，这一改对已有训练没有影响；换一份数据量不同的偏好对时才用得上。
    steps_per_epoch = -(-len(loader) // args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)
    optimizer = torch.optim.AdamW([param for param in model.parameters() if param.requires_grad], lr=args.learning_rate)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.03), total_steps)

    enable_training_mode(model)
    optimizer.zero_grad()
    global_step = 0
    started = time.time()
    for epoch in range(args.epochs):
        epoch_loss = 0.0
        batches = 0
        for index, (chosen, rejected) in enumerate(loader):
            chosen = {key: value.to("cuda") for key, value in chosen.items()}
            rejected = {key: value.to("cuda") for key, value in rejected.items()}

            # 参考模型的 logp 不需要梯度，而且要关掉 LoRA。
            with torch.no_grad(), model.disable_adapter():
                ref_chosen = sequence_logps(
                    model(input_ids=chosen["input_ids"], attention_mask=chosen["attention_mask"]).logits,
                    chosen["labels"],
                )
                ref_rejected = sequence_logps(
                    model(input_ids=rejected["input_ids"], attention_mask=rejected["attention_mask"]).logits,
                    rejected["labels"],
                )

            policy_chosen = sequence_logps(
                model(input_ids=chosen["input_ids"], attention_mask=chosen["attention_mask"]).logits,
                chosen["labels"],
            )
            policy_rejected = sequence_logps(
                model(input_ids=rejected["input_ids"], attention_mask=rejected["attention_mask"]).logits,
                rejected["labels"],
            )

            loss = dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, args.beta)
            (loss / args.grad_accum).backward()
            epoch_loss += loss.item()
            batches += 1

            if (index + 1) % args.grad_accum == 0:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1
                if global_step == 1 or global_step % 10 == 0:
                    elapsed = time.time() - started
                    print(f"epoch {epoch + 1}  step {global_step}/{total_steps}  loss {loss.item():.4f}  {elapsed:.0f} 秒", flush=True)
                # DPO 容易过度优化：损失掉到 0 之后模型会退化，定期存一份便于回头挑。
                if args.save_every is not None and global_step % args.save_every == 0:
                    step_dir = Path(args.output) / f"step{global_step}"
                    step_dir.mkdir(parents=True, exist_ok=True)
                    model.save_pretrained(step_dir)
                    print(f"adapter 已保存到 {step_dir}", flush=True)
                if args.max_steps is not None and global_step >= args.max_steps:
                    break
        # 每轮末尾把攒着的梯度更新掉并清零，不让它们带进下一轮（理由见 train/sft.py）。
        if len(loader) % args.grad_accum and (args.max_steps is None or global_step < args.max_steps):
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            global_step += 1
        # 除以实际跑过的批次数，而不是 len(loader)：--max-steps 提前停下时两者不相等。
        print(f"epoch {epoch + 1} 平均 loss {epoch_loss / batches:.4f}", flush=True)
        epoch_dir = Path(args.output) / f"epoch{epoch + 1}"
        epoch_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(epoch_dir)
        print(f"adapter 已保存到 {epoch_dir}", flush=True)
        if args.max_steps is not None and global_step >= args.max_steps:
            break


if __name__ == "__main__":
    main()
