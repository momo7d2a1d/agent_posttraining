"""LoRA 监督微调。

用法：

    # 先跑 2 步，确认显存够、loss 能算出来
    python train/sft.py --model-path /root/autodl-tmp/Qwen3.5-2B --max-steps 2

    # 完整训练
    python train/sft.py --model-path /root/autodl-tmp/Qwen3.5-2B --output checkpoints/sft

    # 从已有的 adapter 出发继续训练（只用正例继续 SFT 的对照组用）
    python train/sft.py --model-path /root/autodl-tmp/Qwen3.5-2B \
      --sft-adapter checkpoints/sft/epoch3 --data data/sft_chosen_train.jsonl --output checkpoints/chosen

训练只对模型自己生成的 token 算 loss，详见 ``train/dataset.py``。

每个 epoch 结束会在输出目录下存一份 adapter（``epoch1``、``epoch2``、``epoch3``），
评测时用 ``--adapter checkpoints/sft/epoch3`` 指定哪一轮。
"""

import argparse
import random
import sys
import time
from collections import Counter
from pathlib import Path

# 直接运行脚本时，Python 只把 train/ 放进模块搜索路径，这里把项目根目录补上。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader
from transformers import AutoModelForImageTextToText, AutoTokenizer, get_cosine_schedule_with_warmup

from train.dataset import SFTDataset, collate, load_tools

# LoRA 挂在线性层上。Qwen3.5 的语言模型是混合架构，注意力部分有两种：
#   - 6 层标准注意力：self_attn.{q,k,v,o}_proj
#   - 18 层线性注意力：linear_attn.{in_proj_a,in_proj_b,in_proj_qkv,in_proj_z,out_proj}
# MLP 两种层都有：mlp.{gate,up,down}_proj
# 线性注意力的投影也要挂上，否则 24 层里有 18 层的注意力部分是冻结的。
LORA_TARGET_SUFFIXES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "in_proj_a",
    "in_proj_b",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
)


def find_lora_targets(model) -> list[str]:
    """找出该挂 LoRA 的线性层。

    只挂语言模型，不挂视觉塔：我们不做视觉任务，视觉塔的参数收不到梯度，
    挂着只是白占显存和存储。

    Args:
        model: 还没包 LoRA 的基础模型。

    Returns:
        模块名列表。
    """
    return [
        name
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear) and "language_model" in name and name.endswith(LORA_TARGET_SUFFIXES)
    ]


def enable_training_mode(model) -> None:
    """把模型切到训练模式。

    **为什么不直接调 ``model.train()``**：transformers 5.27 的 ``train()`` 会顺手去
    HuggingFace 下载激活算子。云端连不上 HF 时它有时立刻抛 ValueError，有时干脆挂住
    不返回——实测遇到过，训练卡在第一步之前。算子只是加速优化，训练不依赖它，
    所以这里直接设置各模块的 ``training`` 标志：这正是 ``nn.Module.train()`` 做的事，
    只是不触发算子切换。

    代价是放弃那套加速算子。但云端本来就下载不到，之前的每次训练走的都是回退分支，
    训练行为完全一样。

    Args:
        model: 模型。
    """
    for module in model.modules():
        module.training = True


def main() -> None:
    """解析参数、训练、保存 adapter。"""
    parser = argparse.ArgumentParser(description="LoRA 监督微调")
    parser.add_argument("--model-path", required=True, help="基础模型目录")
    parser.add_argument(
        "--sft-adapter",
        nargs="+",
        default=None,
        help="从这个（或这些）adapter 出发继续训练：按给出的顺序逐个合并进基础模型，再挂一个新 LoRA",
    )
    parser.add_argument("--data", default="data/sft_train.jsonl", help="SFT 数据")
    parser.add_argument("--tools", default="data/tools.json", help="工具说明")
    parser.add_argument("--output", default="checkpoints/sft", help="adapter 保存目录")
    parser.add_argument("--epochs", type=int, default=3, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=1, help="每步的样本数")
    parser.add_argument("--grad-accum", type=int, default=8, help="梯度累积步数")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="学习率")
    parser.add_argument("--max-length", type=int, default=2048, help="超过这个长度的序列会被截断")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA 的秩")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA 的缩放系数")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA 的 dropout")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument("--max-steps", type=int, default=None, help="只训练这么多步就停，验证环境用")
    parser.add_argument("--last-action-only", action="store_true", help="只监督末动作，与 DPO 正例共享掩码")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    tools = load_tools(args.tools)
    dataset = SFTDataset(args.data, tokenizer, tools, max_length=args.max_length, last_action_only=args.last_action_only)
    print("监督范围：", "仅末动作" if args.last_action_only else "全部 assistant 轮次")
    print(f"数据集：{len(dataset)} 条", flush=True)

    # 先统计序列长度：如果大量样本被截断，训练会丢掉后几轮 assistant 的监督信号。
    # 用 untruncated_length 而不是 dataset[index]——后者拿到的是截断后的长度，警告永远不会触发。
    lengths = [dataset.untruncated_length(index) for index in range(len(dataset))]
    print(f"序列长度：最短 {min(lengths)}，最长 {max(lengths)}，平均 {sum(lengths) / len(lengths):.0f}", flush=True)
    truncated = sum(1 for length in lengths if length > args.max_length)
    if truncated and args.last_action_only:
        parser.error(f"{truncated} 条样本会截断末动作，请增大 --max-length")
    if truncated:
        print(f"警告：{truncated} 条序列超过 {args.max_length}，会被截断", flush=True)

    model = AutoModelForImageTextToText.from_pretrained(args.model_path, dtype=torch.bfloat16)
    for adapter in args.sft_adapter or []:
        # 从已有 adapter 出发继续训练：按顺序逐个合并进基础模型，再挂一个新的 LoRA。
        # 「只用正例继续 SFT」那组对照走这条路，做法和 DPO 组一致；扩展计划里从最终配置
        # （SFT + 只用正例继续 SFT 两个 adapter）出发的组要给两个路径。
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.to("cuda")
    # 训练时用不到 KV 缓存，关掉省显存。
    model.config.use_cache = False
    # 不开梯度检查点：transformers 5.27 会为它去 HuggingFace 下载激活检查点算子，
    # 云端连不上 HF 会直接报错。而我们 batch 1、序列最长不到 1500，显存本来就不紧张。

    targets = find_lora_targets(model)
    by_suffix = Counter(name.rsplit(".", 1)[-1] for name in targets)
    print(f"LoRA 挂载 {len(targets)} 个线性层：{dict(by_suffix)}", flush=True)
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
        collate_fn=lambda batch: collate(batch, tokenizer.pad_token_id),
    )
    # 每轮末尾凑不满 grad_accum 的那几批会单独更新一次（见下面），所以每轮的更新次数向上取整。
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
        for index, batch in enumerate(loader):
            batch = {key: value.to("cuda") for key, value in batch.items()}
            loss = model(**batch).loss
            (loss / args.grad_accum).backward()
            epoch_loss += loss.item()

            if (index + 1) % args.grad_accum == 0:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1
                if global_step == 1 or global_step % 10 == 0:
                    elapsed = time.time() - started
                    print(f"epoch {epoch + 1}  step {global_step}/{total_steps}  loss {loss.item():.4f}  {elapsed:.0f} 秒", flush=True)
                if args.max_steps is not None and global_step >= args.max_steps:
                    break
        # 每轮末尾把攒着的梯度更新掉并清零。不这样做的话，凑不满 grad_accum 的那几批梯度会
        # 带进下一轮：450 条每轮剩 2 条、480 条正好整除，两次训练走的就不是同一种更新节奏。
        if len(loader) % args.grad_accum and (args.max_steps is None or global_step < args.max_steps):
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            global_step += 1
        print(f"epoch {epoch + 1} 平均 loss {epoch_loss / len(loader):.4f}", flush=True)
        # 每个 epoch 存一份 adapter：训练轮数对行为的影响可能很大
        # （M5 观察到信息缺失类任务在后期被训坏），需要能回头评测早期 checkpoint。
        epoch_dir = Path(args.output) / f"epoch{epoch + 1}"
        epoch_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(epoch_dir)
        print(f"adapter 已保存到 {epoch_dir}", flush=True)
        if args.max_steps is not None and global_step >= args.max_steps:
            break


if __name__ == "__main__":
    main()
