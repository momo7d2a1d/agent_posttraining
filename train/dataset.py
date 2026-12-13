"""SFT 数据加载：把 jsonl 里的轨迹变成模型能用的张量，并标出哪些 token 该算 loss。

**为什么需要掩码**：一条轨迹里混着三种内容——

- system（政策 + 工具说明）、user（用户诉求）、tool（工具返回结果）是**环境给的**，
  模型不该为它们负责；
- assistant（模型的决定）才是**模型自己生成的**，只有这部分该算 loss。

如果对全部 token 算 loss，模型会学着「预测工具返回结果」，那不是它的职责，学了反而有害。
掩码算错不会让训练报错，只会让模型学到错误的东西，所以这部分配了专门的测试。
"""

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from model.qwen_format import to_template_messages

# 不参与 loss 的标签值，transformers 的约定。
IGNORE_INDEX = -100


def load_tools(path: str | Path) -> list[dict]:
    """读取工具说明（OpenAI 格式）。

    Args:
        path: ``data/tools.json`` 的路径。

    Returns:
        工具说明列表。
    """
    return json.loads(Path(path).read_text(encoding="utf-8"))


# 完整渲染里用来定位 assistant 消息的标记。
# 注意这些是 Qwen3.5 chat template 的输出格式，换模型要跟着换。
ASSISTANT_HEADER = "<|im_start|>assistant\n"
THINK_BLOCK = "<think>\n\n</think>\n\n"
IM_END = "<|im_end|>"


def _render(tokenizer, messages: list[dict], tools: list[dict], add_generation_prompt: bool) -> str:
    """按推理时完全相同的方式渲染对话。

    ``enable_thinking=False`` 必须和推理时一致，否则模型学到的是另一种提示词格式。
    """
    return tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=False,
    )


def _assistant_spans(full: str, count: int) -> list[tuple[int, int]]:
    """在完整渲染的文本里，按顺序找出每条 assistant 消息的字符区间。

    **为什么不能在完整文本上用「渲染前缀」推算**：模板里思考块加不加，取决于整段对话里
    最后一条 user 消息的位置。渲染前缀时消息列表更短，最后一条 user 消息的位置就变了，
    算出来的偏移量和完整渲染对不上。信息缺失类任务有两条 user 消息（用户诉求 + 模拟器回答），
    正好踩中这个坑——早期版本因此把「该提问」那一轮完全排除在 loss 之外，
    还把下一轮的 ``<|im_start|>user`` 包了进去。

    Args:
        full: 完整对话的渲染结果。
        count: 对话里 assistant 消息的条数。

    Returns:
        每条 assistant 消息的 (起始, 结束) 字符区间，区间包含 ``<|im_end|>``。
    """
    spans = []
    cursor = 0
    for _ in range(count):
        header = full.index(ASSISTANT_HEADER, cursor)
        start = header + len(ASSISTANT_HEADER)
        if full.startswith(THINK_BLOCK, start):
            # 思考块在推理时属于提示词的一部分，模型不生成它，不该算 loss。
            start += len(THINK_BLOCK)
        end = full.index(IM_END, start) + len(IM_END)
        spans.append((start, end))
        cursor = end
    return spans


def _mask_spans(offsets: list[tuple[int, int]], input_ids: list[int], spans: list[tuple[int, int]]) -> list[int]:
    """放开落在给定字符区间里的 token，其余位置标记为不参与 loss。"""
    labels = [IGNORE_INDEX] * len(input_ids)
    for start, end in spans:
        for position, (begin, stop) in enumerate(offsets):
            if begin >= start and stop <= end:
                labels[position] = input_ids[position]
    return labels


def encode_with_mask(tokenizer, messages: list[dict], tools: list[dict]) -> dict:
    """渲染一条轨迹并生成标签掩码。

    Args:
        tokenizer: 分词器，必须是 fast tokenizer（要用 offset mapping）。
        messages: 一条完整轨迹的消息，工具调用的参数可以是 JSON 字符串。
        tools: 工具说明。

    Returns:
        ``{"input_ids": [...], "labels": [...]}``，两者等长。
        不该算 loss 的位置 labels 为 ``IGNORE_INDEX``。
    """
    converted = to_template_messages(messages)
    full = _render(tokenizer, converted, tools, add_generation_prompt=False)
    encoding = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
    input_ids = encoding["input_ids"]
    assistant_count = sum(1 for message in converted if message["role"] == "assistant")
    spans = _assistant_spans(full, assistant_count)
    return {"input_ids": input_ids, "labels": _mask_spans(encoding["offset_mapping"], input_ids, spans)}


def encode_dpo_pair(tokenizer, record: dict, tools: list[dict]) -> dict:
    """把一个偏好对编码成 chosen 和 rejected 两组 ``(input_ids, labels)``。

    两组共用同一个 prompt，labels 只放开最后那条 assistant 消息（也就是 chosen 或 rejected
    本身），prompt 里的历史轮次不算——DPO 比较的只是这个动作的 logp。

    Args:
        tokenizer: 分词器，必须是 fast tokenizer（要用 offset mapping）。
        record: 一条偏好对，含 ``prompt``、``chosen``、``rejected``。
        tools: 工具说明。

    Returns:
        ``{"chosen": {...}, "rejected": {...}}``，每项含 ``input_ids`` 和 ``labels``。
    """
    prompt_messages = to_template_messages(record["prompt"])
    encoded = {}
    for key in ("chosen", "rejected"):
        messages = prompt_messages + to_template_messages(record[key])
        full = _render(tokenizer, messages, tools, add_generation_prompt=False)
        encoding = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
        input_ids = encoding["input_ids"]
        assistant_count = sum(1 for message in messages if message["role"] == "assistant")
        spans = _assistant_spans(full, assistant_count)
        encoded[key] = {
            "input_ids": input_ids,
            "labels": _mask_spans(encoding["offset_mapping"], input_ids, spans[-1:]),
        }
    return encoded


class SFTDataset(Dataset):
    """SFT 数据集：每条样本是一段完整的轨迹。

    Args:
        path: jsonl 文件路径，每行一条含 ``messages`` 的记录。
        tokenizer: 分词器。
        tools: 工具说明。记录自带 ``tools`` 时以记录为准（混合场景的数据用它），
            没有时用这份默认说明。
        max_length: 超过这个长度的序列会被截断。
    """

    def __init__(self, path: str | Path, tokenizer, tools: list[dict], max_length: int = 2048) -> None:
        """读取 jsonl 并记下分词器、工具说明和最大长度。"""
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        self.records = [json.loads(line) for line in lines if line.strip()]
        self.tokenizer = tokenizer
        self.tools = tools
        self.max_length = max_length

    def __len__(self) -> int:
        """数据集里的轨迹条数。"""
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        """返回一条样本的 ``input_ids`` 和 ``labels``（已截断）。"""
        record = self.records[index]
        # 混合场景的数据里电商和酒店样本在同一个文件，工具说明必须跟着样本走。
        encoded = encode_with_mask(self.tokenizer, record["messages"], record.get("tools", self.tools))
        input_ids = encoded["input_ids"][: self.max_length]
        labels = encoded["labels"][: self.max_length]
        return {"input_ids": torch.tensor(input_ids), "labels": torch.tensor(labels)}


def encode_dpo_pair(tokenizer, record: dict, tools: list[dict]) -> dict:
    """把一个偏好对编码成 chosen 和 rejected 两组 ``(input_ids, labels)``。

    两组共用同一个 prompt，labels 只放开模型该生成的那部分（动作 + 结束符），
    和 SFT 的掩码逻辑一致——DPO 比较的只是动作的 logp。

    Args:
        tokenizer: 分词器，必须是 fast tokenizer（要用 offset mapping）。
        record: 一条偏好对，含 ``prompt``、``chosen``、``rejected``。
        tools: 工具说明。

    Returns:
        ``{"chosen": {...}, "rejected": {...}}``，每项含 ``input_ids`` 和 ``labels``。
    """
    prompt_messages = to_template_messages(record["prompt"])
    prefix = _render(tokenizer, prompt_messages, tools, add_generation_prompt=True)

    encoded = {}
    for key in ("chosen", "rejected"):
        messages = prompt_messages + to_template_messages(record[key])
        full = _render(tokenizer, messages, tools, add_generation_prompt=False)
        if not full.startswith(prefix):
            raise ValueError(f"{key} 的渲染结果和 prompt 对不上，模板行为和预期不一致")
        encoding = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
        input_ids = encoding["input_ids"]
        offsets = encoding["offset_mapping"]
        labels = [IGNORE_INDEX] * len(input_ids)
        # full 以 <|im_end|>\n 结尾：要算到 <|im_end|> 为止，末尾的换行不算。
        start, end = len(prefix), len(full) - 1
        for position, (begin, stop) in enumerate(offsets):
            if begin >= start and stop <= end:
                labels[position] = input_ids[position]
        encoded[key] = {"input_ids": input_ids, "labels": labels}
    return encoded


class DPODataset(Dataset):
    """DPO 数据集：每条样本是一个偏好对。

    Args:
        path: jsonl 文件路径，每行一条含 ``prompt``、``chosen``、``rejected`` 的记录。
        tokenizer: 分词器。
        tools: 工具说明。
        max_length: 超过这个长度的序列会被截断。
    """

    def __init__(self, path: str | Path, tokenizer, tools: list[dict], max_length: int = 2048) -> None:
        """读取 jsonl 并记下分词器、工具说明和最大长度。"""
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        self.records = [json.loads(line) for line in lines if line.strip()]
        self.tokenizer = tokenizer
        self.tools = tools
        self.max_length = max_length

    def __len__(self) -> int:
        """偏好对的个数。"""
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        """返回一条偏好对的 chosen 和 rejected，各含 ``input_ids`` 和 ``labels``。"""
        encoded = encode_dpo_pair(self.tokenizer, self.records[index], self.tools)
        return {
            key: {
                "input_ids": torch.tensor(value["input_ids"][: self.max_length]),
                "labels": torch.tensor(value["labels"][: self.max_length]),
            }
            for key, value in encoded.items()
        }


def collate(batch: list[dict], pad_token_id: int) -> dict:
    """把一批样本补齐到同样长度。

    右侧补齐是训练的标准做法：注意力掩码会让模型忽略补的位置，
    补齐位置的标签是 ``IGNORE_INDEX``，不参与 loss。

    Args:
        batch: ``SFTDataset`` 返回的一批样本。
        pad_token_id: 补齐用的 token id。

    Returns:
        ``input_ids``、``labels``、``attention_mask`` 三个张量。
    """
    max_length = max(len(item["input_ids"]) for item in batch)
    input_ids, labels, attention_mask = [], [], []
    for item in batch:
        ids = item["input_ids"]
        pad = max_length - len(ids)
        input_ids.append(torch.cat([ids, torch.full((pad,), pad_token_id, dtype=ids.dtype)]))
        labels.append(torch.cat([item["labels"], torch.full((pad,), IGNORE_INDEX, dtype=ids.dtype)]))
        attention_mask.append(torch.cat([torch.ones(len(ids), dtype=torch.long), torch.zeros(pad, dtype=torch.long)]))
    return {
        "input_ids": torch.stack(input_ids),
        "labels": torch.stack(labels),
        "attention_mask": torch.stack(attention_mask),
    }
