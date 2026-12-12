"""训练：LoRA 监督微调和偏好优化。

``dataset`` 负责把数据变成带标签掩码的张量，``sft`` 和 ``dpo`` 是两个训练脚本。

这里只导出 ``dataset`` 里的东西——``dpo`` 依赖 peft 和 transformers，
导入这个包不应该强制要求它们。
"""

from .dataset import DPODataset, IGNORE_INDEX, SFTDataset, collate, encode_dpo_pair, encode_with_mask, load_tools

__all__ = [
    "DPODataset",
    "IGNORE_INDEX",
    "SFTDataset",
    "collate",
    "encode_dpo_pair",
    "encode_with_mask",
    "load_tools",
]
