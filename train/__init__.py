"""训练：LoRA 监督微调和偏好优化。

``dataset`` 负责把数据变成带标签掩码的张量，``sft`` 是 SFT 的训练脚本。
"""

from .dataset import IGNORE_INDEX, SFTDataset, collate, encode_with_mask, load_tools

__all__ = ["IGNORE_INDEX", "SFTDataset", "collate", "encode_with_mask", "load_tools"]
