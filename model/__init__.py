"""模型适配：把语言模型接到 run_episode 的 ModelFn 接口上。

这里只导出格式转换相关的函数。``qwen.py`` 需要 transformers，所以不在这里导入——
本地环境可能只装了核心依赖，导入这个包不应该强制要求模型库。
"""

from .qwen_format import parse_model_output, to_template_messages

__all__ = ["parse_model_output", "to_template_messages"]
