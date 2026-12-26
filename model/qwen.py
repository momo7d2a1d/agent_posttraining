"""Qwen3.5 适配器：把模型接到 run_episode 的 ModelFn 接口上。

模型加载和生成需要 transformers，所以这个文件和 qwen_format.py 分开——
解析逻辑不依赖模型，可以脱离模型单独测试。

本机（CPU）和云端（GPU）用的是同一份代码，区别只在 device 和 dtype 两个参数。
"""

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

from sandbox import ModelOutput

from .qwen_format import parse_model_output, to_template_messages


class QwenModel:
    """Qwen3.5 的推理适配器，满足 ModelFn 签名 ``(messages, tools) -> ModelOutput``。

    **无状态**：每次调用都从 messages 重新渲染 prompt，不保留任何对话记忆，
    所以同一个实例可以安全地用于多道题。
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        dtype=None,
        max_new_tokens: int = 512,
        adapter_path: str | None = None,
        base_adapter_path: str | list[str] | None = None,
        temperature: float | None = None,
        seed: int = 0,
    ) -> None:
        """
        Args:
            model_path: 模型目录，本地路径或模型仓库名。
            device: 推理设备，``cpu`` 或 ``cuda``。
            dtype: 权重精度。CPU 用默认值（float32）即可，GPU 建议 bfloat16。
            max_new_tokens: 单轮最多生成多少 token。工具调用和回复都很短，512 足够。
            base_adapter_path: 训练前先合并进基础模型的 adapter，可以给一个路径或一串路径（按顺序合并）。
                DPO 是在 SFT 模型之上训练的，评测时要先把 SFT 的 adapter 合并进来；
                扩展计划里从最终配置出发的组要合并两个。
            adapter_path: LoRA adapter 目录，挂在基础模型上。
            temperature: 采样温度；None 表示贪心生成（评测的默认口径）。
            seed: 采样的随机种子，配合 ``use_sampling`` 一起用。
        """
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.seed = seed
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        # Qwen3.5 的权重是「语言模型 + 视觉塔」的多模态布局，键名是 model.language_model.*，
        # 只有 ForConditionalGeneration 能对上。用纯文本的 ForCausalLM 加载会漏掉权重。
        # 我们不做视觉任务，视觉塔只是白占一点显存。
        self.model = AutoModelForImageTextToText.from_pretrained(model_path, dtype=dtype)
        base_adapters = [base_adapter_path] if isinstance(base_adapter_path, str) else (base_adapter_path or [])
        for adapter in base_adapters:
            self.model = PeftModel.from_pretrained(self.model, adapter).merge_and_unload()
        if adapter_path is not None:
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.to(device)
        # 推理模式：关掉 dropout 等只在训练时启用的行为。
        self.model.eval()
        # 累计有多少个工具调用块解析失败，用来统计「模型输出格式错误」的频率。
        self.malformed_blocks = 0
        # 累计生成了多少 token，用来看采样和评测的开销。
        self.generated_tokens = 0
        if temperature is not None:
            self.use_sampling(temperature, seed)

    def render_prompt(self, messages: list[dict], tools: list[dict]) -> str:
        """把消息和工具说明渲染成模型输入的文本。

        ``enable_thinking=False`` 会在生成提示前加一个空的 <think> 块，
        模型看到它就不会再输出思考过程。训练和评测必须保持一致，
        所以这个参数不要改。
        """
        return self.tokenizer.apply_chat_template(
            to_template_messages(messages),
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def use_sampling(self, temperature: float, seed: int) -> None:
        """切成随机采样。贪心评测不调用这个方法，所以原来的评测口径不受影响。"""
        if not temperature > 0:
            raise ValueError("采样温度必须大于零")
        self.temperature = temperature
        self.seed = seed
        # 每条轨迹只设一次种子，后续轮次沿用同一随机数流。
        torch.manual_seed(seed)

    def generate(self, prompt: str) -> str:
        """贪心生成一段文本。

        用贪心而不是采样：同一个输入在同一个环境下得到同一个输出，实验结果才可复现。
        跨环境不保证逐位一致——不同 GPU、不同算子实现会让 logits 有细微差别，
        实测同一配置重跑会有几个点的波动（见报告 5.6）。
        """
        # 特殊 token 已经由 chat template 写进文本里了，不要让分词器再加一遍。
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                # 结束符必须显式传：魔搭上的 Qwen3.5 仓库没有 generation_config.json，
                # 模型自己不知道该在 <|im_end|> 停下，不传的话会一直生成下去、
                # 把对话重复一遍（实测遇到过）。
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        # 只解码新生成的部分，输入的 prompt 不需要。
        generated = outputs[0][inputs["input_ids"].shape[1] :]
        self.generated_tokens += int(generated.shape[0])
        return self.tokenizer.decode(generated, skip_special_tokens=True)

    def sample(self, prompt: str) -> str:
        """随机采样生成一段文本：可行性试验和在线训练用。

        和贪心生成的唯一区别是 ``do_sample=True`` 加温度；结束符仍然显式传。
        每条轨迹开始时调用 ``use_sampling`` 设定随机种子。
        """
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=True,
                temperature=self.temperature,
                top_k=0,
                top_p=1.0,
                repetition_penalty=1.0,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        generated = outputs[0][inputs["input_ids"].shape[1] :]
        self.generated_tokens += int(generated.shape[0])
        return self.tokenizer.decode(generated, skip_special_tokens=True)

    def sample_with_logprobs(self, prompt: str) -> tuple[str, dict]:
        """采样，并把真实输入、生成的 token 和采样时每一步的对数概率一起记下来。

        在线更新要拿「采样时的概率」和「更新后的概率」算比值，所以必须存 token 和概率，
        不能事后用解析出来的工具调用反推——重新分词可能和采样时不完全一致。

        Returns:
            (解码后的文本, ``{"prompt_ids", "generated_ids", "logprobs", "temperature"}``)。
            ``logprobs`` 是当前策略在采样那一刻给每个生成 token 的对数概率（使用温度缩放后的采样分布）。
        """
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=True,
                temperature=self.temperature,
                top_k=0,
                top_p=1.0,
                repetition_penalty=1.0,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
                return_dict_in_generate=True,
                output_scores=True,
            )
        prompt_ids = inputs["input_ids"][0]
        generated = outputs.sequences[0][prompt_ids.shape[0] :]
        logprobs = [
            torch.log_softmax(step_logits[0].float(), dim=-1)[token].item()
            for step_logits, token in zip(outputs.scores, generated)
        ]
        self.generated_tokens += int(generated.shape[0])
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        return text, {
            "prompt_ids": prompt_ids.tolist(),
            "generated_ids": generated.tolist(),
            "logprobs": logprobs,
            "temperature": self.temperature,
        }

    def __call__(self, messages: list[dict], tools: list[dict]) -> ModelOutput:
        """ModelFn 接口：输入消息和工具说明，输出 ModelOutput。"""
        prompt = self.render_prompt(messages, tools)
        text = self.generate(prompt) if self.temperature is None else self.sample(prompt)
        output, malformed = parse_model_output(text, tools)
        self.malformed_blocks += len(malformed)
        return output
