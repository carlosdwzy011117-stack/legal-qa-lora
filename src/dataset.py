"""
LoRA 微调数据集类

核心职责：
1. 加载 jsonl 数据
2. 用 chat template 拼 prompt
3. tokenize 成 token id
4. **label masking**：assistant 回答部分算 loss，其余设 -100

关键设计：
- 不在这里做 padding，留给 DataCollatorForLanguageModeling 动态 padding（省显存）
- max_length 截断：截掉超长的 sample 而不是报错
- 训练/验证用同一个类，区别只在数据路径

调用示例：
    from src.dataset import LegalSFTDataset
    dataset = LegalSFTDataset(
        data_path="data/processed/train.jsonl",
        tokenizer=tokenizer,
        max_length=1024,
        system_prompt="你是一个专业的法律顾问...",
        max_samples=100,
    )
"""

import json
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import Dataset


# PyTorch CrossEntropyLoss 的忽略标记
# 设为 -100 的位置不参与 loss 计算（这就是 label masking 的核心机制）
IGNORE_INDEX = -100


class LegalSFTDataset(Dataset):
    def __init__(
        self,
        data_path: str,
        tokenizer,
        max_length: int = 1024,
        system_prompt: str = "你是一个专业的法律顾问，请根据用户的法律问题给出专业、准确的回答。",
        max_samples: Optional[int] = None,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.system_prompt = system_prompt

        self.samples = self._load_jsonl(data_path, max_samples)
        print(f"[Dataset] Loaded {len(self.samples)} samples from {data_path}")

    @staticmethod
    def _load_jsonl(path: str, max_samples: Optional[int]) -> list:
        samples = []
        with open(path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if max_samples is not None and i >= max_samples:
                    break
                samples.append(json.loads(line))
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        user_query = sample["input"]
        answer = sample["output"]

        # === 步骤 1：构造 prompt 部分（system + user）===
        # 用 chat template 拼，但不加 generation prompt（因为我们要自己拼 answer）
        prompt_messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_query},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=False,
            add_generation_prompt=True,  # 末尾加 <|im_start|>assistant\n
        )

        # === 步骤 2：构造 answer 部分（assistant 回答 + 结束符）===
        # 注意末尾加 tokenizer.eos_token 让模型学会"在哪里停"
        answer_text = answer + self.tokenizer.eos_token

        # === 步骤 3：分别 tokenize prompt 和 answer ===
        # 关键：prompt 不加 special tokens，因为 chat template 里已经有了
        prompt_ids = self.tokenizer(
            prompt_text,
            add_special_tokens=False,
            return_tensors=None,
        )["input_ids"]

        answer_ids = self.tokenizer(
            answer_text,
            add_special_tokens=False,
            return_tensors=None,
        )["input_ids"]

        # === 步骤 4：拼成完整 input_ids，构造 labels（核心：label masking）===
        input_ids = prompt_ids + answer_ids

        # labels: prompt 部分全部 mask 成 -100（不算 loss），只有 answer 部分参与 loss
        labels = [IGNORE_INDEX] * len(prompt_ids) + answer_ids.copy()

        # === 步骤 5：截断到 max_length（如有需要）===
        if len(input_ids) > self.max_length:
            input_ids = input_ids[: self.max_length]
            labels = labels[: self.max_length]

        # === 步骤 6：转 tensor 返回 ===
        # attention_mask 全 1（不 padding，padding 留给 collator 做）
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor([1] * len(input_ids), dtype=torch.long),
        }