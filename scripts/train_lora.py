
"""
Day 3: LoRA 微调训练脚本

流程：
1. 读 configs/lora_config.yaml
2. 加载 tokenizer + 基座模型
3. 用 PEFT 给模型加 LoRA adapter
4. 加载训练集 / 验证集
5. 用 transformers Trainer 训练
6. 保存 LoRA adapter 到 output_dir

设计要点：
- 完全靠 HuggingFace Trainer，不手写训练 loop（少出 bug + 标准化）
- 用 DataCollatorForSeq2Seq 做动态 padding（每个 batch 内 pad 到最长，省显存）
- gradient_checkpointing 开启：以约 30% 训练速度为代价，显存降 ~40%
- 保存的是 LoRA adapter 而不是合并后的模型——更小（10MB vs 3GB）且可插拔
"""

import sys
from pathlib import Path

import torch
import yaml
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

# 让 src.dataset 能被 import
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.dataset import LegalSFTDataset


CONFIG_PATH = "configs/lora_config.yaml"


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    print("=" * 80)
    print("LoRA 微调训练 - Day 3")
    print("=" * 80)

    # ========== 1. 读配置 ==========
    cfg = load_config(CONFIG_PATH)
    print(f"\n[1/6] Loaded config from {CONFIG_PATH}")
    print(f"      Output dir: {cfg['training']['output_dir']}")
    print(f"      Max samples (train): {cfg['data']['max_samples_train']}")

    # ========== 2. 加载 tokenizer ==========
    print(f"\n[2/6] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model_path"],
        trust_remote_code=True,
    )
    # 重要：训练时 pad 到 batch 最长，所以 pad_token 必须有
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"      Vocab size: {len(tokenizer)}")
    print(f"      pad_token: {tokenizer.pad_token} (id: {tokenizer.pad_token_id})")
    print(f"      eos_token: {tokenizer.eos_token} (id: {tokenizer.eos_token_id})")

    # ========== 3. 加载模型 ==========
    print(f"\n[3/6] Loading base model...")
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_path"],
        torch_dtype=torch.float16,
        device_map="cuda",
        trust_remote_code=True,
    )
    # 启用 gradient checkpointing 必须关闭 use_cache
    model.config.use_cache = False
    # 准备 k-bit 训练（虽然我们没量化，但这个函数也处理一些通用设置）
    model.enable_input_require_grads()
    print(f"      Model loaded. dtype: {next(model.parameters()).dtype}")
    print(f"      GPU memory: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")

    # ========== 4. 加 LoRA adapter ==========
    print(f"\n[4/6] Applying LoRA...")
    lora_config = LoraConfig(
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["alpha"],
        lora_dropout=cfg["lora"]["dropout"],
        target_modules=cfg["lora"]["target_modules"],
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()  # 打印 LoRA 参数量

    # ========== 5. 加载数据 ==========
    print(f"\n[5/6] Loading datasets...")
    train_ds = LegalSFTDataset(
        data_path=cfg["train_data"],
        tokenizer=tokenizer,
        max_length=cfg["data"]["max_length"],
        system_prompt=cfg["prompt"]["system"],
        max_samples=cfg["data"]["max_samples_train"],
    )
    val_ds = LegalSFTDataset(
        data_path=cfg["val_data"],
        tokenizer=tokenizer,
        max_length=cfg["data"]["max_length"],
        system_prompt=cfg["prompt"]["system"],
        max_samples=cfg["data"]["max_samples_val"],
    )

    # 动态 padding collator
    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        return_tensors="pt",
        label_pad_token_id=-100,  # labels 的 padding 也是 -100（不算 loss）
    )

    # ========== 6. 训练 ==========
    print(f"\n[6/6] Setting up Trainer...")
    training_args = TrainingArguments(
        output_dir=cfg["training"]["output_dir"],
        num_train_epochs=cfg["training"]["num_train_epochs"],
        per_device_train_batch_size=cfg["training"]["per_device_train_batch_size"],
        per_device_eval_batch_size=cfg["training"]["per_device_eval_batch_size"],
        gradient_accumulation_steps=cfg["training"]["gradient_accumulation_steps"],
        learning_rate=cfg["training"]["learning_rate"],
        warmup_ratio=cfg["training"]["warmup_ratio"],
        lr_scheduler_type=cfg["training"]["lr_scheduler_type"],
        weight_decay=cfg["training"]["weight_decay"],
        logging_steps=cfg["training"]["logging_steps"],
        save_steps=cfg["training"]["save_steps"],
        save_total_limit=cfg["training"]["save_total_limit"],
        fp16=cfg["training"]["fp16"],
        gradient_checkpointing=cfg["training"]["gradient_checkpointing"],
        report_to=cfg["training"]["report_to"],
        seed=cfg["training"]["seed"],
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        load_best_model_at_end=False,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )

    print("\n开始训练...\n")
    trainer.train()

    print(f"\n训练完成。LoRA adapter 保存到 {cfg['training']['output_dir']}")
    trainer.save_model()
    tokenizer.save_pretrained(cfg["training"]["output_dir"])


if __name__ == "__main__":
    main()