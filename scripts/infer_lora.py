"""
Day 4: LoRA 微调后推理 + 与 baseline 对比

加载 base model + LoRA adapter，在 baseline 跑过的同样 10 条 test 题上推理。
输出 outputs/lora_predictions.jsonl（query / gold / lora_answer）
合并 baseline_predictions.jsonl 输出 outputs/comparison.jsonl（四列对比）

设计要点：
- 与 baseline 推理用完全相同的参数（do_sample=False / system prompt / max_new_tokens），保证公平
- PeftModel.from_pretrained(base, adapter_path) 加载 adapter
- 推理时可以选择 merge_and_unload() 把 LoRA 合并到 base 提速，但保留 adapter 模式更灵活
"""

import json
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM


# ========== 配置（与 baseline 保持一致）==========
BASE_MODEL_PATH = "models/Qwen2.5-1.5B-Instruct"
LORA_ADAPTER_PATH = "outputs/lora-final"
TEST_DATA = "data/processed/test.jsonl"
BASELINE_PREDICTIONS = "outputs/baseline_predictions.jsonl"
LORA_OUTPUT = Path("outputs/lora_predictions.jsonl")
COMPARISON_OUTPUT = Path("outputs/comparison.jsonl")

N_SAMPLES = 10
MAX_NEW_TOKENS = 512
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SYSTEM_PROMPT = "你是一个专业的法律顾问，请根据用户的法律问题给出专业、准确的回答。"


def load_test_samples(path, n):
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            samples.append(json.loads(line))
    return samples


def build_prompt(tokenizer, user_query):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_query},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def generate(model, tokenizer, prompt):
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    input_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            temperature=1.0,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = outputs[0][input_len:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def load_baseline_predictions():
    """加载 baseline 预测，按 id 索引"""
    baselines = {}
    with open(BASELINE_PREDICTIONS, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            baselines[r["id"]] = r["baseline_answer"]
    return baselines


def main():
    print(f"[1/5] Loading tokenizer & base model...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH,
        torch_dtype=torch.float16,
        device_map=DEVICE,
        trust_remote_code=True,
    )
    print(f"      Base model loaded in {time.time() - t0:.1f}s")

    print(f"\n[2/5] Loading LoRA adapter from {LORA_ADAPTER_PATH}...")
    t0 = time.time()
    model = PeftModel.from_pretrained(base_model, LORA_ADAPTER_PATH)
    model.eval()
    print(f"      LoRA loaded in {time.time() - t0:.1f}s")
    print(f"      GPU memory: {torch.cuda.memory_allocated() / 1024**3:.2f} GB\n")

    print(f"[3/5] Loading {N_SAMPLES} test samples...")
    samples = load_test_samples(TEST_DATA, N_SAMPLES)
    baselines = load_baseline_predictions()
    print(f"      Loaded {len(samples)} test samples + {len(baselines)} baseline preds.\n")

    print(f"[4/5] Generating with LoRA model...")
    lora_results = []
    for i, s in enumerate(samples, 1):
        query = s["input"]
        t0 = time.time()
        prompt = build_prompt(tokenizer, query)
        answer = generate(model, tokenizer, prompt)
        elapsed = time.time() - t0
        print(f"  [{i}/{len(samples)}] {elapsed:.1f}s  query: {query[:40]}...")
        lora_results.append({
            "id": s["id"],
            "query": query,
            "gold": s["output"],
            "lora_answer": answer,
        })

    # 保存 LoRA 预测
    with open(LORA_OUTPUT, "w", encoding="utf-8") as f:
        for r in lora_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n      LoRA predictions saved to {LORA_OUTPUT}")

    # 合并 baseline + LoRA 输出对比
    print(f"\n[5/5] Building comparison file...")
    with open(COMPARISON_OUTPUT, "w", encoding="utf-8") as f:
        for r in lora_results:
            comparison = {
                "id": r["id"],
                "query": r["query"],
                "gold": r["gold"],
                "baseline_answer": baselines.get(r["id"], ""),
                "lora_answer": r["lora_answer"],
            }
            f.write(json.dumps(comparison, ensure_ascii=False) + "\n")
    print(f"      Comparison saved to {COMPARISON_OUTPUT}")

    # 打印第一条对比预览
    print("\n" + "=" * 80)
    print("Sample 1 Before/After preview:")
    print("=" * 80)
    print(f"Query: {lora_results[0]['query']}")
    print(f"\n[GOLD]:\n{lora_results[0]['gold'][:300]}...")
    print(f"\n[BASELINE]:\n{baselines.get(lora_results[0]['id'], '')[:300]}...")
    print(f"\n[LoRA]:\n{lora_results[0]['lora_answer'][:300]}...")


if __name__ == "__main__":
    main()