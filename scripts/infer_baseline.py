"""
Day 2: Baseline 推理

加载原始 Qwen2.5-1.5B-Instruct（未微调），在 test.jsonl 上跑 N 条样本推理。
输出保存到 outputs/baseline_predictions.jsonl，供 Day 5 微调后做 before/after 对比。

设计要点：
- 推理时不需要 gradient，用 torch.no_grad() + model.eval() 省显存
- 用 fp16 (torch.float16) 而不是 fp32：5070 Ti 显存够但 fp16 推理快一倍
- chat template：Qwen2.5-Instruct 是对话模型，必须用 tokenizer.apply_chat_template 拼 prompt
  否则模型不知道这是 user query，回答质量会大幅下降
- max_new_tokens=512：法律答案普遍较长，给足空间
- do_sample=False + temperature=1.0：deterministic 推理便于复现
"""

import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


# ========== 配置 ==========
MODEL_PATH = "models/Qwen2.5-1.5B-Instruct"
TEST_DATA = "data/processed/test.jsonl"
OUTPUT_PATH = Path("outputs/baseline_predictions.jsonl")
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

N_SAMPLES = 10           # 先跑 10 条，速度可控
MAX_NEW_TOKENS = 512
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_test_samples(path, n):
    """加载前 n 条 test 样本"""
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            samples.append(json.loads(line))
    return samples


def build_prompt(tokenizer, user_query):
    """
    用 Qwen2.5 的 chat template 拼 prompt。
    Qwen 的 template 会自动加 <|im_start|>system 等特殊 token。
    """
    messages = [
        {"role": "system", "content": "你是一个专业的法律顾问，请根据用户的法律问题给出专业、准确的回答。"},
        {"role": "user", "content": user_query},
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,  # 让模型从 assistant 开始生成
    )
    return prompt


def generate(model, tokenizer, prompt):
    """单条生成"""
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

    # 只取生成的部分（去掉 prompt）
    generated = outputs[0][input_len:]
    answer = tokenizer.decode(generated, skip_special_tokens=True)
    return answer.strip()


def main():
    print(f"[1/4] Loading tokenizer & model from {MODEL_PATH}...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.float16,
        device_map=DEVICE,
        trust_remote_code=True,
    )
    model.eval()
    print(f"      Loaded in {time.time() - t0:.1f}s. Device: {DEVICE}")
    print(f"      Model dtype: {next(model.parameters()).dtype}")

    # 显存占用
    if DEVICE == "cuda":
        mem_gb = torch.cuda.memory_allocated() / 1024**3
        print(f"      GPU memory: {mem_gb:.2f} GB\n")

    print(f"[2/4] Loading {N_SAMPLES} test samples from {TEST_DATA}...")
    samples = load_test_samples(TEST_DATA, N_SAMPLES)
    print(f"      Loaded {len(samples)} samples.\n")

    print(f"[3/4] Generating answers...")
    results = []
    for i, s in enumerate(samples, 1):
        query = s["input"]
        gold = s["output"]

        t0 = time.time()
        prompt = build_prompt(tokenizer, query)
        answer = generate(model, tokenizer, prompt)
        elapsed = time.time() - t0

        print(f"  [{i}/{len(samples)}] {elapsed:.1f}s  query: {query[:40]}...")

        results.append({
            "id": s["id"],
            "query": query,
            "gold": gold,
            "baseline_answer": answer,
        })

    print(f"\n[4/4] Saving to {OUTPUT_PATH}...")
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Done. {len(results)} samples saved.\n")

    # 打印第一条结果给你预览
    print("=" * 80)
    print("Sample 1 preview:")
    print("=" * 80)
    print(f"Query: {results[0]['query']}")
    print(f"\nGold: {results[0]['gold'][:200]}...")
    print(f"\nBaseline: {results[0]['baseline_answer'][:300]}...")


if __name__ == "__main__":
    main()