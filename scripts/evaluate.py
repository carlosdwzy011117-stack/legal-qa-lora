"""
Day 5: 用 BLEU/ROUGE 在 test 集上评估 baseline vs LoRA

输入：
  - data/processed/test.jsonl（400 条）
  - models/Qwen2.5-1.5B-Instruct（base）
  - outputs/lora-final（LoRA adapter）

输出：
  - outputs/eval_results.json（指标数字）
  - outputs/baseline_predictions_full.jsonl（baseline 在 400 条上的预测）
  - outputs/lora_predictions_full.jsonl（LoRA 在 400 条上的预测）

设计要点：
- 用 jieba 分词后算 ROUGE（中文必须这么做，否则按字符算指标会偏低）
- BLEU 用 nltk，smoothing 处理避免短句被惩罚
- 同一批 test 跑两遍，确保公平对比（同 prompt / 同 do_sample=False）
- 用 batch=1 推理简单稳定（推理不是瓶颈，评估也不需要省时间）

注意：跑 400 条 × 2 个模型 ≈ 30-60 分钟
"""

import json
import time
from pathlib import Path

import jieba
import nltk
import numpy as np
import torch
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from peft import PeftModel
from rouge_chinese import Rouge
from transformers import AutoModelForCausalLM, AutoTokenizer


# ========== 配置 ==========
BASE_MODEL_PATH = "models/Qwen2.5-1.5B-Instruct"
LORA_ADAPTER_PATH = "outputs/lora-final"
TEST_DATA = "data/processed/test.jsonl"

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

N_EVAL = 100  # 评估 100 条（400 条全跑要 1-2 小时，100 条足够统计稳定）
MAX_NEW_TOKENS = 512
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SYSTEM_PROMPT = "你是一个专业的法律顾问,请根据用户的法律问题给出专业、准确的回答。"


def load_test_samples(path, n):
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            samples.append(json.loads(line))
    return samples


def build_prompt(tokenizer, query):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": query},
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


def chinese_tokenize(text):
    """中文用 jieba 分词，BLEU/ROUGE 才有意义"""
    return list(jieba.cut(text))


def compute_bleu(pred, gold):
    """BLEU-4 with smoothing（短句和零匹配的平滑处理）"""
    pred_tokens = chinese_tokenize(pred)
    gold_tokens = chinese_tokenize(gold)
    if len(pred_tokens) == 0 or len(gold_tokens) == 0:
        return 0.0
    smoothing = SmoothingFunction().method1
    return sentence_bleu(
        [gold_tokens],
        pred_tokens,
        weights=(0.25, 0.25, 0.25, 0.25),
        smoothing_function=smoothing,
    )


def compute_rouge(pred, gold, rouge_obj):
    """ROUGE-1/2/L"""
    pred_tokens = " ".join(chinese_tokenize(pred))
    gold_tokens = " ".join(chinese_tokenize(gold))
    if not pred_tokens or not gold_tokens:
        return {"rouge-1": 0.0, "rouge-2": 0.0, "rouge-l": 0.0}
    try:
        scores = rouge_obj.get_scores(pred_tokens, gold_tokens)[0]
        return {
            "rouge-1": scores["rouge-1"]["f"],
            "rouge-2": scores["rouge-2"]["f"],
            "rouge-l": scores["rouge-l"]["f"],
        }
    except Exception:
        return {"rouge-1": 0.0, "rouge-2": 0.0, "rouge-l": 0.0}


def run_inference(model, tokenizer, samples, model_name):
    """跑推理 + 保存结果"""
    preds = []
    print(f"\n[{model_name}] Inference on {len(samples)} samples...")
    for i, s in enumerate(samples, 1):
        if i % 10 == 0:
            print(f"  [{model_name}] {i}/{len(samples)}")
        prompt = build_prompt(tokenizer, s["input"])
        ans = generate(model, tokenizer, prompt)
        preds.append({
            "id": s["id"],
            "query": s["input"],
            "gold": s["output"],
            "pred": ans,
        })
    return preds


def evaluate(preds, label):
    """算 BLEU / ROUGE 指标，返回平均值"""
    print(f"\nEvaluating {label}...")
    rouge_obj = Rouge()
    bleu_scores = []
    rouge_scores = {"rouge-1": [], "rouge-2": [], "rouge-l": []}

    for p in preds:
        bleu_scores.append(compute_bleu(p["pred"], p["gold"]))
        r = compute_rouge(p["pred"], p["gold"], rouge_obj)
        for k in rouge_scores:
            rouge_scores[k].append(r[k])

    results = {
        "BLEU-4": float(np.mean(bleu_scores)),
        "ROUGE-1": float(np.mean(rouge_scores["rouge-1"])),
        "ROUGE-2": float(np.mean(rouge_scores["rouge-2"])),
        "ROUGE-L": float(np.mean(rouge_scores["rouge-l"])),
        "N": len(preds),
    }
    print(f"  BLEU-4:  {results['BLEU-4']:.4f}")
    print(f"  ROUGE-1: {results['ROUGE-1']:.4f}")
    print(f"  ROUGE-2: {results['ROUGE-2']:.4f}")
    print(f"  ROUGE-L: {results['ROUGE-L']:.4f}")
    return results


def main():
    print("=" * 80)
    print(f"Day 5: 评估 baseline vs LoRA（{N_EVAL} 条 test 样本）")
    print("=" * 80)

    # 加载数据
    samples = load_test_samples(TEST_DATA, N_EVAL)
    print(f"\n[1/4] Loaded {len(samples)} test samples")

    # 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)

    # ========== Baseline 推理 ==========
    print("\n[2/4] Loading baseline model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH,
        torch_dtype=torch.float16,
        device_map=DEVICE,
        trust_remote_code=True,
    )
    base_model.eval()
    t0 = time.time()
    baseline_preds = run_inference(base_model, tokenizer, samples, "baseline")
    print(f"  Baseline inference done in {(time.time() - t0) / 60:.1f} min")

    with open(OUTPUT_DIR / "baseline_predictions_full.jsonl", "w", encoding="utf-8") as f:
        for p in baseline_preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    # ========== LoRA 推理 ==========
    print("\n[3/4] Loading LoRA adapter...")
    lora_model = PeftModel.from_pretrained(base_model, LORA_ADAPTER_PATH)
    lora_model.eval()
    t0 = time.time()
    lora_preds = run_inference(lora_model, tokenizer, samples, "LoRA")
    print(f"  LoRA inference done in {(time.time() - t0) / 60:.1f} min")

    with open(OUTPUT_DIR / "lora_predictions_full.jsonl", "w", encoding="utf-8") as f:
        for p in lora_preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    # ========== 评估 ==========
    print("\n[4/4] Computing metrics...")
    baseline_metrics = evaluate(baseline_preds, "Baseline")
    lora_metrics = evaluate(lora_preds, "LoRA")

    # 算改进百分比
    improvements = {}
    for k in ["BLEU-4", "ROUGE-1", "ROUGE-2", "ROUGE-L"]:
        if baseline_metrics[k] > 0:
            improvements[k] = (lora_metrics[k] - baseline_metrics[k]) / baseline_metrics[k] * 100
        else:
            improvements[k] = 0.0

    # 输出对比表格
    print("\n" + "=" * 80)
    print(f"{'Metric':<10} {'Baseline':<12} {'LoRA':<12} {'Δ%':<10}")
    print("-" * 80)
    for k in ["BLEU-4", "ROUGE-1", "ROUGE-2", "ROUGE-L"]:
        print(f"{k:<10} {baseline_metrics[k]:<12.4f} {lora_metrics[k]:<12.4f} {improvements[k]:+.1f}%")
    print("=" * 80)

    # 保存结果
    results = {
        "n_samples": N_EVAL,
        "baseline": baseline_metrics,
        "lora": lora_metrics,
        "improvements_pct": improvements,
    }
    with open(OUTPUT_DIR / "eval_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to {OUTPUT_DIR / 'eval_results.json'}")


if __name__ == "__main__":
    main()