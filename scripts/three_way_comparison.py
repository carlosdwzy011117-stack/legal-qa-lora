"""汇总三方对比：baseline vs LoRA vs LoRA+RAG。

使用方法：
    在跑完 evaluate.py 三次（每次指定不同的 --pred）后，运行本脚本生成汇总表。

    或者：本脚本内部直接调用 evaluate.py 的核心函数（如果 evaluate.py 把
    评估逻辑抽成函数，可以 import；否则按下面的"独立模式"用）。

独立模式：直接读取已存在的预测文件，用同样的评估逻辑算指标。
"""

import argparse
import json
from pathlib import Path

import jieba
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_chinese import Rouge


def tokenize_chinese(text: str) -> list[str]:
    """jieba 分词后用空格分隔——与 Day 5 evaluate.py 一致。"""
    return list(jieba.cut(text))


def evaluate_predictions(pred_path: Path) -> dict:
    """计算一个预测文件的 BLEU-4 和 ROUGE-1/2/L。

    预测文件格式（每行一条）：
        {"input": ..., "reference": ..., "prediction": ...}
    """
    smooth = SmoothingFunction().method1
    rouge = Rouge()

    bleu_scores = []
    rouge1_scores = []
    rouge2_scores = []
    rougel_scores = []

    n_skipped = 0

    with pred_path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            # 兼容两套字段名约定：
            # - Day 5 evaluate.py: query/gold/pred
            # - 早期 infer_lora_rag.py: input/reference/prediction
            ref = rec.get("gold", rec.get("reference", "")).strip()
            pred = rec.get("pred", rec.get("prediction", "")).strip()

            if not pred or not ref:
                n_skipped += 1
                continue

            # 分词
            ref_tokens = tokenize_chinese(ref)
            pred_tokens = tokenize_chinese(pred)

            # BLEU-4
            bleu = sentence_bleu(
                [ref_tokens], pred_tokens,
                weights=(0.25, 0.25, 0.25, 0.25),
                smoothing_function=smooth,
            )
            bleu_scores.append(bleu)

            # ROUGE：rouge_chinese 期望空格分隔
            ref_str = " ".join(ref_tokens)
            pred_str = " ".join(pred_tokens)
            try:
                scores = rouge.get_scores(pred_str, ref_str)[0]
                rouge1_scores.append(scores["rouge-1"]["f"])
                rouge2_scores.append(scores["rouge-2"]["f"])
                rougel_scores.append(scores["rouge-l"]["f"])
            except ValueError:
                # rouge_chinese 在某些极端情况下会抛错（如空字符串）
                n_skipped += 1
                continue

    n = len(bleu_scores)
    return {
        "n_evaluated": n,
        "n_skipped": n_skipped,
        "bleu-4": sum(bleu_scores) / n if n else 0.0,
        "rouge-1": sum(rouge1_scores) / n if n else 0.0,
        "rouge-2": sum(rouge2_scores) / n if n else 0.0,
        "rouge-l": sum(rougel_scores) / n if n else 0.0,
    }


def format_change(before: float, after: float) -> str:
    """格式化变化：'+30.8%' 或 '-5.2%'。"""
    if before == 0:
        return "N/A"
    pct = (after - before) / before * 100
    sign = "+" if pct >= 0 else ""
    return f"{sign}{pct:.1f}%"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--baseline",
        default="outputs/baseline_predictions_full.jsonl",
    )
    parser.add_argument(
        "--lora",
        default="outputs/lora_predictions_full.jsonl",
    )
    parser.add_argument(
        "--lora-rag",
        default="outputs/lora_rag_predictions_full.jsonl",
    )
    parser.add_argument(
        "--output",
        default="outputs/three_way_comparison.json",
    )
    args = parser.parse_args()

    print("评估三组预测...")
    results = {}
    for name, path in [
        ("baseline", args.baseline),
        ("lora", args.lora),
        ("lora_rag", args.lora_rag),
    ]:
        p = Path(path)
        if not p.exists():
            print(f"  跳过 {name}（{path} 不存在）")
            continue
        print(f"  评估 {name}: {path}")
        results[name] = evaluate_predictions(p)
        r = results[name]
        print(f"    n={r['n_evaluated']}, BLEU-4={r['bleu-4']:.4f}, "
              f"ROUGE-1={r['rouge-1']:.4f}, ROUGE-2={r['rouge-2']:.4f}, "
              f"ROUGE-L={r['rouge-l']:.4f}")

    # 汇总表
    print("\n" + "=" * 90)
    print(f"{'Metric':<12} {'baseline':<12} {'LoRA':<12} {'LoRA+RAG':<14} "
          f"{'L vs B':<12} {'L+R vs L':<12}")
    print("-" * 90)

    metrics = ["bleu-4", "rouge-1", "rouge-2", "rouge-l"]
    rows = {}
    for m in metrics:
        b = results.get("baseline", {}).get(m, 0)
        l = results.get("lora", {}).get(m, 0)
        lr = results.get("lora_rag", {}).get(m, 0)
        rows[m] = {
            "baseline": b, "lora": l, "lora_rag": lr,
            "lora_vs_baseline": format_change(b, l),
            "lora_rag_vs_lora": format_change(l, lr),
        }
        print(f"{m:<12} {b:.4f}       {l:.4f}       {lr:.4f}         "
              f"{format_change(b, l):<12} {format_change(l, lr):<12}")
    print("=" * 90)

    # Hypothesis 验证
    print("\n[Hypothesis 验证]")
    if "lora" in results and "lora_rag" in results:
        r1_change = (rows["rouge-1"]["lora_rag"] - rows["rouge-1"]["lora"]) / max(rows["rouge-1"]["lora"], 1e-9)
        r2_change = (rows["rouge-2"]["lora_rag"] - rows["rouge-2"]["lora"]) / max(rows["rouge-2"]["lora"], 1e-9)
        rl_change = (rows["rouge-l"]["lora_rag"] - rows["rouge-l"]["lora"]) / max(rows["rouge-l"]["lora"], 1e-9)

        print(f"  ROUGE-1 提升率（L+R vs L）: {r1_change*100:+.1f}%")
        print(f"  ROUGE-2 提升率（L+R vs L）: {r2_change*100:+.1f}%")
        print(f"  ROUGE-L 提升率（L+R vs L）: {rl_change*100:+.1f}%")

        if r2_change > rl_change:
            print("  ✓ 假设成立：ROUGE-2 提升 > ROUGE-L 提升")
            print("    解释：RAG 主要补 SFT 短板（精确法条号），体现在 n-gram 匹配上")
        else:
            print("  ✗ 假设不成立：ROUGE-2 提升 ≤ ROUGE-L 提升")
            print("    可能解释：")
            print("    - 检索质量不够好，模型没用上检索到的法条号")
            print("    - LoRA 已经把法条号学得太死，RAG 的影响被覆盖")
            print("    - 检索文档其实主要在帮助『结构』而不是『事实』")

    # 保存
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump({
            "raw_results": results,
            "comparison": rows,
        }, f, ensure_ascii=False, indent=2)
    print(f"\n汇总结果保存到 {output_path}")


if __name__ == "__main__":
    main()
