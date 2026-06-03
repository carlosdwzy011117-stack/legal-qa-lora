"""四方对比：baseline / LoRA / LoRA+RAG(hybrid) / LoRA+RAG(dense)。

用于验证：在端到端 BLEU/ROUGE 上，hybrid 检索的 mean_n_hits 优势是否
转化为实际生成质量提升。

使用前提：你已经跑过两组 RAG 推理：
    1. lora_rag_predictions_full.jsonl       (hybrid 检索)
    2. lora_rag_dense_predictions_full.jsonl (dense 检索)
"""

import argparse
import json
from pathlib import Path

import jieba
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_chinese import Rouge


def tokenize_chinese(text: str) -> list[str]:
    return list(jieba.cut(text))


def evaluate_predictions(pred_path: Path) -> dict:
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
            ref = rec.get("gold", rec.get("reference", "")).strip()
            pred = rec.get("pred", rec.get("prediction", "")).strip()

            if not pred or not ref:
                n_skipped += 1
                continue

            ref_tokens = tokenize_chinese(ref)
            pred_tokens = tokenize_chinese(pred)

            bleu = sentence_bleu(
                [ref_tokens], pred_tokens,
                weights=(0.25, 0.25, 0.25, 0.25),
                smoothing_function=smooth,
            )
            bleu_scores.append(bleu)

            try:
                scores = rouge.get_scores(" ".join(pred_tokens), " ".join(ref_tokens))[0]
                rouge1_scores.append(scores["rouge-1"]["f"])
                rouge2_scores.append(scores["rouge-2"]["f"])
                rougel_scores.append(scores["rouge-l"]["f"])
            except ValueError:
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
    if before == 0:
        return "N/A"
    pct = (after - before) / before * 100
    sign = "+" if pct >= 0 else ""
    return f"{sign}{pct:.1f}%"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="outputs/baseline_predictions_full.jsonl")
    parser.add_argument("--lora", default="outputs/lora_predictions_full.jsonl")
    parser.add_argument("--rag-hybrid", default="outputs/lora_rag_predictions_full.jsonl")
    parser.add_argument("--rag-dense", default="outputs/lora_rag_dense_predictions_full.jsonl")
    parser.add_argument("--output", default="outputs/four_way_comparison.json")
    args = parser.parse_args()

    print("评估四组预测...")
    results = {}
    for name, path in [
        ("baseline", args.baseline),
        ("lora", args.lora),
        ("rag_hybrid", args.rag_hybrid),
        ("rag_dense", args.rag_dense),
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

    # 四方对比表
    print("\n" + "=" * 100)
    print(f"{'Metric':<10} {'baseline':<11} {'LoRA':<11} {'RAG-hybrid':<13} "
          f"{'RAG-dense':<13} {'hybrid vs dense':<16}")
    print("-" * 100)

    metrics = ["bleu-4", "rouge-1", "rouge-2", "rouge-l"]
    rows = {}
    for m in metrics:
        b = results.get("baseline", {}).get(m, 0)
        l = results.get("lora", {}).get(m, 0)
        rh = results.get("rag_hybrid", {}).get(m, 0)
        rd = results.get("rag_dense", {}).get(m, 0)
        rows[m] = {
            "baseline": b, "lora": l, "rag_hybrid": rh, "rag_dense": rd,
        }
        hybrid_vs_dense = format_change(rd, rh) if rd > 0 else "N/A"
        print(f"{m:<10} {b:.4f}      {l:.4f}      {rh:.4f}        "
              f"{rd:.4f}        {hybrid_vs_dense:<16}")
    print("=" * 100)

    # 关键判断：hybrid 是否真的比 dense 好
    if "rag_hybrid" in results and "rag_dense" in results:
        print("\n[关键判断：hybrid vs dense 在端到端的差异]")
        print("\n回顾消融实验：hybrid 和 dense 的 retrieval recall@5 都是 0.7119，")
        print("但 hybrid 的 mean_n_hits=1.93 > dense 的 1.73。")
        print("现在端到端结果：\n")

        wins_hybrid = sum(1 for m in metrics
                          if results["rag_hybrid"][m] > results["rag_dense"][m])
        wins_dense = sum(1 for m in metrics
                         if results["rag_dense"][m] > results["rag_hybrid"][m])

        avg_diff_pct = sum(
            (results["rag_hybrid"][m] - results["rag_dense"][m]) / max(results["rag_dense"][m], 1e-9)
            for m in metrics
        ) / len(metrics) * 100

        print(f"  4 个指标中 hybrid 赢: {wins_hybrid}, dense 赢: {wins_dense}")
        print(f"  hybrid 相对 dense 的平均提升: {avg_diff_pct:+.2f}%")

        if abs(avg_diff_pct) < 1.0:
            print("\n  结论：hybrid 和 dense 端到端 ≈ 等价。")
            print("  解释：retrieval 的 mean_n_hits 优势没在生成层面体现。")
            print("  教训：检索 metric (mean_n_hits) 和端到端 metric (BLEU/ROUGE) 不总是同步。")
            print("  实践建议：用更简单的 dense 检索就够，hybrid 增加了 ~15s 检索时间但没价值。")
        elif avg_diff_pct > 1.0:
            print("\n  结论：hybrid 端到端确实更好。")
            print("  解释：mean_n_hits 多出来的 +0.2 条相关文档真的让模型学到更多。")
            print("  这印证了 RRF 融合的价值不止在 recall。")
        else:
            print("\n  结论：dense 反而比 hybrid 更好（反直觉！）。")
            print("  解释：hybrid 多塞的相关文档可能挤掉了更高质量的 dense top 文档，")
            print("        或者 BM25 引入了噪声（虽然 'mean_n_hits' 高了，但'平均相关度'低了）。")
            print("  教训：检索器堆叠不是免费午餐，简单的语义检索可能就足够。")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.output).open("w", encoding="utf-8") as f:
        json.dump({"raw_results": results, "comparison": rows},
                  f, ensure_ascii=False, indent=2)
    print(f"\n结果保存到 {args.output}")


if __name__ == "__main__":
    main()
