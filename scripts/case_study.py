"""挑选 LoRA+RAG 修复 LoRA-only 错误的最强 case。

策略：
    对每条 test 样本，对比 LoRA-only 和 LoRA+RAG 的预测，找出 LoRA+RAG
    显著更好的 case。"好"的衡量维度：

    1. 法条号修复 (硬证据)
       - gold 含法条号 X
       - LoRA-only pred 不含 X（或引了错的法条号）
       - LoRA+RAG pred 含 X
       这是 RAG 价值的最强证明，权重最高。

    2. ROUGE-L 提升大 (软证据)
       - 单条样本的 ROUGE-L 提升 > 0.2

    3. 检索证据 (可解释性)
       - 把 retrieved_doc_ids 里命中法条号的文档抽出来
       - 证明"模型确实是从检索文档学到的，不是凑巧"

输出：
    outputs/case_studies.md - 适合直接放进 README / NOTES.md 的 markdown
"""

import argparse
import json
import re
from pathlib import Path

import jieba
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_chinese import Rouge


# 沿用 retrieval_ablation.py 的法条号正则
LAW_ARTICLE_PATTERN = r"《[^》]{2,15}》第[0-9零一二三四五六七八九十百千]+条"


def extract_law_refs(text: str) -> set[str]:
    """抽法条号集合（标准化：去空白）。"""
    refs = set()
    for m in re.findall(LAW_ARTICLE_PATTERN, text):
        refs.add(re.sub(r"\s+", "", m))
    return refs


def tokenize_chinese(text: str) -> list[str]:
    return list(jieba.cut(text))


def compute_metrics(pred: str, gold: str) -> dict:
    """单条样本的 BLEU-4 和 ROUGE-L。"""
    smooth = SmoothingFunction().method1
    rouge = Rouge()

    if not pred.strip() or not gold.strip():
        return {"bleu-4": 0.0, "rouge-l": 0.0}

    pred_tokens = tokenize_chinese(pred)
    gold_tokens = tokenize_chinese(gold)
    bleu = sentence_bleu(
        [gold_tokens], pred_tokens,
        weights=(0.25, 0.25, 0.25, 0.25),
        smoothing_function=smooth,
    )

    try:
        scores = rouge.get_scores(" ".join(pred_tokens), " ".join(gold_tokens))[0]
        rougel = scores["rouge-l"]["f"]
    except ValueError:
        rougel = 0.0

    return {"bleu-4": bleu, "rouge-l": rougel}


def load_jsonl_by_query(path: Path) -> dict:
    """加载 jsonl，按 query 文本索引为 dict 方便联表。

    用 query 而非 id 做 key 的原因：不同的推理脚本可能没保留 id，但 query
    是 test 样本本身，所有文件都必有，且内容一致（同一条 test）。

    兼容两套字段名约定（query/input、gold/reference、pred/prediction）。
    """
    out = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            # 字段兼容
            query = rec.get("query", rec.get("input", "")).strip()
            if not query:
                continue
            out[query] = {
                "id": rec.get("id", ""),  # 可能缺失
                "query": query,
                "gold": rec.get("gold", rec.get("reference", "")),
                "pred": rec.get("pred", rec.get("prediction", "")),
                "retrieved_doc_ids": rec.get("retrieved_doc_ids", []),
            }
    return out


def load_kb_by_id(path: Path) -> dict:
    """加载知识库，按 doc_id 索引。"""
    out = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            out[rec["doc_id"]] = rec
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora", default="outputs/lora_predictions_full.jsonl")
    parser.add_argument("--lora-rag", default="outputs/lora_rag_predictions_full.jsonl")
    parser.add_argument("--kb", default="data/processed/knowledge_base.jsonl")
    parser.add_argument("--top-n", type=int, default=5, help="挑前 N 个最强 case")
    parser.add_argument("--output", default="outputs/case_studies.md")
    args = parser.parse_args()

    print("加载预测和知识库...")
    lora_data = load_jsonl_by_query(Path(args.lora))
    rag_data = load_jsonl_by_query(Path(args.lora_rag))
    kb = load_kb_by_id(Path(args.kb))

    # 只看两边都有的 query
    common_queries = set(lora_data.keys()) & set(rag_data.keys())
    print(f"两个预测文件共 {len(common_queries)} 条 query 重合")

    # 对每条 case 评分
    print("分析每条 case...")
    candidates = []
    for query in common_queries:
        lora = lora_data[query]
        rag = rag_data[query]

        # gold 应该一致（同一条 test 样本）；若不一致以 lora 文件的 gold 为准
        gold = lora["gold"]
        sample_id = lora["id"] or rag["id"] or query[:40]  # 用 query 前缀做 fallback id

        gold_refs = extract_law_refs(gold)
        lora_refs = extract_law_refs(lora["pred"])
        rag_refs = extract_law_refs(rag["pred"])

        # 维度 1：法条号修复
        fixed_refs = (gold_refs & rag_refs) - lora_refs  # RAG 引对了、LoRA 没引的
        lost_refs = (gold_refs & lora_refs) - rag_refs   # RAG 反而漏了的（罕见但要看）

        # 维度 2：ROUGE-L 差异
        lora_metrics = compute_metrics(lora["pred"], gold)
        rag_metrics = compute_metrics(rag["pred"], gold)
        rougel_delta = rag_metrics["rouge-l"] - lora_metrics["rouge-l"]
        bleu_delta = rag_metrics["bleu-4"] - lora_metrics["bleu-4"]

        # 维度 3：检索证据 - 哪些检索到的文档含有 fixed_refs 中的法条号
        retrieved_with_refs = []
        for doc_id in rag["retrieved_doc_ids"]:
            if doc_id in kb:
                doc_refs = extract_law_refs(kb[doc_id]["answer"])
                matched = doc_refs & fixed_refs
                if matched:
                    retrieved_with_refs.append({
                        "doc_id": doc_id,
                        "matched_refs": list(matched),
                        "doc_question": kb[doc_id]["text"][:100],
                        "doc_answer_excerpt": kb[doc_id]["answer"][:200],
                    })

        # 综合得分：法条号修复给重权，ROUGE-L 给次权
        # 公式：score = 1.0 * |fixed_refs| + 2.0 * max(0, rougel_delta) - 1.0 * |lost_refs|
        score = (
            1.0 * len(fixed_refs)
            + 2.0 * max(0, rougel_delta)
            - 1.0 * len(lost_refs)
        )

        candidates.append({
            "id": sample_id,
            "query": query,
            "gold": gold,
            "lora_pred": lora["pred"],
            "rag_pred": rag["pred"],
            "gold_refs": list(gold_refs),
            "lora_refs": list(lora_refs),
            "rag_refs": list(rag_refs),
            "fixed_refs": list(fixed_refs),
            "lost_refs": list(lost_refs),
            "lora_rougel": lora_metrics["rouge-l"],
            "rag_rougel": rag_metrics["rouge-l"],
            "rougel_delta": rougel_delta,
            "lora_bleu": lora_metrics["bleu-4"],
            "rag_bleu": rag_metrics["bleu-4"],
            "bleu_delta": bleu_delta,
            "retrieved_with_refs": retrieved_with_refs,
            "score": score,
        })

    # 按 score 排序
    candidates.sort(key=lambda x: x["score"], reverse=True)

    # 同时找几个反例：RAG 反而比 LoRA 差的（lost_refs > 0 或 rougel_delta < -0.1）
    failures = [c for c in candidates if c["lost_refs"] or c["rougel_delta"] < -0.1]
    failures.sort(key=lambda x: x["rougel_delta"])  # 最差的在前

    # 生成 markdown
    print(f"生成 case study 报告（top-{args.top_n} 成功 + top-2 失败）...")
    md_lines = []
    md_lines.append("# LoRA+RAG Case Study\n")
    md_lines.append(f"基于 100 条 test 样本，按『法条号修复数 + 2 * ROUGE-L 提升 - 法条号丢失数』")
    md_lines.append(f"综合排序，挑出 LoRA+RAG 相对 LoRA-only 提升最强的 {args.top_n} 个 case，")
    md_lines.append("以及 RAG 反而变差的 2 个失败 case。\n")

    md_lines.append("## 全局统计\n")
    n_fixed = sum(1 for c in candidates if c["fixed_refs"])
    n_lost = sum(1 for c in candidates if c["lost_refs"])
    n_improved_rougel = sum(1 for c in candidates if c["rougel_delta"] > 0.05)
    n_worsened_rougel = sum(1 for c in candidates if c["rougel_delta"] < -0.05)
    md_lines.append(f"- 法条号被 RAG 修复（LoRA 没引或引错，RAG 引对）的样本数：**{n_fixed} / {len(candidates)}**")
    md_lines.append(f"- 法条号被 RAG 丢失（LoRA 引对了，RAG 反而漏）的样本数：**{n_lost} / {len(candidates)}**")
    md_lines.append(f"- ROUGE-L 提升 > 0.05 的样本数：**{n_improved_rougel} / {len(candidates)}**")
    md_lines.append(f"- ROUGE-L 下降 > 0.05 的样本数：**{n_worsened_rougel} / {len(candidates)}**\n")

    md_lines.append(f"## Top-{args.top_n} 成功 case（LoRA+RAG 显著优于 LoRA-only）\n")

    for rank, c in enumerate(candidates[:args.top_n], 1):
        md_lines.append(f"### Case {rank}: id={c['id']}\n")
        md_lines.append(f"**综合得分**: {c['score']:.3f}")
        md_lines.append(f"  - 修复法条号: {c['fixed_refs'] or '无'}")
        md_lines.append(f"  - ROUGE-L: {c['lora_rougel']:.3f} → {c['rag_rougel']:.3f} (Δ={c['rougel_delta']:+.3f})")
        md_lines.append(f"  - BLEU-4: {c['lora_bleu']:.3f} → {c['rag_bleu']:.3f} (Δ={c['bleu_delta']:+.3f})\n")

        md_lines.append(f"**Query**: {c['query']}\n")
        md_lines.append(f"**Gold (参考答案)**:\n```\n{c['gold']}\n```\n")
        md_lines.append(f"**LoRA-only 预测**:\n```\n{c['lora_pred']}\n```\n")
        md_lines.append(f"**LoRA+RAG 预测**:\n```\n{c['rag_pred']}\n```\n")

        if c["retrieved_with_refs"]:
            md_lines.append("**检索证据**（命中法条号的检索文档）:\n")
            for rdoc in c["retrieved_with_refs"]:
                md_lines.append(f"- `{rdoc['doc_id']}` 命中 {rdoc['matched_refs']}")
                md_lines.append(f"  - 文档问题: {rdoc['doc_question']}...")
                md_lines.append(f"  - 文档答案片段: {rdoc['doc_answer_excerpt']}...\n")
        md_lines.append("---\n")

    if failures[:2]:
        md_lines.append(f"## 失败 case（LoRA+RAG 反而比 LoRA-only 差，{min(2, len(failures))} 个）\n")
        md_lines.append("这些 case 暴露 RAG 的局限：检索引入噪声、模型被不相关文档误导。"
                       "面试时讲清楚这些反例 比只讲成功案例更有说服力。\n")
        for rank, c in enumerate(failures[:2], 1):
            md_lines.append(f"### Failure {rank}: id={c['id']}\n")
            md_lines.append(f"- ROUGE-L: {c['lora_rougel']:.3f} → {c['rag_rougel']:.3f} (Δ={c['rougel_delta']:+.3f})")
            md_lines.append(f"- 丢失法条号: {c['lost_refs'] or '无'}")
            md_lines.append(f"- BLEU-4: {c['lora_bleu']:.3f} → {c['rag_bleu']:.3f}\n")
            md_lines.append(f"**Query**: {c['query']}\n")
            md_lines.append(f"**Gold**:\n```\n{c['gold']}\n```\n")
            md_lines.append(f"**LoRA-only**:\n```\n{c['lora_pred']}\n```\n")
            md_lines.append(f"**LoRA+RAG**:\n```\n{c['rag_pred']}\n```\n")
            md_lines.append("---\n")

    output = "\n".join(md_lines)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(output, encoding="utf-8")
    print(f"\n报告保存到 {args.output}")

    # 终端打印汇总
    print("\n" + "=" * 70)
    print(f"全局统计:")
    print(f"  法条号修复: {n_fixed}/{len(candidates)}")
    print(f"  法条号丢失: {n_lost}/{len(candidates)}")
    print(f"  ROUGE-L 提升 > 0.05: {n_improved_rougel}/{len(candidates)}")
    print(f"  ROUGE-L 下降 > 0.05: {n_worsened_rougel}/{len(candidates)}")
    print("=" * 70)
    print(f"\nTop-{args.top_n} case 的 id:")
    for c in candidates[:args.top_n]:
        print(f"  {c['id']}: score={c['score']:.3f}, "
              f"fixed_refs={len(c['fixed_refs'])}, rougel_delta={c['rougel_delta']:+.3f}")


if __name__ == "__main__":
    main()
