"""检索器消融实验：BM25 vs Dense vs Hybrid。

在 test.jsonl 的 100 条样本上跑三种检索器，用"法条号弱标签"评估 recall@5。

弱标签设计（写进 NOTES.md）：
    - 从 test 样本的 reference output 抽出所有"《XX法》第X条"模式的法条号
    - 检索得到的 top-5 文档中，只要任意一条的 answer 字段包含至少 1 个匹配的
      法条号，该 query 算"命中"
    - 局限：偏向"提到同样法条号 = 相关"。这会低估语义相似但不引法条的好文档。
      但在法律 QA 场景下，引同样法条是相关性的强信号。

输出：
    outputs/retrieval_ablation.json
    {
        "bm25":   {"recall@5": 0.XX, "mean_hits@5": 0.XX, "n_evaluated": N},
        "dense":  ...,
        "hybrid": ...,
        "per_query_hits": [...]  # 用于分析哪种 query 是哪种检索器赢
    }
"""

# 让 `python scripts/xxx.py` 能找到 src.* —— 把项目根目录加到 sys.path
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import json
import re
import time
from collections import defaultdict


# 法条号正则：匹配《XX法》第X条/款/项 的常见变体
# 设计原则：宁可漏召（不匹配）也不能错抽（抽到不相关的）
LAW_ARTICLE_PATTERNS = [
    # 《民法典》第1062条 / 《刑法》第264条
    r"《[^》]{2,15}》第[0-9零一二三四五六七八九十百千]+条",
    # 《民法典》第一千零六十二条（中文数字版）
    # 上面的 pattern 已覆盖（条字前面的字符类包含中文数字）
]


def extract_law_refs(text: str) -> set[str]:
    """从文本抽取所有法条号引用，返回标准化后的集合。

    标准化：去掉所有空白字符，统一中英文标点。

    Args:
        text: 待抽取文本（通常是 reference output 或检索到的 answer）

    Returns:
        set of normalized law references, e.g. {"《民法典》第1062条", ...}
    """
    refs = set()
    for pattern in LAW_ARTICLE_PATTERNS:
        for m in re.findall(pattern, text):
            # 标准化：去空白
            normalized = re.sub(r"\s+", "", m)
            refs.add(normalized)
    return refs


def load_jsonl(path: Path) -> list[dict]:
    """加载 jsonl 文件为 list of dict."""
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return records


def build_corpus_dict(kb_records: list[dict]) -> dict:
    """把 knowledge_base.jsonl 转成 retriever 接口期望的 dict 格式。

    Returns:
        dict, doc_id -> {"title": "", "text": <input>}
        额外返回 doc_id -> answer 的映射（用于召回率评估时查 answer 里的法条号）
    """
    corpus = {}
    answers = {}
    for rec in kb_records:
        doc_id = rec["doc_id"]
        corpus[doc_id] = {"title": rec.get("title", ""), "text": rec["text"]}
        answers[doc_id] = rec["answer"]
    return corpus, answers


def evaluate_retriever(
    retriever,
    name: str,
    test_records: list[dict],
    answers: dict,
    top_k: int = 5,
) -> dict:
    """评估单个检索器的 recall@k。

    对每条 test query：
        1. 从 reference output 抽出法条号集合 gold_refs
        2. 如果 gold_refs 为空（reference 里没引法条），跳过该 query（不算入分母）
        3. 检索 top-k，对每条文档抽 answer 里的法条号
        4. hit = (任意一条 doc 的 refs 与 gold_refs 有交集)
        5. n_hits = (有多少条 doc 与 gold_refs 有交集)

    Returns:
        {"name": str, "recall@k": float, "mean_n_hits@k": float,
         "n_evaluated": int, "n_skipped": int, "per_query": list}
    """
    print(f"\n[评估 {name}] 在 {len(test_records)} 条 test query 上跑 top-{top_k}...")
    start = time.time()

    n_hit = 0
    total_n_hits = 0
    n_evaluated = 0
    n_skipped = 0
    per_query = []

    for i, rec in enumerate(test_records):
        query = rec["input"]
        reference = rec["output"]

        gold_refs = extract_law_refs(reference)
        if not gold_refs:
            n_skipped += 1
            continue

        n_evaluated += 1
        retrieved = retriever.search(query, top_k=top_k)

        # 对每条 retrieved 文档，看它的 answer 里有没有 gold_refs
        doc_n_hits = 0
        retrieved_refs_per_doc = []
        for doc_id, score in retrieved:
            doc_refs = extract_law_refs(answers[doc_id])
            overlap = gold_refs & doc_refs
            retrieved_refs_per_doc.append({
                "doc_id": doc_id,
                "score": score,
                "matched_refs": list(overlap),
            })
            if overlap:
                doc_n_hits += 1

        is_hit = doc_n_hits > 0
        if is_hit:
            n_hit += 1
        total_n_hits += doc_n_hits

        per_query.append({
            "query_idx": i,
            "query": query[:80],  # 截断节省空间
            "gold_refs": list(gold_refs),
            "is_hit": is_hit,
            "doc_n_hits": doc_n_hits,
            "retrieved": retrieved_refs_per_doc,
        })

        if (i + 1) % 20 == 0:
            print(f"  进度 {i+1}/{len(test_records)}, "
                  f"当前 recall@{top_k}={n_hit/max(n_evaluated,1):.3f}")

    elapsed = time.time() - start

    result = {
        "name": name,
        "recall@k": n_hit / max(n_evaluated, 1),
        "mean_n_hits@k": total_n_hits / max(n_evaluated, 1),
        "n_evaluated": n_evaluated,
        "n_skipped": n_skipped,
        "top_k": top_k,
        "elapsed_sec": elapsed,
    }
    print(f"  {name}: recall@{top_k}={result['recall@k']:.4f}, "
          f"mean_n_hits={result['mean_n_hits@k']:.2f}, "
          f"耗时 {elapsed:.1f}s")
    return result, per_query


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--kb",
        default="data/processed/knowledge_base.jsonl",
        help="知识库路径",
    )
    parser.add_argument(
        "--test",
        default="data/processed/test.jsonl",
        help="测试集路径",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--n-test", type=int, default=100,
                        help="评估多少条 test query（与 Day 5 评估保持一致）")
    parser.add_argument(
        "--output",
        default="outputs/retrieval_ablation.json",
        help="输出结果路径",
    )
    args = parser.parse_args()

    # Step 1: 加载数据
    print("[1/4] 加载数据...")
    kb_records = load_jsonl(Path(args.kb))
    test_records = load_jsonl(Path(args.test))[:args.n_test]
    print(f"  知识库: {len(kb_records)} 条")
    print(f"  测试集: {len(test_records)} 条（取前 {args.n_test}）")

    corpus, answers = build_corpus_dict(kb_records)

    # Step 2: 建索引
    print("\n[2/4] 建索引（BM25 + Dense）...")
    from src.retrievers import BM25Retriever, DenseRetriever, HybridRetriever

    bm25 = BM25Retriever()
    print("  BM25 索引中...")
    t0 = time.time()
    bm25.index(corpus)
    print(f"  BM25 索引完成，耗时 {time.time()-t0:.1f}s")

    dense = DenseRetriever()
    print("  Dense 索引中（含编码 + FAISS 构建）...")
    t0 = time.time()
    dense.index(corpus)
    print(f"  Dense 索引完成，耗时 {time.time()-t0:.1f}s")

    hybrid = HybridRetriever(bm25=bm25, dense=dense, k=60, pool_size=100)

    # Step 3: 三组评估
    print(f"\n[3/4] 评估三组检索器（top-{args.top_k}）...")
    results = {}
    per_query_all = {}

    for name, retriever in [
        ("bm25", bm25),
        ("dense", dense),
        ("hybrid", hybrid),
    ]:
        result, per_query = evaluate_retriever(
            retriever, name, test_records, answers, top_k=args.top_k,
        )
        results[name] = result
        per_query_all[name] = per_query

    # Step 4: 汇总输出
    print("\n[4/4] 汇总结果...")
    print("\n" + "=" * 60)
    print(f"{'Retriever':<10} {'recall@5':<12} {'mean_hits@5':<14} {'time':<10}")
    print("-" * 60)
    for name in ["bm25", "dense", "hybrid"]:
        r = results[name]
        print(f"{name:<10} {r['recall@k']:.4f}       "
              f"{r['mean_n_hits@k']:.2f}           "
              f"{r['elapsed_sec']:.1f}s")
    print("=" * 60)
    print(f"n_evaluated: {results['bm25']['n_evaluated']} "
          f"(n_skipped: {results['bm25']['n_skipped']} 因 reference 不含法条号)")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump({
            "config": {
                "top_k": args.top_k,
                "n_test": args.n_test,
                "kb_size": len(kb_records),
            },
            "summary": {name: {k: v for k, v in r.items() if k != "per_query"}
                        for name, r in results.items()},
            "per_query": per_query_all,
        }, f, ensure_ascii=False, indent=2)
    print(f"\n结果保存到 {output_path}")

    # 推荐最优检索器
    best_name = max(results, key=lambda n: results[n]["recall@k"])
    print(f"\n>>> 推荐用于 LoRA+RAG 推理: {best_name} "
          f"(recall@5={results[best_name]['recall@k']:.4f}) <<<")


if __name__ == "__main__":
    main()
