"""LoRA + RAG 推理。

流程：
    1. 加载 base + LoRA adapter
    2. 加载知识库 + 建立检索器（用消融实验选出的最优 retriever）
    3. 对每条 test query：
        a. 检索 top-k 相关文档
        b. 构造 RAG prompt（系统指令 + 检索文档 + 用户问题）
        c. LoRA 生成回答
        d. 保存

输出格式与 Day 5 的 lora_predictions_full.jsonl 一致，方便 evaluate.py 直接复用：
    {"input": str, "reference": str, "prediction": str, "retrieved_doc_ids": list[str]}
"""

# 让 `python scripts/xxx.py` 能找到 src.*
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import json
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


# RAG prompt 模板设计要点：
# 1. 明确告诉模型"参考资料可能不完全相关，可以忽略不相关的"——避免被噪声带偏
# 2. 把检索文档放在用户问题之前——让模型先看材料再回答
# 3. 用 markdown 列表分隔多条文档——视觉清晰，token 开销小
RAG_SYSTEM_INSTRUCTION = """你是一位专业的法律咨询助手。请参考下面提供的相关资料回答用户的法律问题。
如果资料与问题不相关，请基于你自己的法律知识回答；不要强行引用不相关的资料。
回答应当准确、专业、有理有据。"""


def format_rag_prompt(query: str, retrieved_docs: list[dict]) -> list[dict]:
    """构造 chat 格式的 RAG prompt。

    Args:
        query: 用户问题
        retrieved_docs: list of {"text": <doc_input>, "answer": <doc_output>}

    Returns:
        chat messages list, 用于 tokenizer.apply_chat_template
    """
    # 把检索到的 (问题, 答案) 对拼成参考资料
    context_parts = []
    for i, doc in enumerate(retrieved_docs, 1):
        context_parts.append(
            f"【参考资料 {i}】\n问题：{doc['text']}\n参考回答：{doc['answer']}"
        )
    context_str = "\n\n".join(context_parts)

    user_content = f"""相关参考资料：

{context_str}

---

用户问题：{query}"""

    return [
        {"role": "system", "content": RAG_SYSTEM_INSTRUCTION},
        {"role": "user", "content": user_content},
    ]


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return records


def build_retriever(
    retriever_type: str,
    kb_records: list[dict],
):
    """根据类型构造并 index 好的 retriever。"""
    from src.retrievers import BM25Retriever, DenseRetriever, HybridRetriever

    # 构造 retriever 期望的 corpus dict
    corpus = {
        rec["doc_id"]: {"title": rec.get("title", ""), "text": rec["text"]}
        for rec in kb_records
    }
    # doc_id -> 完整记录的映射（用于 prompt 注入时拿 answer）
    doc_lookup = {rec["doc_id"]: rec for rec in kb_records}

    if retriever_type == "bm25":
        retriever = BM25Retriever()
        retriever.index(corpus)
    elif retriever_type == "dense":
        retriever = DenseRetriever()
        retriever.index(corpus)
    elif retriever_type == "hybrid":
        bm25 = BM25Retriever()
        bm25.index(corpus)
        dense = DenseRetriever()
        dense.index(corpus)
        retriever = HybridRetriever(bm25=bm25, dense=dense, k=60, pool_size=100)
    else:
        raise ValueError(f"未知 retriever_type: {retriever_type}")

    return retriever, doc_lookup


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="models/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--lora-adapter", default="outputs/lora-final")
    parser.add_argument("--kb", default="data/processed/knowledge_base.jsonl")
    parser.add_argument("--test", default="data/processed/test.jsonl")
    parser.add_argument(
        "--retriever",
        choices=["bm25", "dense", "hybrid"],
        default="hybrid",
        help="用哪个检索器（建议先跑消融选最优）",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--n-test", type=int, default=100,
                        help="评估多少条（保持与 Day 5 一致）")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument(
        "--output",
        default="outputs/lora_rag_predictions_full.jsonl",
    )
    args = parser.parse_args()

    # Step 1: 加载 base + LoRA
    print(f"[1/4] 加载 base 模型: {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    print(f"[2/4] 加载 LoRA adapter: {args.lora_adapter}")
    model = PeftModel.from_pretrained(base_model, args.lora_adapter)
    model.eval()

    # Step 2: 加载数据 + 建检索器
    print(f"[3/4] 加载知识库 + 建立 {args.retriever} 检索器...")
    kb_records = load_jsonl(Path(args.kb))
    test_records = load_jsonl(Path(args.test))[:args.n_test]
    print(f"  知识库: {len(kb_records)} 条，测试集: {len(test_records)} 条")

    t0 = time.time()
    retriever, doc_lookup = build_retriever(args.retriever, kb_records)
    print(f"  检索器构建完成，耗时 {time.time()-t0:.1f}s")

    # Step 3: 推理
    print(f"\n[4/4] 推理（top-k={args.top_k}, max_new_tokens={args.max_new_tokens}）...")
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    start_total = time.time()
    with output_path.open("w", encoding="utf-8") as f:
        for i, rec in enumerate(test_records):
            # test.jsonl 用 input/output 字段（原始数据集风格）
            sample_id = rec.get("id", f"test_{i:04d}")
            query = rec["input"]
            reference = rec["output"]

            # 检索
            retrieved = retriever.search(query, top_k=args.top_k)
            retrieved_docs = [doc_lookup[doc_id] for doc_id, _ in retrieved]
            retrieved_doc_ids = [doc_id for doc_id, _ in retrieved]

            # 构造 prompt
            messages = format_rag_prompt(query, retrieved_docs)
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            # 生成
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,  # 与 Day 5 保持一致：确定性生成方便对比
                    pad_token_id=tokenizer.eos_token_id,
                )
            # 只保留 generation 部分
            generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
            prediction = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

            # 写出：字段名与 Day 5 的 *_predictions_full.jsonl 一致（query/gold/pred）
            # 这样 three_way_comparison.py 和 Day 5 的 evaluate.py 都能直接读
            f.write(json.dumps({
                "id": sample_id,
                "query": query,
                "gold": reference,
                "pred": prediction,
                "retrieved_doc_ids": retrieved_doc_ids,
            }, ensure_ascii=False) + "\n")
            f.flush()

            if (i + 1) % 10 == 0:
                elapsed = time.time() - start_total
                eta = elapsed / (i + 1) * (len(test_records) - i - 1)
                print(f"  [{i+1}/{len(test_records)}] elapsed={elapsed:.0f}s, "
                      f"ETA={eta:.0f}s")

    total_time = time.time() - start_total
    print(f"\n完成。耗时 {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"结果保存到 {output_path}")
    print(f"\n下一步：跑 evaluate.py 对比 baseline/LoRA/LoRA+RAG 三组的 BLEU/ROUGE")


if __name__ == "__main__":
    main()
