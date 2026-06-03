"""生成 RAG 知识库。

从 DISC-Law-SFT 原始数据集清洗后，排除已用于 train/val/test 的 8000 条样本，
得到 ~58000 条供 RAG 检索的知识库。

关键设计决策（写进 NOTES.md）：
    为什么排除 train+val+test 而不是只排 train？
    - train (7200) 模型训练时见过 → 检索到等于作弊
    - val/test (800) 评估时会用作 query → query 和 knowledge 必须分离
    - 这避免了 data leakage 的所有质疑

输出格式（保持与 BM25/Dense retriever 接口兼容）：
    {"doc_id": "kb_000001", "title": "", "text": "<input>", "answer": "<output>"}

    title 留空字符串（法律 QA 没有标题，保持接口兼容）
    text = 原始 input（用户问题），用于检索
    answer = 原始 output（参考答案），注入 prompt 时用
"""

import argparse
import json
from pathlib import Path


def clean_record(rec: dict) -> dict | None:
    """复用 Day 1 的清洗逻辑。

    过滤规则：
        - input 长度 ≤ 200
        - output 长度 ∈ [30, 1500]

    Returns:
        清洗通过返回 dict，否则返回 None。
    """
    input_text = rec.get("input", "").strip()
    output_text = rec.get("output", "").strip()

    if not input_text or not output_text:
        return None
    if len(input_text) > 200:
        return None
    if not (30 <= len(output_text) <= 1500):
        return None

    return {"input": input_text, "output": output_text}


def load_used_inputs(processed_dir: Path) -> set[str]:
    """加载 train/val/test 中已用过的所有 input。

    Returns:
        set[str]: 所有已用 input 的集合（用于 O(1) 排除查找）
    """
    used = set()
    for split in ["train.jsonl", "val.jsonl", "test.jsonl"]:
        path = processed_dir / split
        if not path.exists():
            raise FileNotFoundError(f"找不到 {path}，请确认 Day 1 已跑完")
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                used.add(rec["input"].strip())
        print(f"  加载 {split}: 累计 {len(used)} 条 input")
    return used


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw",
        default="data/disc-law-sft/DISC-Law-SFT-Pair-QA-released.jsonl",
        help="原始数据集路径",
    )
    parser.add_argument(
        "--processed-dir",
        default="data/processed",
        help="train/val/test 所在目录（用于排除）",
    )
    parser.add_argument(
        "--output",
        default="data/processed/knowledge_base.jsonl",
        help="输出知识库路径",
    )
    args = parser.parse_args()

    raw_path = Path(args.raw)
    processed_dir = Path(args.processed_dir)
    output_path = Path(args.output)

    # Step 1: 加载已用 input（train + val + test）
    print("[1/3] 加载已用 input ...")
    used_inputs = load_used_inputs(processed_dir)
    print(f"  共 {len(used_inputs)} 条 input 需要排除")

    # Step 2: 扫原始数据，清洗 + 去重 + 排除
    print("\n[2/3] 扫描原始数据 + 清洗 + 排除已用 ...")
    total_raw = 0
    passed_clean = 0
    excluded_used = 0
    seen_inputs = set()  # 知识库内部也要 input 去重
    deduped = 0

    kb_records = []
    with raw_path.open("r", encoding="utf-8") as f:
        for line in f:
            total_raw += 1
            rec = json.loads(line)
            cleaned = clean_record(rec)
            if cleaned is None:
                continue
            passed_clean += 1

            input_text = cleaned["input"]

            # 排除已用于训练/评估的
            if input_text in used_inputs:
                excluded_used += 1
                continue

            # 知识库内部去重（同一个问题只保留一条）
            if input_text in seen_inputs:
                deduped += 1
                continue
            seen_inputs.add(input_text)

            kb_records.append(cleaned)

    print(f"  原始: {total_raw}")
    print(f"  通过清洗: {passed_clean} ({passed_clean/total_raw:.1%})")
    print(f"  排除（已用于 train/val/test）: {excluded_used}")
    print(f"  排除（知识库内部重复）: {deduped}")
    print(f"  最终知识库: {len(kb_records)}")

    # Step 3: 写出（带 doc_id）
    print(f"\n[3/3] 写出到 {output_path} ...")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for i, rec in enumerate(kb_records):
            doc = {
                "doc_id": f"kb_{i:06d}",
                "title": "",
                "text": rec["input"],
                "answer": rec["output"],
            }
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    print(f"完成。知识库共 {len(kb_records)} 条。")

    # Sanity check
    print("\n[Sanity Check] 抽 3 条看看：")
    for rec in kb_records[:3]:
        print(f"  Q: {rec['input'][:60]}...")
        print(f"  A: {rec['output'][:80]}...")
        print()


if __name__ == "__main__":
    main()
