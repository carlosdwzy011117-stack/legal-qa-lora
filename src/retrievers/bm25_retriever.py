"""BM25 检索器（中文版）。

基于 rank_bm25 + jieba 分词，封装成与 Hybrid RAG 项目一致的 sklearn 风格 API。

与英文版的关键差异：
    - tokenize 改用 jieba.lcut（精确模式）
    - 默认不做小写化（中文无大小写）
    - corpus 数据结构沿用 dict[doc_id -> {"text": str, "title": str}]
"""

from rank_bm25 import BM25Okapi
import jieba
import numpy as np


def _tokenize(text: str) -> list[str]:
    """中文分词：jieba 精确模式 + 过滤纯空白 token。

    Args:
        text: 输入文本（中文或中英混合）。

    Returns:
        分词后的 token 列表。

    Example:
        _tokenize("根据《民法典》第1062条，夫妻共同财产...")
        -> ["根据", "《", "民法典", "》", "第", "1062", "条", "，", "夫妻", "共同财产", ...]
    """
    return [tok for tok in jieba.lcut(text) if tok.strip()]


class BM25Retriever:
    """BM25 检索器。

    用法：
        retriever = BM25Retriever()
        retriever.index(corpus)
        results = retriever.search("夫妻共同财产怎么分", top_k=10)

    与 Hybrid RAG 项目 SciFact 版的接口完全一致，只是 tokenizer 换成 jieba。
    """

    def __init__(self):
        """初始化空的 retriever。

        建索引之前 self.bm25 和 self.doc_ids 都是 None。
        """
        self.doc_ids = None
        self.bm25 = None

    def index(self, corpus: dict) -> None:
        """对 corpus 建立 BM25 索引。

        Args:
            corpus: dict, doc_id -> {"text": str, "title": str}。
                title 可以是空字符串（法律 QA 没有标题）。

        Side effects:
            填充 self.bm25 (BM25Okapi 对象) 和 self.doc_ids (list[str])。
        """
        doc_ids = []
        tokenized_corpus = []
        for doc_id, doc in corpus.items():
            text_to_tokenize = (doc.get("title", "") + " " + doc["text"]).strip()
            tokens = _tokenize(text_to_tokenize)
            doc_ids.append(doc_id)
            tokenized_corpus.append(tokens)
        self.bm25 = BM25Okapi(tokenized_corpus)
        self.doc_ids = doc_ids

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        """对一条 query 检索 top-K 文档。

        Args:
            query: 查询文本。
            top_k: 返回前 K 个文档，默认 10。

        Returns:
            list of (doc_id, score)，按 score 降序排列。

        Raises:
            RuntimeError: 当还没调用 index() 时。
        """
        if self.bm25 is None:
            raise RuntimeError("必须先调用 index() 建索引再 search")

        query_tokens = _tokenize(query)
        scores = self.bm25.get_scores(query_tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for i in top_indices:
            doc_id = self.doc_ids[i]
            score = float(scores[i])
            results.append((doc_id, score))
        return results


if __name__ == "__main__":
    # smoke test
    sample_corpus = {
        "doc_0": {"title": "", "text": "夫妻共同财产是指婚姻关系存续期间所得的财产"},
        "doc_1": {"title": "", "text": "民事行为能力分为完全、限制和无民事行为能力"},
        "doc_2": {"title": "", "text": "离婚时夫妻共同财产由双方协议处理"},
    }
    retriever = BM25Retriever()
    retriever.index(sample_corpus)
    results = retriever.search("夫妻财产怎么分", top_k=3)
    print("BM25 smoke test:")
    for doc_id, score in results:
        print(f"  {doc_id}: {score:.3f} | {sample_corpus[doc_id]['text']}")
