"""Dense 检索器（中文版）。

基于 sentence-transformers (bge-base-zh-v1.5) + FAISS IndexFlatIP。

与英文版的关键差异：
    - 模型换成 bge-base-zh-v1.5（768 维）
    - query 使用 BGE 推荐的中文前缀，passage 不加前缀
    - 这个细节对短 query 检索效果影响显著
"""

from sentence_transformers import SentenceTransformer
import faiss
import numpy as np


# BGE 中文模型推荐的 query 前缀（passage 不加）
# 来源：https://huggingface.co/BAAI/bge-base-zh-v1.5
BGE_ZH_QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："


class DenseRetriever:
    """Dense 检索器（中文）。

    用法：
        retriever = DenseRetriever()
        retriever.index(corpus)
        results = retriever.search("夫妻共同财产怎么分", top_k=10)

    内部细节：
        - 编码器：bge-base-zh-v1.5（768 维，输出已归一化）
        - 索引：FAISS IndexFlatIP（内积 = 余弦，因为已归一化）
        - query 加前缀，passage 不加（BGE 推荐做法）
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-base-zh-v1.5",
        batch_size: int = 64,
        device: str | None = None,
    ):
        """初始化 retriever，加载编码器模型。

        Args:
            model_name: HuggingFace 模型名。
            batch_size: 编码时的 batch size（影响速度/显存）。
            device: 'cuda' / 'cpu' / None（None 让 sentence-transformers 自动选）。
        """
        self.model = SentenceTransformer(model_name, device=device)
        self.batch_size = batch_size
        self.doc_ids = None
        self.faiss_index = None

    def _encode_passages(self, texts: list[str]) -> np.ndarray:
        """passage 编码（不加前缀）。

        Returns:
            shape (N, dim) 的 float32 numpy array，已 L2 归一化。
        """
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,  # 大 corpus 时显示进度
        )
        return embeddings.astype(np.float32)

    def _encode_query(self, query: str) -> np.ndarray:
        """query 编码（加 BGE 中文前缀）。

        Returns:
            shape (1, dim) 的 float32 numpy array。
        """
        prefixed = BGE_ZH_QUERY_PREFIX + query
        embedding = self.model.encode(
            [prefixed],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return embedding.astype(np.float32)

    def index(self, corpus: dict) -> None:
        """对 corpus 建立 FAISS 索引。

        Args:
            corpus: dict, doc_id -> {"text": str, "title": str}。

        Side effects:
            填充 self.doc_ids 和 self.faiss_index。
        """
        doc_ids = list(corpus.keys())
        # title 可能为空字符串，strip 后拼接
        texts = [
            (corpus[did].get("title", "") + " " + corpus[did]["text"]).strip()
            for did in doc_ids
        ]

        print(f"[DenseRetriever] 编码 {len(texts)} 条 passage...")
        embeddings = self._encode_passages(texts)

        dim = embeddings.shape[1]
        faiss_index = faiss.IndexFlatIP(dim)
        faiss_index.add(embeddings)

        self.doc_ids = doc_ids
        self.faiss_index = faiss_index
        print(f"[DenseRetriever] 索引完成，dim={dim}，N={len(doc_ids)}")

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        """对一条 query 检索 top-K 文档。

        Args:
            query: 查询文本（不要预先加前缀，本方法会加）。
            top_k: 返回前 K 个文档，默认 10。

        Returns:
            list of (doc_id, score)，按 score 降序排列。

        Raises:
            RuntimeError: 当还没调用 index() 时。
        """
        if self.faiss_index is None:
            raise RuntimeError("必须先调用 index() 建索引再 search")

        query_emb = self._encode_query(query)
        scores, indices = self.faiss_index.search(query_emb, top_k)

        results = []
        for i, s in zip(indices[0], scores[0]):
            doc_id = self.doc_ids[i]
            score = float(s)
            results.append((doc_id, score))
        return results


if __name__ == "__main__":
    # smoke test
    sample_corpus = {
        "doc_0": {"title": "", "text": "夫妻共同财产是指婚姻关系存续期间所得的财产"},
        "doc_1": {"title": "", "text": "民事行为能力分为完全、限制和无民事行为能力"},
        "doc_2": {"title": "", "text": "离婚时夫妻共同财产由双方协议处理"},
    }
    retriever = DenseRetriever()
    retriever.index(sample_corpus)
    results = retriever.search("夫妻财产怎么分", top_k=3)
    print("\nDense smoke test:")
    for doc_id, score in results:
        print(f"  {doc_id}: {score:.3f} | {sample_corpus[doc_id]['text']}")
