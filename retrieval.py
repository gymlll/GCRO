"""
检索模块

提供多种检索方法实现，包括 BM25 关键词检索和向量检索。
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Tuple
import re
from collections import Counter


class BaseRetriever(ABC):
    """检索器抽象基类"""

    def __init__(self, top_k: int = 5):
        """
        初始化检索器

        Args:
            top_k: 返回的最相关文档数量
        """
        self.top_k = top_k
        self.is_indexed = False

    @abstractmethod
    def index_documents(self, documents: List[str], **kwargs) -> None:
        """
        建立文档索引

        Args:
            documents: 文档列表
            **kwargs: 其他参数
        """
        pass

    @abstractmethod
    def retrieve(self, query: str, **kwargs) -> List[Tuple[str, float]]:
        """
        检索相关文档

        Args:
            query: 查询文本
            **kwargs: 其他参数

        Returns:
            检索结果列表，每个元素为 (document, score) 元组
        """
        pass


def tokenize(text: str) -> List[str]:
    """
    简单的文本分词器

    Args:
        text: 输入文本

    Returns:
        分词结果列表
    """
    # 转换为小写
    text = text.lower()

    # 简单的分词：按非字母数字字符分割
    tokens = re.findall(r"\w+", text)

    return tokens


class BM25Retriever(BaseRetriever):
    """BM25 检索器实现"""

    def __init__(self, top_k: int = 5, k1: float = 1.5, b: float = 0.75):
        """
        初始化 BM25 检索器

        Args:
            top_k: 返回的最相关文档数量
            k1: 词频饱和参数（控制词频对分数的影响）
            b: 长度归一化参数（控制文档长度对分数的影响）
        """
        super().__init__(top_k)
        self.k1 = k1
        self.b = b

        # 索引数据
        self.documents: List[str] = []
        self.doc_token_lists: List[List[str]] = []
        self.doc_lengths: List[int] = []
        self.avg_doc_length: float = 0.0
        self.doc_freqs: Dict[str, int] = {}  # 文档频率: 词 -> 包含该词的文档数

    def index_documents(self, documents: List[str], **kwargs) -> None:
        """
        建立 BM25 索引

        Args:
            documents: 文档列表
            **kwargs: 其他参数
        """
        self.documents = documents
        self.doc_token_lists = [tokenize(doc) for doc in documents]
        self.doc_lengths = [len(tokens) for tokens in self.doc_token_lists]

        if len(self.doc_lengths) == 0:
            self.avg_doc_length = 0
        else:
            self.avg_doc_length = sum(self.doc_lengths) / len(self.doc_lengths)

        # 计算文档频率
        self.doc_freqs = {}
        for tokens in self.doc_token_lists:
            unique_tokens = set(tokens)
            for token in unique_tokens:
                self.doc_freqs[token] = self.doc_freqs.get(token, 0) + 1

        self.is_indexed = True

    def _compute_score(self, query_tokens: List[str], doc_idx: int) -> float:
        """
        计算 BM25 分数

        Args:
            query_tokens: 查询分词结果
            doc_idx: 文档索引

        Returns:
            BM25 分数
        """
        doc_tokens = self.doc_token_lists[doc_idx]
        doc_len = self.doc_lengths[doc_idx]

        # 计算 IDF
        def compute_idf(token: str) -> float:
            df = self.doc_freqs.get(token, 0)
            n = len(self.documents)
            if df == 0:
                return 0
            return (n - df + 0.5) / (df + 0.5) + 1  # 加 1 避免负数

        # 计算词频
        token_counts = Counter(doc_tokens)

        # 计算分数
        score = 0.0
        for token in query_tokens:
            if token not in token_counts:
                continue

            tf = token_counts[token]  # 词频
            idf = compute_idf(token)

            # BM25 公式
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * (doc_len / self.avg_doc_length))
            score += idf * (numerator / denominator)

        return score

    def retrieve(self, query: str, **kwargs) -> List[Tuple[str, float]]:
        """
        检索相关文档

        Args:
            query: 查询文本
            **kwargs: 其他参数（可覆盖 top_k）

        Returns:
            检索结果列表，按分数降序排列
        """
        if not self.is_indexed:
            raise RuntimeError("请先调用 index_documents() 建立索引")

        top_k = kwargs.get("top_k", self.top_k)

        # 分词
        query_tokens = tokenize(query)

        # 计算所有文档的分数
        scores = []
        for doc_idx in range(len(self.documents)):
            score = self._compute_score(query_tokens, doc_idx)
            scores.append((doc_idx, score))

        # 按分数降序排序
        scores.sort(key=lambda x: x[1], reverse=True)

        # 返回 top_k 结果
        results = []
        for doc_idx, score in scores[:top_k]:
            results.append((self.documents[doc_idx], score))

        return results


class VectorRetriever(BaseRetriever):
    """向量检索器实现（使用 embedding 相似度）"""

    def __init__(self, top_k: int = 5, embedding_model: str = "all-MiniLM-L6-v2"):
        """
        初始化向量检索器

        Args:
            top_k: 返回的最相关文档数量
            embedding_model: embedding 模型名称
        """
        super().__init__(top_k)
        self.embedding_model_name = embedding_model

        # 延迟加载 embedding 模型
        self.embedding_model = None
        self.document_embeddings = None
        self.documents: List[str] = []

    def _load_embedding_model(self):
        """加载 embedding 模型"""
        try:
            from sentence_transformers import SentenceTransformer
            self.embedding_model = SentenceTransformer(self.embedding_model_name)
        except ImportError:
            raise ImportError(
                "使用向量检索需要安装 sentence_transformers: "
                "pip install sentence_transformers"
            )

    def index_documents(self, documents: List[str], **kwargs) -> None:
        """
        建立向量索引

        Args:
            documents: 文档列表
            **kwargs: 其他参数
        """
        if self.embedding_model is None:
            self._load_embedding_model()

        self.documents = documents
        self.document_embeddings = self.embedding_model.encode(
            documents,
            show_progress_bar=False,
        )

        self.is_indexed = True

    def retrieve(self, query: str, **kwargs) -> List[Tuple[str, float]]:
        """
        检索相关文档

        Args:
            query: 查询文本
            **kwargs: 其他参数（可覆盖 top_k）

        Returns:
            检索结果列表，按相似度降序排列
        """
        if not self.is_indexed:
            raise RuntimeError("请先调用 index_documents() 建立索引")

        top_k = kwargs.get("top_k", self.top_k)

        # 计算 query 的 embedding
        query_embedding = self.embedding_model.encode(
            [query],
            show_progress_bar=False,
        )[0]

        # 计算相似度（余弦相似度）
        import numpy as np

        similarities = []
        for doc_embedding in self.document_embeddings:
            # 余弦相似度
            similarity = np.dot(query_embedding, doc_embedding) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(doc_embedding)
            )
            similarities.append(similarity)

        # 按相似度降序排序
        indices = list(range(len(self.documents)))
        indices.sort(key=lambda i: similarities[i], reverse=True)

        # 返回 top_k 结果
        results = []
        for idx in indices[:top_k]:
            results.append((self.documents[idx], similarities[idx]))

        return results


def create_retriever(retrieval_config: Dict[str, Any]) -> BaseRetriever:
    """
    工厂函数：根据配置创建检索器

    Args:
        retrieval_config: 检索配置字典

    Returns:
        检索器实例
    """
    method = retrieval_config.get("method", "bm25").lower()
    top_k = retrieval_config.get("top_k", 5)

    if method == "bm25":
        return BM25Retriever(
            top_k=top_k,
            k1=retrieval_config.get("k1", 1.5),
            b=retrieval_config.get("b", 0.75),
        )
    elif method == "vector":
        return VectorRetriever(
            top_k=top_k,
            embedding_model=retrieval_config.get("embedding_model", "all-MiniLM-L6-v2"),
        )
    else:
        raise ValueError(f"不支持的检索方法: {method}")


if __name__ == "__main__":
    # 测试检索器
    print("检索模块测试")
    print("=" * 60)

    # 创建测试文档
    documents = [
        "Python is a high-level programming language known for its simplicity and readability.",
        "JavaScript is a scripting language primarily used for web development.",
        "Java is a class-based, object-oriented programming language.",
        "C++ is a powerful programming language used for system programming.",
        "Machine learning is a subset of artificial intelligence.",
        "Deep learning is a subset of machine learning using neural networks.",
        "Natural language processing deals with interactions between computers and human language.",
    ]

    # 测试 BM25
    print("\n测试 BM25 检索器:")
    print("-" * 60)

    bm25 = BM25Retriever(top_k=3)
    bm25.index_documents(documents)

    queries = [
        "programming language",
        "artificial intelligence",
        "web development",
    ]

    for query in queries:
        print(f"\n查询: {query}")
        results = bm25.retrieve(query)
        for i, (doc, score) in enumerate(results, 1):
            print(f"  {i}. [{score:.4f}] {doc[:60]}...")

    print("\n" + "=" * 60)
    print("测试完成!")
