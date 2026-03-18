"""
HotpotQA 数据加载模块

提供 HotpotQA 数据集的加载、预处理和访问功能。
"""

from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Any, Optional, Iterator
import json
import random


class HotpotQADataPoint:
    """HotpotQA 单个数据点"""

    def __init__(
        self,
        id: str,
        question: str,
        answer: str,
        type: str,
        level: str,
        supporting_facts: Optional[List[Dict[str, Any]]] = None,
        context: Optional[List[Dict[str, Any]]] = None,
    ):
        """
        初始化数据点

        Args:
            id: 样本 ID
            question: 问题
            answer: 答案
            type: 问题类型 ("comparison" 或 "bridge")
            level: 难度级别 ("easy", "medium", "hard")
            supporting_facts: 支持事实列表 [{"title": str, "sent_id": int}, ...]
            context: 上下文文档 [{"title": str, "sentences": [str, ...]}, ...]
        """
        self.id = id
        self.question = question
        self.answer = answer
        self.type = type
        self.level = level
        self.supporting_facts = supporting_facts or []
        self.context = context or []

    def get_context_text(self, max_sentences: Optional[int] = None) -> str:
        """
        获取上下文文本

        Args:
            max_sentences: 每个文档最多返回的句子数

        Returns:
            格式化的上下文文本
        """
        contexts = []
        for doc in self.context:
            title = doc.get("title", "")
            sentences = doc.get("sentences", [])

            if max_sentences:
                sentences = sentences[:max_sentences]

            doc_text = f"Document: {title}\n" + " ".join(sentences)
            contexts.append(doc_text)

        return "\n\n".join(contexts)

    def get_context_documents(self) -> List[str]:
        """
        获取上下文文档列表（用于检索）

        Returns:
            文档文本列表
        """
        documents = []
        for doc in self.context:
            title = doc.get("title", "")
            sentences = doc.get("sentences", [])
            doc_text = f"{title}. " + " ".join(sentences)
            documents.append(doc_text)

        return documents

    def __repr__(self) -> str:
        return f"HotpotQADataPoint(id={self.id}, type={self.type}, question={self.question[:30]}...)"


class HotpotQADataset:
    """HotpotQA 数据集加载器"""

    def __init__(
        self,
        data_path: Path,
        num_samples: Optional[int] = None,
        random_seed: int = 42,
        shuffle: bool = False,
        question_types: Optional[List[str]] = None,
    ):
        """
        初始化数据集

        Args:
            data_path: 数据文件路径（JSON 格式）
            num_samples: 加载的样本数量（None 表示全部）
            random_seed: 随机种子
            shuffle: 是否打乱数据
            question_types: 过滤的问题类型列表（None 表示不过滤）
        """
        self.data_path = Path(data_path)
        self.num_samples = num_samples
        self.random_seed = random_seed
        self.question_types = question_types

        self.data: List[HotpotQADataPoint] = []
        self.load_data(shuffle=shuffle)

    def load_data(self, shuffle: bool = False) -> None:
        """从文件加载数据"""
        if not self.data_path.exists():
            raise FileNotFoundError(f"数据文件不存在: {self.data_path}")

        with open(self.data_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        # 解析数据
        data_points = []
        for item in raw_data:
            # 类型过滤
            if self.question_types is not None:
                if item.get("type") not in self.question_types:
                    continue

            # 转换 context 格式: {title: [...], sentences: [...]} -> [{title: ..., sentences: ...}, ...]
            raw_context = item.get("context", {})
            context = []
            if raw_context and isinstance(raw_context, dict):
                titles = raw_context.get("title", [])
                sentences = raw_context.get("sentences", [])
                for i, (title, sents) in enumerate(zip(titles, sentences)):
                    context.append({
                        "title": title,
                        "sentences": sents
                    })

            data_point = HotpotQADataPoint(
                id=item.get("_id", item.get("id", "")),
                question=item.get("question", ""),
                answer=item.get("answer", ""),
                type=item.get("type", ""),
                level=item.get("level", ""),
                supporting_facts=item.get("supporting_facts", []),
                context=context,
            )
            data_points.append(data_point)

        # 限制样本数量
        if self.num_samples is not None and self.num_samples < len(data_points):
            if shuffle:
                random.seed(self.random_seed)
                random.shuffle(data_points)
            data_points = data_points[: self.num_samples]

        self.data = data_points

    def __len__(self) -> int:
        """返回数据集大小"""
        return len(self.data)

    def __getitem__(self, idx: int) -> HotpotQADataPoint:
        """获取指定索引的数据点"""
        return self.data[idx]

    def __iter__(self) -> Iterator[HotpotQADataPoint]:
        """迭代数据集"""
        return iter(self.data)

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取数据集统计信息

        Returns:
            统计信息字典
        """
        total = len(self.data)

        # 问题类型分布
        type_counts: Dict[str, int] = {}
        for item in self.data:
            type_counts[item.type] = type_counts.get(item.type, 0) + 1

        # 难度分布
        level_counts: Dict[str, int] = {}
        for item in self.data:
            level_counts[item.level] = level_counts.get(item.level, 0) + 1

        # 上下文文档数量统计
        context_counts = [len(item.context) for item in self.data]
        avg_context = sum(context_counts) / len(context_counts) if context_counts else 0

        return {
            "total_samples": total,
            "type_distribution": type_counts,
            "level_distribution": level_counts,
            "avg_context_docs": avg_context,
            "min_context_docs": min(context_counts) if context_counts else 0,
            "max_context_docs": max(context_counts) if context_counts else 0,
        }

    def split(self, train_ratio: float = 0.8, seed: int = 42) -> tuple["HotpotQADataset", "HotpotQADataset"]:
        """
        将数据集划分为训练集和验证集

        Args:
            train_ratio: 训练集比例
            seed: 随机种子

        Returns:
            (train_dataset, val_dataset)
        """
        random.seed(seed)
        indices = list(range(len(self.data)))
        random.shuffle(indices)

        split_idx = int(len(indices) * train_ratio)
        train_indices = indices[:split_idx]
        val_indices = indices[split_idx:]

        train_data = [self.data[i] for i in train_indices]
        val_data = [self.data[i] for i in val_indices]

        # 创建新的数据集实例
        train_dataset = HotpotQADataset.__new__(HotpotQADataset)
        train_dataset.data = train_data
        train_dataset.num_samples = len(train_data)
        train_dataset.random_seed = seed
        train_dataset.question_types = self.question_types

        val_dataset = HotpotQADataset.__new__(HotpotQADataset)
        val_dataset.data = val_data
        val_dataset.num_samples = len(val_data)
        val_dataset.random_seed = seed
        val_dataset.question_types = self.question_types

        return train_dataset, val_dataset


def download_hotpotqa(
    output_dir: Path,
    split: str = "dev",
) -> Path:
    """
    下载 HotpotQA 数据集

    Args:
        output_dir: 输出目录
        split: 数据划分 ("train", "dev")

    Returns:
        下载的文件路径
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # HotpotQA 数据集 URL
    base_url = "http://curis.llnl.gov"
    file_urls = {
        "train": "https://dl.dropboxusercontent.com/s/4r3vvb2j13j078e/hotpot_train_v1.1.json",
        "dev": "https://dl.dropboxusercontent.com/s/dgp2lk34b2usjpo/hotpot_dev_distractor_v1.json",
    }

    url = file_urls.get(split)
    if url is None:
        raise ValueError(f"无效的数据划分: {split}")

    filename = f"hotpot_{split}_v1.json" if split == "train" else "hotpot_dev_distractor_v1.json"
    output_path = output_dir / filename

    # 下载数据
    import requests

    print(f"正在下载 {split} 数据集...")
    response = requests.get(url, stream=True)
    response.raise_for_status()

    with open(output_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)

    print(f"数据集已保存到: {output_path}")
    return output_path


def create_corpus_from_dataset(dataset: HotpotQADataset) -> List[str]:
    """
    从 HotpotQA 数据集创建语料库（用于检索）

    Args:
        dataset: HotpotQA 数据集

    Returns:
        文档列表
    """
    corpus = []

    for data_point in dataset:
        # 获取上下文文档
        documents = data_point.get_context_documents()
        corpus.extend(documents)

    return corpus


if __name__ == "__main__":
    # 测试数据加载
    print("HotpotQA 数据加载测试")
    print("=" * 60)

    # 检查数据文件是否存在
    data_path = Path("./data/hotpotqa/hotpot_dev_distractor_v1.json")

    if not data_path.exists():
        print(f"数据文件不存在: {data_path}")
        print("提示: 使用 download_hotpotqa() 下载数据集")
    else:
        # 加载数据集
        dataset = HotpotQADataset(
            data_path=data_path,
            num_samples=100,  # 测试用，只加载 100 个样本
            shuffle=True,
        )

        print(f"\n数据集大小: {len(dataset)}")

        # 打印统计信息
        stats = dataset.get_statistics()
        print("\n数据集统计:")
        print(f"  总样本数: {stats['total_samples']}")
        print(f"  问题类型分布: {stats['type_distribution']}")
        print(f"  难度分布: {stats['level_distribution']}")
        print(f"  平均上下文文档数: {stats['avg_context_docs']:.2f}")
        print(f"  上下文文档数范围: [{stats['min_context_docs']}, {stats['max_context_docs']}]")

        # 打印第一个样本
        print("\n第一个样本示例:")
        first_sample = dataset[0]
        print(f"  ID: {first_sample.id}")
        print(f"  问题: {first_sample.question}")
        print(f"  答案: {first_sample.answer}")
        print(f"  类型: {first_sample.type}")
        print(f"  上下文文档数: {len(first_sample.context)}")

        # 打印部分上下文
        context_text = first_sample.get_context_text(max_sentences=2)
        print(f"\n上下文文本（前两句）:")
        print(context_text[:300] + "...")
