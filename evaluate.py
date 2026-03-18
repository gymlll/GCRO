"""
评估模块

提供 HotpotQA 数据集的评估指标计算，包括 Exact Match (EM) 和 F1 Score。
"""

from __future__ import annotations
from typing import List, Dict, Any, Tuple
import string
import re
from collections import Counter


def normalize_answer(s: str) -> str:
    """
    归一化答案文本

    处理包括：
    - 转换为小写
    - 移除标点符号
    - 移除多余空格
    - 移除冠词 (a, an, the)

    Args:
        s: 原始答案文本

    Returns:
        归一化后的文本
    """
    # 转换为小写
    s = s.lower()

    # 移除标点符号
    s = "".join(ch for ch in s if ch not in string.punctuation)

    # 移除冠词
    s = re.sub(r"\b(a|an|the)\b", " ", s)

    # 移除多余空格
    s = " ".join(s.split())

    return s


def compute_tokens(s: str) -> List[str]:
    """
    将文本分词

    Args:
        s: 输入文本

    Returns:
        词列表
    """
    s = normalize_answer(s)
    return s.split()


def compute_em(prediction: str, ground_truth: str) -> float:
    """
    计算 Exact Match (EM)

    EM = 1 如果归一化后的预测答案与真实答案完全相同，否则为 0

    Args:
        prediction: 预测答案
        ground_truth: 真实答案

    Returns:
        EM 分数 (0.0 或 1.0)
    """
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def compute_f1(prediction: str, ground_truth: str) -> float:
    """
    计算 F1 Score

    F1 = 2 * precision * recall / (precision + recall)

    Args:
        prediction: 预测答案
        ground_truth: 真实答案

    Returns:
        F1 分数 (0.0 - 1.0)
    """
    pred_tokens = compute_tokens(prediction)
    gt_tokens = compute_tokens(ground_truth)

    if len(pred_tokens) == 0 and len(gt_tokens) == 0:
        return 1.0

    if len(pred_tokens) == 0 or len(gt_tokens) == 0:
        return 0.0

    # 计算 token 级别的 precision 和 recall
    pred_counter = Counter(pred_tokens)
    gt_counter = Counter(gt_tokens)

    # 共同的词
    common = pred_counter & gt_counter
    num_common = sum(common.values())

    # Precision 和 Recall
    precision = num_common / len(pred_tokens)
    recall = num_common / len(gt_tokens)

    # F1
    if precision + recall == 0:
        return 0.0

    f1 = 2 * precision * recall / (precision + recall)
    return f1


def compute_metrics(
    prediction: str,
    ground_truth: str,
) -> Dict[str, float]:
    """
    计算所有评估指标

    Args:
        prediction: 预测答案
        ground_truth: 真实答案

    Returns:
        包含 EM 和 F1 的字典
    """
    return {
        "em": compute_em(prediction, ground_truth),
        "f1": compute_f1(prediction, ground_truth),
    }


class Evaluator:
    """评估器类"""

    def __init__(self, normalize: bool = True):
        """
        初始化评估器

        Args:
            normalize: 是否归一化答案
        """
        self.normalize = normalize
        self.reset()

    def reset(self) -> None:
        """重置评估状态"""
        self.predictions: List[str] = []
        self.references: List[str] = []
        self.scores: List[Dict[str, float]] = []

    def add(self, prediction: str, reference: str) -> None:
        """
        添加一个预测-参考对

        Args:
            prediction: 预测答案
            reference: 参考答案
        """
        self.predictions.append(prediction)
        self.references.append(reference)

        # 计算分数
        if self.normalize:
            score = compute_metrics(prediction, reference)
        else:
            score = {
                "em": float(prediction == reference),
                "f1": compute_f1(prediction, reference),  # F1 仍然使用 normalize
            }
        self.scores.append(score)

    def get_average_metrics(self) -> Dict[str, float]:
        """
        获取平均评估指标

        Returns:
            包含平均 EM 和 F1 的字典
        """
        if len(self.scores) == 0:
            return {"em": 0.0, "f1": 0.0}

        avg_em = sum(s["em"] for s in self.scores) / len(self.scores)
        avg_f1 = sum(s["f1"] for s in self.scores) / len(self.scores)

        return {
            "em": avg_em,
            "f1": avg_f1,
        }

    def get_total_samples(self) -> int:
        """获取总样本数"""
        return len(self.predictions)

    def evaluate(
        self,
        predictions: List[str],
        references: List[str],
    ) -> Dict[str, float]:
        """
        批量评估

        Args:
            predictions: 预测答案列表
            references: 参考答案列表

        Returns:
            包含平均 EM 和 F1 的字典
        """
        self.reset()

        if len(predictions) != len(references):
            raise ValueError("预测和参考的数量不匹配")

        for pred, ref in zip(predictions, references):
            self.add(pred, ref)

        return self.get_average_metrics()

    def print_results(self) -> None:
        """打印评估结果"""
        metrics = self.get_average_metrics()
        total = self.get_total_samples()

        print("\n" + "=" * 60)
        print("评估结果")
        print("=" * 60)
        print(f"样本数量: {total}")
        print(f"Exact Match (EM): {metrics['em']:.4f} ({metrics['em']*100:.2f}%)")
        print(f"F1 Score: {metrics['f1']:.4f} ({metrics['f1']*100:.2f}%)")
        print("=" * 60)

    def save_results(self, output_path: str) -> None:
        """
        保存评估结果到文件

        Args:
            output_path: 输出文件路径
        """
        import json
        from pathlib import Path

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        metrics = self.get_average_metrics()

        results = {
            "total_samples": self.get_total_samples(),
            "metrics": metrics,
            "predictions": self.predictions,
            "references": self.references,
            "scores": self.scores,
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        print(f"评估结果已保存到: {output_path}")

    def compute_per_sample_scores(self) -> List[Tuple[str, str, float, float]]:
        """
        获取每个样本的详细分数

        Returns:
            列表，每个元素为 (prediction, reference, em, f1)
        """
        results = []
        for pred, ref, score in zip(self.predictions, self.references, self.scores):
            results.append((pred, ref, score["em"], score["f1"]))
        return results


def evaluate_predictions_file(
    predictions_file: str,
    references_file: str,
    output_file: Optional[str] = None,
) -> Dict[str, float]:
    """
    从文件评估预测结果

    Args:
        predictions_file: 预测结果文件路径（JSON 格式）
        references_file: 参考答案文件路径（JSON 格式）
        output_file: 输出结果文件路径（可选）

    Returns:
        包含平均 EM 和 F1 的字典
    """
    import json
    from pathlib import Path

    # 加载预测结果
    with open(predictions_file, "r", encoding="utf-8") as f:
        pred_data = json.load(f)

    # 加载参考答案
    with open(references_file, "r", encoding="utf-8") as f:
        ref_data = json.load(f)

    # 提取答案列表
    predictions = [item["answer"] for item in pred_data]
    references = [item["answer"] for item in ref_data]

    # 评估
    evaluator = Evaluator()
    metrics = evaluator.evaluate(predictions, references)
    evaluator.print_results()

    # 保存结果
    if output_file:
        evaluator.save_results(output_file)

    return metrics


if __name__ == "__main__":
    # 测试评估模块
    print("评估模块测试")
    print("=" * 60)

    # 测试单个样本
    print("\n测试单个样本:")
    print("-" * 60)

    test_cases = [
        ("Barack Obama", "Barack Obama", "完全匹配"),
        ("barack obama", "Barack Obama", "忽略大小写"),
        ("Barack Hussein Obama", "Barack Obama", "部分匹配"),
        ("The president", "Barack Obama", "不匹配"),
        ("A cat", "Cat", "忽略冠词"),
    ]

    for pred, ref, desc in test_cases:
        em = compute_em(pred, ref)
        f1 = compute_f1(pred, ref)
        print(f"{desc:20s} | EM: {em:.1f} | F1: {f1:.4f}")

    # 测试批量评估
    print("\n\n测试批量评估:")
    print("-" * 60)

    predictions = [
        "Barack Obama",
        "barack obama",
        "The president",
        "Obama",
        "Barack Hussein Obama",
    ]

    references = [
        "Barack Obama",
        "Barack Obama",
        "Barack Obama",
        "Barack Obama",
        "Barack Obama",
    ]

    evaluator = Evaluator()
    metrics = evaluator.evaluate(predictions, references)
    evaluator.print_results()

    # 打印每个样本的分数
    print("\n每个样本的详细分数:")
    print("-" * 60)
    per_sample = evaluator.compute_per_sample_scores()
    for i, (pred, ref, em, f1) in enumerate(per_sample, 1):
        print(f"{i:2d}. Pred: '{pred:25s}' | Ref: '{ref:25s}' | EM: {em:.1f} | F1: {f1:.4f}")

    print("\n" + "=" * 60)
    print("测试完成!")
