from typing import List, Dict, Tuple, Optional, Union, Callable
from collections import Counter
import numpy as np

from .base import BaseMetric
from ..utils.logging_utils import get_logger
from ..utils.config_utils import BaseConfig
from ..utils.eval_utils import normalize_answer

logger = get_logger(__name__)

# 参考：MRQA官方评估方法
class QAExactMatch(BaseMetric):
    metric_name: str = "qa_exact_match"  # 指标名称：精确匹配

    def __init__(self, global_config: Optional[BaseConfig] = None):
        super().__init__(global_config)

    def calculate_metric_scores(self, gold_answers: List[List[str]], predicted_answers: List[str], aggregation_fn: Callable = np.max) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
        """
        计算精确匹配(Exact Match, EM)分数。

        参数:
            gold_answers (List[List[str]]): 包含标准答案的列表的列表。每个问题可能有多个标准答案。
            predicted_answers (List[str]): 预测答案的列表。
            aggregation_fn (Callable): 用于聚合多个标准答案分数的函数（默认使用np.max，即取最大值）。

        返回:
            Tuple[Dict[str, float], List[Dict[str, float]]]:
                - 包含平均EM分数的字典
                - 包含每个样本EM分数的字典列表
        """
        # 确保标准答案和预测答案数量相同
        assert len(gold_answers) == len(predicted_answers), "标准答案和预测答案的长度必须相同。"

        example_eval_results = []  # 存储每个样本的评估结果
        total_em = 0  # 总EM分数

        # 遍历每个问题的标准答案和预测答案
        for gold_list, predicted in zip(gold_answers, predicted_answers):
            # 计算预测答案与每个标准答案的EM分数
            em_scores = [1.0 if normalize_answer(gold) == normalize_answer(predicted) else 0.0 for gold in gold_list]
            # 使用聚合函数（默认取最大值）得到最终的EM分数
            aggregated_em = aggregation_fn(em_scores)
            example_eval_results.append({"ExactMatch": aggregated_em})
            total_em += aggregated_em

        # 计算平均EM分数
        avg_em = total_em / len(gold_answers) if gold_answers else 0.0
        pooled_eval_results = {"ExactMatch": avg_em}

        return pooled_eval_results, example_eval_results

class QAF1Score(BaseMetric):
    metric_name: str = "qa_f1_score"  # 指标名称：F1分数

    def __init__(self, global_config: Optional[BaseConfig] = None):
        super().__init__(global_config)

    def calculate_metric_scores(self, gold_answers: List[List[str]], predicted_answers: List[str], aggregation_fn: Callable = np.max) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
        """
        计算F1分数。

        参数:
            gold_answers (List[List[str]]): 包含标准答案的列表的列表。每个问题可能有多个标准答案。
            predicted_answers (List[str]): 预测答案的列表。
            aggregation_fn (Callable): 用于聚合多个标准答案分数的函数（默认使用np.max，即取最大值）。

        返回:
            Tuple[Dict[str, float], List[Dict[str, float]]]:
                - 包含平均F1分数的字典
                - 包含每个样本F1分数的字典列表
        """
        assert len(gold_answers) == len(predicted_answers), "标准答案和预测答案的长度必须相同。"

        def compute_f1(gold: str, predicted: str) -> float:
            """
            计算单个答案对的F1分数。

            参数:
                gold (str): 标准答案
                predicted (str): 预测答案

            返回:
                float: F1分数
            """
            # 将答案标准化并分词
            gold_tokens = normalize_answer(gold).split()
            predicted_tokens = normalize_answer(predicted).split()
            # 计算预测答案和标准答案的共同词数
            common = Counter(predicted_tokens) & Counter(gold_tokens)
            num_same = sum(common.values())

            if num_same == 0:
                return 0.0

            # 计算精确率和召回率
            precision = 1.0 * num_same / len(predicted_tokens)  # 精确率 = 共同词数 / 预测答案词数
            recall = 1.0 * num_same / len(gold_tokens)         # 召回率 = 共同词数 / 标准答案词数
            # 计算F1分数
            return 2 * (precision * recall) / (precision + recall)

        example_eval_results = []  # 存储每个样本的评估结果
        total_f1 = 0.0  # 总F1分数

        # 遍历每个问题的标准答案和预测答案
        for gold_list, predicted in zip(gold_answers, predicted_answers):
            # 计算预测答案与每个标准答案的F1分数
            f1_scores = [compute_f1(gold, predicted) for gold in gold_list]
            # 使用聚合函数（默认取最大值）得到最终的F1分数
            aggregated_f1 = aggregation_fn(f1_scores)
            example_eval_results.append({"F1": aggregated_f1})
            total_f1 += aggregated_f1

        # 计算平均F1分数
        avg_f1 = total_f1 / len(gold_answers) if gold_answers else 0.0
        pooled_eval_results = {"F1": avg_f1}

        return pooled_eval_results, example_eval_results