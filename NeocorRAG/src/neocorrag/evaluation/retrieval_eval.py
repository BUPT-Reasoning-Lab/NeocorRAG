from typing import List, Tuple, Dict, Any, Optional
import numpy as np

from .base import BaseMetric
from ..utils.logging_utils import get_logger
from ..utils.config_utils import BaseConfig

logger = get_logger(__name__)


class RetrievalRecall(BaseMetric):
    """
    检索召回率评估类
    用于评估检索系统在给定top-k个结果中能够找到多少相关文档
    """
    metric_name: str = "retrieval_recall"  # 指标名称：检索召回率

    def __init__(self, global_config: Optional[BaseConfig] = None):
        super().__init__(global_config)

    def calculate_metric_scores(self, gold_docs: List[List[str]], retrieved_docs: List[List[str]],
                                k_list: List[int] = [1, 5, 10, 20]) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
        """
        计算每个查询的Recall@k分数，并汇总所有查询的结果。

        参数:
            gold_docs (List[List[str]]): 每个查询的标准答案（相关文档）列表的列表
            retrieved_docs (List[List[str]]): 每个查询的检索结果文档列表的列表
            k_list (List[int]): 需要计算Recall@k的k值列表，默认为[1, 5, 10, 20]

        返回:
            Tuple[Dict[str, float], List[Dict[str, float]]]:
                - 包含所有查询平均Recall@k分数的字典
                - 包含每个查询Recall@k分数的字典列表
        """
        k_list = sorted(set(k_list))  # 对k值列表进行排序和去重

        example_eval_results = []  # 存储每个查询的评估结果
        # 初始化汇总结果字典，所有k值的初始分数为0.0
        pooled_eval_results = {f"Recall@{k}": 0.0 for k in k_list}

        # 遍历每个查询的标准答案和检索结果
        for example_gold_docs, example_retrieved_docs in zip(gold_docs, retrieved_docs):
            # 检查检索结果数量是否足够
            if len(example_retrieved_docs) < k_list[-1]:
                logger.warning(f"检索结果数量({len(example_retrieved_docs)})小于最大k值({k_list[-1]})")

            # 初始化当前查询的评估结果
            example_eval_result = {f"Recall@{k}": 0.0 for k in k_list}

            # 计算每个k值的Recall@k
            for k in k_list:
                # 获取前k个检索文档
                top_k_docs = example_retrieved_docs[:k]
                # 计算与标准答案的交集（相关且被检索到的文档）
                relevant_retrieved = set(top_k_docs) & set(example_gold_docs)
                # 计算召回率
                if example_gold_docs:  # 避免除以零
                    example_eval_result[f"Recall@{k}"] = len(relevant_retrieved) / len(set(example_gold_docs))
                else:
                    example_eval_result[f"Recall@{k}"] = 0.0

            # 添加当前查询的评估结果
            example_eval_results.append(example_eval_result)

            # 累加汇总结果
            for k in k_list:
                pooled_eval_results[f"Recall@{k}"] += example_eval_result[f"Recall@{k}"]

        # 计算所有查询的平均分数
        num_examples = len(gold_docs)
        for k in k_list:
            pooled_eval_results[f"Recall@{k}"] /= num_examples

        # 将汇总结果四舍五入到4位小数
        pooled_eval_results = {k: round(v, 4) for k, v in pooled_eval_results.items()}
        return pooled_eval_results, example_eval_results