from typing import List, Tuple, Dict, Any, Optional
import numpy as np

from .base import BaseMetric
from ..utils.logging_utils import get_logger
from ..utils.config_utils import BaseConfig

logger = get_logger(__name__)


class RetrievalRecall(BaseMetric):
    """
    Retrieval recall evaluation class
    Used to evaluate how many relevant documents the retrieval system can find in the given top-k results
    """
    metric_name: str = "retrieval_recall"  # Metric name: Retrieval Recall

    def __init__(self, global_config: Optional[BaseConfig] = None):
        super().__init__(global_config)

    def calculate_metric_scores(self, gold_docs: List[List[str]], retrieved_docs: List[List[str]],
                                k_list: List[int] = [1, 5, 10, 20]) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
        """
        Calculate Recall@k score for each query and summarize results for all queries.

        Args:
            gold_docs (List[List[str]]): List of lists of standard answers (relevant documents) for each query
            retrieved_docs (List[List[str]]): List of lists of retrieved result documents for each query
            k_list (List[int]): List of k values for calculating Recall@k, default is [1, 5, 10, 20]

        Returns:
            Tuple[Dict[str, float], List[Dict[str, float]]]:
                - Dictionary containing average Recall@k scores for all queries
                - List of dictionaries containing Recall@k scores for each query
        """
        k_list = sorted(set(k_list))  # Sort and deduplicate k value list

        example_eval_results = []  # Store evaluation results for each query
        # Initialize summary result dictionary, all k values start with 0.0 score
        pooled_eval_results = {f"Recall@{k}": 0.0 for k in k_list}

        # Iterate through standard answers and retrieval results for each query
        for example_gold_docs, example_retrieved_docs in zip(gold_docs, retrieved_docs):
            # Check if retrieval result count is sufficient
            if len(example_retrieved_docs) < k_list[-1]:
                logger.warning(f"Retrieval result count ({len(example_retrieved_docs)}) is less than maximum k value ({k_list[-1]})")

            # Initialize evaluation result for current query
            example_eval_result = {f"Recall@{k}": 0.0 for k in k_list}

            # Calculate Recall@k for each k value
            for k in k_list:
                # Get top k retrieved documents
                top_k_docs = example_retrieved_docs[:k]
                # Calculate intersection with standard answers (relevant and retrieved documents)
                relevant_retrieved = set(top_k_docs) & set(example_gold_docs)
                # Calculate recall rate
                if example_gold_docs:  # Avoid division by zero
                    example_eval_result[f"Recall@{k}"] = len(relevant_retrieved) / len(set(example_gold_docs))
                else:
                    example_eval_result[f"Recall@{k}"] = 0.0

            # Add evaluation result for current query
            example_eval_results.append(example_eval_result)

            # Accumulate summary results
            for k in k_list:
                pooled_eval_results[f"Recall@{k}"] += example_eval_result[f"Recall@{k}"]

        # Calculate average score for all queries
        num_examples = len(gold_docs)
        for k in k_list:
            pooled_eval_results[f"Recall@{k}"] /= num_examples

        # Round summary results to 4 decimal places
        pooled_eval_results = {k: round(v, 4) for k, v in pooled_eval_results.items()}
        return pooled_eval_results, example_eval_results