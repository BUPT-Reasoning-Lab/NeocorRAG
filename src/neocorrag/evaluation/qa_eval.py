from typing import List, Dict, Tuple, Optional, Union, Callable
from collections import Counter
import numpy as np

from .base import BaseMetric
from ..utils.logging_utils import get_logger
from ..utils.config_utils import BaseConfig
from ..utils.eval_utils import normalize_answer

logger = get_logger(__name__)

# Reference: MRQA official evaluation method
class QAExactMatch(BaseMetric):
    metric_name: str = "qa_exact_match"  # Metric name: Exact Match

    def __init__(self, global_config: Optional[BaseConfig] = None):
        super().__init__(global_config)

    def calculate_metric_scores(self, gold_answers: List[List[str]], predicted_answers: List[str], aggregation_fn: Callable = np.max) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
        """
        Calculate Exact Match (EM) score.

        Args:
            gold_answers (List[List[str]]): List of lists containing standard answers. Each question may have multiple standard answers.
            predicted_answers (List[str]): List of predicted answers.
            aggregation_fn (Callable): Function for aggregating multiple standard answer scores (default uses np.max, i.e., take maximum value).

        Returns:
            Tuple[Dict[str, float], List[Dict[str, float]]]:
                - Dictionary containing average EM score
                - List of dictionaries containing EM score for each sample
        """
        # Ensure standard answers and predicted answers have same count
        assert len(gold_answers) == len(predicted_answers), "Standard answers and predicted answers must have same length."

        example_eval_results = []  # Store evaluation results for each sample
        total_em = 0  # Total EM score

        # Iterate through standard answers and predicted answers for each question
        for gold_list, predicted in zip(gold_answers, predicted_answers):
            # Calculate EM score between predicted answer and each standard answer
            em_scores = [1.0 if normalize_answer(gold) == normalize_answer(predicted) else 0.0 for gold in gold_list]
            # Use aggregation function (default take maximum) to get final EM score
            aggregated_em = aggregation_fn(em_scores)
            example_eval_results.append({"ExactMatch": aggregated_em})
            total_em += aggregated_em

        # Calculate average EM score
        avg_em = total_em / len(gold_answers) if gold_answers else 0.0
        pooled_eval_results = {"ExactMatch": avg_em}

        return pooled_eval_results, example_eval_results

class QAF1Score(BaseMetric):
    metric_name: str = "qa_f1_score"  # Metric name: F1 Score

    def __init__(self, global_config: Optional[BaseConfig] = None):
        super().__init__(global_config)

    def calculate_metric_scores(self, gold_answers: List[List[str]], predicted_answers: List[str], aggregation_fn: Callable = np.max) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
        """
        Calculate F1 score.

        Args:
            gold_answers (List[List[str]]): List of lists containing standard answers. Each question may have multiple standard answers.
            predicted_answers (List[str]): List of predicted answers.
            aggregation_fn (Callable): Function for aggregating multiple standard answer scores (default uses np.max, i.e., take maximum value).

        Returns:
            Tuple[Dict[str, float], List[Dict[str, float]]]:
                - Dictionary containing average F1 score
                - List of dictionaries containing F1 score for each sample
        """
        assert len(gold_answers) == len(predicted_answers), "Standard answers and predicted answers must have same length."

        def compute_f1(gold: str, predicted: str) -> float:
            """
            Calculate F1 score for a single answer pair.

            Args:
                gold (str): Standard answer
                predicted (str): Predicted answer

            Returns:
                float: F1 score
            """
            # Normalize answers and tokenize
            gold_tokens = normalize_answer(gold).split()
            predicted_tokens = normalize_answer(predicted).split()
            # Calculate common words between predicted answer and standard answer
            common = Counter(predicted_tokens) & Counter(gold_tokens)
            num_same = sum(common.values())

            if num_same == 0:
                return 0.0

            # Calculate precision and recall
            precision = 1.0 * num_same / len(predicted_tokens)  # Precision = common words / predicted answer words
            recall = 1.0 * num_same / len(gold_tokens)         # Recall = common words / standard answer words
            # Calculate F1 score
            return 2 * (precision * recall) / (precision + recall)

        example_eval_results = []  # Store evaluation results for each sample
        total_f1 = 0.0  # Total F1 score

        # Iterate through standard answers and predicted answers for each question
        for gold_list, predicted in zip(gold_answers, predicted_answers):
            # Calculate F1 score between predicted answer and each standard answer
            f1_scores = [compute_f1(gold, predicted) for gold in gold_list]
            # Use aggregation function (default take maximum) to get final F1 score
            aggregated_f1 = aggregation_fn(f1_scores)
            example_eval_results.append({"F1": aggregated_f1})
            total_f1 += aggregated_f1

        # Calculate average F1 score
        avg_f1 = total_f1 / len(gold_answers) if gold_answers else 0.0
        pooled_eval_results = {"F1": avg_f1}

        return pooled_eval_results, example_eval_results