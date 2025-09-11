# import os
#
# import argparse
# from tqdm import tqdm
# from llms import get_registed_model
# import os
# from datasets import load_dataset, Dataset
# from utils.qa_utils import eval_path_result_w_ans
# import utils
# import json
# from multiprocessing import Pool
# from functools import partial
# from qa_prompt_builder import PathGenerationWithAnswerPromptBuilder
import logging
from typing import List, Dict, Any, Optional
from tqdm import tqdm

logger = logging.getLogger(__name__)


def Reretrieval_prediction(data, input_builder, model, embedding_model=None, fact_embedding_store=None, enable_dynamic_search=False, triple_embeddings_cache=None, enable_top_control=True, top_type="fixed", top_value=50):
    """
    核心预测函数：使用图约束解码生成推理路径和答案

    Args:
        data: 单个问题数据样本
        input_builder: 输入构建器（负责构建提示词和前缀树）
        model: 图约束解码模型PathGenerationWithAnswerPromptBuilder
        embedding_model: 嵌入模型
        fact_embedding_store: 事实嵌入存储
        enable_dynamic_search: 是否启用动态搜索
        triple_embeddings_cache: 三元组嵌入缓存字典
        enable_top_control: 是否启用Top控制，默认True
        top_type: Top控制类型，'fixed'为固定数量，'ratio'为比例，默认'fixed'
        top_value: Top控制值，整数表示固定数量，浮点数表示比例，默认50

    Returns:
        预测结果字典或None
    """
    question = data["question"]
    # answer = data["answer"]
    id = data["id"]

    # Step 1: Build input query, ground truth paths and prefix tree constraints
    if enable_dynamic_search and embedding_model is not None and fact_embedding_store is not None:
        # Use dynamic search method
        logger.info(f"Using dynamic search method for question {id}")
        trie = input_builder.get_graph_index_with_dynamic_search(
            data, 
            question, 
            embedding_model, 
            fact_embedding_store,
            triple_embeddings_cache=triple_embeddings_cache,
            enable_top_control=enable_top_control,
            top_type=top_type,
            top_value=top_value
        )
        # Build simple input query, use gcd_entity instead of q_entity
        input_query = input_builder.build_input_query(data)

    else:
        input_query, trie = input_builder.process_input(data, embedding_model=embedding_model)

    
    if trie is None:
        #TODO Modify to use direct generation method
        logger.warning(f"Question {id} has no valid paths found")
        return {
            "id": id,
            "question": question,
            "prediction": "",  # Model predicted reasoning path
        }  # Skip if no valid paths

    #TODO Step 2: Get path start and end special token IDs
    start_token_ids = model.tokenizer.convert_tokens_to_ids(
        input_builder.PATH_START_TOKEN  # Usually "<PATH>"
    )
    end_token_ids = model.tokenizer.convert_tokens_to_ids(
        input_builder.PATH_END_TOKEN  # Usually "</PATH>"
    )

    # Step 3: Prepare model input
    input = model.prepare_model_prompt(input_query)

    # Step 4: Generate reasoning paths using graph-constrained decoding
    prediction = model.generate_sentence(
        input,
        trie,  # Prefix tree constraint
        start_token_ids=start_token_ids,  # Path start marker
        end_token_ids=end_token_ids,  # Path end marker
        enable_constrained_by_default=True,  # Default constraint setting
    )
    #TODO Issue: Constrained decoding generates incomplete paths in 3B models
    if prediction is None:
        return None

    # Step 5: Build result dictionary
    result = {
        "id": id,
        "question": question,
        "prediction": prediction,  # Model predicted reasoning path
        # "ground_truth": answer,  # Ground truth answer
        # "ground_truth_paths": ground_paths,  # Ground truth reasoning paths
        # "input": input,  # Model input (for debugging)
    }
    return result


def Reretrieval_prediction_batch(data_list: List[Dict], input_builder, model, embedding_model=None, batch_size: int = 8, fact_embedding_store=None, enable_dynamic_search=False, triple_embeddings_cache=None, enable_top_control=True, top_type="fixed", top_value=50) -> List[Dict]:
    """
    Batch version of GCD prediction function
    
    Args:
        data_list: List of question data samples
        input_builder: Input builder
        model: Graph-constrained decoding model
        embedding_model: Embedding model
        batch_size: Batch size
        
    Returns:
        List of prediction result dictionaries
    """
    logger.info(f"Starting batch GCD prediction, {len(data_list)} queries, batch size {batch_size}")
    
    return []


