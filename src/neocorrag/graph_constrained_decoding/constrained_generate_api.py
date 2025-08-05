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


def gcd_prediction(data, input_builder, model, embedding_model=None, fact_embedding_store=None, enable_dynamic_search=False, triple_embeddings_cache=None, enable_top_control=True, top_type="fixed", top_value=50):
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

    # 步骤1: 构建输入查询、真实路径和前缀树约束
    if enable_dynamic_search and embedding_model is not None and fact_embedding_store is not None:
        # 使用动态搜索方法
        logger.info(f"为问题 {id} 使用动态搜索方法")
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
        # 构建简单的输入查询，使用gcd_entity而不是q_entity
        input_query = input_builder.build_input_query(data)

    else:
        input_query, trie = input_builder.process_input(data, embedding_model=embedding_model)

    
    if trie is None:
        #TODO 修改为使用直接生成的方式
        logger.warning(f"问题 {id} 没有找到有效路径")
        return {
            "id": id,
            "question": question,
            "prediction": "",  # 模型预测的推理路径
        }  # 如果没有有效路径，跳过

    #TODO 步骤2: 获取路径开始和结束的特殊token ID 路径转字符串的时候追加？
    start_token_ids = model.tokenizer.convert_tokens_to_ids(
        input_builder.PATH_START_TOKEN  # 通常是 "<PATH>"
    )
    end_token_ids = model.tokenizer.convert_tokens_to_ids(
        input_builder.PATH_END_TOKEN  # 通常是 "</PATH>"
    )

    # 步骤3: 准备模型输入（添加对话模板等）
    input = model.prepare_model_prompt(input_query)

    # 步骤4: 使用图约束解码生成推理路径
    prediction = model.generate_sentence(
        input,
        trie,  # 前缀树约束，确保生成路径在知识图谱中存在
        start_token_ids=start_token_ids,  # 路径开始标记
        end_token_ids=end_token_ids,  # 路径结束标记
        enable_constrained_by_default=True,  # 默认不启用约束False
    )
    #TODO 现在有一个问题是使用约束编码时prediction 可以精准的按照规范格式去生成但是在目前的3B模型中会有路径生成不完整的现象产生，需要进一步修改
    if prediction is None:
        return None

    # 步骤5: 构建结果字典
    result = {
        "id": id,
        "question": question,
        "prediction": prediction,  # 模型预测的推理路径
        # "ground_truth": answer,  # 真实答案
        # "ground_truth_paths": ground_paths,  # 真实推理路径
        # "input": input,  # 模型输入（用于调试）
    }
    return result


def gcd_prediction_batch(data_list: List[Dict], input_builder, model, embedding_model=None, batch_size: int = 8, fact_embedding_store=None, enable_dynamic_search=False, triple_embeddings_cache=None, enable_top_control=True, top_type="fixed", top_value=50) -> List[Dict]:
    """
    批处理版本的GCD预测函数：使用图约束解码批量生成推理路径和答案
    
    注意：这个函数只是将多个gcd_prediction并行处理，每个data仍然在自己的graph中寻找相似节点
    
    Args:
        data_list: 问题数据样本列表
        input_builder: 输入构建器（负责构建提示词和前缀树）
        model: 图约束解码模型
        embedding_model: 嵌入模型，用于实体相似度计算
        batch_size: 批处理大小
        
    Returns:
        预测结果字典列表
    """
    logger.info(f"开始批量GCD预测，共{len(data_list)}个查询，批处理大小{batch_size}")
    
    results = []
    
    # 分批处理数据，每个批次内的data独立处理
    for batch_start in tqdm(range(0, len(data_list), batch_size), desc="处理批次"):
        batch_end = min(batch_start + batch_size, len(data_list))
        batch_data = data_list[batch_start:batch_end]
        
        # 处理当前批次
        batch_results = _process_gcd_batch_independent(
            batch_data, 
            input_builder, 
            model, 
            embedding_model
        )
        
        results.extend(batch_results)
        
        # 清理内存
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    logger.info(f"批量GCD预测完成，共处理{len(results)}个查询")
    return results


def _process_gcd_batch_independent(batch_data: List[Dict], input_builder, model, embedding_model=None) -> List[Dict]:
    """
    处理单个批次的GCD预测，每个data独立处理
    
    Args:
        batch_data: 批次数据
        input_builder: 输入构建器
        model: 模型
        embedding_model: 嵌入模型
        
    Returns:
        批次结果列表
    """
    batch_results = []
    
    for data in batch_data:
        try:
            # 直接调用单个预测函数，保持原有的逻辑
            result = gcd_prediction(data, input_builder, model, embedding_model, 
                                  fact_embedding_store=fact_embedding_store,
                                  enable_dynamic_search=enable_dynamic_search, 
                                  triple_embeddings_cache=triple_embeddings_cache,
                                  enable_top_control=enable_top_control,
                                  top_type=top_type,
                                  top_value=top_value)
            
            if result is None:
                # 如果预测失败，返回空结果
                result = {
                    "id": data.get("id", "unknown"),
                    "question": data.get("question", ""),
                    "prediction": "",
                }
            
            batch_results.append(result)
            
        except Exception as e:
            logger.warning(f"处理数据失败 {data.get('id', 'unknown')}: {e}")
            batch_results.append({
                "id": data.get("id", "unknown"),
                "question": data.get("question", ""),
                "prediction": "",
                "error": str(e)
            })
    
    return batch_results

