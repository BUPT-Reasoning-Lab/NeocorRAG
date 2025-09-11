import logging
from argparse import ArgumentTypeError
from dataclasses import dataclass
from hashlib import md5
from typing import Dict, Any, List, Tuple, Literal, Union, Optional
import numpy as np
import re

from .typing import Triple
from .llm_utils import filter_invalid_triples

logger = logging.getLogger(__name__)

@dataclass
class NerRawOutput:
    """
    命名实体识别(NER)的原始输出数据类
    
    属性:
        chunk_id: 文本块的唯一标识符
        response: 原始响应文本
        unique_entities: 识别出的唯一实体列表
        metadata: 额外的元数据信息
    """
    chunk_id: str
    response: str
    unique_entities: List[str]
    metadata: Dict[str, Any]


@dataclass
class TripleRawOutput:
    """
    三元组抽取的原始输出数据类
    
    属性:
        chunk_id: 文本块的唯一标识符
        response: 原始响应文本
        triples: 抽取出的三元组列表
        metadata: 额外的元数据信息
    """
    chunk_id: str
    response: str
    triples: List[List[str]]
    metadata: Dict[str, Any]

@dataclass
class LinkingOutput:
    """
    链接输出的数据类
    
    属性:
        score: 链接分数数组
        type: 链接类型，可以是'node'或'dpr'
    """
    score: np.ndarray
    type: Literal['node', 'dpr']

@dataclass
class QuerySolution:
    """
    查询解决方案的数据类
    
    属性:
        question: 查询问题
        docs: 检索到的文档列表
        doc_scores: 文档分数数组
        answer: 生成的答案
        gold_answers: 标准答案列表
        gold_docs: 标准文档列表
    """
    question: str
    docs: List[str]
    doc_scores: np.ndarray = None
    reasoning_paths: str = None
    answer: str = None
    gold_answers: List[str] = None
    gold_docs: Optional[List[str]] = None


    def to_dict(self):
        """
        将查询解决方案转换为字典格式
        
        返回:
            包含查询问题、答案、文档等信息的字典
        """
        return {
            "question": self.question,
            "reasoning_paths":self.reasoning_paths,
            "answer": self.answer,
            "gold_answers": self.gold_answers,
            "docs": self.docs[:5],
            "doc_scores": [round(v, 4) for v in self.doc_scores.tolist()[:5]]  if self.doc_scores is not None else None,
            "gold_docs": self.gold_docs,
        }

def text_processing(text):
    """
    文本预处理函数
    
    功能:
        1. 将输入转换为字符串
        2. 转换为小写
        3. 只保留字母、数字和空格
        4. 去除首尾空白字符
    
    参数:
        text: 输入文本，可以是字符串或列表
    
    返回:
        处理后的文本
    """
    if isinstance(text, list):
        return [text_processing(t) for t in text]
    if not isinstance(text, str):
        text = str(text)
    return re.sub('[^A-Za-z0-9 ]', ' ', text.lower()).strip()

def reformat_openie_results(corpus_openie_results) -> (Dict[str, NerRawOutput], Dict[str, TripleRawOutput]):
    """
    重新格式化OpenIE结果
    
    功能:
        将OpenIE结果转换为标准化的NER和三元组输出格式
    
    参数:
        corpus_openie_results: OpenIE处理结果列表
    
    返回:
        包含NER结果和三元组结果的元组
    """
            # Build NER output dictionary
    ner_output_dict = {
        chunk_item['idx']: NerRawOutput(
            chunk_id=chunk_item['idx'],
            response=None,
            metadata={},
            unique_entities=list(np.unique(chunk_item['extracted_entities']))
        )
        for chunk_item in corpus_openie_results
    }
            # Build triple output dictionary
    triple_output_dict = {
        chunk_item['idx']: TripleRawOutput(
            chunk_id=chunk_item['idx'],
            response=None,
            metadata={},
            triples=filter_invalid_triples(triples=chunk_item['extracted_triples'])
        )
        for chunk_item in corpus_openie_results
    }

    return ner_output_dict, triple_output_dict

def extract_entity_nodes(chunk_triples: List[List[Triple]]) -> (List[str], List[List[str]]):
    """
    从三元组中提取实体节点
    
    功能:
        1. 从每个文本块的三元组中提取唯一实体
        2. 构建实体节点列表
    
    参数:
        chunk_triples: 文本块三元组列表
    
    返回:
        包含所有唯一实体和每个文本块实体列表的元组
    """
    chunk_triple_entities = []  # Store unique entities in each text chunk
    for triples in chunk_triples:
        triple_entities = set()
        for t in triples:
            if len(t) == 3:
                triple_entities.update([t[0], t[2]])  # Extract subject and object as entities, using set addition method, actually adding as entities rather than lists
            else:
                logger.warning(f"在构建图时发现无效的三元组: {t}")
        chunk_triple_entities.append(list(triple_entities))
    # Get all unique entities
    graph_nodes = list(np.unique([ent for ents in chunk_triple_entities for ent in ents]))
    return graph_nodes, chunk_triple_entities

def flatten_facts(chunk_triples: List[Triple]) -> List[Triple]:
    """
    将文本块的三元组列表展平为单一的三元组列表
    
    功能:
        1. 合并所有文本块的三元组
        2. 去除重复的三元组
    
    参数:
        chunk_triples: 文本块三元组列表
    
    返回:
        去重后的三元组列表
    """
    graph_triples = []  # Store all unique relation triples
    for triples in chunk_triples:
        graph_triples.extend([tuple(t) for t in triples])
    graph_triples = list(set(graph_triples))  # Remove duplicates
    return graph_triples

def min_max_normalize(x):
    """
    对数组进行最小-最大归一化
    
    参数:
        x: 输入数组
    
    返回:
        归一化后的数组
    """
    return (x - np.min(x)) / (np.max(x) - np.min(x))

def compute_mdhash_id(content: str, prefix: str = "") -> str:
    """
    计算内容的MD5哈希值并添加前缀
    
    功能:
        1. 计算输入字符串的MD5哈希值
        2. 可选择性地添加前缀
    
    参数:
        content: 要计算哈希的输入字符串
        prefix: 要添加到哈希值前面的前缀字符串
    
    返回:
        包含前缀的MD5哈希字符串
    """
    return prefix + md5(content.encode()).hexdigest()

def all_values_of_same_length(data: dict) -> bool:
    """
    检查字典中所有值的长度是否相同
    
    功能:
        1. 检查字典中所有值的长度是否一致
        2. 空字典被视为所有值长度相同
    
    参数:
        data: 要检查的字典
    
    返回:
        如果所有值长度相同或字典为空则返回True，否则返回False
    """
    value_iter = iter(data.values())
    try:
        first_length = len(next(value_iter))
    except StopIteration:
        return True
    return all(len(seq) == first_length for seq in value_iter)

def string_to_bool(v):
    """
    将字符串转换为布尔值
    
    功能:
        将各种表示布尔值的字符串转换为Python布尔值
    
    参数:
        v: 要转换的输入值
    
    返回:
        转换后的布尔值
    
    异常:
        当输入值无法转换为布尔值时抛出ArgumentTypeError
    """
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise ArgumentTypeError(
            f"期望真值: 得到 {v} 但期望是 yes/no, true/false, t/f, y/n, 1/0 之一(不区分大小写)."
        )
