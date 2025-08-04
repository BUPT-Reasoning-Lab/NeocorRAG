import json
import re
from dataclasses import dataclass
from typing import Dict, Any, List, TypedDict, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

from ..prompts import PromptTemplateManager
from ..utils.logging_utils import get_logger
from ..utils.llm_utils import fix_broken_generated_json, filter_invalid_triples
from ..utils.misc_utils import TripleRawOutput, NerRawOutput
from ..llm.openai_gpt import CacheOpenAI

logger = get_logger(__name__)

# 定义文本块信息的类型字典
class ChunkInfo(TypedDict):
    num_tokens: int  # 文本块中的token数量
    content: str     # 文本块的内容
    chunk_order: List[Tuple]  # 文本块的顺序信息
    full_doc_ids: List[str]   # 完整文档的ID列表

# 定义LLM输入的数据类
@dataclass
class LLMInput:
    chunk_id: str           # 文本块的ID
    input_message: List[Dict]  # 输入消息列表

# 从LLM响应中提取命名实体的辅助函数
def _extract_ner_from_response(real_response):
    """
    从LLM响应中提取命名实体，支持多种响应格式
    
    参数:
        real_response: LLM的原始响应
        
    返回:
        List[str]: 提取到的命名实体列表
    """
    try:
        # 方法1: 尝试匹配包含named_entities的JSON对象
        pattern = r'\{[^{}]*"named_entities"\s*:\s*\[[^\]]*\][^{}]*\}'
        match = re.search(pattern, real_response, re.DOTALL)
        if match:
            return eval(match.group())["named_entities"]
        
        # 方法2: 尝试匹配任何JSON数组格式的响应
        # 查找可能的JSON数组模式
        array_pattern = r'\[[^\]]*"[^"]*"[^\]]*\]'
        array_matches = re.findall(array_pattern, real_response)
        if array_matches:
            # 尝试解析第一个找到的数组
            for array_str in array_matches:
                try:
                    entities = eval(array_str)
                    if isinstance(entities, list) and all(isinstance(e, str) for e in entities):
                        return entities
                except:
                    continue
        
        # 方法3: 尝试解析整个响应为JSON
        try:
            # 清理响应，移除可能的markdown格式
            cleaned_response = real_response.strip()
            if cleaned_response.startswith('```json'):
                cleaned_response = cleaned_response[7:]
            if cleaned_response.endswith('```'):
                cleaned_response = cleaned_response[:-3]
            cleaned_response = cleaned_response.strip()
            
            parsed_json = json.loads(cleaned_response)
            
            # 检查是否有named_entities字段
            if isinstance(parsed_json, dict) and "named_entities" in parsed_json:
                return parsed_json["named_entities"]
            
            # 检查是否直接是实体列表
            if isinstance(parsed_json, list) and all(isinstance(e, str) for e in parsed_json):
                return parsed_json
            
            # 检查是否有其他可能的实体字段
            for key in parsed_json:
                if isinstance(parsed_json[key], list) and all(isinstance(e, str) for e in parsed_json[key]):
                    return parsed_json[key]
                    
        except json.JSONDecodeError:
            pass
        
        # 方法4: 使用正则表达式提取引号包围的实体
        entity_pattern = r'"([^"]+)"'
        entities = re.findall(entity_pattern, real_response)
        if entities:
            # 过滤掉一些常见的非实体词
            filtered_entities = []
            for entity in entities:
                # 过滤掉太短的实体和常见的非实体词
                if len(entity) > 1 and entity.lower() not in ['the', 'and', 'or', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by']:
                    filtered_entities.append(entity)
            return filtered_entities
        
        # 如果所有方法都失败，返回空列表
        logger.warning(f"无法从响应中提取命名实体: {real_response[:200]}...")
        return []
        
    except Exception as e:
        logger.error(f"提取命名实体时发生错误: {e}")
        return []

class OpenIE:
    """
    OpenIE类：用于执行开放信息抽取，包括命名实体识别和三元组抽取
    """
    def __init__(self, llm_model: CacheOpenAI):
        # 初始化提示模板管理器
        self.prompt_template_manager = PromptTemplateManager(role_mapping={"system": "system", "user": "user", "assistant": "assistant"})
        self.llm_model = llm_model

    def ner(self, chunk_key: str, passage: str,type: str=None) -> NerRawOutput:
        """
        执行命名实体识别
        
        参数:
            chunk_key: 文本块的唯一标识符
            passage: 要处理的文本段落
            
        返回:
            NerRawOutput: 包含识别出的实体和元数据的输出对象
        """
        # 预处理：准备NER提示
        if type == "query":
            ner_input_message = self.prompt_template_manager.render(name='ner_query', query=passage)
        else:
            ner_input_message = self.prompt_template_manager.render(name='ner', passage=passage)
        
        max_retries = 3
        raw_response = ""
        metadata = {}
        
        for attempt in range(max_retries + 1):
            try:
                # 调用LLM进行推理
                raw_response, metadata, cache_hit = self.llm_model.infer(
                    messages=ner_input_message,
                )
                metadata['cache_hit'] = cache_hit
                # 处理长度限制导致的截断响应
                if metadata['finish_reason'] == 'length':
                    real_response = fix_broken_generated_json(raw_response)
                else:
                    real_response = raw_response
                # 提取实体并去重
                logger.info(f"real_reponse:{real_response}")
                extracted_entities = _extract_ner_from_response(real_response)
                unique_entities = list(dict.fromkeys(extracted_entities))
                
                # 如果成功解析，直接返回
                return NerRawOutput(
                    chunk_id=chunk_key,
                    response=raw_response,
                    unique_entities=unique_entities,
                    metadata=metadata
                )

            except Exception as e:
                # 异常处理：记录错误并决定是否重试
                if attempt < max_retries:
                    logger.warning(f"NER failed for chunk {chunk_key}, attempt {attempt + 1}/{max_retries + 1}. Error: {e}")
                    continue
                else:
                    logger.warning(f"NER failed after {max_retries + 1} attempts for chunk {chunk_key}. Error: {e}")
                    metadata.update({'error': str(e)})
                    return NerRawOutput(
                        chunk_id=chunk_key,
                        response=raw_response,
                        unique_entities=[],
                        metadata=metadata
                    )

    def triple_extraction(self, chunk_key: str, passage: str, named_entities: List[str]) -> TripleRawOutput:
        """
        执行三元组抽取
        
        参数:
            chunk_key: 文本块的唯一标识符
            passage: 要处理的文本段落
            named_entities: 已识别的命名实体列表
            
        返回:
            TripleRawOutput: 包含抽取的三元组和元数据的输出对象
        """
        def _extract_triples_from_response(real_response):
            """
            从LLM响应中提取三元组，支持多种响应格式
            
            参数:
                real_response: LLM的原始响应
                
            返回:
                List[List[str]]: 提取到的三元组列表
            """
            try:
                # 方法1: 尝试匹配包含triples的JSON对象
                pattern = r'\{[^{}]*"triples"\s*:\s*\[[^\]]*\][^{}]*\}'
                match = re.search(pattern, real_response, re.DOTALL)
                if match:
                    return eval(match.group())["triples"]
                
                # 方法2: 尝试解析整个响应为JSON
                try:
                    # 清理响应，移除可能的markdown格式
                    cleaned_response = real_response.strip()
                    if cleaned_response.startswith('```json'):
                        cleaned_response = cleaned_response[7:]
                    if cleaned_response.endswith('```'):
                        cleaned_response = cleaned_response[:-3]
                    cleaned_response = cleaned_response.strip()
                    
                    parsed_json = json.loads(cleaned_response)
                    
                    # 检查是否有triples字段
                    if isinstance(parsed_json, dict) and "triples" in parsed_json:
                        return parsed_json["triples"]
                    
                    # 检查是否直接是三元组列表
                    if isinstance(parsed_json, list) and all(isinstance(t, list) and len(t) == 3 for t in parsed_json):
                        return parsed_json
                    
                    # 检查是否有其他可能的三元组字段
                    for key in parsed_json:
                        if isinstance(parsed_json[key], list) and all(isinstance(t, list) and len(t) == 3 for t in parsed_json[key]):
                            return parsed_json[key]
                            
                except json.JSONDecodeError:
                    pass
                
                # 方法3: 使用正则表达式提取三元组模式
                # 查找可能的数组模式，每个数组包含3个元素
                triple_pattern = r'\[[^\]]*"[^"]*"[^\]]*"[^"]*"[^\]]*"[^"]*"[^\]]*\]'
                triple_matches = re.findall(triple_pattern, real_response)
                if triple_matches:
                    triples = []
                    for triple_str in triple_matches:
                        try:
                            triple = eval(triple_str)
                            if isinstance(triple, list) and len(triple) == 3:
                                triples.append(triple)
                        except:
                            continue
                    if triples:
                        return triples
                
                # 如果所有方法都失败，返回空列表
                logger.warning(f"无法从响应中提取三元组: {real_response[:200]}...")
                return []
                
            except Exception as e:
                logger.error(f"提取三元组时发生错误: {e}")
                return []

        # 预处理：准备三元组抽取提示
        messages = self.prompt_template_manager.render(
            name='triple_extraction',
            passage=passage,
            named_entity_json=json.dumps({"named_entities": named_entities})
        )

        max_retries = 3
        raw_response = ""
        metadata = {}
        
        for attempt in range(max_retries + 1):
            try:
                # 调用LLM进行推理
                raw_response, metadata, cache_hit = self.llm_model.infer(
                    messages=messages,
                )
                metadata['cache_hit'] = cache_hit
                # 处理长度限制导致的截断响应
                if metadata['finish_reason'] == 'length':
                    real_response = fix_broken_generated_json(raw_response)
                else:
                    real_response = raw_response
                # 提取并过滤三元组
                extracted_triples = _extract_triples_from_response(real_response)
                triplets = filter_invalid_triples(triples=extracted_triples)
                
                # 如果成功解析，直接返回
                return TripleRawOutput(
                    chunk_id=chunk_key,
                    response=raw_response,
                    metadata=metadata,
                    triples=triplets
                )

            except Exception as e:
                # 异常处理：记录错误并决定是否重试
                if attempt < max_retries:
                    logger.warning(f"Triple extraction failed for chunk {chunk_key}, attempt {attempt + 1}/{max_retries + 1}. Error: {e}")
                    continue
                else:
                    logger.warning(f"Triple extraction failed after {max_retries + 1} attempts for chunk {chunk_key}. Error: {e}")
                    metadata.update({'error': str(e)})
                    return TripleRawOutput(
                        chunk_id=chunk_key,
                        response=raw_response,
                        metadata=metadata,
                        triples=[]
                    )

    def openie(self, chunk_key: str, passage: str) -> Dict[str, Any]:
        """
        执行完整的开放信息抽取流程
        
        参数:
            chunk_key: 文本块的唯一标识符
            passage: 要处理的文本段落
            
        返回:
            Dict: 包含NER和三元组抽取结果的字典
        """
        # 先执行NER
        ner_output = self.ner(chunk_key=chunk_key, passage=passage)
        # 基于NER结果执行三元组抽取
        triple_output = self.triple_extraction(chunk_key=chunk_key, passage=passage, named_entities=ner_output.unique_entities)
        return {"ner": ner_output, "triplets": triple_output}

    def batch_openie(self, chunks: Dict[str, ChunkInfo],type: str=None) -> Tuple[Dict[str, NerRawOutput], Dict[str, TripleRawOutput]]:
        """
        批量执行开放信息抽取，使用多线程并行处理
        
        参数:
            chunks: 要处理的文本块字典，键为块ID，值为块信息
            
        返回:
            Tuple: 包含NER结果字典和三元组结果字典的元组
        """
        # 提取文本段落
        chunk_passages = {chunk_key: chunk["content"] for chunk_key, chunk in chunks.items()}

        # 初始化NER处理
        ner_results_list = []
        total_prompt_tokens = 0
        total_completion_tokens = 0
        num_cache_hit = 0

        # 使用线程池并行处理NER
        with ThreadPoolExecutor() as executor:
            # 为每个块创建NER任务
            ner_futures = {
                executor.submit(self.ner, chunk_key, passage,type): chunk_key
                for chunk_key, passage in chunk_passages.items()
            }

            # 使用进度条显示处理进度
            pbar = tqdm(as_completed(ner_futures), total=len(ner_futures), desc="NER")
            for future in pbar:
                result = future.result()
                ner_results_list.append(result)
                # 更新统计信息
                metadata = result.metadata
                total_prompt_tokens += metadata.get('prompt_tokens', 0)
                total_completion_tokens += metadata.get('completion_tokens', 0)
                if metadata.get('cache_hit'):
                    num_cache_hit += 1

                pbar.set_postfix({
                    'total_prompt_tokens': total_prompt_tokens,
                    'total_completion_tokens': total_completion_tokens,
                    'num_cache_hit': num_cache_hit
                })

        # 初始化三元组抽取处理
        triple_results_list = []
        total_prompt_tokens, total_completion_tokens, num_cache_hit = 0, 0, 0
        
        # 使用线程池并行处理三元组抽取
        with ThreadPoolExecutor() as executor:
            # 为每个NER结果创建三元组抽取任务
            re_futures = {
                executor.submit(self.triple_extraction, ner_result.chunk_id,
                                chunk_passages[ner_result.chunk_id],
                                ner_result.unique_entities): ner_result.chunk_id
                for ner_result in ner_results_list
            }
            
            # 使用进度条显示处理进度
            pbar = tqdm(as_completed(re_futures), total=len(re_futures), desc="Extracting triples")
            for future in pbar:
                result = future.result()
                triple_results_list.append(result)
                # 更新统计信息
                metadata = result.metadata
                total_prompt_tokens += metadata.get('prompt_tokens', 0)
                total_completion_tokens += metadata.get('completion_tokens', 0)#TODO 抽取时都报错{'error': "Error code: 400 - {'error': {'message': 'Model Not Exist', 'type': 'invalid_request_error', 'param': None, 'code': 'invalid_request_error'}}"}是不是模型使用不正确还是
                if metadata.get('cache_hit'):
                    num_cache_hit += 1
                pbar.set_postfix({
                    'total_prompt_tokens': total_prompt_tokens,
                    'total_completion_tokens': total_completion_tokens,
                    'num_cache_hit': num_cache_hit
                })

        # 将结果转换为字典格式
        ner_results_dict = {res.chunk_id: res for res in ner_results_list}
        triple_results_dict = {res.chunk_id: res for res in triple_results_list}

        return ner_results_dict, triple_results_dict
