import json
from typing import Dict, Tuple

from ..information_extraction import OpenIE
from .openie_openai import ChunkInfo
from ..utils.misc_utils import NerRawOutput, TripleRawOutput
from ..utils.logging_utils import get_logger
from ..prompts import PromptTemplateManager
from ..llm.vllm_offline import VLLMOffline

logger = get_logger(__name__)


class VLLMOfflineOpenIE(OpenIE):
    """
    离线模式下的开放信息抽取(OpenIE)处理类
    
    该类继承自OpenIE基类，使用vLLM进行批量离线处理，包括命名实体识别(NER)和三元组抽取。
    主要用于处理大量文本数据，提高处理效率。
    """

    def __init__(self, global_config):
        """
        初始化VLLMOfflineOpenIE实例

        参数:
            global_config: 全局配置对象，包含模型和处理的配置信息
        """
        # 初始化提示模板管理器，用于生成NER和三元组抽取的提示
        self.prompt_template_manager = PromptTemplateManager(role_mapping={"system": "system", "user": "user", "assistant": "assistant"})
        # 初始化vLLM离线模型
        self.llm_model = VLLMOffline(global_config)

    #对于不同的文本提供不同类型的处理方式
    def batch_openie(self, chunks: Dict[str, ChunkInfo],type=None) -> Tuple[Dict[str, NerRawOutput], Dict[str, TripleRawOutput]]:
        """
        使用vLLM离线批处理模式进行批量开放信息抽取，包括命名实体识别和三元组抽取

        功能:
            1. 从输入文本块中提取段落
            2. 对每个段落进行命名实体识别
            3. 基于识别出的实体进行三元组抽取
            4. 处理并格式化输出结果

        参数:
            chunks (Dict[str, ChunkInfo]): 待处理的文本块字典
                - 键: 文本块的哈希值
                - 值: 包含文本内容的ChunkInfo对象

        返回:
            Tuple[Dict[str, NerRawOutput], Dict[str, TripleRawOutput]]:
                - 第一个字典: 包含每个文本块的NER结果
                - 第二个字典: 包含每个文本块的三元组抽取结果
        """
        # 从chunks中提取文本内容
        chunk_passages = {chunk_key: chunk["content"] for chunk_key, chunk in chunks.items()}

        # 为每个段落生成NER提示并批量处理
        if type=="query":
            ner_input_messages = [self.prompt_template_manager.render(name='ner_query', query=p) for p in chunk_passages.values()]
        else:
            ner_input_messages = [self.prompt_template_manager.render(name='ner', passage=p) for p in chunk_passages.values()]
        ner_output, ner_output_metadata = self.llm_model.batch_infer(ner_input_messages, json_template='ner', max_tokens=512)

        # 为每个段落生成三元组抽取提示并批量处理
        triple_extract_input_messages = [self.prompt_template_manager.render(
            name='triple_extraction',
            passage=passage,
            named_entity_json=named_entities
        ) for passage, named_entities in zip(chunk_passages.values(), ner_output)]
        triple_output, triple_output_metadata = self.llm_model.batch_infer(triple_extract_input_messages, json_template='triples', max_tokens=2048)

        # 处理NER结果
        ner_raw_outputs = []
        for idx, ner_output_instance in enumerate(ner_output):
            chunk_id = list(chunks.keys())[idx]
            response = ner_output_instance
            try:
                # 解析NER输出中的命名实体
                unique_entities = json.loads(response)["named_entities"]
            except Exception as e:
                unique_entities = []
                logger.warning(f"无法解析OpenIE的NER响应: {e}")
            if len(unique_entities) == 0:
                logger.warning(f"文本块 {chunk_id} 未提取到实体")
            # 创建NER输出对象
            ner_raw_output = NerRawOutput(chunk_id, response, unique_entities, {})
            ner_raw_outputs.append(ner_raw_output)
        # 构建NER结果字典
        ner_results_dict = {chunk_key: ner_raw_output for chunk_key, ner_raw_output in zip(chunks.keys(), ner_raw_outputs)}

        # 处理三元组抽取结果
        triple_raw_outputs = []
        for idx, triple_output_instance in enumerate(triple_output):
            chunk_id = list(chunks.keys())[idx]
            response = triple_output_instance
            try:
                # 解析三元组输出
                triples = json.loads(response)["triples"]
            except:
                triples = []
                logger.warning(f"无法解析OpenIE的三元组响应: {e}")
            if len(triples) == 0:
                logger.warning(f"文本块 {chunk_id} 未提取到三元组")
            # 创建三元组输出对象
            triple_raw_output = TripleRawOutput(chunk_id, response, triples, {})
            triple_raw_outputs.append(triple_raw_output)
        # 构建三元组结果字典
        triple_results_dict = {chunk_key: triple_raw_output for chunk_key, triple_raw_output in zip(chunks.keys(), triple_raw_outputs)}

        return ner_results_dict, triple_results_dict
