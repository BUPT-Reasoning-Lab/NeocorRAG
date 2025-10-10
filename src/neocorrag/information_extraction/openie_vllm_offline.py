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
    Offline Open Information Extraction (OpenIE) processing class
    
    This class inherits from the OpenIE base class and uses vLLM for batch offline processing, including Named Entity Recognition (NER) and triple extraction.
    Mainly used for processing large amounts of text data to improve processing efficiency.
    """

    def __init__(self, global_config):
        """
        Initialize VLLMOfflineOpenIE instance

        Args:
            global_config: Global configuration object containing model and processing configuration information
        """
        # Initialize prompt template manager for generating NER and triple extraction prompts
        self.prompt_template_manager = PromptTemplateManager(role_mapping={"system": "system", "user": "user", "assistant": "assistant"})
        # Initialize vLLM offline model
        self.llm_model = VLLMOffline(global_config)

    #Provide different processing methods for different text types
    def batch_openie(self, chunks: Dict[str, ChunkInfo],type=None) -> Tuple[Dict[str, NerRawOutput], Dict[str, TripleRawOutput]]:
        """
        Use vLLM offline batch processing mode for batch open information extraction, including named entity recognition and triple extraction

        Functions:
            1. Extract paragraphs from input text chunks
            2. Perform named entity recognition on each paragraph
            3. Perform triple extraction based on identified entities
            4. Process and format output results

        Args:
            chunks (Dict[str, ChunkInfo]): Dictionary of text chunks to be processed
                - Key: Hash value of text chunk
                - Value: ChunkInfo object containing text content

        Returns:
            Tuple[Dict[str, NerRawOutput], Dict[str, TripleRawOutput]]:
                - First dictionary: Contains NER results for each text chunk
                - Second dictionary: Contains triple extraction results for each text chunk
        """
        # Extract text content from chunks
        chunk_passages = {chunk_key: chunk["content"] for chunk_key, chunk in chunks.items()}

        # Generate NER prompts for each paragraph and batch process
        if type=="query":
            ner_input_messages = [self.prompt_template_manager.render(name='ner_query', query=p) for p in chunk_passages.values()]
        else:
            ner_input_messages = [self.prompt_template_manager.render(name='ner', passage=p) for p in chunk_passages.values()]
        ner_output, ner_output_metadata = self.llm_model.batch_infer(ner_input_messages, json_template='ner', max_tokens=512)

        # Generate triple extraction prompts for each paragraph and batch process
        triple_extract_input_messages = [self.prompt_template_manager.render(
            name='triple_extraction',
            passage=passage,
            named_entity_json=named_entities
        ) for passage, named_entities in zip(chunk_passages.values(), ner_output)]
        triple_output, triple_output_metadata = self.llm_model.batch_infer(triple_extract_input_messages, json_template='triples', max_tokens=2048)

        # Process NER results
        ner_raw_outputs = []
        for idx, ner_output_instance in enumerate(ner_output):
            chunk_id = list(chunks.keys())[idx]
            response = ner_output_instance
            try:
                # Parse named entities from NER output
                unique_entities = json.loads(response)["named_entities"]
            except Exception as e:
                unique_entities = []
                logger.warning(f"无法解析OpenIE的NER响应: {e}")
            if len(unique_entities) == 0:
                logger.warning(f"文本块 {chunk_id} 未提取到实体")
            # Create NER output object
            ner_raw_output = NerRawOutput(chunk_id, response, unique_entities, {})
            ner_raw_outputs.append(ner_raw_output)
        # Build NER results dictionary
        ner_results_dict = {chunk_key: ner_raw_output for chunk_key, ner_raw_output in zip(chunks.keys(), ner_raw_outputs)}

        # Process triple extraction results
        triple_raw_outputs = []
        for idx, triple_output_instance in enumerate(triple_output):
            chunk_id = list(chunks.keys())[idx]
            response = triple_output_instance
            try:
                # Parse triple output
                triples = json.loads(response)["triples"]
            except:
                triples = []
                logger.warning(f"无法解析OpenIE的三元组响应: {e}")
            if len(triples) == 0:
                logger.warning(f"文本块 {chunk_id} 未提取到三元组")
            # Create triple output object
            triple_raw_output = TripleRawOutput(chunk_id, response, triples, {})
            triple_raw_outputs.append(triple_raw_output)
        # Build triple results dictionary
        triple_results_dict = {chunk_key: triple_raw_output for chunk_key, triple_raw_output in zip(chunks.keys(), triple_raw_outputs)}

        return ner_results_dict, triple_results_dict
