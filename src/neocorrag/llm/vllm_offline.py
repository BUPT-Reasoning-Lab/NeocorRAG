from typing import Tuple, List
import torch.cuda

from .base import BaseLLM, LLMConfig
from ..utils.llm_utils import TextChatMessage, PROMPT_JSON_TEMPLATE
from ..utils.logging_utils import get_logger

logger = get_logger(__name__)

from transformers import PreTrainedTokenizer

def convert_text_chat_messages_to_strings(messages: List[TextChatMessage], tokenizer: PreTrainedTokenizer, add_assistant_header=True) -> List[str]:
    """
    将文本聊天消息列表转换为字符串格式
    
    Args:
        messages: 聊天消息列表
        tokenizer: 预训练分词器
        add_assistant_header: 是否添加助手头部标识
    
    Returns:
        转换后的字符串列表
    """
    return tokenizer.apply_chat_template(conversation=messages, tokenize=False)

def convert_text_chat_messages_to_input_ids(messages: List[TextChatMessage], tokenizer: PreTrainedTokenizer, add_assistant_header=True) -> List[List[int]]:
    """
    将文本聊天消息列表转换为token ID序列
    
    Args:
        messages: 聊天消息列表
        tokenizer: 预训练分词器
        add_assistant_header: 是否添加助手头部标识
    
    Returns:
        token ID序列列表
    """
    # Use chat_template to convert conversation messages to model input format
    prompt = tokenizer.apply_chat_template(
        conversation=messages,
        chat_template=None,  # Use default template
        tokenize=False,  # Don't tokenize
        add_generation_prompt=True,  # Add generation prompt
        continue_final_message=False,  # Don't continue final message
        tools=None,  # Don't use tools
        documents=None,  # Don't use documents
    )
    # Encode the converted prompt
    encoded = tokenizer(prompt, add_special_tokens=False)
    return encoded['input_ids']

from vllm import SamplingParams, LLM
class VLLMOffline:
    """
    VLLM offline inference class
    Used for local VLLM large language model inference, supports batch processing and caching
    """

    def _init_llm_config(self) -> None:
        """Initialize LLM configuration"""
        self.llm_config = LLMConfig()

    def __init__(self, global_config, cache_dir=None, cache_filename=None, max_model_len=2048, **kwargs):#Limited VRAM, using 2048 for testing
        """
        Initialize VLLM offline inference
        
        Args:
            global_config: Global configuration object
            cache_dir: Cache directory path
            cache_filename: Cache filename
            max_model_len: Maximum model sequence length
            **kwargs: Other parameters
        """
        # Get model name, default to Llama-3.3-70B-Instruct
        model_name = kwargs.get('model_name', global_config.llm_name)
        if model_name is None:
            model_name = 'meta-llama/Llama-3.3-70B-Instruct'
        
        from vllm import LLM
        
        # Set parallel configuration
        pipeline_parallel_size = 1  # Pipeline parallel size

        # Set VLLM multiprocessing method
        import os
        os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
        
        self.model_name = model_name

        # Check CUDA environment at initialization start
        import os
        cuda_visible_devices = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        print(f"CUDA_VISIBLE_DEVICES: {cuda_visible_devices}")

        # Check actual available GPU count
        if torch.cuda.is_available():
            actual_gpu_count = torch.cuda.device_count()
            print(f"Actually detected GPU count: {actual_gpu_count}")
            for i in range(actual_gpu_count):
                print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
        else:
            print("CUDA不可用")
            actual_gpu_count = 0

        # Adjust tensor_parallel_size based on actual GPU count
        if actual_gpu_count == 0:
            tensor_parallel_size = 1
            print("No GPU detected, using CPU mode")
        # Special configuration for different model sizes
        elif '8B' in model_name:
            tensor_parallel_size = 1  # 8B model uses single GPU
        elif 'bnb' in model_name:
                kwargs['quantization'] = 'bitsandbytes'  # Use bitsandbytes quantization
                kwargs['load_format'] = 'bitsandbytes'
                tensor_parallel_size = 1
                pipeline_parallel_size = kwargs.get('num_gpus', torch.cuda.device_count())
        else:
            tensor_parallel_size = min(kwargs.get('num_gpus', actual_gpu_count), actual_gpu_count)
            print(f"Using GPU count: {tensor_parallel_size}")

        # Initialize VLLM model
        try:
            gpu_memory_utilization = kwargs.get('gpu_memory_utilization', 0.6)
            
            self.client = LLM(
                model=model_name,
                tensor_parallel_size=tensor_parallel_size,
                pipeline_parallel_size=pipeline_parallel_size,
                seed=kwargs.get('seed', 0),
                dtype='auto',
                max_seq_len_to_capture=max_model_len,
                enable_prefix_caching=False,
                enforce_eager=True,
                gpu_memory_utilization=gpu_memory_utilization,
                max_model_len=max_model_len,
                quantization=kwargs.get('quantization', None),
                load_format=kwargs.get('load_format', 'auto'),
                trust_remote_code=True,
                kv_cache_dtype='auto'
            )
        except (RuntimeError, Exception) as e:
            print(f"GPU initialization failed: {e}")
            print("Auto fallback to CPU mode...")
            # Fallback to CPU mode
            try:
                self.client = LLM(
                    model=model_name,
                    tensor_parallel_size=1,
                    pipeline_parallel_size=1,
                    seed=kwargs.get('seed', 0),
                    dtype='auto',
                    max_seq_len_to_capture=max_model_len,
                    enable_prefix_caching=False,
                    enforce_eager=True,
                    max_model_len=max_model_len,
                    quantization=None,
                    load_format='auto',
                    trust_remote_code=True,
                    device='cpu',
                )
                print("CPU mode initialization successful")
            except Exception as cpu_error:
                print(f"CPU mode also failed: {cpu_error}")
                print("Trying minimal configuration...")
                # Use minimal configuration
                try:
                    self.client = LLM(
                        model=model_name,
                        tensor_parallel_size=1,
                        pipeline_parallel_size=1,
                        seed=kwargs.get('seed', 0),
                        dtype='auto',
                        max_model_len=2048,
                        enable_prefix_caching=False,
                        enforce_eager=True,
                        quantization=None,
                        load_format='auto',
                        trust_remote_code=True,
                        device='cpu'
                    )
                    print("Minimal CPU configuration initialization successful")
                except Exception as final_error:
                    print(f"All initialization methods failed: {final_error}")
                    raise final_error
        
        # Get tokenizer
        self.tokenizer = self.client.get_tokenizer()
        
        # Add KV cache status monitoring
        logger.info(f"VLLM model initialization completed: {model_name}")
        logger.info(f"Model config: tensor_parallel_size={tensor_parallel_size}, max_model_len={max_model_len}, gpu_memory_utilization={gpu_memory_utilization}")
        logger.info("Note: If KV cache insufficient warning appears, system will auto-switch to RECOMPUTE mode")
        
        # Set cache file path
        if cache_filename is None:
            cache_filename = f'{model_name.replace("/", "_")}_cache.sqlite'
        if cache_dir is None:
            cache_dir = os.path.join(global_config.save_dir, "llm_cache")
        self.cache_file_name = os.path.join(cache_dir, cache_filename)
    
    def infer(self, messages: List[TextChatMessage], max_tokens=2048):
        """
        Single inference method, compatible with CacheOpenAI interface
        
        Args:
            messages: Chat message list
            max_tokens: Maximum generation tokens
        
        Returns:
            response: Generated response text
            metadata: Metadata containing token statistics
        """
        logger.info(f"Calling VLLM offline, # of messages {len(messages)}")
        
        # Wrap message list into batch format
        messages_list = [messages]
        
        # Convert to token ID sequence
        prompt_ids = convert_text_chat_messages_to_input_ids(messages_list, self.tokenizer)

        # Use VLLM for generation
        vllm_output = self.client.generate(
            prompt_token_ids=prompt_ids,  
            sampling_params=SamplingParams(max_tokens=max_tokens, temperature=0)
        )
        
        # Extract generation results
        response = vllm_output[0].outputs[0].text
        prompt_tokens = len(vllm_output[0].prompt_token_ids)
        completion_tokens = len(vllm_output[0].outputs[0].token_ids)
        
        # Build metadata
        metadata = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens
        }
        return response, metadata

    def batch_infer(self, messages_list: List[List[TextChatMessage]], max_tokens=2048, json_template=None):
        """
        Batch inference method
        
        Args:
            messages_list: List of message lists, each element is a conversation
            max_tokens: Maximum generation tokens
            json_template: JSON template name for guided decoding
        
        Returns:
            all_responses: List of all generated responses
            metadata: Metadata containing statistics
        """
        if len(messages_list) > 1:
            logger.info(f"Calling VLLM offline, # of messages {len(messages_list)}")

        # Set guided decoding options
        guided = None
        if json_template is not None:
            from vllm.model_executor.guided_decoding.guided_fields import GuidedDecodingRequest
            guided = GuidedDecodingRequest(guided_json=PROMPT_JSON_TEMPLATE[json_template])

        # Convert all message lists to token ID sequences
        all_prompt_ids = [convert_text_chat_messages_to_input_ids(messages, self.tokenizer) for messages in messages_list]
        
        # Limit batch size to avoid KV cache insufficiency
        max_batch_size = 50
        if len(all_prompt_ids) > max_batch_size:
            logger.warning(f"Batch size {len(all_prompt_ids)} exceeds limit {max_batch_size}, will process in batches to avoid KV cache insufficiency")
            
            all_responses = []
            all_prompt_tokens = []
            all_completion_tokens = []
            
            # Process in batches
            for i in range(0, len(all_prompt_ids), max_batch_size):
                batch_prompt_ids = all_prompt_ids[i:i + max_batch_size]
                logger.info(f"Processing batch {i//max_batch_size + 1}/{(len(all_prompt_ids) + max_batch_size - 1)//max_batch_size}")
                
                # Batch generation
                vllm_output = self.client.generate(
                    prompt_token_ids=batch_prompt_ids,
                    sampling_params=SamplingParams(max_tokens=max_tokens, temperature=0),
                    guided_options_request=guided
                )
                
                # Extract batch results
                batch_responses = [completion.outputs[0].text for completion in vllm_output]
                batch_prompt_tokens = [len(completion.prompt_token_ids) for completion in vllm_output]
                batch_completion_tokens = [len(completion.outputs[0].token_ids) for completion in vllm_output]
                
                all_responses.extend(batch_responses)
                all_prompt_tokens.extend(batch_prompt_tokens)
                all_completion_tokens.extend(batch_completion_tokens)
        else:
            # Process small batch directly
            logger.info(f"Starting to process {len(all_prompt_ids)} requests...")
            
            # Batch generation
            vllm_output = self.client.generate(
                prompt_token_ids=all_prompt_ids,
                sampling_params=SamplingParams(max_tokens=max_tokens, temperature=0),
                guided_options_request=guided
            )

            # Extract all generation results
            all_responses = [completion.outputs[0].text for completion in vllm_output]
            all_prompt_tokens = [len(completion.prompt_token_ids) for completion in vllm_output]
            all_completion_tokens = [len(completion.outputs[0].token_ids) for completion in vllm_output]

        # Build metadata
        metadata = {
            "prompt_tokens": sum(all_prompt_tokens),
            "completion_tokens": sum(all_completion_tokens),
            "num_request": len(messages_list)
        }
        return all_responses, metadata
