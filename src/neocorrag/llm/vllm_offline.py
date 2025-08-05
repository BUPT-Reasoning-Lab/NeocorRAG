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
    # 使用chat_template将对话消息转换为模型输入格式
    prompt = tokenizer.apply_chat_template(
        conversation=messages,
        chat_template=None,  # 使用默认模板
        tokenize=False,  # 不进行分词
        add_generation_prompt=True,  # 添加生成提示
        continue_final_message=False,  # 不继续最后一条消息
        tools=None,  # 不使用工具
        documents=None,  # 不使用文档
    )
    # 对转换后的提示进行编码
    encoded = tokenizer(prompt, add_special_tokens=False)
    return encoded['input_ids']

from vllm import SamplingParams, LLM
class VLLMOffline:
    """
    VLLM离线推理类
    用于在本地使用VLLM进行大语言模型推理，支持批处理和缓存
    """

    def _init_llm_config(self) -> None:
        """初始化LLM配置"""
        self.llm_config = LLMConfig()

    def __init__(self, global_config, cache_dir=None, cache_filename=None, max_model_len=2048, **kwargs):#显存不够测试使用2048 4096
        """
        初始化VLLM离线推理器
        
        Args:
            global_config: 全局配置对象
            cache_dir: 缓存目录路径
            cache_filename: 缓存文件名
            max_model_len: 最大模型序列长度
            **kwargs: 其他参数
        """
        # 获取模型名称，默认为Llama-3.3-70B-Instruct
        model_name = kwargs.get('model_name', global_config.llm_name)
        if model_name is None:
            model_name = 'meta-llama/Llama-3.3-70B-Instruct'
        
        from vllm import LLM
        
        # 设置并行配置
        pipeline_parallel_size = 1  # 流水线并行大小

        # 设置VLLM多进程方法
        import os
        os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
        
        self.model_name = model_name

        # 在初始化开始时检查CUDA环境
        import os
        cuda_visible_devices = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        print(f"CUDA_VISIBLE_DEVICES: {cuda_visible_devices}")

        # 检查实际可用的GPU数量
        if torch.cuda.is_available():
            actual_gpu_count = torch.cuda.device_count()
            print(f"实际检测到的GPU数量: {actual_gpu_count}")
            for i in range(actual_gpu_count):
                print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
        else:
            print("CUDA不可用")
            actual_gpu_count = 0

        # 根据实际GPU数量调整tensor_parallel_size
        if actual_gpu_count == 0:
            tensor_parallel_size = 1
            print("没有检测到GPU，使用CPU模式")
        # 针对不同模型大小的特殊配置
        elif '8B' in model_name:
            tensor_parallel_size = 1  # 8B模型使用单GPU
        elif 'bnb' in model_name:
                kwargs['quantization'] = 'bitsandbytes'  # 使用bitsandbytes量化
                kwargs['load_format'] = 'bitsandbytes'
                tensor_parallel_size = 1
                pipeline_parallel_size = kwargs.get('num_gpus', torch.cuda.device_count())
        else:
            tensor_parallel_size = min(kwargs.get('num_gpus', actual_gpu_count), actual_gpu_count)
            print(f"使用GPU数量: {tensor_parallel_size}")

        # 初始化VLLM模型
        try:
            # 增加GPU内存利用率以提供更多KV缓存空间
            gpu_memory_utilization = kwargs.get('gpu_memory_utilization', 0.6)  # 从0.6增加到0.8
            
            self.client = LLM(
                model=model_name,  # 模型名称
                tensor_parallel_size=tensor_parallel_size,  # 张量并行大小
                pipeline_parallel_size=pipeline_parallel_size,  # 流水线并行大小
                seed=kwargs.get('seed', 0),  # 随机种子
                dtype='auto',  # 自动选择数据类型
                max_seq_len_to_capture=max_model_len,  # 最大捕获序列长度
                enable_prefix_caching=False,  # 禁用前缀缓存以节省内存
                enforce_eager=True,  # False不强制即时执行
                gpu_memory_utilization=gpu_memory_utilization,  # GPU内存利用率
                max_model_len=max_model_len,  # 最大模型长度
                quantization=kwargs.get('quantization', None),  # 量化设置
                load_format=kwargs.get('load_format', 'auto'),  # 加载格式
                trust_remote_code=True,  # 信任远程代码
                kv_cache_dtype='auto'  # 添加kv_cache_dtype参数
            )
        except (RuntimeError, Exception) as e:
            # if any(keyword in error_msg for keyword in ['failed to infer device type', 'cuda', 'gpu', 'device']):
            print(f"GPU初始化失败: {e}")
            print("自动回退到CPU模式...")
            # 回退到CPU模式
            try:
                self.client = LLM(
                    model=model_name,
                    tensor_parallel_size=1,  # CPU模式强制使用单线程
                    pipeline_parallel_size=1,
                    seed=kwargs.get('seed', 0),
                    dtype='auto',
                    max_seq_len_to_capture=max_model_len,
                    enable_prefix_caching=False,  # CPU模式下禁用前缀缓存
                    enforce_eager=True,  # CPU模式下强制即时执行
                    max_model_len=max_model_len,
                    quantization=None,  # CPU模式下不使用量化
                    load_format='auto',
                    trust_remote_code=True,
                    device='cpu',  # 明确指定CPU设备，移除kv_cache_dtype参数
                )
                print("CPU模式初始化成功")
            except Exception as cpu_error:
                print(f"CPU模式也失败: {cpu_error}")
                print("尝试使用最小化配置...")
                # 使用最小化配置
                try:
                    self.client = LLM(
                        model=model_name,
                        tensor_parallel_size=1,
                        pipeline_parallel_size=1,
                        seed=kwargs.get('seed', 0),
                        dtype='auto',
                        max_model_len=2048,  # 降低序列长度
                        enable_prefix_caching=False,
                        enforce_eager=True,
                        quantization=None,
                        load_format='auto',
                        trust_remote_code=True,
                        device='cpu'
                    )
                    print("最小化CPU配置初始化成功")
                except Exception as final_error:
                    print(f"所有初始化方式都失败: {final_error}")
                    raise final_error
        
        # 获取分词器
        self.tokenizer = self.client.get_tokenizer()
        
        # 添加KV缓存状态监控
        logger.info(f"VLLM模型初始化完成: {model_name}")
        logger.info(f"模型配置: tensor_parallel_size={tensor_parallel_size}, max_model_len={max_model_len}, gpu_memory_utilization={gpu_memory_utilization}")
        logger.info("注意: 如果出现KV缓存不足警告，系统会自动切换到RECOMPUTE模式继续运行")
        
        # 设置缓存文件路径
        if cache_filename is None:
            cache_filename = f'{model_name.replace("/", "_")}_cache.sqlite'
        if cache_dir is None:
            cache_dir = os.path.join(global_config.save_dir, "llm_cache")
        self.cache_file_name = os.path.join(cache_dir, cache_filename)
    
    def infer(self, messages: List[TextChatMessage], max_tokens=2048):
        """
        单次推理方法，与CacheOpenAI接口保持一致
        
        Args:
            messages: 聊天消息列表
            max_tokens: 最大生成token数
        
        Returns:
            response: 生成的回复文本
            metadata: 包含token统计信息的元数据
        """
        logger.info(f"Calling VLLM offline, # of messages {len(messages)}")
        
        # 将消息列表包装成批次格式
        messages_list = [messages]
        
        # 转换为token ID序列
        prompt_ids = convert_text_chat_messages_to_input_ids(messages_list, self.tokenizer)

        # 使用VLLM进行生成
        vllm_output = self.client.generate(
            prompt_token_ids=prompt_ids,  
            sampling_params=SamplingParams(max_tokens=max_tokens, temperature=0)  # 采样参数
        )
        
        # 提取生成结果
        response = vllm_output[0].outputs[0].text  # 生成的文本
        prompt_tokens = len(vllm_output[0].prompt_token_ids)  # 提示token数
        completion_tokens = len(vllm_output[0].outputs[0].token_ids)  # 完成token数
        
        # 构建元数据
        metadata = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens
        }
        return response, metadata

    def batch_infer(self, messages_list: List[List[TextChatMessage]], max_tokens=2048, json_template=None):
        """
        批量推理方法
        
        Args:
            messages_list: 消息列表的列表，每个元素是一个对话
            max_tokens: 最大生成token数
            json_template: JSON模板名称，用于引导解码
        
        Returns:
            all_responses: 所有生成的回复列表
            metadata: 包含统计信息的元数据
        """
        if len(messages_list) > 1:
            logger.info(f"Calling VLLM offline, # of messages {len(messages_list)}")

        # 设置引导解码选项
        guided = None
        if json_template is not None:
            from vllm.model_executor.guided_decoding.guided_fields import GuidedDecodingRequest
            guided = GuidedDecodingRequest(guided_json=PROMPT_JSON_TEMPLATE[json_template])

        # 将所有消息列表转换为token ID序列
        all_prompt_ids = [convert_text_chat_messages_to_input_ids(messages, self.tokenizer) for messages in messages_list]
        
        # 限制批处理大小以避免KV缓存不足
        max_batch_size = 50  # 限制批处理大小，避免KV缓存空间不足
        if len(all_prompt_ids) > max_batch_size:
            logger.warning(f"批处理大小 {len(all_prompt_ids)} 超过限制 {max_batch_size}，将分批处理以避免KV缓存不足")
            
            all_responses = []
            all_prompt_tokens = []
            all_completion_tokens = []
            
            # 分批处理
            for i in range(0, len(all_prompt_ids), max_batch_size):
                batch_prompt_ids = all_prompt_ids[i:i + max_batch_size]
                logger.info(f"处理批次 {i//max_batch_size + 1}/{(len(all_prompt_ids) + max_batch_size - 1)//max_batch_size}")
                
                # 批量生成
                vllm_output = self.client.generate(
                    prompt_token_ids=batch_prompt_ids,
                    sampling_params=SamplingParams(max_tokens=max_tokens, temperature=0),
                    guided_options_request=guided
                )
                
                # 提取批次结果
                batch_responses = [completion.outputs[0].text for completion in vllm_output]
                batch_prompt_tokens = [len(completion.prompt_token_ids) for completion in vllm_output]
                batch_completion_tokens = [len(completion.outputs[0].token_ids) for completion in vllm_output]
                
                all_responses.extend(batch_responses)
                all_prompt_tokens.extend(batch_prompt_tokens)
                all_completion_tokens.extend(batch_completion_tokens)
        else:
            # 小批量直接处理
            logger.info(f"开始处理 {len(all_prompt_ids)} 个请求...")
            
            # 批量生成
            vllm_output = self.client.generate(
                prompt_token_ids=all_prompt_ids,
                sampling_params=SamplingParams(max_tokens=max_tokens, temperature=0),
                guided_options_request=guided  # 引导解码请求
            )

            # 提取所有生成结果
            all_responses = [completion.outputs[0].text for completion in vllm_output]
            all_prompt_tokens = [len(completion.prompt_token_ids) for completion in vllm_output]
            all_completion_tokens = [len(completion.outputs[0].token_ids) for completion in vllm_output]

        # 构建元数据
        metadata = {
            "prompt_tokens": sum(all_prompt_tokens),
            "completion_tokens": sum(all_completion_tokens),
            "num_request": len(messages_list)
        }
        return all_responses, metadata
