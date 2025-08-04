import re
from copy import deepcopy
from typing import List, Optional

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from ..utils.config_utils import BaseConfig
from ..utils.logging_utils import get_logger
from .base import BaseEmbeddingModel, EmbeddingConfig, make_cache_embed

logger = get_logger(__name__)


class BGEenV15EmbeddingModel(BaseEmbeddingModel):

    def __init__(self, global_config: Optional[BaseConfig] = None, embedding_model_name: Optional[str] = None) -> None:
        super().__init__(global_config=global_config)

        if embedding_model_name is not None:
            self.embedding_model_name = embedding_model_name
            logger.debug(
                f"Overriding {self.__class__.__name__}'s embedding_model_name with: {self.embedding_model_name}")

        self._init_embedding_config()

        # Initializing the embedding model
        logger.debug(
            f"Initializing {self.__class__.__name__}'s embedding model with params: {self.embedding_config.model_init_params}")

        def get_device():  # 获取设备函数
            if torch.cuda.is_available():
                return torch.device("cuda")
            elif torch.backends.mps.is_available():
                return torch.device("mps")
            else:
                return torch.device("cpu")

        print("嵌入器加载")
        self.device = get_device()  # 获取设备
        print(self.device)
        # self.embedding_model = AutoModel.from_pretrained('/home/pengshiyao/RAG_X/RAG_platfrom/RAG_platfrom/rag/Model/NV-Embed-v2',trust_remote_code=True,device_map="auto")
        self.model = AutoModel.from_pretrained(  # 加载模型
            self.embedding_model_name, device_map=self.device
        )
        self.tokenizer = AutoTokenizer.from_pretrained(  # 加载分词器
            self.embedding_model_name, device_map=self.device
        )

        # self.model = self.model.to(self.device)  # 将模型移动到设备上
        print('embedding rebuild success')
        print(f"当前编码器处理上限为{self.tokenizer.model_max_length}")
        print(f"当前编码器处理向量纬度为{self.model.config.hidden_size}")

    def _init_embedding_config(self) -> None:
        """
        Extract embedding model-specific parameters to init the EmbeddingConfig.

        Returns:
            None
        """

        config_dict = {
            "embedding_model_name": self.embedding_model_name,
            "norm": self.global_config.embedding_return_as_normalized,
            # "max_seq_length": self.global_config.embedding_max_seq_len,
            "model_init_params": {
                # "model_name_or_path": self.embedding_model_name2mode_name_or_path[self.embedding_model_name],
                "pretrained_model_name_or_path": self.embedding_model_name,
                "trust_remote_code": False,
                # "torch_dtype": "auto",
                'device_map': "auto",  # added this line to use multiple GPUs
                "local_files_only": True,  # 添加此参数强制使用本地文件
                "use_auth_token": False,  # 禁用认证
                "revision": "main",  # 使用主分支
                "offline_mode": True,
            },
            "encode_params": {
                "max_length": self.global_config.embedding_max_seq_len,  # 32768 from official example,
                "instruction": "",
                "batch_size": self.global_config.embedding_batch_size,
                "num_workers": 32
            },
        }

        self.embedding_config = EmbeddingConfig.from_dict(config_dict=config_dict)
        logger.debug(f"Init {self.__class__.__name__}'s embedding_config: {self.embedding_config}")

    # def _add_eos(self, texts: List[str]) -> List[str]:
    #     # Adds EOS token to each text
    #     return [text + self.embedding_model.tokenizer.eos_token for text in texts]

    def batch_vectorize_texts(self, texts: List[str], max_length: int = None) -> torch.Tensor:
        """
        真正的批处理向量化方法，一次性处理多个文本
        
        Args:
            texts: 文本列表
            max_length: 最大长度，如果为None则使用模型默认值
            
        Returns:
            torch.Tensor: 批处理的嵌入向量 [batch_size, hidden_size]
        """
        if max_length is None:
            max_length = self.tokenizer.model_max_length
            if max_length > 10000000000000000:  # 处理无限大的情况
                max_length = 512
        
        # 对所有文本进行批处理编码
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length
        )
        
        # 将输入移到设备上
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # 批处理推理
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        # 获取平均池化的嵌入向量
        embeddings = outputs.last_hidden_state.mean(dim=1)  # [batch_size, hidden_size]
        
        return embeddings

    def batch_encode(self, texts: List[str], **kwargs) -> np.ndarray:
        """
        优化的批处理编码方法，真正实现批处理而不是逐个处理
        
        Args:
            texts: 文本列表
            **kwargs: 其他参数，包括batch_size等
            
        Returns:
            np.ndarray: 嵌入向量数组 [num_texts, hidden_size]
        """
        if isinstance(texts, str): 
            texts = [texts]

        params = deepcopy(self.embedding_config.encode_params)
        if kwargs: 
            params.update(kwargs)

        batch_size = params.pop("batch_size", 16)
        max_length = params.get("max_length", None)

        logger.debug(f"Calling optimized {self.__class__.__name__} with batch_size={batch_size}, total_texts={len(texts)}")
        
        # 真正的批处理实现
        if len(texts) <= batch_size:
            # 如果文本数量不超过batch_size，一次性处理所有文本
            results = self.batch_vectorize_texts(texts, max_length)
        else:
            # 如果文本数量超过batch_size，分批处理
            pbar = tqdm(total=len(texts), desc="Optimized Batch Encoding")
            batch_results = []
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i + batch_size]
                batch_embeddings = self.batch_vectorize_texts(batch_texts, max_length)
                batch_results.append(batch_embeddings)
                pbar.update(len(batch_texts))
            pbar.close()
            results = torch.cat(batch_results, dim=0)

        # 转换为numpy数组
        if isinstance(results, torch.Tensor):
            results = results.cpu().numpy()
        
        # 归一化处理
        if self.embedding_config.norm:
            results = (results.T / np.linalg.norm(results, axis=1)).T

        return results

    def encode(self, texts: List[str], **kwargs) -> None:
        if isinstance(texts, str): texts = [texts]

        params = deepcopy(self.embedding_config.encode_params)
        if kwargs: params.update(kwargs)

        if "instruction" in kwargs:
            if kwargs["instruction"] != '':
                params["instruction"] = f"Instruct: {kwargs['instruction']}\nQuery: "
            # del params["instruction"]

        batch_size = params.pop("batch_size", 16)

        logger.debug(f"Calling {self.__class__.__name__} with:\n{params}")
        results = []
        for text in tqdm(texts):
            results.append(self.vectorize_chunk(text,"sentence"))
        results = torch.stack(results)  # TODO 使用stack而不是cat，因为现在每个结果都是tensor

        if isinstance(results, torch.Tensor):
            results = results.cpu()
            results = results.numpy()
        if self.embedding_config.norm:
            results = (results.T / np.linalg.norm(results, axis=1)).T

        return results

    # 基于token的分解
    def token_batch_text(self, tokens, max_length, batch, batches):
        """
        将文本按照最大长度进行分块
        :param tokens: 文本分词后的token列表
        :param max_length: 最大长度
        batches 批次列表
        batch 当前批次
        :return: 分块后的文本列表
        """
        token_count = 0  # 初始化token计数

        for token in tokens:  # 遍历tokens
            token_length = len(
                self.tokenizer.encode(token, add_special_tokens=False)
            )  # 计算token长度
            if token_count + token_length <= max_length:  # 判断是否超出最大长度
                batch.append(token)  # 将token添加到当前批次
                token_count += token_length  # 更新token计数
            else:
                # TODO 这里是否用空格还是空字符，这里不是英文单词，应该不需要
                batches.append("".join(batch))  # 将当前批次转换为字符串并添加到批次列表
                batch = [token]  # 创建新的批次并添加当前token
                token_count = token_length  # 更新token计数为当前token长度

        # Don't forget to add the last batch
        if batch:  # 如果最后一个批次非空
            batches.append("".join(batch))  # 将最后一个批次转换为字符串并添加到批次列表

    def split_text_into_sentences(self,text: str) -> List[str]:
        """
        将中文文本按照句子粒度进行拆分
        :param text: 输入的中文文本
        :return: 拆分后的句子列表
        """
        # 中文句子结束标点符号
        chinese_pattern = r'([。！？；.]|!{1,}|\?{1,}|;{1,}|\[desc\]\n)'

        # 使用正则表达式进行分割
        sentences = re.split(chinese_pattern, text)

        # 重新组合句子和标点
        result = []
        current_sentence = ""
        for i in range(0, len(sentences) - 1, 2):
            if sentences[i].strip():  # 如果不是空字符串
                current_sentence = sentences[i] + (sentences[i + 1] if i + 1 < len(sentences) else "")
                current_sentence = current_sentence.strip()
                if current_sentence:  # 如果不是空句子
                    result.append(current_sentence)

        # 处理最后一个片段
        if len(sentences) % 2 == 1 and sentences[-1].strip():
            result.append(sentences[-1].strip())

        return result
    # 尽可能的依据句子粒度去处理区块
    def sentence_batch_text(self, text, max_length, batch, batches):
        current_length = 0
        # 将文本依照句子进行分块
        contents = self.split_text_into_sentences(text)
        for sentence in contents:
            sentence_tokens = self.tokenizer.tokenize(sentence)
            sentence_length = len(sentence_tokens)
            # 如果当前batch加上新句子不超过最大长度，则添加到当前batch
            if current_length + sentence_length <= max_length:
                batch.append(sentence)
                current_length += sentence_length
            else:
                # 如果当前batch不为空,我们处理之前的句子
                if batch:
                    if current_length > max_length:  # 这种情况理论上永远不可能达到，因为current_length之前如果超过限制已经被处理过了
                        # 本身就已经超过了处理的上限,依据token做拆分并加入batches
                        if len(batch) > 1:
                            logger.warning(f"编码way==sentence时，出现数据批次异常 in {text}")
                        for content in batch:
                            self.token_batch_text(self.tokenizer.tokenize(content), max_length, [], batches)
                    else:
                        batches.append("".join(batch))
                        batch = [sentence]
                        current_length = sentence_length
                else:
                    # 当前句子超过限制
                    self.token_batch_text(sentence_tokens, max_length, [], batches)

    def vectorize_chunk(self, chunk,way="maxToken") ->  torch.Tensor:
        try:
            text = chunk  # 获取文本

            tokens = self.tokenizer.tokenize(text)  # 分词

            max_length = (
                self.tokenizer.model_max_length
            )  # 获取模型的最大序列长度
            if max_length>10000000000000000:#有些模型没有预定义的最大输入长度，会返回一个极大的数值来表示“无限”或“无限制”。但实际还是取决于其基座模型，比如这里是基于bert的，最后还是512
                max_length=512
            # print(max_length)
            #TODO 后续增加对于表格的单独处理

            #当文本可以直接编码时
            if max_length>=len(tokens):
                # 直接对整个文本进行编码
                inputs = self.tokenizer(
                    text,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                with torch.no_grad():
                    outputs = self.model(**inputs)

                # 获取embedding
                embedding = outputs.last_hidden_state.mean(dim=1)  # [1, hidden_size]
                return embedding.squeeze(0)  # .tolist()转换为一维列表返回 这样避免返回的是嵌套列表
            else:
                batches = []  # 初始化批次列表
                batch = []  # 初始化当前批次

                if way=="maxToken":
                    self.token_batch_text( tokens, max_length, batch, batches)
                elif way=="sentence":
                    self.sentence_batch_text( text, max_length, batch, batches)
                else:
                    encoded_input = self.tokenizer([text], padding=True, truncation=True, return_tensors='pt')
                    model_output = self.model(**encoded_input)
                    sentence_embeddings = model_output[0][:, 0]
                    sentence_embeddings = torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1)
                    print("Sentence embeddings:", sentence_embeddings)
                    return sentence_embeddings

                embeddings = []  # 初始化嵌入向量列表
                # target_dim = self.model.config.hidden_size  # 获取模型的隐藏层维度
                # print(target_dim)#最后一层输出的张量维度是 1024

                for batch in batches:  # 遍历批次
                    inputs = self.tokenizer(
                        batch, return_tensors="pt", padding=True, truncation=True,
                        max_length=max_length
                    )  # 根据批次生成输入张量
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}  # 将输入张量移到设备上
                    with torch.no_grad():
                         outputs = self.model(**inputs)  # 模型推理
                    # Taking the mean of the hidden states to obtain an embedding for the batch
                    embedding = outputs.last_hidden_state.mean(dim=1)  # 获取embedding [1, hidden_size]
                    embeddings.append(embedding) # 将embedding添加到嵌入向量列表

                #embeddings是一个列表，每个元素是一个batch的张量，将多段内容的长文本，最后处理为一个张量，但需要保证每个向量的维度是一样的
                # Concatenate the embeddings to make averaging easier
                all_embeddings = torch.cat(embeddings)  # 将所有的embedding连接在一起

                averaged_embedding = all_embeddings.mean(dim=0)  # 计算平均embedding

                averaged_embedding_list = averaged_embedding  # .tolist()将平均embedding转换为列表

                return averaged_embedding_list  # 返回平均embedding列表
                # return self.model.encode(text)

        except Exception as e:  # 捕获异常
            print("error in chunk :",chunk,"\nwith reason :",e)
            raise  # 抛出异常

