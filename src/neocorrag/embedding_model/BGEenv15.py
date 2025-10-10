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

        def get_device():  # Get device function
            if torch.cuda.is_available():
                return torch.device("cuda")
            elif torch.backends.mps.is_available():
                return torch.device("mps")
            else:
                return torch.device("cpu")

        print("嵌入器加载")
        self.device = get_device()  # Get device
        print(self.device)
        # self.embedding_model = AutoModel.from_pretrained('/home/pengshiyao/RAG_X/RAG_platfrom/RAG_platfrom/rag/Model/NV-Embed-v2',trust_remote_code=True,device_map="auto")
        self.model = AutoModel.from_pretrained(  # Load model
            self.embedding_model_name, device_map=self.device
        )
        self.tokenizer = AutoTokenizer.from_pretrained(  # Load tokenizer
            self.embedding_model_name, device_map=self.device
        )

        # self.model = self.model.to(self.device)  # Move model to device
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
                            "local_files_only": True,  # Add this parameter to force using local files
            "use_auth_token": False,  # Disable authentication
            "revision": "main",  # Use main branch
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
            if max_length > 10000000000000000:  # Handle infinite case
                max_length = 512
        
                    # Batch encode all texts
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length
        )
        
                    # Move input to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
                    # Batch inference
        with torch.no_grad():
            outputs = self.model(**inputs)
        
                    # Get average pooled embedding vectors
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
        
        # Real batch processing implementation
        if len(texts) <= batch_size:
            # If text count doesn't exceed batch_size, process all texts at once
            results = self.batch_vectorize_texts(texts, max_length)
        else:
            # If text count exceeds batch_size, process in batches
            pbar = tqdm(total=len(texts), desc="Optimized Batch Encoding")
            batch_results = []
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i + batch_size]
                batch_embeddings = self.batch_vectorize_texts(batch_texts, max_length)
                batch_results.append(batch_embeddings)
                pbar.update(len(batch_texts))
            pbar.close()
            results = torch.cat(batch_results, dim=0)

                    # Convert to numpy array
        if isinstance(results, torch.Tensor):
            results = results.cpu().numpy()
        
        # Normalization processing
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
        results = torch.stack(results)  # TODO Use stack instead of cat, because now each result is a tensor

        if isinstance(results, torch.Tensor):
            results = results.cpu()
            results = results.numpy()
        if self.embedding_config.norm:
            results = (results.T / np.linalg.norm(results, axis=1)).T

        return results

            # Token-based decomposition
    def token_batch_text(self, tokens, max_length, batch, batches):
        """
        将文本按照最大长度进行分块
        :param tokens: 文本分词后的token列表
        :param max_length: 最大长度
        batches 批次列表
        batch 当前批次
        :return: 分块后的文本列表
        """
        token_count = 0  # Initialize token count

        for token in tokens:  # Iterate through tokens
            token_length = len(
                self.tokenizer.encode(token, add_special_tokens=False)
            )  # Calculate token length
            if token_count + token_length <= max_length:  # Check if exceeds maximum length
                batch.append(token)  # Add token to current batch
                token_count += token_length  # Update token count
            else:
                # TODO Whether to use space or empty character here, this is not English words, should not need
                batches.append("".join(batch))  # Convert current batch to string and add to batch list
                batch = [token]  # Create new batch and add current token
                token_count = token_length  # Update token count to current token length

        # Don't forget to add the last batch
        if batch:  # If last batch is not empty
            batches.append("".join(batch))  # Convert last batch to string and add to batch list

    def split_text_into_sentences(self,text: str) -> List[str]:
        """
        将中文文本按照句子粒度进行拆分
        :param text: 输入的中文文本
        :return: 拆分后的句子列表
        """
        # Chinese sentence ending punctuation marks
        chinese_pattern = r'([。！？；.]|!{1,}|\?{1,}|;{1,}|\[desc\]\n)'

        # Use regex for splitting
        sentences = re.split(chinese_pattern, text)

        # Recombine sentences and punctuation
        result = []
        current_sentence = ""
        for i in range(0, len(sentences) - 1, 2):
            if sentences[i].strip():  # If not empty string
                current_sentence = sentences[i] + (sentences[i + 1] if i + 1 < len(sentences) else "")
                current_sentence = current_sentence.strip()
                if current_sentence:  # If not empty sentence
                    result.append(current_sentence)

        # Process the last fragment
        if len(sentences) % 2 == 1 and sentences[-1].strip():
            result.append(sentences[-1].strip())

        return result
            # Process blocks based on sentence granularity as much as possible
    def sentence_batch_text(self, text, max_length, batch, batches):
        current_length = 0
        # Split text into chunks according to sentences
        contents = self.split_text_into_sentences(text)
        for sentence in contents:
            sentence_tokens = self.tokenizer.tokenize(sentence)
            sentence_length = len(sentence_tokens)
            # If current batch plus new sentence doesn't exceed maximum length, add to current batch
            if current_length + sentence_length <= max_length:
                batch.append(sentence)
                current_length += sentence_length
            else:
                # If current batch is not empty, we process previous sentences
                if batch:
                    if current_length > max_length:  # This situation theoretically should never be reached, because current_length would have been processed before if it exceeded the limit
                        # Already exceeds processing limit, split by token and add to batches
                        if len(batch) > 1:
                            logger.warning(f"编码way==sentence时，出现数据批次异常 in {text}")
                        for content in batch:
                            self.token_batch_text(self.tokenizer.tokenize(content), max_length, [], batches)
                    else:
                        batches.append("".join(batch))
                        batch = [sentence]
                        current_length = sentence_length
                else:
                    # Current sentence exceeds limit
                    self.token_batch_text(sentence_tokens, max_length, [], batches)

    def vectorize_chunk(self, chunk,way="maxToken") ->  torch.Tensor:
        try:
            text = chunk  # Get text

            tokens = self.tokenizer.tokenize(text)  # Tokenize

            max_length = (
                self.tokenizer.model_max_length
            )  # Get model's maximum sequence length
            if max_length>10000000000000000:#有些模型没有预定义的最大输入长度，会返回一个极大的数值来表示“无限”或“无限制”。但实际还是取决于其基座模型，比如这里是基于bert的，最后还是512
                max_length=512
            # print(max_length)
            #TODO Add separate processing for tables later

            #When text can be directly encoded
            if max_length>=len(tokens):
                # Directly encode the entire text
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

                # Get embedding
                embedding = outputs.last_hidden_state.mean(dim=1)  # [1, hidden_size]
                return embedding.squeeze(0)  # .tolist() converts to 1D list return, avoiding nested list return
            else:
                batches = []  # Initialize batch list
                batch = []  # Initialize current batch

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

                embeddings = []  # Initialize embedding vector list
                # target_dim = self.model.config.hidden_size  # Get model's hidden layer dimension
# print(target_dim)#Last layer output tensor dimension is 1024

                for batch in batches:  # Iterate through batches
                    inputs = self.tokenizer(
                        batch, return_tensors="pt", padding=True, truncation=True,
                        max_length=max_length
                    )  # Generate input tensor based on batch
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}  # Move input tensor to device
                    with torch.no_grad():
                         outputs = self.model(**inputs)  # Model inference
                    # Taking the mean of the hidden states to obtain an embedding for the batch
                                        embedding = outputs.last_hidden_state.mean(dim=1)  # Get embedding [1, hidden_size]
                    embeddings.append(embedding) # Add embedding to embedding vector list

                #embeddings is a list, each element is a batch tensor, process long text with multiple segments into a single tensor, but need to ensure each vector has the same dimension
                # Concatenate the embeddings to make averaging easier
                                all_embeddings = torch.cat(embeddings)  # Connect all embeddings together

                averaged_embedding = all_embeddings.mean(dim=0)  # Calculate average embedding

                averaged_embedding_list = averaged_embedding  # Convert average embedding to list

                return averaged_embedding_list  # Return average embedding list
                # return self.model.encode(text)

        except Exception as e:  # Catch exception
            print("error in chunk :",chunk,"\nwith reason :",e)
            raise  # Raise exception

