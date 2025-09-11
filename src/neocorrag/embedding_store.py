import numpy as np
from tqdm import tqdm
import os
from typing import Union, Optional, List, Dict, Set, Any, Tuple, Literal
import logging
from copy import deepcopy
import pandas as pd

from .utils.misc_utils import compute_mdhash_id, NerRawOutput, TripleRawOutput

logger = logging.getLogger(__name__)

class EmbeddingStore:
    def __init__(self, embedding_model, db_filename, batch_size, namespace):
        """
        初始化EmbeddingStore类，设置必要的配置并创建工作目录。

        功能：
            - 将提供的参数赋值给实例变量。
            - 检查db_filename指定的目录是否存在，若不存在则创建并记录操作。
            - 构建用于存储数据的parquet文件名。
            - 调用_load_data()方法初始化数据加载过程。

        参数：
            embedding_model: 用于生成嵌入的模型。
            db_filename: 数据存储或检索的目录路径。
            batch_size: 处理时使用的批量大小。
            namespace: 用于数据隔离的唯一标识符。
        """
        self.embedding_model = embedding_model
        self.batch_size = batch_size
        self.namespace = namespace

        if not os.path.exists(db_filename):
            logger.info(f"Creating working directory: {db_filename}")
            os.makedirs(db_filename, exist_ok=True)

        self.filename = os.path.join(
            db_filename, f"vdb_{self.namespace}.parquet"
        )
        self._load_data()

    def get_missing_string_hash_ids(self, texts: List[str]):
        """
        获取输入文本列表中缺失的哈希ID。

        功能：
            - 为每个输入文本计算哈希ID，并构建节点字典。
            - 过滤出尚未存在于存储中的哈希ID，返回缺失的哈希ID及其内容。

        参数：
            texts: List[str]，输入文本列表。
        返回：
            Dict，缺失的哈希ID及其内容。
        """
        nodes_dict = {}

        for text in texts:
            nodes_dict[compute_mdhash_id(text, prefix=self.namespace + "-")] = {'content': text}

        # Get all hash_ids from the input dictionary.
        all_hash_ids = list(nodes_dict.keys())
        if not all_hash_ids:
            return  {}

        existing = self.hash_id_to_row.keys()

        # Filter out the missing hash_ids.
        missing_ids = [hash_id for hash_id in all_hash_ids if hash_id not in existing]
        texts_to_encode = [nodes_dict[hash_id]["content"] for hash_id in missing_ids]

        return {h: {"hash_id": h, "content": t} for h, t in zip(missing_ids, texts_to_encode)}

    def insert_strings(self, texts: List[str]):
        """
        将输入文本插入到存储中。

        功能：
            - 为每个输入文本计算哈希ID，并构建节点字典。
            - 过滤出尚未存在于存储中的哈希ID。
            - 对缺失的文本进行编码，并调用_upsert方法更新存储。

        参数：
            texts: List[str]，待插入的文本列表。
        """
        nodes_dict = {}

        for text in texts:
            nodes_dict[compute_mdhash_id(text, prefix=self.namespace + "-")] = {'content': text}

        # Get all hash_ids from the input dictionary.
        all_hash_ids = list(nodes_dict.keys())
        if not all_hash_ids:
            return  # Nothing to insert.

        existing = self.hash_id_to_row.keys()

        # Filter out the missing hash_ids.
        missing_ids = [hash_id for hash_id in all_hash_ids if hash_id not in existing]

        logger.info(
            f"Inserting {len(missing_ids)} new records, {len(all_hash_ids) - len(missing_ids)} records already exist.")

        if not missing_ids:
            return  {}# All records already exist.

        # Prepare the texts to encode from the "content" field.
        texts_to_encode = [nodes_dict[hash_id]["content"] for hash_id in missing_ids]

        missing_embeddings = self.embedding_model.batch_encode(texts_to_encode)

        self._upsert(missing_ids, texts_to_encode, missing_embeddings)

    def _load_data(self):
        """
        从parquet文件加载数据，初始化内部数据结构。

        功能：
            - 如果文件存在，读取parquet文件并初始化hash_ids、texts、embeddings等属性。
            - 构建hash_id到索引、行、文本的映射。
            - 如果文件不存在，则初始化空列表和字典。
        """
        if os.path.exists(self.filename):
            df = pd.read_parquet(self.filename)
            self.hash_ids, self.texts, self.embeddings = df["hash_id"].values.tolist(), df["content"].values.tolist(), df["embedding"].values.tolist()
            self.hash_id_to_idx = {h: idx for idx, h in enumerate(self.hash_ids)}
            self.hash_id_to_row = {
                h: {"hash_id": h, "content": t}
                for h, t in zip(self.hash_ids, self.texts)
            }
            self.hash_id_to_text = {h: self.texts[idx] for idx, h in enumerate(self.hash_ids)}
            self.text_to_hash_id = {self.texts[idx]: h  for idx, h in enumerate(self.hash_ids)}
            assert len(self.hash_ids) == len(self.texts) == len(self.embeddings)
            logger.info(f"Loaded {len(self.hash_ids)} records from {self.filename}")
        else:
            self.hash_ids, self.texts, self.embeddings = [], [], []
            self.hash_id_to_idx, self.hash_id_to_row = {}, {}

    def _save_data(self):
        """
        将当前数据保存到parquet文件。

        功能：
            - 构建DataFrame并保存为parquet文件。
            - 更新hash_id到行、索引、文本的映射。
            - 记录保存的记录数量。
        """
        data_to_save = pd.DataFrame({
            "hash_id": self.hash_ids,
            "content": self.texts,
            "embedding": self.embeddings
        })
        data_to_save.to_parquet(self.filename, index=False)
        self.hash_id_to_row = {h: {"hash_id": h, "content": t} for h, t, e in zip(self.hash_ids, self.texts, self.embeddings)}
        self.hash_id_to_idx = {h: idx for idx, h in enumerate(self.hash_ids)}
        self.hash_id_to_text = {h: self.texts[idx] for idx, h in enumerate(self.hash_ids)}
        self.text_to_hash_id = {self.texts[idx]: h for idx, h in enumerate(self.hash_ids)}
        logger.info(f"Saved {len(self.hash_ids)} records to {self.filename}")

    def _upsert(self, hash_ids, texts, embeddings):
        """
        更新或插入新的记录到存储中。

        功能：
            - 将新的哈希ID、文本和嵌入添加到内部列表中。
            - 调用_save_data方法保存更新后的数据。

        参数：
            hash_ids: 新的哈希ID列表。
            texts: 对应的文本列表。
            embeddings: 对应的嵌入列表。
        """
        self.embeddings.extend(embeddings)
        self.hash_ids.extend(hash_ids)
        self.texts.extend(texts)

        logger.info(f"Saving new records.")
        self._save_data()

    def get_row(self, hash_id):
        """
        根据哈希ID获取对应的行数据。

        参数：
            hash_id: 哈希ID。
        返回：
            Dict，包含哈希ID和内容；如果找不到则返回None。
        """
        return self.hash_id_to_row.get(hash_id)
    
    def get_rows(self, hash_ids, dtype=np.float32):
        """
        根据哈希ID列表获取对应的行数据。

        参数：
            hash_ids: 哈希ID列表。
            dtype: 数据类型，默认为np.float32。
        返回：
            Dict，哈希ID到行数据的映射。只包含找到的记录。
        """
        if not hash_ids:
            return {}

        results = {id: self.hash_id_to_row[id] for id in hash_ids if id in self.hash_id_to_row}

        return results

    def get_all_ids(self):
        """
        获取所有哈希ID的副本。

        返回：
            List，所有哈希ID的列表。
        """
        return deepcopy(self.hash_ids)

    def get_text_for_all_rows(self):
        """
        获取所有行文本的副本。

        返回：
            Dict，哈希ID到行数据的映射。
        """
        return deepcopy(self.hash_id_to_row)

    def get_embedding(self, hash_id, dtype=np.float32) -> np.ndarray:
        """
        根据哈希ID获取对应的嵌入。

        参数：
            hash_id: 哈希ID。
            dtype: 数据类型，默认为np.float32。
        返回：
            np.ndarray，对应的嵌入；如果找不到则返回None。
        """
        if hash_id not in self.hash_id_to_idx:
            return None
        return self.embeddings[self.hash_id_to_idx[hash_id]].astype(dtype)
    
    def get_embeddings(self, hash_ids, dtype=np.float32) -> list[np.ndarray]:
        """
        根据哈希ID列表获取对应的嵌入列表。

        参数：
            hash_ids: 哈希ID列表。
            dtype: 数据类型，默认为np.float32。
        返回：
            list[np.ndarray]，对应的嵌入列表。只包含找到的记录的嵌入。
        """
        if not hash_ids:
            return []

        # Filter out existing hash_ids
        valid_hash_ids = [h for h in hash_ids if h in self.hash_id_to_idx]
        if not valid_hash_ids:
            return []

        indices = np.array([self.hash_id_to_idx[h] for h in valid_hash_ids], dtype=np.intp)
        # embeddings = np.array(self.embeddings, dtype=dtype)[indices]
        #
        # return embeddings
        try:
            embeddings = np.array(self.embeddings, dtype=dtype)[indices]
            return embeddings
        except Exception as e:
            # Count tensor dimensions in self.embeddings
            logger.error(f"获取嵌入时发生错误: {e}")
            shape_stats = {}
            for i, embedding in enumerate(self.embeddings):
                if hasattr(embedding, 'shape'):
                    shape = str(embedding.shape)
                elif isinstance(embedding, (list, tuple)):
                    shape = f"list_len_{len(embedding)}"
                else:
                    shape = f"type_{type(embedding).__name__}"
                shape_stats[shape] = shape_stats.get(shape, 0) + 1

            logger.error(f"self.embeddings中张量尺寸统计: {shape_stats}")
            raise e