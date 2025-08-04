
"""
前缀树（Trie）数据结构实现模块

本模块提供了多种前缀树实现，用于在GCR框架中进行高效的token序列匹配和约束解码。
主要包含：
1. Trie: 基础字典树实现
2. MarisaTrie: 基于marisa_trie库的高效前缀树实现
3. DummyTrie: 用于测试和调试的虚拟前缀树实现
"""

from typing import Dict, List
import sys

import marisa_trie

class Trie(object):
    """
    基础字典树（Trie）实现
    
    使用嵌套字典结构实现的前缀树，支持高效的序列前缀匹配。
    主要用于存储和查询token序列，为约束解码提供支持。
    """
    def __init__(self, sequences: List[List[int]] = []):
        """
        初始化字典树
        
        Args:
            sequences: 要存储的token序列列表，每个序列是一个整数列表
        """
        self.trie_dict = {}  # 字典树的核心数据结构
        self.len = 0         # 存储的序列数量
        if sequences:
            # 批量添加序列到字典树
            for sequence in sequences:
                Trie._add_to_trie(sequence, self.trie_dict)
                self.len += 1

        self.append_trie = None    # 附加的前缀树，用于扩展匹配
        self.bos_token_id = None   # 序列开始标记的token ID

    def append(self, trie, bos_token_id):
        """
        附加另一个前缀树
        
        Args:
            trie: 要附加的前缀树
            bos_token_id: 序列开始标记的token ID
        """
        self.append_trie = trie
        self.bos_token_id = bos_token_id

    def add(self, sequence: List[int]):
        """
        向字典树中添加一个序列
        
        Args:
            sequence: 要添加的token序列
        """
        Trie._add_to_trie(sequence, self.trie_dict)
        self.len += 1

    def get(self, prefix_sequence: List[int]):
        """
        根据前缀序列获取所有可能的下一token
        
        Args:
            prefix_sequence: 前缀token序列
            
        Returns:
            所有可能的下一token列表
        """
        return Trie._get_from_trie(
            prefix_sequence, self.trie_dict, self.append_trie, self.bos_token_id
        )

    @staticmethod
    def load_from_dict(trie_dict):
        """
        从字典加载前缀树
        
        Args:
            trie_dict: 字典树结构
            
        Returns:
            构建好的Trie对象
        """
        trie = Trie()
        trie.trie_dict = trie_dict
        trie.len = sum(1 for _ in trie)
        return trie

    @staticmethod
    def _add_to_trie(sequence: List[int], trie_dict: Dict):
        """
        递归地向字典树中添加序列
        
        Args:
            sequence: 要添加的token序列
            trie_dict: 当前层级的字典
        """
        if sequence:
            if sequence[0] not in trie_dict:
                trie_dict[sequence[0]] = {}
            Trie._add_to_trie(sequence[1:], trie_dict[sequence[0]])

    @staticmethod
    def _get_from_trie(
        prefix_sequence: List[int],
        trie_dict: Dict,
        append_trie=None,
        bos_token_id: int = None,
    ):
        """
        递归地从字典树中获取匹配的前缀
        
        Args:
            prefix_sequence: 前缀token序列
            trie_dict: 当前层级的字典
            append_trie: 附加的前缀树
            bos_token_id: 序列开始标记的token ID
            
        Returns:
            所有可能的下一token列表
        """
        if len(prefix_sequence) == 0:
            # 前缀为空，返回当前层级的所有key
            output = list(trie_dict.keys())
            if append_trie and bos_token_id in output:
                # 如果存在附加前缀树，移除BOS token并添加附加前缀树的内容
                output.remove(bos_token_id)
                output += list(append_trie.trie_dict.keys())
            return output
        elif prefix_sequence[0] in trie_dict:
            # 继续递归匹配下一层
            return Trie._get_from_trie(
                prefix_sequence[1:],
                trie_dict[prefix_sequence[0]],
                append_trie,
                bos_token_id,
            )
        else:
            # 当前token不在字典中，尝试使用附加前缀树
            if append_trie:
                return append_trie.get(prefix_sequence)
            else:
                return []

    def __iter__(self):
        """
        迭代器：遍历字典树中的所有序列
        
        Returns:
            生成器，产生所有存储的序列
        """
        def _traverse(prefix_sequence, trie_dict):
            if trie_dict:
                # 递归遍历所有分支
                for next_token in trie_dict:
                    yield from _traverse(
                        prefix_sequence + [next_token], trie_dict[next_token]
                    )
            else:
                # 到达叶子节点，返回完整序列
                yield prefix_sequence

        return _traverse([], self.trie_dict)

    def __len__(self):
        """返回存储的序列数量"""
        return self.len

    def __getitem__(self, value):
        """支持索引访问，等同于get方法"""
        return self.get(value)


class MarisaTrie(object):
    """
    基于marisa_trie库的高效前缀树实现
    
    MarisaTrie是一个压缩的前缀树实现，具有更高的内存效率和查询速度。
    通过将整数token ID转换为字符来实现与marisa_trie库的兼容。
    """
    def __init__(
        self,
        sequences: List[List[int]] = [],
        cache_fist_branch=True,
        max_token_id=256001,
    ):
        """
        初始化MarisaTrie
        
        Args:
            sequences: 要存储的token序列列表
            cache_fist_branch: 是否缓存第一层分支（提高查询效率）
            max_token_id: 最大token ID，用于字符映射
        """
        # 构建整数到字符的映射表
        # 使用Unicode字符来表示token ID，避免字符冲突
        self.int2char = [chr(i) for i in range(min(max_token_id, 55000))] + (
            [chr(i) for i in range(65000, max_token_id + 10000)]
            if max_token_id >= 55000
            else []
        )
        # 构建字符到整数的反向映射
        self.char2int = {self.int2char[i]: i for i in range(max_token_id)}

        self.cache_fist_branch = cache_fist_branch
        if self.cache_fist_branch:
            # 缓存第一层分支，提高空前缀查询效率
            self.zero_iter = list({sequence[0] for sequence in sequences})

        # 将token序列转换为字符串序列，构建marisa_trie
        self.trie = marisa_trie.Trie(
            "".join([self.int2char[i] for i in sequence]) for sequence in sequences
        )

    def get(self, prefix_sequence: List[int]):
        """
        根据前缀序列获取所有可能的下一token
        
        Args:
            prefix_sequence: 前缀token序列
            
        Returns:
            所有可能的下一token列表
        """
        if self.cache_fist_branch and len(prefix_sequence) == 0:
            # 使用缓存的第一层分支
            return self.zero_iter
        else:
            # 将前缀序列转换为字符串
            key = "".join([self.int2char[i] for i in prefix_sequence])
            # 查询所有以key为前缀的字符串
            matching_keys = self.trie.keys(key)
            # 提取下一token（字符串中key之后的一个字符）
            next_tokens = set()
            for e in matching_keys:
                if len(e) > len(key):
                    next_tokens.add(self.char2int[e[len(key)]])
            return list(next_tokens)

    def __iter__(self):
        """
        迭代器：遍历所有存储的序列
        
        Returns:
            生成器，产生所有存储的token序列
        """
        for sequence in self.trie.iterkeys():
            # 将字符串序列转换回整数序列
            yield [self.char2int[e] for e in sequence]

    def __len__(self):
        """返回存储的序列数量"""
        return len(self.trie)

    def __getitem__(self, value):
        """支持索引访问，等同于get方法"""
        return self.get(value)


class DummyTrieMention(object):
    """
    虚拟前缀树实现 - 用于提及（Mention）处理
    
    这是一个简化的前缀树实现，主要用于测试和调试。
    总是返回预定义的token列表，不进行实际的序列匹配。
    """
    def __init__(self, return_values):
        """
        初始化虚拟前缀树
        
        Args:
            return_values: 总是返回的token列表
        """
        self._return_values = return_values

    def get(self, indices=None):
        """
        获取允许的token（总是返回预定义的值）
        
        Args:
            indices: 忽略的参数，保持接口一致性
            
        Returns:
            预定义的token列表
        """
        return self._return_values


class DummyTrieEntity(object):
    """
    虚拟前缀树实现 - 用于实体（Entity）处理
    
    这是一个专门用于实体生成的前缀树实现，支持特殊的token控制逻辑。
    用于在实体生成过程中控制特殊token的使用。
    """
    def __init__(self, return_values, codes):
        """
        初始化虚拟实体前缀树
        
        Args:
            return_values: 可用的实体token列表
            codes: 特殊token的编码字典
        """
        # 从可用token中移除特殊token
        self._return_values = list(
            set(return_values).difference(
                set(
                    codes[e]
                    for e in (
                        "start_mention_token",    # 提及开始标记
                        "end_mention_token",      # 提及结束标记
                        "start_entity_token",     # 实体开始标记
                    )
                )
            )
        )
        self._codes = codes

    def get(self, indices, depth=0):
        """
        根据深度和索引获取允许的token
        
        Args:
            indices: 当前已生成的token序列
            depth: 当前生成深度
            
        Returns:
            允许的token列表
        """
        if len(indices) == 0 and depth == 0:
            # 深度0且无索引：返回提及结束标记
            return self._codes["end_mention_token"]
        elif len(indices) == 0 and depth == 1:
            # 深度1且无索引：返回实体开始标记
            return self._codes["start_entity_token"]
        elif len(indices) == 0:
            # 其他深度且无索引：返回可用实体token
            return self._return_values
        elif len(indices) == 1 and indices[0] == self._codes["end_entity_token"]:
            # 遇到实体结束标记：返回序列结束标记
            return self._codes["EOS"]
        else:
            # 递归处理剩余索引
            return self.get(indices[1:], depth=depth + 1)
