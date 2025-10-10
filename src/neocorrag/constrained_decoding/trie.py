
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
        Initialize trie
        
        Args:
            sequences: List of token sequences to store, each sequence is a list of integers
        """
        self.trie_dict = {}  # Core data structure of trie
        self.len = 0         # Number of stored sequences
        if sequences:
            # Batch add sequences to trie
            for sequence in sequences:
                Trie._add_to_trie(sequence, self.trie_dict)
                self.len += 1

        self.append_trie = None    # Additional prefix tree for extended matching
        self.bos_token_id = None   # Token ID for sequence start marker

    def append(self, trie, bos_token_id):
        """
        Append another prefix tree
        
        Args:
            trie: Prefix tree to append
            bos_token_id: Token ID for sequence start marker
        """
        self.append_trie = trie
        self.bos_token_id = bos_token_id

    def add(self, sequence: List[int]):
        """
        Add a sequence to the trie
        
        Args:
            sequence: Token sequence to add
        """
        Trie._add_to_trie(sequence, self.trie_dict)
        self.len += 1

    def get(self, prefix_sequence: List[int]):
        """
        Get all possible next tokens based on prefix sequence
        
        Args:
            prefix_sequence: Prefix token sequence
            
        Returns:
            List of all possible next tokens
        """
        return Trie._get_from_trie(
            prefix_sequence, self.trie_dict, self.append_trie, self.bos_token_id
        )

    @staticmethod
    def load_from_dict(trie_dict):
        """
        Load prefix tree from dictionary
        
        Args:
            trie_dict: Trie structure dictionary
            
        Returns:
            Constructed Trie object
        """
        trie = Trie()
        trie.trie_dict = trie_dict
        trie.len = sum(1 for _ in trie)
        return trie

    @staticmethod
    def _add_to_trie(sequence: List[int], trie_dict: Dict):
        """
        Recursively add sequence to trie
        
        Args:
            sequence: Token sequence to add
            trie_dict: Dictionary at current level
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
        Recursively get matching prefix from trie
        
        Args:
            prefix_sequence: Prefix token sequence
            trie_dict: Dictionary at current level
            append_trie: Additional prefix tree
            bos_token_id: Token ID for sequence start marker
            
        Returns:
            List of all possible next tokens
        """
        if len(prefix_sequence) == 0:
            # Prefix is empty, return all keys at current level
            output = list(trie_dict.keys())
            if append_trie and bos_token_id in output:
                # If additional prefix tree exists, remove BOS token and add content from additional prefix tree
                output.remove(bos_token_id)
                output += list(append_trie.trie_dict.keys())
            return output
        elif prefix_sequence[0] in trie_dict:
            # Continue recursive matching to next level
            return Trie._get_from_trie(
                prefix_sequence[1:],
                trie_dict[prefix_sequence[0]],
                append_trie,
                bos_token_id,
            )
        else:
            # Current token not in dictionary, try using additional prefix tree
            if append_trie:
                return append_trie.get(prefix_sequence)
            else:
                return []

    def __iter__(self):
        """
        Iterator: traverse all sequences in trie
        
        Returns:
            Generator that yields all stored sequences
        """
        def _traverse(prefix_sequence, trie_dict):
            if trie_dict:
                # Recursively traverse all branches
                for next_token in trie_dict:
                    yield from _traverse(
                        prefix_sequence + [next_token], trie_dict[next_token]
                    )
            else:
                # Reached leaf node, return complete sequence
                yield prefix_sequence

        return _traverse([], self.trie_dict)

    def __len__(self):
        """Return number of stored sequences"""
        return self.len

    def __getitem__(self, value):
        """Support index access, equivalent to get method"""
        return self.get(value)


class MarisaTrie(object):
    """
    Efficient prefix tree implementation based on marisa_trie library
    
    MarisaTrie is a compressed prefix tree implementation with higher memory efficiency and query speed.
    Compatible with marisa_trie library by converting integer token IDs to characters.
    """
    def __init__(
        self,
        sequences: List[List[int]] = [],
        cache_fist_branch=True,
        max_token_id=256001,
    ):
        """
        Initialize MarisaTrie
        
        Args:
            sequences: List of token sequences to store
            cache_fist_branch: Whether to cache first level branches (improve query efficiency)
            max_token_id: Maximum token ID for character mapping
        """
        # Build integer to character mapping table
        # Use Unicode characters to represent token IDs, avoid character conflicts
        self.int2char = [chr(i) for i in range(min(max_token_id, 55000))] + (
            [chr(i) for i in range(65000, max_token_id + 10000)]
            if max_token_id >= 55000
            else []
        )
        # Build character to integer reverse mapping
        self.char2int = {self.int2char[i]: i for i in range(max_token_id)}

        self.cache_fist_branch = cache_fist_branch
        if self.cache_fist_branch:
            # Cache first level branches, improve empty prefix query efficiency
            self.zero_iter = list({sequence[0] for sequence in sequences})

        # Convert token sequences to string sequences, build marisa_trie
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
            # Use cached first level branches
            return self.zero_iter
        else:
            # Convert prefix sequence to string
            key = "".join([self.int2char[i] for i in prefix_sequence])
            # Query all strings with key as prefix
            matching_keys = self.trie.keys(key)
            # Extract next token (character after key in string)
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
            # Convert string sequence back to integer sequence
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
        # Remove special tokens from available tokens
        self._return_values = list(
            set(return_values).difference(
                set(
                    codes[e]
                    for e in (
                                    "start_mention_token",    # Mention start marker
            "end_mention_token",      # Mention end marker
            "start_entity_token",     # Entity start marker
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
            # Depth 0 and no index: return mention end marker
            return self._codes["end_mention_token"]
        elif len(indices) == 0 and depth == 1:
            # Depth 1 and no index: return entity start marker
            return self._codes["start_entity_token"]
        elif len(indices) == 0:
            # Other depths and no index: return available entity tokens
            return self._return_values
        elif len(indices) == 1 and indices[0] == self._codes["end_entity_token"]:
            # Encounter entity end marker: return sequence end marker
            return self._codes["EOS"]
        else:
            # Recursively process remaining indices
            return self.get(indices[1:], depth=depth + 1)
