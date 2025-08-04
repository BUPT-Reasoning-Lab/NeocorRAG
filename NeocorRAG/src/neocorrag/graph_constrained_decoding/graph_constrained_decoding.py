from typing import List
import torch

class GraphConstrainedDecoding:
    def __init__(self, tokenizer, trie, start_token_ids=None, end_token_ids=None, enable_constrained_by_default=False):
        self.tokenizer = tokenizer
        self.trie = trie                    # MarisaTrie前缀树，包含所有有效路径
        self.start_token = start_token_ids  # 约束开始标记，如 [1001] ("<PATH>")
        self.end_token = end_token_ids      # 约束结束标记，如 [1002] ("</PATH>")
        self.all_tokens = list(range(len(tokenizer)))  # 所有可能的token ID
        self.constrained_flag = enable_constrained_by_default  # 默认约束状态
        self.L_input = None                 # 输入长度，用于无标记模式
    #用于检查约束的开始与结束与否
    def check_constrained_flag(self, sent: torch.Tensor):
        # 步骤1: 查找开始标记
        matched_start_token = torch.where(sent == self.start_token)[0]
        if len(matched_start_token) == 0:
            return False, len(sent)  # 未找到开始标记，不启用约束
        
        # 步骤2: 找到最后一个开始标记的位置
        last_start_tokens = torch.where(sent == self.start_token)[0][-1]
        
        # 步骤3: 检查从开始标记后是否有结束标记
        end_token_number = len(torch.where(sent[last_start_tokens:] == self.end_token)[0])
        
        # 步骤4: 判断约束状态
        if end_token_number == 0:
            # 找到开始标记但未找到结束标记 → 启用约束
            self.last_start_token = last_start_tokens
            return True, last_start_tokens
        else:
            # 已找到结束标记 → 关闭约束
            self.last_start_token = None
            return False, len(sent)
    
    def allowed_tokens_fn(self, batch_id: int, sent: torch.Tensor):
        # 步骤1: 初始化约束状态
        constrained_flag = self.constrained_flag
        
        # 步骤2: 检查是否需要动态检测约束状态
        if self.start_token is not None and self.end_token is not None:
            # 有开始和结束标记 → 动态检测约束状态
            constrained_flag, L_input = self.check_constrained_flag(sent)
        else:
            # 无标记模式 → 使用固定输入长度
            if self.L_input is None:
                self.L_input = len(sent)
            L_input = self.L_input
        
        # 步骤3: 默认允许所有token
        allow_tokens = self.all_tokens
        
        # 步骤4: 如果启用约束，从前缀树获取允许的token
        if constrained_flag:
            # 提取当前前缀（从L_input开始）
            current_prefix = sent.tolist()[L_input:]
            # 查询前缀树获取允许的下一token
            allow_tokens = self.trie.get(current_prefix)
            
            # 步骤5: 容错处理
            if len(allow_tokens) == 0:
                return self.all_tokens  # 没有匹配时允许所有token
        
        return allow_tokens