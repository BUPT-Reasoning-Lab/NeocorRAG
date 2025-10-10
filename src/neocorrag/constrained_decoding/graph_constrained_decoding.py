from typing import List
import torch

class GraphConstrainedDecoding:
    def __init__(self, tokenizer, trie, start_token_ids=None, end_token_ids=None, enable_constrained_by_default=False):
        self.tokenizer = tokenizer
        self.trie = trie                    # MarisaTrie prefix tree, contains all valid paths
        self.start_token = start_token_ids  # Constraint start marker, e.g. [1001] ("<PATH>")
        self.end_token = end_token_ids      # Constraint end marker, e.g. [1002] ("</PATH>")
        self.all_tokens = list(range(len(tokenizer)))  # All possible token IDs
        self.constrained_flag = enable_constrained_by_default  # Default constraint state
        self.L_input = None                 # Input length, for no-marker mode
    #Used to check whether constraints start and end
    def check_constrained_flag(self, sent: torch.Tensor):
        # Step 1: Find start marker
        matched_start_token = torch.where(sent == self.start_token)[0]
        if len(matched_start_token) == 0:
            return False, len(sent)  # Start marker not found, don't enable constraints
        
        # Step 2: Find the position of the last start marker
        last_start_tokens = torch.where(sent == self.start_token)[0][-1]
        
        # Step 3: Check if there is an end marker after the start marker
        end_token_number = len(torch.where(sent[last_start_tokens:] == self.end_token)[0])
        
        # Step 4: Determine constraint state
        if end_token_number == 0:
            # Found start marker but no end marker → Enable constraints
            self.last_start_token = last_start_tokens
            return True, last_start_tokens
        else:
            # End marker found → Disable constraints
            self.last_start_token = None
            return False, len(sent)
    
    def allowed_tokens_fn(self, batch_id: int, sent: torch.Tensor):
        # Step 1: Initialize constraint state
        constrained_flag = self.constrained_flag
        
        # Step 2: Check if dynamic constraint state detection is needed
        if self.start_token is not None and self.end_token is not None:
            # Has start and end markers → Dynamic constraint state detection
            constrained_flag, L_input = self.check_constrained_flag(sent)
        else:
            # No-marker mode → Use fixed input length
            if self.L_input is None:
                self.L_input = len(sent)
            L_input = self.L_input
        
        # Step 3: Default allow all tokens
        allow_tokens = self.all_tokens
        
        # Step 4: If constraints are enabled, get allowed tokens from prefix tree
        if constrained_flag:
            # Extract current prefix (starting from L_input)
            current_prefix = sent.tolist()[L_input:]
            # Query prefix tree to get allowed next tokens
            allow_tokens = self.trie.get(current_prefix)
            
            # Step 5: Error handling
            if len(allow_tokens) == 0:
                return self.all_tokens  # Allow all tokens when no match
        
        return allow_tokens