import json
import difflib
from pydantic import BaseModel, Field, TypeAdapter
from openai import OpenAI
from copy import deepcopy
from typing import Union, Optional, List, Dict, Any, Tuple, Literal
import re
import ast
from neocorrag.prompts.filter_default_prompt import best_dspy_prompt

class Fact(BaseModel):
    fact: list[list[str]] = Field(description="A list of facts, each fact is a list of 3 strings: [subject, predicate, object]")


class DSPyPathFilter:
    def __init__(self, neocorrag):
        """
        初始化DSPyFilter对象，用于Path有效性判断与过滤
        
        参数：
            neocorrag实例，提供全局配置和LLM模型
        
        属性：
            dspy_file_path: 重排序配置文件路径
            one_input_template: 输入模板，用于格式化问题和新事实
            one_output_template: 输出模板，用于格式化过滤后的事实
            message_template: 完整的消息模板，包含系统提示和示例
            llm_infer_fn: LLM推理函数
            model_name: 使用的语言模型名称
            default_gen_kwargs: 生成参数默认值
        """
        dspy_file_path = neocorrag.global_config.rerank_dspy_file_path
        self.one_input_template = """[[ ## question ## ]]\n{question}\n\n[[ ## fact_before_filter ## ]]\n{fact_before_filter}\n\nRespond with the corresponding output fields, starting with the field `[[ ## fact_after_filter ## ]]` (must be formatted as a valid Python Fact), and then ending with the marker for `[[ ## completed ## ]]`."""
        self.one_output_template = """[[ ## fact_after_filter ## ]]\n{fact_after_filter}\n\n[[ ## completed ## ]]"""
        self.message_template = self.make_template(dspy_file_path)
        
        # Choose model type based on configuration
        filter_model_type = getattr(neocorrag.global_config, 'filter_model_type', '../llm')
        if filter_model_type == 'graph_llm':
            self.llm_infer_fn = neocorrag.graph_llm_model.infer
            self.model_name = neocorrag.global_config.graph_llm_name
            print(f"DSPyPathFilter using graph building LLM model: {self.model_name}")
        else:
            self.llm_infer_fn = neocorrag.llm_model.infer
            self.model_name = neocorrag.global_config.llm_name
            print(f"DSPyPathFilter using regular LLM model: {self.model_name}")
        
        self.default_gen_kwargs = {}

    def make_template(self, dspy_file_path):
        """
        Create message template
        
        Functions:
            - Load DSPy configuration file or use default prompt
            - Build complete template including system prompt and examples
        """
        if dspy_file_path is not None:
            dspy_saved = json.load(open(dspy_file_path, 'r'))
        else:
            dspy_saved = best_dspy_prompt

        system_prompt = dspy_saved['prog']['system']
        message_template = [
            {"role": "system", "content": system_prompt},
        ]
        demos = dspy_saved["prog"]["demos"]
        for demo in demos:
            message_template.append({"role": "user", "content": self.one_input_template.format(question=demo["question"], fact_before_filter=demo["fact_before_filter"])})
            message_template.append({"role": "assistant", "content": self.one_output_template.format(fact_after_filter=demo["fact_after_filter"])})
        return message_template

    def parse_filter(self, response):
        """
        Parse LLM response
        
        Functions:
            - Use regex to split response content
            - Extract and validate filtered facts
            - Handle possible parsing errors
        """
        sections = [(None, [])]
        field_header_pattern = re.compile('\\[\\[ ## (\\w+) ## \\]\\]')
        for line in response.splitlines():
            match = field_header_pattern.match(line.strip())
            if match:
                sections.append((match.group(1), []))
            else:
                sections[-1][1].append(line)

        sections = [(k, "\n".join(v).strip()) for k, v in sections]
        parsed = []
        for k, value in sections:
            if k == "fact_after_filter":
                try:
                    # fields[k] = parse_value(v, signature.output_fields[k].annotation) if _parse_values else v
                    try:
                        parsed_value = json.loads(value)
                    except json.JSONDecodeError:
                        try:
                            parsed_value = ast.literal_eval(value)
                        except (ValueError, SyntaxError):
                            parsed_value = value
                    parsed = TypeAdapter(Fact).validate_python(parsed_value).fact
                except Exception as e:
                    print(
                        f"Error parsing field {k}: {e}.\n\n\t\tOn attempting to parse the value\n```\n{value}\n```"
                    )

        return parsed

    def llm_call(self, question, fact_before_filter):
        """
        Call LLM for fact filtering
        
        Functions:
            - Build complete prompt message
            - Call LLM for inference
            - Process response results
        """
        # make prompt
        messages = deepcopy(self.message_template)
        messages.append({"role": "user", "content": self.one_input_template.format(question=question, fact_before_filter=fact_before_filter)})
        # call openai

        self.default_gen_kwargs['max_completion_tokens'] = 512

        response = self.llm_infer_fn(
            messages=messages,
            model=self.model_name,
            **self.default_gen_kwargs
        )

        if len(response) > 1:
            return response[0]
        return response

    def __call__(self, *args, **kwargs):
        return self.rerank(*args, **kwargs)

    def rerank(self, query, candidate_items, candidate_indices, len_after_rerank=None,filter_way="filter"):
        """
        执行基于问题的三元组路径重排序
        """
                    # Convert PATH format to triple format
        def parse_path_to_triples(path):
            path = path.replace("<PATH>", "").replace("</PATH>", "")
            path = path.replace(" -> ", " - ")
            parts = [p.strip() for p in path.split(" - ")]
            # print("DEBUG: All parts after splitting:", parts)
            
            triples = []
            for i in range(0, len(parts)-2, 2):
                if i+2 < len(parts):
                    subject = parts[i]      
                    relation = parts[i+1]   
                    object_ = parts[i+2]    
                    # print(f"DEBUG: Creating triple: [{subject}] [{relation}] [{object_}]")
                    triples.append([subject, relation, object_])
            return triples

        # Process all paths
        all_triples = []
        for path in candidate_items:
            triples = parse_path_to_triples(path)
            all_triples.extend(triples)

        # Convert candidate triples to standard format for LLM processing
        fact_before_filter = {"fact": all_triples}
        
        # print("DEBUG: Converted input format:", json.dumps(fact_before_filter, indent=2))
        
        try:
            # Call LLM for triple filtering
            response = self.llm_call(query, json.dumps(fact_before_filter))
            # Parse filtered triples returned by LLM
            filtered_triples = self.parse_filter(response)
            # print("\nDEBUG: Filtered triples:", filtered_triples)

            # Match filtered triples back to original paths
            result_indices = []
            # print("\nDEBUG: Starting to match back to original paths")
            for path_idx, path in enumerate(candidate_items):
                path_triples = parse_path_to_triples(path)
                # If any triple in the path is in the filtered results, keep this path
                if any(triple in filtered_triples for triple in path_triples):
                    result_indices.append(path_idx)
                    print(f"DEBUG: Path {path_idx} matched successfully")

        except Exception as e:
            print('DEBUG: Processing exception:', str(e))
            result_indices = []
            
        # Return reranked results
        sorted_candidate_indices = [candidate_indices[i] for i in result_indices]
        sorted_candidate_items = [candidate_items[i] for i in result_indices]

        if filter_way == "filter":
            return sorted_candidate_indices[:len_after_rerank], sorted_candidate_items[:len_after_rerank], {'confidence': None}
        else:
            # Add tag analysis before returning results
            sorted_paths = [candidate_items[i] for i in result_indices]
            tagged_results = self.analyze_and_tag_paths(query, sorted_paths[:len_after_rerank])

            return sorted_candidate_indices[:len_after_rerank], tagged_results, {'confidence': None}

    def analyze_and_tag_paths(self, query: str, filtered_paths: List[str]) -> List[Dict]:
        """
        Analyze and tag filtered paths using LLM
        """
        # Load tagger prompt
        with open('src/neocorrag/prompts/dspy_prompts/path_tag_prompt.txt', 'r') as f:
            system_prompt = f.read()
        
        # Prepare input for LLM
        user_prompt = f"Question: {query}\n\nPlease analyze and tag the following paths:\n\n"
        for path in filtered_paths:
            user_prompt += f"Path: {path}\n"
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        # Call LLM
        response = self.llm_infer_fn(
            messages=messages,
            model=self.model_name,
            **self.default_gen_kwargs
        )
        
        # Process returned tuple to get actual response text
        if isinstance(response, tuple):
            response = response[0]  # Assume first element is actual response text
        
        # Parse response to extract tags and explanations
        tagged_paths = []
        current_path = {}
        
        for line in response.split('\n'):
            line = line.strip()
            if line.startswith('Path:'):
                if current_path:
                    tagged_paths.append(current_path)
                current_path = {'path': line[5:].strip()}
            elif line.startswith('Tags:'):
                current_path['tags'] = line[5:].strip()
            elif line.startswith('Explanation:'):
                current_path['explanation'] = line[12:].strip()
        
        if current_path:
            tagged_paths.append(current_path)
        
        return tagged_paths