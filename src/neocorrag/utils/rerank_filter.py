import json
import difflib
from pydantic import BaseModel, Field, TypeAdapter
from openai import OpenAI
from copy import deepcopy
from typing import Union, Optional, List, Dict, Any, Tuple, Literal
import re
import ast
from neocorrag.prompts.filter_default_prompt import best_dspy_prompt
import os


class Fact(BaseModel):
    fact: list[list[str]] = Field(
        description="A list of facts, each fact is a list of 3 strings: [subject, predicate, object]")


class DSPyFilter:
    def __init__(self, neocorrag):
        """
        Initialize the rerank filter with a NeocorRAG instance.
        
        Args:
            neocorrag: NeocorRAG instance containing configuration and models
        """
        self.global_config = neocorrag.global_config
        self.embedding_model = neocorrag.embedding_model
        
        # Load DSPy configuration
        dspy_file_path = neocorrag.global_config.rerank_dspy_file_path
        if dspy_file_path and os.path.exists(dspy_file_path):
            with open(dspy_file_path, 'r') as f:
                self.dspy_config = json.load(f)
        else:
            self.dspy_config = {}
        
        # Set up LLM inference function
        self.llm_infer_fn = neocorrag.llm_model.infer
        self.model_name = neocorrag.global_config.llm_name
        self.default_gen_kwargs = {}

    def make_template(self, dspy_file_path):
        """
        创建消息模板

        功能：
            - 加载DSPy配置文件或使用默认提示
            - 构建包含系统提示和示例的完整模板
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
            message_template.append({"role": "user",
                                     "content": self.one_input_template.format(question=demo["question"],
                                                                               fact_before_filter=demo[
                                                                                   "fact_before_filter"])})
            message_template.append({"role": "assistant", "content": self.one_output_template.format(
                fact_after_filter=demo["fact_after_filter"])})
        return message_template

    def parse_filter(self, response):
        """
        解析LLM的响应

        功能：
            - 使用正则表达式分割响应内容
            - 提取并验证过滤后的事实
            - 处理可能的解析错误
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
        调用LLM进行事实过滤

        功能：
            - 构建完整的提示消息
            - 调用LLM进行推理
            - 处理响应结果
        """
        # make prompt
        messages = deepcopy(self.message_template)
        messages.append({"role": "user", "content": self.one_input_template.format(question=question,
                                                                                   fact_before_filter=fact_before_filter)})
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

    def rerank(self, query, candidate_items, candidate_indices, len_after_rerank=None):
        """
        执行事实重排序

        功能：
            - 将候选事实转换为适合LLM处理的格式
            - 调用LLM进行事实过滤和重排序
            - 使用模糊匹配找到最接近的事实
            - 返回重排序后的索引和事实

        参数：
            query: 查询文本
            candidate_items: 候选事实列表
            candidate_indices: 候选事实索引
            len_after_rerank: 重排序后保留的事实数量

        返回：
            Tuple[List[int], List[Tuple], dict]:
            - 重排序后的索引列表
            - 重排序后的事实列表
            - 包含置信度等信息的字典
        """
        fact_before_filter = {"fact": [list(candidate_item) for candidate_item in candidate_items]}
        try:
            # prediction = self.program(question=query, fact_before_filter=json.dumps(fact_before_filter))
            response = self.llm_call(query, json.dumps(fact_before_filter))
            generated_facts = self.parse_filter(response)
        except Exception as e:
            print('exception', e)
            generated_facts = []
        result_indices = []
        for generated_fact in generated_facts:
            closest_matched_fact = \
            difflib.get_close_matches(str(generated_fact), [str(i) for i in candidate_items], n=1, cutoff=0.0)[0]
            try:
                result_indices.append(candidate_items.index(eval(closest_matched_fact)))
            except Exception as e:
                print('result_indices exception', e)

        sorted_candidate_indices = [candidate_indices[i] for i in result_indices]
        sorted_candidate_items = [candidate_items[i] for i in result_indices]
        return sorted_candidate_indices[:len_after_rerank], sorted_candidate_items[:len_after_rerank], {
            'confidence': None}