from ...utils.llm_utils import convert_format_to_template

# 系统提示词：专注于从段落中提取尽可能多的有意义三元组
triple_extraction_passage_system = """Your task is to construct an RDF (Resource Description Framework) graph from the given passage by extracting as many meaningful triples as possible. \nRespond with a JSON list of triples, with each triple representing a relationship in the RDF graph. \n\nPay attention to the following requirements:\n- Extract as many meaningful triples as possible from the passage.\n- Each triple should represent a clear relationship between entities or concepts.\n
- Include temporal relationships, spatial relationships, descriptive relationships, and any other meaningful connections.\n
- Use concise but descriptive relationship labels.\n
The format such as : {\"triples\": [[\"Loch Leven Castle\", \"is a\", \"ruined castle\"]]}"
"""

# 用户提示词模板：只使用passage变量
triple_extraction_passage_frame = """Extract all meaningful triples from the following paragraph:

{passage}
"""



# 完整的prompt模板
prompt_template = [
    {"role": "system", "content": triple_extraction_passage_system},
    {"role": "user", "content": convert_format_to_template(original_string=triple_extraction_passage_frame, placeholder_mapping=None, static_values=None)}
]
