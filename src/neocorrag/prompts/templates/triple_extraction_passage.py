from .ner import one_shot_ner_paragraph, one_shot_ner_output
from ...utils.llm_utils import convert_format_to_template

# 系统提示词：专注于从段落中提取尽可能多的有意义三元组
triple_extraction_passage_system = """Your task is to construct an RDF (Resource Description Framework) graph from the given passage by extracting as many meaningful triples as possible. 
Respond with a JSON list of triples, with each triple representing a relationship in the RDF graph. 

Pay attention to the following requirements:
- Extract as many meaningful triples as possible from the passage.
- Each triple should represent a clear relationship between entities or concepts.
- Clearly resolve pronouns to their specific names to maintain clarity.
- Include temporal relationships, spatial relationships, descriptive relationships, and any other meaningful connections.
- Use concise but descriptive relationship labels.

"""

# 用户提示词模板：只使用passage变量
triple_extraction_passage_frame = """Extract all meaningful triples from the following paragraph:

{passage}
"""

# 示例输入（使用现有的ner示例段落）
triple_extraction_passage_input = triple_extraction_passage_frame.format(passage=one_shot_ner_paragraph)

# 示例输出：基于Radio City段落的详细三元组提取
triple_extraction_passage_output = """{"triples": [
            ["Radio City", "is", "India's first private FM radio station"],
            ["Radio City", "started on", "3 July 2001"],
            ["Radio City", "plays", "Hindi songs"],
            ["Radio City", "plays", "English songs"],
            ["Radio City", "plays", "regional songs"],
            ["Radio City", "forayed into", "New Media"],
            ["Radio City", "forayed into", "New Media in May 2008"],
            ["Radio City's foray into New Media", "occurred in", "May 2008"],
            ["Radio City", "launched", "PlanetRadiocity.com"],
            ["PlanetRadiocity.com", "launched in", "May 2008"],
            ["PlanetRadiocity.com", "is", "music portal"],
            ["PlanetRadiocity.com", "offers", "music related news"],
            ["PlanetRadiocity.com", "offers", "videos"],
            ["PlanetRadiocity.com", "offers", "songs"],
            ["PlanetRadiocity.com", "offers", "music-related features"],
            ["Radio City", "is located in", "India"],
            ["Radio City", "is a type of", "FM radio station"],
            ["Radio City", "is a type of", "private radio station"],
            ["PlanetRadiocity.com", "is related to", "Radio City"]
    ]
}"""

# 完整的prompt模板
prompt_template = [
    {"role": "system", "content": triple_extraction_passage_system},
    {"role": "user", "content": triple_extraction_passage_input},
    {"role": "assistant", "content": triple_extraction_passage_output},
    {"role": "user", "content": convert_format_to_template(original_string=triple_extraction_passage_frame, placeholder_mapping=None, static_values=None)}
]
