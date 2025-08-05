from .ner import one_shot_ner_paragraph, one_shot_ner_output
from ...utils.llm_utils import convert_format_to_template

ner_conditioned_re_system = """Your task is to construct an RDF (Resource Description Framework) graph from the given question to helps solve the question. 
Respond with a JSON list of triples, with each triple representing a relationship in the RDF graph. 

Pay attention to the following requirements:
- Extracting triples that any address the requirement.
- Clearly resolve pronouns to their specific names to maintain clarity.
- Using 'unknown' for values that need to be looked up.

"""


ner_conditioned_re_frame = """Analyze the comparison question and extract triples relevant to solving it:
Question:
{Question}
"""


ner_conditioned_re_input ="""Analyze the comparison question and extract triples relevant to solving it:
Question:
Which magazine was started first Arthur's Magazine or First for Women?
"""


ner_conditioned_re_output = """{"triples": [
            ["Arthur's Magazine", "founding year", "unknown"],
            ["First for Women", "founding year", "unknown"]
    ]
}
"""


prompt_template = [
    {"role": "system", "content": ner_conditioned_re_system},
    {"role": "user", "content": ner_conditioned_re_input},
    {"role": "assistant", "content": ner_conditioned_re_output},
    {"role": "user", "content": convert_format_to_template(original_string=ner_conditioned_re_frame, placeholder_mapping=None, static_values=None)}
]