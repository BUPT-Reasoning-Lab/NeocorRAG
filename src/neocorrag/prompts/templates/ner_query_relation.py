ner_system = """Your task is to extract named entities from the given query. 
Respond with a JSON list of entities.
"""

query_prompt_one_shot_input = """Please break down the core requirements of the problem step by step and extract all named entities that may help solve the problem.
Place the named entities in list format.

Question: Which magazine was started first Arthur's Magazine or First for Women?

"""
query_prompt_one_shot_output = """
{
"named_entities":["First for Women", "Arthur's Magazine","founding year","started first"]
}
"""
# query_prompt_template = """
# Question: {}

# """
prompt_template = [
    {"role": "system", "content": ner_system},
    {"role": "user", "content": query_prompt_one_shot_input},
    {"role": "assistant", "content": query_prompt_one_shot_output},
    {"role": "user", "content": "Please perform NER task on the following question:\nQuestion: ${passage}"}
]