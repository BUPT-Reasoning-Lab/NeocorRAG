# from `gold_with_3_distractors_context_cot_qa_codex.txt`
one_shot_rag_qa_docs =(
    """Wikipedia Title:The Newcomers (film)\nThe Newcomers is a 2000 American family drama film directed by James Allen Bradley and starring Christopher McCoy, Kate Bosworth, Paul Dano and Chris Evans. Christopher McCoy plays Sam Docherty, a boy who moves to Vermont with his family, hoping to make a fresh start away from the city. It was filmed in Vermont, and released by Artist View Entertainment and MTI Home Video.\n""",
    """Wikipedia Title:Chris Evans (actor)\nChristopher Robert Evans (born June 13, 1981) is an American actor and filmmaker. Evans is known for his superhero roles as the Marvel Comics characters Steve Rogers / Captain America in the Marvel Cinematic Universe and Johnny Storm / Human Torch in \"Fantastic Four\" and .\n""",
)
reason_path=[
        "<PATH>The Newcomers - stars -> Chris Evans - known for role -> Steve Rogers / Captain America - part of -> Marvel Cinematic Universe - based on -> Marvel Comics</PATH>",
        "<PATH>The Newcomers - stars -> Chris Evans - known for role -> Johnny Storm / Human Torch - part of -> Fantastic Four</PATH>",
        "<PATH>The Newcomers - stars -> Chris Evans - profession -> actor</PATH>"
      ]
one_shot_rag_qa_input = (
    f'{one_shot_rag_qa_docs}'
    '# Question: what is one of the stars of The Newcomers known for?\n\n'
    # '# Reference text: \n'
    f'# Information association path: {reason_path}\n\n'
    '\nThought: '
)
one_shot_rag_qa_output = (
    '\nThought: '
    "Chris Evans, a star in The Newcomers, is known for superhero roles as Marvel Comics characters like Captain America and Human Torch."
    "\nAnswer: superhero roles as the Marvel Comics."
)
rag_qa_system = (
    'As an advanced reading comprehension assistant, your task is to analyze text passages and corresponding questions meticulously. '
    # 'Note: Information paths are for reference only, highlighting potentially overlooked connections; responses must be based on question intent and source text.'
    'Your response start after "Thought: ", where you will methodically break down the reasoning process, illustrating how you arrive at conclusions. '
    'Conclude with "Answer: " to present a concise, definitive response, devoid of additional elaborations.'
)
rag_qa_system_0 = (
    'As an advanced reading comprehension assistant, your task is to analyze text passages and corresponding questions meticulously. '
    'Note！: Information association paths serve as reference pointers to surface latent connections.'
    'Your response start after "Thought: ", where you will methodically break down the reasoning process, illustrating how you arrive at conclusions. '
    'Conclude with "Answer: " to present a concise, definitive response, devoid of additional elaborations.'
)

rag_qa_system_1 = (
    # 'As an advanced reading comprehension assistant, your task is to analyze text passages and corresponding questions meticulously. Analyze the text carefully based on the provided reasoning path, cross-verify, then conclude.'
    'As an advanced reading comprehension assistant, your task is to carefully analyze reference text and corresponding questions based on reasoning paths. '
    'Your response start after "Thought: ", where you will break down the reasoning process step by step, illustrating how you arrive at conclusions. '
    'Conclude with "Answer: " to present a concise, definitive response, devoid of additional elaborations.'
)
rag_qa_system_2=(
    'As an advanced reading comprehension assistant, your task is to analyze text passages and corresponding questions meticulously. Analyze the text carefully based on the provided reasoning path, cross-verify, then conclude.'
    'Your response start after "Thought: ", where you will break down the reasoning process step by step, analyzing what answer the problem requires. '
    'Note: The reasoning path may be incomplete or redundant, but it provides reliable clues.'
    'Conclude with "Answer: " to present a concise, Without further elaboration, provide a response to this question.'
)




# prompt_template = [
#     {"role": "system", "content": rag_qa_system_1},
#     {"role": "user", "content": "${prompt_user}"}
# ]
prompt_template = [
    {"role": "system", "content": rag_qa_system_0},
    {"role": "user", "content": one_shot_rag_qa_input},
    {"role": "assistant", "content": one_shot_rag_qa_output},
    {"role": "user", "content": "${prompt_user}"}
]