# Simple QA prompt template for direct answer generation
# This template follows the format: context + question + "the correct answer is:"

# System instruction
simple_qa_system = "Given some contexts and a question, please only output the answer to the question."

# Example context format (for reference)
example_context = """context:
1. title: The Newcomers (film), text: The Newcomers is a 2000 American family drama film directed by James Allen Bradley and starring Christopher McCoy, Kate Bosworth, Paul Dano and Chris Evans. Christopher McCoy plays Sam Docherty, a boy who moves to Vermont with his family, hoping to make a fresh start away from the city. It was filmed in Vermont, and released by Artist View Entertainment and MTI Home Video.
2. title: Chris Evans (actor), text: Evans is known for his superhero roles as the Marvel Comics characters Steve Rogers / Captain America in the Marvel Cinematic Universe and Johnny Storm / Human Torch in \"Fantastic Four\" and .
question: what is one of the stars of The Newcomers known for
the correct answer is:"""

# Example answer (for reference)
example_answer = "superhero roles as the Marvel Comics characters"

# Prompt template for simple QA
# prompt_template = [
#     {"role": "system", "content": simple_qa_system},
#     {"role": "user", "content": "context:\n${prompt_user}\nthe correct answer is:"}
# ]

# Alternative template with example (if needed for few-shot learning)
prompt_template = [
    {"role": "system", "content": simple_qa_system},
    {"role": "user", "content": example_context},
    {"role": "assistant", "content": example_answer},
    {"role": "user", "content": "${prompt_user}"}
]
