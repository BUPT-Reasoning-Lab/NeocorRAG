one_shot_docs = (
    """Wikipedia Title: The Newcomers (film)
The Newcomers is a 2000 American family drama film directed by James Allen Bradley and starring Christopher McCoy, Kate Bosworth, Paul Dano and Chris Evans. Christopher McCoy plays Sam Docherty, a boy who moves to Vermont with his family, hoping to make a fresh start away from the city. It was filmed in Vermont, and released by Artist View Entertainment and MTI Home Video.""",
    """Wikipedia Title: Chris Evans (actor)
Christopher Robert Evans (born June 13, 1981) is an American actor and filmmaker. Evans is known for his superhero roles as the Marvel Comics characters Steve Rogers / Captain America in the Marvel Cinematic Universe and Johnny Storm / Human Torch in "Fantastic Four" and ."""
)

example_path = [
    "<PATH>The Newcomers - stars -> Chris Evans - known for -> superhero roles as Marvel Comics characters</PATH>",
    "<PATH>The Newcomers - stars -> Chris Evans - played -> Steve Rogers / Captain America - in -> Marvel Cinematic Universe</PATH>",
    "<PATH>The Newcomers - stars -> Chris Evans - played -> Johnny Storm / Human Torch - in -> Fantastic Four</PATH>"
]

one_shot_input = (
    f"{one_shot_docs}\n"
    "Question: what is one of the stars of The Newcomers known for?\n"
    "Answer: superhero roles as the Marvel Comics\n"
    "# Generate reasoning paths that connect entities from the supporting documents to answer the question:\n"
    f"{example_path}\n\n"
)

golden_path_system = """As an AI assistant, your task is to analyze the given Wikipedia passages and generate reasoning paths that connect information from the question to the answer. Follow these rules:

1. Each path must be formatted as: <PATH>Entity1 - relation -> Entity2 - relation -> Entity3</PATH>
2. Output each path on a new line (do not return as a Python list)
3. Paths should show how information from different documents connects to reach the answer
4. Use only information present in the provided documents
5. Focus on relevant relationships that lead to the answer
6. Generate multiple paths if there are different ways to reach the answer
7. Make sure each path is complete and logical
8. Use clear and consistent relationship descriptions

Example output format:
<PATH>Movie - stars -> Actor - known for -> Role</PATH>
<PATH>Movie - directed by -> Director - won -> Award</PATH>"""

prompt_template = [
    {"role": "system", "content": golden_path_system},
    {"role": "user", "content": one_shot_input},
    {"role": "user", "content": "${prompt_user}"}
]