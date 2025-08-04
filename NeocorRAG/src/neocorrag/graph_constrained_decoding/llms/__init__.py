from typing import Type

from .chatgpt import ChatGPT
from .base_language_model import BaseLanguageModel
from .base_hf_causal_model import HfCausalModel
from .graph_constrained_decoding_model import GraphConstrainedDecodingModel

registed_language_models = {
    'gpt': ChatGPT,
    'others': HfCausalModel,
    'gcd': GraphConstrainedDecodingModel,
}

def get_registed_model(model_name,model_type) -> Type[GraphConstrainedDecodingModel | ChatGPT | HfCausalModel]:
    for key, value in registed_language_models.items():
        if key == model_type:#model_name.lower():
            return value
    print("Model is not found in the registed_language_models, return HfCausalModel by default")
    return GraphConstrainedDecodingModel


