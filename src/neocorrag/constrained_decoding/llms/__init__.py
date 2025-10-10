from typing import Type

from .chatgpt import ChatGPT
from .base_language_model import BaseLanguageModel
from .base_hf_causal_model import HfCausalModel
from .graph_constrained_decoding_model import GraphConstrainedDecodingModel

registed_language_models = {
    'gpt': ChatGPT,
    'others': HfCausalModel,
    'gcd': GraphConstrainedDecodingModel,
    'Reretrieval': GraphConstrainedDecodingModel,  # Support for Reretrieval
}

def get_registed_model(model_name,model_type) -> Type[GraphConstrainedDecodingModel | ChatGPT | HfCausalModel]:
    for key, value in registed_language_models.items():
        if key == model_type:#model_name.lower():
            return value
    print("Model is not found in the registed_language_models, return HfCausalModel by default")
    return HfCausalModel  # Fix: return HfCausalModel instead of GraphConstrainedDecodingModel

def create_model_with_config(model_name, model_type, config_dict=None):
    """
    Create model instance with configuration dictionary instead of using argparse
    
    Args:
        model_name: Name of the model
        model_type: Type of the model ('gpt', 'others', 'gcd')
        config_dict: Configuration dictionary (optional)
    
    Returns:
        Model instance
    """
    model_class = get_registed_model(model_name, model_type)
    
    if config_dict is None:
        # Use default configuration
        config_dict = model_class.get_default_config()
    
    # Create model instance with configuration
    model_instance = model_class(config_dict)
    return model_instance


