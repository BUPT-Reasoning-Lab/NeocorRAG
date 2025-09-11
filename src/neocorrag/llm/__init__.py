import os

from ..utils.logging_utils import get_logger
from ..utils.config_utils import BaseConfig

from .openai_gpt import CacheOpenAI
from .base import BaseLLM

logger = get_logger(__name__)


def _get_llm_class(config: BaseConfig):
    # If API key is in config, use it directly; otherwise set default environment variable
    if config.llm_api_key is not None:
        # Use API key from config, don't set environment variable
        pass
    elif config.llm_base_url is not None and 'localhost' in config.llm_base_url and os.getenv('OPENAI_API_KEY') is None:
        os.environ['OPENAI_API_KEY'] = 'sk-'
    elif os.getenv('OPENAI_API_KEY') is None:
        os.environ['OPENAI_API_KEY'] = None
    return CacheOpenAI.from_experiment_config(config)
    