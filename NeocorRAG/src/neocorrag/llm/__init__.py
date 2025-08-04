import os

from ..utils.logging_utils import get_logger
from ..utils.config_utils import BaseConfig

from .openai_gpt import CacheOpenAI
from .base import BaseLLM

logger = get_logger(__name__)


def _get_llm_class(config: BaseConfig):
    # 如果配置中有API key，直接使用；否则设置默认的环境变量
    if config.llm_api_key is not None:
        # 使用配置中的API key，不设置环境变量
        pass
    elif config.llm_base_url is not None and 'localhost' in config.llm_base_url and os.getenv('OPENAI_API_KEY') is None:
        os.environ['OPENAI_API_KEY'] = 'sk-'
    elif os.getenv('OPENAI_API_KEY') is None:
        os.environ['OPENAI_API_KEY'] ='sk-6a2ba7ec77e644ffa196efabfde0e2d9'
    return CacheOpenAI.from_experiment_config(config)
    