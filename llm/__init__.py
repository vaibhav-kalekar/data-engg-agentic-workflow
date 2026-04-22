"""
llm package — LLM Provider Abstraction Layer
──────────────────────────────────────────────
Provides a unified interface for different LLM backends.
Currently supports local models via Ollama.

Usage:
    from llm import LLMFactory, get_provider

    provider = LLMFactory.create("ollama", config)
    response = provider.generate("Hello, world!")
"""

from llm.providers.base import LLMProvider, GenerationConfig
from llm.factory import LLMFactory
from llm.config import load_llm_config, get_provider

__all__ = [
    "LLMProvider",
    "GenerationConfig",
    "LLMFactory",
    "load_llm_config",
    "get_provider",
]
