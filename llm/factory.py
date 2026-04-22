"""
llm/factory.py
────────────
Factory for creating LLM provider instances.
Supports registration of new providers and creates
configured instances from config.
"""

from typing import Dict, Type, Any, Optional
from llm.providers.base import LLMProvider, ProviderType
from llm.providers.ollama import OllamaProvider


class LLMFactory:
    """
    Factory for creating LLM provider instances.
    
    Usage:
        # Create from config dict
        config = {"model": "llama3.2:latest", "base_url": "http://localhost:11434"}
        provider = LLMFactory.create("ollama", config)
        
        # Or use predefined configuration
        from llm.config import load_llm_config
        config = load_llm_config()
        provider = LLMFactory.create_from_config(config, "reasoning")
    """
    
    _providers: Dict[str, Type[LLMProvider]] = {
        "ollama": OllamaProvider,
    }
    
    @classmethod
    def register(cls, name: str, provider_class: Type[LLMProvider]) -> None:
        """
        Register a new provider type.
        
        Args:
            name: Provider identifier (e.g., "openai")
            provider_class: The provider class to register
        """
        cls._providers[name.lower()] = provider_class
    
    @classmethod
    def create(cls, provider_name: str, config: Dict[str, Any]) -> LLMProvider:
        """
        Create a provider instance.
        
        Args:
            provider_name: Name of the provider (e.g., "ollama")
            config: Configuration dictionary for the provider
            
        Returns:
            Configured LLMProvider instance
            
        Raises:
            ValueError: If provider is not registered
        """
        provider_name = provider_name.lower()
        
        if provider_name not in cls._providers:
            available = list(cls._providers.keys())
            raise ValueError(
                f"Unknown provider '{provider_name}'. "
                f"Available providers: {available}"
            )
        
        provider_class = cls._providers[provider_name]
        return provider_class(config)
    
    @classmethod
    def create_from_config(
        cls, 
        config: Dict[str, Any], 
        model_type: str = "default"
    ) -> LLMProvider:
        """
        Create provider from loaded configuration.
        
        Args:
            config: Loaded configuration dict (from load_llm_config)
            model_type: Type of model to use ("reasoning", "code", "report", or "default")
            
        Returns:
            Configured LLMProvider instance
        """
        provider_name = config.get("default_provider", "ollama")
        
        if provider_name not in cls._providers:
            raise ValueError(f"Provider '{provider_name}' is not registered")
        
        # Get provider-specific config
        providers_config = config.get("providers", {})
        provider_config = providers_config.get(provider_name, {})
        
        # Get model-specific settings if available
        models_config = provider_config.get("models", {})
        if model_type in models_config:
            model_name = models_config[model_type]
        else:
            # Fallback to first available model
            model_name = models_config.get("default", models_config.get("reasoning", "llama3.2:latest"))
        
        # Build complete config
        instance_config = {
            "model": model_name,
            "base_url": provider_config.get("base_url"),
            "settings": provider_config.get("settings", {}),
        }
        
        return cls.create(provider_name, instance_config)
    
    @classmethod
    def list_providers(cls) -> Dict[str, Type[LLMProvider]]:
        """Get dictionary of registered providers."""
        return cls._providers.copy()
    
    @classmethod
    def is_registered(cls, provider_name: str) -> bool:
        """Check if a provider is registered."""
        return provider_name.lower() in cls._providers


# Convenience function
def get_provider(config: Optional[Dict[str, Any]] = None, model_type: str = "default") -> LLMProvider:
    """
    Get a provider using default or provided configuration.
    
    Args:
        config: Optional configuration dict. If None, loads from default config file.
        model_type: Type of model ("reasoning", "code", "report")
        
    Returns:
        Configured LLMProvider instance
    """
    if config is None:
        from llm.config import load_llm_config
        config = load_llm_config()
    
    return LLMFactory.create_from_config(config, model_type)
