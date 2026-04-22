"""
llm/providers/base.py
─────────────────────
Abstract base class for LLM providers.
All LLM implementations must inherit from LLMProvider.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterator, Optional, Dict, Any, List
from enum import Enum


class ProviderType(Enum):
    """Supported LLM provider types."""
    OLLAMA = "ollama"
    # Future: OPENAI = "openai", ANTHROPIC = "anthropic", etc.


@dataclass
class GenerationConfig:
    """Configuration for text generation."""
    temperature: float = 0.0
    max_tokens: Optional[int] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    stop_sequences: Optional[List[str]] = None
    timeout: Optional[int] = 120
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary, filtering None values."""
        result = {}
        for key, value in self.__dict__.items():
            if value is not None:
                result[key] = value
        return result


@dataclass
class GenerationResponse:
    """Standardized response from LLM generation."""
    content: str
    model: str
    usage: Optional[Dict[str, int]] = None
    metadata: Optional[Dict[str, Any]] = None


class LLMProvider(ABC):
    """
    Abstract base class for LLM providers.
    
    All provider implementations must implement these methods
    to ensure a consistent interface across different backends.
    """
    
    def __init__(self, provider_type: ProviderType, config: Dict[str, Any]):
        """
        Initialize the provider.
        
        Args:
            provider_type: The type of provider (OLLAMA, etc.)
            config: Provider-specific configuration dictionary
        """
        self.provider_type = provider_type
        self.config = config
        self._client = None
    
    @abstractmethod
    def generate(
        self, 
        prompt: str, 
        system_prompt: Optional[str] = None,
        config: Optional[GenerationConfig] = None
    ) -> GenerationResponse:
        """
        Generate text from the LLM.
        
        Args:
            prompt: The user prompt
            system_prompt: Optional system instructions
            config: Optional generation configuration overrides
            
        Returns:
            GenerationResponse with content and metadata
        """
        pass
    
    @abstractmethod
    def generate_stream(
        self, 
        prompt: str, 
        system_prompt: Optional[str] = None,
        config: Optional[GenerationConfig] = None
    ) -> Iterator[str]:
        """
        Generate text as a stream of tokens.
        
        Args:
            prompt: The user prompt
            system_prompt: Optional system instructions
            config: Optional generation configuration overrides
            
        Yields:
            String chunks of the generated text
        """
        pass
    
    @abstractmethod
    def check_health(self) -> Dict[str, Any]:
        """
        Check if the provider is healthy and accessible.
        
        Returns:
            Dictionary with connection status and details
        """
        pass
    
    @abstractmethod
    def list_models(self) -> List[str]:
        """
        List available models for this provider.
        
        Returns:
            List of model names/identifiers
        """
        pass
    
    @abstractmethod
    def is_model_available(self, model_name: str) -> bool:
        """
        Check if a specific model is available.
        
        Args:
            model_name: The model to check
            
        Returns:
            True if the model is available for use
        """
        pass
    
    def validate_config(self) -> bool:
        """
        Validate the provider configuration.
        
        Returns:
            True if configuration is valid
            
        Raises:
            ValueError: If configuration is invalid
        """
        required_keys = self._get_required_config_keys()
        missing = [key for key in required_keys if key not in self.config]
        if missing:
            raise ValueError(
                f"Missing required config keys for {self.provider_type.value}: {missing}"
            )
        return True
    
    def _get_required_config_keys(self) -> List[str]:
        """
        Get list of required configuration keys.
        Override in subclass if needed.
        """
        return []
    
    def _get_default_config(self) -> Dict[str, Any]:
        """
        Get default configuration values.
        Override in subclass to provide defaults.
        """
        return {}
    
    def _merge_config(self, overrides: Optional[GenerationConfig] = None) -> Dict[str, Any]:
        """Merge base config with generation overrides."""
        result = self._get_default_config().copy()
        result.update(self.config.get("settings", {}))
        if overrides:
            result.update(overrides.to_dict())
        return result
