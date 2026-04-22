"""
llm/providers/ollama.py
───────────────────────
Ollama provider implementation for local LLM inference.
"""

import os
from typing import Iterator, Optional, Dict, Any, List
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

from llm.providers.base import (
    LLMProvider, 
    GenerationConfig, 
    GenerationResponse, 
    ProviderType
)


class OllamaProvider(LLMProvider):
    """
    Ollama provider for local LLM inference.
    
    Configuration:
        - base_url: Ollama server URL (default: http://localhost:11434)
        - model: Model name (e.g., "llama3.2:latest")
        - settings: Additional generation settings
    """
    
    DEFAULT_BASE_URL = "http://localhost:11434"
    DEFAULT_SETTINGS = {
        "temperature": 0.0,
        "num_ctx": 8192,
        "keep_alive": 120,
    }
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(ProviderType.OLLAMA, config)
        self.validate_config()
        self._client: Optional[ChatOllama] = None
    
    def _get_required_config_keys(self) -> List[str]:
        return ["model"]
    
    def _get_default_config(self) -> Dict[str, Any]:
        return self.DEFAULT_SETTINGS.copy()
    
    def _get_client(self, config_overrides: Optional[Dict[str, Any]] = None) -> ChatOllama:
        """Get or create the Ollama client."""
        if self._client is None or config_overrides:
            base_config = {
                "model": self.config["model"],
                "base_url": self.config.get("base_url", self.DEFAULT_BASE_URL),
            }
            
            # Merge with settings
            settings = self._get_default_config().copy()
            settings.update(self.config.get("settings", {}))
            if config_overrides:
                settings.update(config_overrides)
            
            base_config.update(settings)
            
            self._client = ChatOllama(**base_config)
        
        return self._client
    
    def generate(
        self, 
        prompt: str, 
        system_prompt: Optional[str] = None,
        config: Optional[GenerationConfig] = None
    ) -> GenerationResponse:
        """Generate text using Ollama."""
        client = self._get_client(config.to_dict() if config else None)
        
        messages = []
        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))
        messages.append(HumanMessage(content=prompt))
        
        response = client.invoke(messages)
        
        return GenerationResponse(
            content=str(response.content),
            model=self.config["model"],
            metadata={
                "provider": "ollama",
                "base_url": self.config.get("base_url", self.DEFAULT_BASE_URL),
            }
        )
    
    def generate_stream(
        self, 
        prompt: str, 
        system_prompt: Optional[str] = None,
        config: Optional[GenerationConfig] = None
    ) -> Iterator[str]:
        """Stream text generation from Ollama."""
        client = self._get_client(config.to_dict() if config else None)
        
        messages = []
        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))
        messages.append(HumanMessage(content=prompt))
        
        for chunk in client.stream(messages):
            if chunk.content:
                yield str(chunk.content)
    
    def check_health(self) -> Dict[str, Any]:
        """Check Ollama server health."""
        try:
            import ollama as ollama_client
            
            base_url = self.config.get("base_url", self.DEFAULT_BASE_URL)
            # Try to list models to verify connection
            models_response = ollama_client.list()
            
            # Handle different response formats
            if hasattr(models_response, 'models'):
                available = [m.model for m in models_response.models]
            elif isinstance(models_response, dict):
                available = [m.get("name", "") for m in models_response.get("models", [])]
            else:
                available = []
            
            model_name = self.config.get("model", "")
            model_ready = any(model_name in m for m in available if m)
            
            return {
                "connected": True,
                "available_models": available,
                "model_ready": model_ready,
                "model": model_name,
                "base_url": base_url,
            }
            
        except Exception as e:
            return {
                "connected": False,
                "error": str(e),
                "hint": "Is Ollama running? Start it with: ollama serve",
            }
    
    def list_models(self) -> List[str]:
        """List available Ollama models."""
        try:
            import ollama as ollama_client
            
            models_response = ollama_client.list()
            
            if hasattr(models_response, 'models'):
                return [m.model for m in models_response.models]
            elif isinstance(models_response, dict):
                return [m.get("name", "") for m in models_response.get("models", [])]
            return []
            
        except Exception:
            return []
    
    def is_model_available(self, model_name: str) -> bool:
        """Check if a specific model is available."""
        available = self.list_models()
        return any(model_name in m for m in available if m)


def get_ollama_provider(model_name: str, **kwargs) -> OllamaProvider:
    """
    Convenience factory for Ollama provider.
    
    Args:
        model_name: The Ollama model name
        **kwargs: Additional configuration options
        
    Returns:
        Configured OllamaProvider instance
    """
    config = {
        "model": model_name,
        **kwargs
    }
    return OllamaProvider(config)
