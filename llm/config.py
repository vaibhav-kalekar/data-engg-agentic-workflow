"""
llm/config.py
─────────────
Configuration management for LLM providers.
Supports YAML configuration files with environment variable substitution.
Environment variables override config file values.
"""

import os
import yaml
from typing import Dict, Any, Optional
from pathlib import Path

from llm.factory import LLMFactory, get_provider


DEFAULT_CONFIG_PATHS = [
    Path("config/llm.yaml"),
    Path("config/llm.yml"),
    Path("~/.config/data_cleaning_agent/llm.yaml").expanduser(),
]

DEFAULT_CONFIG = {
    "default_provider": "ollama",
    "providers": {
        "ollama": {
            "base_url": "http://localhost:11434",
            "models": {
                "reasoning": "llama3.2:latest",
                "code": "llama3.2:latest",
                "report": "llama3.2:latest",
                "default": "llama3.2:latest",
            },
            "settings": {
                "temperature": 0.0,
                "num_ctx": 8192,
                "keep_alive": 120,
            },
        },
    },
}


def _substitute_env_vars(value: Any) -> Any:
    """
    Recursively substitute environment variables in config values.
    Supports ${VAR} and ${VAR:-default} syntax.
    """
    if isinstance(value, str):
        if value.startswith("${") and value.endswith("}"):
            # Extract variable name and optional default
            inner = value[2:-1]
            if ":-" in inner:
                var_name, default = inner.split(":-", 1)
                return os.getenv(var_name, default)
            else:
                return os.getenv(inner, value)
        return value
    elif isinstance(value, dict):
        return {k: _substitute_env_vars(v) for k, v in value.items()}
    elif isinstance(value, list):
        return [_substitute_env_vars(v) for v in value]
    return value


def _apply_env_overrides(config: Dict[str, Any]) -> Dict[str, Any]:
    """Apply environment variable overrides to config."""
    # Override default provider
    if "OLLAMA_MODEL" in os.environ:
        config["providers"]["ollama"]["models"]["reasoning"] = os.environ["OLLAMA_MODEL"]
        config["providers"]["ollama"]["models"]["report"] = os.environ["OLLAMA_MODEL"]
    
    if "OLLAMA_CODE_MODEL" in os.environ:
        config["providers"]["ollama"]["models"]["code"] = os.environ["OLLAMA_CODE_MODEL"]
    
    if "OLLAMA_BASE_URL" in os.environ:
        config["providers"]["ollama"]["base_url"] = os.environ["OLLAMA_BASE_URL"]
    
    return config


def load_llm_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """
    Load LLM configuration from YAML file.
    
    Args:
        config_path: Path to config file. If None, searches default locations.
        
    Returns:
        Configuration dictionary with environment substitution applied.
        
    Raises:
        FileNotFoundError: If config file not found and no defaults available.
    """
    config = DEFAULT_CONFIG.copy()
    
    # Try to load from file
    paths_to_try = [config_path] if config_path else DEFAULT_CONFIG_PATHS
    
    for path in paths_to_try:
        if path and path.exists():
            with open(path, 'r') as f:
                file_config = yaml.safe_load(f)
                if file_config:
                    # Merge with defaults
                    config = _deep_merge(config, file_config)
            break
    
    # Apply environment variable substitution
    config = _substitute_env_vars(config)
    
    # Apply environment overrides (env vars take precedence)
    config = _apply_env_overrides(config)
    
    return config


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Deep merge two dictionaries."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def save_default_config(path: Path = Path("config/llm.yaml")) -> None:
    """Save the default configuration to a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        yaml.dump(DEFAULT_CONFIG, f, default_flow_style=False, sort_keys=False)


# Re-export for convenience
__all__ = [
    "load_llm_config",
    "save_default_config",
    "get_provider",
    "LLMFactory",
]
