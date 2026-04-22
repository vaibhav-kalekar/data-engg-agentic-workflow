"""
agents/base/types.py
────────────────────
Type definitions and data classes for agents.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List
from enum import Enum


class AgentType(Enum):
    """Categories of agents in the pipeline."""
    PROFILER = "profiler"
    PLANNER = "planner"
    CODE_GENERATOR = "code_generator"
    EXECUTOR = "executor"
    VALIDATOR = "validator"
    REPORTER = "reporter"
    HITL = "hitl"
    CUSTOM = "custom"


@dataclass
class AgentMetadata:
    """Metadata describing an agent's capabilities."""
    name: str
    agent_type: AgentType
    description: str = ""
    version: str = "1.0.0"
    requires_llm: bool = False
    category: str = "processing"  # analysis, generation, validation, etc.
    tags: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert metadata to dictionary."""
        return {
            "name": self.name,
            "agent_type": self.agent_type.value,
            "description": self.description,
            "version": self.version,
            "requires_llm": self.requires_llm,
            "category": self.category,
            "tags": self.tags,
        }


@dataclass
class AgentConfig:
    """Configuration for agent execution."""
    timeout: Optional[int] = None
    max_retries: int = 3
    retry_delay: float = 1.0
    log_level: str = "info"
    enable_metrics: bool = True
    custom_settings: Dict[str, Any] = field(default_factory=dict)
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get a configuration value."""
        return self.custom_settings.get(key, default)
    
    def set(self, key: str, value: Any) -> None:
        """Set a configuration value."""
        self.custom_settings[key] = value


@dataclass
class AgentResult:
    """Standardized result from agent execution."""
    success: bool
    state_updates: Dict[str, Any]
    metadata: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    execution_time_ms: Optional[float] = None
    
    @classmethod
    def success_result(cls, updates: Dict[str, Any], **metadata) -> "AgentResult":
        """Create a successful result."""
        return cls(
            success=True,
            state_updates=updates,
            metadata=metadata
        )
    
    @classmethod
    def error_result(cls, error: str, **metadata) -> "AgentResult":
        """Create an error result."""
        return cls(
            success=False,
            state_updates={},
            error=error,
            metadata=metadata
        )
