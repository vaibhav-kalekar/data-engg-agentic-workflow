"""
agents/base/agent.py
────────────────────
Abstract base classes for agent implementations.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from dataclasses import dataclass
import time

from rich.console import Console
from langgraph.graph import StateGraph

from agents.base.types import AgentType, AgentMetadata, AgentConfig, AgentResult
from agents.base.mixins import LoggingMixin, ValidationMixin
from graph.state import AgentState


@dataclass
class AgentContext:
    """Context passed to agents during execution."""
    config: AgentConfig
    metadata: AgentMetadata
    state: AgentState
    
    @classmethod
    def from_state(cls, state: AgentState, metadata: AgentMetadata, 
                   config: Optional[AgentConfig] = None) -> "AgentContext":
        """Create context from state."""
        return cls(
            config=config or AgentConfig(),
            metadata=metadata,
            state=state
        )


class BaseAgent(ABC, LoggingMixin, ValidationMixin):
    """
    Abstract base class for all agents.
    
    Provides standardized execution flow, logging, and error handling.
    All agents must implement the `execute` method.
    """
    
    def __init__(self, metadata: AgentMetadata, config: Optional[AgentConfig] = None):
        """
        Initialize the agent.
        
        Args:
            metadata: Agent metadata (name, type, etc.)
            config: Optional agent configuration
        """
        super().__init__()
        self.metadata = metadata
        self.config = config or AgentConfig()
        self._execution_count = 0
    
    @property
    def name(self) -> str:
        """Get agent name."""
        return self.metadata.name
    
    @property
    def agent_type(self) -> AgentType:
        """Get agent type."""
        return self.metadata.agent_type
    
    def __call__(self, state: AgentState) -> AgentState:
        """
        Make agent callable for LangGraph compatibility.
        Wraps execute() with standard lifecycle hooks.
        """
        return self.run(state)
    
    def run(self, state: AgentState) -> AgentState:
        """
        Execute the agent with full lifecycle management.
        
        Args:
            state: Current pipeline state
            
        Returns:
            Updated state dictionary
        """
        start_time = time.time()
        self._execution_count += 1
        
        try:
            # Pre-execution hook
            self._before_execution(state)
            
            # Execute agent logic
            result = self.execute(state)
            
            # Post-execution hook
            execution_time = (time.time() - start_time) * 1000
            self._after_execution(state, result, execution_time)
            
            # Merge state updates
            if isinstance(result, AgentResult):
                updates = result.state_updates if result.success else {}
            elif isinstance(result, dict):
                updates = result
            else:
                updates = {}
            
            return {**state, **updates}
            
        except Exception as e:
            execution_time = (time.time() - start_time) * 1000
            self._handle_error(state, e, execution_time)
            raise
    
    @abstractmethod
    def execute(self, state: AgentState) -> AgentResult:
        """
        Execute the agent's core logic.
        
        Args:
            state: Current pipeline state
            
        Returns:
            AgentResult with state updates
        """
        pass
    
    def _before_execution(self, state: AgentState) -> None:
        """Hook called before execution. Override for custom behavior."""
        self.log_header(f"NODE — {self.name.upper()}")
    
    def _after_execution(self, state: AgentState, result: AgentResult, 
                        execution_time_ms: float) -> None:
        """Hook called after successful execution."""
        if self.config.enable_metrics:
            self.log_info(f"Execution completed in {execution_time_ms:.1f}ms")
    
    def _handle_error(self, state: AgentState, error: Exception, 
                     execution_time_ms: float) -> None:
        """Handle execution errors."""
        self.log_error(f"Execution failed after {execution_time_ms:.1f}ms: {str(error)}")
    
    def get_context(self, state: AgentState) -> AgentContext:
        """Create an agent context from state."""
        return AgentContext.from_state(state, self.metadata, self.config)


class LLMAgent(BaseAgent):
    """
    Base class for agents that use LLM capabilities.
    
    Extends BaseAgent with LLM provider integration.
    """
    
    def __init__(self, metadata: AgentMetadata, config: Optional[AgentConfig] = None,
                 llm_config_key: str = "reasoning"):
        """
        Initialize LLM agent.
        
        Args:
            metadata: Agent metadata
            config: Agent configuration
            llm_config_key: Key for LLM model type ("reasoning", "code", "report")
        """
        super().__init__(metadata, config)
        self._llm_config_key = llm_config_key
        self._llm_provider = None
    
    def _get_llm_provider(self):
        """Get or create LLM provider."""
        if self._llm_provider is None:
            from llm import get_provider
            self._llm_provider = get_provider(model_type=self._llm_config_key)
        return self._llm_provider
    
    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """
        Generate text using the LLM provider.
        
        Args:
            prompt: The user prompt
            system_prompt: Optional system prompt
            
        Returns:
            Generated text
        """
        provider = self._get_llm_provider()
        response = provider.generate(prompt, system_prompt)
        return response.content
    
    def execute(self, state: AgentState) -> AgentResult:
        """
        Execute LLM-based agent logic.
        Must be implemented by subclasses.
        """
        raise NotImplementedError("LLM agents must implement execute()")


class FunctionalAgent:
    """
    Wrapper for functional-style agents (backward compatibility).
    
    Allows existing function-based agents to work with the new
    class-based system.
    """
    
    def __init__(self, func, metadata: AgentMetadata, 
                 config: Optional[AgentConfig] = None):
        self.func = func
        self.metadata = metadata
        self.config = config or AgentConfig()
        self.console = Console()
    
    def __call__(self, state: AgentState) -> AgentState:
        """Call the wrapped function."""
        return self.func(state)
    
    @property
    def name(self) -> str:
        return self.metadata.name
    
    @property
    def agent_type(self) -> AgentType:
        return self.metadata.agent_type
