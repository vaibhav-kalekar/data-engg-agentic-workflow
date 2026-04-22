"""
agents/__init__.py
──────────────────
Auto-import and register all agent modules.
This ensures agents self-register when the package is imported.

Usage:
    from agents import registry
    from agents import profile_data  # Individual agents still accessible
    
    # Get registered agents
    agent_names = registry.list_agents()
    profile_callable = registry.get_callable("profile")
"""

# Import the registry
from agents.registry import AgentRegistry, registry, RegisteredAgent

# Import base classes for creating new agents
from agents.base import (
    BaseAgent,
    LLMAgent,
    AgentConfig,
    AgentType,
    AgentMetadata,
    AgentResult,
)

# Import all agent modules to trigger registration
# These imports will register the agents via the @registry.agent decorator
try:
    from agents import profiler
    from agents import planner
    from agents import code_generator
    from agents import executor
    from agents import validator
    from agents import reporter
except ImportError as e:
    # Log but don't fail - some agents may not be fully implemented yet
    import warnings
    warnings.warn(f"Some agents could not be imported: {e}")

# Import HITL components
try:
    from hitl import approval_node
except ImportError:
    pass

# Re-export agent functions for backward compatibility
# These will be None if imports failed, but that's ok
profile_data = registry.get_callable("profile") if registry.has_agent("profile") else None
plan_cleaning = registry.get_callable("plan") if registry.has_agent("plan") else None
generate_code = registry.get_callable("generate_code") if registry.has_agent("generate_code") else None
execute_code = registry.get_callable("execute") if registry.has_agent("execute") else None
validate_results = registry.get_callable("validate") if registry.has_agent("validate") else None
generate_report = registry.get_callable("report") if registry.has_agent("report") else None
human_approval = registry.get_callable("human_approval") if registry.has_agent("human_approval") else None

__all__ = [
    # Registry
    "AgentRegistry",
    "registry",
    "RegisteredAgent",
    
    # Base classes
    "BaseAgent",
    "LLMAgent", 
    "AgentConfig",
    "AgentType",
    "AgentMetadata",
    "AgentResult",
    
    # Agent callables (may be None if not registered)
    "profile_data",
    "plan_cleaning",
    "generate_code",
    "execute_code",
    "validate_results",
    "generate_report",
    "human_approval",
]
