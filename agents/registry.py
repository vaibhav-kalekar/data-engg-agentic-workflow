"""
agents/registry.py
──────────────────
Plugin-based agent registry for automatic agent discovery.
Agents self-register using the @registry.agent decorator.
"""

from typing import Dict, Callable, Optional, List, Type, Any
from dataclasses import dataclass, field
from functools import wraps

from agents.base.types import AgentMetadata, AgentType
from graph.state import AgentState


@dataclass
class RegisteredAgent:
    """A registered agent with its metadata and callable."""
    name: str
    metadata: AgentMetadata
    callable: Callable[[AgentState], AgentState]
    conditional_edges: Optional[Dict[str, str]] = field(default_factory=dict)
    
    def __call__(self, state: AgentState) -> AgentState:
        """Execute the agent."""
        return self.callable(state)


class AgentRegistry:
    """
    Central registry for agent nodes.
    
    Agents self-register using the @registry.agent decorator.
    The registry is then used by the graph builder to construct
    the pipeline dynamically.
    
    Example:
        @registry.agent(
            name="profile",
            agent_type=AgentType.PROFILER,
            description="Profiles data using pandas",
            requires_llm=False
        )
        def profile_data(state: AgentState) -> AgentState:
            # ... implementation ...
            return state
    """
    
    _agents: Dict[str, RegisteredAgent] = {}
    _categories: Dict[str, List[str]] = {}
    
    @classmethod
    def agent(
        cls,
        name: Optional[str] = None,
        agent_type: Optional[AgentType] = None,
        description: str = "",
        requires_llm: bool = False,
        category: str = "processing",
        version: str = "1.0.0",
        tags: Optional[List[str]] = None,
        conditional_edges: Optional[Dict[str, str]] = None,
    ):
        """
        Decorator to register an agent.
        
        Args:
            name: Agent name (defaults to function name)
            agent_type: Type of agent from AgentType enum
            description: Human-readable description
            requires_llm: Whether this agent uses LLM capabilities
            category: Category for grouping (analysis, generation, validation, etc.)
            version: Agent version
            tags: Optional tags for filtering
            conditional_edges: Mapping of conditions to next nodes
            
        Returns:
            Decorator function
        """
        def decorator(func: Callable) -> Callable:
            agent_name = name or func.__name__
            
            metadata = AgentMetadata(
                name=agent_name,
                agent_type=agent_type or AgentType.CUSTOM,
                description=description,
                version=version,
                requires_llm=requires_llm,
                category=category,
                tags=tags or [],
            )
            
            # Store the registration
            cls._agents[agent_name] = RegisteredAgent(
                name=agent_name,
                metadata=metadata,
                callable=func,
                conditional_edges=conditional_edges or {},
            )
            
            # Track by category
            if category not in cls._categories:
                cls._categories[category] = []
            if agent_name not in cls._categories[category]:
                cls._categories[category].append(agent_name)
            
            # Preserve the original function
            @wraps(func)
            def wrapper(*args, **kwargs):
                return func(*args, **kwargs)
            
            # Attach metadata to the function for introspection
            wrapper._agent_metadata = metadata
            wrapper._agent_name = agent_name
            
            return wrapper
        return decorator
    
    @classmethod
    def get_agent(cls, name: str) -> RegisteredAgent:
        """
        Get a registered agent by name.
        
        Args:
            name: Agent name
            
        Returns:
            RegisteredAgent instance
            
        Raises:
            KeyError: If agent not found
        """
        if name not in cls._agents:
            available = list(cls._agents.keys())
            raise KeyError(f"Agent '{name}' not found. Available: {available}")
        return cls._agents[name]
    
    @classmethod
    def get_callable(cls, name: str) -> Callable[[AgentState], AgentState]:
        """Get just the callable function for an agent."""
        return cls.get_agent(name).callable
    
    @classmethod
    def get_metadata(cls, name: str) -> AgentMetadata:
        """Get metadata for an agent."""
        return cls.get_agent(name).metadata
    
    @classmethod
    def list_agents(cls, category: Optional[str] = None) -> List[str]:
        """
        List registered agent names.
        
        Args:
            category: Optional category filter
            
        Returns:
            List of agent names
        """
        if category:
            return cls._categories.get(category, [])
        return list(cls._agents.keys())
    
    @classmethod
    def list_by_type(cls, agent_type: AgentType) -> List[str]:
        """List agents of a specific type."""
        return [
            name for name, agent in cls._agents.items()
            if agent.metadata.agent_type == agent_type
        ]
    
    @classmethod
    def get_all_metadata(cls) -> Dict[str, Dict[str, Any]]:
        """Get metadata for all registered agents."""
        return {
            name: agent.metadata.to_dict()
            for name, agent in cls._agents.items()
        }
    
    @classmethod
    def has_agent(cls, name: str) -> bool:
        """Check if an agent is registered."""
        return name in cls._agents
    
    @classmethod
    def clear(cls) -> None:
        """Clear all registrations (useful for testing)."""
        cls._agents.clear()
        cls._categories.clear()
    
    @classmethod
    def get_categories(cls) -> List[str]:
        """Get all registered categories."""
        return list(cls._categories.keys())
    
    @classmethod
    def get_conditional_edges(cls, name: str) -> Optional[Dict[str, str]]:
        """Get conditional edges for an agent."""
        agent = cls.get_agent(name)
        return agent.conditional_edges if agent.conditional_edges else None


# Create a module-level registry instance for convenience
registry = AgentRegistry()


# Convenience exports
__all__ = [
    "AgentRegistry",
    "registry",
    "RegisteredAgent",
]
