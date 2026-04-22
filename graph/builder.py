"""
graph/builder.py
────────────────
LangGraph StateGraph builder with registry-based agent discovery.

The graph is now built dynamically from registered agents,
making it easy to add, remove, or reorder nodes without
modifying the builder code.
"""

from typing import Dict, Callable, Optional, List, Any
from dataclasses import dataclass
from langgraph.graph import StateGraph, END

from graph.state import AgentState
from agents.registry import registry, AgentRegistry

# Configuration
MAX_RETRIES = 3
CHECKPOINT_DB = "checkpoints.db"


@dataclass
class PipelineConfig:
    """Configuration for pipeline construction."""
    nodes: List[str] = None
    entry_point: str = "profile"
    interactive: bool = True
    max_retries: int = 3
    
    def __post_init__(self):
        if self.nodes is None:
            # Default pipeline order
            self.nodes = [
                "profile",
                "plan", 
                "human_approval",
                "generate_code",
                "execute",
                "validate",
                "report",
            ]


def _default_hitl_gate(state: AgentState) -> str:
    """Default HITL gate logic."""
    if state.get("hitl_approved", True):
        return "generate_code"
    return "replan"


def _default_retry_or_validate(state: AgentState) -> str:
    """Default retry logic after execution."""
    if not state.get("execution_success", False):
        if state.get("retry_count", 0) < MAX_RETRIES:
            return "retry"
        return "report"
    return "validate"


def _default_validation_gate(state: AgentState) -> str:
    """Default validation gate logic."""
    if state.get("validation_passed", False):
        return "report"
    if state.get("retry_count", 0) < MAX_RETRIES:
        return "retry"
    return "report"


# Conditional edge configurations
CONDITIONAL_EDGES = {
    "human_approval": {
        "function": _default_hitl_gate,
        "mappings": {
            "generate_code": "generate_code",
            "replan": "plan",
        }
    },
    "execute": {
        "function": _default_retry_or_validate,
        "mappings": {
            "retry": "generate_code",
            "validate": "validate",
            "report": "report",
        }
    },
    "validate": {
        "function": _default_validation_gate,
        "mappings": {
            "retry": "generate_code",
            "report": "report",
        }
    },
}


def _validate_agent_chain(nodes: List[str]) -> None:
    """Validate that all nodes in the chain are registered."""
    missing = [node for node in nodes if not registry.has_agent(node)]
    if missing:
        available = registry.list_agents()
        raise ValueError(
            f"Unknown agents in pipeline: {missing}. "
            f"Available agents: {available}"
        )


def build_graph(
    interactive: bool = True, 
    checkpointer=None,
    pipeline_config: Optional[PipelineConfig] = None,
) -> StateGraph:
    """
    Build and compile the LangGraph pipeline from registered agents.
    
    Args:
        interactive: If True, compile with HITL interrupt points
        checkpointer: SqliteSaver or compatible checkpointer instance
        pipeline_config: Optional custom pipeline configuration
        
    Returns:
        Compiled StateGraph ready for execution
        
    Example:
        # Build default pipeline
        app = build_graph(interactive=True, checkpointer=checkpointer)
        
        # Build custom pipeline
        config = PipelineConfig(
            nodes=["profile", "custom_agent", "validate", "report"],
            entry_point="profile"
        )
        app = build_graph(pipeline_config=config)
    """
    config = pipeline_config or PipelineConfig(interactive=interactive)
    
    # Validate all agents exist
    _validate_agent_chain(config.nodes)
    
    # Create graph
    graph = StateGraph(AgentState)
    
    # Register all nodes from registry
    for node_name in config.nodes:
        agent = registry.get_callable(node_name)
        graph.add_node(node_name, agent)
    
    # Set entry point
    graph.set_entry_point(config.entry_point)
    
    # Build edges
    _build_edges(graph, config.nodes)
    
    # Add final edge to END
    if config.nodes:
        graph.add_edge(config.nodes[-1], END)
    
    # Compile with checkpointer
    compile_kwargs = {"checkpointer": checkpointer}
    
    if interactive and "human_approval" in config.nodes:
        compile_kwargs["interrupt_before"] = ["human_approval"]
    
    return graph.compile(**compile_kwargs)


def _build_edges(graph: StateGraph, nodes: List[str]) -> None:
    """
    Build edges between nodes, handling conditional edges.
    
    Args:
        graph: The StateGraph being built
        nodes: Ordered list of node names
    """
    for i, node_name in enumerate(nodes):
        # Check if this node has conditional edges
        if node_name in CONDITIONAL_EDGES:
            edge_config = CONDITIONAL_EDGES[node_name]
            graph.add_conditional_edges(
                node_name,
                edge_config["function"],
                edge_config["mappings"]
            )
        elif i < len(nodes) - 1:
            # Simple edge to next node
            next_node = nodes[i + 1]
            graph.add_edge(node_name, next_node)


def build_custom_pipeline(
    agent_sequence: List[str],
    conditional_edges: Optional[Dict[str, Dict]] = None,
    **kwargs
) -> StateGraph:
    """
    Build a custom pipeline with explicit agent sequence.
    
    Args:
        agent_sequence: Ordered list of agent names to execute
        conditional_edges: Optional conditional edge configurations
        **kwargs: Additional arguments passed to build_graph
        
    Returns:
        Compiled StateGraph
        
    Example:
        # Simple linear pipeline
        app = build_custom_pipeline(["profile", "analyze", "report"])
        
        # Pipeline with branching
        app = build_custom_pipeline(
            ["profile", "decision", "process", "report"],
            conditional_edges={
                "decision": {
                    "function": lambda s: "process" if s.get("valid") else "report",
                    "mappings": {"process": "process", "report": "report"}
                }
            }
        )
    """
    config = PipelineConfig(
        nodes=agent_sequence,
        **kwargs
    )
    
    # Temporarily extend conditional edges if provided
    if conditional_edges:
        CONDITIONAL_EDGES.update(conditional_edges)
    
    try:
        return build_graph(pipeline_config=config)
    finally:
        # Restore original conditional edges
        if conditional_edges:
            for key in conditional_edges:
                CONDITIONAL_EDGES.pop(key, None)


def get_pipeline_info() -> Dict[str, Any]:
    """
    Get information about the current pipeline configuration.
    
    Returns:
        Dictionary with pipeline metadata
    """
    return {
        "default_nodes": PipelineConfig().nodes,
        "registered_agents": registry.get_all_metadata(),
        "conditional_edges": list(CONDITIONAL_EDGES.keys()),
        "max_retries": MAX_RETRIES,
        "checkpoint_db": CHECKPOINT_DB,
    }


# Backward compatibility - old build_graph signature still works
def build_graph_legacy(
    interactive: bool = True, 
    checkpointer=None
) -> StateGraph:
    """
    Legacy build_graph function for backward compatibility.
    Uses hardcoded agent imports.
    """
    # Import agents directly (old behavior)
    from agents.profiler import profile_data
    from agents.planner import plan_cleaning
    from agents.code_generator import generate_code
    from agents.executor import execute_code
    from agents.validator import validate_results
    from agents.reporter import generate_report
    from hitl.approval_node import human_approval
    
    graph = StateGraph(AgentState)
    
    # Register nodes (old way)
    graph.add_node("profile", profile_data)
    graph.add_node("plan", plan_cleaning)
    graph.add_node("human_approval", human_approval)
    graph.add_node("generate_code", generate_code)
    graph.add_node("execute", execute_code)
    graph.add_node("validate", validate_results)
    graph.add_node("report", generate_report)
    
    # Static edges
    graph.set_entry_point("profile")
    graph.add_edge("profile", "plan")
    graph.add_edge("plan", "human_approval")
    graph.add_edge("generate_code", "execute")
    graph.add_edge("report", END)
    
    # Conditional edges
    graph.add_conditional_edges(
        "human_approval",
        _default_hitl_gate,
        {"generate_code": "generate_code", "replan": "plan"},
    )
    graph.add_conditional_edges(
        "execute",
        _default_retry_or_validate,
        {"retry": "generate_code", "validate": "validate", "report": "report"},
    )
    graph.add_conditional_edges(
        "validate",
        _default_validation_gate,
        {"retry": "generate_code", "report": "report"},
    )
    
    # Compile
    compile_kwargs = {"checkpointer": checkpointer}
    if interactive:
        compile_kwargs["interrupt_before"] = ["human_approval"]
    
    return graph.compile(**compile_kwargs)
