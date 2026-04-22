"""
agents/planner.py
─────────────────
Ollama-powered cleaning plan generator.
Uses new LLM provider abstraction.
"""

import json
import re
from langchain_core.messages import HumanMessage, SystemMessage
from rich.panel import Panel

from agents.registry import registry
from agents.base import AgentType
from graph.state import AgentState


SYSTEM_PROMPT = """You are a data engineering expert specialising in data quality.
Analyse the data profile and user preferences, then output a JSON cleaning plan.

You MUST respond with ONLY valid JSON in this exact format:
{
  "steps": [
    "Step 1: <specific action with column names>",
    "Step 2: <specific action>",
    ...
  ]
}

Rules:
- Be specific: always name the column(s) affected.
- Order: deduplicate first, type-cast second, impute third, validate last.
- Include 5-10 steps. No prose outside the JSON object.
"""


@registry.agent(
    name="plan",
    agent_type=AgentType.PLANNER,
    description="Generates cleaning plans using LLM based on data profile and user preferences",
    requires_llm=True,
    category="generation",
    tags=["llm", "planning", "ollama"],
)
def plan_cleaning(state: AgentState) -> AgentState:
    """
    Generate a cleaning plan using the configured LLM provider.
    
    Uses the new LLM abstraction layer for provider-agnostic generation.
    Supports HITL feedback for re-planning.
    """
    from rich.console import Console
    from llm import get_provider
    
    console = Console()
    console.rule("[bold cyan]NODE 2 — CLEANING PLANNER[/bold cyan]")
    
    # Get LLM provider using new abstraction
    provider = get_provider(model_type="reasoning")
    console.print(f"  🤖 Model: [green]{provider.config.get('model', 'unknown')}[/green]")
    
    profile     = state["data_profile"]
    preferences = state["user_preferences"]
    feedback    = state.get("hitl_feedback", "")
    
    feedback_section = ""
    if feedback:
        feedback_section = f"\n\nHUMAN REVIEWER FEEDBACK (incorporate this):\n{feedback}"
    
    human_prompt = f"""
DATA PROFILE:
{json.dumps(profile, indent=2)}

USER PREFERENCES:
{json.dumps(preferences, indent=2)}
{feedback_section}

Respond with ONLY the JSON object containing the steps array.
"""
    
    console.print("  ⏳ Generating plan via LLM …")
    
    # Use new provider interface
    response = provider.generate(
        prompt=human_prompt,
        system_prompt=SYSTEM_PROMPT,
    )
    
    cleaning_plan = _extract_steps(response.content)
    
    # Display plan in a Rich panel
    plan_text = "\n".join(f"  {step}" for step in cleaning_plan)
    console.print(Panel(plan_text, title="[bold green]Cleaning Plan[/bold green]",
                        border_style="green"))
    
    return {
        **state,
        "cleaning_plan":  cleaning_plan,
        "plan_presented": False,
        "ollama_model":   provider.config.get('model', 'unknown'),
    }


def _extract_steps(raw: str) -> list:
    """
    Robust extraction of the steps list from raw LLM output.
    Tries JSON parse first, then regex fallback.
    """
    # Strip markdown fences
    cleaned = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`").strip()
    
    # Strategy 1: direct JSON parse
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict) and "steps" in parsed:
            return parsed["steps"]
        if isinstance(parsed, list):
            return parsed
    except json.JSONDecodeError:
        pass
    
    # Strategy 2: find JSON object anywhere in the string
    match = re.search(r'\{.*"steps"\s*:\s*\[.*?\]\s*\}', cleaned, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group())
            return parsed.get("steps", [])
        except json.JSONDecodeError:
            pass
    
    # Strategy 3: extract quoted strings that look like steps
    steps = re.findall(r'"(Step\s*\d+[^"]+)"', cleaned)
    if steps:
        return steps
    
    # Strategy 4: extract any numbered lines
    steps = re.findall(r'\d+\.\s+(.+)', cleaned)
    if steps:
        return [f"Step {i+1}: {s}" for i, s in enumerate(steps)]
    
    raise ValueError(f"Could not extract steps from LLM response:\n{raw[:500]}")
