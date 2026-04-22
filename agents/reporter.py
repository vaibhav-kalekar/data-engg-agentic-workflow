"""
agents/reporter.py
──────────────────
Report generation agent using LLM.
Uses new LLM provider abstraction.
"""

import json
from rich.markdown import Markdown

from agents.registry import registry
from agents.base import AgentType
from graph.state import AgentState


REPORT_SYSTEM_PROMPT = """You are a data quality analyst writing a concise report for a business user.
Summarise what the data cleaning pipeline did in plain English using Markdown.
Include: what issues were found, what was fixed, before/after row counts, and overall status.
Keep it under 350 words. Use headers, bullets, and a small summary table.
Do NOT wrap your response in backticks.
"""


@registry.agent(
    name="report",
    agent_type=AgentType.REPORTER,
    description="Generates human-readable Markdown reports using LLM",
    requires_llm=True,
    category="generation",
    tags=["llm", "reporting", "markdown"],
)
def generate_report(state: AgentState) -> AgentState:
    """
    Generate a final Markdown report using the configured LLM provider.
    
    Summarizes the cleaning process, validation results, and user preferences.
    """
    from rich.console import Console
    from llm import get_provider
    
    console = Console()
    console.rule("[bold cyan]NODE 7 — REPORTER[/bold cyan]")
    
    # Get LLM provider for reporting
    provider = get_provider(model_type="report")
    console.print(f"  🤖 Model: [green]{provider.config.get('model', 'unknown')}[/green]")
    
    human_prompt = f"""
CLEANING PLAN EXECUTED:
{json.dumps(state["cleaning_plan"], indent=2)}

VALIDATION REPORT:
{json.dumps(state["validation_report"], indent=2)}

USER PREFERENCES APPLIED:
{json.dumps(state["user_preferences"], indent=2)}

LOCAL MODEL USED: {state.get("ollama_model", "unknown")}

Write the final data cleaning report now.
"""
    
    console.print("  ⏳ Generating report …")
    
    # Use new provider interface
    response = provider.generate(
        prompt=human_prompt,
        system_prompt=REPORT_SYSTEM_PROMPT,
    )
    
    report = response.content.strip()
    
    console.print("\n")
    console.print(Markdown(report))
    
    return {**state, "final_report": report}
