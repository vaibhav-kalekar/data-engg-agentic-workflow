"""
hitl/approval_node.py
─────────────────────
Human-in-the-Loop approval gate.
Self-registers via the @registry.agent decorator.
"""

from rich.table import Table
from rich.panel import Panel

from agents.registry import registry
from agents.base import AgentType
from graph.state import AgentState


@registry.agent(
    name="human_approval",
    agent_type=AgentType.HITL,
    description="HITL gate for human review of cleaning plans with data quality warnings",
    requires_llm=False,
    category="hitl",
    tags=["hitl", "approval", "human-in-the-loop", "data-quality"],
)
def human_approval(state: AgentState) -> AgentState:
    """
    Human-in-the-Loop approval gate.
    
    In interactive mode:
    - LangGraph interrupts before this node
    - main.py handles the UI and updates state
    - This node just logs and continues
    
    In non-interactive mode:
    - Auto-approves the plan
    
    Shows data quality warnings from the profiler to help users
    make informed decisions.
    """
    from rich.console import Console
    console = Console()
    console.rule("[bold yellow]NODE 3 — HUMAN APPROVAL GATE[/bold yellow]")
    
    plan = state.get("cleaning_plan", []) or []
    profile = state.get("data_profile", {})
    
    # Display data quality warnings if present
    quality_issues = profile.get("data_quality_issues", [])
    if quality_issues:
        errors = [i for i in quality_issues if i.get("severity") == "error"]
        warnings = [i for i in quality_issues if i.get("severity") == "warning"]
        
        if errors:
            console.print(Panel(
                f"[bold red]⚠ {len(errors)} Critical data quality issue(s) detected![/bold red]\n\n"
                f"The data has issues that may cause the cleaning pipeline to fail:\n" +
                "\n".join([f"  • {e['description']}" for e in errors[:3]]) +
                ("\n  ... and more" if len(errors) > 3 else "") +
                "\n\n[yellow]Review the cleaning plan carefully. You may want to fix these issues first.[/yellow]",
                title="[bold red]🚨 Data Quality Issues[/bold red]",
                border_style="red"
            ))
        elif warnings:
            console.print(Panel(
                f"[yellow]⚠ {len(warnings)} data quality warning(s) detected[/yellow]\n\n" +
                "\n".join([f"  • {w['description']}" for w in warnings[:3]]) +
                ("\n  ... and more" if len(warnings) > 3 else ""),
                title="[bold yellow]⚠️ Data Quality Warnings[/bold yellow]",
                border_style="yellow"
            ))
    
    # Display the plan nicely
    table = Table(title="Proposed Cleaning Plan", show_lines=True, min_width=60)
    table.add_column("#",    style="dim", width=4)
    table.add_column("Step", style="white")
    for i, step in enumerate(plan, 1):
        table.add_row(str(i), step)
    console.print(table)
    
    # Show recommendations based on data quality
    if quality_issues:
        console.print("\n[dim]Recommendations based on data quality analysis:[/dim]")
        for issue in quality_issues[:3]:
            console.print(f"  [dim]• {issue['suggestion']}[/dim]")
    
    # If running in automated mode (no interrupt), auto-approve
    if state.get("hitl_approved") is None:
        console.print("  [yellow]⚡ Auto-approving plan (non-interactive mode)[/yellow]")
        return {**state, "hitl_approved": True, "plan_presented": True}
    
    # If state was set externally (post-interrupt resume), just log and continue
    approved = state.get("hitl_approved", True)
    feedback = state.get("hitl_feedback", "")
    
    if approved:
        console.print("  [green]✔ Plan approved by human — proceeding to code generation[/green]")
    else:
        console.print(f"  [red]✗ Plan rejected — feedback: {feedback}[/red]")
        console.print("  [yellow]↩ Looping back to re-plan with feedback …[/yellow]")
    
    return {**state, "plan_presented": True}
