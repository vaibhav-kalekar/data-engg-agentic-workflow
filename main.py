"""
main.py — Data Cleaning AI Agent (LangGraph + Ollama + HITL)
─────────────────────────────────────────────────────────────
Usage:
    python main.py                                  # interactive HITL mode
    python main.py --no-hitl                        # fully automated
    python main.py --filepath data/my_data.csv      # custom file
    python main.py --model mistral                  # different Ollama model
    python main.py --show-graph                     # print ASCII graph

Environment Variables:
    OLLAMA_MODEL        - Override reasoning/report model
    OLLAMA_CODE_MODEL   - Override code generation model
    OLLAMA_BASE_URL     - Override Ollama server URL
"""

import argparse
import json
import os
import uuid
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Prompt, Confirm

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver

# Import updated modules
from graph.builder import build_graph, CHECKPOINT_DB
from graph.state import AgentState
from llm import load_llm_config, get_provider
from llm.providers.base import ProviderType

console = Console()

# ── Default preferences ────────────────────────────────────────────────────
DEFAULT_PREFERENCES = {
    "missing_value_strategy": {
        "numeric":     "median",   # mean | median | mode | drop | zero
        "categorical": "mode",     # mode | drop | unknown
    },
    "outlier_strategy":    "clip",        # clip | remove | keep
    "duplicate_strategy":  "drop_first",  # drop_first | drop_last | keep
    "date_format":         "%Y-%m-%d",
    "standardise_text":    True,
    "fix_negative_values": True,
    "validate_email":      True,
    "target_dtypes": {
        "age":         "Int64",
        "quantity":    "Int64",
        "unit_price":  "float64",
        "total_price": "float64",
    },
}


def collect_preferences() -> dict:
    """Interactive terminal preference collection using Rich prompts."""
    console.rule("[bold yellow]⚙  USER PREFERENCE COLLECTION[/bold yellow]")
    console.print("  Press [dim]Enter[/dim] to accept defaults shown in brackets.\n")
    
    prefs = json.loads(json.dumps(DEFAULT_PREFERENCES))  # deep copy
    
    missing_num = Prompt.ask(
        "  Missing [bold]numeric[/bold] strategy",
        choices=["median", "mean", "mode", "drop", "zero"],
        default=prefs["missing_value_strategy"]["numeric"],
    )
    missing_cat = Prompt.ask(
        "  Missing [bold]categorical[/bold] strategy",
        choices=["mode", "drop", "unknown"],
        default=prefs["missing_value_strategy"]["categorical"],
    )
    outlier = Prompt.ask(
        "  Outlier strategy",
        choices=["clip", "remove", "keep"],
        default=prefs["outlier_strategy"],
    )
    dupes = Prompt.ask(
        "  Duplicate strategy",
        choices=["drop_first", "drop_last", "keep"],
        default=prefs["duplicate_strategy"],
    )
    
    prefs["missing_value_strategy"]["numeric"]     = missing_num
    prefs["missing_value_strategy"]["categorical"] = missing_cat
    prefs["outlier_strategy"]                      = outlier
    prefs["duplicate_strategy"]                    = dupes
    
    console.print(Panel(
        json.dumps(prefs, indent=2),
        title="[green]Preferences Locked In[/green]",
        border_style="green",
    ))
    return prefs


def check_llm_connection(config: dict = None) -> dict:
    """
    Check LLM provider connection using the new abstraction.
    
    Args:
        config: Optional config dict. If None, loads from default.
        
    Returns:
        Connection status dictionary
    """
    if config is None:
        config = load_llm_config()
    
    try:
        provider = get_provider(config, model_type="reasoning")
        return provider.check_health()
    except Exception as e:
        return {
            "connected": False,
            "error": str(e),
            "hint": "Check your configuration and ensure Ollama is running",
        }


def handle_hitl_interrupt(app, state: dict, config: RunnableConfig) -> dict:
    """
    Called when LangGraph hits the interrupt_before=["human_approval"] point.
    Shows the cleaning plan and collects human approval via terminal prompts.
    Returns updated state with hitl_approved and optional hitl_feedback.
    """
    console.rule("[bold yellow]🧑  HUMAN REVIEW REQUIRED[/bold yellow]")
    
    plan = state.get("cleaning_plan", [])
    
    # Display plan
    table = Table(title="Proposed Cleaning Plan — Please Review",
                  show_lines=True, min_width=70)
    table.add_column("#",    style="dim", width=4)
    table.add_column("Step", style="white")
    for i, step in enumerate(plan, 1):
        table.add_row(str(i), step)
    console.print(table)
    
    approved = Confirm.ask("\n  [bold]Approve this cleaning plan?[/bold]", default=True)
    
    feedback = ""
    if not approved:
        feedback = Prompt.ask(
            "  Describe what to change (your feedback will be sent to the AI)"
        )
        console.print(f"  [yellow]↩ Will re-plan with your feedback …[/yellow]")
    else:
        console.print("  [green]✔ Plan approved — continuing to code generation …[/green]")
    
    # Inject decision back into the graph's checkpoint state
    app.update_state(
        config,
        {
            "hitl_approved":  approved,
            "hitl_feedback":  feedback,
            "plan_presented": True,
        },
    )
    
    # Resume the graph from the checkpoint
    final_state = app.invoke(None, config)
    return final_state


def print_final_summary(final_state: dict) -> None:
    """Print final pipeline summary."""
    vr = final_state.get("validation_report", {})
    table = Table(title="Pipeline Complete", show_lines=True, min_width=50)
    table.add_column("Metric", style="cyan")
    table.add_column("Value",  style="white")
    table.add_row("Raw rows",
                  str(vr.get("raw_shape", {}).get("rows", "?")))
    table.add_row("Cleaned rows",
                  str(vr.get("cleaned_shape", {}).get("rows", "?")))
    table.add_row("Row retention",
                  f"{vr.get('row_retention_pct', '?')}%")
    table.add_row("Remaining duplicates",
                  str(vr.get("remaining_duplicates", "?")))
    status = "✅ PASSED" if final_state.get("validation_passed") else "⚠  ISSUES FOUND"
    table.add_row("Validation status", status)
    table.add_row("Output file",       "data/cleaned_sales_data.csv")
    table.add_row("Ollama model",      final_state.get("ollama_model", "?"))
    console.print(table)


def main():
    parser = argparse.ArgumentParser(
        description="Data Cleaning AI Agent — LangGraph + Ollama"
    )
    parser.add_argument("--filepath",    default="data/dirty_sales_data.csv")
    parser.add_argument("--model",       default=None,
                        help="Override Ollama model (e.g. mistral, codellama)")
    parser.add_argument("--no-hitl",     action="store_true",
                        help="Skip human approval (fully automated)")
    parser.add_argument("--no-prefs",    action="store_true",
                        help="Use default preferences without prompting")
    parser.add_argument("--show-graph",  action="store_true")
    parser.add_argument("--list-agents", action="store_true",
                        help="List all registered agents and exit")
    args = parser.parse_args()
    
    # ── List registered agents if requested ────────────────────────────────
    if args.list_agents:
        from agents.registry import registry
        console.rule("[bold]Registered Agents[/bold]")
        for name in registry.list_agents():
            metadata = registry.get_metadata(name)
            console.print(f"  • {name}: {metadata.description}")
        return
    
    # ── Override model via CLI ────────────────────────────────────────────
    if args.model:
        os.environ["OLLAMA_MODEL"]      = args.model
        os.environ["OLLAMA_CODE_MODEL"] = args.model
    
    # ── Load configuration ─────────────────────────────────────────────────
    llm_config = load_llm_config()
    
    # ── Check LLM provider is running ────────────────────────────────────
    console.rule("[bold]🔍 Checking LLM Connection[/bold]")
    status = check_llm_connection(llm_config)
    
    if not status["connected"]:
        console.print(Panel(
            f"[red]Cannot connect to LLM provider![/red]\n\n"
            f"Error: {status.get('error')}\n\n"
            f"Hint: {status.get('hint')}\n\n"
            f"For Ollama:\n"
            f"  Install: [link=https://ollama.com]https://ollama.com[/link]\n"
            f"  Pull model: [bold]ollama pull {llm_config['providers']['ollama']['models']['reasoning']}[/bold]\n"
            f"  Start server: [bold]ollama serve[/bold]",
            title="[red]Connection Failed[/red]",
            border_style="red",
        ))
        raise SystemExit(1)
    
    console.print(f"  [green]✔ LLM provider connected[/green]")
    console.print(f"  Available models: {status.get('available_models', [])}")
    
    if not status.get("model_ready"):
        model_name = llm_config['providers']['ollama']['models']['reasoning']
        console.print(Panel(
            f"[yellow]Model '{model_name}' not found locally.[/yellow]\n\n"
            f"Pull it with:\n  [bold]ollama pull {model_name}[/bold]",
            border_style="yellow",
        ))
        raise SystemExit(1)
    
    # ── Collect preferences ────────────────────────────────────────────────
    preferences = DEFAULT_PREFERENCES if args.no_prefs else collect_preferences()
    
    # ── Build graph ────────────────────────────────────────────────────────
    interactive = not args.no_hitl
    with SqliteSaver.from_conn_string(CHECKPOINT_DB) as checkpointer:
        app = build_graph(interactive=interactive, checkpointer=checkpointer)
        
        if args.show_graph:
            console.rule("LangGraph Structure")
            console.print(app.get_graph().draw_ascii())
        
        # ── Thread ID for checkpointing ────────────────────────────────────
        thread_id = str(uuid.uuid4())
        config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
        
        # ── Initial state ──────────────────────────────────────────────────
        initial_state: AgentState = {
            "filepath":          args.filepath,
            "user_preferences":  preferences,
            "raw_data_json":     None,
            "cleaned_data_json": None,
            "data_profile":      None,
            "cleaning_plan":     None,
            "generated_code":    None,
            "plan_presented":    False,
            "hitl_approved":     None,
            "hitl_feedback":     "",
            "execution_result":  None,
            "execution_success": None,
            "validation_report": None,
            "validation_passed": None,
            "final_report":      None,
            "retry_count":       0,
            "error_message":     None,
            "ollama_model":      llm_config['providers']['ollama']['models']['reasoning'],
            "thread_id":         thread_id,
        }

        console.print(Panel(
            f"[bold]Input file:[/bold]  {args.filepath}\n"
            f"[bold]Output file:[/bold] data/cleaned_sales_data.csv\n"
            f"[bold]Model:[/bold]       {llm_config['providers']['ollama']['models']['reasoning']}\n"
            f"[bold]HITL mode:[/bold]   {'Enabled (you will review the plan)' if interactive else 'Disabled (auto-approve)'}\n"
            f"[bold]Thread ID:[/bold]   {thread_id}",
            title="[bold cyan]🚀 DATA CLEANING AGENT — LangGraph + Ollama[/bold cyan]",
            border_style="cyan",
        ))
        
        # ── Run ────────────────────────────────────────────────────────────
        try:
            # First invocation: runs profile → plan → (interrupt before human_approval)
            result = app.invoke(initial_state, config)
            
            if interactive:
                # Graph paused at human_approval interrupt — get current state
                current_state = app.get_state(config)
                final_state = handle_hitl_interrupt(app, current_state.values, config)
            else:
                final_state = result
                
        except Exception as e:
            console.print(f"\n[red]Pipeline error: {e}[/red]")
            raise
    
    # ── Final summary ──────────────────────────────────────────────────────
    console.rule("[bold green]🏁 PIPELINE COMPLETE[/bold green]")
    print_final_summary(final_state)


if __name__ == "__main__":
    main()
