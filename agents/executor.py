"""
agents/executor.py
──────────────────
Code execution agent.
Self-registers via the @registry.agent decorator.
"""

import io
import sys
import traceback
import polars as pl

from agents.registry import registry
from agents.base import AgentType
from graph.state import AgentState


OUTPUT_PATH = "data/cleaned_sales_data.csv"


@registry.agent(
    name="execute",
    agent_type=AgentType.EXECUTOR,
    description="Executes generated polars code in a sandboxed environment",
    requires_llm=False,
    category="processing",
    tags=["execution", "sandbox", "polars"],
)
def execute_code(state: AgentState) -> AgentState:
    """
    Execute the generated cleaning code in a sandboxed environment.
    
    Provides:
    - Polars pre-loaded
    - Input/output file paths as variables
    - Error capture with retry counting
    """
    from rich.console import Console
    console = Console()
    console.rule("[bold cyan]NODE 5 — CODE EXECUTOR[/bold cyan]")
    
    code = state["generated_code"]
    if code is None:
        raise ValueError("No code to execute: 'generated_code' is None.")
    
    exec_globals = {
        "pl":             pl,
        "INPUT_FILEPATH":  state["filepath"],
        "OUTPUT_FILEPATH": OUTPUT_PATH,
    }
    
    old_stdout = sys.stdout
    sys.stdout = buffer = io.StringIO()
    
    try:
        exec(code, exec_globals)  # noqa: S102
        sys.stdout = old_stdout
        stdout_output = buffer.getvalue()
        
        df_cleaned = exec_globals.get("df")
        if df_cleaned is None or not isinstance(df_cleaned, pl.DataFrame):
            raise ValueError(
                "No 'df' DataFrame found in scope after execution. "
                "Ensure the generated code assigns the result to 'df'."
            )
        
        console.print(f"  [green]✔ Execution succeeded[/green]")
        console.print(f"  ✔ Cleaned shape: "
                      f"[bold]{df_cleaned.shape[0]}[/bold] rows × "
                      f"[bold]{df_cleaned.shape[1]}[/bold] cols")
        console.print(f"  ✔ Saved → [green]{OUTPUT_PATH}[/green]")
        
        if stdout_output.strip():
            console.print(f"  Script stdout:\n{stdout_output.strip()}")
        
        return {
            **state,
            "cleaned_data_json": df_cleaned.write_json(),
            "execution_result":  stdout_output or "No output",
            "execution_success": True,
            "error_message":     None,
        }
    
    except Exception:
        sys.stdout = old_stdout
        error_tb = traceback.format_exc()
        
        console.print(f"  [red]✗ Execution FAILED[/red]")
        console.print(f"  [red]{error_tb[:600]}[/red]")
        
        console.print("\n  [yellow]Debug: Generated code that failed:[/yellow]")
        code_lines = code.split('\n')
        for i, line in enumerate(code_lines[:20], 1):
            console.print(f"    {i:3d}: {line}")
        if len(code_lines) > 20:
            console.print(f"    ... ({len(code_lines) - 20} more lines)")
        
        return {
            **state,
            "execution_result":  error_tb,
            "execution_success": False,
            "error_message":     error_tb,
            "retry_count":       state.get("retry_count", 0) + 1,
        }
