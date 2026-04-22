"""
agents/validator.py
───────────────────
Data quality validation agent with fail-safe checks.
Self-registers via the @registry.agent decorator.
"""

import polars as pl
from io import StringIO
from rich.table import Table

from agents.registry import registry
from agents.base import AgentType
from graph.state import AgentState


MAX_MISSING_PCT    = 5.0
MIN_ROW_RETENTION  = 70.0


@registry.agent(
    name="validate",
    agent_type=AgentType.VALIDATOR,
    description="Validates data quality after cleaning with fail-safe checks",
    requires_llm=False,
    category="validation",
    tags=["validation", "data-quality", "polars", "fail-safe"],
)
def validate_results(state: AgentState) -> AgentState:
    """
    Validate the cleaning results against quality thresholds.
    
    Checks:
    - Row retention percentage
    - Remaining missing values by column
    - Duplicate rows
    - Negative values in price/quantity columns
    - Data type integrity
    - Corruption detection (e.g., booleans where strings expected)
    """
    from rich.console import Console
    console = Console()
    console.rule("[bold cyan]NODE 6 — VALIDATOR[/bold cyan]")
    
    raw_df     = pl.read_json(StringIO(state["raw_data_json"]))
    cleaned_df = pl.read_json(StringIO(state["cleaned_data_json"]))
    
    issues = []
    corruption_warnings = []
    
    raw_rows, cleaned_rows = len(raw_df), len(cleaned_df)
    retention = float((cleaned_rows / raw_rows * 100)) if raw_rows else 0
    if retention < MIN_ROW_RETENTION:
        issues.append(f"Row retention {retention:.1f}% below threshold {MIN_ROW_RETENTION}%")
    
    remaining_missing = {}
    for col in cleaned_df.columns:
        null_count = cleaned_df[col].null_count()
        pct = float((null_count / len(cleaned_df)) * 100) if len(cleaned_df) > 0 else 0
        if pct > MAX_MISSING_PCT:
            remaining_missing[col] = round(pct, 2)
            issues.append(f"Column '{col}' still has {pct:.1f}% missing values")
    
    remaining_dupes = int(cleaned_df.is_duplicated().sum())
    if remaining_dupes > 0:
        issues.append(f"{remaining_dupes} duplicate rows remain")
    
    for col in cleaned_df.columns:
        if 'email' in col.lower():
            non_null = cleaned_df[col].drop_nulls()
            if len(non_null) > 0:
                bool_count = sum(1 for v in non_null.to_list() if isinstance(v, bool))
                if bool_count > 0:
                    corruption_warnings.append(
                        f"Column '{col}' contains {bool_count} boolean values - likely corrupted during cleaning"
                    )
                    issues.append(f"Data corruption detected in '{col}' - booleans where strings expected")
                
                str_count = sum(1 for v in non_null.to_list() if isinstance(v, str))
                if str_count < len(non_null) * 0.5:
                    corruption_warnings.append(
                        f"Column '{col}' has {len(non_null) - str_count} non-string values"
                    )
    
    for col in ["quantity", "unit_price", "total_price"]:
        if col in cleaned_df.columns:
            try:
                numeric_series = cleaned_df[col].cast(pl.Float64, strict=False)
                non_null_count = numeric_series.null_count()
                total_count = len(cleaned_df)
                
                if total_count > 0:
                    conversion_rate = (total_count - non_null_count) / total_count
                    if conversion_rate < 0.5:
                        corruption_warnings.append(
                            f"Column '{col}' has low numeric conversion rate ({conversion_rate:.1%})"
                        )
                        issues.append(f"Column '{col}' lost numeric integrity during cleaning")
            except Exception:
                pass
    
    negative_cols = []
    for col in ["total_price", "unit_price", "quantity"]:
        if col in cleaned_df.columns:
            try:
                numeric_col = cleaned_df[col].cast(pl.Float64, strict=False)
                negative_mask = numeric_col < 0
                if negative_mask.any():
                    negative_cols.append(col)
                    issues.append(f"Column '{col}' contains negative values")
            except Exception:
                pass
    
    for col in cleaned_df.columns:
        if col in raw_df.columns:
            raw_type = raw_df[col].dtype
            clean_type = cleaned_df[col].dtype
            
            if str(raw_type) == 'Utf8' and str(clean_type) == 'Boolean':
                corruption_warnings.append(
                    f"Column '{col}' changed from Utf8 to Boolean - possible data loss"
                )
    
    validation_report = {
        "raw_shape":           {"rows": raw_rows,     "cols": int(raw_df.width)},
        "cleaned_shape":       {"rows": cleaned_rows, "cols": int(cleaned_df.width)},
        "row_retention_pct":   round(retention, 2),
        "remaining_missing":   remaining_missing,
        "remaining_duplicates": remaining_dupes,
        "negative_value_cols": negative_cols,
        "issues":              issues,
        "corruption_warnings": corruption_warnings,
        "passed":              len(issues) == 0 and len(corruption_warnings) == 0,
        "has_critical_issues": len([i for i in issues if 'corruption' in i.lower()]) > 0,
    }
    
    table = Table(title="Validation Report", show_lines=True)
    table.add_column("Check",  style="cyan")
    table.add_column("Result", style="white")
    table.add_row("Raw rows",            str(raw_rows))
    table.add_row("Cleaned rows",        str(cleaned_rows))
    table.add_row("Row retention",       f"{retention:.1f}%")
    table.add_row("Remaining missing",   str(remaining_missing) if remaining_missing else "None ✔")
    table.add_row("Remaining dupes",     str(remaining_dupes))
    table.add_row("Negative val cols",   str(negative_cols) if negative_cols else "None ✔")
    
    if corruption_warnings:
        table.add_row("Data corruption", f"[red]{len(corruption_warnings)} warnings[/red]")
    else:
        table.add_row("Data corruption", "None ✔")
    
    status_style = "green" if not issues else "red"
    table.add_row("Overall",
                  f"[{status_style}]{'PASSED ✔' if not issues else f'FAILED — {len(issues)} issues'}[/{status_style}]")
    console.print(table)
    
    if corruption_warnings:
        console.print("\n")
        from rich.panel import Panel
        for warning in corruption_warnings:
            console.print(Panel(
                f"[bold red]🚨 CORRUPTION WARNING:[/bold red] {warning}\n\n"
                f"[yellow]The data may have been corrupted during cleaning.[/yellow]\n"
                f"[dim]Consider reviewing the generated code or using --no-hitl mode to manually approve.[/dim]",
                title="[bold red]Data Corruption Detected[/bold red]",
                border_style="red"
            ))
    
    validation_passed = len(issues) == 0 and len(corruption_warnings) == 0
    
    if corruption_warnings and state.get("retry_count", 0) < 3:
        console.print("\n[yellow]⚠ Data corruption detected - will retry with safer code generation[/yellow]")
        validation_passed = False
        
        return {
            **state,
            "validation_report": validation_report,
            "validation_passed": validation_passed,
            "error_message": f"Data corruption detected: {'; '.join(corruption_warnings)}. "
                           f"Generated code must include explicit type checks and safe conversions.",
        }
    
    return {
        **state,
        "validation_report": validation_report,
        "validation_passed": validation_passed,
    }
