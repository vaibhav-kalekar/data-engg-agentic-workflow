"""
agents/profiler.py
──────────────────
Data profiling agent with polars.
Self-registers via the @registry.agent decorator.
Includes data quality issue detection and warnings.
"""

import polars as pl
from rich.table import Table
from rich.panel import Panel

from agents.registry import registry
from agents.base import AgentType
from graph.state import AgentState


def _detect_mixed_types(df: pl.DataFrame, col: str) -> dict:
    """
    Detect if a column has mixed data types (e.g., numbers and strings).
    
    Returns:
        dict with type information and sample problematic values
    """
    series = df[col]
    non_null = series.drop_nulls()
    
    if len(non_null) == 0:
        return {"has_mixed_types": False, "types_found": [], "sample_values": []}
    
    types_found = set()
    type_samples = {}
    
    for val in non_null.head(100).to_list():
        val_type = type(val).__name__
        types_found.add(val_type)
        if val_type not in type_samples:
            type_samples[val_type] = []
        if len(type_samples[val_type]) < 3:
            type_samples[val_type].append(str(val))
    
    numeric_keywords = ['age', 'quantity', 'price', 'amount', 'qty', 'total']
    has_numeric_indicator = any(
        kw == col.lower() or col.lower().endswith('_' + kw) or col.lower().startswith(kw + '_')
        for kw in numeric_keywords
    )
    
    text_in_numeric = False
    text_values_in_numeric = []
    
    if has_numeric_indicator:
        for val in non_null.to_list():
            if isinstance(val, str) and not val.replace('.', '', 1).replace('-', '', 1).isdigit():
                if val.lower() not in ['na', 'n/a', 'none', 'null', 'nan']:
                    text_in_numeric = True
                    if len(text_values_in_numeric) < 3:
                        text_values_in_numeric.append(val)
    
    return {
        "has_mixed_types": len(types_found) > 1 or text_in_numeric,
        "types_found": list(types_found),
        "type_samples": type_samples,
        "text_in_numeric_column": text_in_numeric,
        "text_values_in_numeric": text_values_in_numeric,
        "suggested_dtype": "numeric" if has_numeric_indicator and text_in_numeric else None
    }


def _detect_data_quality_issues(df: pl.DataFrame) -> list:
    """
    Detect various data quality issues that could cause processing errors.
    
    Returns:
        List of issue dictionaries with severity and description
    """
    issues = []
    
    for col in df.columns:
        series = df[col]
        non_null = series.drop_nulls()
        
        if len(non_null) == 0:
            issues.append({
                "column": col,
                "issue_type": "completely_empty",
                "severity": "warning",
                "description": f"Column '{col}' is completely empty",
                "suggestion": "Consider dropping this column or investigating data source"
            })
            continue
        
        mixed_type_info = _detect_mixed_types(df, col)
        if mixed_type_info["has_mixed_types"]:
            if mixed_type_info.get("text_in_numeric_column"):
                issues.append({
                    "column": col,
                    "issue_type": "text_in_numeric",
                    "severity": "error",
                    "description": f"Column '{col}' contains text values in a numeric column",
                    "sample_values": mixed_type_info.get("text_values_in_numeric", []),
                    "suggestion": f"Clean text values or use strict=False when casting to numeric"
                })
            else:
                issues.append({
                    "column": col,
                    "issue_type": "mixed_types",
                    "severity": "warning",
                    "description": f"Column '{col}' has mixed data types: {mixed_type_info['types_found']}",
                    "type_samples": mixed_type_info.get("type_samples", {}),
                    "suggestion": "Standardize column data type before processing"
                })
        
        positive_indicator_keywords = ['age', 'quantity', 'count', 'price', 'amount']
        if any(kw in col.lower() for kw in positive_indicator_keywords):
            try:
                numeric_series = df[col].cast(pl.Float64, strict=False)
                negative_mask = numeric_series < 0
                negative_count = negative_mask.sum()
                if negative_count > 0:
                    issues.append({
                        "column": col,
                        "issue_type": "negative_values",
                        "severity": "warning",
                        "description": f"Column '{col}' has {negative_count} negative values",
                        "count": int(negative_count),
                        "sample_values": numeric_series.filter(negative_mask).head(3).to_list(),
                        "suggestion": "Consider clipping negative values or investigating data source"
                    })
            except Exception:
                pass
        
        if 'age' in col.lower():
            try:
                numeric_series = df[col].cast(pl.Float64, strict=False)
                suspicious_mask = (numeric_series < 0) | (numeric_series > 120)
                suspicious_count = suspicious_mask.sum()
                if suspicious_count > 0:
                    issues.append({
                        "column": col,
                        "issue_type": "suspicious_age",
                        "severity": "warning",
                        "description": f"Column '{col}' has {suspicious_count} suspicious age values (negative or >120)",
                        "count": int(suspicious_count),
                        "suggestion": "Validate age values are realistic"
                    })
            except Exception:
                pass
        
        if 'email' in col.lower():
            non_null_emails = non_null.drop_nulls()
            if len(non_null_emails) > 0:
                invalid_emails = []
                for val in non_null_emails.head(50).to_list():
                    val_str = str(val)
                    if '@' not in val_str or '.' not in val_str.split('@')[-1]:
                        if val_str.lower() not in ['na', 'n/a', 'none', 'null', 'nan', 'missing']:
                            invalid_emails.append(val_str[:50])
                
                if len(invalid_emails) > 0:
                    issues.append({
                        "column": col,
                        "issue_type": "invalid_email_format",
                        "severity": "warning",
                        "description": f"Column '{col}' has {len(invalid_emails)} potentially invalid email addresses",
                        "sample_invalid": invalid_emails[:3],
                        "suggestion": "Validate email format or handle missing emails"
                    })
    
    return issues


@registry.agent(
    name="profile",
    agent_type=AgentType.PROFILER,
    description="Profiles data using polars - analyzes structure, missing values, outliers, and data quality issues",
    requires_llm=False,
    category="analysis",
    tags=["data-profiling", "polars", "statistics", "data-quality"],
)
def profile_data(state: AgentState) -> AgentState:
    """
    Profile the input data using polars.
    
    Analyzes:
    - Basic structure (rows, columns, dtypes)
    - Missing values (count and percentage)
    - Duplicate rows
    - Numeric outliers (IQR method)
    - Categorical data (unique counts, sample values, case issues)
    - Potential date columns
    - Data quality issues (mixed types, invalid values, etc.)
    """
    from rich.console import Console
    console = Console()
    console.rule("[bold cyan]NODE 1 — DATA PROFILER[/bold cyan]")
    
    filepath = state["filepath"]
    df = pl.read_csv(filepath)
    console.print(f"  ✔ Loaded [green]{filepath}[/green]  →  "
                  f"[bold]{df.shape[0]}[/bold] rows × [bold]{df.shape[1]}[/bold] cols")
    
    profile: dict = {
        "shape":   {"rows": int(df.shape[0]), "cols": int(df.shape[1])},
        "columns": list(df.columns),
        "dtypes":  {col: str(df[col].dtype) for col in df.columns},
    }
    
    missing_counts = {col: df[col].null_count() for col in df.columns}
    missing_pct = {col: round((df[col].null_count() / len(df)) * 100, 2) for col in df.columns}
    profile["missing_values"] = {
        col: {"count": int(missing_counts[col]), "pct": float(missing_pct[col])}
        for col in df.columns if missing_counts[col] > 0
    }
    
    profile["duplicates"] = {"count": int(df.is_duplicated().sum())}
    
    numeric_cols = [col for col in df.columns if df[col].dtype.is_numeric()]
    profile["numeric_summary"] = {}
    profile["outliers"]        = {}
    
    for col in numeric_cols:
        series = df[col].drop_nulls()
        if len(series) == 0:
            continue
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = series.filter((series < lower) | (series > upper))
        
        profile["numeric_summary"][col] = {
            "min": float(series.min()), "max": float(series.max()),
            "mean": round(float(series.mean()), 2),
            "median": round(float(series.median()), 2),
        }
        if len(outliers) > 0:
            profile["outliers"][col] = {
                "count": int(len(outliers)),
                "iqr_lower_bound": round(float(lower), 2),
                "iqr_upper_bound": round(float(upper), 2),
                "sample_outlier_values": outliers.head(5).to_list(),
            }
    
    cat_cols = [col for col in df.columns if df[col].dtype == pl.Utf8]
    profile["categorical_summary"] = {}
    for col in cat_cols:
        unique_vals = df[col].drop_nulls().unique()
        profile["categorical_summary"][col] = {
            "unique_count": int(df[col].n_unique()),
            "sample_values": unique_vals.head(8).to_list(),
            "has_mixed_case": (
                df[col].drop_nulls().str.to_lowercase().n_unique() < df[col].drop_nulls().n_unique()
            ),
        }
    
    profile["potential_date_columns"] = [
        c for c in cat_cols
        if any(kw in c.lower() for kw in ["date", "time", "dt", "created"])
    ]
    
    profile["data_quality_issues"] = _detect_data_quality_issues(df)
    
    table = Table(title="Profile Summary", show_lines=True)
    table.add_column("Metric", style="cyan")
    table.add_column("Value",  style="white")
    table.add_row("Total rows",            str(df.shape[0]))
    table.add_row("Total columns",         str(df.shape[1]))
    table.add_row("Columns with missing",  str(len(profile["missing_values"])))
    table.add_row("Duplicate rows",        str(profile["duplicates"]["count"]))
    table.add_row("Outlier-prone columns", str(list(profile["outliers"].keys())))
    table.add_row("Potential date cols",   str(profile["potential_date_columns"]))
    
    errors = [i for i in profile["data_quality_issues"] if i["severity"] == "error"]
    warnings = [i for i in profile["data_quality_issues"] if i["severity"] == "warning"]
    table.add_row("Data quality errors",   str(len(errors)))
    table.add_row("Data quality warnings", str(len(warnings)))
    
    console.print(table)
    
    if profile["data_quality_issues"]:
        console.print("\n")
        
        for issue in errors:
            console.print(Panel(
                f"[red]ERROR:[/red] {issue['description']}\n"
                f"[dim]Column:[/dim] {issue['column']}\n"
                f"[dim]Suggestion:[/dim] {issue['suggestion']}",
                title=f"[bold red]🚨 Data Quality Issue[/bold red]",
                border_style="red"
            ))
        
        for issue in warnings:
            console.print(Panel(
                f"[yellow]WARNING:[/yellow] {issue['description']}\n"
                f"[dim]Column:[/dim] {issue['column']}\n"
                f"[dim]Suggestion:[/dim] {issue['suggestion']}",
                title=f"[bold yellow]⚠️  Data Quality Warning[/bold yellow]",
                border_style="yellow"
            ))
        
        if errors:
            console.print("\n[bold red]⚠  Critical data quality issues detected![/bold red]")
            console.print("[yellow]These issues may cause the cleaning pipeline to fail or produce incorrect results.[/yellow]")
    
    return {
        **state,
        "raw_data_json": df.write_json(),
        "data_profile":  profile,
    }
