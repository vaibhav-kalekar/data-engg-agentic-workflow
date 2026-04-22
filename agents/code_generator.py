"""
agents/code_generator.py
────────────────────────
LLM-powered polars code generator with fail-safe validation.
Uses new LLM provider abstraction.
"""

import json
import re
from rich.syntax import Syntax

from agents.registry import registry
from agents.base import AgentType
from graph.state import AgentState


CODE_SYSTEM_PROMPT = """You are a senior Python data engineer.
Write clean, executable polars code to implement a data cleaning plan.

ABSOLUTELY CRITICAL RULES:
1. INPUT_FILEPATH and OUTPUT_FILEPATH are ALREADY DEFINED by the system.
   - NEVER write: INPUT_FILEPATH = 'something.csv'
   - NEVER write: OUTPUT_FILEPATH = 'something.csv'
   - Just USE them directly: df = pl.read_csv(INPUT_FILEPATH)

2. NEVER use df.select() - it drops all other columns! Use df.with_columns() for transformations.
   - WRONG: df = df.select(pl.col('x').cast(pl.String))  -- THIS DROPS ALL OTHER COLUMNS!
   - CORRECT: df = df.with_columns(pl.col('x').cast(pl.String))

3. CRITICAL POLARS MISTAKES TO AVOID:
   - WRONG: df = df.fill_null(df.median())  →  CORRECT: df = df.with_columns(pl.col('col').fill_null(value))
   - WRONG: df = df.cast(str)  →  CORRECT: df = df.with_columns(pl.col('col').cast(pl.Utf8))
   - WRONG: df = df.drop_duplicates()  →  CORRECT: df = df.unique(subset=[...])

4. Start with exactly:
       import polars as pl
       df = pl.read_csv(INPUT_FILEPATH)

5. CRITICAL: You MUST end with exactly:
       df.write_csv(OUTPUT_FILEPATH)

6. When converting to numeric, ALWAYS use:
   - pl.col('col').cast(pl.Int64, strict=False) or pl.col('col').cast(pl.Float64, strict=False)
   - Example: df = df.with_columns(pl.col('age').cast(pl.Int64, strict=False))

7. When filling null values:
   - Use column-specific fill: df = df.with_columns(pl.col('col').fill_null(value))
   - NOT: df = df.fill_null(value)

8. For string operations:
   - Use .str.to_lowercase() or .str.to_upper()
   - Example: df = df.with_columns(pl.col('name').str.to_lowercase())

9. For deduplication use: df = df.unique(subset=['col1', 'col2'], keep='first')

10. Output ONLY raw Python code. No markdown, no backticks, no explanation, no variable redefinitions.
"""


@registry.agent(
    name="generate_code",
    agent_type=AgentType.CODE_GENERATOR,
    description="Generates safe, executable polars cleaning code using LLM",
    requires_llm=True,
    category="generation",
    tags=["llm", "code-generation", "polars", "fail-safe"],
)
def generate_code(state: AgentState) -> AgentState:
    """
    Generate cleaning code using the configured LLM provider.
    
    Includes data quality issues in the prompt to generate safer code.
    """
    from rich.console import Console
    from llm import get_provider
    
    console = Console()
    console.rule("[bold cyan]NODE 4 — CODE GENERATOR[/bold cyan]")
    
    provider = get_provider(model_type="code")
    console.print(f"  🤖 Model: [green]{provider.config.get('model', 'unknown')}[/green]")
    
    retry = state.get("retry_count", 0)
    if retry > 0:
        console.print(f"  [yellow]⚠  Retry attempt {retry} — feeding error back to LLM …[/yellow]")
    
    plan        = state["cleaning_plan"]
    profile     = state["data_profile"]
    preferences = state["user_preferences"]
    error       = state.get("error_message", "")
    
    quality_issues = profile.get("data_quality_issues", [])
    critical_issues = [i for i in quality_issues if i.get("severity") == "error"]
    
    validation_issues = ""
    vr = state.get("validation_report", {})
    if vr and not vr.get("passed", True):
        issues = vr.get("issues", [])
        if issues:
            validation_issues = "\nVALIDATION ISSUES TO FIX:\n" + "\n".join(f"- {i}" for i in issues)
    
    quality_section = ""
    if critical_issues:
        quality_section = "\n\nCRITICAL DATA QUALITY ISSUES (handle these carefully):\n"
        for issue in critical_issues:
            quality_section += f"- {issue['column']}: {issue['description']}\n"
            quality_section += f"  Suggestion: {issue['suggestion']}\n"
            if issue.get('sample_values'):
                quality_section += f"  Problematic values: {issue['sample_values']}\n"
    
    error_section = ""
    if error:
        error_section = f"""
PREVIOUS PYTHON ERROR (you must fix this):
{error}
{validation_issues}

Remember: 
- Use pl.col('col').cast(type, strict=False) for type conversions
- Use .str.to_lowercase() for string operations
- You MUST assign to 'df' variable: df = pl.read_csv(INPUT_FILEPATH)
- You MUST end with: df.write_csv(OUTPUT_FILEPATH)
- INPUT_FILEPATH and OUTPUT_FILEPATH are already defined — do NOT redefine them.
"""
    
    human_prompt = f"""
CLEANING PLAN TO IMPLEMENT:
{json.dumps(plan, indent=2)}

DATA PROFILE (column names, dtypes, sample values):
{json.dumps(profile, indent=2)}

USER PREFERENCES:
{json.dumps(preferences, indent=2)}
{quality_section}
{error_section}

Write the complete Python cleaning script now. Return ONLY executable Python code.

CRITICAL REQUIREMENTS:
1. Assign result to 'df' variable: df = pl.read_csv(INPUT_FILEPATH)
2. End with: df.write_csv(OUTPUT_FILEPATH)
3. For type conversions use: pl.col('col').cast(pl.Int64, strict=False)
4. For string operations use: pl.col('col').str.to_lowercase()
"""
    
    console.print("  ⏳ Generating safe code via LLM …")
    
    response = provider.generate(
        prompt=human_prompt,
        system_prompt=CODE_SYSTEM_PROMPT,
    )
    
    code = _extract_code(response.content)
    code = _validate_and_fix_code(code, profile)
    lint_issues = _lint_code(code)
    
    if lint_issues:
        console.print("  [yellow]⚠  Linter detected potential issues:[/yellow]")
        for line_num, issue, fix in lint_issues:
            console.print(f"    Line {line_num}: {issue}")
            console.print(f"             → {fix}")
    
    syntax = Syntax(code[:1200], "python", theme="monokai", line_numbers=True)
    console.print(syntax)
    if len(code) > 1200:
        console.print(f"  [dim]… ({len(code.splitlines())} lines total, truncated for display)[/dim]")
    
    return {**state, "generated_code": code}


def _validate_and_fix_code(code: str, profile: dict) -> str:
    """
    Validate generated code and add necessary fixes.
    Ensures the code has required structure and safety checks.
    Also fixes common LLM-generated errors.
    """
    original_code = code.strip()
    lines = original_code.split('\n')
    fixed_lines = []
    
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        indent = len(line) - len(line.lstrip())
        indent_str = ' ' * indent
        
        if stripped.startswith('INPUT_FILEPATH') and '=' in stripped:
            i += 1
            continue
        if stripped.startswith('OUTPUT_FILEPATH') and '=' in stripped:
            i += 1
            continue
        
        if 'df = df.cast(' in stripped:
            line = f"{indent_str}# Fixed: df = df.with_columns(pl.all().cast(...))"
        
        if 'df.fill_null(' in stripped and 'pl.col' not in stripped:
            match = re.search(r'df\.fill_null\(([^)]+)\)', stripped)
            if match:
                fill_arg = match.group(1)
                line = f"{indent_str}df = df.fill_null({fill_arg})"
        
        fixed_lines.append(line)
        i += 1
    
    fixed_code = '\n'.join(fixed_lines)
    fixed_code = _sanitize_polars_code(fixed_code)
    
    has_df_read = 'df = pl.read_csv' in fixed_code or 'df=pl.read_csv' in fixed_code.replace(' ', '')
    has_df_write = 'df.write_csv(OUTPUT_FILEPATH' in fixed_code or ('df.write_csv' in fixed_code and 'OUTPUT_FILEPATH' in fixed_code)
    
    if not has_df_read or not has_df_write:
        code_lines = fixed_code.split('\n')
        middle_code = []
        in_cleaning = False
        for line in code_lines:
            if line.strip().startswith('import ') or line.strip().startswith('from '):
                continue
            if 'pl.read_csv' in line and not has_df_read:
                in_cleaning = True
                continue
            if 'write_csv' in line and 'OUTPUT_FILEPATH' in line and not has_df_write:
                continue
            if in_cleaning:
                middle_code.append(line)
        
        wrapped_code = _wrap_with_structure('\n'.join(middle_code), profile)
        return wrapped_code
    
    return _add_safety_wrappers(fixed_code, profile)


def _sanitize_polars_code(code: str) -> str:
    """
    Comprehensive sanitizer for common polars mistakes in generated code.
    """
    lines = code.split('\n')
    sanitized = []
    
    for i, line in enumerate(lines):
        stripped = line.strip()
        
        if not stripped or stripped.startswith('#'):
            sanitized.append(line)
            continue
        
        # Fix 1: df.select() drops all other columns - convert to with_columns
        if 'df = df.select(' in stripped and 'pl.col(' in stripped:
            # This is a type-cast pattern that should use with_columns
            line = line.replace('df = df.select(', 'df = df.with_columns(')
        
        # Fix 2: drop_duplicates should be unique
        if 'df = df.drop_duplicates(' in stripped:
            line = line.replace('df.drop_duplicates(', 'df.unique(')
        
        # Fix 3: Ensure unique() has proper syntax
        if 'df.unique()' in stripped and 'subset' not in stripped:
            # Add subset parameter if missing
            line = line.replace('df.unique()', "df.unique(subset=df.columns, keep='first')")
        
        sanitized.append(line)
    
    return '\n'.join(sanitized)


def _wrap_with_structure(middle_code: str, profile: dict) -> str:
    """Wrap code with proper structure (imports, df assignment, output)."""
    quality_issues = profile.get("data_quality_issues", [])
    text_in_numeric_cols = [
        i["column"] for i in quality_issues 
        if i.get("issue_type") == "text_in_numeric"
    ]
    
    lines = ['import polars as pl', '']
    lines.append('# ── Load data ──')
    lines.append('df = pl.read_csv(INPUT_FILEPATH)')
    lines.append('')
    
    if text_in_numeric_cols:
        lines.append('# ── Safety: Convert text-in-numeric columns ──')
        for col in text_in_numeric_cols:
            lines.append(f"df = df.with_columns(pl.col('{col}').cast(pl.Float64, strict=False))")
        lines.append('')
    
    if middle_code.strip():
        lines.append('# ── Cleaning operations ──')
        lines.append(middle_code)
        lines.append('')
    
    lines.append('# ── Save output ──')
    lines.append('df.write_csv(OUTPUT_FILEPATH)')
    
    return '\n'.join(lines)


def _add_safety_wrappers(code: str, profile: dict) -> str:
    """
    Add safety wrappers to generated code based on data quality issues.
    Only adds wrappers if not already present.
    """
    quality_issues = profile.get("data_quality_issues", [])
    
    text_in_numeric_cols = [
        i["column"] for i in quality_issues 
        if i.get("issue_type") == "text_in_numeric"
    ]
    
    already_handled = set()
    for col in text_in_numeric_cols:
        if f"pl.col('{col}')" in code or f'pl.col("{col}")' in code:
            already_handled.add(col)
    
    cols_needing_wrappers = [c for c in text_in_numeric_cols if c not in already_handled]
    
    if not cols_needing_wrappers:
        return code
    
    lines = code.split('\n')
    insert_idx = 0
    
    for i, line in enumerate(lines):
        if 'df = pl.read_csv' in line or 'df=pl.read_csv' in line.replace(' ', ''):
            insert_idx = i + 1
            break
    
    safety_lines = ['', '# SAFETY WRAPPERS (auto-generated based on data quality analysis)']
    for col in cols_needing_wrappers:
        safety_lines.append(f"df = df.with_columns(pl.col('{col}').cast(pl.Float64, strict=False))")
    safety_lines.append('')
    
    for safety_line in reversed(safety_lines):
        lines.insert(insert_idx, safety_line)
    
    return '\n'.join(lines)


def _extract_code(raw: str) -> str:
    """Strip markdown fences and extract raw Python code."""
    raw = raw.strip()
    
    if "```" in raw:
        pattern = r'```(?:python)?\s*\n(.*?)\n```'
        matches = re.findall(pattern, raw, re.DOTALL)
        if matches:
            best_match = max(matches, key=len)
            extracted = best_match.strip()
            if 'import' in extracted or 'pl.read_csv' in extracted:
                return extracted
        
        blocks = raw.split("```")
        for block in blocks:
            b = block.strip()
            if b.startswith("python"):
                b = b[6:].strip()
            if b.startswith("import") or "pl.read_csv" in b:
                return b
    
    lines = raw.splitlines()
    code_lines = []
    in_code = False
    
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("import ") or stripped.startswith("from "):
            in_code = True
        elif stripped.startswith("df ") and '=' in stripped:
            in_code = True
        
        if in_code:
            code_lines.append(line)
    
    if code_lines:
        return "\n".join(code_lines)
    
    if 'import' in raw or 'def ' in raw or 'pl.' in raw:
        return raw
    
    return raw


def _lint_code(code: str) -> list:
    """
    Detect common polars code errors without executing.
    Returns list of (line_num, issue, fix_hint).
    """
    lines = code.split('\n')
    issues = []
    
    for i, line in enumerate(lines, 1):
        stripped = line.strip()
        if not stripped or stripped.startswith('#'):
            continue
        
        if 'df.drop_duplicates(' in stripped:
            issues.append((i, "Use df.unique() instead of drop_duplicates()", "Replace with df.unique()"))
        
        if 'df = df.cast(' in stripped:
            issues.append((i, "Cannot cast entire DataFrame", "Use df.with_columns(pl.col('col').cast(...))"))
        
        if '.str.lower()' in stripped or '.str.upper()' in stripped:
            issues.append((i, "Use polars string accessor", "Use .str.to_lowercase() or .str.to_upper()"))
        
        if 'pd.' in stripped:
            issues.append((i, "Pandas syntax detected in polars code", "Use pl.col() and polars methods"))
    
    return issues
