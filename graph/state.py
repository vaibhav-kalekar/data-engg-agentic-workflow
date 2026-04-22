"""
graph/state.py
──────────────
Extended AgentState for the Ollama-backed LangGraph pipeline.

New fields vs the Claude version:
  - hitl_approved        : human approved the cleaning plan before execution
  - hitl_feedback        : free-text feedback entered by the human reviewer
  - plan_presented       : flag so we only present the plan once
  - ollama_model         : which model was used (logged in report)
  - checkpointed_thread  : thread_id for SqliteSaver resumable runs
"""

from typing import TypedDict, Optional, List


class AgentState(TypedDict):

    # ── Input ──────────────────────────────────────────────────────────────
    filepath:         str           # Path to the raw CSV
    user_preferences: dict          # Cleaning preferences (collected interactively)

    # ── Raw / Cleaned data ─────────────────────────────────────────────────
    raw_data_json:     Optional[str]
    cleaned_data_json: Optional[str]

    # ── Profiling ──────────────────────────────────────────────────────────
    data_profile: Optional[dict]

    # ── Planning ───────────────────────────────────────────────────────────
    cleaning_plan:  Optional[List[str]]
    generated_code: Optional[str]

    # ── Human-in-the-Loop (HITL) ───────────────────────────────────────────
    plan_presented:  Optional[bool]   # True once plan has been shown to human
    hitl_approved:   Optional[bool]   # True = human approved, False = rejected
    hitl_feedback:   Optional[str]    # Human's modification requests (if any)

    # ── Execution ──────────────────────────────────────────────────────────
    execution_result:  Optional[str]
    execution_success: Optional[bool]

    # ── Validation ─────────────────────────────────────────────────────────
    validation_report: Optional[dict]
    validation_passed: Optional[bool]

    # ── Reporting ──────────────────────────────────────────────────────────
    final_report: Optional[str]

    # ── Meta / Control ─────────────────────────────────────────────────────
    retry_count:        int
    error_message:      Optional[str]
    ollama_model:       Optional[str]   # logged in final report
    thread_id:          Optional[str]   # SqliteSaver checkpoint thread
