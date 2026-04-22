"""
utils/llm_config.py
───────────────────
Central Ollama LLM configuration shared across all agent nodes.

Ollama runs locally — no API key needed.
Default model: llama3.1  (good balance of speed + quality for this task)

Swap MODEL_NAME to any model you have pulled:
  ollama pull llama3.1          ← recommended (8B, fast)
  ollama pull llama3.1:70b      ← better quality, needs ~40 GB RAM
  ollama pull mistral            ← lightweight alternative
  ollama pull codellama          ← better for code generation node
  ollama pull deepseek-coder     ← excellent for code generation
"""

import os
from langchain_ollama import ChatOllama

# ── Model selection ────────────────────────────────────────────────────────
# Override via env var:  OLLAMA_MODEL=mistral python main.py
REASONING_MODEL = os.getenv("OLLAMA_MODEL",      "llama3.2:latest")
CODE_MODEL      = os.getenv("OLLAMA_CODE_MODEL",  "llama3.2:latest")   # swap to codellama
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL",    "http://localhost:11434")


def get_reasoning_llm(temperature: float = 0) -> ChatOllama:
    """
    LLM for planning, validation analysis, and report writing.
    Uses structured JSON output mode where supported.
    """
    return ChatOllama(
        model=REASONING_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=temperature,
        format="json",          # enforce JSON output from the model
        num_ctx=8192,           # context window size
        keep_alive=120,         # seconds — keep model loaded in memory
    )


def get_code_llm(temperature: float = 0) -> ChatOllama:
    """
    LLM for code generation — no JSON format enforced so we get raw Python.
    """
    return ChatOllama(
        model=CODE_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=temperature,
        num_ctx=8192,
        keep_alive=180,         # code generation takes longer
    )


def get_report_llm(temperature: float = 0.3) -> ChatOllama:
    """
    LLM for the final human-readable Markdown report.
    Slightly higher temperature for more natural prose.
    """
    return ChatOllama(
        model=REASONING_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=temperature,
        num_ctx=8192,
        keep_alive=120,
    )


def check_ollama_connection() -> dict:
    """
    Verify Ollama is running and the required model is available.
    Call this at startup before invoking the graph.
    """
    import ollama

    try:
        models_response = ollama.list()
        # Handle both old and new ollama client response formats
        if hasattr(models_response, 'models'):
            available = [m.model for m in models_response.models]
        elif isinstance(models_response, dict):
            available = [m.get("name", "") for m in models_response.get("models", [])]
        else:
            available = []

        reasoning_ok = any(REASONING_MODEL in m for m in available if m)
        code_ok      = any(CODE_MODEL      in m for m in available if m)

        return {
            "connected":     True,
            "available_models": available,
            "reasoning_model_ready": reasoning_ok,
            "code_model_ready":      code_ok,
            "reasoning_model": REASONING_MODEL,
            "code_model":      CODE_MODEL,
        }

    except Exception as e:
        return {
            "connected": False,
            "error":     str(e),
            "hint":      "Is Ollama running?  Start it with:  ollama serve",
        }
