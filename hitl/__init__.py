"""
hitl package — Human-in-the-Loop components
────────────────────────────────────────────
Components for human review and approval in the pipeline.

The approval_node is registered as an agent and can be used
in the pipeline like any other node.
"""

from hitl.approval_node import human_approval

__all__ = ["human_approval"]
