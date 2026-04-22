"""
agents/base/mixins.py
─────────────────────
Reusable mixins for agent functionality.
"""

from typing import Dict, Any
from rich.console import Console
from rich.panel import Panel
from rich.table import Table


class LoggingMixin:
    """Provides standardized logging for agents."""
    
    def __init__(self):
        self.console = Console()
    
    def log_header(self, title: str, style: str = "bold cyan"):
        """Log a section header."""
        self.console.rule(f"[{style}]{title}[/{style}]")
    
    def log_info(self, message: str):
        """Log an info message."""
        self.console.print(f"  {message}")
    
    def log_success(self, message: str):
        """Log a success message."""
        self.console.print(f"  [green]✔ {message}[/green]")
    
    def log_warning(self, message: str):
        """Log a warning message."""
        self.console.print(f"  [yellow]⚠ {message}[/yellow]")
    
    def log_error(self, message: str):
        """Log an error message."""
        self.console.print(f"  [red]✗ {message}[/red]")
    
    def log_panel(self, content: str, title: str = None, border_style: str = "blue"):
        """Log content in a panel."""
        self.console.print(Panel(content, title=title, border_style=border_style))
    
    def log_table(self, table: Table):
        """Log a table."""
        self.console.print(table)


class ValidationMixin:
    """Provides validation utilities for agents."""
    
    def validate_required_keys(self, state: Dict[str, Any], keys: list) -> bool:
        """
        Validate that required keys exist in state.
        
        Args:
            state: The state dictionary
            keys: List of required keys
            
        Returns:
            True if all keys exist
            
        Raises:
            ValueError: If any key is missing
        """
        missing = [key for key in keys if key not in state or state[key] is None]
        if missing:
            raise ValueError(f"Missing required state keys: {missing}")
        return True
    
    def validate_file_exists(self, filepath: str) -> bool:
        """
        Validate that a file exists.
        
        Args:
            filepath: Path to file
            
        Returns:
            True if file exists
            
        Raises:
            FileNotFoundError: If file doesn't exist
        """
        import os
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")
        return True
    
    def safe_get(self, state: Dict[str, Any], key: str, default: Any = None) -> Any:
        """Safely get a value from state."""
        return state.get(key, default)
